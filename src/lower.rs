use std::collections::{BTreeMap, HashMap, HashSet};

use crate::{
    Comparison, Constraint, Error, Expr, Model, Node, ObjectiveSense, Relation, Result, SosType,
    VarType, model::RESERVED_OBJECTIVE_NAME,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoweringMode {
    /// Produce a linear mixed-integer model. Multiplication of two non-constant
    /// expressions is rejected.
    Milp,
    /// Preserve products as quadratic constraints and use Gurobi general
    /// constraints for abs/min/max.
    NativeMinlp,
}

#[derive(Clone, Debug)]
pub struct LoweringConfig {
    pub mode: LoweringMode,
    pub comparison_tolerance: f64,
}

impl Default for LoweringConfig {
    fn default() -> Self {
        Self {
            mode: LoweringMode::Milp,
            comparison_tolerance: 1e-6,
        }
    }
}
impl LoweringConfig {
    pub fn new(mode: LoweringMode) -> Self {
        Self {
            mode,
            ..Self::default()
        }
    }
    pub fn comparison_tolerance(mut self, value: f64) -> Self {
        self.comparison_tolerance = value;
        self
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Bounds {
    pub lo: f64,
    pub hi: f64,
    pub integer: bool,
}
impl Bounds {
    fn boolean(self) -> bool {
        self.integer && self.lo >= 0.0 && self.hi <= 1.0
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Affine {
    pub constant: f64,
    pub terms: BTreeMap<usize, f64>,
}
impl Affine {
    fn constant(v: f64) -> Self {
        Self {
            constant: v,
            terms: BTreeMap::new(),
        }
    }
    fn variable(v: usize) -> Self {
        Self {
            constant: 0.0,
            terms: BTreeMap::from([(v, 1.0)]),
        }
    }
    fn add(mut self, rhs: Self) -> Self {
        self.constant += rhs.constant;
        for (v, c) in rhs.terms {
            *self.terms.entry(v).or_default() += c;
        }
        self.clean();
        self
    }
    fn sub(self, rhs: Self) -> Self {
        self.add(rhs.scale(-1.0))
    }
    fn scale(mut self, c: f64) -> Self {
        self.constant *= c;
        for value in self.terms.values_mut() {
            *value *= c;
        }
        self.clean();
        self
    }
    fn clean(&mut self) {
        self.terms.retain(|_, c| *c != 0.0);
    }
    fn as_constant(&self) -> Option<f64> {
        self.terms.is_empty().then_some(self.constant)
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Quadratic {
    pub affine: Affine,
    /// Actual coefficients for x_i*x_j, stored with i <= j.
    pub terms: BTreeMap<(usize, usize), f64>,
}
impl Quadratic {
    fn from_affine(affine: Affine) -> Self {
        Self {
            affine,
            terms: BTreeMap::new(),
        }
    }
    fn add(mut self, rhs: Self) -> Self {
        self.affine = self.affine.add(rhs.affine);
        for (key, c) in rhs.terms {
            *self.terms.entry(key).or_default() += c;
        }
        self.terms.retain(|_, c| *c != 0.0);
        self
    }
    fn sub(self, rhs: Self) -> Self {
        self.add(rhs.scale(-1.0))
    }
    fn scale(mut self, c: f64) -> Self {
        self.affine = self.affine.scale(c);
        for value in self.terms.values_mut() {
            *value *= c;
        }
        self.terms.retain(|_, c| *c != 0.0);
        self
    }
    fn product(a: Affine, b: Affine) -> Self {
        let mut out = Self::default();
        out.affine.constant = a.constant * b.constant;
        for (&v, &c) in &a.terms {
            *out.affine.terms.entry(v).or_default() += c * b.constant;
        }
        for (&v, &c) in &b.terms {
            *out.affine.terms.entry(v).or_default() += c * a.constant;
        }
        for (&i, &ci) in &a.terms {
            for (&j, &cj) in &b.terms {
                *out.terms.entry((i.min(j), i.max(j))).or_default() += ci * cj;
            }
        }
        out.affine.clean();
        out.terms.retain(|_, c| *c != 0.0);
        out
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LowVar {
    pub name: String,
    pub kind: VarType,
    pub lower: f64,
    pub upper: f64,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum RowSense {
    Eq,
    Le,
    Ge,
}
#[derive(Clone, Debug)]
pub(crate) struct LowRow {
    pub name: String,
    pub expression: Quadratic,
    pub sense: RowSense,
    pub rhs: f64,
    pub indicator: Option<(usize, bool)>,
}
#[derive(Clone, Debug)]
pub(crate) enum GeneralConstraint {
    Abs {
        name: String,
        result: usize,
        operand: usize,
    },
    Min {
        name: String,
        result: usize,
        operands: Vec<usize>,
    },
    Max {
        name: String,
        result: usize,
        operands: Vec<usize>,
    },
    Pwl {
        name: String,
        x: usize,
        y: usize,
        points: Vec<(f64, f64)>,
    },
}
#[derive(Clone, Debug)]
pub(crate) struct LowSos {
    pub name: String,
    pub kind: SosType,
    pub members: Vec<(usize, f64)>,
}
#[derive(Clone, Debug)]
pub(crate) struct LowModel {
    pub name: String,
    pub original_var_count: usize,
    pub vars: Vec<LowVar>,
    pub rows: Vec<LowRow>,
    pub general: Vec<GeneralConstraint>,
    pub sos: Vec<LowSos>,
    /// Sense of a single-objective model. Multi-objective models are always
    /// minimized, with maximized objectives given negated weights.
    pub sense: ObjectiveSense,
    pub objectives: Vec<LowObjective>,
}
impl LowModel {
    pub fn is_multi_objective(&self) -> bool {
        self.objectives.len() > 1
    }
}
#[derive(Clone, Debug)]
pub(crate) struct LowObjective {
    pub name: String,
    pub expression: Quadratic,
    pub priority: i32,
    pub weight: f64,
    pub abs_tol: f64,
    pub rel_tol: f64,
}

struct Lowerer<'a> {
    model: &'a Model,
    config: &'a LoweringConfig,
    low: LowModel,
    // Keep an Expr clone with each pointer-keyed entry. Besides retaining the
    // DAG, this prevents allocator address reuse from aliasing a later temporary.
    bounds_cache: HashMap<usize, (Expr, Bounds)>,
    expr_cache: HashMap<usize, (Expr, Affine)>,
    used_var_names: HashSet<String>,
    used_row_names: HashSet<String>,
    serial: usize,
    reject_products: bool,
}

pub(crate) fn lower(model: &Model, config: &LoweringConfig) -> Result<LowModel> {
    if !config.comparison_tolerance.is_finite() || config.comparison_tolerance <= 0.0 {
        return Err(Error::NonFinite {
            context: "comparison tolerance (which must also be positive)",
            value: config.comparison_tolerance,
        });
    }
    if model.objectives.is_empty() {
        return Err(Error::MissingObjective);
    }
    let multi = model.objectives.len() > 1;
    // Reserve every explicit name before generating any automatic names, so
    // a user name that resembles our prefix always wins.
    let mut used_var_names: HashSet<String> =
        model.vars.iter().filter_map(|v| v.name.clone()).collect();
    let mut vars = Vec::with_capacity(model.vars.len());
    for (i, var) in model.vars.iter().enumerate() {
        let name = if let Some(name) = &var.name {
            name.clone()
        } else {
            unique_name(None, "__gu_v", i, &mut used_var_names)
        };
        vars.push(LowVar {
            name,
            kind: var.kind,
            lower: var.lower,
            upper: var.upper,
        });
    }
    let name = model.name.clone().unwrap_or_else(|| "model".into());
    let low = LowModel {
        name,
        original_var_count: vars.len(),
        vars,
        rows: vec![],
        general: vec![],
        sos: vec![],
        sense: if multi {
            ObjectiveSense::Minimize
        } else {
            model.objectives[0].sense
        },
        objectives: vec![],
    };
    let mut used_row_names: HashSet<String> = model
        .constraints
        .iter()
        .filter_map(|c| c.name.clone())
        .chain(model.objectives.iter().filter_map(|o| o.name.clone()))
        .collect();
    let objective_names: Vec<String> = model
        .objectives
        .iter()
        .map(|o| {
            o.name
                .clone()
                .unwrap_or_else(|| objective_name(&mut used_row_names))
        })
        .collect();
    let mut this = Lowerer {
        model,
        config,
        low,
        bounds_cache: HashMap::new(),
        expr_cache: HashMap::new(),
        used_var_names,
        used_row_names,
        serial: 0,
        reject_products: false,
    };
    if multi {
        // Gurobi requires linear objectives here. Lowering the objectives
        // first ensures no product reaches them through the expression cache.
        this.reject_products = true;
        for (i, (objective, name)) in model.objectives.iter().zip(&objective_names).enumerate() {
            let expression = Quadratic::from_affine(this.lower_expr(&objective.expression)?);
            let sign = match objective.sense {
                ObjectiveSense::Minimize => 1.0,
                ObjectiveSense::Maximize => -1.0,
            };
            this.low.objectives.push(LowObjective {
                name: name.clone(),
                expression,
                priority: objective
                    .priority
                    .unwrap_or((model.objectives.len() - 1 - i) as i32),
                weight: sign * objective.weight,
                abs_tol: objective.abs_tol,
                rel_tol: objective.rel_tol,
            });
        }
        this.reject_products = false;
    }
    for constraint in &model.constraints {
        this.lower_constraint(constraint)?;
    }
    for sos in &model.sos {
        this.lower_sos(sos.kind, &sos.members)?;
    }
    if !multi {
        let objective = &model.objectives[0];
        let expression = if config.mode == LoweringMode::NativeMinlp
            && let Some(q) = this.try_quadratic(&objective.expression)?
        {
            q
        } else {
            Quadratic::from_affine(this.lower_expr(&objective.expression)?)
        };
        this.low.objectives.push(LowObjective {
            name: objective_names.into_iter().next().unwrap(),
            expression,
            priority: 0,
            weight: 1.0,
            abs_tol: objective.abs_tol,
            rel_tol: objective.rel_tol,
        });
    }
    Ok(this.low)
}

/// Names an unnamed objective `OBJ`, `OBJ1`, `OBJ2`, ..., skipping taken names.
fn objective_name(used: &mut HashSet<String>) -> String {
    let mut candidate = RESERVED_OBJECTIVE_NAME.to_owned();
    let mut n = 0;
    while !used.insert(candidate.clone()) {
        n += 1;
        candidate = format!("{RESERVED_OBJECTIVE_NAME}{n}");
    }
    candidate
}

fn unique_name(
    explicit: Option<&str>,
    prefix: &str,
    index: usize,
    used: &mut HashSet<String>,
) -> String {
    if let Some(name) = explicit {
        used.insert(name.to_owned());
        return name.to_owned();
    }
    let mut n = index;
    loop {
        let candidate = format!("{prefix}{n}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

impl Lowerer<'_> {
    fn fresh_name(&mut self, prefix: &str, variable: bool) -> String {
        loop {
            let name = format!("__gu_{prefix}{}", self.serial);
            self.serial += 1;
            let used = if variable {
                &mut self.used_var_names
            } else {
                &mut self.used_row_names
            };
            if used.insert(name.clone()) {
                return name;
            }
        }
    }

    fn row_name(&mut self, explicit: Option<&str>) -> Result<String> {
        if let Some(name) = explicit {
            // Explicit names were reserved before lowering began.
            Ok(name.to_owned())
        } else {
            Ok(self.fresh_name("c", false))
        }
    }

    fn bounds(&mut self, expr: &Expr) -> Result<Bounds> {
        if let Some((_, value)) = self.bounds_cache.get(&expr.ptr()) {
            return Ok(*value);
        }
        let b = match expr.node() {
            Node::Constant(v) => {
                finite(*v, "expression constant")?;
                Bounds {
                    lo: *v,
                    hi: *v,
                    integer: v.fract() == 0.0,
                }
            }
            Node::Variable(i) => {
                let var = self.model.vars.get(*i).ok_or(Error::UnknownVariable {
                    index: *i,
                    count: self.model.vars.len(),
                })?;
                Bounds {
                    lo: var.lower,
                    hi: var.upper,
                    integer: matches!(var.kind, VarType::Integer | VarType::Binary),
                }
            }
            Node::Add(a, b) => combine_add(self.bounds(a)?, self.bounds(b)?),
            Node::Neg(a) => {
                let a = self.bounds(a)?;
                Bounds {
                    lo: -a.hi,
                    hi: -a.lo,
                    integer: a.integer,
                }
            }
            Node::Mul(a, b) => combine_mul(self.bounds(a)?, self.bounds(b)?),
            Node::Abs(a) => {
                let a = self.bounds(a)?;
                Bounds {
                    lo: if a.lo <= 0.0 && a.hi >= 0.0 {
                        0.0
                    } else {
                        a.lo.abs().min(a.hi.abs())
                    },
                    hi: a.lo.abs().max(a.hi.abs()),
                    integer: a.integer,
                }
            }
            Node::Min(xs) => {
                if xs.is_empty() {
                    return Err(Error::EmptyOperation { operation: "min" });
                }
                let bs = xs
                    .iter()
                    .map(|x| self.bounds(x))
                    .collect::<Result<Vec<_>>>()?;
                Bounds {
                    lo: bs.iter().map(|b| b.lo).fold(f64::INFINITY, f64::min),
                    hi: bs.iter().map(|b| b.hi).fold(f64::INFINITY, f64::min),
                    integer: bs.iter().all(|b| b.integer),
                }
            }
            Node::Max(xs) => {
                if xs.is_empty() {
                    return Err(Error::EmptyOperation { operation: "max" });
                }
                let bs = xs
                    .iter()
                    .map(|x| self.bounds(x))
                    .collect::<Result<Vec<_>>>()?;
                Bounds {
                    lo: bs.iter().map(|b| b.lo).fold(f64::NEG_INFINITY, f64::max),
                    hi: bs.iter().map(|b| b.hi).fold(f64::NEG_INFINITY, f64::max),
                    integer: bs.iter().all(|b| b.integer),
                }
            }
            Node::Compare(_, a, b) => {
                self.bounds(a)?;
                self.bounds(b)?;
                Bounds {
                    lo: 0.0,
                    hi: 1.0,
                    integer: true,
                }
            }
            Node::Select(c, a, b) => {
                let cb = self.bounds(c)?;
                if !cb.boolean() {
                    return Err(Error::NonBooleanCondition(c.clone()));
                }
                let a = self.bounds(a)?;
                let b = self.bounds(b)?;
                Bounds {
                    lo: a.lo.min(b.lo),
                    hi: a.hi.max(b.hi),
                    integer: a.integer && b.integer,
                }
            }
            Node::Pwl(x, points) => {
                self.bounds(x)?;
                validate_pwl(points)?;
                Bounds {
                    lo: points.iter().map(|p| p.1).fold(f64::INFINITY, f64::min),
                    hi: points.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max),
                    integer: false,
                }
            }
        };
        self.bounds_cache.insert(expr.ptr(), (expr.clone(), b));
        Ok(b)
    }

    fn lower_constraint(&mut self, c: &Constraint) -> Result<()> {
        let expression = c.lhs.clone() - c.rhs.clone();
        let name = self.row_name(c.name.as_deref())?;
        let sense = relation_sense(c.relation);
        if self.config.mode == LoweringMode::NativeMinlp
            && let Some(q) = self.try_quadratic(&expression)?
        {
            self.add_row_named(name, q, sense, 0.0, None);
            return Ok(());
        }
        let affine = self.lower_expr(&expression)?;
        self.add_affine_row_named(name, affine, sense, 0.0, None);
        Ok(())
    }

    fn lower_expr(&mut self, expr: &Expr) -> Result<Affine> {
        if let Some((_, value)) = self.expr_cache.get(&expr.ptr()) {
            return Ok(value.clone());
        }
        let result = match expr.node() {
            Node::Constant(v) => {
                finite(*v, "expression constant")?;
                Affine::constant(*v)
            }
            Node::Variable(i) => {
                if *i >= self.model.vars.len() {
                    return Err(Error::UnknownVariable {
                        index: *i,
                        count: self.model.vars.len(),
                    });
                }
                Affine::variable(*i)
            }
            Node::Add(a, b) => {
                let a = self.lower_expr(a)?;
                let b = self.lower_expr(b)?;
                a.add(b)
            }
            Node::Neg(a) => self.lower_expr(a)?.scale(-1.0),
            Node::Mul(a, b) => {
                let aa = self.lower_expr(a)?;
                let bb = self.lower_expr(b)?;
                if let Some(c) = aa.as_constant() {
                    bb.scale(c)
                } else if let Some(c) = bb.as_constant() {
                    aa.scale(c)
                } else if self.config.mode == LoweringMode::NativeMinlp {
                    if self.reject_products {
                        return Err(Error::CannotLower {
                            expression: expr.clone(),
                            mode: "native MINLP",
                            reason: "multi-objective models require linear objectives".into(),
                        });
                    }
                    let bounds = self.bounds(expr)?;
                    let z = self.new_var(VarType::Continuous, bounds.lo, bounds.hi, "mul");
                    let q =
                        Quadratic::from_affine(Affine::variable(z)).sub(Quadratic::product(aa, bb));
                    self.add_row(q, RowSense::Eq, 0.0, None);
                    Affine::variable(z)
                } else {
                    // A product with a provably Boolean factor has an exact
                    // indicator formulation; general continuous bilinear terms do not.
                    let ab = self.bounds(a)?;
                    let bbounds = self.bounds(b)?;
                    let (condition, other) = if ab.boolean() {
                        (self.boolean_var(aa), bb)
                    } else if bbounds.boolean() {
                        (self.boolean_var(bb), aa)
                    } else {
                        return Err(Error::CannotLower {
                            expression: expr.clone(),
                            mode: "MILP",
                            reason: "multiplication has two non-constant, non-Boolean operands"
                                .into(),
                        });
                    };
                    let bounds = self.bounds(expr)?;
                    let z = self.new_var(
                        if bounds.integer {
                            VarType::Integer
                        } else {
                            VarType::Continuous
                        },
                        bounds.lo,
                        bounds.hi,
                        "product",
                    );
                    self.add_affine_row(
                        Affine::variable(z).sub(other),
                        RowSense::Eq,
                        0.0,
                        Some((condition, true)),
                    );
                    self.add_affine_row(
                        Affine::variable(z),
                        RowSense::Eq,
                        0.0,
                        Some((condition, false)),
                    );
                    Affine::variable(z)
                }
            }
            Node::Abs(a) => self.lower_abs(expr, a)?,
            Node::Min(xs) => self.lower_minmax(expr, xs, false)?,
            Node::Max(xs) => self.lower_minmax(expr, xs, true)?,
            Node::Compare(op, a, b) => self.lower_comparison(expr, *op, a, b)?,
            Node::Select(c, a, b) => self.lower_select(expr, c, a, b)?,
            Node::Pwl(x, points) => self.lower_pwl(expr, x, points)?,
        };
        self.expr_cache
            .insert(expr.ptr(), (expr.clone(), result.clone()));
        Ok(result)
    }

    fn lower_abs(&mut self, whole: &Expr, operand: &Expr) -> Result<Affine> {
        let a = self.lower_expr(operand)?;
        let ab = self.bounds(operand)?;
        if ab.lo >= 0.0 {
            return Ok(a);
        }
        if ab.hi <= 0.0 {
            return Ok(a.scale(-1.0));
        }
        let bounds = self.bounds(whole)?;
        let z = self.new_var(
            if bounds.integer {
                VarType::Integer
            } else {
                VarType::Continuous
            },
            bounds.lo,
            bounds.hi,
            "abs",
        );
        if self.config.mode == LoweringMode::NativeMinlp {
            let av = self.materialize(a, ab, "arg");
            let name = self.fresh_name("gc", false);
            self.low.general.push(GeneralConstraint::Abs {
                name,
                result: z,
                operand: av,
            });
        } else {
            let branch = self.new_var(VarType::Binary, 0.0, 1.0, "branch");
            self.add_affine_row(
                Affine::variable(z).sub(a.clone()),
                RowSense::Eq,
                0.0,
                Some((branch, true)),
            );
            self.add_affine_row(a.clone(), RowSense::Ge, 0.0, Some((branch, true)));
            self.add_affine_row(
                Affine::variable(z).add(a.clone()),
                RowSense::Eq,
                0.0,
                Some((branch, false)),
            );
            self.add_affine_row(a, RowSense::Le, 0.0, Some((branch, false)));
        }
        Ok(Affine::variable(z))
    }

    fn lower_minmax(&mut self, whole: &Expr, operands: &[Expr], is_max: bool) -> Result<Affine> {
        if operands.is_empty() {
            return Err(Error::EmptyOperation {
                operation: if is_max { "max" } else { "min" },
            });
        }
        if operands.len() == 1 {
            return self.lower_expr(&operands[0]);
        }
        let mut lowered = Vec::with_capacity(operands.len());
        let mut bs = Vec::with_capacity(operands.len());
        for operand in operands {
            lowered.push(self.lower_expr(operand)?);
            bs.push(self.bounds(operand)?);
        }
        let bounds = self.bounds(whole)?;
        let z = self.new_var(
            if bounds.integer {
                VarType::Integer
            } else {
                VarType::Continuous
            },
            bounds.lo,
            bounds.hi,
            if is_max { "max" } else { "min" },
        );
        if self.config.mode == LoweringMode::NativeMinlp {
            let vars = lowered
                .into_iter()
                .zip(bs)
                .map(|(a, b)| self.materialize(a, b, "arg"))
                .collect();
            let name = self.fresh_name("gc", false);
            self.low.general.push(if is_max {
                GeneralConstraint::Max {
                    name,
                    result: z,
                    operands: vars,
                }
            } else {
                GeneralConstraint::Min {
                    name,
                    result: z,
                    operands: vars,
                }
            });
        } else {
            let mut sum = Affine::constant(0.0);
            for a in lowered {
                let choice = self.new_var(VarType::Binary, 0.0, 1.0, "choice");
                sum = sum.add(Affine::variable(choice));
                let diff = Affine::variable(z).sub(a);
                self.add_affine_row(
                    diff.clone(),
                    if is_max { RowSense::Ge } else { RowSense::Le },
                    0.0,
                    None,
                );
                self.add_affine_row(diff, RowSense::Eq, 0.0, Some((choice, true)));
            }
            self.add_affine_row(sum, RowSense::Eq, 1.0, None);
        }
        Ok(Affine::variable(z))
    }

    fn lower_comparison(
        &mut self,
        whole: &Expr,
        op: Comparison,
        lhs: &Expr,
        rhs: &Expr,
    ) -> Result<Affine> {
        if matches!(op, Comparison::DiscreteEq | Comparison::DiscreteNe) {
            let lhs_bounds = self.bounds(lhs)?;
            if !lhs_bounds.integer || !lhs_bounds.lo.is_finite() || !lhs_bounds.hi.is_finite() {
                return Err(Error::NonDiscreteComparisonOperand(lhs.clone()));
            }
            let rhs_bounds = self.bounds(rhs)?;
            if !rhs_bounds.integer || !rhs_bounds.lo.is_finite() || !rhs_bounds.hi.is_finite() {
                return Err(Error::NonDiscreteComparisonOperand(rhs.clone()));
            }

            let d = self.lower_expr(lhs)?.sub(self.lower_expr(rhs)?);
            let equal = self.discrete_equality_binary(d);
            return Ok(if op == Comparison::DiscreteNe {
                Affine::constant(1.0).sub(equal)
            } else {
                equal
            });
        }
        if op == Comparison::Ne {
            let eq_expr = Expr(std::sync::Arc::new(Node::Compare(
                Comparison::Eq,
                lhs.clone(),
                rhs.clone(),
            )));
            return Ok(Affine::constant(1.0).sub(self.lower_expr(&eq_expr)?));
        }
        let d = self.lower_expr(lhs)?.sub(self.lower_expr(rhs)?);
        let db = {
            let a = self.bounds(lhs)?;
            let b = self.bounds(rhs)?;
            combine_add(
                a,
                Bounds {
                    lo: -b.hi,
                    hi: -b.lo,
                    integer: b.integer,
                },
            )
        };
        let tol = self.config.comparison_tolerance;
        if op == Comparison::Eq {
            let abs_bounds = Bounds {
                lo: if db.lo <= 0.0 && db.hi >= 0.0 {
                    0.0
                } else {
                    db.lo.abs().min(db.hi.abs())
                },
                hi: db.lo.abs().max(db.hi.abs()),
                integer: db.integer,
            };
            let abs = if db.lo >= 0.0 {
                d
            } else if db.hi <= 0.0 {
                d.scale(-1.0)
            } else {
                let z = self.new_var(
                    if db.integer {
                        VarType::Integer
                    } else {
                        VarType::Continuous
                    },
                    abs_bounds.lo,
                    abs_bounds.hi,
                    "cmpabs",
                );
                if self.config.mode == LoweringMode::NativeMinlp {
                    let dv = self.materialize(d, db, "arg");
                    let name = self.fresh_name("gc", false);
                    self.low.general.push(GeneralConstraint::Abs {
                        name,
                        result: z,
                        operand: dv,
                    });
                } else {
                    let branch = self.new_var(VarType::Binary, 0.0, 1.0, "branch");
                    self.add_affine_row(
                        Affine::variable(z).sub(d.clone()),
                        RowSense::Eq,
                        0.0,
                        Some((branch, true)),
                    );
                    self.add_affine_row(d.clone(), RowSense::Ge, 0.0, Some((branch, true)));
                    self.add_affine_row(
                        Affine::variable(z).add(d.clone()),
                        RowSense::Eq,
                        0.0,
                        Some((branch, false)),
                    );
                    self.add_affine_row(d, RowSense::Le, 0.0, Some((branch, false)));
                }
                Affine::variable(z)
            };
            return Ok(self.comparison_binary(abs, RowSense::Le, tol));
        }
        let _ = whole;
        Ok(match op {
            Comparison::Le => self.comparison_binary(d, RowSense::Le, tol),
            Comparison::Ge => self.comparison_binary(d, RowSense::Ge, -tol),
            _ => unreachable!(),
        })
    }

    /// Partition the integer difference into exactly one of zero, positive,
    /// and negative. The returned binary selects the zero partition.
    fn discrete_equality_binary(&mut self, difference: Affine) -> Affine {
        let equal = self.new_var(VarType::Binary, 0.0, 1.0, "deq");
        let positive = self.new_var(VarType::Binary, 0.0, 1.0, "dpos");
        let negative = self.new_var(VarType::Binary, 0.0, 1.0, "dneg");

        self.add_affine_row(
            Affine::variable(equal)
                .add(Affine::variable(positive))
                .add(Affine::variable(negative)),
            RowSense::Eq,
            1.0,
            None,
        );
        self.add_affine_row(difference.clone(), RowSense::Eq, 0.0, Some((equal, true)));
        self.add_affine_row(
            difference.clone(),
            RowSense::Ge,
            1.0,
            Some((positive, true)),
        );
        self.add_affine_row(difference, RowSense::Le, -1.0, Some((negative, true)));
        Affine::variable(equal)
    }

    fn comparison_binary(
        &mut self,
        expression: Affine,
        true_sense: RowSense,
        threshold: f64,
    ) -> Affine {
        let b = self.new_var(VarType::Binary, 0.0, 1.0, "cmp");
        self.add_affine_row(expression.clone(), true_sense, threshold, Some((b, true)));
        let false_sense = match true_sense {
            RowSense::Le => RowSense::Ge,
            RowSense::Ge => RowSense::Le,
            RowSense::Eq => unreachable!(),
        };
        self.add_affine_row(expression, false_sense, threshold, Some((b, false)));
        Affine::variable(b)
    }

    fn lower_select(
        &mut self,
        whole: &Expr,
        condition: &Expr,
        yes: &Expr,
        no: &Expr,
    ) -> Result<Affine> {
        let cb = self.bounds(condition)?;
        if !cb.boolean() {
            return Err(Error::NonBooleanCondition(condition.clone()));
        }
        let c = self.lower_expr(condition)?;
        if let Some(value) = c.as_constant() {
            return if value != 0.0 {
                self.lower_expr(yes)
            } else {
                self.lower_expr(no)
            };
        }
        let cv = self.boolean_var(c);
        let a = self.lower_expr(yes)?;
        let b = self.lower_expr(no)?;
        let bounds = self.bounds(whole)?;
        let z = self.new_var(
            if bounds.integer {
                VarType::Integer
            } else {
                VarType::Continuous
            },
            bounds.lo,
            bounds.hi,
            "select",
        );
        self.add_affine_row(
            Affine::variable(z).sub(a),
            RowSense::Eq,
            0.0,
            Some((cv, true)),
        );
        self.add_affine_row(
            Affine::variable(z).sub(b),
            RowSense::Eq,
            0.0,
            Some((cv, false)),
        );
        Ok(Affine::variable(z))
    }

    fn lower_pwl(&mut self, whole: &Expr, x: &Expr, points: &[(f64, f64)]) -> Result<Affine> {
        validate_pwl(points)?;
        let xa = self.lower_expr(x)?;
        let xb = self.bounds(x)?;
        let (x_first, x_last) = (points[0].0, points[points.len() - 1].0);
        if let Some(v) = xa.as_constant() {
            return Ok(Affine::constant(eval_pwl(points, v.clamp(x_first, x_last))));
        }
        let bounds = self.bounds(whole)?;
        if self.config.mode == LoweringMode::NativeMinlp {
            let xv = self.materialize(xa.clone(), xb, "arg");
            if xb.lo < x_first {
                self.add_affine_row(xa.clone(), RowSense::Ge, x_first, None);
            }
            if xb.hi > x_last {
                self.add_affine_row(xa, RowSense::Le, x_last, None);
            }
            let y = self.new_var(VarType::Continuous, bounds.lo, bounds.hi, "pwl");
            let name = self.fresh_name("gc", false);
            self.low.general.push(GeneralConstraint::Pwl {
                name,
                x: xv,
                y,
                points: points.to_vec(),
            });
            return Ok(Affine::variable(y));
        }
        // Convex-combination formulation: one weight per breakpoint and one
        // binary per segment; only the two weights adjacent to the chosen
        // segment may be nonzero.
        let n = points.len();
        let weights: Vec<usize> = (0..n)
            .map(|_| self.new_var(VarType::Continuous, 0.0, 1.0, "pwlw"))
            .collect();
        let segments: Vec<usize> = (0..n - 1)
            .map(|_| self.new_var(VarType::Binary, 0.0, 1.0, "pwls"))
            .collect();
        let sum = |vars: &[usize]| {
            vars.iter()
                .fold(Affine::constant(0.0), |a, &v| a.add(Affine::variable(v)))
        };
        self.add_affine_row(sum(&weights), RowSense::Eq, 1.0, None);
        self.add_affine_row(sum(&segments), RowSense::Eq, 1.0, None);
        for (i, &w) in weights.iter().enumerate() {
            let mut adjacent = Vec::new();
            if i > 0 {
                adjacent.push(segments[i - 1]);
            }
            if i < n - 1 {
                adjacent.push(segments[i]);
            }
            self.add_affine_row(
                Affine::variable(w).sub(sum(&adjacent)),
                RowSense::Le,
                0.0,
                None,
            );
        }
        let mut x_comb = Affine::constant(0.0);
        let mut y_comb = Affine::constant(0.0);
        for (&w, &(px, py)) in weights.iter().zip(points) {
            x_comb = x_comb.add(Affine::variable(w).scale(px));
            y_comb = y_comb.add(Affine::variable(w).scale(py));
        }
        self.add_affine_row(xa.sub(x_comb), RowSense::Eq, 0.0, None);
        let y = self.new_var(VarType::Continuous, bounds.lo, bounds.hi, "pwl");
        self.add_affine_row(Affine::variable(y).sub(y_comb), RowSense::Eq, 0.0, None);
        Ok(Affine::variable(y))
    }

    fn lower_sos(&mut self, kind: SosType, members: &[(crate::Variable, f64)]) -> Result<()> {
        if self.config.mode == LoweringMode::NativeMinlp {
            let name = self.fresh_name("sos", false);
            self.low.sos.push(LowSos {
                name,
                kind,
                members: members.iter().map(|&(v, w)| (v.index(), w)).collect(),
            });
            return Ok(());
        }
        let n = members.len();
        if n == 0 {
            return Ok(());
        }
        for &(v, _) in members {
            let var = &self.low.vars[v.index()];
            if !var.lower.is_finite() || !var.upper.is_finite() {
                return Err(Error::InvalidSos(format!(
                    "MILP lowering requires finite bounds on SOS member `{}`",
                    var.name
                )));
            }
        }
        // SOS1: one binary per member. SOS2: one binary per adjacent pair.
        let slots = match kind {
            SosType::Type1 => n,
            SosType::Type2 => n.saturating_sub(1).max(1),
        };
        let selectors: Vec<usize> = (0..slots)
            .map(|_| self.new_var(VarType::Binary, 0.0, 1.0, "soss"))
            .collect();
        let total = selectors
            .iter()
            .fold(Affine::constant(0.0), |a, &v| a.add(Affine::variable(v)));
        self.add_affine_row(total, RowSense::Le, 1.0, None);
        for (i, &(v, _)) in members.iter().enumerate() {
            let allowed: Vec<usize> = match kind {
                SosType::Type1 => vec![selectors[i]],
                SosType::Type2 if n == 1 => vec![selectors[0]],
                SosType::Type2 => {
                    let mut a = Vec::new();
                    if i > 0 {
                        a.push(selectors[i - 1]);
                    }
                    if i < n - 1 {
                        a.push(selectors[i]);
                    }
                    a
                }
            };
            let (lo, hi) = {
                let var = &self.low.vars[v.index()];
                (var.lower, var.upper)
            };
            let gate = allowed
                .iter()
                .fold(Affine::constant(0.0), |a, &s| a.add(Affine::variable(s)));
            let x = Affine::variable(v.index());
            if hi > 0.0 {
                self.add_affine_row(
                    x.clone().sub(gate.clone().scale(hi)),
                    RowSense::Le,
                    0.0,
                    None,
                );
            }
            if lo < 0.0 {
                self.add_affine_row(x.sub(gate.scale(lo)), RowSense::Ge, 0.0, None);
            }
        }
        Ok(())
    }

    fn boolean_var(&mut self, a: Affine) -> usize {
        if a.constant == 0.0 && a.terms.len() == 1 {
            let (&v, &coefficient) = a.terms.iter().next().unwrap();
            if coefficient == 1.0 && self.low.vars[v].kind == VarType::Binary {
                return v;
            }
        }
        let z = self.new_var(VarType::Binary, 0.0, 1.0, "bool");
        self.add_affine_row(Affine::variable(z).sub(a), RowSense::Eq, 0.0, None);
        z
    }

    fn materialize(&mut self, a: Affine, bounds: Bounds, prefix: &str) -> usize {
        if a.constant == 0.0 && a.terms.len() == 1 {
            let (&v, &c) = a.terms.iter().next().unwrap();
            if c == 1.0 {
                return v;
            }
        }
        let z = self.new_var(
            if bounds.integer {
                VarType::Integer
            } else {
                VarType::Continuous
            },
            bounds.lo,
            bounds.hi,
            prefix,
        );
        self.add_affine_row(Affine::variable(z).sub(a), RowSense::Eq, 0.0, None);
        z
    }

    fn new_var(&mut self, kind: VarType, lower: f64, upper: f64, prefix: &str) -> usize {
        let index = self.low.vars.len();
        let name = self.fresh_name(prefix, true);
        self.low.vars.push(LowVar {
            name,
            kind,
            lower,
            upper,
        });
        index
    }
    fn add_row(
        &mut self,
        expression: Quadratic,
        sense: RowSense,
        rhs: f64,
        indicator: Option<(usize, bool)>,
    ) {
        let name = self.fresh_name("c", false);
        self.add_row_named(name, expression, sense, rhs, indicator);
    }
    fn add_affine_row(
        &mut self,
        expression: Affine,
        sense: RowSense,
        rhs: f64,
        indicator: Option<(usize, bool)>,
    ) {
        let name = self.fresh_name("c", false);
        self.add_affine_row_named(name, expression, sense, rhs, indicator);
    }
    fn add_affine_row_named(
        &mut self,
        name: String,
        expression: Affine,
        sense: RowSense,
        rhs: f64,
        indicator: Option<(usize, bool)>,
    ) {
        self.add_row_named(
            name,
            Quadratic::from_affine(expression),
            sense,
            rhs,
            indicator,
        );
    }
    fn add_row_named(
        &mut self,
        name: String,
        mut expression: Quadratic,
        sense: RowSense,
        rhs: f64,
        indicator: Option<(usize, bool)>,
    ) {
        let adjusted_rhs = rhs - expression.affine.constant;
        expression.affine.constant = 0.0;
        self.low.rows.push(LowRow {
            name,
            expression,
            sense,
            rhs: adjusted_rhs,
            indicator,
        });
    }

    fn try_quadratic(&mut self, expr: &Expr) -> Result<Option<Quadratic>> {
        enum P {
            A(Affine),
            Q(Quadratic),
        }
        fn go(this: &mut Lowerer<'_>, e: &Expr) -> Result<Option<P>> {
            Ok(match e.node() {
                Node::Constant(v) => {
                    finite(*v, "expression constant")?;
                    Some(P::A(Affine::constant(*v)))
                }
                Node::Variable(i) => {
                    if *i >= this.model.vars.len() {
                        return Err(Error::UnknownVariable {
                            index: *i,
                            count: this.model.vars.len(),
                        });
                    }
                    Some(P::A(Affine::variable(*i)))
                }
                Node::Neg(a) => match go(this, a)? {
                    Some(P::A(a)) => Some(P::A(a.scale(-1.0))),
                    Some(P::Q(q)) => Some(P::Q(q.scale(-1.0))),
                    None => None,
                },
                Node::Add(a, b) => match (go(this, a)?, go(this, b)?) {
                    (Some(P::A(a)), Some(P::A(b))) => Some(P::A(a.add(b))),
                    (Some(P::A(a)), Some(P::Q(b))) => Some(P::Q(Quadratic::from_affine(a).add(b))),
                    (Some(P::Q(a)), Some(P::A(b))) => Some(P::Q(a.add(Quadratic::from_affine(b)))),
                    (Some(P::Q(a)), Some(P::Q(b))) => Some(P::Q(a.add(b))),
                    _ => None,
                },
                Node::Mul(a, b) => match (go(this, a)?, go(this, b)?) {
                    (Some(P::A(a)), Some(P::A(b))) => Some(P::Q(Quadratic::product(a, b))),
                    (Some(P::Q(q)), Some(P::A(a))) | (Some(P::A(a)), Some(P::Q(q))) => {
                        a.as_constant().map(|c| P::Q(q.scale(c)))
                    }
                    _ => None,
                },
                _ => None,
            })
        }
        Ok(match go(self, expr)? {
            Some(P::A(a)) => Some(Quadratic::from_affine(a)),
            Some(P::Q(q)) => Some(q),
            None => None,
        })
    }
}

fn validate_pwl(points: &[(f64, f64)]) -> Result<()> {
    if points.len() < 2 {
        return Err(Error::InvalidPwl(
            "at least two breakpoints are required".into(),
        ));
    }
    for &(x, y) in points {
        finite(x, "PWL breakpoint")?;
        finite(y, "PWL breakpoint")?;
    }
    if points.windows(2).any(|w| w[1].0 < w[0].0) {
        return Err(Error::InvalidPwl(
            "breakpoint x values must be non-decreasing".into(),
        ));
    }
    if points[0].0 == points[points.len() - 1].0 {
        return Err(Error::InvalidPwl(
            "breakpoints must span a nonempty range".into(),
        ));
    }
    Ok(())
}

fn eval_pwl(points: &[(f64, f64)], x: f64) -> f64 {
    for w in points.windows(2) {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        if x <= x1 && x1 > x0 {
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
        }
    }
    points[points.len() - 1].1
}

fn finite(value: f64, context: &'static str) -> Result<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(Error::NonFinite { context, value })
    }
}
fn relation_sense(r: Relation) -> RowSense {
    match r {
        Relation::Equal => RowSense::Eq,
        Relation::LessEqual => RowSense::Le,
        Relation::GreaterEqual => RowSense::Ge,
    }
}
fn combine_add(a: Bounds, b: Bounds) -> Bounds {
    Bounds {
        lo: add_bound(a.lo, b.lo, false),
        hi: add_bound(a.hi, b.hi, true),
        integer: a.integer && b.integer,
    }
}
fn add_bound(a: f64, b: f64, upper: bool) -> f64 {
    let value = a + b;
    if value.is_nan() {
        if upper {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    } else {
        value
    }
}
fn combine_mul(a: Bounds, b: Bounds) -> Bounds {
    let products = [
        bound_mul(a.lo, b.lo),
        bound_mul(a.lo, b.hi),
        bound_mul(a.hi, b.lo),
        bound_mul(a.hi, b.hi),
    ];
    if products.iter().any(|x| x.is_nan()) {
        Bounds {
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
            integer: a.integer && b.integer,
        }
    } else {
        Bounds {
            lo: products.into_iter().fold(f64::INFINITY, f64::min),
            hi: products.into_iter().fold(f64::NEG_INFINITY, f64::max),
            integer: a.integer && b.integer,
        }
    }
}
fn bound_mul(a: f64, b: f64) -> f64 {
    if (a == 0.0 && b.is_infinite()) || (b == 0.0 && a.is_infinite()) {
        f64::NAN
    } else {
        a * b
    }
}
