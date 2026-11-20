use crate::{Error, Expr, Result, Variable};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VarType {
    Continuous,
    Integer,
    Binary,
}

#[derive(Clone, Debug)]
pub struct Var {
    pub(crate) kind: VarType,
    pub(crate) lower: f64,
    pub(crate) upper: f64,
    pub(crate) name: Option<String>,
}

impl Var {
    pub fn continuous() -> Self {
        Self::new(VarType::Continuous, 0.0, f64::INFINITY)
    }
    pub fn integer() -> Self {
        Self::new(VarType::Integer, 0.0, f64::INFINITY)
    }
    pub fn binary() -> Self {
        Self::new(VarType::Binary, 0.0, 1.0)
    }
    fn new(kind: VarType, lower: f64, upper: f64) -> Self {
        Self {
            kind,
            lower,
            upper,
            name: None,
        }
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
    pub fn bounds<L: Into<f64>, U: Into<f64>>(mut self, lower: L, upper: U) -> Self {
        self.lower = lower.into();
        self.upper = upper.into();
        self
    }
    pub fn lower_bound<L: Into<f64>>(mut self, lower: L) -> Self {
        self.lower = lower.into();
        self
    }
    pub fn upper_bound<U: Into<f64>>(mut self, upper: U) -> Self {
        self.upper = upper.into();
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relation {
    Equal,
    LessEqual,
    GreaterEqual,
}

#[derive(Clone, Debug)]
pub struct Constraint {
    pub(crate) lhs: Expr,
    pub(crate) relation: Relation,
    pub(crate) rhs: Expr,
    pub(crate) name: Option<String>,
}

impl Constraint {
    pub fn eq<L: Into<Expr>, R: Into<Expr>>(lhs: L, rhs: R) -> Self {
        Self::new(lhs, Relation::Equal, rhs)
    }
    pub fn le<L: Into<Expr>, R: Into<Expr>>(lhs: L, rhs: R) -> Self {
        Self::new(lhs, Relation::LessEqual, rhs)
    }
    pub fn ge<L: Into<Expr>, R: Into<Expr>>(lhs: L, rhs: R) -> Self {
        Self::new(lhs, Relation::GreaterEqual, rhs)
    }
    fn new<L: Into<Expr>, R: Into<Expr>>(lhs: L, relation: Relation, rhs: R) -> Self {
        Self {
            lhs: lhs.into(),
            relation,
            rhs: rhs.into(),
            name: None,
        }
    }
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
}

/// Special ordered set type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SosType {
    /// At most one member is nonzero.
    Type1,
    /// At most two members are nonzero, and they must be adjacent in weight order.
    Type2,
}

#[derive(Clone, Debug)]
pub struct Sos {
    pub(crate) kind: SosType,
    pub(crate) members: Vec<(Variable, f64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SosId(pub(crate) usize);
impl SosId {
    pub fn index(self) -> usize {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectiveSense {
    Minimize,
    Maximize,
}

/// An objective function. A model with several objectives is solved with
/// Gurobi's multi-objective optimization, which requires linear objectives.
///
/// Priority, weight, and tolerances only apply to multi-objective models.
/// By default objectives are prioritized in the order they are added, with
/// the first objective highest. Objectives sharing a priority are blended by
/// weight; the weight's sign is relative to the objective's own sense.
#[derive(Clone, Debug)]
pub struct Objective {
    pub(crate) sense: ObjectiveSense,
    pub(crate) expression: Expr,
    pub(crate) name: Option<String>,
    pub(crate) priority: Option<i32>,
    pub(crate) weight: f64,
    pub(crate) abs_tol: f64,
    pub(crate) rel_tol: f64,
}

impl Objective {
    pub fn new<E: Into<Expr>>(sense: ObjectiveSense, expression: E) -> Self {
        Self {
            sense,
            expression: expression.into(),
            name: None,
            priority: None,
            weight: 1.0,
            abs_tol: 1e-6,
            rel_tol: 0.0,
        }
    }
    pub fn minimize<E: Into<Expr>>(expression: E) -> Self {
        Self::new(ObjectiveSense::Minimize, expression)
    }
    pub fn maximize<E: Into<Expr>>(expression: E) -> Self {
        Self::new(ObjectiveSense::Maximize, expression)
    }
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
    /// Overrides the insertion-order priority. Higher priorities are optimized first.
    pub fn priority(mut self, priority: i32) -> Self {
        self.priority = Some(priority);
        self
    }
    pub fn weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }
    /// Absolute degradation allowed for this objective when optimizing
    /// lower-priority objectives. Gurobi ignores tolerances for continuous models.
    pub fn abs_tol(mut self, tolerance: f64) -> Self {
        self.abs_tol = tolerance;
        self
    }
    /// Relative degradation allowed for this objective when optimizing
    /// lower-priority objectives. Gurobi ignores tolerances for continuous models.
    pub fn rel_tol(mut self, tolerance: f64) -> Self {
        self.rel_tol = tolerance;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ObjectiveId(pub(crate) usize);
impl ObjectiveId {
    pub fn index(self) -> usize {
        self.0
    }
}

/// Row name used for an unnamed objective, which constraints may not use.
pub(crate) const RESERVED_OBJECTIVE_NAME: &str = "OBJ";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConstraintId(pub(crate) usize);
impl ConstraintId {
    pub fn index(self) -> usize {
        self.0
    }
}

#[derive(Clone, Debug)]
pub struct Model {
    pub(crate) name: Option<String>,
    pub(crate) vars: Vec<Var>,
    pub(crate) constraints: Vec<Constraint>,
    pub(crate) sos: Vec<Sos>,
    pub(crate) objectives: Vec<Objective>,
}

impl Default for Model {
    fn default() -> Self {
        Self::unnamed()
    }
}

impl Model {
    pub fn unnamed() -> Self {
        Self {
            name: None,
            vars: vec![],
            constraints: vec![],
            sos: vec![],
            objectives: vec![],
        }
    }
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: Some(name.into()),
            ..Self::unnamed()
        }
    }

    pub fn add_var(&mut self, var: Var) -> Result<Variable> {
        validate_optional_name("variable", var.name.as_deref())?;
        if var.lower.is_nan()
            || var.upper.is_nan()
            || var.lower == f64::INFINITY
            || var.upper == f64::NEG_INFINITY
            || var.lower > var.upper
        {
            return Err(Error::InvalidBounds {
                lower: var.lower,
                upper: var.upper,
            });
        }
        if var.kind == VarType::Binary && (var.lower < 0.0 || var.upper > 1.0) {
            return Err(Error::InvalidBounds {
                lower: var.lower,
                upper: var.upper,
            });
        }
        if let Some(name) = &var.name
            && self.vars.iter().any(|v| v.name.as_ref() == Some(name))
        {
            return Err(Error::DuplicateName {
                kind: "variable",
                name: name.clone(),
            });
        }
        let id = Variable(self.vars.len());
        self.vars.push(var);
        Ok(id)
    }

    pub fn add_constraint(&mut self, constraint: Constraint) -> Result<ConstraintId> {
        validate_optional_name("constraint", constraint.name.as_deref())?;
        if constraint.name.as_deref() == Some(RESERVED_OBJECTIVE_NAME) {
            return Err(Error::ReservedName {
                kind: "constraint",
                name: RESERVED_OBJECTIVE_NAME.into(),
            });
        }
        if let Some(name) = &constraint.name
            && self.row_name_taken(name)
        {
            return Err(Error::DuplicateName {
                kind: "constraint",
                name: name.clone(),
            });
        }
        let id = ConstraintId(self.constraints.len());
        self.constraints.push(constraint);
        Ok(id)
    }

    pub fn add_eq<L: Into<Expr>, R: Into<Expr>>(&mut self, lhs: L, rhs: R) -> Result<ConstraintId> {
        self.add_constraint(Constraint::eq(lhs, rhs))
    }
    pub fn add_le<L: Into<Expr>, R: Into<Expr>>(&mut self, lhs: L, rhs: R) -> Result<ConstraintId> {
        self.add_constraint(Constraint::le(lhs, rhs))
    }
    pub fn add_ge<L: Into<Expr>, R: Into<Expr>>(&mut self, lhs: L, rhs: R) -> Result<ConstraintId> {
        self.add_constraint(Constraint::ge(lhs, rhs))
    }
    pub fn enforce<E: Into<Expr>>(&mut self, predicate: E) -> Result<ConstraintId> {
        self.add_constraint(Constraint::eq(predicate, 1.0))
    }

    /// Adds a special ordered set. Members are ordered by their weights, which
    /// must be finite and distinct.
    ///
    /// Native lowering emits a Gurobi SOS constraint. MILP lowering uses
    /// binary indicators and requires finite member bounds.
    pub fn add_sos<I>(&mut self, kind: SosType, members: I) -> Result<SosId>
    where
        I: IntoIterator<Item = (Variable, f64)>,
    {
        let mut members: Vec<(Variable, f64)> = members.into_iter().collect();
        for &(v, w) in &members {
            if v.0 >= self.vars.len() {
                return Err(Error::UnknownVariable {
                    index: v.0,
                    count: self.vars.len(),
                });
            }
            if !w.is_finite() {
                return Err(Error::NonFinite {
                    context: "SOS weight",
                    value: w,
                });
            }
        }
        members.sort_by(|a, b| a.1.total_cmp(&b.1));
        if members.windows(2).any(|w| w[0].1 == w[1].1) {
            return Err(Error::InvalidSos("SOS weights must be distinct".into()));
        }
        let id = SosId(self.sos.len());
        self.sos.push(Sos { kind, members });
        Ok(id)
    }

    pub fn sos_count(&self) -> usize {
        self.sos.len()
    }

    /// Replaces all objectives with a single objective.
    pub fn set_objective<E: Into<Expr>>(
        &mut self,
        sense: ObjectiveSense,
        expression: E,
    ) -> Result<()> {
        self.objectives = vec![Objective::new(sense, expression)];
        Ok(())
    }
    pub fn minimize<E: Into<Expr>>(&mut self, expression: E) -> Result<()> {
        self.set_objective(ObjectiveSense::Minimize, expression)
    }
    pub fn maximize<E: Into<Expr>>(&mut self, expression: E) -> Result<()> {
        self.set_objective(ObjectiveSense::Maximize, expression)
    }

    /// Adds an objective. Objective and constraint names share one namespace.
    pub fn add_objective(&mut self, objective: Objective) -> Result<ObjectiveId> {
        validate_optional_name("objective", objective.name.as_deref())?;
        if let Some(name) = &objective.name
            && self.row_name_taken(name)
        {
            return Err(Error::DuplicateName {
                kind: "objective",
                name: name.clone(),
            });
        }
        if !objective.weight.is_finite() {
            return Err(Error::NonFinite {
                context: "objective weight",
                value: objective.weight,
            });
        }
        for value in [objective.abs_tol, objective.rel_tol] {
            if !value.is_finite() || value < 0.0 {
                return Err(Error::NonFinite {
                    context: "objective tolerance (which must also be non-negative)",
                    value,
                });
            }
        }
        let id = ObjectiveId(self.objectives.len());
        self.objectives.push(objective);
        Ok(id)
    }

    fn row_name_taken(&self, name: &str) -> bool {
        self.constraints
            .iter()
            .any(|c| c.name.as_deref() == Some(name))
            || self
                .objectives
                .iter()
                .any(|o| o.name.as_deref() == Some(name))
    }

    pub fn variable_count(&self) -> usize {
        self.vars.len()
    }
    pub fn constraint_count(&self) -> usize {
        self.constraints.len()
    }
    pub fn objective_count(&self) -> usize {
        self.objectives.len()
    }
}

pub(crate) fn validate_optional_name(kind: &'static str, name: Option<&str>) -> Result<()> {
    if let Some(name) = name
        && (name.is_empty() || name.len() > 255 || name.chars().any(char::is_whitespace))
    {
        return Err(Error::InvalidName {
            kind,
            name: name.to_owned(),
        });
    }
    Ok(())
}
