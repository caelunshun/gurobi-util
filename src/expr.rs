use std::{
    fmt,
    ops::{Add, BitAnd, BitOr, BitXor, Mul, Neg, Sub},
    sync::Arc,
};

/// The internal, zero-based index of a model variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Variable(pub(crate) usize);

impl Variable {
    pub fn index(self) -> usize {
        self.0
    }

    pub fn abs(self) -> Expr {
        Expr::from(self).abs()
    }
    pub fn eq<E: Into<Expr>>(self, rhs: E) -> Expr {
        Expr::from(self).eq(rhs)
    }
    pub fn ne<E: Into<Expr>>(self, rhs: E) -> Expr {
        Expr::from(self).ne(rhs)
    }
    /// Tests exact equality of bounded integer expressions.
    pub fn discrete_eq<E: Into<Expr>>(self, rhs: E) -> Expr {
        Expr::from(self).discrete_eq(rhs)
    }
    /// Tests exact inequality of bounded integer expressions.
    pub fn discrete_ne<E: Into<Expr>>(self, rhs: E) -> Expr {
        Expr::from(self).discrete_ne(rhs)
    }
    pub fn le<E: Into<Expr>>(self, rhs: E) -> Expr {
        Expr::from(self).le(rhs)
    }
    pub fn ge<E: Into<Expr>>(self, rhs: E) -> Expr {
        Expr::from(self).ge(rhs)
    }
    pub fn select<A: Into<Expr>, B: Into<Expr>>(self, a: A, b: B) -> Expr {
        Expr::from(self).select(a, b)
    }
    pub fn pwl<I: IntoIterator<Item = (f64, f64)>>(self, points: I) -> Expr {
        Expr::pwl(self, points)
    }
}

/// A cheap-to-clone high-level expression DAG.
#[derive(Clone)]
pub struct Expr(pub(crate) Arc<Node>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Comparison {
    Eq,
    Ne,
    DiscreteEq,
    DiscreteNe,
    Le,
    Ge,
}

#[derive(Clone)]
pub(crate) enum Node {
    Constant(f64),
    Variable(usize),
    Add(Expr, Expr),
    Neg(Expr),
    Mul(Expr, Expr),
    Abs(Expr),
    Min(Vec<Expr>),
    Max(Vec<Expr>),
    Compare(Comparison, Expr, Expr),
    Select(Expr, Expr, Expr),
    Pwl(Expr, Arc<[(f64, f64)]>),
}

impl Expr {
    pub fn constant(value: f64) -> Self {
        Self(Arc::new(Node::Constant(value)))
    }
    pub(crate) fn node(&self) -> &Node {
        &self.0
    }

    pub fn abs(self) -> Self {
        Self(Arc::new(Node::Abs(self)))
    }

    pub fn min<I, E>(expressions: I) -> Self
    where
        I: IntoIterator<Item = E>,
        E: Into<Expr>,
    {
        Self(Arc::new(Node::Min(
            expressions.into_iter().map(Into::into).collect(),
        )))
    }

    pub fn max<I, E>(expressions: I) -> Self
    where
        I: IntoIterator<Item = E>,
        E: Into<Expr>,
    {
        Self(Arc::new(Node::Max(
            expressions.into_iter().map(Into::into).collect(),
        )))
    }

    pub fn eq<E: Into<Expr>>(self, rhs: E) -> Self {
        Self(Arc::new(Node::Compare(Comparison::Eq, self, rhs.into())))
    }
    pub fn ne<E: Into<Expr>>(self, rhs: E) -> Self {
        Self(Arc::new(Node::Compare(Comparison::Ne, self, rhs.into())))
    }

    /// Returns a zero/one expression that is one exactly when two bounded
    /// integer expressions are equal.
    ///
    /// Unlike [`Expr::eq`], this comparison has no tolerance. Lowering fails
    /// if either operand is not provably integer or does not have finite lower
    /// and upper bounds.
    pub fn discrete_eq<E: Into<Expr>>(self, rhs: E) -> Self {
        Self(Arc::new(Node::Compare(
            Comparison::DiscreteEq,
            self,
            rhs.into(),
        )))
    }

    /// Returns a zero/one expression that is one exactly when two bounded
    /// integer expressions are unequal.
    ///
    /// Lowering has the same operand requirements as [`Expr::discrete_eq`].
    pub fn discrete_ne<E: Into<Expr>>(self, rhs: E) -> Self {
        Self(Arc::new(Node::Compare(
            Comparison::DiscreteNe,
            self,
            rhs.into(),
        )))
    }

    pub fn le<E: Into<Expr>>(self, rhs: E) -> Self {
        Self(Arc::new(Node::Compare(Comparison::Le, self, rhs.into())))
    }
    pub fn ge<E: Into<Expr>>(self, rhs: E) -> Self {
        Self(Arc::new(Node::Compare(Comparison::Ge, self, rhs.into())))
    }

    /// Selects `if_nonzero` when `condition` is one and `otherwise` when it is zero.
    /// Lowering requires `condition` to be provably Boolean.
    pub fn select<A: Into<Expr>, B: Into<Expr>>(self, if_nonzero: A, otherwise: B) -> Self {
        Self(Arc::new(Node::Select(
            self,
            if_nonzero.into(),
            otherwise.into(),
        )))
    }

    /// Univariate piecewise-linear function of `x` through `points`, given as
    /// `(x, y)` pairs with non-decreasing `x`. Repeating an `x` value encodes a
    /// jump. Lowering restricts `x` to the first/last breakpoint.
    pub fn pwl<E, I>(x: E, points: I) -> Self
    where
        E: Into<Expr>,
        I: IntoIterator<Item = (f64, f64)>,
    {
        Self(Arc::new(Node::Pwl(x.into(), points.into_iter().collect())))
    }

    pub fn logical_not(self) -> Self {
        1.0 - self
    }

    /// Logical conjunction of two zero/one expressions.
    pub fn and<E: Into<Expr>>(self, rhs: E) -> Self {
        Expr::min([self, rhs.into()])
    }

    /// Logical disjunction of two zero/one expressions.
    pub fn or<E: Into<Expr>>(self, rhs: E) -> Self {
        Expr::max([self, rhs.into()])
    }

    /// Logical exclusive disjunction of two zero/one expressions.
    pub fn xor<E: Into<Expr>>(self, rhs: E) -> Self {
        self.ne(rhs)
    }

    pub fn all<I, E>(expressions: I) -> Self
    where
        I: IntoIterator<Item = E>,
        E: Into<Expr>,
    {
        Expr::min(expressions)
    }

    pub fn any<I, E>(expressions: I) -> Self
    where
        I: IntoIterator<Item = E>,
        E: Into<Expr>,
    {
        Expr::max(expressions)
    }

    pub(crate) fn ptr(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }
}

impl fmt::Debug for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn node(e: &Expr, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match e.node() {
                Node::Constant(v) => write!(f, "{v:?}"),
                Node::Variable(i) => write!(f, "v{i}"),
                Node::Add(a, b) => {
                    write!(f, "(")?;
                    node(a, f)?;
                    write!(f, " + ")?;
                    node(b, f)?;
                    write!(f, ")")
                }
                Node::Neg(a) => {
                    write!(f, "(-")?;
                    node(a, f)?;
                    write!(f, ")")
                }
                Node::Mul(a, b) => {
                    write!(f, "(")?;
                    node(a, f)?;
                    write!(f, " * ")?;
                    node(b, f)?;
                    write!(f, ")")
                }
                Node::Abs(a) => {
                    write!(f, "abs(")?;
                    node(a, f)?;
                    write!(f, ")")
                }
                Node::Min(xs) | Node::Max(xs) => {
                    let label = if matches!(e.node(), Node::Min(_)) {
                        "min"
                    } else {
                        "max"
                    };
                    write!(f, "{label}(")?;
                    for (i, x) in xs.iter().enumerate() {
                        if i > 0 {
                            write!(f, ", ")?;
                        }
                        node(x, f)?;
                    }
                    write!(f, ")")
                }
                Node::Compare(op, a, b) => {
                    write!(f, "{op:?}(")?;
                    node(a, f)?;
                    write!(f, ", ")?;
                    node(b, f)?;
                    write!(f, ")")
                }
                Node::Pwl(x, points) => {
                    write!(f, "pwl(")?;
                    node(x, f)?;
                    for (px, py) in points.iter() {
                        write!(f, ", ({px:?}, {py:?})")?;
                    }
                    write!(f, ")")
                }
                Node::Select(c, a, b) => {
                    write!(f, "select(")?;
                    node(c, f)?;
                    write!(f, ", ")?;
                    node(a, f)?;
                    write!(f, ", ")?;
                    node(b, f)?;
                    write!(f, ")")
                }
            }
        }
        node(self, f)
    }
}

impl From<Variable> for Expr {
    fn from(v: Variable) -> Self {
        Self(Arc::new(Node::Variable(v.0)))
    }
}
impl From<&Variable> for Expr {
    fn from(v: &Variable) -> Self {
        (*v).into()
    }
}
impl From<&Expr> for Expr {
    fn from(v: &Expr) -> Self {
        v.clone()
    }
}

macro_rules! from_number {
    ($($t:ty),* $(,)?) => {$(
        impl From<$t> for Expr { fn from(v: $t) -> Self { Expr::constant(v as f64) } }
    )*};
}
from_number!(f64, f32, i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);

impl<T: Into<Expr>> Add<T> for Expr {
    type Output = Expr;
    fn add(self, rhs: T) -> Expr {
        Expr(Arc::new(Node::Add(self, rhs.into())))
    }
}
impl<T: Into<Expr>> Sub<T> for Expr {
    type Output = Expr;
    fn sub(self, rhs: T) -> Expr {
        self + (-rhs.into())
    }
}
impl<T: Into<Expr>> Mul<T> for Expr {
    type Output = Expr;
    fn mul(self, rhs: T) -> Expr {
        Expr(Arc::new(Node::Mul(self, rhs.into())))
    }
}
impl Neg for Expr {
    type Output = Expr;
    fn neg(self) -> Expr {
        Expr(Arc::new(Node::Neg(self)))
    }
}
impl std::ops::Not for Expr {
    type Output = Expr;
    fn not(self) -> Expr {
        self.logical_not()
    }
}
impl<T: Into<Expr>> BitAnd<T> for Expr {
    type Output = Expr;
    fn bitand(self, rhs: T) -> Expr {
        self.and(rhs)
    }
}
impl<T: Into<Expr>> BitOr<T> for Expr {
    type Output = Expr;
    fn bitor(self, rhs: T) -> Expr {
        self.or(rhs)
    }
}
impl<T: Into<Expr>> BitXor<T> for Expr {
    type Output = Expr;
    fn bitxor(self, rhs: T) -> Expr {
        self.xor(rhs)
    }
}
impl<T: Into<Expr>> Add<T> for Variable {
    type Output = Expr;
    fn add(self, rhs: T) -> Expr {
        Expr::from(self) + rhs
    }
}
impl<T: Into<Expr>> Sub<T> for Variable {
    type Output = Expr;
    fn sub(self, rhs: T) -> Expr {
        Expr::from(self) - rhs
    }
}
impl<T: Into<Expr>> Mul<T> for Variable {
    type Output = Expr;
    fn mul(self, rhs: T) -> Expr {
        Expr::from(self) * rhs
    }
}
impl Neg for Variable {
    type Output = Expr;
    fn neg(self) -> Expr {
        -Expr::from(self)
    }
}

macro_rules! lhs_number_ops {
    ($($t:ty),* $(,)?) => {$(
        impl Add<Expr> for $t { type Output = Expr; fn add(self, rhs: Expr) -> Expr { Expr::from(self) + rhs } }
        impl Add<Variable> for $t { type Output = Expr; fn add(self, rhs: Variable) -> Expr { Expr::from(self) + rhs } }
        impl Sub<Expr> for $t { type Output = Expr; fn sub(self, rhs: Expr) -> Expr { Expr::from(self) - rhs } }
        impl Sub<Variable> for $t { type Output = Expr; fn sub(self, rhs: Variable) -> Expr { Expr::from(self) - rhs } }
        impl Mul<Expr> for $t { type Output = Expr; fn mul(self, rhs: Expr) -> Expr { Expr::from(self) * rhs } }
        impl Mul<Variable> for $t { type Output = Expr; fn mul(self, rhs: Variable) -> Expr { Expr::from(self) * rhs } }
    )*};
}
lhs_number_ops!(f64, f32, i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);
