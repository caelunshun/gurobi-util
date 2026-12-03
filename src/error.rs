use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid variable bounds: lower bound {lower} exceeds upper bound {upper}")]
    InvalidBounds { lower: f64, upper: f64 },
    #[error(
        "{kind} name `{name}` is invalid: names must be nonempty, at most 255 bytes, and contain no whitespace"
    )]
    InvalidName { kind: &'static str, name: String },
    #[error("{kind} name `{name}` is reserved")]
    ReservedName { kind: &'static str, name: String },
    #[error("duplicate {kind} name `{name}`")]
    DuplicateName { kind: &'static str, name: String },
    #[error(
        "expression refers to variable index {index}, but the model has only {count} variables"
    )]
    UnknownVariable { index: usize, count: usize },
    #[error("{operation} requires at least one operand")]
    EmptyOperation { operation: &'static str },
    #[error("non-finite numeric value in {context}: {value}")]
    NonFinite { context: &'static str, value: f64 },
    #[error("cannot lower `{expression:?}` to {mode}: {reason}")]
    CannotLower {
        expression: crate::Expr,
        mode: &'static str,
        reason: String,
    },
    #[error("select condition is not provably Boolean: {0:?}")]
    NonBooleanCondition(crate::Expr),
    #[error("discrete comparison operand is not a bounded integer expression: {0:?}")]
    NonDiscreteComparisonOperand(crate::Expr),
    #[error("invalid special ordered set: {0}")]
    InvalidSos(String),
    #[error("invalid piecewise-linear function: {0}")]
    InvalidPwl(String),
    #[error("model has no objective")]
    MissingObjective,
    #[error("failed to write model or solver files: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to create temporary solver directory: {0}")]
    TempDir(std::io::Error),
    #[error("failed to watch for incumbent solutions: {0}")]
    Watch(#[from] notify::Error),
    #[error("live incumbents are not supported for multi-objective models")]
    MultiObjectiveIncumbents,
    #[error("termination rules are not supported for multi-objective models")]
    MultiObjectiveTermination,
    #[error("termination rules are only supported on Unix")]
    TerminationUnsupported,
    #[error("failed to execute `{executable}`: {source}")]
    SolverLaunch {
        executable: PathBuf,
        source: std::io::Error,
    },
    #[error("gurobi_cl exited with status {status:?}\nstdout:\n{stdout}\nstderr:\n{stderr}")]
    SolverProcess {
        status: Option<i32>,
        stdout: String,
        stderr: String,
    },
    #[error("gurobi_cl did not produce a result file\nstdout:\n{stdout}\nstderr:\n{stderr}")]
    MissingResult { stdout: String, stderr: String },
    #[error("invalid Gurobi JSON solution: {0}")]
    InvalidSolution(String),
    #[error("invalid Gurobi parameter name `{0}`")]
    InvalidParameter(String),
}

pub type Result<T> = std::result::Result<T, Error>;
