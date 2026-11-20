use std::{
    collections::HashMap,
    ffi::OsString,
    fmt::Display,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use crate::{
    Error, LoweringConfig, LoweringMode, Model, ObjectiveId, Result, Variable, mps::lower_and_write,
};

#[derive(Clone, Debug)]
pub struct SolverConfig {
    pub executable: PathBuf,
    pub lowering: LoweringConfig,
    pub parameters: Vec<(String, String)>,
    pub work_directory: Option<PathBuf>,
    /// Forward `gurobi_cl`'s output directly to this process's stdout and stderr.
    ///
    /// When enabled, [`Solution::stdout`] and [`Solution::stderr`] are empty,
    /// as the child process's output is not captured.
    pub forward_output: bool,
}
impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            executable: PathBuf::from("gurobi_cl"),
            lowering: LoweringConfig::default(),
            parameters: vec![],
            work_directory: None,
            forward_output: false,
        }
    }
}
impl SolverConfig {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn gurobi_cl(mut self, path: impl Into<PathBuf>) -> Self {
        self.executable = path.into();
        self
    }
    pub fn lowering_mode(mut self, mode: LoweringMode) -> Self {
        self.lowering.mode = mode;
        self
    }
    pub fn comparison_tolerance(mut self, value: f64) -> Self {
        self.lowering.comparison_tolerance = value;
        self
    }
    pub fn parameter(mut self, name: impl Into<String>, value: impl Display) -> Self {
        self.parameters.push((name.into(), value.to_string()));
        self
    }
    pub fn time_limit_secs(self, seconds: f64) -> Self {
        self.parameter("TimeLimit", seconds)
    }
    pub fn mip_gap(self, gap: f64) -> Self {
        self.parameter("MIPGap", gap)
    }
    pub fn threads(self, threads: usize) -> Self {
        self.parameter("Threads", threads)
    }
    pub fn seed(self, seed: u32) -> Self {
        self.parameter("Seed", seed)
    }
    /// Use this directory for generated files instead of an automatically
    /// deleted temporary directory. Useful for inspecting the exact MPS.
    pub fn work_directory(mut self, path: impl Into<PathBuf>) -> Self {
        self.work_directory = Some(path.into());
        self
    }
    /// Configure whether `gurobi_cl`'s stdout and stderr are forwarded to the
    /// host process. Output is captured in the returned solution by default.
    pub fn forward_output(mut self, forward: bool) -> Self {
        self.forward_output = forward;
        self
    }
}

#[derive(Clone, Debug, Default)]
pub struct Solver {
    config: SolverConfig,
}
impl Solver {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn config(mut self, config: SolverConfig) -> Self {
        self.config = config;
        self
    }
    pub fn solve(&self, model: &Model) -> Result<Solution> {
        solve(model, &self.config)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveStatus {
    Loaded,
    Optimal,
    Infeasible,
    InfeasibleOrUnbounded,
    Unbounded,
    Cutoff,
    IterationLimit,
    NodeLimit,
    TimeLimit,
    SolutionLimit,
    Interrupted,
    Numeric,
    Suboptimal,
    InProgress,
    UserObjectiveLimit,
    WorkLimit,
    MemoryLimit,
    Unknown(i64),
}
impl SolveStatus {
    fn from_code(code: i64) -> Self {
        match code {
            1 => Self::Loaded,
            2 => Self::Optimal,
            3 => Self::Infeasible,
            4 => Self::InfeasibleOrUnbounded,
            5 => Self::Unbounded,
            6 => Self::Cutoff,
            7 => Self::IterationLimit,
            8 => Self::NodeLimit,
            9 => Self::TimeLimit,
            10 => Self::SolutionLimit,
            11 => Self::Interrupted,
            12 => Self::Numeric,
            13 => Self::Suboptimal,
            14 => Self::InProgress,
            15 => Self::UserObjectiveLimit,
            16 => Self::WorkLimit,
            17 => Self::MemoryLimit,
            value => Self::Unknown(value),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Solution {
    status: SolveStatus,
    objective: Option<f64>,
    objective_values: Vec<f64>,
    values: Vec<Option<f64>>,
    stdout: String,
    stderr: String,
    work_directory: Option<PathBuf>,
}
impl Solution {
    pub fn status(&self) -> SolveStatus {
        self.status
    }
    /// Objective value of a single-objective model. Gurobi reports no
    /// combined value for multi-objective models; use [`Self::objective_value_of`].
    pub fn objective_value(&self) -> Option<f64> {
        self.objective
    }
    /// Value of one objective, in its own unweighted terms.
    pub fn objective_value_of(&self, objective: ObjectiveId) -> Option<f64> {
        self.objective_values.get(objective.index()).copied()
    }
    pub fn has_incumbent(&self) -> bool {
        self.values.iter().any(Option::is_some)
    }
    pub fn value(&self, variable: Variable) -> Result<f64> {
        self.values
            .get(variable.index())
            .and_then(|v| *v)
            .ok_or_else(|| {
                Error::InvalidSolution(format!(
                    "no value was returned for variable index {}",
                    variable.index()
                ))
            })
    }
    pub fn stdout(&self) -> &str {
        &self.stdout
    }
    pub fn stderr(&self) -> &str {
        &self.stderr
    }
    pub fn work_directory(&self) -> Option<&Path> {
        self.work_directory.as_deref()
    }
}

fn solve(model: &Model, config: &SolverConfig) -> Result<Solution> {
    for (name, _) in &config.parameters {
        if name.is_empty()
            || name == "ResultFile"
            || name.contains('=')
            || name.chars().any(char::is_whitespace)
        {
            return Err(Error::InvalidParameter(name.clone()));
        }
    }
    let temporary;
    let directory = if let Some(path) = &config.work_directory {
        std::fs::create_dir_all(path)?;
        std::fs::canonicalize(path)?
    } else {
        temporary = tempfile::Builder::new()
            .prefix("gurobi-util-")
            .tempdir()
            .map_err(Error::TempDir)?;
        temporary.path().to_owned()
    };
    let model_path = directory.join("model.mps");
    let result_path = directory.join("solution.json");
    let (mps, names) = lower_and_write(model, &config.lowering)?;
    std::fs::write(&model_path, mps)?;
    let _ = std::fs::remove_file(&result_path);

    let mut command = Command::new(&config.executable);
    // Gurobi creates gurobi.log in its working directory by default. Keep it
    // with the other per-solve artifacts rather than polluting the caller's cwd.
    command.current_dir(&directory).arg("JSONSolDetail=1");
    for (name, value) in &config.parameters {
        command.arg(format!("{name}={value}"));
    }
    let mut result_arg = OsString::from("ResultFile=");
    result_arg.push(&result_path);
    command.arg(result_arg).arg(&model_path);
    if config.forward_output {
        command.stdout(Stdio::inherit()).stderr(Stdio::inherit());
    }
    let output = command.output().map_err(|source| Error::SolverLaunch {
        executable: config.executable.clone(),
        source,
    })?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    if !output.status.success() {
        return Err(Error::SolverProcess {
            status: output.status.code(),
            stdout,
            stderr,
        });
    }
    if !result_path.exists() {
        return Err(Error::MissingResult { stdout, stderr });
    }
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&result_path)?)
        .map_err(|e| Error::InvalidSolution(e.to_string()))?;
    let info = json
        .get("SolutionInfo")
        .and_then(|v| v.as_object())
        .ok_or_else(|| Error::InvalidSolution("missing SolutionInfo object".into()))?;
    let status_code = info
        .get("Status")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| Error::InvalidSolution("missing numeric SolutionInfo.Status".into()))?;
    let objective = info.get("ObjVal").and_then(|v| v.as_f64());
    let objective_values = match info.get("ObjNVal").and_then(|v| v.as_array()) {
        Some(values) => values
            .iter()
            .map(|v| {
                v.as_f64()
                    .ok_or_else(|| Error::InvalidSolution("non-numeric ObjNVal entry".into()))
            })
            .collect::<Result<_>>()?,
        None => objective.into_iter().collect(),
    };
    let returned: HashMap<&str, f64> = json
        .get("Vars")
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
        .filter_map(|v| Some((v.get("VarName")?.as_str()?, v.get("X")?.as_f64()?)))
        .collect();
    let values = names
        .iter()
        .map(|name| returned.get(name.as_str()).copied())
        .collect();
    Ok(Solution {
        status: SolveStatus::from_code(status_code),
        objective,
        objective_values,
        values,
        stdout,
        stderr,
        work_directory: config.work_directory.as_ref().map(|_| directory),
    })
}
