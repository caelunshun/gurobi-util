use std::{
    collections::HashMap,
    ffi::OsString,
    fmt::Display,
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    sync::Arc,
    thread::{self, JoinHandle},
};

use flume::Receiver;
use tempfile::TempDir;

use crate::{
    Error, Incumbent, LoweringConfig, LoweringMode, Model, ObjectiveId, Result, Variable,
    incumbent::{Monitor, Signal},
    lower::LowModel,
    mps::lower_and_write,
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
        let job = Job::new(model, &self.config)?;
        let output = job.spawn()?.wait_with_output()?;
        job.finish(output)
    }
    /// Starts solving in the background, delivering each incumbent as Gurobi
    /// finds it.
    ///
    /// Gurobi only reports incumbents for models it solves as a MIP; for other
    /// models the channel closes without yielding any. The `SolFiles` parameter
    /// is reserved for this purpose and must not be configured.
    ///
    /// Multi-objective models are not supported.
    pub fn start(&self, model: &Model) -> Result<SolveHandle> {
        if model.objective_count() > 1 {
            return Err(Error::MultiObjectiveIncumbents);
        }
        if let Some((name, _)) = self
            .config
            .parameters
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("SolFiles"))
        {
            return Err(Error::InvalidParameter(name.clone()));
        }
        let mut job = Job::new(model, &self.config)?;
        let monitor = Monitor::new()?;
        let mut sol_files_arg = OsString::from("SolFiles=");
        sol_files_arg.push(monitor.file_prefix());
        job.arguments.push(sol_files_arg);
        let child = job.spawn()?;

        let (sender, incumbents) = flume::unbounded();
        let thread = thread::spawn(move || {
            let signals = monitor.signal_sender();
            let (output, monitored) = thread::scope(|scope| {
                let monitor = scope.spawn(|| monitor.run(&job.low, sender));
                let output = child.wait_with_output();
                let _ = signals.send(Signal::SolverExited);
                (output, monitor.join())
            });
            let mut solution = job.finish(output?)?;
            solution.incumbent_error = match monitored {
                Ok(result) => result.err().map(Arc::new),
                Err(panic) => std::panic::resume_unwind(panic),
            };
            Ok(solution)
        });
        Ok(SolveHandle { incumbents, thread })
    }
}

/// A solve running in the background, created by [`Solver::start`].
///
/// Dropping the handle or its receiver does not stop the solve.
#[derive(Debug)]
pub struct SolveHandle {
    incumbents: Receiver<Incumbent>,
    thread: JoinHandle<Result<Solution>>,
}
impl SolveHandle {
    /// Incumbents in the order they were found. The channel is unbounded and
    /// disconnects when the solver exits.
    pub fn incumbents(&self) -> &Receiver<Incumbent> {
        &self.incumbents
    }
    /// Blocks until the solve finishes. Unread incumbents are discarded unless
    /// the receiver was cloned.
    pub fn wait(self) -> Result<Solution> {
        drop(self.incumbents);
        self.thread
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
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
    objective_bound: Option<f64>,
    objective_values: Vec<f64>,
    values: Vec<Option<f64>>,
    stdout: String,
    stderr: String,
    work_directory: Option<PathBuf>,
    incumbent_error: Option<Arc<Error>>,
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
    /// Best proven bound on the optimal objective value of a single-objective
    /// model: a lower bound when minimizing, and an upper bound when maximizing.
    /// Available whether or not an incumbent was found.
    pub fn objective_bound(&self) -> Option<f64> {
        self.objective_bound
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
    /// The error that cut short incumbent delivery, if any. Such an error does
    /// not affect the solution itself.
    pub fn incumbent_error(&self) -> Option<&Error> {
        self.incumbent_error.as_deref()
    }
}

struct Job {
    config: SolverConfig,
    low: LowModel,
    directory: PathBuf,
    model_path: PathBuf,
    result_path: PathBuf,
    arguments: Vec<OsString>,
    _temporary: Option<TempDir>,
}
impl Job {
    fn new(model: &Model, config: &SolverConfig) -> Result<Self> {
        for (name, _) in &config.parameters {
            if name.is_empty()
                || name == "ResultFile"
                || name.contains('=')
                || name.chars().any(char::is_whitespace)
            {
                return Err(Error::InvalidParameter(name.clone()));
            }
        }
        let (directory, temporary) = if let Some(path) = &config.work_directory {
            std::fs::create_dir_all(path)?;
            (std::fs::canonicalize(path)?, None)
        } else {
            let temporary = tempfile::Builder::new()
                .prefix("gurobi-util-")
                .tempdir()
                .map_err(Error::TempDir)?;
            (temporary.path().to_owned(), Some(temporary))
        };
        let model_path = directory.join("model.mps");
        let result_path = directory.join("solution.json");
        let (mps, low) = lower_and_write(model, &config.lowering)?;
        std::fs::write(&model_path, mps)?;
        let _ = std::fs::remove_file(&result_path);

        let mut arguments = vec![OsString::from("JSONSolDetail=1")];
        for (name, value) in &config.parameters {
            arguments.push(format!("{name}={value}").into());
        }
        Ok(Self {
            config: config.clone(),
            low,
            directory,
            model_path,
            result_path,
            arguments,
            _temporary: temporary,
        })
    }

    fn spawn(&self) -> Result<Child> {
        let mut result_arg = OsString::from("ResultFile=");
        result_arg.push(&self.result_path);
        let mut command = Command::new(&self.config.executable);
        // Gurobi creates gurobi.log in its working directory by default. Keep it
        // with the other per-solve artifacts rather than polluting the caller's cwd.
        command
            .current_dir(&self.directory)
            .args(&self.arguments)
            .arg(result_arg)
            .arg(&self.model_path)
            .stdin(Stdio::null());
        if self.config.forward_output {
            command.stdout(Stdio::inherit()).stderr(Stdio::inherit());
        } else {
            command.stdout(Stdio::piped()).stderr(Stdio::piped());
        }
        command.spawn().map_err(|source| Error::SolverLaunch {
            executable: self.config.executable.clone(),
            source,
        })
    }

    fn finish(self, output: Output) -> Result<Solution> {
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        if !output.status.success() {
            return Err(Error::SolverProcess {
                status: output.status.code(),
                stdout,
                stderr,
            });
        }
        if !self.result_path.exists() {
            return Err(Error::MissingResult { stdout, stderr });
        }
        let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&self.result_path)?)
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
        // Gurobi reports infinity as 1e100.
        let objective_bound = info
            .get("ObjBound")
            .and_then(|v| v.as_f64())
            .filter(|bound| bound.abs() < 1e100);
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
        let values = self.low.vars[..self.low.original_var_count]
            .iter()
            .map(|var| returned.get(var.name.as_str()).copied())
            .collect();
        Ok(Solution {
            status: SolveStatus::from_code(status_code),
            objective,
            objective_bound,
            objective_values,
            values,
            stdout,
            stderr,
            work_directory: self
                .config
                .work_directory
                .is_some()
                .then_some(self.directory),
            incumbent_error: None,
        })
    }
}
