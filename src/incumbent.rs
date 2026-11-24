use std::{
    collections::HashMap,
    io::ErrorKind,
    path::{Path, PathBuf},
};

use flume::{Receiver, Sender};
use notify::{RecommendedWatcher, RecursiveMode, Watcher};
use tempfile::TempDir;

use crate::{Error, ObjectiveSense, Result, Variable, lower::LowModel};

/// A solution reported while a solve is still running. Each incumbent strictly
/// improves on the last.
#[derive(Clone, Debug)]
pub struct Incumbent {
    objective: f64,
    values: Vec<f64>,
}
impl Incumbent {
    pub fn objective_value(&self) -> f64 {
        self.objective
    }
    pub fn value(&self, variable: Variable) -> Result<f64> {
        self.values.get(variable.index()).copied().ok_or_else(|| {
            Error::InvalidSolution(format!(
                "no value was returned for variable index {}",
                variable.index()
            ))
        })
    }
}

pub(crate) enum Signal {
    FilesChanged,
    SolverExited,
}

/// Watches a temporary directory for the files written by Gurobi's `SolFiles`
/// parameter.
pub(crate) struct Monitor {
    directory: TempDir,
    _watcher: RecommendedWatcher,
    signals: Receiver<Signal>,
    signal_sender: Sender<Signal>,
}
impl Monitor {
    pub fn new() -> Result<Self> {
        let directory = tempfile::Builder::new()
            .prefix("gurobi-util-incumbents-")
            .tempdir()
            .map_err(Error::TempDir)?;
        let (signal_sender, signals) = flume::unbounded();
        let sender = signal_sender.clone();
        // Event contents are irrelevant: every event, including an error or an
        // overflow notice, just triggers a scan for the next solution file.
        let mut watcher = notify::recommended_watcher(move |_| {
            let _ = sender.send(Signal::FilesChanged);
        })?;
        watcher.watch(directory.path(), RecursiveMode::NonRecursive)?;
        Ok(Self {
            directory,
            _watcher: watcher,
            signals,
            signal_sender,
        })
    }

    /// Value for the `SolFiles` parameter.
    pub fn file_prefix(&self) -> PathBuf {
        self.directory.path().join("incumbent")
    }

    pub fn signal_sender(&self) -> Sender<Signal> {
        self.signal_sender.clone()
    }

    /// Sends incumbents in the order they were found until the solver exits or
    /// the receiver is dropped.
    pub fn run(&self, low: &LowModel, incumbents: Sender<Incumbent>) -> Result<()> {
        let parser = Parser::new(low);
        let mut next = 0;
        let mut best = None;
        loop {
            let mut exited = matches!(self.signals.recv(), Ok(Signal::SolverExited) | Err(_));
            exited |= self
                .signals
                .try_iter()
                .any(|s| matches!(s, Signal::SolverExited));
            loop {
                let path = solution_path(self.directory.path(), next);
                let text = match std::fs::read_to_string(&path) {
                    Ok(text) => text,
                    Err(e) if e.kind() == ErrorKind::NotFound => break,
                    Err(e) => return Err(e.into()),
                };
                let Some(incumbent) = parser.parse(&text)? else {
                    if exited {
                        return Err(Error::InvalidSolution(format!(
                            "incumbent file {next} is incomplete"
                        )));
                    }
                    break;
                };
                // Gurobi also writes non-improving solutions it adds to its pool.
                let improves = best.is_none_or(|best| match low.sense {
                    ObjectiveSense::Minimize => incumbent.objective < best,
                    ObjectiveSense::Maximize => incumbent.objective > best,
                });
                if improves {
                    best = Some(incumbent.objective);
                    if incumbents.send(incumbent).is_err() {
                        return Ok(());
                    }
                }
                let _ = std::fs::remove_file(&path);
                next += 1;
            }
            if exited {
                return Ok(());
            }
        }
    }
}

fn solution_path(directory: &Path, index: usize) -> PathBuf {
    directory.join(format!("incumbent_{index}.sol"))
}

struct Parser<'a> {
    low: &'a LowModel,
    indices: HashMap<&'a str, usize>,
}
impl<'a> Parser<'a> {
    fn new(low: &'a LowModel) -> Self {
        let indices = low
            .vars
            .iter()
            .enumerate()
            .map(|(i, v)| (v.name.as_str(), i))
            .collect();
        Self { low, indices }
    }

    /// Returns `None` if the file has not been fully written yet.
    fn parse(&self, text: &str) -> Result<Option<Incumbent>> {
        if !text.ends_with('\n') {
            return Ok(None);
        }
        let invalid = |line: &str| Error::InvalidSolution(format!("bad incumbent line `{line}`"));
        let mut objective = None;
        let mut values = vec![None; self.low.vars.len()];
        for line in text.lines() {
            if let Some(value) = line.strip_prefix("# Objective value = ") {
                objective = Some(value.trim().parse().map_err(|_| invalid(line))?);
                continue;
            }
            if line.is_empty() || line.starts_with("# Solution for model") {
                continue;
            }
            let (name, value) = line.split_once(' ').ok_or_else(|| invalid(line))?;
            let index = *self.indices.get(name).ok_or_else(|| invalid(line))?;
            values[index] = Some(value.trim().parse().map_err(|_| invalid(line))?);
        }
        let values = values.into_iter().collect::<Option<Vec<f64>>>();
        let (Some(objective), Some(mut values)) = (objective, values) else {
            return Ok(None);
        };
        values.truncate(self.low.original_var_count);
        Ok(Some(Incumbent { objective, values }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LoweringConfig, Model, Var, lower::lower};

    fn model() -> (LowModel, Variable, Variable) {
        let mut model = Model::unnamed();
        let x = model
            .add_var(Var::integer().with_name("#").bounds(0.0, 9.0))
            .unwrap();
        let y = model
            .add_var(Var::continuous().with_name("y").bounds(0.0, 9.0))
            .unwrap();
        model.minimize(x + y).unwrap();
        let low = lower(&model, &LoweringConfig::default()).unwrap();
        (low, x, y)
    }

    #[test]
    fn parses_complete_files() {
        let (low, x, y) = model();
        let text = "# Solution for model OBJ\n# Objective value = 3.5\n# 2\ny 1.5e+00\n";
        let incumbent = Parser::new(&low).parse(text).unwrap().unwrap();
        assert_eq!(incumbent.objective_value(), 3.5);
        assert_eq!(incumbent.value(x).unwrap(), 2.0);
        assert_eq!(incumbent.value(y).unwrap(), 1.5);
    }

    #[test]
    fn partially_written_files_are_incomplete() {
        let (low, ..) = model();
        let text = "# Solution for model OBJ\n# Objective value = 3.5\n# 2\ny 1.5e+00\n";
        let parser = Parser::new(&low);
        for end in 0..text.len() {
            assert!(parser.parse(&text[..end]).unwrap().is_none(), "{end}");
        }
    }

    #[test]
    fn rejects_malformed_lines() {
        let (low, ..) = model();
        let parser = Parser::new(&low);
        for text in ["unknown 1\n", "y\n", "y abc\n"] {
            assert!(matches!(parser.parse(text), Err(Error::InvalidSolution(_))));
        }
    }
}
