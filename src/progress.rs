use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
    time::Duration,
};

/// A snapshot of a running solve, passed to the rule given to
/// [`SolverConfig::terminate_when`](crate::SolverConfig::terminate_when).
#[derive(Clone, Debug, Default)]
pub struct Progress {
    pub(crate) elapsed: Duration,
    pub(crate) objective: Option<f64>,
    pub(crate) bound: Option<f64>,
}
impl Progress {
    /// Time since `gurobi_cl` was launched, including reading the model and
    /// checking out a license.
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }
    /// Objective value of the best incumbent found so far.
    pub fn objective_value(&self) -> Option<f64> {
        self.objective
    }
    /// Best proven bound on the optimal objective value, as last reported in
    /// Gurobi's log. It is rounded to the log's precision, lags the solver by up
    /// to `DisplayInterval` seconds, and is only reported for models solved as
    /// a MIP.
    pub fn objective_bound(&self) -> Option<f64> {
        self.bound
    }
    /// Relative gap as Gurobi defines it, `|bound - objective| / |objective|`.
    /// Infinite when the objective is zero but the bound is not.
    pub fn gap(&self) -> Option<f64> {
        let difference = (self.bound? - self.objective?).abs();
        Some(if difference == 0.0 {
            0.0
        } else {
            difference / self.objective?.abs()
        })
    }
}

/// Follows the progress lines that Gurobi appends to its log file.
pub(crate) struct LogReader {
    path: Option<PathBuf>,
    offset: u64,
    pending: Vec<u8>,
}
impl LogReader {
    /// Gurobi appends to an existing log, so only what is written after this
    /// call is read.
    pub fn new(path: Option<PathBuf>) -> Self {
        let offset = path
            .as_ref()
            .and_then(|path| std::fs::metadata(path).ok())
            .map_or(0, |metadata| metadata.len());
        Self {
            path,
            offset,
            pending: vec![],
        }
    }

    /// The bound on the last progress line completed since the previous call.
    pub fn latest_bound(&mut self) -> Option<f64> {
        let mut file = File::open(self.path.as_ref()?).ok()?;
        file.seek(SeekFrom::Start(self.offset)).ok()?;
        let mut appended = vec![];
        file.read_to_end(&mut appended).ok()?;
        self.offset += appended.len() as u64;
        self.pending.extend(appended);
        let end = self.pending.iter().rposition(|&b| b == b'\n')?;
        let complete: Vec<u8> = self.pending.drain(..=end).collect();
        String::from_utf8_lossy(&complete)
            .lines()
            .filter_map(parse_bound)
            .next_back()
    }
}

/// Extracts the best bound from a branch-and-bound progress line such as
/// `H  735   221     28607.000000 28718.1159  0.39%   4.2    0s`.
fn parse_bound(line: &str) -> Option<f64> {
    let mut tokens: Vec<&str> = line.split_whitespace().collect();
    // Lines reporting a new incumbent start with `H` or `*`, which a wide node
    // count can abut.
    let first = tokens.first_mut()?;
    if let Some(rest) = first.strip_prefix(['H', '*']) {
        if rest.is_empty() {
            tokens.remove(0);
        } else {
            *first = rest;
        }
    }
    let [explored, unexplored, .., incumbent, bound, gap, _, time] = tokens[..] else {
        return None;
    };
    let is_count = |s: &str| s.parse::<u64>().is_ok();
    let is_number = |s: &str| s.parse::<f64>().is_ok();
    let matches = is_count(explored)
        && is_count(unexplored)
        && (incumbent == "-" || is_number(incumbent))
        && (gap == "-" || gap.strip_suffix('%').is_some_and(is_number))
        && time.strip_suffix('s').is_some_and(is_count);
    if !matches {
        return None;
    }
    // Gurobi reports infinity as 1e100.
    bound
        .parse::<f64>()
        .ok()
        .filter(|bound| bound.abs() < 1e100)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    #[test]
    fn parses_progress_lines() {
        let cases = [
            (
                "     0     0 28833.2631    0    6 19863.0000 28833.2631  45.2%     -    0s",
                Some(28833.2631),
            ),
            (
                "H    0     0                    27546.000000 28833.2631  4.67%     -    0s",
                Some(28833.2631),
            ),
            (
                "H  735   221                    28607.000000 28718.1159  0.39%   4.2    0s",
                Some(28718.1159),
            ),
            (
                "*12345  6789              42    -1.5000000   -2.25000  50.0%   7.1  123s",
                Some(-2.25),
            ),
            (
                " 11385  7444 150904.298   37   14 150749.000 150951.177  0.13%   5.8    2s",
                Some(150951.177),
            ),
            (
                "   120    45    cutoff   30          -     -12.5000      -   3.0    1s",
                Some(-12.5),
            ),
            ("Presolve time: 0.00s", None),
            (
                "       0    2.8833263e+04   1.0e+02   0.000000e+00      0s",
                None,
            ),
            (
                "   0   1.00e+05  -1.0e+05  3.0e+02 1.0e+00  1.0e+03  0.00e+00   0s",
                None,
            ),
            (
                "Explored 1571 nodes (6996 simplex iterations) in 0.15 seconds (0.07 work units)",
                None,
            ),
            (
                " Expl Unexpl |  Obj  Depth IntInf | Incumbent    BestBd   Gap | It/Node Time",
                None,
            ),
            ("", None),
        ];
        for (line, bound) in cases {
            assert_eq!(parse_bound(line), bound, "{line}");
        }
    }

    #[test]
    fn gap_follows_gurobi() {
        let progress = |objective, bound| Progress {
            objective,
            bound,
            ..Progress::default()
        };
        assert_eq!(progress(Some(100.0), Some(90.0)).gap(), Some(0.1));
        assert_eq!(progress(Some(-100.0), Some(-90.0)).gap(), Some(0.1));
        assert_eq!(progress(Some(0.0), Some(0.0)).gap(), Some(0.0));
        assert_eq!(progress(Some(0.0), Some(1.0)).gap(), Some(f64::INFINITY));
        assert_eq!(progress(None, Some(1.0)).gap(), None);
        assert_eq!(progress(Some(1.0), None).gap(), None);
    }

    #[test]
    fn reads_only_complete_appended_lines() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("gurobi.log");
        let line =
            |bound: f64| format!("     5     3 1.0    2    1 2.0 {bound}  1.0%   1.0    0s\n");
        std::fs::write(&path, line(1.0)).unwrap();
        let mut reader = LogReader::new(Some(path.clone()));
        assert_eq!(reader.latest_bound(), None);

        let mut file = File::options().append(true).open(&path).unwrap();
        let (second, third) = (line(2.0), line(3.0));
        write!(file, "{second}{}", &third[..10]).unwrap();
        assert_eq!(reader.latest_bound(), Some(2.0));
        assert_eq!(reader.latest_bound(), None);
        write!(file, "{}", &third[10..]).unwrap();
        assert_eq!(reader.latest_bound(), Some(3.0));

        assert_eq!(LogReader::new(None).latest_bound(), None);
        let missing = directory.path().join("missing.log");
        assert_eq!(LogReader::new(Some(missing)).latest_bound(), None);
    }
}
