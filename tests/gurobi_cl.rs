use std::{
    process::Command,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use gurobi_util::*;

fn gurobi_available() -> bool {
    Command::new("gurobi_cl")
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success())
}

#[test]
fn solves_discrete_expression_model_as_milp() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }

    let mut model = Model::new("milp_integration");
    let x = model.add_var(Var::continuous().with_name("x").bounds(-10.0, 10.0))?;
    let y = model.add_var(Var::integer().bounds(0.0, 10.0))?;

    let enabled = (x + y).ge(5.0);
    let deviation = (x - 3.0).abs();
    let worst = Expr::max([deviation, Expr::from(y) - 2.0]);

    model.add_ge(x, 3.0)?;
    model.add_eq(y, 2.0)?;
    model.enforce(enabled.clone())?;
    model.minimize(enabled.select(worst, 100.0))?;

    let solution = Solver::new().solve(&model)?;
    assert_eq!(solution.status(), SolveStatus::Optimal);
    assert!((solution.objective_value().unwrap() - 0.0).abs() < 1e-7);
    assert!((solution.value(x)? - 3.0).abs() < 1e-7);
    assert!((solution.value(y)? - 2.0).abs() < 1e-7);
    Ok(())
}

#[test]
fn reports_infeasible_status_without_an_incumbent() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }

    let mut model = Model::unnamed();
    let x = model.add_var(Var::continuous().bounds(0.0, 1.0))?;
    model.add_ge(x, 1.0)?;
    model.add_le(x, 0.0)?;
    model.minimize(x)?;

    let solution = Solver::new().solve(&model)?;
    assert_eq!(solution.status(), SolveStatus::Infeasible);
    assert_eq!(solution.objective_value(), None);
    assert!(!solution.has_incumbent());
    Ok(())
}

#[test]
fn solves_native_quadratic_model() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }

    let mut model = Model::new("quadratic_integration");
    let x = model.add_var(Var::continuous().bounds(0.0, 10.0))?;
    let y = model.add_var(Var::continuous().bounds(0.0, 10.0))?;
    model.add_ge(x * y, 6.0)?;
    model.minimize(x + y)?;

    let solution = Solver::new()
        .config(SolverConfig::new().lowering_mode(LoweringMode::NativeMinlp))
        .solve(&model)?;
    assert_eq!(solution.status(), SolveStatus::Optimal);
    assert!((solution.value(x)? * solution.value(y)? - 6.0).abs() < 1e-5);
    assert!((solution.objective_value().unwrap() - 2.0 * 6.0_f64.sqrt()).abs() < 1e-5);
    Ok(())
}

fn both_modes() -> [LoweringMode; 2] {
    [LoweringMode::Milp, LoweringMode::NativeMinlp]
}

#[test]
fn pwl_expression_interpolates_in_both_modes() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    let points = [(0.0, 0.0), (1.0, 1.0), (2.0, 4.0), (3.0, 9.0)];
    for mode in both_modes() {
        let mut model = Model::unnamed();
        let x = model.add_var(Var::continuous().bounds(-5.0, 5.0))?;
        let y = Expr::pwl(x, points);
        model.add_ge(x, 1.5)?;
        model.minimize(y)?;
        let solution = Solver::new()
            .config(SolverConfig::new().lowering_mode(mode))
            .solve(&model)?;
        assert_eq!(solution.status(), SolveStatus::Optimal, "{mode:?}");
        assert!(
            (solution.objective_value().unwrap() - 2.5).abs() < 1e-6,
            "{mode:?}"
        );
        assert!((solution.value(x)? - 1.5).abs() < 1e-6, "{mode:?}");

        // Maximizing must respect the clamp to the last breakpoint.
        let mut model = Model::unnamed();
        let x = model.add_var(Var::continuous().bounds(-5.0, 5.0))?;
        model.maximize(Expr::pwl(x, points) + 0.0)?;
        let solution = Solver::new()
            .config(SolverConfig::new().lowering_mode(mode))
            .solve(&model)?;
        assert!(
            (solution.objective_value().unwrap() - 9.0).abs() < 1e-6,
            "{mode:?}"
        );
        assert!((solution.value(x)? - 3.0).abs() < 1e-6, "{mode:?}");
    }
    Ok(())
}

#[test]
fn sos2_restricts_support_in_both_modes() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    // Maximize a + c subject to a + b + c <= 1, with {a, b, c} SOS2: a and c
    // cannot both be nonzero, so the optimum is 1 rather than 2 * 0.5.
    for mode in both_modes() {
        let mut model = Model::unnamed();
        let a = model.add_var(Var::continuous().bounds(0.0, 1.0))?;
        let b = model.add_var(Var::continuous().bounds(0.0, 1.0))?;
        let c = model.add_var(Var::continuous().bounds(0.0, 1.0))?;
        model.add_le(a + b + c, 1.0)?;
        model.add_le(a, 0.6)?;
        model.add_le(c, 0.6)?;
        model.add_sos(SosType::Type2, [(a, 1.0), (b, 2.0), (c, 3.0)])?;
        model.maximize(a + c)?;
        let solution = Solver::new()
            .config(SolverConfig::new().lowering_mode(mode))
            .solve(&model)?;
        assert_eq!(solution.status(), SolveStatus::Optimal, "{mode:?}");
        assert!(
            (solution.objective_value().unwrap() - 0.6).abs() < 1e-6,
            "{mode:?}"
        );
    }
    Ok(())
}

#[test]
fn sos1_allows_single_nonzero_in_both_modes() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    for mode in both_modes() {
        let mut model = Model::unnamed();
        let a = model.add_var(Var::continuous().bounds(0.0, 2.0))?;
        let b = model.add_var(Var::continuous().bounds(0.0, 3.0))?;
        model.add_sos(SosType::Type1, [(a, 1.0), (b, 2.0)])?;
        model.maximize(a + b)?;
        let solution = Solver::new()
            .config(SolverConfig::new().lowering_mode(mode))
            .solve(&model)?;
        assert!(
            (solution.objective_value().unwrap() - 3.0).abs() < 1e-6,
            "{mode:?}"
        );
    }
    Ok(())
}

#[test]
fn hierarchical_objectives_with_mixed_senses_and_tolerance() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    // Maximizing x + y alone gives 4; the tolerance lets it degrade to 3 so
    // that minimizing x - y can reach x = 0, y = 3.
    for mode in both_modes() {
        let mut model = Model::unnamed();
        let x = model.add_var(Var::integer().bounds(0.0, 3.0))?;
        let y = model.add_var(Var::integer().bounds(0.0, 3.0))?;
        model.add_le(x + y, 4.0)?;
        let total = model.add_objective(Objective::maximize(x + y).abs_tol(1.0))?;
        let skew = model.add_objective(Objective::minimize(x - y + 5.0).with_name("skew"))?;
        let distance = model.add_objective(Objective::minimize((x - 1.0).abs()))?;
        let solution = Solver::new()
            .config(SolverConfig::new().lowering_mode(mode))
            .solve(&model)?;
        assert_eq!(solution.status(), SolveStatus::Optimal, "{mode:?}");
        assert_eq!(solution.objective_value(), None, "{mode:?}");
        let value = |id| solution.objective_value_of(id).unwrap();
        assert!((value(total) - 3.0).abs() < 1e-6, "{mode:?}");
        assert!((value(skew) - 2.0).abs() < 1e-6, "{mode:?}");
        assert!((value(distance) - 1.0).abs() < 1e-6, "{mode:?}");
        assert!((solution.value(x)? - 0.0).abs() < 1e-6, "{mode:?}");
        assert!((solution.value(y)? - 3.0).abs() < 1e-6, "{mode:?}");
    }
    Ok(())
}

#[test]
fn equal_priorities_blend_by_weight() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    // Blended objective: minimize x - 2 y subject to x + y >= 2, y <= x + 1.
    // The optimum moves along y = x + 1 to the bound x = 3, y = 4.
    let mut model = Model::unnamed();
    let x = model.add_var(Var::continuous().bounds(0.0, 3.0))?;
    let y = model.add_var(Var::continuous().bounds(0.0, 5.0))?;
    model.add_ge(x + y, 2.0)?;
    model.add_le(y, x + 1.0)?;
    let cost = model.add_objective(Objective::minimize(x).priority(1))?;
    let gain = model.add_objective(Objective::maximize(y).priority(1).weight(2.0))?;
    let solution = Solver::new().solve(&model)?;
    assert_eq!(solution.status(), SolveStatus::Optimal);
    assert!((solution.objective_value_of(cost).unwrap() - 3.0).abs() < 1e-6);
    assert!((solution.objective_value_of(gain).unwrap() - 4.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn single_added_objective_reports_its_value() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    let mut model = Model::unnamed();
    let x = model.add_var(Var::continuous().bounds(0.0, 5.0))?;
    model.add_ge(x, 2.0)?;
    let objective = model.add_objective(Objective::maximize(x * 2.0 + 1.0))?;
    let solution = Solver::new().solve(&model)?;
    assert!((solution.objective_value().unwrap() - 11.0).abs() < 1e-6);
    assert!((solution.objective_value_of(objective).unwrap() - 11.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn infeasible_multi_objective_reports_no_values() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    let mut model = Model::unnamed();
    let x = model.add_var(Var::continuous().bounds(0.0, 1.0))?;
    model.add_ge(x, 2.0)?;
    let first = model.add_objective(Objective::minimize(x))?;
    model.add_objective(Objective::maximize(x))?;
    let solution = Solver::new().solve(&model)?;
    assert_eq!(solution.status(), SolveStatus::Infeasible);
    assert_eq!(solution.objective_value_of(first), None);
    Ok(())
}

fn random_numbers() -> impl FnMut(u64, u64) -> f64 {
    let mut state = 1u64;
    move |lo, hi| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (lo + (state >> 33) % (hi - lo + 1)) as f64
    }
}

/// A covering problem hard enough for Gurobi to find several incumbents.
fn covering_model() -> Result<(Model, Vec<Variable>, Vec<f64>)> {
    let mut model = Model::new("covering");
    let mut random = random_numbers();
    let vars = (0..80)
        .map(|_| model.add_var(Var::integer().bounds(0.0, 5.0)))
        .collect::<Result<Vec<_>>>()?;
    let costs: Vec<f64> = vars.iter().map(|_| random(5, 60)).collect();
    for _ in 0..40 {
        let lhs = vars
            .iter()
            .fold(Expr::constant(0.0), |sum, &v| sum + v * random(0, 40));
        model.add_ge(lhs, random(400, 900))?;
    }
    Ok((model, vars, costs))
}

fn dot(vars: &[Variable], costs: &[f64]) -> Expr {
    vars.iter()
        .zip(costs)
        .fold(Expr::constant(0.0), |sum, (&v, &c)| sum + v * c)
}

#[test]
fn reports_objective_bound() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    let (mut model, vars, costs) = covering_model()?;
    model.minimize(dot(&vars, &costs))?;
    let loose = Solver::new()
        .config(SolverConfig::default().mip_gap(0.5))
        .solve(&model)?;
    let best = Solver::new()
        .config(SolverConfig::default().mip_gap(0.01))
        .solve(&model)?
        .objective_value()
        .unwrap();
    let bound = loose.objective_bound().unwrap();
    assert!(0.0 < bound && bound <= best + 1e-6);

    // An infeasible model has no finite bound.
    let mut model = Model::unnamed();
    let x = model.add_var(Var::binary())?;
    model.add_ge(x, 2.0)?;
    model.minimize(x)?;
    let infeasible = Solver::new().solve(&model)?;
    assert_eq!(infeasible.objective_bound(), None);
    Ok(())
}

#[test]
fn streams_improving_incumbents() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    for maximize in [false, true] {
        let (mut model, vars, costs) = covering_model()?;
        let sign = if maximize { -1.0 } else { 1.0 };
        let objective = dot(&vars, &costs) * sign + 7.0;
        if maximize {
            model.maximize(objective)?;
        } else {
            model.minimize(objective)?;
        }
        let handle = Solver::new().start(&model)?;
        let mut objectives = vec![];
        for incumbent in handle.incumbents() {
            let value = incumbent.objective_value();
            let mut evaluated = 7.0;
            for (&v, c) in vars.iter().zip(&costs) {
                evaluated += sign * c * incumbent.value(v)?;
            }
            assert!((value - evaluated).abs() < 1e-4);
            objectives.push(value);
        }
        let solution = handle.wait()?;
        assert!(solution.incumbent_error().is_none());
        assert_eq!(solution.status(), SolveStatus::Optimal);
        assert!(objectives.len() > 1);
        assert!(objectives.windows(2).all(|w| sign * w[1] < sign * w[0]));
        let last = *objectives.last().unwrap();
        assert!((last - solution.objective_value().unwrap()).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn incumbents_arrive_before_the_solve_ends() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    // A relaxed market split problem: trivially feasible, but its optimality
    // proof is far out of reach within the time limit.
    let mut random = random_numbers();
    let mut model = Model::unnamed();
    let x = (0..50)
        .map(|_| model.add_var(Var::integer().bounds(0.0, 1.0)))
        .collect::<Result<Vec<_>>>()?;
    let mut total_slack = Expr::constant(0.0);
    for _ in 0..6 {
        let coefficients: Vec<f64> = x.iter().map(|_| random(0, 99)).collect();
        let over = model.add_var(Var::continuous().bounds(0.0, 1e4))?;
        let under = model.add_var(Var::continuous().bounds(0.0, 1e4))?;
        let target = (coefficients.iter().sum::<f64>() / 2.0).floor();
        model.add_eq(dot(&x, &coefficients) + over - under, target)?;
        total_slack = total_slack + over + under;
    }
    model.minimize(total_slack)?;
    let solver = Solver::new().config(SolverConfig::new().time_limit_secs(3.0));
    let start = Instant::now();
    let handle = solver.start(&model)?;
    handle.incumbents().recv().unwrap();
    let first = start.elapsed();
    let solution = handle.wait()?;
    assert_eq!(solution.status(), SolveStatus::TimeLimit);
    assert!(first < start.elapsed() / 2);
    Ok(())
}

#[test]
fn background_solve_rejects_multiple_objectives() -> Result<()> {
    let mut model = Model::unnamed();
    let x = model.add_var(Var::integer().bounds(0.0, 1.0))?;
    model.add_objective(Objective::minimize(x))?;
    model.add_objective(Objective::maximize(x))?;
    assert!(matches!(
        Solver::new().start(&model),
        Err(Error::MultiObjectiveIncumbents)
    ));
    Ok(())
}

#[test]
fn background_solve_without_incumbents() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    let mut model = Model::unnamed();
    let x = model.add_var(Var::integer().bounds(0.0, 1.0))?;
    model.add_ge(x, 2.0)?;
    model.minimize(x)?;
    let handle = Solver::new().start(&model)?;
    assert!(handle.incumbents().recv().is_err());
    assert_eq!(handle.wait()?.status(), SolveStatus::Infeasible);
    Ok(())
}

#[test]
fn dropping_the_receiver_does_not_stop_the_solve() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    let (mut model, vars, costs) = covering_model()?;
    model.minimize(dot(&vars, &costs))?;
    let solution = Solver::new().start(&model)?.wait()?;
    assert_eq!(solution.status(), SolveStatus::Optimal);
    assert!(solution.incumbent_error().is_none());
    Ok(())
}

#[test]
fn background_solve_reports_setup_errors() -> Result<()> {
    let mut model = Model::unnamed();
    let x = model.add_var(Var::integer().bounds(0.0, 1.0))?;
    model.minimize(x)?;
    let start = |config| Solver::new().config(config).start(&model);
    assert!(matches!(
        start(SolverConfig::new().parameter("solfiles", "elsewhere")),
        Err(Error::InvalidParameter(_))
    ));
    assert!(matches!(
        start(SolverConfig::new().gurobi_cl("/nonexistent/gurobi_cl")),
        Err(Error::SolverLaunch { .. })
    ));
    Ok(())
}

/// Like [`dot`], but nested logarithmically deep, as lowering recurses through
/// expressions.
fn balanced_dot(vars: &[Variable], costs: &[f64]) -> Expr {
    if vars.len() == 1 {
        return vars[0] * costs[0];
    }
    let middle = vars.len() / 2;
    balanced_dot(&vars[..middle], &costs[..middle])
        + balanced_dot(&vars[middle..], &costs[middle..])
}

/// A multidimensional knapsack problem whose gap closes quickly at first but
/// whose optimality proof is far out of reach.
fn knapsack_model() -> Result<Model> {
    let mut random = random_numbers();
    let mut model = Model::unnamed();
    let x = (0..400)
        .map(|_| model.add_var(Var::binary()))
        .collect::<Result<Vec<_>>>()?;
    for _ in 0..30 {
        let weights: Vec<f64> = x.iter().map(|_| random(1, 1000)).collect();
        let capacity = (weights.iter().sum::<f64>() / 2.0).floor();
        model.add_le(balanced_dot(&x, &weights), capacity)?;
    }
    let profits: Vec<f64> = x.iter().map(|_| random(1, 1000)).collect();
    model.maximize(balanced_dot(&x, &profits))?;
    Ok(model)
}

#[test]
fn terminates_once_the_gap_is_small() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    let model = knapsack_model()?;
    let seen = Arc::new(Mutex::new(vec![]));
    let config = SolverConfig::new()
        .time_limit_secs(60.0)
        .mip_gap(0.0)
        .terminate_when({
            let seen = seen.clone();
            move |progress| {
                seen.lock().unwrap().push(progress.clone());
                progress.gap().is_some_and(|gap| gap < 0.01)
            }
        });
    let start = Instant::now();
    let solution = Solver::new().config(config).solve(&model)?;
    assert!(start.elapsed() < Duration::from_secs(30));
    assert_eq!(solution.status(), SolveStatus::Interrupted);
    assert!(solution.terminated_by_rule());
    let (objective, bound) = (
        solution.objective_value().unwrap(),
        solution.objective_bound().unwrap(),
    );
    assert!((bound - objective) / objective < 0.01);

    let seen = seen.lock().unwrap();
    let last = seen.last().unwrap();
    assert!(last.gap().unwrap() < 0.01);
    assert!(last.objective_value().unwrap() <= objective);
    for pair in seen.windows(2) {
        assert!(pair[0].elapsed() <= pair[1].elapsed());
    }
    for progress in seen.iter() {
        if let (Some(value), Some(bound)) = (progress.objective_value(), progress.objective_bound())
        {
            assert!(value <= bound + 1e-3);
        }
    }
    Ok(())
}

#[test]
fn terminates_after_elapsed_time() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    let model = knapsack_model()?;
    let config = SolverConfig::new()
        .time_limit_secs(60.0)
        .terminate_when(|progress| progress.elapsed() >= Duration::from_secs(1));
    let start = Instant::now();
    let handle = Solver::new().config(config).start(&model)?;
    assert!(handle.incumbents().recv().is_ok());
    let solution = handle.wait()?;
    assert!(start.elapsed() >= Duration::from_secs(1));
    assert!(start.elapsed() < Duration::from_secs(10));
    assert_eq!(solution.status(), SolveStatus::Interrupted);
    assert!(solution.terminated_by_rule());
    assert!(solution.has_incumbent());
    Ok(())
}

#[test]
fn rule_that_never_fires_leaves_the_solve_alone() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    let (mut model, vars, costs) = covering_model()?;
    model.minimize(dot(&vars, &costs))?;
    let calls = Arc::new(Mutex::new(0));
    let config = SolverConfig::new().terminate_when({
        let calls = calls.clone();
        move |_| {
            *calls.lock().unwrap() += 1;
            false
        }
    });
    let solution = Solver::new().config(config).solve(&model)?;
    assert_eq!(solution.status(), SolveStatus::Optimal);
    assert!(!solution.terminated_by_rule());
    assert!(solution.incumbent_error().is_none());
    assert!(*calls.lock().unwrap() > 0);
    Ok(())
}

#[test]
fn interrupts_background_solve() -> Result<()> {
    if !gurobi_available() {
        eprintln!("skipping: gurobi_cl is not available");
        return Ok(());
    }
    let model = knapsack_model()?;
    let config = SolverConfig::new().time_limit_secs(60.0);
    let start = Instant::now();
    let handle = Solver::new().config(config).start(&model)?;
    handle.incumbents().recv().unwrap();
    assert!(handle.interrupt());
    let solution = handle.wait()?;
    assert!(start.elapsed() < Duration::from_secs(10));
    assert_eq!(solution.status(), SolveStatus::Interrupted);
    assert!(!solution.terminated_by_rule());
    assert!(solution.has_incumbent());
    Ok(())
}

#[test]
fn termination_rule_rejects_multiple_objectives() -> Result<()> {
    let mut model = Model::unnamed();
    let x = model.add_var(Var::integer().bounds(0.0, 1.0))?;
    model.add_objective(Objective::minimize(x))?;
    model.add_objective(Objective::maximize(x))?;
    let config = SolverConfig::new().terminate_when(|_| true);
    assert!(matches!(
        Solver::new().config(config).solve(&model),
        Err(Error::MultiObjectiveTermination)
    ));
    Ok(())
}
