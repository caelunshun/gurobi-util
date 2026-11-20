use std::process::Command;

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
