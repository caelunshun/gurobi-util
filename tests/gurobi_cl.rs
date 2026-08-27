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
