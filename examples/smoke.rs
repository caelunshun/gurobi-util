use gurobi_util::*;

fn main() -> Result<()> {
    let mut m = Model::new("smoke");
    let x = m.add_var(Var::continuous().with_name("x").bounds(-10.0, 10.0))?;
    let y = m.add_var(Var::integer().bounds(0.0, 10.0))?;
    let gate = (x + y).ge(5.0);
    let a = (x - 3.0).abs();
    let mm = Expr::max([a.clone(), Expr::from(y) - 2.0]);
    m.add_ge(x, 3.0)?;
    m.add_eq(y, 2.0)?;
    m.enforce(gate.clone())?;
    m.minimize(gate.select(mm, 100.0))?;
    let solution = Solver::new().solve(&m)?;
    println!(
        "{:?} {:?} x={} y={}",
        solution.status(),
        solution.objective_value(),
        solution.value(x)?,
        solution.value(y)?
    );
    let native = Solver::new()
        .config(SolverConfig::new().lowering_mode(LoweringMode::NativeMinlp))
        .solve(&m)?;
    println!(
        "native {:?} {:?} x={} y={}",
        native.status(),
        native.objective_value(),
        native.value(x)?,
        native.value(y)?
    );

    let mut q = Model::new("quadratic");
    let z = q.add_var(Var::continuous().with_name("z").bounds(-5.0, 5.0))?;
    q.add_ge(z, 2.0)?;
    q.minimize(z * z)?;
    let solution = Solver::new()
        .config(SolverConfig::new().lowering_mode(LoweringMode::NativeMinlp))
        .solve(&q)?;
    println!(
        "{:?} {:?} z={}",
        solution.status(),
        solution.objective_value(),
        solution.value(z)?
    );
    Ok(())
}
