//! High-level optimization model construction with solving through `gurobi_cl`.
//!
//! Expressions support arithmetic, products, `abs`, `min`, `max`, numeric
//! comparisons, logical operations, and conditional selection. Comparison and
//! logical expressions are numeric zero/one values. Models can be lowered to a
//! native Gurobi quadratic/general-constraint formulation. Models with several
//! linear objectives use Gurobi's hierarchical and blended multi-objective
//! optimization.
//!
//! This crate emits Gurobi's free-format MPS extensions and requires Gurobi 12
//! or newer. It does not link to the Gurobi native library.

mod error;
mod expr;
mod incumbent;
mod lower;
mod model;
pub mod mps;
mod process;
mod progress;
mod solver;

pub use error::{Error, Result};
pub use expr::{Expr, Variable};
pub use incumbent::Incumbent;
pub use lower::{LoweringConfig, LoweringMode};
pub use model::{
    Constraint, ConstraintId, Model, Objective, ObjectiveId, ObjectiveSense, Relation, SosId,
    SosType, Var, VarType,
};
pub use progress::Progress;
pub use solver::{Solution, SolveHandle, SolveStatus, Solver, SolverConfig, TerminationRule};

pub(crate) use expr::{Comparison, Node};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_names_and_internal_indices() {
        let mut model = Model::unnamed();
        let x = model.add_var(Var::continuous().bounds(-2.0, 3.0)).unwrap();
        let y = model
            .add_var(Var::integer().with_name("items").bounds(0.0, 4.0))
            .unwrap();
        assert_eq!(x.index(), 0);
        assert_eq!(y.index(), 1);
        model.add_le(x + y, 5.0).unwrap();
        model.minimize(x).unwrap();
        let mps = mps::to_mps(&model, &LoweringConfig::default()).unwrap();
        assert!(mps.contains("__gu_v0"));
        assert!(mps.contains("items"));
    }

    #[test]
    fn milp_rejects_nonconstant_product() {
        let mut model = Model::unnamed();
        let x = model.add_var(Var::continuous().bounds(0.0, 2.0)).unwrap();
        let y = model.add_var(Var::continuous().bounds(0.0, 2.0)).unwrap();
        model.minimize(x * y).unwrap();
        assert!(matches!(
            mps::to_mps(&model, &LoweringConfig::default()),
            Err(Error::CannotLower { .. })
        ));
    }

    #[test]
    fn native_writes_quadratic_objective() {
        let mut model = Model::unnamed();
        let x = model.add_var(Var::continuous().bounds(0.0, 2.0)).unwrap();
        model.minimize(x * x).unwrap();
        let mps = mps::to_mps(&model, &LoweringConfig::new(LoweringMode::NativeMinlp)).unwrap();
        assert!(mps.contains("QUADOBJ"));
    }

    #[test]
    fn expression_logical_operations() {
        let a = Expr::constant(0.0);
        let b = Expr::constant(1.0);

        assert_eq!(format!("{:?}", a.clone().and(b.clone())), "min(0.0, 1.0)");
        assert_eq!(format!("{:?}", a.clone().or(b.clone())), "max(0.0, 1.0)");
        assert_eq!(format!("{:?}", a.clone().xor(b.clone())), "Ne(0.0, 1.0)");

        assert_eq!(format!("{:?}", a.clone() & b.clone()), "min(0.0, 1.0)");
        assert_eq!(format!("{:?}", a.clone() | b.clone()), "max(0.0, 1.0)");
        assert_eq!(format!("{:?}", a ^ b), "Ne(0.0, 1.0)");
    }

    #[test]
    fn pwl_and_sos_mps_sections() {
        let mut model = Model::unnamed();
        let x = model.add_var(Var::continuous().bounds(0.0, 2.0)).unwrap();
        let a = model.add_var(Var::continuous().bounds(0.0, 1.0)).unwrap();
        let b = model.add_var(Var::continuous().bounds(0.0, 1.0)).unwrap();
        model.add_sos(SosType::Type2, [(b, 2.0), (a, 1.0)]).unwrap();
        model
            .minimize(Expr::pwl(x, [(0.0, 1.0), (2.0, 3.0)]))
            .unwrap();
        let native = mps::to_mps(&model, &LoweringConfig::new(LoweringMode::NativeMinlp)).unwrap();
        assert!(native.contains("SOS\n S2 "));
        assert!(native.contains("GENCONS\n PWL "));
        let milp = mps::to_mps(&model, &LoweringConfig::default()).unwrap();
        assert!(!milp.contains("SOS\n") && !milp.contains("GENCONS"));
        assert!(matches!(
            model.add_sos(SosType::Type1, [(a, 1.0), (b, 1.0)]),
            Err(Error::InvalidSos(_))
        ));
        let mut bad = Model::unnamed();
        let x = bad.add_var(Var::continuous()).unwrap();
        bad.minimize(Expr::pwl(x, [(1.0, 0.0), (0.0, 1.0)]))
            .unwrap();
        assert!(matches!(
            mps::to_mps(&bad, &LoweringConfig::default()),
            Err(Error::InvalidPwl(_))
        ));
    }

    #[test]
    fn objective_row_name_is_reserved() {
        let mut model = Model::unnamed();
        let x = model.add_var(Var::continuous()).unwrap();
        assert!(matches!(
            model.add_constraint(Constraint::ge(x, 2.0).with_name("OBJ")),
            Err(Error::ReservedName { .. })
        ));
        model
            .add_constraint(Constraint::ge(x, 2.0).with_name("OBJ1"))
            .unwrap();
        model
            .add_objective(Objective::minimize(x).with_name("OBJ2"))
            .unwrap();
        assert!(matches!(
            model.add_objective(Objective::minimize(x).with_name("OBJ1")),
            Err(Error::DuplicateName { .. })
        ));
        assert!(matches!(
            model.add_constraint(Constraint::ge(x, 0.0).with_name("OBJ2")),
            Err(Error::DuplicateName { .. })
        ));
        model.add_objective(Objective::maximize(x)).unwrap();
        model.add_objective(Objective::minimize(x)).unwrap();
        let mps = mps::to_mps(&model, &LoweringConfig::default()).unwrap();
        assert!(mps.contains("ROWS\n N OBJ2 2 1"));
        assert!(mps.contains("\n N OBJ 1 -1"));
        assert!(mps.contains("\n N OBJ3 0 1"));
    }

    #[test]
    fn multi_objective_rows_and_constants() {
        let mut model = Model::unnamed();
        let x = model.add_var(Var::continuous()).unwrap();
        model
            .add_objective(
                Objective::minimize(x + 3.0)
                    .with_name("first")
                    .abs_tol(2.0)
                    .rel_tol(0.5),
            )
            .unwrap();
        model
            .add_objective(Objective::maximize(x).weight(4.0).priority(7))
            .unwrap();
        let mps = mps::to_mps(&model, &LoweringConfig::default()).unwrap();
        assert!(!mps.contains("OBJSENSE"));
        let rows: Vec<Vec<&str>> = mps
            .lines()
            .filter(|l| l.starts_with(" N "))
            .map(|l| l.split_whitespace().skip(1).collect())
            .collect();
        let fields =
            |row: &[&str]| -> Vec<f64> { row[1..].iter().map(|f| f.parse().unwrap()).collect() };
        assert_eq!(
            (rows[0][0], fields(&rows[0])),
            ("first", vec![1.0, 1.0, 2.0, 0.5])
        );
        assert_eq!(
            (rows[1][0], fields(&rows[1])),
            ("OBJ", vec![7.0, -4.0, 1e-6, 0.0])
        );
        assert!(mps.contains(" RHS1 first -3.00000000000000000e0"));
        assert!(matches!(
            model.add_objective(Objective::minimize(x).rel_tol(-1.0)),
            Err(Error::NonFinite { .. })
        ));
        assert!(matches!(
            model.add_objective(Objective::minimize(x).weight(f64::NAN)),
            Err(Error::NonFinite { .. })
        ));
    }

    #[test]
    fn multi_objective_rejects_quadratic_objectives() {
        let native = LoweringConfig::new(LoweringMode::NativeMinlp);
        let mut model = Model::unnamed();
        let x = model.add_var(Var::continuous().bounds(0.0, 2.0)).unwrap();
        let y = model.add_var(Var::continuous().bounds(0.0, 2.0)).unwrap();
        let product = x * y;
        model.add_le(product.clone(), 1.0).unwrap();
        model.add_objective(Objective::minimize(x)).unwrap();
        model
            .add_objective(Objective::minimize((product - 1.0).abs()))
            .unwrap();
        assert!(matches!(
            mps::to_mps(&model, &native),
            Err(Error::CannotLower { .. })
        ));
        model.minimize(x * y).unwrap();
        assert!(mps::to_mps(&model, &native).unwrap().contains("QUADOBJ"));
    }
}
