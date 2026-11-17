//! High-level optimization model construction with solving through `gurobi_cl`.
//!
//! Expressions support arithmetic, products, `abs`, `min`, `max`, numeric
//! comparisons, logical operations, and conditional selection. Comparison and
//! logical expressions are numeric zero/one values. Models can be lowered to a
//! native Gurobi quadratic/general-constraint formulation.
//!
//! This crate emits Gurobi's free-format MPS extensions and requires Gurobi 12
//! or newer. It does not link to the Gurobi native library.

mod error;
mod expr;
mod lower;
mod model;
pub mod mps;
mod solver;

pub use error::{Error, Result};
pub use expr::{Expr, Variable};
pub use lower::{LoweringConfig, LoweringMode};
pub use model::{
    Constraint, ConstraintId, Model, ObjectiveSense, Relation, SosId, SosType, Var, VarType,
};
pub use solver::{Solution, SolveStatus, Solver, SolverConfig};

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
}
