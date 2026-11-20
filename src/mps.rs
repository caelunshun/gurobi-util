use std::{fmt::Write as _, io::Write, path::Path};

use crate::{
    ObjectiveSense, Result, SosType, VarType,
    lower::{GeneralConstraint, LowModel, LoweringConfig, Quadratic, RowSense, lower},
};

pub fn to_mps(model: &crate::Model, config: &LoweringConfig) -> Result<String> {
    let low = lower(model, config)?;
    Ok(write_low(&low))
}

pub fn write_mps<W: Write>(
    model: &crate::Model,
    config: &LoweringConfig,
    mut writer: W,
) -> Result<()> {
    writer.write_all(to_mps(model, config)?.as_bytes())?;
    Ok(())
}

pub fn write_mps_file(
    model: &crate::Model,
    config: &LoweringConfig,
    path: impl AsRef<Path>,
) -> Result<()> {
    let mut file = std::fs::File::create(path)?;
    write_mps(model, config, &mut file)
}

pub(crate) fn lower_and_write(
    model: &crate::Model,
    config: &LoweringConfig,
) -> Result<(String, Vec<String>)> {
    let low = lower(model, config)?;
    let names = low
        .vars
        .iter()
        .take(low.original_var_count)
        .map(|v| v.name.clone())
        .collect();
    Ok((write_low(&low), names))
}

fn write_low(model: &LowModel) -> String {
    let mut out = String::new();
    let model_name: String = model
        .name
        .chars()
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .collect();
    writeln!(
        out,
        "NAME {}",
        if model_name.is_empty() {
            "model"
        } else {
            &model_name
        }
    )
    .unwrap();
    if model.sense == ObjectiveSense::Maximize {
        writeln!(out, "OBJSENSE\n MAX").unwrap();
    }
    writeln!(out, "ROWS").unwrap();
    for objective in &model.objectives {
        write!(out, " N {}", objective.name).unwrap();
        if model.is_multi_objective() {
            write!(
                out,
                " {} {} {} {}",
                objective.priority,
                number(objective.weight),
                number(objective.abs_tol),
                number(objective.rel_tol)
            )
            .unwrap();
        }
        writeln!(out).unwrap();
    }
    for row in &model.rows {
        let sense = match row.sense {
            RowSense::Eq => 'E',
            RowSense::Le => 'L',
            RowSense::Ge => 'G',
        };
        writeln!(out, " {sense} {}", row.name).unwrap();
    }

    writeln!(out, "COLUMNS").unwrap();
    for (i, var) in model.vars.iter().enumerate() {
        let integer = matches!(var.kind, VarType::Integer | VarType::Binary);
        if integer {
            writeln!(out, " MARK{i} 'MARKER' 'INTORG'").unwrap();
        }
        let mut entries: Vec<(&str, f64)> = Vec::new();
        for objective in &model.objectives {
            if let Some(c) = objective.expression.affine.terms.get(&i)
                && *c != 0.0
            {
                entries.push((&objective.name, *c));
            }
        }
        for row in &model.rows {
            if let Some(c) = row.expression.affine.terms.get(&i)
                && *c != 0.0
            {
                entries.push((&row.name, *c));
            }
        }
        if entries.is_empty() {
            writeln!(out, " {} {} 0", var.name, model.objectives[0].name).unwrap();
        } else {
            for chunk in entries.chunks(2) {
                write!(out, " {}", var.name).unwrap();
                for (row, coefficient) in chunk {
                    write!(out, " {} {}", row, number(*coefficient)).unwrap();
                }
                writeln!(out).unwrap();
            }
        }
        if integer {
            writeln!(out, " MARK{i}E 'MARKER' 'INTEND'").unwrap();
        }
    }

    writeln!(out, "RHS").unwrap();
    for objective in &model.objectives {
        if objective.expression.affine.constant != 0.0 {
            writeln!(
                out,
                " RHS1 {} {}",
                objective.name,
                number(-objective.expression.affine.constant)
            )
            .unwrap();
        }
    }
    for row in &model.rows {
        if row.rhs != 0.0 {
            writeln!(out, " RHS1 {} {}", row.name, number(row.rhs)).unwrap();
        }
    }

    writeln!(out, "BOUNDS").unwrap();
    for var in &model.vars {
        let integer = matches!(var.kind, VarType::Integer | VarType::Binary);
        if var.kind == VarType::Binary && var.lower == 0.0 && var.upper == 1.0 {
            writeln!(out, " BV BND {}", var.name).unwrap();
            continue;
        }
        match (var.lower.is_finite(), var.upper.is_finite()) {
            (false, false) => {
                writeln!(out, " FR BND {}", var.name).unwrap();
            }
            (true, true) if var.lower == var.upper => {
                writeln!(out, " FX BND {} {}", var.name, number(var.lower)).unwrap();
            }
            (lo, hi) => {
                if lo {
                    writeln!(out, " LO BND {} {}", var.name, number(var.lower)).unwrap();
                } else {
                    writeln!(out, " MI BND {}", var.name).unwrap();
                }
                if hi {
                    writeln!(out, " UP BND {} {}", var.name, number(var.upper)).unwrap();
                } else if integer || !lo || var.lower != 0.0 {
                    // Variables inside INTORG/INTEND default to an upper bound
                    // of one, so an unbounded integer needs an explicit PL.
                    writeln!(out, " PL BND {}", var.name).unwrap();
                }
            }
        }
    }

    if !model.sos.is_empty() {
        writeln!(out, "SOS").unwrap();
        for sos in &model.sos {
            let kind = match sos.kind {
                SosType::Type1 => "S1",
                SosType::Type2 => "S2",
            };
            writeln!(out, " {kind} {}", sos.name).unwrap();
            for &(v, w) in &sos.members {
                writeln!(out, "    {} {}", model.vars[v].name, number(w)).unwrap();
            }
        }
    }

    // Lowering only produces quadratic terms for single-objective models.
    if let [objective] = model.objectives.as_slice()
        && !objective.expression.terms.is_empty()
    {
        writeln!(out, "QUADOBJ").unwrap();
        for (&(i, j), &coefficient) in &objective.expression.terms {
            // QUADOBJ has an implicit 1/2 multiplier. Off-diagonal entries
            // implicitly supply both symmetric matrix entries.
            let value = if i == j {
                2.0 * coefficient
            } else {
                coefficient
            };
            writeln!(
                out,
                " {} {} {}",
                model.vars[i].name,
                model.vars[j].name,
                number(value)
            )
            .unwrap();
        }
    }
    for row in &model.rows {
        if !row.expression.terms.is_empty() {
            writeln!(out, "QCMATRIX {}", row.name).unwrap();
            write_qc_terms(&mut out, model, &row.expression);
        }
    }

    let indicators: Vec<_> = model
        .rows
        .iter()
        .filter(|r| r.indicator.is_some())
        .collect();
    if !indicators.is_empty() {
        writeln!(out, "INDICATORS").unwrap();
        for row in indicators {
            let (variable, value) = row.indicator.unwrap();
            writeln!(
                out,
                " IF {} {} {}",
                row.name,
                model.vars[variable].name,
                u8::from(value)
            )
            .unwrap();
        }
    }
    if !model.general.is_empty() {
        writeln!(out, "GENCONS").unwrap();
        for gc in &model.general {
            match gc {
                GeneralConstraint::Abs {
                    name,
                    result,
                    operand,
                } => {
                    writeln!(
                        out,
                        " ABS {name}\n    {}\n    {}",
                        model.vars[*result].name, model.vars[*operand].name
                    )
                    .unwrap();
                }
                GeneralConstraint::Min {
                    name,
                    result,
                    operands,
                }
                | GeneralConstraint::Max {
                    name,
                    result,
                    operands,
                } => {
                    let kind = if matches!(gc, GeneralConstraint::Min { .. }) {
                        "MIN"
                    } else {
                        "MAX"
                    };
                    writeln!(out, " {kind} {name}\n    {}", model.vars[*result].name).unwrap();
                    for operand in operands {
                        writeln!(out, "    {}", model.vars[*operand].name).unwrap();
                    }
                }
                GeneralConstraint::Pwl { name, x, y, points } => {
                    writeln!(
                        out,
                        " PWL {name}\n    {} {}",
                        model.vars[*x].name, model.vars[*y].name
                    )
                    .unwrap();
                    for &(px, py) in points {
                        writeln!(out, "    {} {}", number(px), number(py)).unwrap();
                    }
                }
            }
        }
    }
    writeln!(out, "ENDATA").unwrap();
    out
}

fn write_qc_terms(out: &mut String, model: &LowModel, q: &Quadratic) {
    for (&(i, j), &coefficient) in &q.terms {
        if i == j {
            writeln!(
                out,
                " {} {} {}",
                model.vars[i].name,
                model.vars[j].name,
                number(coefficient)
            )
            .unwrap();
        } else {
            let half = coefficient / 2.0;
            writeln!(
                out,
                " {} {} {}",
                model.vars[i].name,
                model.vars[j].name,
                number(half)
            )
            .unwrap();
            writeln!(
                out,
                " {} {} {}",
                model.vars[j].name,
                model.vars[i].name,
                number(half)
            )
            .unwrap();
        }
    }
}

fn number(value: f64) -> String {
    if value == 0.0 {
        "0".into()
    } else {
        format!("{value:.17e}")
    }
}
