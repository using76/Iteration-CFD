// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! `ofgpu-lowmach -graph`: what a step's graph cannot hold, by name, and what
//! the driver does with the numbers such a step leaves (SPEC-LIT 81.17).

use ofgpu::energy::{Energy, GasState};
use ofgpu::lowmach_step_graph::{refuse_solver, StepEnd, StepGraph, Turn};
use ofgpu::models::RasModel;
use ofgpu::simple::Simple;
use ofgpu::solver::SolverControls;
use ofgpu::{Error, Gpu, Result, Scalar};

use super::IterReport;

/// Each thing of a run that a graph cannot hold yet: whether the run has it,
/// and why it is refused.
type Held<'a> = [(bool, &'a str)];

/// The parts of a run that decide whether its steps can be recorded.
pub struct Shape<'a> {
    pub model: RasModel,
    pub held: &'a Held<'a>,
    /// Every field that is solved for, and how.
    pub solvers: &'a [(&'a str, SolverControls)],
}

/// The recorder of a run's steps, or the refusal of the first thing it cannot
/// hold.
pub fn enable(gpu: &Gpu, run: &Shape<'_>) -> Result<StepGraph> {
    let graph = StepGraph::new(gpu)?;
    let refused = |why: &str| Err(Error::Config(format!("-graph: {why}; leave -graph out (SPEC-LIT 81.17)")));
    if let Some((_, why)) = run.held.iter().find(|(has, _)| *has) {
        return refused(why);
    }
    use RasModel::{BuoyantKEpsilon, KEpsilon, KOmegaSST, Laminar};
    if !matches!(run.model, Laminar | KEpsilon | BuoyantKEpsilon | KOmegaSST) {
        return refused(&format!(
            "a step with the turbulence model {} is not recorded yet; laminar, kEpsilon and kOmegaSST are",
            run.model.name()
        ));
    }
    for (field, c) in run.solvers {
        refuse_solver(field, c)?;
    }
    Ok(graph)
}

/// What [`super::outer_iteration`] does with the numbers it reads, for a step
/// that ran as a graph. `dt`: of a transient run; `opened`: the step opened a
/// time step.
#[allow(clippy::too_many_arguments)]
pub fn report(
    gpu: &Gpu,
    end: &StepEnd,
    turn: Turn,
    opened: bool,
    s: &mut Simple,
    energy: &mut Energy,
    gas: &mut GasState,
    dt: Option<Scalar>,
) -> Result<IterReport> {
    // A kept graph stood in for the host's code: its counts move on.
    let counts = turn == Turn::Launched;
    let opened = dt.filter(|_| opened);
    if let Some(dt) = opened.filter(|_| counts) {
        energy.advance_time_step(dt);
        gas.advance_time_levels();
    }
    energy.end_of_graph(gpu, end)?;
    let perf = s.end_of_graph(end, counts, opened)?;
    if let Some(dt) = dt {
        match (end.constraint, end.total_q) {
            (Some(c), _) => {
                gas.advance_p0_mixture(c, dt)?;
            }
            (None, Some(q)) => {
                gas.advance_p0(q, dt)?;
            }
            (None, None) => return Err(Error::Config("-graph: the step left no integral for p0 (SPEC-LIT 81.17)".into())),
        }
    }
    Ok(super::report_of(&perf, &end.scan, gas, 0))
}
