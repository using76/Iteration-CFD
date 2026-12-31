// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.

//! A whole step of `ofgpu-lowmach` as one CUDA graph (SPD-04b, `SPEC-LIT`
//! 81.17).
//!
//! Provenance: written from `SPEC-LIT` sections 25, 81.16, 113.6 and 133.10,
//! this repository's own. No GPL-licensed source was consulted.
//!
//! What is recorded is the driver's own step, by [`crate::step_graph`]: the
//! turbulence model, the outer iteration and the numbers the step is judged
//! by. What the host reads in the middle of a step launched one by one -
//! the end of each solve, the largest flux imbalance, the integrals the
//! pressure of a sealed domain goes by, the scan of the fields - is left
//! among the results and read once, at the step's end ([`StepEnd`]); while
//! the step is recorded the host's code goes on with values that change
//! nothing, and what it does with the real ones is done after the read.
//!
//! The numbers of the step are the thermodynamic pressure at its three
//! levels and its rate. The time step is one number for the whole run and
//! stands in the graph.

use std::ops::Range;

use crate::device::{DevBuf, Gpu};
use crate::energy::{ConstraintIntegrals, GasState, StepScan};
use crate::error::{Error, Result};
use crate::krylov::Outcome;
use crate::solver::{SolverControls, SolverPerformance};
use crate::step_graph::{self, Left, Program, SLOTS, SOLVE};
use crate::Scalar;

/// Numbers there is room for among the results of a step: two sums of 1,024
/// parts and some 500 solves. What is read is what a step leaves.
const ROOM: usize = 8192;

/// What is to be done with the step that begins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Turn {
    /// Launch it one by one: the first step of a run, which makes every
    /// buffer and module a step makes when it first needs it.
    OneByOne,
    /// Run its code, which is now recorded, and then [`StepGraph::run`].
    Record,
    /// Its graph has been launched; [`StepGraph::end`] is next.
    Launched,
}

/// What a step left for the host, in the numbers a step launched one by one
/// reads in its middle.
#[derive(Debug, Clone, Copy)]
pub struct StepEnd {
    pub u: [SolverPerformance; 3],
    /// Of the last pressure solve.
    pub p: SolverPerformance,
    pub continuity_error: Scalar,
    /// Where a cp field may not be used: `Energy::set_cp_field`'s judgement.
    pub cp_refused: Option<[u64; 2]>,
    /// Of a mixture, for (133.22).
    pub constraint: Option<ConstraintIntegrals>,
    /// The sources' integral plus the conduction's, W, for (25.2).
    pub total_q: Option<Scalar>,
    pub scan: StepScan,
}

/// The graphs of a run's steps, one for each shape a step has, their table
/// and their results.
pub struct StepGraph {
    held: Vec<(u32, Program)>,
    /// The shape of the step that is being made.
    shape: u32,
    table: DevBuf<f64>,
    results: DevBuf<f64>,
    ready: bool,
    recording: bool,
    launched: u64,
}

fn refused(why: &str) -> Error {
    Error::Config(format!("-graph: {why}; leave -graph out (SPEC-LIT 81.17)"))
}

/// Why the solve of `field` cannot be in the graph of a step.
pub fn refuse_solver(field: &str, c: &SolverControls) -> Result<()> {
    step_graph::refuse_solver(field, c)
}

impl StepGraph {
    /// On a [`Gpu`] whose [`Gpu::use_step_kernels`] came before every solver
    /// of the run.
    pub fn new(gpu: &Gpu) -> Result<Self> {
        if cfg!(feature = "single") {
            return Err(refused(
                "the single build refines every linear solve by a correction the host judges (SPEC-LIT 118.4), and a \
                 graph holds no decision of the host",
            ));
        }
        if !gpu.has_step_kernels() {
            return Err(Error::Config("StepGraph::new: Gpu::use_step_kernels has to come before the solvers".into()));
        }
        Ok(Self {
            held: Vec::new(),
            shape: 0,
            table: gpu.zeros(SLOTS)?,
            results: gpu.zeros(ROOM)?,
            ready: false,
            recording: false,
            launched: 0,
        })
    }

    /// The graphs kept, and how often one was launched.
    pub fn count(&self) -> (usize, u64) {
        (self.held.len(), self.launched)
    }

    /// Begin a step of `gas`: launch its graph, or start to record it.
    /// `opens`: the step opens a time step, so that the pressure's levels
    /// move on. `shape`: steps of one number launch the same kernels.
    pub fn begin(&mut self, gpu: &Gpu, gas: &GasState, opens: bool, shape: u32) -> Result<Turn> {
        if !self.ready {
            self.ready = true;
            return Ok(Turn::OneByOne);
        }
        let table = gas.numbers_of_step(opens);
        table.write(gpu, &mut self.table)?;
        self.shape = shape;
        if let Some(p) = self.kept() {
            p.launch(gpu)?;
            self.launched += 1;
            return Ok(Turn::Launched);
        }
        step_graph::start(gpu, table, &self.table, &self.results, 0)?;
        self.recording = true;
        Ok(Turn::Record)
    }

    /// The step was recorded: launch it, and keep it for the steps to come.
    pub fn run(&mut self, gpu: &Gpu) -> Result<()> {
        self.recording = false;
        let p = step_graph::finish(gpu)?;
        p.launch(gpu)?;
        self.launched += 1;
        self.held.push((self.shape, p));
        Ok(())
    }

    fn kept(&self) -> Option<&Program> {
        self.held.iter().find(|(s, _)| *s == self.shape).map(|(_, p)| p)
    }

    /// The step's one read. An error is the one a step launched one by one
    /// would have ended with in its middle.
    pub fn end(&mut self, gpu: &Gpu) -> Result<StepEnd> {
        let p = self.kept().ok_or_else(|| Error::Config("StepGraph::end: no step was launched".into()))?;
        let v = gpu.download_part(&self.results, 0..p.used)?;
        let ends = p.solves.iter().map(|s| Outcome::of_step(&v[s.at..s.at + SOLVE], s)).collect::<Result<Vec<_>>>()?;
        let at = |w: Left| -> Option<Range<usize>> { p.left.iter().find(|(l, _)| *l == w).map(|(_, r)| r.clone()) };
        let need = |w: Left| at(w).ok_or_else(|| Error::Config(format!("StepGraph::end: the step left no {w:?} (SPEC-LIT 81.17)")));
        let sum = |r: Range<usize>| v[r].iter().sum::<f64>();
        let mut u = [SolverPerformance::default(); 3];
        if let Some(r) = at(Left::Momentum) {
            u.copy_from_slice(&ends[r]);
        }
        Ok(StepEnd {
            u,
            p: ends[need(Left::Pressure)?.start],
            continuity_error: at(Left::Continuity).map_or(0.0, |r| v[r.start] as Scalar),
            cp_refused: at(Left::CpRefused).map(|r| [v[r.start].to_bits(), v[r.start + 1].to_bits()]),
            constraint: match (at(Left::Dilatation), at(Left::InvGamma)) {
                (Some(d), Some(g)) => Some(ConstraintIntegrals { dilatation: sum(d), inv_gamma_volume: sum(g) }),
                _ => None,
            },
            total_q: match (at(Left::SourceQ), at(Left::ConductionQ)) {
                (Some(s), Some(c)) => Some(v[s.start] as Scalar + v[c.start] as Scalar),
                _ => None,
            },
            scan: StepScan::of(&v[need(Left::Scan)?]),
        })
    }
}

impl Drop for StepGraph {
    fn drop(&mut self) {
        // A step whose recording failed ends the run; its half graph goes.
        if self.recording {
            step_graph::abandon();
        }
    }
}
