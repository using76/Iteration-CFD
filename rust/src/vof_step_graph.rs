// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.

//! A whole step of [`Vof`] as one CUDA graph (SPD-04, `SPEC-LIT` 81.16).
//!
//! Provenance: written from `SPEC-LIT` sections 20.18, 81 and 113.6, this
//! repository's own. No GPL-licensed source was consulted.
//!
//! What is recorded is [`Vof::step_impl`] itself, by
//! [`crate::step_graph`]. The host still chooses the number of sub-cycles: it
//! knows it before the step where the step before measured the flux, and then
//! the step is one graph. A transfer between the phases adds a rate of its
//! own, of the step that starts; there the step is two graphs with one number
//! read between them. A graph is kept for each number of sub-cycles, and for
//! each way the layer's two pairs of buffers stand.

use cudarc::driver::DevicePtr;

use super::{Gather, Vof, VofPerformance};
use crate::device::{DevBuf, Gpu};
use crate::error::{Error, Result};
use crate::io::case::{LinearSolverKind, Preconditioner};
use crate::krylov::Outcome;
use crate::solver::{SolverControls, SolverPerformance};
use crate::step_graph::{self, Program, Slot, Table, SLOTS, SOLVE};
use crate::{Label, Scalar};

/// Graphs kept; past it the oldest goes.
const MOST: usize = 32;

/// What a graph was recorded for: another of any of these is another graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Key {
    /// Sub-cycles and the parts the layer's age is carried in; `None` for the
    /// first of two graphs, which comes before they are known.
    count: Option<(Label, Label)>,
    split: bool,
    each_step: bool,
    /// The frame turns.
    turns: bool,
    /// Where the layer's age and budget stand.
    layer: [u64; 2],
}

/// The graphs of a run's steps and the two arrays they share.
pub(super) struct VofStepGraph {
    held: Vec<(Key, Program)>,
    table: DevBuf<f64>,
    /// [`Gather`]'s block, then each solve's numbers.
    results: DevBuf<f64>,
    most_solves: usize,
    /// A step launched one by one has gone before, with this `each_step`: it
    /// made every buffer and module a step makes when it first needs it.
    ready: Option<bool>,
    /// Of the step being recorded.
    first: Key,
    count: Option<(Label, Scalar)>,
    launched: u64,
}

impl VofStepGraph {
    fn at(&self, key: &Key) -> Option<usize> {
        self.held.iter().position(|(k, _)| k == key)
    }

    fn keep(&mut self, key: Key, p: Program) {
        self.held.retain(|(k, _)| *k != key);
        if self.held.len() == MOST {
            self.held.remove(0);
        }
        self.held.push((key, p));
    }
}

/// Why a solve cannot be in the graph of a step.
fn refuse_solver(field: &str, c: &SolverControls) -> Result<()> {
    let gamg = c.solver == LinearSolverKind::Gamg || c.precon == Preconditioner::Gamg;
    if gamg {
        return Err(Error::Config(format!(
            "-graph: solvers/{field} names GAMG, whose hierarchy is gathered by the host in the middle of a step, and a \
             graph holds no work of the host; use preconditioner cartesianMG, DIC, DILU or Jacobi with -graph, or \
             leave -graph out (SPEC-LIT 81.16)"
        )));
    }
    if c.fixed_iters {
        return Err(Error::Config(format!(
            "-graph: solvers/{field} runs a fixed number of iterations, and the loop of a step's graph ends by the \
             solve's test; leave -graph out (SPEC-LIT 81.16)"
        )));
    }
    Ok(())
}

impl Vof<'_> {
    /// From the second step on, run the step as a graph (SPEC-LIT 81.16): the
    /// same launches and the same bits, sent at once. On a [`Gpu`] whose
    /// [`Gpu::use_step_kernels`] came before [`Vof::new`], and after every
    /// model is switched on: the graphs hold the models of their recording.
    /// Refuses by name what a graph cannot hold.
    pub fn enable_step_graph(&mut self, gpu: &Gpu) -> Result<()> {
        let refused = |why: &str| Err(Error::Config(format!("-graph: {why}; leave -graph out (SPEC-LIT 81.16)")));
        if cfg!(feature = "single") {
            return refused(
                "the single build refines every linear solve by a correction the host judges (SPEC-LIT 118.4), and a \
                 graph holds no decision of the host",
            );
        }
        if !gpu.has_step_kernels() {
            return Err(Error::Config("Vof::enable_step_graph: Gpu::use_step_kernels has to come before Vof::new".into()));
        }
        if self.bdf2.is_some() {
            return refused("ddtSchemes/default backward takes the step before into its coefficients, which no graph holds yet");
        }
        if self.ctrl.n_outer_correctors > 1 {
            return refused("nOuterCorrectors above 1 is not recorded yet");
        }
        if self.marangoni.is_some() {
            return refused("the Marangoni force (dSigmaDT) takes gravity in a unit that has no step kernels yet");
        }
        if self.gas_state_buffer().is_some() {
            return refused("vof.gasSpace has the state of its gas in a unit that has no step kernels yet");
        }
        if self.buoyancy.is_some() {
            return refused("vof.buoyancy takes gravity in a unit that has no step kernels yet");
        }
        if !(self.alpha.vof_rules.is_empty() && self.u.vof_rules.is_empty() && self.p_rgh.vof_rules.is_empty()) {
            return refused(
                "a boundary condition weighted by the phase fraction (SPEC-LIT 120.14) is worked out on the host in \
                 every step",
            );
        }
        if self.p_gamg.is_some() {
            refuse_solver("p_rgh", &SolverControls { solver: LinearSolverKind::Gamg, ..self.ctrl.p_solver.clone() })?;
        }
        refuse_solver("p_rgh", &self.ctrl.p_solver)?;
        if self.ctrl.momentum_predictor {
            refuse_solver("U", &self.ctrl.u_solver)?;
        }
        if let Some(e) = &self.energy {
            refuse_solver("T", &e.th.t_solver)?;
        }
        let pressure = self.ctrl.n_correctors.max(0) * (self.ctrl.n_non_orth_correctors.max(0) + 1);
        let most_solves = self.energy_solves() + 3 + pressure as usize;
        self.step_graph = Some(VofStepGraph {
            held: Vec::new(),
            table: gpu.zeros(SLOTS)?,
            results: gpu.zeros(Gather::LEN + SOLVE * most_solves)?,
            most_solves,
            ready: None,
            first: Key { count: None, split: false, each_step: false, turns: false, layer: [0; 2] },
            count: None,
            launched: 0,
        });
        Ok(())
    }

    /// The graphs recorded and kept, and how often one was launched.
    pub fn step_graphs(&self) -> Option<(usize, u64)> {
        self.step_graph.as_ref().map(|g| (g.held.len(), g.launched))
    }

    fn energy_solves(&self) -> usize {
        match (&self.energy, &self.phase_change) {
            (None, _) => 0,
            (_, Some(pc)) if pc.heat.is_some() => 2,
            _ => 1,
        }
    }

    /// The step as a graph, or `None` where it goes out one by one: without
    /// [`Self::enable_step_graph`], the first of a run, and the step that is
    /// being recorded.
    pub(super) fn step_by_graph(&mut self, gpu: &Gpu, dt: Scalar, nut: bool) -> Result<Option<VofPerformance>> {
        let each_step = self.each_step;
        let Some(g) = self.step_graph.as_mut() else { return Ok(None) };
        if step_graph::recording(gpu) {
            return Ok(None);
        }
        if nut {
            return Err(Error::Config(
                "-graph: a step beside a turbulence closure is not recorded yet; leave -graph out (SPEC-LIT 81.16)".into(),
            ));
        }
        if g.ready != Some(each_step) {
            g.ready = Some(each_step);
            return Ok(None);
        }

        let split = self.next_rate.is_none();
        let layer = self.phase_change.as_ref().and_then(|pc| pc.heat.as_ref()?.layer.as_ref());
        let first = Key {
            count: None,
            split,
            each_step,
            turns: self.motion.is_some_and(|s| s.turns()),
            layer: layer.map_or([0; 2], |l| l.standing(gpu)),
        };
        // The sub-cycles, if they can be known before anything is recorded.
        let mut count = None;
        if !split {
            count = Some(self.alpha_sub_cycles(gpu, dt)?);
        } else if self.launch_graph(gpu, dt, 1, &first)? {
            count = Some(self.count_of_graph(gpu, dt)?);
        }
        let kept = match count {
            Some((n_sub, co)) => self.launch_graph(gpu, dt, n_sub, &self.whole_key(first, n_sub, co))?,
            None => false,
        };
        if kept {
            self.after_a_graph(dt, count.expect("a graph was found by it").1);
        } else {
            count = Some(self.record(gpu, dt, first, count)?);
        }
        self.end_of_graph(gpu, dt, count.expect("the step is done")).map(Some)
    }

    fn whole_key(&self, first: Key, n_sub: Label, co: Scalar) -> Key {
        let layer = self.phase_change.as_ref().and_then(|pc| pc.heat.as_ref()?.layer.as_ref());
        let rounds = layer.map_or(1, |_| crate::vof_interface_layer::rounds(co));
        Key { count: Some((n_sub, rounds)), ..first }
    }

    /// Write the numbers of the step and launch the graph of `key`; `false`
    /// if there is none.
    fn launch_graph(&mut self, gpu: &Gpu, dt: Scalar, n_sub: Label, key: &Key) -> Result<bool> {
        let table = self.numbers_of(dt, n_sub);
        let g = self.step_graph.as_mut().expect("the caller has it");
        let Some(i) = g.at(key) else { return Ok(false) };
        table.write(gpu, &mut g.table)?;
        g.held[i].1.launch(gpu)?;
        g.launched += 1;
        Ok(true)
    }

    /// The count of sub-cycles from the rate the first of two graphs left.
    fn count_of_graph(&mut self, gpu: &Gpu, dt: Scalar) -> Result<(Label, Scalar)> {
        self.next_rate = Some(gpu.download(&self.ws.den)?[0]);
        self.alpha_sub_cycles(gpu, dt)
    }

    /// Every number of the step that is an argument of a kernel; the places a
    /// case does not use stay unset.
    fn numbers_of(&self, dt: Scalar, n_sub: Label) -> Table {
        let mut t = Table::new();
        t.set(Slot::Dt, 0, dt);
        t.set(Slot::PerDt, 0, 1.0 / dt);
        t.set(Slot::Dtau, 0, dt / n_sub as Scalar);
        let g = self.gravity();
        t.set3(Slot::Gravity, [f64::from(g.x), f64::from(g.y), f64::from(g.z)]);
        let zero = crate::DVec3::ZERO;
        let (c, w, dw) = self.motion.map_or((zero, zero, zero), |s| (s.centre, s.omega, s.omega_dot));
        for (at, v) in [(Slot::Centre, c), (Slot::Omega, w), (Slot::OmegaDot, dw)] {
            t.set3(at, [v.x, v.y, v.z]);
        }
        if let (Some(e), Some(pc)) = (&self.energy, &self.phase_change) {
            if let Some(h) = &pc.heat {
                for (k, rc) in [e.rc1, e.rc2].into_iter().enumerate() {
                    t.set(Slot::HeatPerDt, k, rc / dt);
                    t.set(Slot::DtPerHeat, k, dt / rc);
                }
                t.set(Slot::DtPerLatent, 0, dt / h.latent());
                let k = if self.thinc.is_some() { pc.k_dil } else { pc.kpc };
                t.set(Slot::DilationPerDt, 0, k / dt);
            }
        }
        t
    }

    fn start_recording(&mut self, gpu: &Gpu, dt: Scalar, n_sub: Label) -> Result<()> {
        let table = self.numbers_of(dt, n_sub);
        let g = self.step_graph.as_mut().expect("the caller has it");
        table.write(gpu, &mut g.table)?;
        let results = g.results.device_ptr(gpu.stream()).0 + 8 * Gather::LEN as u64;
        step_graph::start(gpu, table, &g.table, results, g.most_solves)
    }

    /// Record the step, or what is left of it where `count` is what the first
    /// of its two graphs, which has run, gave; and run what was recorded.
    fn record(&mut self, gpu: &Gpu, dt: Scalar, first: Key, count: Option<(Label, Scalar)>) -> Result<(Label, Scalar)> {
        let g = self.step_graph.as_mut().expect("the caller has it");
        (g.first, g.count) = (first, count);
        self.start_recording(gpu, dt, count.map_or(1, |c| c.0))?;
        let recorded = self.step_impl(gpu, dt, None).and_then(|_| step_graph::finish(gpu));
        let p = match recorded {
            Ok(p) => p,
            Err(e) => {
                step_graph::give_up(gpu);
                return Err(e);
            }
        };
        let (n_sub, co) = self.step_graph.as_ref().and_then(|g| g.count).expect("the alpha solve has it");
        let key = self.whole_key(first, n_sub, co);
        p.launch(gpu)?;
        let g = self.step_graph.as_mut().expect("the caller has it");
        g.launched += 1;
        g.keep(key, p);
        Ok((n_sub, co))
    }

    /// The count of the step being recorded; `None` where none is. Where the
    /// step is two graphs the first ends here.
    pub(super) fn count_in_graph(&mut self, gpu: &Gpu, dt: Scalar) -> Result<Option<(Label, Scalar)>> {
        if !step_graph::recording(gpu) {
            return Ok(None);
        }
        let Some(g) = self.step_graph.as_ref() else { return Ok(None) };
        let (first, count) = (g.first, g.count);
        if !first.split {
            return Ok(count);
        }
        let count = match count {
            // It has run; this was to come past its host code alone.
            Some(c) => {
                step_graph::give_up(gpu);
                c
            }
            None => {
                self.launch_courant(gpu)?;
                self.phase_change_courant(gpu, dt)?;
                self.launch_rate(gpu)?;
                let p = step_graph::finish(gpu)?;
                p.launch(gpu)?;
                let g = self.step_graph.as_mut().expect("it was there");
                g.launched += 1;
                g.keep(first, p);
                self.count_of_graph(gpu, dt)?
            }
        };
        self.step_graph.as_mut().expect("it was there").count = Some(count);
        self.start_recording(gpu, dt, count.0)?;
        Ok(Some(count))
    }

    /// Whether the step being recorded takes the block to the results it is
    /// read with.
    pub(super) fn block_in_graph(&mut self, gpu: &Gpu) -> Result<bool> {
        if !step_graph::recording(gpu) {
            return Ok(false);
        }
        let Self { gather, step_graph: Some(g), .. } = self else { return Ok(false) };
        gpu.stream().memcpy_dtod(&gather.block, &mut g.results.slice_mut(0..Gather::LEN))?;
        Ok(true)
    }

    /// What [`Self::step_impl`] leaves on the host, where a kept graph stood
    /// in for it.
    fn after_a_graph(&mut self, dt: Scalar, co: Scalar) {
        self.stress_live = false;
        self.moved();
        if let Some(l) = self.phase_change.as_mut().and_then(|pc| pc.heat.as_mut()?.layer.as_mut()) {
            l.stepped_on_the_card(co);
        }
        self.steps_taken += 1;
        self.dt_old = dt;
    }

    /// The step's one read: its block and the ends of its solves, in the
    /// order they were recorded.
    fn end_of_graph(&mut self, gpu: &Gpu, dt: Scalar, (n_sub, co): (Label, Scalar)) -> Result<VofPerformance> {
        let g = self.step_graph.as_ref().expect("the caller has it");
        let v = gpu.download(&g.results)?;
        let (_, last) = g.held.last().expect("a graph ran");
        // Every graph with solves in it has the same ones.
        let solves = g.held.iter().map(|(_, p)| &p.solves).find(|s| !s.is_empty()).unwrap_or(&last.solves);
        let ends = v[Gather::LEN..].chunks_exact(SOLVE).zip(solves);
        let ends = ends.map(|(v, s)| Outcome::of_step(v, s)).collect::<Result<Vec<_>>>()?;
        let block = std::array::from_fn(|i| v[i]);
        let continuity_error = self.close_the_end(&block, dt)?;

        let (energy, rest) = ends.split_at(self.energy_solves());
        let (u, p) = rest.split_at(if self.ctrl.momentum_predictor { 3 } else { 0 });
        p.iter().for_each(|p| self.say_if_short(p));
        let mut u_perf = [SolverPerformance::default(); 3];
        u_perf[..u.len()].copy_from_slice(u);
        Ok(VofPerformance {
            u: u_perf,
            p_rgh: p.last().copied().unwrap_or_default(),
            n_sub_cycles: n_sub,
            alpha_courant: co,
            continuity_error,
            energy: energy.iter().copied().reduce(super::worse),
            n_outer: 1,
        })
    }
}
