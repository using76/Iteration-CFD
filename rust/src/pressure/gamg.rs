// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The native GAMG as a pressure backend of its own - AMG-05.
//!
//! [`super::PbicgstabBackend`] already serves a case that names GAMG
//! (SPEC-LIT §141.7), and keeps its hierarchy only while the matrix is
//! bit for bit the one it was built from, so a pressure matrix that moves
//! every iteration costs one whole host build per solve. [`GamgBackend`]
//! is the backend the selector can measure against PBiCGStab, cuFFT and
//! AMGX (SPEC-LIT §141.8): the aggregation of §141.1 is built on the first
//! solve and KEPT; a later matrix is re-gathered through the kept plans
//! ((141.14)-(141.16)) with its smoothers and its coarsest factor set up
//! again ([`crate::amg::Gamg::regather`]).
//!
//! In the selector, the agreement trial is solved to the reference's
//! tolerance and builds the hierarchy (the set-up column); the timed solve
//! that follows re-gathers once more on the same matrix, so its time is a
//! time-loop solve's: download, re-gather and solve.
//!
//! The controls are the case's: a `p` entry that names GAMG is used as it
//! stands; any other keeps its solver (PBiCGStab or PCG) and its tolerance,
//! `relTol`, iteration limits and check interval, and takes the GAMG cycle
//! as its preconditioner (SPEC-LIT §141.8.2). A PCG entry on an asymmetric
//! system or cycle is refused by name, and `-permissive` runs it as
//! PBiCGStab.
//!
//! Provenance: ORIGINAL - the backend's caching policy and controls
//! mapping (*DESIGN*, SPEC-LIT §141.8) over the LITERATURE numerics of
//! `src/amg/` (Notay 2010; Saad 2003; SPEC-LIT §141.1-§141.5), each cited
//! there. OpenFOAM's GAMG was not opened. No GPL-licensed source was
//! consulted.

use std::time::Instant;

use crate::device::{DevBuf, Gpu};
use crate::error::{Error, Result};
use crate::ldu::{GpuLduMatrix, HostLduMatrix};
use crate::mesh::{GpuMesh, HostMesh};
use crate::solver::{
    self, LinearSolverKind, Preconditioner, SolverControls, SolverKernels, SolverPerformance,
    SolverWorkspace,
};
use crate::Scalar;

use super::{reference_controls, PressureBackend, SystemProbe};

/// The native aggregation multigrid as a pressure backend (SPEC-LIT §141.8).
pub struct GamgBackend {
    /// The case's own `p` entry, as handed to [`Self::new`].
    case: SolverControls,
    /// What a solve runs with, resolved by `setup` from `case` and the probe.
    run: SolverControls,
    /// The selector's agreement trial is running (SPEC-LIT §141.8).
    trial: bool,
    /// What a trial is solved to.
    trial_tolerance: Scalar,
    /// The next solve refreshes the hierarchy even on the held matrix, so
    /// the selector's timed solve after a trial pays what a solve in a
    /// time loop pays: the download and the re-gather (SPEC-LIT §141.8).
    stale: bool,
    kernels: Option<SolverKernels>,
    ws: Option<SolverWorkspace>,
    mesh: Option<HostMesh>,
    /// The matrix the attached hierarchy holds the values of.
    matrix: Option<HostLduMatrix>,
    builds: usize,
    regathers: usize,
    build_secs: f64,
    regather_secs: f64,
    last_setup_secs: Option<f64>,
}

impl GamgBackend {
    pub fn new(ctrl: SolverControls) -> Self {
        Self {
            case: ctrl,
            run: ctrl,
            trial: false,
            trial_tolerance: reference_controls().tolerance,
            stale: false,
            kernels: None,
            ws: None,
            mesh: None,
            matrix: None,
            builds: 0,
            regathers: 0,
            build_secs: 0.0,
            regather_secs: 0.0,
            last_setup_secs: None,
        }
    }

    /// SPEC-LIT §141.8.2 (T20-GAMG-01): the controls a solve runs with. An entry that names GAMG (solver or
    /// preconditioner, §141.7) is returned as it stands. Any other keeps its solver and every other field and takes
    /// the GAMG cycle as its preconditioner. A PCG entry the cycle cannot serve - the probe finds the system
    /// asymmetric, or nPreSweeps != nPostSweeps (§141.5) - is refused by name (R-GM1); -permissive substitutes
    /// PBiCGStab, the resolution this backend made before T20-GAMG-01.
    pub fn resolve_controls(case: &SolverControls, symmetric: bool) -> Result<SolverControls> {
        if names_gamg(case) {
            return Ok(*case);
        }
        let run = SolverControls { precon: Preconditioner::Gamg, ..*case };
        if case.solver != LinearSolverKind::PCG {
            return Ok(run);
        }
        let cycle = &case.gamg.cycle;
        let why = if !symmetric {
            "the pressure system is not symmetric".to_string()
        } else if cycle.n_pre != cycle.n_post {
            format!("nPreSweeps {} and nPostSweeps {} differ", cycle.n_pre, cycle.n_post)
        } else {
            return Ok(run);
        };
        let solver = crate::io::contract::unsupported_note(
            "solvers/p/solver",
            "PCG",
            &["PBiCGStab"],
            &format!("the GAMG backend runs the case's own solver with the GAMG cycle as its preconditioner (SPEC-LIT 141.8.2), and PCG needs a symmetric matrix and a symmetric cycle (SPEC-LIT 8.2, 141.5): {why}"),
            "PBiCGStab with the GAMG cycle as its preconditioner",
            LinearSolverKind::PBiCGStab,
        )?;
        Ok(SolverControls { solver, ..run })
    }

    /// The controls a solve runs with (after `setup`).
    pub fn run_controls(&self) -> &SolverControls {
        &self.run
    }

    /// How many hierarchies were built from an aggregation of their own.
    pub fn builds(&self) -> usize {
        self.builds
    }

    /// How many solves re-gathered the kept aggregation (SPEC-LIT §141.8).
    pub fn regathers(&self) -> usize {
        self.regathers
    }

    /// Wall seconds of every build, and of every re-gather, summed; each
    /// includes the matrix download.
    pub fn build_secs(&self) -> f64 {
        self.build_secs
    }

    pub fn regather_secs(&self) -> f64 {
        self.regather_secs
    }

    /// The level sizes of the attached hierarchy, finest first, if any.
    pub fn sizes(&self) -> Option<Vec<usize>> {
        self.ws.as_ref()?.gamg().map(|g| g.sizes())
    }

    /// One line for a run's end: builds, re-gathers and their mean cost.
    pub fn summary(&self) -> String {
        let mean = |s: f64, n: usize| if n == 0 { 0.0 } else { 1e3 * s / n as f64 };
        format!(
            "GAMG: {} aggregation(s) built, {:.2} ms each; {} re-gather(s) on the kept \
             aggregation, {:.2} ms each (SPEC-LIT 141.8)",
            self.builds,
            mean(self.build_secs, self.builds),
            self.regathers,
            mean(self.regather_secs, self.regathers)
        )
    }

    /// Attach a hierarchy holding `a`'s values. With `cacheAgglomeration`
    /// on: reuse when `a` is bit for bit the held matrix, re-gather it
    /// otherwise. Off: build on every solve, as §141.7's key says.
    fn refresh(&mut self, gpu: &Gpu, a: &GpuLduMatrix) -> Result<()> {
        let t0 = Instant::now();
        let host = HostLduMatrix::download(gpu, a)?;
        let same = |x: &[Scalar], y: &[Scalar]| {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
        };
        let attached = self.ws.as_ref().is_some_and(|w| w.gamg().is_some());
        let stale = std::mem::take(&mut self.stale);
        let cache = self.run.gamg.cache_agglomeration;
        if cache
            && attached
            && !stale
            && self.matrix.as_ref().is_some_and(|c| {
                same(&c.diag, &host.diag)
                    && same(&c.upper, &host.upper)
                    && same(&c.lower, &host.lower)
                    && same(&c.boundary_coeffs, &host.boundary_coeffs)
            })
        {
            return Ok(());
        }
        let not_set_up = || Error::Config("GAMG backend: setup() was not called".into());
        let hm = self.mesh.as_ref().ok_or_else(not_set_up)?;
        let w = self.ws.as_mut().ok_or_else(not_set_up)?;
        let permissive = crate::io::contract::permissive();
        let regather = cache && attached;
        if regather {
            let g = w.gamg.as_mut().ok_or_else(not_set_up)?;
            if let Err(e) = g.regather(gpu, hm, &host, permissive) {
                // A half-refreshed hierarchy is never used again.
                w.gamg = None;
                self.matrix = None;
                return Err(e);
            }
        } else {
            let g = crate::amg::Gamg::new_with_precision(
                gpu,
                hm,
                &host,
                &self.run.gamg.cycle,
                self.run.gamg.precision,
                permissive,
            )?;
            w.set_gamg(g)?;
        }
        gpu.sync()?;
        let secs = t0.elapsed().as_secs_f64();
        if regather {
            self.regathers += 1;
            self.regather_secs += secs;
        } else {
            self.builds += 1;
            self.build_secs += secs;
        }
        self.last_setup_secs = Some(secs);
        self.matrix = Some(host);
        Ok(())
    }
}

/// N1 when `case` names no GAMG and `run` takes the GAMG cycle as its preconditioner; `None` otherwise (an entry
/// that names GAMG, or a backend not yet set up, whose `run` is still the entry).
pub(super) fn note_for(case: &SolverControls, run: &SolverControls) -> Option<String> {
    if names_gamg(case) || run.precon != Preconditioner::Gamg {
        return None;
    }
    let g = if run.gamg == crate::io::case::GamgControls::default() {
        "its default settings (a GAMG key is read only beside an entry that names GAMG, SPEC-LIT 141.7)"
    } else {
        "the GAMG settings the controls carry"
    };
    let x = if run.solver == case.solver {
        String::new()
    } else {
        format!("; -permissive replaced the case's solver {}", case.solver.name())
    };
    Some(format!(
        "solvers/p runs as {} + GAMG on the GAMG backend: the GAMG cycle replaces the case's preconditioner {} and runs on {g}{x}; the tolerance, relTol and maxIter are the case's (SPEC-LIT 141.8.2)",
        run.solver.name(),
        case.precon.name()
    ))
}

/// The entry names GAMG as its solver or its preconditioner (SPEC-LIT §141.7).
fn names_gamg(c: &SolverControls) -> bool {
    c.solver == LinearSolverKind::Gamg || c.precon == Preconditioner::Gamg
}

impl PressureBackend for GamgBackend {
    fn name(&self) -> &'static str {
        "GAMG"
    }

    /// Any LDU system: the aggregation is algebraic (§141.1), and what it
    /// cannot coarsen it refuses by name in `solve`.
    fn applicable(&self, _probe: &SystemProbe) -> bool {
        true
    }

    fn setup(
        &mut self,
        gpu: &Gpu,
        hm: &HostMesh,
        m: &GpuMesh,
        probe: &SystemProbe,
    ) -> Result<()> {
        self.run = Self::resolve_controls(&self.case, probe.symmetric)?;
        self.kernels = Some(SolverKernels::new(gpu)?);
        self.ws = Some(SolverWorkspace::for_mesh(gpu, m)?);
        self.mesh = Some(hm.clone());
        self.matrix = None;
        Ok(())
    }

    fn solve(
        &mut self,
        gpu: &Gpu,
        p: &mut DevBuf<Scalar>,
        a: &GpuLduMatrix,
        m: &GpuMesh,
    ) -> Result<SolverPerformance> {
        self.refresh(gpu, a)?;
        let mut ctrl = self.run;
        if self.trial {
            let r = reference_controls();
            ctrl.tolerance = self.trial_tolerance;
            ctrl.rel_tol = r.rel_tol;
            ctrl.max_iter = r.max_iter;
            ctrl.min_iter = r.min_iter;
            ctrl.fixed_iters = false;
        }
        let not_set_up = || Error::Config("GAMG backend: setup() was not called".into());
        let k = self.kernels.as_ref().ok_or_else(not_set_up)?;
        let w = self.ws.as_mut().ok_or_else(not_set_up)?;
        solver::solve(gpu, k, p, a, m, w, &ctrl)
    }

    fn set_trial_tolerance(&mut self, tolerance: Scalar) {
        self.trial_tolerance = tolerance;
    }

    fn set_agreement_trial(&mut self, on: bool) {
        if self.trial && !on {
            self.stale = true;
        }
        self.trial = on;
    }

    fn setup_secs(&self) -> Option<f64> {
        self.last_setup_secs
    }

    fn run_summary(&self) -> Option<String> {
        Some(self.summary())
    }

    fn controls_note(&self) -> Option<String> {
        note_for(&self.case, &self.run)
    }

    /// The workspace's refined solution (SPEC-LIT §118.4), as for
    /// PBiCGStab, unless the run is `fixed_iters` outside a trial.
    #[cfg(feature = "single")]
    fn refined_solution(&self) -> Option<&DevBuf<f64>> {
        if self.run.fixed_iters && !self.trial {
            return None;
        }
        self.ws.as_ref()?.refined_solution()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::contract;

    fn entry(solver: LinearSolverKind, precon: Preconditioner) -> SolverControls {
        SolverControls { solver, precon, ..SolverControls::default() }
    }

    /// T20-GAMG-01 T-2 (SPEC-LIT §141.8.2, R-GM1): a PCG entry the GAMG
    /// cycle cannot serve - an asymmetric system, or nPreSweeps !=
    /// nPostSweeps - is refused by name; PBiCGStab is never refused; under
    /// -permissive the PCG entry runs as PBiCGStab, with the warning.
    #[test]
    fn a_pcg_entry_the_cycle_cannot_serve_is_refused_by_name() {
        let _g = contract::permissive_test_guard();
        contract::set_permissive(false);
        let pcg = entry(LinearSolverKind::PCG, Preconditioner::Dic);
        let note = "the GAMG backend runs the case's own solver with the GAMG cycle as its \
                    preconditioner (SPEC-LIT 141.8.2), and PCG needs a symmetric matrix and a \
                    symmetric cycle (SPEC-LIT 8.2, 141.5): the pressure system is not symmetric";
        match GamgBackend::resolve_controls(&pcg, false) {
            Err(Error::Refused(m)) => {
                assert!(
                    m.contains("solvers/p/solver: \"PCG\" is not supported by ofgpu; available: PBiCGStab"),
                    "{m}"
                );
                assert!(m.contains(note), "{m}");
                assert!(m.contains("-permissive"), "{m}");
            }
            other => panic!("row 1: expected Error::Refused, got {other:?}"),
        }
        let mut uneven = pcg;
        uneven.gamg.cycle.n_pre = 1;
        uneven.gamg.cycle.n_post = 3;
        match GamgBackend::resolve_controls(&uneven, true) {
            Err(Error::Refused(m)) => {
                assert!(m.contains("nPreSweeps 1 and nPostSweeps 3 differ"), "{m}")
            }
            other => panic!("row 2: expected Error::Refused, got {other:?}"),
        }
        let bicg = entry(LinearSolverKind::PBiCGStab, Preconditioner::Dic);
        let r = GamgBackend::resolve_controls(&bicg, false).expect("PBiCGStab is not refused");
        assert_eq!((r.solver, r.precon), (LinearSolverKind::PBiCGStab, Preconditioner::Gamg));

        contract::reset_warnings();
        contract::set_permissive(true);
        let r = GamgBackend::resolve_controls(&pcg, false);
        contract::set_permissive(false);
        let c = r.expect("-permissive substitutes PBiCGStab");
        assert_eq!((c.solver, c.precon), (LinearSolverKind::PBiCGStab, Preconditioner::Gamg));
        assert!(contract::warned("solvers/p/solver"));
    }
}
