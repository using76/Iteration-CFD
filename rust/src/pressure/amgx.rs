// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! NVIDIA AMGX as a pressure backend, behind the `amgx` Cargo feature.
//!
//! # Why it is a feature, and why the feature is off
//!
//! AMGX is not installed anywhere and does not ship with the CUDA toolkit; it
//! has to be built from source. NVIDIA's own notes put Windows support at
//! "very limited", and the newest toolkit they list as verified is CUDA 12.2
//! against this machine's 13.3. A build that may not succeed cannot be a hard
//! dependency of a crate whose test suite has to stay green, so:
//!
//! * the feature is **off by default**;
//! * with it off the crate compiles and every test passes, and this file still
//!   provides an [`AmgxBackend`] so the selector can list it;
//! * with it off the backend reports itself *unavailable*, with the reason,
//!   rather than silently not being a candidate. "AMGX was never tried" and
//!   "AMGX is not compiled in" are different facts and the decision table says
//!   which one it is.
//!
//! If the build fails, that is a reported outcome, not a broken repository.
//!
//! As it happens the build did succeed here - AMGX 2.5.0 against CUDA 13.x -
//! and the backend runs and agrees with PBiCGStab. It stays behind the feature
//! anyway: what is verified is one build on one machine, and a crate that
//! cannot be compiled without a from-source dependency is a crate most people
//! cannot compile.
//!
//! # Building it
//!
//! Nothing is linked at build time any more: the library is opened at RUN
//! time with `libloading` (SPEC-LIT §141.20), so `--features amgx` compiles
//! on a machine that has no AMGX at all, and absence there is reported -
//! "AMGX library not loaded: tried ..." - not a link error. The recipe that
//! builds the DLL is `../tools/amgx/build.cmd`. At run time the search is:
//!
//! ```text
//! AMGX_DLL set:            that file, alone
//! else AMGX_DIR set at D:  D/<file>, D/bin/, D/lib/, D/build/, D/build/Release/
//! else:                    the bare name, so the system loader searches PATH
//! ```
//!
//! `OFGPU_REQUIRE_AMGX=1` makes absence an error; without it absence prints
//! "AMGX not loaded, skipped: ..." and the run goes on without AMGX.
//!
//! # The set-up, and keeping its structure (SPEC-LIT §141.21)
//!
//! The AMG hierarchy depends on the coefficient values and `rAUf` changes
//! every outer iteration, so every solve needs a set-up. AMX-01 called
//! `AMGX_solver_setup` each time, a full rebuild that was most of AMGX's
//! time on the plume-sized matrix. Now the config carries
//! `amg:structure_reuse_levels=-1` ([`REUSE_KEY`]) and every solve after a
//! session's first calls `AMGX_solver_resetup`: the coarsening, the
//! prolongation and the restriction are kept and only the Galerkin coarse
//! operators, the smoothers and the coarsest solve are recomputed from the
//! new matrix. `OFGPU_AMGX_REUSE=0` turns that off - no key, a full
//! `AMGX_solver_setup` per solve, the AMX-01 behaviour - so the two can be
//! measured against each other. The key is never paired with
//! `AMGX_solver_setup`: with `-1` that call returns at once on a matrix it
//! has seen, and the hierarchy, values included, would be the first
//! matrix's for the whole run.
//!
//! # What it is fed
//!
//! The CSR that [`crate::ldu::CsrPattern`] already builds. That permutation
//! exists precisely so an external solver can consume the matrix without the
//! host ever seeing it: [`crate::ldu_ops::csr_fill`] gathers the LDU
//! coefficients into `val` on the device, and AMGX's `AMGX_matrix_upload_all`
//! copies with `cudaMemcpyDefault`, which under unified addressing accepts a
//! device pointer. So the matrix goes device to device.
//!
//! # The case's stopping rule (SPEC-LIT §161.28)
//!
//! [`AmgxBackend::for_case`] is the backend `ofgpu-lowmach -backend amgx`
//! builds: [`CASE_METHOD`] - PCG preconditioned by one V cycle of
//! aggregation AMG - stopped by the case's own rule. The native solver stops
//! when `||b - A x||_1 <= max(tolerance * nf, relTol * ||b - A x0||_1)`,
//! with `nf` SPEC-LIT §8.4's normalisation, and AMGX documents only an
//! ABSOLUTE test against one tolerance fixed when the solver is created. So
//! each solve forms `nf` and the initial residual with the native kernels,
//! takes that threshold `tau` (161.28a), hands AMGX
//! `A y = b / tau` from `y0 = x0 / tau`, asks for `||b/tau - A y||_1 < 1`
//! and takes `x = tau y` (161.28b). The matrix is not scaled, so a matrix
//! that has not changed since the last set-up - the PISO correctors of one
//! time step share it - keeps its hierarchy without a set-up (161.28c). A
//! closed room's matrix is singular and is grounded at one cell (161.28d).
//! The solve's residuals are measured again with the native kernels, in
//! §8.4's measure, so the two backends report the same number.
//!
//! # What it cannot represent
//!
//! The CSR carries `diag`, `upper` and `lower` only. A cyclic patch's
//! `boundary_coeffs` never enters it - `Amul` applies that term separately
//! against the cell across the interface - so a mesh with a coupled patch
//! would hand AMGX a *different matrix* from the one PBiCGStab solves.
//! [`AmgxBackend::setup`] refuses in that case rather than producing an answer
//! that would then be silently one boundary term short.
//!
//! Provenance: ORIGINAL - the AMGX backend, behind the `amgx` feature. AMGX
//! itself is NVIDIA's and BSD-3-Clause; it is linked, not vendored, and is
//! recorded in `../NOTICE`. Nothing of its source is reproduced here.
//! `PROVENANCE.md` carries the row. No GPL-licensed source was consulted.

use crate::device::{DevBuf, Gpu};
use crate::error::{Error, Result};
use crate::io::case::{Preconditioner, SolverControls};
use crate::ldu::GpuLduMatrix;
use crate::mesh::{GpuMesh, HostMesh};
use crate::solver::SolverPerformance;
use crate::Scalar;

use super::{PressureBackend, SystemProbe};

/// Below this many cells an algebraic multigrid hierarchy cannot pay for its
/// own setup whatever the machine, so the backend declines rather than wasting
/// a trial solve on it.
///
/// This is a FLOOR, not a crossover. Above it the selector still decides by
/// measurement; a hardcoded crossover is exactly what
/// [`super::choose_pressure_backend`] exists to avoid.
pub const MIN_CELLS: usize = 20_000;

/// The solver configuration handed to AMGX.
///
/// Conjugate gradients preconditioned by one classical-AMG V cycle - AMGX's
/// own `PCG_CLASSICAL_V_JACOBI.json`, spelled out inline so it is visible here
/// rather than in a file nobody reads and so the crate needs no data files at
/// run time.
///
/// Two settings matter for the selector and are set with it in mind:
///
/// * `convergence=RELATIVE_INI` with `tolerance=1e-12`. The default `1e-6`
///   would leave an answer about `1e-6` from the reference, which the
///   agreement gate would then - correctly - throw out. A backend has to be
///   asked for an answer good enough to be verified.
/// * `store_res_history=1`, without which
///   `AMGX_solver_get_iteration_residual` throws and AMGX prints a stack trace
///   to stderr on every solve.
pub const DEFAULT_CONFIG: &str = concat!(
    "config_version=2,",
    "solver(main)=PCG,",
    "main:max_iters=1000,",
    "main:tolerance=1e-12,",
    "main:norm=L2,",
    "main:convergence=RELATIVE_INI,",
    "main:monitor_residual=1,",
    "main:store_res_history=1,",
    "main:print_solve_stats=0,",
    "main:obtain_timings=0,",
    "main:preconditioner(amg)=AMG,",
    "amg:algorithm=CLASSICAL,",
    "amg:interpolator=D2,",
    "amg:max_iters=1,",
    "amg:cycle=V,",
    "amg:presweeps=1,",
    "amg:postsweeps=1,",
    "amg:max_levels=50,",
    "amg:smoother(jac)=BLOCK_JACOBI,",
    "amg:monitor_residual=0,",
    "amg:print_solve_stats=0,",
    "amg:print_grid_stats=0",
);

/// SPEC-LIT §141.8.2 (T20-GAMG-01 ADDENDUM 1): the line N3 for an AMGX backend configured with `config`.
pub(crate) fn amgx_note(config: &str) -> String {
    let what = if config == DEFAULT_CONFIG {
        "AMGX's PCG preconditioned by one classical-AMG V-cycle, to an L2 residual 1e-12 times the initial one or 1000 iterations, its own configuration"
    } else {
        "the AMGX configuration it was given"
    };
    format!(
        "solvers/p is not read on the AMGX backend: it runs {what} (SPEC-LIT 141.20), so the case's solver, preconditioner, tolerance, relTol, maxIter, minIter and checkInterval, and a -fixedIters count, do not apply (SPEC-LIT 141.8.2)"
    )
}

/// [`amgx_note`]'s counterpart for a backend that carries the case's rule
/// (SPEC-LIT §161.28): what of `solvers/p` is read and what is not.
pub(crate) fn case_note(rule: &CaseRule) -> String {
    let method = match std::env::var("OFGPU_AMGX_CONFIG") {
        Ok(v) if !v.trim().is_empty() => "the method of OFGPU_AMGX_CONFIG",
        _ => "PCG with one V cycle of aggregation AMG",
    };
    #[cfg(feature = "amgx")]
    let from = library().map(|p| format!(" from {}", p.display())).unwrap_or_default();
    #[cfg(not(feature = "amgx"))]
    let from = "";
    format!(
        "pressure backend: AMGX{from}, {method}, to the case's tolerance {:e}, relTol {:e} and maxIter {} \
         of solvers/p; its solver, preconditioner and checkInterval are not read (SPEC-LIT §161.28)",
        rule.tolerance, rule.rel_tol, rule.max_iter
    )
}

/// The key that keeps AMGX's hierarchy structure across solves (SPEC-LIT
/// §141.21): `-1` reuses every level's coarsening, prolongation and
/// restriction on `AMGX_solver_resetup`, and the Galerkin coarse operators
/// are recomputed. `amg` is [`DEFAULT_CONFIG`]'s preconditioner scope.
pub const REUSE_KEY: &str = "amg:structure_reuse_levels=-1";

/// The configuration a session is created with: `base`, plus [`REUSE_KEY`]
/// when reuse is on (SPEC-LIT §141.21).
pub fn config_for(base: &str, reuse: bool) -> String {
    if reuse {
        format!("{base},{REUSE_KEY}")
    } else {
        base.to_string()
    }
}

/// `OFGPU_AMGX_REUSE`'s rule (SPEC-LIT §141.21, *DESIGN*): the value `0`,
/// and only `0`, turns the structure reuse off; unset or anything else
/// leaves it on.
pub fn reuse_from(v: Option<&std::ffi::OsStr>) -> bool {
    v.is_none_or(|v| v != "0")
}

/// [`reuse_from`] of the process environment.
pub fn reuse_requested() -> bool {
    reuse_from(std::env::var_os("OFGPU_AMGX_REUSE").as_deref())
}

/// SPEC-LIT §161.28: the case's `p` controls as AMGX honours them - the
/// stopping rule of (161.28a) and the iteration cap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaseRule {
    /// `tolerance`, on SPEC-LIT §8.4's normalised residual.
    pub tolerance: Scalar,
    /// `relTol`, on the ratio to the solve's own initial residual; `0` is
    /// off, as in the native test.
    pub rel_tol: Scalar,
    /// `maxIter`, AMGX's `max_iters`.
    pub max_iter: usize,
}

impl CaseRule {
    /// The case's controls, or a refusal naming the one that cannot be
    /// carried (SPEC-LIT §161.28): `minIter` (AMGX has no minimum), a cap
    /// below one iteration, and a rule with neither test on (the scaled
    /// system's threshold would be zero).
    pub fn from_controls(ctrl: &SolverControls) -> Result<Self> {
        let who = "-backend amgx (SPEC-LIT §161.28)";
        if ctrl.min_iter > 0 {
            return Err(Error::Config(format!(
                "{who}: the p solver's minIter {} cannot be carried - AMGX stops at the \
                 first iteration that meets its test and has no minimum; drop minIter \
                 or use -backend pbicgstab",
                ctrl.min_iter
            )));
        }
        if ctrl.max_iter < 1 {
            return Err(Error::Config(format!(
                "{who}: the p solver's maxIter is {}; AMGX needs at least one iteration",
                ctrl.max_iter
            )));
        }
        if ctrl.precon == Preconditioner::CartesianMg {
            return Err(Error::Config(format!(
                "{who}: solvers/p names `preconditioner cartesianMG`, which AMGX does not run. \
                 On a full box keep it and leave -backend amgx out, and on any other mesh name DIC in \
                 its place, which -backend amgx leaves unread"
            )));
        }
        let pos = |v: Scalar| v > 0.0 && v.is_finite();
        if !pos(ctrl.tolerance) && !pos(ctrl.rel_tol) {
            return Err(Error::Config(format!(
                "{who}: the p solver's tolerance {} and relTol {} leave no stopping test; \
                 AMGX is asked for ||r||_1 < tau with tau = max(tolerance nf, relTol \
                 ||r0||_1), (161.28a), which needs one of them positive",
                ctrl.tolerance, ctrl.rel_tol
            )));
        }
        Ok(Self {
            tolerance: if pos(ctrl.tolerance) { ctrl.tolerance } else { 0.0 },
            rel_tol: if pos(ctrl.rel_tol) { ctrl.rel_tol } else { 0.0 },
            max_iter: ctrl.max_iter as usize,
        })
    }

    /// (161.28a): the L1 threshold the native test compares the residual
    /// sum with, from the solve's §8.4 factor `nf` and initial residual sum
    /// `r0`.
    pub fn threshold(&self, nf: f64, r0: f64) -> f64 {
        let abs = f64::from(self.tolerance) * nf;
        if self.rel_tol > 0.0 {
            abs.max(f64::from(self.rel_tol) * r0)
        } else {
            abs
        }
    }
}

/// SPEC-LIT §161.28: the method `-backend amgx` solves with - conjugate
/// gradients preconditioned by one V cycle of AMGX's aggregation AMG
/// (unsmoothed aggregation by graph matching into aggregates of about
/// [`CASE_SELECTOR`]'s size, the AMGX reference manual's Aggregation Multigrid), one Jacobi
/// sweep before and after on every level - a symmetric cycle, as conjugate
/// gradients need - and a dense LU on the coarsest. Chosen over
/// [`DEFAULT_CONFIG`]'s classical AMG, measured on the roadster drop in
/// SPEC-LIT §161.28: its re-set-up is about a fifth of classical's and it
/// holds about half the extra device memory, for four times the
/// iterations. `determinism_flag=1` (the manual's General Settings): the aggregation's
/// matching is randomised, and without the flag two runs of one case take
/// different iteration counts and write different fields; with it they take
/// the same counts, at no cost measurable here, and two 10-step runs wrote
/// the same fields (a 40-step pair still differed in the sixth digit of `p`,
/// SPEC-LIT §161.30). The stopping keys are not here:
/// [`case_config`] appends the case's.
pub const CASE_METHOD: &str = concat!(
    "config_version=2,",
    "determinism_flag=1,",
    "solver(main)=PCG,",
    "main:monitor_residual=1,",
    "main:store_res_history=1,",
    "main:print_solve_stats=0,",
    "main:obtain_timings=0,",
    "main:preconditioner(amg)=AMG,",
    "amg:algorithm=AGGREGATION,",
    "amg:selector=SIZE_8,",
    "amg:max_iters=1,",
    "amg:cycle=V,",
    "amg:presweeps=1,",
    "amg:postsweeps=1,",
    "amg:max_levels=50,",
    "amg:smoother(jac)=BLOCK_JACOBI,",
    "amg:coarse_solver=DENSE_LU_SOLVER,",
    "amg:monitor_residual=0,",
    "amg:print_solve_stats=0,",
    "amg:print_grid_stats=0",
);

/// [`CASE_METHOD`]'s aggregate size, named for the documentation.
pub const CASE_SELECTOR: &str = "SIZE_8";

/// The four keys (161.28b) owns: whatever a method string says about them is
/// dropped and the case's appended.
const CASE_RULE_KEYS: [&str; 4] =
    ["main:max_iters", "main:tolerance", "main:norm", "main:convergence"];

/// SPEC-LIT §161.28: `method` (default [`CASE_METHOD`]; `OFGPU_AMGX_CONFIG`
/// replaces it, see [`case_method`]) with the stopping rule of (161.28b) -
/// the L1 norm, the ABSOLUTE test, tolerance `1` on the scaled pair - and
/// `max_iters` the case's `maxIter`. Any of those four keys the method
/// names is dropped first, so the case's rule is the one AMGX reads.
pub fn case_config_from(method: &str, max_iter: usize) -> String {
    let mut parts: Vec<String> = method
        .split(',')
        .map(str::trim)
        .filter(|kv| !kv.is_empty())
        .filter(|kv| {
            let key = kv.split('=').next().unwrap_or("").trim();
            !CASE_RULE_KEYS.contains(&key)
        })
        .map(str::to_string)
        .collect();
    parts.push(format!("main:max_iters={max_iter}"));
    parts.push("main:tolerance=1".to_string());
    parts.push("main:norm=L1".to_string());
    parts.push("main:convergence=ABSOLUTE".to_string());
    parts.join(",")
}

/// The method of a `-backend amgx` run: `OFGPU_AMGX_CONFIG` when set and
/// not empty - an AMGX config string whose main solver is scoped `main` -
/// else [`CASE_METHOD`].
pub fn case_method() -> String {
    match std::env::var("OFGPU_AMGX_CONFIG") {
        Ok(v) if !v.trim().is_empty() => v,
        _ => CASE_METHOD.to_string(),
    }
}

/// [`case_config_from`] on [`case_method`].
pub fn case_config(max_iter: usize) -> String {
    case_config_from(&case_method(), max_iter)
}

// ==========================================================================
//  Finding the library (compiled in BOTH feature states)
// ==========================================================================

/// The shared-library file name the backend opens (SPEC-LIT §141.20): the
/// shared build, which is the only AMGX build that exports the C API.
#[cfg(windows)]
pub const LIB_NAME: &str = "amgxsh.dll";
#[cfg(not(windows))]
pub const LIB_NAME: &str = "libamgxsh.so";

/// The run-time search of SPEC-LIT §141.20, on fixed inputs so it can be
/// tested without touching the environment. An explicit setting is used
/// ALONE, so a typo never loads a different copy of the library from
/// somewhere else; the empty string counts as unset.
pub fn candidates_from(
    dll: Option<&std::ffi::OsStr>,
    dir: Option<&std::ffi::OsStr>,
) -> Vec<std::path::PathBuf> {
    if let Some(dll) = dll.filter(|v| !v.is_empty()) {
        return vec![std::path::PathBuf::from(dll)];
    }
    if let Some(dir) = dir.filter(|v| !v.is_empty()) {
        let d = std::path::PathBuf::from(dir);
        return vec![
            d.join(LIB_NAME),
            d.join("bin").join(LIB_NAME),
            d.join("lib").join(LIB_NAME),
            d.join("build").join(LIB_NAME),
            d.join("build").join("Release").join(LIB_NAME),
        ];
    }
    vec![std::path::PathBuf::from(LIB_NAME)]
}

/// [`candidates_from`] on this process's `AMGX_DLL` and `AMGX_DIR`.
pub fn candidates() -> Vec<std::path::PathBuf> {
    candidates_from(
        std::env::var_os("AMGX_DLL").as_deref(),
        std::env::var_os("AMGX_DIR").as_deref(),
    )
}

/// `true` iff the value is exactly `1` - SPEC-LIT §141.20's "the value `1`,
/// and only `1`, makes absence a failure".
pub fn require_from(v: Option<&std::ffi::OsStr>) -> bool {
    v == Some(std::ffi::OsStr::new("1"))
}

/// [`require_from`] on this process's `OFGPU_REQUIRE_AMGX`.
pub fn required() -> bool {
    require_from(std::env::var_os("OFGPU_REQUIRE_AMGX").as_deref())
}

/// What absence means: required is an error naming the switch, not required
/// is a printed skip and `Ok(false)` - the convention of a machine without
/// a card.
pub fn absence_verdict(required: bool, reason: &str) -> Result<bool> {
    if required {
        return Err(Error::Config(format!("OFGPU_REQUIRE_AMGX=1 but {reason}")));
    }
    eprintln!("AMGX not loaded, skipped: {reason}");
    Ok(false)
}

/// `Ok(true)` when the AMGX library is loaded in this process; otherwise
/// the [`absence_verdict`] for the reason it is not. A device test that
/// needs AMGX starts with `require_loaded()?` and gets a real failure under
/// `OFGPU_REQUIRE_AMGX=1`, a vacuous pass without it.
pub fn require_loaded() -> Result<bool> {
    #[cfg(feature = "amgx")]
    match imp::api() {
        Ok(_) => Ok(true),
        Err(reason) => absence_verdict(required(), &reason),
    }
    #[cfg(not(feature = "amgx"))]
    {
        absence_verdict(required(), "feature 'amgx' not enabled")
    }
}

/// NVIDIA AMGX.
pub struct AmgxBackend {
    config: String,
    /// Keep the hierarchy structure across solves (SPEC-LIT §141.21).
    reuse: bool,
    /// SPEC-LIT §161.28: the case's stopping rule, carried by scaling; `None`
    /// is [`DEFAULT_CONFIG`]'s own relative test, the selector's backend.
    rule: Option<CaseRule>,
    #[cfg(feature = "amgx")]
    inner: Option<imp::Session>,
    #[cfg(not(feature = "amgx"))]
    _unused: (),
}

impl Default for AmgxBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl AmgxBackend {
    pub fn new() -> Self {
        Self::with_config(DEFAULT_CONFIG)
    }

    pub fn with_config(config: &str) -> Self {
        Self {
            config: config.to_string(),
            reuse: reuse_requested(),
            rule: None,
            #[cfg(feature = "amgx")]
            inner: None,
            #[cfg(not(feature = "amgx"))]
            _unused: (),
        }
    }

    /// SPEC-LIT §161.28: the backend that solves with the case's `p`
    /// controls - [`case_config`] and the scaled system of (161.28b), its
    /// residuals reported in SPEC-LIT §8.4's measure. Refused by name when
    /// the controls cannot be carried ([`CaseRule::from_controls`]).
    pub fn for_case(ctrl: &SolverControls) -> Result<Self> {
        let rule = CaseRule::from_controls(ctrl)?;
        let mut b = Self::with_config(&case_config(rule.max_iter));
        b.rule = Some(rule);
        Ok(b)
    }

    /// The case's rule this backend carries, if [`Self::for_case`] built it.
    pub fn case_rule(&self) -> Option<CaseRule> {
        self.rule
    }

    pub fn config(&self) -> &str {
        &self.config
    }

    /// The backend with the structure reuse of SPEC-LIT §141.21 set by the
    /// caller instead of by `OFGPU_AMGX_REUSE`. Takes effect at the next
    /// `setup`.
    pub fn with_reuse(mut self, on: bool) -> Self {
        self.reuse = on;
        self
    }

    /// Whether the next session keeps the hierarchy structure (§141.21).
    pub fn reuse(&self) -> bool {
        self.reuse
    }

    /// The current session's (full set-ups, re-set-ups on the kept
    /// structure), (141.21a)-(141.21c). `(0, 0)` before the first solve,
    /// and always without the feature.
    pub fn setup_counts(&self) -> (usize, usize) {
        #[cfg(feature = "amgx")]
        if let Some(s) = &self.inner {
            return s.counts();
        }
        (0, 0)
    }

    /// `true` when the crate was built with the `amgx` feature.
    pub const fn compiled_in() -> bool {
        cfg!(feature = "amgx")
    }

    /// The structural half of applicability, shared by both builds so the two
    /// cannot drift apart: AMG needs a symmetric matrix and enough cells for
    /// its setup to be worth doing.
    fn suits(probe: &SystemProbe) -> bool {
        probe.symmetric && probe.n_cells >= MIN_CELLS
    }
}

// ==========================================================================
//  Feature OFF - present, listed, unavailable
// ==========================================================================

#[cfg(not(feature = "amgx"))]
impl PressureBackend for AmgxBackend {
    fn name(&self) -> &'static str {
        "AMGX"
    }

    fn applicable(&self, _probe: &SystemProbe) -> bool {
        false
    }

    fn why_not(&self, probe: &SystemProbe) -> String {
        if !Self::suits(probe) {
            if !probe.symmetric {
                return "feature 'amgx' not enabled (and the matrix is not symmetric)".into();
            }
            return format!(
                "feature 'amgx' not enabled (and {} cells is below the {MIN_CELLS} \
                 an AMG setup needs to pay for itself)",
                probe.n_cells
            );
        }
        "feature 'amgx' not enabled".into()
    }

    fn setup(
        &mut self,
        _gpu: &Gpu,
        _hm: &HostMesh,
        _m: &GpuMesh,
        _probe: &SystemProbe,
    ) -> Result<()> {
        Err(Error::Config(
            "AMGX backend: the crate was built without the 'amgx' feature".into(),
        ))
    }

    fn solve(
        &mut self,
        _gpu: &Gpu,
        _p: &mut DevBuf<Scalar>,
        _a: &GpuLduMatrix,
        _m: &GpuMesh,
    ) -> Result<SolverPerformance> {
        Err(Error::Config(
            "AMGX backend: the crate was built without the 'amgx' feature".into(),
        ))
    }

    fn controls_note(&self) -> Option<String> {
        Some(self.rule.as_ref().map_or_else(|| amgx_note(&self.config), case_note))
    }
}

// ==========================================================================
//  Feature ON
// ==========================================================================

#[cfg(feature = "amgx")]
impl PressureBackend for AmgxBackend {
    fn name(&self) -> &'static str {
        "AMGX"
    }

    fn applicable(&self, probe: &SystemProbe) -> bool {
        // `suits` first, so a small mesh never even attempts the load.
        Self::suits(probe) && library().is_ok()
    }

    fn why_not(&self, probe: &SystemProbe) -> String {
        if let Err(reason) = library() {
            return reason;
        }
        if !probe.symmetric {
            return "the matrix is not symmetric, and this configuration is an AMG \
                    hierarchy built for one"
                .into();
        }
        format!(
            "{} cells is below the {MIN_CELLS} an AMG setup needs to pay for itself",
            probe.n_cells
        )
    }

    fn setup(
        &mut self,
        gpu: &Gpu,
        hm: &HostMesh,
        m: &GpuMesh,
        _probe: &SystemProbe,
    ) -> Result<()> {
        // SPEC-LIT §48.2 removed the guard that used to stand here. A coupled
        // patch's `boundaryCoeffs` now has a column in the CSR and
        // `lduCsrFill` writes it, so the exported matrix IS the operator
        // `amul` applies - which it was not before, and which is why every
        // periodic mesh was refused. `CsrPattern::build` still refuses the one
        // case it cannot represent (two cells joined by both an internal face
        // and a coupled boundary face), and that refusal arrives from
        // `Session::new` below.
        library().map_err(Error::Config)?;
        let config = config_for(&self.config, self.reuse);
        self.inner = Some(imp::Session::new(gpu, hm, m, &config, self.reuse, self.rule)?);
        Ok(())
    }

    fn solve(
        &mut self,
        gpu: &Gpu,
        p: &mut DevBuf<Scalar>,
        a: &GpuLduMatrix,
        m: &GpuMesh,
    ) -> Result<SolverPerformance> {
        let s = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::Config("AMGX backend: setup() was not called".into()))?;
        s.solve(gpu, p, a, m)
    }

    /// The last solve's set-up (or re-set-up) time, SPEC-LIT §141.21.
    fn setup_secs(&self) -> Option<f64> {
        self.inner.as_ref().and_then(|s| s.last_setup_secs)
    }

    fn run_summary(&self) -> Option<String> {
        self.inner.as_ref().map(|s| s.summary())
    }

    fn controls_note(&self) -> Option<String> {
        Some(self.rule.as_ref().map_or_else(|| amgx_note(&self.config), case_note))
    }
}

// ==========================================================================
//  Opening the library, only compiled with the feature
// ==========================================================================

/// The file the process's one open came from - SPEC-LIT §141.20's search run
/// over [`candidates`] and cached. `Err` carries the reason the search
/// failed, which is the backend's "unavailable" reason and `setup`'s error.
#[cfg(feature = "amgx")]
pub fn library() -> std::result::Result<std::path::PathBuf, String> {
    imp::api().map(|a| a.path.clone())
}

/// Open each candidate in turn and return the one that opened - the search
/// WITHOUT keeping anything: the library is dropped before returning and
/// the process-wide cache is never touched. A device test probes with this
/// before committing to a machine, and the error is the same string the
/// real load would have reported.
#[cfg(feature = "amgx")]
pub fn probe_paths(
    paths: &[std::path::PathBuf],
) -> std::result::Result<std::path::PathBuf, String> {
    let api = imp::open_resolved(paths)?;
    let path = api.path.clone();
    drop(api); // nothing persists: the next query reopens from scratch
    Ok(path)
}

// ==========================================================================
//  The FFI, only compiled with the feature
// ==========================================================================

#[cfg(feature = "amgx")]
mod imp {
    //! Hand-written bindings to the handful of `amgx_c.h` entry points a
    //! single-GPU, single-rank solve needs, resolved from a RUN-time-loaded
    //! library (SPEC-LIT §141.20) instead of a build-time link.
    //!
    //! Written out rather than bindgen-ed because it is fourteen functions
    //! against a C API that NVIDIA calls "C-API stable", and adding a
    //! build-time dependency on libclang to a crate whose whole build story is
    //! "cargo build" would cost more than it saves.

    use std::ffi::{c_char, c_int, c_void, CString};
    use std::path::{Path, PathBuf};

    use cudarc::driver::{DevicePtr, DevicePtrMut};
    use libloading::{Library, Symbol};

    use crate::device::{DevBuf, Gpu};
    use crate::error::{Error, Result};
    use crate::field_ops::{self, FieldKernels};
    use crate::ldu::{CsrPattern, GpuCsrMatrix, GpuLduMatrix};
    use crate::ldu_ops::{self, LduKernels};
    use crate::mesh::{GpuMesh, HostMesh};
    use crate::solver::{self as native, SolverKernels, SolverPerformance, SolverWorkspace};
    use crate::Scalar;

    use super::CaseRule;

    pub type AmgxRc = c_int;
    pub type Handle = *mut c_void;

    const AMGX_RC_OK: AmgxRc = 0;

    /// `AMGX_mode_dDDI` / `AMGX_mode_dFFI` from `amgx_config.h`: device memory,
    /// with the matrix and the vectors in the precision this crate solves in.
    #[cfg(not(feature = "single"))]
    const MODE: c_int = 8193;
    #[cfg(feature = "single")]
    const MODE: c_int = 8465;

    /// The resolved C API: one raw entry point per `amgx_c.h` function this
    /// backend binds, plus the `Library` that keeps the code they point into
    /// mapped. Resolved ONCE at open (SPEC-LIT §141.20); a missing symbol
    /// refuses the open, naming the entry point and the file.
    #[allow(non_snake_case)]
    pub struct Api {
        /// The file that opened - what `library()` reports.
        pub path: PathBuf,
        /// Outlives every pointer below: the `API` static that holds this
        /// struct is never dropped, so the code stays mapped for the whole
        /// process. Dropping the last `Library` would unload it.
        _lib: Library,

        pub AMGX_initialize: unsafe extern "C" fn() -> AmgxRc,
        pub AMGX_finalize: unsafe extern "C" fn() -> AmgxRc,
        pub AMGX_get_error_string:
            unsafe extern "C" fn(AmgxRc, *mut c_char, c_int) -> AmgxRc,
        pub AMGX_config_create:
            unsafe extern "C" fn(*mut Handle, *const c_char) -> AmgxRc,
        pub AMGX_config_destroy: unsafe extern "C" fn(Handle) -> AmgxRc,
        pub AMGX_resources_create_simple:
            unsafe extern "C" fn(*mut Handle, Handle) -> AmgxRc,
        pub AMGX_resources_destroy: unsafe extern "C" fn(Handle) -> AmgxRc,
        pub AMGX_matrix_create:
            unsafe extern "C" fn(*mut Handle, Handle, c_int) -> AmgxRc,
        pub AMGX_matrix_destroy: unsafe extern "C" fn(Handle) -> AmgxRc,
        pub AMGX_matrix_upload_all: unsafe extern "C" fn(
            Handle,
            c_int,
            c_int,
            c_int,
            c_int,
            *const c_int,
            *const c_int,
            *const c_void,
            *const c_void,
        ) -> AmgxRc,
        pub AMGX_matrix_replace_coefficients:
            unsafe extern "C" fn(Handle, c_int, c_int, *const c_void, *const c_void) -> AmgxRc,
        pub AMGX_vector_create:
            unsafe extern "C" fn(*mut Handle, Handle, c_int) -> AmgxRc,
        pub AMGX_vector_destroy: unsafe extern "C" fn(Handle) -> AmgxRc,
        pub AMGX_vector_upload:
            unsafe extern "C" fn(Handle, c_int, c_int, *const c_void) -> AmgxRc,
        pub AMGX_vector_download:
            unsafe extern "C" fn(Handle, *mut c_void) -> AmgxRc,
        pub AMGX_solver_create:
            unsafe extern "C" fn(*mut Handle, Handle, c_int, Handle) -> AmgxRc,
        pub AMGX_solver_destroy: unsafe extern "C" fn(Handle) -> AmgxRc,
        pub AMGX_solver_setup: unsafe extern "C" fn(Handle, Handle) -> AmgxRc,
        /// SPEC-LIT §141.21: the set-up on the kept structure. AMGX 2.5.0's
        /// `amgx_c.h` declares it in its "C-API deprecated" block.
        pub AMGX_solver_resetup: unsafe extern "C" fn(Handle, Handle) -> AmgxRc,
        pub AMGX_solver_solve:
            unsafe extern "C" fn(Handle, Handle, Handle) -> AmgxRc,
        pub AMGX_solver_get_iterations_number:
            unsafe extern "C" fn(Handle, *mut c_int) -> AmgxRc,
        pub AMGX_solver_get_iteration_residual:
            unsafe extern "C" fn(Handle, c_int, c_int, *mut f64) -> AmgxRc,
        pub AMGX_solver_get_status:
            unsafe extern "C" fn(Handle, *mut c_int) -> AmgxRc,
    }

    /// One entry point by name, typed by the caller's let binding. The raw
    /// fn pointer is copied out of the `Symbol`, so nothing borrows the
    /// library afterwards - the `API` static keeps it mapped instead.
    fn resolve_symbol<T: Copy + 'static>(
        lib: &Library,
        path: &Path,
        name: &str,
    ) -> std::result::Result<T, String> {
        let nul = format!("{name}\0");
        // SAFETY: `nul` is NUL-terminated as `get` requires, and the pointer
        // stays valid because the library is never unloaded (see `Api::_lib`).
        let sym: Symbol<'_, T> = unsafe { lib.get(nul.as_bytes()) }.map_err(|_| {
            format!("AMGX library {} lacks symbol {name}", path.display())
        })?;
        Ok(*sym)
    }

    impl Api {
        /// Resolve every entry point in an already-opened library. The first
        /// missing symbol refuses the whole open, naming the entry point and
        /// the file (SPEC-LIT §141.20).
        fn open_with(path: PathBuf, lib: Library) -> std::result::Result<Self, String> {
            let p = &path;
            Ok(Self {
                AMGX_initialize: resolve_symbol(&lib, p, "AMGX_initialize")?,
                AMGX_finalize: resolve_symbol(&lib, p, "AMGX_finalize")?,
                AMGX_get_error_string: resolve_symbol(&lib, p, "AMGX_get_error_string")?,
                AMGX_config_create: resolve_symbol(&lib, p, "AMGX_config_create")?,
                AMGX_config_destroy: resolve_symbol(&lib, p, "AMGX_config_destroy")?,
                AMGX_resources_create_simple: resolve_symbol(
                    &lib,
                    p,
                    "AMGX_resources_create_simple",
                )?,
                AMGX_resources_destroy: resolve_symbol(&lib, p, "AMGX_resources_destroy")?,
                AMGX_matrix_create: resolve_symbol(&lib, p, "AMGX_matrix_create")?,
                AMGX_matrix_destroy: resolve_symbol(&lib, p, "AMGX_matrix_destroy")?,
                AMGX_matrix_upload_all: resolve_symbol(&lib, p, "AMGX_matrix_upload_all")?,
                AMGX_matrix_replace_coefficients: resolve_symbol(
                    &lib,
                    p,
                    "AMGX_matrix_replace_coefficients",
                )?,
                AMGX_vector_create: resolve_symbol(&lib, p, "AMGX_vector_create")?,
                AMGX_vector_destroy: resolve_symbol(&lib, p, "AMGX_vector_destroy")?,
                AMGX_vector_upload: resolve_symbol(&lib, p, "AMGX_vector_upload")?,
                AMGX_vector_download: resolve_symbol(&lib, p, "AMGX_vector_download")?,
                AMGX_solver_create: resolve_symbol(&lib, p, "AMGX_solver_create")?,
                AMGX_solver_destroy: resolve_symbol(&lib, p, "AMGX_solver_destroy")?,
                AMGX_solver_setup: resolve_symbol(&lib, p, "AMGX_solver_setup")?,
                AMGX_solver_resetup: resolve_symbol(&lib, p, "AMGX_solver_resetup")?,
                AMGX_solver_solve: resolve_symbol(&lib, p, "AMGX_solver_solve")?,
                AMGX_solver_get_iterations_number: resolve_symbol(
                    &lib,
                    p,
                    "AMGX_solver_get_iterations_number",
                )?,
                AMGX_solver_get_iteration_residual: resolve_symbol(
                    &lib,
                    p,
                    "AMGX_solver_get_iteration_residual",
                )?,
                AMGX_solver_get_status: resolve_symbol(&lib, p, "AMGX_solver_get_status")?,
                path,
                _lib: lib,
            })
        }
    }

    /// Turn an `AMGX_RC` into a `Result`, with AMGX's own message attached.
    fn check(what: &str, rc: AmgxRc) -> Result<()> {
        if rc == AMGX_RC_OK {
            return Ok(());
        }
        let api = api().map_err(Error::Config)?;
        let mut buf = [0i8; 512];
        // SAFETY: AMGX writes at most `buf.len()` bytes into the buffer and
        // NUL-terminates. Ignoring its return code is deliberate - we are
        // already reporting a failure and a failure to describe it must not
        // replace the original.
        let msg = unsafe {
            let _ = (api.AMGX_get_error_string)(
                rc,
                buf.as_mut_ptr() as *mut c_char,
                buf.len() as c_int,
            );
            let bytes: Vec<u8> = buf
                .iter()
                .take_while(|b| **b != 0)
                .map(|b| *b as u8)
                .collect();
            String::from_utf8_lossy(&bytes).into_owned()
        };
        Err(Error::Config(format!("AMGX: {what} failed ({rc}): {msg}")))
    }

    /// The process's one open, resolved - SPEC-LIT §141.20's "opened once per
    /// process, on the first query, and stays open". A refusal is cached too:
    /// re-running a search that cannot succeed on every solve would only
    /// re-print the same reason.
    static API: std::sync::OnceLock<std::result::Result<Api, String>> =
        std::sync::OnceLock::new();

    /// The cached [`Api`], opened lazily over [`super::candidates`] on the
    /// first query. `Err` carries the exact reason string the backend
    /// reports everywhere.
    pub fn api() -> std::result::Result<&'static Api, String> {
        API.get_or_init(|| open_resolved(&super::candidates()))
            .as_ref()
            .map_err(|e| e.clone())
    }

    /// The SPEC-LIT §141.20 load-error string: every candidate tried, the
    /// two variables that would fix it, and the loader's last error.
    fn load_record(paths: &[PathBuf]) -> std::result::Result<(PathBuf, Library), String> {
        let mut last: Option<String> = None;
        for p in paths {
            // SAFETY: loading a library runs its initialisation routines -
            // for AMGX, nothing beyond CUDA's on first use - and the user
            // pointed this search at it.
            match unsafe { Library::new(p) } {
                Ok(lib) => return Ok((p.clone(), lib)),
                Err(e) => last = Some(e.to_string()),
            }
        }
        let tried: Vec<String> = paths.iter().map(|p| p.display().to_string()).collect();
        Err(format!(
            "AMGX library not loaded: tried {}; set AMGX_DLL to the library \
             file or AMGX_DIR to its directory (last error: {})",
            tried.join(", "),
            last.as_deref().unwrap_or("nothing was tried"),
        ))
    }

    /// Open the first candidate that opens and resolve every entry point.
    /// This is the whole load path; the cache and the probe both run it.
    pub fn open_resolved(paths: &[PathBuf]) -> std::result::Result<Api, String> {
        let (path, lib) = load_record(paths)?;
        Api::open_with(path, lib)
    }

    /// SPEC-LIT §161.28: what carries the case's stopping rule - the native
    /// kernels and workspace that form the threshold of (161.28a), scale the
    /// right-hand side and the solution of (161.28b), measure the solve in
    /// SPEC-LIT §8.4's terms, and keep the hierarchy while the matrix stays
    /// the same to the bit (161.28c).
    pub struct CaseMeasure {
        rule: CaseRule,
        k: SolverKernels,
        w: SolverWorkspace,
        fk: FieldKernels,
        /// `b / tau` and `x / tau`, what AMGX is handed (161.28b).
        b: DevBuf<Scalar>,
        y: DevBuf<Scalar>,
        /// The CSR values of the last set-up, and their difference from the
        /// current ones (161.28c).
        val_set: DevBuf<Scalar>,
        diff: DevBuf<Scalar>,
        /// Where the first cell's diagonal lands in the CSR values, and
        /// whether the matrix is singular: known from the first solve on,
        /// since a run keeps the kinds of its boundaries (161.28d).
        diag0: usize,
        closed: Option<bool>,
        /// The current solve's `nf`, `||r0||_1` and `tau`, on the host.
        nf: Scalar,
        r0: Scalar,
        tau: f64,
        solves: usize,
        without_iteration: usize,
        kept: usize,
        iterations: usize,
        max_iterations: usize,
        above: usize,
        worst: f64,
        solve_secs: f64,
    }

    impl CaseMeasure {
        fn new(gpu: &Gpu, m: &GpuMesh, nnz: usize, diag0: usize, rule: CaseRule) -> Result<Self> {
            let n = m.n_cells.max(1);
            Ok(Self {
                rule,
                k: SolverKernels::new(gpu)?,
                w: SolverWorkspace::for_mesh(gpu, m)?,
                fk: FieldKernels::new(gpu)?,
                b: gpu.zeros(n)?,
                y: gpu.zeros(n)?,
                val_set: gpu.zeros(nnz.max(1))?,
                diff: gpu.zeros(nnz.max(1))?,
                diag0,
                closed: None,
                nf: 0.0,
                r0: 0.0,
                tau: 0.0,
                solves: 0,
                without_iteration: 0,
                kept: 0,
                iterations: 0,
                max_iterations: 0,
                above: 0,
                worst: 0.0,
                solve_secs: 0.0,
            })
        }

        /// The §8.4 ratio of a residual sum, as `solver::collect_report`
        /// forms it: `r * (1/nf)` in `Scalar`.
        fn normalised(&self, r: Scalar) -> Scalar {
            let inv = if self.nf > 0.0 { 1.0 / self.nf } else { 1.0 };
            r * inv
        }

        /// Before AMGX: refuse an asymmetric matrix (AMGX runs PCG), form
        /// `nf` and `||b - A x0||_1` with the native kernels, and either
        /// answer at once - the initial residual already meets the case's
        /// test, so the native solver would not iterate either - or write
        /// `b / tau` and `x0 / tau` for AMGX.
        fn prepare(
            &mut self,
            gpu: &Gpu,
            p: &DevBuf<Scalar>,
            a: &GpuLduMatrix,
            m: &GpuMesh,
        ) -> Result<Option<SolverPerformance>> {
            let n = a.n_cells;
            let d = native::symmetry_defects(gpu, &self.k, &mut self.w, a, m)?;
            if !d.is_symmetric() {
                return Err(Error::Config(format!(
                    "-backend amgx (SPEC-LIT §161.28): the p matrix is asymmetric - {} \
                     disagree - and AMGX is run as conjugate gradients, which need a \
                     symmetric positive definite matrix; use -backend pbicgstab",
                    d.what_failed()
                )));
            }
            native::device_norm_factor(gpu, &self.k, &mut self.w, p, a, m)?;
            native::vec_sub(gpu, &self.k, &mut self.w.r, &a.source, &self.w.apsi, n)?;
            native::device_sum_mag(
                gpu,
                &self.k,
                &mut self.w.initial_res,
                &self.w.r,
                &mut self.w.partials,
                n,
            )?;
            self.nf = gpu.download(&self.w.norm_factor)?.first().copied().unwrap_or(0.0);
            self.r0 = gpu.download(&self.w.initial_res)?.first().copied().unwrap_or(0.0);
            self.tau = self.rule.threshold(f64::from(self.nf), f64::from(self.r0));
            self.solves += 1;
            if f64::from(self.r0) <= self.tau {
                // The native test at iteration 0: no iteration, x unchanged.
                self.without_iteration += 1;
                let r = self.normalised(self.r0);
                return Ok(Some(SolverPerformance {
                    initial_residual: r,
                    final_residual: r,
                    n_iterations: 0,
                    converged: true,
                }));
            }
            let s = (1.0 / self.tau) as Scalar;
            if !(s.is_finite() && s > 0.0 && (self.tau as Scalar).is_finite()) {
                return Err(Error::Config(format!(
                    "-backend amgx (SPEC-LIT §161.28): the threshold tau = {:e} (nf {:e}, \
                     ||r0||_1 {:e}) cannot scale the system: 1/tau or tau is not finite",
                    self.tau, self.nf, self.r0
                )));
            }
            native::vec_copy(gpu, &self.k, &mut self.b, &a.source, n)?;
            field_ops::scale_field(gpu, &self.fk, &mut self.b, s, n)?;
            native::vec_copy(gpu, &self.k, &mut self.y, p, n)?;
            field_ops::scale_field(gpu, &self.fk, &mut self.y, s, n)?;
            Ok(None)
        }

        /// (161.28d): a closed room's matrix is singular, and the dense LU of
        /// AMGX's last level divides by what rounding left there. Doubling
        /// the first cell's diagonal and adding to the right-hand side what
        /// that takes from the initial value there gives a matrix that is not
        /// singular and has the same answer, with that cell's value kept.
        fn ground(
            &mut self,
            gpu: &Gpu,
            csr: &mut GpuCsrMatrix,
            a: &GpuLduMatrix,
            m: &GpuMesh,
        ) -> Result<()> {
            let closed = match self.closed {
                Some(c) => c,
                None => {
                    // No row has more on its diagonal than its neighbours
                    // balance, but for rounding. Two whole fields, once a run.
                    let ones = gpu.upload(&vec![1.0 as Scalar; a.n_cells])?;
                    native::amul(gpu, &self.k, &mut self.w.apsi, &ones, a, m)?;
                    let (sums, diag) = (gpu.download(&self.w.apsi)?, gpu.download(&a.diag)?);
                    let bar: Scalar = if cfg!(feature = "single") { 1e-5 } else { 1e-11 };
                    let c = sums.iter().zip(&diag).all(|(s, d)| s.abs() <= bar * d.abs());
                    self.closed = Some(c);
                    c
                }
            };
            if !closed {
                return Ok(());
            }
            let st = gpu.stream();
            let at = self.diag0..self.diag0 + 1;
            let d = st.clone_dtoh(&csr.val.slice(at.clone()))?[0];
            let (b, y) = (st.clone_dtoh(&self.b.slice(0..1))?[0], st.clone_dtoh(&self.y.slice(0..1))?[0]);
            st.memcpy_htod(&[d + d], &mut csr.val.slice_mut(at))?;
            st.memcpy_htod(&[b + d * y], &mut self.b.slice_mut(0..1))?;
            Ok(())
        }

        /// (161.28c): `true` when the CSR values differ from the last
        /// set-up's in any bit that matters - `sum |val - val_set|` is zero
        /// only when every difference is a signed zero, and a NaN anywhere
        /// makes it NaN, which is not zero.
        fn matrix_changed(&mut self, gpu: &Gpu, csr: &GpuCsrMatrix) -> Result<bool> {
            let nnz = csr.nnz;
            native::vec_sub(gpu, &self.k, &mut self.diff, &csr.val, &self.val_set, nnz)?;
            native::device_sum_mag(
                gpu,
                &self.k,
                &mut self.w.final_res,
                &self.diff,
                &mut self.w.partials,
                nnz,
            )?;
            let d = gpu.download(&self.w.final_res)?.first().copied().unwrap_or(1.0);
            Ok(d != 0.0)
        }

        /// Keep the values the hierarchy was just built from.
        fn record_setup(&mut self, gpu: &Gpu, csr: &GpuCsrMatrix) -> Result<()> {
            native::vec_copy(gpu, &self.k, &mut self.val_set, &csr.val, csr.nnz)
        }

        /// After AMGX: `x = tau y`, then the final residual in §8.4's
        /// measure, with the native kernels, judged against `tau`.
        fn finish(
            &mut self,
            gpu: &Gpu,
            p: &mut DevBuf<Scalar>,
            a: &GpuLduMatrix,
            m: &GpuMesh,
            iterations: usize,
            solve_secs: f64,
        ) -> Result<SolverPerformance> {
            let n = a.n_cells;
            native::vec_copy(gpu, &self.k, p, &self.y, n)?;
            field_ops::scale_field(gpu, &self.fk, p, self.tau as Scalar, n)?;
            native::amul(gpu, &self.k, &mut self.w.apsi, p, a, m)?;
            native::vec_sub(gpu, &self.k, &mut self.w.tmp, &a.source, &self.w.apsi, n)?;
            native::device_sum_mag(
                gpu,
                &self.k,
                &mut self.w.final_res,
                &self.w.tmp,
                &mut self.w.partials,
                n,
            )?;
            let rf = gpu.download(&self.w.final_res)?.first().copied().unwrap_or(0.0);
            let converged = f64::from(rf) <= self.tau;
            self.iterations += iterations;
            self.max_iterations = self.max_iterations.max(iterations);
            self.solve_secs += solve_secs;
            if !converged {
                self.above += 1;
            }
            let ratio = f64::from(rf) / self.tau;
            if ratio > self.worst || ratio.is_nan() {
                self.worst = ratio;
            }
            Ok(SolverPerformance {
                initial_residual: self.normalised(self.r0),
                final_residual: self.normalised(rf),
                n_iterations: iterations,
                converged,
            })
        }

        fn summary(&self) -> String {
            let iterated = self.solves - self.without_iteration;
            let per = |x: f64| if iterated == 0 { 0.0 } else { x / iterated as f64 };
            format!(
                "AMGX case rule (SPEC-LIT §161.28: tolerance {:e}, relTol {:e}, maxIter {}): \
                 {} p solve(s), {} met the test before an iteration, {} kept the hierarchy \
                 of an unchanged matrix; iterations mean {:.2}, max {}; AMGX_solver_solve \
                 {:.2} ms each; final residual in the native measure above the case's \
                 threshold in {} solve(s), the worst at {:.3} of it",
                self.rule.tolerance,
                self.rule.rel_tol,
                self.rule.max_iter,
                self.solves,
                self.without_iteration,
                self.kept,
                per(self.iterations as f64),
                self.max_iterations,
                1e3 * per(self.solve_secs),
                self.above,
                self.worst
            )
        }
    }

    /// Everything AMGX owns for one matrix, freed in reverse order on drop.
    pub struct Session {
        cfg: Handle,
        rsc: Handle,
        mtx: Handle,
        rhs: Handle,
        sol: Handle,
        slv: Handle,

        csr: GpuCsrMatrix,
        lduk: LduKernels,
        uploaded: bool,

        /// SPEC-LIT §141.21: re-set-up on the kept structure after the
        /// first solve, or a full set-up every time.
        reuse: bool,
        full_setups: usize,
        full_secs: f64,
        resetups: usize,
        resetup_secs: f64,
        /// The last solve's matrix upload plus set-up, wall seconds.
        pub last_setup_secs: Option<f64>,

        /// SPEC-LIT §161.28: the case's stopping rule and its measure;
        /// `None` is DEFAULT_CONFIG's relative test, solved unscaled.
        case: Option<CaseMeasure>,
    }

    impl Session {
        pub fn new(
            gpu: &Gpu,
            hm: &HostMesh,
            m: &GpuMesh,
            config: &str,
            reuse: bool,
            rule: Option<CaseRule>,
        ) -> Result<Self> {
            let pattern = CsrPattern::build(hm)?;
            let csr = pattern.upload(gpu)?;
            let lduk = LduKernels::new(gpu)?;
            let case = match rule {
                Some(r) => {
                    let diag0 = pattern.diag_slot.first().map_or(0, |s| *s as usize);
                    Some(CaseMeasure::new(gpu, m, csr.nnz, diag0, r)?)
                }
                None => None,
            };

            let options = CString::new(config).map_err(|_| {
                Error::Config("AMGX: the configuration string contains a NUL".into())
            })?;

            let mut cfg: Handle = std::ptr::null_mut();
            let mut rsc: Handle = std::ptr::null_mut();
            let mut mtx: Handle = std::ptr::null_mut();
            let mut rhs: Handle = std::ptr::null_mut();
            let mut sol: Handle = std::ptr::null_mut();
            let mut slv: Handle = std::ptr::null_mut();

            // SAFETY: every pointer below is either a stack slot AMGX writes a
            // handle into or a handle AMGX itself produced. Nothing here
            // dereferences device memory on the host.
            let api = api().map_err(Error::Config)?;
            unsafe {
                check("initialize", (api.AMGX_initialize)())?;
                check("config_create", (api.AMGX_config_create)(&mut cfg, options.as_ptr()))?;
                check(
                    "resources_create_simple",
                    (api.AMGX_resources_create_simple)(&mut rsc, cfg),
                )?;
                check("matrix_create", (api.AMGX_matrix_create)(&mut mtx, rsc, MODE))?;
                check("vector_create(rhs)", (api.AMGX_vector_create)(&mut rhs, rsc, MODE))?;
                check("vector_create(sol)", (api.AMGX_vector_create)(&mut sol, rsc, MODE))?;
                check(
                    "solver_create",
                    (api.AMGX_solver_create)(&mut slv, rsc, MODE, cfg),
                )?;
            }

            Ok(Self {
                cfg,
                rsc,
                mtx,
                rhs,
                sol,
                slv,
                csr,
                lduk,
                uploaded: false,
                reuse,
                full_setups: 0,
                full_secs: 0.0,
                resetups: 0,
                resetup_secs: 0.0,
                last_setup_secs: None,
                case,
            })
        }

        /// (full set-ups, re-set-ups), (141.21a)-(141.21c).
        pub fn counts(&self) -> (usize, usize) {
            (self.full_setups, self.resetups)
        }

        /// The line `ofgpu-buoyant` prints at the end of a run; with the
        /// case's rule (SPEC-LIT §161.28) a second line, its solves.
        pub fn summary(&self) -> String {
            let mean = |s: f64, n: usize| if n == 0 { 0.0 } else { 1e3 * s / n as f64 };
            let mut out = format!(
                "AMGX: {} full set-up(s), {:.2} ms each; {} re-set-up(s) on the kept structure, \
                 {:.2} ms each; structure reuse {} (SPEC-LIT 141.21)",
                self.full_setups,
                mean(self.full_secs, self.full_setups),
                self.resetups,
                mean(self.resetup_secs, self.resetups),
                if self.reuse { "on" } else { "off (OFGPU_AMGX_REUSE=0)" }
            );
            if let Some(c) = &self.case {
                out.push('\n');
                out.push_str(&c.summary());
            }
            out
        }

        pub fn solve(
            &mut self,
            gpu: &Gpu,
            p: &mut DevBuf<Scalar>,
            a: &GpuLduMatrix,
            m: &GpuMesh,
        ) -> Result<SolverPerformance> {
            // Device-to-device: the LDU coefficients are gathered into the CSR
            // value array by a kernel, and AMGX's uploads go through
            // cudaMemcpyDefault, so the matrix never reaches the host.
            ldu_ops::csr_fill(gpu, &self.lduk, &mut self.csr, a)?;
            if self.case.is_some() {
                return self.solve_case(gpu, p, a, m);
            }
            gpu.sync()?;
            self.set_up(gpu)?;
            let n = self.csr.n_rows as c_int;
            let (iters, status, res0, res1, _) =
                Self::run_solve(gpu, (self.slv, self.rhs, self.sol), n, &a.source, p)?;
            Ok(SolverPerformance {
                initial_residual: res0 as Scalar,
                final_residual: res1 as Scalar,
                n_iterations: iters.max(0) as usize,
                // AMGX_SOLVE_SUCCESS == 0
                converged: status == 0,
            })
        }

        /// SPEC-LIT §161.28: the case's rule. The threshold of (161.28a), or the
        /// answer when the initial residual meets it; a set-up only when the
        /// matrix changed (161.28c); AMGX on `A y = b / tau` from `x0 / tau`
        /// (161.28b), a closed room's matrix grounded (161.28d); `x = tau y`
        /// and the residuals in the native measure.
        fn solve_case(
            &mut self,
            gpu: &Gpu,
            p: &mut DevBuf<Scalar>,
            a: &GpuLduMatrix,
            m: &GpuMesh,
        ) -> Result<SolverPerformance> {
            let c = self.case.as_mut().expect("solve_case is called with a case rule");
            if let Some(perf) = c.prepare(gpu, p, a, m)? {
                return Ok(perf);
            }
            c.ground(gpu, &mut self.csr, a, m)?;
            let changed = !self.uploaded || c.matrix_changed(gpu, &self.csr)?;
            gpu.sync()?;
            if changed {
                self.set_up(gpu)?;
                let c = self.case.as_mut().expect("present");
                c.record_setup(gpu, &self.csr)?;
            } else {
                self.case.as_mut().expect("present").kept += 1;
                self.last_setup_secs = Some(0.0);
            }
            let n = self.csr.n_rows as c_int;
            let handles = (self.slv, self.rhs, self.sol);
            let c = self.case.as_mut().expect("present");
            let (iters, _, _, _, secs) = Self::run_solve(gpu, handles, n, &c.b, &mut c.y)?;
            c.finish(gpu, p, a, m, iters.max(0) as usize, secs)
        }

        /// Upload (the first time) or replace the coefficients, then set up
        /// in full the first time or with reuse off, on the kept structure
        /// after (SPEC-LIT §141.21). The crate's stream must be idle.
        fn set_up(&mut self, gpu: &Gpu) -> Result<()> {
            let n = self.csr.n_rows as c_int;
            let nnz = self.csr.nnz as c_int;
            let api = api().map_err(Error::Config)?;
            let stream = gpu.stream();
            let (row_ptr, _g0) = self.csr.row_ptr.device_ptr(stream);
            let (col_ind, _g1) = self.csr.col_ind.device_ptr(stream);
            let (val, _g2) = self.csr.val.device_ptr(stream);

            // SPEC-LIT §141.21: the set-up is timed from the matrix upload to
            // the end of the set-up call. Before it, the crate's stream is
            // idle and so is AMGX's (the last solve ended on a context sync);
            // after it, the context is synchronised, which waits for AMGX's
            // legacy stream too.
            let resetup = self.reuse && self.full_setups > 0;
            let t0 = std::time::Instant::now();
            // SAFETY: the three pointers are live device allocations of
            // exactly the lengths passed alongside them, and AMGX only reads
            // within those lengths.
            unsafe {
                if !self.uploaded {
                    check(
                        "matrix_upload_all",
                        (api.AMGX_matrix_upload_all)(
                            self.mtx,
                            n,
                            nnz,
                            1,
                            1,
                            row_ptr as *const c_int,
                            col_ind as *const c_int,
                            val as *const c_void,
                            std::ptr::null(),
                        ),
                    )?;
                    self.uploaded = true;
                } else {
                    check(
                        "matrix_replace_coefficients",
                        (api.AMGX_matrix_replace_coefficients)(
                            self.mtx,
                            n,
                            nnz,
                            val as *const c_void,
                            std::ptr::null(),
                        ),
                    )?;
                }
                if resetup {
                    // (141.21b): the coarsening, P and R kept; the coarse
                    // operators, smoothers and coarsest solve from the new A.
                    check("solver_resetup", (api.AMGX_solver_resetup)(self.slv, self.mtx))?;
                } else {
                    // (141.21a), and (141.21c) with reuse off.
                    check("solver_setup", (api.AMGX_solver_setup)(self.slv, self.mtx))?;
                }
            }
            gpu.ctx().synchronize()?;
            let secs = t0.elapsed().as_secs_f64();
            if resetup {
                self.resetups += 1;
                self.resetup_secs += secs;
            } else {
                self.full_setups += 1;
                self.full_secs += secs;
            }
            self.last_setup_secs = Some(secs);
            Ok(())
        }

        /// One `AMGX_solver_solve` on the matrix last set up, from `sol` as
        /// the initial guess against `rhs`, the solution landing in `sol`.
        /// Returns AMGX's iterations, status, first and last recorded
        /// residual, and the solve's wall seconds. An associated function
        /// over the three handles, so `rhs` and `sol` may be the session's
        /// own case buffers.
        fn run_solve(
            gpu: &Gpu,
            handles: (Handle, Handle, Handle),
            n: c_int,
            rhs: &DevBuf<Scalar>,
            sol: &mut DevBuf<Scalar>,
        ) -> Result<(c_int, c_int, f64, f64, f64)> {
            let (slv, rhs_h, sol_h) = handles;
            let api = api().map_err(Error::Config)?;
            let stream = gpu.stream();
            let t1 = std::time::Instant::now();
            {
                let (source, _g3) = rhs.device_ptr(stream);
                let (psi, _g4) = sol.device_ptr_mut(stream);
                // SAFETY: both pointers are live device allocations of `n`
                // values, and AMGX only reads/writes within them.
                unsafe {
                    check(
                        "vector_upload(rhs)",
                        (api.AMGX_vector_upload)(rhs_h, n, 1, source as *const c_void),
                    )?;
                    check(
                        "vector_upload(sol)",
                        (api.AMGX_vector_upload)(sol_h, n, 1, psi as *const c_void),
                    )?;
                    check("solver_solve", (api.AMGX_solver_solve)(slv, rhs_h, sol_h))?;
                    check(
                        "vector_download",
                        (api.AMGX_vector_download)(sol_h, psi as *mut c_void),
                    )?;
                }
                // Everything above - the download included - AMGX issued on
                // the CUDA runtime's legacy default stream, while this crate
                // runs on a non-blocking stream; a device-to-device copy does
                // not host-synchronise, so `gpu.sync()` (the crate's stream
                // only) would not order the caller's next read after it.
                // Synchronise the CONTEXT, which waits for AMGX's stream too.
                gpu.ctx().synchronize()?;
            }
            let secs = t1.elapsed().as_secs_f64();
            let mut iters: c_int = 0;
            let mut status: c_int = 0;
            let mut res0 = 0.0f64;
            let mut res1 = 0.0f64;
            // SAFETY: the handle is this session's solver; AMGX writes the
            // four scalars it is handed.
            unsafe {
                let _ = (api.AMGX_solver_get_iterations_number)(slv, &mut iters);
                let _ = (api.AMGX_solver_get_status)(slv, &mut status);
                if iters > 0 {
                    let _ = (api.AMGX_solver_get_iteration_residual)(slv, 0, 0, &mut res0);
                    let _ =
                        (api.AMGX_solver_get_iteration_residual)(slv, iters - 1, 0, &mut res1);
                }
            }
            Ok((iters, status, res0, res1, secs))
        }
    }

    impl Drop for Session {
        fn drop(&mut self) {
            // The library is process-wide and never unloaded (the `API`
            // static holds it), so the pointers below are valid for as long
            // as any Session can exist.
            let Ok(api) = api() else { return };
            // SAFETY: each handle was produced by the matching create call and
            // is destroyed exactly once, in reverse order of creation. Errors
            // are ignored because a destructor has nowhere to report them and
            // leaking would be worse.
            unsafe {
                let _ = (api.AMGX_solver_destroy)(self.slv);
                let _ = (api.AMGX_vector_destroy)(self.sol);
                let _ = (api.AMGX_vector_destroy)(self.rhs);
                let _ = (api.AMGX_matrix_destroy)(self.mtx);
                let _ = (api.AMGX_resources_destroy)(self.rsc);
                let _ = (api.AMGX_config_destroy)(self.cfg);
                let _ = (api.AMGX_finalize)();
            }
        }
    }
}

// ==========================================================================
//  Tests
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::PathBuf;

    /// With the feature off the backend is still a candidate; what it is not
    /// is applicable. The distinction is the whole point of the file.
    #[test]
    fn without_the_feature_it_is_listed_but_unavailable() {
        let b = AmgxBackend::new();
        let probe = SystemProbe { n_cells: 1_000_000, symmetric: true, ..Default::default() };

        assert_eq!(b.name(), "AMGX");
        assert_eq!(AmgxBackend::compiled_in(), cfg!(feature = "amgx"));

        if !AmgxBackend::compiled_in() {
            assert!(!b.applicable(&probe));
            assert!(
                b.why_not(&probe).contains("feature 'amgx' not enabled"),
                "{}",
                b.why_not(&probe)
            );
        }
    }

    #[test]
    fn a_small_mesh_is_below_the_amg_floor() {
        let b = AmgxBackend::new();
        let probe = SystemProbe { n_cells: 100, symmetric: true, ..Default::default() };
        assert!(!b.applicable(&probe));
        assert!(!AmgxBackend::suits(&probe));
    }

    /// The search of SPEC-LIT §141.20 on fixed inputs: an explicit
    /// `AMGX_DLL` is used alone, `AMGX_DIR` expands to the five places a
    /// build puts the DLL, the empty string is unset, and what is left is
    /// the bare name the system loader resolves along PATH.
    #[test]
    fn the_search_order_is_amgx_dll_then_amgx_dir_then_path() {
        use std::ffi::OsStr;
        use std::path::Path;

        assert_eq!(
            candidates_from(Some(OsStr::new("X/a.dll")), Some(OsStr::new("D"))),
            vec![Path::new("X/a.dll").to_path_buf()]
        );
        let d = Path::new("D");
        assert_eq!(
            candidates_from(None, Some(OsStr::new("D"))),
            vec![
                d.join(LIB_NAME),
                d.join("bin").join(LIB_NAME),
                d.join("lib").join(LIB_NAME),
                d.join("build").join(LIB_NAME),
                d.join("build").join("Release").join(LIB_NAME),
            ]
        );
        assert_eq!(
            candidates_from(Some(OsStr::new("")), None),
            vec![PathBuf::from(LIB_NAME)]
        );
        assert_eq!(
            candidates_from(None, Some(OsStr::new(""))),
            vec![PathBuf::from(LIB_NAME)]
        );
    }

    /// `1` requires; `0`, `true`, the empty string and unset do not.
    #[test]
    fn only_the_value_1_requires_amgx() {
        use std::ffi::OsStr;

        assert!(require_from(Some(OsStr::new("1"))));
        assert!(!require_from(Some(OsStr::new("0"))));
        assert!(!require_from(Some(OsStr::new("true"))));
        assert!(!require_from(Some(OsStr::new(""))));
        assert!(!require_from(None));
    }

    /// Absent and required is an error naming the switch and the reason;
    /// absent and not required is a printed skip and `Ok(false)`.
    #[test]
    fn require_turns_absence_into_an_error() {
        let err = absence_verdict(true, "R").expect_err("required absence is an error");
        let msg = err.to_string();
        assert!(msg.contains("OFGPU_REQUIRE_AMGX=1"), "{msg}");
        assert!(msg.contains("R"), "{msg}");
        assert_eq!(absence_verdict(false, "R").ok(), Some(false));
    }

    /// A candidate that does not exist gives the "AMGX library not loaded"
    /// reason, names the path it tried, and names the variable that would
    /// have fixed it - without touching the process-wide cache.
    #[cfg(feature = "amgx")]
    #[test]
    fn a_missing_library_is_unavailable_with_the_paths_it_tried() {
        let err = probe_paths(&[PathBuf::from("Z:/no/such/dir/amgxsh.dll")])
            .expect_err("nothing exists at that path");
        assert!(err.contains("AMGX library not loaded"), "{err}");
        assert!(err.contains("Z:/no/such/dir/amgxsh.dll"), "{err}");
        assert!(err.contains("AMGX_DLL"), "{err}");
    }

    /// SPEC-LIT §141.21: `OFGPU_AMGX_REUSE=0`, and only `0`, turns the
    /// structure reuse off.
    #[test]
    fn reuse_is_on_unless_the_value_is_0() {
        use std::ffi::OsStr;

        assert!(reuse_from(None));
        assert!(!reuse_from(Some(OsStr::new("0"))));
        assert!(reuse_from(Some(OsStr::new("1"))));
        assert!(reuse_from(Some(OsStr::new(""))));
        assert!(reuse_from(Some(OsStr::new("no"))));
        assert!(AmgxBackend::new().with_reuse(false).with_reuse(true).reuse());
        assert!(!AmgxBackend::new().with_reuse(false).reuse());
        assert_eq!(AmgxBackend::new().setup_counts(), (0, 0));
    }

    /// The reuse key goes into the session's configuration only with reuse
    /// on, never into [`DEFAULT_CONFIG`] itself: `-1` with a plain
    /// `AMGX_solver_setup` would freeze the first matrix's hierarchy.
    #[test]
    fn the_reuse_key_is_appended_only_when_reuse_is_on() {
        assert_eq!(config_for("a=1", true), "a=1,amg:structure_reuse_levels=-1");
        assert_eq!(config_for("a=1", false), "a=1");
        assert!(!DEFAULT_CONFIG.contains("structure_reuse_levels"));
        assert!(DEFAULT_CONFIG.contains("preconditioner(amg)=AMG"));
    }

    /// SPEC-LIT §161.28: the case's controls carried, the threshold of (161.28a),
    /// and the four refusals by name.
    #[test]
    fn the_case_rule_carries_the_controls_and_refuses_what_it_cannot() {
        let ctrl = SolverControls { tolerance: 1e-7, rel_tol: 0.01, max_iter: 300, ..Default::default() };
        let r = CaseRule::from_controls(&ctrl).expect("the roadster's p controls");
        assert_eq!((r.tolerance, r.rel_tol, r.max_iter), (1e-7, 0.01, 300));
        // tau = max(tol nf, relTol r0): the absolute test binds below, the
        // relative one above.
        assert_eq!(r.threshold(2.0, 1e-6), (1e-7 as Scalar as f64) * 2.0);
        assert_eq!(r.threshold(2.0, 1.0), f64::from(0.01 as Scalar) * 1.0);
        let off = CaseRule::from_controls(&SolverControls { rel_tol: 0.0, ..ctrl }).expect("relTol 0");
        assert_eq!(off.threshold(2.0, 1e6), (1e-7 as Scalar as f64) * 2.0);

        for (bad, needle) in [
            (SolverControls { min_iter: 2, ..ctrl }, "minIter"),
            (SolverControls { max_iter: 0, ..ctrl }, "maxIter"),
            (SolverControls { precon: Preconditioner::CartesianMg, ..ctrl }, "cartesianMG"),
            (SolverControls { tolerance: 0.0, rel_tol: 0.0, ..ctrl }, "no stopping"),
        ] {
            let e = CaseRule::from_controls(&bad).expect_err(needle).to_string();
            assert!(e.contains(needle) && e.contains("161.28"), "{e}");
            assert!(AmgxBackend::for_case(&bad).is_err());
        }
        let b = AmgxBackend::for_case(&ctrl).expect("for_case");
        assert_eq!(b.case_rule(), Some(r));
        assert!(AmgxBackend::new().case_rule().is_none());
        // The line a run prints says that the case's rule is the one read.
        let note = b.controls_note().expect("a note");
        assert!(note.contains("maxIter 300 of solvers/p") && !note.contains("solvers/p is not read"), "{note}");
        assert!(AmgxBackend::new().controls_note().expect("a note").contains("solvers/p is not read"));
    }

    /// SPEC-LIT §161.28: the method's own keys kept, the four stopping keys
    /// the case's - also when the method string names them itself.
    #[test]
    fn the_case_config_keeps_the_method_and_appends_the_case_rule() {
        let c = case_config_from(CASE_METHOD, 300);
        for kv in [
            "solver(main)=PCG",
            "determinism_flag=1",
            "amg:algorithm=AGGREGATION",
            "amg:selector=SIZE_8",
            "amg:smoother(jac)=BLOCK_JACOBI",
            "amg:presweeps=1",
            "amg:postsweeps=1",
        ] {
            assert!(c.contains(kv), "{kv} missing from {c}");
        }
        assert!(c.ends_with(
            "main:max_iters=300,main:tolerance=1,main:norm=L1,main:convergence=ABSOLUTE"
        ), "{c}");
        assert!(CASE_METHOD.contains(&format!("amg:selector={CASE_SELECTOR}")));
        let o = case_config_from("config_version=2, main:tolerance=1e-12 ,main:norm=L2,x=1", 7);
        assert_eq!(
            o,
            "config_version=2,x=1,main:max_iters=7,main:tolerance=1,main:norm=L1,main:convergence=ABSOLUTE"
        );
    }
}
