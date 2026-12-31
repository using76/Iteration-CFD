// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.

//! One CUDA graph of a whole time step (SPD-04, `SPEC-LIT` 81.16).
//!
//! Provenance: written from `SPEC-LIT` sections 81 and 113.6, this
//! repository's own, and NVIDIA's CUDA Programming Guide, "CUDA Graphs", and
//! driver API reference: a WHILE conditional node's body holds kernels,
//! memsets and copies of one context, its condition is set by
//! `cudaGraphSetConditional` on a handle of the outermost graph, a graph that
//! holds such a node has one instance and is no child of another, and a
//! stream may capture into a graph that already exists.
//! No GPL-licensed source was consulted.
//!
//! The step's own code is what is recorded: between [`start`] and [`finish`]
//! its launches go into the graph and not to the card. Two things differ
//! while it is recorded, and [`recording`] says so to whoever has to know:
//!
//! * a number that belongs to the step is not baked in. [`number`] gives the
//!   kernel the address of its place in a [`Table`], which the host writes
//!   before every launch;
//! * a linear solve is a loop on the card ([`repeat`]) that stops by the test
//!   of the solve, and its end is read with the step.

use std::cell::RefCell;
use std::ops::Range;

use cudarc::driver::{sys, DevicePtr};

use crate::device::{DevBuf, Gpu};
use crate::error::{Error, Result};
use crate::io::case::{LinearSolverKind, Preconditioner};
use crate::solver::SolverControls;
use crate::types::Vec3;
use crate::Scalar;

/// A number of the step, by its place in the [`Table`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Slot {
    Dt,
    /// `1/dt`.
    PerDt,
    /// `dt` over the sub-cycles.
    Dtau,
    /// `g_eff`; three places, as the next three.
    Gravity,
    Centre = 6,
    Omega = 9,
    OmegaDot = 12,
    /// `rho cp / dt` of the liquid, then of the gas.
    HeatPerDt = 15,
    /// `dt / (rho cp)` of the liquid, then of the gas.
    DtPerHeat = 17,
    /// `dt / L`.
    DtPerLatent = 19,
    /// The factor of the mass transfer's Courant number over `dt`.
    DilationPerDt = 20,
    /// `p0 / R_s` of the gas at the step's level and its two old ones.
    P0PerRs = 21,
    /// `p0 / R`, the same.
    P0PerR = 24,
    P0 = 27,
    /// `dp0/dt`, of the step before.
    Dp0dt = 28,
    /// `1 / (gamma p0)`.
    InvGammaP0 = 29,
    /// `cp p0 / R_s`.
    CpP0PerRs = 30,
}

/// Places in a [`Table`].
pub(crate) const SLOTS: usize = 31;
/// Numbers of one solve among the results; `kryPack`'s.
pub(crate) const SOLVE: usize = 12;

/// The numbers of one step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Table([f64; SLOTS]);

impl Table {
    /// Every place says that it was not set.
    pub(crate) fn new() -> Self {
        Self([f64::NAN; SLOTS])
    }

    pub(crate) fn set(&mut self, at: Slot, of: usize, v: Scalar) {
        self.0[at as usize + of] = f64::from(v);
    }

    pub(crate) fn set3(&mut self, at: Slot, v: [f64; 3]) {
        self.0[at as usize..at as usize + 3].copy_from_slice(&v);
    }

    /// Onto the card: a copy that is staged and not waited for.
    pub(crate) fn write(&self, gpu: &Gpu, to: &mut DevBuf<f64>) -> Result<()> {
        gpu.write(to, &self.0)
    }
}

/// A solve in a graph: what its end is judged by.
pub(crate) struct Solve {
    pub ctrl: SolverControls,
    /// The tolerance the case asked for, where the solve ran to another.
    pub asked: Option<Scalar>,
    /// Where its [`SOLVE`] numbers stand among the step's results.
    pub at: usize,
}

/// What a step of `ofgpu-lowmach` leaves for the host to read at its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Left {
    /// The three solves of the momentum predictor's last pass, by number.
    Momentum,
    /// The last pressure solve, by number.
    Pressure,
    /// The largest flux imbalance.
    Continuity,
    /// The parts of (133.22)'s two integrals.
    Dilatation,
    InvGamma,
    /// The integrals of the sources and of the conduction.
    SourceQ,
    ConductionQ,
    /// [`crate::energy::GasState::scan`].
    Scan,
    /// Where a cp field may not be used, cells and boundary faces.
    CpRefused,
}

struct Recording {
    stream: sys::CUstream,
    graph: sys::CUgraph,
    /// The table on the card, and what it holds of the step being recorded.
    at: u64,
    table: Table,
    /// Where the step's results go, how many numbers there is room for and
    /// how many are taken.
    results: u64,
    room: usize,
    used: usize,
    solves: Vec<Solve>,
    left: Vec<(Left, Range<usize>)>,
}

impl Recording {
    /// `n` places among the results.
    fn take(&mut self, n: usize) -> Result<usize> {
        let at = self.used;
        if at + n > self.room {
            return Err(Error::Config(format!("step_graph: a step leaves more than {} numbers (SPEC-LIT 81.16)", self.room)));
        }
        self.used += n;
        Ok(at)
    }
}

thread_local! {
    /// The recording of this thread, whose [`Gpu`] is its own.
    static NOW: RefCell<Option<Recording>> = const { RefCell::new(None) };
}

fn with<T>(f: impl FnOnce(&mut Recording) -> T) -> Option<T> {
    NOW.with_borrow_mut(|r| r.as_mut().map(f))
}

fn nothing_recorded() -> Error {
    Error::Config("step_graph: no step is being recorded (SPEC-LIT 81.16)".into())
}

/// Whether the launches of `gpu` now go into the graph of a step.
pub(crate) fn recording(gpu: &Gpu) -> bool {
    NOW.with_borrow(|r| r.as_ref().is_some_and(|r| r.stream == gpu.stream().cu_stream()))
}

/// `v`, or while a step is recorded the address of place `at + of`, in the
/// form `ofgpuOfStep` of `cuda/ofgpu_device.cuh` takes.
///
/// A place that holds another number than `v` would replay another step than
/// the one recorded: that is a defect of this program and stops it.
pub(crate) fn number(at: Slot, of: usize, v: Scalar) -> Scalar {
    number64(at, of, f64::from(v)) as Scalar
}

pub(crate) fn number64(at: Slot, of: usize, v: f64) -> f64 {
    let place = at as usize + of;
    with(|r| {
        assert_eq!(r.table.0[place].to_bits(), v.to_bits(), "step_graph: {at:?} + {of} is not the step's number");
        f64::from_bits(0xFFF8_0000_0000_0000 | (r.at + 8 * place as u64))
    })
    .unwrap_or(v)
}

pub(crate) fn vector(at: Slot, v: Vec3) -> Vec3 {
    Vec3::new(number(at, 0, v.x), number(at, 1, v.y), number(at, 2, v.z))
}

fn ok(r: sys::CUresult) -> Result<()> {
    Ok(r.result()?)
}

/// Begin to record: `gpu`'s launches go into a graph of their own until
/// [`finish`] or [`give_up`]. `table` stands in `on`; what the step leaves
/// goes into `results` from place `from` on.
pub(crate) fn start(gpu: &Gpu, table: Table, on: &DevBuf<f64>, results: &DevBuf<f64>, from: usize) -> Result<()> {
    if gpu.is_capturing() {
        return Err(Error::Config("step_graph: this stream is being captured already (SPEC-LIT 81.16)".into()));
    }
    gpu.ctx().bind_to_thread()?;
    let (stream, mut graph) = (gpu.stream().cu_stream(), std::ptr::null_mut());
    let at = on.device_ptr(gpu.stream()).0;
    let room = results.len() - from;
    let results = results.device_ptr(gpu.stream()).0 + 8 * from as u64;
    // SAFETY: a graph made here and this `Gpu`'s own stream.
    unsafe {
        ok(sys::cuGraphCreate(&mut graph, 0))?;
        if let Err(e) = begin(stream, graph, &[]) {
            sys::cuGraphDestroy(graph);
            return Err(e);
        }
    }
    gpu.set_capturing(true);
    NOW.set(Some(Recording { stream, graph, at, table, results, room, used: 0, solves: Vec::new(), left: Vec::new() }));
    Ok(())
}

/// SAFETY: `graph` is alive, `after` are nodes of it, `stream` is not
/// captured.
unsafe fn begin(stream: sys::CUstream, graph: sys::CUgraph, after: &[sys::CUgraphNode]) -> Result<()> {
    let relaxed = sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED;
    ok(sys::cuStreamBeginCaptureToGraph(stream, graph, after.as_ptr(), std::ptr::null(), after.len(), relaxed))
}

/// The nodes the next launch of the captured `stream` would follow.
///
/// SAFETY: `stream` is being captured.
unsafe fn ends(stream: sys::CUstream) -> Result<Vec<sys::CUgraphNode>> {
    let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    let null = std::ptr::null_mut();
    let mut n = 0usize;
    ok(sys::cuStreamGetCaptureInfo_v3(stream, &mut status, null, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), &mut n))?;
    let mut nodes: *const sys::CUgraphNode = std::ptr::null();
    ok(sys::cuStreamGetCaptureInfo_v3(stream, &mut status, null, std::ptr::null_mut(), &mut nodes, std::ptr::null_mut(), &mut n))?;
    Ok(if n == 0 { Vec::new() } else { std::slice::from_raw_parts(nodes, n).to_vec() })
}

/// A loop on the card. `enter` launches what sets its condition before it and
/// `body` what it repeats, its last launch setting the condition anew; both
/// are given the handle to set it by.
pub(crate) fn repeat(
    gpu: &Gpu,
    enter: impl FnOnce(u64) -> Result<()>,
    body: impl FnOnce(u64) -> Result<()>,
) -> Result<()> {
    let (stream, graph) = with(|r| (r.stream, r.graph)).ok_or_else(nothing_recorded)?;
    let ctx = gpu.ctx().cu_ctx();
    let mut handle = 0;
    // SAFETY: the handle belongs to the outermost graph, as it has to.
    unsafe { ok(sys::cuGraphConditionalHandleCreate(&mut handle, graph, ctx, 0, 0))? };
    enter(handle)?;
    // SAFETY: the stream is captured into `graph`; the capture is moved to the
    // node's body and back behind the node.
    unsafe {
        let before = ends(stream)?;
        let mut same = std::ptr::null_mut();
        ok(sys::cuStreamEndCapture(stream, &mut same))?;
        let mut p: sys::CUgraphNodeParams = std::mem::zeroed();
        p.type_ = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_CONDITIONAL;
        let q = &mut p.__bindgen_anon_1.conditional;
        q.handle = handle;
        q.type_ = sys::CUgraphConditionalNodeType::CU_GRAPH_COND_TYPE_WHILE;
        q.size = 1;
        q.ctx = ctx;
        let mut node = std::ptr::null_mut();
        ok(sys::cuGraphAddNode_v2(&mut node, graph, before.as_ptr(), std::ptr::null(), before.len(), &mut p))?;
        let inner = *p.__bindgen_anon_1.conditional.phGraph_out;
        begin(stream, inner, &[])?;
        body(handle)?;
        ok(sys::cuStreamEndCapture(stream, &mut same))?;
        begin(stream, graph, &[node])
    }
}

/// The address the numbers of the solve that ends here go to.
pub(crate) fn solved(ctrl: &SolverControls) -> Result<u64> {
    with(|r| {
        let at = r.take(SOLVE)?;
        r.solves.push(Solve { ctrl: ctrl.clone(), asked: None, at });
        Ok(r.results + 8 * at as u64)
    })
    .ok_or_else(nothing_recorded)?
}

/// The case asked the last solve for `tolerance`.
pub(crate) fn asked(tolerance: Scalar) {
    with(|r| {
        if let Some(s) = r.solves.last_mut() {
            s.asked = Some(tolerance);
        }
    });
}

/// Leave the first `n` numbers of `from` for the end of the step.
pub(crate) fn leave<T>(gpu: &Gpu, what: Left, from: &DevBuf<T>, n: usize) -> Result<()> {
    if std::mem::size_of::<T>() != 8 || from.len() < n {
        return Err(Error::Config(format!("step_graph: {what:?} is not {n} doubles (SPEC-LIT 81.17)")));
    }
    with(|r| {
        let at = r.take(n)?;
        r.left.push((what, at..at + n));
        // SAFETY: `n` doubles of either array, on the stream being captured.
        unsafe {
            let from = from.device_ptr(gpu.stream()).0;
            ok(sys::cuMemcpyDtoDAsync_v2(r.results + 8 * at as u64, from, 8 * n, r.stream))
        }
    })
    .ok_or_else(nothing_recorded)?
}

/// The last `n` solves are `what`.
pub(crate) fn leave_solves(what: Left, n: usize) {
    with(|r| {
        let end = r.solves.len();
        r.left.push((what, end.saturating_sub(n)..end));
    });
}

/// Why the solve of `field` cannot be in the graph of a step.
pub(crate) fn refuse_solver(field: &str, c: &SolverControls) -> Result<()> {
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

/// The recorded step as a graph to launch.
pub(crate) fn finish(gpu: &Gpu) -> Result<Program> {
    let r = NOW.take().ok_or_else(nothing_recorded)?;
    gpu.set_capturing(false);
    let mut p = Program { graph: r.graph, exec: std::ptr::null_mut(), solves: r.solves, left: r.left, used: r.used };
    let mut same = std::ptr::null_mut();
    // SAFETY: the stream was captured into `p.graph`, which `p` now owns.
    unsafe {
        ok(sys::cuStreamEndCapture(r.stream, &mut same))?;
        ok(sys::cuGraphInstantiateWithFlags(&mut p.exec, p.graph, 0))?;
    }
    Ok(p)
}

/// End a recording that failed or is not wanted, and forget it.
pub(crate) fn give_up(gpu: &Gpu) {
    if abandon() {
        gpu.set_capturing(false);
    }
}

/// [`give_up`] where the stream is not used again; whether there was one.
pub(crate) fn abandon() -> bool {
    let Some(r) = NOW.take() else { return false };
    let mut same = std::ptr::null_mut();
    // SAFETY: as in `finish`. A recording may fail with the capture ended,
    // which the driver then says and which is what is wanted.
    unsafe {
        let _ = sys::cuStreamEndCapture(r.stream, &mut same);
        sys::cuGraphDestroy(r.graph);
    }
    true
}

/// A recorded step.
pub(crate) struct Program {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    pub solves: Vec<Solve>,
    /// What the step left, by place among the results or by solve.
    pub left: Vec<(Left, Range<usize>)>,
    /// Numbers among the results.
    pub used: usize,
}

impl Program {
    pub(crate) fn launch(&self, gpu: &Gpu) -> Result<()> {
        gpu.ctx().bind_to_thread()?;
        // SAFETY: an instance on `gpu`'s context; the buffers it works on
        // belong to the solver that owns it.
        unsafe { ok(sys::cuGraphLaunch(self.exec, gpu.stream().cu_stream())) }
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: made in `finish`. The driver keeps a running instance until
        // it has run.
        unsafe {
            if !self.exec.is_null() {
                sys::cuGraphExecDestroy(self.exec);
            }
            sys::cuGraphDestroy(self.graph);
        }
    }
}

/// The twin of `cubin` whose kernels take a number of the step by its address
/// (`build.rs`, `STEP_TWIN_UNITS`), or `cubin` itself where it has none.
pub(crate) fn twin(cubin: &[u8]) -> &[u8] {
    use crate::kernels as k;
    let pairs: [(&'static [u8], &'static [u8]); 10] = [
        (k::ENERGY, k::ENERGY_STEP),
        (k::FIELD, k::FIELD_STEP),
        (k::FV, k::FV_STEP),
        (k::KRYLOV, k::KRYLOV_STEP),
        (k::VOF, k::VOF_STEP),
        (k::VOF_INTERFACE_GRAVITY, k::VOF_INTERFACE_GRAVITY_STEP),
        (k::VOF_INTERFACE_HEAT, k::VOF_INTERFACE_HEAT_STEP),
        (k::VOF_INTERFACE_LAYER, k::VOF_INTERFACE_LAYER_STEP),
        (k::VOF_MOTION, k::VOF_MOTION_STEP),
        (k::VOF_PHASE_CHANGE, k::VOF_PHASE_CHANGE_STEP),
    ];
    pairs.iter().find(|(a, _)| *a == cubin).map_or(cubin, |(_, b)| b)
}
