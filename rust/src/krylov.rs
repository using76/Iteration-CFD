// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.

//! Launching a Krylov solve ahead of the host (SPD-01b, `SPEC-LIT` 113.6).
//!
//! Provenance: written from `SPEC-LIT` sections 8, 113 and 118.4, this
//! repository's own. No GPL-licensed source was consulted.
//!
//! The kernels of `cuda/krylov.cu` stand still once their solve has met its
//! test, and the iteration that met it stays on the card. So the host sends
//! about as many iterations as the last solves of the same unknown took,
//! closes the solve behind them and reads everything it asks of it in one
//! copy. Where that was not enough it sends more. The answer, the count and
//! the residuals are those of a host that looks after every iteration.

use cudarc::driver::{CudaFunction, DevicePtr, PushKernelArg};

use crate::device::{cfg_for, DevBuf, Gpu, KernelSet};
use crate::error::{Error, Result};
use crate::ldu::GpuLduMatrix;
use crate::mesh::GpuMesh;
use crate::solver::{self, one_thread, SolverControls, SolverKernels, SolverPerformance, SolverWorkspace, SymmetryDefects};
use crate::step_graph;
use crate::types::Vec3;
use crate::{Label, Scalar};

/// `f64` values of one solve in the block; mirrors `kryPack`.
const VALUES: usize = 12;
/// Solves whose results one read brings.
pub(crate) const SOLVES: usize = 3;

/// The kernels an iteration launches: the reductions and vector work, and the
/// two sweeps of the incomplete factorisation where they are not its own.
pub(crate) type Kernels<'a> = (&'a SolverKernels, Option<&'a [CudaFunction; 2]>);

/// One Krylov method on one system.
pub(crate) trait Iteration {
    /// Iteration `it`, counted from 0, with its test.
    fn advance(&mut self, gpu: &Gpu, k: Kernels, psi: &mut DevBuf<Scalar>, w: &mut SolverWorkspace, it: usize) -> Result<()>;

    /// What brings `psi` up to date once no more iterations come. It is
    /// launched before anyone knows whether that is so: `last` says it, the
    /// stop word says it, and otherwise it must do nothing.
    fn close(&mut self, _gpu: &Gpu, _k: &SolverKernels, _psi: &mut DevBuf<Scalar>, _w: &mut SolverWorkspace, _last: bool) -> Result<()> {
        Ok(())
    }

    /// An iteration costs its time even where it stands still.
    fn dear(&self) -> bool {
        false
    }
}

/// Of which solve a count is remembered: the unknown, which of its solves in
/// a step, and which correction of a refinement.
pub(crate) type Key = (u64, usize, usize);

/// A solve that has been launched and not read.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sent {
    key: Key,
    n: usize,
    max: usize,
}

impl Sent {
    /// No more iterations are allowed, met or not.
    pub(crate) fn last(&self) -> bool {
        self.n == self.max
    }
}

/// What the workspace remembers of its solves.
#[derive(Default)]
pub(crate) struct Ahead {
    /// The iterations of a solve's last two.
    counts: Vec<(Key, [usize; 2])>,
    /// Which of the step's solves of its unknown the next one is.
    pub(crate) nth: usize,
    /// The next solve's key, where its `psi` does not tell it.
    pub(crate) key: Option<Key>,
    /// The next solve may be left unread, in [`Self::sent`].
    pub(crate) unread: bool,
    pub(crate) sent: Option<Sent>,
    /// The next solve has begun: its matrix is being looked at.
    pub(crate) begun: bool,
}

impl Ahead {
    fn last(&self, key: Key) -> Option<[usize; 2]> {
        self.counts.iter().find(|c| c.0 == key).map(|c| c.1)
    }

    fn remember(&mut self, key: Key, n: usize) {
        match self.counts.iter_mut().find(|c| c.0 == key) {
            Some(c) => c.1 = [n, c.1[0]],
            None => self.counts.push((key, [n, n])),
        }
    }

    /// Every count becomes `n`.
    pub(crate) fn pretend(&mut self, n: usize) {
        self.counts.iter_mut().for_each(|c| c.1 = [n, n]);
    }
}

/// The key of the next solve of `psi`.
pub(crate) fn key_of(gpu: &Gpu, psi: &DevBuf<Scalar>, ahead: &mut Ahead) -> Key {
    let nth = std::mem::take(&mut ahead.nth);
    ahead.key.take().unwrap_or_else(|| (psi.device_ptr(gpu.stream()).0, nth, 0))
}

/// The iterations to send first and next. A long solve's count moves by a
/// third from step to step, so the lesser of its last two goes first.
fn first_batch(last: Option<[usize; 2]>, dear: bool) -> usize {
    match last {
        None => 1,
        Some([n, _]) if dear => n,
        Some([n, _]) if n <= 16 => n + 1,
        Some([n, before]) => n.min(before).max(17),
    }
}

fn next_batch(last: Option<[usize; 2]>, sent: usize) -> usize {
    last.map_or(sent.clamp(1, 16), |[n, _]| (n.max(sent) / 8).max(1))
}

/// One solve as the card left it.
pub(crate) struct Outcome([f64; VALUES]);

impl Outcome {
    /// The performance of a solve that ran in the graph of a step, from its
    /// [`VALUES`] numbers.
    pub(crate) fn of_step(v: &[f64], s: &step_graph::Solve) -> Result<SolverPerformance> {
        let max = s.ctrl.max_iter.max(0) as usize;
        let sent = Sent { key: (0, 0, 0), n: max, max };
        let of = Self(std::array::from_fn(|i| v[i])).performance(&sent, &s.ctrl, &mut Ahead::default())?;
        let mut perf = of.expect("every iteration was allowed");
        if let Some(asked) = s.asked {
            perf.converged &= perf.final_residual <= asked.max(s.ctrl.rel_tol * perf.initial_residual);
        }
        Ok(perf)
    }

    /// `more` of [`Krylov::pack`].
    #[cfg(feature = "single")]
    pub(crate) fn more(&self, i: usize) -> f64 {
        self.0[9 + i]
    }

    /// The solve's residual has ceased to be a number, and it stopped.
    #[cfg(feature = "single")]
    pub(crate) fn gone(&self) -> bool {
        self.0[0] == 3.0
    }

    /// The refusal of an asymmetric matrix, if that is how it ended.
    pub(crate) fn refused(&self, ctrl: &SolverControls) -> Result<()> {
        if self.0[0] != 2.0 {
            return Ok(());
        }
        let v = |i: usize| self.0[5 + i] as Scalar;
        let d = SymmetryDefects { face: v(0), face_scale: v(1), coupled: v(2), coupled_scale: v(3) };
        Err(solver::asymmetric(&d, ctrl))
    }

    /// The solve's performance, or `None` if it needs more iterations.
    pub(crate) fn performance(&self, sent: &Sent, ctrl: &SolverControls, ahead: &mut Ahead) -> Result<Option<SolverPerformance>> {
        self.refused(ctrl)?;
        let converged = self.0[0] == 1.0;
        let gone = self.0[0] == 3.0;
        if !converged && !gone && !sent.last() {
            return Ok(None);
        }
        let mut perf = SolverPerformance {
            n_iterations: if converged || gone { self.0[1] as usize } else { sent.n },
            converged,
            ..Default::default()
        };
        if ctrl.report_residuals {
            solver::scale_residuals(self.0[2] as Scalar, self.0[3] as Scalar, self.0[4] as Scalar, &mut perf);
        }
        ahead.remember(sent.key, perf.n_iterations);
        Ok(Some(perf))
    }
}

/// The module of `cuda/krylov.cu` with its stop word, and the block the
/// results land in. Made once a workspace, by its first solve that is checked.
pub(crate) struct Krylov {
    pub(crate) k: SolverKernels,
    sweeps: [CudaFunction; 2],
    pub(crate) start: CudaFunction,
    refuse: CudaFunction,
    accept: CudaFunction,
    pack: CudaFunction,
    /// The loop's own kernel, in the twin a step is recorded from alone.
    again: Option<CudaFunction>,
    block: DevBuf<f64>,
    nothing: DevBuf<f64>,
}

impl Krylov {
    pub(crate) fn new(gpu: &Gpu) -> Result<Self> {
        Self::of(gpu, &KernelSet::new(gpu, crate::kernels::KRYLOV)?)
    }

    pub(crate) fn of(gpu: &Gpu, set: &KernelSet) -> Result<Self> {
        Ok(Self {
            k: SolverKernels::of(set)?,
            sweeps: [set.func("pcForwardColour")?, set.func("pcBackwardColour")?],
            start: set.func("kryStart")?,
            refuse: set.func("kryRefuse")?,
            accept: set.func("kryAccept")?,
            pack: set.func("kryPack")?,
            again: set.func("kryAgain").ok(),
            block: gpu.zeros(SOLVES * VALUES)?,
            nothing: gpu.zeros(3)?,
        })
    }

    /// A solve begins: the stop word is cleared.
    pub(crate) fn begin(&self, gpu: &Gpu) -> Result<()> {
        begin(gpu, &self.start)
    }

    /// Stop the solve that begins if the four numbers say that its matrix is
    /// not symmetric.
    pub(crate) fn refuse(&self, gpu: &Gpu, defects: &DevBuf<Scalar>) -> Result<()> {
        let tol = SymmetryDefects::tolerance();
        // SAFETY: `defects` holds four values.
        unsafe {
            gpu.stream().launch_builder(&self.refuse).arg(defects).arg(&tol).launch(one_thread())?;
        }
        Ok(())
    }

    /// Component `cmpt` of `out` from the solve just launched, once it stops.
    pub(crate) fn accept(&self, gpu: &Gpu, out: &mut DevBuf<Vec3>, x: &DevBuf<Scalar>, cmpt: Label, n: usize, last: bool) -> Result<()> {
        let (nl, last) = (solver::to_label(n)?, Label::from(last));
        // SAFETY: both arrays hold a value for each of the `n` cells.
        unsafe {
            gpu.stream().launch_builder(&self.accept).arg(out).arg(x).arg(&cmpt).arg(&nl).arg(&last).launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// The solve just launched into place `at` of the block, with three more
    /// numbers of the caller's.
    pub(crate) fn pack(&self, gpu: &Gpu, w: &SolverWorkspace, at: usize, more: Option<&DevBuf<f64>>) -> Result<()> {
        let out = self.block.device_ptr(gpu.stream()).0 + 8 * (at * VALUES) as u64;
        self.pack_to(gpu, w, out, more)
    }

    /// [`Self::pack`] into the `VALUES` places from the address `out` on.
    fn pack_to(&self, gpu: &Gpu, w: &SolverWorkspace, out: u64, more: Option<&DevBuf<f64>>) -> Result<()> {
        let more = more.unwrap_or(&self.nothing);
        // SAFETY: scalars of the workspace, four of `defects`, three of `more`.
        unsafe {
            gpu.stream()
                .launch_builder(&self.pack)
                .arg(&out)
                .arg(&w.initial_res)
                .arg(&w.final_res)
                .arg(&w.norm_factor)
                .arg(&w.defects)
                .arg(more)
                .launch(one_thread())?;
        }
        Ok(())
    }

    /// The first `solves` places of the block: one copy, which the host waits
    /// in until all that was launched before it is done.
    pub(crate) fn read(&self, gpu: &Gpu, solves: usize) -> Result<Vec<Outcome>> {
        gpu.refuse_during_capture("read of a solve")?;
        let v = gpu.stream().clone_dtoh(&self.block.slice(0..solves * VALUES))?;
        Ok(v.chunks_exact(VALUES).map(|c| Outcome(std::array::from_fn(|i| c[i]))).collect())
    }
}

pub(crate) fn begin(gpu: &Gpu, start: &CudaFunction) -> Result<()> {
    // SAFETY: the kernel has no argument and writes its module's two words.
    unsafe {
        gpu.stream().launch_builder(start).launch(one_thread())?;
    }
    Ok(())
}

/// The iterations of a solve whose first residual, norm and vectors are
/// ready, and its end.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    gpu: &Gpu,
    k: &SolverKernels,
    psi: &mut DevBuf<Scalar>,
    b: &DevBuf<Scalar>,
    a: &GpuLduMatrix,
    m: &GpuMesh,
    w: &mut SolverWorkspace,
    ctrl: &SolverControls,
    method: &mut dyn Iteration,
) -> Result<SolverPerformance> {
    if ctrl.fixed_iters {
        let mut perf = SolverPerformance { n_iterations: ctrl.max_iter.max(0) as usize, ..Default::default() };
        for it in 0..perf.n_iterations {
            method.advance(gpu, (k, None), psi, w, it)?;
        }
        method.close(gpu, k, psi, w, perf.n_iterations > 0)?;
        solver::finish_solve(gpu, k, psi, b, a, m, w, ctrl, &mut perf)?;
        return Ok(perf);
    }
    let mut g = w.take_krylov(gpu)?;
    let out = checked(gpu, k, psi, b, a, m, w, ctrl, method, &mut g);
    w.krylov = Some(g);
    out
}

#[allow(clippy::too_many_arguments)]
fn checked(
    gpu: &Gpu,
    k: &SolverKernels,
    psi: &mut DevBuf<Scalar>,
    b: &DevBuf<Scalar>,
    a: &GpuLduMatrix,
    m: &GpuMesh,
    w: &mut SolverWorkspace,
    ctrl: &SolverControls,
    method: &mut dyn Iteration,
    g: &mut Krylov,
) -> Result<SolverPerformance> {
    if !std::mem::take(&mut w.ahead.begun) {
        g.begin(gpu)?;
    }
    // A system that meets the test from the start is not iterated.
    solver::convergence_test(gpu, &g.k, &mut w.flag, &w.initial_res, &w.initial_res, &w.norm_factor, ctrl, 0)?;

    if step_graph::recording(gpu) {
        return recorded(gpu, k, psi, b, a, m, w, ctrl, method, g);
    }

    let key = key_of(gpu, psi, &mut w.ahead);
    let last = w.ahead.last(key);
    let unread = std::mem::take(&mut w.ahead.unread) && last.is_some();
    let mut sent = Sent { key, n: 0, max: ctrl.max_iter.max(0) as usize };
    let mut batch = first_batch(last, method.dear());
    loop {
        let to = sent.max.min(sent.n + batch);
        for it in sent.n..to {
            method.advance(gpu, (&g.k, Some(&g.sweeps)), psi, w, it)?;
        }
        sent.n = to;
        method.close(gpu, k, psi, w, sent.last() && to > 0)?;
        if ctrl.report_residuals {
            solver::true_residual(gpu, k, psi, b, a, m, w)?;
        }
        if unread {
            w.ahead.sent = Some(sent);
            return Ok(SolverPerformance::default());
        }
        g.pack(gpu, w, 0, None)?;
        let r = g.read(gpu, 1)?;
        if let Some(perf) = r[0].performance(&sent, ctrl, &mut w.ahead)? {
            return Ok(perf);
        }
        batch = next_batch(last, to);
    }
}

/// [`checked`] in the graph of a step (SPEC-LIT 81.16): the first iteration,
/// a loop on the card that ends by the solve's test or by `maxIter`, and the
/// iterations `maxIter` leaves behind the last whole turn of it. The numbers
/// go to the step's results, and what is returned says nothing.
#[allow(clippy::too_many_arguments)]
fn recorded(
    gpu: &Gpu,
    k: &SolverKernels,
    psi: &mut DevBuf<Scalar>,
    b: &DevBuf<Scalar>,
    a: &GpuLduMatrix,
    m: &GpuMesh,
    w: &mut SolverWorkspace,
    ctrl: &SolverControls,
    method: &mut dyn Iteration,
    g: &mut Krylov,
) -> Result<SolverPerformance> {
    let again = g.again.clone().ok_or_else(|| {
        Error::Config("a step is recorded from the step kernels; call Gpu::use_step_kernels first (SPEC-LIT 81.16)".into())
    })?;
    w.ahead.nth = 0;
    w.ahead.key = None;
    w.ahead.unread = false;
    let max = ctrl.max_iter.max(0) as usize;
    // An even number: a method may swap two vectors every iteration.
    let every = ctrl.check_interval.max(1) as usize;
    let by = if every % 2 == 0 { every } else { 2 * every };
    let kn: Kernels = (&g.k, Some(&g.sweeps));
    if max > 0 {
        method.advance(gpu, kn, psi, w, 0)?;
    }
    let room = max.saturating_sub(1);
    let mut left = room;
    if room >= by {
        left = room % by;
        let (byl, rooml) = (solver::to_label(by)?, solver::to_label(room)?);
        let ask = |handle: u64, made: Label| -> Result<()> {
            // SAFETY: three numbers and the handle of the loop it stands in.
            unsafe {
                gpu.stream().launch_builder(&again).arg(&handle).arg(&made).arg(&byl).arg(&rooml).launch(one_thread())?;
            }
            Ok(())
        };
        step_graph::repeat(gpu, |h| ask(h, 0), |h| {
            for it in 1..=by {
                method.advance(gpu, kn, psi, w, it)?;
            }
            ask(h, byl)
        })?;
    }
    for it in 1..=left {
        method.advance(gpu, kn, psi, w, it)?;
    }
    method.close(gpu, k, psi, w, max > 0)?;
    if ctrl.report_residuals {
        solver::true_residual(gpu, k, psi, b, a, m, w)?;
    }
    g.pack_to(gpu, w, step_graph::solved(ctrl)?, None)?;
    Ok(SolverPerformance { converged: true, ..Default::default() })
}
