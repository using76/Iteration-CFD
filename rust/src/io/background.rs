// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Results are written while the solver goes on (SPEC-LIT 44.11).
//!
//! At a write time a driver names its fields in a [`Snapshot`] and hands it to
//! [`Results`], which copies them in one batch into page-locked memory and
//! gives them to a thread of its own. The solver waits for that copy alone:
//! what is derived for a file, the text and the disk are the thread's.
//!
//! Two snapshots are held at most, the one being written among them; a third
//! waits for the first. Where the machine has no room for the two, every
//! write is made before the solver goes on, as it was before. An error of the
//! thread, a panic too, comes out of the next call on [`Results`], and nothing
//! is written after it.
//!
//! No GPL-licensed source was consulted.

use std::any::Any;
use std::marker::PhantomData;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Instant;

use cudarc::driver::{result, CudaContext, CudaStream, DevicePtr, DeviceRepr};

use crate::device::{DevBuf, Gpu};
use crate::error::{Error, Result};
use crate::field::{GpuScalarField, GpuSurfaceScalarField, GpuVectorField};
use crate::field_setup::{place_scalar_field, place_surface_scalar_field, place_vector_field};
use crate::io::fields::{RawScalarField, RawVectorField};
use crate::io::output_plan::{FieldSelection, VolumeTarget};
use crate::io::output_types::OutputField;
use crate::io::writer::{cartesian_info, CartesianInfo, FoamField, ResultWriter, WriteCtx};
use crate::mesh::HostMesh;
use crate::{Scalar, Vec3};

// ==========================================================================
//  The memory a snapshot is copied into
// ==========================================================================

/// Host memory of whole 64-bit words, so that every type copied into it is
/// aligned: page-locked, which the card fills several times as fast, or plain.
enum Block {
    Locked { at: *mut u64, bytes: usize, ctx: Arc<CudaContext> },
    Plain(Vec<u64>),
}

// Safety: `Locked` is the only owner of its memory, which CUDA lets any
// thread read and write; freeing it binds the context first.
unsafe impl Send for Block {}

impl Block {
    fn locked(gpu: &Gpu, bytes: usize) -> Result<Self> {
        // Safety: a fresh allocation, freed once in `drop`. Flags 0: cached
        // memory, for the thread reads all of it.
        let at = unsafe { result::malloc_host(bytes.max(8), 0)? }.cast();
        Ok(Self::Locked { at, bytes, ctx: gpu.ctx().clone() })
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Locked { bytes, .. } => *bytes,
            Self::Plain(v) => 8 * v.len(),
        }
    }

    fn start(&self) -> *const u8 {
        match self {
            Self::Locked { at, .. } => at.cast_const().cast(),
            Self::Plain(v) => v.as_ptr().cast(),
        }
    }

    fn start_mut(&mut self) -> *mut u8 {
        match self {
            Self::Locked { at, .. } => at.cast(),
            Self::Plain(v) => v.as_mut_ptr().cast(),
        }
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        if let Self::Locked { at, ctx, .. } = self {
            // Safety: from `malloc_host`, and dropped once. A failure at the
            // end of a program has no one to go to.
            unsafe {
                let _ = ctx.bind_to_thread();
                let _ = result::free_host(at.cast());
            }
        }
    }
}

/// Where one device buffer's values stand in a [`HostImage`].
pub struct Piece<T> {
    at: usize,
    n: usize,
    of: PhantomData<fn() -> T>,
}

impl<T> Clone for Piece<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Piece<T> {}

/// The values of a snapshot on the host.
pub struct HostImage<'a>(&'a Block);

impl HostImage<'_> {
    pub fn get<T: DeviceRepr + Copy>(&self, p: Piece<T>) -> &[T] {
        assert!(p.at + p.n * size_of::<T>() <= self.0.bytes(), "a piece of another snapshot");
        // Safety: inside the block, at a multiple of 8 bytes, and written by
        // the copy that `Snapshot::copy` queued for this very piece as `T`,
        // which was waited for before the block was handed on.
        unsafe { std::slice::from_raw_parts(self.0.start().add(p.at).cast(), p.n) }
    }
}

// ==========================================================================
//  What a driver hands over
// ==========================================================================

enum Payload {
    Scalar(RawScalarField),
    Vector(RawVectorField),
    Surface(RawScalarField),
}

type Make = Box<dyn FnOnce(&HostImage, &HostMesh) -> Result<Payload> + Send>;
type WriteFile = Box<dyn Fn(&Path) -> Result<()> + Send>;
type Copy2Host<'f> = Box<dyn FnOnce(&Arc<CudaStream>, *mut u8) -> Result<()> + 'f>;

/// The fields of one write time, by name, in the order they are written.
/// Borrows the device's buffers until [`Results::hand_over`] has copied them.
pub struct Snapshot<'f> {
    name: String,
    time: Scalar,
    copies: Vec<Copy2Host<'f>>,
    bytes: usize,
    fields: Vec<(String, Make)>,
    files: Vec<(String, WriteFile)>,
}

impl<'f> Snapshot<'f> {
    /// `name` is the time folder's, as [`WriteCtx::name`].
    pub fn new(name: impl Into<String>, time: Scalar) -> Self {
        Self { name: name.into(), time, copies: Vec::new(), bytes: 0, fields: Vec::new(), files: Vec::new() }
    }

    /// Bring one device buffer over, for [`Self::derived`].
    pub fn copy<T: DeviceRepr + Copy>(&mut self, from: &'f DevBuf<T>) -> Piece<T> {
        assert!(align_of::<T>() <= 8);
        let (at, n) = (self.bytes, from.len());
        self.bytes += (n * size_of::<T>()).next_multiple_of(8);
        if n > 0 {
            self.copies.push(Box::new(move |stream, to| {
                let (source, _guard) = from.device_ptr(stream);
                // Safety: `at..at + n` is this piece's alone in a block of at
                // least `self.bytes`; the caller waits for the stream before
                // anyone reads it or lets go of the block.
                unsafe {
                    let to = std::slice::from_raw_parts_mut(to.add(at).cast::<T>(), n);
                    result::memcpy_dtoh_async(to, source, stream.cu_stream())?;
                }
                Ok(())
            }));
        }
        Piece { at, n, of: PhantomData }
    }

    /// A `volScalarField` with `out`'s patch types; its cells and its faces.
    pub fn scalar(
        &mut self,
        name: impl Into<String>,
        mut out: RawScalarField,
        f: &'f GpuScalarField,
    ) -> (Piece<Scalar>, Piece<Scalar>) {
        let (cells, faces) = (self.copy(&f.f), self.copy(&f.bf));
        self.derived(name, move |h, m| {
            place_scalar_field(&mut out, h.get(cells).to_vec(), h.get(faces), m)?;
            Ok(out)
        });
        (cells, faces)
    }

    /// [`Self::scalar`] for a `volVectorField`.
    pub fn vector(
        &mut self,
        name: impl Into<String>,
        mut out: RawVectorField,
        f: &'f GpuVectorField,
    ) -> (Piece<Vec3>, Piece<Vec3>) {
        let (cells, faces) = (self.copy(&f.f), self.copy(&f.bf));
        self.derived_vector(name, move |h, m| {
            place_vector_field(&mut out, h.get(cells).to_vec(), h.get(faces), m)?;
            Ok(out)
        });
        (cells, faces)
    }

    /// A `surfaceScalarField`: in the time folder alone, no cell data.
    pub fn surface(&mut self, name: impl Into<String>, mut out: RawScalarField, f: &'f GpuSurfaceScalarField) {
        let (cells, faces) = (self.copy(&f.f), self.copy(&f.bf));
        let make: Make = Box::new(move |h, m| {
            place_surface_scalar_field(&mut out, h.get(cells).to_vec(), h.get(faces), m);
            Ok(Payload::Surface(out))
        });
        self.fields.push((name.into(), make));
    }

    /// A field made on the thread that writes, from pieces of this snapshot.
    pub fn derived(
        &mut self,
        name: impl Into<String>,
        make: impl FnOnce(&HostImage, &HostMesh) -> Result<RawScalarField> + Send + 'static,
    ) {
        self.fields.push((name.into(), Box::new(move |h, m| make(h, m).map(Payload::Scalar))));
    }

    /// [`Self::derived`] for a vector field.
    pub fn derived_vector(
        &mut self,
        name: impl Into<String>,
        make: impl FnOnce(&HostImage, &HostMesh) -> Result<RawVectorField> + Send + 'static,
    ) {
        self.fields.push((name.into(), Box::new(move |h, m| make(h, m).map(Payload::Vector))));
    }

    /// A file of another kind in the time folder: `write` makes it at the
    /// path it is given, `name` under the folder.
    pub fn file(&mut self, name: impl Into<String>, write: impl Fn(&Path) -> Result<()> + Send + 'static) {
        self.files.push((name.into(), Box::new(write)));
    }
}

/// The writers of one format list, shared by the driver that keeps them and
/// the thread that uses them.
pub type SharedWriters = Arc<Mutex<Vec<Box<dyn ResultWriter>>>>;

/// Who writes a snapshot, as which step, and which of its fields.
pub struct Target {
    pub writers: SharedWriters,
    pub step: usize,
    pub fields: FieldSelection,
    /// Fills `writers` first, for writers that live for one write.
    pub make: Option<MakeWriters>,
}

pub type MakeWriters = Box<dyn FnOnce() -> Result<Vec<Box<dyn ResultWriter>>> + Send>;

impl Target {
    /// Every field, by writers that `make` makes for this write alone - on the
    /// thread too, for some make a folder.
    pub fn new(step: usize, make: impl FnOnce() -> Result<Vec<Box<dyn ResultWriter>>> + Send + 'static) -> Self {
        Self { writers: Arc::default(), step, fields: FieldSelection::All, make: Some(Box::new(make)) }
    }
}

// ==========================================================================
//  The thread
// ==========================================================================

/// What every write of a run shares.
struct Run {
    mesh: Arc<HostMesh>,
    volume: Option<Arc<VolumeTarget>>,
    root: PathBuf,
    /// The mesh as a uniform box, found at the first write that asks.
    cart: OnceLock<Option<CartesianInfo>>,
}

struct Job {
    name: String,
    time: Scalar,
    fields: Vec<(String, Make)>,
    files: Vec<(String, WriteFile)>,
    targets: Vec<Target>,
    block: Block,
}

impl Run {
    fn write(&self, job: &mut Job) -> Result<()> {
        let image = HostImage(&job.block);
        let mut made = Vec::with_capacity(job.fields.len());
        for (name, make) in job.fields.drain(..) {
            made.push((name, make(&image, &self.mesh)?));
        }
        let (mut foam, mut cells) = (Vec::new(), Vec::new());
        for (name, field) in &made {
            match field {
                Payload::Scalar(f) => {
                    foam.push(FoamField::scalar(name, f));
                    cells.push(OutputField::scalar(name, &f.internal));
                }
                Payload::Vector(f) => {
                    foam.push(FoamField::vector(name, f));
                    cells.push(OutputField::vector(name, &f.internal));
                }
                Payload::Surface(f) => foam.push(FoamField::surface(name, f)),
            }
        }
        foam.extend(job.files.iter().map(|(name, write)| FoamField::file(name, &**write)));

        let mut folder_written = false;
        for target in &mut job.targets {
            let mut writers = target.writers.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(make) = target.make.take() {
                *writers = make()?;
            }
            let cart = if writers.iter().all(|w| w.writes_folder()) {
                None
            } else {
                self.cart
                    .get_or_init(|| {
                        crate::pressure::cartesian::detect(&self.mesh).ok().map(|c| cartesian_info(&self.mesh, &c))
                    })
                    .as_ref()
            };
            let selected = target.fields.apply(&cells)?;
            let ctx = WriteCtx {
                time: job.time,
                step: target.step,
                name: &job.name,
                mesh: &self.mesh,
                cart,
                vox: self.volume.as_ref().and_then(|v| v.vox()),
                fields: &selected,
                foam: &foam,
            };
            for w in writers.iter_mut() {
                w.write_step(&ctx)?;
                folder_written |= w.writes_folder();
            }
        }
        if !folder_written && !job.files.is_empty() {
            crate::io::replace::folder(&self.root.join(&job.name), |dir| {
                job.files.iter().try_for_each(|(name, write)| write_file(dir, name, &**write))
            })?;
        }
        Ok(())
    }
}

/// `write` at `dir`/`name`, whose own folders are made first.
pub(crate) fn write_file(dir: &Path, name: &str, write: &dyn Fn(&Path) -> Result<()>) -> Result<()> {
    let path = dir.join(name);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|source| Error::Io { path: parent.display().to_string(), source })?;
    }
    write(&path)
}

fn panic_text(p: &(dyn Any + Send)) -> &str {
    p.downcast_ref::<String>().map(String::as_str).or_else(|| p.downcast_ref::<&str>().copied()).unwrap_or("no text")
}

/// How writes that failed reach the solver.
#[derive(Default)]
struct Failure {
    failed: AtomicBool,
    error: Mutex<Option<Error>>,
}

impl Failure {
    fn take(&self) -> Option<Error> {
        self.error.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

struct Worker {
    jobs: Sender<Job>,
    /// Each block, when the write it carried is over.
    back: Receiver<Block>,
    thread: JoinHandle<()>,
}

fn start(run: Arc<Run>, failure: Arc<Failure>) -> Result<Worker> {
    let (jobs, todo) = std::sync::mpsc::channel::<Job>();
    let (done, back) = std::sync::mpsc::channel();
    let thread = std::thread::Builder::new()
        .name("results".to_string())
        .spawn(move || {
            for mut job in todo {
                // After an error nothing more is written, so that no later
                // time stands beside one that is missing.
                if !failure.failed.load(Ordering::Acquire) {
                    let error = match std::panic::catch_unwind(AssertUnwindSafe(|| run.write(&mut job))) {
                        Ok(Ok(())) => None,
                        Ok(Err(e)) => Some(e),
                        Err(p) => Some(Error::Config(format!(
                            "the thread that writes the results panicked at t = {}: {}",
                            job.name,
                            panic_text(&*p)
                        ))),
                    };
                    if let Some(e) = error {
                        *failure.error.lock().unwrap_or_else(|e| e.into_inner()) = Some(e);
                        failure.failed.store(true, Ordering::Release);
                    }
                }
                let Job { block, .. } = job;
                if done.send(block).is_err() {
                    return;
                }
            }
        })
        .map_err(|e| Error::Config(format!("cannot start the thread that writes the results: {e}")))?;
    Ok(Worker { jobs, back, thread })
}

/// The most snapshots held at once.
const HELD: usize = 2;

/// The results of one run: takes [`Snapshot`]s and writes them behind the
/// solver's back. [`Self::finish`] at the run's end.
pub struct Results {
    run: Arc<Run>,
    failure: Arc<Failure>,
    worker: Option<Worker>,
    free: Vec<Block>,
    /// Blocks the thread has.
    out: usize,
    /// No room for the snapshots: every write is made at once.
    at_once: bool,
    room: fn() -> Option<u64>,
    said: bool,
}

impl Results {
    /// `root` is where the time folders stand. The thread starts with the
    /// first write.
    pub fn new(mesh: Arc<HostMesh>, volume: Option<Arc<VolumeTarget>>, root: impl Into<PathBuf>) -> Self {
        Self {
            run: Arc::new(Run { mesh, volume, root: root.into(), cart: OnceLock::new() }),
            failure: Arc::default(),
            worker: None,
            free: Vec::new(),
            out: 0,
            at_once: false,
            room: free_memory,
            said: false,
        }
    }

    /// Copy `snap` from the card and give it to the thread for `targets`.
    /// Returns when the copy is done. Without a target nothing is copied,
    /// unless the snapshot has files of its own.
    pub fn hand_over(&mut self, gpu: &Gpu, snap: Snapshot<'_>, targets: Vec<Target>) -> Result<()> {
        self.check()?;
        gpu.refuse_during_capture("results")?;
        let Snapshot { name, time, copies, bytes, fields, files } = snap;
        if targets.is_empty() && files.is_empty() {
            return Ok(());
        }
        let mut block = self.block(gpu, bytes)?;
        let to = block.start_mut();
        let copied = copies.into_iter().try_for_each(|copy| copy(gpu.stream(), to));
        // Waited for before an error may let go of the block.
        gpu.sync()?;
        copied?;
        let mut job = Job { name, time, fields, files, targets, block };
        if self.at_once {
            return self.run.write(&mut job);
        }
        if self.worker.is_none() {
            self.worker = Some(start(self.run.clone(), self.failure.clone())?);
        }
        let worker = self.worker.as_ref().expect("started above");
        worker.jobs.send(job).map_err(|_| gone())?;
        self.out += 1;
        Ok(())
    }

    /// Memory for `bytes`: one that is free, a new one while fewer than
    /// [`HELD`] are out, else the next to come back.
    fn block(&mut self, gpu: &Gpu, bytes: usize) -> Result<Block> {
        if !self.at_once {
            self.take_back(false)?;
            if self.free.is_empty() && self.out == HELD {
                let since = Instant::now();
                self.take_back(true)?;
                if !self.said {
                    self.said = true;
                    println!(
                        "    waited {:.3} s: the last {HELD} writes were still on their way to the disk (said once; \
                         SPEC-LIT 44.11)",
                        since.elapsed().as_secs_f64()
                    );
                }
                self.check()?;
            }
            match self.free.pop() {
                Some(b) if b.bytes() >= bytes => return Ok(b),
                too_small => drop(too_small),
            }
            let need = (HELD * bytes) as u64;
            let why = match (self.room)() {
                Some(room) if need > room / 2 => format!("{} MB of memory are free", room >> 20),
                _ => match Block::locked(gpu, bytes) {
                    Ok(b) => return Ok(b),
                    Err(e) => format!("the driver gave none ({e})"),
                },
            };
            println!(
                "    the solver waits for its files: {HELD} copies of the fields take {:.0} MB of locked memory, and {why} \
                 (SPEC-LIT 44.11)",
                need as f64 / f64::from(1 << 20)
            );
            self.settle()?;
            self.free.clear();
            self.at_once = true;
        }
        Ok(Block::Plain(vec![0; bytes.div_ceil(8)]))
    }

    /// The blocks that came back; with `wait`, at least one.
    fn take_back(&mut self, wait: bool) -> Result<()> {
        let Some(worker) = &self.worker else { return Ok(()) };
        if wait {
            self.free.push(worker.back.recv().map_err(|_| gone())?);
            self.out -= 1;
        }
        while let Ok(b) = worker.back.try_recv() {
            self.free.push(b);
            self.out -= 1;
        }
        Ok(())
    }

    /// The error of a write that failed, if one did. Costs one load; a driver
    /// asks at every step.
    pub fn check(&self) -> Result<()> {
        if !self.failure.failed.load(Ordering::Acquire) {
            return Ok(());
        }
        Err(self.failure.take().unwrap_or_else(|| Error::Config("an earlier write of the results failed".into())))
    }

    /// Wait until everything handed over is on the disk: before a checkpoint,
    /// which must not name a time that is not whole, and before anyone reads
    /// a time folder back.
    pub fn settle(&mut self) -> Result<()> {
        while self.out > 0 {
            self.take_back(true)?;
        }
        self.check()
    }

    /// [`Self::settle`], and the thread ends.
    pub fn finish(mut self) -> Result<()> {
        self.settle()
    }
}

fn gone() -> Error {
    Error::Config("the thread that writes the results is gone".to_string())
}

impl Drop for Results {
    /// A run that ends early, by an error of its own, leaves the writes it
    /// handed over whole, and says what became of them.
    fn drop(&mut self) {
        if let Some(Worker { jobs, back, thread }) = self.worker.take() {
            drop(jobs);
            while back.recv().is_ok() {}
            let _ = thread.join();
        }
        if let Some(e) = self.failure.take() {
            eprintln!("error: a result was not written: {e}");
        }
    }
}

/// The physical memory that is free now, bytes; `None` where nobody says.
fn free_memory() -> Option<u64> {
    #[cfg(windows)]
    {
        // MEMORYSTATUSEX: its length and the load in percent, then seven
        // 64-bit counts, the second of them the physical memory available.
        #[repr(C)]
        struct Status {
            length: u32,
            load: u32,
            counts: [u64; 7],
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
        }
        let mut s = Status { length: size_of::<Status>() as u32, load: 0, counts: [0; 7] };
        // Safety: the function writes the structure whose length it is told.
        (unsafe { GlobalMemoryStatusEx(&mut s) } != 0).then_some(s.counts[1])
    }
    #[cfg(not(windows))]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
        line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb << 10)
    }
}

#[cfg(test)]
mod tests;
