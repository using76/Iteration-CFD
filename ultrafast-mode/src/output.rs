// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Fields for ParaView: `.vti` with raw appended f32 (the VTK file formats of
//! the VTK User's Guide) and a `.pvd` that lists the times. The step's kernels
//! make a packed copy on the device; a thread of its own brings it over on its
//! own stream and writes it while the run goes on.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::thread::JoinHandle;

use cudarc::driver::sys;

use crate::case::Case;
use crate::gpu::{ok, Buf, Event, Pinned};
use crate::program::Arg;
use crate::solver::Solver;
use crate::{Error, Result};

struct Stage {
    buf: Buf<f32>,
    ready: Event,
}

pub struct Writer {
    jobs: Option<SyncSender<(f64, Stage)>>,
    free: Receiver<Stage>,
    thread: Option<JoinHandle<Result<()>>>,
}

impl Writer {
    pub fn new(s: &Solver, dir: &Path) -> Result<Self> {
        let (jobs, inbox) = sync_channel::<(f64, Stage)>(2);
        let (back, free) = sync_channel(2);
        for _ in 0..2 {
            back.send(Stage { buf: s.gpu.zeros(values(&s.case))?, ready: Event::new()? }).expect("room for two");
        }
        // The part of every cell that the tank leaves open: nothing of the
        // solid beyond is liquid or gas.
        let open = if s.case.tank.is_some() { s.packed(&s.field(s.g.cap)?) } else { Vec::new() };
        let (ctx, case, dir) = (s.gpu.ctx.clone(), s.case.clone(), dir.to_path_buf());
        let thread = std::thread::spawn(move || -> Result<()> {
            ctx.bind_to_thread().map_err(|e| Error(format!("{e:?}")))?;
            let mut stream = std::ptr::null_mut();
            // SAFETY: a stream of this thread's own.
            ok(unsafe { sys::cuStreamCreate(&mut stream, 0) }, "cuStreamCreate")?;
            let mut host = Pinned::<f32>::new(values(&case))?;
            let copied = Event::new()?;
            let mut times: Vec<(f64, String)> = Vec::new();
            for (t, stage) in inbox {
                stage.ready.hold(stream)?;
                host.copy_from(stage.buf.at, values(&case), stream)?;
                copied.record(stream)?;
                copied.wait()?;
                // The solver may be gone already, having nothing more to write.
                let _ = back.send(stage);
                let file = format!("{}_{:04}.vti", case.name, times.len());
                if let Some(q) = &case.heat {
                    let n = 5 * (values(&case) / 6);
                    host.slice_mut()[n..].iter_mut().for_each(|t| *t = (f64::from(*t) + q.t_sat) as f32);
                }
                write_vti(&dir.join(&file), &case, host.slice(), &open)?;
                times.push((t, file));
                write_pvd(&dir.join(format!("{}.pvd", case.name)), &times)?;
            }
            // SAFETY: made above, idle.
            unsafe { sys::cuStreamDestroy_v2(stream) };
            Ok(())
        });
        Ok(Self { jobs: Some(jobs), free, thread: Some(thread) })
    }

    /// Queue the fields as they are now; waits only if two are still on their
    /// way.
    pub fn write(&mut self, s: &Solver, t: f64) -> Result<()> {
        let Ok(stage) = self.free.recv() else { return self.join() };
        s.launch("stage", s.blocks(), [32, 8, 1], &[Arg::P(stage.buf.at)])?;
        stage.ready.record(s.gpu.stream)?;
        match self.jobs.as_ref().expect("open until join").send((t, stage)) {
            Ok(()) => Ok(()),
            Err(_) => self.join(),
        }
    }

    pub fn finish(mut self) -> Result<()> {
        self.join()
    }

    fn join(&mut self) -> Result<()> {
        self.jobs = None;
        match self.thread.take().map(JoinHandle::join) {
            Some(Ok(r)) => r,
            Some(Err(_)) => Err(Error("the output thread stopped".into())),
            None => Ok(()),
        }
    }
}

/// Values of a file: alpha, U, p_rgh, and T with phase change.
fn values(case: &Case) -> usize {
    case.cells.iter().product::<usize>() * if case.heat.is_some() { 6 } else { 5 }
}

/// `v`: alpha, then U by cell, then p_rgh and T, x fastest; `open`: of a tank
/// that is not its box.
fn write_vti(path: &PathBuf, case: &Case, v: &[f32], open: &[f32]) -> Result<()> {
    let [nx, ny, nz] = case.cells;
    let n = nx * ny * nz;
    let (h, o) = (case.spacing(), case.min);
    let extent = format!("0 {nx} 0 {ny} 0 {nz}");
    let mut head = format!(
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\" \
         header_type=\"UInt64\">\n<ImageData WholeExtent=\"{extent}\" Origin=\"{} {} {}\" Spacing=\"{} {} {}\">\n\
         <Piece Extent=\"{extent}\">\n<CellData Scalars=\"alpha.{}\" Vectors=\"U\">\n",
        o[0], o[1], o[2], h[0], h[1], h[2], case.phases[0]
    );
    let alpha = format!("alpha.{}", case.phases[0]);
    let mut arrays = vec![(alpha.as_str(), 1, &v[..n]), ("U", 3, &v[n..4 * n]), ("p_rgh", 1, &v[4 * n..5 * n])];
    if case.heat.is_some() {
        arrays.push(("T", 1, &v[5 * n..6 * n]));
    }
    if !open.is_empty() {
        arrays.push(("open", 1, open));
    }
    let mut offset = 0;
    for (name, comps, part) in &arrays {
        head.push_str(&format!(
            "<DataArray type=\"Float32\" Name=\"{name}\" NumberOfComponents=\"{comps}\" format=\"appended\" offset=\"{offset}\"/>\n"
        ));
        offset += 8 + 4 * part.len();
    }
    head.push_str("</CellData>\n</Piece>\n</ImageData>\n<AppendedData encoding=\"raw\">\n_");
    let io = |e: std::io::Error| Error(format!("{}: {e}", path.display()));
    let mut w = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(path).map_err(io)?);
    w.write_all(head.as_bytes()).map_err(io)?;
    for (_, _, part) in arrays {
        w.write_all(&(4 * part.len() as u64).to_le_bytes()).map_err(io)?;
        // SAFETY: f32 has no padding; the file is little-endian as the host.
        w.write_all(unsafe { std::slice::from_raw_parts(part.as_ptr().cast::<u8>(), size_of_val(part)) }).map_err(io)?;
    }
    w.write_all(b"\n</AppendedData>\n</VTKFile>\n").map_err(io)?;
    w.flush().map_err(io)
}

fn write_pvd(path: &Path, times: &[(f64, String)]) -> Result<()> {
    let mut s = String::from("<?xml version=\"1.0\"?>\n<VTKFile type=\"Collection\" version=\"0.1\">\n<Collection>\n");
    for (t, f) in times {
        s.push_str(&format!("<DataSet timestep=\"{t}\" file=\"{f}\"/>\n"));
    }
    s.push_str("</Collection>\n</VTKFile>\n");
    std::fs::write(path, s).map_err(|e| Error(format!("{}: {e}", path.display())))
}
