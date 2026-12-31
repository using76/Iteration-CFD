// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 44.11: the copy, the thread's errors, the third snapshot, the end
//! of a run. Without a CUDA device they pass with nothing done, as the
//! driver tests do.

use std::sync::mpsc::{channel, Receiver};
use std::time::Duration;

use super::*;
use crate::mesh::topology::tests::box_mesh;
use crate::mesh::GpuMesh;

fn mesh() -> Arc<HostMesh> {
    let (mut m, points, faces) = box_mesh([3, 2, 2], Vec3::new(1.0, 1.0, 1.0));
    m.compute_geometry(&points, &faces).expect("geometry");
    m.build_cell_face_maps();
    Arc::new(m)
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ofgpu_results_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("a scratch folder");
    d
}

/// What a test writer saw: the step and the first value of its first field.
type Seen = Arc<Mutex<Vec<(usize, f64)>>>;

/// Notes what it is given, and does `then` with the step.
struct Watch<F> {
    seen: Seen,
    then: F,
}

impl<F: FnMut(usize) -> Result<()> + Send> ResultWriter for Watch<F> {
    fn write_step(&mut self, ctx: &WriteCtx) -> Result<()> {
        (self.then)(ctx.step)?;
        let crate::io::FieldValues::Scalar(v) = ctx.fields[0].values else { panic!("a scalar") };
        self.seen.lock().expect("seen").push((ctx.step, f64::from(v[0])));
        Ok(())
    }
}

struct Bench {
    gpu: Gpu,
    results: Results,
    field: GpuScalarField,
    writers: SharedWriters,
    seen: Seen,
}

impl Bench {
    fn new(root: &Path, then: impl FnMut(usize) -> Result<()> + Send + 'static) -> Option<Self> {
        let gpu = Gpu::new(0).ok()?;
        let m = mesh();
        let field = GpuMesh::upload(&gpu, &m).and_then(|g| GpuScalarField::zeros(&gpu, &g, "p")).expect("a field");
        let seen = Seen::default();
        let writers: SharedWriters =
            Arc::new(Mutex::new(vec![Box::new(Watch { seen: seen.clone(), then }) as Box<dyn ResultWriter>]));
        Some(Self { gpu, results: Results::new(m, None, root), field, writers, seen })
    }

    /// Set the field to `step` + 1/2 and hand it over.
    fn write(&mut self, step: usize) -> Result<()> {
        let v = vec![step as Scalar + 0.5; self.field.f.len()];
        self.gpu.write(&mut self.field.f, &v).expect("set the field");
        let mut snap = Snapshot::new(step.to_string(), step as Scalar);
        snap.scalar("p", RawScalarField::default(), &self.field);
        let target = Target { writers: self.writers.clone(), step, fields: FieldSelection::All, make: None };
        self.results.hand_over(&self.gpu, snap, vec![target])
    }

    fn steps(&self) -> Vec<(usize, f64)> {
        self.seen.lock().expect("seen").clone()
    }

    /// Ask as a driver does, once a step, until the thread's error comes.
    fn error(&self) -> String {
        for _ in 0..2000 {
            if let Err(e) = self.results.check() {
                return e.to_string();
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("the thread's error never came");
    }
}

fn full_disk() -> Error {
    Error::Io { path: "0.5/U".into(), source: std::io::Error::from_raw_os_error(if cfg!(windows) { 112 } else { 28 }) }
}

/// Two are held and the solver goes on; the third waits for the first, and
/// what is written is each step's own values though the field moved on.
#[test]
fn a_third_snapshot_waits_and_every_one_is_its_own_step() {
    let (open, gate): (_, Receiver<()>) = channel();
    let wait = move |_| {
        gate.recv().expect("the gate");
        Ok(())
    };
    let Some(mut b) = Bench::new(Path::new("unused"), wait) else { return };
    b.write(0).expect("the first");
    b.write(1).expect("the second");
    assert!(b.steps().is_empty(), "both were handed over before anything was written");
    assert_eq!((b.results.out, b.results.said), (2, false));

    let opener = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        (0..5).for_each(|_| open.send(()).expect("open"));
        open
    });
    let since = Instant::now();
    b.write(2).expect("the third");
    let waited = since.elapsed();
    assert!(waited >= Duration::from_millis(250), "the third did not wait: {waited:?}");
    assert!(b.results.said, "the wait is told");
    b.write(3).expect("the fourth");
    b.write(4).expect("the fifth");
    assert!(b.results.out <= HELD);
    b.results.settle().expect("all written");
    assert_eq!(b.results.free.len(), 2, "two blocks, made once");
    drop(opener.join().expect("the opener"));
    assert_eq!(b.steps(), [(0, 0.5), (1, 1.5), (2, 2.5), (3, 3.5), (4, 4.5)]);
}

/// A full disk reaches the solver at a later step, with its own words, and
/// nothing is written after it.
#[test]
fn an_error_of_the_thread_ends_the_run_and_stops_the_writing() {
    let fail = |step| if step == 1 { Err(full_disk()) } else { Ok(()) };
    let Some(mut b) = Bench::new(Path::new("unused"), fail) else { return };
    b.write(0).expect("the first");
    let _ = b.write(1);
    let e = b.error();
    assert!(e.contains("0.5/U"), "{e}");
    assert!(b.results.check().is_err(), "the run stays failed");
    assert!(b.write(2).is_err(), "nothing more is taken");
    assert_eq!(b.steps(), [(0, 0.5)]);
}

/// The error of the very last write comes out of the run's end.
#[test]
fn an_error_of_the_last_write_is_told() {
    let Some(mut b) = Bench::new(Path::new("unused"), |_| Err(full_disk())) else { return };
    b.write(0).expect("handed over");
    let e = b.results.finish().expect_err("the last write failed").to_string();
    assert!(e.contains("0.5/U"), "{e}");
}

#[test]
fn a_panic_of_the_thread_is_an_error() {
    let Some(mut b) = Bench::new(Path::new("unused"), |_| panic!("no such face")) else { return };
    b.write(7).expect("handed over");
    let e = b.error();
    assert!(e.contains("panicked at t = 7: no such face"), "{e}");
    b.results.settle().expect_err("still failed, and no wait for ever");
}

/// A run that ends by an error of its own drops its `Results`: what it handed
/// over is written all the same.
#[test]
fn a_run_that_stops_leaves_its_writes_whole() {
    let slow = |_| {
        std::thread::sleep(Duration::from_millis(100));
        Ok(())
    };
    let Some(mut b) = Bench::new(Path::new("unused"), slow) else { return };
    b.write(0).expect("the first");
    b.write(1).expect("the second");
    let seen = b.seen.clone();
    drop(b);
    assert_eq!(seen.lock().expect("seen").len(), 2);
}

/// Without room for two copies each write is made at once, and an error is
/// that write's own.
#[test]
fn without_room_every_write_is_made_at_once() {
    let fail = |step| if step == 2 { Err(full_disk()) } else { Ok(()) };
    let Some(mut b) = Bench::new(Path::new("unused"), fail) else { return };
    b.results.room = || Some(100);
    b.write(0).expect("the first");
    assert_eq!(b.steps(), [(0, 0.5)], "written when the call returns");
    b.write(1).expect("the second");
    assert!(b.results.worker.is_none() && b.results.at_once);
    assert!(b.write(2).expect_err("a full disk").to_string().contains("0.5/U"));
}

/// Two writes of one time: the folder is the second's, whole; a file of its
/// own kind stands in it; a write that fails half way leaves what was there.
#[test]
fn two_writes_of_one_time() {
    let root = scratch("twice");
    let Some(mut b) = Bench::new(&root, |_| Ok(())) else { return };
    let mut write = |value: Scalar, full: bool| {
        let v = vec![value; b.field.f.len()];
        b.gpu.write(&mut b.field.f, &v).expect("set the field");
        let mut snap = Snapshot::new("0.5", 0.5);
        snap.scalar("p", RawScalarField::default(), &b.field);
        snap.file("sets/line", move |p| {
            if full {
                return Err(full_disk());
            }
            std::fs::write(p, format!("{value}")).map_err(|source| Error::Io { path: p.display().to_string(), source })
        });
        let foam = crate::io::FoamWriter::new(&root);
        b.results.hand_over(&b.gpu, snap, vec![Target::new(0, move || Ok(vec![Box::new(foam)]))])?;
        b.results.settle()
    };
    write(1.0, false).expect("the first");
    write(2.0, false).expect("the second");
    write(3.0, true).expect_err("the third");
    let p = std::fs::read_to_string(root.join("0.5").join("p")).expect("p");
    assert!(p.contains("internalField   uniform 2;"), "{p}");
    assert_eq!(std::fs::read_to_string(root.join("0.5").join("sets").join("line")).expect("line"), "2");
    assert_eq!(std::fs::read_dir(&root).expect("read").count(), 1, "nothing but the time folder");
    let _ = std::fs::remove_dir_all(&root);
}
