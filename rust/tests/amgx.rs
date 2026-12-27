// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT §141.20 - the AMGX pressure backend, opened at run time, against
//! the PBiCGStab reference on the plume-sized Poisson matrix: 98 x 42 x 20
//! cells over 14.64 x 6.24 x 3 m, `Γ = 0.37` times face area, `fixedValue`
//! on `+x`, `zeroGradient` everywhere else, and a deterministic noise source
//! so the answer has no shape the eye can check. The gate is the band of
//! §141.20.1: `1e-8` relative in the f64 build (dDDI), `1e-5` under `single`
//! (dFFI, class D-F32-1). SPEC-LIT §141.21 adds the re-set-up: a second
//! matrix of the same pattern with other couplings, through one backend,
//! is one full set-up and one re-set-up on the kept structure with reuse on
//! and two full set-ups with it off, each agreeing to the same band.
//!
//! An integration test, because the library's own test target does not
//! compile under `single`; an integration test links the normal (non-test)
//! library, which does. A machine without a card, or without the DLL, passes
//! vacuously - `OFGPU_REQUIRE_AMGX=1` is what turns absence into a failure.
//!
//! Provenance: ORIGINAL - the matrix, the boundary conditions and the noise
//! source are this tree's own construction.
//! No GPL-licensed source was consulted.

#![cfg(feature = "amgx")]

use ofgpu::blockgen::{self, BlockSpec, GradedAxis};
use ofgpu::fv::{self, FvKernels};
use ofgpu::ldu_ops::{self, LduKernels};
use ofgpu::pressure::{amgx, AmgxBackend, PbicgstabBackend, PressureBackend, SystemProbe};
use ofgpu::{
    BcKind, DevBuf, Gpu, GpuLduMatrix, GpuMesh, GpuScalarField, HostMesh, Label, Scalar,
};

/// The agreement band of §141.20.1 (class R, D-F32-1): `1e-8` relative with
/// dDDI in the f64 build, `1e-5` with dFFI under `single`.
const TOL: f64 = if cfg!(feature = "single") { 1e-5 } else { 1e-8 };

/// The laplacian coefficient of the plume gate - not 1, so a backend that
/// dropped the coefficient could not hide (the unit tests' GAMMA).
const GAMMA: Scalar = 0.37;

/// Every device test needs a card; without one the test passes vacuously.
/// The library takes one session a process at a time (a second
/// `AMGX_initialize` beside it is refused), so the tests hold a lock.
fn gpu() -> Option<(std::sync::MutexGuard<'static, ()>, Gpu)> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let held = ONE.lock().unwrap_or_else(|e| e.into_inner());
    Gpu::new(0).ok().map(|gpu| (held, gpu))
}

/// A uniform block, every side a plain `patch` - the `box_spec` shape of
/// `tests/f32_boussinesq.rs`, with no wall or empty kind in the way of the
/// boundary conditions this gate puts on `xMax`.
fn box_spec(n: [usize; 3], lo: [Scalar; 3], hi: [Scalar; 3]) -> BlockSpec {
    let axis = |lo: Scalar, hi: Scalar, n: usize| GradedAxis {
        lo,
        hi,
        n,
        expansion: 1.0,
        two_sided: false,
    };
    BlockSpec {
        x: axis(lo[0], hi[0], n[0]),
        y: axis(lo[1], hi[1], n[1]),
        z: axis(lo[2], hi[2], n[2]),
        windows: Vec::new(),
        patch_name: BlockSpec::default().patch_name,
        patch_type: ["patch"; 6].map(String::from),
        cyclic: Vec::new(),
    }
}

/// Deterministic pseudo-random values - the same LCG the unit tests use, so
/// the source term is the same numbers every run and a failure is
/// reproducible.
fn noise(n: usize, seed: u64) -> Vec<Scalar> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f64 / (1u64 << 31) as f64 - 1.0) as Scalar
        })
        .collect()
}
/// The plume case's own box with `p`'s boundary conditions: zeroGradient
/// everywhere but `xMax` (+x), the outlet that pins the system, fixedValue
/// with fr = 1 and reference value 0.
struct Plume {
    hm: HostMesh,
    m: GpuMesh,
    p: GpuScalarField,
}

fn plume(gpu: &Gpu) -> Plume {
    plume_box(gpu, true)
}

/// [`plume`], or with `open` false the same box with no `fixedValue` at all:
/// a closed room, whose matrix is singular.
fn plume_box(gpu: &Gpu, open: bool) -> Plume {
    let spec = box_spec([98, 42, 20], [0.0; 3], [14.64, 6.24, 3.0]);
    let hm = blockgen::build_mesh(&spec).expect("mesh");
    assert_eq!(hm.n_cells, 82_320);
    let m = GpuMesh::upload(gpu, &hm).expect("upload");

    let mut p = GpuScalarField::zeros(gpu, &m, "p").expect("p");
    let x_max = hm
        .patches
        .iter()
        .position(|patch| patch.name == "xMax")
        .expect("a block has an xMax patch");
    let mut kind = vec![BcKind::ZeroGradient as Label; hm.n_boundary_faces];
    let mut fr = vec![0.0 as Scalar; hm.n_boundary_faces];
    let ref_value = vec![0.0 as Scalar; hm.n_boundary_faces];
    for bf in 0..hm.n_boundary_faces {
        if open && hm.b_patch[bf] as usize == x_max {
            kind[bf] = BcKind::FixedValue as Label;
            fr[bf] = 1.0;
        }
    }
    gpu.write(&mut p.bc_kind, &kind).expect("bc_kind");
    gpu.write(&mut p.fr, &fr).expect("fr");
    gpu.write(&mut p.ref_value, &ref_value).expect("ref_value");
    Plume { hm, m, p }
}

/// The separable laplacian with `Γ = 0.37` times face area, internal face
/// `i` further times `face_scale(i)` (boundary faces unscaled), plus its
/// boundary contributions and the noise source, with the probe of it.
fn assemble(
    gpu: &Gpu,
    pl: &Plume,
    face_scale: impl Fn(usize) -> Scalar,
) -> (GpuLduMatrix, SystemProbe) {
    let hm = &pl.hm;
    let gamma: Vec<Scalar> = hm
        .mag_sf
        .iter()
        .enumerate()
        .map(|(i, s)| GAMMA * s * face_scale(i))
        .collect();
    let b_gamma: Vec<Scalar> = hm.b_mag_sf.iter().map(|s| GAMMA * s).collect();
    let gamma = gpu.upload(&gamma).expect("gamma");
    let b_gamma = gpu.upload(&b_gamma).expect("b_gamma");

    let fvk = FvKernels::new(gpu).expect("fv kernels");
    let lduk = LduKernels::new(gpu).expect("ldu kernels");
    let mut a = GpuLduMatrix::new(gpu, &pl.m).expect("matrix");
    a.zero(gpu).expect("zero");
    fv::fvm_laplacian(gpu, &fvk, &mut a, &pl.m, &gamma, &b_gamma, &pl.p, 1.0).expect("laplacian");
    ldu_ops::add_boundary_contributions(gpu, &lduk, &mut a, &pl.m).expect("boundary");

    // A source with no shape the eye can check, added on top of whatever
    // the Dirichlet faces contributed - the fixedValue faces put theirs in
    // already, and the outlet pins the mean, so nothing needs removing.
    let mut src = gpu.download(&a.source).expect("source");
    for (s, e) in src.iter_mut().zip(&noise(hm.n_cells, 20250822)) {
        *s += *e;
    }
    gpu.write(&mut a.source, &src).expect("write source");

    let probe = SystemProbe::probe(gpu, hm, &pl.p, &a, &gamma, &b_gamma).expect("probe");
    (a, probe)
}

/// The PBiCGStab reference's answer, which decides whether a backend's is
/// right.
fn reference(gpu: &Gpu, pl: &Plume, a: &GpuLduMatrix, probe: &SystemProbe) -> Vec<Scalar> {
    let mut refb = PbicgstabBackend::reference();
    refb.setup(gpu, &pl.hm, &pl.m, probe).expect("ref setup");
    let mut psi_ref: DevBuf<Scalar> = gpu.zeros(pl.hm.n_cells).expect("psi_ref");
    refb.solve(gpu, &mut psi_ref, a, &pl.m).expect("ref solve");
    gpu.download(&psi_ref).expect("download")
}

/// `‖x - x_ref‖∞ / ‖x_ref‖∞`, in f64 whichever build.
fn rel_diff(x: &[Scalar], x_ref: &[Scalar]) -> f64 {
    let num = x
        .iter()
        .zip(x_ref)
        .fold(0.0f64, |m, (x, r)| m.max((*x as f64 - *r as f64).abs()));
    let den = x_ref.iter().fold(0.0f64, |m, r| m.max(r.abs() as f64));
    num / den
}

fn build_name() -> &'static str {
    if cfg!(feature = "single") {
        "single"
    } else {
        "f64"
    }
}

#[test]
fn amgx_agrees_with_pbicgstab_on_the_plume_matrix() {
    let Some((_one, gpu)) = gpu() else { return };
    if !amgx::require_loaded().expect("AMGX required") {
        return;
    }
    let pl = plume(&gpu);
    let (a, probe) = assemble(&gpu, &pl, |_| 1.0);

    let mut am = AmgxBackend::new();
    assert!(
        am.applicable(&probe),
        "the plume matrix must suit AMGX: {}",
        am.why_not(&probe)
    );
    am.setup(&gpu, &pl.hm, &pl.m, &probe).expect("amgx setup");
    let mut psi: DevBuf<Scalar> = gpu.zeros(pl.hm.n_cells).expect("psi");
    let perf = am.solve(&gpu, &mut psi, &a, &pl.m).expect("amgx solve");
    let x_amgx: Vec<Scalar> = gpu.download(&psi).expect("download");

    let rel = rel_diff(&x_amgx, &reference(&gpu, &pl, &a, &probe));
    eprintln!(
        "amgx plume matrix: build={} iterations={} converged={} rel={rel:.3e}",
        build_name(),
        perf.n_iterations,
        perf.converged
    );

    if !cfg!(feature = "single") {
        // dDDI can be asked for a converged solve; dFFI's tighter residual
        // floor cannot always reach AMGX's own 1e-12, so only f64 asserts it.
        assert!(perf.converged, "AMGX did not converge, rel = {rel:.3e}");
    }
    assert!(
        rel <= TOL,
        "AMGX and PBiCGStab differ by {rel:.3e} relative, above the {TOL:.0e} band"
    );
}

/// SPEC-LIT §141.21: a second matrix with the same pattern and different
/// couplings, through ONE backend. With reuse on it is a re-set-up on the
/// kept structure, (141.21b); with reuse off a second full set-up,
/// (141.21c). Either way the answer is the PBiCGStab reference's to the
/// band of §141.20.1. The times are printed, not asserted: one card is
/// shared by three lanes.
#[test]
fn a_resetup_on_the_kept_structure_agrees_with_pbicgstab() {
    let Some((_one, gpu)) = gpu() else { return };
    if !amgx::require_loaded().expect("AMGX required") {
        return;
    }
    let pl = plume(&gpu);
    let (a1, probe) = assemble(&gpu, &pl, |_| 1.0);
    // Strongly varying couplings, so the strength of connection - and with
    // it a fresh coarsening - would differ from A1's.
    let (a2, probe2) =
        assemble(&gpu, &pl, |i| 1.0 + 0.5 * ((i * 7919) % 1000) as Scalar / 1000.0);
    let x_ref2 = reference(&gpu, &pl, &a2, &probe2);

    for (reuse, counts) in [(true, (1, 1)), (false, (2, 0))] {
        let mut am = AmgxBackend::new().with_reuse(reuse);
        assert_eq!(am.reuse(), reuse);
        am.setup(&gpu, &pl.hm, &pl.m, &probe).expect("amgx setup");
        let mut psi: DevBuf<Scalar> = gpu.zeros(pl.hm.n_cells).expect("psi");
        let perf1 = am.solve(&gpu, &mut psi, &a1, &pl.m).expect("amgx solve A1");
        let first = am.setup_secs().expect("a set-up time after the first solve");
        let perf2 = am.solve(&gpu, &mut psi, &a2, &pl.m).expect("amgx solve A2");
        let second = am.setup_secs().expect("a set-up time after the second solve");
        let x2: Vec<Scalar> = gpu.download(&psi).expect("download");
        let rel = rel_diff(&x2, &x_ref2);
        eprintln!(
            "amgx re-set-up: build={} reuse={reuse} iterations {} then {} set-up {:.2} ms then \
             {:.2} ms rel={rel:.3e} | {}",
            build_name(),
            perf1.n_iterations,
            perf2.n_iterations,
            1e3 * first,
            1e3 * second,
            am.run_summary().unwrap_or_default()
        );
        assert_eq!(am.setup_counts(), counts, "reuse = {reuse}: (full set-ups, re-set-ups)");
        if !cfg!(feature = "single") {
            assert!(perf1.converged && perf2.converged, "reuse = {reuse}: AMGX did not converge");
        }
        assert!(
            rel <= TOL,
            "reuse = {reuse}: AMGX and PBiCGStab differ by {rel:.3e} relative on A2, above {TOL:.0e}"
        );
    }
}

/// SPEC-LIT §161.28: `AmgxBackend::for_case` on the plume matrix with the
/// roadster's p rule (`tolerance` 1e-9 in f64, 1e-6 under `single`; `relTol`
/// 0.01; `maxIter` 300) beside the native PCG + DIC with the same controls:
/// the initial residual is the native's, in SPEC-LIT §8.4's measure; the
/// final one meets the rule of (161.28a); a second solve of the same matrix keeps
/// the hierarchy ((161.28c)), a changed matrix re-sets it up; and with
/// `tolerance` 1 - which every normalised residual meets - no AMGX solve
/// runs at all.
#[test]
fn the_case_rule_stops_where_the_native_test_does() {
    use ofgpu::io::case::{LinearSolverKind, Preconditioner, SolverControls};
    let Some((_one, gpu)) = gpu() else { return };
    if !amgx::require_loaded().expect("AMGX required") {
        return;
    }
    let pl = plume(&gpu);
    let (a1, probe) = assemble(&gpu, &pl, |_| 1.0);
    let (a2, _) = assemble(&gpu, &pl, |i| 1.0 + 0.5 * ((i * 7919) % 1000) as Scalar / 1000.0);
    let tol: Scalar = if cfg!(feature = "single") { 1e-6 } else { 1e-9 };
    let ctrl = SolverControls {
        solver: LinearSolverKind::PCG,
        precon: Preconditioner::Dic,
        tolerance: tol,
        rel_tol: 0.01,
        max_iter: 300,
        ..Default::default()
    };

    let mut nb = PbicgstabBackend::new(ctrl);
    nb.setup(&gpu, &pl.hm, &pl.m, &probe).expect("native setup");
    let mut xn: DevBuf<Scalar> = gpu.zeros(pl.hm.n_cells).expect("xn");
    let pn = nb.solve(&gpu, &mut xn, &a1, &pl.m).expect("native solve");

    let mut am = AmgxBackend::for_case(&ctrl).expect("for_case");
    am.setup(&gpu, &pl.hm, &pl.m, &probe).expect("amgx setup");
    let mut x: DevBuf<Scalar> = gpu.zeros(pl.hm.n_cells).expect("x");
    let p1 = am.solve(&gpu, &mut x, &a1, &pl.m).expect("amgx solve A1");
    let x1: Vec<Scalar> = gpu.download(&x).expect("download");
    let xn1: Vec<Scalar> = gpu.download(&xn).expect("download");
    let p2 = am.solve(&gpu, &mut x, &a1, &pl.m).expect("amgx solve A1 again");
    let kept = am.setup_counts();
    let p3 = am.solve(&gpu, &mut x, &a2, &pl.m).expect("amgx solve A2");
    let changed = am.setup_counts();
    eprintln!(
        "amgx case rule: build={} native {} it {:.3e} -> {:.3e} | amgx {} it {:.3e} -> {:.3e}, \
         again {} it, A2 {} it {:.3e} -> {:.3e} | counts {kept:?} then {changed:?} | x vs native {:.3e} | {}",
        build_name(),
        pn.n_iterations,
        pn.initial_residual,
        pn.final_residual,
        p1.n_iterations,
        p1.initial_residual,
        p1.final_residual,
        p2.n_iterations,
        p3.n_iterations,
        p3.initial_residual,
        p3.final_residual,
        rel_diff(&x1, &xn1),
        am.run_summary().unwrap_or_default()
    );
    let close = |a: Scalar, b: Scalar| (f64::from(a) - f64::from(b)).abs() <= 1e-6 * f64::from(b).abs();
    assert!(close(p1.initial_residual, pn.initial_residual), "{} vs {}", p1.initial_residual, pn.initial_residual);
    for (k, p) in [(1, p1), (2, p2), (3, p3)] {
        let bar = f64::from(tol).max(0.01 * f64::from(p.initial_residual));
        let met = f64::from(p.final_residual) <= bar * (1.0 + 1e-6);
        if cfg!(feature = "single") && !met {
            // SPEC-LIT §161.30: MISSED under single. dFFI's float solve
            // stops on AMGX's own float residual, and the native measure of
            // its answer sits above the bar; the report must say so.
            eprintln!(
                "MISSED (single, SPEC-LIT §161.30): solve {k} final residual {:e} above {bar:e}",
                p.final_residual
            );
            assert!(!p.converged, "solve {k} above the bar reported converged: {p:?}");
            continue;
        }
        assert!(p.converged, "solve {k} not converged: {p:?}");
        assert!(met, "solve {k}: {p:?} above {bar:e}");
    }
    assert!(p1.n_iterations > 0);
    assert_eq!(kept, (1, 0), "an unchanged matrix keeps its hierarchy, (161.28c)");
    assert_eq!(changed, (1, 1), "a changed matrix is re-set up on the kept structure");

    // One AMGX session per process at a time: AMGX_initialize refuses a
    // second while the first is alive.
    drop(am);
    let loose = SolverControls { tolerance: 1.0, rel_tol: 0.0, ..ctrl };
    let mut al = AmgxBackend::for_case(&loose).expect("for_case");
    al.setup(&gpu, &pl.hm, &pl.m, &probe).expect("amgx setup");
    let before: Vec<Scalar> = gpu.download(&x).expect("download");
    let p4 = al.solve(&gpu, &mut x, &a2, &pl.m).expect("amgx solve, tolerance 1");
    let after: Vec<Scalar> = gpu.download(&x).expect("download");
    assert_eq!(p4.n_iterations, 0);
    assert!(p4.converged);
    assert_eq!(al.setup_counts(), (0, 0), "no AMGX set-up when the rule is met at once");
    assert!(before.iter().zip(&after).all(|(a, b)| a.to_bits() == b.to_bits()), "x moved");
}

/// SPEC-LIT §161.28, a closed room: no `fixedValue` anywhere, so the matrix is
/// singular and the pressure known but for a constant. `for_case` solves
/// three matrices of it in turn - the first, the same again from its answer,
/// another - to a tolerance the native solver meets, and every answer is the
/// native one about its mean, in at most a quarter more iterations than the box
/// takes with its open side.
#[test]
fn a_closed_room_is_solved_to_the_case_rule() {
    use ofgpu::io::case::{LinearSolverKind, Preconditioner, SolverControls};
    let Some((_one, gpu)) = gpu() else { return };
    if !amgx::require_loaded().expect("AMGX required") {
        return;
    }
    let pl = plume_box(&gpu, false);
    let level = |a: &mut GpuLduMatrix| {
        let mut b = gpu.download(&a.source).expect("source");
        let mean = b.iter().map(|x| f64::from(*x)).sum::<f64>() / b.len() as f64;
        b.iter_mut().for_each(|x| *x -= mean as Scalar);
        gpu.write(&mut a.source, &b).expect("source");
    };
    let (mut a1, probe) = assemble(&gpu, &pl, |_| 1.0);
    let (mut a2, _) = assemble(&gpu, &pl, |i| 1.0 + 0.5 * ((i * 7919) % 1000) as Scalar / 1000.0);
    level(&mut a1);
    level(&mut a2);
    let ctrl = SolverControls {
        solver: LinearSolverKind::PCG,
        precon: Preconditioner::Dic,
        tolerance: if cfg!(feature = "single") { 1e-4 } else { 1e-10 },
        rel_tol: 0.0,
        max_iter: 1000,
        ..Default::default()
    };
    let about_mean = |x: &DevBuf<Scalar>| -> Vec<Scalar> {
        let v = gpu.download(x).expect("download");
        let mean = v.iter().map(|x| f64::from(*x)).sum::<f64>() / v.len() as f64;
        v.iter().map(|x| (f64::from(*x) - mean) as Scalar).collect()
    };
    // What the same box takes with its open side, to the same tolerance: one
    // session at a time, so it is dropped before the closed one's.
    let open = {
        let po = plume(&gpu);
        let (ao, pr) = assemble(&gpu, &po, |_| 1.0);
        let mut b = AmgxBackend::for_case(&ctrl).expect("for_case");
        b.setup(&gpu, &po.hm, &po.m, &pr).expect("amgx setup");
        let mut x: DevBuf<Scalar> = gpu.zeros(po.hm.n_cells).expect("x");
        b.solve(&gpu, &mut x, &ao, &po.m).expect("amgx solve").n_iterations
    };
    let mut nb = PbicgstabBackend::new(ctrl);
    nb.setup(&gpu, &pl.hm, &pl.m, &probe).expect("native setup");
    let mut am = AmgxBackend::for_case(&ctrl).expect("for_case");
    am.setup(&gpu, &pl.hm, &pl.m, &probe).expect("amgx setup");
    let mut x: DevBuf<Scalar> = gpu.zeros(pl.hm.n_cells).expect("x");
    for (name, a) in [("A1", &a1), ("A1 again", &a1), ("A2", &a2)] {
        let mut xn: DevBuf<Scalar> = gpu.zeros(pl.hm.n_cells).expect("xn");
        let pn = nb.solve(&gpu, &mut xn, a, &pl.m).expect("native solve");
        let pa = am.solve(&gpu, &mut x, a, &pl.m).expect("amgx solve");
        let d = rel_diff(&about_mean(&x), &about_mean(&xn));
        eprintln!(
            "closed room, {} {name}: open {open} it | native {} it -> {:.3e} | amgx {} it {:.3e} -> {:.3e} | about the mean {d:.3e} | {}",
            build_name(), pn.n_iterations, pn.final_residual, pa.n_iterations,
            pa.initial_residual, pa.final_residual, am.run_summary().unwrap_or_default()
        );
        assert!(pn.converged && pa.converged, "{name}: {pn:?} {pa:?}");
        assert!(4 * pa.n_iterations <= 5 * open, "{name}: {pa:?}, the open box {open}");
        assert!(d <= if cfg!(feature = "single") { 1e-2 } else { 1e-8 }, "{name}: {d:e}");
    }
}
