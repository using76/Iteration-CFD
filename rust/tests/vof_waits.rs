// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 113.6 (SPD-01b) - the host sends work ahead and reads once, and
//! no bit moves for it, in both builds:
//!
//! * a solve gives the same answer, count and residuals however many
//!   iterations go out before the host looks: with every preconditioner,
//!   ended by its test, by `minIter`, by `maxIter`, at once and by NaN;
//! * an asymmetric matrix is refused in the words it was, `psi` unmoved;
//! * a step whose components of `U` go out too short is the usual step;
//! * what a step measured for the next one or for the history is dropped by
//!   everything that moves a field between the two;
//! * the least and the largest of a field are those of the host's loop.
//!
//! The number of reads a step makes is measured with a profiler and recorded
//! in SPEC-LIT 20.18. A machine without a card passes vacuously.
//!
//! No GPL-licensed source was consulted.

use ofgpu::blockgen::{self, BlockSpec, GradedAxis};
use ofgpu::cartesian_mg::CartesianMg;
use ofgpu::io::case::{LinearSolverKind, Preconditioner, SolverControls};
use ofgpu::ldu::HostLduMatrix;
use ofgpu::solver::{self, SolverKernels, SolverPerformance, SolverWorkspace};
use ofgpu::vof::{Vof, VofPerformance};
use ofgpu::vof_interface_gravity::InterfaceGravity;
use ofgpu::vof_interface_layer::{Strain, SurfaceLayer};
use ofgpu::{DVec3, Gpu, GpuMesh, HostMesh, Result, Scalar, Vec3};

#[path = "shared/vof_heat_cases.rs"]
mod heat_cases;
#[path = "shared/vof_tank_cases.rs"]
mod tank_cases;
use heat_cases::{nitrogen, scatter};
use tank_cases::{below, closed_tank_with, sway, tank, w64, G, SINGLE};

fn bits(v: &[Scalar]) -> Vec<u64> {
    v.iter().map(|v| w64(*v).to_bits()).collect()
}

fn end_of(p: &SolverPerformance) -> (usize, bool, u64, u64) {
    (p.n_iterations, p.converged, w64(p.initial_residual).to_bits(), w64(p.final_residual).to_bits())
}

/// `-div(k grad)` with a scattered `k`, open at `+y`; `skew` upsets `lower`.
fn system(hm: &HostMesh, skew: Scalar) -> HostLduMatrix {
    let mut a = HostLduMatrix::zeros(hm);
    let mut seed = 11;
    for f in 0..hm.n_internal_faces {
        let g = hm.mag_sf[f] * hm.delta_coeffs[f] * (0.1 + scatter(&mut seed)) as Scalar;
        let (o, n) = (hm.owner[f] as usize, hm.neighbour[f] as usize);
        a.upper[f] = -g;
        a.lower[f] = -g * (1.0 + skew);
        a.diag[o] += g;
        a.diag[n] += g * (1.0 + skew);
    }
    for b in 0..hm.n_boundary_faces {
        if hm.b_sf[b].y > 0.5 * hm.b_mag_sf[b] {
            let g = hm.b_mag_sf[b] * hm.b_delta_coeffs[b];
            a.internal_coeffs[b] = g;
            a.diag[hm.b_face_cells[b] as usize] += g;
        }
    }
    for (s, v) in a.source.iter_mut().zip(&hm.v) {
        *s = (scatter(&mut seed) - 0.3) as Scalar * v;
    }
    a
}

fn box_mesh() -> HostMesh {
    let axis = |n, hi| GradedAxis { lo: 0.0, hi, n, expansion: 1.0, two_sided: false };
    blockgen::build_mesh(&BlockSpec { x: axis(12, 1.0), y: axis(10, 0.8), z: axis(8, 0.5), ..BlockSpec::default() }).expect("mesh")
}

#[test]
fn a_solve_does_not_depend_on_when_the_host_looks() -> Result<()> {
    use LinearSolverKind::{PBiCGStab, PCG};
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let k = SolverKernels::new(&gpu)?;
    let hm = box_mesh();
    let m = GpuMesh::upload(&gpu, &hm)?;
    let methods = [
        (PCG, Preconditioner::None),
        (PCG, Preconditioner::Diagonal),
        (PCG, Preconditioner::Dic),
        (PCG, Preconditioner::CartesianMg),
        (PBiCGStab, Preconditioner::None),
        (PBiCGStab, Preconditioner::Diagonal),
        (PBiCGStab, Preconditioner::Dic),
        (PBiCGStab, Preconditioner::Dilu),
    ];
    let base = SolverControls { tolerance: 0.0, rel_tol: 1e-4, max_iter: 200, ..SolverControls::default() };
    let ways = [
        ("its test", base),
        ("its test, every third iteration", SolverControls { check_interval: 3, ..base }),
        ("minIter", SolverControls { rel_tol: 0.5, min_iter: 7, ..base }),
        ("maxIter", SolverControls { max_iter: 3, ..base }),
        ("maxIter 0", SolverControls { max_iter: 0, ..base }),
        ("the start", SolverControls { tolerance: 10.0, ..base }),
        ("NaN", SolverControls { max_iter: 9, ..base }),
    ];
    for (solver, precon) in methods {
        for (way, ctrl) in &ways {
            let ctrl = SolverControls { solver, precon, ..*ctrl };
            let mut a = system(&hm, if precon == Preconditioner::Dilu { 0.1 } else { 0.0 });
            if *way == "NaN" {
                a.source[17] = Scalar::NAN;
            }
            let dev = a.upload(&gpu)?;
            let mut w = SolverWorkspace::for_mesh(&gpu, &m)?;
            if precon == Preconditioner::CartesianMg {
                w.set_cartesian_mg(CartesianMg::new(&gpu, &hm)?)?;
            }
            let mut psi = gpu.zeros::<Scalar>(hm.n_cells)?;
            let mut seen: Option<(Vec<u64>, _)> = None;
            // Unknown; what it took; then too few, too many.
            for ahead in [None, None, Some(0), Some(1), Some(2), Some(40)] {
                if let Some(n) = ahead {
                    w.pretend_iterations(n);
                }
                gpu.fill_zero(&mut psi)?;
                let p = solver::solve(&gpu, &k, &mut psi, &dev, &m, &mut w, &ctrl)?;
                let now = (bits(&gpu.download(&psi)?), end_of(&p));
                let first = seen.get_or_insert_with(|| now.clone());
                assert_eq!(now.1, first.1, "{solver:?} {precon:?}, ended by {way}, {ahead:?} iterations ahead");
                assert!(now.0 == first.0, "{solver:?} {precon:?}, ended by {way}, {ahead:?} iterations ahead: psi moved");
            }
            let (answer, (n, met, first, last)) = seen.expect("six solves");
            println!(
                "[113.6] {solver:?} {precon:?}, ended by {way}: {n} iterations, met {met}, {:.2e} to {:.2e}",
                f64::from_bits(first), f64::from_bits(last)
            );
            match *way {
                // f32: the refinement stops where a correction gains too
                // little (SPEC-LIT 118.4), before `minIter` too.
                "minIter" => assert!(SINGLE || met && n >= 7),
                "maxIter" => assert!(!met && n == 3),
                "maxIter 0" => assert!(!met && n == 0),
                "the start" => assert!(met && n == 0),
                // f32: the refinement refuses a correction that is no number
                // and ends there (SPEC-LIT 118.4).
                "NaN" => assert!(!met && n == if SINGLE { 1 } else { 9 } && f64::from_bits(last).is_nan()),
                // f32: refined, so what a correction takes is not a multiple.
                "its test" => assert!(met && n > 1),
                _ => assert!(met && (n % 3 == 0 || SINGLE)),
            }
            // As many iterations with no test and no stop word at all: the
            // loop SPEC-LIT 113.1 holds to the unfused one. In f32 that one
            // is not refined, and its answer another.
            if !SINGLE {
                let fixed = SolverControls { max_iter: n as _, fixed_iters: true, ..ctrl };
                gpu.fill_zero(&mut psi)?;
                let p = solver::solve(&gpu, &k, &mut psi, &dev, &m, &mut w, &fixed)?;
                assert!(bits(&gpu.download(&psi)?) == answer, "{solver:?} {precon:?} {way}: not {n} iterations");
                assert_eq!((end_of(&p).2, end_of(&p).3), (first, last), "{solver:?} {precon:?} {way}: residuals");
            }
        }
    }
    Ok(())
}

#[test]
fn an_asymmetric_matrix_is_refused_as_it_was() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let k = SolverKernels::new(&gpu)?;
    let hm = box_mesh();
    let m = GpuMesh::upload(&gpu, &hm)?;
    let mut w = SolverWorkspace::for_mesh(&gpu, &m)?;
    let (even, skew) = (system(&hm, 0.0).upload(&gpu)?, system(&hm, 0.1).upload(&gpu)?);
    let start = vec![0.25 as Scalar; hm.n_cells];
    let mut psi = gpu.upload(&start)?;
    let ctrl = SolverControls { tolerance: 1e-5, max_iter: 100, precon: Preconditioner::Dic, ..SolverControls::default() };
    for (solver, words) in [
        (LinearSolverKind::PCG, ["solver PCG was requested for an asymmetric system", "Use PBiCGStab."]),
        (LinearSolverKind::PBiCGStab, ["preconditioner DIC was requested for an asymmetric matrix", "Use DILU"]),
    ] {
        let ctrl = SolverControls { solver, ..ctrl };
        for _ in 0..2 {
            gpu.write(&mut psi, &start)?;
            let e = solver::solve(&gpu, &k, &mut psi, &skew, &m, &mut w, &ctrl).expect_err("refused").to_string();
            assert!(words.iter().all(|w| e.contains(w)) && e.contains("the face coefficients (upper != lower)"), "{e}");
            assert!(bits(&gpu.download(&psi)?) == bits(&start), "{solver:?}: psi moved");
            // The refusal is of that matrix alone.
            assert!(solver::solve(&gpu, &k, &mut psi, &even, &m, &mut w, &ctrl)?.converged);
        }
    }
    Ok(())
}

/// Everything a step leaves: its numbers and its fields.
fn state(gpu: &Gpu, vof: &Vof<'_>, p: &VofPerformance) -> Result<(String, Vec<u64>)> {
    let u: Vec<Scalar> = gpu.download(&vof.u().f)?.iter().flat_map(|v| [v.x, v.y, v.z]).collect();
    let mut all = [bits(&gpu.download(&vof.alpha().f)?), bits(&u), bits(&gpu.download(&vof.p_rgh().f)?), bits(&gpu.download(&vof.phi().f)?)].concat();
    if let Some(t) = vof.temperature() {
        all.extend(bits(&gpu.download(&t.f)?));
    }
    Ok((format!("{p:?}"), all))
}

/// A tank moved in all directions with the 3-D box's three momentum solves
/// taking an iteration or more each, `each` run before every step.
fn rolled(
    gpu: &Gpu,
    precon: Preconditioner,
    mut each: impl FnMut(&Gpu, &mut Vof<'_>, usize) -> Result<Scalar>,
) -> Result<Vec<(String, Vec<u64>)>> {
    let (n, size) = ([14, 12, 6], [0.4, 0.3, 0.15]);
    let hm = tank(n, size, ["wall"; 6])?;
    let m = GpuMesh::upload(gpu, &hm)?;
    let alpha = below(&hm, n, size, 1, |z, x| 0.15 + 0.1 * x - 0.1 * z);
    let down = Vec3::new(0.0, -G as Scalar, 0.0);
    let mut vof = closed_tank_with(gpu, &hm, &m, down, "noSlip", alpha, |c| {
        c.p_solver.precon = precon;
        c.p_solver.check_interval = 1;
        c.u_solver.check_interval = 1;
        c.u_solver.tolerance = if SINGLE { 1e-6 } else { 1e-10 };
    })?;
    let motion = sway(0.01, 0.8)?;
    let g = DVec3::new(0.0, -G, 0.0);
    vof.set_motion(gpu, motion.frame(0.0, g))?;
    vof.initialise_flux_from_velocity(gpu)?;
    vof.initialise(gpu)?;
    let mut out = Vec::new();
    let mut t = 0.0;
    for i in 0..12 {
        let dt = each(gpu, &mut vof, i)?;
        t += f64::from(dt);
        vof.set_motion(gpu, motion.frame(t, g))?;
        let p = vof.step(gpu, dt)?;
        out.push(state(gpu, &vof, &p)?);
        assert_eq!(vof.tank_measure(gpu)?.liquid_volume.to_bits(), w64(vof.phase_volume(gpu)?).to_bits(), "step {i}: the volume");
    }
    Ok(out)
}

fn same(a: &[(String, Vec<u64>)], b: &[(String, Vec<u64>)], what: &str) {
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert_eq!(a.0, b.0, "{what}: step {i}");
        assert!(a.1 == b.1, "{what}: step {i}: a field moved");
    }
}

#[test]
fn a_step_sent_out_too_short_is_the_usual_step() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let dt = |i: usize| (4e-3 * (1.0 + 0.1 * (i % 3) as f64)) as Scalar;
    for precon in [Preconditioner::Dic, Preconditioner::CartesianMg] {
        let usual = rolled(&gpu, precon, |_, _, i| Ok(dt(i)))?;
        println!("[113.6] {precon:?}: {}", usual[11].0);
        for n in [0, 1, 60] {
            let short = rolled(&gpu, precon, |_, v, i| {
                v.pretend_iterations(n);
                Ok(dt(i))
            })?;
            same(&usual, &short, &format!("{precon:?}, as if every solve had taken {n}"));
        }
        // The history measured with the step, or asked for after it.
        let kept = rolled(&gpu, precon, |_, v, i| {
            v.measure_each_step(true);
            Ok(dt(i))
        })?;
        same(&usual, &kept, "measured with the step");
        // A field handed out and written with what it held.
        let touched = rolled(&gpu, precon, |g, v, i| {
            let phi = g.download(&v.phi().f)?;
            g.write(&mut v.phi_mut().f, &phi)?;
            Ok(dt(i))
        })?;
        same(&usual, &touched, "phi written back");
    }
    Ok(())
}

#[test]
fn what_a_step_measured_is_dropped_when_a_field_moves() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    // The Courant number of a step is that of the flux it starts from, by the
    // host's own sum over the faces.
    let (n, size) = ([10, 8, 5], [0.4, 0.3, 0.15]);
    let hm = tank(n, size, ["wall"; 6])?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    let alpha = below(&hm, n, size, 1, |_, x| 0.12 + 0.2 * x);
    let mut vof = closed_tank_with(&gpu, &hm, &m, Vec3::new(0.0, -G as Scalar, 0.0), "noSlip", alpha, |_| {})?;
    vof.initialise_flux_from_velocity(&gpu)?;
    vof.initialise(&gpu)?;
    vof.measure_each_step(true);
    let rate = |vof: &Vof<'_>| -> Result<f64> {
        let phi = gpu.download(&vof.phi().f)?;
        let mut s = vec![0.0f64; hm.n_cells];
        for f in 0..hm.n_internal_faces {
            s[hm.owner[f] as usize] += w64(phi[f]).abs();
            s[hm.neighbour[f] as usize] += w64(phi[f]).abs();
        }
        Ok(s.iter().zip(&hm.v).map(|(s, v)| 0.5 * s / w64(*v)).fold(0.0, f64::max))
    };
    let dt = 3e-3;
    for i in 0..6 {
        if i % 2 == 1 {
            // Half as fast from here on.
            let half: Vec<Scalar> = gpu.download(&vof.phi().f)?.iter().map(|v| 0.5 * v).collect();
            gpu.write(&mut vof.phi_mut().f, &half)?;
        }
        let want = rate(&vof)? * dt * 2.0;
        let p = vof.step(&gpu, dt as Scalar)?;
        assert!((w64(p.alpha_courant) - want).abs() <= 1e-5 * want, "step {i}: Co {} for {want}", p.alpha_courant);
        // The row of the step, and of the field written after it.
        let before = vof.tank_measure(&gpu)?;
        let a = gpu.download(&vof.alpha().f)?;
        gpu.write(&mut vof.alpha_mut().f, &a.iter().map(|v| 0.5 * v).collect::<Vec<Scalar>>())?;
        let halved = vof.tank_measure(&gpu)?.liquid_volume;
        assert!((halved / before.liquid_volume - 0.5).abs() < 1e-6, "step {i}: {halved} of {}", before.liquid_volume);
        gpu.write(&mut vof.alpha_mut().f, &a)?;
        assert_eq!(vof.tank_measure(&gpu)?, before, "step {i}");
    }
    Ok(())
}

#[test]
fn the_row_of_a_boiling_tank_is_the_one_measured_after_it() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let layer = SurfaceLayer::Age { initial: 5.0, strain: Strain::Resolved, renewal: None };
    let s = heat_cases::Setup { layer, ..nitrogen([20, 16, 1], 0.2, InterfaceGravity::Mixture) };
    let mesh = s.mesh()?;
    let m = GpuMesh::upload(&gpu, &mesh.1)?;
    let alpha: Vec<f64> = mesh.1.c.iter().map(|c| f64::from(w64(c.y) < 0.1)).collect();
    let warm: Vec<f64> = alpha.iter().map(|a| 2.0 * a).collect();
    let mut rows = Vec::new();
    for with in [false, true] {
        let mut vof = s.build(&gpu, &mesh, &m, &alpha, &warm)?;
        vof.measure_each_step(with);
        let mut run = Vec::new();
        for i in 0..8 {
            if with {
                vof.pretend_iterations(i % 3);
            }
            let p = vof.step(&gpu, 2e-3)?;
            let row = format!("{:?} {:?}", vof.tank_measure(&gpu)?, vof.interface_heat(&gpu)?.expect("on"));
            run.push((row, state(&gpu, &vof, &p)?));
        }
        rows.push(run);
    }
    println!("[113.6] boiling: {}", rows[0][7].0);
    for (i, (a, b)) in rows[0].iter().zip(&rows[1]).enumerate() {
        assert_eq!(a.0, b.0, "step {i}: the row");
        assert!(a.1 == b.1, "step {i}: a field");
    }
    Ok(())
}

#[test]
fn the_range_of_a_field_is_the_hosts() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    for n in [[1, 1, 1], [9, 1, 1], [40, 30, 1], [70, 68, 65]] {
        let hm = tank(n, [1.0, 1.0, 1.0], ["wall"; 6])?;
        let m = GpuMesh::upload(&gpu, &hm)?;
        let nc = hm.n_cells;
        let mut vof = closed_tank_with(&gpu, &hm, &m, Vec3::ZERO, "noSlip", vec![0.0; nc], |_| {})?;
        let mut seed = 5;
        // Zeros of both signs, NaN here and there, nothing else but NaN, and
        // endless values.
        let kinds: [&dyn Fn(f64) -> f64; 5] = [
            &|x| x - 0.5,
            &|x| if x < 0.4 { -0.0 } else if x < 0.9 { 0.0 } else { f64::NAN },
            &|_| f64::NAN,
            &|x| if x < 0.01 { f64::INFINITY } else { -x },
            &|x| if x < 0.5 { f64::NEG_INFINITY } else { f64::NAN },
        ];
        for (i, f) in kinds.iter().enumerate() {
            let a: Vec<Scalar> = (0..nc).map(|_| f(scatter(&mut seed)) as Scalar).collect();
            let mut held = a.clone();
            held.resize(vof.alpha().f.len(), 7.0);
            gpu.write(&mut vof.alpha_mut().f, &held)?;
            let [Some(got), None, None] = vof.ranges(&gpu)? else { panic!("alpha alone") };
            let (lo, hi) = a.iter().fold((Scalar::INFINITY, Scalar::NEG_INFINITY), |(l, h), v| {
                (if *v < l { *v } else { l }, if *v > h { *v } else { h })
            });
            assert_eq!(bits(&[got.0, got.1]), bits(&[lo, hi]), "{n:?}, kind {i}: {got:?} for ({lo}, {hi})");
            // What `ofgpu-vof` used for `T` and `mdot`.
            let (lo, hi) = a.iter().fold((Scalar::INFINITY, Scalar::NEG_INFINITY), |(l, h), v| (l.min(*v), h.max(*v)));
            assert_eq!(bits(&[got.0, got.1]), bits(&[lo, hi]), "{n:?}, kind {i}: min and max");
        }
    }
    Ok(())
}
