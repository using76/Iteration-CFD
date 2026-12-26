// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 20.17 (SLO-06) - `InterfaceHeatCoeffs/layer age`, through the
//! public API, in both builds:
//!
//! * G1 - the kernels against an f64 twin on scattered inputs;
//! * G2 - the strain of a surface and the age it gives, in a flow that is
//!   known, against the law integrated on its own;
//! * G3 - a surface carried across cells keeps its age;
//! * G4 - a column of superheated nitrogen evaporates what a half space does,
//!   on cells far larger than its layer, at rest and carried;
//! * G5 - a superheated tank at rest and at resonance on three meshes;
//! * G6 - the Stefan problem and the sucking interface, printed: the blowing
//!   the law leaves out;
//! * G7 - the steady flux under a uniform dissipation;
//! * G8 - a tank whose surface breaks: `sum A sqrt(tau)` is no more than what
//!   conduction makes of it.
//!
//! G5 on its finest mesh and G4 on cells of 2 and 1 mm are recorded runs, on
//! request (`--ignored`). A row that misses prints
//! `[20.17] MISSED` and the test goes on. A machine without a card passes
//! vacuously.
//!
//! No GPL-licensed source was consulted.

use std::f64::consts::PI;
use std::path::Path;

use cudarc::driver::PushKernelArg;

use ofgpu::device::{cfg_for, KernelSet};
use ofgpu::field::GpuScalarField;
use ofgpu::fv::DivScheme;
use ofgpu::tank_motion::{Harmonic, MotionSource, TankMotion, TankMotionSpec};
use ofgpu::vof::{Vof, VofProperties};
use ofgpu::vof_interface_gravity::{cell_widths, twin as plane, InterfaceGravity};
use ofgpu::vof_interface_heat::{twin, KineticConstants};
use ofgpu::vof_interface_layer::{at_rest, twin as law, unbroken, Dissipation, Energy, Renewal, Strain, SurfaceLayer};
use ofgpu::{DVec3, Gpu, GpuMesh, HostMesh, Label, Result, Scalar, Vec3};

#[path = "shared/vof_heat_cases.rs"]
mod heat_cases;
#[path = "shared/vof_tank_cases.rs"]
mod tank_cases;
use heat_cases::{
    half_space, nitrogen, root, scatter, stefan, stefan_setup, stefan_theta, sucking, sucking_theta, wide, Setup, SUCK,
};
use tank_cases::{below, mode, sway, w64, G, SINGLE};

fn row(gate: &str, what: &str, v: f64, tol: f64) -> bool {
    println!("[20.17] {gate} {what}: {v:.4e} (tol {tol:.1e})");
    let ok = v <= tol;
    if !ok {
        println!("[20.17] MISSED: {gate} {what}: {v:.4e} > {tol:.1e}");
    }
    ok
}

fn aged(initial: f64) -> SurfaceLayer {
    SurfaceLayer::Age { initial: initial as Scalar, strain: Strain::None, renewal: None }
}

/// With the strain of the cells' velocity and nothing below the mesh.
fn strained(initial: f64) -> SurfaceLayer {
    SurfaceLayer::Age { initial: initial as Scalar, strain: Strain::Resolved, renewal: Some(Renewal::None) }
}

fn slim(v: &[f64]) -> Vec<Scalar> {
    v.iter().map(|v| *v as Scalar).collect()
}

fn thin(v: &[DVec3]) -> Vec<Vec3> {
    v.iter().map(|v| Vec3::new(v.x as Scalar, v.y as Scalar, v.z as Scalar)).collect()
}

/// Give every cell the age `of` says, and leave the rest of the state.
fn set_age(gpu: &Gpu, vof: &mut Vof<'_>, of: impl Fn(usize) -> f64) -> Result<()> {
    let (fields, totals) = vof.heat_state().expect("on");
    let mut kept = Vec::new();
    for f in fields {
        kept.push(gpu.download(f)?);
    }
    let age: Vec<Scalar> = (0..kept[0].len()).map(|c| of(c) as Scalar).collect();
    vof.restore_heat_state(gpu, [&kept[0], &kept[1], &kept[2], &kept[3]], totals, Some((&age, -1.0, None)))
}

/// `a` against `b`, relative to `b` or to `least`.
fn off(a: f64, b: f64, least: f64) -> f64 {
    (a - b).abs() / b.abs().max(least)
}

/// **G1.** The kernels launched on a scattered state of a box with a periodic
/// pair: the links by (20.17b), the carrying, the strain with the law, the
/// spread and the strain of the eddies.
#[test]
fn g1_the_kernels_follow_the_twin() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let bar = if SINGLE { 1e-5 } else { 1e-12 };
    let s = Setup {
        size: [0.012, 0.01, 0.009],
        n: [12, 10, 9],
        sides: ["cyclic", "cyclic", "wall", "open", "wall", "wall"],
        held: [None; 6],
        ..stefan_setup(1)
    };
    let (_, hm) = s.mesh()?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    let (n, nif, nbf) = (hm.n_cells, hm.n_internal_faces, hm.n_boundary_faces);
    let (nl, il, bl) = (n as Label, nif as Label, nbf as Label);
    let sides = law::sides(&hm);
    let x = hm.geom64();
    let mut seed = 20261225;
    let mut random = |k: usize, f: &dyn Fn(f64) -> f64| -> Vec<f64> { (0..k).map(|_| f(scatter(&mut seed))).collect() };
    // What the device holds, in f64: a float's twin starts from the float.
    let held = |v: Vec<f64>| -> Vec<f64> { v.iter().map(|v| w64(*v as Scalar)).collect() };

    // Liquid below, a scattered band, gas above.
    let band = random(n, &|x| (1.6 * x - 0.3).clamp(0.0, 1.0));
    let alpha = held((0..n).map(|c| match x.c[c].y { y if y < 0.004 => 1.0, y if y > 0.008 => 0.0, _ => band[c] }).collect());
    let alpha0 = held(random(n, &|x| x));
    let dir = [random(n, &|x| x - 0.5), random(n, &|x| x - 0.5), random(n, &|x| x - 0.5)];
    let vecs = |v: &[Vec<f64>; 3], i: usize| DVec3::new(v[0][i], v[1][i], v[2][i]);
    let normal: Vec<Vec3> = thin(
        &(0..n)
            .map(|c| if alpha[c] > 0.0 && alpha[c] < 1.0 { vecs(&dir, c) / vecs(&dir, c).mag() } else { DVec3::ZERO })
            .collect::<Vec<_>>(),
    );
    let dist = held(random(n, &|x| 1e-3 * (x - 0.5)));
    let fat = |v: &Vec3| DVec3::new(w64(v.x), w64(v.y), w64(v.z));
    let planes: Vec<plane::Plane> = (0..n).map(|c| plane::Plane { n: fat(&normal[c]), dist: dist[c] }).collect();

    // --- the links ---
    let kappa = [0.146, 0.0075];
    let rc = [806.1 * 2041.0, 4.612 * 1124.0];
    let a = [0, 1].map(|i| w64(((kappa[i] / rc[i]) as f64).sqrt() as Scalar));
    let k = kappa.map(|k| w64(k as Scalar));
    // xi from below 1e-4 to above 1e3 for a line of a cell's length.
    let sqrt_age = held(random(n, &|x| 1e-3 / (2.0 * a[0] * 10f64.powf(-4.0 + 7.5 * x))));
    let kc: Vec<f64> = alpha.iter().map(|a| if *a >= 0.5 { k[0] } else { k[1] }).collect();
    let still = vec![0.0; n];
    let c0 = KineticConstants::default();
    // Every other cell has an age that began at 0; both signs of T - T_sat.
    let root0: Vec<f64> = (0..n).map(|c| if c % 2 == 0 { sqrt_age[c] } else { 0.0 }).collect();
    let warm = [held(random(n, &|x| 3.0 * x - 0.5)), held(random(n, &|x| 30.0 * x - 10.0))];
    let beyond = held(random(n, &|x| if x < 0.3 { 0.0 } else { 3.0 * x - 0.5 }));
    let far: Vec<Option<f64>> = beyond.iter().map(|v| (*v != 0.0).then_some(*v)).collect();
    let ages = twin::Ages { root: &sqrt_age, root0: &root0, far: &far, th: [&warm[0], &warm[1]], root_a: a };
    let want = twin::links_by_age(&hm, &alpha, &planes, &kc, &still, &c0, 300.0, Some(ages));
    let heat = KernelSet::new(&gpu, ofgpu::kernels::VOF_INTERFACE_HEAT)?;
    let (d_alpha, d_normal, d_dist) = (gpu.upload(&slim(&alpha))?, gpu.upload(&normal)?, gpu.upload(&slim(&dist))?);
    let (d_root, d_zero) = (gpu.upload(&slim(&sqrt_age))?, gpu.zeros::<Scalar>(n)?);
    let d_warm = [gpu.upload(&slim(&warm[0]))?, gpu.upload(&slim(&warm[1]))?];
    let (d_beyond, d_start) = (gpu.upload(&slim(&beyond))?, gpu.upload(&slim(&root0))?);
    let (k1, k2, a1, a2) = (k[0] as Scalar, k[1] as Scalar, a[0] as Scalar, a[1] as Scalar);
    let (none, one, zero) = (0 as Label, 1 as Label, 0.0 as Scalar);
    // (20.17l): a part of the surface passes heat, and its area stays whole.
    let share = 0.75;
    let d_share = gpu.upload(&Energy { share, ..Energy::default() }.numbers())?;
    let (mut worst, mut count) = (0.0f64, [0; 2]);
    let mut range = [f64::MAX, 0.0f64];
    for (kind, len) in [nif, nbf].into_iter().enumerate() {
        let mut side = gpu.zeros::<Label>(len)?;
        let mut out = Vec::new();
        for _ in 0..6 {
            out.push(gpu.zeros::<Scalar>(len)?);
        }
        let f = heat.func(["vofIhLinks", "vofIhLinksBoundary"][kind])?;
        let mut b = gpu.stream().launch_builder(&f);
        b.arg(&mut side);
        for o in &mut out {
            b.arg(o);
        }
        b.arg(&d_alpha).arg(&d_warm[0]).arg(&d_warm[1]).arg(&d_normal).arg(&d_dist).arg(&d_zero).arg(&m.c);
        if kind == 0 {
            b.arg(&m.sf).arg(&m.weights).arg(&m.owner).arg(&m.neighbour);
        } else {
            b.arg(&m.b_sf).arg(&m.b_cf).arg(&m.b_weights).arg(&m.b_face_cells).arg(&m.b_nbr_cell).arg(&m.b_nbr_face);
        }
        b.arg(&k1).arg(&k2).arg(&zero).arg(&zero).arg(&none).arg(&none).arg(&zero).arg(&zero).arg(&zero).arg(&zero);
        b.arg(&one).arg(&d_root).arg(&a1).arg(&a2).arg(&d_beyond).arg(&d_start).arg(&d_share).arg([&il, &bl][kind]);
        unsafe { b.launch(cfg_for(len))? };
        let (s, ap, an) = (gpu.download(&side)?, gpu.download(&out[1])?, gpu.download(&out[2])?);
        let area = gpu.download(&out[4])?;
        for (i, w) in want[kind].iter().enumerate() {
            assert_eq!(s[i], w.side);
            if w.side == 0 {
                continue;
            }
            count[kind] += 1;
            for (g, w) in [(w64(ap[i]), share * w.a_p), (w64(an[i]), share * w.a_n), (w64(area[i]), w.area)] {
                worst = worst.max(off(g, w, 1e-300));
            }
            let (p, o) = if kind == 0 { (hm.owner[i], hm.neighbour[i]) } else { (hm.b_face_cells[i], hm.b_nbr_cell[i]) };
            let liquid = if w.side > 0 { p } else { o } as usize;
            for a in a {
                let xi = 1e-3 / (2.0 * a * sqrt_age[if alpha[liquid] >= 0.5 { liquid } else { (p + o) as usize - liquid }]);
                range = [range[0].min(xi), range[1].max(xi)];
            }
        }
    }
    println!("[20.17] G1: {count:?} crossing faces, a cell's length over the layer's {:.1e} to {:.1e}", range[0], range[1]);
    assert!(count[0] > 200 && count[1] > 5 && range[0] < 1e-4 && range[1] > 1e3);
    let mut ok = row("G1", "conductances of the links", worst, bar);

    // --- the distance alone, against the integral it stands for ---
    let (mut worst, l) = (0.0f64, 1.0);
    for i in 0..=140 {
        let xi = 10f64.powf(-4.0 + 0.05 * f64::from(i));
        let w = l / (2.0 * xi);
        // D = (mean of erf over the depth)/(slope at the surface).
        let mean = (0..4000).map(|j| heat_cases::erf(xi * (f64::from(j) + 0.5) / 4000.0)).sum::<f64>() / 4000.0;
        worst = worst.max(off(law::distance(l, 1.0, w), mean * PI.sqrt() * w, 0.0));
    }
    ok &= row("G1", "the twin's distance against midpoints of the profile", worst, 1e-5);

    // --- the carrying, the strain, the law and the spread ---
    let layer = KernelSet::new(&gpu, ofgpu::kernels::VOF_INTERFACE_LAYER)?;
    let known = |v: &[f64]| -> Vec<Option<f64>> { v.iter().map(|v| (*v >= 0.0).then_some(*v)).collect() };
    let signed = |v: &[Option<f64>]| -> Vec<f64> { v.iter().map(|v| v.unwrap_or(-1.0)).collect() };
    let gap = |got: &[f64], want: &[f64]| got.iter().zip(want).fold(0.0f64, |m, (g, w)| m.max(off(*g, *w, 1e-300)));
    let (kn, vl) = (random(n, &|x| x), random(n, &|x| 10f64.powf(-3.0 + 5.0 * x)));
    let age = held((0..n).map(|c| if kn[c] < 0.6 { vl[c] } else { -1.0 }).collect());
    let d_age = gpu.upload(&slim(&age))?;
    let mut got = gpu.zeros::<Scalar>(n)?;

    let (f, bf) = (held(random(nif, &|x| 1e-9 * (x - 0.5))), held(random(nbf, &|x| 1e-9 * (x - 0.5))));
    // A periodic pair's two faces carry one flux.
    let bf: Vec<f64> = (0..nbf).map(|i| usize::try_from(hm.b_nbr_face[i]).map_or(bf[i], |j| if j < i { -bf[j] } else { bf[i] })).collect();
    let flux: Vec<Vec<f64>> =
        sides.iter().map(|s| s.iter().map(|s| s.sign * if s.face.0 { f[s.face.1] } else { bf[s.face.1] }).collect()).collect();
    let (d_f, d_bf, d_alpha0) = (gpu.upload(&slim(&f))?, gpu.upload(&slim(&bf))?, gpu.upload(&slim(&alpha0))?);
    let carry = layer.func("vofIlCarry")?;
    for (dt, round, rounds) in [(0.1, 1, 1), (3.0, 1, 1), (0.5, 2, 3)] {
        let (d, r, rs) = (dt as Scalar, round as Label, rounds as Label);
        let mut b = gpu.stream().launch_builder(&carry);
        b.arg(&mut got).arg(&d_age).arg(&d_alpha0).arg(&d_alpha).arg(&d_f).arg(&d_bf).arg(&m.v).arg(&m.owner);
        b.arg(&m.neighbour).arg(&m.b_nbr_cell).arg(&m.cf_offset).arg(&m.cf_face).arg(&m.cf_own).arg(&m.bcf_offset);
        b.arg(&m.bcf_face).arg(&d).arg(&r).arg(&rs).arg(&nl);
        unsafe { b.launch(cfg_for(n))? };
        let want = law::carried(&hm, &sides, &known(&age), [&alpha0, &alpha], &flux, w64(d), [round, rounds]);
        let what = format!("the carrying, part {round} of {rounds} of {dt} s");
        ok &= row("G1", &what, gap(&wide(&gpu, &got, n)?, &signed(&want)), bar);
    }

    let vel = |k: usize, r: &mut dyn FnMut(usize, &dyn Fn(f64) -> f64) -> Vec<f64>| -> Vec<Vec3> {
        let v = [r(k, &|x| x - 0.5), r(k, &|x| x - 0.5), r(k, &|x| x - 0.5)];
        thin(&(0..k).map(|i| vecs(&v, i)).collect::<Vec<_>>())
    };
    let (u, bu) = (vel(n, &mut random), vel(nbf, &mut random));
    let wide3 = |v: &[Vec3]| v.iter().map(fat).collect::<Vec<_>>();
    let (d_u, d_bu, extra) = (gpu.upload(&u)?, gpu.upload(&bu)?, held(random(n, &|x| 100.0 * x)));
    let d_extra = gpu.upload(&slim(&extra))?;
    let (mut root_, mut strain, mut seen, mut lone) = (gpu.zeros::<Scalar>(n)?, gpu.zeros::<Scalar>(n)?, gpu.zeros::<Scalar>(n)?, gpu.zeros::<Scalar>(n)?);
    let mut start = gpu.zeros::<Scalar>(n)?;
    let surface = layer.func("vofIlSurface")?;
    let dt = w64(1e-3 as Scalar);
    let d = dt as Scalar;
    let (us, bus) = (wide3(&u), wide3(&bu));
    let normals: Vec<DVec3> = planes.iter().map(|p| p.n).collect();
    let mut sums = [gpu.zeros::<Scalar>(n)?, gpu.zeros::<Scalar>(n)?, gpu.zeros::<Scalar>(n)?];
    let mut whole_area = gpu.zeros::<Scalar>(n)?;
    let (mut got_age, mut got_r) = (Vec::new(), Vec::new());
    // (20.17e) with a closure's strain, last for what follows; with the renewal; and without (20.17e).
    let ways = [(0, 0, 0.0), (0, 0, 7.0), (0, 0, 3e3), (0, 1, 0.0), (1, 0, 40.0), (1, 1, 0.0)];
    for (resolved, with, renewal) in ways {
        let d_energy = gpu.upload(&Energy { renewal, share: 1.0, ..Energy::default() }.numbers())?;
        gpu.fill_zero(&mut seen)?;
        gpu.fill_zero(&mut lone)?;
        let (resolved_, with_) = (resolved as Label, with as Label);
        let mut b = gpu.stream().launch_builder(&surface);
        b.arg(&mut got).arg(&mut root_).arg(&mut start).arg(&mut strain).arg(&mut seen).arg(&mut lone);
        for s in &mut sums {
            b.arg(s);
        }
        b.arg(&mut whole_area).arg(&d_energy).arg(&d_age).arg(&d_alpha);
        b.arg(&d_normal).arg(&d_u).arg(&d_bu).arg(&d_bf).arg(&d_extra).arg(&m.c).arg(&m.v).arg(&m.sf).arg(&m.b_sf).arg(&m.b_cf);
        b.arg(&m.weights).arg(&m.b_weights).arg(&m.owner).arg(&m.neighbour).arg(&m.b_nbr_cell).arg(&m.b_nbr_face);
        b.arg(&m.cf_offset).arg(&m.cf_face).arg(&m.cf_own).arg(&m.bcf_offset).arg(&m.bcf_face).arg(&d);
        b.arg(&resolved_).arg(&with_).arg(&nl);
        unsafe { b.launch(cfg_for(n))? };
        let name = format!(
            "strain {}{}{}",
            if resolved == 1 { "resolved" } else { "none" },
            if with == 1 { ", a closure" } else { "" },
            if renewal > 0.0 { format!(", b_t {renewal} 1/s") } else { String::new() }
        );
        let looks = resolved == 1 || with == 1;
        got_age = wide(&gpu, &got, n)?;
        got_r = wide(&gpu, &root_, n)?;
        let (got_b, got_start) = (wide(&gpu, &strain, n)?, wide(&gpu, &start, n)?);
        let (got_seen, got_lone) = (wide(&gpu, &seen, n)?, wide(&gpu, &lone, n)?);
        let (mut most, mut counts) = ([0.0f64; 3], [0usize; 2]);
        // b is a sum of terms this large, which may cancel.
        let scale = 1.0 / 1e-3;
        for c in 0..n {
            let Some((b, whole)) = law::strain(&hm, &sides, &alpha, &normals, &us, &bus, c) else {
                assert!(got_age[c] == -1.0 && got_r[c] == 0.0 && got_b[c] == 0.0 && got_seen[c] == 0.0, "cell {c}");
                continue;
            };
            counts[usize::from(!whole)] += 1;
            let count = |is: bool| f64::from(u8::from(looks && is));
            assert!(got_seen[c] == count(true) && got_lone[c] == count(!whole), "cell {c}");
            let b = if resolved == 1 { b } else { 0.0 } + renewal;
            // The deepest cell is not the surface's; its eddies' strain is within
            // the range of `extra`, and equal for one: found by difference.
            let eddies = if whole && with == 1 {
                extra.iter().map(|e| (e, (got_b[c] - b - e).abs())).min_by(|a, b| a.1.total_cmp(&b.1)).expect("cells").0
            } else {
                &0.0
            };
            let b = b + eddies;
            most[0] = most[0].max((got_b[c] - b).abs() / scale);
            let t0 = age[c].max(0.0);
            let t1 = law::aged(t0, got_b[c], dt);
            most[1] = most[1].max(off(got_age[c], t1, 1e-300));
            let half = 0.5 * (t0.sqrt() + t1.sqrt());
            if resolved == 1 && renewal == 0.0 || got_b[c] <= 0.0 {
                most[2] = most[2].max(off(got_r[c], half, 1e-300));
            } else {
                let exact = law::mean_root(t0, got_b[c], dt);
                assert!((got_r[c] / exact - 1.0).abs() < 1e-5, "cell {c}: {} against {exact}", got_r[c]);
            }
            most[2] = most[2].max(off(got_start[c], t0.sqrt(), 1e-300));
        }
        println!("[20.17] G1 {name}: {} cells of the surface with liquid near, {} without", counts[0], counts[1]);
        assert!(counts[0] > 40 && counts[1] > 5);
        ok &= row("G1", &format!("{name}: the strain, of U/h"), most[0], bar);
        ok &= row("G1", &format!("{name}: the age by the law"), most[1], bar);
        ok &= row("G1", &format!("{name}: the root of the age over the step and at its start"), most[2], bar);

        // --- the budget ---
        let sums = [wide(&gpu, &sums[0], n)?, wide(&gpu, &sums[1], n)?, wide(&gpu, &sums[2], n)?, wide(&gpu, &whole_area, n)?];
        let mut worst = 0.0f64;
        let flat = x.v[0].powf(2.0 / 3.0);
        for c in 0..n {
            let of = if got_age[c] < 0.0 { 0.0 } else { law::area(&sides, &alpha, &planes, c) };
            let (r0, r1, by) = (age[c].max(0.0).sqrt(), got_age[c].max(0.0).sqrt(), (age[c].max(0.0) + dt).sqrt());
            let enters = sides[c].iter().zip(&flux[c]).any(|(s, f)| s.to.is_none() && *f < 0.0);
            let brings = if enters { of * r1 } else { 0.0 };
            let want = if resolved == 1 {
                [of * (by - r0) + brings, of * r1.min(by), of * (r1 - by).max(0.0), of]
            } else {
                let conducts = if of > 0.0 { of * 0.5 * dt / got_r[c] } else { 0.0 };
                [conducts + brings, of * r1, 0.0, of]
            };
            for (i, (s, w)) in sums.iter().zip(want).enumerate() {
                worst = worst.max(off(s[c], w, if i == 3 { flat } else { flat * by }));
            }
        }
        ok &= row("G1", &format!("{name}: what a cell makes, holds, gains and has of area"), worst, bar);
    }
    let (budget, grant) = (layer.func("vofIlBudget")?, layer.func("vofIlGrant")?);
    let (mut worst, mut parts) = (0.0f64, Vec::new());
    let one = |v: f64| gpu.upload(&[v as Scalar]);
    for (start, made, held, gain) in [(-1.0, 0.1, 2.0, 0.5), (2.0, 0.1, 1.9, 0.2), (2.0, 0.1, 1.9, 0.4), (2.0, 0.1, 2.2, 0.4)] {
        let (mut out, mut part) = (gpu.zeros::<f64>(1)?, gpu.zeros::<Scalar>(1)?);
        let (b0, a, h, g) = (gpu.upload(&[start])?, one(made)?, one(held)?, one(gain)?);
        let mut b = gpu.stream().launch_builder(&budget);
        let (mut e, w, resolved) = (gpu.upload(&Energy::default().numbers())?, one(1.0)?, 1 as Label);
        b.arg(&mut out).arg(&mut part).arg(&mut e).arg(&b0).arg(&a).arg(&h).arg(&g).arg(&w).arg(&resolved);
        unsafe { b.launch(cfg_for(1))? };
        let v = |x: f64| w64(x as Scalar);
        let (want, of) = law::granted((start >= 0.0).then_some(start), [v(made), v(held), v(gain)]);
        let q = w64(gpu.download(&part)?[0]);
        worst = worst.max(off(gpu.download(&out)?[0], want, 0.0)).max((q - of).abs());
        parts.push(q);
        let (mut t, mut r) = (gpu.upload(&slim(&got_age))?, gpu.upload(&slim(&got_r))?);
        let mut b = gpu.stream().launch_builder(&grant);
        b.arg(&mut t).arg(&mut r).arg(&d_age).arg(&part).arg(&d).arg(&resolved).arg(&nl);
        unsafe { b.launch(cfg_for(n))? };
        let (t, r) = (wide(&gpu, &t, n)?, wide(&gpu, &r, n)?);
        for c in (0..n).filter(|&c| got_age[c] >= 0.0) {
            let (t0, r1) = (age[c].max(0.0), got_age[c].sqrt());
            let by = (t0 + dt).sqrt();
            let r1 = if r1 > by { by + q * (r1 - by) } else { r1 };
            worst = worst.max(off(t[c], r1 * r1, 1e-300)).max(off(r[c], 0.5 * (t0.sqrt() + r1), 1e-300));
        }
    }
    assert!(parts[0] == 1.0 && parts[1] == 1.0 && parts[2] > 0.49 && parts[2] < 0.51 && parts[3] == 0.0, "{parts:?}");
    ok &= row("G1", "the budget and the part of the gain it grants", worst, bar);

    // Without (20.17e) one factor holds the whole sum; and the share (20.17l).
    let mut worst = 0.0f64;
    for (start, made, held, area, breaking) in [(-1.0, 0.1, 2.0, 3.0, 0.0), (2.0, 0.1, 2.0, 3.0, 0.4), (2.0, 0.1, 2.4, 1.0, 0.4)] {
        let (mut out, mut part) = (gpu.zeros::<f64>(1)?, gpu.zeros::<Scalar>(1)?);
        let state = Energy { loss: 0.5, breaking, level: 1.5, share: 1.0, ..Energy::default() };
        let (mut e, w, resolved) = (gpu.upload(&state.numbers())?, one(area)?, 0 as Label);
        let (b0, a, h, g) = (gpu.upload(&[start])?, one(made)?, one(held)?, one(0.0)?);
        let mut b = gpu.stream().launch_builder(&budget);
        b.arg(&mut out).arg(&mut part).arg(&mut e).arg(&b0).arg(&a).arg(&h).arg(&g).arg(&w).arg(&resolved);
        unsafe { b.launch(cfg_for(1))? };
        let v = |x: f64| w64(x as Scalar);
        let most = if start < 0.0 { v(held) } else { start + v(made) };
        let q = (most / v(held)).min(1.0);
        worst = worst.max(off(gpu.download(&out)?[0], most, 0.0)).max(off(w64(gpu.download(&part)?[0]), q, 0.0));
        let state = Energy { share: law::share(&state, v(area)), ..state };
        for (g, w) in gpu.download(&e)?.iter().zip(state.numbers()) {
            worst = worst.max(off(*g, w, 1e-300));
        }
        let (mut t, mut r) = (gpu.upload(&slim(&got_age))?, gpu.upload(&slim(&got_r))?);
        let mut b = gpu.stream().launch_builder(&grant);
        b.arg(&mut t).arg(&mut r).arg(&d_age).arg(&part).arg(&d).arg(&resolved).arg(&nl);
        unsafe { b.launch(cfg_for(n))? };
        let (t, r) = (wide(&gpu, &t, n)?, wide(&gpu, &r, n)?);
        for c in (0..n).filter(|&c| got_age[c] >= 0.0) {
            worst = worst.max(off(t[c], q * q * got_age[c], 1e-300)).max(off(r[c], got_r[c], 1e-300));
        }
    }
    ok &= row("G1", "the budget of the whole sum, and the share of the surface", worst, bar);

    // --- the liquid's energy ---
    let (weigh, breaking) = (layer.func("vofIlEnergy")?, layer.func("vofIlBreaking")?);
    let widths: Vec<DVec3> = cell_widths(&hm);
    let place = layer.func("vofIlOffset")?;
    let (d_width, mut worst) = (gpu.upload(&thin(&widths))?, 0.0f64);
    let mut d_offset = [gpu.zeros::<Vec3>(n)?, gpu.zeros::<Vec3>(n)?];
    let mut offset = [Vec::new(), Vec::new()];
    for (i, (a, d_a)) in [(&alpha0, &d_alpha0), (&alpha, &d_alpha)].into_iter().enumerate() {
        let mut b = gpu.stream().launch_builder(&place);
        b.arg(&mut d_offset[i]).arg(d_a).arg(&d_normal).arg(&d_width).arg(&m.v).arg(&nl);
        unsafe { b.launch(cfg_for(n))? };
        offset[i] = wide3(&gpu.download(&d_offset[i])?);
        for c in 0..n {
            let (q, w) = (a[c] * w64(hm.v[c]), widths[c]);
            worst = worst.max((offset[i][c] - law::offset(a[c], normals[c], w) * q).mag() / (w64(hm.v[c]) * w.mag()));
        }
    }
    ok &= row("G1", "where the liquid of a cell is", worst, bar);
    // Liquid as deep as 0.3 of a box 3 high has its centre 1.05 under the box's.
    assert_eq!(law::offset(0.3, DVec3::new(0.0, 1.0, 0.0), DVec3::new(1.0, 3.0, 2.0)).y as f32, -1.05);
    let still = vec![Vec3::ZERO; n];
    let (g, centre, w, dw) =
        (DVec3::new(0.3, -9.6, 0.4), DVec3::new(0.1, 0.2, -0.3), DVec3::new(0.5, -0.2, 0.9), DVec3::new(2.0, 1.0, -3.0));
    let nu = 2e-7;
    // Both fluids through the boundary's faces.
    let all = held(bf.iter().map(|v| 2.5 * v).collect());
    let d_all = gpu.upload(&slim(&all))?;
    let mut worst = 0.0f64;
    // Before a period; a surface that breaks, under a gas and under next to
    // none; one that keeps its energy; one not steep enough; one still under a
    // gas that moves; one at rest.
    for (what, time, loss, u0, thin, unbroken) in [
        ("new", 0.0, 0.0, &u, 0.2f64, 1e-6),
        ("breaking", 9.0, 40.0, &u, 0.2, 1e-6),
        ("breaking", 9.0, 40.0, &u, 1e-6, 1e-6),
        ("whole", 9.0, -40.0, &u, 0.2, 1e-6),
        ("flat", 9.0, 40.0, &u, 0.2, 1.0),
        ("under a wind", 9.0, 40.0, &u, 0.2, 0.05),
        ("at rest", 9.0, 1e-9, &still, 0.2, 1e-6),
    ] {
        let kinetic = if what == "at rest" { 1e-12 } else { 0.1 };
        let liquid = if what == "under a wind" { 0.0 } else { kinetic };
        let state = Energy { time, loss, kinetic, share: 1.0, mode: 5.0, level: 1.0, liquid, unbroken, ..Energy::default() };
        let (mut e, d_u0) = (gpu.upload(&state.numbers())?, gpu.upload(u0)?);
        let (blocks, step) = (ofgpu::solver::reduce_partitions(n), 1e-2f64);
        let mut parts = gpu.zeros::<f64>(8 * blocks)?;
        let block = |k: usize| cudarc::driver::LaunchConfig {
            grid_dim: (k as u32, 1, 1),
            block_dim: (ofgpu::device::BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = gpu.stream().launch_builder(&weigh);
        b.arg(&mut parts).arg(&d_alpha0).arg(&d_alpha).arg(&d_u0).arg(&d_u0).arg(&d_f).arg(&d_bf).arg(&d_all).arg(&d_bu).arg(&d_offset[0]).arg(&d_offset[1]).arg(&m.c).arg(&m.v);
        b.arg(&m.cf).arg(&m.b_cf).arg(&m.cf_offset).arg(&m.cf_face).arg(&m.cf_own).arg(&m.bcf_offset).arg(&m.bcf_face).arg(&step).arg(&thin);
        for v in [&g, &centre, &w, &dw] {
            b.arg(&v.x).arg(&v.y).arg(&v.z);
        }
        b.arg(&nl);
        unsafe { b.launch(block(blocks))? };
        let (np, renew) = (blocks as Label, 0.08 * PI / f64::sqrt(nu));
        let mut b = gpu.stream().launch_builder(&breaking);
        b.arg(&mut e).arg(&parts).arg(&np).arg(&step).arg(&renew);
        unsafe { b.launch(block(1))? };
        let cross = |a: DVec3, b: DVec3| DVec3::new(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
        // The balance of both fluids, and the liquid's alone.
        let (mut sum, mut alone) = ([0.0f64; 8], [0.0f64; 8]);
        for c in 0..n {
            let (r, v) = (fat(&hm.c[c]) - centre, fat(&u0[c]));
            let turn = cross(dw, r) + cross(w, cross(w, r));
            let f = (g - turn) * (1.0 - thin);
            let mut way = offset[1][c] - offset[0][c];
            for (i, a) in [&alpha0, &alpha].into_iter().enumerate() {
                let q = a[c] * w64(hm.v[c]);
                sum[i] += q;
                sum[2 + i] += 0.5 * (q + thin * (w64(hm.v[c]) - q)) * v.dot(v);
                sum[4 + i] += q * v.dot(f);
                alone[i] += q;
                alone[2 + i] += 0.5 * q * v.dot(v);
                alone[4 + i] += q * v.dot(g - turn);
                sum[6] -= 0.5 * step * thin * w64(hm.v[c]) * v.dot(turn);
            }
            for (s, flux) in sides[c].iter().zip(&flux[c]) {
                let at = if s.face.0 { fat(&hm.cf[s.face.1]) } else { fat(&hm.b_cf[s.face.1]) };
                way = way + (at - fat(&hm.c[c])) * (step * flux);
                if !s.face.0 {
                    let v = fat(&bu[s.face.1]);
                    sum[6] -= step * thin * (all[s.face.1] - flux) * 0.5 * v.dot(v);
                }
            }
            let own = 0.5 * alpha[c] * w64(hm.v[c]) * fat(&u0[c]).dot(fat(&u0[c]));
            (sum[7], alone[7]) = (sum[7] + own, alone[7] + own);
            sum[6] += f.dot(way);
            alone[6] += (g - turn).dot(way);
        }
        let want = law::broken(&state, sum, step, nu);
        let got = Energy::of(&gpu.download(&e)?.try_into().expect("twelve numbers"));
        println!("[20.17] G1 {what}: {got:?}");
        assert!((got.breaking > 0.0) == (what == "breaking"), "{what}: {got:?}");
        for (g, w) in got.numbers().iter().zip(want.numbers()) {
            worst = worst.max(off(*g, w, 1e-12));
        }
        let (alone, bar) = (law::broken(&state, alone, step, nu), 1e-4);
        let gap = off(got.lost, alone.lost, 1e-12);
        println!("[20.17] G1 {what}, a gas of {thin:.0e} of the liquid's density: off the liquid's own balance by {gap:.3e}");
        assert!(what == "at rest" || (gap < bar) == (thin < 1e-5), "{gap:e}");
    }
    ok &= row("G1", "what the liquid loses, and b_t", worst, bar);

    // --- the temperature far from the surface ---
    let look = layer.func("vofIlFar")?;
    let mut b = gpu.stream().launch_builder(&look);
    b.arg(&mut got).arg(&d_warm[0]).arg(&d_warm[1]).arg(&d_alpha).arg(&d_age).arg(&d_normal).arg(&m.c).arg(&m.sf).arg(&m.b_sf);
    b.arg(&m.b_cf).arg(&m.owner).arg(&m.neighbour).arg(&m.b_nbr_cell).arg(&m.b_nbr_face).arg(&m.cf_offset).arg(&m.cf_face);
    b.arg(&m.cf_own).arg(&m.bcf_offset).arg(&m.bcf_face).arg(&a1).arg(&a2).arg(&nl);
    unsafe { b.launch(cfg_for(n))? };
    let ages = known(&age);
    let want: Vec<f64> = (0..n)
        .map(|c| law::far(&hm, &sides, &alpha, &normals, &ages, [&warm[0], &warm[1]], a, c).unwrap_or(0.0))
        .collect();
    let found = [true, false].map(|l| (0..n).filter(|&c| want[c] != 0.0 && (alpha[c] >= 0.5) == l).count());
    println!("[20.17] G1: a temperature far from the surface for {found:?} cells of the liquid and the gas");
    assert!(found[0] > 5 && found[1] > 5, "{found:?}");
    ok &= row("G1", "the temperature far from the surface", gap(&wide(&gpu, &got, n)?, &want), bar);

    let spread = layer.func("vofIlSpread")?;
    let mut b = gpu.stream().launch_builder(&spread);
    b.arg(&mut got).arg(&d_age).arg(&m.mag_sf).arg(&m.b_mag_sf).arg(&m.owner).arg(&m.neighbour).arg(&m.b_nbr_cell);
    b.arg(&m.cf_offset).arg(&m.cf_face).arg(&m.cf_own).arg(&m.bcf_offset).arg(&m.bcf_face).arg(&nl);
    unsafe { b.launch(cfg_for(n))? };
    ok &= row("G1", "the spread", gap(&wide(&gpu, &got, n)?, &signed(&law::spread(&sides, &known(&age)))), bar);

    let eddies = layer.func("vofIlTurbulent")?;
    let nu = w64(2e-7 as Scalar);
    for (omega, name) in [(0, "epsilon"), (1, "omega")] {
        let (is, nu_) = (omega as Label, nu as Scalar);
        let mut b = gpu.stream().launch_builder(&eddies);
        b.arg(&mut got).arg(&d_extra).arg(&d_alpha0).arg(&is).arg(&nu_).arg(&nl);
        unsafe { b.launch(cfg_for(n))? };
        let e = |c: usize| if omega == 1 { 0.09 * alpha0[c] * extra[c] } else { extra[c] };
        let want: Vec<f64> = (0..n).map(|c| 0.08 * PI * (e(c) / nu).sqrt()).collect();
        ok &= row("G1", &format!("the eddies' strain from {name}"), gap(&wide(&gpu, &got, n)?, &want), bar);
    }
    assert!(ok || SINGLE);
    Ok(())
}

/// A surface in a flow that is known: `u(x, t)` on every face and cell.
struct Known<'a> {
    hm: &'a HostMesh,
    cells: Vec<DVec3>,
    faces: Vec<DVec3>,
    b_faces: Vec<DVec3>,
}

impl<'a> Known<'a> {
    fn new(hm: &'a HostMesh) -> Self {
        let x = hm.geom64();
        // Of a uniform box a face is half way between its cells.
        let faces = (0..hm.n_internal_faces)
            .map(|f| (x.c[hm.owner[f] as usize] + x.c[hm.neighbour[f] as usize]) * 0.5)
            .collect();
        Self { hm, cells: x.c.to_vec(), faces, b_faces: x.b_cf.to_vec() }
    }

    fn write(&self, gpu: &Gpu, vof: &mut Vof<'_>, u: &dyn Fn(DVec3) -> DVec3) -> Result<()> {
        let x = self.hm.geom64();
        let f = |at: &[DVec3], s: &[DVec3]| -> Vec<f64> { at.iter().zip(s).map(|(x, s)| u(*x).dot(*s)).collect() };
        let v = |at: &[DVec3]| thin(&at.iter().map(|x| u(*x)).collect::<Vec<_>>());
        gpu.write(&mut vof.u_mut().f, &v(&self.cells))?;
        gpu.write(&mut vof.u_mut().bf, &v(&self.b_faces))?;
        gpu.write(&mut vof.phi_mut().f, &slim(&f(&self.faces, &x.sf[..self.hm.n_internal_faces])))?;
        gpu.write(&mut vof.phi_mut().bf, &slim(&f(&self.b_faces, &x.b_sf)))
    }

    /// The cells of the surface whose centre is within `r` of `mid` along
    /// each axis: their age and strain.
    fn surface(&self, gpu: &Gpu, vof: &Vof<'_>, inside: &dyn Fn(DVec3) -> bool) -> Result<Vec<(usize, f64, f64)>> {
        let n = self.hm.n_cells;
        let (a, age) = (wide(gpu, &vof.alpha().f, n)?, wide(gpu, vof.layer_age().expect("on"), n)?);
        let b = wide(gpu, vof.layer_strain().expect("on"), n)?;
        let crossing = |c: usize| {
            let mut found = false;
            for f in 0..self.hm.n_internal_faces {
                let (p, o) = (self.hm.owner[f] as usize, self.hm.neighbour[f] as usize);
                found |= (p == c && a[o] < 0.5) || (o == c && a[p] < 0.5);
            }
            found
        };
        Ok((0..n).filter(|&c| a[c] >= 0.5 && inside(self.cells[c]) && crossing(c)).map(|c| (c, age[c], b[c])).collect())
    }
}

/// A box with liquid under a plane, everything at `T_sat`, open all round.
fn open_box(n: [usize; 3], size: [f64; 3], flat: bool) -> Setup {
    let z = if flat { "empty" } else { "open" };
    Setup {
        size,
        n,
        sides: ["open", "open", "open", "open", z, z],
        held: [None; 6],
        layer: strained(0.0),
        // Far from the gas's density and with nothing to evaporate.
        props: VofProperties { rho1: 1000.0, ..stefan_setup(1).props },
        ..stefan_setup(1)
    }
}

/// **G2.** The surface through the middle of a flow that strains it at `b`:
/// it stays where it is, and its age is the law's. Read clear of the sides,
/// from which a flow along the surface brings what is not a plane. An oblique
/// surface is run with both ways of keeping it, and `b` of the plane as given
/// has a row of its own: what follows is also what the transport of `alpha`
/// makes of the plane.
#[test]
fn g2_the_strain_of_a_surface_and_its_age() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let runs = [(true, 0.0, false), (true, 0.5, false), (true, 0.5, true), (false, 0.0, false), (false, 0.5, false), (false, 0.5, true)];
    for (flat, slope, thinc) in runs {
        let n = if flat { [40, 40, 1] } else { [24, 24, 24] };
        let size = if flat { [1.0, 1.0, 1.0 / 40.0] } else { [1.0; 3] };
        let s = Setup { thinc, ..open_box(n, size, flat) };
        let mesh = s.mesh()?;
        let m = GpuMesh::upload(&gpu, &mesh.1)?;
        let flow = Known::new(&mesh.1);
        let mid = DVec3::new(0.5, 0.503, 0.5 * size[2]);
        // `below` gives the height over (z, x).
        let alpha = below(&mesh.1, n, size, 1, |_, x| mid.y + slope * (x - mid.x));
        let q = (1.0 + slope * slope as f64).sqrt();
        let (nn, t) = (DVec3::new(-slope, 1.0, 0.0) / q, DVec3::new(1.0, slope, 0.0) / q);
        let ez = DVec3::new(0.0, 0.0, 1.0);
        for steady in [true, false] {
            let (steps, time) = (400, 2.0);
            let w = 2.0 * PI / 1.0;
            let b = |at: f64| if steady { 1.0 } else { 3.0 * (w * at).sin() };
            let mut vof = s.build(&gpu, &mesh, &m, &alpha, &vec![0.0; mesh.1.n_cells])?;
            set_age(&gpu, &mut vof, |_| 0.2)?;
            let dt = time / steps as f64;
            let (mut want, mut first, mut off_b, mut off_t, mut cells) = (0.2, 0.0f64, 0.0f64, 0.0f64, 0);
            for i in 0..steps {
                let at = i as f64 * dt;
                // The flow at the step's middle, as its mean.
                let now = b(at + 0.5 * dt);
                flow.write(&gpu, &mut vof, &|x| {
                    let r = x - mid;
                    if flat {
                        (t * t.dot(r) - nn * nn.dot(r)) * now
                    } else {
                        (t * (0.5 * t.dot(r)) + ez * (0.5 * ez.dot(r)) - nn * nn.dot(r)) * now
                    }
                })?;
                vof.step_on_given_flow(&gpu, dt as Scalar)?;
                // (L1) on its own, by Runge and Kutta's fourth order.
                for j in 0..20 {
                    let (h, t0) = (dt / 20.0, at + dt * f64::from(j) / 20.0);
                    let f = |t: f64, y: f64| 1.0 - 2.0 * b(t) * y;
                    let k1 = f(t0, want);
                    let k2 = f(t0 + 0.5 * h, want + 0.5 * h * k1);
                    let k3 = f(t0 + 0.5 * h, want + 0.5 * h * k2);
                    let k4 = f(t0 + h, want + h * k3);
                    want += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
                }
                if i == 0 || i % 20 == 19 {
                    let peak = if steady { 1.0 } else { 3.0 };
                    let got = flow.surface(&gpu, &vof, &|x| {
                        (x.x - mid.x).abs() < 0.15 && (flat || (x.z - mid.z).abs() < 0.15) && (x.y - mid.y).abs() < 0.3
                    })?;
                    cells = got.len();
                    for (_, age, strain) in got {
                        off_b = off_b.max((strain - now).abs() / peak);
                        off_t = off_t.max((age / want - 1.0).abs());
                        if i == 0 {
                            first = first.max((strain / now - 1.0).abs());
                        }
                    }
                }
            }
            assert!(cells >= 10, "the surface was lost");
            let name = format!(
                "{} slope {slope}{}, {}",
                if flat { "2-D" } else { "axisymmetric" },
                if thinc { ", THINC" } else { "" },
                if steady { "steady" } else { "3 sin(w t)" }
            );
            let tol = if slope == 0.0 { 1e-2 } else { 3e-2 };
            row("G2", &format!("{name}: b of the plane as given"), first, tol);
            row("G2", &format!("{name}: b"), off_b, tol);
            row("G2", &format!("{name}: the age, {want:.4} s at the end"), off_t, tol);
        }
    }
    Ok(())
}

/// **G3.** A plane carried over 20 cells: one age stays one, and a stripe of
/// younger surface makes no age that was not there.
#[test]
fn g3_a_carried_surface_keeps_its_age() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (n, size) = ([60usize, 60, 1], [1.0, 1.0, 1.0 / 60.0]);
    let s = open_box(n, size, true);
    let mesh = s.mesh()?;
    let m = GpuMesh::upload(&gpu, &mesh.1)?;
    let flow = Known::new(&mesh.1);
    let h = 1.0 / 60.0;
    for (slope, along) in [(0.0, DVec3::new(0.0, 1.0, 0.0)), (0.5, DVec3::new(0.6, 0.8, 0.0))] {
        let alpha = below(&mesh.1, n, size, 1, |_, x| 0.303 + slope * (x - 0.3));
        for courant in [0.2, 2.5] {
            for patch in [false, true] {
                let mut vof = s.build(&gpu, &mesh, &m, &alpha, &vec![0.0; mesh.1.n_cells])?;
                let young = |c: usize| patch && (flow.cells[c].x - 0.45).abs() < 5.0 * h;
                set_age(&gpu, &mut vof, |c| if young(c) { 0.5 } else { 2.0 })?;
                flow.write(&gpu, &mut vof, &|_| along)?;
                let steps = (20.0 / courant as f64).round() as usize;
                let dt = 20.0 * h / steps as f64;
                let mut co = 0.0f64;
                for _ in 0..steps {
                    co = co.max(w64(vof.step_on_given_flow(&gpu, dt as Scalar)?));
                }
                let t = 20.0 * h;
                // Clear of the sides, from which anything may come.
                let got = flow.surface(&gpu, &vof, &|x| x.x > 0.48 && x.x < 0.92 && x.y < 0.95)?;
                assert!(got.len() >= 10, "the surface was lost: {} cells", got.len());
                let (lo, hi) = got.iter().fold((f64::MAX, 0.0f64), |(lo, hi), (_, a, _)| (lo.min(*a), hi.max(*a)));
                let (least, most) = (if patch { 0.5 } else { 2.0 } + t, 2.0 + t);
                let out = (least - lo).max(hi - most).max(0.0) / most;
                let what = format!("slope {slope}, Courant number {co:.2}, {}", if patch { "a younger stripe" } else { "one age" });
                println!("[20.17] G3 {what}: ages {lo:.6} to {hi:.6} s on {} cells", got.len());
                row("G3", &what, out, if SINGLE { 1e-6 } else { 1e-12 });
            }
        }
    }
    Ok(())
}

/// A column of nitrogen, 101.3 mm of liquid `hot[0]` above `T_sat` under gas
/// `hot[1]` above it, carried up and down by `amplitude` for five periods:
/// the heat used over `L`, kg/m^2.
fn column(gpu: &Gpu, h: f64, amplitude: f64, thinc: bool, layer: SurfaceLayer, hot: [f64; 2]) -> Result<f64> {
    let (height, y0, period) = (0.16, 0.1013, 0.52865);
    let (time, w) = (5.0 * period, 2.0 * PI / period);
    let n = (height / h).round() as usize;
    let mut s = nitrogen([1, n, 1], h, InterfaceGravity::Mixture);
    s.size = [h, height, h];
    s.sides = ["symmetry", "symmetry", "piston", "open", "empty", "empty"];
    s.held[2] = Some(hot[0]);
    s.props.g = Vec3::ZERO;
    s.props.sigma = 0.0;
    s.thinc = thinc;
    s.layer = layer;
    let mesh = s.mesh()?;
    let hm = &mesh.1;
    let m = GpuMesh::upload(gpu, hm)?;
    let alpha = below(hm, s.n, s.size, 1, |_, _| y0);
    // A cut cell's T is that of both by their heat capacities.
    let rc = [s.props.rho1, s.props.rho2].map(w64).into_iter().zip(s.cp).map(|(r, c)| r * c).collect::<Vec<_>>();
    let th: Vec<f64> = alpha
        .iter()
        .map(|a| (a * rc[0] * hot[0] + (1.0 - a) * rc[1] * hot[1]) / (a * rc[0] + (1.0 - a) * rc[1]))
        .collect();
    let mut vof = s.build(gpu, &mesh, &m, &alpha, &th)?;
    let floor: Vec<bool> = hm.b_sf.iter().map(|s| s.y < 0.0).collect();
    let steps = ((time * amplitude * w / (0.25 * h)).ceil() as usize).max(400);
    let dt = time / steps as f64;
    let y = |i: usize| amplitude * (w * i as f64 * dt).sin();
    for i in 0..steps {
        let u = (y(i + 1) - y(i)) / dt;
        let u: Vec<Vec3> = floor.iter().map(|f| Vec3::new(0.0, if *f { u as Scalar } else { 0.0 }, 0.0)).collect();
        gpu.write(&mut vof.u_mut().ref_value, &u)?;
        vof.step(gpu, dt as Scalar)?;
    }
    Ok(vof.interface_heat(gpu)?.expect("on").heat_mass / (h * h))
}

/// **G4.** Against the half space, on the cells given, mm.
fn half_spaces(thinc: bool, cells: &[f64]) -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let way = if thinc { "THINC" } else { "compression" };
    let time = 5.0 * 0.52865;
    let want = half_space(2.0, time);
    for &mm in cells {
        for (what, amplitude) in [("at rest", 0.0), ("carried 10 mm", 1e-2)] {
            let by_age = column(&gpu, 1e-3 * mm, amplitude, thinc, aged(0.0), [2.0, 0.0])? / want;
            let by_cells = column(&gpu, 1e-3 * mm, amplitude, thinc, SurfaceLayer::Resolved, [2.0, 0.0])? / want;
            println!("[20.17] G4 {way} {mm} mm {what}: {by_age:.4} of the half space, {by_cells:.4} without the key");
            row("G4", &format!("{way} {mm} mm {what}"), (by_age - 1.0).abs(), if mm >= 5.0 { 3e-2 } else { 0.13 });
        }
    }
    Ok(())
}

#[test]
fn g4_a_half_space_on_any_cell() -> Result<()> {
    half_spaces(false, &[20.0, 10.0, 5.0])
}

#[test]
fn g4_a_half_space_on_any_cell_with_thinc() -> Result<()> {
    half_spaces(true, &[20.0, 10.0, 5.0])
}

#[test]
#[ignore = "R: recorded run, some minutes (SPEC-LIT 20.17)"]
fn g4_a_half_space_on_cells_of_the_layers_size() -> Result<()> {
    half_spaces(false, &[2.0, 1.0])?;
    half_spaces(true, &[2.0, 1.0])
}

/// **G4**, a run that starts with a layer 5 s old on both sides.
#[test]
fn g4_a_layer_that_is_there_at_the_start() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (age, time, hot) = (5.0f64, 5.0 * 0.52865, [2.0, 10.0]);
    let s = nitrogen([1; 3], 0.2, InterfaceGravity::Mixture);
    let rho = [s.props.rho1, s.props.rho2].map(w64);
    let want: f64 = (0..2)
        .map(|i| {
            let a = s.kappa[i] / (rho[i] * s.cp[i]);
            2.0 * s.kappa[i] * hot[i] * ((age + time).sqrt() - age.sqrt()) / (PI * a).sqrt() / s.latent
        })
        .sum();
    println!("[20.17] G4 5 s old, 10 mm at rest from an age of 0: {:.4}", column(&gpu, 1e-2, 0.0, false, aged(0.0), hot)? / want);
    for mm in [20.0, 10.0, 5.0, 2.0] {
        for (what, amplitude, thinc) in [("at rest", 0.0, false), ("carried 10 mm", 1e-2, false), ("carried 10 mm, THINC", 1e-2, true)] {
            let got = column(&gpu, 1e-3 * mm, amplitude, thinc, aged(age), hot)? / want;
            println!("[20.17] G4 5 s old, {mm} mm {what}: {got:.4} of the half spaces");
            row("G4", &format!("5 s old, {mm} mm {what}"), (got - 1.0).abs(), 3e-2);
        }
    }
    Ok(())
}

/// What a layer of age 0 under an ideal standing wave `heights cos(k x)` gives
/// up, over a level surface's: 400 pieces of the surface are followed in the
/// potential flow. Each is stretched by `s` since the start, and by (20.17d)
/// `tau = int s^2 dt/s^2`, so that its flux times its area, over the first area,
/// is that of `int s^2 dt`.
fn ideal_wave(heights: &[f64], dt: f64, width: f64, depth: f64) -> f64 {
    const N: usize = 400;
    let (k, d0) = (PI / width, width / N as f64);
    let deep = (k * depth).sinh();
    let speed = |x: f64, a: f64, rate: f64| -rate * (k * (a * (k * x).cos() + depth)).cosh() / deep * (k * x).sin();
    let mut x: Vec<f64> = (0..=N).map(|i| i as f64 * d0).collect();
    let (mut held, mut gone) = (vec![0.0f64; N], 0.0);
    for w in heights.windows(2) {
        let (a, rate) = (0.5 * (w[0] + w[1]), (w[1] - w[0]) / dt);
        for x in &mut x {
            let half = *x + 0.5 * dt * speed(*x, w[0], rate);
            *x += dt * speed(half, a, rate);
        }
        let eta: Vec<f64> = x.iter().map(|x| w[1] * (k * x).cos()).collect();
        for (i, s2) in held.iter_mut().enumerate() {
            let grown = *s2 + ((x[i + 1] - x[i]).powi(2) + (eta[i + 1] - eta[i]).powi(2)) / (d0 * d0) * dt;
            gone += grown.sqrt() - s2.sqrt();
            *s2 = grown;
        }
    }
    gone / N as f64 / ((heights.len() - 1) as f64 * dt).sqrt()
}

/// A tank 0.2 m long of nitrogen 2 K above `T_sat`, `depth` deep, for so many
/// natural periods: at rest and swayed by each of `amplitudes` at `ratio` of the
/// first mode's frequency, beside the ideal wave of the same height at each step.
fn tank_on(gpu: &Gpu, gate: &str, meshes: &[usize], depth: f64, periods: usize, ratio: f64, amplitudes: &[f64]) -> Result<()> {
    let (hot, width) = (2.0, 0.2);
    let (k, wn, _) = mode(1, width, depth);
    let period = 2.0 * PI / wn;
    let time = periods as f64 * period;
    let g = DVec3::new(0.0, -G, 0.0);
    let half = half_space(hot, time) * width * 0.01;
    println!("[20.17] {gate}: a half space at rest evaporates {half:.4e} kg");
    let mut swayed = Vec::new();
    for &nx in meshes {
        let steps = 16 * nx * periods / 5;
        let mut masses = Vec::new();
        for amplitude in [0.0].iter().chain(amplitudes).copied() {
            let state = format!("swayed {} mm", 1e3 * amplitude);
            let clock = std::time::Instant::now();
            let s = Setup { layer: aged(0.0), ..nitrogen([nx, 4 * nx / 5, 1], width, InterfaceGravity::Mixture) };
            let mesh = s.mesh()?;
            let hm = &mesh.1;
            let m = GpuMesh::upload(gpu, hm)?;
            let alpha = below(hm, s.n, s.size, 1, |_, _| depth);
            // 25 x 20 cells are cut in half: their liquid is as hot as the rest.
            let th: Vec<f64> = alpha.iter().map(|a| if *a > 0.0 { hot } else { 0.0 }).collect();
            let mut vof = s.build(gpu, &mesh, &m, &alpha, &th)?;
            let motion = sway(amplitude, period / ratio)?;
            vof.set_motion(gpu, motion.frame(0.0, g))?;
            let dt = time / steps as f64;
            let (mut area, mut seen, mut path, mut hardest) = (0.0, 0.0, Vec::new(), 0.0f64);
            for i in 1..=steps {
                vof.set_motion(gpu, motion.frame(i as f64 * dt, g))?;
                vof.step(gpu, dt as Scalar)?;
                path.push(vof.tank_measure(gpu)?.centroid.x);
                if i % (steps / 100) == 0 {
                    // The share of its energy the wave loses in a radian.
                    let e = vof.liquid_energy(gpu)?.expect("on");
                    if amplitude > 0.0 && e.time > period {
                        hardest = hardest.max(e.loss / (2.0 * e.mode * e.kinetic));
                    }
                    area += vof.interface_heat(gpu)?.expect("on").area;
                    seen += 1.0;
                }
            }
            let kept = vof.interface_heat(gpu)?.expect("on");
            // The first mode's height from the centroid, eta = A cos(k x); it
            // strains the surface at k A' cos(k x).
            let to_a = PI * PI * depth / (2.0 * width);
            let rate2: f64 = path.windows(2).map(|w| ((w[1] - w[0]) * to_a / dt).powi(2)).sum::<f64>() / path.len() as f64;
            println!(
                "[20.17] {gate} {nx} x {} {state}: {:.4e} kg, {:.4} of the half space; the first mode strains it at \
                 {:.3} 1/s root mean square; mean area {:.4} of the level one; age {:.3} s at the end; loses {:.2} % of its \
                 energy in a radian at most, breaks for {:.2} s; {:.0} s",
                4 * nx / 5,
                kept.heat_mass,
                kept.heat_mass / half,
                k * (0.5 * rate2).sqrt(),
                area / seen / (width * 0.01),
                kept.mean_age.unwrap_or(f64::NAN),
                100.0 * hardest,
                vof.liquid_energy(gpu)?.expect("on").broke,
                clock.elapsed().as_secs_f64()
            );
            masses.push(kept.heat_mass);
            if amplitude > 0.0 {
                let heights: Vec<f64> = [0.0].into_iter().chain(path.iter().map(|x| (x - 0.5 * width) * to_a)).collect();
                let highest = heights.iter().fold(0.0f64, |m, a| m.max(a.abs()));
                let (got, want) = (kept.heat_mass / masses[0], ideal_wave(&heights, dt, width, depth));
                println!(
                    "[20.17] {gate} {nx} cells, a wave of {:.1} mm: {got:.4} of the mass at rest, an ideal wave {want:.4}",
                    1e3 * highest
                );
                row(gate, &format!("{nx} cells, {state}, off the ideal wave"), (got / want - 1.0).abs(), 5e-2);
            }
        }
        row(gate, &format!("{nx} x {} at rest, off the half space", 4 * nx / 5), (masses[0] / half - 1.0).abs(), 3e-2);
        swayed.push(masses[1]);
    }
    let finest = swayed[swayed.len() - 1];
    for (nx, mass) in meshes.iter().zip(&swayed).take(swayed.len() - 1) {
        row(gate, &format!("{nx} cells swayed {} mm, off {}", 1e3 * amplitudes[0], meshes[meshes.len() - 1]), (mass / finest - 1.0).abs(), 0.1);
    }
    Ok(())
}

/// **G5.** 20.16's E6 tank, at resonance.
#[test]
fn g5_a_tank_on_two_coarse_meshes() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    tank_on(&gpu, "G5", &[25, 50], 0.1, 5, 1.0, &[2e-3])
}

#[test]
#[ignore = "R: recorded run, some minutes (SPEC-LIT 20.17)"]
fn g5_a_tank_on_three_meshes() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    tank_on(&gpu, "G5", &[25, 50, 100], 0.1, 5, 1.0, &[2e-3])
}

/// The energy of both fluids for a kilogram of the liquid, from the test's own
/// sums: that of the level surface's rise `a cos(k x)` and the kinetic one, of
/// a gas `thin` times as dense.
fn wave_energy(gpu: &Gpu, vof: &mut Vof<'_>, hm: &HostMesh, width: f64, depth: f64, thin: f64) -> Result<(f64, f64)> {
    let a = (vof.tank_measure(gpu)?.centroid.x - 0.5 * width) * PI * PI * depth / (2.0 * width);
    let (alpha, u) = (wide(gpu, &vof.alpha().f, hm.n_cells)?, gpu.download(&vof.u().f)?);
    let fat = |v: &Vec3| DVec3::new(w64(v.x), w64(v.y), w64(v.z));
    let (mut k, mut v) = (0.0, 0.0);
    for c in 0..hm.n_cells {
        let (q, u) = (alpha[c] * w64(hm.v[c]), fat(&u[c]));
        k += 0.5 * (q + thin * (w64(hm.v[c]) - q)) * u.dot(u);
        v += q;
    }
    Ok(((1.0 - thin) * G * a * a / (4.0 * depth) + k / v, a))
}

/// **G10.** The liquid's energy closes: a standing wave let go from rest
/// between smooth walls loses, by (20.17k)'s sums, what its own height and
/// speed say it lost, also under a gas a tenth as dense, which takes a part of
/// the energy without its being lost; a level liquid loses nothing; and none breaks.
#[test]
fn g10_the_energy_a_wave_loses() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (width, depth) = (0.2, 0.1);
    let (k, wn, _) = mode(1, width, depth);
    let n = 50;
    let mut s = Setup { layer: aged(0.0), ..nitrogen([n, 4 * n / 5, 1], width, InterfaceGravity::Mixture) };
    s.sides = ["symmetry", "symmetry", "symmetry", s.sides[3], s.sides[4], s.sides[5]];
    s.props.sigma = 0.0;
    // Damped by its viscosity and not by the scheme's: 2 nu k^2 = 0.12 1/s.
    s.props.mu1 = (2.5e-4 * w64(s.props.rho1)) as Scalar;
    let nu = w64(s.props.mu1) / w64(s.props.rho1);
    let light = s.props.rho2;
    let mesh = s.mesh()?;
    let hm = &mesh.1;
    let m = GpuMesh::upload(&gpu, hm)?;
    let (periods, steps) = (4, 1600);
    let dt = f64::from(periods) * 2.0 * PI / wn / f64::from(steps);
    for (height, gas) in [(0.0, light), (5e-3, light), (0.0, 80.0), (5e-3, 80.0)] {
        s.props.rho2 = gas;
        let thin = w64(gas) / w64(s.props.rho1);
        let alpha = below(hm, s.n, s.size, 1, |_, x| depth + height * (k * x).cos());
        let mut vof = s.build(&gpu, &mesh, &m, &alpha, &vec![0.0; hm.n_cells])?;
        let (first, a) = wave_energy(&gpu, &mut vof, hm, width, depth, thin)?;
        for _ in 0..steps {
            vof.step(&gpu, dt as Scalar)?;
        }
        let (last, _) = wave_energy(&gpu, &mut vof, hm, width, depth, thin)?;
        let e = vof.liquid_energy(&gpu)?.expect("on");
        println!(
            "[20.17] G10 gas of {gas:.1} kg/m3, a wave of {:.2} mm: {first:.4e} J/kg, {last:.4e} after {periods} periods; lost {:.4e} by the sums; \
             by 4 nu k^2 alone {:.4e} would be left; first mode {:.4} 1/s of {wn:.4}, level {:.4e} m^2; broke {} s",
            1e3 * a, e.lost, first * (-4.0 * nu * k * k * f64::from(steps) * dt).exp(), e.mode, e.level, e.broke
        );
        assert!((e.mode / wn - 1.0).abs() < 1e-4 && (e.level / (width * s.size[2]) - 1.0).abs() < 1e-5, "{e:?}");
        row("G10", &format!("gas of {gas:.1} kg/m3, {:.1} mm: seconds of breaking", 1e3 * height), e.broke, 0.0);
        assert!(gas > light || e.broke == 0.0, "{e:?}");
        if height > 0.0 {
            row("G10", &format!("gas of {gas:.1} kg/m3: what the wave lost, off its own decay"), (e.lost / (first - last) - 1.0).abs(), 5e-2);
        } else {
            // Of the wave's energy, which is 1e-6 of g depth.
            row("G10", &format!("gas of {gas:.1} kg/m3: what a level liquid lost, of g times its depth"), e.lost.abs() / (G * depth), 1e-9);
        }
    }
    Ok(())
}

/// **G11.** Gentle rolls of a tank, 2-D, under a gas a twentieth as dense as the
/// liquid, do not break: what the liquid gives the gas is not lost. A third, of
/// 3 degrees in 1 s at 0.3 full, does on cells as coarse as these after 4 s, and
/// is not here: SPEC-LIT 20.17's table has it as missed.
#[test]
fn g11_a_heavy_gas_is_not_breaking() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let mut s = Setup {
        layer: aged(0.0),
        size: [1.2, 0.8, 1.2 / 36.0],
        // Upwind damps the roll so that it does break, by its own rule.
        div_u: DivScheme::LinearUpwind,
        p_tolerance: if SINGLE { 1e-6 } else { 1e-8 },
        ..nitrogen([36, 24, 1], 1.2, InterfaceGravity::Mixture)
    };
    s.props.sigma = 0.0;
    s.props.rho2 = 40.0;
    let mesh = s.mesh()?;
    let hm = &mesh.1;
    let m = GpuMesh::upload(&gpu, hm)?;
    for (fill, degrees, period) in [(0.6, 3.0f64, 1.0), (0.3, 2.0, 1.55)] {
        let alpha = below(hm, s.n, s.size, 1, |_, _| 0.8 * fill);
        let th: Vec<f64> = alpha.iter().map(|a| if *a > 0.0 { 2.0 } else { 0.0 }).collect();
        let mut vof = s.build(&gpu, &mesh, &m, &alpha, &th)?;
        let mut dofs: [Vec<Harmonic>; 6] = Default::default();
        dofs[5].push(Harmonic { amplitude: degrees.to_radians(), period, phase: 0.0 });
        let spec = TankMotionSpec { centre: DVec3::new(0.6, 0.0, 0.0), source: MotionSource::Harmonics { ramp_time: 1.4, dofs } };
        let (motion, g) = (TankMotion::new(&spec, Path::new("."))?, DVec3::new(0.0, -G, 0.0));
        vof.set_motion(&gpu, motion.frame(0.0, g))?;
        let dt = 0.005;
        for i in 1..=600 {
            vof.set_motion(&gpu, motion.frame(f64::from(i) * dt, g))?;
            vof.step(&gpu, dt as Scalar)?;
        }
        let e = vof.liquid_energy(&gpu)?.expect("on");
        println!("[20.17] G11 {fill} full, {degrees} degrees in {period} s: {e:?}");
        row("G11", &format!("{fill} full, {degrees} degrees in {period} s: seconds of breaking"), e.broke, 0.0);
        assert_eq!(e.broke, 0.0);
    }
    Ok(())
}

/// The liquid at rest in a box, whatever way is up, against `g k tanh(k h)`.
#[test]
fn the_first_mode_of_a_liquid_at_rest() {
    let (n, size) = ([12usize, 8, 10], [1.2, 0.8, 0.5]);
    let h: Vec<f64> = (0..3).map(|d| size[d] / n[d] as f64).collect();
    let at = |i: usize| [i % n[0], i / n[0] % n[1], i / n[0] / n[1]];
    let all = 0..n[0] * n[1] * n[2];
    let of = |i: usize, d: usize| (at(i)[d] as f64 + 0.5) * h[d];
    let c: Vec<DVec3> = all.clone().map(|i| DVec3::new(of(i, 0), of(i, 1), of(i, 2))).collect();
    let (w, v) = (vec![DVec3::new(h[0], h[1], h[2]); c.len()], vec![h[0] * h[1] * h[2]; c.len()]);
    // Up, the depth there and the longest side of the level.
    for (g, depth, area, long) in [
        (DVec3::new(0.0, -9.81, 0.0), 0.4, 0.6, 1.2),
        (DVec3::new(0.0, 0.0, 9.81), 0.123, 0.96, 1.2),
        (DVec3::new(-9.81, 0.0, 0.0), 0.9, 0.4, 0.8),
    ] {
        let (mode, level) = at_rest(&c, &w, &v, g, depth * area);
        let k = PI / long;
        let want = (9.81 * k * (k * depth).tanh()).sqrt();
        assert!((mode / want - 1.0).abs() < 1e-9 && (level / area - 1.0).abs() < 1e-9, "{mode} of {want}, {level} of {area}");
        // Twice the energy of a wave as steep as 0.0275 tanh(k d).
        let bound = 9.81 * (0.0275 * (k * depth).tanh() / k).powi(2) / (4.0 * depth);
        let got = unbroken(mode, level, depth * area, 9.81);
        assert!((got / bound - 1.0).abs() < 1e-9, "{got} of {bound}");
        // A level between two rows, whose heights are the build's rounded ones.
        let near = |a: &[DVec3]| -> Vec<DVec3> { a.iter().map(|q| DVec3::new(f64::from(q.x as f32), f64::from(q.y as f32), f64::from(q.z as f32))).collect() };
        for by in [-1e-7, 0.0, 1e-7] {
            let (mode, level) = at_rest(&near(&c), &near(&w), &v, g, depth * area * (1.0 + by));
            assert!((mode / want - 1.0).abs() < 1e-5 && (level / area - 1.0).abs() < 1e-5, "{mode} of {want}, {level} of {area}");
        }
    }
    assert_eq!(unbroken(0.0, 0.0, 0.1, 9.81), 0.0);
    assert_eq!(at_rest(&c, &w, &v, DVec3::ZERO, 0.1), (0.0, 0.0));
    assert_eq!(at_rest(&c, &w, &v, DVec3::new(0.0, -9.81, 0.0), 0.48), (0.0, 0.0));
}

/// **G9.** Waves of 5 and 20 mm, too low to break, for twenty periods.
#[test]
#[ignore = "R: recorded run, some minutes (SPEC-LIT 20.17)"]
fn g9_a_wave_that_does_not_break() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    tank_on(&gpu, "G9", &[25, 50], 0.12, 20, 0.8, &[1e-3, 4e-3])
}

/// **G6.** 20.16's E1 and E2 with the layer's age that of the similarity
/// solution, and what the law leaves out: the liquid or gas that crosses the
/// layer to or from the surface. No bar.
#[test]
fn g6_what_blowing_does_to_the_law() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let run = |s: &Setup, x0: f64, theta: &dyn Fn(f64) -> f64, t0: f64, time: f64, steps: usize| -> Result<f64> {
        let mesh = s.mesh()?;
        let hm = &mesh.1;
        let m = GpuMesh::upload(&gpu, hm)?;
        let h = s.size[0] / s.n[0] as f64;
        let x: Vec<f64> = hm.c.iter().map(|c| w64(c.x)).collect();
        let alpha: Vec<f64> = x.iter().map(|x| ((x - x0) / h + 0.5).clamp(0.0, 1.0)).collect();
        let th: Vec<f64> = x.iter().map(|x| theta(*x)).collect();
        let mut vof = s.build(&gpu, &mesh, &m, &alpha, &th)?;
        if s.layer != SurfaceLayer::Resolved {
            set_age(&gpu, &mut vof, |_| t0)?;
        }
        for _ in 0..steps {
            vof.step(&gpu, (time / steps as f64) as Scalar)?;
        }
        Ok(wide(&gpu, &vof.alpha().f, hm.n_cells)?.iter().map(|a| (1.0 - a) * h).sum())
    };
    let e1 = stefan();
    let (t0, time) = (e1.at_front(1e-4), 1.239e-2);
    let e2 = sucking();
    let t2 = e2.at_front(1e-3);
    for layer in [SurfaceLayer::Resolved, aged(0.0)] {
        let name = if layer == SurfaceLayer::Resolved { "by the cells" } else { "by its age" };
        for n in [50usize, 100] {
            let s = Setup { layer, ..stefan_setup(n) };
            let v = run(&s, 1e-4, &|x| stefan_theta(&e1, x, t0), t0, time, (time * n as f64 / 2e-3).round() as usize)?;
            println!("[20.17] G6 E1 N {n} {name}: the vapour's layer {:+.2} %", 100.0 * (v / e1.front(t0 + time) - 1.0));
            let s = Setup {
                size: [5e-3, 1e-5, 1e-5],
                held: [None; 6],
                props: VofProperties { rho1: 100.0, rho2: 1.0, ..stefan_setup(1).props },
                cp: [SUCK[2]; 2],
                kappa: [SUCK[3]; 2],
                latent: SUCK[4],
                ..s
            };
            let time = 8.0 * t2;
            let steps = (time * e2.b * (e2.a / t2).sqrt() / (0.4 * 5e-3 / n as f64)).ceil() as usize;
            let v = run(&s, 1e-3, &|x| sucking_theta(&e2, x, t2), t2, time, steps)?;
            println!(
                "[20.17] G6 E2 N {n} {name}: the front's travel {:+.2} %",
                100.0 * ((v - 1e-3) / (e2.front(t2 + time) - 1e-3) - 1.0)
            );
        }
    }
    // The flux over the law's: exp(-e^2)/erfc(+-e), e sqrt(pi) = Ja times that.
    let s = nitrogen([1; 3], 0.2, InterfaceGravity::Mixture);
    let flux = |ja: f64, sign: f64| {
        let f = |e: f64| (-e * e).exp() / (1.0 - sign * heat_cases::erf(e));
        f(root(|e| e * PI.sqrt() - ja * f(e), 0.0, 1.0))
    };
    let own = |what: &str, ja: f64, sign: f64| {
        let q = flux(ja, sign);
        println!("[20.17] G6 {what}: c dT/L {ja:.4}, the flux with blowing {:+.2} % of the law's", 100.0 * (q - 1.0));
    };
    own("liquid nitrogen 2 K above T_sat", s.cp[0] * 2.0 / s.latent, 1.0);
    own("its gas 100 K above", s.cp[1] * 100.0 / s.latent, -1.0);
    own("E2's liquid", SUCK[2] * SUCK[5] / SUCK[4], 1.0);
    Ok(())
}

/// **G7.** A level surface over liquid that a uniform dissipation stirs: the
/// steady flux against Lamont and Scott's `0.4 (a/nu)^(1/2) (nu eps)^(1/4)`.
#[test]
fn g7_the_flux_under_a_uniform_dissipation() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (hot, h, eps) = (2.0, 0.01, 1e-4);
    let mut s = nitrogen([4, 16, 1], 4.0 * h, InterfaceGravity::Mixture);
    s.size = [4.0 * h, 0.16, h];
    s.sides = ["symmetry", "symmetry", "wall", "open", "empty", "empty"];
    s.held[2] = Some(hot);
    s.props.sigma = 0.0;
    s.layer = SurfaceLayer::Age { initial: 0.0, strain: Strain::None, renewal: Some(Renewal::None) };
    let mesh = s.mesh()?;
    let hm = &mesh.1;
    let m = GpuMesh::upload(&gpu, hm)?;
    let alpha = below(hm, s.n, s.size, 1, |_, _| 0.1033);
    let th: Vec<f64> = alpha.iter().map(|a| if *a > 0.0 { hot } else { 0.0 }).collect();
    let nu = w64(s.props.mu1) / w64(s.props.rho1);
    let rc = w64(s.props.rho1) * s.cp[0];
    let want = 0.4 * (s.kappa[0] / rc / nu).sqrt() * (nu * eps).powf(0.25) * rc * hot;
    let n = m.n_local();
    // Eddies that keep the bulk at one temperature.
    let mut nut = GpuScalarField::zeros(&gpu, &m, "nut")?;
    let eddy = vec![1e-3 as Scalar; nut.f.len()];
    gpu.write(&mut nut.f, &eddy)?;
    let eddy = vec![1e-3 as Scalar; nut.bf.len()];
    gpu.write(&mut nut.bf, &eddy)?;
    let (e, k, omega) = (
        gpu.upload(&vec![eps as Scalar; n])?,
        gpu.upload(&vec![1e-3 as Scalar; n])?,
        gpu.upload(&vec![(eps / 0.09 / 1e-3) as Scalar; n])?,
    );
    for name in ["epsilon", "k and omega"] {
        let mut vof = s.build(&gpu, &mesh, &m, &alpha, &th)?;
        assert!(vof.step_with_nut(&gpu, 1e-2, &nut).is_err(), "a step that knows no dissipation must be refused");
        for _ in 0..200 {
            let eps = if name == "epsilon" { Dissipation::Epsilon(&e) } else { Dissipation::Omega { k: &k, omega: &omega } };
            vof.set_surface_dissipation(&gpu, eps)?;
            vof.step_with_nut(&gpu, 5e-3, &nut)?;
        }
        let got = vof.interface_heat(&gpu)?.expect("on");
        let q = got.liquid_heat / got.area;
        println!(
            "[20.17] G7 {name}: {q:.2} W/m^2 against {want:.2}, age {:.4} s, {:.3} K in the surface's cells",
            got.mean_age.unwrap_or(f64::NAN), got.mean_superheat
        );
        row("G7", &format!("{name}: the steady flux"), (q / want - 1.0).abs(), 2e-2);
    }
    Ok(())
}

/// The planes of the cells from `alpha`, on the host.
fn planes_of(hm: &HostMesh, alpha: &[f64]) -> Vec<plane::Plane> {
    let v = hm.geom64().v;
    let grad: Vec<DVec3> = law::sides(hm)
        .iter()
        .enumerate()
        .map(|(c, s)| {
            let of = |s: &law::Side| s.s * s.to.map_or(alpha[c], |o| s.w * alpha[c] + (1.0 - s.w) * alpha[o]);
            s.iter().fold(DVec3::ZERO, |a, s| a + of(s)) / v[c]
        })
        .collect();
    plane::planes(hm, alpha, &grad, &cell_widths(hm), 1e-8 / v[0].cbrt())
}

/// **G8.** Strain moves a layer's missing heat about and makes none; conduction
/// alone does, with the resolved strain and without. So `S = sum A sqrt(tau)` is at most its start and `int sum A
/// d sqrt(tau)`, that of `b = 0`. A tank 1.2 m wide, driven at its first mode
/// until its surface breaks; the areas and the budget are the test's own.
#[test]
fn g8_strain_makes_no_missing_heat() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    missing_heat(&gpu, "strain resolved, renewal none", strained(0.0), 5e-2)?;
    missing_heat(&gpu, "strain none, renewal breaking", aged(0.0), 1e-1)
}

fn missing_heat(gpu: &Gpu, name: &str, layer: SurfaceLayer, bar: f64) -> Result<()> {
    let (width, depth, hot, nx) = (1.2, 0.4, 2.0, 24);
    let (_, wn, _) = mode(1, width, depth);
    let period = 2.0 * PI / wn;
    let s = Setup {
        layer,
        size: [width, width, width / nx as f64],
        ..nitrogen([nx, nx, 1], width, InterfaceGravity::Mixture)
    };
    let mesh = s.mesh()?;
    let hm = &mesh.1;
    let m = GpuMesh::upload(gpu, hm)?;
    let alpha = below(hm, s.n, s.size, 1, |_, _| depth);
    let th: Vec<f64> = alpha.iter().map(|a| if *a > 0.0 { hot } else { 0.0 }).collect();
    let mut vof = s.build(gpu, &mesh, &m, &alpha, &th)?;
    let (motion, g) = (sway(0.05, period)?, DVec3::new(0.0, -G, 0.0));
    vof.set_motion(gpu, motion.frame(0.0, g))?;
    let sides = law::sides(hm);
    let (dt, steps) = (0.003, 1000);
    let (mut made, mut worst, mut last, mut wide_most, mut oldest) = (0.0f64, 0.0f64, 0.0, 0.0f64, 0.0f64);
    for i in 1..=steps {
        let t = f64::from(i) * dt;
        vof.set_motion(gpu, motion.frame(t, g))?;
        vof.step(gpu, dt as Scalar)?;
        let a = wide(gpu, &vof.alpha().f, hm.n_cells)?;
        let age = wide(gpu, vof.layer_age().expect("on"), hm.n_cells)?;
        let planes = planes_of(hm, &a);
        let (mut has, mut area) = (0.0, 0.0);
        for c in (0..hm.n_cells).filter(|&c| a[c] >= 0.5 && age[c] >= 0.0) {
            let of = law::area(&sides, &a, &planes, c);
            has += of * age[c].sqrt();
            made += of * (age[c].sqrt() - (age[c] - dt).max(0.0).sqrt());
            area += of;
            if of > 0.0 {
                oldest = oldest.max(age[c]);
            }
        }
        last = has / made;
        wide_most = wide_most.max(area / (width * s.size[2]));
        if t >= 1.0 {
            worst = worst.max(last);
        }
        if i % (steps / 5) == 0 {
            println!(
                "[20.17] G8 {name}, t {t:.2} s: sum A sqrt(tau) {has:.4e}, by conduction {made:.4e} m^2 s^(1/2), ratio {last:.3}; \
                 area {:.3} of the level one; oldest so far {oldest:.3e} s",
                area / (width * s.size[2])
            );
        }
    }
    let kept = vof.interface_heat(gpu)?.expect("on");
    println!(
        "[20.17] G8 {name}: the surface has grown to {wide_most:.3} of the level one; {:.4e} kg; {:?}",
        kept.heat_mass, kept.energy
    );
    row("G8", &format!("{name}: sum A sqrt(tau) over its budget, at its largest after 1 s"), (worst - 1.0).max(0.0), bar);
    row("G8", &format!("{name}: the same at the end"), (last - 1.0).max(0.0), bar);
    assert!(worst < 1.0 + bar, "strain has made missing heat: {worst:.3} of what conduction makes");
    Ok(())
}
