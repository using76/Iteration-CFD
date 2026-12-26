// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 166 (MON-01) on the module itself, in both builds:
//!
//! * a probe of a linear field is exact to rounding, one on a cell's centre
//!   is the cell's value to the bit, and a point outside the mesh is refused;
//! * the force and moment are the host's own f64 sum over the faces;
//! * the averages of 200 steps are the host's f64 sums, and a run cut in two
//!   by a checkpoint file gives the whole run's bits, rows included;
//! * what cannot be done is refused by name.
//!
//! A machine without a card passes vacuously.
//!
//! No GPL-licensed source was consulted.

use std::path::{Path, PathBuf};

use ofgpu::blockgen::{self, BlockSpec, GradedAxis};
use ofgpu::io::case_json::{parse_jsonc_str, JsonMonitor};
use ofgpu::monitor::{ColumnLaw, HalfColumn, stencils, step_weight, Monitor, MonitorSpec, PressureForm, Program, Traction, View};
use ofgpu::restart::{read_restart, write_restart, RestartData};
use ofgpu::types::to_dvec3;
use ofgpu::{DVec3, Gpu, GpuMesh, GpuScalarField, GpuVectorField, HostMesh, Result, Scalar, Vec3};

const SINGLE: bool = cfg!(feature = "single");

#[allow(clippy::useless_conversion)]
fn w64(x: Scalar) -> f64 {
    x as f64
}

/// The rounding of a value of size about one in this build.
fn ulp(size: f64) -> f64 {
    size * w64(Scalar::EPSILON)
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ofgpu-mon01-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("scratch dir");
    d
}

/// A graded box away from the origin.
fn mesh() -> Result<HostMesh> {
    mesh_of([9, 8, 6])
}

fn mesh_of(n: [usize; 3]) -> Result<HostMesh> {
    let axis = |lo: f64, hi: f64, n, e: f64| GradedAxis {
        lo: lo as Scalar,
        hi: hi as Scalar,
        n,
        expansion: e as Scalar,
        two_sided: false,
    };
    blockgen::build_mesh(&BlockSpec {
        x: axis(2.0, 3.0, n[0], 3.0),
        y: axis(-1.0, -0.2, n[1], 0.5),
        z: axis(0.0, 0.5, n[2], 1.0),
        ..BlockSpec::default()
    })
}

fn spec(text: &str) -> Result<MonitorSpec> {
    let j: JsonMonitor = parse_jsonc_str(text, "test")?;
    Ok(MonitorSpec::from_json(j.probes.as_deref(), j.forces.as_deref(), j.average.as_ref())?.expect("a block"))
}

fn program(out: Option<&Path>) -> Program<'static> {
    Program {
        name: "test",
        steady: false,
        moving_mesh: false,
        frame: "fixed",
        per_density: false,
        full: "p",
        solved: "p",
        cell_only: Vec::new(),
        out: out.map(Path::to_path_buf),
    }
}

/// The fields a step leaves, with the host's copy of them.
struct State {
    u: GpuVectorField,
    p: GpuScalarField,
}

impl State {
    fn new(gpu: &Gpu, m: &GpuMesh) -> Result<Self> {
        Ok(Self { u: GpuVectorField::zeros(gpu, m, "U")?, p: GpuScalarField::zeros(gpu, m, "p")? })
    }

    /// Both fields from two functions of the world position.
    fn set(&mut self, gpu: &Gpu, hm: &HostMesh, u: impl Fn(DVec3) -> DVec3, p: impl Fn(DVec3) -> f64) -> Result<()> {
        let g = hm.geom64();
        let v = |x: DVec3| {
            let q = u(x);
            Vec3::new(q.x as Scalar, q.y as Scalar, q.z as Scalar)
        };
        let at = |c: &[DVec3]| -> Vec<DVec3> { c.iter().map(|&x| hm.origin + x).collect() };
        let (c, b) = (at(&g.c), at(&g.b_cf));
        gpu.write(&mut self.u.f, &c.iter().map(|&x| v(x)).collect::<Vec<_>>())?;
        gpu.write(&mut self.u.bf, &b.iter().map(|&x| v(x)).collect::<Vec<_>>())?;
        gpu.write(&mut self.p.f, &c.iter().map(|&x| p(x) as Scalar).collect::<Vec<_>>())?;
        gpu.write(&mut self.p.bf, &b.iter().map(|&x| p(x) as Scalar).collect::<Vec<_>>())?;
        Ok(())
    }

    fn view(&self) -> View<'_> {
        View {
            u: &self.u,
            scalars: vec![("p", &self.p)],
            traction: Traction {
                p: Some(&self.p.bf),
                full: PressureForm::plain(),
                solved: PressureForm::plain(),
                column: None,
                rho: None,
                mu: None,
                mu0: 0.0,
                kinematic: false,
                nut: None,
            },
        }
    }
}

/// The table of a file: its column names and its rows, an empty cell NaN.
fn table(path: &Path) -> (Vec<String>, Vec<Vec<f64>>) {
    let text = std::fs::read_to_string(path).expect("the file");
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let names = lines.next().expect("names").split(',').map(String::from).collect();
    let rows = lines.map(|l| l.split(',').map(|w| w.parse().unwrap_or(f64::NAN)).collect()).collect();
    (names, rows)
}

#[test]
fn a_linear_field_is_exact_and_a_centre_is_the_cell() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let hm = mesh()?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    let dir = scratch("probe");
    let centre = hm.origin + hm.geom64().c[200];
    let s = spec(&format!(
        r#"{{ "probes": [
            {{ "name": "a", "point": [2.31, -0.77, 0.21], "fields": ["U", "p"] }},
            {{ "name": "corner", "point": [2.001, -0.999, 0.001], "fields": ["p"], "interval": 2 }},
            {{ "name": "c", "point": [{:?}, {:?}, {:?}], "fields": ["U", "p"] }} ] }}"#,
        centre.x, centre.y, centre.z
    ))?;
    let lin = |x: DVec3| 3.0 + 2.0 * x.x - 1.5 * x.y + 0.25 * x.z;
    let vec = |x: DVec3| DVec3::new(lin(x), 1.0 - x.y, x.x + 4.0 * x.z);
    let mut st = State::new(&gpu, &m)?;
    st.set(&gpu, &hm, vec, lin)?;
    let mut mon = Monitor::new(&gpu, &hm, Some(&s), &program(Some(&dir)), &st.view(), None)?.expect("on");
    // More steps than one block holds, so the copies on their way are tested.
    for k in 1..=150 {
        mon.step(&gpu, &m, k as f64, 1.0, &st.view())?;
    }
    drop(mon);
    let (names, rows) = table(&dir.join("probes.csv"));
    assert_eq!(names, ["t", "Ux_a", "Uy_a", "Uz_a", "p_a", "p_corner", "Ux_c", "Uy_c", "Uz_c", "p_c"]);
    assert_eq!(rows.len(), 150);
    let a = DVec3::new(2.31, -0.77, 0.21);
    let want = [vec(a).x, vec(a).y, vec(a).z, lin(a)];
    let mut worst = 0.0f64;
    for (k, r) in rows.iter().enumerate() {
        assert_eq!(r[0], (k + 1) as f64);
        for (x, w) in r[1..5].iter().zip(want) {
            worst = worst.max((x - w).abs());
        }
        // Every second step; the corner cell reads three boundary faces.
        if k % 2 == 1 {
            worst = worst.max((r[5] - lin(DVec3::new(2.001, -0.999, 0.001))).abs());
        } else {
            assert!(r[5].is_nan(), "a probe that is not due leaves its column empty");
        }
    }
    println!("GATE probe-linear: worst error {worst:.3e} against {:.3e}", ulp(40.0));
    assert!(worst <= ulp(40.0), "{worst:e}");
    let (u, p) = (gpu.download(&st.u.f)?[200], gpu.download(&st.p.f)?[200]);
    let r = &rows[0];
    for (x, w) in r[6..10].iter().zip([u.x, u.y, u.z, p]) {
        assert_eq!(x.to_bits(), w64(w).to_bits(), "a probe on a centre is the cell's value");
    }
    println!("GATE probe-centre: 4 values equal the cell's to the bit");
    Ok(())
}

#[test]
fn a_point_outside_the_mesh_is_refused_with_the_box() -> Result<()> {
    let hm = mesh()?;
    let e = stencils(&hm, &[("far", DVec3::new(9.0, -0.5, 0.1))]).unwrap_err().to_string();
    for word in ["output.probes", "far", "(9 -0.5 0.1)", "outside the box", "166.2"] {
        assert!(e.contains(word), "{word}: {e}");
    }
    Ok(())
}

/// The numbers the card is held to are the host's own (166.4)-(166.6), the half column of
/// `pressure: "full"` among them. One block of threads, and the four that 9600 faces take.
#[test]
fn the_force_is_the_hosts_sum() -> Result<()> {
    force_against_host([9, 8, 6], ColumnLaw::Ratio { t_ref: 293.15, t_min: 1.0 })?;
    force_against_host([72, 60, 50], ColumnLaw::Linear { v_ref: 293.15, beta: 0.002 })
}

fn force_against_host(n: [usize; 3], law: ColumnLaw) -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let hm = mesh_of(n)?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    let dir = scratch("force");
    let names: Vec<&str> = hm.patches.iter().map(|p| p.name.as_str()).collect();
    let walls: Vec<&str> =
        hm.patches.iter().filter(|p| p.kind != ofgpu::PatchKind::Empty).map(|p| p.name.as_str()).take(3).collect();
    assert_eq!(walls.len(), 3, "{names:?}");
    let s = spec(&format!(
        r#"{{ "forces": [ {{ "name": "w", "patches": {walls:?}, "centre": [0.5, 1.0, -2.0],
             "reference": {{ "U": 2.0, "area": 0.5, "length": 0.25, "rho": 3.0, "drag": [2, 0, 0], "lift": [0, 1, 0] }} }} ] }}"#
    ))?;
    let mut st = State::new(&gpu, &m)?;
    st.set(
        &gpu,
        &hm,
        |x| DVec3::new((3.0 * x.y).sin(), x.x * x.z, (x.x + x.y).cos()),
        |x| 5.0 + (2.0 * x.x).sin() * x.y,
    )?;
    let nb = hm.n_boundary_faces;
    let ramp = |a: f64, b: f64| -> Vec<Scalar> { (0..nb).map(|i| (a + b * i as f64 / nb as f64) as Scalar).collect() };
    let (rho, mu, nut) = (ramp(1.0, 0.7), ramp(0.1, 0.05), ramp(0.0, 0.4));
    let (d_rho, d_mu, d_nut) = (gpu.upload(&rho)?, gpu.upload(&mu)?, gpu.upload(&nut)?);
    let gvec = DVec3::new(0.3, -9.81, 0.1);
    let form = PressureForm { times_rho: true, scale: 7.0, p0: 0.4, h: gvec, q: gvec * 0.5 };
    // The cell's half column, on every other face: the rest fix their p.
    let fixed: Vec<Scalar> = (0..nb).map(|i| (i % 2) as Scalar).collect();
    gpu.write(&mut st.p.fr, &fixed)?;
    let warm: Vec<Scalar> = (0..hm.n_cells).map(|c| (300.0 + 200.0 * c as f64 / hm.n_cells as f64) as Scalar).collect();
    let d_warm = gpu.upload(&warm)?;
    let mut v = st.view();
    v.traction = Traction {
        full: form,
        column: Some(HalfColumn { g: gvec, of: &d_warm, law, p: &st.p }),
        rho: Some(&d_rho),
        mu: Some(&d_mu),
        kinematic: true,
        nut: Some(&d_nut),
        ..v.traction
    };
    let mut mon = Monitor::new(&gpu, &hm, Some(&s), &program(Some(&dir)), &v, None)?.expect("on");
    mon.step(&gpu, &m, 0.1, 0.1, &v)?;
    drop(mon);

    let (u, ub, p) = (gpu.download(&st.u.f)?, gpu.download(&st.u.bf)?, gpu.download(&st.p.bf)?);
    let about = DVec3::new(0.5, 1.0, -2.0) - hm.origin;
    let (mut f, mut mo, mut fv, mut mv) = (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO, DVec3::ZERO);
    for patch in hm.patches.iter().filter(|p| walls.contains(&p.name.as_str())) {
        for i in patch.start..patch.start + patch.size {
            let (sf, x) = (to_dvec3(hm.b_sf[i]), to_dvec3(hm.b_cf[i]));
            let (area, r) = (sf.mag(), x - about);
            let n = sf / area;
            let cell = hm.b_face_cells[i] as usize;
            let b = match law {
                ColumnLaw::Ratio { t_ref, .. } => gvec * (t_ref / w64(warm[cell]) - 1.0),
                ColumnLaw::Linear { v_ref, beta } => gvec * (-beta * (w64(warm[cell]) - v_ref)),
            };
            let half = if i % 2 == 0 { b.dot(x - to_dvec3(hm.c[cell])) } else { 0.0 };
            let pe = w64(rho[i]) * (w64(p[i]) + half + 0.4 + gvec.dot(x)) + w64(rho[i]) * (gvec * 0.5).dot(x);
            let du = to_dvec3(u[hm.b_face_cells[i] as usize]) - to_dvec3(ub[i]);
            let visc = w64(rho[i]) * (w64(mu[i]) + w64(nut[i]));
            let tau = (du - n * du.dot(n)) * (visc * area * w64(hm.b_delta_coeffs[i]));
            f += sf * pe + tau;
            fv += tau;
            mo += r.cross(sf * pe + tau);
            mv += r.cross(tau);
        }
    }
    let q = 0.5 * 3.0 * 4.0 * 0.5;
    let mut want: Vec<f64> = [f, mo, fv, mv].iter().flat_map(|v| [v.x, v.y, v.z]).collect();
    want.extend([f.x / q, f.y / q, mo.z / (q * 0.25)]);
    let (names, rows) = table(&dir.join("forces.csv"));
    assert_eq!(names[1], "Fx_w");
    assert_eq!(names[7], "frictionFx_w");
    assert_eq!(&names[13..], ["Cd_w", "Cl_w", "Cm_w"]);
    let scale = f.mag().max(mo.mag());
    let worst = rows[0][1..].iter().zip(&want).map(|(a, b)| (a - b).abs() / scale).fold(0.0, f64::max);
    println!("GATE force-host: {} faces, worst {worst:.3e} of |F|, |M|", hm.n_boundary_faces);
    assert!(worst < 1e-13, "{worst:e}: {:?} {want:?}", rows[0]);
    Ok(())
}

const AVERAGE: &str = r#"{ "average": { "from": 0.35, "fields": ["U", "p"], "variance": true },
    "probes": [ { "name": "a", "point": [2.31, -0.77, 0.21], "fields": ["U"], "interval": 3 } ] }"#;

/// Step `k`'s length and the pulsating state at its end.
fn pulse(k: usize) -> f64 {
    0.01 * (1.0 + 0.3 * ((k * 7 % 11) as f64) / 11.0)
}

fn pulsate(gpu: &Gpu, hm: &HostMesh, st: &mut State, t: f64) -> Result<()> {
    let s = (9.0 * t).sin();
    st.set(
        gpu,
        hm,
        |x| DVec3::new(1.0 + 0.4 * s * x.y, 0.2 * s * s + x.x, (11.0 * t).cos() * x.z),
        |x| 101325.0 * f64::from(u8::from(!SINGLE)) + 3.0 * s * x.x,
    )
}

/// The average's own arrays in f64, by name, from a checkpoint's fields.
fn state(mon: &mut Monitor, gpu: &Gpu, hm: &HostMesh) -> Result<Vec<(String, Vec<f64>)>> {
    Ok(mon
        .restart_fields(gpu, hm)?
        .into_iter()
        .map(|f| (f.name, f.internal.into_iter().chain(f.boundary).collect()))
        .collect())
}

#[test]
fn the_averages_are_the_hosts_sums_and_a_cut_run_is_the_whole() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let hm = mesh()?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    let s = spec(AVERAGE)?;
    let mut st = State::new(&gpu, &m)?;
    pulsate(&gpu, &hm, &mut st, 0.0)?;
    let (whole, cut) = (scratch("whole"), scratch("cut"));
    let (nc, nb) = (hm.n_cells, hm.n_boundary_faces);

    // The whole run, with the host's sums of w, w x and w x x.
    let mut mon = Monitor::new(&gpu, &hm, Some(&s), &program(Some(&whole)), &st.view(), None)?.expect("on");
    let mut t = 0.0;
    let mut all: Vec<(f64, Vec<[f64; 4]>)> = Vec::new();
    for k in 0..200 {
        let dt = pulse(k);
        t += dt;
        pulsate(&gpu, &hm, &mut st, t)?;
        mon.step(&gpu, &m, t, dt, &st.view())?;
        let w = step_weight(t, dt, 0.35);
        if w > 0.0 {
            let (u, p) = (gpu.download(&st.u.f)?, gpu.download(&st.p.f)?);
            let (ub, pb) = (gpu.download(&st.u.bf)?, gpu.download(&st.p.bf)?);
            let of = |u: &[Vec3], p: &[Scalar]| -> Vec<[f64; 4]> {
                u.iter().zip(p).map(|(u, p)| [w64(u.x), w64(u.y), w64(u.z), w64(*p)]).collect()
            };
            let mut x = of(&u[..nc], &p[..nc]);
            x.extend(of(&ub[..nb], &pb[..nb]));
            all.push((w, x));
        }
    }
    let total: f64 = all.iter().map(|(w, _)| w).sum();
    let n = nc + nb;
    let mut mean = vec![[0.0f64; 4]; n];
    for (w, x) in &all {
        for (m, x) in mean.iter_mut().zip(x) {
            for (m, x) in m.iter_mut().zip(x) {
                *m += w * x / total;
            }
        }
    }
    let mut cov = vec![[0.0f64; 7]; n];
    for (w, x) in &all {
        for ((c, m), x) in cov.iter_mut().zip(&mean).zip(x) {
            let d: Vec<f64> = x.iter().zip(m).map(|(x, m)| x - m).collect();
            let pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2), (3, 3)];
            for (c, (i, j)) in c.iter_mut().zip(pairs) {
                *c += w * d[i] * d[j] / total;
            }
        }
    }
    let got = state(&mut mon, &gpu, &hm)?;
    drop(mon);
    let find = |name: &str| &got.iter().find(|(n, _)| n == &format!("average {name}")).expect(name).1;
    let (mut em, mut ev) = (0.0f64, 0.0f64);
    for (c, name) in ["UMean_x", "UMean_y", "UMean_z", "pMean"].iter().enumerate() {
        for (a, b) in find(name).iter().zip(&mean) {
            em = em.max((a - b[c]).abs() / b[c].abs().max(1.0));
        }
    }
    for (c, name) in ["UVar_xx", "UVar_yy", "UVar_zz", "UVar_xy", "UVar_xz", "UVar_yz", "pVar"].iter().enumerate() {
        for (a, b) in find(name).iter().zip(&cov) {
            ev = ev.max((a - b[c]).abs());
        }
    }
    println!("GATE average-host: mean {em:.3e} relative, variance {ev:.3e} (weight {total})");
    // The state is f64 in both builds; p about 1e5 in the f64 one costs the
    // variance 1e5 eps of its size.
    assert!(em < 1e-13 && ev < 1e-9, "{em:e} {ev:e}");

    // The same run cut after step 111 by a checkpoint file.
    let file = cut.join("restart.mcr");
    let mut t = 0.0;
    let mut mon = Monitor::new(&gpu, &hm, Some(&s), &program(Some(&cut)), &st.view(), None)?.expect("on");
    for k in 0..200 {
        let dt = pulse(k);
        t += dt;
        pulsate(&gpu, &hm, &mut st, t)?;
        mon.step(&gpu, &m, t, dt, &st.view())?;
        if k == 110 {
            let data = RestartData {
                mesh_hash: 1,
                time: t,
                p0: 0.0,
                dp0dt: 0.0,
                n_cells: nc as u64,
                n_internal: hm.n_internal_faces as u64,
                n_boundary: nb as u64,
                fields: mon.restart_fields(&gpu, &hm)?,
            };
            write_restart(&file, &data)?;
            // Two steps too many, which the resumed file must drop.
            mon.step(&gpu, &m, t + 0.01, 0.01, &st.view())?;
            mon.step(&gpu, &m, t + 0.02, 0.01, &st.view())?;
            drop(mon);
            let rd = read_restart(&file, 1)?;
            mon = Monitor::new(&gpu, &hm, Some(&s), &program(Some(&cut)), &st.view(), Some(&rd))?.expect("on");
        }
    }
    let again = state(&mut mon, &gpu, &hm)?;
    drop(mon);
    assert_eq!(got.len(), again.len());
    for ((name, a), (_, b)) in got.iter().zip(&again) {
        assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()), "{name} differs after a restart");
    }
    let read = |d: &Path| std::fs::read_to_string(d.join("probes.csv")).expect("probes.csv");
    assert_eq!(read(&whole), read(&cut), "a restart repeats or loses no row");
    println!("GATE average-restart: {} arrays and probes.csv equal the whole run's to the bit", got.len());
    Ok(())
}

#[test]
fn what_cannot_be_done_is_refused_by_name() -> Result<()> {
    let bad = |text: &str, words: &[&str]| {
        let e = spec(text).unwrap_err().to_string();
        for w in words {
            assert!(e.contains(w), "{w}: {e}");
        }
    };
    bad(r#"{ "probes": [{ "name": "a b", "point": [0,0,0], "fields": ["U"] }] }"#, &["output.probes", "a b"]);
    bad(r#"{ "probes": [{ "name": "a", "point": [0,0], "fields": ["U"] }] }"#, &["probes.a.point"]);
    bad(r#"{ "probes": [{ "name": "a", "point": [0,0,0], "fields": [] }] }"#, &["probes.a", "fields"]);
    bad(r#"{ "probes": [{ "name": "a", "point": [0,0,0], "fields": ["U"], "interval": 0 }] }"#, &["interval"]);
    bad(r#"{ "forces": [{ "name": "a", "patches": ["w"], "about": [0,0,0], "pressure": "x" }] }"#, &["full, solved"]);
    bad(r#"{ "average": { "fields": ["U", "U"] } }"#, &["average", "twice"]);
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let hm = mesh()?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    let st = State::new(&gpu, &m)?;
    let open = |text: &str, p: Program<'_>| {
        let s = spec(text).expect("a sound block");
        match Monitor::new(&gpu, &hm, Some(&s), &p, &st.view(), None) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("accepted: {text}"),
        }
    };
    let dir = scratch("refused");
    let avg = r#"{ "average": { "fields": ["U"] } }"#;
    let e = open(avg, Program { steady: true, ..program(Some(&dir)) });
    assert!(e.contains("output.average") && e.contains("steady"), "{e}");
    let e = open(avg, Program { moving_mesh: true, ..program(Some(&dir)) });
    assert!(e.contains("output.average") && e.contains("moves"), "{e}");
    let e = open(r#"{ "average": { "fields": ["q"] } }"#, program(Some(&dir)));
    assert!(e.contains("output.average.fields") && e.contains("U, p"), "{e}");
    let e = open(r#"{ "forces": [{ "name": "a", "patches": ["none"], "about": [0,0,0] }] }"#, program(Some(&dir)));
    assert!(e.contains("output.forces.a.patches") && e.contains("none"), "{e}");
    Ok(())
}

/// What the monitor alone takes at 1.06 million cells: the least of twenty
/// batches of 64 steps, each waited for, so a shared card's other work is out
/// of it. Printed, not gated: the share of a step depends on the solver.
#[test]
#[ignore = "a timing; run it with --ignored --nocapture"]
fn what_a_step_of_the_monitor_costs_at_a_million_cells() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let axis = |n| GradedAxis { lo: 0.0, hi: 1.0, n, expansion: 1.0, two_sided: false };
    let hm = blockgen::build_mesh(&BlockSpec { x: axis(102), y: axis(102), z: axis(102), ..BlockSpec::default() })?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    let mut st = State::new(&gpu, &m)?;
    pulsate(&gpu, &hm, &mut st, 0.3)?;
    let walls = hm.patches.iter().filter(|p| p.kind != ofgpu::PatchKind::Empty);
    let walls: Vec<String> = walls.map(|p| format!("\"{}\"", p.name)).collect();
    let probes: Vec<String> = (0..10)
        .map(|k| format!(r#"{{ "name": "p{k}", "point": [{}, 0.43, 0.57], "fields": ["U", "p"] }}"#, 0.05 + 0.09 * k as f64))
        .collect();
    let rows = format!(
        r#"{{ "probes": [ {} ], "forces": [ {{ "name": "walls", "patches": [{}], "about": [0, 0, 0] }} ] }}"#,
        probes.join(", "),
        walls.join(", ")
    );
    let average = r#"{ "average": { "from": 0, "fields": ["U", "p"], "variance": true } }"#;
    for (what, text) in [("10 probes and 1 force", rows.as_str()), ("averages of U and p with variance", average)] {
        let s = spec(text)?;
        let mut mon = Monitor::new(&gpu, &hm, Some(&s), &program(Some(&scratch("cost"))), &st.view(), None)?.expect("on");
        let (mut least, mut t) = (f64::INFINITY, 0.0);
        for _ in 0..20 {
            gpu.sync()?;
            let t0 = std::time::Instant::now();
            for _ in 0..64 {
                t += 0.01;
                mon.step(&gpu, &m, t, 0.01, &st.view())?;
            }
            gpu.sync()?;
            least = least.min(t0.elapsed().as_secs_f64() * 1e3 / 64.0);
        }
        eprintln!("cost  {what}, {} cells: {least:.4} ms a step", hm.n_cells);
    }
    Ok(())
}
