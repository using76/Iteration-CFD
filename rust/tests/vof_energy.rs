// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 20.7 (T20-VOF-04) - the energy equation in the VOF mixture,
//! through the public API, in BOTH builds. Two gates on a 1-D column with a
//! fixed interface (`U = 0`, `g = 0`, `sigma = 0`, so the energy equation is
//! pure conduction across two phases):
//!
//! * Gate A - steady two-layer conduction against the series resistance of
//!   this exact assembly (cell mixtures, the linear face conductivity of
//!   SPEC-LIT 20.7, half-cell `fixedValue` faces), laminar and with a
//!   uniform eddy viscosity through `Vof::step_with_nut`
//!   (`kth = kappa + rho cp nu_t / Prt`);
//! * Gate B - two media brought into contact, against the erf solution of
//!   the composite infinite solid (Carslaw & Jaeger, ch. II) and its
//!   effusivity-weighted interface temperature, with the sealed column's
//!   `sum rho_cp T V` held to round-off.
//!
//! Row classes (docs/17 §5.1): R rows at `roundoff_tol` (class R, D-F32-1),
//! printed MISSED under `single` and asserted in f64; P rows at the same
//! tolerance in both builds. `erf` is Abramowitz & Stegun 7.1.26 (test only,
//! |error| < 1.5e-7). A machine without a card passes vacuously, the
//! convention of `tests/bc_buoyant_pressure.rs`.
//!
//! No GPL-licensed source was consulted.

use ofgpu::blockgen::{self, BlockSpec, GradedAxis};
use ofgpu::field_setup::{setup_scalar_field_with, setup_vector_field_with, BcInputs};
use ofgpu::io::case::SolverControls;
use ofgpu::io::fields::{PatchFieldSpec, RawScalarField, RawVectorField};
use ofgpu::vof::{Vof, VofControls, VofProperties, VofThermal};
use ofgpu::{fv, BcKind, Gpu, GpuMesh, HostMesh, Result, Scalar, Vec3};

/// Class R (docs/17 §5.1, D-F32-1): `t` in the f64 build; under `single`
/// `max(t, min(t*2^29, 1e-5))`.
const fn roundoff_tol(t: f64) -> f64 {
    if cfg!(feature = "single") {
        let scaled = t * 536870912.0;
        let capped = if scaled < 1e-5 { scaled } else { 1e-5 };
        if t > capped { t } else { capped }
    } else {
        t
    }
}

/// The build's `Scalar` widened to f64.
#[allow(clippy::useless_conversion)]
fn w64(x: Scalar) -> f64 {
    x as f64
}

/// The linear solves at round-off: 1e-14, relTol 0, maxIter 500. Under
/// `single` 1e-6 in at most 100 sweeps - an input control, not a gate
/// tolerance (SPEC-LIT 141.9's raw float floor; the tolerance of
/// `distflow::cavity_controls`, the cap of `dvd_controls`, as
/// `tests/vof_ras.rs` sets it).
fn tight() -> SolverControls {
    SolverControls {
        tolerance: if cfg!(feature = "single") { 1e-6 } else { 1e-14 },
        rel_tol: 0.0,
        max_iter: if cfg!(feature = "single") { 100 } else { 500 },
        check_interval: 1,
        ..SolverControls::default()
    }
}

/// A uniform block, every patch typed by the caller.
fn box_spec(n: [usize; 3], lo: [Scalar; 3], hi: [Scalar; 3], types: [&str; 6]) -> BlockSpec {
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
        patch_type: types.map(String::from),
        cyclic: Vec::new(),
    }
}

/// A patch entry carrying nothing but its type.
fn ps(ty: &str) -> PatchFieldSpec {
    PatchFieldSpec {
        type_name: ty.into(),
        ..Default::default()
    }
}

/// A `fixedValue` patch entry with a uniform value.
fn fixed_value(v: Scalar) -> PatchFieldSpec {
    let mut s = ps("fixedValue");
    s.value = vec![v];
    s
}

/// A raw scalar field: the given patch entries and one value per cell.
fn raw_scalar(name: &str, boundary: Vec<(&str, PatchFieldSpec)>, internal: Vec<Scalar>) -> RawScalarField {
    let mut raw = RawScalarField {
        name: name.into(),
        ..Default::default()
    };
    for (p, s) in boundary {
        raw.boundary.insert(p.into(), s);
    }
    raw.internal = internal;
    raw
}

/// A raw vector field named U, one uniform internal value.
fn raw_u(boundary: Vec<(&str, PatchFieldSpec)>, internal: Vec3) -> RawVectorField {
    let mut raw = RawVectorField {
        name: "U".into(),
        ..Default::default()
    };
    for (p, s) in boundary {
        raw.boundary.insert(p.into(), s);
    }
    raw.internal = vec![internal];
    raw
}

/// Abramowitz & Stegun 7.1.26, `|error| < 1.5e-7`, extended to `x < 0` by
/// oddness (as `energy.rs`'s tests use it).
fn erf(x: f64) -> f64 {
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    s * (1.0 - poly * (-x * x).exp())
}

const RHO1: Scalar = 1000.0;
const RHO2: Scalar = 900.0;

/// Water against a light oil; upwind convection (nothing flows here).
fn thermal() -> VofThermal {
    VofThermal {
        cp1: 4180.0,
        cp2: 1900.0,
        kappa1: 0.6,
        kappa2: 0.15,
        prt: 0.85,
        sn_grad: fv::SnGradScheme::Uncorrected,
        t_solver: tight(),
        ..VofThermal::default()
    }
}

/// What one run of the 1-D column leaves: cell centres and `T` by column
/// index, `sum rho_cp T V` after `initialise` and at the end, the scale
/// `50 sum rho_cp V`, and `max |U|`.
struct Column {
    xc: Vec<f64>,
    t: Vec<f64>,
    e0: f64,
    e_end: f64,
    s: f64,
    umax: f64,
}

/// `sum_c rho_cp,c T_c V_c` and `sum_c rho_cp,c V_c`, downloaded and summed
/// in f64.
fn heat(gpu: &Gpu, vof: &Vof<'_>, hm: &HostMesh) -> Result<(f64, f64)> {
    let rc = gpu.download(&vof.rho_cp().expect("the energy equation is on").f)?;
    let t = gpu.download(&vof.temperature().expect("the energy equation is on").f)?;
    let (mut e, mut s) = (0.0, 0.0);
    for c in 0..hm.n_cells {
        e += w64(rc[c]) * w64(t[c]) * w64(hm.v[c]);
        s += w64(rc[c]) * w64(hm.v[c]);
    }
    Ok((e, s))
}

/// One run of the column: `n` cells over `[0, l]`, phase 1 where `x_c < x_i`,
/// `T` from `t_init(x_c)`, the two walls `fixedValue` at `walls` or
/// `zeroGradient` (`None`), stepped `steps` times at `dt` by `Vof::step`, or
/// by `Vof::step_with_nut` with a uniform `nu_t` when `nut` is given. A setup
/// error is `Err`; an error raised while stepping is `Ok(Err(text))`.
#[allow(clippy::too_many_arguments)]
fn column(
    gpu: &Gpu,
    n: usize,
    l: Scalar,
    x_i: f64,
    t_init: &dyn Fn(f64) -> Scalar,
    walls: Option<(Scalar, Scalar)>,
    nut: Option<Scalar>,
    dt: Scalar,
    steps: usize,
) -> Result<std::result::Result<Column, String>> {
    let h = l / n as Scalar;
    let hm = blockgen::build_mesh(&box_spec(
        [n, 1, 1],
        [0.0, 0.0, 0.0],
        [l, h, h],
        ["wall", "wall", "empty", "empty", "empty", "empty"],
    ))?;
    let m = GpuMesh::upload(gpu, &hm)?;
    let props = VofProperties { rho1: RHO1, rho2: RHO2, mu1: 1e-3, mu2: 0.05, sigma: 0.0, g: Vec3::ZERO, c_alpha: 1.0 };
    let ctrl = VofControls {
        n_correctors: 2,
        u_solver: tight(),
        p_solver: tight(),
        sn_grad: fv::SnGradScheme::Uncorrected,
        ..VofControls::default()
    };
    let mut vof = Vof::new(gpu, &hm, &m, props, ctrl)?;
    vof.enable_energy(gpu, thermal())?;

    let names = ["xMin", "xMax", "yMin", "yMax", "zMin", "zMax"];
    let each = |wall: PatchFieldSpec, other: &str| -> Vec<(&str, PatchFieldSpec)> {
        names.iter().enumerate().map(|(i, p)| (*p, if i < 2 { wall.clone() } else { ps(other) })).collect()
    };
    let xs: Vec<f64> = hm.c.iter().map(|c| w64(c.x)).collect();
    let a: Vec<Scalar> = xs.iter().map(|&x| if x < x_i { 1.0 } else { 0.0 }).collect();
    let raw_alpha = raw_scalar("alpha", each(ps("zeroGradient"), "empty"), a);
    setup_scalar_field_with(gpu, vof.alpha_mut(), &raw_alpha, &hm, BcInputs::default())?;
    setup_vector_field_with(gpu, vof.u_mut(), &raw_u(each(ps("noSlip"), "empty"), Vec3::ZERO), &hm, BcInputs::default())?;
    let raw_p = raw_scalar("p_rgh", each(ps("zeroGradient"), "empty"), vec![0.0; hm.n_cells]);
    setup_scalar_field_with(gpu, vof.p_rgh_mut(), &raw_p, &hm, BcInputs::default())?;
    let mut t_b = each(ps("zeroGradient"), "empty");
    if let Some((th, tc)) = walls {
        t_b[0].1 = fixed_value(th);
        t_b[1].1 = fixed_value(tc);
    }
    let raw_t = raw_scalar("T", t_b, xs.iter().map(|&x| t_init(x)).collect());
    setup_scalar_field_with(gpu, vof.temperature_mut().expect("enable_energy allocates T"), &raw_t, &hm, BcInputs::default())?;
    vof.initialise_flux_from_velocity(gpu)?;
    vof.initialise(gpu)?;
    let (e0, s) = heat(gpu, &vof, &hm)?;

    // `nu_t` uniform on cells and boundary faces, `calculated`: the pattern
    // of `laminar_nut` in `tests/vof_ras.rs`, with a value.
    let nut_f = match nut {
        None => None,
        Some(v) => {
            let mut f = ofgpu::GpuScalarField::zeros(gpu, &m, "nut")?;
            let (nf, nb) = (f.f.len(), f.bf.len());
            gpu.write(&mut f.f, &vec![v; nf])?;
            gpu.write(&mut f.bf, &vec![v; nb])?;
            gpu.write(&mut f.bc_kind, &vec![BcKind::Calculated as i32; hm.n_boundary_faces])?;
            Some(f)
        }
    };
    for k in 0..steps {
        let r = match &nut_f {
            None => vof.step(gpu, dt),
            Some(f) => vof.step_with_nut(gpu, dt, f),
        };
        if let Err(e) = r {
            return Ok(Err(format!("step {} of {steps}: {e}", k + 1)));
        }
    }
    let (e_end, _) = heat(gpu, &vof, &hm)?;
    let t = gpu.download(&vof.temperature().expect("on").f)?;
    let u = gpu.download(&vof.u().f)?;
    let umax = (0..hm.n_cells).fold(0.0_f64, |a, c| a.max(w64(u[c].mag())));

    // By column index j = floor(x_c / h), whatever order the mesh numbers its
    // cells in.
    let hf = w64(h);
    let mut tj = vec![f64::NAN; n];
    let mut xj = vec![f64::NAN; n];
    for c in 0..hm.n_cells {
        let j = (xs[c] / hf).floor() as usize;
        tj[j] = w64(t[c]);
        xj[j] = xs[c];
    }
    assert!(tj.iter().all(|v| v.is_finite()), "a column index was not filled, or T is non-finite");
    Ok(Ok(Column { xc: xj, t: tj, e0, e_end, s: 50.0 * s, umax }))
}

/// `[20.7] <gate> <row>: <value> (tol <tol>)`.
fn row(gate: &str, name: &str, v: f64, tol: f64) {
    println!("[20.7] {gate} {name}: {v:.4e} (tol {tol:e})");
}

/// An R row: f64 asserts; `single` prints MISSED with `cause` and goes on.
fn r_row(gate: &str, name: &str, v: f64, tol: f64, cause: &str) {
    row(gate, name, v, tol);
    if v <= tol {
        return;
    }
    if cfg!(feature = "single") {
        println!("[20.7] MISSED: {gate} {name} single build: {v:e} > {tol:e}; cause: {cause}");
    } else {
        panic!("{gate} {name}: {v:e} > {tol:e}");
    }
}

/// A step that returned an error: under `single` printed MISSED (the test
/// then returns `Ok`), in f64 a failure.
fn stopped(gate: &str, e: &str) -> bool {
    if cfg!(feature = "single") {
        println!("[20.7] MISSED: {gate} single build: {e}");
        true
    } else {
        panic!("{gate}: {e}");
    }
}

/// The discrete steady solution of this assembly: `n1` cells of
/// conductivity `k1`, then `n2` of `k2`, `fixedValue` `th` and `tc` half a
/// cell beyond the end cells, the interface face at `(k1 + k2)/2` (SPEC-LIT
/// 20.7's linear face value). Every face conductance is in series:
/// `R_d = (n1 - 1/2) h/k1 + 2h/(k1 + k2) + (n2 - 1/2) h/k2`. `T_j` does not
/// depend on `h`, which only scales `R_d` and `q` together.
fn series(k1: f64, k2: f64, n1: usize, n2: usize, th: f64, tc: f64) -> Vec<f64> {
    let r_d = (n1 as f64 - 0.5) / k1 + 2.0 / (k1 + k2) + (n2 as f64 - 0.5) / k2;
    let q = (th - tc) / r_d;
    let n = n1 + n2;
    (0..n)
        .map(|j| {
            if j < n1 {
                th - q * (j as f64 + 0.5) / k1
            } else {
                tc + q * ((n - 1 - j) as f64 + 0.5) / k2
            }
        })
        .collect()
}

/// `max_j |a_j - b_j| / 50`.
fn worst_over_50(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs())) / 50.0
}

/// Gate A's column: 40 cells over 0.02 m, the interface at 0.012 (24 cells of
/// phase 1, 16 of phase 2 - unequal, because with equal layers the
/// flux-consistent interface value equals the exact one whatever the flux),
/// `T` 350 K and 300 K on the walls, twelve steps of 1e5 s.
fn gate_a(gpu: &Gpu, nut: Option<Scalar>) -> Result<std::result::Result<(Column, usize), String>> {
    let x_i = 0.012;
    Ok(column(gpu, 40, 0.02, x_i, &|_| 300.0, Some((350.0, 300.0)), nut, 1e5, 12)?.map(|c| {
        let n1 = c.xc.iter().filter(|&&x| x < x_i).count();
        (c, n1)
    }))
}

/// **Gate A, laminar.** Steady two-layer conduction against the discrete
/// series resistance (A1, class R) and the continuous interface temperature
/// (A2, class P); the heat-flux excess of the linear interface face is
/// printed.
#[test]
fn steady_two_layer_conduction_matches_the_series_resistance() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (col, n1) = match gate_a(&gpu, None)? {
        Ok(c) => c,
        Err(e) => {
            stopped("Gate A", &e);
            return Ok(());
        }
    };
    let p = thermal();
    let (k1, k2) = (w64(p.kappa1), w64(p.kappa2));
    let (th, tc) = (350.0, 300.0);
    let n = col.t.len();
    let n2 = n - n1;
    println!("[20.7] Gate A max|U|: {:.4e} m/s ({n1} + {n2} cells)", col.umax);

    let key = series(k1, k2, n1, n2, th, tc);
    let a1 = worst_over_50(&col.t, &key);
    r_row("Gate A", "A1", a1, roundoff_tol(1e-9), "not isolated (under single the solves run at 1e-6 in at most 100 sweeps, in f32)");

    let h = col.xc[1] - col.xc[0];
    let (l1, l2) = (n1 as f64 * h, n2 as f64 * h);
    let t_i = (k1 * th / l1 + k2 * tc / l2) / (k1 / l1 + k2 / l2);
    let t_num = (k1 * col.t[n1 - 1] + k2 * col.t[n1]) / (k1 + k2);
    println!("[20.7] Gate A T_i,num {t_num:.4} K, T_i {t_i:.4} K");
    let a2 = (t_num - t_i).abs();
    row("Gate A", "A2", a2, 0.5);
    assert!(a2 <= 0.5, "Gate A A2: |T_i,num - T_i| = {a2:e} K > 0.5 K");

    let q_num = k1 * (th - col.t[0]) / (h / 2.0);
    let q_c = (th - tc) / (l1 / k1 + l2 / k2);
    println!("[20.7] Gate A q_num/q_c - 1: {:.4e} (the interface face's (k1 + k2)/2 against the series value)", q_num / q_c - 1.0);
    Ok(())
}

/// **Gate A, with a uniform eddy viscosity.** `Vof::step_with_nut` with
/// `nu_t = 1e-6` everywhere: the key is the same series resistance with
/// `k_i' = kappa_i + rho_i cp_i nu_t / Prt` (A1', class R), and the laminar
/// key must be missed by more than 0.02 (the control, class P).
#[test]
fn an_eddy_viscosity_adds_rho_cp_nu_t_over_prt_to_each_phase() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let nut: Scalar = 1e-6;
    let (col, n1) = match gate_a(&gpu, Some(nut))? {
        Ok(c) => c,
        Err(e) => {
            stopped("Gate A'", &e);
            return Ok(());
        }
    };
    let p = thermal();
    let (th, tc) = (350.0, 300.0);
    let n2 = col.t.len() - n1;
    println!("[20.7] Gate A' max|U|: {:.4e} m/s", col.umax);
    let turb = |kappa: Scalar, rho: Scalar, cp: Scalar| w64(kappa) + w64(rho) * w64(cp) * w64(nut) / w64(p.prt);
    let (k1, k2) = (turb(p.kappa1, RHO1, p.cp1), turb(p.kappa2, RHO2, p.cp2));
    println!("[20.7] Gate A' k1' {k1:.6} W/(m K), k2' {k2:.6} W/(m K)");

    let a1 = worst_over_50(&col.t, &series(k1, k2, n1, n2, th, tc));
    r_row("Gate A'", "A1'", a1, roundoff_tol(1e-9), "not isolated (under single the solves run at 1e-6 in at most 100 sweeps, in f32)");

    let h = col.xc[1] - col.xc[0];
    let (l1, l2) = (n1 as f64 * h, n2 as f64 * h);
    let t_i = (k1 * th / l1 + k2 * tc / l2) / (k1 / l1 + k2 / l2);
    println!("[20.7] Gate A' T_i' (continuous) {t_i:.4} K");

    let lam = worst_over_50(&col.t, &series(w64(p.kappa1), w64(p.kappa2), n1, n2, th, tc));
    println!("[20.7] Gate A' control: {lam:.4e} (must exceed 0.02)");
    assert!(lam > 0.02, "Gate A' control: the laminar key is met to {lam:e}, so nu_t did not reach kth");
    Ok(())
}

/// **Gate B.** Two media at 350 K and 300 K brought into contact in a sealed
/// column, 500 steps of 0.1 s: the interface temperature against the
/// effusivity-weighted constant (B1, P), the profile near it against the two
/// erf branches (B2, P), and `sum rho_cp T V` conserved (B3, R).
#[test]
fn two_media_in_contact_hold_the_effusivity_weighted_interface_temperature() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (x_i, t1, t2) = (0.02, 350.0, 300.0);
    let (dt, steps): (Scalar, usize) = (0.1, 500);
    let init = move |x: f64| -> Scalar { if x < x_i { t1 as Scalar } else { t2 as Scalar } };
    let col = match column(&gpu, 400, 0.04, x_i, &init, None, None, dt, steps)? {
        Ok(c) => c,
        Err(e) => {
            stopped("Gate B", &e);
            return Ok(());
        }
    };
    println!("[20.7] Gate B max|U|: {:.4e} m/s", col.umax);
    let p = thermal();
    let (k1, k2) = (w64(p.kappa1), w64(p.kappa2));
    let (rc1, rc2) = (w64(RHO1) * w64(p.cp1), w64(RHO2) * w64(p.cp2));
    let (e1, e2) = ((k1 * rc1).sqrt(), (k2 * rc2).sqrt());
    let (d1, d2) = (k1 / rc1, k2 / rc2);
    let t = w64(dt) * steps as f64;
    // Flux continuity of the two erf profiles at x_i: e1 (T1 - T_i) = e2 (T_i - T2).
    let t_i = (e1 * t1 + e2 * t2) / (e1 + e2);
    let exact = |x: f64| {
        if x < x_i {
            t_i + (t1 - t_i) * erf((x_i - x) / (2.0 * (d1 * t).sqrt()))
        } else {
            t_i + (t2 - t_i) * erf((x - x_i) / (2.0 * (d2 * t).sqrt()))
        }
    };
    let n1 = col.xc.iter().filter(|&&x| x < x_i).count();
    println!("[20.7] Gate B e1 {e1:.3}, e2 {e2:.3}, T_i {t_i:.4} K at t = {t} s");

    let t_num = (k1 * col.t[n1 - 1] + k2 * col.t[n1]) / (k1 + k2);
    let b1 = (t_num - t_i).abs();
    println!("[20.7] Gate B T_i,num {t_num:.4} K");
    row("Gate B", "B1", b1, 0.5);
    assert!(b1 <= 0.5, "Gate B B1: |T_i,num - T_i| = {b1:e} K > 0.5 K");

    let b2 = col
        .xc
        .iter()
        .zip(&col.t)
        .filter(|(x, _)| (**x - x_i).abs() <= 0.005)
        .fold(0.0_f64, |m, (x, v)| m.max((v - exact(*x)).abs()));
    row("Gate B", "B2", b2, 1.0);
    assert!(b2 <= 1.0, "Gate B B2: max |T - T_exact| = {b2:e} K > 1 K");

    let b3 = (col.e_end - col.e0).abs() / col.s;
    r_row("Gate B", "B3", b3, roundoff_tol(1e-9), "not isolated (under single the solves run at 1e-6 in at most 100 sweeps, in f32)");
    Ok(())
}
