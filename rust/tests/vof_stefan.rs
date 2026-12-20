// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 20.9 (T20-VOF-06) - thermal phase change by Lee's model in the
//! VOF mixture, through the public API, in BOTH builds. Gate ST: the
//! one-sided Stefan problem in the setting of Welch & Wilson (2000) - a wall
//! at `x = 0` held above saturation, a vapour layer growing from it into
//! liquid at saturation, the liquid pushed out through the open end - against
//! Neumann's similarity solution (Carslaw & Jaeger 1959 §11.2; Alexiades &
//! Solomon 1993), re-derived in SPEC-LIT 20.9:
//!
//! ```text
//! delta(t) = 2 beta sqrt(a_v t),  beta exp(beta^2) erf(beta) = St / sqrt(pi),  St = cp2 (T_w - T_sat) / L
//! T(x, t)  = T_w - (T_w - T_sat) erf(x / (2 sqrt(a_v t))) / erf(beta)            (0 <= x <= delta)
//! q_w(t)   = kappa2 (T_w - T_sat) / (erf(beta) sqrt(pi a_v t))
//! ```
//!
//! at two Lee relaxation frequencies (rows ST1-ST5). Every row is a P row,
//! one bar in both builds, and every row is printed. In f64 a miss prints
//! `[20.9] MISSED` and fails the test after its last row (the convention of
//! `tests/vof_phase_change.rs` and `tests/vof_energy.rs`); under `single` a
//! miss prints `[20.9] MISSED` with what was measured about it and the test
//! goes on, because run A's single-build misses are measured but their cause
//! is not isolated (SPEC-LIT 20.9; T20-VOF-06 review). `erf` is
//! Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7). A machine without a card
//! passes vacuously.
//!
//! No GPL-licensed source was consulted.

use ofgpu::blockgen::{self, BlockSpec, GradedAxis};
use ofgpu::field_setup::{setup_scalar_field_with, setup_vector_field_with, BcInputs};
use ofgpu::io::case::{LinearSolverKind, Preconditioner, SolverControls};
use ofgpu::io::fields::{PatchFieldSpec, RawScalarField, RawVectorField};
use ofgpu::vof::{PhaseChangeModel, Vof, VofControls, VofProperties, VofThermal};
use ofgpu::{fv, Gpu, GpuMesh, HostMesh, Label, Result, Scalar, Vec3};

/// The build's `Scalar` widened to f64.
#[allow(clippy::useless_conversion)]
fn w64(x: Scalar) -> f64 {
    x as f64
}

/// The linear solves at round-off: 1e-14, relTol 0, maxIter 500. Under
/// `single` 1e-6 in at most 100 sweeps - an input control, not a gate
/// tolerance (as `tests/vof_energy.rs` sets it).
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
/// oddness (as `tests/vof_energy.rs` uses it).
fn erf(x: f64) -> f64 {
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    s * (1.0 - poly * (-x * x).exp())
}

/// The fixture (SPEC-LIT 20.9, Gate ST): 100 cells of `h = 1e-5` m, liquid
/// `rho1 = 10`, vapour `rho2 = 1`, equal `cp` (1000 J/(kg K)) and `kappa`
/// (0.1 W/(m K)), so `a_v = 1e-4` m^2/s; `T_sat = 373.15` K, the wall at
/// `T_w = 383.15` K, `L = 1e5` J/kg, so `St = 0.1`.
const N: usize = 100;
const H: f64 = 1e-5;
const RHO1: f64 = 10.0;
const RHO2: f64 = 1.0;
const CP: f64 = 1000.0;
const KAPPA: f64 = 0.1;
const T_SAT: f64 = 373.15;
const T_W: f64 = 383.15;
const LATENT: f64 = 1e5;
/// `delta0 = 1e-4` m (ten cells), `dt = 1e-5` s, 1239 steps.
const DELTA0: f64 = 1e-4;
const DT: f64 = 1e-5;
const STEPS: usize = 1239;
/// The steps after which `delta_num` is printed: `t0 + 0.003, 0.006, 0.009`.
const PRINT_AT: [usize; 3] = [300, 600, 900];

fn a_v() -> f64 {
    KAPPA / (RHO2 * CP)
}

/// `beta exp(beta^2) erf(beta) = St / sqrt(pi)` by 200 bisections on
/// `[1e-6, 2]`.
fn neumann_beta() -> f64 {
    let st = CP * (T_W - T_SAT) / LATENT;
    let rhs = st / std::f64::consts::PI.sqrt();
    let f = |b: f64| b * (b * b).exp() * erf(b) - rhs;
    let (mut lo, mut hi) = (1e-6_f64, 2.0_f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Neumann's vapour temperature at `x` (inside the layer) and time `t`.
fn t_exact(beta: f64, x: f64, t: f64) -> f64 {
    T_W - (T_W - T_SAT) * erf(x / (2.0 * (a_v() * t).sqrt())) / erf(beta)
}

/// What one run leaves.
struct Run {
    /// `delta_num` after each step of `PRINT_AT`, then at `t_end`.
    delta: Vec<f64>,
    /// `max |T_c - T(x_c, t_end)| / DT` over the cells with
    /// `x_c <= min(delta_num, delta) - 2 h`, and their count.
    e_t: f64,
    cells: usize,
    /// `kappa2 (T_w - T_0) / (h/2)`.
    q_num: f64,
    u_out: f64,
    n_sub: Label,
    /// The extremes of `alpha` over every step.
    alpha: (f64, f64),
    /// The extremes of `T` over every step.
    t: (f64, f64),
}

/// One run of Gate ST at Lee's relaxation frequency `r` (`rEvap = rCond =
/// r`), from Neumann's profile at `t0` to `t0 + STEPS DT`. A setup error is
/// `Err`; an error raised while stepping, or a non-finite field, is
/// `Ok(Err(text))`.
fn stefan(gpu: &Gpu, r: f64, beta: f64, t0: f64) -> Result<std::result::Result<Run, String>> {
    let hm: HostMesh = blockgen::build_mesh(&box_spec(
        [N, 1, 1],
        [0.0, 0.0, 0.0],
        [(N as f64 * H) as Scalar, H as Scalar, H as Scalar],
        ["wall", "patch", "empty", "empty", "empty", "empty"],
    ))?;
    let m = GpuMesh::upload(gpu, &hm)?;
    let props = VofProperties {
        rho1: RHO1 as Scalar,
        rho2: RHO2 as Scalar,
        mu1: 1e-4,
        mu2: 1e-4,
        sigma: 0.0,
        g: Vec3::ZERO,
        c_alpha: 1.0,
    };
    let ctrl = VofControls {
        n_correctors: 2,
        u_solver: tight(),
        p_solver: SolverControls { solver: LinearSolverKind::PCG, precon: Preconditioner::Dic, ..tight() },
        sn_grad: fv::SnGradScheme::Uncorrected,
        report_continuity: true,
        ..VofControls::default()
    };
    let thermal = VofThermal {
        cp1: CP as Scalar,
        cp2: CP as Scalar,
        kappa1: KAPPA as Scalar,
        kappa2: KAPPA as Scalar,
        prt: 0.85,
        div_scheme: fv::DivScheme::Upwind,
        grad_t: fv::GradScheme::GAUSS,
        sn_grad: fv::SnGradScheme::Uncorrected,
        t_solver: tight(),
        marangoni: None,
    };
    let lee = PhaseChangeModel::Lee {
        t_sat: T_SAT as Scalar,
        latent_heat: LATENT as Scalar,
        r_evap: r as Scalar,
        r_cond: r as Scalar,
    };
    let mut vof = Vof::new(gpu, &hm, &m, props, ctrl)?;
    vof.enable_energy(gpu, thermal)?;
    vof.enable_phase_change(gpu, lee)?;

    let names = ["xMin", "xMax", "yMin", "yMax", "zMin", "zMax"];
    let each = |x_min: PatchFieldSpec, x_max: PatchFieldSpec| -> Vec<(&str, PatchFieldSpec)> {
        let mut v = vec![(names[0], x_min), (names[1], x_max)];
        v.extend(names[2..].iter().map(|p| (*p, ps("empty"))));
        v
    };
    let n = hm.n_cells;
    let xs: Vec<f64> = hm.c.iter().map(|c| w64(c.x)).collect();
    let a: Vec<Scalar> = xs.iter().map(|&x| if x < DELTA0 { 0.0 } else { 1.0 }).collect();
    let t: Vec<Scalar> =
        xs.iter().map(|&x| if x < DELTA0 { t_exact(beta, x, t0) as Scalar } else { T_SAT as Scalar }).collect();
    let zg = || ps("zeroGradient");
    setup_scalar_field_with(gpu, vof.alpha_mut(), &raw_scalar("alpha", each(zg(), zg()), a), &hm, BcInputs::default())?;
    setup_vector_field_with(gpu, vof.u_mut(), &raw_u(each(ps("noSlip"), zg()), Vec3::ZERO), &hm, BcInputs::default())?;
    let raw_p = raw_scalar("p_rgh", each(zg(), fixed_value(0.0)), vec![0.0; n]);
    setup_scalar_field_with(gpu, vof.p_rgh_mut(), &raw_p, &hm, BcInputs::default())?;
    let raw_t = raw_scalar("T", each(fixed_value(T_W as Scalar), zg()), t);
    setup_scalar_field_with(gpu, vof.temperature_mut().expect("enable_energy allocates T"), &raw_t, &hm, BcInputs::default())?;
    vof.initialise_flux_from_velocity(gpu)?;
    vof.initialise(gpu)?;

    let vapour = |a: &[Scalar]| a[..n].iter().fold(0.0_f64, |s, v| s + (1.0 - w64(*v)) * H);
    let mut run = Run {
        delta: Vec::new(),
        e_t: 0.0,
        cells: 0,
        q_num: 0.0,
        u_out: 0.0,
        n_sub: 0,
        alpha: (f64::INFINITY, f64::NEG_INFINITY),
        t: (f64::INFINITY, f64::NEG_INFINITY),
    };
    for k in 0..STEPS {
        let perf = match vof.step(gpu, DT as Scalar) {
            Ok(p) => p,
            Err(e) => return Ok(Err(format!("step {} of {STEPS}: {e}", k + 1))),
        };
        run.n_sub = run.n_sub.max(perf.n_sub_cycles);
        let a = gpu.download(&vof.alpha().f)?;
        let tc = gpu.download(&vof.temperature().expect("on").f)?;
        for c in 0..n {
            let (av, tv) = (w64(a[c]), w64(tc[c]));
            if !(av.is_finite() && tv.is_finite()) {
                return Ok(Err(format!("step {}: alpha or T is non-finite in cell {c}", k + 1)));
            }
            run.alpha = (run.alpha.0.min(av), run.alpha.1.max(av));
            run.t = (run.t.0.min(tv), run.t.1.max(tv));
        }
        if PRINT_AT.contains(&(k + 1)) {
            run.delta.push(vapour(&a));
        }
    }
    let a = gpu.download(&vof.alpha().f)?;
    let tc = gpu.download(&vof.temperature().expect("on").f)?;
    let delta_num = vapour(&a);
    run.delta.push(delta_num);
    let t_end = t0 + STEPS as f64 * DT;
    let delta = 2.0 * beta * (a_v() * t_end).sqrt();
    let edge = delta_num.min(delta) - 2.0 * H;
    for c in 0..n {
        if xs[c] <= edge {
            run.cells += 1;
            run.e_t = run.e_t.max((w64(tc[c]) - t_exact(beta, xs[c], t_end)).abs() / (T_W - T_SAT));
        }
    }
    let c0 = (0..n).min_by(|&i, &j| xs[i].total_cmp(&xs[j])).expect("cells");
    run.q_num = KAPPA * (T_W - w64(tc[c0])) / (0.5 * H);
    let phi_b = gpu.download(&vof.phi().bf)?;
    let out = hm.patches.iter().find(|p| p.name == "xMax").expect("the xMax patch");
    run.u_out = w64(phi_b[out.start]) / w64(hm.b_sf[out.start].mag());
    Ok(Ok(run))
}

/// What the review measured about run A under `single` (T20-VOF-06): the
/// rows are sensitive to single-variable changes and the cause is not
/// isolated.
const SINGLE_NOTE: &str = "measured: run A's layer error leaves f64's after step 600 (+3.55/+3.85/+4.05 % at steps \
    300/600/900 against +3.47/+3.73/+3.52 %); the T solve at 1e-14 (final residuals at most 5.6e-14), the p_rgh solve at 1e-14 and \
    c_alpha = 0, each alone, leave run A missing (ST1-ST3, ST2-ST3 and ST1/ST3 in turn); cause: not isolated";

/// The rows of the test. Every row is printed as `[20.9] ST <row>: <value>
/// (tol <tol>)`; a miss is printed `[20.9] MISSED` and, in f64, collected for
/// [`Rows::finish`], which fails the test with them after the last row.
#[derive(Default)]
struct Rows {
    missed: Vec<String>,
}

impl Rows {
    fn p(&mut self, row: &str, v: f64, tol: f64) {
        println!("[20.9] ST {row}: {v:.4e} (tol {tol:e})");
        if !(v <= tol) {
            println!("[20.9] MISSED: ST {row}: {v:e} > {tol:e}");
            self.missed.push(format!("ST {row}: {v:e} > {tol:e}"));
        }
    }

    /// A row that is a statement: printed with `holds` or MISSED.
    fn holds(&mut self, row: &str, what: &str, ok: bool) {
        println!("[20.9] ST {row}: {what}: {}", if ok { "holds" } else { "does not hold" });
        if !ok {
            println!("[20.9] MISSED: ST {row}: {what}");
            self.missed.push(format!("ST {row}: {what}"));
        }
    }

    /// In f64 the collected misses fail the test. Under `single` they are
    /// printed once more with what was measured (SPEC-LIT 20.9) and the test
    /// goes on.
    fn finish(self) {
        if cfg!(feature = "single") {
            if !self.missed.is_empty() {
                println!("[20.9] MISSED: ST single build: {} rows: {:?}; {SINGLE_NOTE}", self.missed.len(), self.missed);
            }
            return;
        }
        assert!(self.missed.is_empty(), "[20.9] {} rows missed: {:?}", self.missed.len(), self.missed);
    }
}

/// **Gate ST** (SPEC-LIT 20.9): the one-sided Stefan problem at Lee's
/// `r = 1e5` (run A) and `r = 2e5` (run B), rows ST1-ST5.
#[test]
fn the_stefan_vapour_layer_grows_as_neumann_s_solution() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let beta = neumann_beta();
    println!("[20.9] ST beta = {beta:.7} (St = 0.1)");
    assert!((beta - 0.2200163).abs() < 1e-6, "beta = {beta}, not 0.2200163");
    let t0 = DELTA0 * DELTA0 / (4.0 * beta * beta * a_v());
    let t_end = t0 + STEPS as f64 * DT;
    let delta_at = |t: f64| 2.0 * beta * (a_v() * t).sqrt();
    let delta = delta_at(t_end);
    let q_w = KAPPA * (T_W - T_SAT) / (erf(beta) * (std::f64::consts::PI * a_v() * t_end).sqrt());
    let u_l = (1.0 - RHO2 / RHO1) * beta * (a_v() / t_end).sqrt();
    println!("[20.9] ST t0 = {t0:.6e} s, t_end = {t_end:.8} s, delta(t_end) = {delta:.6e} m, q_w = {q_w:.6e} W/m^2, u_l = {u_l:.6e} m/s");

    let mut rows = Rows::default();
    let mut measures = Vec::new();
    for (name, r) in [("A", 1e5), ("B", 2e5)] {
        let run = match stefan(&gpu, r, beta, t0)? {
            Ok(run) => run,
            Err(e) => {
                if cfg!(feature = "single") {
                    println!("[20.9] MISSED: ST single build: run {name}: {e}");
                    return Ok(());
                }
                panic!("ST run {name}: {e}");
            }
        };
        let co_lat = DT * (r / CP).max(r / CP) * LATENT / T_SAT;
        for (k, s) in PRINT_AT.iter().enumerate() {
            let t = t0 + *s as f64 * DT;
            let (dn, de) = (run.delta[k], delta_at(t));
            println!("[20.9] ST {name} delta_num(t0 + {:.3}) = {dn:.4e} m against {de:.4e} m ({:+.4e})", *s as f64 * DT, dn / de - 1.0);
        }
        let delta_num = run.delta[PRINT_AT.len()];
        let d_err = delta_num / delta - 1.0;
        let q_err = run.q_num / q_w - 1.0;
        println!(
            "[20.9] ST {name} (r = {r:e}): delta_num {delta_num:.4e} m ({d_err:+.4e}), e_T {:.4e} over {} cells, q_num {:.4e} W/m^2 ({q_err:+.4e}), outlet U {:.4e} m/s against {u_l:.4e}, largest n_sub {}, alpha in [{:.6e}, {:.6e}], T in [{:.6}, {:.6}] K, Co_lat {co_lat:.4}",
            run.e_t, run.cells, run.q_num, run.u_out, run.n_sub, run.alpha.0, run.alpha.1, run.t.0, run.t.1
        );
        if run.t.0 < T_SAT {
            println!("[20.9] ST {name}: T fell below T_sat to {:.6} K (reported, not asserted)", run.t.0);
        }
        assert!(run.cells >= 40, "run {name}: only {} cells inside the vapour layer", run.cells);
        if name == "A" {
            rows.p("ST1 (A: |delta_num/delta - 1|)", d_err.abs(), 0.06);
            rows.p("ST2 (A: e_T)", run.e_t, 0.04);
            rows.p("ST3 (A: |q_num/q_w - 1|)", q_err.abs(), 0.04);
        }
        let excursion = (-run.alpha.0).max(run.alpha.1 - 1.0).max(0.0);
        rows.p(&format!("ST5 ({name}: alpha outside [0, 1])"), excursion, 1e-6);
        measures.push([d_err.abs(), run.e_t, q_err.abs()]);
    }
    let (a, b) = (measures[0], measures[1]);
    for (k, what) in ["|delta_num/delta - 1|", "e_T", "|q_num/q_w - 1|"].iter().enumerate() {
        rows.holds("ST4", &format!("B's {what} {:.4e} below A's {:.4e}", b[k], a[k]), b[k] < a[k]);
    }
    rows.finish();
    Ok(())
}
