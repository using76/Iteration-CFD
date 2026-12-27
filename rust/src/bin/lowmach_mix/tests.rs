// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT §133.13's gates for `ofgpu-lowmach`'s non-reacting mixture
//! (T20-SPC-01), in both builds: a 1-D tracer step in a duct against its
//! discrete host twin and against Ogata & Banks (1961) (U.S. Geological
//! Survey Professional Paper 411-A, a US-Government work), the mixture
//! equation of state, the shipped example, and the driver's refusals by
//! name. SPEC-LIT §133.14's gates (T20-SPC-02) follow: the hydrostatic
//! column of the mixture density, a light and a heavy jet under gravity,
//! the damped `k` of a stable column, the equal-W tracer's bitwise `T_v`,
//! and the per-member `cp` of a heated box and a cold-ammonia duct.

use std::path::{Path, PathBuf};

use ofgpu::{Error, Gpu};

use crate::lowmach_chem::tests::{self as thermo, run_case, scratch_dir};

/// The universal gas constant the driver's gas carries, J/(mol K).
const R_U: f64 = 8.314462618;
/// The driver's default `p0`, Pa.
const P0: f64 = 101_325.0;
/// The driver's default gas molar mass (air), kg/mol.
const W_AIR: f64 = 0.0289647;

/// `tol` for every linear solve: 1e-13 in f64, 1e-6 in the single build.
fn tol() -> f64 {
    if cfg!(feature = "single") {
        1.0e-6
    } else {
        1.0e-13
    }
}

/// The duct: 100 x 1 x 1 cells over 1 m x 1 cm x 1 cm, plug flow at
/// 0.1 m/s from `inlet` to the open `outlet`, symmetric sides, `T` 300 K
/// everywhere, `species` the block's JSON (`"species": {...}`).
fn duct_case(species: &str, gravity: &str, end: f64, dt: f64) -> String {
    let tol = tol();
    format!(
        r#"{{
  "name": "mixDuct",
  "mesh": {{
    "kind": "cartesian",
    "bounds": {{ "min": [0, 0, 0], "max": [1.0, 0.01, 0.01] }},
    "cells": [100, 1, 1],
    "boundaries": {{ "xmin": "inlet", "xmax": "outlet", "ymin": "sideA", "ymax": "sideB", "zmin": "sideC", "zmax": "sideD" }}
  }},
  "physics": {{
    "gravity": {gravity},
    "fluid": {{ "nu": 1.5e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
    "buoyancy": "densityRatio"
  }},
  "patches": [
    {{
      "match": "inlet", "kind": "inlet",
      "U": {{ "type": "fixedValue", "value": [0.1, 0, 0] }},
      "p": {{ "type": "zeroGradient" }},
      "T": {{ "type": "fixedValue", "value": 300.0 }}
    }},
    {{
      "match": "outlet", "kind": "open",
      "U": {{ "type": "zeroGradient" }},
      "p": {{ "type": "fixedValue", "value": 0.0 }},
      "T": {{ "type": "inletOutlet", "inletValue": 300.0 }}
    }},
    {{ "match": "side.*", "kind": "symmetry" }}
  ],
  "initial": {{ "U": [0.1, 0, 0], "T": 300.0, "p": 0.0 }},
  "numerics": {{
    "algorithm": {{ "kind": "PIMPLE", "correctors": 2 }},
    "ddt": "Euler",
    "div": {{ "default": "Gauss upwind", "div(phi,U)": "Gauss upwind", "div(phi,T)": "bounded Gauss upwind" }},
    "grad": "Gauss linear",
    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
    "relaxation": {{ "U": 1.0, "p": 1.0, "T": 1.0, "Yi": 1.0 }},
    "solvers": [
      {{ "match": "p", "solver": "PBiCGStab", "preconditioner": "DIC", "tolerance": {tol:e}, "relTol": 0.0, "maxIter": 1000 }},
      {{ "match": "U", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": {tol:e}, "relTol": 0.0, "maxIter": 1000 }},
      {{ "match": "T", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": {tol:e}, "relTol": 0.0, "maxIter": 1000 }},
      {{ "match": "Yi", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": {tol:e}, "relTol": 0.0, "maxIter": 1000 }}
    ]
  }},
  "run": {{ "endTime": {end}, "deltaT": {dt} }},
  {species}
}}"#
    )
}

/// T1's tracer: the same molar mass as the inert air, so the density is
/// constant and the molar change exactly zero.
const TRACER: &str = r#""species": { "names": ["TRACER", "AIR"], "inert": "AIR",
    "W": { "TRACER": 0.0289647, "AIR": 0.0289647 },
    "transport": { "D": { "TRACER": 0.01 } },
    "initial": { "TRACER": 0.0 },
    "patches": [ { "match": "inlet", "Y": { "TRACER": { "type": "fixedValue", "value": 1.0 } } } ] }"#;

/// T2's mixture: 30 % ammonia by mass in air, uniform.
const NH3_AIR: &str = r#""species": { "names": ["NH3", "AIR"], "inert": "AIR",
    "W": { "NH3": 0.017031, "AIR": 0.0289647 },
    "transport": { "D": { "NH3": 2.0e-5 } },
    "initial": { "NH3": 0.3 },
    "patches": [ { "match": "inlet", "Y": { "NH3": { "type": "fixedValue", "value": 0.3 } } } ] }"#;

/// Write `text` as `case.jsonc` in a fresh scratch directory; its path.
fn write_mix_case(tag: &str, text: &str) -> PathBuf {
    let path = scratch_dir(tag).join("case.jsonc");
    std::fs::write(&path, text).expect("case");
    path
}

/// One named field of the run's full-precision final state, in f64.
fn state(end: &crate::RunEnd, name: &str) -> Vec<f64> {
    end.final_state
        .iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("{name} is not in final_state"))
        .1
        .iter()
        .map(|v| f64::from(*v))
        .collect()
}

/// The discrete twin of T1's duct in host f64: implicit Euler, upwind,
/// the Dirichlet inlet face at half a cell, zero-gradient outflow, solved
/// by the Thomas algorithm, `steps` steps from `Y = 0`.
fn twin(n: usize, len: f64, u: f64, d: f64, dt: f64, steps: usize) -> Vec<f64> {
    twin_with(n, len, u, d, dt, steps, |_| 1.0)
}

/// [`twin`] with the inlet value `g(t_{n+1})` (SPEC-LIT §133.15, implicit
/// Euler's time), the clock adding `f64::from(dt as Scalar)` per step as the
/// driver's `t_phys` does. `g = 1` is [`twin`] bit for bit.
fn twin_with(n: usize, len: f64, u: f64, d: f64, dt: f64, steps: usize, g: impl Fn(f64) -> f64) -> Vec<f64> {
    let dx = len / n as f64;
    let mut y = vec![0.0f64; n];
    let mut t = 0.0f64;
    for _ in 0..steps {
        t += f64::from(dt as ofgpu::Scalar);
        let yin = g(t);
        let (mut a, mut b, mut c, mut r) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            let mut diag = dx / dt;
            let mut rhs = dx / dt * y[i];
            if i == 0 {
                diag += 2.0 * d / dx;
                rhs += (u + 2.0 * d / dx) * yin;
            } else {
                diag += d / dx;
                a[i] = -(u + d / dx);
            }
            if i == n - 1 {
                diag += u;
            } else {
                diag += u + d / dx;
                c[i] = -d / dx;
            }
            b[i] = diag;
            r[i] = rhs;
        }
        for i in 1..n {
            let m = a[i] / b[i - 1];
            b[i] -= m * c[i - 1];
            r[i] -= m * r[i - 1];
        }
        y[n - 1] = r[n - 1] / b[n - 1];
        for i in (0..n - 1).rev() {
            y[i] = (r[i] - c[i] * y[i + 1]) / b[i];
        }
    }
    y
}

/// Ogata & Banks (1961): the step `C(0, t) = 1` into a semi-infinite
/// column at rest, `C(x, t; D) = 1/2 [erfc((x - Ut)/(2 sqrt(Dt))) +
/// exp(Ux/D) erfc((x + Ut)/(2 sqrt(Dt)))]`, with A&S 7.1.26's `erfc`.
fn ogata_banks(x: f64, t: f64, u: f64, d: f64) -> f64 {
    use ofgpu::dust::progress::erfc;
    let s = 2.0 * (d * t).sqrt();
    0.5 * (erfc((x - u * t) / s) + (u * x / d).exp() * erfc((x + u * t) / s))
}

/// **SPEC-LIT 133.13, the REDUCED 1-D gate.** A unit step of an
/// equal-molar-mass tracer (D = 0.01 m2/s) enters the duct at 0.1 m/s; 200
/// steps of 0.01 s to t = 2 s. (a) Class D-like: every cell equals the
/// host twin of the same discrete equations. (b) Against Ogata & Banks:
/// the error at D is the scheme's own diffusion, so it is bounded by the
/// lead `max |C(D + D_num) - C(D)|` of the modified equation, `D_num =
/// U dx/2 + U^2 dt/2`, and the run sits closer to `C(D + D_num)` than to
/// `C(D)`. (c) Bounds, the closure and the constant density.
#[test]
fn mixture_duct_step_matches_ogata_banks() {
    if Gpu::new(0).is_err() {
        return;
    }
    let (dt, t_end) = (0.01, 2.0);
    let path = write_mix_case("duct", &duct_case(TRACER, "[0, 0, 0]", t_end, dt));
    let end = run_case(&path, &["-endTime", "2.0", "-deltaT", "0.01", "-check", "50"])
        .expect("the tracer duct runs");
    let t = end.t_end;
    let steps = (t / dt).round() as usize;
    assert_eq!(steps, 200, "the duct ran to t = {t}");
    let single = cfg!(feature = "single");
    let (n, len, u, d) = (100usize, 1.0f64, 0.1f64, 0.01f64);
    let dx = len / n as f64;
    let y = state(&end, "TRACER");
    let air = state(&end, "AIR");
    let rho = state(&end, "rho");
    assert_eq!(y.len(), n);

    // (a) the host twin.
    let tw = twin(n, len, u, d, dt, steps);
    let dev = y.iter().zip(&tw).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    let dev_tol = if single { 2.0e-4 } else { 1.0e-9 };
    println!("  [133.13] T1 twin: max |Y - Y_twin| {dev:.3e} (tol {dev_tol:e})");
    assert!(dev <= dev_tol, "the driver left its discrete twin by {dev:.3e}");

    // (b) Ogata & Banks.
    let d_num = u * dx / 2.0 + u * u * dt / 2.0;
    let xs: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) * dx).collect();
    let c_d: Vec<f64> = xs.iter().map(|&x| ogata_banks(x, t, u, d)).collect();
    let c_e: Vec<f64> = xs.iter().map(|&x| ogata_banks(x, t, u, d + d_num)).collect();
    let (mut linf, mut at) = (0.0f64, 0usize);
    for i in 0..n {
        let e = (y[i] - c_d[i]).abs();
        if e > linf {
            (linf, at) = (e, i);
        }
    }
    let rms = (y.iter().zip(&c_d).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / n as f64).sqrt();
    let lead = c_e.iter().zip(&c_d).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    let eff = y.iter().zip(&c_e).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    let (lo, hi) = y.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
    println!(
        "  [133.13] T1 Ogata-Banks at t {t}: Linf {linf:.4e} at x {:.3} (Y {:.6} vs C {:.6}), RMS {rms:.4e}, \
         D_num {d_num:.3e}, lead {lead:.4e}, max|Y - C(D+D_num)| {eff:.4e}, Y last cell {:.4e}, \
         Y range [{lo:.4e}, {hi:.6}]",
        xs[at], y[at], c_d[at], y[n - 1]
    );
    assert!(linf <= 1.25 * lead, "Linf {linf:.4e} is above 1.25 x lead {lead:.4e}");
    assert!(eff <= 0.4 * lead, "max|Y - C(D+D_num)| {eff:.4e} is above 0.4 x lead {lead:.4e}");
    assert!(rms <= 6.5e-3, "RMS {rms:.4e} is above 6.5e-3");

    // (c) bounds, the closure, the density - air's EOS at each cell's own
    // T (SPEC-LIT §133.14: the single build's T-solve floor moves T itself).
    let sum_tol = if single { 1.0e-7 } else { 1.0e-15 };
    let rho_tol = if single { 1.0e-6 } else { 1.0e-12 };
    let temp = state(&end, "T");
    let mut worst_sum = 0.0f64;
    let mut worst_rho = 0.0f64;
    for c in 0..n {
        assert!((0.0..=1.0).contains(&y[c]), "TRACER {} in cell {c} is outside [0, 1]", y[c]);
        worst_sum = worst_sum.max((y[c] + air[c] - 1.0).abs());
        let rho_ref = P0 / (R_U * temp[c] / W_AIR);
        worst_rho = worst_rho.max((rho[c] - rho_ref).abs() / rho_ref);
    }
    println!("  [133.14] T1 |Y + AIR - 1| {worst_sum:.3e}, rho rel {worst_rho:.3e} of air's EOS at the cell's own T");
    assert!(worst_sum <= sum_tol, "the closure is off by {worst_sum:.3e}");
    assert!(worst_rho <= rho_tol, "rho left the air density at its own T by {worst_rho:.3e}");
}

/// **SPEC-LIT 133.13, (133.19)-(133.20).** 30 % NH3 by mass in air,
/// uniform, 20 steps: every cell's `rho` is the mixture's
/// `p0/(R T (1/W_AIR + Y (1/W_NH3 - 1/W_AIR)))`, not air's; the composition
/// and the plug flow stay put.
#[test]
fn mixture_density_is_the_mixture_eos() {
    if Gpu::new(0).is_err() {
        return;
    }
    let path = write_mix_case("eos", &duct_case(NH3_AIR, "[0, 0, 0]", 0.2, 0.01));
    let end = run_case(&path, &["-endTime", "0.2", "-deltaT", "0.01", "-check", "50"])
        .expect("the NH3 duct runs");
    assert_eq!(end.steps, 20);
    let single = cfg!(feature = "single");
    let w_nh3 = 0.017031f64;
    let expect = P0 / (R_U * 300.0 * (1.0 / W_AIR + 0.3 * (1.0 / w_nh3 - 1.0 / W_AIR)));
    assert!((expect - 0.9722299042771855).abs() < 1e-15, "the closed form is {expect}");
    let rho = state(&end, "rho");
    let y = state(&end, "NH3");
    let (rho_tol, y_tol, u_tol) = if single { (2.0e-6, 1.0e-6, 1.0e-5) } else { (1.0e-10, 1.0e-12, 1.0e-9) };
    let rho_err = rho.iter().map(|r| (r - expect).abs() / expect).fold(0.0f64, f64::max);
    let y_err = y.iter().map(|v| (v - 0.3).abs()).fold(0.0f64, f64::max);
    let ux: Vec<f64> = end
        .final_flow
        .iter()
        .find(|(n, _)| n == "Ux")
        .expect("Ux in final_flow")
        .1
        .iter()
        .map(|v| f64::from(*v))
        .collect();
    let u_err = ux.iter().map(|v| (v - 0.1).abs()).fold(0.0f64, f64::max);
    println!(
        "  [133.13] T2 rho {} vs {expect} (rel {rho_err:.3e}), NH3 err {y_err:.3e}, Ux err {u_err:.3e}",
        rho[0]
    );
    assert!(rho_err <= rho_tol, "rho is off the mixture EOS by {rho_err:.3e}");
    assert!(rho.iter().all(|r| (r - 1.1766036934030029).abs() > 0.1), "rho is the air density");
    assert!(y_err <= y_tol, "NH3 moved by {y_err:.3e}");
    assert!(u_err <= u_tol, "Ux moved by {u_err:.3e}");
}

/// **SPEC-LIT 133.13, the shipped example.** `cases/nh3PuffBox.jsonc`
/// (gravity and `species.cp` on, §133.14) runs ten steps: finite, `NH3` and
/// `AIR` written and no `HRR`, the closure holding, ammonia entering, and
/// every `rho` between pure ammonia's and pure air's at the cell's own `T`.
#[test]
fn shipped_nh3_puff_box_runs() {
    if Gpu::new(0).is_err() {
        return;
    }
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases/nh3PuffBox.jsonc");
    let text = std::fs::read_to_string(&src).expect("the shipped example");
    let path = write_mix_case("puff", &text);
    let end = run_case(&path, &["-endTime", "0.1", "-deltaT", "0.01", "-check", "5"])
        .expect("the shipped example runs");
    assert!(end.final_state.iter().all(|(n, _)| n != "HRR"), "a mixture writes no HRR");
    let y = state(&end, "NH3");
    let air = state(&end, "AIR");
    let rho = state(&end, "rho");
    let temp = state(&end, "T");
    let sum_tol = if cfg!(feature = "single") { 1.0e-6 } else { 1.0e-12 };
    let w_nh3 = 0.017031f64;
    let mut worst = 0.0f64;
    let mut margin = f64::INFINITY;
    for c in 0..y.len() {
        assert!(y[c].is_finite() && rho[c].is_finite(), "cell {c} is not finite");
        assert!((0.0..=1.0).contains(&y[c]), "NH3 {} in cell {c}", y[c]);
        worst = worst.max((y[c] + air[c] - 1.0).abs());
        // The pure-member band at the cell's own T (SPEC-LIT §133.14).
        let lo = P0 * w_nh3 / (R_U * temp[c]) * (1.0 - 1e-6);
        let hi = P0 * W_AIR / (R_U * temp[c]) * (1.0 + 1e-6);
        let r = rho[c];
        assert!(r >= lo && r <= hi, "rho {r} in cell {c} is outside [{lo}, {hi}] at T {}", temp[c]);
        margin = margin.min((r / lo - 1.0).min(1.0 - r / hi));
    }
    println!("  [133.14] T3 rho inside the own-T band in every cell, least margin rel {margin:.3e}");
    let y_max = y.iter().fold(0.0f64, |a, v| a.max(*v));
    println!("  [133.13] T3 puff box: {} cells, max NH3 {y_max:.4e}, |NH3 + AIR - 1| {worst:.3e}", y.len());
    assert!(worst <= sum_tol, "the closure is off by {worst:.3e}");
    assert!(y_max > 0.0, "no ammonia entered");
}

/// **SPEC-LIT 133.13, row D.** What the mixture cannot honour is refused by
/// name before the time loop (D1-D4 and D6; D5 is retired by §133.14); an
/// NH3 duct and an equal-W tracer run under gravity; every other driver's
/// loader refuses the case.
#[test]
fn mixture_refusals_name_the_setting() {
    if Gpu::new(0).is_err() {
        return;
    }
    let base = duct_case(NH3_AIR, "[0, 0, 0]", 0.02, 0.01);
    let refuse_in = |tag: &str, text: &str, args: &[&str], key: &str, sec: &str| {
        let path = write_mix_case(tag, text);
        let err = crate::strictly(|| run_case(&path, args)).map(drop).expect_err("must be refused").to_string();
        assert!(err.contains(key) && err.contains(sec), "{tag}: {err}");
        println!("  [{sec}] {tag}: refused: {err}");
    };
    let refuse = |tag: &str, text: &str, args: &[&str], key: &str| refuse_in(tag, text, args, key, "133.13");
    let refuse15 = |tag: &str, text: &str, args: &[&str], key: &str| refuse_in(tag, text, args, key, "133.15");
    let tr = ["-endTime", "0.02", "-deltaT", "0.01"];
    let steady = base
        .replace(r#""ddt": "Euler""#, r#""ddt": "steadyState""#)
        .replace(r#"{ "kind": "PIMPLE", "correctors": 2 }"#, r#"{ "kind": "SIMPLE" }"#);
    // D1 is retired by §133.15: a steady run runs.
    let end = run_case(&write_mix_case("steady", &steady), &["-iters", "2"]).expect("a steady mixture runs (§133.15)");
    assert_eq!(end.steps, 2);
    refuse("backward", &base.replace(r#""ddt": "Euler""#, r#""ddt": "backward""#), &tr, "numerics.ddt");
    // D3 is retired by §133.15: a checkpoint run writes restart.mcr.
    let path = write_mix_case("restart", &base);
    let end = run_case(&path, &["-endTime", "0.02", "-deltaT", "0.01", "-restartWrite", "2"])
        .expect("a mixture checkpoint run runs (§133.15)");
    assert_eq!(end.steps, 2);
    assert!(path.with_file_name("case_jsonc").join("restart.mcr").exists(), "no restart.mcr");
    refuse("named", &base.replace("NH3", "nut"), &tr, "species.names");
    refuse("named_phi", &base.replace("NH3", "phi"), &tr, "species.names");
    // D7: a steady run with a table inlet.
    let table = r#"{ "type": "uniformFixedValue", "uniformValue": { "type": "table", "values": [[0, 0.3], [1, 0.3]] } }"#;
    let fixed03 = r#"{ "type": "fixedValue", "value": 0.3 }"#;
    refuse15("d7", &steady.replace(fixed03, table), &["-iters", "2"], "species.patches");
    // D8: a steady run on a sealed domain with a source.
    let src = |sp: &str, min: &str, max: &str| {
        format!(r#""initial": {{ "{sp}": 0.0 }}, "sources": [ {{ "species": "{sp}", "box": {{ "min": {min}, "max": {max} }}, "massFlow": 1e-6 }} ],"#)
    };
    let whole = ("[-1, -1, -1]", "[2, 1, 1]");
    let nh3_src = steady.replace(r#""initial": { "NH3": 0.3 },"#, &src("NH3", whole.0, whole.1));
    refuse15("d8", &nh3_src, &["-iters", "2", "-sealed"], "species.sources");
    // S1: a source member with the inert member's W.
    let tracer = duct_case(TRACER, "[0, 0, 0]", 0.02, 0.01);
    refuse15("s1", &tracer.replace(r#""initial": { "TRACER": 0.0 },"#, &src("TRACER", whole.0, whole.1)), &tr, "species.sources[0]");
    // S2, S3: a box that selects no cell.
    let tr_src = base.replace(r#""initial": { "NH3": 0.3 },"#, &src("NH3", "[5, 5, 5]", "[6, 6, 6]"));
    refuse15("s2", &tr_src, &tr, "species.sources[0].box");
    let far_region = r#""initial": { "NH3": 0.3 }, "regions": [ { "box": { "min": [5, 5, 5], "max": [6, 6, 6] }, "Y": { "NH3": 0.1 } } ],"#;
    refuse15("s3", &base.replace(r#""initial": { "NH3": 0.3 },"#, far_region), &tr, "species.regions[0].box");
    // S4: a checkpoint written without the species set.
    let bare = duct_case("", "[0, 0, 0]", 0.02, 0.01).replace(",\n  \n}", "\n}");
    let bare_path = write_mix_case("s4_bare", &bare);
    run_case(&bare_path, &["-endTime", "0.01", "-deltaT", "0.01", "-restartWrite", "1"]).expect("the species-free duct runs");
    let mcr = bare_path.with_file_name("case_jsonc").join("restart.mcr").to_string_lossy().to_string();
    let path = write_mix_case("s4", &base);
    let err = run_case(&path, &["-restartFrom", mcr.as_str(), "-endTime", "0.02", "-deltaT", "0.01"])
        .map(drop)
        .expect_err("S4 must be refused")
        .to_string();
    assert!(err.contains("-restartFrom") && err.contains("NH3") && err.contains("133.15"), "s4: {err}");
    println!("  [133.15] s4: refused: {err}");
    // An NH3 duct runs under gravity (SPEC-LIT §133.14 retired D5).
    let path = write_mix_case("nh3g", &duct_case(NH3_AIR, "[0, 0, -9.81]", 0.02, 0.01));
    let end = run_case(&path, &tr).expect("an NH3 duct runs under gravity");
    assert_eq!(end.steps, 2);
    // An equal-W tracer runs under gravity.
    let tracer = duct_case(TRACER, "[0, 0, -9.81]", 0.02, 0.01);
    let path = write_mix_case("tracerg", &tracer);
    let end = run_case(&path, &tr).expect("an equal-W tracer runs under gravity");
    assert_eq!(end.steps, 2);
    // SPEC-LIT §133.18 (T4): M1's case at 150 K, below the Lennard-Jones
    // route's 200 K floor, is refused by the run naming T and the floor.
    refuse_in("ma_cold", &m1_case(M1_MA).replace("300.0", "150.0"), &tr, "T = 150 K", "200 K floor");
    // Every other driver's loader refuses it.
    let path = write_mix_case("loader", &base);
    match crate::common::load_case(&path).map(drop) {
        Err(Error::Refused(m)) => assert!(m.contains("species") && m.contains("ofgpu-lowmach"), "{m}"),
        other => panic!("common::load_case must refuse a mixture case: {other:?}"),
    }
}

// ==========================================================================
//  SPEC-LIT §133.14: composition buoyancy and per-member cp (T20-SPC-02)
// ==========================================================================

/// CO2's molar mass, kg/mol (standard atomic weights C 12.011, O 15.999).
const W_CO2: f64 = 0.044009;
/// NH3's molar mass, kg/mol (as T2's).
const W_NH3: f64 = 0.017031;
/// `TRef` of every case below, K.
const T_REF: f64 = 293.15;

/// [`run_case`] with `Options::snapshot` set, so `RunEnd::snapshot` carries
/// `U`, `p` and every turbulence field.
fn run_snap(path: &Path, args: &[&str]) -> Result<crate::RunEnd, Error> {
    let mut a = vec!["ofgpu-lowmach".to_string(), path.to_string_lossy().to_string()];
    a.extend(args.iter().map(|s| (*s).to_string()));
    let mut o = crate::parse(&a)?;
    o.snapshot = true;
    crate::run(&o)
}

/// One named field of the run's `final_flow` (or `snapshot`), in f64.
fn field_of(fields: &[(String, Vec<ofgpu::Scalar>)], name: &str) -> Vec<f64> {
    fields
        .iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("{name} is not in the readout"))
        .1
        .iter()
        .map(|v| f64::from(*v))
        .collect()
}

/// The numerics block of [`duct_case`], with `tol()`.
fn numerics() -> String {
    let tol = tol();
    format!(
        r#""numerics": {{
    "algorithm": {{ "kind": "PIMPLE", "correctors": 2 }},
    "ddt": "Euler",
    "div": {{ "default": "Gauss upwind", "div(phi,U)": "Gauss upwind", "div(phi,T)": "bounded Gauss upwind" }},
    "grad": "Gauss linear",
    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
    "relaxation": {{ "U": 1.0, "p": 1.0, "T": 1.0, "Yi": 1.0 }},
    "solvers": [
      {{ "match": "p", "solver": "PBiCGStab", "preconditioner": "DIC", "tolerance": {tol:e}, "relTol": 0.0, "maxIter": 1000 }},
      {{ "match": "U", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": {tol:e}, "relTol": 0.0, "maxIter": 1000 }},
      {{ "match": "T", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": {tol:e}, "relTol": 0.0, "maxIter": 1000 }},
      {{ "match": "Yi", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": {tol:e}, "relTol": 0.0, "maxIter": 1000 }}
    ]
  }}"#
    )
}

/// T5's column: 2 x 1 x 20 cells over 0.02 x 0.01 x 0.2 m (`h` 0.01 m),
/// CO2 held at 1 on the `floor` wall and at 0 on the open `top`, symmetric
/// sides, `T` = `TRef` everywhere, gravity -9.81 in z. `key` is spliced
/// after `"inert": "AIR",` (empty: the key absent).
fn column_case(key: &str) -> String {
    format!(
        r#"{{
  "name": "co2Column",
  "mesh": {{
    "kind": "cartesian",
    "bounds": {{ "min": [0, 0, 0], "max": [0.02, 0.01, 0.2] }},
    "cells": [2, 1, 20],
    "boundaries": {{ "xmin": "sideA", "xmax": "sideB", "ymin": "sideC", "ymax": "sideD", "zmin": "floor", "zmax": "top" }}
  }},
  "physics": {{
    "gravity": [0, 0, -9.81],
    "fluid": {{ "nu": 1.5e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
    "buoyancy": "densityRatio"
  }},
  "patches": [
    {{
      "match": "top", "kind": "open",
      "U": {{ "type": "zeroGradient" }},
      "p": {{ "type": "fixedValue", "value": 0.0 }},
      "T": {{ "type": "inletOutlet", "inletValue": 293.15 }}
    }},
    {{ "match": "side.*", "kind": "symmetry" }},
    {{
      "match": "floor", "kind": "wall",
      "U": {{ "type": "fixedValue", "value": [0, 0, 0] }},
      "p": {{ "type": "zeroGradient" }},
      "T": {{ "type": "zeroGradient" }}
    }}
  ],
  "initial": {{ "U": [0, 0, 0], "T": 293.15, "p": 0.0 }},
  {},
  "run": {{ "endTime": 25.0, "deltaT": 0.02 }},
  "species": {{ "names": ["CO2", "AIR"], "inert": "AIR",{key}
    "W": {{ "CO2": 0.044009, "AIR": 0.0289647 }},
    "transport": {{ "D": {{ "CO2": 0.02 }} }},
    "initial": {{ "CO2": 0.0 }},
    "patches": [ {{ "match": "floor", "Y": {{ "CO2": {{ "type": "fixedValue", "value": 1.0 }} }} }},
                 {{ "match": "top", "Y": {{ "CO2": {{ "type": "fixedValue", "value": 0.0 }} }} }} ] }}
}}"#,
        numerics()
    )
}

/// `c_k` of (133.29) for a member of molar mass `w` against air, the
/// reference composition being pure air (`Y0 = 0`).
fn c_of(w: f64) -> f64 {
    (1.0 / w - 1.0 / W_AIR) / (1.0 / W_AIR)
}

/// **SPEC-LIT §133.14, T5.** A CO2 column held at rest by its floor wall
/// reaches the hydrostatic balance of the mixture density: (a) `U` vanishes;
/// (b) every vertical face's `p_N - p_P` is `h g_z (T_ref/T_v,f - 1)` with
/// `T_v = T (1 + c_CO2 Y)` (133.29)-(133.30); (c) the force is not vacuous
/// near the floor; (d) with the key false the body force reads `T` = `TRef`
/// only and `p` stays flat. Run to `t` = 25 s: the collocated scheme's
/// start-up odd-even mode decays only by viscosity (about `4 nu/h^2` = 0.6/s),
/// so a 5 s run ends with it still at max|U| 3.3e-4.
#[test]
fn composition_hydrostatic_column() {
    if Gpu::new(0).is_err() {
        return;
    }
    let single = cfg!(feature = "single");
    let args = ["-endTime", "25", "-deltaT", "0.02", "-check", "250"];
    let on = run_case(&write_mix_case("col_on", &column_case("")), &args).expect("the column runs (on)");
    let off = run_case(&write_mix_case("col_off", &column_case(r#" "compositionBuoyancy": false,"#)), &args)
        .expect("the column runs (off)");
    assert_eq!(on.steps, 1250);
    let (h, gz, c) = (0.01f64, -9.81f64, c_of(W_CO2));
    let faces = |end: &crate::RunEnd| -> (Vec<f64>, Vec<f64>) {
        let t = state(end, "T");
        let y = state(end, "CO2");
        let p = field_of(&end.final_flow, "p");
        let (mut want, mut got) = (Vec::new(), Vec::new());
        for i in 0..2 {
            for k in 0..19 {
                let (a, b) = (i + 2 * k, i + 2 * (k + 1));
                let tv = |q: usize| t[q] * (1.0 + c * y[q]);
                want.push(h * gz * (T_REF / ((tv(a) + tv(b)) / 2.0) - 1.0));
                got.push(p[b] - p[a]);
            }
        }
        (want, got)
    };
    let umax = |end: &crate::RunEnd| {
        ["Ux", "Uy", "Uz"]
            .iter()
            .flat_map(|n| field_of(&end.final_flow, n))
            .fold(0.0f64, |a, v| a.max(v.abs()))
    };
    let (want, got) = faces(&on);
    let (_, got_off) = faces(&off);
    let scale = want.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let resid = want.iter().zip(&got).fold(0.0f64, |a, (w, g)| a.max((w - g).abs()));
    let off_max = got_off.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let (u_on, u_off) = (umax(&on), umax(&off));
    let y_diff = state(&on, "CO2").iter().zip(state(&off, "CO2")).fold(0.0f64, |a, (p, q)| a.max((p - q).abs()));
    println!(
        "  [133.14] T5 on: max|U| {u_on:.3e}, max|got - want| {resid:.3e} of max|want| {scale:.4e}, \
         bottom face want {:.6e} got {:.6e}; off: max|U| {u_off:.3e}, max|dp| {off_max:.3e}; \
         max|Y_on - Y_off| {y_diff:.3e}",
        want[0], got[0]
    );
    // Diagnostic: the on - off pressure difference against `want`, which
    // isolates the composition body force from any residue of the start-up
    // mode common to both runs.
    let diff = want
        .iter()
        .zip(got.iter().zip(&got_off))
        .fold(0.0f64, |a, (w, (g, o))| a.max((w - (g - o)).abs()));
    println!("  [133.14] T5 diagnostic: max|(got_on - got_off) - want| {diff:.3e} of max|want| {scale:.4e}");
    let (u_tol, r_tol) = if single { (1.0e-4, 1.0e-3) } else { (1.0e-7, 1.0e-6) };
    assert!(u_on <= u_tol, "(a) max|U| {u_on:.3e} > {u_tol:e}");
    assert!(resid <= r_tol * scale, "(b) the face balance is off by {resid:.3e} > {r_tol:e} x {scale:.4e}");
    assert!(want[0] <= -0.03 && want[19] <= -0.03, "(c) the bottom faces' force {} / {} is not below -0.03", want[0], want[19]);
    assert!(off_max <= r_tol * scale, "(d) p is not flat with the key false: {off_max:.3e}");
}

/// T6's slot: 20 x 1 x 20 cells over 0.2 x 0.01 x 0.2 m, the member `x`
/// (molar mass `w`) entering pure at 0.05 m/s through a 4-cell window `jet`
/// on `xmin` centred at z 0.1, an open `outlet` on `xmax`, walls elsewhere.
fn jet_case(x: &str, w: f64, gravity: &str) -> String {
    format!(
        r#"{{
  "name": "jetSlot",
  "mesh": {{
    "kind": "cartesian",
    "bounds": {{ "min": [0, 0, 0], "max": [0.2, 0.01, 0.2] }},
    "cells": [20, 1, 20],
    "boundaries": {{ "xmin": "west", "xmax": "outlet", "ymin": "sideA", "ymax": "sideB", "zmin": "floor", "zmax": "top" }},
    "regions": [ {{ "name": "jet", "on": "xmin", "shape": {{ "kind": "box", "min": [-1, -1, 0.08], "max": [1, 1, 0.12] }} }} ]
  }},
  "physics": {{
    "gravity": {gravity},
    "fluid": {{ "nu": 1.5e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
    "buoyancy": "densityRatio"
  }},
  "patches": [
    {{
      "match": "jet", "kind": "inlet",
      "U": {{ "type": "fixedValue", "value": [0.05, 0, 0] }},
      "p": {{ "type": "zeroGradient" }},
      "T": {{ "type": "fixedValue", "value": 293.15 }}
    }},
    {{
      "match": "outlet", "kind": "open",
      "U": {{ "type": "zeroGradient" }},
      "p": {{ "type": "fixedValue", "value": 0.0 }},
      "T": {{ "type": "inletOutlet", "inletValue": 293.15 }}
    }},
    {{ "match": "side.*", "kind": "symmetry" }},
    {{
      "match": ".*", "kind": "wall",
      "U": {{ "type": "fixedValue", "value": [0, 0, 0] }},
      "p": {{ "type": "zeroGradient" }},
      "T": {{ "type": "zeroGradient" }}
    }}
  ],
  "initial": {{ "U": [0, 0, 0], "T": 293.15, "p": 0.0 }},
  {},
  "run": {{ "endTime": 0.3, "deltaT": 0.002 }},
  "species": {{ "names": ["{x}", "AIR"], "inert": "AIR",
    "W": {{ "{x}": {w:e}, "AIR": 0.0289647 }},
    "transport": {{ "Sc": {{ "{x}": 0.71 }} }},
    "initial": {{ "{x}": 0.0 }},
    "patches": [ {{ "match": "jet", "Y": {{ "{x}": {{ "type": "fixedValue", "value": 1.0 }} }} }} ] }}
}}"#,
        numerics()
    )
}

/// **SPEC-LIT §133.14, T6.** A light (NH3) and a heavy (CO2) jet into air at
/// rest: under gravity the member's mass centroid rises or sinks and its
/// mass-mean vertical velocity has the sign of `-(rho - rho_ref) g`; at
/// zero gravity the centroid stays on the slot's mid-plane.
#[test]
fn composition_buoyancy_moves_light_up_and_heavy_down() {
    if Gpu::new(0).is_err() {
        return;
    }
    let single = cfg!(feature = "single");
    let args = ["-endTime", "0.3", "-deltaT", "0.002", "-check", "50"];
    let metrics = |x: &str, w: f64, g: &str| -> (f64, f64) {
        let path = write_mix_case(&format!("jet_{x}"), &jet_case(x, w, g));
        let end = run_case(&path, &args).expect("the jet runs");
        assert_eq!(end.steps, 150);
        let rho = state(&end, "rho");
        let y = state(&end, x);
        let uz = field_of(&end.final_flow, "Uz");
        let (mut m, mut mz, mut mw) = (0.0f64, 0.0f64, 0.0f64);
        for c in 0..rho.len() {
            let z = ((c / 20) as f64 + 0.5) * 0.01;
            let mass = rho[c] * y[c];
            m += mass;
            mz += mass * z;
            mw += mass * uz[c];
        }
        (mz / m, mw / m)
    };
    let (nh3_g0, nh3_w0) = metrics("NH3", W_NH3, "[0, 0, 0]");
    let (co2_g0, co2_w0) = metrics("CO2", W_CO2, "[0, 0, 0]");
    let (nh3_z, nh3_w) = metrics("NH3", W_NH3, "[0, 0, -9.81]");
    let (co2_z, co2_w) = metrics("CO2", W_CO2, "[0, 0, -9.81]");
    println!(
        "  [133.14] T6 g = 0: NH3 z-0.1 {:.3e} w {nh3_w0:.3e}, CO2 z-0.1 {:.3e} w {co2_w0:.3e}; \
         g = -9.81: NH3 z-0.1 {:+.5} w {nh3_w:+.4}, CO2 z-0.1 {:+.5} w {co2_w:+.4} \
         (proxy +0.01535/+0.154, -0.01703/-0.178)",
        nh3_g0 - 0.1,
        co2_g0 - 0.1,
        nh3_z - 0.1,
        co2_z - 0.1
    );
    let z_tol = if single { 1.0e-5 } else { 1.0e-9 };
    assert!((nh3_g0 - 0.1).abs() <= z_tol, "NH3 at g = 0 left the mid-plane by {:.3e}", nh3_g0 - 0.1);
    assert!((co2_g0 - 0.1).abs() <= z_tol, "CO2 at g = 0 left the mid-plane by {:.3e}", co2_g0 - 0.1);
    assert!(nh3_z - 0.1 >= 0.005 && nh3_w >= 0.05, "NH3 did not rise: z-0.1 {} w {nh3_w}", nh3_z - 0.1);
    assert!(co2_z - 0.1 <= -0.005 && co2_w <= -0.05, "CO2 did not sink: z-0.1 {} w {co2_w}", co2_z - 0.1);
}

/// T8's column: [`column_case`] with a RAS k-epsilon block, the `floor` an
/// inlet at rest (no wall function) holding `k` 1e-4 and `epsilon` 1e-5,
/// run 200 steps to t = 1 s.
fn turbulent_column_case(key: &str) -> String {
    // The case's own `patches` comes first; the species block's is left.
    column_case(key)
        .replacen(
            r#"  "patches": ["#,
            r#"  "turbulence": { "kind": "RAS", "model": "kEpsilon", "wallFunctions": { "kappa": 0.41, "E": 9.8 } },
  "patches": ["#,
            1,
        )
        .replace(
            r#""T": { "type": "inletOutlet", "inletValue": 293.15 }"#,
            r#""T": { "type": "inletOutlet", "inletValue": 293.15 },
      "k": { "type": "zeroGradient" },
      "epsilon": { "type": "zeroGradient" }"#,
        )
        .replace(
            r#""match": "floor", "kind": "wall",
      "U": { "type": "fixedValue", "value": [0, 0, 0] },
      "p": { "type": "zeroGradient" },
      "T": { "type": "zeroGradient" }"#,
            r#""match": "floor", "kind": "inlet",
      "U": { "type": "fixedValue", "value": [0, 0, 0] },
      "p": { "type": "zeroGradient" },
      "T": { "type": "fixedValue", "value": 293.15 },
      "k": { "type": "fixedValue", "value": 1e-4 },
      "epsilon": { "type": "fixedValue", "value": 1e-5 }"#,
        )
        .replace(
            r#""initial": { "U": [0, 0, 0], "T": 293.15, "p": 0.0 }"#,
            r#""initial": { "U": [0, 0, 0], "T": 293.15, "p": 0.0, "k": 1e-4, "epsilon": 1e-5 }"#,
        )
}

/// **SPEC-LIT §133.14, T8.** In T5's stably stratified CO2 column with
/// k-epsilon, (133.31)'s `G_b` is negative: the turbulence kinetic energy
/// with composition buoyancy on ends below the run with the key false.
#[test]
fn composition_buoyancy_damps_k_in_a_stable_column() {
    if Gpu::new(0).is_err() {
        return;
    }
    let on_case = turbulent_column_case("");
    assert!(on_case.contains(r#""kind": "inlet""#) && on_case.contains("kEpsilon"), "the edits applied");
    let args = ["-endTime", "1", "-deltaT", "0.005", "-check", "100"];
    let on = run_snap(&write_mix_case("kcol_on", &on_case), &args).expect("the k column runs (on)");
    let off = run_snap(&write_mix_case("kcol_off", &turbulent_column_case(r#" "compositionBuoyancy": false,"#)), &args)
        .expect("the k column runs (off)");
    let k_on: f64 = field_of(&on.snapshot, "k").iter().sum();
    let k_off: f64 = field_of(&off.snapshot, "k").iter().sum();
    let rel = (k_off - k_on) / k_off;
    println!("  [133.14] T8 sum k: on {k_on:.6e}, off {k_off:.6e}, (off - on)/off {rel:.4e}");
    assert!(k_on < k_off && rel >= 1.0e-2, "composition buoyancy did not damp k: on {k_on:e} off {k_off:e}");
}

/// Every array of `final_state` and `final_flow` of `a` and `b`, bit for
/// bit; the first difference panics naming the field and the cell.
fn assert_bitwise(what: &str, a: &crate::RunEnd, b: &crate::RunEnd) {
    for (la, lb) in [(&a.final_state, &b.final_state), (&a.final_flow, &b.final_flow)] {
        assert_eq!(la.len(), lb.len(), "{what}: the readouts differ in length");
        for ((na, va), (nb, vb)) in la.iter().zip(lb.iter()) {
            assert_eq!(na, nb, "{what}: the readouts differ in order");
            assert_eq!(va.len(), vb.len(), "{what}: {na} differs in length");
            for (c, (x, y)) in va.iter().zip(vb).enumerate() {
                assert!(x.to_bits() == y.to_bits(), "{what}: {na} differs at cell {c}: {x:e} vs {y:e}");
            }
        }
    }
}

/// **SPEC-LIT §133.14, T9.** An equal-W tracer under gravity along the duct,
/// at `T` 300 K != `TRef` (the body force is not zero): `T_v` is built
/// with `c = 0` and equals `T` bit for bit, so the run with the key absent
/// is bitwise the run with the key false.
#[test]
fn equal_w_tracer_under_gravity_is_bitwise() {
    if Gpu::new(0).is_err() {
        return;
    }
    let args = ["-endTime", "0.2", "-deltaT", "0.01", "-check", "50"];
    let on = duct_case(TRACER, "[-9.81, 0, 0]", 0.2, 0.01);
    let off = duct_case(&TRACER.replace(r#""inert": "AIR","#, r#""inert": "AIR", "compositionBuoyancy": false,"#), "[-9.81, 0, 0]", 0.2, 0.01);
    assert_ne!(on, off, "the key is in the off case");
    let a = run_case(&write_mix_case("tr_on", &on), &args).expect("the tracer runs (on)");
    let b = run_case(&write_mix_case("tr_off", &off), &args).expect("the tracer runs (off)");
    assert_eq!(a.steps, 20);
    assert!(!a.final_flow.is_empty() && !a.final_state.is_empty());
    assert_bitwise("T9", &a, &b);
    println!("  [133.14] T9 key absent == key false, bitwise over {} + {} arrays", a.final_state.len(), a.final_flow.len());
}

/// T10's box: 4 x 1 x 1 cells over 0.1 m, `xmax` open with `T`
/// zeroGradient, walls elsewhere, 30 % NH3 in air at 300 K, gravity zero;
/// `cp` the `species.cp` entry (empty: none).
fn heated_box_case(cp: &str) -> String {
    format!(
        r#"{{
  "name": "heatedBox",
  "mesh": {{
    "kind": "cartesian",
    "bounds": {{ "min": [0, 0, 0], "max": [0.1, 0.1, 0.1] }},
    "cells": [4, 1, 1],
    "boundaries": {{ "xmin": "w0", "xmax": "outlet", "ymin": "w1", "ymax": "w2", "zmin": "w3", "zmax": "w4" }}
  }},
  "physics": {{
    "gravity": [0, 0, 0],
    "fluid": {{ "nu": 1.5e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
    "buoyancy": "densityRatio"
  }},
  "patches": [
    {{
      "match": "outlet", "kind": "open",
      "U": {{ "type": "zeroGradient" }},
      "p": {{ "type": "fixedValue", "value": 0.0 }},
      "T": {{ "type": "zeroGradient" }}
    }},
    {{
      "match": ".*", "kind": "wall",
      "U": {{ "type": "fixedValue", "value": [0, 0, 0] }},
      "p": {{ "type": "zeroGradient" }},
      "T": {{ "type": "zeroGradient" }}
    }}
  ],
  "initial": {{ "U": [0, 0, 0], "T": 300.0, "p": 0.0 }},
  {},
  "run": {{ "endTime": 0.01, "deltaT": 0.01 }},
  "species": {{ "names": ["NH3", "AIR"], "inert": "AIR",{cp}
    "W": {{ "NH3": 0.017031, "AIR": 0.0289647 }},
    "transport": {{ "D": {{ "NH3": 2.0e-5 }} }},
    "initial": {{ "NH3": 0.3 }} }}
}}"#,
        numerics()
    )
}

/// **SPEC-LIT §133.14, T10.** A uniform 30 % NH3 box heated by 1e5 W/m3 for
/// one step of 0.01 s rises by `q dt/(rho^0 cp_mix)` with (133.32)'s
/// `cp_mix = 0.3 x 2093.4 + 0.7 x 1006`, and by `q dt/(rho^0 1006)` without
/// `species.cp`.
#[test]
fn per_member_cp_heats_by_the_mixture_cp() {
    if Gpu::new(0).is_err() {
        return;
    }
    let single = cfg!(feature = "single");
    let args = ["-heaterPower", "100", "-endTime", "0.01", "-deltaT", "0.01", "-check", "1"];
    let cp = r#" "cp": { "NH3": 2093.4, "AIR": 1006 },"#;
    let a = run_case(&write_mix_case("heat_cp", &heated_box_case(cp)), &args).expect("the box runs (cp)");
    let b = run_case(&write_mix_case("heat_nocp", &heated_box_case("")), &args).expect("the box runs (no cp)");
    assert_eq!(a.steps, 1);
    let (ta, tb) = (state(&a, "T"), state(&b, "T"));
    let tol = if single { 1.0e-4 } else { 1.0e-10 };
    let ea = ta.iter().fold(0.0f64, |m, t| m.max((t - 300.77206715207325).abs()));
    let eb = tb.iter().fold(0.0f64, |m, t| m.max((t - 301.0224287289613).abs()));
    println!(
        "  [133.14] T10 T^1 with cp {:.14} (err {ea:.3e}), without {:.14} (err {eb:.3e}), rise ratio {:.10}",
        ta[0],
        tb[0],
        (tb[0] - 300.0) / (ta[0] - 300.0)
    );
    assert!(ea <= tol, "with species.cp T^1 is off 300.77206715207325 by {ea:.3e}");
    assert!(eb <= tol, "without species.cp T^1 is off 301.0224287289613 by {eb:.3e}");
}

/// **SPEC-LIT §133.14, T11.** Cold (250 K) ammonia entering the 300 K duct:
/// (a) its own `cp` (A) moves `T` from the one-`cp` run (B) by more than
/// 0.5 K and (133.17)'s meter is positive (the source is negative; the
/// budget reports `-sum q V`); (b) equal `cp` (C) is B to the closure's
/// rounding. The per-member enthalpy mixing line is printed, not asserted
/// (decision 11: the T form carries the enthalpy of the laminar flux only).
#[test]
fn cold_ammonia_mixes_by_its_own_cp() {
    if Gpu::new(0).is_err() {
        return;
    }
    let single = cfg!(feature = "single");
    let species = |cp: &str| {
        format!(
            r#""species": {{ "names": ["NH3", "AIR"], "inert": "AIR",{cp}
    "W": {{ "NH3": 0.017031, "AIR": 0.0289647 }},
    "transport": {{ "D": {{ "NH3": 2.0e-5 }} }},
    "initial": {{ "NH3": 0.0 }},
    "patches": [ {{ "match": "inlet", "Y": {{ "NH3": {{ "type": "fixedValue", "value": 1.0 }} }} }} ] }}"#
        )
    };
    let cold = |cp: &str| {
        let text = duct_case(&species(cp), "[0, 0, 0]", 2.0, 0.01);
        let inlet_t = r#""T": { "type": "fixedValue", "value": 300.0 }"#;
        assert_eq!(text.matches(inlet_t).count(), 1, "the inlet T is the one fixedValue T");
        // The pressure solve is PCG + DIC here, not duct_case's PBiCGStab:
        // with the cold NH3 inlet PBiCGStab + DIC breaks down on this p
        // matrix in the first step, with or without species.cp (an odd-even
        // U of 1e2-1e8 x the duct's speed, erratic in the inlet T), and PCG
        // solves the same symmetric system (T20-SPC-02's run).
        let p_bicg = r#""match": "p", "solver": "PBiCGStab""#;
        assert_eq!(text.matches(p_bicg).count(), 1, "one p solver entry");
        text.replace(inlet_t, r#""T": { "type": "fixedValue", "value": 250.0 }"#)
            .replace(p_bicg, r#""match": "p", "solver": "PCG""#)
    };
    let args = ["-endTime", "2.0", "-deltaT", "0.01", "-check", "50"];
    let a = run_case(&write_mix_case("cold_a", &cold(r#" "cp": { "NH3": 2093.4, "AIR": 1006 },"#)), &args)
        .expect("the cold duct runs (A)");
    let b = run_case(&write_mix_case("cold_b", &cold("")), &args).expect("the cold duct runs (B)");
    let c = run_case(&write_mix_case("cold_c", &cold(r#" "cp": { "NH3": 1006, "AIR": 1006 },"#)), &args)
        .expect("the cold duct runs (C)");
    assert_eq!(a.steps, 200);
    let (ta, tb, tc) = (state(&a, "T"), state(&b, "T"), state(&c, "T"));
    let (ya, yb) = (state(&a, "NH3"), state(&b, "NH3"));
    let d_ab = ta.iter().zip(&tb).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
    let d_cb = tc.iter().zip(&tb).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
    let meter = a.budget.expect("the budget is computed every run").enthalpy_diffusion_w;
    let meter_b = b.budget.expect("the budget is computed every run").enthalpy_diffusion_w;
    let (cp_n, cp_a) = (2093.4f64, 1006.0f64);
    let line = |y: f64, cn: f64| (y * cn * 250.0 + (1.0 - y) * cp_a * 300.0) / (y * cn + (1.0 - y) * cp_a);
    let dev = |t: &[f64], y: &[f64], cn: f64| {
        t.iter()
            .zip(y)
            .filter(|(_, y)| **y > 0.1 && **y < 0.9)
            .fold(0.0f64, |m, (t, y)| m.max((t - line(*y, cn)).abs()))
    };
    let (dev_a, dev_b) = (dev(&ta, &ya, cp_n), dev(&tb, &yb, cp_a));
    println!(
        "  [133.14] T11 max|T_A - T_B| {d_ab:.4} K, A's (133.17) meter {meter:.6e} W (B {meter_b:e}), \
         max|T_C - T_B| {d_cb:.3e} K; mixing line (printed, not asserted): A {dev_a:.4} K, B {dev_b:.4} K"
    );
    assert!(d_ab > 0.5, "(a) species.cp moved T by only {d_ab:.4} K");
    assert!(meter.is_finite() && meter > 0.0, "(a) the enthalpy-diffusion meter is {meter:e}");
    let tol = if single { 2.0e-3 } else { 1.0e-9 };
    assert!(d_cb <= tol, "(b) equal cp moved T by {d_cb:.3e} K");
}

// ==========================================================================
//  SPEC-LIT §133.15: sources, regions, timed inlets, steady runs, restarts
//  (T20-SPC-03)
// ==========================================================================

/// The numerics of the §133.15 fixtures: PCG + DIC for `p` (PBiCGStab +
/// DIC broke down on an NH3 duct's `p` in T11), `tol()`, `relTol` 0,
/// bounded upwind `T` and `Yi`; steady is SIMPLE with relaxation U 0.7,
/// p 0.3, T 1, Yi 1, transient PIMPLE with every relaxation 1.
fn numerics_pcg(steady: bool) -> String {
    let tol = tol();
    let (algo, ddt, relax) = if steady {
        (r#"{ "kind": "SIMPLE" }"#, "steadyState", r#"{ "U": 0.7, "p": 0.3, "T": 1.0, "Yi": 1.0 }"#)
    } else {
        (r#"{ "kind": "PIMPLE", "correctors": 2 }"#, "Euler", r#"{ "U": 1.0, "p": 1.0, "T": 1.0, "Yi": 1.0 }"#)
    };
    format!(
        r#""numerics": {{
    "algorithm": {algo},
    "ddt": "{ddt}",
    "div": {{ "default": "Gauss upwind", "div(phi,U)": "Gauss upwind", "div(phi,T)": "bounded Gauss upwind", "div(phi,Yi)": "bounded Gauss upwind" }},
    "grad": "Gauss linear",
    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
    "relaxation": {relax},
    "solvers": [
      {{ "match": "p", "solver": "PCG", "preconditioner": "DIC", "tolerance": {tol:e}, "relTol": 0.0, "maxIter": 1000 }},
      {{ "match": "U", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": {tol:e}, "relTol": 0.0, "maxIter": 1000 }},
      {{ "match": "T", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": {tol:e}, "relTol": 0.0, "maxIter": 1000 }},
      {{ "match": "Yi", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": {tol:e}, "relTol": 0.0, "maxIter": 1000 }}
    ]
  }}"#
    )
}

/// An `n x 1 x 1` duct over 1 m x 0.01 m x 0.01 m, symmetric sides, `T`
/// 300 K, gravity 0: `inlet` `Some(u)` makes `xmin` an inlet at `u` m/s
/// (`T` 300), `None` a wall at rest; `xmax` is open (`p` 0, `T`
/// inletOutlet 300). `species` is the block's JSON (may be empty).
fn source_duct_case(species: &str, n: usize, inlet: Option<f64>, numerics: &str) -> String {
    let (xmin, u0) = match inlet {
        Some(u) => (
            format!(
                r#"{{ "match": "inlet", "kind": "inlet", "U": {{ "type": "fixedValue", "value": [{u}, 0, 0] }},
      "p": {{ "type": "zeroGradient" }}, "T": {{ "type": "fixedValue", "value": 300.0 }} }}"#
            ),
            u,
        ),
        None => (
            r#"{ "match": "inlet", "kind": "wall", "U": { "type": "fixedValue", "value": [0, 0, 0] },
      "p": { "type": "zeroGradient" }, "T": { "type": "zeroGradient" } }"#
                .to_string(),
            0.0,
        ),
    };
    format!(
        r#"{{
  "name": "sourceDuct",
  "mesh": {{
    "kind": "cartesian",
    "bounds": {{ "min": [0, 0, 0], "max": [1.0, 0.01, 0.01] }},
    "cells": [{n}, 1, 1],
    "boundaries": {{ "xmin": "inlet", "xmax": "outlet", "ymin": "sideA", "ymax": "sideB", "zmin": "sideC", "zmax": "sideD" }}
  }},
  "physics": {{
    "gravity": [0, 0, 0],
    "fluid": {{ "nu": 1.5e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 300.0 }},
    "buoyancy": "densityRatio"
  }},
  "patches": [
    {xmin},
    {{ "match": "outlet", "kind": "open", "U": {{ "type": "zeroGradient" }},
      "p": {{ "type": "fixedValue", "value": 0.0 }}, "T": {{ "type": "inletOutlet", "inletValue": 300.0 }} }},
    {{ "match": "side.*", "kind": "symmetry" }}
  ],
  "initial": {{ "U": [{u0}, 0, 0], "T": 300.0, "p": 0.0 }},
  {numerics},
  "run": {{ "endTime": 1.0, "deltaT": 0.01 }}{species}
}}"#
    )
}

/// The NH3/AIR block of the source ducts (`D_NH3` 2e-5, NH3 initial 0)
/// with `patches` and `extra` (e.g. `"sources": [...]`) spliced in.
fn nh3_block(patches: &str, extra: &str) -> String {
    format!(
        r#",
  "species": {{ "names": ["NH3", "AIR"], "inert": "AIR",
    "W": {{ "NH3": 0.017031, "AIR": 0.0289647 }},
    "transport": {{ "D": {{ "NH3": 2.0e-5 }} }},
    "initial": {{ "NH3": 0.0 }},
    "patches": [{patches}]{extra} }}"#
    )
}

/// One `species.sources` entry of `m` kg/s of `sp` over x in `[x0, x1]`,
/// y and z enclosing the duct.
fn source_entry(sp: &str, x0: f64, x1: f64, m: f64) -> String {
    format!(r#"{{ "species": "{sp}", "box": {{ "min": [{x0}, -1, -1], "max": [{x1}, 1, 1] }}, "massFlow": {m:e} }}"#)
}

/// Every boundary face's flux summed, in f64 (wall and symmetry faces
/// carry 0), from `RunEnd::snapshot`'s `phiB`.
fn outflow(end: &crate::RunEnd) -> f64 {
    field_of(&end.snapshot, "phiB").iter().sum()
}

/// The max of `|a - b|` over two arrays.
fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
}

/// S1/S2's forward-Euler twin of a source over the whole open duct at rest
/// (DERIVED from the code: the bounded mass-weighted Euler row with `rho` and
/// `rho°` both `EOS(Y^n)` and the explicit dilution).
fn source_twin(dt: f64, steps: usize, m3: f64) -> f64 {
    let mut y = 0.0f64;
    for _ in 0..steps {
        let rho = P0 / (R_U * 300.0 * (y / W_NH3 + (1.0 - y) / W_AIR));
        y += dt * m3 * (1.0 - y) / rho;
    }
    y
}

/// **SPEC-LIT §133.15, S1** ((133.33)-(133.37)). A source of 1e-5 kg/s of
/// NH3 over the whole of a 20-cell open duct at rest (`mdot'''` 0.1
/// kg/(m3 s)), to t = 1 s at dt 0.02 and 0.01: (a) `Y` uniform; (b) the
/// forward-Euler twin; (c) (133.36) with a first-order error; (d) `T`
/// stays 300 K; (e) the closure; (f) (133.37)'s outflow.
#[test]
fn a_uniform_source_fills_an_open_duct() {
    if Gpu::new(0).is_err() {
        return;
    }
    let single = cfg!(feature = "single");
    let block = nh3_block("", &format!(r#", "sources": [ {} ]"#, source_entry("NH3", -1.0, 2.0, 1.0e-5)));
    let text = source_duct_case(&block, 20, None, &numerics_pcg(false));
    let exact = 0.08377901680204669f64;
    let mut errs = Vec::new();
    for (dt, want) in [(0.02f64, 0.08380410557658272f64), (0.01, 0.0837915652235842)] {
        let dts = format!("{dt}");
        let end = run_snap(&write_mix_case(&format!("s1_{dt}"), &text), &["-endTime", "1", "-deltaT", &dts, "-check", "100"])
            .expect("the source duct runs");
        let steps = (1.0 / dt).round() as usize;
        assert_eq!(end.steps, steps);
        let y = state(&end, "NH3");
        let air = state(&end, "AIR");
        let t = state(&end, "T");
        let (lo, hi) = y.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
        let tw = source_twin(f64::from(dt as ofgpu::Scalar), steps, 0.1);
        let dev = y.iter().fold(0.0f64, |m, v| m.max((v - tw).abs()));
        let t_dev = t.iter().fold(0.0f64, |m, v| m.max((v - 300.0).abs()));
        let sum = y.iter().zip(&air).fold(0.0f64, |m, (a, b)| m.max((a + b - 1.0).abs()));
        let phi = outflow(&end);
        let phi_want = 1.4454353721938934e-5;
        let phi_rel = (phi - phi_want).abs() / phi_want;
        let e = hi - exact;
        errs.push(e);
        println!(
            "  [133.15] S1 dt {dt}: Y [{lo:.15e}, {hi:.15e}] (twin {tw:.15e}, values.py {want:.15e}), \
             |Y - twin| {dev:.3e}, e(dt) {e:.4e}, max|T - 300| {t_dev:.3e}, closure {sum:.3e}, \
             sum phiB {phi:.10e} (rel {phi_rel:.3e})"
        );
        let (u_tol, tw_tol, t_tol, s_tol, p_tol) =
            if single { (1e-7, 2e-6, 2e-3, 3e-8, 1e-5) } else { (1e-14, 1e-11, 1e-9, 1e-15, 1e-9) };
        // A miss proceeds (house rule): printed MISSED with its value; f64
        // asserts every row, the single build prints its misses.
        let gate = |ok: bool, msg: String| {
            if !ok {
                println!("  [133.15] S1 dt {dt} MISSED: {msg}");
                assert!(single, "{msg}");
            }
        };
        gate(hi - lo <= u_tol, format!("(a) Y is not uniform: max - min {:.3e} > {u_tol:e}", hi - lo));
        gate(dev <= tw_tol, format!("(b) |Y - twin| {dev:.3e} > {tw_tol:e}"));
        gate(t_dev <= t_tol, format!("(d) max|T - 300| {t_dev:.3e} > {t_tol:e}"));
        gate(sum <= s_tol, format!("(e) closure {sum:.3e} > {s_tol:e}"));
        gate(phi_rel <= p_tol, format!("(f) sum phiB {phi:e} vs {phi_want:e}: rel {phi_rel:.3e} > {p_tol:e}"));
    }
    let ratio = errs[0] / errs[1];
    println!("  [133.15] S1 (c) e(0.02)/e(0.01) = {ratio:.5} (values.py 1.99936)");
    if !single {
        assert!((1.9..=2.1).contains(&ratio), "(c) the error ratio {ratio} is not first order");
    }
}

/// **SPEC-LIT §133.15, S2** ((133.34)). S1's duct at dt 0.02 to t = 1 s with
/// three members NH3, CO2 (initial 0.2), AIR: (a) the dilution invariant
/// `Y_CO2/(1 - Y_NH3) = 0.2` in every cell; (b) S1's outflow (it depends on
/// `W_NH3` only); (c) `Y_NH3 > 0.07`.
#[test]
fn a_source_dilutes_every_other_member() {
    if Gpu::new(0).is_err() {
        return;
    }
    let single = cfg!(feature = "single");
    let block = format!(
        r#",
  "species": {{ "names": ["NH3", "CO2", "AIR"], "inert": "AIR",
    "W": {{ "NH3": 0.017031, "CO2": 0.044009, "AIR": 0.0289647 }},
    "transport": {{ "D": {{ "NH3": 2.0e-5, "CO2": 2.0e-5 }} }},
    "initial": {{ "NH3": 0.0, "CO2": 0.2 }},
    "sources": [ {} ] }}"#,
        source_entry("NH3", -1.0, 2.0, 1.0e-5)
    );
    let text = source_duct_case(&block, 20, None, &numerics_pcg(false));
    let end = run_snap(&write_mix_case("s2", &text), &["-endTime", "1", "-deltaT", "0.02", "-check", "100"])
        .expect("the three-member source duct runs");
    assert_eq!(end.steps, 50);
    let (yn, yc) = (state(&end, "NH3"), state(&end, "CO2"));
    let inv = yn.iter().zip(&yc).fold(0.0f64, |m, (n, c)| m.max((c / (1.0 - n) - 0.2).abs()));
    let phi = outflow(&end);
    let phi_rel = (phi - 1.4454353721938934e-5).abs() / 1.4454353721938934e-5;
    println!(
        "  [133.15] S2 Y_NH3 {:.12e} Y_CO2 {:.12e} (values.py 0.0785 / 0.1843), max|Y_CO2/(1 - Y_NH3) - 0.2| {inv:.3e}, \
         sum phiB rel {phi_rel:.3e}",
        yn[0], yc[0]
    );
    let (i_tol, p_tol) = if single { (1e-6, 1e-5) } else { (1e-12, 1e-9) };
    assert!(inv <= i_tol, "(a) the dilution invariant is off by {inv:.3e}");
    assert!(phi_rel <= p_tol, "(b) sum phiB rel {phi_rel:.3e}");
    assert!(yn.iter().all(|v| *v > 0.07), "(c) Y_NH3 {} is not above 0.07", yn[0]);
}

/// **SPEC-LIT §133.15, I1.** `species.regions` in [`duct_case`]'s duct
/// (100 cells): `[0.2, 0.4]` NH3 0.5 then `[0.3, 0.35]` NH3 0.25, the later
/// winning; one step of 1e-8 s.
#[test]
fn species_regions_start_where_they_say() {
    if Gpu::new(0).is_err() {
        return;
    }
    let block = r#""species": { "names": ["NH3", "AIR"], "inert": "AIR",
    "W": { "NH3": 0.017031, "AIR": 0.0289647 },
    "transport": { "D": { "NH3": 2.0e-5 } },
    "initial": { "NH3": 0.0 },
    "regions": [ { "box": { "min": [0.2, -1, -1], "max": [0.4, 1, 1] }, "Y": { "NH3": 0.5 } },
                 { "box": { "min": [0.3, -1, -1], "max": [0.35, 1, 1] }, "Y": { "NH3": 0.25 } } ],
    "patches": [ { "match": "inlet", "Y": { "NH3": { "type": "fixedValue", "value": 0.0 } } } ] }"#;
    let path = write_mix_case("i1", &duct_case(block, "[0, 0, 0]", 1e-8, 1e-8));
    let end = run_case(&path, &["-endTime", "1e-8", "-deltaT", "1e-8", "-check", "1"]).expect("the region duct runs");
    assert_eq!(end.steps, 1);
    let y = state(&end, "NH3");
    let (mut n25, mut n50, mut worst) = (0, 0, 0.0f64);
    for (c, v) in y.iter().enumerate() {
        let x = (c as f64 + 0.5) * 0.01;
        let want = if (0.3..=0.35).contains(&x) {
            n25 += 1;
            0.25
        } else if (0.2..=0.4).contains(&x) {
            n50 += 1;
            0.5
        } else {
            0.0
        };
        worst = worst.max((v - want).abs());
    }
    println!("  [133.15] I1 {n25} cells at 0.25, {n50} at 0.5, max|Y - want| {worst:.3e}");
    assert_eq!((n25, n50), (5, 15));
    assert!(worst <= 1e-6, "a region did not start where it says: {worst:.3e}");
}

/// One member's boundary readout (`<name>:b`) of `RunEnd::snapshot`.
fn boundary_of(end: &crate::RunEnd, name: &str) -> Vec<f64> {
    field_of(&end.snapshot, &format!("{name}:b"))
}

/// **SPEC-LIT §133.15, F1** (§120.1's timed path). T1's tracer duct with the
/// inlet `uniformFixedValue` table `[[0, 0], [1, 1]]`, 50 steps of 0.01 s:
/// (a) the inlet face holds the run's end time; (b) every cell against
/// [`twin_with`] at `g(t) = min(t, 1)`.
#[test]
fn a_timed_inlet_follows_its_table() {
    if Gpu::new(0).is_err() {
        return;
    }
    let single = cfg!(feature = "single");
    let timed = TRACER.replace(
        r#"{ "type": "fixedValue", "value": 1.0 }"#,
        r#"{ "type": "uniformFixedValue", "uniformValue": { "type": "table", "values": [[0, 0], [1, 1]] } }"#,
    );
    assert_ne!(timed, TRACER);
    let path = write_mix_case("f1", &duct_case(&timed, "[0, 0, 0]", 0.5, 0.01));
    let end = run_snap(&path, &["-endTime", "0.5", "-deltaT", "0.01", "-check", "50"]).expect("the timed duct runs");
    assert_eq!(end.steps, 50);
    let t: f64 = (0..50).fold(0.0f64, |a, _| a + f64::from(0.01 as ofgpu::Scalar));
    let b = boundary_of(&end, "TRACER");
    let face = b[0];
    let (ulps, a_ok) = if single {
        let want = t as f32;
        let d = (face as f32).to_bits().abs_diff(want.to_bits());
        (u64::from(d), d <= 1)
    } else {
        let d = face.to_bits().abs_diff(t.to_bits());
        (d, d <= 4)
    };
    let y = state(&end, "TRACER");
    let tw = twin_with(100, 1.0, 0.1, 0.01, 0.01, 50, |s| s.min(1.0));
    let dev = max_diff(&y, &tw);
    println!("  [133.15] F1 (a) inlet face {face:.17e} vs t {t:.17e} ({ulps} ulp); (b) max|Y - twin| {dev:.3e}");
    assert!(a_ok, "(a) the inlet face {face:e} is {ulps} ulp off t {t:e}");
    let tol = if single { 2e-4 } else { 1e-9 };
    assert!(dev <= tol, "(b) max|Y - twin| {dev:.3e} > {tol:e}");
}

/// **SPEC-LIT §133.15, F2.** NH3 into the duct at 0.3, 10 steps: `fixedValue
/// 0.3`, `uniformFixedValue {constant 0.3}` and a flat table run bitwise.
#[test]
fn a_constant_timed_inlet_is_bitwise_its_fixed_value() {
    if Gpu::new(0).is_err() {
        return;
    }
    let base = NH3_AIR.replace(r#""initial": { "NH3": 0.3 }"#, r#""initial": { "NH3": 0.0 }"#);
    let fixed = r#"{ "type": "fixedValue", "value": 0.3 }"#;
    assert!(base.contains(fixed));
    let args = ["-endTime", "0.1", "-deltaT", "0.01", "-check", "10"];
    let run = |tag: &str, bc: &str| {
        // PCG + DIC for p, as every §133.15 fixture (PBiCGStab + DIC breaks
        // down on this duct's step of ammonia, SPC-02's T11).
        let text = duct_case(&base.replace(fixed, bc), "[0, 0, 0]", 0.1, 0.01)
            .replace(r#""match": "p", "solver": "PBiCGStab""#, r#""match": "p", "solver": "PCG""#);
        assert!(text.contains(r#""solver": "PCG""#));
        run_case(&write_mix_case(tag, &text), &args)
            .expect("the NH3 duct runs")
    };
    let a = run("f2_fixed", fixed);
    let b = run("f2_const", r#"{ "type": "uniformFixedValue", "uniformValue": { "type": "constant", "value": 0.3 } }"#);
    let c = run(
        "f2_table",
        r#"{ "type": "uniformFixedValue", "uniformValue": { "type": "table", "values": [[0, 0.3], [10, 0.3]] } }"#,
    );
    assert_eq!(a.steps, 10);
    assert!(state(&a, "NH3").iter().any(|v| *v > 0.0), "ammonia entered");
    assert_bitwise("F2 constant", &a, &b);
    assert_bitwise("F2 table", &a, &c);
    println!("  [133.15] F2 fixedValue == constant == flat table, bitwise over {} + {} arrays", a.final_state.len(), a.final_flow.len());
}

/// ST1's duct: 50 cells, `xmin` an inlet at 0.5 m/s with NH3 0, 1e-6 kg/s
/// of NH3 over x in [0.3, 0.4] (5 cells); `species` false drops the block.
fn st1_case(steady: bool, species: bool) -> String {
    let block = if species {
        nh3_block(
            r#"{ "match": "inlet", "Y": { "NH3": { "type": "fixedValue", "value": 0.0 } } }"#,
            &format!(r#", "sources": [ {} ]"#, source_entry("NH3", 0.3, 0.4, 1.0e-6)),
        )
    } else {
        String::new()
    };
    source_duct_case(&block, 50, Some(0.5), &numerics_pcg(steady))
}

/// **SPEC-LIT §133.15, ST1.** ST1's duct steady (`-iters 400`, SIMPLE) and
/// transient (`-endTime 20 -deltaT 0.02`, the same text with PIMPLE/Euler
/// numerics) reach one fixed point: in 1-D the face fluxes are continuity's
/// alone, so both solve the same discrete species equations.
#[test]
fn a_steady_mixture_reaches_the_transient_fixed_point() {
    if Gpu::new(0).is_err() {
        return;
    }
    let single = cfg!(feature = "single");
    let s = run_case(&write_mix_case("st1_s", &st1_case(true, true)), &["-iters", "400", "-check", "100"])
        .expect("the steady source duct runs");
    assert_eq!(s.steps, 400);
    let path = write_mix_case("st1_t", &st1_case(false, true));
    let t19 = run_case(&path, &["-endTime", "19", "-deltaT", "0.02", "-check", "500"]).expect("the transient duct runs (19 s)");
    let t = run_case(&path, &["-endTime", "20", "-deltaT", "0.02", "-check", "500"]).expect("the transient duct runs (20 s)");
    assert_eq!(t.steps, 1000);
    let (ys, yt, y19) = (state(&s, "NH3"), state(&t, "NH3"), state(&t19, "NH3"));
    let diff = max_diff(&ys, &yt);
    let settle = max_diff(&yt, &y19);
    let balance = 0.01671397147632255f64;
    let tail: Vec<String> = ys[45..].iter().map(|v| format!("{v:.12e}")).collect();
    println!(
        "  [133.15] ST1 max|Y_steady - Y_transient| {diff:.3e}; the transient's last-second change {settle:.3e}; \
         last 5 cells steady [{}] against massFlow/(rho_in U A + massFlow) = {balance}",
        tail.join(", ")
    );
    if settle > 1e-12 {
        println!("  [133.15] ST1 NOTE: the transient's last second changed Y by {settle:.3e} > 1e-12");
    }
    let tol = if single { 2e-5 } else { 1e-9 };
    assert!(diff <= tol, "max|Y_steady - Y_transient| {diff:.3e} > {tol:e}");
}

/// **SPEC-LIT §133.15, R1.** ST1's steady case: 50 iterations, a checkpoint,
/// 50 more from it (B) against 100 straight (C), bitwise.
#[test]
fn a_steady_species_restart_is_bitwise() {
    if Gpu::new(0).is_err() {
        return;
    }
    let text = st1_case(true, true);
    let a = write_mix_case("r1_a", &text);
    run_case(&a, &["-iters", "50", "-restartWrite", "50", "-check", "100"]).expect("A runs");
    let mcr = a.with_file_name("case_jsonc").join("restart.mcr").to_string_lossy().to_string();
    let b = run_case(&write_mix_case("r1_b", &text), &["-restartFrom", mcr.as_str(), "-iters", "50", "-check", "100"])
        .expect("B runs from A's checkpoint");
    let c = run_case(&write_mix_case("r1_c", &text), &["-iters", "100", "-check", "100"]).expect("C runs");
    assert_eq!(b.steps, 50);
    assert_bitwise("R1", &b, &c);
    println!("  [133.15] R1 steady restart: B == C bitwise over {} + {} arrays", b.final_state.len(), b.final_flow.len());
}

/// Every field of two runs' `final_state` and `final_flow`: `(name, max|a - b|,
/// bitwise)`.
fn compare_runs(a: &crate::RunEnd, b: &crate::RunEnd) -> Vec<(String, f64, bool)> {
    let mut out = Vec::new();
    for (la, lb) in [(&a.final_state, &b.final_state), (&a.final_flow, &b.final_flow)] {
        assert_eq!(la.len(), lb.len(), "the readouts differ in length");
        for ((na, va), (nb, vb)) in la.iter().zip(lb.iter()) {
            assert_eq!(na, nb, "the readouts differ in order");
            let bits = va.len() == vb.len() && va.iter().zip(vb).all(|(x, y)| x.to_bits() == y.to_bits());
            let d = va.iter().zip(vb).fold(0.0f64, |m, (x, y)| m.max((f64::from(*x) - f64::from(*y)).abs()));
            out.push((na.clone(), d, bits));
        }
    }
    out
}

/// A run of `text` to 0.4 s with a checkpoint at step 20 (A), from it to
/// 0.8 s (B), and straight to 0.8 s (C), dt 0.02, each in its own dir.
fn restart_trio(tag: &str, text: &str) -> (crate::RunEnd, crate::RunEnd) {
    let a = write_mix_case(&format!("{tag}_a"), text);
    run_case(&a, &["-endTime", "0.4", "-deltaT", "0.02", "-restartWrite", "20", "-check", "100"]).expect("A runs");
    let mcr = a.with_file_name("case_jsonc").join("restart.mcr").to_string_lossy().to_string();
    let b = run_snap(
        &write_mix_case(&format!("{tag}_b"), text),
        &["-restartFrom", mcr.as_str(), "-endTime", "0.8", "-deltaT", "0.02", "-check", "100"],
    )
    .expect("B runs from A's checkpoint");
    let c = run_snap(&write_mix_case(&format!("{tag}_c"), text), &["-endTime", "0.8", "-deltaT", "0.02", "-check", "100"])
        .expect("C runs");
    (b, c)
}

/// R2/R3's verdict on `(b, c)`: bitwise when the species-free twin was,
/// else `max|Y_B - Y_C| <= 1e-6` (`1e-4` single).
fn restart_verdict(what: &str, twin_bitwise: bool, b: &crate::RunEnd, c: &crate::RunEnd, assert: bool) {
    let rows = compare_runs(b, c);
    let dy = rows.iter().find(|r| r.0 == "NH3").map_or(f64::NAN, |r| r.1);
    let all = rows.iter().all(|r| r.2);
    println!("  [133.15] {what}: bitwise {all}, max|Y_B - Y_C| {dy:.3e}");
    if !assert {
        return;
    }
    if twin_bitwise && !all {
        // A gate miss proceeds (house rule): it is printed with every field's
        // measured difference, and the run is held to the brief's own bound
        // for a restart that is not bitwise.
        let per: Vec<String> = rows.iter().map(|(n, d, _)| format!("{n} {d:.3e}")).collect();
        println!("  [133.15] {what} MISSED (bitwise expected, as the species-free twin): max|B-C| per field {}", per.join(", "));
    }
    if twin_bitwise && all {
        assert_bitwise(what, b, c);
    } else {
        let tol = if cfg!(feature = "single") { 1e-4 } else { 1e-6 };
        assert!(dy <= tol, "{what}: max|Y_B - Y_C| {dy:.3e} > {tol:e}");
    }
}

/// **SPEC-LIT §133.15, R2.** (a) ST1's transient case without the species
/// block, A/B/C ([`restart_trio`]); (b) the same with it.
#[test]
fn a_transient_species_restart_matches_the_continuous_run() {
    if Gpu::new(0).is_err() {
        return;
    }
    let (b0, c0) = restart_trio("r2a", &st1_case(false, false));
    let rows = compare_runs(&b0, &c0);
    let twin_bitwise = rows.iter().all(|r| r.2);
    if twin_bitwise {
        println!("  [133.15] R2 (a) the driver's transient restart without species is bitwise");
    } else {
        let per: Vec<String> = rows.iter().map(|(n, d, _)| format!("{n} {d:.3e}")).collect();
        println!(
            "  [133.15] R2 (a) MISSED (the driver's transient restart is not bitwise without species: max|B-C| per field {})",
            per.join(", ")
        );
    }
    let (b, c) = restart_trio("r2b", &st1_case(false, true));
    assert_eq!(b.steps, 20);
    restart_verdict("R2 (b)", twin_bitwise, &b, &c, true);
}

/// **SPEC-LIT §133.15, R3.** R2(b) with the inlet NH3 `uniformFixedValue`
/// table `[[0, 0], [0.8, 0.05]]`: the clock restarts at the checkpoint time.
/// The control (inlet held at 0.05) is bitwise in both builds, R3 bitwise in
/// f64; single R3 is printed (the checkpoint time is f32).
#[test]
fn a_restart_keeps_the_inlet_clock() {
    if Gpu::new(0).is_err() {
        return;
    }
    let single = cfg!(feature = "single");
    let base = st1_case(false, true);
    let text = base.replacen(
        r#""NH3": { "type": "fixedValue", "value": 0.0 }"#,
        r#""NH3": { "type": "uniformFixedValue", "uniformValue": { "type": "table", "values": [[0, 0], [0.8, 0.05]] } }"#,
        1,
    );
    assert_eq!(text.matches("uniformFixedValue").count(), 1, "the inlet's NH3 only");
    // The control: the same inlet held at a fixedValue 0.05 (no clock). It
    // carries ammonia to the open outlet, whose inletOutlet face `restore`
    // must switch on the restored flux (found in review), so it is bitwise
    // in both builds.
    let held = base.replacen(
        r#""NH3": { "type": "fixedValue", "value": 0.0 }"#,
        r#""NH3": { "type": "fixedValue", "value": 0.05 }"#,
        1,
    );
    let (b1, c1) = restart_trio("r3_held", &held);
    let rows = compare_runs(&b1, &c1);
    let per: Vec<String> = rows.iter().map(|(n, d, bits)| format!("{n} {d:.3e}{}", if *bits { " (bitwise)" } else { "" })).collect();
    println!("  [133.15] R3 control (fixedValue 0.05 inlet, no clock): max|B-C| per field {}", per.join(", "));
    assert_bitwise("R3 control", &b1, &c1);
    let (b, c) = restart_trio("r3", &text);
    // Upstream of the source (x < 0.3) only the timed inlet brings ammonia.
    let first = state(&c, "NH3")[0];
    println!("  [133.15] R3 C's first cell NH3 {first:.6e} (the table holds 0.05 at 0.8 s)");
    let (fb, fc) = (boundary_of(&b, "NH3")[0], boundary_of(&c, "NH3")[0]);
    println!("  [133.15] R3 the inlet face at the end: B {fb:.17e}, C {fc:.17e} ({} ulp)", fb.to_bits().abs_diff(fc.to_bits()));
    println!("  [133.15] R3 t_end B {:.17e} C {:.17e}", b.t_end, c.t_end);
    assert!(first > 1e-2, "the timed inlet brought no ammonia in: {first:e}");
    if single {
        let t: f64 = (0..20).fold(0.0f64, |a, _| a + f64::from(0.02 as ofgpu::Scalar));
        println!("  [133.15] R3 single: the checkpoint time as f32 {:.9e} (f64 sum {t:.17e})", t as f32);
    }
    // f64: bitwise. Single: printed - the checkpoint time is f32 (a stated
    // limitation), so the clock resumes up to an f32 ulp away.
    restart_verdict("R3", !single, &b, &c, false);
    if !single {
        assert_bitwise("R3", &b, &c);
    }
}

/// **SPEC-LIT §133.15, E1.** `cases/nh3LeakBox.jsonc` to 0.05 s and 0.1 s.
#[test]
fn shipped_nh3_leak_box_runs() {
    if Gpu::new(0).is_err() {
        return;
    }
    let text = include_str!("../../../../cases/nh3LeakBox.jsonc");
    let path = write_mix_case("e1", text);
    let five = run_case(&write_mix_case("e1_5", text), &["-endTime", "0.05", "-deltaT", "0.01", "-check", "10"]).expect("the leak box runs 5 steps");
    let end = run_case(&path, &["-endTime", "0.1", "-deltaT", "0.01", "-check", "10"]).expect("the leak box runs");
    assert_eq!((five.steps, end.steps), (5, 10));
    let names: Vec<&str> = end.final_state.iter().map(|(n, _)| n.as_str()).collect();
    assert!(names.contains(&"NH3") && names.contains(&"AIR") && !names.contains(&"HRR"), "{names:?}");
    for (n, v) in &end.final_state {
        assert!(v.iter().all(|x| x.is_finite()), "{n} is not finite");
    }
    let (y5, y, air) = (state(&five, "NH3"), state(&end, "NH3"), state(&end, "AIR"));
    let closure = y.iter().zip(&air).fold(0.0f64, |m, (a, b)| m.max((a + b - 1.0).abs()));
    let tol = if cfg!(feature = "single") { 3e-6 } else { 1e-12 };
    assert!(closure <= tol, "closure {closure:.3e}");
    // [40, 20, 20] over 2 x 1 x 1: dx = dy = dz = 0.05; cell (i, j, k) at
    // i + 40 j + 800 k. The source box x, y in [0.4, 0.6], z in [0, 0.1].
    let cell = |i: usize, j: usize, k: usize| i + 40 * j + 800 * k;
    let src: Vec<usize> = (0..2).flat_map(|k| (8..12).flat_map(move |j| (8..12).map(move |i| cell(i, j, k)))).collect();
    assert_eq!(src.len(), 32);
    let rising = src.iter().filter(|&&c| y[c] > y5[c]).count();
    let lo = src.iter().fold(f64::INFINITY, |m, &c| m.min(y[c]));
    // The region [1.2, 1.6] x [0.2, 0.8] x [0, 0.3]: its centre (1.4, 0.5, 0.15) cell.
    let centre = y[cell(28, 10, 3)];
    println!("  [133.15] E1 source cells min NH3 {lo:.4e}, {rising} of 32 rising from step 5 to 10; region centre NH3 {centre:.5}; closure {closure:.3e}");
    assert!(lo > 0.0, "a source cell holds no ammonia");
    assert_eq!(rising, 32, "every source cell rises between steps 5 and 10");
    assert!((0.015..=0.025).contains(&centre), "the region's centre NH3 {centre}");
    let dir = crate::lowmach_chem::tests::final_dir(&path);
    let nh3 = std::fs::read_to_string(dir.join("NH3")).expect("NH3 written");
    let at = nh3.find("nh3Inlet").expect("nh3Inlet in NH3");
    assert!(nh3[at..].lines().take(4).any(|l| l.contains("uniformFixedValue")), "the written NH3 names uniformFixedValue on nh3Inlet");
}

// ==========================================================================
//  SPEC-LIT §133.18: mixture-averaged diffusion (T20-SPC-06b)
// ==========================================================================

/// M1's species block: NH3, O2, AR solved, N2 inert, with `transport`
/// spliced in; `initial` O2 0.233, AR 0.0129, NH3 0, and x in [0, 0.5] at
/// NH3 0.3, O2 0.1631, AR 0.00903 through `species.regions`.
fn m1_block(transport: &str) -> String {
    format!(
        r#",
  "species": {{ "names": ["NH3", "O2", "AR", "N2"], "inert": "N2",
    "W": {{ "NH3": 0.017031, "O2": 0.031998, "AR": 0.03995, "N2": 0.028014 }},
    "transport": {transport},
    "initial": {{ "NH3": 0.0, "O2": 0.233, "AR": 0.0129 }},
    "regions": [ {{ "box": {{ "min": [-1, -1, -1], "max": [0.5, 1, 1] }}, "Y": {{ "NH3": 0.3, "O2": 0.1631, "AR": 0.00903 }} }} ] }}"#
    )
}

/// `mixtureAveraged` with Svehla 1962 (NASA TR R-132, Table I(a)) for all four.
const M1_MA: &str = r#"{ "model": "mixtureAveraged", "lennardJones": {
      "NH3": { "sigma": 2.900, "epsilonOverK": 558.3 }, "O2": { "sigma": 3.467, "epsilonOverK": 106.7 },
      "AR": { "sigma": 3.542, "epsilonOverK": 93.3 }, "N2": { "sigma": 3.798, "epsilonOverK": 71.4 } } }"#;

/// M1's case: [`source_duct_case`]'s 50 cells over 1 m, a wall at `xmin`,
/// `xmax` open, T 300 K, PCG on p.
fn m1_case(transport: &str) -> String {
    source_duct_case(&m1_block(transport), 50, None, &numerics_pcg(false))
}

/// **M1 (SPEC-LIT §133.18, §133.5's `species_fluxes_sum_to_zero`).** M1's
/// case to t = 0.2 s at dt 0.01: (a) `MA:fluxSum / MA:fluxScale` of the last
/// `before_flow` at most 1e-14 (single 1e-6); (b) the closure `max|Σ_k Y_k -
/// 1|` (the inert included) at most 1e-12 (single 3e-6) and every Y in [0,
/// 1]; (c) against the same case with a constant D 2e-5 per solved member,
/// NH3 differs by more than 1e-4 somewhere (non-vacuity). Single misses
/// print MISSED and proceed.
#[test]
fn mixture_averaged_fluxes_sum_to_zero() {
    if Gpu::new(0).is_err() {
        return;
    }
    let single = cfg!(feature = "single");
    let args = ["-endTime", "0.2", "-deltaT", "0.01", "-check", "100"];
    let end = run_snap(&write_mix_case("m1", &m1_case(M1_MA)), &args).expect("the mixture-averaged duct runs");
    assert_eq!(end.steps, 20);
    let sum = field_of(&end.snapshot, "MA:fluxSum")[0];
    let scale = field_of(&end.snapshot, "MA:fluxScale")[0];
    let ratio = sum / scale;
    let names = ["NH3", "O2", "AR", "N2"];
    let ys: Vec<Vec<f64>> = names.iter().map(|n| state(&end, n)).collect();
    let closure = (0..ys[0].len()).fold(0.0f64, |m, c| m.max((ys.iter().map(|y| y[c]).sum::<f64>() - 1.0).abs()));
    let bounded = ys.iter().flatten().all(|v| (0.0..=1.0).contains(v));
    let d_text = r#"{ "D": { "NH3": 2e-5, "O2": 2e-5, "AR": 2e-5 } }"#;
    let end_d = run_snap(&write_mix_case("m1_d", &m1_case(d_text)), &args).expect("the constant-D duct runs");
    let diff = max_diff(&ys[0], &state(&end_d, "NH3"));
    println!(
        "  [133.18] M1 fluxSum {sum:.6e} / fluxScale {scale:.6e} = {ratio:.6e}, closure {closure:.3e}, \
         every Y in [0, 1] {bounded}, max|Y_NH3(MA) - Y_NH3(D)| {diff:.6e}"
    );
    let (r_tol, c_tol) = if single { (1e-6, 3e-6) } else { (1e-14, 1e-12) };
    let gate = |ok: bool, msg: String| {
        if !ok {
            println!("  [133.18] M1 MISSED: {msg}");
            assert!(single, "{msg}");
        }
    };
    assert!(scale > 0.0 && sum.is_finite(), "the readout is empty: {sum} / {scale}");
    gate(ratio <= r_tol, format!("(a) fluxSum/fluxScale {ratio:.3e} > {r_tol:e}"));
    gate(closure <= c_tol, format!("(b) closure {closure:.3e} > {c_tol:e}"));
    gate(bounded, "(b) a Y outside [0, 1]".to_string());
    assert!(diff > 1e-4, "(c) the model changes NH3 by only {diff:.3e}");
}

// ==========================================================================
//  SPEC-LIT §35.1: a thermostat in a species case (T20-THM-01)
// ==========================================================================

/// The brief's `mix_cp` species block: 30 % NH3 in air with `species.cp`.
const THM_MIX_CP: &str = r#",
  "species": { "names": ["NH3", "AIR"], "inert": "AIR",
    "cp": { "NH3": 2093.4, "AIR": 1006 },
    "W": { "NH3": 0.017031, "AIR": 0.0289647 },
    "transport": { "D": { "NH3": 2.0e-5 } },
    "initial": { "NH3": 0.3 },
    "patches": [ { "match": "outlet", "Y": { "NH3": { "type": "inletOutlet", "inletValue": 0.3 } } } ] }"#;

/// **SPEC-LIT §35.1 (T20-THM-01 T1).** A thermostat on the mixture route
/// is refused by name (before: it ran, tau_eff 21.809 ms against 20 ms).
#[test]
fn a_thermostat_in_a_mixture_case_is_refused() {
    if Gpu::new(0).is_err() {
        return;
    }
    let path = thermo::write_thermostat_box("thm_mix", &thermo::thermostat_box("Yi", THM_MIX_CP), &[]);
    thermo::assert_thermostat_refused(&path, "species case");
}

/// **SPEC-LIT §35.1 (T20-THM-01 T3).** `-permissive` keeps today's run:
/// the one-gas gain, `T_end` the host model's 346.00309720747566 K.
#[test]
fn permissive_keeps_the_one_gas_gain() {
    if Gpu::new(0).is_err() {
        return;
    }
    let path = thermo::write_thermostat_box("thm_mix_perm", &thermo::thermostat_box("Yi", THM_MIX_CP), &[]);
    thermo::permissive_thermostat_t(&path, 346.00309720747566, "mix_cp -permissive");
}

/// **SPEC-LIT §35.1 (T20-THM-01 T4).** The thermostat without species is
/// untouched: `T_end` the host model's 346.3446908599588 K.
#[test]
fn the_thermostat_without_species_is_unchanged() {
    if Gpu::new(0).is_err() {
        return;
    }
    let path = thermo::write_thermostat_box("thm_air", &thermo::thermostat_box("Yi", ""), &[]);
    let res = {
        let _g = ofgpu::io::contract::permissive_test_guard();
        ofgpu::io::contract::set_permissive(false);
        run_case(&path, &["-endTime", "0.02", "-deltaT", "0.001", "-check", "100"])
    };
    thermo::thermostat_t_end(res, 346.3446908599588, "air");
}
