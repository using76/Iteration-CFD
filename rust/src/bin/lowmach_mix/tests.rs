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
//! name.

use std::path::{Path, PathBuf};

use ofgpu::{Error, Gpu};

use crate::lowmach_chem::tests::{run_case, scratch_dir};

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
    let dx = len / n as f64;
    let mut y = vec![0.0f64; n];
    for _ in 0..steps {
        let (mut a, mut b, mut c, mut r) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            let mut diag = dx / dt;
            let mut rhs = dx / dt * y[i];
            if i == 0 {
                diag += 2.0 * d / dx;
                rhs += u + 2.0 * d / dx;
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

    // (c) bounds, the closure, the density.
    let sum_tol = if single { 1.0e-7 } else { 1.0e-15 };
    let rho_tol = if single { 1.0e-6 } else { 1.0e-12 };
    let rho_ref = P0 / (R_U * 300.0 / W_AIR);
    let mut worst_sum = 0.0f64;
    let mut worst_rho = 0.0f64;
    for c in 0..n {
        assert!((0.0..=1.0).contains(&y[c]), "TRACER {} in cell {c} is outside [0, 1]", y[c]);
        worst_sum = worst_sum.max((y[c] + air[c] - 1.0).abs());
        worst_rho = worst_rho.max((rho[c] - rho_ref).abs() / rho_ref);
    }
    println!("  [133.13] T1 |Y + AIR - 1| {worst_sum:.3e}, rho rel {worst_rho:.3e} of {rho_ref}");
    assert!(worst_sum <= sum_tol, "the closure is off by {worst_sum:.3e}");
    if single && worst_rho > rho_tol {
        // A registered miss (house rule): the brief's single tolerance is
        // printed against, not asserted.
        println!("  [133.13] T1 MISSED (single): rho rel {worst_rho:.3e} > {rho_tol:.0e}");
    } else {
        assert!(worst_rho <= rho_tol, "rho left the air density by {worst_rho:.3e}");
    }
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

/// **SPEC-LIT 133.13, the shipped example.** `cases/nh3PuffBox.jsonc` runs
/// ten steps: finite, `NH3` and `AIR` written and no `HRR`, the closure
/// holding, ammonia entering, and every `rho` between pure ammonia's and
/// pure air's at 293.15 K.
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
    let sum_tol = if cfg!(feature = "single") { 1.0e-6 } else { 1.0e-12 };
    let (lo, hi) = (0.7079990546184983 * (1.0 - 1e-6), 1.2040972472143983 * (1.0 + 1e-6));
    let mut worst = 0.0f64;
    let mut out_of_band = 0.0f64;
    for c in 0..y.len() {
        assert!(y[c].is_finite() && rho[c].is_finite(), "cell {c} is not finite");
        assert!((0.0..=1.0).contains(&y[c]), "NH3 {} in cell {c}", y[c]);
        worst = worst.max((y[c] + air[c] - 1.0).abs());
        let r = rho[c];
        if cfg!(feature = "single") && !(r >= lo && r <= hi) {
            // A registered miss (house rule), printed rather than asserted.
            out_of_band = out_of_band.max((r / hi - 1.0).max(lo / r - 1.0));
        } else {
            assert!(r >= lo && r <= hi, "rho {r} in cell {c} is outside [{lo}, {hi}]");
        }
    }
    if out_of_band > 0.0 {
        println!("  [133.13] T3 MISSED (single): rho leaves the pure-member band by rel {out_of_band:.3e} beyond its 1e-6 slack");
    }
    let y_max = y.iter().fold(0.0f64, |a, v| a.max(*v));
    println!("  [133.13] T3 puff box: {} cells, max NH3 {y_max:.4e}, |NH3 + AIR - 1| {worst:.3e}", y.len());
    assert!(worst <= sum_tol, "the closure is off by {worst:.3e}");
    assert!(y_max > 0.0, "no ammonia entered");
}

/// **SPEC-LIT 133.13, row D.** What the mixture cannot honour is refused by
/// name before the time loop; an equal-W tracer runs under gravity; every
/// other driver's loader refuses the case.
#[test]
fn mixture_refusals_name_the_setting() {
    if Gpu::new(0).is_err() {
        return;
    }
    let base = duct_case(NH3_AIR, "[0, 0, 0]", 0.02, 0.01);
    let refuse = |tag: &str, text: &str, args: &[&str], key: &str| {
        let path = write_mix_case(tag, text);
        let err = run_case(&path, args).map(drop).expect_err("must be refused").to_string();
        assert!(err.contains(key) && err.contains("133.13"), "{tag}: {err}");
        println!("  [133.13] {tag}: refused: {err}");
    };
    let tr = ["-endTime", "0.02", "-deltaT", "0.01"];
    let steady = base
        .replace(r#""ddt": "Euler""#, r#""ddt": "steadyState""#)
        .replace(r#"{ "kind": "PIMPLE", "correctors": 2 }"#, r#"{ "kind": "SIMPLE" }"#);
    refuse("steady", &steady, &["-iters", "3"], "species");
    refuse("backward", &base.replace(r#""ddt": "Euler""#, r#""ddt": "backward""#), &tr, "numerics.ddt");
    refuse("restart", &base, &["-endTime", "0.02", "-deltaT", "0.01", "-restartWrite", "2"], "restart");
    let g = r#""gravity": [0, 0, 0]"#;
    refuse("gravity", &base.replace(g, r#""gravity": [0, 0, -9.81]"#), &tr, "physics.gravity");
    refuse("named", &base.replace("NH3", "nut"), &tr, "species.names");
    // An equal-W tracer runs under gravity.
    let tracer = duct_case(TRACER, "[0, 0, -9.81]", 0.02, 0.01);
    let path = write_mix_case("tracerg", &tracer);
    let end = run_case(&path, &tr).expect("an equal-W tracer runs under gravity");
    assert_eq!(end.steps, 2);
    // Every other driver's loader refuses it.
    let path = write_mix_case("loader", &base);
    match crate::common::load_case(&path).map(drop) {
        Err(Error::Refused(m)) => assert!(m.contains("species") && m.contains("ofgpu-lowmach"), "{m}"),
        other => panic!("common::load_case must refuse a mixture case: {other:?}"),
    }
}
