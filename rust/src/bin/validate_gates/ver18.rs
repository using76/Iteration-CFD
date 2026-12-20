// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! Gate VER-18 (docs/19 4.3, SPEC-LIT §133.16): species transport through
//! the sibling `ofgpu-lowmach`, end to end, on the non-reacting mixture
//! route of §133.13-§133.15 with the initial composition set by
//! `species.regions`. Part A runs 1-D binary diffusion in a duct (a wall at
//! x = 0, open at x = 0.2 m, the pure member left of x0 = 0.1 m) for an
//! equal-W pair and for NH3/air on three levels at a constant diffusion
//! number, and holds the known-zero-limit orders of the errors against the
//! erf similarity solution (133.38) and the binary mass-averaged velocity
//! (133.39) to the house band [1.7, 2.5] of the formal order 2. Part B runs
//! the 2-D Boussinesq lock exchange (CO2-enriched air against air,
//! rho_d/rho_l = 1.02, slip walls, Re_H 1000, Sc 1) in a sealed box and
//! holds the front Froude numbers to [0.44, 0.52] about the
//! energy-conserving value 1/2 (133.40). A miss is registered through the
//! docs/19 4.1 registry and the run goes on.
//!
//! Written from:
//!   J. Crank, *The Mathematics of Diffusion*, 2nd ed., Oxford 1975, §2.2 -
//!     the erfc solution of a step (133.38)
//!   R. B. Bird, W. E. Stewart, E. N. Lightfoot, *Transport Phenomena*, 2nd
//!     ed., Wiley 2002, ch. 17 - the binary Fick law in its mass and molar
//!     forms, from which (133.39) is DERIVED in SPEC-LIT §133.16
//!   T. B. Benjamin, *J. Fluid Mech.* 31 (1968) 209-248, DOI
//!     `10.1017/S0022112068000133` - the energy-conserving current (133.40)
//!   J. O. Shin, S. B. Dalziel, P. F. Linden, *J. Fluid Mech.* 521 (2004)
//!     1-34, DOI `10.1017/S002211200400165X` - the full-depth lock exchange
//!     at Fr 1/2 and the few-percent dissipation
//!   C. Härtel, E. Meiburg, F. Necker, *J. Fluid Mech.* 418 (2000) 189-212,
//!     DOI `10.1017/S0022112000001221` - 2-D slip-wall front Froude numbers
//!     and the laboratory 5-10 % span
//!   V. K. Birman, J. E. Martin, E. Meiburg, *J. Fluid Mech.* 537 (2005)
//!     125-144, DOI `10.1017/S0022112005005033` - the light front just below
//!     1/2 on u_b = sqrt(g'H), the Boussinesq limit and the DNS resolution
//!   P. J. Roache, *J. Fluids Eng.* 124 (2002) 4-10, DOI `10.1115/1.1436090`
//!     - the known-zero-limit order
//!   docs/19 4.1, 4.3 (the gate), 8 (the result format); docs/20 W2 row
//!     T20-SPC-04; SPEC-LIT §133.16 (this gate as built)
//!
//! No GPL-licensed source was consulted.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use ofgpu::error::IoContext;
use ofgpu::io::case_json::read_case_jsonc_str;
use ofgpu::io::fields::read_scalar_field;
use ofgpu::restart::{mesh_hash, read_restart, RestartData};
use ofgpu::vv::Level;
use ofgpu::{vv, Error, HostMesh, Result, Scalar};

use super::flame1d::{fit_slope, front_position};
use super::ver01::{
    band_distance, parse_exact, Chart, Document, Engine, EngineEntry, Engines, Metric, Series,
};
use crate::{Checks, GateReport, How, Uncertainty, Verdict};

/// Part A's gate name: `validate.rs` opens the scope with this constant and
/// [`check_ver18`] reports under it, so the two cannot drift apart.
pub(crate) const GATE_ERF: &str = "docs/19 4.3 Gate VER-18a binary diffusion through ofgpu-lowmach against erf (133.38) and the binary velocity (133.39)";
/// Part B's gate name; [`check_ver18`] re-enters the scope with it.
pub(crate) const GATE_LX: &str = "docs/19 4.3 Gate VER-18b lock-exchange front Froude number through ofgpu-lowmach against Benjamin 1968 / Shin, Dalziel & Linden 2004 (133.40)";

/// What Part A's rows are held against.
const AGAINST_ERF: &str = "the formal second order of implicit Euler with central differences at \
     a constant diffusion number (dt proportional to h^2): the known-zero-limit orders \
     log2(E_mid/E_fine) of the errors against (133.38) and (133.39) within docs/19 4.1's \
     [p_f - 0.3, p_f + 0.5] = [1.7, 2.5] (Roache 2002); the equal-W pair against its discrete \
     host twin to 1e-10 (round-off)";
/// What Part B's rows are held against.
const AGAINST_LX: &str = "Fr = U/sqrt(g'H) of both fronts in [0.44, 0.52]: Benjamin's (1968) \
     energy-conserving 1/2 (Shin, Dalziel & Linden 2004) plus 4 % for the tracker and the grid \
     above, Härtel, Meiburg & Necker's (2000) slip-wall high-Gr 0.487 less their 10 % \
     laboratory span below; |Fr_d - Fr_l| <= 0.02 by the problem's point symmetry (Birman, \
     Martin & Meiburg 2005)";

/// The cost ladder of SPEC-LIT §133.16 decision 10, chosen once by the f64
/// wall time of the n = 64 lock exchange: 0 runs n = 16/32/64, 1 runs
/// 12/24/48, 2 runs 8/16/32. Part A is the same on every rung.
const RUNG: usize = 0;
/// (133.40)'s band on both fronts' Fr, finest level (decision 8).
const FR_BAND: [f64; 2] = [0.44, 0.52];
/// Decision 9's (b3) bar on |Fr_d - Fr_l|.
const SYM_TOL: f64 = 0.02;
/// The fit window in t* = t u_b / H (decision 7).
const WINDOW: [f64; 2] = [3.0, 8.0];

/// The ambient pressure every run starts at, Pa (the driver's default).
const P0: f64 = 101_325.0;
/// Both parts' temperature, K (`TRef`).
const T_REF: f64 = 293.15;
/// The inert member's molar mass, kg/mol (air), and the tracer's.
const W_AIR: f64 = 0.0289647;
/// NH3's molar mass, kg/mol.
const W_NH3: f64 = 0.017031;
/// CO2's molar mass, kg/mol.
const W_CO2: f64 = 0.044009;

/// Part A: the molecular diffusivity, m2/s; the duct's length and the step's
/// face, m; the end time, s; the diffusion number r = D dt/h^2.
const D_A: f64 = 2.0e-5;
const L_A: f64 = 0.2;
const X0: f64 = 0.1;
const T_END_A: f64 = 5.0;
/// A2's start: (133.38) at t0 = 1.25 s (2 sqrt(D t0) = 1 cm, two coarse
/// cells), not the step, whose exact velocity (133.39) goes as t^(-1/2) at
/// t = 0; A2 runs `T_END_A` from there and is compared at t0 + 5 s. A1
/// starts from the step (its velocity is 0).
const T0_A2: f64 = 1.25;
/// A3 (SPEC-LIT §133.18): NH3/air under `mixtureAveraged` with Svehla's
/// (1962, NASA TR R-132, Table I(a)) Lennard-Jones constants, sigma in Å and
/// eps/k in K; for two members (133.45) is Fick's binary law with
/// `D = D_12(TRef, P0)` (133.43), whose value [`d12`] holds to 1e-15.
const LJ_NH3: (f64, f64) = (2.900, 558.3);
const LJ_AIR: (f64, f64) = (3.711, 78.6);
const D12_A3: f64 = 2.1118521854507903e-05;
/// The three levels N_d = sqrt(D t_end)/h, their cells and their steps:
/// n = 20 N_d, dt = 0.5 h^2/D = {0.625, 0.15625, 0.0390625} s (8/32/128
/// steps). The levels first planned, N_d = 5/10/20, cost 412 s for one
/// 400-cell f64 run, the p solve setting that cost (a 20-step probe took
/// 3.3 s with p's maxIter cut to 20 against 11.4 s), over the budget;
/// the host twin's mid-fine orders at 2/4/8 are 2.0045 (L-inf) and 2.0033
/// (L2), as clean as at 5/10/20 (SPEC-LIT §133.16 decision 10).
const ND: [usize; 3] = [2, 4, 8];
const N_A: [usize; 3] = [40, 80, 160];
const DT_A: [f64; 3] = [0.625, 0.15625, 0.0390625];
/// (a1)'s round-off bar against the host twin (class R: tol32 under single).
const TWIN_TOL: f64 = 1.0e-10;
/// The formal order of every Part A row.
const P_F: f64 = 2.0;

/// Part B: the channel height, m; gravity, m/s2; (133.41)'s density ratio
/// rho_d/rho_l with rho_ref = rho_l; the dense side's CO2 mass fraction,
/// which gives (1/W)_l/(1/W)_d = 1.02 against air; the kinematic viscosity
/// that makes Re_H = u_b H/nu = 1000 (D_CO2 = nu, Sc = 1).
const H: f64 = 0.1;
const G: f64 = 9.81;
const RHO_RATIO: f64 = 1.02;
const Y_D: f64 = 0.057358705199142046;
const NU_B: f64 = 1.4007141035914508e-5;
/// The channel's length in H, the lock's face in H.
const LX_H: f64 = 12.0;
const GATE_H: f64 = 6.0;
/// The end of the run and the write interval, in t* = t u_b/H.
const T_STAR_END: f64 = 8.0;
const T_STAR_WRITE: f64 = 0.25;
/// The Courant number on u_b each level's step is set at.
const CO_B: f64 = 0.5;

/// g' = g (rho_d/rho_l - 1) (133.41), m/s2.
fn g_prime() -> f64 {
    G * (RHO_RATIO - 1.0)
}

/// u_b = sqrt(g' H).
fn u_b() -> f64 {
    (g_prime() * H).sqrt()
}

/// The lock exchange's three levels (cells across H), by the rung.
fn lock_levels() -> [usize; 3] {
    match RUNG {
        0 => [16, 32, 64],
        1 => [12, 24, 48],
        _ => [8, 16, 32],
    }
}

/// (133.38): the mole fraction of the member that filled x < x0 at t = 0,
/// `(1/2) erfc((x - x0)/(2 sqrt(D t)))` (Crank 1975 §2.2).
pub(crate) fn erf_mole_fraction(x: f64, t: f64, d: f64, x0: f64) -> f64 {
    0.5 * erfc((x - x0) / (2.0 * (d * t).sqrt()))
}

/// (133.39): the binary mass-averaged velocity of the same step,
/// `-(W_A - W_B) D (dX_A/dx) / W_bar`, `W_bar = X_A W_A + (1 - X_A) W_B`,
/// with `dX_A/dx = -exp(-xi^2)/(2 sqrt(pi D t))`, `xi = (x - x0)/(2 sqrt(D t))`.
pub(crate) fn binary_velocity(x: f64, t: f64, d: f64, x0: f64, wa: f64, wb: f64) -> f64 {
    let s = 2.0 * (d * t).sqrt();
    let xi = (x - x0) / s;
    let dxdx = -(-xi * xi).exp() / (std::f64::consts::PI.sqrt() * s);
    let xa = erf_mole_fraction(x, t, d, x0);
    let wbar = xa * wa + (1.0 - xa) * wb;
    -(wa - wb) * d * dxdx / wbar
}

/// `Y` -> `X` for the binary pair: `X = (Y/W_A) / (Y/W_A + (1 - Y)/W_B)`.
pub(crate) fn mole_fraction(y: f64, wa: f64, wb: f64) -> f64 {
    let a = y / wa;
    a / (a + (1.0 - y) / wb)
}

/// erfc in f64 to about 1e-15 absolute: for |x| < 6 from Abramowitz &
/// Stegun 7.1.6, `erf x = (2/sqrt(pi)) e^(-x^2) sum_n 2^n x^(2n+1) /
/// (1 3 5 ... (2n+1))` - every term positive, so nothing cancels - and
/// `erfc = 1 - erf`; beyond, the first three terms of A&S 7.1.23's
/// asymptotic series (below 2.2e-17 there). Host reference only.
fn erfc(x: f64) -> f64 {
    let ax = x.abs();
    let tail = if ax < 6.0 {
        let x2 = ax * ax;
        let (mut term, mut sum, mut n) = (ax, ax, 0.0f64);
        while term > 1e-17 * sum {
            term *= 2.0 * x2 / (2.0 * n + 3.0);
            sum += term;
            n += 1.0;
        }
        1.0 - 2.0 / std::f64::consts::PI.sqrt() * (-x2).exp() * sum
    } else {
        let x2 = ax * ax;
        (-x2).exp() / (ax * std::f64::consts::PI.sqrt()) * (1.0 - 0.5 / x2 + 0.75 / (x2 * x2))
    };
    if x >= 0.0 {
        tail
    } else {
        2.0 - tail
    }
}

/// The equal-W host twin of Part A: implicit Euler, central FV on `n`
/// cells over `L_A`, zero flux at both ends (the wall, and the open face,
/// whose `Y` the case sets to zero gradient: its flux is round-off, on
/// which `inletOutlet` would switch), the unit
/// step on the face at `X0` (cell centres below it start at 1), `steps`
/// steps of `dt` at diffusivity `d`; each step a Thomas solve in f64.
pub(crate) fn twin(n: usize, dt: f64, steps: usize, d: f64) -> Vec<f64> {
    let h = L_A / n as f64;
    let r = d * dt / (h * h);
    let mut y: Vec<f64> = (0..n).map(|i| if (i as f64 + 0.5) * h < X0 { 1.0 } else { 0.0 }).collect();
    let diag = |i: usize| if i == 0 || i == n - 1 { 1.0 + r } else { 1.0 + 2.0 * r };
    let (mut cp, mut dp) = (vec![0.0f64; n], vec![0.0f64; n]);
    for _ in 0..steps {
        // Forward sweep: sub- and super-diagonals are -r inside, 0 at the ends.
        cp[0] = -r / diag(0);
        dp[0] = y[0] / diag(0);
        for i in 1..n {
            let m = diag(i) + r * cp[i - 1];
            cp[i] = if i < n - 1 { -r / m } else { 0.0 };
            dp[i] = (y[i] + r * dp[i - 1]) / m;
        }
        y[n - 1] = dp[n - 1];
        for i in (0..n - 1).rev() {
            y[i] = dp[i] - cp[i] * y[i + 1];
        }
    }
    y
}

/// Part A's two pairs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Pair {
    /// A1: the tracer TR against air, both 0.0289647 kg/mol.
    EqualW,
    /// A2: NH3 against air.
    Nh3Air,
    /// A3: NH3 against air under `mixtureAveraged` (SPEC-LIT §133.18).
    Nh3AirMa,
}

impl Pair {
    /// The solved member's name and molar mass.
    fn member(self) -> (&'static str, f64) {
        match self {
            Pair::EqualW => ("TR", W_AIR),
            Pair::Nh3Air | Pair::Nh3AirMa => ("NH3", W_NH3),
        }
    }
    fn tag(self) -> &'static str {
        match self {
            Pair::EqualW => "A1",
            Pair::Nh3Air => "A2",
            Pair::Nh3AirMa => "A3",
        }
    }
    /// The binary diffusivity of the exact solutions, m2/s: `D_A`, or A3's
    /// `D_12` through the Lennard-Jones route.
    fn d(self) -> f64 {
        match self {
            Pair::EqualW | Pair::Nh3Air => D_A,
            Pair::Nh3AirMa => d12(),
        }
    }
}

/// A3's `D_12(TRef, P0)` (133.43), computed through
/// `LennardJonesSet::binary_diffusion` (SPEC-LIT §133.17).
fn d12() -> f64 {
    use ofgpu::chem::transport::{LennardJones, LennardJonesSet};
    let lj = |(s, e): (f64, f64)| LennardJones { sigma_angstrom: s, epsilon_over_k: e };
    let set = LennardJonesSet::new(&["NH3".to_string(), "AIR".to_string()], &[W_NH3, W_AIR], &[lj(LJ_NH3), lj(LJ_AIR)])
        .expect("Svehla's constants are valid");
    set.binary_diffusion(0, 1, T_REF, P0).expect("293.15 K and 101325 Pa are in range")
}

/// A linear-solver rule of the case.
fn solver(field: &str, kind: &str, precon: &str, tol: f64) -> serde_json::Value {
    serde_json::json!({ "match": field, "solver": kind, "preconditioner": precon,
                        "tolerance": tol, "relTol": 0.0, "maxIter": 1000 })
}

/// The build's tolerance: `f64` itself, the house single input 1e-6 under
/// `single`.
fn build_tol(f64_tol: f64) -> f64 {
    if cfg!(feature = "single") {
        1.0e-6
    } else {
        f64_tol
    }
}

/// Part A's case (SPEC-LIT §133.16): the duct `[0, 0.2] x 0.01 x 0.01` m on
/// `n` cells, a wall at `xmin`, `xmax` open, symmetric sides, gravity 0, T =
/// TRef, `Y` zero gradient at the open face, the initial composition of
/// [`diffusion_regions`], PIMPLE with 2 correctors, Euler,
/// `div(phi,Yi)` bounded Gauss linear, p by PCG + DIC.
pub(crate) fn diffusion_case(pair: Pair, n: usize, dt: f64) -> serde_json::Value {
    let (a, wa) = pair.member();
    let tol = build_tol(1.0e-13);
    // A3 (SPEC-LIT §133.18): mixtureAveraged with every member's constants, no D.
    let transport = match pair {
        Pair::EqualW | Pair::Nh3Air => serde_json::json!({ "D": { a: D_A } }),
        Pair::Nh3AirMa => serde_json::json!({ "model": "mixtureAveraged", "lennardJones": {
            a: { "sigma": LJ_NH3.0, "epsilonOverK": LJ_NH3.1 },
            "AIR": { "sigma": LJ_AIR.0, "epsilonOverK": LJ_AIR.1 } } }),
    };
    serde_json::json!({
        "name": format!("ver18{}", pair.tag()),
        "mesh": { "kind": "cartesian", "bounds": { "min": [0, 0, 0], "max": [L_A, 0.01, 0.01] },
                  "cells": [n, 1, 1],
                  "boundaries": { "xmin": "wall", "xmax": "outlet", "ymin": "sideA", "ymax": "sideB",
                                  "zmin": "sideC", "zmax": "sideD" } },
        "physics": { "gravity": [0, 0, 0],
                     "fluid": { "nu": 1.5e-5, "Pr": 0.71, "Prt": 0.85, "TRef": T_REF },
                     "buoyancy": "densityRatio" },
        "patches": [
            { "match": "wall", "kind": "wall", "U": { "type": "fixedValue", "value": [0, 0, 0] },
              "p": { "type": "zeroGradient" }, "T": { "type": "zeroGradient" } },
            { "match": "outlet", "kind": "open", "U": { "type": "zeroGradient" },
              "p": { "type": "fixedValue", "value": 0.0 },
              "T": { "type": "inletOutlet", "inletValue": T_REF } },
            { "match": "side.*", "kind": "symmetry" }
        ],
        "initial": { "U": [0, 0, 0], "T": T_REF, "p": 0.0 },
        "numerics": {
            "algorithm": { "kind": "PIMPLE", "correctors": 2 },
            "ddt": "Euler",
            "div": { "default": "Gauss upwind", "div(phi,U)": "Gauss linear",
                     "div(phi,T)": "bounded Gauss upwind", "div(phi,Yi)": "bounded Gauss linear" },
            "grad": "Gauss linear",
            "laplacian": { "snGrad": "corrected", "nonOrthogonalCorrectors": 0 },
            "relaxation": { "U": 1.0, "p": 1.0, "T": 1.0, "Yi": 1.0 },
            "solvers": [ solver("p", "PCG", "DIC", tol), solver("U", "PBiCGStab", "diagonal", tol),
                         solver("T", "PBiCGStab", "diagonal", tol),
                         solver("Yi", "PBiCGStab", "diagonal", tol) ]
        },
        "run": { "endTime": T_END_A, "deltaT": dt },
        "species": {
            "names": [a, "AIR"], "inert": "AIR", "W": { a: wa, "AIR": W_AIR },
            "transport": transport, "initial": { a: 0.0 },
            "regions": diffusion_regions(pair, n),
            "patches": [ { "match": "outlet", "Y": { a: { "type": "zeroGradient" } } } ]
        }
    })
}

/// Part A's initial composition. A1: the step, one box x <= x0 at Y 1. A2:
/// (133.38) at `T0_A2`, one box per cell (its faces bound it, so it selects
/// exactly that cell) holding the mass fraction of X(x_i, t0).
fn diffusion_regions(pair: Pair, n: usize) -> serde_json::Value {
    let (a, wa) = pair.member();
    if pair == Pair::EqualW {
        return serde_json::json!([ { "box": { "min": [-1, -1, -1], "max": [X0, 1, 1] }, "Y": { a: 1.0 } } ]);
    }
    let h = L_A / n as f64;
    let boxes: Vec<serde_json::Value> = (0..n)
        .map(|i| {
            let y = a2_start_y(i, n, wa, pair.d());
            serde_json::json!({ "box": { "min": [i as f64 * h, -1, -1], "max": [(i + 1) as f64 * h, 1, 1] },
                                "Y": { a: y } })
        })
        .collect();
    serde_json::Value::Array(boxes)
}

/// A2's (and A3's) starting mass fraction in cell `i` of `n`: X = (133.38)
/// with diffusivity `d` at the cell centre and `T0_A2`, y = X W_A / (X W_A +
/// (1 - X) W_AIR), clamped to [0, 1] (near X = 1 the quotient rounds to 1 +
/// 4e-16, which the case reader refuses). A2 passes `D_A`, A3 its `D_12`.
fn a2_start_y(i: usize, n: usize, wa: f64, d: f64) -> f64 {
    let x = erf_mole_fraction((i as f64 + 0.5) * L_A / n as f64, T0_A2, d, X0);
    (x * wa / (x * wa + (1.0 - x) * W_AIR)).clamp(0.0, 1.0)
}

/// The lock exchange's time step at `n` cells across H: Co = 0.5 on u_b.
fn lock_dt(n: usize) -> f64 {
    CO_B * (H / n as f64) / u_b()
}

/// The lock exchange's end time and write interval, s.
fn lock_t_end() -> f64 {
    T_STAR_END * (H / u_b())
}
fn lock_write() -> f64 {
    T_STAR_WRITE * (H / u_b())
}

/// Part B's case (SPEC-LIT §133.16): the closed channel `12 H x h x H` on
/// `12 n x 1 x n` cells, no-slip walls at both ends, slip (symmetry) floor
/// and lid, symmetric sides, gravity -9.81 in z, T = TRef everywhere, air
/// with the dense CO2-enriched side x <= 6 H through `species.regions`
/// (`species.initial` is the light side, so rho_ref = rho_l), D_CO2 = nu.
pub(crate) fn lock_case(n: usize) -> serde_json::Value {
    let h = H / n as f64;
    let (tol_p, tol_u) = (build_tol(1.0e-8), build_tol(1.0e-10));
    serde_json::json!({
        "name": "ver18Lock",
        "mesh": { "kind": "cartesian", "bounds": { "min": [0, 0, 0], "max": [LX_H * H, h, H] },
                  "cells": [12 * n, 1, n],
                  "boundaries": { "xmin": "endL", "xmax": "endR", "ymin": "sideA", "ymax": "sideB",
                                  "zmin": "slipB", "zmax": "slipT" } },
        "physics": { "gravity": [0, 0, -G],
                     "fluid": { "nu": NU_B, "Pr": 0.71, "Prt": 0.85, "TRef": T_REF },
                     "buoyancy": "densityRatio" },
        "patches": [
            { "match": "end.*", "kind": "wall", "U": { "type": "fixedValue", "value": [0, 0, 0] },
              "p": { "type": "zeroGradient" }, "T": { "type": "zeroGradient" } },
            { "match": "slip.*", "kind": "symmetry" },
            { "match": "side.*", "kind": "symmetry" }
        ],
        "initial": { "U": [0, 0, 0], "T": T_REF, "p": 0.0 },
        "numerics": {
            "algorithm": { "kind": "PIMPLE", "correctors": 2 },
            "ddt": "Euler",
            "div": { "default": "Gauss upwind", "div(phi,U)": "Gauss linearUpwind grad(U)",
                     "div(phi,T)": "bounded Gauss upwind", "div(phi,Yi)": "bounded Gauss vanLeer" },
            "grad": "Gauss linear",
            "laplacian": { "snGrad": "corrected", "nonOrthogonalCorrectors": 0 },
            "relaxation": { "U": 1.0, "p": 1.0, "T": 1.0, "Yi": 1.0 },
            "solvers": [ solver("p", "PCG", "DIC", tol_p), solver("U", "PBiCGStab", "diagonal", tol_u),
                         solver("T", "PBiCGStab", "diagonal", tol_u),
                         solver("Yi", "PBiCGStab", "diagonal", tol_u) ]
        },
        "run": { "endTime": lock_t_end(), "deltaT": lock_dt(n) },
        "species": {
            "names": ["CO2", "AIR"], "inert": "AIR", "W": { "CO2": W_CO2, "AIR": W_AIR },
            "transport": { "D": { "CO2": NU_B } }, "initial": { "CO2": 0.0 },
            "regions": [ { "box": { "min": [-1, -1, -1], "max": [GATE_H * H, 1, 1] },
                           "Y": { "CO2": Y_D } } ]
        }
    })
}

/// The driver's normal-end wording (`lowmach.rs`'s `run_end_line`): a run
/// only "completes" when the exit is a success AND the log ends this way.
const ENDED_OK: &str = "run ended: budget";

/// The output root's sample directories whose names parse as times,
/// ascending.
fn samples(root: &Path) -> Vec<(f64, PathBuf)> {
    let mut s: Vec<(f64, PathBuf)> = std::fs::read_dir(root)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter_map(|e| {
                    let t = e.file_name().to_str()?.parse::<f64>().ok()?;
                    (t > 0.0 && e.path().is_dir()).then_some((t, e.path()))
                })
                .collect()
        })
        .unwrap_or_default();
    s.sort_by(|a, b| a.0.total_cmp(&b.0));
    s
}

/// The log's last `n` lines, for a run that failed.
fn log_tail(log: &Path, n: usize) -> Vec<String> {
    let text = std::fs::read_to_string(log).unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    let skip = lines.len().saturating_sub(n);
    lines[skip..].iter().map(|l| format!("  | {l}")).collect()
}

/// One spawn of the sibling driver: `case` written to `<scratch>/<tag>.json`,
/// the driver run on it with `args`, its output to `<scratch>/<tag>.log`.
/// The class D row "the run completes" is taken here (exit 0 and the
/// driver's end line); a failed run notes its log's tail and a MISSED line.
/// Returns whether it completed, its output root and its wall seconds.
fn spawn(
    c: &mut Checks,
    driver: &Path,
    scratch: &Path,
    tag: &str,
    case: &serde_json::Value,
    args: &[String],
    missed: &mut Vec<String>,
) -> Result<(bool, PathBuf, f64)> {
    let what = format!("VER-18 {tag}: the run completes");
    let file = scratch.join(format!("{}.json", tag.replace([' ', '='], "_")));
    let text = serde_json::to_string_pretty(case)
        .map_err(|e| Error::Config(format!("VER-18 {tag}: the case does not serialise: {e}")))?;
    std::fs::write(&file, text).path(&file)?;
    let log = file.with_extension("log");
    let out = std::fs::File::create(&log).path(&log)?;
    let err = out.try_clone().path(&log)?;
    let clock = Instant::now();
    let status = Command::new(driver).arg(&file).args(args).stdout(out).stderr(err).status();
    let seconds = clock.elapsed().as_secs_f64();
    let completed = match status {
        Err(e) => {
            missed.push(format!("MISSED: {what}: the driver could not be spawned: {e}"));
            false
        }
        Ok(s) if !s.success() => {
            missed.push(format!(
                "MISSED: {what}: the run failed (exit {s}); the bar is exit 0 and a \"{ENDED_OK}\" line"
            ));
            false
        }
        Ok(_) => {
            let ended = std::fs::read_to_string(&log).unwrap_or_default().contains(ENDED_OK);
            if !ended {
                missed.push(format!("MISSED: {what}: exit 0 but the log holds no \"{ENDED_OK}\" line"));
            }
            ended
        }
    };
    c.require(&what, completed);
    if !completed {
        for line in log_tail(&log, 15) {
            c.note(&line);
        }
    }
    Ok((completed, crate::common::json_case_output_dir(&file), seconds))
}

/// One Part A run's measurements; NaN where the run did not complete.
#[derive(Clone, Debug)]
struct DiffRun {
    n: usize,
    /// The checkpoint's own time, s - where the exact solutions are taken.
    t: f64,
    /// L-inf and L2 (`sqrt(sum e^2 h/L)`) of `X - (133.38)` (A1: `Y`).
    e_inf: f64,
    e_2: f64,
    /// A2: `max|u - (133.39)|/max|(133.39)|`; A1: `max|u|`.
    e_u: f64,
    /// A1: `|Y - twin|_inf`; A2: NaN.
    twin: f64,
    /// The profile at the end, by cell centre: x, X, u.
    x: Vec<f64>,
    xa: Vec<f64>,
    u: Vec<f64>,
    /// The run's note line (printed and kept for the result document).
    line: String,
}

impl DiffRun {
    fn failed(n: usize, steps: usize) -> Self {
        let nan = f64::NAN;
        DiffRun { n, t: nan, e_inf: nan, e_2: nan, e_u: nan, twin: nan,
                  x: Vec::new(), xa: Vec::new(), u: Vec::new(),
                  line: format!("n={n}: {steps} steps, the run did not complete") }
    }
}

/// The peak of |(133.39)| at `t` for the pair, scanned every 1e-5 m over
/// x0 +- 0.03 m (the NH3/air peak lies 2.99 mm into the NH3 side at t = 5 s
/// and 3.35 mm at 6.25 s), with diffusivity `d`.
fn u_peak(t: f64, wa: f64, d: f64) -> f64 {
    (-3000..=3000)
        .map(|k| binary_velocity(X0 + k as f64 * 1e-5, t, d, X0, wa, W_AIR).abs())
        .fold(0.0f64, f64::max)
}

/// The case's mesh as the driver builds it (the JSONC lowering's own
/// `build_host_mesh`), for the cell centres and the checkpoint's hash.
fn case_mesh(case: &serde_json::Value, what: &str) -> Result<HostMesh> {
    let text = serde_json::to_string(case)
        .map_err(|e| Error::Config(format!("{what}: the case does not serialise: {e}")))?;
    read_case_jsonc_str(&text, what)?.lower()?.build_host_mesh()
}

/// A checkpoint's cell field by name.
fn restart_cells<'a>(rd: &'a RestartData, name: &str) -> Result<&'a [f64]> {
    rd.fields
        .iter()
        .find(|f| f.name == name)
        .map(|f| f.internal.as_slice())
        .ok_or_else(|| Error::Config(format!("VER-18: the checkpoint carries no field {name}")))
}

/// One Part A run: the case at `n` cells and `dt`, spawned for 5 s with a
/// checkpoint at the last step, whose exact f64 fields are read back (the
/// time directories carry 6 significant digits, too few for (a1)'s bar).
fn run_diffusion(
    c: &mut Checks,
    driver: &Path,
    scratch: &Path,
    pair: Pair,
    n: usize,
    dt: f64,
    missed: &mut Vec<String>,
) -> Result<DiffRun> {
    let steps = (T_END_A / dt).round() as usize;
    let tag = format!("{} n={n}", pair.tag());
    let case = diffusion_case(pair, n, dt);
    let args: Vec<String> = vec![
        "-endTime".into(), format!("{T_END_A}"), "-deltaT".into(), format!("{dt}"),
        "-check".into(), "100".into(), "-restartWrite".into(), format!("{steps}"),
    ];
    let (ok, root, seconds) = spawn(c, driver, scratch, &tag, &case, &args, missed)?;
    if !ok {
        return Ok(DiffRun::failed(n, steps));
    }
    let hm = case_mesh(&case, &tag)?;
    let rd = read_restart(root.join("restart.mcr"), mesh_hash(&hm))?;
    let (a, wa) = pair.member();
    let y = restart_cells(&rd, a)?;
    let uv = restart_cells(&rd, "U")?;
    let h = L_A / n as f64;
    // A2 and A3 started from (133.38) at T0_A2, so their exact solutions are
    // taken at t0 plus the checkpoint's own time, with the pair's D.
    let t0 = if pair == Pair::EqualW { 0.0 } else { T0_A2 };
    let t = t0 + rd.time;
    let d = pair.d();
    let tw = if pair == Pair::EqualW { twin(n, dt, steps, D_A) } else { Vec::new() };
    let peak = u_peak(t, wa, d);
    let mut r = DiffRun::failed(n, steps);
    r.t = t;
    let (mut e_inf, mut s2, mut e_u, mut e_tw) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut order: Vec<usize> = (0..hm.n_cells).collect();
    order.sort_by(|&p, &q| f64::from(hm.c[p].x).total_cmp(&f64::from(hm.c[q].x)));
    for &cell in &order {
        let x = f64::from(hm.c[cell].x);
        let xa = match pair {
            Pair::EqualW => y[cell],
            Pair::Nh3Air | Pair::Nh3AirMa => mole_fraction(y[cell], wa, W_AIR),
        };
        let e = xa - erf_mole_fraction(x, t, d, X0);
        e_inf = e_inf.max(e.abs());
        s2 += e * e * h / L_A;
        let u = uv[3 * cell];
        e_u = match pair {
            Pair::EqualW => e_u.max(u.abs()),
            Pair::Nh3Air | Pair::Nh3AirMa => e_u.max((u - binary_velocity(x, t, d, X0, wa, W_AIR)).abs()),
        };
        if pair == Pair::EqualW {
            let i = ((x / h).floor() as usize).min(n - 1);
            e_tw = e_tw.max((y[cell] - tw[i]).abs());
        }
        r.x.push(x);
        r.xa.push(xa);
        r.u.push(u);
    }
    r.e_inf = e_inf;
    r.e_2 = s2.sqrt();
    r.e_u = if pair == Pair::EqualW { e_u } else { e_u / peak };
    r.twin = if pair == Pair::EqualW { e_tw } else { f64::NAN };
    r.line = format!(
        "VER-18 {tag}: N_d {}, {steps} steps of {dt} s from t0 = {t0} s to t = {t} s, E_inf {:.6e}, E_2 {:.6e}, {} {:.6e}{}",
        ND[N_A.iter().position(|&k| k == n).unwrap_or(0)], r.e_inf, r.e_2,
        if pair == Pair::EqualW { "max|u|" } else { "E_u/max|u_exact|" }, r.e_u,
        if pair == Pair::EqualW { format!(", |Y - twin|_inf {:.3e}", r.twin) } else { String::new() },
    );
    c.note(&format!("{}, wall {seconds:.1} s", r.line));
    Ok(r)
}

/// One lock-exchange run's measurements; NaN / empty where it failed.
#[derive(Clone, Debug)]
struct LockRun {
    n: usize,
    /// Decision 6's front Froude numbers, dense (bottom) and light (top).
    fr_d: f64,
    fr_l: f64,
    /// The fewer of the two rows' fronts inside the window.
    in_window: usize,
    /// The checkpoint's p0 at the end, Pa.
    p0_end: f64,
    /// Every sample: t*, x_d/H, x_l/H (NaN where a row has no crossing).
    fronts: Vec<(f64, f64, f64)>,
    line: String,
}

/// One row's front at one sample (decision 7): `c = Y_CO2/Y_d`, `q = 1 - c`
/// along the row in x order, the first crossing of 0.5 from x = 0, linear
/// between centres (`flame1d::front_position`).
fn row_front(y: &[f64], row: &[usize], h: f64) -> Option<f64> {
    let q: Vec<f64> = row.iter().map(|&cell| 1.0 - y[cell] / Y_D).collect();
    front_position(&q, h, 0.5)
}

/// The least-squares speed over the window t* in [3, 8], m/s, and the
/// number of fronts in it. The sample times are the directories' 6-digit
/// names, so the window's ends carry 1e-4 in t*.
fn window_slope(fronts: &[(f64, f64)], ts: f64) -> (Option<f64>, usize) {
    let inside: Vec<(f64, f64)> = fronts
        .iter()
        .copied()
        .filter(|(t, x)| x.is_finite() && *t <= (WINDOW[1] + 1e-4) * ts)
        .collect();
    let from = (WINDOW[0] - 1e-4) * ts;
    let k = inside.iter().filter(|(t, _)| *t >= from).count();
    (fit_slope(&inside, from), k)
}

/// One lock-exchange run at `n` cells across H, sealed, written every
/// t* = 0.25 with a checkpoint at the last step; every written CO2 field is
/// read back and both fronts tracked on the rows selected by cell centre
/// (bottom z_c < h, top z_c > H - h, each sorted by x_c).
fn run_lock(
    c: &mut Checks,
    driver: &Path,
    scratch: &Path,
    n: usize,
    missed: &mut Vec<String>,
) -> Result<LockRun> {
    let (dt, t_end, write) = (lock_dt(n), lock_t_end(), lock_write());
    let steps = (t_end / dt).round() as usize;
    let tag = format!("B n={n}");
    let case = lock_case(n);
    let args: Vec<String> = vec![
        "-sealed".into(), "-endTime".into(), format!("{t_end}"), "-deltaT".into(), format!("{dt}"),
        "-writeInterval".into(), format!("{write}"), "-check".into(), "100".into(),
        "-restartWrite".into(), format!("{steps}"),
    ];
    let (ok, root, seconds) = spawn(c, driver, scratch, &tag, &case, &args, missed)?;
    let nan = f64::NAN;
    let mut r = LockRun { n, fr_d: nan, fr_l: nan, in_window: 0, p0_end: nan,
                          fronts: Vec::new(), line: String::new() };
    let (ub, ts, h) = (u_b(), H / u_b(), H / n as f64);
    let (mut fd, mut fl): (Vec<(f64, f64)>, Vec<(f64, f64)>) = (Vec::new(), Vec::new());
    if ok {
        let hm = case_mesh(&case, &tag)?;
        let pick = |top: bool| -> Vec<usize> {
            let mut row: Vec<usize> = (0..hm.n_cells)
                .filter(|&k| {
                    let z = f64::from(hm.c[k].z);
                    if top { z > H - h } else { z < h }
                })
                .collect();
            row.sort_by(|&p, &q| f64::from(hm.c[p].x).total_cmp(&f64::from(hm.c[q].x)));
            row
        };
        let (bottom, top) = (pick(false), pick(true));
        for (t, dir) in samples(&root) {
            if !dir.join("CO2").is_file() {
                continue;
            }
            let field = read_scalar_field(&dir.join("CO2"), hm.n_cells)?;
            let y: Vec<f64> = field.internal.iter().map(|&v| f64::from(v)).collect();
            let xd = row_front(&y, &bottom, h).unwrap_or(nan);
            let xl = row_front(&y, &top, h).unwrap_or(nan);
            fd.push((t, xd));
            fl.push((t, xl));
            r.fronts.push((t / ts, xd / H, xl / H));
        }
        let rd = read_restart(root.join("restart.mcr"), mesh_hash(&hm))?;
        r.p0_end = rd.p0;
    }
    let ((sd, kd), (sl, kl)) = (window_slope(&fd, ts), window_slope(&fl, ts));
    r.fr_d = sd.map_or(nan, |s| s / ub);
    r.fr_l = sl.map_or(nan, |s| -s / ub);
    r.in_window = kd.min(kl);
    let what = format!("VER-18 {tag}: >= 4 fronts of each row in t* [3, 8]");
    c.require(&what, r.in_window >= 4);
    if r.in_window < 4 {
        missed.push(format!("MISSED: {what}: {} fronts, the bar is 4", r.in_window));
    }
    r.line = format!(
        "VER-18 {tag}: {} cells, {steps} steps of {dt:.6e} s, {kd}/{kl} fronts in the window, \
         Fr_d {:.6}, Fr_l {:.6}, p0 at the end {:.6} Pa",
        12 * n * n, r.fr_d, r.fr_l, r.p0_end
    );
    c.note(&format!("{}, wall {seconds:.1} s", r.line));
    Ok(r)
}

/// One gate's row bookkeeping: the MISSED lines, the row counts, and the
/// three levels of the first missed quantity that has them.
#[derive(Default)]
struct Tally {
    missed: Vec<String>,
    rows: usize,
    failed: usize,
    first_levels: Option<[Level; 3]>,
}

/// A row's class: R (round-off, tol32 under single) or P (the same band in
/// both builds).
#[derive(Clone, Copy)]
enum Class {
    R,
    P,
}

/// One row through its class's method; when it fails, a note, a MISSED
/// line with the measured value, and its levels kept if it is the first.
#[allow(clippy::too_many_arguments)]
fn row(c: &mut Checks, t: &mut Tally, class: Class, what: &str, v: f64, tol: f64, lv: Option<[Level; 3]>, shown: String) {
    let before = c.failures;
    match class {
        Class::R => c.check_roundoff(what, v as Scalar, tol),
        Class::P => c.check_p(what, v as Scalar, tol as Scalar),
    }
    t.rows += 1;
    if c.failures > before {
        t.failed += 1;
        c.note(&format!("out of band: {what}: measured {shown}"));
        t.missed.push(format!("MISSED: {what}: measured {shown}"));
        if t.first_levels.is_none() {
            t.first_levels = lv;
        }
    }
}

/// The known-zero-limit order log2(e_mid/e_fine), `None` unless both are
/// finite and positive.
fn known_zero_order(e_mid: f64, e_fine: f64) -> Option<f64> {
    (e_mid.is_finite() && e_fine.is_finite() && e_mid > 0.0 && e_fine > 0.0)
        .then(|| (e_mid / e_fine).log2())
}

/// Three levels as `vv` takes them, finest first: h and the value per run
/// given coarse to fine.
fn levels(h: [f64; 3], v: [f64; 3]) -> [Level; 3] {
    std::array::from_fn(|i| Level { h: h[2 - i] as Scalar, value: v[2 - i] as Scalar })
}

/// An optional value as the rows print it.
fn opt(p: Option<f64>) -> String {
    p.map_or("none".to_string(), |v| format!("{v:.4}"))
}

/// The distance of `v` outside `[lo, hi]` (0 inside, infinite if not finite).
fn outside(v: f64, band: [f64; 2]) -> f64 {
    if !v.is_finite() {
        f64::INFINITY
    } else {
        (band[0] - v).max(v - band[1]).max(0.0)
    }
}

/// Part A's rows (decision 4 and SPEC-LIT §133.16's table): (a1) the
/// equal-W pair against its twin on every level, (a2)/(a3) its L-inf/L2
/// orders, (a4) its max|u| printed; (a5)/(a6) NH3/air's X orders and (a7)
/// its velocity order; (a8)/(a9) A3's X orders and (a10) its velocity order
/// (SPEC-LIT §133.18), and A3's finest errors printed beside A2's.
fn diffusion_rows(c: &mut Checks, t: &mut Tally, notes: &mut Vec<String>, a1: &[DiffRun], a2: &[DiffRun], a3: &[DiffRun]) {
    let hs: [f64; 3] = std::array::from_fn(|l| L_A / N_A[l] as f64);
    for r in a1 {
        let what = format!("VER-18 A1 n={}: |Y - twin|_inf (a1)", r.n);
        row(c, t, Class::R, &what, r.twin, TWIN_TOL, None, format!("{:.3e}", r.twin));
    }
    let mut order_row = |c: &mut Checks, t: &mut Tally, label: &str, e: [f64; 3]| -> Option<f64> {
        let p = known_zero_order(e[1], e[2]);
        let line = format!(
            "VER-18 {label}: errors {:.6e} / {:.6e} / {:.6e}, log2 orders {} (coarse-mid) and {} \
             (mid-fine)",
            e[0], e[1], e[2], opt(known_zero_order(e[0], e[1])), opt(p)
        );
        c.note(&line);
        notes.push(line);
        let what = format!("VER-18 {label}: order log2(E(n={})/E(n={})) within [1.7, 2.5]", N_A[1], N_A[2]);
        row(c, t, Class::P, &what, band_distance(p, P_F), 0.0, Some(levels(hs, e)), opt(p));
        p
    };
    let pick = |rs: &[DiffRun], f: &dyn Fn(&DiffRun) -> f64| -> [f64; 3] { std::array::from_fn(|l| f(&rs[l])) };
    order_row(c, t, "A1 L-inf of Y - erf (a2)", pick(a1, &|r| r.e_inf));
    order_row(c, t, "A1 L2 of Y - erf (a3)", pick(a1, &|r| r.e_2));
    order_row(c, t, "A2 L-inf of X - erf (a5)", pick(a2, &|r| r.e_inf));
    order_row(c, t, "A2 L2 of X - erf (a6)", pick(a2, &|r| r.e_2));
    order_row(c, t, "A2 max|u - (133.39)|/max|(133.39)| (a7)", pick(a2, &|r| r.e_u));
    order_row(c, t, "A3 L-inf of X - erf (a8)", pick(a3, &|r| r.e_inf));
    order_row(c, t, "A3 L2 of X - erf (a9)", pick(a3, &|r| r.e_2));
    order_row(c, t, "A3 max|u - (133.39)|/max|(133.39)| (a10)", pick(a3, &|r| r.e_u));
    let line3 = format!(
        "VER-18 A3 (mixtureAveraged, D_12 = {D12_A3:e} m2/s, printed): finest level n={}: E_inf(X) {:.6e}, \
         E_2(X) {:.6e}, E_u {:.6e} at t = {} s against A2's {:.6e}, {:.6e}, {:.6e}",
        N_A[2], a3[2].e_inf, a3[2].e_2, a3[2].e_u, T0_A2 + T_END_A, a2[2].e_inf, a2[2].e_2, a2[2].e_u
    );
    let line = format!(
        "VER-18 A1 max|u| (a4, printed): {:.3e} / {:.3e} / {:.3e} m/s; finest level n={}: A2 E_inf(X) \
         {:.6e} at t = {} s against A1's {:.6e} at t = {} s, A2 E_2(X) {:.6e}, A2 E_u {:.6e}",
        a1[0].e_u, a1[1].e_u, a1[2].e_u, N_A[2], a2[2].e_inf, T0_A2 + T_END_A, a1[2].e_inf, T_END_A, a2[2].e_2, a2[2].e_u
    );
    c.note(&line);
    notes.push(line);
    c.note(&line3);
    notes.push(line3);
}

/// g'/g'_B: (133.41)'s reduced gravity on rho_ref = rho_l against Birman's
/// g (1 - rho_l/rho_d), 1.02 at this density ratio.
fn birman_ratio() -> f64 {
    (RHO_RATIO - 1.0) / (1.0 - 1.0 / RHO_RATIO)
}

/// Part B's rows (decisions 7 and 8): (b1) Fr_l and (b2) Fr_d on the
/// finest level in [0.44, 0.52], (b3) |Fr_d - Fr_l| <= 0.02; printed: the
/// grid study of Fr_l with its GCI, Birman's-g' values and p0 at the end.
/// Returns the study, when it closes.
fn lock_rows(c: &mut Checks, t: &mut Tally, notes: &mut Vec<String>, runs: &[LockRun]) -> Option<vv::GridStudy> {
    let nn: [usize; 3] = std::array::from_fn(|l| runs[l].n);
    let hs: [f64; 3] = std::array::from_fn(|l| 1.0 / nn[l] as f64);
    let fl: [f64; 3] = std::array::from_fn(|l| runs[l].fr_l);
    let fd: [f64; 3] = std::array::from_fn(|l| runs[l].fr_d);
    let f = &runs[2];
    let lv = Some(levels(hs, fl));
    let what = format!("VER-18 B n={}: Fr_l (b1) within [0.44, 0.52]", f.n);
    row(c, t, Class::P, &what, outside(f.fr_l, FR_BAND), 0.0, lv, format!("{:.6}", f.fr_l));
    let what = format!("VER-18 B n={}: Fr_d (b2) within [0.44, 0.52]", f.n);
    row(c, t, Class::P, &what, outside(f.fr_d, FR_BAND), 0.0, Some(levels(hs, fd)), format!("{:.6}", f.fr_d));
    let sym = (f.fr_d - f.fr_l).abs();
    let what = format!("VER-18 B n={}: |Fr_d - Fr_l| (b3) <= 0.02", f.n);
    let shown = format!("{sym:.6}");
    row(c, t, Class::P, &what, if sym.is_finite() { sym } else { f64::INFINITY }, SYM_TOL, None, shown);
    let study = vv::grid_study(&levels(hs, fl)).ok();
    let k = birman_ratio().sqrt();
    let mut lines = vec![format!(
        "VER-18 B grid study of Fr_l over n = {}/{}/{} (h = 1/n, printed, not banded): {}",
        nn[0], nn[1], nn[2],
        study.as_ref().map_or("did not close".to_string(), |s| s.one_line())
    )];
    for r in runs {
        lines.push(format!(
            "VER-18 B n={}: Fr_d {:.6} and Fr_l {:.6} on (133.41)'s g'; on Birman's g'_B = g(1 - \
             rho_l/rho_d) {:.6} and {:.6} (x sqrt(g'/g'_B) = {:.6}); p0 at the end {:.6} Pa against \
             {P0} (printed)",
            r.n, r.fr_d, r.fr_l, r.fr_d * k, r.fr_l * k, k, r.p0_end
        ));
    }
    for l in lines {
        c.note(&l);
        notes.push(l);
    }
    study
}

/// Everything the result document is built from.
struct Ver18Runs {
    a1: Vec<DiffRun>,
    a2: Vec<DiffRun>,
    /// A3 (SPEC-LIT §133.18).
    a3: Vec<DiffRun>,
    lock: Vec<LockRun>,
    notes: Vec<String>,
}

/// File one gate's registry report when any of its rows missed.
fn report(c: &mut Checks, gate: &'static str, against: &'static str, t: Tally, extra: Vec<String>, study: Option<vv::GridStudy>) {
    let mut detail = t.missed;
    detail.extend(extra);
    if detail.is_empty() {
        return;
    }
    let uncertainty = match study.map(Ok).or_else(|| t.first_levels.map(|lv| vv::grid_study(&lv))) {
        Some(Ok(s)) => Uncertainty::Study(s),
        _ => Uncertainty::SingleMesh(
            "three levels were run, but the docs/19 94 study of the first missed quantity did not \
             close (non-monotone, non-finite or a failed run)",
        ),
    };
    c.report(GateReport {
        verdict: Verdict::Misses,
        how: How::Live,
        gate,
        against,
        headline: format!(
            "{} of the gate's rows leave the bands of docs/19 4.3 / SPEC-LIT 133.16",
            detail.len()
        ),
        detail,
        uncertainty: Some(uncertainty),
    });
}

/// Section VER-18's body. `validate.rs` opens [`GATE_ERF`]; Part A runs and
/// reports under it, then the scope is re-entered as [`GATE_LX`] for Part B
/// (re-entering replaces the open gate), and the result document is written.
pub(crate) fn check_ver18(c: &mut Checks) -> Result<()> {
    let clock = Instant::now();
    let driver = std::env::current_exe()
        .path("current_exe")?
        .with_file_name(format!("ofgpu-lowmach{}", std::env::consts::EXE_SUFFIX));
    if !driver.exists() {
        c.skip("VER-18: binary diffusion and the lock exchange through ofgpu-lowmach", "ofgpu-lowmach is not built");
        return Ok(());
    }
    let mut notes = vec![format!(
        "rung {RUNG}: part A n = {}/{}/{} (N_d = {}/{}/{}, dt = {}/{}/{} s for 5 s, A2 from (133.38) at t0 = 1.25 s), part B \
         n = {}/{}/{} cells across H to t* = 8",
        N_A[0], N_A[1], N_A[2], ND[0], ND[1], ND[2], DT_A[0], DT_A[1], DT_A[2],
        lock_levels()[0], lock_levels()[1], lock_levels()[2]
    )];
    c.note(&notes[0].clone());
    let mut scratch: Vec<PathBuf> = Vec::new();
    let mut dir_for = |i: usize| -> Result<PathBuf> {
        let dir = std::env::temp_dir().join(format!("ofgpu_ver18_{}_{i}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).path(&dir)?;
        scratch.push(dir.clone());
        Ok(dir)
    };

    // Part A, under GATE_ERF.
    let (mut ta, mut missed_a) = (Tally::default(), Vec::new());
    let (mut a1, mut a2) = (Vec::new(), Vec::new());
    for (l, (&n, &dt)) in N_A.iter().zip(&DT_A).enumerate() {
        a1.push(run_diffusion(c, &driver, &dir_for(l)?, Pair::EqualW, n, dt, &mut missed_a)?);
        a2.push(run_diffusion(c, &driver, &dir_for(3 + l)?, Pair::Nh3Air, n, dt, &mut missed_a)?);
    }
    // A3 (SPEC-LIT §133.18): after A1 and A2, which it leaves unchanged.
    let mut a3 = Vec::new();
    for (l, (&n, &dt)) in N_A.iter().zip(&DT_A).enumerate() {
        a3.push(run_diffusion(c, &driver, &dir_for(9 + l)?, Pair::Nh3AirMa, n, dt, &mut missed_a)?);
    }
    notes.extend(a1.iter().chain(&a2).chain(&a3).map(|r| r.line.clone()));
    diffusion_rows(c, &mut ta, &mut notes, &a1, &a2, &a3);
    report(c, GATE_ERF, AGAINST_ERF, ta, missed_a, None);
    c.note(&format!("VER-18 part A done at {:.1} s", clock.elapsed().as_secs_f64()));

    // Part B, under GATE_LX.
    c.enter_gate(GATE_LX);
    let (mut tb, mut missed_b) = (Tally::default(), Vec::new());
    let mut lock = Vec::new();
    for (l, n) in lock_levels().into_iter().enumerate() {
        lock.push(run_lock(c, &driver, &dir_for(6 + l)?, n, &mut missed_b)?);
    }
    notes.extend(lock.iter().map(|r| r.line.clone()));
    let study = lock_rows(c, &mut tb, &mut notes, &lock);
    report(c, GATE_LX, AGAINST_LX, tb, missed_b, study);
    notes.extend(regime_notes());
    c.note(&format!("VER-18 part B done at {:.1} s", clock.elapsed().as_secs_f64()));

    let runs = Ver18Runs { a1, a2, a3, lock, notes };
    write_document(c, &runs)?;
    c.note(&format!("VER-18 section wall time {:.1} s", clock.elapsed().as_secs_f64()));
    for d in &scratch {
        let _ = std::fs::remove_dir_all(d);
    }
    Ok(())
}

/// The regime and reference-density lines of SPEC-LIT §133.16.
fn regime_notes() -> Vec<String> {
    let ub = u_b();
    vec![
        format!(
            "regime: Boussinesq - the driver's momentum equation is kinematic (SPEC-LIT 5) and the \
             density ratio enters only the force (133.30), so this is the Boussinesq lock exchange \
             with g' = g (rho_d/rho_l - 1) = {:.6} m/s2 on rho_ref = rho_l (133.41); rho_d/rho_l = \
             {}, gamma = rho_l/rho_d = {:.5}, u_b = sqrt(g'H) = {ub:.17} m/s, Re_H = u_b H/nu = {:.1}, \
             Gr = (sqrt(g'H/2) (H/2)/nu)^2 = {:.4e}, Sc = 1, 2-D, slip floor and lid",
            g_prime(), RHO_RATIO, 1.0 / RHO_RATIO, ub * H / NU_B,
            ((g_prime() * H / 2.0).sqrt() * (H / 2.0) / NU_B).powi(2)
        ),
        format!(
            "reference density: Birman's g'_B = g (1 - gamma) is {:.2} % smaller than (133.41)'s g', \
             so the convention moves Fr by at most {:.2} % (printed per level, not banded)",
            100.0 * (1.0 - 1.0 / birman_ratio()),
            100.0 * (birman_ratio().sqrt() - 1.0)
        ),
        "bands: part A's orders within docs/19 4.1's [p_f - 0.3, p_f + 0.5] = [1.7, 2.5] of the formal \
         order 2 (Roache 2002's known-zero-limit order); part B's Fr within [0.44, 0.52] - Benjamin \
         (1968) and Shin et al. (2004)'s 1/2 plus 4 % above, Härtel et al. (2000)'s slip high-Gr 0.487 \
         less their 10 % laboratory span below - and |Fr_d - Fr_l| <= 0.02 (SPEC-LIT 133.16 \
         decisions 7 and 8)"
            .to_string(),
    ]
}

// ==========================================================================
//  The result document (docs/19 8)
// ==========================================================================

/// A series with every point whose x or y is not finite dropped.
fn series(label: String, engine: &str, style: &str, x: &[f64], y: &[f64]) -> Series {
    let (xs, ys): (Vec<f64>, Vec<f64>) =
        x.iter().zip(y).filter(|(a, b)| a.is_finite() && b.is_finite()).map(|(&a, &b)| (a, b)).unzip();
    Series { label, engine: engine.to_string(), style: style.to_string(), x: xs, y: ys }
}

/// The two engines' series, f64 first: `mine` fresh, the other engine's
/// kept from the existing chart of the same title.
fn merge_series(prev: Option<&Document>, title: &str, engine: Engine, mine: Vec<Series>) -> Vec<Series> {
    let other = engine.other();
    let theirs: Vec<Series> = prev
        .and_then(|d| d.charts.iter().find(|ch| ch.title == title))
        .map(|ch| ch.series.iter().filter(|s| s.engine == other.key()).cloned().collect())
        .unwrap_or_default();
    if other == Engine::F64 {
        [theirs, mine].concat()
    } else {
        [mine, theirs].concat()
    }
}

/// A chart with the given axes.
fn chart(title: &str, x_label: &str, y_label: &str, logs: (bool, bool), caption: &str, series: Vec<Series>) -> Chart {
    Chart {
        title: title.to_string(),
        x_label: x_label.to_string(),
        y_label: y_label.to_string(),
        x_log: logs.0,
        y_log: logs.1,
        caption: caption.to_string(),
        series,
    }
}

/// The slope-2 reference through the first point of `<base> (f64)`, else
/// of `<base> (single)`; nothing when neither has a point.
fn slope2_ref(series: &[Series], base: &str) -> Option<Series> {
    let want = |k: &str| format!("{base} ({k})");
    let s = series
        .iter()
        .find(|s| s.label == want("f64") && !s.x.is_empty())
        .or_else(|| series.iter().find(|s| s.label == want("single") && !s.x.is_empty()))?;
    let (x0, y0) = (s.x[0], s.y[0]);
    Some(Series {
        label: "slope 2".to_string(),
        engine: "ref".to_string(),
        style: "dash".to_string(),
        x: s.x.clone(),
        y: s.x.iter().map(|&x| y0 * (x / x0).powi(2)).collect(),
    })
}

/// The four charts: `engine`'s series fresh, the other engine's kept, the
/// references (host f64, the same whichever engine wrote) rebuilt.
fn build_charts(engine: Engine, runs: &Ver18Runs, prev: Option<&Document>) -> Vec<Chart> {
    let (key, style) = (engine.key(), engine.style());
    let mut charts = Vec::new();

    let title = "binary diffusion: error against h";
    let h: Vec<f64> = N_A.iter().map(|&n| L_A / n as f64).collect();
    let col = |rs: &[DiffRun], f: &dyn Fn(&DiffRun) -> f64| -> Vec<f64> { rs.iter().map(f).collect() };
    let mine = vec![
        series(format!("A1 L-inf ({key})"), key, style, &h, &col(&runs.a1, &|r| r.e_inf)),
        series(format!("A2 X L-inf ({key})"), key, style, &h, &col(&runs.a2, &|r| r.e_inf)),
        series(format!("A2 u ({key})"), key, style, &h, &col(&runs.a2, &|r| r.e_u)),
        series(format!("A3 X L-inf ({key})"), key, style, &h, &col(&runs.a3, &|r| r.e_inf)),
    ];
    let mut s = merge_series(prev, title, engine, mine);
    s.extend(slope2_ref(&s, "A1 L-inf"));
    charts.push(chart(
        title, "h (m)", "error", (true, true),
        "log-log, A1 at t = 5 s and A2 at t = 6.25 s (started from (133.38) at 1.25 s): A1's L-inf of Y - erf (133.38), A2's L-inf of X - erf and A2's \
         max|u - (133.39)|/max|(133.39)| against h at r = D dt/h^2 = 0.5, with slope 2 through the \
         first A1 point",
        s,
    ));

    let title = "binary diffusion at t = 6.25 s, finest level";
    let f = &runs.a2[2];
    let te = if f.t.is_finite() { f.t } else { T0_A2 + T_END_A };
    let peak = u_peak(te, W_NH3, D_A);
    let un: Vec<f64> = f.u.iter().map(|u| u / peak).collect();
    let mine = vec![
        series(format!("A2 X ({key})"), key, style, &f.x, &f.xa),
        series(format!("A2 u/max|u_exact| ({key})"), key, style, &f.x, &un),
    ];
    let mut s = merge_series(prev, title, engine, mine);
    let xe: Vec<f64> = (0..=400).map(|i| L_A * i as f64 / 400.0).collect();
    let ex: Vec<f64> = xe.iter().map(|&x| erf_mole_fraction(x, te, D_A, X0)).collect();
    let eu: Vec<f64> = xe.iter().map(|&x| binary_velocity(x, te, D_A, X0, W_NH3, W_AIR) / peak).collect();
    s.push(series("X (133.38)".into(), "ref", "dash", &xe, &ex));
    s.push(series("u/max|u| (133.39)".into(), "ref", "dash", &xe, &eu));
    let caption = format!(
        "NH3/air on {} cells at t = 6.25 s (started from (133.38) at t0 = 1.25 s): the NH3 mole \
         fraction and the mass-averaged velocity over the peak of (133.39), with (133.38) and (133.39)",
        N_A[2]
    );
    charts.push(chart(title, "x (m)", "X, u/max|u_exact|", (false, false), &caption, s));
    build_lock_charts(engine, runs, prev, &mut charts);
    charts
}

/// Charts 3 and 4, the lock exchange.
fn build_lock_charts(engine: Engine, runs: &Ver18Runs, prev: Option<&Document>, charts: &mut Vec<Chart>) {
    let (key, style) = (engine.key(), engine.style());
    let title = "lock exchange: front positions against t*";
    let f = &runs.lock[2];
    let ts: Vec<f64> = f.fronts.iter().map(|p| p.0).collect();
    let xd: Vec<f64> = f.fronts.iter().map(|p| p.1).collect();
    let xl: Vec<f64> = f.fronts.iter().map(|p| p.2).collect();
    let mine = vec![
        series(format!("x_d/H ({key})"), key, style, &ts, &xd),
        series(format!("x_l/H ({key})"), key, style, &ts, &xl),
    ];
    let mut s = merge_series(prev, title, engine, mine);
    let tr = [0.0, T_STAR_END];
    s.push(series("6 + t*/2".into(), "ref", "dash", &tr, &[GATE_H, GATE_H + 0.5 * T_STAR_END]));
    s.push(series("6 - t*/2".into(), "ref", "dash", &tr, &[GATE_H, GATE_H - 0.5 * T_STAR_END]));
    charts.push(chart(
        title, "t* = t u_b/H", "x/H", (false, false),
        &format!(
            "the dense (bottom row) and light (top row) fronts on n = {} cells across H at every \
             write, with the energy-conserving fronts at Fr = 1/2 from the gate at x = 6 H; the fit \
             window is t* in [3, 8]",
            f.n
        ),
        s,
    ));

    let title = "lock exchange: Fr against 1/n";
    let inv: Vec<f64> = runs.lock.iter().map(|r| 1.0 / r.n as f64).collect();
    let mine = vec![
        series(format!("Fr_d ({key})"), key, style, &inv, &runs.lock.iter().map(|r| r.fr_d).collect::<Vec<_>>()),
        series(format!("Fr_l ({key})"), key, style, &inv, &runs.lock.iter().map(|r| r.fr_l).collect::<Vec<_>>()),
    ];
    let mut s = merge_series(prev, title, engine, mine);
    s.push(series("Benjamin 1/2".into(), "ref", "dash", &inv, &[0.5; 3]));
    charts.push(chart(
        title, "1/n", "Fr = U/sqrt(g'H)", (false, false),
        "both fronts' Froude numbers over t* in [3, 8] against 1/n (cells across H), with \
         Benjamin's energy-conserving 1/2; the band is [0.44, 0.52] on the finest level",
        s,
    ));
}

/// The metric rows of one engine: (label, value, expect).
fn metric_values(runs: &Ver18Runs) -> Vec<(String, Option<f64>, f64)> {
    let ord = |rs: &[DiffRun], f: &dyn Fn(&DiffRun) -> f64| known_zero_order(f(&rs[1]), f(&rs[2]));
    let fin = |v: f64| v.is_finite().then_some(v);
    let f = &runs.lock[2];
    vec![
        (format!("A1 order of L-inf(Y - erf), log2(E({})/E({}))", N_A[1], N_A[2]), ord(&runs.a1, &|r| r.e_inf), 2.0),
        (format!("A1 order of L2(Y - erf), log2(E({})/E({}))", N_A[1], N_A[2]), ord(&runs.a1, &|r| r.e_2), 2.0),
        (format!("A2 order of L-inf(X - erf), log2(E({})/E({}))", N_A[1], N_A[2]), ord(&runs.a2, &|r| r.e_inf), 2.0),
        (format!("A2 order of L2(X - erf), log2(E({})/E({}))", N_A[1], N_A[2]), ord(&runs.a2, &|r| r.e_2), 2.0),
        (format!("A2 order of the velocity error, log2(E({})/E({}))", N_A[1], N_A[2]), ord(&runs.a2, &|r| r.e_u), 2.0),
        (format!("A3 order of L-inf(X - erf), log2(E({})/E({}))", N_A[1], N_A[2]), ord(&runs.a3, &|r| r.e_inf), 2.0),
        (format!("A3 order of L2(X - erf), log2(E({})/E({}))", N_A[1], N_A[2]), ord(&runs.a3, &|r| r.e_2), 2.0),
        (format!("A3 order of the velocity error, log2(E({})/E({}))", N_A[1], N_A[2]), ord(&runs.a3, &|r| r.e_u), 2.0),
        (format!("lock exchange Fr_l, n = {}", f.n), fin(f.fr_l), 0.5),
        (format!("lock exchange Fr_d, n = {}", f.n), fin(f.fr_d), 0.5),
        (format!("lock exchange |Fr_d - Fr_l|, n = {}", f.n), fin((f.fr_d - f.fr_l).abs()), 0.0),
    ]
}

/// The engine reason of a run at the rung in force.
fn ran_reason() -> String {
    let n = lock_levels();
    format!(
        "ran: REDUCED rung {RUNG}; part A n = {}/{}/{} (N_d = {}/{}/{}, r = 0.5) for the equal-W \
         pair and NH3/air, part B n = {}/{}/{} cells across H to t* = 8",
        N_A[0], N_A[1], N_A[2], ND[0], ND[1], ND[2], n[0], n[1], n[2]
    )
}

/// The document, built whole: `engine`'s runs as the fresh half, the other
/// engine's parts kept from `existing` when it parses - read by
/// [`parse_exact`], so its numbers come back bit for bit. The same inputs
/// give byte-identical output.
fn build_document(engine: Engine, runs: &Ver18Runs, existing: Option<&str>) -> Result<String> {
    let other = engine.other();
    let prev: Option<Document> = existing.and_then(parse_exact);
    let ran_entry = EngineEntry { label: engine.label().to_string(), comparable: true, reason: ran_reason() };
    let other_entry = prev
        .as_ref()
        .map(|d| match other {
            Engine::F64 => d.engines.f64_.clone(),
            Engine::Single => d.engines.single.clone(),
        })
        .unwrap_or_else(|| EngineEntry {
            label: other.label().to_string(),
            comparable: false,
            reason: "not run: run the VER-18 section of ofgpu-validate built with this engine".to_string(),
        });
    let engines = match engine {
        Engine::F64 => Engines { f64_: ran_entry, single: other_entry },
        Engine::Single => Engines { f64_: other_entry, single: ran_entry },
    };
    let charts = build_charts(engine, runs, prev.as_ref());
    let metrics: Vec<Metric> = metric_values(runs)
        .into_iter()
        .map(|(label, v, expect)| {
            let kept = prev.as_ref().and_then(|d| {
                d.metrics.iter().find(|m| m.label == label).and_then(|m| match other {
                    Engine::F64 => m.f64_,
                    Engine::Single => m.single,
                })
            });
            match engine {
                Engine::F64 => Metric { label, f64_: v, single: kept, expect },
                Engine::Single => Metric { label, f64_: kept, single: v, expect },
            }
        })
        .collect();
    let mine: Vec<String> = runs.notes.iter().map(|n| format!("{}: {n}", engine.key())).collect();
    let prefix = format!("{}: ", other.key());
    let theirs: Vec<String> = prev
        .as_ref()
        .map(|d| d.notes.iter().filter(|n| n.starts_with(&prefix)).cloned().collect())
        .unwrap_or_default();
    let notes = if other == Engine::F64 { [theirs, mine].concat() } else { [mine, theirs].concat() };
    let doc = Document { section: "VER-18".to_string(), engines, field: None, charts, metrics, notes };
    let mut text = serde_json::to_string_pretty(&doc)
        .map_err(|e| Error::Config(format!("VER-18: the result document does not serialise: {e}")))?;
    text.push('\n');
    Ok(text)
}

/// The result file, merged over whatever an earlier engine wrote.
fn write_document(c: &mut Checks, runs: &Ver18Runs) -> Result<()> {
    let results_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/vv/results");
    std::fs::create_dir_all(&results_dir).path(&results_dir)?;
    let path = results_dir.join("VER-18.json");
    let existing = std::fs::read_to_string(&path).ok();
    if existing.as_deref().is_some_and(|t| parse_exact(t).is_none()) {
        c.note("the existing docs/vv/results/VER-18.json does not parse; starting fresh");
    }
    let text = build_document(Engine::this(), runs, existing.as_deref())?;
    std::fs::write(&path, &text).path(&path)?;
    c.note("wrote docs/vv/results/VER-18.json");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lowered case of a builder's JSON.
    fn lowered(v: &serde_json::Value) -> ofgpu::io::case_json::LoweredCase {
        let text = serde_json::to_string(v).expect("serialises");
        read_case_jsonc_str(&text, "a VER-18 case").expect("reads").lower().expect("lowers")
    }

    /// Both builders lower to the gate's inputs through SPC-03's
    /// `species.regions` (before SPC-03 landed this failed on the unknown
    /// field `regions`): the cells, A1's one region at Y 1.0, A2's one per
    /// cell at (133.38) at t0, the open face's zero-gradient Y, B's Y_d, nu
    /// and D_CO2 = nu, the W values, gravity, PCG + DIC on p and
    /// `div(phi,Yi)`.
    #[test]
    fn the_cases_lower_to_the_gate_inputs() {
        for (pair, w, scheme) in [(Pair::EqualW, W_AIR, "bounded Gauss linear"), (Pair::Nh3Air, W_NH3, "bounded Gauss linear")] {
            let v = diffusion_case(pair, 200, 0.025);
            let l = lowered(&v);
            assert_eq!((l.block.x.n, l.block.y.n, l.block.z.n), (200, 1, 1));
            let m = l.mixture.as_ref().expect("the mixture route");
            let (a, _) = pair.member();
            assert_eq!(m.names, vec![a.to_string(), "AIR".to_string()]);
            assert_eq!((m.w[a], m.w["AIR"]), (w, W_AIR));
            assert_eq!(m.diffusivity, vec![ofgpu::io::case_chem::MemberDiffusivity::D(D_A)]);
            let grav = |v: &serde_json::Value| -> Vec<f64> {
                v["physics"]["gravity"].as_array().expect("gravity").iter().map(|g| g.as_f64().expect("a number")).collect()
            };
            assert_eq!(grav(&v), vec![0.0, 0.0, 0.0]);
            assert_eq!(v["numerics"]["div"]["div(phi,Yi)"], scheme);
            assert_eq!(l.p_solver.solver, ofgpu::io::case::LinearSolverKind::PCG);
            assert_eq!(l.p_solver.precon, ofgpu::io::case::Preconditioner::Dic);
            let hm = l.build_host_mesh().expect("the mesh");
            if pair == Pair::EqualW {
                assert_eq!(m.regions.len(), 1);
                assert_eq!(m.regions[0].y, vec![1.0]);
                assert_eq!(m.regions[0].max[0], X0);
                let left = ofgpu::io::case_chem::cells_in_box(&hm, &m.regions[0].min, &m.regions[0].max);
                assert_eq!(left.len(), 100, "x0 is a face: exactly n/2 cells");
            } else {
                // One region per cell, each selecting exactly that cell, at
                // the mass fraction of (133.38) at T0_A2.
                assert_eq!(m.regions.len(), 200);
                for (i, r) in m.regions.iter().enumerate() {
                    assert_eq!(ofgpu::io::case_chem::cells_in_box(&hm, &r.min, &r.max), vec![i], "region {i}");
                    assert_eq!(r.y, vec![a2_start_y(i, 200, W_NH3, D_A)], "region {i}");
                }
            }
            assert_eq!(v["species"]["patches"][0]["Y"][a]["type"], "zeroGradient");
        }
        let v = lock_case(16);
        let l = lowered(&v);
        assert_eq!((l.block.x.n, l.block.y.n, l.block.z.n), (192, 1, 16));
        let m = l.mixture.as_ref().expect("the mixture route");
        assert_eq!((m.w["CO2"], m.w["AIR"]), (W_CO2, W_AIR));
        assert_eq!(m.regions.len(), 1);
        assert_eq!(m.regions[0].y, vec![0.057358705199142046]);
        assert_eq!(l.nu, 1.4007141035914508e-5 as Scalar);
        assert_eq!(m.diffusivity, vec![ofgpu::io::case_chem::MemberDiffusivity::D(1.4007141035914508e-5)]);
        assert!(m.composition_buoyancy, "on by default on the mixture route");
        let g: Vec<f64> = v["physics"]["gravity"].as_array().expect("gravity").iter().map(|g| g.as_f64().expect("a number")).collect();
        assert_eq!(g, vec![0.0, 0.0, -9.81]);
        assert_eq!(v["numerics"]["div"]["div(phi,Yi)"], "bounded Gauss vanLeer");
        assert_eq!(l.p_solver.solver, ofgpu::io::case::LinearSolverKind::PCG);
        assert_eq!(l.p_solver.precon, ofgpu::io::case::Preconditioner::Dic);
        let hm = l.build_host_mesh().expect("the mesh");
        let dense = ofgpu::io::case_chem::cells_in_box(&hm, &m.regions[0].min, &m.regions[0].max);
        assert_eq!(dense.len(), 96 * 16, "6 H is a face: exactly half the cells");
    }

    /// The twin on the three Part A levels against (133.38) at t = 5 s
    /// reproduces the supervisor's host values (values.py) and converges at
    /// second order.
    #[test]
    fn the_erf_twin_converges_at_second_order() {
        let want_inf = [2.035261e-3, 5.067083e-4, 1.265216e-4];
        let want_2 = [7.124065e-4, 1.778471e-4, 4.444628e-5];
        let (mut ei, mut e2) = ([0.0f64; 3], [0.0f64; 3]);
        let (nd, na, dta) = ([5usize, 10, 20], [100usize, 200, 400], [0.1, 0.025, 0.00625]);
        for l in 0..3 {
            let (n, dt) = (na[l], dta[l]);
            let h = L_A / n as f64;
            assert!((h - (D_A * T_END_A).sqrt() / nd[l] as f64).abs() <= 1e-15);
            assert!((D_A * dt / (h * h) - 0.5).abs() <= 1e-12, "r = 0.5");
            let y = twin(n, dt, (T_END_A / dt).round() as usize, D_A);
            let mut s2 = 0.0;
            for (i, v) in y.iter().enumerate() {
                let e = v - erf_mole_fraction((i as f64 + 0.5) * h, T_END_A, D_A, X0);
                ei[l] = ei[l].max(e.abs());
                s2 += e * e * h / L_A;
            }
            e2[l] = s2.sqrt();
            assert!((ei[l] / want_inf[l] - 1.0).abs() <= 1e-6, "E_inf {} against {}", ei[l], want_inf[l]);
            assert!((e2[l] / want_2[l] - 1.0).abs() <= 1e-6, "E_2 {} against {}", e2[l], want_2[l]);
        }
        let (pi, p2) = ((ei[1] / ei[2]).log2(), (e2[1] / e2[2]).log2());
        assert!((pi - 2.0018).abs() <= 1e-3, "L-inf order {pi}");
        assert!((p2 - 2.0005).abs() <= 1e-3, "L2 order {p2}");
    }

    /// The section's own levels (N_d = 2/4/8, decision 10): r = 0.5, whole
    /// step counts, and the twin's mid-fine orders 2.0045 (L-inf) and 2.0033
    /// (L2) against (133.38), values.py's twin on these levels.
    #[test]
    fn the_section_levels_are_in_the_asymptotic_range() {
        let (mut ei, mut e2) = ([0.0f64; 3], [0.0f64; 3]);
        for l in 0..3 {
            let h = L_A / N_A[l] as f64;
            assert!((h - (D_A * T_END_A).sqrt() / ND[l] as f64).abs() <= 1e-15);
            assert_eq!(D_A * DT_A[l] / (h * h), 0.5, "r = 0.5");
            assert_eq!(T_END_A / DT_A[l], [8.0, 32.0, 128.0][l]);
            let y = twin(N_A[l], DT_A[l], (T_END_A / DT_A[l]) as usize, D_A);
            let mut s2 = 0.0;
            for (i, v) in y.iter().enumerate() {
                let e = v - erf_mole_fraction((i as f64 + 0.5) * h, T_END_A, D_A, X0);
                ei[l] = ei[l].max(e.abs());
                s2 += e * e * h / L_A;
            }
            e2[l] = s2.sqrt();
        }
        let want = ([1.256695e-2, 3.181197e-3, 7.927971e-4], [4.507020e-3, 1.114374e-3, 2.779594e-4]);
        for l in 0..3 {
            assert!((ei[l] / want.0[l] - 1.0).abs() <= 1e-6, "E_inf {}", ei[l]);
            assert!((e2[l] / want.1[l] - 1.0).abs() <= 1e-6, "E_2 {}", e2[l]);
        }
        assert!(((ei[1] / ei[2]).log2() - 2.0045).abs() <= 1e-3);
        assert!(((e2[1] / e2[2]).log2() - 2.0033).abs() <= 1e-3);
    }

    /// (133.39): zero to 1e-14 at the wall and the outlet, its extremum at t
    /// = 5 s -2.992925e-4 m/s at x - x0 = -0.00299 m (scan step 1e-5), and
    /// equal to -(W_A - W_B) D dX/dx / W_bar with dX/dx a centred difference
    /// of (133.38) to 1e-8 relative.
    #[test]
    fn the_binary_velocity_is_the_molar_flux() {
        for x in [0.0, L_A] {
            assert!(binary_velocity(x, T_END_A, D_A, X0, W_NH3, W_AIR).abs() < 1e-14, "u({x})");
        }
        let (k, u) = (-3000..=3000)
            .map(|k| (k, binary_velocity(X0 + k as f64 * 1e-5, T_END_A, D_A, X0, W_NH3, W_AIR)))
            .fold((0, 0.0f64), |a, b| if b.1.abs() > a.1.abs() { b } else { a });
        assert_eq!(k, -299, "the extremum at x - x0 = {} m", k as f64 * 1e-5);
        assert!((u / -2.992925e-4 - 1.0).abs() <= 1e-6, "extremum {u}");
        assert_eq!(u_peak(T_END_A, W_NH3, D_A), u.abs());
        for x in [0.09, 0.097, 0.104] {
            let dx = 1e-6;
            let g = (erf_mole_fraction(x + dx, T_END_A, D_A, X0) - erf_mole_fraction(x - dx, T_END_A, D_A, X0)) / (2.0 * dx);
            let xa = erf_mole_fraction(x, T_END_A, D_A, X0);
            let want = -(W_NH3 - W_AIR) * D_A * g / (xa * W_NH3 + (1.0 - xa) * W_AIR);
            let got = binary_velocity(x, T_END_A, D_A, X0, W_NH3, W_AIR);
            assert!((got / want - 1.0).abs() <= 1e-8, "x {x}: {got} against {want}");
        }
    }

    /// A3 (SPEC-LIT §133.18): `D_12(293.15 K, 101325 Pa)` through the
    /// Lennard-Jones route is the literal to 1e-15, r = D_12 dt/h^2 is
    /// 0.5279630463626975 on every level, (133.39)'s extremum at t = 6.25 s
    /// is -2.750791302992904e-4 m/s at x - x0 = -0.00344 m (the 1e-5 scan),
    /// and the case lowers to mixtureAveraged with the D_12 start.
    #[test]
    fn the_a3_case_is_the_lennard_jones_binary() {
        let d = d12();
        assert!((d / D12_A3 - 1.0).abs() <= 1e-15, "D_12 {d:e} against {D12_A3:e}");
        for l in 0..3 {
            let h = L_A / N_A[l] as f64;
            let r = d * DT_A[l] / (h * h);
            assert!((r - 0.5279630463626975).abs() <= 1e-15, "r {r} on level {l}");
        }
        let t = T0_A2 + T_END_A;
        let (k, u) = (-3000..=3000)
            .map(|k| (k, binary_velocity(X0 + k as f64 * 1e-5, t, d, X0, W_NH3, W_AIR)))
            .fold((0, 0.0f64), |a, b| if b.1.abs() > a.1.abs() { b } else { a });
        assert_eq!(k, -344, "the extremum at x - x0 = {} m", k as f64 * 1e-5);
        assert!((u / -2.750791302992904e-4 - 1.0).abs() <= 1e-12, "extremum {u:e}");
        assert_eq!(u_peak(t, W_NH3, d), u.abs());
        let l = lowered(&diffusion_case(Pair::Nh3AirMa, 40, DT_A[0]));
        let m = l.mixture.as_ref().expect("the mixture route");
        let lj = m.mixture_averaged.as_ref().expect("mixtureAveraged");
        let got: Vec<(&str, f64, f64)> = lj.iter().map(|(n, c)| (n.as_str(), c.sigma_angstrom, c.epsilon_over_k)).collect();
        assert_eq!(got, vec![("NH3", LJ_NH3.0, LJ_NH3.1), ("AIR", LJ_AIR.0, LJ_AIR.1)]);
        assert_eq!(m.diffusivity, vec![ofgpu::io::case_chem::MemberDiffusivity::MixtureAveraged]);
        for (i, r) in m.regions.iter().enumerate() {
            assert_eq!(r.y, vec![a2_start_y(i, 40, W_NH3, d)], "region {i}");
        }
    }

    /// Y_d gives (1/W)_l/(1/W)_d = 1.02 against air to 2e-16, u_b is
    /// sqrt(9.81 (1.02 - 1) 0.1) bit for bit in the gate's expression order
    /// (values.py's; sqrt(9.81 * 0.02 * 0.1) is 0.14007141035914503, 5e-17
    /// lower), and nu makes Re_H = 1000.
    #[test]
    fn the_dense_side_is_two_percent_heavier() {
        let inv_d = Y_D / W_CO2 + (1.0 - Y_D) / W_AIR;
        let ratio = (1.0 / W_AIR) / inv_d;
        assert!((ratio - 1.02).abs() <= 2e-16, "rho_d/rho_l {ratio:?}");
        assert_eq!(u_b().to_bits(), (9.81f64 * (1.02 - 1.0) * 0.1).sqrt().to_bits());
        assert_eq!(u_b(), 0.14007141035914508);
        assert!((u_b() * H / NU_B - 1000.0).abs() <= 1e-10, "Re_H {}", u_b() * H / NU_B);
        // t_end and the steps of decision 7.
        assert!((lock_t_end() - 5.711372491708256).abs() <= 1e-14);
        for n in [16, 32, 64] {
            assert_eq!((lock_t_end() / lock_dt(n)).round() as usize, 16 * n);
        }
    }

    /// The front of an exact ramp: `front_position(1 - c, h, 0.5)` on the
    /// bottom row (dense on the left, its nose moving right) and on the top
    /// row (dense on the left, the light nose moving left) returns the
    /// exact crossing, and the window's slope is the ramp's speed.
    #[test]
    fn the_front_of_a_ramp_is_exact() {
        let n = 16;
        let h = H / n as f64;
        let ts = H / u_b();
        let mut fronts: Vec<(f64, f64)> = Vec::new();
        for k in 0..=32 {
            let t = 0.25 * k as f64 * ts;
            let x_c = GATE_H * H + 0.5 * u_b() * t; // the dense nose at Fr = 1/2
            let y: Vec<f64> = (0..12 * n)
                .map(|i| {
                    let x = (i as f64 + 0.5) * h;
                    Y_D * (0.5 - (x - x_c) / (4.0 * h)).clamp(0.0, 1.0)
                })
                .collect();
            let row: Vec<usize> = (0..12 * n).collect();
            let xf = row_front(&y, &row, h).expect("a crossing");
            assert!((xf - x_c).abs() <= 1e-12, "bottom {xf} against {x_c}");
            fronts.push((t, xf));
        }
        let (s, k) = window_slope(&fronts, ts);
        assert_eq!(k, 21, "t* = 3, 3.25, ..., 8");
        assert!((s.expect("a slope") / u_b() - 0.5).abs() <= 1e-9);
        // The top row: the light nose at x_c moving left, dense to its left.
        let x_c = GATE_H * H - 0.3 * H;
        let y: Vec<f64> = (0..12 * n)
            .map(|i| Y_D * (0.5 - ((i as f64 + 0.5) * h - x_c) / (2.0 * h)).clamp(0.0, 1.0))
            .collect();
        let xf = front_position(&y.iter().map(|v| 1.0 - v / Y_D).collect::<Vec<_>>(), h, 0.5).expect("a crossing");
        assert!((xf - x_c).abs() <= 1e-12, "top {xf} against {x_c}");
    }

    /// Runs with values from `seed`, for the document tests.
    fn synthetic_runs(seed: f64) -> Ver18Runs {
        let d = |n: usize, k: f64| {
            let mut r = DiffRun::failed(n, 10);
            r.t = 5.0;
            r.e_inf = 1e-3 * k * (1.0 + seed);
            r.e_2 = 4e-4 * k * (1.0 + seed);
            r.e_u = 2e-2 * k;
            r.twin = 1e-13;
            r.x = vec![0.05, 0.1, 0.15];
            r.xa = vec![1.0, 0.5 + seed, 0.0];
            r.u = vec![0.0, -1e-4, 0.0];
            r
        };
        let a = || vec![d(100, 1.0), d(200, 0.25), d(400, 0.0625)];
        let l = |n: usize| LockRun {
            n, fr_d: 0.46 + seed / 100.0, fr_l: 0.47, in_window: 21,
            p0_end: P0, fronts: vec![(3.0, 7.5, 4.5), (4.0, 8.0, 4.0 + seed)], line: format!("n={n}"),
        };
        Ver18Runs { a1: a(), a2: a(), a3: a(), lock: vec![l(16), l(32), l(64)], notes: vec![format!("seed {seed}")] }
    }

    /// The other engine's numbers survive a merge bit for bit, hard-to-
    /// round-trip decimals included, and the references are not doubled.
    #[test]
    fn ver18_merge_carries_hard_floats_exactly() {
        let hard = [1.9890526944900786, 0.00018226124445810415, 2.821809500014937e+42];
        let mut runs = synthetic_runs(0.0);
        for (r, &v) in runs.a1.iter_mut().zip(&hard) {
            r.e_inf = v;
        }
        runs.lock[2].fr_l = hard[0];
        let f = build_document(Engine::F64, &runs, None).expect("f64");
        let s = build_document(Engine::Single, &synthetic_runs(0.3), Some(&f)).expect("single");
        let d = parse_exact(&s).expect("parses");
        let z = d.charts[0].series.iter().find(|x| x.label == "A1 L-inf (f64)").expect("series");
        let got: Vec<u64> = z.y.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, hard.iter().map(|v| v.to_bits()).collect::<Vec<u64>>(), "the f64 series lost bits");
        let m = d.metrics.iter().find(|m| m.label == "lock exchange Fr_l, n = 64").expect("metric");
        assert_eq!(m.f64_.map(f64::to_bits), Some(hard[0].to_bits()));
        assert!(m.single.is_some());
        for v in hard {
            let spelled = serde_json::to_string(&v).expect("spells");
            assert!(s.contains(&spelled), "{spelled} is not in the merged text");
        }
        assert!(d.engines.f64_.comparable && d.engines.single.comparable);
        assert_eq!(d.section, "VER-18");
        assert_eq!(d.charts.len(), 4);
        assert_eq!(d.metrics.len(), 11);
        for ch in &d.charts {
            let refs: Vec<&String> = ch.series.iter().filter(|x| x.engine == "ref").map(|x| &x.label).collect();
            let mut dedup = refs.clone();
            dedup.dedup();
            assert_eq!(refs, dedup, "{}: a reference doubled", ch.title);
        }
        // f64 again over the merged file: byte-identical to building it fresh over it.
        let f2 = build_document(Engine::F64, &runs, Some(&s)).expect("f64 again");
        let f3 = build_document(Engine::F64, &runs, Some(&f2)).expect("f64 a third time");
        assert_eq!(f2, f3, "the document is a fixed point");
    }
}
