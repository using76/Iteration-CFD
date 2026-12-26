// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 166 (MON-01) through the programs, from the case file to the rows
//! of `probes.csv` and `forces.csv`:
//!
//! * a laminar channel in balance: the friction on its plates is the pressure
//!   drop times its section;
//! * water at rest: a tank wall carries rho g h A/2 at h/3 from the floor;
//! * gas at rest in closed boxes: the walls together carry its weight;
//! * a cylinder at Re = 100: the Strouhal number and the mean drag against
//!   published values (printed MISSED where they miss, never loosened);
//! * a sloshing tank: the averages are the rows' own sums, and a run cut by a
//!   checkpoint writes the whole run's bytes;
//! * the programs without the blocks refuse them by name.
//!
//! `#[ignore]`: they need a CUDA device. Run them with `--ignored`.
//!
//! No GPL-licensed source was consulted.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use ofgpu::io::polymesh::{write_poly_mesh_raw, PolyMeshRaw};
use ofgpu::{DVec3, Label, PatchInfo, PatchKind};

const SINGLE: bool = cfg!(feature = "single");
const LOWMACH: &str = env!("CARGO_BIN_EXE_ofgpu-lowmach");
const VOF: &str = env!("CARGO_BIN_EXE_ofgpu-vof");

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ofgpu-mon01d-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("scratch dir");
    d
}

fn run(exe: &str, case: &Path, args: &[&str]) -> Output {
    let t0 = std::time::Instant::now();
    let out = Command::new(exe).arg(case).args(args).output().expect("run the program");
    eprintln!("{}: {:.1} s", case.display(), t0.elapsed().as_secs_f64());
    out
}

fn run_ok(exe: &str, case: &Path, args: &[&str]) -> String {
    let out = run(exe, case, args);
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let last = &text[text.len().saturating_sub(4000)..];
    assert!(out.status.success(), "{}\n{last}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    text
}

const LEVELS: usize = 8;

/// Forces of all six walls of a closed box about its floor's middle, and a
/// probe of `field` at each of its LEVELS cell centres along the column.
fn box_output(at: [f64; 3], size: [f64; 3], walls: &str, field: &str) -> String {
    let about = [at[0] + 0.5 * size[0], at[1] + 0.5 * size[1], at[2]];
    let probes: Vec<String> = (0..LEVELS)
        .map(|k| {
            let z = at[2] + size[2] * (k as f64 + 0.5) / LEVELS as f64;
            format!(r#"{{ "name": "l{k}", "point": [{}, {}, {z}], "fields": ["{field}"] }}"#, about[0], about[1])
        })
        .collect();
    format!(
        r#"{{ "forces": [ {{ "name": "all", "patches": [{walls}], "about": {about:?} }} ], "probes": [ {} ] }}"#,
        probes.join(", ")
    )
}

/// The walls of a closed box of gas at rest carry its weight, `rho g` summed
/// over the cells by `density` of each level's probe, and no moment.
fn weight_gate(what: &str, dir: &Path, size: [f64; 3], field: &str, density: impl Fn(f64) -> f64) {
    let (f, p) = (Table::read(&dir.join("forces.csv")), Table::read(&dir.join("probes.csv")));
    let area = size[0] * size[1];
    let mean = (0..LEVELS).map(|k| density(p.last(&format!("{field}_l{k}")))).sum::<f64>() / LEVELS as f64;
    let want = -9.81 * mean * area * size[2];
    let tol = if SINGLE { 1e-4 } else { 1e-6 };
    let force = ((f.last("Fz_all") - want) / want).abs();
    let aside = f.last("Fx_all").hypot(f.last("Fy_all")) / want.abs();
    let moment = ["Mx_all", "My_all", "Mz_all"].iter().map(|m| f.last(m).abs()).fold(0.0, f64::max) / (want.abs() * size[2]);
    let worst = force.max(aside).max(moment);
    gate(
        &format!("gas at rest, {what}"),
        worst <= tol,
        format!("Fz {} against {want}, off by {force:.1e}, sideways {aside:.1e}, moment {moment:.1e} of {tol:.0e}", f.last("Fz_all")),
    );
    assert!(worst < 1e-3, "not a small miss: {worst}");
}

/// A `.csv` of section 166.4: the names and the rows.
struct Table {
    names: Vec<String>,
    rows: Vec<Vec<f64>>,
}

impl Table {
    fn read(path: &Path) -> Self {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let mut lines = text.lines().filter(|l| !l.starts_with('#'));
        let names = lines.next().expect("names").split(',').map(str::to_string).collect();
        let number = |w: &str| w.parse().unwrap_or(f64::NAN);
        Self { names, rows: lines.map(|l| l.split(',').map(number).collect()).collect() }
    }
    fn column(&self, name: &str) -> Vec<f64> {
        let i = self.names.iter().position(|n| n == name).unwrap_or_else(|| panic!("{name}: {:?}", self.names));
        self.rows.iter().map(|r| r[i]).collect()
    }
    fn last(&self, name: &str) -> f64 {
        *self.column(name).last().expect("a row")
    }
}

/// Print a gate; a number that misses is printed MISSED (docs/17's rule).
fn gate(what: &str, ok: bool, text: String) {
    eprintln!("gate  {what}: {text}  {}", if ok { "met" } else { "MISSED" });
}

fn jsonc(dir: &Path, name: &str, text: &str) -> PathBuf {
    let path = dir.join(format!("{name}.jsonc"));
    std::fs::write(&path, text).expect("write the case");
    path
}

/// The output directory of a JSONC case.
fn out_of(case: &Path) -> PathBuf {
    let stem = case.file_stem().expect("a stem").to_string_lossy().into_owned();
    case.with_file_name(format!("{stem}_jsonc"))
}

/// Force per volume f over a periodic channel is a pressure drop f L over the
/// length L, so at balance the plates carry `f L` times the section.
#[test]
#[ignore = "needs a CUDA device"]
fn the_plates_of_a_laminar_channel_carry_the_pressure_drop() {
    let dir = scratch("channel");
    let (l, h, w, f) = (0.5, 1.0, 0.1, 0.012);
    let case = jsonc(
        &dir,
        "channel",
        &format!(
            r#"{{
  "name": "channel",
  "mesh": {{
    "kind": "cartesian", "bounds": {{ "min": [0, 0, 0], "max": [{l}, {h}, {w}] }}, "cells": [4, 8, 1],
    "boundaries": {{ "xmin": "left", "xmax": "right", "ymin": "lower", "ymax": "upper", "zmin": "back", "zmax": "front" }},
    "cyclic": [ {{ "a": "left", "b": "right", "transform": "translate" }} ]
  }},
  "physics": {{ "gravity": [0, 0, 0], "fluid": {{ "nu": 0.1, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
               "buoyancy": "densityRatio" }},
  "sources": [ {{ "type": "momentumSource", "field": "U", "bodyForce": [{f}, 0, 0] }} ],
  "patches": [
    {{ "match": "(back|front)", "kind": "empty" }},
    {{ "match": ".*", "kind": "wall", "U": {{ "type": "fixedValue", "value": [0, 0, 0] }},
      "p": {{ "type": "zeroGradient" }}, "T": {{ "type": "fixedValue", "value": 293.15 }} }}
  ],
  "initial": {{ "U": [0.01, 0, 0], "T": 293.15, "p": 0 }},
  "numerics": {{
    "algorithm": {{ "kind": "SIMPLE" }}, "ddt": "steadyState",
    "div": {{ "default": "Gauss upwind", "div(phi,T)": "bounded Gauss upwind" }}, "grad": "Gauss linear",
    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }},
    "relaxation": {{ "U": 0.7, "p": 0.3, "T": 0.9 }},
    "solvers": [
      {{ "match": "p", "solver": "PBiCGStab", "preconditioner": "DIC", "tolerance": 1e-12, "relTol": 0.001, "maxIter": 500 }},
      {{ "match": "U", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-14, "relTol": 1e-6, "maxIter": 500 }},
      {{ "match": "T", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-12, "relTol": 0.01, "maxIter": 500 }}
    ]
  }},
  "run": {{ "endTime": 250, "deltaT": 1, "adjustTimeStep": false }},
  "output": {{
    "probes": [ {{ "name": "mid", "point": [0.2, 0.5, 0.05], "fields": ["U", "p", "rho"] }} ],
    "forces": [ {{ "name": "plates", "patches": ["lower", "upper"], "about": [0, 0.5, 0.05] }},
               {{ "name": "lower", "patches": ["lower"], "about": [0, 0, 0], "interval": 50 }} ]
  }}
}}"#
        ),
    );
    run_ok(LOWMACH, &case, &["-iters", "250", "-check", "250"]);
    let (forces, probes) = (Table::read(&out_of(&case).join("forces.csv")), Table::read(&out_of(&case).join("probes.csv")));
    assert_eq!(forces.rows.len(), 250, "a row per iteration");
    let rho = probes.last("rho_mid");
    let want = rho * f * l * h * w;
    let miss = (forces.last("Fx_plates") - want).abs() / want;
    let tol = if SINGLE { 1e-4 } else { 1e-6 };
    gate("channel, both plates", miss <= tol, format!("{} N against {want} N, off by {miss:.1e} of {tol:.0e}", forces.last("Fx_plates")));
    let half = forces.last("Fx_lower") / want;
    gate("channel, one plate is half", (half - 0.5).abs() <= tol, format!("{half}"));
    assert!((forces.last("Fx_plates") - forces.last("frictionFx_plates")).abs() < 1e-12 * want.max(1e-3));
    assert!(miss < 1e-2 && (half - 0.5).abs() < 1e-2, "not a small miss: {miss}, {half}");
    // Rows of the entry with an interval of 50.
    let sampled = forces.column("Fx_lower").iter().filter(|x| x.is_finite()).count();
    assert_eq!(sampled, 5);
}

/// Water to the depth h under air, at rest in an open tank.
#[test]
#[ignore = "needs a CUDA device"]
fn a_tank_wall_at_rest_carries_the_waters_weight_at_a_third_of_its_depth() {
    let dir = scratch("rest");
    // Below its own rounding a solve in f32 does not converge, it wanders. And
    // the step is a power of two: ten f32 steps of 0.0002 end 2e-10 short of
    // 0.002, and the sliver of a step that closes the run divides by that.
    let tolerance = if SINGLE { 1e-7 } else { 1e-12 };
    let (g, water, air, h, top, w) = (9.81f64, 1000.0f64, 1.2f64, 1.0f64, 1.125f64, 0.25f64);
    let case = jsonc(
        &dir,
        "rest",
        &format!(
            r#"{{
  "name": "rest",
  "mesh": {{
    "kind": "cartesian", "bounds": {{ "min": [0, 0, 0], "max": [0.5, {top}, {w}] }}, "cells": [8, 288, 1],
    "boundaries": {{ "xmin": "left", "xmax": "right", "ymin": "floor", "ymax": "atmosphere", "zmin": "back", "zmax": "front" }}
  }},
  "physics": {{ "gravity": [0, -{g}, 0], "fluid": {{ "nu": 1e-6, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
               "buoyancy": "densityRatio" }},
  "vof": {{
    "phases": [ {{ "name": "water", "rho": {water}, "mu": 1e-3 }}, {{ "name": "air", "rho": {air}, "mu": 1.8e-5 }} ],
    "sigma": 0.0728,
    "alpha": {{ "cAlpha": 1, "maxAlphaCo": 0.5, "maxAlphaSubCycles": 10, "nAlphaLimiterIters": 3 }}
  }},
  "patches": [
    {{ "match": "(back|front)", "kind": "empty" }},
    {{ "match": "atmosphere", "kind": "open", "p": {{ "type": "fixedValue", "value": 0 }} }},
    {{ "match": ".*", "kind": "wall" }}
  ],
  "initial": {{ "U": [0, 0, 0], "p": 0, "alpha": 0,
    "regions": [ {{ "box": {{ "min": [-1, -1, -1], "max": [2, {h}, 1] }}, "alpha": 1 }} ] }},
  "numerics": {{
    "algorithm": {{ "kind": "PIMPLE", "correctors": 3 }}, "ddt": "Euler",
    "div": {{ "default": "Gauss upwind", "div(rhoPhi,U)": "Gauss upwind" }}, "grad": "Gauss linear",
    "laplacian": {{ "snGrad": "uncorrected", "nonOrthogonalCorrectors": 0 }}, "relaxation": {{ "U": 1 }},
    "solvers": [
      {{ "match": "p_rgh", "solver": "PCG", "preconditioner": "DIC", "tolerance": {tolerance}, "relTol": 0, "maxIter": 3000 }},
      {{ "match": "U", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-10, "relTol": 0, "maxIter": 200 }}
    ]
  }},
  "run": {{ "endTime": 0.03125, "deltaT": 0.00390625 }},
  "output": {{
    "probes": [ {{ "name": "deep", "point": [0.21, 0.1, 0.1], "fields": ["p_rgh"] }} ],
    "forces": [ {{ "name": "left", "patches": ["left"], "about": [0, 0, 0] }},
               {{ "name": "right", "patches": ["right"], "about": [0.5, 0, 0] }},
               {{ "name": "floor", "patches": ["floor"], "about": [0.25, 0, 0] }},
               {{ "name": "leftSolved", "patches": ["left"], "about": [0, 0, 0], "pressure": "solved" }} ]
  }}
}}"#
        ),
    );
    run_ok(VOF, &case, &[]);
    let t = Table::read(&out_of(&case).join("forces.csv"));
    // p = water g (h - y) + offset below h and -air g y above it: `p_rgh` is
    // zero at the open top, so the air's own column is in the numbers.
    let offset = -air * g * h;
    let force = w * (water * g * h * h / 2.0 + offset * h - air * g * (top * top - h * h) / 2.0);
    let moment = w * (water * g * h.powi(3) / 6.0 + offset * h * h / 2.0 - air * g * (top.powi(3) - h.powi(3)) / 3.0);
    let tol = if SINGLE { 1e-4 } else { 1e-5 };
    let mut worst = 0.0f64;
    // The outward force on the left wall points to -x; about the floor's edge
    // it turns by +z, as (0, y) x (-P, 0) does.
    for (what, got, want) in [
        ("left force", t.last("Fx_left"), -force),
        ("left moment", t.last("Mz_left"), moment),
        ("right force", t.last("Fx_right"), force),
        ("right moment", t.last("Mz_right"), -moment),
        ("floor force", t.last("Fy_floor"), -0.5 * w * (water * g * h + offset)),
    ] {
        let miss = ((got - want) / want).abs();
        worst = worst.max(miss);
        gate(&format!("water at rest, {what}"), miss <= tol, format!("{got} against {want}, off by {miss:.1e} of {tol:.0e}"));
    }
    let water_alone = water * g * h * h / 2.0 * w;
    eprintln!("the water alone: {water_alone} N at h/3; with the air's column {force} N at {} h", moment / force / h);
    assert!(worst < 1e-3, "not a small miss: {worst}");
    assert!((t.last("Fx_leftSolved") - t.last("Fx_left")).abs() > 0.1 * force, "the solver's own is another number");
}

/// An O-grid of `ni` cells around a cylinder of diameter 1 and `nj` out to
/// `r_far`, the spacing in proportion to the radius; one layer of depth 0.1.
fn o_grid(ni: usize, nj: usize, r_far: f64) -> PolyMeshRaw {
    let id = |i: usize, j: usize, k: usize| ((i % ni) + ni * (j + (nj + 1) * k)) as Label;
    let mut points = Vec::new();
    for k in 0..2 {
        for j in 0..=nj {
            let r = 0.5 * (r_far / 0.5).powf(j as f64 / nj as f64);
            for i in 0..ni {
                let a = 2.0 * std::f64::consts::PI * i as f64 / ni as f64;
                points.push(DVec3 { x: r * a.cos(), y: r * a.sin(), z: 0.1 * k as f64 });
            }
        }
    }
    let cell = |i: usize, j: usize| (i % ni + ni * j) as Label;
    // Counter-clockwise seen against its normal: outward in the angle, in the
    // radius and in z; `back` turns a face round.
    let round = |i, j| vec![id(i, j, 0), id(i, j, 1), id(i, j + 1, 1), id(i, j + 1, 0)];
    let ring = |i, j| vec![id(i, j, 0), id(i + 1, j, 0), id(i + 1, j, 1), id(i, j, 1)];
    let flat = |i, j, k| vec![id(i, j, k), id(i, j + 1, k), id(i + 1, j + 1, k), id(i + 1, j, k)];
    let back = |mut f: Vec<Label>| {
        f.reverse();
        f
    };
    let (mut faces, mut owner, mut neighbour) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..nj {
        for i in 0..ni {
            let mut add = |f, n| {
                faces.push(f);
                owner.push(cell(i, j));
                neighbour.push(n);
            };
            if i + 1 < ni {
                add(round(i + 1, j), cell(i + 1, j));
            }
            if i == 0 {
                // The face at angle 0, out of the first cell into the last.
                add(back(round(0, j)), cell(ni - 1, j));
            }
            if j + 1 < nj {
                add(ring(i, j + 1), cell(i, j + 1));
            }
        }
    }
    let mut patches = Vec::new();
    let n_if = neighbour.len();
    let mut patch = |name: &str, type_name: &str, kind, list: Vec<(Vec<Label>, Label)>| {
        patches.push(PatchInfo {
            name: name.to_string(),
            type_name: type_name.to_string(),
            kind,
            start: faces.len() - n_if,
            size: list.len(),
            nbr_patch: None,
        });
        for (f, c) in list {
            faces.push(f);
            owner.push(c);
        }
    };
    patch("cylinder", "wall", PatchKind::Wall, (0..ni).map(|i| (back(ring(i, 0)), cell(i, 0))).collect());
    let far = |i: usize| (ring(i, nj), cell(i, nj - 1));
    let down = |i: &usize| *i < ni / 4 || *i >= 3 * ni / 4;
    patch("inlet", "patch", PatchKind::Generic, (0..ni).filter(|i| !down(i)).map(far).collect());
    patch("outlet", "patch", PatchKind::Generic, (0..ni).filter(down).map(far).collect());
    let layer = |k: usize| {
        (0..ni * nj).map(move |c| {
            let (i, j) = (c % ni, c / ni);
            (if k == 0 { back(flat(i, j, 0)) } else { flat(i, j, 1) }, c as Label)
        })
    };
    patch("back", "empty", PatchKind::Empty, layer(0).collect());
    patch("front", "empty", PatchKind::Empty, layer(1).collect());
    PolyMeshRaw { points, faces, owner, neighbour, patches }
}

/// The mean of `x` and the frequency of its oscillation: whole periods between
/// upward crossings of the mean, the crossings interpolated.
fn frequency(t: &[f64], x: &[f64]) -> (f64, f64, usize) {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let mut up = Vec::new();
    for i in 1..x.len() {
        let (a, b) = (x[i - 1] - mean, x[i] - mean);
        if a < 0.0 && b >= 0.0 {
            up.push(t[i - 1] + (t[i] - t[i - 1]) * a / (a - b));
        }
    }
    let n = up.len().saturating_sub(1);
    let f = if n > 0 { n as f64 / (up[n] - up[0]) } else { 0.0 };
    (mean, f, n)
}

/// Re = 100, two-dimensional: Williamson (1989), J. Fluid Mech. 206, 579-627,
/// gives St = 0.164 for parallel shedding; Park, Kwon & Choi (1998), KSME Int.
/// J. 12, 1200-1205, compute St = 0.165 and a mean drag of 1.33. The gate's
/// bands are 0.164 to 0.167 and 1.32 to 1.36. One fluid, as two equal phases of
/// `ofgpu-vof`: the program that waits for the card least.
#[test]
#[ignore = "needs a CUDA device"]
fn a_cylinder_at_re_100_sheds_and_drags_as_published() {
    let dir = scratch("cylinder");
    let (ni, nj, r_far) = (128, 96, 50.0);
    write_poly_mesh_raw(&dir.join("mesh").join("constant").join("polyMesh"), &o_grid(ni, nj, r_far)).expect("the mesh");
    let case = jsonc(
        &dir,
        "cylinder",
        r#"{
  "name": "cylinder",
  "mesh": { "kind": "polymesh", "path": "mesh" },
  "physics": { "gravity": [0, 0, 0], "fluid": { "nu": 0.01, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 },
               "buoyancy": "densityRatio" },
  "vof": {
    "phases": [ { "name": "fluid", "rho": 1, "mu": 0.01 }, { "name": "same", "rho": 1, "mu": 0.01 } ],
    "sigma": 0,
    "alpha": { "cAlpha": 0, "maxAlphaCo": 1, "maxAlphaSubCycles": 10, "nAlphaLimiterIters": 1 }
  },
  "patches": [
    { "match": "(back|front)", "kind": "empty" },
    { "match": "inlet", "kind": "inlet", "U": { "type": "fixedValue", "value": [1, 0, 0] },
      "p": { "type": "zeroGradient" }, "alpha": { "type": "fixedValue", "value": 1 } },
    { "match": "outlet", "kind": "open", "U": { "type": "zeroGradient" },
      "p": { "type": "fixedValue", "value": 0 }, "alpha": { "type": "zeroGradient" } },
    { "match": ".*", "kind": "wall" }
  ],
  "initial": { "U": [1, 0.3, 0], "p": 0, "alpha": 1 },
  "numerics": {
    "algorithm": { "kind": "PIMPLE", "correctors": 2 }, "ddt": "backward",
    "div": { "default": "Gauss upwind", "div(rhoPhi,U)": "Gauss linear" },
    "grad": "Gauss linear",
    "laplacian": { "snGrad": "uncorrected", "nonOrthogonalCorrectors": 0 },
    "relaxation": { "U": 1 },
    "solvers": [
      { "match": "p_rgh", "solver": "PCG", "preconditioner": "GAMG", "tolerance": 1e-7, "relTol": 0.01, "maxIter": 1000 },
      { "match": "U", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-8, "relTol": 0.001, "maxIter": 200 }
    ]
  },
  "run": { "endTime": 130, "deltaT": 0.05 },
  "output": {
    "forces": [ { "name": "body", "patches": ["cylinder"], "about": [0, 0, 0.05],
      "reference": { "U": 1, "area": 0.1, "length": 1, "rho": 1, "drag": [1, 0, 0], "lift": [0, 1, 0] } } ]
  }
}"#,
    );
    run_ok(VOF, &case, &["-reportEvery", "1000"]);
    let forces = Table::read(&out_of(&case).join("forces.csv"));
    let t = forces.column("t");
    let from = t.iter().position(|t| *t >= 90.0).expect("the last forty");
    let (cl, cd) = (&forces.column("Cl_body")[from..], &forces.column("Cd_body")[from..]);
    let (_, st, periods) = frequency(&t[from..], cl);
    let amplitude = cl.iter().fold(0.0f64, |a, c| a.max(c.abs()));
    let cd = cd.iter().sum::<f64>() / cd.len() as f64;
    eprintln!("{ni} x {nj} cells, far boundary at {r_far} D (blockage {:.1} %), {periods} periods", 100.0 / (2.0 * r_far));
    gate("cylinder, Strouhal", (0.164..=0.167).contains(&st), format!("{st:.4} against 0.164 to 0.167"));
    gate("cylinder, mean Cd", (1.32..=1.36).contains(&cd), format!("{cd:.4} against 1.32 to 1.36"));
    eprintln!("lift amplitude {amplitude:.3} (published 0.32 to 0.34)");
    assert!(periods >= 5 && (0.14..0.19).contains(&st) && (1.2..1.5).contains(&cd), "not a small miss: {st} {cd}");
}

/// A rolling tank whose fields change every step, 200 steps, the average from
/// step 40 on. `cut` writes a checkpoint at step 100.
fn sloshing(dir: &Path, name: &str) -> PathBuf {
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases/sloshingTank.jsonc"))
        .expect("the shipped case");
    let points: Vec<String> = (0..10)
        .map(|k| {
            let (x, y) = (0.03 + 0.1 * k as f64, 0.33 + 0.02 * k as f64);
            format!(r#"{{ "name": "c{k}", "point": [{x}, {y}, 0.01], "fields": ["U", "p_rgh", "rho"] }}"#)
        })
        .collect();
    let output = format!(
        r#""output": {{
    "probes": [ {} ],
    "forces": [ {{ "name": "left", "patches": ["leftWall"], "about": [0.5, 0, 0.01], "interval": 3 }} ],
    "average": {{ "from": 0.04, "fields": ["U", "p_rgh"], "variance": true }}
  }},
  "run": {{ "endTime": 0.2, "deltaT": 0.001 }}
}}"#,
        points.join(",\n      ")
    );
    let at = text.rfind("\"run\"").expect("the run block");
    jsonc(dir, name, &format!("{}{output}\n", &text[..at]))
}

/// A closed box of 4 x 4 x LEVELS cells for the JSONC programs, away from the
/// case's origin; `initial` and `numerics` as they stand in the file.
fn closed_box(dir: &Path, name: &str, physics: &str, initial: &str, numerics: &str, run: &str) -> PathBuf {
    let output = box_output([3.0, 0.0, 2.0], [1.0, 1.0, 2.0], r#""a", "b", "c", "d", "e", "f""#, "rho");
    jsonc(
        dir,
        name,
        &format!(
            r#"{{
  "name": "{name}",
  "mesh": {{
    "kind": "cartesian", "bounds": {{ "min": [3, 0, 2], "max": [4, 1, 4] }}, "cells": [4, 4, {LEVELS}],
    "boundaries": {{ "xmin": "a", "xmax": "b", "ymin": "c", "ymax": "d", "zmin": "e", "zmax": "f" }}
  }},
  "physics": {{ "gravity": [0, 0, -9.81], "fluid": {{ "nu": 1.5e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }},
               "buoyancy": "densityRatio"{physics} }},
  "patches": [ {{ "match": ".*", "kind": "wall", "U": {{ "type": "fixedValue", "value": [0, 0, 0] }},
                "p": {{ "type": "zeroGradient" }}, "T": {{ "type": "zeroGradient" }} }} ],
  "initial": {{ "U": [0, 0, 0], {initial} }},
  "numerics": {{ {numerics} }},
  "run": {run},
  "output": {output}
}}"#
        ),
    )
}

#[test]
#[ignore = "needs a CUDA device"]
fn the_walls_of_a_closed_box_carry_the_weight_of_its_gas() {
    let dir = scratch("gas");
    let size = [1.0, 1.0, 2.0];
    let tolerance = if SINGLE { 1e-7 } else { 1e-13 };
    let numerics = |algorithm: &str, solver: &str| {
        format!(
            r#""algorithm": {algorithm}, "ddt": "Euler", "div": {{ "default": "Gauss upwind" }}, "grad": "Gauss linear",
    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }}, "relaxation": {{ "U": 1, "p": 1, "T": 1 }},
    "solvers": [ {{ "match": "p", {solver}, "tolerance": {tolerance}, "relTol": 0, "maxIter": 500 }},
      {{ "match": "(U|T)", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": {tolerance}, "relTol": 0, "maxIter": 200 }} ]"#
        )
    };
    let low = numerics(r#"{ "kind": "PIMPLE", "correctors": 2 }"#, r#""solver": "PCG", "preconditioner": "DIC""#);
    let run = r#"{ "endTime": 0.5, "deltaT": 0.0625 }"#;
    let case = closed_box(&dir, "lowmach", "", r#""T": 440, "p": 0"#, &low, run);
    run_ok(LOWMACH, &case, &["-endTime", "0.5", "-deltaT", "0.0625", "-sealed"]);
    weight_gate("ofgpu-lowmach at 440 K", &out_of(&case), size, "rho", |rho| rho);

    // The whole pressure: each level starts at the pressure that the scheme's
    // own faces balance, so nothing moves.
    let (r_t, dz) = (8.31446261815324 / 0.0289647 * 440.0, size[2] / LEVELS as f64);
    let mut p = 0.0;
    let mut regions = Vec::new();
    for k in 0..LEVELS {
        let z = 2.0 + dz * k as f64;
        regions.push(format!(r#"{{ "box": {{ "min": [0, -1, {z}], "max": [9, 2, {}] }}, "p": {p}, "T": 440 }}"#, z + dz));
        // p' - p = -g dz (rho' + rho)/2 with rho = (p + 1e5)/(R T).
        let h = 9.81 * dz / (2.0 * r_t);
        p = (p + 1e5) * (1.0 - h) / (1.0 + h) - 1e5;
    }
    let physics = r#", "compressible": { "gamma": 1.4, "W": 0.0289647, "Pr": 0.71, "viscosity": { "model": "const", "mu": 1.8e-5 }, "pOperating": 1e5 }"#;
    let initial = format!(r#""p": 0, "T": 440, "regions": [ {} ]"#, regions.join(", "));
    let full = numerics(r#"{ "kind": "PIMPLE", "correctors": 2, "outerCorrectors": 2 }"#, r#""solver": "PBiCGStab", "preconditioner": "DILU""#);
    let case = closed_box(&dir, "compressible", physics, &initial, &full, r#"{ "endTime": 1.220703125e-4, "deltaT": 3.0517578125e-5 }"#);
    run_ok(env!("CARGO_BIN_EXE_ofgpu-compressible"), &case, &[]);
    weight_gate("ofgpu-compressible, isothermal column", &out_of(&case), size, "rho", |rho| rho);

    // `ofgpu-buoyant`, per density, in both forms; warmer upwards by 5 K a
    // level the linear one is exact in the scheme, the ratio of second order.
    // The steps are short because the first ones leave a trace of motion that
    // friction takes long to end. The solver is named: under `single` the trial
    // of the candidates on this box was not over after 100 s.
    let head = |class: &str, object: &str| format!("FoamFile\n{{\n    format ascii;\n    class {class};\n    object {object};\n}}\n");
    let rows = dir.join("rows.jsonc");
    let names = ["back", "fixedWall", "front", "leftWall", "movingWall", "rightWall"];
    let walls = names.map(|n| format!("\"{n}\"")).join(", ");
    std::fs::write(&rows, box_output([0.0; 3], [0.1; 3], &walls, "T")).expect("the file");
    for (name, linear, floor, slope) in [("ratio", false, 440.0, 0.0), ("linear", true, 320.0, 0.0), ("stratified", true, 300.0, 5.0)] {
        let case = dir.join(name);
        let made = Command::new(env!("CARGO_BIN_EXE_ofgpu-generate-mesh")).arg("cavity").arg(&case).args(["4", "4", "8"]).output();
        assert!(made.expect("run the generator").status.success());
        let each = |bc: &str| names.map(|n| format!("    {n} {{ {bc} }}\n")).concat();
        let write = |file: &str, text: String| std::fs::write(case.join(file), text).expect("a case file");
        write("constant/g", head("uniformDimensionedVectorField", "g") + "dimensions [0 1 -2 0 0 0 0];\nvalue (0 0 -9.81);\n");
        write(
            "0/U",
            head("volVectorField", "U") + "dimensions [0 1 -1 0 0 0 0];\ninternalField uniform (0 0 0);\nboundaryField\n{\n" + &each("type noSlip;") + "}\n",
        );
        let t: String = (0..LEVELS).map(|k| format!("{}\n", floor + slope * k as f64).repeat(16)).collect();
        write(
            "0/T",
            head("volScalarField", "T") + &format!("dimensions [0 0 0 1 0 0 0];\ninternalField nonuniform List<scalar>\n128\n(\n{t})\n;\nboundaryField\n{{\n") + &each("type zeroGradient;") + "}\n",
        );
        let props = std::fs::read_to_string(case.join("constant/physicalProperties")).expect("the properties");
        write("constant/physicalProperties", props + "\nTRef 293.15;\n" + if linear { "buoyancy boussinesq;\nbeta 0.002;\n" } else { "" });
        let solution = std::fs::read_to_string(case.join("system/fvSolution")).expect("fvSolution");
        write("system/fvSolution", solution.replace("1e-08", if SINGLE { "1e-6" } else { "1e-13" }).replace("0.01;", "0;").replace("0.1;", "0;"));
        run_ok(
            env!("CARGO_BIN_EXE_ofgpu-buoyant"),
            &case,
            &["-endTime", "0.0009765625", "-deltaT", "0.0001220703125", "-nCorrectors", "1", "-backend", "pbicgstab", "-noPotential", "-monitor", &rows.to_string_lossy()],
        );
        let density = |t: f64| if linear { 1.0 - 0.002 * (t - 293.15) } else { 293.15 / t };
        weight_gate(&format!("ofgpu-buoyant {name}, per density"), &case, [0.1; 3], "T", density);
    }
}

/// The internal values of a field file's `component` of `width`.
fn field_values(path: &Path, width: usize, component: usize) -> Vec<f64> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let at = text.find("internalField").expect("internalField");
    let open = at + text[at..].find("\n(").expect("a list") + 2;
    let close = open + text[open..].find("\n)").expect("the list's end");
    text[open..close]
        .split(|c: char| c.is_whitespace() || c == '(' || c == ')')
        .filter(|w| !w.is_empty())
        .skip(component)
        .step_by(width)
        .map(|w| w.parse().expect("a number"))
        .collect()
}

#[test]
#[ignore = "needs a CUDA device"]
fn averages_are_the_rows_sums_and_a_cut_run_writes_the_whole_runs_bytes() {
    let dir = scratch("sloshing");
    let whole = sloshing(&dir, "whole");
    run_ok(VOF, &whole, &["-restartWrite", "100", "-reportEvery", "100"]);
    // It goes on to a step that ends early at 0.1005, whose rows the resumed
    // run has to drop.
    let first = sloshing(&dir, "first");
    run_ok(VOF, &first, &["-endTime", "0.1005", "-restartWrite", "100", "-reportEvery", "100"]);
    let kept = dir.join("half.mcr");
    std::fs::copy(out_of(&first).join("restart.mcr"), &kept).expect("the checkpoint");
    run_ok(VOF, &first, &["-restartFrom", &kept.to_string_lossy(), "-reportEvery", "100"]);

    for f in ["probes.csv", "forces.csv"] {
        let read = |c: &Path| std::fs::read(out_of(c).join(f)).expect("the rows");
        assert!(read(&whole) == read(&first), "{f} of the cut run differs");
    }
    let end = |c: &Path| {
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(out_of(c)).expect("out").map(|e| e.expect("entry").path()).collect();
        dirs.retain(|p| p.is_dir());
        dirs.sort_by(|a, b| {
            let t = |p: &Path| p.file_name().and_then(|n| n.to_str()).and_then(|n| n.parse::<f64>().ok()).unwrap_or(-1.0);
            t(a).total_cmp(&t(b))
        });
        dirs.pop().expect("a time directory")
    };
    let mut compared = 0;
    for f in std::fs::read_dir(end(&whole)).expect("fields") {
        let f = f.expect("entry").path();
        let name = f.file_name().expect("a name").to_owned();
        assert!(std::fs::read(&f).expect("whole") == std::fs::read(end(&first).join(&name)).expect("cut"), "{name:?} differs");
        compared += 1;
    }
    assert!(compared >= 3 + 7 + 2, "the averages are among the {compared} files");

    // Against the rows: the fields at cell centres, 200 of them, in f64.
    let probes = Table::read(&out_of(&whole).join("probes.csv"));
    assert_eq!(probes.rows.len(), 200);
    let t = probes.column("t");
    // (166.7) from the rows' own times, which the single build rounds.
    let weight = |n: usize| (t[n] - if n > 0 { t[n - 1] } else { 0.0 }).min(t[n] - 0.04).max(0.0);
    let mut worst = 0.0f64;
    for k in 0..10 {
        let cell = (0.33 / 0.02 + k as f64).floor() as usize * 50 + 1 + 5 * k;
        for (field, column) in [("UMean", format!("Ux_c{k}")), ("p_rghMean", format!("p_rgh_c{k}"))] {
            let v: Vec<(f64, f64)> = probes.column(&column).into_iter().enumerate().map(|(n, v)| (weight(n), v)).collect();
            let total = v.iter().map(|(w, _)| w).sum::<f64>();
            let mean = v.iter().map(|(w, v)| w * v).sum::<f64>() / total;
            let var = v.iter().map(|(w, v)| w * (v - mean) * (v - mean)).sum::<f64>() / total;
            let (width, var_file) = if field == "UMean" { (3, "UVar_xx") } else { (1, "p_rghVar") };
            let got = field_values(&end(&whole).join(field), width, 0)[cell];
            let got_var = field_values(&end(&whole).join(var_file), 1, 0)[cell];
            worst = worst.max(((got - mean) / mean).abs()).max(((got_var - var) / var).abs());
        }
    }
    // The files hold six digits, so half a unit of the last is the most they
    // can be off; `tests/monitor.rs` compares the f64 state itself.
    let tol = 5.0e-6;
    gate("averages against the rows' f64 sums", worst <= tol, format!("off by {worst:.1e} of {tol:.0e}"));
    assert!(worst < 1e-3, "not a small miss: {worst}");
}

/// The programs that read a case as dictionaries take the blocks from a file.
#[test]
#[ignore = "needs a CUDA device"]
fn the_dictionary_programs_take_the_blocks_from_a_file() {
    let dir = scratch("file");
    let rows = dir.join("rows.jsonc");
    let blocks = r#"{ "probes": [ { "name": "mid", "point": [0.1, 0.05, 0.05], "fields": ["U", "nut"], "interval": 5 } ],
             "forces": [ { "name": "walls", "patches": WALLS, "centre": [0, 0, 0] } ] }"#;
    let average = dir.join("average.jsonc");
    std::fs::write(&average, r#"{ "average": { "from": 0, "fields": ["U"] } }"#).expect("the file");
    for (exe, model, pressure) in [
        (env!("CARGO_BIN_EXE_ofgpu-k-epsilon"), "kEpsilon", false),
        (env!("CARGO_BIN_EXE_ofgpu-k-omega"), "kOmega", false),
        (env!("CARGO_BIN_EXE_ofgpu-sa"), "SpalartAllmaras", false),
        (env!("CARGO_BIN_EXE_ofgpu-buoyant"), "kEpsilon", true),
    ] {
        let case = dir.join(format!("{model}{pressure}"));
        // Spalart-Allmaras has no k for a wall function (56.7).
        let wall_model = if model == "SpalartAllmaras" { "lowRe" } else { "standard" };
        let (kind, walls) =
            if pressure { ("plume", r#"["floor", "ceiling"]"#) } else { ("channel", r#"["bottomWall", "topWall"]"#) };
        std::fs::write(&rows, blocks.replace("WALLS", walls)).expect("the file");
        let made = Command::new(env!("CARGO_BIN_EXE_ofgpu-generate-mesh")).arg(kind).arg(&case).args(["8", "6", "4", "-wallModel", wall_model]).output();
        assert!(made.expect("run the generator").status.success());
        let mt = case.join("constant").join("momentumTransport");
        let text = std::fs::read_to_string(&mt).expect("momentumTransport");
        std::fs::write(&mt, text.replace("kEpsilon;", &format!("{model};"))).expect("momentumTransport");
        let mut args = vec!["-iters", "10"];
        if pressure {
            args.push("-noPotential");
        }
        let (rows, average) = (rows.to_string_lossy(), average.to_string_lossy());
        let out = run(exe, &case, &[&args[..], &["-monitor", &average]].concat());
        let text = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(!out.status.success() && text.contains("output.average"), "{exe}: {text}");
        run_ok(exe, &case, &[&args[..], &["-monitor", &rows]].concat());
        let (f, p) = (Table::read(&case.join("forces.csv")), Table::read(&case.join("probes.csv")));
        assert_eq!((f.rows.len(), p.rows.len()), (10, 2), "{exe}");
        let (whole, friction) = (f.last("Fx_walls"), f.last("frictionFx_walls"));
        assert!(whole.is_finite() && friction.is_finite() && p.last("Ux_mid").is_finite());
        assert!(pressure || whole == friction, "{exe}: {whole} {friction}");
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn what_a_program_cannot_do_it_refuses_by_name() {
    let dir = scratch("refused");
    let case = |name: &str, output: &str| {
        let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases/flatPlateLaminar.jsonc"))
            .expect("the shipped case");
        let at = text.rfind("\"run\"").expect("the run block");
        jsonc(&dir, name, &format!("{}\"output\": {output},\n  {}", &text[..at], &text[at..]))
    };
    let forces = r#"{ "forces": [ { "name": "plate", "patches": ["plate"], "about": [0, 0, 0] } ] }"#;
    let average = r#"{ "average": { "from": 0, "fields": ["U"] } }"#;
    for (exe, case, args, word) in [
        (LOWMACH, case("steady", average), &["-iters", "2"][..], "output.average"),
        (env!("CARGO_BIN_EXE_ofgpu-par"), case("par", forces), &["-np", "1"][..], "output.forces"),
        (
            LOWMACH,
            case("patch", r#"{ "forces": [ { "name": "a", "patches": ["wing"], "about": [0, 0, 0] } ] }"#),
            &["-iters", "2"][..],
            "wing",
        ),
        (
            LOWMACH,
            case("outside", r#"{ "probes": [ { "name": "a", "point": [9, 0, 0], "fields": ["U"] } ] }"#),
            &["-iters", "2"][..],
            "output.probes",
        ),
    ] {
        let out = run(exe, &case, args);
        let text = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(!out.status.success() && text.contains(word), "{exe}: {word} is not in\n{text}");
    }
}
