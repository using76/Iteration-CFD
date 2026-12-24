// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! What the gates share: cases in the user's own format, and rows printed
//! with their bars.
#![allow(dead_code)]

use std::path::Path;

use ofgpu_ultrafast::abi::Row;
use ofgpu_ultrafast::case::Case;
use ofgpu_ultrafast::history::columns;
use ofgpu_ultrafast::solver::{Options, Solver};

pub const G: f64 = 9.81;

pub struct Tank {
    pub size: [f64; 3],
    pub cells: [usize; 3],
    pub open: bool,
    pub two_d: bool,
    pub rho: [f64; 2],
    pub mu: [f64; 2],
    pub gravity: [f64; 3],
    pub end: f64,
    /// More JSON inside `vof`.
    pub vof: String,
    pub regions: String,
    /// More JSON inside each phase, and `initial.T`: a case with phase change.
    pub phase: [String; 2],
    pub t: Option<f64>,
    /// More JSON for the wall at the lowest x.
    pub first_wall: String,
}

impl Default for Tank {
    fn default() -> Self {
        Self {
            size: [1.0, 0.8, 0.02], cells: [50, 40, 1], open: false, two_d: true, rho: [998.2, 1.2], mu: [1.002e-3, 1.8e-5],
            gravity: [0.0, -G, 0.0], end: 1.0, vof: String::new(), regions: String::new(),
            phase: Default::default(), t: None, first_wall: String::new(),
        }
    }
}

impl Tank {
    pub fn case(&self) -> Case {
        let ([a, b, c], [nx, ny, nz]) = (self.size, self.cells);
        let text = format!(
            r#"{{ "name": "tank",
            "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0,0,0], "max": [{a},{b},{c}] }}, "cells": [{nx},{ny},{nz}],
              "boundaries": {{ "xmin": "x0", "xmax": "x1", "ymin": "y0", "ymax": "top", "zmin": "z0", "zmax": "z1" }} }},
            "physics": {{ "gravity": {:?}, "buoyancy": "densityRatio" }},
            "vof": {{ "phases": [ {{ "name": "water", "rho": {}, "mu": {}{} }}, {{ "name": "air", "rho": {}, "mu": {}{} }} ], "sigma": 0 {} }},
            "patches": [ {{ "match": "x0", "kind": "wall"{} }}, {{ "match": "z.", "kind": "{}" }}, {{ "match": "top", {} }}, {{ "match": ".*", "kind": "wall" }} ],
            "initial": {{ "U": [0,0,0], "p": 0, "alpha": 0{}, "regions": [{}] }}, "run": {{ "endTime": {} }} }}"#,
            self.gravity, self.rho[0], self.mu[0], self.phase[0], self.rho[1], self.mu[1], self.phase[1], self.vof,
            self.first_wall, if self.two_d { "empty" } else { "wall" },
            if self.open { r#""kind": "open", "p": { "type": "fixedValue", "value": 0 }"# } else { r#""kind": "wall""# },
            self.t.map(|t| format!(", \"T\": {t}")).unwrap_or_default(), self.regions, self.end
        );
        Case::parse(&text, Path::new(".")).expect("the test's case")
    }
}

/// Shares below the plane y = f(x, z), by m x m columns of every cell.
pub fn below(n: [usize; 3], h: [f64; 3], f: impl Fn(f64, f64) -> f64) -> Vec<f32> {
    let m = 16;
    let mut out = vec![0.0f32; n.iter().product()];
    for k in 0..n[2] {
        for i in 0..n[0] {
            let mut col = vec![0.0f64; n[1]];
            for a in 0..m {
                for b in 0..if n[2] > 1 { m } else { 1 } {
                    let (x, z) = ((i as f64 + (a as f64 + 0.5) / m as f64) * h[0], (k as f64 + (b as f64 + 0.5) / m as f64) * h[2]);
                    let y = f(x, z) / h[1];
                    for (j, c) in col.iter_mut().enumerate() {
                        *c += (y - j as f64).clamp(0.0, 1.0);
                    }
                }
            }
            let s = (m * if n[2] > 1 { m } else { 1 }) as f64;
            for (j, c) in col.iter().enumerate() {
                out[i + n[0] * (j + n[1] * k)] = (c / s) as f32;
            }
        }
    }
    out
}

/// A run's rows in the file's units, with the device's own columns.
pub struct Run {
    pub rows: Vec<[f64; 15]>,
    pub raw: Vec<Row>,
    pub solver: Solver,
}

pub fn run(case: Case, o: Options, alpha: Option<&[f32]>) -> Run {
    let end = case.end_time;
    let mut s = Solver::new(case, o).expect("the solver starts");
    if let Some(a) = alpha {
        s.set_fractions(a).expect("the fractions");
        if s.case.heat.is_some() {
            s.set_superheats([&vec![HOT as f32; a.len()], &vec![0.0; a.len()]]).expect("the temperatures");
        }
    }
    let case = s.case.clone();
    let first = s.initial_row().expect("the first row");
    let (mut rows, mut raw) = (vec![columns(&case, &first)], vec![first]);
    s.run_to(end, &mut |r| {
        rows.push(columns(&case, r));
        raw.push(*r);
        Ok(())
    })
    .expect("the run");
    Run { rows, raw, solver: s }
}

impl Run {
    /// Largest change of the liquid's volume, with what left through the open
    /// side counted.
    pub fn drift(&self) -> f64 {
        let cell: f64 = self.solver.case.spacing().iter().product();
        let v0 = self.rows[0][10];
        self.rows.iter().zip(&self.raw).fold(0.0, |m, (r, d)| m.max(((r[10] + d.v[24] * cell) / v0 - 1.0).abs()))
    }
    pub fn gone(&self) -> f64 {
        let cell: f64 = self.solver.case.spacing().iter().product();
        self.raw[self.raw.len() - 1].v[24] * cell / self.rows[0][10]
    }
    pub fn outside(&self) -> f64 {
        self.raw.iter().fold(0.0, |m, r| m.max(r.v[21]))
    }
    /// Largest speed in any cell, of any step.
    pub fn fastest(&self) -> f64 {
        self.raw.iter().fold(0.0, |m, r| m.max(r.v[18]))
    }
}

/// Rows of a gate: printed as they come, judged at the end.
pub struct Gate {
    name: &'static str,
    missed: Vec<String>,
}

impl Gate {
    pub fn new(name: &'static str) -> Self {
        Self { name, missed: Vec::new() }
    }
    pub fn below(&mut self, what: &str, value: f64, bar: f64) {
        let ok = value <= bar;
        println!("[{}] {what}: {value:.3e} (bar {bar:.1e}) {}", self.name, if ok { "ok" } else { "MISSED" });
        if !ok {
            self.missed.push(what.to_string());
        }
    }
    pub fn above(&mut self, what: &str, value: f64, bar: f64) {
        let ok = value >= bar;
        println!("[{}] {what}: {value:.1} (at least {bar}) {}", self.name, if ok { "ok" } else { "MISSED" });
        if !ok {
            self.missed.push(what.to_string());
        }
    }
    pub fn note(&self, what: &str) {
        println!("[{}] {what}", self.name);
    }
    /// Fails on a row missed that is not among `known`, the misses the
    /// documents already state.
    pub fn judge(self, known: &[&str]) {
        let new: Vec<_> = self.missed.iter().filter(|m| !known.contains(&m.as_str())).collect();
        assert!(new.is_empty(), "{}: missed {new:?}", self.name);
    }
}

/// `(t, cx, cy, cz)` rows of a reference file.
pub fn reference(name: &str) -> Vec<[f64; 4]> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name);
    std::fs::read_to_string(&p)
        .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let v: Vec<f64> = l.split(',').map(|w| w.parse().expect("a number")).collect();
            [v[0], v[1], v[2], v[3]]
        })
        .collect()
}

pub fn path(rows: &[[f64; 15]]) -> Vec<[f64; 4]> {
    rows.iter().map(|r| [r[0], r[11], r[12], r[13]]).collect()
}

fn at(p: &[[f64; 4]], t: f64) -> [f64; 3] {
    let i = p.partition_point(|r| r[0] < t).clamp(1, p.len() - 1);
    let (a, b) = (p[i - 1], p[i]);
    let f = ((t - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    std::array::from_fn(|d| a[d + 1] + f * (b[d + 1] - a[d + 1]))
}

/// RMS distance between two centroids' paths over the RMS excursion of the
/// second from its start; and the largest distance, m.
pub fn path_error(p: &[[f64; 4]], q: &[[f64; 4]]) -> (f64, f64) {
    let end = p[p.len() - 1][0].min(q[q.len() - 1][0]);
    let (mut d2, mut e2, mut most) = (0.0, 0.0, 0.0f64);
    let start = at(q, 0.0);
    for i in 0..=2000 {
        let t = end * i as f64 / 2000.0;
        let (a, b) = (at(p, t), at(q, t));
        let d: f64 = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum();
        d2 += d;
        e2 += (0..3).map(|k| (b[k] - start[k]).powi(2)).sum::<f64>();
        most = most.max(d.sqrt());
    }
    ((d2 / e2).sqrt(), most)
}

/// `cases/sloshingTank.jsonc` on `cells`.
pub fn sloshing(cells: [usize; 3]) -> Case {
    let mut c = Case::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases/sloshingTank.jsonc")).expect("the shipped case");
    c.set_cells(cells).expect("the mesh");
    c
}

/// A column in the corner of a rolling tank half a metre deep, over a layer of
/// water on the floor: the speed case, `scale` times 100 x 80 x 50 cells.
pub fn column(scale: usize, end: f64) -> Case {
    column_tank(scale, end).case()
}

/// The same with phase change; the liquid's superheat is the caller's to set.
pub fn heated_column(scale: usize, end: f64, renewal: &str) -> Case {
    let mut t = column_tank(scale, end);
    t.phase = [r#", "cp": 4182, "kappa": 0.6"#.into(), r#", "cp": 1005, "kappa": 0.026"#.into()];
    t.vof += &format!(r#", "phaseChange": {{ "model": "InterfaceHeat", "TSat": 350, "latentHeat": 2.26e6, "renewal": "{renewal}" }}"#);
    t.t = Some(350.0);
    t.case()
}

fn column_tank(scale: usize, end: f64) -> Tank {
    Tank {
        size: [1.0, 0.8, 0.5],
        cells: [100 * scale, 80 * scale, 50 * scale],
        open: true,
        two_d: false,
        end,
        vof: r#", "motion": { "centre": [0.5, 0, 0], "rampTime": 1.2, "rotation": { "z": [ { "amplitude": 3, "period": 1.2 } ] } }"#.into(),
        regions: r#"{ "box": { "min": [-1,-1,-1], "max": [0.45,0.65,0.35] }, "alpha": 1 },
                    { "box": { "min": [-1,-1,-1], "max": [2,0.15,1] }, "alpha": 1 }"#
            .into(),
        ..Tank::default()
    }
}

/// Nitrogen at 1 atm (rust/tests/vof_interface_heat.rs): cp, kappa, and the
/// latent heat.
pub const CP: [f64; 2] = [2041.0, 1124.0];
pub const KAPPA: [f64; 2] = [0.146, 0.0075];
pub const RHO: [f64; 2] = [806.1, 4.612];
pub const LATENT: f64 = 1.992e5;
pub const T_SAT: f64 = 77.355;
pub const HOT: f64 = 2.0;


pub struct Fluid {
    pub name: &'static str,
    pub rho: [f64; 2],
    pub mu: [f64; 2],
    pub cp: [f64; 2],
    pub kappa: [f64; 2],
    pub t_sat: f64,
    pub latent: f64,
}

/// Nitrogen, hydrogen and carbon dioxide: round values of the liquid and its
/// vapour near 1 atm (carbon dioxide near 0.7 MPa).
pub const FLUIDS: [Fluid; 3] = [
    Fluid { name: "LN2", rho: RHO, mu: [1.6e-4, 5.4e-6], cp: CP, kappa: KAPPA, t_sat: T_SAT, latent: LATENT },
    Fluid { name: "LH2", rho: [70.85, 1.338], mu: [1.32e-5, 1.1e-6], cp: [9700.0, 12000.0], kappa: [0.1035, 0.0169], t_sat: 20.3, latent: 4.46e5 },
    Fluid { name: "LCO2", rho: [1155.0, 18.0], mu: [2.2e-4, 1.13e-5], cp: [1970.0, 950.0], kappa: [0.172, 0.0122], t_sat: 223.0, latent: 3.39e5 },
];


pub fn tank_of(f: &Fluid, size: [f64; 3], cells: [usize; 3], end: f64, more: &str) -> Tank {
    Tank {
        size, cells, end, two_d: cells[2] == 1, rho: f.rho, mu: f.mu,
        phase: std::array::from_fn(|i| format!(r#", "cp": {}, "kappa": {}"#, f.cp[i], f.kappa[i])),
        vof: format!(r#", "phaseChange": {{ "model": "InterfaceHeat", "TSat": {}, "latentHeat": {}{more} }}"#, f.t_sat, f.latent),
        t: Some(f.t_sat),
        ..Tank::default()
    }
}

pub fn with_renewal(mut c: Case, on: bool) -> Case {
    c.heat.as_mut().expect("a case with phase change").renewal = on;
    c
}
