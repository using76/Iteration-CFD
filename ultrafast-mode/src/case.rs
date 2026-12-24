// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The case file: the JSONC `ofgpu-vof` reads, as far as this solver solves
//! it. What it does not solve is refused by the name of its key; what belongs
//! to the other solver's numerics is not read, and `Case::notes` says so.

use std::path::Path;

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::motion::{JsonMotion, TankMotion};
use crate::regex::Regex;
use crate::{fail, Error, Result};

/// A side of the box, in the order x-, x+, y-, y+, z-, z+.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Side {
    Wall,
    /// The atmosphere at this pressure, Pa.
    Open(f64),
    /// One of the two z sides of a 2-D case.
    Empty,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub alpha: f64,
}

#[derive(Debug, Clone)]
pub struct Case {
    pub name: String,
    pub cells: [usize; 3],
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub sides: [Side; 6],
    pub gravity: [f64; 3],
    pub phases: [String; 2],
    pub rho: [f64; 2],
    pub mu: [f64; 2],
    pub motion: Option<TankMotion>,
    pub velocity: [f64; 3],
    /// The fraction outside every region; a later region covers an earlier.
    pub alpha: f64,
    pub regions: Vec<Region>,
    pub end_time: f64,
    pub notes: Vec<String>,
}

/// The file's text as JSON: comments and trailing commas become blanks, so an
/// error still names the right line.
pub fn strip_jsonc(text: &str) -> String {
    let mut out: Vec<u8> = text.bytes().collect();
    let b = text.as_bytes();
    let (mut i, mut comma) = (0, None);
    while i < b.len() {
        match b[i] {
            b'"' => {
                comma = None;
                i += 1;
                while i < b.len() && b[i] != b'"' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
            }
            b'/' if b.get(i + 1) == Some(&b'/') => {
                while i < b.len() && b[i] != b'\n' {
                    out[i] = b' ';
                    i += 1;
                }
                continue;
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                let end = text[i + 2..].find("*/").map_or(b.len(), |e| i + e + 4);
                for c in &mut out[i..end] {
                    if *c != b'\n' {
                        *c = b' ';
                    }
                }
                i = end;
                continue;
            }
            b',' => comma = Some(i),
            b']' | b'}' => {
                if let Some(c) = comma.take() {
                    out[c] = b' ';
                }
            }
            c if c.is_ascii_whitespace() => {}
            _ => comma = None,
        }
        i += 1;
    }
    // Only whole characters were blanked, byte by byte, by ASCII blanks.
    String::from_utf8(out).unwrap_or_default()
}

/// One object of the file, by its path.
struct Block<'a> {
    at: String,
    map: &'a Map<String, Value>,
}

impl<'a> Block<'a> {
    fn new(at: &str, v: &'a Value) -> Result<Self> {
        match v.as_object() {
            Some(map) => Ok(Self { at: at.to_string(), map }),
            None => fail(format!("{}: an object is needed here", if at.is_empty() { "the case" } else { at })),
        }
    }
    fn key(&self, k: &str) -> String {
        if self.at.is_empty() { k.to_string() } else { format!("{}.{k}", self.at) }
    }
    /// Refuses every key but `read`; `why` knows some of the others.
    fn only(&self, read: &[&str], why: &[(&str, &str)]) -> Result<()> {
        if let Some(k) = self.map.keys().find(|k| !read.contains(&k.as_str())) {
            let known = why.iter().find(|(n, _)| n == k).map(|(_, w)| *w);
            return fail(format!(
                "{}: {}",
                self.key(k),
                known.unwrap_or("not a key this solver knows; ofgpu-ultrafast solves two phases in a box without heat, turbulence or phase change")
            ));
        }
        Ok(())
    }
    fn get<T: for<'d> Deserialize<'d>>(&self, k: &str) -> Result<Option<T>> {
        match self.map.get(k) {
            None => Ok(None),
            Some(v) => T::deserialize(v).map(Some).map_err(|e| Error(format!("{}: {e}", self.key(k)))),
        }
    }
    fn need<T: for<'d> Deserialize<'d>>(&self, k: &str) -> Result<T> {
        self.get(k)?.ok_or_else(|| Error(format!("{}: missing", self.key(k))))
    }
    fn block(&self, k: &str) -> Result<Block<'a>> {
        match self.map.get(k) {
            Some(v) => Block::new(&self.key(k), v),
            None => fail(format!("{}: missing", self.key(k))),
        }
    }
}

const HEAT: &str = "ofgpu-ultrafast solves no energy equation yet (unit UF-02); ofgpu-vof runs it";
const TURB: &str = "ofgpu-ultrafast has no turbulence model; ofgpu-vof runs it";

impl Case {
    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Self::parse(&text, path.parent().unwrap_or(Path::new(".")))
    }

    /// `dir` is where a motion table named in the file lies.
    pub fn parse(text: &str, dir: &Path) -> Result<Self> {
        let v: Value = serde_json::from_str(&strip_jsonc(text)).map_err(|e| Error(format!("the case is not JSONC: {e}")))?;
        let top = Block::new("", &v)?;
        top.only(
            &["$schema", "name", "mesh", "physics", "vof", "patches", "initial", "numerics", "run"],
            &[
                ("turbulence", TURB),
                ("output", "ofgpu-ultrafast writes through its command line: -out, -write, -noWrite"),
                ("sources", "ofgpu-ultrafast has no source terms"),
                ("motion", "ofgpu-ultrafast's mesh does not move; the tank's motion is vof.motion"),
            ],
        )?;
        let mut notes = vec![
            "numerics, vof.alpha, vof.interfaceGravity and run's deltaT, maxDeltaT, adjustTimeStep and maxCo are ofgpu-vof's and are not \
             read: this solver has its own schemes and step (-maxCo)"
                .to_string(),
        ];

        let mesh = top.block("mesh")?;
        let kind: String = mesh.need("kind")?;
        if kind != "cartesian" {
            return fail(format!("mesh.kind: \"{kind}\"; ofgpu-ultrafast solves on \"cartesian\" alone"));
        }
        let uniform = "ofgpu-ultrafast's mesh is uniform; there is no spacing to grade";
        mesh.only(
            &["kind", "bounds", "cells", "boundaries"],
            &[("grading", uniform), ("regions", "ofgpu-ultrafast knows the six sides of the box alone"), ("cyclic", "no periodic sides here"), ("wedge", "no wedge here"), ("sector", "no sector here")],
        )?;
        let bounds = mesh.block("bounds")?;
        bounds.only(&["min", "max"], &[])?;
        let (min, max): ([f64; 3], [f64; 3]) = (bounds.need("min")?, bounds.need("max")?);
        let cells: [usize; 3] = mesh.need("cells")?;
        check_box(min, max, cells)?;

        let sides = read_sides(&top, &mesh)?;

        let physics = top.block("physics")?;
        physics.only(&["gravity", "fluid", "buoyancy"], &[("compressible", "ofgpu-ultrafast is incompressible; ofgpu-compressible runs it")])?;
        let gravity: [f64; 3] = physics.need("gravity")?;
        if physics.get::<String>("buoyancy")?.is_some_and(|b| b != "densityRatio") {
            return fail("physics.buoyancy: two phases of different density need \"densityRatio\"");
        }
        if let Some(Value::Object(f)) = physics.map.get("fluid") {
            for k in ["rheology", "PrtModel", "beta"] {
                if f.contains_key(k) {
                    return fail(format!("physics.fluid.{k}: not read by ofgpu-ultrafast, whose two phases are Newtonian and isothermal"));
                }
            }
        }

        let vof = top.block("vof")?;
        vof.only(
            &["phases", "sigma", "alpha", "interfaceGravity", "motion"],
            &[("phaseChange", HEAT), ("marangoni", HEAT)],
        )?;
        let sigma: f64 = vof.get("sigma")?.unwrap_or(0.0);
        if !(sigma.is_finite() && sigma >= 0.0) {
            return fail(format!("vof.sigma: {sigma}; a surface tension is not negative"));
        }
        if sigma != 0.0 {
            notes.push(format!("vof.sigma = {sigma} N/m is NOT applied: this solver has no surface tension force yet"));
        }
        let phases = vof.map.get("phases").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
        if phases.len() != 2 {
            return fail(format!("vof.phases: names {} phase(s); this is a two-phase solver", phases.len()));
        }
        let mut names = [String::new(), String::new()];
        let (mut rho, mut mu) = ([0.0; 2], [0.0; 2]);
        for (i, p) in phases.iter().enumerate() {
            let p = Block::new(&format!("vof.phases[{i}]"), p)?;
            p.only(&["name", "rho", "mu", "nu"], &[("cp", HEAT), ("kappa", HEAT)])?;
            names[i] = p.need("name")?;
            rho[i] = p.need("rho")?;
            mu[i] = match (p.get::<f64>("mu")?, p.get::<f64>("nu")?) {
                (Some(m), None) => m,
                (None, Some(n)) => n * rho[i],
                _ => return fail(format!("{}: state one of mu (dynamic) and nu (kinematic)", p.at)),
            };
            if !(rho[i].is_finite() && rho[i] > 0.0 && mu[i].is_finite() && mu[i] >= 0.0) {
                return fail(format!("{}: a density is above zero and a viscosity not below it", p.at));
            }
        }

        let init = top.block("initial")?;
        init.only(
            &["U", "p", "alpha", "regions"],
            &[("T", HEAT), ("k", TURB), ("epsilon", TURB), ("omega", TURB), ("nut", TURB)],
        )?;
        let velocity: [f64; 3] = init.get("U")?.unwrap_or_default();
        let alpha: f64 = init.need("alpha")?;
        let mut regions = Vec::new();
        for (i, r) in init.map.get("regions").and_then(Value::as_array).into_iter().flatten().enumerate() {
            let r = Block::new(&format!("initial.regions[{i}]"), r)?;
            r.only(&["box", "alpha", "p"], &[("U", "ofgpu-ultrafast starts from one velocity, initial.U"), ("T", HEAT)])?;
            let b = r.block("box")?;
            b.only(&["min", "max"], &[])?;
            let Some(alpha) = r.get("alpha")? else { continue };
            regions.push(Region { min: b.need("min")?, max: b.need("max")?, alpha });
        }
        if regions.len() > 64 {
            return fail("initial.regions: more than 64");
        }
        if regions.iter().map(|r| r.alpha).chain([alpha]).any(|a| !(0.0..=1.0).contains(&a)) {
            return fail("initial.alpha: a volume fraction is between 0 and 1");
        }

        let run = top.block("run")?;
        let end_time: f64 = run.need("endTime")?;
        if !(end_time.is_finite() && end_time > 0.0) {
            return fail(format!("run.endTime: {end_time}; a run needs a time above zero"));
        }
        let motion = vof.get::<JsonMotion>("motion")?.map(|m| m.lower(dir)).transpose()?;
        if let Some(m) = &motion {
            for i in [2, 3, 4] {
                if sides[4] == Side::Empty && m.moves(i) {
                    return fail(format!("vof.motion: {} leaves the plane of a 2-D case", crate::motion::DOF_NAMES[i]));
                }
            }
        }
        if sides[4] == Side::Empty && (gravity[2] != 0.0 || velocity[2] != 0.0) {
            return fail("physics.gravity or initial.U: a z component leaves the plane of a 2-D case");
        }
        Ok(Self {
            name: top.need("name")?,
            cells, min, max, sides, gravity, phases: names, rho, mu, motion, velocity, alpha, regions, end_time, notes,
        })
    }

    pub fn spacing(&self) -> [f64; 3] {
        std::array::from_fn(|d| (self.max[d] - self.min[d]) / self.cells[d] as f64)
    }

    pub fn two_d(&self) -> bool {
        self.sides[4] == Side::Empty
    }

    /// Another mesh for the same box.
    pub fn set_cells(&mut self, cells: [usize; 3]) -> Result<()> {
        if self.two_d() && cells[2] != 1 {
            return fail(format!("-cells: {} along z; a case with empty z sides has one cell there", cells[2]));
        }
        check_box(self.min, self.max, cells)?;
        self.cells = cells;
        Ok(())
    }

    /// The volume fraction of every cell, x fastest: each region covers its
    /// exact share of a cell it cuts.
    pub fn fractions(&self) -> Vec<f32> {
        let h = self.spacing();
        // Per axis and cell, the cell's pieces between the regions' edges:
        // the length as a share of the cell, and which regions hold it.
        let pieces: [Vec<Vec<(f64, u64)>>; 3] = std::array::from_fn(|d| {
            (0..self.cells[d])
                .map(|i| {
                    let mut cut = vec![0.0, 1.0];
                    for r in &self.regions {
                        for e in [r.min[d], r.max[d]] {
                            let x = (e - self.min[d]) / h[d] - i as f64;
                            // an edge within rounding of a cell face is on it
                            if x > 1e-9 && x < 1.0 - 1e-9 {
                                cut.push(x);
                            }
                        }
                    }
                    cut.sort_by(f64::total_cmp);
                    cut.windows(2)
                        .filter(|w| w[1] > w[0])
                        .map(|w| {
                            let mid = self.min[d] + (i as f64 + 0.5 * (w[0] + w[1])) * h[d];
                            let held = self.regions.iter().enumerate().filter(|(_, r)| r.min[d] <= mid && mid <= r.max[d]);
                            (w[1] - w[0], held.fold(0u64, |m, (n, _)| m | 1 << n))
                        })
                        .collect()
                })
                .collect()
        });
        let mut out = Vec::with_capacity(self.cells.iter().product());
        for pz in &pieces[2] {
            for py in &pieces[1] {
                for px in &pieces[0] {
                    let mut a = 0.0;
                    for (lz, mz) in pz {
                        for (ly, my) in py {
                            for (lx, mx) in px {
                                let held = mx & my & mz;
                                let v = if held == 0 { self.alpha } else { self.regions[63 - held.leading_zeros() as usize].alpha };
                                a += lx * ly * lz * v;
                            }
                        }
                    }
                    out.push(a as f32);
                }
            }
        }
        out
    }
}

fn check_box(min: [f64; 3], max: [f64; 3], cells: [usize; 3]) -> Result<()> {
    if (0..3).any(|d| !(max[d] - min[d] > 0.0 && (max[d] - min[d]).is_finite())) {
        return fail("mesh.bounds: max is above min along every axis");
    }
    if cells[0] < 2 || cells[1] < 2 || cells[2] < 1 || cells.iter().any(|n| *n > 2048) || cells.iter().product::<usize>() > 400_000_000 {
        return fail(format!("mesh.cells: {cells:?}; 2 to 2048 along x and y, 1 to 2048 along z"));
    }
    Ok(())
}

/// The six sides from `mesh.boundaries` and the first rule of `patches` whose
/// pattern matches the whole name, in the file's order.
fn read_sides(top: &Block, mesh: &Block) -> Result<[Side; 6]> {
    let names = mesh.block("boundaries")?;
    let keys = ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"];
    names.only(&keys, &[])?;
    let rules = top.map.get("patches").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
    let mut sides = [Side::Wall; 6];
    for (s, key) in keys.iter().enumerate() {
        let name: String = names.need(key)?;
        let mut found = None;
        for (i, r) in rules.iter().enumerate() {
            let r = Block::new(&format!("patches[{i}]"), r)?;
            if Regex::new(&r.need::<String>("match")?).map_err(Error)?.is_match(&name) {
                found = Some(r);
                break;
            }
        }
        let Some(r) = found else { return fail(format!("patches: no rule matches \"{name}\"")) };
        let at = format!("patches[\"{}\"]", r.need::<String>("match")?);
        let r = Block { at, map: r.map };
        let kind: String = r.need("kind")?;
        r.only(&["match", "kind", "p"], &[("T", HEAT), ("U", "a wall stands still in the tank's frame, and an open side lets the gas in as the pressure asks; no velocity is prescribed")])?;
        sides[s] = match kind.as_str() {
            "wall" => Side::Wall,
            "empty" => Side::Empty,
            "open" => {
                let p = r.block("p")?;
                let t: String = p.need("type")?;
                if t != "fixedValue" {
                    return fail(format!("{}.type: \"{t}\"; an open side here holds a fixedValue", p.at));
                }
                Side::Open(p.need("value")?)
            }
            k => return fail(format!("{}.kind: \"{k}\"; ofgpu-ultrafast knows wall, open and empty", r.at)),
        };
    }
    let empty: Vec<usize> = (0..6).filter(|s| sides[*s] == Side::Empty).collect();
    let nz: [usize; 3] = mesh.need("cells")?;
    if !(empty.is_empty() || empty == [4, 5] && nz[2] == 1) {
        return fail("patches: \"empty\" is for both z sides of a mesh one cell deep");
    }
    Ok(sides)
}
