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

use crate::boiling::Boiling;
use crate::gas::{GasSpace, Law};
use crate::motion::{JsonMotion, TankMotion};
use crate::sea::Site;
use crate::loads::{Loads, Probe};
use crate::regex::Regex;
use crate::saturation::{Fluid, Saturated};
use crate::tank::{Hole, Plate, Rest, Shape, Tank};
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

/// `T` on a side, SI.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Thermal {
    Insulated,
    Held(f64),
    /// W/m2 into the tank.
    Flux(f64),
    /// What flows in has this temperature, what flows out its own.
    Inflow(f64),
    /// A wall with a history: `externalConvection`, `layer` or `wall` is stated.
    Behind(Skin),
}

/// What a wall has behind it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Behind {
    Held(f64),
    /// W/m2 into the tank.
    Flux(f64),
    /// `externalConvection`: h, W/(m2 K), and the temperature beyond, K.
    Film(f64, f64),
}

/// A wall with a history (THEORY.md 16).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Skin {
    pub behind: Behind,
    /// The fluid's thermal layer by the time it has been at the wall, or by the
    /// cells alone.
    pub layer: bool,
    /// Of the wall itself, J/(m2 K).
    pub capacity: f64,
    /// Its temperature at the start; `None`: the fluid's.
    pub start: Option<f64>,
}

/// `vof.phaseChange` with model InterfaceHeat, and what it needs.
#[derive(Debug, Clone, PartialEq)]
pub struct Heat {
    pub cp: [f64; 2],
    pub kappa: [f64; 2],
    pub t_sat: f64,
    pub latent: f64,
    /// Age of the surface's thermal layer at the start, s.
    pub initial_age: f64,
    /// Does the breaking of the surface renew it (THEORY.md 9.4)?
    pub renewal: bool,
    /// Do waves that do not break mix the liquid's layer (THEORY.md 9.10)?
    pub mixing: bool,
    /// Boiling at the walls (THEORY.md 17).
    pub boiling: Option<Boiling>,
    /// `initial.T`, where no region states another.
    pub start: f64,
    pub sides: [Thermal; 6],
}

/// `vof.fluid`: the liquid and its vapour as they are together at a pressure.
#[derive(Debug, Clone, PartialEq)]
pub struct Named {
    pub fluid: Fluid,
    /// Absolute, Pa.
    pub pressure: f64,
    pub at: Saturated,
    /// Every number the name could give and the run has a use for: its key, its
    /// value and unit, and whether the case states it itself.
    pub values: Vec<(String, f64, &'static str, bool)>,
}

/// A number of the table as a case gets it: nine digits, which every reader of
/// JSON takes for the same f64.
pub fn nine_digits(v: f64) -> f64 {
    format!("{v:.8e}").parse().unwrap_or(v)
}

/// Writes into `vof` the numbers of the fluid it names, where it states none
/// itself, and takes the name out: what is left is the case with its numbers
/// typed in.
pub fn write_numbers(vof: &mut Map<String, Value>) -> Result<Option<Named>> {
    let Some(name) = vof.remove("fluid") else {
        return if vof.contains_key("pressure") { fail("vof.pressure: belongs to vof.fluid, which the case does not state") } else { Ok(None) };
    };
    let Some(name) = name.as_str() else { return fail(format!("vof.fluid: {name}; it is a name")) };
    let fluid = Fluid::named(name).map_err(|e| Error(format!("vof.fluid: {e}")))?;
    let pressure = match vof.remove("pressure") {
        None => return fail("vof.pressure: missing; vof.fluid needs the absolute pressure of the tank, Pa"),
        Some(p) => p.as_f64().ok_or_else(|| Error(format!("vof.pressure: {p}; it is a number, Pa, absolute")))?,
    };
    let at = fluid.at_pressure(pressure).map_err(|e| Error(format!("vof.pressure: {e}")))?;
    let mut values = Vec::new();
    let mut put = |map: &mut Map<String, Value>, block: &str, key: &str, value: f64, unit| {
        let own = map.get(key).cloned();
        let v = own.clone().unwrap_or_else(|| Value::from(nine_digits(value)));
        // what is no number the reader refuses by its key
        values.push((format!("{block}.{key}"), v.as_f64().unwrap_or(f64::NAN), unit, own.is_some()));
        map.insert(key.into(), v);
    };
    let hot = vof.contains_key("phaseChange");
    let rises = vof.get("buoyancy") == Some(&Value::Bool(true));
    let phases = vof.entry("phases").or_insert_with(|| Value::from(vec![Map::new(), Map::new()]));
    if let Some([a, b]) = phases.as_array_mut().map(Vec::as_mut_slice) {
        for (i, (v, p, state)) in [(a, at.liquid, "Liquid"), (b, at.vapour, "Vapour")].into_iter().enumerate() {
            let Some(map) = v.as_object_mut() else { continue };
            let block = format!("vof.phases[{i}]");
            // one word: ofgpu-vof names a file by it
            map.entry("name").or_insert_with(|| format!("{name}{state}").into());
            put(map, &block, "rho", p.rho, "kg/m3");
            if map.contains_key("nu") {
                put(map, &block, "nu", 0.0, "m2/s");
            } else {
                put(map, &block, "mu", p.mu, "Pa s");
            }
            if hot {
                put(map, &block, "cp", p.cp, "J/(kg K)");
                put(map, &block, "kappa", p.kappa, "W/(m K)");
                if rises && i == 0 {
                    put(map, &block, "beta", fluid.expansion(&at), "1/K");
                }
            }
        }
    }
    put(vof, "vof", "sigma", at.sigma, "N/m");
    if let Some(change) = vof.get_mut("phaseChange").and_then(Value::as_object_mut) {
        put(change, "vof.phaseChange", "TSat", at.t, "K");
        put(change, "vof.phaseChange", "latentHeat", at.latent, "J/kg");
    }
    Ok(Some(Named { fluid, pressure, at, values }))
}

#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub alpha: Option<f64>,
    pub t: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct Case {
    pub name: String,
    pub cells: [usize; 3],
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub sides: [Side; 6],
    /// `mesh.boundaries`.
    pub side_names: [String; 6],
    pub gravity: [f64; 3],
    /// The fluid the case names, if it names one; its numbers are in the fields
    /// below like any others.
    pub fluid: Option<Named>,
    pub phases: [String; 2],
    pub rho: [f64; 2],
    pub mu: [f64; 2],
    pub motion: Option<TankMotion>,
    pub velocity: [f64; 3],
    /// The fraction outside every region; a later region covers an earlier.
    pub alpha: f64,
    pub regions: Vec<Region>,
    pub heat: Option<Heat>,
    /// `vof.buoyancy`: the liquid's thermal expansion, 1/K. The gas's is 1/T.
    pub expansion: Option<f64>,
    /// `vof.gasSpace`; without it the pressure is held.
    pub gas: Option<GasSpace>,
    /// `vof.tank`; without it the tank is the box.
    pub tank: Option<Tank>,
    pub loads: Option<Loads>,
    pub probes: Vec<Probe>,
    /// Walls of a case with phase change whose rule states no `T`: insulated
    /// here, held at their starting temperature by `ofgpu-vof`.
    pub silent: Vec<String>,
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
                known.unwrap_or("not a key this solver knows; ofgpu-ultrafast solves two phases in a tank")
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
    fn above_zero(&self, k: &str) -> Result<f64> {
        let v: f64 = self.need(k)?;
        if v.is_finite() && v > 0.0 { Ok(v) } else { fail(format!("{}: {v}; it is above zero", self.key(k))) }
    }
    fn block(&self, k: &str) -> Result<Block<'a>> {
        match self.map.get(k) {
            Some(v) => Block::new(&self.key(k), v),
            None => fail(format!("{}: missing", self.key(k))),
        }
    }
}

/// No wave whose steepness `k a` is less than this times tanh(k d) is taken to
/// break: half of 0.055, the least steepness at which the dominant waves of lakes
/// and seas were seen to break (Banner, Babanin and Young, J. Phys. Oceanogr. 30
/// (2000) 3145; THEORY.md 9.4). Not to be fitted.
pub const UNBROKEN: f64 = 0.0275;

/// Ludwig, Dreyer and Hopfinger (Int. J. Heat Mass Transfer 66 (2013) 223): under a
/// wave the layer's diffusivity is (Re/CRITICAL)^STIRRED Pr^(1/3) times the
/// molecular one, Re = omega b^2/nu, b the wave's height at the wall, to 20 % in
/// CRITICAL (THEORY.md 9.10). `STIRRED` is in cuda/uf.cu too. Not to be fitted.
pub const CRITICAL: f64 = 4.0e3;
pub const STIRRED: f64 = 0.69;

const HEAT: &str = "ofgpu-ultrafast solves a temperature with vof.phaseChange's model InterfaceHeat alone, and this case has none; ofgpu-vof runs it";
/// The same for a wall that ofgpu-vof does not know either.
const WALL_HEAT: &str = "a wall that passes heat needs vof.phaseChange, model InterfaceHeat, and this case has none; ofgpu-vof does not know externalConvection, \
    \"wall\", \"layer\" or vof.tank either";
const MARANGONI: &str = "ofgpu-ultrafast has no surface tension; ofgpu-vof runs it";
const TURB: &str = "ofgpu-ultrafast has no turbulence model; ofgpu-vof runs it";

/// The axis that gravity points down along, if it is one alone.
fn upright(gravity: [f64; 3]) -> Option<usize> {
    let up = (0..3).find(|d| gravity[*d] < 0.0)?;
    (0..3).all(|d| d == up || gravity[d] == 0.0).then_some(up)
}

impl Case {
    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Self::parse(&text, path.parent().unwrap_or(Path::new(".")))
    }

    /// `dir` is where a motion table named in the file lies.
    pub fn parse(text: &str, dir: &Path) -> Result<Self> {
        let mut v: Value = serde_json::from_str(&strip_jsonc(text)).map_err(|e| Error(format!("the case is not JSONC: {e}")))?;
        let fluid = v.get_mut("vof").and_then(Value::as_object_mut).map_or(Ok(None), write_numbers)?;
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
            &["phases", "sigma", "alpha", "interfaceGravity", "motion", "phaseChange", "tank", "gasSpace", "buoyancy", "loads", "pressurePoints"],
            &[("marangoni", MARANGONI)],
        )?;
        let sigma: f64 = vof.get("sigma")?.unwrap_or(0.0);
        if !(sigma.is_finite() && sigma >= 0.0) {
            return fail(format!("vof.sigma: {sigma}; a surface tension is not negative"));
        }
        if sigma != 0.0 {
            notes.push(format!("vof.sigma = {sigma} N/m is NOT applied: this solver has no surface tension force yet"));
        }
        let init = top.block("initial")?;
        let change = read_change(&vof)?;
        let hot = change.is_some();
        let rises: bool = vof.get("buoyancy")?.unwrap_or(false);
        if rises && !hot {
            return fail("vof.buoyancy: what is warm rises, and the case has no temperature; it needs vof.phaseChange, model InterfaceHeat");
        }
        let mut expansion = None;
        let start: Option<f64> = if hot { init.get("T")? } else { None };
        let (sides, side_names, walls, mut silent) = read_sides(&top, &mesh, start)?;
        let (mut cp, mut kappa) = ([0.0; 2], [0.0; 2]);

        let phases = vof.map.get("phases").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
        if phases.len() != 2 {
            return fail(format!("vof.phases: names {} phase(s); this is a two-phase solver", phases.len()));
        }
        let mut names = [String::new(), String::new()];
        let (mut rho, mut mu) = ([0.0; 2], [0.0; 2]);
        for (i, p) in phases.iter().enumerate() {
            let p = Block::new(&format!("vof.phases[{i}]"), p)?;
            let read = ["name", "rho", "mu", "nu", "cp", "kappa"];
            let unread = if i == 0 { "read with vof.buoyancy: true alone" } else { "the gas expands by 1/T; leave it out" };
            let beta = if rises && i == 0 { &["beta"][..] } else { &[] };
            p.only(&[&read[..if hot { 6 } else { 4 }], beta].concat(), &[("cp", HEAT), ("kappa", HEAT), ("beta", unread)])?;
            if rises && i == 0 {
                let beta: f64 = p.need("beta")?;
                if !(beta.is_finite() && beta >= 0.0) {
                    return fail(format!("{}.beta: {beta}; a thermal expansion, 1/K, not below 0", p.at));
                }
                expansion = Some(beta);
            }
            if hot {
                (cp[i], kappa[i]) = (p.above_zero("cp")?, p.above_zero("kappa")?);
            }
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

        let read = ["U", "p", "alpha", "regions", "T"];
        init.only(
            &read[..if hot { 5 } else { 4 }],
            &[("T", HEAT), ("k", TURB), ("epsilon", TURB), ("omega", TURB), ("nut", TURB)],
        )?;
        let velocity: [f64; 3] = init.get("U")?.unwrap_or_default();
        let alpha: f64 = init.need("alpha")?;
        let mut regions = Vec::new();
        for (i, r) in init.map.get("regions").and_then(Value::as_array).into_iter().flatten().enumerate() {
            let r = Block::new(&format!("initial.regions[{i}]"), r)?;
            let read = ["box", "alpha", "p", "T"];
            r.only(&read[..if hot { 4 } else { 3 }], &[("U", "ofgpu-ultrafast starts from one velocity, initial.U"), ("T", HEAT)])?;
            let b = r.block("box")?;
            b.only(&["min", "max"], &[])?;
            let (alpha, t) = (r.get("alpha")?, r.get("T")?);
            if alpha.is_some() || t.is_some() {
                regions.push(Region { min: b.need("min")?, max: b.need("max")?, alpha, t });
            }
        }
        if regions.len() > 64 {
            return fail("initial.regions: more than 64");
        }
        if regions.iter().filter_map(|r| r.alpha).chain([alpha]).any(|a| !(0.0..=1.0).contains(&a)) {
            return fail("initial.alpha: a volume fraction is between 0 and 1");
        }

        let heat = match change {
            None => None,
            Some((t_sat, latent, initial_age, renewal, mixing, bulk)) => {
                if rho[0] < rho[1] {
                    return fail("vof.phaseChange (model InterfaceHeat): phase 1 is the liquid and the denser one");
                }
                let Some(start) = start else {
                    return fail("vof.phaseChange (model InterfaceHeat): needs the temperature the case starts from, initial.T");
                };
                let able = mu[0] > 0.0 && gravity != [0.0; 3];
                if renewal == Some(true) && !able {
                    return fail("vof.phaseChange.renewal: \"breaking\" needs gravity and a viscosity of the liquid; or state \"none\"");
                }
                if regions.iter().filter_map(|r| r.t).chain([start]).any(|t| !(t.is_finite() && t > 0.0)) {
                    return fail("initial.T: a temperature is above zero, K");
                }
                if renewal.is_none() && !able {
                    notes.push("vof.phaseChange.renewal is \"none\" here: \"breaking\", the default, needs gravity and a viscosity of the liquid".to_string());
                }
                let renewal = renewal.unwrap_or(able);
                if mixing && !renewal {
                    return fail(
                        "vof.phaseChange.mixing: \"waves\" is the law of a surface that does not break and needs \"renewal\": \"breaking\" for the one \
                         that does, which needs gravity and a viscosity of the liquid",
                    );
                }
                if !vof.map.contains_key("gasSpace") {
                    notes.push(
                        "the vapour that evaporation makes is not put into the flow: a tank with walls all round is held at constant \
                         pressure and its vapour drawn off (the largest speed this leaves out is printed at the end); vof.gasSpace closes the tank"
                        .to_string(),
                    );
                }
                if vof.map.contains_key("tank") {
                    silent.clear(); // vof.tank.T is the wall's
                } else if !silent.is_empty() {
                    notes.push(format!(
                        "no T is stated on the wall(s) {}: insulated here, but ofgpu-vof holds such a wall at the temperature it starts \
                         with; state \"T\": {{ \"type\": \"zeroGradient\" }}, or what the wall is",
                        silent.join(", ")
                    ));
                }
                let boiling = match (bulk, fluid.as_ref()) {
                    (None, _) => None,
                    (_, None) => return fail("vof.phaseChange.boiling: \"poolBoiling\" needs the fluid's name, vof.fluid and vof.pressure: its curve takes the surface tension, the saturation at every pressure and the vapour at the film's temperature"),
                    _ if gravity == [0.0; 3] => return fail("vof.phaseChange.boiling: \"poolBoiling\" is the boiling of a pool, which gravity keeps on its wall; physics.gravity is 0"),
                    (Some(b), Some(n)) => Some(Boiling::of(n.fluid, n.pressure, b)?),
                };
                Some(Heat { cp, kappa, t_sat, latent, initial_age, renewal, mixing, boiling, start, sides: walls })
            }
        };

        let mut heat = heat;
        let gas = read_gas(&vof, &sides, fluid.as_ref(), rho[1], &mut heat, &mut notes)?;
        let tank = read_tank(&vof, (min, max, cells), sides[4] == Side::Empty, hot, &mut notes)?;
        if heat.as_ref().is_some_and(|q| q.boiling.is_some()) {
            let warm = match &tank {
                Some(t) => t.wall != Thermal::Insulated,
                None => heat.iter().flat_map(|q| q.sides).zip(sides).any(|(t, s)| s == Side::Wall && t != Thermal::Insulated),
            };
            if !warm {
                return fail("vof.phaseChange.boiling: \"poolBoiling\" is at walls that pass heat, and the case has none; state their T");
            }
        }
        let run = top.block("run")?;
        let end_time: f64 = run.need("endTime")?;
        if !(end_time.is_finite() && end_time > 0.0) {
            return fail(format!("run.endTime: {end_time}; a run needs a time above zero"));
        }
        let site = Site {
            up: upright(gravity), two_d: sides[4] == Side::Empty, end: end_time,
            middle: tank.as_ref().map_or(std::array::from_fn(|d| 0.5 * (min[d] + max[d])), |t| t.centre),
        };
        let motion = vof.get::<JsonMotion>("motion")?.map(|m| m.lower(dir, &site)).transpose()?;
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
        let mut case = Self {
            name: top.need("name")?,
            cells, min, max, sides, side_names, gravity, fluid, phases: names, rho, mu, motion, velocity, alpha, regions, heat, expansion, gas, tank, loads: None, probes: Vec::new(), silent, end_time, notes,
        };
        read_loads(&vof, &mut case)?;
        Ok(case)
    }

    pub fn spacing(&self) -> [f64; 3] {
        std::array::from_fn(|d| (self.max[d] - self.min[d]) / self.cells[d] as f64)
    }

    pub fn two_d(&self) -> bool {
        self.sides[4] == Side::Empty
    }

    /// The first natural frequency of `volume` m3 of liquid at rest, along the
    /// longest horizontal side, 1/s, and its surface, 1/m of a cell. 0 without
    /// gravity, liquid or gas.
    pub fn still(&self, volume: f64) -> (f64, f64) {
        let (w, area, _) = self.at_rest(volume);
        (w, area)
    }

    /// The same, and how much larger the square of that wave's height is at the
    /// wall than in the mean over the surface: 2 for the cosine along a box.
    pub fn at_rest(&self, volume: f64) -> Rest {
        let size: [f64; 3] = std::array::from_fn(|d| self.max[d] - self.min[d]);
        let g = self.gravity.iter().map(|v| v * v).sum::<f64>().sqrt();
        let up = (0..3).fold(0, |m, d| if self.gravity[d].abs() > self.gravity[m].abs() { d } else { m });
        if let Some(t) = &self.tank {
            if g <= 0.0 {
                return (0.0, 0.0, 0.0);
            }
            // Every row of the history asks for the same volume.
            let mut last = t.rest.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((v, r)) = *last {
                if v == volume {
                    return r;
                }
            }
            let (w, area, crest) = t.still(up, volume, g, self.min, self.max, self.two_d());
            let r = (w, area * g / self.gravity[up].abs() / self.spacing().iter().product::<f64>(), crest);
            *last = Some((volume, r));
            return r;
        }
        let level = (0..3).filter(|d| *d != up && !(*d == 2 && self.two_d()));
        let (long, whole) = (level.fold(0.0, |m, d| size[d].max(m)), size.iter().product::<f64>());
        let depth = volume / (whole / size[up]);
        if !(g > 0.0 && depth > 0.0 && depth < size[up]) {
            return (0.0, 0.0, 0.0);
        }
        let k = std::f64::consts::PI / long;
        // a level surface across a box that stands aslant
        let area = whole / size[up] * g / self.gravity[up].abs();
        ((g * k * (k * depth).tanh()).sqrt(), area / self.spacing().iter().product::<f64>(), 2.0)
    }

    /// The first natural frequency, 1/s, of the slosh along each level axis, for
    /// `volume` m3 of liquid at rest: the lowest wave that a push along that axis
    /// starts, the plates counted; 0 where there is none. In a slice one axis.
    pub fn ways(&self, volume: f64) -> Vec<(usize, f64)> {
        let g = self.gravity.iter().map(|v| v * v).sum::<f64>().sqrt();
        let up = (0..3).fold(0, |m, d| if self.gravity[d].abs() > self.gravity[m].abs() { d } else { m });
        let first = self.still(volume).0;
        let size: [f64; 3] = std::array::from_fn(|d| self.max[d] - self.min[d]);
        let own = match &self.tank {
            _ if first <= 0.0 => [0.0; 2],
            Some(t) => t.ways(up, volume, g, self.min, self.max, self.two_d()),
            None => {
                let depth = volume / (size.iter().product::<f64>() / size[up]);
                let of = |d: usize| { let k = std::f64::consts::PI / size[d]; (g * k * (k * depth).tanh()).sqrt() };
                [of(if up == 0 { 1 } else { 0 }), of(if up == 2 { 1 } else { 2 })]
            }
        };
        (0..3).filter(|d| *d != up).zip(own).filter(|(d, _)| !(*d == 2 && self.two_d())).collect()
    }

    /// Twice the kinetic energy of the liquid, per kg and in the mean of time,
    /// of the lowest wave whose steepness `k a` is `UNBROKEN` tanh(k d):
    /// g a^2/(4 d) by linear theory, d the mean depth and k that of the wave
    /// whose frequency `still` gives (THEORY.md 9.4). m2/s2.
    pub fn unbroken(&self, volume: f64) -> f64 {
        let (w, area) = self.still(volume);
        if !(w > 0.0 && area > 0.0) {
            return 0.0;
        }
        let g = self.gravity.iter().map(|v| v * v).sum::<f64>().sqrt();
        let depth = volume / (area * self.spacing().iter().product::<f64>());
        // x tanh x = y, x = k d
        let y = w * w * depth / g;
        let (mut lo, mut hi) = (0.0, y + y.sqrt());
        for _ in 0..60 {
            let x = 0.5 * (lo + hi);
            if x * x.tanh() < y { lo = x } else { hi = x }
        }
        let a = UNBROKEN * hi.tanh() * depth / hi;
        g * a * a / (4.0 * depth)
    }

    /// The liquid's kinetic energy per kg, a mean of time, from which on a wave
    /// that does not break mixes the layer under it: there the law of THEORY.md
    /// 9.10 gives 1, the height at the wall from the shape of the tank's first
    /// wave. 0 where it is not asked for. m2/s2.
    pub fn mixes(&self, volume: f64) -> f64 {
        let ((w, area, crest), g) = (self.at_rest(volume), self.gravity.iter().map(|v| v * v).sum::<f64>().sqrt());
        let Some(q) = self.heat.as_ref().filter(|q| q.mixing && w > 0.0) else {
            return 0.0;
        };
        let depth = volume / (area * self.spacing().iter().product::<f64>());
        let (nu, prandtl) = (self.mu[0] / self.rho[0], self.mu[0] * q.cp[0] / q.kappa[0]);
        CRITICAL * prandtl.powf(-1.0 / (3.0 * STIRRED)) * nu * g / (4.0 * crest * depth * w)
    }

    /// Which axis the gravity lies along, if along one, downwards.
    pub fn up(&self) -> Option<usize> {
        upright(self.gravity)
    }

    /// The height, along `up`, of a level surface with `share` of the tank below it.
    pub fn filled(&self, up: usize, share: f64) -> f64 {
        match &self.tank {
            Some(t) => t.filled(up, share, self.min, self.max),
            None => self.min[up] + share * (self.max[up] - self.min[up]),
        }
    }

    /// How high the liquid stands above the tank's lowest point at the start,
    /// m, and its volume, m3: where one region of liquid covers the tank from
    /// its floor up to a level.
    pub fn stands(&self) -> Option<(f64, f64)> {
        let up = self.up()?;
        let mut stated = self.regions.iter().filter(|r| r.alpha.is_some());
        let (r, None) = (stated.next()?, stated.next()) else { return None };
        let covers = (0..3).all(|d| r.min[d] <= self.min[d] && (d == up || r.max[d] >= self.max[d]));
        if !(covers && r.alpha == Some(1.0) && self.alpha == 0.0) {
            return None;
        }
        let (floor, top) = self.tank.as_ref().map_or((self.min[up], self.max[up]), |t| t.span(up, self.min, self.max));
        let level = r.max[up].min(top);
        let volume = match &self.tank {
            Some(t) => t.up_to(up, level, self.min, self.max),
            None => (0..3).filter(|d| *d != up).map(|d| self.max[d] - self.min[d]).product::<f64>() * (level - floor),
        };
        (level > floor).then_some((nine_digits(level - floor), volume))
    }

    /// Another mesh for the same box.
    pub fn set_cells(&mut self, cells: [usize; 3]) -> Result<()> {
        if self.two_d() && cells[2] != 1 {
            return fail(format!("-cells: {} along z; a case with empty z sides has one cell there", cells[2]));
        }
        check_box(self.min, self.max, cells)?;
        self.cells = cells;
        if let Some(t) = &self.tank {
            t.check_plates(self.min, self.max, cells)?;
        }
        Ok(())
    }

    /// The volume fraction of every cell, x fastest: each region covers its
    /// exact share of a cell it cuts.
    pub fn fractions(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.cells.iter().product());
        self.each_piece(|c, v, held| {
            if out.len() == c {
                out.push(0.0f64);
            }
            out[c] += v * self.stated(held, |r| r.alpha).unwrap_or(self.alpha);
        });
        out.into_iter().map(|a| a as f32).collect()
    }

    /// The temperature above saturation of each phase in every cell, the mean
    /// over what the cell holds of it.
    pub fn superheats(&self) -> [Vec<f32>; 2] {
        let Some(h) = &self.heat else { return Default::default() };
        let n: usize = self.cells.iter().product();
        // content and volume of each phase
        let mut sums = vec![[0.0f64; 4]; n];
        self.each_piece(|c, v, held| {
            let a = self.stated(held, |r| r.alpha).unwrap_or(self.alpha);
            let t = self.stated(held, |r| r.t).unwrap_or(h.start) - h.t_sat;
            for (ph, a) in [a, 1.0 - a].into_iter().enumerate() {
                sums[c][ph] += v * a * t;
                sums[c][2 + ph] += v * a;
            }
        });
        std::array::from_fn(|ph| sums.iter().map(|s| if s[2 + ph] > 0.0 { (s[ph] / s[2 + ph]) as f32 } else { 0.0 }).collect())
    }

    /// The value of the last region of `held` that states one.
    fn stated(&self, held: u64, of: impl Fn(&Region) -> Option<f64>) -> Option<f64> {
        self.regions.iter().enumerate().rev().filter(|(n, _)| held >> n & 1 == 1).find_map(|(_, r)| of(r))
    }

    /// Calls `f(cell, share of the cell, regions that hold it)` for the pieces
    /// the regions' edges cut every cell into, x fastest.
    fn each_piece(&self, mut f: impl FnMut(usize, f64, u64)) {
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
        let mut c = 0;
        for pz in &pieces[2] {
            for py in &pieces[1] {
                for px in &pieces[0] {
                    for (lz, mz) in pz {
                        for (ly, my) in py {
                            for (lx, mx) in px {
                                f(c, lx * ly * lz, mx & my & mz);
                            }
                        }
                    }
                    c += 1;
                }
            }
        }
    }
}

/// `TSat`, the latent heat, the layer's age at the start, the renewal if stated,
/// whether waves mix the layer, and with boiling how far the liquid may be above
/// saturation, K.
type Change = (f64, f64, f64, Option<bool>, bool, Option<f64>);
/// `vof.phaseChange.bulkSuperheat` where it is not stated, K. A limit of what the
/// model is for, not a property of a liquid.
const BULK: f64 = 2.0;

/// `vof.phaseChange` as `ofgpu-vof` spells it: saturation temperature, latent
/// heat, and the layer's age at the start.
fn read_change(vof: &Block) -> Result<Option<Change>> {
    if !vof.map.contains_key("phaseChange") {
        return Ok(None);
    }
    let b = vof.block("phaseChange")?;
    let model: String = b.need("model")?;
    if model != "InterfaceHeat" {
        return fail(format!("vof.phaseChange.model: \"{model}\"; ofgpu-ultrafast knows \"InterfaceHeat\" alone, ofgpu-vof the others"));
    }
    let kinetics: String = b.get("kinetics")?.unwrap_or_else(|| "none".into());
    if kinetics != "none" {
        return fail(format!(
            "vof.phaseChange.kinetics: \"{kinetics}\"; ofgpu-ultrafast holds the surface at TSat (\"none\"); ofgpu-vof has the others"
        ));
    }
    let unread = "kinetics none does not read it";
    b.only(
        &["model", "TSat", "latentHeat", "kinetics", "layer", "initialAge", "renewal", "mixing", "strain", "boiling", "bulkSuperheat"],
        &[("sigma", unread), ("molarMass", unread), ("pRef", unread)],
    )?;
    if let Some(l) = b.get::<String>("layer")?.filter(|l| l != "age") {
        return fail(format!("vof.phaseChange.layer: \"{l}\"; ofgpu-ultrafast's surface layer is \"age\" always"));
    }
    let age: f64 = b.get("initialAge")?.unwrap_or(0.0);
    if !(age.is_finite() && age >= 0.0) {
        return fail(format!("vof.phaseChange.initialAge: {age}; an age is not negative, s"));
    }
    if let Some(s) = b.get::<String>("strain")?.filter(|s| s != "none") {
        return fail(format!(
            "vof.phaseChange.strain: \"{s}\"; ofgpu-ultrafast knows \"none\" alone: its layer is not thinned by the strain of the cells' velocity. \
             ofgpu-vof has \"resolved\""
        ));
    }
    let renewal = match b.get::<String>("renewal")?.as_deref() {
        None => None,
        Some("breaking") => Some(true),
        Some("none") => Some(false),
        Some(r) => return fail(format!("vof.phaseChange.renewal: \"{r}\"; ofgpu-ultrafast knows \"breaking\" and \"none\"")),
    };
    let mixing = match b.get::<String>("mixing")?.as_deref() {
        None | Some("none") => false,
        Some("waves") => true,
        Some(m) => return fail(format!("vof.phaseChange.mixing: \"{m}\"; ofgpu-ultrafast knows \"waves\" and \"none\"")),
    };
    let boils = match b.get::<String>("boiling")?.as_deref() {
        None | Some("none") => false,
        Some("poolBoiling") => true,
        Some(k) => return fail(format!("vof.phaseChange.boiling: \"{k}\"; ofgpu-ultrafast knows \"poolBoiling\" and \"none\"")),
    };
    let bulk = if !b.map.contains_key("bulkSuperheat") {
        boils.then_some(BULK)
    } else if boils {
        Some(b.above_zero("bulkSuperheat")?)
    } else {
        return fail("vof.phaseChange.bulkSuperheat: belongs to \"boiling\": \"poolBoiling\", which the case does not state");
    };
    Ok(Some((b.above_zero("TSat")?, b.above_zero("latentHeat")?, age, renewal, mixing, bulk)))
}

/// `vof.gasSpace`: the tank is closed and its gas has a pressure of its own.
/// The saturation the case starts at is then that of the gas's tables.
fn read_gas(vof: &Block, sides: &[Side; 6], fluid: Option<&Named>, rho: f64, heat: &mut Option<Heat>, notes: &mut Vec<String>) -> Result<Option<GasSpace>> {
    if !vof.map.contains_key("gasSpace") {
        return Ok(None);
    }
    let b = vof.block("gasSpace")?;
    b.only(&["pressure", "vent"], &[])?;
    let Some(q) = heat else {
        return fail("vof.gasSpace: the pressure of a closed tank follows from its heat; it needs vof.phaseChange, model InterfaceHeat");
    };
    if sides.iter().any(|s| matches!(s, Side::Open(_))) {
        return fail("vof.gasSpace: the tank is closed, and patches opens a side of it; make every side a wall");
    }
    let (pressure, law) = match fluid {
        Some(f) => {
            if b.map.contains_key("pressure") {
                return fail("vof.gasSpace.pressure: vof.pressure states it, for the fluid named beside it");
            }
            if let Some((key, ..)) = f.values.iter().find(|(k, _, _, own)| *own && ["vof.phases[1].rho", "vof.phaseChange.TSat", "vof.phaseChange.latentHeat"].contains(&k.as_str())) {
                return fail(format!("{key}: vof.gasSpace takes it from the table of {}, at every pressure; leave it out", f.fluid.name()));
            }
            (f.pressure, Law::of(f.fluid, f.pressure)?)
        }
        None => {
            let p = b.above_zero("pressure")?;
            notes.push(
                "vof.gasSpace without vof.fluid: the gas keeps the p/(rho T) of the vapour the case states, taken as saturated at the pressure it \
                 starts at, and saturation follows Clausius and Clapeyron with one latent heat"
                    .to_string(),
            );
            (p, Law::stated(p, rho, q.t_sat, q.latent, q.cp[1])?)
        }
    };
    (q.t_sat, q.latent) = (law.t_sat(pressure), law.latent(pressure));
    notes.push(
        "vof.gasSpace: the density of the vapour above is that of saturation; the gas starts with the density of its pressure and mean temperature. \
         The flow keeps that density for the gas's inertia; its mass, its heat and the volume the vapour makes go by the density of the time"
            .to_string(),
    );
    let vent = if b.map.contains_key("vent") {
        let v = b.block("vent")?;
        v.only(&["setPressure", "mode"], &[])?;
        if let Some(m) = v.get::<String>("mode")?.filter(|m| m != "hold") {
            return fail(format!("vof.gasSpace.vent.mode: \"{m}\"; ofgpu-ultrafast knows \"hold\" alone"));
        }
        let set = v.above_zero("setPressure")?;
        if set < pressure {
            return fail(format!("vof.gasSpace.vent.setPressure: {set} Pa; the tank starts above it, at {pressure} Pa"));
        }
        if set > law.range.1 {
            return fail(format!("vof.gasSpace.vent.setPressure: {set} Pa; the tables of the gas end at {:.0} Pa, {}", law.range.1, law.bounds[1]));
        }
        Some(set)
    } else {
        None
    };
    Ok(Some(GasSpace { vent, pressure, law }))
}

/// `vof.tank`: the tank's shape inside the box, its plates, and `T` of its wall.
fn read_tank(vof: &Block, (min, max, cells): ([f64; 3], [f64; 3], [usize; 3]), two_d: bool, hot: bool, notes: &mut Vec<String>) -> Result<Option<Tank>> {
    if !vof.map.contains_key("tank") {
        return Ok(None);
    }
    let b = vof.block("tank")?;
    let axis_of = |b: &Block, k: &str| -> Result<usize> {
        let a: String = b.need(k)?;
        match ["x", "y", "z"].iter().position(|n| *n == a) {
            Some(d) => Ok(d),
            None => fail(format!("{}: \"{a}\"; it is \"x\", \"y\" or \"z\"", b.key(k))),
        }
    };
    let kind: String = b.need("shape")?;
    let mid: [f64; 3] = std::array::from_fn(|d| 0.5 * (min[d] + max[d]));
    let centre: [f64; 3] = b.get("centre")?.unwrap_or(mid);
    let keys: &[&str] = match kind.as_str() {
        "box" => &["shape", "baffles", "T"],
        "sphere" => &["shape", "centre", "radius", "baffles", "T"],
        "cylinder" => &["shape", "axis", "centre", "radius", "length", "heads", "baffles", "T"],
        _ => return fail(format!("vof.tank.shape: \"{kind}\"; ofgpu-ultrafast knows \"cylinder\", \"sphere\" and \"box\"")),
    };
    if !hot && b.map.contains_key("T") {
        return fail(format!("{}: {WALL_HEAT}", b.key("T")));
    }
    b.only(keys, &[])?;
    let shape = match kind.as_str() {
        "box" => Shape::Box { half: std::array::from_fn(|d| 0.5 * (max[d] - min[d])) },
        "sphere" if two_d => return fail("vof.tank: a sphere is not a 2-D tank; a \"cylinder\" along z is"),
        "sphere" => {
            let radius = b.above_zero("radius")?;
            Shape::Round { axis: 2, radius, half: 0.0, depth: radius }
        }
        _ => {
            let (axis, radius) = (axis_of(&b, "axis")?, b.above_zero("radius")?);
            let depth = match b.map.get("heads") {
                None => 0.0,
                Some(Value::String(s)) if s == "flat" => 0.0,
                Some(Value::String(s)) if s == "hemisphere" => radius,
                Some(Value::Object(_)) => {
                    let e = b.block("heads")?;
                    e.only(&["ellipsoid"], &[])?;
                    e.above_zero("ellipsoid")?
                }
                _ => return fail("vof.tank.heads: \"flat\", \"hemisphere\" or { \"ellipsoid\": the head's depth, m }"),
            };
            if two_d && (axis != 2 || depth != 0.0) {
                return fail("vof.tank: the cylinder of a 2-D case lies along z and has flat heads");
            }
            let length = if two_d { 10.0 * (max[2] - min[2]) } else { b.above_zero("length")? };
            Shape::Round { axis, radius, half: 0.5 * length, depth }
        }
    };
    let mut plates = Vec::new();
    for (i, p) in b.map.get("baffles").and_then(Value::as_array).into_iter().flatten().enumerate() {
        let p = Block::new(&format!("vof.tank.baffles[{i}]"), p)?;
        p.only(&["normal", "at", "min", "max", "holes"], &[])?;
        let mut holes = Vec::new();
        for (j, h) in p.map.get("holes").and_then(Value::as_array).into_iter().flatten().enumerate() {
            let h = Block::new(&format!("{}.holes[{j}]", p.at), h)?;
            holes.push(if h.map.contains_key("radius") {
                h.only(&["centre", "radius"], &[])?;
                Hole::Round { centre: h.need("centre")?, radius: h.above_zero("radius")? }
            } else {
                h.only(&["min", "max"], &[])?;
                Hole::Box { min: h.need("min")?, max: h.need("max")? }
            });
        }
        plates.push(Plate { normal: axis_of(&p, "normal")?, at: p.need("at")?, min: p.get("min")?.unwrap_or(min), max: p.get("max")?.unwrap_or(max), holes });
    }
    let wall = if b.map.contains_key("T") { read_thermal(&b, Side::Wall, 0.0)? } else { Thermal::Insulated };
    if matches!(wall, Thermal::Inflow(_)) {
        return fail("vof.tank.T.type: \"inletOutlet\" is for an open side; this is a wall");
    }
    let t = Tank { shape, centre, plates, wall, rest: Default::default() };
    {
        let e = t.extent();
        for d in 0..if two_d { 2 } else { 3 } {
            let slack = 1e-6 * (max[d] - min[d]);
            if centre[d] - e[d] < min[d] - slack || centre[d] + e[d] > max[d] + slack {
                return fail(format!(
                    "vof.tank: reaches from {} to {} along {}, beyond mesh.bounds {} to {}",
                    centre[d] - e[d], centre[d] + e[d], ["x", "y", "z"][d], min[d], max[d]
                ));
            }
        }
    }
    t.check_plates(min, max, cells)?;
    for (i, p) in t.plates.iter().enumerate() {
        let on = p.face(min, max, cells);
        notes.push(format!(
            "vof.tank.baffles[{i}] at {} = {} m lies on the mesh's face at {:.6} m, {:.3} mm from where it was put",
            ["x", "y", "z"][p.normal], p.at, on, 1e3 * (on - p.at)
        ));
    }
    if hot && !b.map.contains_key("T") {
        notes.push("no vof.tank.T is stated: the tank's wall is insulated".to_string());
    }
    if hot {
        notes.push("vof.tank.T holds for the whole wall of the tank, also where the tank meets a side of the box; T of those sides is not read".to_string());
    }
    Ok(Some(t))
}

/// `vof.loads` and `vof.pressurePoints` (THEORY.md 18).
fn read_loads(vof: &Block, case: &mut Case) -> Result<()> {
    let place = |b: &Block, k: &str| -> Result<[f64; 3]> {
        let v: [f64; 3] = b.need(k)?;
        if v.iter().all(|v| v.is_finite()) { Ok(v) } else { fail(format!("{}: {v:?}; a point, m", b.key(k))) }
    };
    if vof.map.contains_key("loads") {
        let b = vof.block("loads")?;
        b.only(&["about", "patches"], &[])?;
        let mid = std::array::from_fn(|d| 0.5 * (case.min[d] + case.max[d]));
        let about = if b.map.contains_key("about") { place(&b, "about")? } else { case.motion.as_ref().map_or(mid, |m| m.centre) };
        let known = crate::loads::names(case);
        let patches = match b.map.get("patches") {
            None => None,
            Some(Value::String(s)) if s == "all" => None,
            Some(_) => {
                let list: Vec<String> = b.need("patches")?;
                if let Some(n) = list.iter().find(|n| !known.contains(n)) {
                    return fail(format!("vof.loads.patches: \"{n}\" is no wall of this tank; its walls are {}", known.join(", ")));
                }
                Some(list)
            }
        };
        case.loads = Some(Loads { about, patches });
    }
    if let Some(v) = vof.map.get("pressurePoints") {
        let Some(list) = v.as_array() else { return fail("vof.pressurePoints: a list of { \"name\", \"position\" }") };
        if list.is_empty() || list.len() > 64 {
            return fail(format!("vof.pressurePoints: {} points; 1 to 64", list.len()));
        }
        for (i, p) in list.iter().enumerate() {
            let p = Block::new(&format!("vof.pressurePoints[{i}]"), p)?;
            p.only(&["name", "position"], &[])?;
            let name: String = p.need("name")?;
            if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
                return fail(format!("{}: \"{name}\"; letters, digits and _, for it names a column", p.key("name")));
            }
            if case.probes.iter().any(|o| o.name == name) {
                return fail(format!("{}: \"{name}\" is there twice", p.key("name")));
            }
            case.probes.push(Probe { name, position: place(&p, "position")? });
        }
    }
    Ok(())
}

/// `T` of a patch rule; without one a wall is insulated and an open side lets
/// gas of the start's temperature in.
fn read_thermal(r: &Block, kind: Side, start: f64) -> Result<Thermal> {
    if !r.map.contains_key("T") {
        return Ok(if let Side::Open(_) = kind { Thermal::Inflow(start) } else { Thermal::Insulated });
    }
    let b = r.block("T")?;
    let t: String = b.need("type")?;
    let history = b.map.contains_key("layer") || b.map.contains_key("wall") || t == "externalConvection";
    if history && kind == Side::Wall && t != "inletOutlet" {
        return read_skin(&b, &t).map(Thermal::Behind);
    }
    let (keys, v): (&[&str], _) = match t.as_str() {
        "zeroGradient" => (&["type"], Thermal::Insulated),
        "fixedValue" => (&["type", "value"], Thermal::Held(b.above_zero("value")?)),
        "fixedFluxTemperature" => (&["type", "q"], Thermal::Flux(b.need("q")?)),
        "inletOutlet" => (&["type", "inletValue"], Thermal::Inflow(b.above_zero("inletValue")?)),
        _ => {
            return fail(format!("{}.type: \"{t}\"; ofgpu-ultrafast knows zeroGradient, fixedValue, fixedFluxTemperature, externalConvection and inletOutlet", b.at))
        }
    };
    b.only(keys, &[])?;
    Ok(v)
}

/// `T` of a wall with a history (THEORY.md 16). `externalConvection` with `h` and
/// `TInf` is spelled as the solid's solver has it (rust/src/io/case_cht.rs).
fn read_skin(b: &Block, kind: &str) -> Result<Skin> {
    let own = |keys: &[&str]| b.only(&[&["type", "layer", "wall"], keys].concat(), &[]);
    let behind = match kind {
        "zeroGradient" => own(&[]).map(|()| Behind::Flux(0.0))?,
        "fixedValue" => own(&["value"]).and_then(|()| b.above_zero("value")).map(Behind::Held)?,
        "fixedFluxTemperature" => own(&["q"]).and_then(|()| b.need("q")).map(Behind::Flux)?,
        "externalConvection" => {
            own(&["h", "TInf"])?;
            let h: f64 = b.need("h")?;
            if !(h.is_finite() && h >= 0.0) {
                return fail(format!("{}: {h}; a heat transfer coefficient is not below 0, W/(m2 K)", b.key("h")));
            }
            Behind::Film(h, b.above_zero("TInf")?)
        }
        _ => return fail(format!("{}.type: \"{kind}\"; a wall with \"layer\" or \"wall\" is zeroGradient, fixedValue, fixedFluxTemperature or externalConvection", b.at)),
    };
    let mut skin = Skin { behind, layer: true, capacity: 0.0, start: None };
    if b.map.contains_key("wall") {
        let w = b.block("wall")?;
        w.only(&["rhoCpDelta", "TStart"], &[])?;
        skin.capacity = w.above_zero("rhoCpDelta")?;
        if w.map.contains_key("TStart") {
            skin.start = Some(w.above_zero("TStart")?);
        }
    }
    match behind {
        Behind::Held(_) if skin.capacity > 0.0 => return fail(format!("{}: a wall held at a temperature gives any heat; its own capacity changes nothing. Leave it out, or state externalConvection", b.key("wall"))),
        Behind::Flux(_) if skin.capacity == 0.0 => return fail(format!("{}: a stated flux goes into the fluid whatever its layer; it matters with \"wall\", the wall's own heat capacity", b.key("layer"))),
        _ => {}
    }
    match b.get::<String>("layer")?.as_deref() {
        None | Some("age") => {}
        Some("none") => skin.layer = false,
        Some(l) => return fail(format!("{}: \"{l}\"; it is \"age\", the layer by the time the fluid has been at the wall, or \"none\", by the cells", b.key("layer"))),
    }
    Ok(skin)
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

/// The six sides, their names, their heat, and what the case does not say of them.
type Sides = ([Side; 6], [String; 6], [Thermal; 6], Vec<String>);

/// The six sides from `mesh.boundaries` and the first rule of `patches` whose
/// pattern matches the whole name, in the file's order.
///
/// `start` is `initial.T` of a case with phase change, and `T` is read then.
/// Last come the names of the walls without one.
fn read_sides(top: &Block, mesh: &Block, start: Option<f64>) -> Result<Sides> {
    let names = mesh.block("boundaries")?;
    let keys = ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"];
    names.only(&keys, &[])?;
    let rules = top.map.get("patches").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
    let mut sides = [Side::Wall; 6];
    let mut walls = [Thermal::Insulated; 6];
    let mut silent = Vec::new();
    let mut called: [String; 6] = Default::default();
    for (s, key) in keys.iter().enumerate() {
        let name: String = names.need(key)?;
        called[s].clone_from(&name);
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
        let read = ["match", "kind", "p", "T"];
        // What `T` states that ofgpu-vof cannot read either.
        let own = r.map.get("T").and_then(Value::as_object).is_some_and(|t| {
            t.contains_key("wall") || t.contains_key("layer") || t.get("type").and_then(Value::as_str) == Some("externalConvection")
        });
        r.only(&read[..if start.is_some() { 4 } else { 3 }], &[("T", if own { WALL_HEAT } else { HEAT }), ("U", "a wall stands still in the tank's frame, and an open side lets the gas in as the pressure asks; no velocity is prescribed")])?;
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
        if let Some(t) = start {
            walls[s] = read_thermal(&r, sides[s], t)?;
            if sides[s] == Side::Wall && !r.map.contains_key("T") {
                silent.push(name);
            }
        }
    }
    let empty: Vec<usize> = (0..6).filter(|s| sides[*s] == Side::Empty).collect();
    let nz: [usize; 3] = mesh.need("cells")?;
    if !(empty.is_empty() || empty == [4, 5] && nz[2] == 1) {
        return fail("patches: \"empty\" is for both z sides of a mesh one cell deep");
    }
    Ok((sides, called, walls, silent))
}
