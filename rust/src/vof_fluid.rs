// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! A cryogen by its name in `ofgpu-vof` (SLO-04B, SPEC-LIT §20.20): a case
//! that names its fluid and the tank's pressure gets, as it is read, the
//! numbers of the liquid and its vapour at saturation wherever it states none
//! itself. Both routes go through [`fill`]; the readers behind them see a case
//! with its numbers typed in, and nothing on the device knows of the name.
//!
//! [`crate::saturation`] works in f64 in both builds. A number of it is
//! rounded to nine digits and put into the case, and reaches `Scalar` by the
//! one conversion a typed number has.
//!
//! Written from:
//!   ofgpu SPEC-LIT.md §20.20 - what a name gives, and what is refused
//!   ofgpu SPEC-LIT.md §20.12 - the JSONC keys
//!   ultrafast-mode/src/case.rs `write_numbers` - this repository's own; the
//!     keys and the words are the same
//!
//! Provenance: ORIGINAL. No external source. No GPL-licensed source was
//! consulted.

use std::path::Path;

use serde_json::{Map, Value};

use crate::error::{Error, Result};
use crate::io::dict::{last_number, parse_switch};
use crate::io::FoamDict;
use crate::saturation::{Fluid, Saturated};

fn refuse<T>(why: String) -> Result<T> {
    Err(Error::Config(format!("{why} (SPEC-LIT 20.20)")))
}

/// One number the name could give and the run has a use for.
#[derive(Debug, Clone, PartialEq)]
pub struct Number {
    /// As the case spells it: `vof.phases[0].rho`, or `nitrogenLiquid/rho`.
    pub key: String,
    pub value: f64,
    pub unit: &'static str,
    /// The case states it itself.
    pub own: bool,
}

/// The fluid a case names: a liquid and its vapour as they are together at a
/// pressure.
#[derive(Debug, Clone, PartialEq)]
pub struct Named {
    pub fluid: Fluid,
    /// Absolute, Pa.
    pub pressure: f64,
    pub at: Saturated,
    pub values: Vec<Number>,
}

impl Named {
    /// Every number with where it comes from, in `ofgpu-ultrafast`'s words.
    pub fn describe(&self) -> String {
        let mut s = format!(
            "  {} at {} Pa: saturated at {:.5} K, molar mass {:.5} g/mol; where each number comes from:",
            self.fluid.name(),
            self.pressure,
            self.at.t,
            1e3 * self.at.molar_mass
        );
        for v in &self.values {
            s += &format!("\n    {} = {} {} ({})", v.key, v.value, v.unit, if v.own { "the case" } else { "the table" });
        }
        s
    }
}

/// Nine digits, which every reader of a case takes for the same f64.
fn nine_digits(v: f64) -> f64 {
    format!("{v:.8e}").parse().unwrap_or(v)
}

/// The places of a case that hold the numbers.
trait Numbers {
    /// The number at `key` of `block`, NaN where what stands there is none:
    /// that is for the reader to refuse. `None` where nothing is stated.
    fn stated(&self, block: &str, key: &str) -> Option<f64>;
    fn put(&mut self, block: &str, key: &str, v: f64);
    fn shown(&self, block: &str, key: &str) -> String;
}

/// The blocks to fill: both phases', and the phase-change model's with whether
/// its kinetics reads a molar mass.
struct Blocks {
    phases: Option<[String; 2]>,
    change: Option<(String, bool)>,
    /// The energy equation is on, and reads `cp` and `kappa`.
    energy: bool,
    /// SPEC-LIT 20.21's buoyancy, which reads the liquid's `beta`.
    buoyancy: Option<Fluid>,
}

/// Put every number the table has and the case does not state.
fn fill(case: &mut impl Numbers, at: &Saturated, blocks: &Blocks) -> Vec<Number> {
    let mut values = Vec::new();
    let mut put = |case: &mut dyn Numbers, block: &str, key: &str, value: f64, unit| {
        let own = case.stated(block, key);
        let v = own.unwrap_or_else(|| nine_digits(value));
        if own.is_none() {
            case.put(block, key, v);
        }
        values.push(Number { key: case.shown(block, key), value: v, unit, own: own.is_some() });
    };
    for (i, (block, p)) in blocks.phases.iter().flatten().zip([at.liquid, at.vapour]).enumerate() {
        put(case, block, "rho", p.rho, "kg/m3");
        if case.stated(block, "mu").is_none() && case.stated(block, "nu").is_some() {
            put(case, block, "nu", p.mu / p.rho, "m2/s");
        } else {
            put(case, block, "mu", p.mu, "Pa s");
        }
        if blocks.energy {
            // The dictionary has two spellings.
            let cp = if case.stated(block, "cp").is_none() && case.stated(block, "Cp").is_some() { "Cp" } else { "cp" };
            put(case, block, cp, p.cp, "J/(kg K)");
            put(case, block, "kappa", p.kappa, "W/(m K)");
        }
        if let Some(fluid) = blocks.buoyancy.filter(|_| i == 0) {
            put(case, block, "beta", fluid.expansion(at), "1/K");
        }
    }
    put(case, "", "sigma", at.sigma, "N/m");
    if let Some((block, molar)) = &blocks.change {
        put(case, block, "TSat", at.t, "K");
        put(case, block, "latentHeat", at.latent, "J/kg");
        if *molar {
            put(case, block, "molarMass", at.molar_mass, "kg/mol");
        }
    }
    values
}

/// Whether the kinetics of SPEC-LIT 20.16 of this name reads a molar mass.
fn reads_molar_mass(kinetics: &str) -> bool {
    matches!(kinetics, "Tanasawa" | "Schrage")
}

// ==========================================================================
//  JSONC
// ==========================================================================

struct Vof<'a>(&'a mut Map<String, Value>);

impl Vof<'_> {
    fn block(&self, block: &str) -> Option<&Map<String, Value>> {
        match block.split_once('/') {
            None if block.is_empty() => Some(&*self.0),
            None => self.0.get(block)?.as_object(),
            Some((list, i)) => self.0.get(list)?.get(i.parse::<usize>().ok()?)?.as_object(),
        }
    }
}

impl Numbers for Vof<'_> {
    fn stated(&self, block: &str, key: &str) -> Option<f64> {
        self.block(block)?.get(key).map(|v| v.as_f64().unwrap_or(f64::NAN))
    }
    fn put(&mut self, block: &str, key: &str, v: f64) {
        let map = match block.split_once('/') {
            None if block.is_empty() => Some(&mut *self.0),
            None => self.0.get_mut(block).and_then(Value::as_object_mut),
            Some((list, i)) => {
                let i = i.parse::<usize>().unwrap_or(usize::MAX);
                self.0.get_mut(list).and_then(|l| l.get_mut(i)).and_then(Value::as_object_mut)
            }
        };
        if let Some(map) = map {
            map.insert(key.into(), Value::from(v));
        }
    }
    fn shown(&self, block: &str, key: &str) -> String {
        match block.split_once('/') {
            None if block.is_empty() => format!("vof.{key}"),
            None => format!("vof.{block}.{key}"),
            Some((list, i)) => format!("vof.{list}[{i}].{key}"),
        }
    }
}

/// Write into a JSONC case the numbers of the fluid `vof.fluid` names, where
/// it states none itself. `None` for a case that names none, which is left as
/// it is.
pub fn write_numbers(case: &mut Value) -> Result<Option<Named>> {
    let energy = case.get("initial").and_then(|i| i.get("T")).is_some_and(|t| !t.is_null());
    let Some(vof) = case.get_mut("vof").and_then(Value::as_object_mut) else { return Ok(None) };
    let Some(name) = vof.get("fluid") else {
        return if vof.contains_key("pressure") {
            refuse("vof.pressure: belongs to vof.fluid, which the case does not state".into())
        } else {
            Ok(None)
        };
    };
    let Some(name) = name.as_str() else { return refuse(format!("vof.fluid: {name}; it is a name")) };
    let fluid = Fluid::named(name).or_else(|e| refuse(format!("vof.fluid: {e}")))?;
    let pressure = match vof.get("pressure") {
        None => return refuse("vof.pressure: missing; vof.fluid needs the absolute pressure of the tank, Pa".into()),
        Some(p) => match p.as_f64() {
            Some(p) => p,
            None => return refuse(format!("vof.pressure: {p}; it is a number, Pa, absolute")),
        },
    };
    let at = fluid.at_pressure(pressure).or_else(|e| refuse(format!("vof.pressure: {e}")))?;

    let phases = vof.entry("phases").or_insert_with(|| Value::from(vec![Map::new(), Map::new()]));
    let phases = phases.as_array_mut().filter(|p| p.len() == 2).map(|p| {
        for (v, state) in p.iter_mut().zip(["Liquid", "Vapour"]) {
            if let Some(map) = v.as_object_mut() {
                map.entry("name").or_insert_with(|| format!("{}{state}", fluid.name()).into());
            }
        }
        ["phases/0".to_string(), "phases/1".to_string()]
    });
    let word = |key: &str| vof.get("phaseChange").and_then(|c| c.get(key)).and_then(Value::as_str).unwrap_or("").trim();
    let change = match word("model") {
        "Lee" => Some(("phaseChange".to_string(), false)),
        "InterfaceHeat" => Some(("phaseChange".to_string(), reads_molar_mass(word("kinetics")))),
        _ => None,
    };
    let buoyancy = (vof.get("buoyancy") == Some(&Value::Bool(true))).then_some(fluid);
    let values = fill(&mut Vof(vof), &at, &Blocks { phases, change, energy, buoyancy });
    Ok(Some(Named { fluid, pressure, at, values }))
}

// ==========================================================================
//  The case directory
// ==========================================================================

impl Numbers for FoamDict {
    fn stated(&self, block: &str, key: &str) -> Option<f64> {
        self.get(&self.shown(block, key)).map(|v| last_number(v).unwrap_or(f64::NAN))
    }
    fn put(&mut self, block: &str, key: &str, v: f64) {
        self.entries.insert(self.shown(block, key), v.to_string());
    }
    fn shown(&self, block: &str, key: &str) -> String {
        if block.is_empty() {
            key.to_string()
        } else {
            format!("{block}/{key}")
        }
    }
}

/// Read `constant/transportProperties` (or `physicalProperties`) with the
/// numbers of the fluid its entry `fluid` names written in, as
/// [`write_numbers`] writes them. `energy`: the start-time directory has a `T`.
pub fn read_properties(path: &Path, energy: bool) -> Result<(FoamDict, Option<Named>)> {
    let mut d = FoamDict::read(path)?;
    let file = format!("constant/{}", path.file_name().unwrap_or_default().to_string_lossy());
    let Some(name) = d.get("fluid").map(|v| v.trim().trim_matches('"').to_string()) else {
        return if d.has("pressure") {
            refuse(format!("{file}: pressure: belongs to fluid, which the case does not state"))
        } else {
            Ok((d, None))
        };
    };
    let fluid = Fluid::named(&name).or_else(|e| refuse(format!("{file}: fluid: {e}")))?;
    let pressure = match d.get("pressure") {
        None => return refuse(format!("{file}: pressure: missing; fluid needs the absolute pressure of the tank, Pa")),
        Some(p) => match last_number(p) {
            Some(p) => p,
            None => return refuse(format!("{file}: pressure: \"{}\"; it is a number, Pa, absolute", p.trim())),
        },
    };
    let at = fluid.at_pressure(pressure).or_else(|e| refuse(format!("{file}: pressure: {e}")))?;

    let list = d.entries.entry("phases".into()).or_insert_with(|| format!("({0}Liquid {0}Vapour)", fluid.name()));
    let names: Vec<String> =
        list.trim().trim_start_matches('(').trim_end_matches(')').split_whitespace().map(str::to_string).collect();
    let word = |key: &str| d.get(key).and_then(|v| v.split_whitespace().next()).unwrap_or("");
    let change = match word("phaseChangeModel") {
        "Lee" => Some(("LeeCoeffs".to_string(), false)),
        "InterfaceHeat" => {
            Some(("InterfaceHeatCoeffs".to_string(), reads_molar_mass(word("InterfaceHeatCoeffs/kinetics"))))
        }
        _ => None,
    };
    let buoyancy = d.get("buoyancy").and_then(|w| parse_switch(w.trim())).unwrap_or(false).then_some(fluid);
    let values = fill(&mut d, &at, &Blocks { phases: names.try_into().ok(), change, energy, buoyancy });
    Ok((d, Some(Named { fluid, pressure, at, values })))
}

/// The fluid a case directory names, for the start of the run to print.
pub fn of_directory(case: &Path, energy: bool) -> Result<Option<Named>> {
    for nm in ["transportProperties", "physicalProperties"] {
        let p = case.join("constant").join(nm);
        if p.exists() {
            return Ok(read_properties(&p, energy)?.1);
        }
    }
    Ok(None)
}

// ==========================================================================
//  Tests (SPEC-LIT 20.20): host only, both builds
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::case_json::read_case_jsonc_str;
    use crate::io::case_vof::twin::{json_text, write_dictionary_twin, Group};
    use crate::io::case_vof::{lower_for_vof, vof_phase_change, vof_properties, vof_thermal};
    use crate::saturation::FLUIDS;
    use crate::vof::{phase_names, PhaseChangeModel, VofProperties, VofThermal};
    use serde_json::json;
    use std::path::PathBuf;

    /// The two crates share the file and no dependency. A change is made in
    /// `ultrafast-mode/`, whose tests hold the table, and copied here.
    #[test]
    fn the_table_is_the_fast_solver_s_byte_for_byte() {
        let here = Path::new(env!("CARGO_MANIFEST_DIR"));
        let read = |p: PathBuf| std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        let ours = read(here.join("src/saturation.rs"));
        let theirs = read(here.join("../ultrafast-mode/src/saturation.rs"));
        assert!(
            ours == theirs,
            "rust/src/saturation.rs is not ultrafast-mode/src/saturation.rs; copy that one over this one: \
             cp ultrafast-mode/src/saturation.rs rust/src/saturation.rs"
        );
    }

    /// F1: the triple point as the papers of the equations state it, and the
    /// NIST web book (SRD 69, read 2026-12-25) at 1 atm, carbon dioxide at
    /// 1 MPa: Pa, K, kJ/kg. The rows of `ultrafast-mode/tests/saturation.rs`.
    #[test]
    fn f1_the_fixed_points() {
        for (name, tt, pt, p, t, latent) in [
            ("nitrogen", 63.151, 12523.0, 101325.0, 77.3550, 77.1577 + 122.018),
            ("parahydrogen", 13.8033, 7041.0, 101325.0, 20.2713, 446.065),
            ("normalHydrogen", 13.957, 7360.0, 101325.0, 20.3689, 448.711),
            ("carbonDioxide", 216.592, 517950.0, 1e6, 233.028, 435.296 - 112.657),
            ("methane", 90.6941, 11696.0, 101325.0, 111.667, 510.828),
            ("oxygen", 54.361, 146.33, 101325.0, 90.1878, 79.6882 + 133.368),
        ] {
            let f = Fluid::named(name).unwrap();
            let ours = f.p_sat(tt).unwrap();
            let slope = (f.p_sat(tt + 0.01).unwrap() - ours) / 0.01;
            let triple = ((pt - ours) / slope).abs();
            let s = f.at_pressure(p).unwrap();
            let (boiling, heat) = ((s.t - t).abs(), 100.0 * (s.latent / (1e3 * latent) - 1.0).abs());
            println!("[20.20] F1 {name}: triple point {triple:.1e} K, at {p} Pa {boiling:.1e} K, latent heat {heat:.1e} %");
            assert!(triple < 0.05 && boiling < 0.05 && heat < 0.5, "{name}: {triple} K, {boiling} K, {heat} %");
        }
    }

    /// F4: `p_sat(T_sat(p)) = p` over the whole range.
    #[test]
    fn f4_the_curve_is_its_own_inverse() {
        for f in FLUIDS {
            let (p0, p1) = f.pressures();
            let off = (0..=20).fold(0.0f64, |off, i| {
                let p = p0 * (p1 / p0).powf(f64::from(i) / 20.0);
                off.max((f.p_sat(f.t_sat(p).unwrap()).unwrap() / p - 1.0).abs())
            });
            println!("[20.20] F4 {}: {off:.1e}", f.name());
            assert!(off < 1e-10, "{}: {off}", f.name());
        }
    }

    /// Group G4H's tank with nitrogen by name and `change` for its model.
    fn named(change: Value) -> Value {
        let mut v: Value = serde_json::from_str(&json_text(Group::G4H)).unwrap();
        let alpha = v["vof"]["alpha"].clone();
        v["vof"] = json!({ "fluid": "nitrogen", "pressure": 101325, "alpha": alpha, "phaseChange": change });
        v
    }

    /// What the run takes of the two fluids, and the reader's record of them.
    fn read(v: &Value) -> Result<(String, Option<Named>)> {
        let l = lower_for_vof(&read_case_jsonc_str(&v.to_string(), "test")?)?;
        let props = vof_properties(&l)?;
        let vof = l.vof.as_ref().unwrap();
        let text = format!("{:?} {props:?} {:?} {:?}", vof.names, vof_thermal(&l, &props)?, vof_phase_change(&l)?);
        Ok((text, vof.fluid.clone()))
    }

    /// The same of a case directory.
    fn read_dir(dir: &Path) -> Result<(String, Option<Named>)> {
        let props = VofProperties::from_case_with_energy(dir)?;
        let thermal = VofThermal::from_case(dir, &props, &dir.join("0"))?;
        let change = PhaseChangeModel::from_case(dir, &props)?;
        let text = format!("{:?} {props:?} {thermal:?} {change:?}", phase_names(dir)?);
        Ok((text, of_directory(dir, true)?))
    }

    /// The twin of [`named`] as a directory, `text` its transportProperties.
    fn directory(tag: &str, text: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ofgpu_vof_fluid_{}_{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_dictionary_twin(Group::G4H, &dir).unwrap();
        std::fs::write(dir.join("constant/transportProperties"), text).unwrap();
        dir
    }

    /// The case with the numbers of `n` typed in, and no name.
    fn typed(v: &Value, n: &Named) -> Value {
        let mut v = v.clone();
        let vof = v["vof"].as_object_mut().unwrap();
        vof.remove("fluid");
        vof.remove("pressure");
        vof.insert("phases".into(), json!([{ "name": "nitrogenLiquid" }, { "name": "nitrogenVapour" }]));
        for x in &n.values {
            let at = format!("/{}", x.key.replace('.', "/").replace('[', "/").replace(']', ""));
            let (block, key) = at.rsplit_once('/').unwrap();
            v.pointer_mut(block).unwrap()[key] = json!(x.value);
        }
        v
    }

    /// F5 at the readers: by name, with the numbers it prints typed in, and by
    /// name in a case directory, the run gets the same fluids to the bit.
    #[test]
    fn a_name_gives_what_its_numbers_typed_in_give() {
        let schrage = "phaseChangeModel InterfaceHeat;\nInterfaceHeatCoeffs { kinetics Schrage; sigma 0.5; pRef 101325; }";
        for (tag, change, words, count) in [
            ("none", json!({ "model": "InterfaceHeat" }), "phaseChangeModel InterfaceHeat;", 11),
            ("schrage", json!({ "model": "InterfaceHeat", "kinetics": "Schrage", "sigma": 0.5, "pRef": 101325 }), schrage, 12),
            ("lee", json!({ "model": "Lee", "rEvap": 1e-4, "rCond": 1e-4 }), "phaseChangeModel Lee;\nLeeCoeffs { rEvap 1e-4; rCond 1e-4; }", 11),
        ] {
            let v = named(change);
            let (by_name, n) = read(&v).unwrap_or_else(|e| panic!("{tag}: {e}"));
            let n = n.expect("the fluid it names");
            assert!(n.values.len() == count && n.values.iter().all(|x| !x.own), "{tag}: {:?}", n.values);
            let (by_numbers, none) = read(&typed(&v, &n)).unwrap_or_else(|e| panic!("{tag}, typed in: {e}"));
            assert!(none.is_none());
            assert_eq!(by_name, by_numbers, "{tag}");

            let dir = directory(tag, &format!("fluid nitrogen;\npressure [1 -1 -2 0 0 0 0] 101325;\n{words}\n"));
            let (by_file, m) = read_dir(&dir).unwrap_or_else(|e| panic!("{tag}, a directory: {e}"));
            assert_eq!(by_name, by_file, "{tag}, a directory");
            let numbers = |n: &Named| n.values.iter().map(|x| x.value).collect::<Vec<_>>();
            assert_eq!(numbers(&n), numbers(&m.expect("the fluid it names")));
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A number of the case's own goes before the table's, and is said to. A
    /// run without a temperature gets no heat capacity.
    #[test]
    fn a_number_of_the_case_goes_before_the_table_s() {
        let own = |n: &Named| n.values.iter().filter(|x| x.own).map(|x| x.key.clone()).collect::<Vec<_>>();
        let mut v = named(json!({ "model": "InterfaceHeat", "latentHeat": 2e5 }));
        v["vof"]["phases"] = json!([{ "name": "LN2", "nu": 2e-7 }, { "cp": 1111 }]);
        v["vof"]["sigma"] = json!(0);
        let (text, n) = read(&v).unwrap();
        let n = n.unwrap();
        assert_eq!(own(&n), ["vof.phases[0].nu", "vof.phases[1].cp", "vof.sigma", "vof.phaseChange.latentHeat"]);
        assert!(text.contains("\"LN2\", \"nitrogenVapour\"") && text.contains("sigma: 0.0"), "{text}");
        let said = n.describe();
        assert!(said.contains("\n    vof.phases[1].cp = 1111 J/(kg K) (the case)\n"), "{said}");
        assert!(said.contains("\n    vof.phases[0].rho = 806.084424 kg/m3 (the table)\n"), "{said}");

        let dir = directory(
            "own",
            "fluid nitrogen;\npressure 101325;\nphases (LN2 GN2);\nLN2 { nu 2e-7; }\nGN2 { Cp 1111; }\nsigma 0;\n\
             phaseChangeModel InterfaceHeat;\nInterfaceHeatCoeffs { latentHeat 2e5; }\n",
        );
        let (file, m) = read_dir(&dir).unwrap();
        assert_eq!(file, text.replace("nitrogenVapour", "GN2"));
        assert_eq!(own(&m.unwrap()), ["LN2/nu", "GN2/Cp", "sigma", "InterfaceHeatCoeffs/latentHeat"]);
        let _ = std::fs::remove_dir_all(&dir);

        let mut v = named(Value::Null);
        v["vof"].as_object_mut().unwrap().remove("phaseChange");
        v["initial"].as_object_mut().unwrap().remove("T");
        for p in v["patches"].as_array_mut().unwrap() {
            p.as_object_mut().unwrap().remove("T");
        }
        v["numerics"]["div"].as_object_mut().unwrap().remove("div(rhoPhi,T)");
        let (_, n) = read(&v).unwrap();
        assert!(n.unwrap().values.iter().all(|x| !x.key.ends_with("cp") && !x.key.ends_with("kappa")));
    }

    /// Every refusal, by its key, on both routes.
    #[test]
    fn what_a_name_cannot_do_is_refused_by_its_key() {
        let say = |edits: &[(&str, Value)]| {
            let mut v = named(json!({ "model": "InterfaceHeat" }));
            for (key, to) in edits {
                let vof = v["vof"].as_object_mut().unwrap();
                if to.is_null() {
                    vof.remove(*key);
                } else {
                    vof.insert((*key).to_string(), to.clone());
                }
            }
            read(&v).err().map_or_else(|| "accepted".to_string(), |e| e.to_string())
        };
        let dioxide = ("fluid", json!("carbonDioxide"));
        for (edits, says) in [
            (vec![("fluid", json!("helium"))], "vof.fluid: \"helium\" is not a fluid known here; the fluids are \"nitrogen\""),
            (vec![("fluid", json!(7))], "vof.fluid: 7; it is a name"),
            (vec![("fluid", Value::Null)], "vof.pressure: belongs to vof.fluid"),
            (vec![("pressure", Value::Null)], "vof.pressure: missing"),
            (vec![("pressure", json!("1 atm"))], "vof.pressure: \"1 atm\"; it is a number"),
            (vec![("pressure", json!(1000))], "vof.pressure: 1000 Pa: no liquid below the triple point; the range of nitrogen"),
            (vec![("pressure", json!(3e6))], "above 0.9 of the critical temperature"),
            (vec![dioxide], "vof.pressure: 101325 Pa: no liquid below the triple point; the range of carbonDioxide"),
        ] {
            let e = say(&edits);
            assert!(e.contains(says) && e.contains("20.20"), "{edits:?}: {e}");
        }
        for (key, to, says) in [
            ("phases", json!([{ "name": "a", "rho": 1 }]), "vof.phases: names 1"),
            ("phases", json!([{ "rho": "a" }, {}]), "vof.phases[0].rho"),
            ("phases", json!([{ "mu": 1e-4, "nu": 1e-7 }, {}]), "states both mu"),
            ("phaseChange", json!({ "model": "InterfaceHeat", "kinetics": "Schrage", "sigma": 0.5 }), "vof.phaseChange.pRef: missing"),
        ] {
            let e = say(&[(key, to)]);
            assert!(e.contains(says), "{says}: {e}");
        }
        for (i, (text, says)) in [
            ("fluid helium;\npressure 101325;", "constant/transportProperties: fluid: \"helium\" is not a fluid known here"),
            ("pressure 101325;", "constant/transportProperties: pressure: belongs to fluid"),
            ("fluid nitrogen;", "constant/transportProperties: pressure: missing"),
            ("fluid nitrogen;\npressure high;", "constant/transportProperties: pressure: \"high\"; it is a number"),
            ("fluid nitrogen;\npressure 1000;", "pressure: 1000 Pa: no liquid below the triple point"),
            ("fluid nitrogen;\npressure 3e6;", "above 0.9 of the critical temperature"),
            ("fluid carbonDioxide;\npressure 101325;", "no liquid below the triple point; the range of carbonDioxide"),
        ]
        .into_iter()
        .enumerate()
        {
            let dir = directory(&format!("no{i}"), text);
            let e = read_dir(&dir).err().map_or_else(|| "accepted".to_string(), |e| e.to_string());
            assert!(e.contains(says) && e.contains("20.20"), "{text}: {e}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
