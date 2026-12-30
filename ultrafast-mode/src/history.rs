// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! `tankHistory.csv`, with `ofgpu-vof`'s header and meanings (rust/SPEC-LIT.md
//! 20.14): the initial state, then one row per flow step.

use std::io::Write;
use std::path::Path;

use crate::abi::Row;
use crate::case::Case;
use crate::{Error, Result};

pub const HEADER: &str = "t,tx,ty,tz,rx,ry,rz,geffx,geffy,geffz,liquidVolume,cx,cy,cz,interfaceArea";

/// From this `breakingRatio` on a surface that did not break is near to it: with finer
/// cells it may break and pass several times the heat. The bar misses none of the
/// runs of THEORY.md 9.4 it was set by; most that pass it hold on every mesh.
pub const NEAR: f64 = 0.5;

/// What a case with phase change adds: `ofgpu-vof`'s columns with InterfaceHeat
/// (rust/SPEC-LIT.md 20.16), then `meanLayerAge`, s: the age at which the
/// whole surface would pass the heat it passes, (sum A / sum A tau^-1/2)^2. The
/// area's mean would be ruled by still places that pass next to none.
/// `liquidMassRate` is the liquid's own change: below 0 it evaporates.
/// Then (THEORY.md 9.4) what liquid and gas lose of their mechanical energy per kg
/// of the liquid and how much of that is breaking, W/kg, means over a natural period; and the
/// velocity at which the liquid renews its surface, `q / (rho cp dT)` over the
/// area at rest, m/s, dT the mean superheat of the liquid. Last the loss over what
/// a wave that holds may lose: above 1 the surface breaks, 0 in the first period.
pub const HEAT_HEADER: &str = ",liquidMassRate,evaporatedMass,liquidHeat,vapourHeat,interfaceAreaLinks,meanHTC,borPerDay,meanLayerAge,energyLoss,breakingLoss,renewalVelocity,breakingRatio";

/// What a case with `vof.gasSpace` adds after them (THEORY.md 14): the gas's
/// pressure, Pa; saturation at it, K; the gas's mass, kg, and mean temperature,
/// K; the liquid's, K; what the vent let out, kg since the start and kg/s; and
/// the liquid whose latent heat is paid but which has not left the volume yet
/// (below 0: vapour that has not come into it), kg. Without that last one the
/// energy of the tank does not add up from the file.
pub const GAS_HEADER: &str = ",p0,TSat,gasMass,gasTemperature,liquidTemperature,ventedMass,ventRate,owedMass";
pub fn gas_columns(case: &Case, r: &Row) -> Option<[f64; 8]> {
    case.gas.as_ref()?;
    let cell: f64 = case.spacing().iter().product();
    Some([r.v[45], r.v[46], r.v[47] * cell, r.v[48], r.v[46] + r.v[30], r.v[49] * cell, r.v[50] * cell, r.v[32] * cell * case.rho[0]])
}

/// The figures of phase change in a row, SI: rates over the step, masses since
/// the start.
#[derive(Debug, Clone, Copy, Default)]
pub struct HeatRow {
    pub liquid_mass_rate: f64,
    /// Out of the liquid's volume.
    pub evaporated: f64,
    pub liquid_heat: f64,
    pub vapour_heat: f64,
    pub area: f64,
    /// `None` without a superheat or a surface.
    pub htc: Option<f64>,
    pub bor: f64,
    pub age: f64,
    /// The heat that reached the surface over the latent heat, kg.
    pub by_heat: f64,
    /// Not yet out of the liquid's volume, kg.
    pub owed: f64,
    /// Largest speed of the vapour that is not in the flow, so far, m/s.
    pub left_out: f64,
    /// Largest superheat in a cell of liquid, K.
    pub warmest: f64,
    /// J above saturation that each phase holds.
    pub content: [f64; 2],
    /// What the flow's rounding and the pressure's residual made of liquid,
    /// taken back at the surface so far: m3, and J of the liquid's heat.
    pub mended: [f64; 2],
    /// Mechanical energy liquid and gas lose and the part that is breaking, W/kg of liquid,
    /// means over a natural period.
    pub loss: f64,
    pub breaking: f64,
    /// All it lost since the start, J/kg.
    pub lost: f64,
    /// How long the surface has been breaking, s.
    pub broke: f64,
    /// The loss over what a wave that holds may lose; above 1 the surface breaks.
    pub near: f64,
    /// `None` without a superheat or a surface at rest.
    pub renewal: Option<f64>,
}

/// `None` in a case without phase change. `liquid0` is the volume the run
/// started with, m3.
pub fn heat_columns(case: &Case, r: &Row, liquid0: f64) -> Option<HeatRow> {
    let q = case.heat.as_ref()?;
    let cell: f64 = case.spacing().iter().product();
    let (kg, dt) = (case.rho[0] * cell, r.v[15]);
    let cap: [f64; 2] = std::array::from_fn(|i| case.rho[i] * q.cp[i] * cell);
    let per = |v: f64| if dt > 0.0 { v / dt } else { 0.0 };
    let (rate, area, mean) = (per(r.v[26] * kg), r.v[29] * cell, r.v[30]);
    let liquid_heat = per(r.v[27] * cap[0]);
    let (_, still) = case.still(liquid0);
    Some(HeatRow {
        liquid_mass_rate: -rate,
        evaporated: r.v[25] * kg,
        liquid_heat,
        vapour_heat: per(r.v[28] * cap[1]),
        area,
        htc: (mean.abs() >= 1e-6 && area > 0.0).then(|| liquid_heat / (area * mean)),
        bor: 100.0 * 86400.0 * rate / (case.rho[0] * liquid0),
        age: r.v[33],
        by_heat: r.v[31] * kg,
        owed: r.v[32] * kg,
        left_out: r.v[34],
        warmest: r.v[35],
        content: std::array::from_fn(|i| r.v[36 + i] * cap[i]),
        mended: [r.v[38] * cell, r.v[39] * cap[0]],
        loss: r.v[40],
        breaking: r.v[41],
        lost: r.v[42],
        broke: r.v[43],
        near: r.v[64],
        renewal: (mean.abs() >= 1e-6 && still > 0.0).then(|| per(r.v[27]) / (still * mean)),
    })
}

/// A device row in the file's units: t s; m and degrees; m/s^2; m^3; m; m^2.
pub fn columns(case: &Case, r: &Row) -> [f64; 15] {
    let h = case.spacing();
    let cell = h[0] * h[1] * h[2];
    let dims = if case.two_d() { 2 } else { 3 };
    // The device measures the gradient in units of the f32 spacing.
    let hmin = f64::from(h[..dims].iter().fold(f64::INFINITY, |m, v| m.min(*v)) as f32);
    let mut v = [0.0; 15];
    v.copy_from_slice(&r.v[..15]);
    for a in &mut v[4..7] {
        *a = a.to_degrees();
    }
    v[10] *= cell;
    for d in 0..3 {
        v[11 + d] = case.min[d] + v[11 + d] * h[d];
    }
    v[14] *= cell / hmin;
    v
}

/// What walls with a history add last (THEORY.md 16): the heat into the fluid
/// through all of them, W, a mean over the step, and through each patch; the
/// mean of the walls' temperature, K; and the heat the walls themselves hold
/// beyond that of their start, J.
pub fn skin_header(case: &Case) -> String {
    if !crate::wall::with_history(case) {
        return String::new();
    }
    let plain = |n: &str| n.chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect::<String>();
    let each: String = crate::wall::patches(case).0.iter().map(|p| format!(",wallHeat_{}", plain(&p.name))).collect();
    format!(",wallHeat{each},wallTemperature,wallStored{}", if boils(case) { ",wallBoiled" } else { "" })
}
fn boils(case: &Case) -> bool {
    case.heat.as_ref().is_some_and(|q| q.boiling.is_some())
}
/// The liquid that boiled at the walls since the start, kg: a part of what
/// evaporated (THEORY.md 17).
pub fn boiled(case: &Case, r: &Row) -> Option<f64> {
    boils(case).then(|| r.v[62] * case.spacing().iter().product::<f64>() * case.rho[0])
}
/// `None` for the temperature before the first step.
pub fn skin_columns(case: &Case, r: &Row) -> Option<(Vec<f64>, Option<f64>, f64)> {
    let n = crate::wall::patches(case).0.len();
    let q = case.heat.as_ref().filter(|_| n > 0)?;
    Some((r.v[53..53 + n].to_vec(), (r.v[61] != 0.0).then(|| q.t_sat + r.v[59]), r.v[60]))
}

/// The wall under liquid, m2, of a case with `vof.tank`; the last column.
pub const TANK_HEADER: &str = ",wettedWallArea";
pub fn wetted_wall(case: &Case, r: &Row) -> Option<f64> {
    case.tank.as_ref()?;
    let h = case.spacing();
    let dims = if case.two_d() { 2 } else { 3 };
    let hmin = h[..dims].iter().fold(f64::INFINITY, |m, v| m.min(*v));
    Some(r.v[44] * h.iter().product::<f64>() / hmin)
}

/// Very last with `mixing` "waves" (THEORY.md 9.10): the diffusivity of the liquid's
/// layer in the step over the molecular one, 1 where waves add nothing.
pub const MIXING_HEADER: &str = ",layerMixing";
pub fn layer_mixing(case: &Case, r: &Row) -> Option<f64> {
    case.heat.as_ref().filter(|q| q.mixing).map(|_| r.v[65])
}

/// `program.json` beside the history: which program solved which case. No time of day
/// and no folder, so that the same run writes the same bytes. `device` is there for
/// the processor alone: without it the card did the run, as always before.
pub fn write_program(dir: &Path, case: &Case, file: &str) -> Result<()> {
    let p = dir.join("program.json");
    let mut v = serde_json::json!({ "program": crate::program_name(), "numerics": crate::NUMERICS, "case": file, "endTime": case.end_time, "cells": case.cells });
    if crate::device::chosen() == crate::device::Device::Cpu {
        v["device"] = "cpu".into();
    }
    std::fs::write(&p, format!("{v:#}\n")).map_err(|e| Error(format!("{}: {e}", p.display())))
}

pub struct History(std::io::BufWriter<std::fs::File>);

impl History {
    pub fn create(dir: &Path, case: &Case) -> Result<Self> {
        let p = dir.join("tankHistory.csv");
        let f = std::fs::File::create(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
        let mut w = std::io::BufWriter::new(f);
        let on = |yes: bool, h: &'static str| if yes { h } else { "" };
        let (heat, gas, tank) = (on(case.heat.is_some(), HEAT_HEADER), on(case.gas.is_some(), GAS_HEADER), on(case.tank.is_some(), TANK_HEADER));
        let mixing = on(case.heat.as_ref().is_some_and(|q| q.mixing), MIXING_HEADER);
        writeln!(w, "{HEADER}{heat}{gas}{tank}{}{mixing}", skin_header(case)).map_err(|e| Error(e.to_string()))?;
        Ok(Self(w))
    }
    /// `liquid0` is the volume the run started with, m3.
    pub fn row(&mut self, case: &Case, r: &Row, liquid0: f64) -> Result<()> {
        let (v, heat, wetted) = (columns(case, r), heat_columns(case, r, liquid0), wetted_wall(case, r));
        let mut line = format!("{}", v[0]);
        for x in &v[1..] {
            line.push_str(&format!(",{x:e}"));
        }
        if let Some(q) = heat {
            let htc = q.htc.map(|v| format!("{v:e}")).unwrap_or_default();
            let k = q.renewal.map(|v| format!("{v:e}")).unwrap_or_default();
            line.push_str(&format!(
                ",{:e},{:e},{:e},{:e},{:e},{htc},{:e},{:e},{:e},{:e},{k},{:e}",
                q.liquid_mass_rate, q.evaporated, q.liquid_heat, q.vapour_heat, q.area, q.bor, q.age, q.loss, q.breaking, q.near
            ));
        }
        for x in gas_columns(case, r).iter().flatten() {
            line.push_str(&format!(",{x:e}"));
        }
        if let Some(a) = wetted {
            line.push_str(&format!(",{a:e}"));
        }
        if let Some((each, t, held)) = skin_columns(case, r) {
            line.push_str(&format!(",{:e}", each.iter().sum::<f64>()));
            each.iter().for_each(|w| line.push_str(&format!(",{w:e}")));
            line.push_str(&format!(",{},{held:e}", t.map(|t| format!("{t:e}")).unwrap_or_default()));
            if let Some(b) = boiled(case, r) {
                line.push_str(&format!(",{b:e}"));
            }
        }
        if let Some(m) = layer_mixing(case, r) {
            line.push_str(&format!(",{m:e}"));
        }
        line.push('\n');
        self.0.write_all(line.as_bytes()).map_err(|e| Error(e.to_string()))
    }
    pub fn close(mut self) -> Result<()> {
        self.0.flush().map_err(|e| Error(e.to_string()))
    }
}
