// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! What a case says about the tank's motion (rust/SPEC-LIT.md 20.14). The
//! block, its checks, the spline and the table reader are taken over from
//! `rust/src/tank_motion.rs`, house code; the evaluation is on the device,
//! `poseAt` and `frameAt` in cuda/uf.cu.

use std::path::Path;

use serde::Deserialize;

use crate::abi::MAX_HARMONICS;
use crate::sea::{JsonSea, Sea, Site};
use crate::{fail, Error, Result};

pub const DOF_NAMES: [&str; 6] =
    ["translation.x", "translation.y", "translation.z", "rotation.x", "rotation.y", "rotation.z"];

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JsonMotion {
    pub centre: Option<[f64; 3]>,
    #[serde(rename = "rampTime")]
    pub ramp_time: Option<f64>,
    pub translation: Option<JsonAxes>,
    pub rotation: Option<JsonAxes>,
    pub table: Option<String>,
    pub spectrum: Option<JsonSea>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JsonAxes {
    #[serde(default)]
    pub x: Vec<Harmonic>,
    #[serde(default)]
    pub y: Vec<Harmonic>,
    #[serde(default)]
    pub z: Vec<Harmonic>,
}

/// `amplitude sin(2 pi t/period + phase)`; m or degrees in the file, m and
/// radians once lowered.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Harmonic {
    pub amplitude: f64,
    pub period: f64,
    #[serde(default)]
    pub phase: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Path6 {
    Harmonics { ramp: f64, dofs: [Vec<Harmonic>; 6] },
    /// Knots, then for each coordinate its values and second derivatives.
    Table { name: String, t: Vec<f64>, columns: Vec<(Vec<f64>, Vec<f64>)> },
}

#[derive(Debug, Clone, PartialEq)]
pub struct TankMotion {
    pub centre: [f64; 3],
    pub path: Path6,
    /// The sea that the table was made of.
    pub sea: Option<Sea>,
}

impl JsonMotion {
    /// Check and lower the block; `dir` holds the table or the ship it may name.
    pub fn lower(&self, dir: &Path, site: &Site) -> Result<TankMotion> {
        let at = "vof.motion";
        let ramp = self.ramp_time.unwrap_or(0.0);
        if !(ramp.is_finite() && ramp >= 0.0) {
            return fail(format!("{at}.rampTime = {ramp}; a ramp takes a finite time of 0 s or more"));
        }
        if self.centre.is_some_and(|c| c.iter().any(|v| !v.is_finite())) {
            return fail(format!("{at}.centre is not three finite numbers"));
        }
        let centre = |why: &str| {
            self.centre.ok_or_else(|| Error(format!("{at}.centre is missing: {why} needs the point the tank turns about")))
        };
        if let Some(s) = &self.spectrum {
            if self.translation.is_some() || self.rotation.is_some() || self.table.is_some() {
                return fail(format!("{at}.spectrum beside harmonics or a table: a motion is one of the three"));
            }
            let mut sea = s.lower(dir, self.ramp_time, site)?;
            let path = read_table(&sea.table(), "vof.motion.spectrum")?;
            let centre = centre("a ship")?;
            sea.middle = site.middle;
            let mut m = TankMotion { centre, path, sea: Some(sea) };
            m.end_at(site.end);
            return Ok(m);
        }
        if let Some(name) = &self.table {
            if self.translation.is_some() || self.rotation.is_some() || self.ramp_time.is_some() {
                return fail(format!("{at}.table beside harmonics or rampTime: a motion is a table or a sum of harmonics, not both"));
            }
            let p = dir.join(name);
            let text = std::fs::read_to_string(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
            return Ok(TankMotion { centre: centre("a table")?, path: read_table(&text, &p.display().to_string())?, sea: None });
        }
        let mut dofs: [Vec<Harmonic>; 6] = Default::default();
        for (k, name, axes) in [(0, "translation", &self.translation), (3, "rotation", &self.rotation)] {
            let Some(a) = axes else { continue };
            for (i, (axis, list)) in [("x", &a.x), ("y", &a.y), ("z", &a.z)].into_iter().enumerate() {
                for (n, h) in list.iter().enumerate() {
                    let key = format!("{at}.{name}.{axis}[{n}]");
                    if ![h.amplitude, h.period, h.phase].iter().all(|v| v.is_finite()) || h.period <= 0.0 {
                        return fail(format!("{key}: amplitude, period and phase are finite and the period is above zero"));
                    }
                    if n >= MAX_HARMONICS {
                        return fail(format!("{key}: this solver takes {MAX_HARMONICS} harmonics for one coordinate"));
                    }
                    dofs[k + i].push(Harmonic {
                        amplitude: if k == 3 { h.amplitude.to_radians() } else { h.amplitude },
                        period: h.period,
                        phase: h.phase.to_radians(),
                    });
                }
            }
        }
        if dofs.iter().all(Vec::is_empty) {
            return fail(format!("{at} states no motion: give harmonics under translation or rotation, or a table"));
        }
        let turns = dofs[3..].iter().any(|d| !d.is_empty());
        let centre = if turns { centre("a rotation")? } else { self.centre.unwrap_or_default() };
        Ok(TankMotion { centre, path: Path6::Harmonics { ramp, dofs }, sea: None })
    }
}

impl TankMotion {
    pub fn moves(&self, i: usize) -> bool {
        match &self.path {
            Path6::Harmonics { dofs, .. } => dofs[i].iter().any(|h| h.amplitude != 0.0),
            Path6::Table { columns, .. } => columns[i].0.iter().any(|v| *v != 0.0),
        }
    }

    /// Harmonics that all have the size 0.
    pub fn still(&self) -> bool {
        matches!(self.path, Path6::Harmonics { .. }) && !(0..6).any(|i| self.moves(i))
    }

    /// The longest step that follows the motion: a fortieth of the shortest
    /// period, or half the closest pair of knots. A harmonic of size 0 has no say.
    pub fn step(&self) -> f64 {
        match &self.path {
            Path6::Harmonics { dofs, .. } => dofs.iter().flatten().filter(|h| h.amplitude != 0.0).fold(1e30, |m, h| m.min(h.period / 40.0)),
            Path6::Table { t, .. } => t.windows(2).fold(f64::INFINITY, |m, w| m.min(0.5 * (w[1] - w[0]))),
        }
    }

    /// The sea's largest acceleration is that of the run, not of what comes after it.
    pub fn end_at(&mut self, end: f64) {
        if let Some(s) = &mut self.sea {
            s.largest = largest(&self.path, self.centre, s.middle, end.min(s.duration));
        }
    }

    pub fn check_end(&self, end: f64) -> Result<()> {
        if let Some(s) = &self.sea {
            if end > s.duration {
                return fail(format!(
                    "vof.motion.spectrum: the sea is made for {} s and the run goes to {end} s; state vof.motion.spectrum.duration, or a longer run.endTime",
                    s.duration
                ));
            }
        }
        if let Path6::Table { name, t, .. } = &self.path {
            let (first, last) = (t[0], t[t.len() - 1]);
            if first > 0.0 || end > last {
                return fail(format!("{name} covers {first} s to {last} s and the run goes from 0 s to {end} s; a table is not extrapolated"));
            }
        }
        Ok(())
    }

    pub fn describe(&self) -> String {
        let moving: Vec<&str> = (0..6).filter(|i| self.moves(*i)).map(|i| DOF_NAMES[i]).collect();
        let how = match &self.path {
            Path6::Harmonics { ramp, .. } => format!("harmonics, rampTime {ramp} s"),
            Path6::Table { t, .. } if self.sea.is_some() => format!("a sea, natural cubic splines through {} rows", t.len()),
            Path6::Table { name, t, .. } => format!("natural cubic splines through the {} rows of {name}", t.len()),
        };
        format!("tank motion: {}; {how}; centre {:?} m", moving.join(", "), self.centre)
    }
}

/// The largest acceleration of the point `x` of the tank until `end`, without
/// gravity, and when: that of `frameAt` in cuda/uf.cu at the table's rows.
fn largest(path: &Path6, centre: [f64; 3], x: [f64; 3], end: f64) -> (f64, f64) {
    let Path6::Table { t, columns, .. } = path else { return (0.0, 0.0) };
    let r: [f64; 3] = std::array::from_fn(|d| x[d] - centre[d]);
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let mut most = (0.0, 0.0);
    for i in (0..t.len() - 1).take_while(|i| t[*i] <= end) {
        let h = t[i + 1] - t[i];
        let q: [f64; 6] = std::array::from_fn(|a| columns[a].0[i]);
        let ddq: [f64; 6] = std::array::from_fn(|a| columns[a].1[i]);
        let dq: [f64; 6] = std::array::from_fn(|a| { let (y, m) = &columns[a]; (y[i + 1] - y[i]) / h - h * (2.0 * m[i] + m[i + 1]) / 6.0 });
        let ([(sa, ca), (sb, cb), (sc, cc)], [da, db, dc]) = ([q[3], q[4], q[5]].map(f64::sin_cos), [dq[3], dq[4], dq[5]]);
        let (a0, a1) = (cc * ddq[0] + sc * ddq[1], cc * ddq[1] - sc * ddq[0]);
        let b2 = cb * ddq[2] + sb * a0;
        let line = [cb * a0 - sb * ddq[2], ca * a1 + sa * b2, ca * b2 - sa * a1];
        let om = [-sb * dc + da, sa * cb * dc + ca * db, ca * cb * dc - sa * db];
        let omd = [
            -sb * ddq[5] + ddq[3] - cb * db * dc,
            sa * cb * ddq[5] + ca * ddq[4] + (ca * cb * da - sa * sb * db) * dc - sa * da * db,
            ca * cb * ddq[5] - sa * ddq[4] + (-sa * cb * da - ca * sb * db) * dc - ca * da * db,
        ];
        let (turn, pull) = (cross(omd, r), cross(om, cross(om, r)));
        let a = (0..3).map(|d| (line[d] + turn[d] + pull[d]).powi(2)).sum::<f64>().sqrt();
        if a > most.0 {
            most = (a, t[i]);
        }
    }
    most
}

/// `y''` at the knots of the natural cubic spline through `y`.
fn spline(t: &[f64], y: &[f64]) -> Vec<f64> {
    let n = t.len();
    let (mut m, mut up) = (vec![0.0; n], vec![0.0; n]);
    let slope = |i: usize| (y[i + 1] - y[i]) / (t[i + 1] - t[i]);
    for i in 1..n - 1 {
        let (h0, h1) = (t[i] - t[i - 1], t[i + 1] - t[i]);
        let pivot = 2.0 * (h0 + h1) - h0 * up[i - 1];
        up[i] = h1 / pivot;
        m[i] = (6.0 * (slope(i) - slope(i - 1)) - h0 * m[i - 1]) / pivot;
    }
    m[n - 1] = 0.0;
    for i in (1..n - 1).rev() {
        m[i] -= up[i] * m[i + 1];
    }
    m
}

/// Rows `t tx ty tz rx ry rz` (s, m, degrees), comma or white space, `#`
/// comments.
fn read_table(text: &str, name: &str) -> Result<Path6> {
    let mut t: Vec<f64> = Vec::new();
    let mut y: [Vec<f64>; 6] = Default::default();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("");
        let words: Vec<&str> = line.split([',', ' ', '\t', '\r']).filter(|w| !w.is_empty()).collect();
        if words.is_empty() {
            continue;
        }
        let v: Vec<f64> = words.iter().filter_map(|w| w.parse().ok()).filter(|x: &f64| x.is_finite()).collect();
        if words.len() != 7 || v.len() != 7 {
            return fail(format!("{name} line {}: a row is seven finite numbers, t tx ty tz rx ry rz", n + 1));
        }
        if t.last().is_some_and(|last| v[0] <= *last) {
            return fail(format!("{name} line {}: t = {} does not come after the row before it", n + 1, v[0]));
        }
        t.push(v[0]);
        for i in 0..6 {
            y[i].push(if i < 3 { v[i + 1] } else { v[i + 1].to_radians() });
        }
    }
    if t.len() < 4 {
        return fail(format!("{name}: {} rows; a cubic spline takes at least 4", t.len()));
    }
    let columns = y.into_iter().map(|y| { let m = spline(&t, &y); (y, m) }).collect();
    Ok(Path6::Table { name: name.to_string(), t, columns })
}
