// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The motion of a tank in `ofgpu-vof` (SLO-01, SPEC-LIT §20.14): what a case
//! states, its value and two derivatives at any time, and the frame quantities
//! [`crate::vof::Vof::set_motion`] takes. Host only, f64 in both builds.
//!
//! The mesh is fixed to the tank. The tank's rotation centre `c` translates by
//! `s(t)` along the inertial axes, which are the mesh axes at zero angles, and
//! the tank turns by `R = Rz(tz) Ry(ty) Rx(tx)`; the liquid then feels the
//! uniform `g_eff = R^T (g - s'')` and the rotating-frame force built from the
//! body components of the angular velocity `W` and of `W'`.
//!
//! Written from:
//!   ofgpu SPEC-LIT.md §20.14 - the derivation, the case keys, the refusals
//!   G. K. Batchelor, *An Introduction to Fluid Dynamics* (1967) §3.2 and
//!     H. Goldstein, *Classical Mechanics* - motion relative to a moving frame
//!   the natural cubic spline of any numerical-analysis text, derived anew
//! No GPL-licensed source was consulted.

use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Error, IoContext, Result};
use crate::io::tokenizer::{check_ascii_format, slurp, Tok, Tokenizer};
use crate::mesh::{HostMesh, PatchKind};
use crate::types::DVec3;

/// The six degrees of freedom in the order every array here holds them.
pub const DOF_NAMES: [&str; 6] =
    ["translation.x", "translation.y", "translation.z", "rotation.x", "rotation.y", "rotation.z"];

/// The dictionary route's file, absent for a tank at rest.
pub const TANK_MOTION_DICT: &str = "constant/tankMotionDict";

fn config(why: impl std::fmt::Display) -> Error {
    Error::Config(format!("{why} (SPEC-LIT 20.14)"))
}

// ==========================================================================
//  What a case states
// ==========================================================================

/// The motion of the tank (SPEC-LIT 20.14): `translation` and/or `rotation`
/// as sums of harmonics, or `table`. `ofgpu-vof` solves in the frame fixed to
/// the tank, so the mesh does not move.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonTankMotion {
    /// The centre of rotation, m, in the mesh's coordinates. Required with a
    /// rotation or a table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub centre: Option<[f64; 3]>,
    /// The harmonics grow from rest over this time, s; 0 (the default) for
    /// none. Not beside a table.
    #[serde(rename = "rampTime", default, skip_serializing_if = "Option::is_none")]
    pub ramp_time: Option<f64>,
    /// Displacement of the centre along the inertial axes, m.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translation: Option<JsonTankAxes>,
    /// Angles about the inertial axes, DEGREES, applied about x, then y, then
    /// z.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<JsonTankAxes>,
    /// A file of rows `t tx ty tz rx ry rz` (s, m, degrees), beside the file
    /// that names it; each column becomes a natural cubic spline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub table: Option<String>,
}

/// One list of harmonics per axis; an absent axis does not move.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonTankAxes {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub x: Vec<JsonTankHarmonic>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub y: Vec<JsonTankHarmonic>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub z: Vec<JsonTankHarmonic>,
}

/// `amplitude sin(2 pi t/period + phase)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JsonTankHarmonic {
    /// m for a translation, degrees for a rotation.
    pub amplitude: f64,
    /// s, above zero.
    pub period: f64,
    /// Degrees; default 0.
    #[serde(default)]
    pub phase: f64,
}

// ==========================================================================
//  Lowering
// ==========================================================================

/// One harmonic, lowered: m or RADIANS, the phase in radians.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Harmonic {
    pub amplitude: f64,
    pub period: f64,
    pub phase: f64,
}

/// Where the six coordinates come from.
#[derive(Debug, Clone, PartialEq)]
pub enum MotionSource {
    Harmonics { ramp_time: f64, dofs: [Vec<Harmonic>; 6] },
    /// The file's name as the case wrote it; [`TankMotion::new`] reads it.
    Table { path: String },
}

/// The `motion` block, checked: plain data, the same from both routes.
#[derive(Debug, Clone, PartialEq)]
pub struct TankMotionSpec {
    /// Zero for a translation alone, which has no centre to state.
    pub centre: DVec3,
    pub source: MotionSource,
}

impl JsonTankMotion {
    /// Check and lower the block. `at` names it in every refusal: `vof.motion`
    /// or `constant/tankMotionDict`.
    pub fn lower(&self, at: &str) -> Result<TankMotionSpec> {
        let stated = [("translation", &self.translation), ("rotation", &self.rotation)];
        let ramp_time = self.ramp_time.unwrap_or(0.0);
        if !(ramp_time.is_finite() && ramp_time >= 0.0) {
            return Err(config(format!("{at}.rampTime = {ramp_time}; a ramp takes a finite time of 0 s or more")));
        }
        if let Some(c) = self.centre {
            if c.iter().any(|v| !v.is_finite()) {
                return Err(config(format!("{at}.centre = {c:?} is not three finite numbers")));
            }
        }
        if let Some(path) = &self.table {
            if let Some((name, _)) = stated.iter().find(|(_, a)| a.is_some()) {
                return Err(config(format!(
                    "{at}.table beside {at}.{name}: a motion is a table or a sum of harmonics, not both"
                )));
            }
            if self.ramp_time.is_some() {
                return Err(config(format!(
                    "{at}.rampTime beside {at}.table: the ramp multiplies harmonics, and a table states its own start"
                )));
            }
            let centre = self.needs_centre(at, "a table")?;
            return Ok(TankMotionSpec { centre, source: MotionSource::Table { path: path.clone() } });
        }

        let mut dofs: [Vec<Harmonic>; 6] = Default::default();
        for (k, (name, axes)) in stated.iter().enumerate() {
            let Some(a) = axes else { continue };
            for (i, (axis, list)) in [("x", &a.x), ("y", &a.y), ("z", &a.z)].into_iter().enumerate() {
                for (n, h) in list.iter().enumerate() {
                    let key = format!("{at}.{name}.{axis}[{n}]");
                    dofs[3 * k + i].push(h.lower(&key, k == 1)?);
                }
            }
        }
        if dofs.iter().all(Vec::is_empty) {
            return Err(config(format!(
                "{at} states no motion: give harmonics under {at}.translation or {at}.rotation, or a {at}.table"
            )));
        }
        let centre = if dofs[3..].iter().any(|d| !d.is_empty()) {
            self.needs_centre(at, "a rotation")?
        } else {
            self.centre.map(|[x, y, z]| DVec3::new(x, y, z)).unwrap_or(DVec3::ZERO)
        };
        Ok(TankMotionSpec { centre, source: MotionSource::Harmonics { ramp_time, dofs } })
    }

    fn needs_centre(&self, at: &str, why: &str) -> Result<DVec3> {
        match self.centre {
            Some([x, y, z]) => Ok(DVec3::new(x, y, z)),
            None => Err(config(format!("{at}.centre is missing: {why} needs the point the tank turns about"))),
        }
    }
}

impl JsonTankHarmonic {
    fn lower(&self, key: &str, degrees: bool) -> Result<Harmonic> {
        for (name, v) in [("amplitude", self.amplitude), ("period", self.period), ("phase", self.phase)] {
            if !v.is_finite() {
                return Err(config(format!("{key}.{name} = {v} is not a finite number")));
            }
        }
        if self.period <= 0.0 {
            return Err(config(format!("{key}.period = {}; a period is above zero", self.period)));
        }
        Ok(Harmonic {
            amplitude: if degrees { self.amplitude.to_radians() } else { self.amplitude },
            period: self.period,
            phase: self.phase.to_radians(),
        })
    }
}

impl TankMotionSpec {
    /// `constant/tankMotionDict`, the JSONC block in dictionary syntax;
    /// `Ok(None)` without the file.
    pub fn from_case(case_dir: &Path) -> Result<Option<Self>> {
        let p = case_dir.join(TANK_MOTION_DICT);
        if !p.exists() {
            return Ok(None);
        }
        Self::from_dict_text(&slurp(&p)?).map(Some)
    }

    /// The same from the file's text.
    pub fn from_dict_text(text: &str) -> Result<Self> {
        let value = dict_to_json(text)?;
        let stated: JsonTankMotion =
            crate::io::case_json::parse_jsonc_str(&value.to_string(), TANK_MOTION_DICT).map_err(config)?;
        stated.lower(TANK_MOTION_DICT)
    }
}

/// The dictionary as the JSON document of the same shape: a sub-dictionary is
/// an object, `( ... )` a list, a number a number and any other token a
/// string. `FoamDict` flattens a file to one string per entry and does not
/// hold a list of dictionaries, which is what the harmonics are.
fn dict_to_json(text: &str) -> Result<Value> {
    check_ascii_format(text, TANK_MOTION_DICT)?;
    let mut ts = Tokenizer::new(text, TANK_MOTION_DICT);
    ts.skip_header()?;
    let v = dict_body(&mut ts, false)?;
    ts.check_scan_error()?;
    Ok(v)
}

/// Entries up to the closing brace, or to the end of the file.
fn dict_body(ts: &mut Tokenizer, in_block: bool) -> Result<Value> {
    let mut m = serde_json::Map::new();
    loop {
        if ts.done() {
            return if in_block { ts.err("unterminated '{'") } else { Ok(Value::Object(m)) };
        }
        if in_block && ts.is_punct('}') {
            ts.next()?;
            return Ok(Value::Object(m));
        }
        if ts.is_punct(';') {
            ts.next()?;
            continue;
        }
        let key = ts.expect_word()?;
        if key.starts_with(['#', '$']) {
            return Err(config(format!("{TANK_MOTION_DICT}: {key}: directives and variables are not read here")));
        }
        let v = dict_value(ts)?;
        if !v.is_object() {
            ts.expect_punct(';')?;
        }
        if m.insert(key.clone(), v).is_some() {
            return Err(config(format!("{TANK_MOTION_DICT}: {key} is stated twice")));
        }
    }
}

fn dict_value(ts: &mut Tokenizer) -> Result<Value> {
    if ts.is_punct('{') {
        ts.next()?;
        return dict_body(ts, true);
    }
    if ts.is_punct('(') {
        ts.next()?;
        let mut list = Vec::new();
        while !ts.is_punct(')') {
            if ts.done() {
                return ts.err("unterminated '('");
            }
            list.push(dict_value(ts)?);
        }
        ts.next()?;
        return Ok(Value::Array(list));
    }
    if ts.peek_at(0).is_none_or(Tok::is_punct_any) {
        return ts.err("expected a value");
    }
    match ts.next()? {
        Some(Tok::Num(v)) => serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| config(format!("{TANK_MOTION_DICT}: {v} is not a finite number"))),
        Some(t) => Ok(Value::String(t.to_string())),
        None => ts.err("expected a value"),
    }
}

// ==========================================================================
//  The coordinates in time
// ==========================================================================

/// The six coordinates at one time with their first two derivatives, in the
/// order of [`DOF_NAMES`]: m and radians.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Pose {
    pub q: [f64; 6],
    pub dq: [f64; 6],
    pub ddq: [f64; 6],
}

/// A natural cubic spline: `y'' = 0` at both ends.
#[derive(Debug, Clone, PartialEq)]
struct Spline {
    y: Vec<f64>,
    /// `y''` at the knots.
    m: Vec<f64>,
}

impl Spline {
    /// The knots' second derivatives `m` from the continuity of `y'`,
    /// `h_{i-1} m_{i-1} + 2 (h_{i-1} + h_i) m_i + h_i m_{i+1} = 6 (d_i - d_{i-1})`,
    /// `d_i` the slope of the chord; a diagonally dominant tridiagonal system.
    fn new(t: &[f64], y: Vec<f64>) -> Self {
        let n = t.len();
        let mut m = vec![0.0; n];
        let mut up = vec![0.0; n];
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
        Self { y, m }
    }

    /// `y`, `y'`, `y''` in the interval `[t_i, t_{i+1}]`.
    fn at(&self, t: &[f64], i: usize, x: f64) -> (f64, f64, f64) {
        let h = t[i + 1] - t[i];
        let (a, b) = ((t[i + 1] - x) / h, (x - t[i]) / h);
        let (m0, m1) = (self.m[i], self.m[i + 1]);
        (
            a * self.y[i] + b * self.y[i + 1] + ((a * a * a - a) * m0 + (b * b * b - b) * m1) * h * h / 6.0,
            (self.y[i + 1] - self.y[i]) / h + ((3.0 * b * b - 1.0) * m1 - (3.0 * a * a - 1.0) * m0) * h / 6.0,
            a * m0 + b * m1,
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Path6 {
    Harmonics { ramp_time: f64, dofs: [Vec<Harmonic>; 6] },
    Table { path: String, t: Vec<f64>, columns: Vec<Spline> },
}

/// A tank's motion, ready to evaluate.
#[derive(Debug, Clone, PartialEq)]
pub struct TankMotion {
    centre: DVec3,
    path: Path6,
}

impl TankMotion {
    /// `spec` with its table read; `dir` is the directory of the file that
    /// names the table.
    pub fn new(spec: &TankMotionSpec, dir: &Path) -> Result<Self> {
        let path = match &spec.source {
            MotionSource::Harmonics { ramp_time, dofs } => {
                Path6::Harmonics { ramp_time: *ramp_time, dofs: dofs.clone() }
            }
            MotionSource::Table { path } => {
                let p = dir.join(path);
                let text = std::fs::read_to_string(&p).path(&p)?;
                read_table(&text, &p.display().to_string())?
            }
        };
        Ok(Self { centre: spec.centre, path })
    }

    pub fn centre(&self) -> DVec3 {
        self.centre
    }

    /// Whether coordinate `i` of [`DOF_NAMES`] ever leaves zero.
    pub fn moves(&self, i: usize) -> bool {
        match &self.path {
            Path6::Harmonics { dofs, .. } => dofs[i].iter().any(|h| h.amplitude != 0.0),
            Path6::Table { columns, .. } => columns[i].y.iter().any(|v| *v != 0.0),
        }
    }

    pub fn rotates(&self) -> bool {
        (3..6).any(|i| self.moves(i))
    }

    /// The coordinates and their analytic derivatives at `t`.
    pub fn pose(&self, t: f64) -> Pose {
        let mut p = Pose::default();
        for i in 0..6 {
            (p.q[i], p.dq[i], p.ddq[i]) = match &self.path {
                Path6::Harmonics { ramp_time, dofs } => harmonics(&dofs[i], *ramp_time, t),
                Path6::Table { t: knots, columns, .. } => {
                    let k = knots.partition_point(|x| *x <= t).clamp(1, knots.len() - 1) - 1;
                    columns[i].at(knots, k, t)
                }
            };
        }
        p
    }

    /// The frame at `t` under the inertial gravity `g`.
    pub fn frame(&self, t: f64, g: DVec3) -> FrameState {
        FrameState::new(&self.pose(t), g, self.centre)
    }

    /// Refuse a run that would leave the table, before its first step.
    pub fn check_times(&self, start: f64, end: f64) -> Result<()> {
        let Path6::Table { path, t, .. } = &self.path else { return Ok(()) };
        let (first, last) = (t[0], t[t.len() - 1]);
        // endTime reaches here through the build's `Scalar`.
        let slack = 1e-6 * (last - first);
        if start < first - slack || end > last + slack {
            return Err(config(format!(
                "{path} covers {first} s to {last} s, and the run goes from {start} s to endTime {end} s; a table is \
                 not extrapolated"
            )));
        }
        Ok(())
    }
}

/// `ramp(t) sum_i A_i sin(2 pi t/T_i + phase_i)` and its derivatives by the
/// product rule.
fn harmonics(list: &[Harmonic], ramp_time: f64, t: f64) -> (f64, f64, f64) {
    let (mut q, mut dq, mut ddq) = (0.0, 0.0, 0.0);
    for h in list {
        let w = 2.0 * std::f64::consts::PI / h.period;
        let (s, c) = (w * t + h.phase).sin_cos();
        q += h.amplitude * s;
        dq += h.amplitude * w * c;
        ddq -= h.amplitude * w * w * s;
    }
    let (r, dr, ddr) = ramp(ramp_time, t);
    (r * q, dr * q + r * dq, ddr * q + 2.0 * dr * dq + r * ddq)
}

/// `s^3 (10 - 15 s + 6 s^2)`, `s = t/rampTime`: C2 at both ends.
fn ramp(ramp_time: f64, t: f64) -> (f64, f64, f64) {
    if ramp_time <= 0.0 || t >= ramp_time {
        return (1.0, 0.0, 0.0);
    }
    if t <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let s = t / ramp_time;
    let q = s * (1.0 - s);
    (
        s * s * s * (10.0 + s * (6.0 * s - 15.0)),
        30.0 * q * q / ramp_time,
        60.0 * q * (1.0 - 2.0 * s) / (ramp_time * ramp_time),
    )
}

/// Rows `t tx ty tz rx ry rz`, comma or white space, `#` comments.
fn read_table(text: &str, name: &str) -> Result<Path6> {
    let mut t: Vec<f64> = Vec::new();
    let mut y: [Vec<f64>; 6] = Default::default();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("");
        let words: Vec<&str> = line.split([',', ' ', '\t', '\r']).filter(|w| !w.is_empty()).collect();
        if words.is_empty() {
            continue;
        }
        let at = || format!("{name} line {}", n + 1);
        if words.len() != 7 {
            return Err(config(format!("{}: {} numbers; a row is t tx ty tz rx ry rz", at(), words.len())));
        }
        let mut v = [0.0; 7];
        for (x, w) in v.iter_mut().zip(&words) {
            *x = w
                .parse()
                .ok()
                .filter(|x: &f64| x.is_finite())
                .ok_or_else(|| config(format!("{}: \"{w}\" is not a finite number", at())))?;
        }
        if t.last().is_some_and(|last| v[0] <= *last) {
            return Err(config(format!("{}: t = {} does not come after the row before it", at(), v[0])));
        }
        t.push(v[0]);
        for i in 0..6 {
            y[i].push(if i < 3 { v[i + 1] } else { v[i + 1].to_radians() });
        }
    }
    if t.len() < 4 {
        return Err(config(format!("{name}: {} rows; a cubic spline takes at least 4", t.len())));
    }
    let columns = y.into_iter().map(|y| Spline::new(&t, y)).collect();
    Ok(Path6::Table { path: name.to_string(), t, columns })
}

// ==========================================================================
//  The frame
// ==========================================================================

/// What the flow solver takes of a moving tank (SPEC-LIT 20.14): the frame's
/// kinematics at one time, in TANK components.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameState {
    /// `R^T (g - s'')`, m/s^2; it replaces `constant/g` in every force.
    pub g_eff: DVec3,
    /// The angular velocity `vee(R^T R')`, rad/s.
    pub omega: DVec3,
    /// `d omega/dt`, rad/s^2.
    pub omega_dot: DVec3,
    /// The rotation centre, m, in the coordinates the mesh stores.
    pub centre: DVec3,
}

impl FrameState {
    /// `Rx^T Ry^T Rz^T (g - s'')`, and `W = Rx^T Ry^T ez tz' + Rx^T ey ty' +
    /// ex tx'` with its time derivative, written out.
    pub fn new(p: &Pose, g: DVec3, centre: DVec3) -> Self {
        let (sa, ca) = p.q[3].sin_cos();
        let (sb, cb) = p.q[4].sin_cos();
        let (sc, cc) = p.q[5].sin_cos();
        let v = g - DVec3::new(p.ddq[0], p.ddq[1], p.ddq[2]);
        let v = DVec3::new(cc * v.x + sc * v.y, cc * v.y - sc * v.x, v.z);
        let v = DVec3::new(cb * v.x - sb * v.z, v.y, cb * v.z + sb * v.x);
        let g_eff = DVec3::new(v.x, ca * v.y + sa * v.z, ca * v.z - sa * v.y);

        let [_, _, _, da, db, dc] = p.dq;
        let [_, _, _, dda, ddb, ddc] = p.ddq;
        let ey = DVec3::new(0.0, ca, -sa);
        let ez = DVec3::new(-sb, sa * cb, ca * cb);
        let ey_dot = DVec3::new(0.0, -sa * da, -ca * da);
        let ez_dot = DVec3::new(-cb * db, ca * cb * da - sa * sb * db, -sa * cb * da - ca * sb * db);
        Self {
            g_eff,
            omega: ez * dc + ey * db + DVec3::new(da, 0.0, 0.0),
            omega_dot: ez * ddc + ey * ddb + DVec3::new(dda, 0.0, 0.0) + ez_dot * dc + ey_dot * db,
            centre,
        }
    }

    /// Whether the rotating-frame force is anything but zero.
    pub fn turns(&self) -> bool {
        self.omega != DVec3::ZERO || self.omega_dot != DVec3::ZERO
    }
}

impl TankMotion {
    /// Refuse what the mesh cannot carry: a motion out of the plane of an
    /// `empty` pair, a rotation (or a push along the couple) of a cyclic one,
    /// and anything but a translation along the axis of a wedge.
    pub fn check_mesh(&self, hm: &HostMesh) -> Result<()> {
        for p in &hm.patches {
            // Which axes the patch's normals have a component along.
            let mut along = [false; 3];
            for f in p.start..p.start + p.size {
                let n = hm.b_sf[f] / hm.b_mag_sf[f].max(crate::Scalar::MIN_POSITIVE);
                for (i, a) in along.iter_mut().enumerate() {
                    *a |= n.component(i).abs() > 1e-4;
                }
            }
            for i in (0..6).filter(|i| self.moves(*i)) {
                let (axis, turns) = (i % 3, i >= 3);
                let why = match p.kind {
                    PatchKind::Empty if !turns && along[axis] => "it leaves the plane of a 2-D case",
                    PatchKind::Empty if turns && (0..3).any(|k| k != axis && along[k]) => {
                        "it turns the plane of a 2-D case out of itself"
                    }
                    PatchKind::Cyclic if turns => "the rotating-frame force is not periodic",
                    PatchKind::Cyclic if along[axis] => "p_rgh = p - rho g_eff . x is not periodic along the couple",
                    PatchKind::Wedge if turns || !wedge_axis(hm, axis) => {
                        "a wedge is one sector of an axisymmetric flow, which only a push along its axis keeps"
                    }
                    _ => continue,
                };
                return Err(config(format!(
                    "tank motion {} on a mesh whose patch {} is {}: {why}",
                    DOF_NAMES[i], p.name, p.type_name
                )));
            }
        }
        Ok(())
    }

    /// The start-up line.
    pub fn describe(&self) -> String {
        let moving: Vec<&str> = (0..6).filter(|i| self.moves(*i)).map(|i| DOF_NAMES[i]).collect();
        let how = match &self.path {
            Path6::Harmonics { ramp_time, .. } => format!("harmonics, rampTime {ramp_time} s"),
            Path6::Table { path, t, .. } => {
                format!("natural cubic splines through the {} rows of {path}, {} s to {} s", t.len(), t[0], t[t.len() - 1])
            }
        };
        format!(
            "tank motion (SPEC-LIT 20.14): {}; {how}; centre ({} {} {}). The mesh is fixed to the tank: U is relative \
             to it, g is replaced by g_eff(t), and the fields are in tank coordinates",
            if moving.is_empty() { "none".to_string() } else { moving.join(", ") },
            self.centre.x,
            self.centre.y,
            self.centre.z
        )
    }
}

/// Whether the wedge's axis is mesh axis `i`.
fn wedge_axis(hm: &HostMesh, i: usize) -> bool {
    hm.wedge.as_ref().is_some_and(|w| w.axis.component(i).abs() > 1.0 - 1e-6)
}

// ==========================================================================
//  Tests (SPEC-LIT 20.14): host only, both builds
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::case_json::parse_jsonc_str;

    const JSON: &str = r#"{
        "centre": [0.5, 0.1, 0.25], "rampTime": 1.5,
        "translation": { "x": [ { "amplitude": 0.01, "period": 1.2, "phase": 30 }, { "amplitude": -0.004, "period": 0.7 } ],
                         "y": [ { "amplitude": 0.02, "period": 2.1 } ], "z": [ { "amplitude": 0.03, "period": 0.9, "phase": 90 } ] },
        "rotation": { "x": [ { "amplitude": 11, "period": 1.7, "phase": 20 } ], "y": [ { "amplitude": 8, "period": 2.3 } ],
                      "z": [ { "amplitude": 3, "period": 1.1, "phase": -40 }, { "amplitude": 25, "period": 6 } ] }
    }"#;

    const DICT: &str = "FoamFile { format ascii; class dictionary; object tankMotionDict; }\n\
        // the JSONC block, in dictionary syntax\n\
        centre (0.5 0.1 0.25);\nrampTime 1.5;\n\
        translation\n{\n    x ( { amplitude 0.01; period 1.2; phase 30; } { amplitude -0.004; period 0.7; } );\n    \
        y ( { amplitude 0.02; period 2.1; } );\n    z ( { amplitude 0.03; period 0.9; phase 90; } );\n}\n\
        rotation\n{\n    x ( { amplitude 11; period 1.7; phase 20; } );\n    y ( { amplitude 8; period 2.3; } );\n    \
        z ( { amplitude 3; period 1.1; phase -40; } { amplitude 25; period 6; } );\n}\n";

    fn json_spec(text: &str) -> Result<TankMotionSpec> {
        parse_jsonc_str::<JsonTankMotion>(text, "test")?.lower("vof.motion")
    }

    fn motion(text: &str) -> TankMotion {
        TankMotion::new(&json_spec(text).expect("lowers"), Path::new(".")).expect("builds")
    }

    /// `R = Rz Ry Rx`, written as the product of the three matrices.
    fn rotation(q: &[f64; 6]) -> [[f64; 3]; 3] {
        let (sa, ca) = q[3].sin_cos();
        let (sb, cb) = q[4].sin_cos();
        let (sc, cc) = q[5].sin_cos();
        let rx = [[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]];
        let ry = [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]];
        let rz = [[cc, -sc, 0.0], [sc, cc, 0.0], [0.0, 0.0, 1.0]];
        mul(&rz, &mul(&ry, &rx))
    }

    fn mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
    }

    fn transpose(a: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
    }

    /// The largest relative error over the row, on the scale of the row's own
    /// largest value over the run.
    fn off(what: &str, got: &[f64], want: &[f64], tol: f64) {
        let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let d = got.iter().zip(want).fold(0.0f64, |m, (a, b)| m.max((a - b).abs())) / scale;
        println!("[20.14] M1 {what}: {d:.3e} (tol {tol:.0e})");
        assert!(scale > 0.0 && d <= tol, "{what}: {d:e} > {tol:e} (scale {scale:e})");
    }

    /// q', q'' and W, W' of `m` against fourth-order central differences of
    /// q, q' and R, W, at `n` times inside `[t0, t1]`.
    fn derivatives(name: &str, m: &TankMotion, t0: f64, t1: f64, n: usize, h: f64) {
        let diff = |f: &dyn Fn(f64) -> f64, t: f64| {
            (8.0 * (f(t + h) - f(t - h)) - (f(t + 2.0 * h) - f(t - 2.0 * h))) / (12.0 * h)
        };
        let times: Vec<f64> = (0..n).map(|i| t0 + (t1 - t0) * (i as f64 + 0.37) / n as f64).collect();
        for (i, dof) in DOF_NAMES.iter().enumerate() {
            let of = |f: &dyn Fn(f64) -> f64| times.iter().map(|t| f(*t)).collect::<Vec<f64>>();
            let dq = of(&|t| diff(&|s| m.pose(s).q[i], t));
            let ddq = of(&|t| diff(&|s| m.pose(s).dq[i], t));
            off(&format!("{name} {dof} q'"), &of(&|t| m.pose(t).dq[i]), &dq, 1e-6);
            off(&format!("{name} {dof} q''"), &of(&|t| m.pose(t).ddq[i]), &ddq, 1e-6);
        }
        let frame = |t: f64| m.frame(t, DVec3::new(0.3, -9.81, 0.2));
        let (mut w, mut w_fd, mut dw, mut dw_fd) = (vec![], vec![], vec![], vec![]);
        for &t in &times {
            let f = frame(t);
            let r_dot: [[f64; 3]; 3] =
                std::array::from_fn(|i| std::array::from_fn(|j| diff(&|s| rotation(&m.pose(s).q)[i][j], t)));
            let o = mul(&transpose(&rotation(&m.pose(t).q)), &r_dot);
            w.extend([f.omega.x, f.omega.y, f.omega.z]);
            w_fd.extend([0.5 * (o[2][1] - o[1][2]), 0.5 * (o[0][2] - o[2][0]), 0.5 * (o[1][0] - o[0][1])]);
            dw.extend([f.omega_dot.x, f.omega_dot.y, f.omega_dot.z]);
            dw_fd.extend((0..3).map(|k| diff(&|s| frame(s).omega.component(k), t)));
        }
        off(&format!("{name} W against vee(R^T R')"), &w, &w_fd, 1e-6);
        off(&format!("{name} W'"), &dw, &dw_fd, 1e-6);
    }

    /// M1: the derivatives of the harmonics, of the ramp and of the spline,
    /// the frame built from them, and a tabulated sine.
    #[test]
    fn the_motion_and_its_derivatives_are_consistent() {
        let m = motion(JSON);
        derivatives("harmonics", &m, 1.6, 4.0, 40, 1e-3);
        derivatives("ramp", &m, 0.05, 1.4, 40, 1e-3);
        for end in [0.0, 1.5] {
            let (a, b) = (m.pose(end - 1e-9), m.pose(end + 1e-9));
            for i in 0..6 {
                let jump = (a.ddq[i] - b.ddq[i]).abs();
                assert!(jump < 1e-5, "{} jumps by {jump:e} across the ramp's end {end}", DOF_NAMES[i]);
            }
        }

        // A tabulated sine, 200 points to the period, over three periods.
        let (period, w) = (1.3, 2.0 * std::f64::consts::PI / 1.3);
        let amp = [0.02, -0.01, 0.03, 9.0, 5.0, -4.0];
        let rows: String = (0..=600)
            .map(|k| {
                let t = k as f64 * period / 200.0;
                let v: Vec<String> = amp.iter().map(|a| format!("{}", a * (w * t).sin())).collect();
                format!("{t}, {}\n", v.join(" "))
            })
            .collect();
        let table = read_table(&format!("# t tx ty tz rx ry rz\n\n{rows}"), "sine.csv").expect("reads");
        let m = TankMotion { centre: DVec3::ZERO, path: table };
        // Inside one interval of the spline at a time, where it is a cubic.
        let step = period / 200.0;
        let (mut got, mut want) = (Vec::new(), Vec::new());
        for k in 100..500 {
            let t = (k as f64 + 0.5) * step;
            let (d1, d2) = (0.2 * step, m.pose(t));
            let (lo, hi) = (m.pose(t - d1), m.pose(t + d1));
            for i in 0..6 {
                let fd = (hi.dq[i] - lo.dq[i]) / (2.0 * d1);
                let scale = amp[i].abs() * w * w * if i < 3 { 1.0 } else { 1f64.to_radians() };
                assert!((fd - d2.ddq[i]).abs() < 1e-6 * scale, "{} q'' at {t}: {fd} {}", DOF_NAMES[i], d2.ddq[i]);
            }
            got.push(d2.ddq[0]);
            want.push(-amp[0] * w * w * (w * t).sin());
        }
        off("the spline's q'' against the sine's", &got, &want, 1e-2);
        let quiet = TankMotion { centre: DVec3::ZERO, path: m.path.clone() };
        derivatives_inside("spline", &quiet, step);

        // The frame: g_eff = R^T (g - s''), by the matrices.
        let m = motion(JSON);
        for t in [0.3, 2.2, 5.1] {
            let (p, g) = (m.pose(t), DVec3::new(0.3, -9.81, 0.2));
            let r = transpose(&rotation(&p.q));
            let v = [g.x - p.ddq[0], g.y - p.ddq[1], g.z - p.ddq[2]];
            let f = m.frame(t, g).g_eff;
            for i in 0..3 {
                let want: f64 = (0..3).map(|k| r[i][k] * v[k]).sum();
                assert!((f.component(i) - want).abs() < 1e-13 * 10.0, "g_eff {i} at {t}: {} {want}", f.component(i));
            }
        }
        assert!(m.rotates() && (0..6).all(|i| m.moves(i)));
    }

    /// q' of the spline against differences of q, each stencil inside one
    /// interval.
    fn derivatives_inside(name: &str, m: &TankMotion, step: f64) {
        for (i, dof) in DOF_NAMES.iter().enumerate() {
            let (mut got, mut want) = (Vec::new(), Vec::new());
            for k in 100..500 {
                let (t, h) = ((k as f64 + 0.5) * step, 0.2 * step);
                let q = |s: f64| m.pose(s).q[i];
                got.push(m.pose(t).dq[i]);
                want.push((8.0 * (q(t + h) - q(t - h)) - (q(t + 2.0 * h) - q(t - 2.0 * h))) / (12.0 * h));
            }
            off(&format!("{name} {dof} q'"), &got, &want, 1e-6);
        }
    }

    /// M2: both spellings lower to equal structs, and everything 20.14
    /// refuses is refused by its name.
    #[test]
    fn the_motion_entries_are_read_and_refused_by_name() {
        let j = json_spec(JSON).expect("the JSONC block");
        let d = TankMotionSpec::from_dict_text(DICT).expect("the dictionary");
        assert_eq!(j, d, "the two routes differ");
        assert_eq!(j.centre, DVec3::new(0.5, 0.1, 0.25));
        let MotionSource::Harmonics { ramp_time, dofs } = &j.source else { panic!("harmonics") };
        assert_eq!((*ramp_time, dofs[0].len(), dofs[5].len()), (1.5, 2, 2));
        assert_eq!(dofs[5][1], Harmonic { amplitude: 25f64.to_radians(), period: 6.0, phase: 0.0 });
        let t = TankMotionSpec::from_dict_text("centre (0 0 0); table \"motion.csv\";").expect("a table");
        assert_eq!(t, json_spec(r#"{ "centre": [0, 0, 0], "table": "motion.csv" }"#).expect("a table"));

        let rot = "rotation { z ( { amplitude 3; period 6; } ); }";
        let rot_j = r#""rotation": { "z": [ { "amplitude": 3, "period": 6 } ] }"#;
        // (the dictionary, the same JSONC, what the refusal names)
        let rows: Vec<(String, String, Vec<&str>)> = vec![
            (
                format!("centre (0 0 0); rampTim 1; {rot}"),
                format!(r#"{{ "centre": [0, 0, 0], "rampTim": 1, {rot_j} }}"#),
                vec!["rampTim"],
            ),
            (
                "translation { x ( { amplitude 1; period 2; phas 3; } ); }".into(),
                r#"{ "translation": { "x": [ { "amplitude": 1, "period": 2, "phas": 3 } ] } }"#.into(),
                vec!["phas", "translation.x[0]"],
            ),
            (
                "translation { u ( { amplitude 1; period 2; } ); }".into(),
                r#"{ "translation": { "u": [ { "amplitude": 1, "period": 2 } ] } }"#.into(),
                vec!["u", "translation"],
            ),
            (
                "translation { x ( { amplitude 1; period 0; } ); }".into(),
                r#"{ "translation": { "x": [ { "amplitude": 1, "period": 0 } ] } }"#.into(),
                vec!["translation.x[0].period = 0"],
            ),
            (
                "translation { y ( { amplitude 1; period -2; } ); }".into(),
                r#"{ "translation": { "y": [ { "amplitude": 1, "period": -2 } ] } }"#.into(),
                vec!["translation.y[0].period = -2"],
            ),
            (
                format!("centre (0 0 0); rampTime -1; {rot}"),
                format!(r#"{{ "centre": [0, 0, 0], "rampTime": -1, {rot_j} }}"#),
                vec!["rampTime = -1"],
            ),
            (
                format!("centre (0 0 0); table m.csv; {rot}"),
                format!(r#"{{ "centre": [0, 0, 0], "table": "m.csv", {rot_j} }}"#),
                vec![".table", ".rotation"],
            ),
            (
                "centre (0 0 0); table m.csv; rampTime 1;".into(),
                r#"{ "centre": [0, 0, 0], "table": "m.csv", "rampTime": 1 }"#.into(),
                vec![".rampTime", ".table"],
            ),
            ("centre (0 0 0);".into(), r#"{ "centre": [0, 0, 0] }"#.into(), vec!["no motion", ".table"]),
            ("translation { }".into(), r#"{ "translation": {} }"#.into(), vec!["no motion"]),
            (rot.into(), format!("{{ {rot_j} }}"), vec![".centre is missing", "a rotation"]),
            ("table m.csv;".into(), r#"{ "table": "m.csv" }"#.into(), vec![".centre is missing", "a table"]),
        ];
        for (dict, json, wanted) in &rows {
            for (route, got) in [("dictionary", TankMotionSpec::from_dict_text(dict)), ("JSONC", json_spec(json))] {
                let e = got.err().unwrap_or_else(|| panic!("{route}: {dict} was accepted")).to_string();
                for w in wanted {
                    assert!(e.contains(w), "{route}: {dict}: {e} does not name {w}");
                }
            }
        }
        for text in ["translation { x ( { amplitude 1e999; period 2; } ); }", "#include \"x\"", "rampTime 1; rampTime 2;"] {
            let e = TankMotionSpec::from_dict_text(text).err().unwrap_or_else(|| panic!("{text} was accepted"));
            assert!(e.to_string().contains("tankMotionDict"), "{text}: {e}");
        }
        assert!(json_spec(r#"{ "translation": { "x": [ { "amplitude": 1e999, "period": 2 } ] } }"#).is_err());
        let bad = |f: &dyn Fn(&mut JsonTankMotion)| {
            let mut m: JsonTankMotion = parse_jsonc_str(JSON, "test").expect("reads");
            f(&mut m);
            m.lower("vof.motion").expect_err("a non-finite number").to_string()
        };
        assert!(bad(&|m| m.centre = Some([0.0, f64::NAN, 0.0])).contains("vof.motion.centre"));
        assert!(bad(&|m| m.ramp_time = Some(f64::INFINITY)).contains("vof.motion.rampTime"));
        let e = bad(&|m| m.rotation.as_mut().expect("stated").x[0].phase = f64::NAN);
        assert!(e.contains("vof.motion.rotation.x[0].phase") && e.contains("SPEC-LIT 20.14"), "{e}");
    }

    /// M2: the table's own refusals and its range.
    #[test]
    fn a_motion_table_is_read_and_refused_by_line() {
        let good = "# t tx ty tz rx ry rz\n0 0 0 0 0 0 0\n1, 0.1, 0, 0, 0, 0, 90  # a comment\n2 0.2 0 0 0 0 0\n\n3 0 0 0 0 0 0\n";
        let path = read_table(good, "motion.csv").expect("reads");
        let m = TankMotion { centre: DVec3::ZERO, path };
        assert_eq!([0, 1, 2, 3, 4, 5].map(|i| m.moves(i)), [true, false, false, false, false, true]);
        assert!((m.pose(1.0).q[5] - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
        assert!((m.pose(2.0).q[0] - 0.2).abs() < 1e-15);
        assert!(m.check_times(0.0, 3.0).is_ok() && m.check_times(0.0, 3.0000001).is_ok());
        let e = m.check_times(0.0, 3.5).expect_err("past the table").to_string();
        for w in ["motion.csv", "0 s to 3 s", "endTime 3.5"] {
            assert!(e.contains(w), "{e} does not name {w}");
        }
        for (text, wanted) in [
            (good.replace("2 0.2", "1 0.2"), vec!["line 4", "t = 1"]),
            (good.replace("2 0.2 ", "2 "), vec!["line 4", "6 numbers"]),
            (good.replace("0.2", "abc"), vec!["line 4", "abc"]),
            (good.replace("0.2", "inf"), vec!["line 4", "inf"]),
            (good.replace("3 0 0 0 0 0 0\n", ""), vec!["3 rows", "at least 4"]),
        ] {
            let e = read_table(&text, "motion.csv").expect_err("refused").to_string();
            for w in wanted {
                assert!(e.contains(w), "{e} does not name {w}");
            }
        }
        let spec = json_spec(r#"{ "centre": [0, 0, 0], "table": "no-such-table.csv" }"#).expect("lowers");
        let e = TankMotion::new(&spec, &std::env::temp_dir()).expect_err("no file").to_string();
        assert!(e.contains("no-such-table.csv"), "{e}");
    }

    /// M2: what a 2-D plane, a cyclic couple and a wedge cannot carry.
    #[test]
    fn a_motion_the_mesh_cannot_carry_is_refused_by_name() {
        use crate::vof_thinc::fixtures::blocked;
        let of = |group: &str, axis: &str| {
            motion(&format!(
                r#"{{ "centre": [0, 0, 0], "{group}": {{ "{axis}": [ {{ "amplitude": 1, "period": 1 }} ] }} }}"#
            ))
        };
        let (_, flat) = blocked([4, 4, 1], 0.25, ["wall", "wall", "wall", "patch", "empty", "empty"]);
        for (group, axis, runs) in [
            ("translation", "x", true),
            ("translation", "y", true),
            ("translation", "z", false),
            ("rotation", "x", false),
            ("rotation", "y", false),
            ("rotation", "z", true),
        ] {
            match of(group, axis).check_mesh(&flat) {
                Ok(()) => assert!(runs, "{group}.{axis} ran on a 2-D mesh"),
                Err(e) => {
                    let e = e.to_string();
                    assert!(!runs, "{e}");
                    assert!(e.contains(&format!("{group}.{axis}")) && e.contains("front") && e.contains("empty"), "{e}");
                }
            }
        }
        let (_, mut ring) = blocked([4, 4, 4], 0.25, ["wall"; 6]);
        assert!(of("rotation", "x").check_mesh(&ring).is_ok());
        for p in &mut ring.patches[..2] {
            (p.kind, p.type_name) = (PatchKind::Cyclic, "cyclic".into());
        }
        let e = of("rotation", "x").check_mesh(&ring).expect_err("cyclic").to_string();
        assert!(e.contains("rotation.x") && e.contains("cyclic") && e.contains("left"), "{e}");
        assert!(of("translation", "x").check_mesh(&ring).is_err(), "a push along the couple");
        assert!(of("translation", "y").check_mesh(&ring).is_ok());
    }
}
