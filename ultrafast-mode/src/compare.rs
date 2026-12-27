// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! What two histories of one case have in common: `tankHistory.csv` read with
//! an eye for damage, and the difference of every quantity over time. What the
//! figures mean is in THEORY.md 11.

use std::path::Path;

use crate::{fail, Error, Result};

/// The share of a quantity's own size past which two runs have parted.
pub const PARTED: f64 = 0.05;
/// The histories are read at this many equal intervals of the common time.
pub const SAMPLES: usize = 4000;
/// The mean rate of evaporation is taken over this many equal parts of it.
pub const PARTS: usize = 20;
/// How far the centroids at the start, over the excursion, and the volumes, over
/// the volume, may lie apart in runs of one case; and where the second run has a
/// case and a mesh of its own, which cuts the tank and the first surface in
/// another way.
pub const ALIKE: [f64; 2] = [0.01, 1e-3];
pub const ALIKE_OWN_CASE: [f64; 2] = [0.02, 5e-3];
/// Liquid gone, of what the tank began with, that counts as a spill.
pub const SPILL: f64 = 1e-3;

/// A history file, by column.
#[derive(Debug, Clone)]
pub struct Table {
    names: Vec<String>,
    rows: Vec<Vec<f64>>,
    /// Why the rest of the file was not read, if it was not.
    pub damage: Option<String>,
}

impl Table {
    pub fn read(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Self::parse(&String::from_utf8_lossy(&bytes)).map_err(|e| Error(format!("{}: {e}", path.display())))
    }

    /// Reads up to the first row that is not whole. A last line without its
    /// line end is not: a number cut short still reads as a number.
    pub fn parse(text: &str) -> Result<Self> {
        let mut lines = text.split_inclusive('\n');
        let head = lines.next().unwrap_or("").trim_end();
        let names: Vec<String> = head.split(',').map(|w| w.trim().to_string()).collect();
        if names[0] != "t" {
            return fail("not a tank history: its first column is not t");
        }
        let (mut rows, mut damage): (Vec<Vec<f64>>, _) = (Vec::new(), None);
        for (n, line) in lines.enumerate() {
            let words: Vec<&str> = line.trim_end().split(',').collect();
            let v: Vec<f64> = words.iter().map(|w| w.trim().parse().unwrap_or(f64::NAN)).collect();
            // An empty field is a figure that does not exist in that row.
            let read = |(v, w): (&f64, &&str)| v.is_finite() || w.is_empty();
            let why = if !line.ends_with('\n') {
                "is cut short"
            } else if words.len() != names.len() {
                "has another number of columns than the header"
            } else if !v[0].is_finite() || !v.iter().zip(&words).all(read) {
                "holds something that is not a number"
            } else if rows.last().is_some_and(|r| v[0] <= r[0]) {
                "goes back in time"
            } else {
                rows.push(v);
                continue;
            };
            damage = Some(format!("line {} {why}", n + 2));
            break;
        }
        if rows.is_empty() {
            return fail(damage.map_or("no rows".into(), |d| format!("no rows: {d}")));
        }
        Ok(Self { names, rows, damage })
    }

    pub fn end(&self) -> f64 {
        self.rows[self.rows.len() - 1][0]
    }

    pub fn has(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// Column `c` at time `t`, straight between its rows.
    fn at(&self, c: usize, t: f64) -> f64 {
        let i = self.rows.partition_point(|r| r[0] < t).min(self.rows.len() - 1);
        let b = &self.rows[i];
        if i == 0 || b[0] <= t {
            return b[c];
        }
        let a = &self.rows[i - 1];
        a[c] + (t - a[0]) / (b[0] - a[0]) * (b[c] - a[c])
    }

    /// First time up to `until` that a column is above zero.
    pub fn starts(&self, name: &str, until: f64) -> Option<f64> {
        let c = self.has(name)?;
        self.rows.iter().take_while(|r| r[0] <= until * (1.0 + 1e-6)).find(|r| r[c] > 0.0).map(|r| r[0])
    }

    /// For how long up to `until` a column was above zero, s: each row's value
    /// is that of the step that ends there.
    pub fn lasts(&self, name: &str, until: f64) -> f64 {
        let Some(c) = self.has(name) else { return 0.0 };
        self.rows.windows(2).take_while(|r| r[1][0] <= until * (1.0 + 1e-6)).filter(|r| r[1][c] > 0.0).map(|r| r[1][0] - r[0][0]).sum()
    }

    /// From when on waves mixed the layer (THEORY.md 9.10), the mean of time of its
    /// diffusivity over the molecular one up to `until`, and the largest.
    pub fn mixed(&self, until: f64) -> Option<[f64; 3]> {
        let c = self.has("layerMixing")?;
        let rows = || self.rows.windows(2).take_while(|r| r[1][0] <= until * (1.0 + 1e-6)).map(|r| (r[1][0], r[1][0] - r[0][0], r[1][c]));
        let from = rows().find(|r| r.2 > 1.0)?;
        let (sum, time, most) = rows().fold((0.0, 0.0, 0.0f64), |(s, t, m), r| (s + r.1 * r.2, t + r.1, m.max(r.2)));
        Some([from.0, sum / time, most])
    }

    /// First time that more than [`SPILL`] of the liquid is gone, what
    /// evaporated not counted.
    pub fn spills(&self, rho: f64) -> Option<f64> {
        let (v, m) = (self.has("liquidVolume")?, self.has("evaporatedMass"));
        let v0 = self.rows[0][v];
        let gone = |r: &Vec<f64>| v0 - r[v] - m.map_or(0.0, |m| (r[m] - self.rows[0][m]) / rho);
        self.rows.iter().find(|r| gone(r) > SPILL * v0).map(|r| r[0])
    }
}

/// What two runs are compared on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum What {
    Path,
    Axis(usize),
    Volume,
    Area,
    Mass,
    Rate,
    /// Of a closed tank's gas, and what its vent let out.
    Pressure,
    Vented,
}

impl What {
    /// Its name in `verify.csv`.
    pub fn key(self) -> &'static str {
        match self {
            Self::Path => "centroidPath",
            Self::Axis(d) => ["excursionX", "excursionY", "excursionZ"][d],
            Self::Volume => "liquidVolume",
            Self::Area => "interfaceArea",
            Self::Mass => "evaporatedMass",
            Self::Rate => "evaporationRate",
            Self::Pressure => "p0",
            Self::Vented => "ventedMass",
        }
    }
    pub fn unit(self) -> &'static str {
        match self {
            Self::Path | Self::Axis(_) => "m",
            Self::Volume => "m3",
            Self::Area => "m2",
            Self::Mass | Self::Vented => "kg",
            Self::Pressure => "Pa",
            Self::Rate => "kg/s",
        }
    }
}

/// One quantity: the figure of each run, and the difference of the two over
/// time as a share of `scale`.
#[derive(Debug, Clone, Copy)]
pub struct Diff {
    pub what: What,
    /// The first run's and the second's.
    pub value: [f64; 2],
    pub scale: f64,
    pub rms: f64,
    pub largest: f64,
    /// When it first passes [`PARTED`], s.
    pub parted: Option<f64>,
    /// Too small beside the rest of the motion to be judged.
    pub still: bool,
}

/// Why the comparison ends where it does.
#[derive(Debug, Clone, PartialEq)]
pub enum End {
    /// Both runs were compared to the end that was asked for.
    Whole,
    /// Liquid left the tank then, in the first run and in the second.
    Spill([Option<f64>; 2]),
    /// A run stops short of it: which one.
    Short(usize),
}

#[derive(Debug, Clone)]
pub struct Compared {
    pub t: f64,
    pub end: End,
    pub rows: Vec<Diff>,
    /// Quantities only one of the runs has.
    pub missing: Vec<What>,
    /// Columns only one of the files has, by name, those behind `missing` left out.
    pub alone: Vec<String>,
    /// The runs do not begin alike: the centroids' distance at the start over
    /// the excursion, and the difference of the volumes over the volume.
    pub start: Option<[f64; 2]>,
    /// The same two figures, whatever they are.
    pub apart: [f64; 2],
    /// The largest difference of the tank's own motion, m or degrees, where
    /// the two runs were not moved alike.
    pub motion: Option<f64>,
}

/// The difference as `f(t)` makes it, over `scale`, at the times `at`.
fn over_time(what: What, value: [f64; 2], scale: f64, at: impl Iterator<Item = f64>, f: impl Fn(f64) -> f64) -> Diff {
    let (mut sum, mut n, mut largest, mut parted) = (0.0, 0.0, 0.0f64, None);
    for t in at {
        let d = f(t).abs() / scale;
        sum += d * d;
        n += 1.0;
        largest = largest.max(d);
        if d > PARTED && parted.is_none() {
            parted = Some(t);
        }
    }
    Diff { what, value, scale, rms: (sum / n).sqrt(), largest, parted, still: false }
}

/// Run `a` against run `b`, whose sizes are the measure, up to `until` or
/// where a run ends, or liquid leaves a tank with an open side.
pub fn compare(a: &Table, b: &Table, until: f64, rho: f64, open: bool, two_d: bool, alike: [f64; 2]) -> Result<Compared> {
    let runs = [a, b];
    let near = |t: f64| t >= until * (1.0 - 1e-6);
    let mut t = a.end().min(b.end()).min(until);
    let mut end = if near(t) { End::Whole } else { End::Short(usize::from(b.end() < a.end())) };
    if open {
        let gone = runs.map(|r| r.spills(rho));
        // The second run may have been sent no further than the first's spill.
        if let Some(s) = gone.iter().flatten().copied().reduce(f64::min).filter(|s| *s <= t * (1.0 + 1e-6)) {
            (t, end) = (s.min(t), End::Spill(gone.map(|g| g.filter(|g| *g <= until))));
        }
    }
    if t <= 0.0 {
        return fail("the two histories have no time in common");
    }
    let times = || (0..=SAMPLES).map(|i| t * i as f64 / SAMPLES as f64);
    let both = |name: &str| Some([a.has(name)?, b.has(name)?]);
    let mut out = Compared { t, end, rows: Vec::new(), missing: Vec::new(), alone: Vec::new(), start: None, apart: [0.0; 2], motion: None };

    let c = ["cx", "cy", "cz"].map(both);
    let mut off = [0.0; 2];
    if let [Some(x), Some(y), Some(z)] = c {
        let c = [x, y, z];
        let size = |v: [f64; 3]| v.iter().map(|v| v * v).sum::<f64>().sqrt();
        let place = |m: usize, t: f64| c.map(|c| runs[m].at(c[m], t));
        let moved = |m: usize, t: f64| {
            let (p, q) = (place(m, t), place(m, 0.0));
            [p[0] - q[0], p[1] - q[1], p[2] - q[2]]
        };
        let apart = |t: f64| {
            let (p, q) = (place(0, t), place(1, t));
            [p[0] - q[0], p[1] - q[1], p[2] - q[2]]
        };
        let farthest = |m: usize| times().map(|t| size(moved(m, t))).fold(0.0, f64::max);
        let all = [farthest(0), farthest(1)];
        // A tank at rest has no excursion to measure by.
        let scale = all[1].max(1e-9);
        off[0] = size(apart(0.0)) / scale;
        out.rows.push(Diff { still: all[1] < 1e-9, ..over_time(What::Path, all, scale, times(), |t| size(apart(t))) });
        for d in 0..if two_d { 2 } else { 3 } {
            let e = [0, 1].map(|m| times().map(|t| moved(m, t)[d].abs()).fold(0.0, f64::max));
            let still = e[1] < 0.01 * scale;
            let row = over_time(What::Axis(d), e, if still { scale } else { e[1] }, times(), |t| apart(t)[d]);
            out.rows.push(Diff { still, ..row });
        }
    } else {
        out.missing.push(What::Path);
    }

    match both("liquidVolume") {
        Some(c) => {
            let v = |m: usize, t: f64| runs[m].at(c[m], t);
            let v0 = v(1, 0.0);
            off[1] = (v(0, 0.0) - v0).abs() / v0;
            out.rows.push(over_time(What::Volume, [v(0, t), v(1, t)], v0, times(), |t| v(0, t) - v(1, t)));
        }
        None => out.missing.push(What::Volume),
    }
    match both("interfaceArea") {
        Some(c) => {
            let v = |m: usize, t: f64| runs[m].at(c[m], t);
            let mean = [0, 1].map(|m| times().map(|t| v(m, t)).sum::<f64>() / (SAMPLES + 1) as f64);
            out.rows.push(over_time(What::Area, mean, mean[1], times(), |t| v(0, t) - v(1, t)));
        }
        None => out.missing.push(What::Area),
    }
    let masses = [a, b].map(|r| r.has("evaporatedMass"));
    if let [Some(x), Some(y)] = masses {
        let v = |m: usize, t: f64| runs[m].at([x, y][m], t);
        let m = [v(0, t), v(1, t)];
        let still = m[1] == 0.0;
        let scale = if still { 1.0 } else { m[1].abs() };
        out.rows.push(Diff { still, ..over_time(What::Mass, m, scale, times(), |t| v(0, t) - v(1, t)) });
        // The rate of one step is noise; the mass over a part of the time is not.
        let part = t / PARTS as f64;
        let rate = |m: usize, t: f64| (v(m, t) - v(m, t - part)) / part;
        let ends = (1..=PARTS).map(|i| part * i as f64);
        let row = over_time(What::Rate, m.map(|m| m / t), scale / t, ends, |t| rate(0, t) - rate(1, t));
        out.rows.push(Diff { still, ..row });
    } else if masses.iter().any(Option::is_some) {
        out.missing.extend([What::Mass, What::Rate]);
    }

    if let Some(c) = both("p0") {
        let v = |m: usize, t: f64| runs[m].at(c[m], t);
        // By what the pressure changed, not by all of it: that would agree always.
        let change = times().map(|s| (v(1, s) - v(1, 0.0)).abs()).fold(0.0, f64::max);
        let still = change < 1e-6 * v(1, 0.0);
        let scale = if still { v(1, 0.0) } else { change };
        out.rows.push(Diff { still, ..over_time(What::Pressure, [v(0, t), v(1, t)], scale, times(), |t| v(0, t) - v(1, t)) });
    }
    if let Some(c) = both("ventedMass") {
        let v = |m: usize, t: f64| runs[m].at(c[m], t);
        let gone = [v(0, t), v(1, t)];
        if gone != [0.0; 2] {
            let scale = gone[1].max(1e-3 * gone[0]);
            out.rows.push(over_time(What::Vented, gone, scale, times(), |t| v(0, t) - v(1, t)));
        }
    }

    // A figure one side alone writes is named, never taken for a zero.
    let used = ["cx", "cy", "cz", "liquidVolume", "interfaceArea", "evaporatedMass"];
    for (r, other) in [(a, b), (b, a)] {
        let only = r.names.iter().filter(|n| other.has(n).is_none() && !used.contains(&n.as_str()));
        out.alone.extend(only.cloned());
    }

    out.apart = off;
    if off[0] > alike[0] || off[1] > alike[1] {
        out.start = Some(off);
    }
    // The pose each solver writes is the motion it was moved by.
    let pose = ["tx", "ty", "tz", "rx", "ry", "rz"].iter().filter_map(|n| both(n));
    for c in pose {
        let v = |m: usize, t: f64| runs[m].at(c[m], t);
        let (size, off) = times().fold((0.0f64, 0.0f64), |(s, d), t| (s.max(v(1, t).abs()), d.max((v(0, t) - v(1, t)).abs())));
        if off > 0.01 * size + 1e-9 {
            out.motion = Some(out.motion.unwrap_or(0.0).max(off));
        }
    }
    Ok(out)
}
