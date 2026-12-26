// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! A sea as the ship makes the tank feel it (THEORY.md 20): the harmonics of a
//! JONSWAP spectrum with phases drawn from a seed, each times the ship's own
//! response from a table, as rows of a motion table.

use std::f64::consts::TAU;
use std::fmt::Write;
use std::path::Path;

use serde::Deserialize;

use crate::{fail, Error, Result};

const AT: &str = "vof.motion.spectrum";
/// The sea is made of so many harmonics at least.
const LEAST: usize = 64;
/// Rows a shortest period; the step of the run is then a fortieth of it.
const ROWS: f64 = 20.0;
/// Rows beyond the end, where the spline's own end condition may err.
const BEYOND: usize = 8;
/// Rows worked out together.
const BLOCK: usize = 512;
const MOST_ROWS: f64 = 1e6;
/// The share of the wave's energy that may lie outside the ship's table.
const OUTSIDE: f64 = 0.05;
/// Peak periods in a run whose largest value stands for a sea state: ITTC
/// 7.5-02-07-02.1, section 2.13, has 100 encounters as the standard.
pub const PEAKS: f64 = 100.0;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JsonSea {
    #[serde(rename = "Hs")]
    pub hs: f64,
    #[serde(rename = "Tp")]
    pub tp: f64,
    pub gamma: Option<f64>,
    pub heading: f64,
    pub rao: Option<String>,
    /// A number of any kind: a map writes 3 as 3.0.
    pub seed: Option<f64>,
    pub duration: Option<f64>,
}

/// What of the case the sea has to know.
pub struct Site {
    /// The axis that points up and whether the case is a slice.
    pub up: Option<usize>,
    pub two_d: bool,
    pub end: f64,
    /// Of the tank, where its acceleration is told.
    pub middle: [f64; 3],
}

/// Which axis of the case is the ship's length, breadth and height: x lies
/// along it, but in a 2-D case, a slice across the ship.
pub fn ship_axes(up: Option<usize>, two_d: bool) -> Option<[usize; 3]> {
    match up {
        Some(2) => Some([0, 1, 2]),
        Some(1) => Some(if two_d { [2, 0, 1] } else { [0, 2, 1] }),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Wave {
    /// 1/s, m and radians: `amplitude cos(2 pi frequency t + phase)`.
    pub frequency: f64,
    pub amplitude: f64,
    pub phase: f64,
    /// The ship's response a metre of wave, `|RAO| (cos, sin)` of its lead, in
    /// m or degrees: surge, sway, heave, roll, pitch, yaw.
    pub ship: [[f64; 2]; 6],
}

#[derive(Debug, Clone, PartialEq)]
pub struct Sea {
    pub hs: f64,
    pub tp: f64,
    pub gamma: f64,
    pub heading: f64,
    pub seed: u64,
    pub duration: f64,
    pub ramp: f64,
    pub rao: String,
    pub waves: Vec<Wave>,
    /// The share of the wave's energy that no harmonic carries.
    pub outside: f64,
    /// s, the time after which the harmonics come again.
    pub repeat: f64,
    /// The place in the case and the sign of each of the ship's motions; 0 for
    /// one that a slice cannot have.
    pub place: [(usize, f64); 6],
    /// The middle of the tank, and the largest acceleration there until the
    /// run ends, m/s2 without gravity, and when.
    pub middle: [f64; 3],
    pub largest: (f64, f64),
}

/// JONSWAP over its scale, by x = f/fp (THEORY.md 20.1).
pub fn jonswap(x: f64, gamma: f64) -> f64 {
    let s = if x <= 1.0 { 0.07 } else { 0.09 };
    x.powi(-5) * (-1.25 * x.powi(-4)).exp() * gamma.powf((-0.5 * ((x - 1.0) / s).powi(2)).exp())
}

/// Its integral from `a` to `b`, by Simpson's rule on both sides of the peak,
/// where the width changes.
fn energy(a: f64, b: f64, gamma: f64) -> f64 {
    if a < 1.0 && b > 1.0 {
        return energy(a, 1.0, gamma) + energy(1.0, b, gamma);
    }
    let n = 2 * (((b - a) / 0.01).ceil() as usize).max(2);
    let h = (b - a) / n as f64;
    // at the peak itself both widths give the same
    (0..=n).map(|i| jonswap(a + i as f64 * h, gamma) * if i == 0 || i == n { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 }).sum::<f64>() * h / 3.0
}

/// The energy of all of it: nothing lies below 0.3 fp, and the tail is x^-5.
fn whole(gamma: f64) -> f64 {
    energy(0.3, 10.0, gamma) + 0.25e-4
}

/// SplitMix64 (Steele, Lea and Flood 2014): the `n`th number of a seed, 0 to 1.
fn drawn(seed: u64, n: u64) -> f64 {
    let mut z = seed.wrapping_add(n.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// The ship's answer to a metre of wave, by period and heading.
struct Rao {
    periods: Vec<f64>,
    headings: Vec<f64>,
    /// By heading, then period.
    at: Vec<[[f64; 2]; 6]>,
}

impl Rao {
    fn read(text: &str, name: &str) -> Result<Self> {
        let mut rows: Vec<[f64; 14]> = Vec::new();
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("");
            let words: Vec<&str> = line.split([',', ' ', '\t', '\r']).filter(|w| !w.is_empty()).collect();
            if words.is_empty() {
                continue;
            }
            let v: Vec<f64> = words.iter().filter_map(|w| w.parse().ok()).filter(|x: &f64| x.is_finite()).collect();
            let Some(v) = <[f64; 14]>::try_from(v).ok().filter(|_| words.len() == 14) else {
                return fail(format!(
                    "{name} line {}: a row is fourteen finite numbers: period, heading, surge sway heave (m/m), roll pitch yaw (deg/m) and their six phases (deg)", n + 1
                ));
            };
            if v[0] <= 0.0 || v[2..8].iter().any(|a| *a < 0.0) {
                return fail(format!("{name} line {}: a period is above zero and an amplitude not below it; a sign goes into the phase", n + 1));
            }
            if rows.iter().any(|r| r[..2] == v[..2]) {
                return fail(format!("{name} line {}: a second row for {} s at {} degrees", n + 1, v[0], v[1]));
            }
            rows.push(v);
        }
        let sorted = |k: usize| {
            let mut v: Vec<f64> = rows.iter().map(|r| r[k]).collect();
            v.sort_by(f64::total_cmp);
            v.dedup();
            v
        };
        let (periods, headings) = (sorted(0), sorted(1));
        if periods.len() < 2 {
            return fail(format!("{name}: {} periods; the ship's response takes two at least", periods.len()));
        }
        let mut at = Vec::new();
        for b in &headings {
            for t in &periods {
                let Some(r) = rows.iter().find(|r| r[..2] == [*t, *b]) else {
                    return fail(format!("{name}: no row for {t} s at {b} degrees; every heading has every period"));
                };
                at.push(std::array::from_fn(|m| { let (s, c) = r[8 + m].to_radians().sin_cos(); [r[2 + m] * c, r[2 + m] * s] }));
            }
        }
        Ok(Self { periods, headings, at })
    }

    /// Straight between its rows, in the plane of cosine and sine, where a phase
    /// that passes 360 degrees or a response that passes zero makes no jump.
    fn of(&self, period: f64, heading: f64) -> [[f64; 2]; 6] {
        let find = |v: &[f64], x: f64| {
            let i = v.partition_point(|a| *a <= x).clamp(1, v.len().max(2) - 1) - 1;
            (i, if v.len() == 1 { 0.0 } else { ((x - v[i]) / (v[i + 1] - v[i])).clamp(0.0, 1.0) })
        };
        let ((i, a), (j, b)) = (find(&self.periods, period), find(&self.headings, heading));
        let (n, k) = (self.periods.len(), (j + 1).min(self.headings.len() - 1));
        let part = |j: usize, m: usize, c: usize| (1.0 - a) * self.at[j * n + i][m][c] + a * self.at[j * n + i + 1][m][c];
        std::array::from_fn(|m| std::array::from_fn(|c| (1.0 - b) * part(j, m, c) + b * part(k, m, c)))
    }
}

impl JsonSea {
    /// Check and make the harmonics; `dir` holds the ship's table.
    pub fn lower(&self, dir: &Path, ramp: Option<f64>, site: &Site) -> Result<Sea> {
        let gamma = self.gamma.unwrap_or(3.3);
        let duration = self.duration.unwrap_or(site.end);
        for (key, v) in [("Hs", self.hs), ("Tp", self.tp), ("duration", duration)] {
            if !(v.is_finite() && v > 0.0) {
                return fail(format!("{AT}.{key}: {v} is not above zero"));
            }
        }
        if !(1.0..=10.0).contains(&gamma) {
            return fail(format!("{AT}.gamma: {gamma}; it is 3.3 on average, 1 for a sea fully grown, and at most 10 here"));
        }
        let seed = self.seed.unwrap_or(1.0);
        if !(seed >= 0.0 && seed.fract() == 0.0 && seed < 9e15) {
            return fail(format!("{AT}.seed: {seed}; a seed is a whole number, 0 or more"));
        }
        let Some([along, across, up]) = ship_axes(site.up, site.two_d) else {
            return fail(format!("{AT}: needs gravity along -y or -z, to know the ship's axes"));
        };
        let Some(name) = &self.rao else {
            return fail(format!(
                "{AT}.rao: missing. A sea moves a tank through its ship, and no ship is made up here: name a file with the ship's response, \
                 a row for each period and heading (README)"
            ));
        };
        let p = dir.join(name);
        let text = std::fs::read_to_string(&p).map_err(|e| Error(format!("{AT}.rao: {}: {e}", p.display())))?;
        let rao = Rao::read(&text, &p.display().to_string())?;
        let ends = |v: &[f64]| (v[0], v[v.len() - 1]);
        let ((short, long), (from, to)) = (ends(&rao.periods), ends(&rao.headings));
        if !(from..=to).contains(&self.heading) {
            return fail(format!("{AT}.heading: {} degrees; {} has {from} to {to}, and is not extrapolated", self.heading, p.display()));
        }

        // The band of the harmonics, over the peak's frequency.
        let (lo, hi) = ((self.tp / long).max(0.4), (self.tp / short).min(10.0));
        let all = whole(gamma);
        let outside = if lo < hi { (1.0 - energy(lo, hi, gamma) / all).max(0.0) } else { 1.0 };
        if outside > OUTSIDE {
            return fail(format!(
                "{AT}: {:.1} % of the wave's energy lies at periods outside {} ({short} to {long} s), and the ship's answer to it is not known; {} % at most",
                100.0 * outside, p.display(), 100.0 * OUTSIDE
            ));
        }
        let fp = 1.0 / self.tp;
        // Whole multiples of 1/repeat, for a series that comes again no sooner.
        let df = (1.0 / duration).min((hi - lo) * fp / LEAST as f64);
        let (first, last) = ((lo * fp / df).ceil() as u64, (hi * fp / df).floor() as u64);
        if (duration * last as f64 * df * ROWS) > MOST_ROWS {
            return fail(format!("{AT}.duration: {duration} s takes more than {MOST_ROWS} rows; several seeds of a shorter one say as much"));
        }
        let waves = (first..=last).map(|n| {
            // each has the energy nearest to it, the outer two up to the band's ends
            let a = if n == first { lo } else { (n as f64 - 0.5) * df / fp };
            let b = if n == last { hi } else { (n as f64 + 0.5) * df / fp };
            let m0 = self.hs * self.hs / 16.0 * energy(a, b, gamma) / all;
            let frequency = n as f64 * df;
            Wave { frequency, amplitude: (2.0 * m0).sqrt(), phase: TAU * drawn(seed as u64, n), ship: rao.of(1.0 / frequency, self.heading) }
        }).collect();
        // Port is -z where y points up and the bow along x.
        let port = if up == 1 && !site.two_d { -1.0 } else { 1.0 };
        let in_slice = |yes: bool| if site.two_d && !yes { 0.0 } else { 1.0 };
        let place = [
            (along, in_slice(false)), (across, port), (up, 1.0),
            (3 + along, 1.0), (3 + across, port * in_slice(false)), (3 + up, in_slice(false)),
        ];
        Ok(Sea {
            hs: self.hs, tp: self.tp, gamma, heading: self.heading, seed: seed as u64, duration, ramp: ramp.unwrap_or(self.tp),
            rao: p.display().to_string(), waves, outside, repeat: 1.0 / df, place, middle: [0.0; 3], largest: (0.0, 0.0),
        })
    }
}

impl Sea {
    /// Standard deviation of one of the ship's six motions, m or degrees.
    pub fn deviation(&self, motion: usize) -> f64 {
        self.waves.iter().map(|w| { let [c, s] = w.ship[motion]; 0.5 * w.amplitude * w.amplitude * (c * c + s * s) }).sum::<f64>().sqrt()
    }

    /// The rows `t tx ty tz rx ry rz` (s, m, degrees) of a motion table, for
    /// this solver and any that reads such a table.
    pub fn table(&self) -> String {
        let dt = 1.0 / (ROWS * self.waves.last().expect("64 at least").frequency);
        let rows = (self.duration / dt).ceil() as usize + 1 + BEYOND;
        let mut y = vec![[0.0f64; 6]; rows];
        // The blocks do not know of one another, so any number of threads makes
        // the same bytes; three hours of sea are two thousand million turns.
        let fill = |b: usize, block: &mut [[f64; 6]]| {
            // cosine and sine by turning, begun anew in every block
            let t0 = (BLOCK * b) as f64 * dt;
            for w in &self.waves {
                let (mut s, mut c) = (TAU * w.frequency * t0 + w.phase).sin_cos();
                let (ts, tc) = (TAU * w.frequency * dt).sin_cos();
                let mut h = [[0.0; 2]; 6];
                for (m, (d, sign)) in self.place.iter().enumerate() {
                    h[*d] = w.ship[m].map(|v| v * w.amplitude * sign);
                }
                for q in block.iter_mut() {
                    for (q, h) in q.iter_mut().zip(&h) {
                        *q += h[0] * c - h[1] * s;
                    }
                    (s, c) = (s * tc + c * ts, c * tc - s * ts);
                }
            }
        };
        let threads = std::thread::available_parallelism().map_or(1, usize::from).min(8);
        let each = BLOCK * rows.div_ceil(BLOCK).div_ceil(threads);
        std::thread::scope(|scope| {
            for (n, part) in y.chunks_mut(each).enumerate() {
                let fill = &fill;
                scope.spawn(move || part.chunks_mut(BLOCK).enumerate().for_each(|(b, q)| fill(n * each / BLOCK + b, q)));
            }
        });
        let mut out = String::with_capacity(100 * rows);
        for (i, q) in y.iter().enumerate() {
            let t = i as f64 * dt;
            let s = if t < self.ramp { t / self.ramp } else { 1.0 };
            let r = s * s * s * (10.0 + s * (6.0 * s - 15.0));
            let _ = write!(out, "{t}");
            for v in q {
                let _ = write!(out, " {:e}", r * v);
            }
            out.push('\n');
        }
        out
    }

    /// What a person needs to see whether the sea and the ship are sane.
    pub fn describe(&self, end: f64) -> Vec<String> {
        let (n, last) = (self.waves.len(), &self.waves[self.waves.len() - 1]);
        let sig = |m: usize| 2.0 * self.deviation(m);
        let mut v = vec![
            format!(
                "sea: JONSWAP, Hs {} m, Tp {} s, gamma {}, heading {} degrees (180 is a sea from ahead), seed {}: {n} harmonics of {:.3} to {:.3} s that \
                 repeat after {:.0} s, over a start of {} s",
                self.hs, self.tp, self.gamma, self.heading, self.seed, 1.0 / last.frequency, 1.0 / self.waves[0].frequency, self.repeat, self.ramp
            ),
            format!("ship: {}; {:.2} % of the wave's energy lies outside its periods and moves nothing", self.rao, 100.0 * self.outside),
            format!(
                "significant amplitudes, twice the standard deviation: roll {:.3} degrees, pitch {:.3}, yaw {:.3}; surge {:.3} m, sway {:.3}, heave {:.3}",
                sig(3), sig(4), sig(5), sig(0), sig(1), sig(2)
            ),
            format!("largest acceleration at the middle of the tank, gravity apart: {:.3} m/s2 at {:.1} s", self.largest.0, self.largest.1),
            format!("the run is {:.1} peak periods long", end / self.tp),
        ];
        if self.place.iter().any(|p| p.1 == 0.0) {
            v.push("note: a 2-D case is a slice across the ship: it takes sway, heave and roll, and leaves surge, pitch and yaw out".into());
        }
        if self.short(end) {
            v.push(format!("note: shorter than {PEAKS} peak periods: the largest values of this run are not those of the sea state"));
        }
        v
    }

    pub fn short(&self, end: f64) -> bool {
        end < PEAKS * self.tp * (1.0 - 1e-9)
    }
}
