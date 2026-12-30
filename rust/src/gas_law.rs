// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The gas of a closed tank: one density and one pressure, which its mass and
//! its energy give (SPEC-LIT 20.21), and what the pressure makes of saturation.
//! Tables for the device, from a fluid's equation (`saturation.rs`) or from the
//! numbers of a case that names none; the same reading of them for the host.
//!
//! At a fixed density a real gas's pressure is nearly a straight line in the
//! temperature. The tables hold that line for every density,
//! p = A(rho) + S(rho) T, from the saturated vapour to 1.2 of its temperature.
//! With one heat capacity cv its internal energy is then cv T + E(rho),
//! E' = A/rho^2, without a choice left: (du/drho)_T = (p - T dp/dT)/rho^2.
//!
//! A copy of `ultrafast-mode/src/gas.rs`, this repository's own: from the tables'
//! sizes to the end the two are the same bytes, which a test of
//! `vof_gas_space.rs` holds. A change is made there and copied here.
//!
//! Provenance: ORIGINAL. No external source. No GPL-licensed source was
//! consulted.

use crate::error::Error::Config as Error;
use crate::error::Result;
use crate::saturation::{Fluid, HIGHEST};

fn fail<T>(why: impl Into<String>) -> Result<T> {
    Err(Error(why.into()))
}

/// Nodes of a table over ln p and of one over the density, evenly apart;
/// cuda/gas.h has the numbers too. The first cost an equilibrium each.
pub const NODES: [usize; 2] = [65, 257];
/// How far the straight line of a density reaches, over T_sat.
const REACH: f64 = 1.2;

/// `vof.gasSpace`.
#[derive(Debug, Clone, PartialEq)]
pub struct GasSpace {
    /// The pressure the vent holds, Pa; `None`: sealed.
    pub vent: Option<f64>,
    /// At the start, Pa, absolute.
    pub pressure: f64,
    pub law: Law,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Law {
    /// J/(kg K).
    pub cv: f64,
    /// ln p of the first node and the step.
    pub p0: f64,
    pub dp: f64,
    /// Step of the density from node to node, kg/m3; the first is at 0.
    pub drho: f64,
    /// Over ln p: T_sat, the latent heat and the saturated vapour's enthalpy.
    /// Over the density: A/rho^2, S/rho and E.
    pub table: [Vec<f64>; 6],
    /// The pressures the tables hold for, Pa, and what bounds them.
    pub range: (f64, f64),
    pub bounds: [String; 2],
}

/// Cubic through the four nodes round x, which counts nodes.
fn read(v: &[f64], x: f64) -> f64 {
    let i = (x.floor().max(1.0) as usize).min(v.len() - 3);
    let f = x - i as f64;
    let (a, b, c, d) = (f + 1.0, f, f - 1.0, f - 2.0);
    -v[i - 1] * b * c * d / 6.0 + v[i] * a * c * d / 2.0 - v[i + 1] * a * b * d / 2.0 + v[i + 2] * a * b * c / 6.0
}

impl Law {
    /// The tables as the device reads them: three values a node, first those
    /// over ln p and then those over the density.
    pub fn nodes(&self) -> Vec<f64> {
        let one = |t: &[Vec<f64>]| (0..t[0].len()).flat_map(|i| [t[0][i], t[1][i], t[2][i]]).collect::<Vec<_>>();
        [one(&self.table[..3]), one(&self.table[3..])].concat()
    }
    fn at_pressure(&self, m: usize, p: f64) -> f64 {
        read(&self.table[m], (p.ln() - self.p0) / self.dp)
    }
    pub fn t_sat(&self, p: f64) -> f64 {
        self.at_pressure(0, p)
    }
    pub fn latent(&self, p: f64) -> f64 {
        self.at_pressure(1, p)
    }
    /// Enthalpy of the saturated vapour, J/kg, on the scale of `energy`.
    pub fn enthalpy(&self, p: f64) -> f64 {
        self.at_pressure(2, p)
    }
    pub fn pressure(&self, rho: f64, t: f64) -> f64 {
        let x = rho / self.drho;
        rho * (rho * read(&self.table[3], x) + t * read(&self.table[4], x))
    }
    /// Internal energy, J/kg.
    pub fn energy(&self, rho: f64, t: f64) -> f64 {
        self.cv * t + read(&self.table[5], rho / self.drho)
    }
    /// The density at a pressure and a temperature.
    pub fn density(&self, p: f64, t: f64) -> Result<f64> {
        let top = self.drho * (NODES[1] - 1) as f64;
        let (mut lo, mut hi) = (0.0, top);
        if self.pressure(top, t) < p {
            return fail(format!("vof.gasSpace: a gas of {t:.3} K at {p} Pa is denser than the vapour of its tables"));
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if self.pressure(mid, t) < p { lo = mid } else { hi = mid }
        }
        Ok(0.5 * (lo + hi))
    }

    /// The tables between two pressures: `sat` gives T, the vapour's density and
    /// the latent heat at saturation, `line` A and S at a density from there up.
    fn new(cv: f64, range: (f64, f64), bounds: [String; 2], sat: impl Fn(f64) -> Result<[f64; 3]>, line: impl Fn(f64, f64) -> [f64; 2]) -> Result<Self> {
        let [m, n] = NODES;
        let (p0, dp) = (range.0.ln(), (range.1 / range.0).ln() / (m - 1) as f64);
        // (T, [p, rho, latent])
        let states = (0..m)
            .map(|i| {
                let p = (p0 + dp * i as f64).exp().clamp(range.0, range.1);
                sat(p).map(|[t, rho, latent]| (t, [p, rho, latent]))
            })
            .collect::<Result<Vec<_>>>()?;
        let most = 1.05 * states[m - 1].1[1];
        let drho = most / (n - 1) as f64;
        // T_sat of a density; that of the ends beyond them
        let boil = |rho: f64| {
            let i = states.partition_point(|s| s.1[1] < rho);
            if i == 0 || i == m {
                return states[i.min(m - 1)].0;
            }
            let (a, b) = (&states[i - 1], &states[i]);
            a.0 + (b.0 - a.0) * (rho / a.1[1]).ln() / (b.1[1] / a.1[1]).ln()
        };
        let mut table: [Vec<f64>; 6] = Default::default();
        for i in 0..n {
            let rho = if i == 0 { 1e-3 * drho } else { drho * i as f64 };
            let [a, s] = line(rho, boil(rho));
            table[3].push(a / (rho * rho));
            table[4].push(s / rho);
        }
        // E by Simpson's rule on the cubic that `read` reads.
        let mut e = 0.0;
        for i in 0..n {
            table[5].push(e);
            let x = i as f64;
            e += drho / 6.0 * (read(&table[3], x) + 4.0 * read(&table[3], x + 0.5) + read(&table[3], x + 1.0));
        }
        let mut out = Self { cv, p0, dp, drho, table, range, bounds };
        for (t, [p, rho, latent]) in states {
            out.table[0].push(t);
            out.table[1].push(latent);
            let h = out.energy(rho, t) + p / rho;
            out.table[2].push(h);
        }
        Ok(out)
    }

    /// Of a fluid by its name; cv is the saturated vapour's at `pressure`.
    pub fn of(fluid: Fluid, pressure: f64) -> Result<Self> {
        let at = fluid.at_pressure(pressure).map_err(Error)?;
        let line = |rho: f64, t: f64| {
            let (a, b) = (fluid.gas(t, rho).p, fluid.gas(REACH * t, rho).p);
            let s = (b - a) / ((REACH - 1.0) * t);
            [a - s * t, s]
        };
        let sat = |p: f64| fluid.at_pressure(p).map(|s| [s.t, s.vapour.rho, s.latent]).map_err(Error);
        let bounds = [format!("the triple point of {}", fluid.name()), format!("{HIGHEST} of the critical temperature of {}", fluid.name())];
        Self::new(fluid.gas(at.t, at.vapour.rho).cv, fluid.pressures(), bounds, sat, line)
    }

    /// Of a case's own numbers: a gas whose p/(rho T) is that of the vapour the
    /// case states, saturated at `pressure`, and Clausius and Clapeyron's curve
    /// for one latent heat, to 0.2 of T_sat on either side.
    pub fn stated(pressure: f64, rho: f64, t_sat: f64, latent: f64, cp: f64) -> Result<Self> {
        let r = pressure / (rho * t_sat);
        if cp <= r {
            return fail(format!(
                "vof.gasSpace: the vapour's cp {cp} J/(kg K) is not above p/(rho T) = {r:.1}: its rho, vof.phaseChange.TSat and the pressure do not belong together"
            ));
        }
        let curve = |t: f64| pressure * (latent / r * (1.0 / t_sat - 1.0 / t)).exp();
        let sat = |p: f64| {
            let t = 1.0 / (1.0 / t_sat - r / latent * (p / pressure).ln());
            Ok([t, p / (r * t), latent])
        };
        let bounds = [0.8, 1.2].map(|f| format!("{f} of vof.phaseChange.TSat; beyond it one latent heat says too little (name the fluid: vof.fluid)"));
        Self::new(cp - r, (curve(0.8 * t_sat), curve(1.2 * t_sat)), bounds, sat, |rho, _| [0.0, rho * r])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::saturation::FLUIDS;

    /// The tables against the equation: T_sat to 1 mK, and the pressure of a gas
    /// from saturation to 1.2 T_sat to 0.5 %; the constant Z0 for comparison.
    #[test]
    fn tables_and_lines() {
        for (f, low, high) in FLUIDS.map(|f| (f, 1e5f64.max(1.01 * f.pressures().0), if f == Fluid::CarbonDioxide { 2e6 } else { 5e5 })) {
            let clock = std::time::Instant::now();
            let law = Law::of(f, low).unwrap();
            print!("{:.2} s ", clock.elapsed().as_secs_f64());
            let (a, b) = f.pressures();
            let (mut dt, mut dl, mut dp) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..=200 {
                let p = a * (b / a).powf((i as f64 + 0.37) / 201.0);
                let s = f.at_pressure(p).unwrap();
                dt = dt.max((law.t_sat(p) - s.t).abs());
                dl = dl.max((law.latent(p) / s.latent - 1.0).abs());
                // at a thousandth of a bar the density's first two nodes are far apart
                dp = if p < 1e4 { dp } else { dp.max((law.pressure(s.vapour.rho, s.t) / p - 1.0).abs()) };
            }
            let (s0, mut warm, mut z0) = (f.at_pressure(low).unwrap(), 0.0f64, [0.0f64; 2]);
            for i in 0..=20 {
                let s = f.at_pressure(low * (high / low).powf(f64::from(i) / 20.0)).unwrap();
                for j in 0..=10 {
                    let t = s.t * (1.0 + 0.02 * f64::from(j));
                    let p = f.gas(t, s.vapour.rho).p;
                    warm = warm.max((law.pressure(s.vapour.rho, t) / p - 1.0).abs());
                    let e = (s0.p / (s0.vapour.rho * s0.t) * s.vapour.rho * t / p - 1.0).abs();
                    z0 = [if j == 0 { z0[0].max(e) } else { z0[0] }, z0[1].max(e)];
                }
            }
            println!(
                "{:16} T_sat {:.1e} K, latent {dl:.1e}, p at saturation {dp:.1e}; {:.1} to {:.1} bar and 1 to 1.2 T_sat: p {:.2} %, with a constant Z0 {:.1} % at saturation",
                f.name(), dt, low / 1e5, high / 1e5, 100.0 * warm, 100.0 * z0[0]
            );
            assert!(dt < 1e-3 && dl < 1e-4 && dp < 5e-3 && warm < 5e-3);
            let rho = law.density(low, 1.1 * s0.t).unwrap();
            assert!((law.pressure(rho, 1.1 * s0.t) / low - 1.0).abs() < 1e-12);
            // dE/drho = A/rho^2, so the energy closes a cycle; next to the triple
            // point the lines start at one temperature, a corner in A
            let (r, d) = (s0.vapour.rho, 1e-4 * s0.vapour.rho);
            let slope = (law.energy(r + d, s0.t) - law.energy(r - d, s0.t)) / (2.0 * d);
            let a = law.pressure(r, s0.t) - s0.t * (law.pressure(r, s0.t + 1.0) - law.pressure(r, s0.t));
            assert!((slope * r * r / a - 1.0).abs() < 2e-2, "{slope} {a}");
        }
        let law = Law::stated(1e5, 4.6, 77.3, 1.99e5, 1120.0).unwrap();
        assert!((law.t_sat(1e5) - 77.3).abs() < 1e-6 && (law.pressure(4.6, 77.3) - 1e5).abs() < 1e-6);
        assert!(Law::stated(1e5, 4.6, 77.3, 1.99e5, 200.0).is_err());
    }
}
