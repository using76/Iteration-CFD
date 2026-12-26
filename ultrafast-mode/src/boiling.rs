// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The curve of pool boiling at a wall (THEORY.md 17), as E. G. Brentari, P. J.
//! Giarratano and R. V. Smith give and test it for oxygen, nitrogen, hydrogen
//! and helium: Boiling Heat Transfer for Oxygen, Nitrogen, Hydrogen, and
//! Helium, NBS Technical Note 317 (1965), equations 2.1 to 2.4; and the least
//! flux of film boiling as J. H. Lienhard and V. K. Dhir, J. Heat Transfer 102
//! (1980) 457, equation 3, give P. J. Berenson's. The device reads it from
//! tables over the pressure and the superheat.

use crate::saturation::{Fluid, Saturated};
use crate::{Error, Result};

/// The gravity the source's formulas and measurements are for, m/s2 (its 980
/// cm/s2).
pub const G0: f64 = 9.80;
/// Nodes over ln p with the values of each, and over ln of the superheat;
/// cuda/boiling.h has the numbers too.
pub const NODES: [usize; 2] = [65, 64];
pub const VALUES: usize = 5;
/// The first and the last superheat of the film's table, K. Beyond them its ends go
/// on as straight lines of the logarithms.
const FILM: [f64; 2] = [1.0, 400.0];

/// (q/dT^2.5) of nucleate boiling, W/(m2 K^2.5): 2.1 (Kutateladze), h = q/dT,
/// solved for q. At the source's gravity whatever the tank's is: it finds the
/// changes with gravity small.
pub fn nucleate(s: &Saturated) -> f64 {
    let (l, v) = (&s.liquid, &s.vapour);
    let a = (s.sigma / (G0 * l.rho)).sqrt();
    let heat = l.cp * l.rho / (s.latent * v.rho * l.kappa) * a;
    let buoyant = G0 * (l.rho / l.mu).powi(2) * a.powi(3);
    let press = s.p / (s.sigma * G0 * l.rho).sqrt();
    (3.25e-4 * l.kappa / a * heat.powf(0.6) * buoyant.powf(0.125) * press.powf(0.7)).powf(2.5)
}

/// The critical flux at the gravity `g`, W/m2: 2.2 (Kutateladze), K1 = 0.16.
pub fn critical(s: &Saturated, g: f64) -> f64 {
    0.16 * s.latent * s.vapour.rho.sqrt() * (s.sigma * g * (s.liquid.rho - s.vapour.rho)).powf(0.25)
}

/// Film boiling on a wall that is large against the bubbles, W/m2, at the
/// superheat `dt`: 2.3 and 2.4 (Breen and Westwater), the vapour's properties at
/// the film's mean temperature, no radiation.
pub fn film(fluid: Fluid, s: &Saturated, g: f64, dt: f64) -> Result<f64> {
    let f = fluid.vapour(s.p, (s.t + 0.5 * dt).min(300.0)).map_err(Error)?;
    let less = s.liquid.rho - f.rho;
    let latent = (s.latent + 0.340 * f.cp * dt).powi(2) / s.latent;
    let h = 0.37 * (g * less / s.sigma).powf(0.125) * (f.kappa.powi(3) * f.rho * less * g * latent / (f.mu * dt)).powf(0.25);
    Ok(h * dt)
}

/// The least flux of film boiling, W/m2: Berenson's constant 0.09 on Zuber's
/// analysis, both densities those of the saturated phases, as Lienhard and Dhir
/// define them. The Technical Note's own equation 2.6 has 0.16 and the vapour's
/// density at the film's temperature; THEORY.md 17.1 compares the two with its
/// figures, which neither meets in all.
pub fn least(s: &Saturated, g: f64) -> f64 {
    let (l, v) = (s.liquid.rho, s.vapour.rho);
    0.09 * s.latent * v * (g * s.sigma * (l - v) / (l + v).powi(2)).powf(0.25)
}

/// `vof.phaseChange.boiling` "poolBoiling".
#[derive(Debug, Clone, PartialEq)]
pub struct Boiling {
    /// Of the gas at the start, Pa.
    pub pressure: f64,
    /// How far liquid may be above saturation at its depth, K.
    pub bulk: f64,
    /// ln p of the first node and the step.
    pub p0: f64,
    pub dp: f64,
    /// Per node: T_sat less that of the start, K; ln of `nucleate`, of the
    /// critical and of the least flux at `G0`; ln of the film's flux over that of
    /// the pressure of the start.
    pub table: Vec<[f64; VALUES]>,
    /// ln of the superheat of the first node of the film and the step.
    pub x0: f64,
    pub dx: f64,
    /// ln of the film's flux at `G0` and the start's pressure.
    pub film: Vec<f64>,
}

impl Boiling {
    pub fn of(fluid: Fluid, pressure: f64, bulk: f64) -> Result<Self> {
        let at = |p: f64| fluid.at_pressure(p).map_err(Error);
        let start = at(pressure)?;
        let (low, high) = fluid.pressures();
        let (p0, dp) = (low.ln(), (high / low).ln() / (NODES[0] - 1) as f64);
        // where a wall is some way into film boiling
        let warm = 0.5 * start.t;
        let one = film(fluid, &start, G0, warm)?.ln();
        let table = (0..NODES[0])
            .map(|i| {
                let s = at((p0 + dp * i as f64).exp().clamp(low, high))?;
                Ok([s.t - start.t, nucleate(&s).ln(), critical(&s, G0).ln(), least(&s, G0).ln(), film(fluid, &s, G0, warm)?.ln() - one])
            })
            .collect::<Result<_>>()?;
        let (x0, dx) = (FILM[0].ln(), (FILM[1] / FILM[0]).ln() / (NODES[1] - 1) as f64);
        let film = (0..NODES[1]).map(|i| film(fluid, &start, G0, (x0 + dx * i as f64).exp()).map(f64::ln)).collect::<Result<_>>()?;
        Ok(Self { pressure, bulk, p0, dp, table, x0, dx, film })
    }

    /// Saturation at a pressure less that of the start, K.
    pub fn t_sat(&self, p: f64) -> f64 {
        let x = (p.ln() - self.p0) / self.dp;
        let i = (x.floor().max(1.0) as usize).min(NODES[0] - 3);
        let f = x - i as f64;
        let (a, b, c, d) = (f + 1.0, f, f - 1.0, f - 2.0);
        let v = |m: usize| self.table[i - 1 + m][0];
        -v(0) * b * c * d / 6.0 + v(1) * a * c * d / 2.0 - v(2) * a * b * d / 2.0 + v(3) * a * b * c / 6.0
    }

    /// As the device reads them.
    pub fn nodes(&self) -> Vec<f32> {
        self.table.iter().flatten().chain(&self.film).map(|v| *v as f32).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one factor by which the pressure moves the film's whole curve.
    #[test]
    fn film_at_other_pressures() {
        let mut worst = 0.0f64;
        for f in [Fluid::Nitrogen, Fluid::Parahydrogen, Fluid::Methane, Fluid::Oxygen] {
            let one = f.at_pressure(1e5).unwrap();
            for p in [5e4, 2e5, 3e5] {
                let s = f.at_pressure(p).unwrap();
                let by = |dt: f64| film(f, &s, G0, dt).unwrap() / film(f, &one, G0, dt).unwrap();
                worst = [20.0, 200.0].iter().fold(worst, |m, dt| m.max((by(*dt) / by(0.5 * one.t) - 1.0).abs()));
            }
        }
        println!("the factor is off by {:.1} % at most, 0.5 to 3 bar, 20 to 200 K", 100.0 * worst);
        assert!(worst < 0.1);
    }
}
