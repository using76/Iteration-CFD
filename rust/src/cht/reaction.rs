// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! The heat a lithium-ion cell releases in thermal runaway, as a source on
//! the cells of a solid region - SPEC-LIT §163. Four decomposition reactions
//! (SEI, anode-electrolyte, cathode, electrolyte) and the internal short
//! circuit, each an Arrhenius rate in the cell's own temperature, each with
//! its own progress variable held per thermal cell. Host arithmetic; nothing
//! here launches a kernel.
//!
//! The source is split from the conduction step (S163.7): at the head of a
//! time step every reacting cell is integrated ADIABATICALLY over `deltaT`
//! from its own temperature, in sub-steps that never raise it by more than
//! `maxTemperatureStep`, and the heat that released is handed to the
//! conduction step as a volumetric source `rho q / deltaT`. Each progress
//! variable moves by the closed form of its own equation at the sub-step's
//! frozen temperature, so no reactant is spent twice and the heat a cell
//! releases over a run is bounded by what it holds (SPEC-LIT §163.9).
//!
//! Written from:
//!   P. J. Bugryniec and S. F. Brown, "Li-ion battery thermal runaway
//!     propagation prevention - predicting critical parameters considering
//!     uncertainty", J. Energy Storage 143 (2026) 119679,
//!     DOI 10.1016/j.est.2025.119679 - the open accepted manuscript at
//!     eprints.whiterose.ac.uk/id/eprint/235280: equations (4)-(16), the
//!     reaction model and the short-circuit term; Tables 1-4, the numbers the
//!     tests use
//!   ofgpu `SPEC-LIT.md` §163
//!
//! No GPL-licensed source was consulted.

use super::{SolidMaterial, ThermalMesh};
use crate::error::{Error, Result};
use crate::Scalar;

/// One Arrhenius reaction: `k = A exp(-Ea/(R T))`, the heat it releases per
/// kilogram of the REGION's material when its progress variable runs its
/// whole course, and where that variable starts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stage {
    /// Frequency factor, 1/s.
    pub a: f64,
    /// Activation energy, in the unit `R` is written per.
    pub ea: f64,
    /// `x_i H_i`, J per kg of the region's material and per unit of progress.
    pub heat: f64,
    /// The progress variable at t = 0.
    pub c0: f64,
}

/// (S163.1)-(S163.6) with every number a case stated - one named entry of a
/// case's `reactions`.
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalRunaway {
    pub name: String,
    /// `R` of `exp(-Ea/(R T))`.
    pub gas_constant: f64,
    pub sei: Stage,
    pub anode: Stage,
    /// The SEI thickness scale `t_sei,0` of (S163.2); also its initial value.
    pub t_sei0: f64,
    pub cathode: Stage,
    pub electrolyte: Stage,
    /// Frequency factor of the short circuit, 1/s.
    pub short_a: f64,
    pub short_ea: f64,
    /// `h_ec (1 - eta - gamma)`, J per kg and per unit of state of charge.
    pub short_heat: f64,
    pub soc0: f64,
    /// The largest temperature change one sub-step may make, K.
    pub max_temperature_step: f64,
    /// (S163.11): `true` - one set of progress variables for the whole
    /// region, advanced at the region's volume-mean temperature, its heat
    /// spread evenly over the region's mass. `false` - every thermal cell
    /// reacts at its own temperature.
    pub region_mean: bool,
    /// §163.12: the logistic gate on the short circuit's drain. `None` - no
    /// gate, the drain of (S163.5) as written.
    pub short_gate: Option<ShortGate>,
    /// §163.12: `S0` of the smooth limiter `S/(S + S0)` that replaces the
    /// hard `[SOC > 0]` of (S163.5). `None` - the hard cut-off.
    pub soc_limiter: Option<f64>,
}

/// (S163.12): `g(T) = 1/(1 + exp(-(T - Tg)/w))`, the factor on the short
/// circuit's drain of a cell whose separator has not yet failed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShortGate {
    /// `Tg`, K.
    pub temperature: f64,
    /// `w`, K.
    pub width: f64,
}

impl ShortGate {
    /// The gate at `t` K, in [0, 1]: exactly 0.5 at `Tg`.
    pub fn value(&self, t: f64) -> f64 {
        1.0 / (1.0 + (-(t - self.temperature) / self.width).exp())
    }
}

/// (S163.13): one sub-step of the limited drain `dS/dt = -a S/(S + S0)`,
/// taken implicit in `S` from `se` (the state of charge after the
/// sub-step's `(dc_pe + dc_ne) SOC` factor) with `ah` the frozen
/// `a h >= 0`: the non-negative root of `S1 (S1 + S0) = se (S1 + S0) - ah S1`.
/// The root is never below 0 and is 0 only when `se` is.
fn limited_drain(se: f64, ah: f64, s0: f64) -> f64 {
    let b = s0 - se + ah;
    let d = (b * b + 4.0 * se * s0).sqrt();
    // the two forms of the same root, each free of cancellation on its side
    if b <= 0.0 {
        0.5 * (d - b)
    } else {
        2.0 * se * s0 / (b + d)
    }
}

/// The six progress variables of one cell: `c_sei, c_ne, t_sei, c_pe, c_ele,
/// SOC`.
pub type State = [f64; 6];

/// The shortest sub-step, s: below it a step is taken whatever it does to the
/// temperature, so the loop ends.
const H_MIN: f64 = 1.0e-9;

impl ThermalRunaway {
    /// §163.8's refusals, each naming the entry under `path`.
    pub fn validate(&self, path: &str) -> Result<()> {
        let pos = |v: f64, what: &str| -> Result<()> {
            if v > 0.0 && v.is_finite() {
                Ok(())
            } else {
                Err(Error::Config(format!("{path}/{what} = {v} is not positive (SPEC-LIT 163.8)")))
            }
        };
        let frac = |v: f64, what: &str| -> Result<()> {
            if (0.0..=1.0).contains(&v) {
                Ok(())
            } else {
                Err(Error::Config(format!(
                    "{path}/{what} = {v} is not in [0, 1] (SPEC-LIT 163.8)"
                )))
            }
        };
        pos(self.gas_constant, "gasConstant")?;
        for (s, n) in [
            (&self.sei, "sei"),
            (&self.anode, "anode"),
            (&self.cathode, "cathode"),
            (&self.electrolyte, "electrolyte"),
        ] {
            pos(s.a, &format!("{n}/A"))?;
            pos(s.ea, &format!("{n}/Ea"))?;
            if !(s.heat >= 0.0) || !s.heat.is_finite() {
                return Err(Error::Config(format!(
                    "{path}/{n}: massFraction * H = {} J/kg is negative or not finite (SPEC-LIT 163.8)",
                    s.heat
                )));
            }
            frac(s.c0, &format!("{n}/c0"))?;
        }
        if !(self.cathode.c0 > 0.0 && self.cathode.c0 < 1.0) {
            return Err(Error::Config(format!(
                "{path}/cathode/c0 = {} - the cathode reaction is autocatalytic, c(1 - c), and \
                 starts from neither 0 nor 1 (SPEC-LIT 163.8)",
                self.cathode.c0
            )));
        }
        pos(self.t_sei0, "anode/tSei0")?;
        pos(self.short_a, "short/A")?;
        pos(self.short_ea, "short/Ea")?;
        if !(self.short_heat >= 0.0) || !self.short_heat.is_finite() {
            return Err(Error::Config(format!(
                "{path}/short: energy (1 - efficiency - spent) = {} J/kg is negative - the \
                 short circuit would cool the cell (SPEC-LIT 163.8)",
                self.short_heat
            )));
        }
        frac(self.soc0, "short/soc0")?;
        if let Some(g) = self.short_gate {
            if !g.temperature.is_finite() {
                return Err(Error::Config(format!(
                    "{path}/shortCircuitGate/temperature = {} is not a finite number of kelvin \
                     (SPEC-LIT 163.12)",
                    g.temperature
                )));
            }
            if !(g.width > 0.0 && g.width.is_finite()) {
                return Err(Error::Config(format!(
                    "{path}/shortCircuitGate/width = {} is not positive - the gate's logistic \
                     scale, K (SPEC-LIT 163.12)",
                    g.width
                )));
            }
        }
        if let Some(s0) = self.soc_limiter {
            if !(s0 > 0.0 && s0.is_finite()) {
                return Err(Error::Config(format!(
                    "{path}/socLimiter = {s0} is not positive - S0 of the limiter S/(S + S0) \
                     (SPEC-LIT 163.12)"
                )));
            }
        }
        pos(self.max_temperature_step, "maxTemperatureStep")
    }

    /// The short circuit's rate constant at `t` K with the gate, if any.
    fn short_rate(&self, k_ec: f64, t: f64) -> f64 {
        match self.short_gate {
            None => k_ec,
            Some(g) => k_ec * g.value(t),
        }
    }

    /// The progress variables at t = 0.
    pub fn initial_state(&self) -> State {
        [self.sei.c0, self.anode.c0, self.t_sei0, self.cathode.c0, self.electrolyte.c0, self.soc0]
    }

    /// The five rate constants at `t` K.
    fn constants(&self, t: f64) -> [f64; 5] {
        let rt = self.gas_constant * t;
        [
            self.sei.a * (-self.sei.ea / rt).exp(),
            self.anode.a * (-self.anode.ea / rt).exp(),
            self.cathode.a * (-self.cathode.ea / rt).exp(),
            self.electrolyte.a * (-self.electrolyte.ea / rt).exp(),
            self.short_a * (-self.short_ea / rt).exp(),
        ]
    }

    /// (S163.1)-(S163.6): the heat release rate at a state, W per kg.
    pub fn rate(&self, t: f64, s: &State) -> f64 {
        let k = self.constants(t);
        let [c_sei, c_ne, t_sei, c_pe, c_ele, soc] = *s;
        let r_sei = k[0] * c_sei;
        let r_ne = k[1] * c_ne * (-t_sei / self.t_sei0).exp();
        let r_pe = k[2] * c_pe * (1.0 - c_pe);
        let r_ele = k[3] * c_ele;
        let k_ec = self.short_rate(k[4], t);
        let drain = match self.soc_limiter {
            None => {
                if soc > 0.0 {
                    k_ec * (1.0 - c_pe) * c_ne
                } else {
                    0.0
                }
            }
            Some(s0) => {
                let s = soc.max(0.0);
                k_ec * (1.0 - c_pe) * c_ne * (s / (s + s0))
            }
        };
        let d_soc = -drain + (r_pe - r_ne) * soc;
        self.sei.heat * r_sei + self.anode.heat * r_ne + self.cathode.heat * r_pe
            + self.electrolyte.heat * r_ele
            - self.short_heat * d_soc
    }

    /// (S163.7): one adiabatic step of `dt` s from `t` K at specific heat `c`,
    /// J/(kg K). `s` is advanced in place; the return is the new temperature
    /// and the heat released, J/kg.
    pub fn advance(&self, mut t: f64, s: &mut State, dt: f64, c: f64) -> (f64, f64) {
        let t0 = self.t_sei0;
        let (mut rem, mut h, mut q) = (dt, dt, 0.0);
        while rem > 0.0 {
            let k = self.constants(t);
            let k_ec = self.short_rate(k[4], t);
            let [c_sei, c_ne, t_sei, c_pe, c_ele, soc] = *s;
            let (d_sei, d_ne, c_pe1, d_ele, soc1, dq, d_t) = loop {
                // each variable by the closed form of its own equation at this T
                let d_sei = -c_sei * (-k[0] * h).exp_m1();
                let d_ne = (t0 * (k[1] * c_ne * h / t0 * (-t_sei / t0).exp()).ln_1p()).min(c_ne);
                let x = k[2] * h;
                let c_pe1 = if x > 700.0 {
                    1.0
                } else {
                    let e = x.exp();
                    c_pe * e / (1.0 - c_pe + c_pe * e)
                };
                let d_pe = c_pe1 - c_pe;
                let d_ele = -c_ele * (-k[3] * h).exp_m1();
                let soc1 = match self.soc_limiter {
                    None => {
                        let drain = if soc > 0.0 {
                            k_ec * (1.0 - 0.5 * (c_pe + c_pe1)) * (c_ne - 0.5 * d_ne) * h
                        } else {
                            0.0
                        };
                        (soc * (d_pe - d_ne).exp() - drain).max(0.0)
                    }
                    // (S163.13): the limited drain, implicit in S
                    Some(s0) => limited_drain(
                        soc * (d_pe - d_ne).exp(),
                        k_ec * (1.0 - 0.5 * (c_pe + c_pe1)) * (c_ne - 0.5 * d_ne) * h,
                        s0,
                    ),
                };
                let dq = self.sei.heat * d_sei
                    + self.anode.heat * d_ne
                    + self.cathode.heat * d_pe
                    + self.electrolyte.heat * d_ele
                    + self.short_heat * (soc - soc1);
                let d_t = dq / c;
                if d_t.abs() <= self.max_temperature_step || h <= H_MIN {
                    break (d_sei, d_ne, c_pe1, d_ele, soc1, dq, d_t);
                }
                h *= (0.8 * self.max_temperature_step / d_t.abs()).max(0.1);
            };
            *s = [c_sei - d_sei, c_ne - d_ne, t_sei + d_ne, c_pe1, c_ele - d_ele, soc1];
            t += d_t;
            q += dq;
            rem -= h;
            if rem <= 1.0e-12 * dt {
                break;
            }
            h = rem.min(if d_t.abs() < 0.5 * self.max_temperature_step { 2.0 * h } else { h });
        }
        (t, q)
    }

    /// One phrase for the banner.
    pub fn describe(&self) -> String {
        let total = self.sei.heat * self.sei.c0
            + self.anode.heat * self.anode.c0
            + self.cathode.heat * (1.0 - self.cathode.c0)
            + self.electrolyte.heat * self.electrolyte.c0
            + self.short_heat * self.soc0;
        let mut line = format!(
            "thermalRunaway '{}': four Arrhenius reactions and the short circuit, {:.4e} J/kg \
             to release, sub-steps of at most {} K, {}",
            self.name,
            total,
            self.max_temperature_step,
            if self.region_mean {
                "ONE state for the region at its volume-mean temperature (S163.11)"
            } else {
                "every cell at its own temperature"
            }
        );
        if let Some(g) = self.short_gate {
            line += &format!(
                ", short circuit gated at {} K over {} K (S163.12)",
                g.temperature, g.width
            );
        }
        if let Some(s0) = self.soc_limiter {
            line += &format!(", drain limited by S/(S + {s0}) (S163.13)");
        }
        line
    }
}

/// Every reacting cell of a case on the thermal mesh - §163.7.
#[derive(Debug, Clone)]
pub struct CellReactions {
    models: Vec<ThermalRunaway>,
    /// Per region: the index into `models`, or `None`.
    region_model: Vec<Option<usize>>,
    /// Per region: its cells' range in the thermal mesh.
    ranges: Vec<std::ops::Range<usize>>,
    /// Per region: `rho`, kg/m^3, and `c`, J/(kg K).
    rho_c: Vec<(f64, f64)>,
    /// Per thermal cell; unused on a cell of a region with no reaction.
    state: Vec<State>,
}

impl CellReactions {
    /// `per_region` is one entry per region of `tm`, `Some` on a reacting one.
    /// `None` when no region reacts - the drivers then do exactly what they
    /// did before §163.
    pub fn build(
        tm: &ThermalMesh,
        per_region: &[Option<ThermalRunaway>],
        materials: &[SolidMaterial],
    ) -> Result<Option<Self>> {
        if per_region.iter().all(Option::is_none) {
            return Ok(None);
        }
        if per_region.len() != tm.regions.len() || materials.len() != tm.regions.len() {
            return Err(Error::Config(format!(
                "reactions: {} regions, {} reaction entries, {} materials (SPEC-LIT 163.7)",
                tm.regions.len(),
                per_region.len(),
                materials.len()
            )));
        }
        let mut models: Vec<ThermalRunaway> = Vec::new();
        let mut region_model = Vec::with_capacity(per_region.len());
        let mut state = vec![[0.0; 6]; tm.host.n_cells];
        for (block, m) in tm.regions.iter().zip(per_region) {
            let Some(m) = m else {
                region_model.push(None);
                continue;
            };
            let i = models.iter().position(|x| x == m).unwrap_or_else(|| {
                models.push(m.clone());
                models.len() - 1
            });
            region_model.push(Some(i));
            let s0 = m.initial_state();
            for c in block.cells() {
                state[c] = s0;
            }
        }
        Ok(Some(Self {
            models,
            region_model,
            ranges: tm.regions.iter().map(|b| b.cells()).collect(),
            rho_c: materials.iter().map(|m| (f64::from(m.rho), f64::from(m.c))).collect(),
            state,
        }))
    }

    /// (S163.7): advance every reacting cell by `dt` from the temperatures
    /// `t`, and ADD `rho q/dt` to `su`, W/m^3. The return is each region's
    /// reaction power over the step, W - `SUM_c rho q_c V_c / dt`.
    pub fn advance(&mut self, t: &[Scalar], v: &[Scalar], dt: f64, su: &mut [Scalar]) -> Vec<Scalar> {
        let mut power = vec![0.0 as Scalar; self.ranges.len()];
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
        for (r, range) in self.ranges.iter().enumerate() {
            let Some(mi) = self.region_model[r] else { continue };
            let model = &self.models[mi];
            let (rho, c) = self.rho_c[r];
            let (t, v) = (&t[range.clone()], &v[range.clone()]);
            let (state, su) = (&mut self.state[range.clone()], &mut su[range.clone()]);
            // (S163.11): one state for the region, at its volume-mean temperature.
            if model.region_mean {
                let (mut num, mut vol) = (0.0, 0.0);
                for i in 0..t.len() {
                    num += f64::from(t[i]) * f64::from(v[i]);
                    vol += f64::from(v[i]);
                }
                if !(vol > 0.0) {
                    continue;
                }
                let mut s0 = state[0];
                let (_, q) = model.advance(num / vol, &mut s0, dt, c);
                let w = rho * q / dt;
                for i in 0..t.len() {
                    state[i] = s0;
                    su[i] += w as Scalar;
                }
                power[r] = (w * vol) as Scalar;
                continue;
            }
            let chunk = (range.len() / threads).max(1024);
            let work = |t: &[Scalar], v: &[Scalar], state: &mut [State], su: &mut [Scalar]| -> f64 {
                let mut p = 0.0;
                for i in 0..t.len() {
                    let (_, q) = model.advance(f64::from(t[i]), &mut state[i], dt, c);
                    let w = rho * q / dt;
                    su[i] += w as Scalar;
                    p += w * f64::from(v[i]);
                }
                p
            };
            let p: f64 = if range.len() <= chunk {
                work(t, v, state, su)
            } else {
                std::thread::scope(|sc| {
                    let handles: Vec<_> = t
                        .chunks(chunk)
                        .zip(v.chunks(chunk))
                        .zip(state.chunks_mut(chunk))
                        .zip(su.chunks_mut(chunk))
                        .map(|(((t, v), s), u)| sc.spawn(move || work(t, v, s, u)))
                        .collect();
                    handles.into_iter().map(|h| h.join().expect("a reaction worker panicked")).sum()
                })
            };
            power[r] = p as Scalar;
        }
        power
    }

    /// `true` when region `r` reacts.
    pub fn reacts(&self, r: usize) -> bool {
        self.region_model.get(r).is_some_and(Option::is_some)
    }

    /// One reacting cell's progress variables, in the thermal numbering.
    pub fn state(&self, cell: usize) -> &State {
        &self.state[cell]
    }

    /// The volume mean of a region's state of charge - 1 before anything has
    /// happened, 0 when the short circuit has spent the cell. `None` on a
    /// region with no reaction.
    pub fn region_soc(&self, r: usize, v: &[Scalar]) -> Option<Scalar> {
        self.region_model.get(r).copied().flatten()?;
        let (mut num, mut den) = (0.0, 0.0);
        for c in self.ranges[r].clone() {
            num += self.state[c][5] * f64::from(v[c]);
            den += f64::from(v[c]);
        }
        Some(if den > 0.0 { (num / den) as Scalar } else { 0.0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bugryniec & Brown's Table 2 and 3, per kilogram of their 0.72 kg cell.
    fn nmc(spent: f64) -> ThermalRunaway {
        let m = 0.72;
        ThermalRunaway {
            name: "nmc".to_string(),
            gas_constant: 1.38e-23,
            sei: Stage { a: 1.67e13, ea: 2.24e-19, heat: 0.13 / m * 2.570e5, c0: 0.15 },
            anode: Stage { a: 1.67e12, ea: 2.24e-19, heat: 0.13 / m * 1.714e6, c0: 0.75 },
            t_sei0: 0.033,
            cathode: Stage { a: 6.67e11, ea: 2.03e-19, heat: 0.29 / m * 3.140e5, c0: 0.04 },
            electrolyte: Stage { a: 1.00e13, ea: 1.75e-19, heat: 0.18 / m * 7.200e5, c0: 1.0 },
            short_a: 1.67e10,
            short_ea: 1.40e-19,
            short_heat: 25.0 * 3.7 * 3600.0 / m * (1.0 - 0.12 - spent),
            soc0: 1.0,
            max_temperature_step: 2.0,
            region_mean: false,
            short_gate: None,
            soc_limiter: None,
        }
    }

    /// The PSEP corrections (§163.12): the gate at `tg` K over 2 K and the
    /// limiter at 1e-3.
    fn psep(spent: f64, tg: f64) -> ThermalRunaway {
        let mut m = nmc(spent);
        m.short_gate = Some(ShortGate { temperature: tg, width: 2.0 });
        m.soc_limiter = Some(1.0e-3);
        m
    }

    /// SPEC-LIT §163.9: the rate at a fixed state against the five terms
    /// evaluated by hand from the paper's Table 2 at 400 K.
    #[test]
    fn the_rate_at_a_fixed_state_is_the_sum_of_the_five_terms() {
        let m = nmc(0.0);
        let s = m.initial_state();
        let t = 400.0_f64;
        let k = |a: f64, ea: f64| a * (-ea / (1.38e-23 * t)).exp();
        let r_sei = k(1.67e13, 2.24e-19) * 0.15;
        let r_ne = k(1.67e12, 2.24e-19) * 0.75 * (-1.0_f64).exp();
        let r_pe = k(6.67e11, 2.03e-19) * 0.04 * 0.96;
        let r_ele = k(1.00e13, 1.75e-19);
        let d_soc = -k(1.67e10, 1.40e-19) * 0.96 * 0.75 + (r_pe - r_ne);
        let want = (0.13 * 2.570e5 * r_sei + 0.13 * 1.714e6 * r_ne + 0.29 * 3.140e5 * r_pe
            + 0.18 * 7.200e5 * r_ele
            - 333_000.0 * 0.88 * d_soc)
            / 0.72;
        let got = m.rate(t, &s);
        println!("rate at 400 K: {got:.6e} W/kg against {want:.6e}");
        assert!((got - want).abs() <= 1.0e-12 * want.abs(), "{got} against {want}");
    }

    /// SPEC-LIT §163.9: a cell left alone at 453 K runs away, spends its SEI,
    /// electrolyte and charge, converts its cathode, and releases exactly the
    /// heat its variables say it spent - whatever the step it is asked to take.
    /// The anode is the one reactant that does not run out: its own layer
    /// throttles it.
    #[test]
    fn an_adiabatic_cell_releases_exactly_the_heat_it_holds() {
        let m = nmc(0.0);
        let c = 1100.0;
        for dt in [0.5, 0.05, 5.0] {
            let mut s = m.initial_state();
            let (mut t, mut q) = (453.15, 0.0);
            for _ in 0..(600.0 / dt) as usize {
                let (t1, dq) = m.advance(t, &mut s, dt, c);
                t = t1;
                q += dq;
            }
            // what the state says was spent
            let s0 = m.initial_state();
            let spent = m.sei.heat * (s0[0] - s[0])
                + m.anode.heat * (s0[1] - s[1])
                + m.cathode.heat * (s[3] - s0[3])
                + m.electrolyte.heat * (s0[4] - s[4]);
            println!(
                "dt {dt}: T {:.2} K, q {:.6e} J/kg, state {:?}",
                t, q, s.map(|x| (x * 1e6).round() / 1e6)
            );
            // the SEI, the electrolyte and the charge are spent and the cathode
            // is converted; the anode stops where its own layer throttles it
            // (S163.2's exp(-t_sei/t_sei0)), and what it lost the layer gained
            assert!(s[0] < 1e-9 && s[4] < 1e-9 && s[5] == 0.0, "reactants left: {s:?}");
            assert!((1.0 - s[3]) < 1e-9, "cathode not finished: {}", s[3]);
            assert!(s[1] < 0.1 * s0[1], "the anode barely reacted: {}", s[1]);
            assert!(((s[1] + s[2]) - (s0[1] + s0[2])).abs() < 1e-9, "anode and layer do not add up: {s:?}");
            // the temperature rose by exactly q/c
            assert!(((t - 453.15) - q / c).abs() < 1e-6 * (q / c), "T - T0 = {} against q/c = {}", t - 453.15, q / c);
            // q = the decomposition heat spent + the short circuit's, and the
            // short circuit's is h_ec(1 - eta)(SOC_0 - SOC_end) whatever path
            // SOC took, because the sub-steps' SOC differences telescope
            let short = q - spent;
            assert!((short - m.short_heat).abs() <= 1.0e-9 * m.short_heat, "short {short} against {}", m.short_heat);
        }
    }

    /// SPEC-LIT §163.9: the step asked for does not move the answer - the
    /// time a cell at 350 K takes to cross 473.15 K, and the temperature it
    /// ends at, agree across deltaT 1, 0.5 and 0.1 s to two steps (BAT-02:
    /// started at 380 K it crossed within the first second at every step).
    #[test]
    fn the_time_to_ignition_does_not_depend_on_the_step() {
        let m = nmc(0.0);
        let mut seen: Vec<(f64, f64, f64)> = Vec::new();
        for dt in [1.0, 0.5, 0.1] {
            let mut s = m.initial_state();
            let (mut t, mut at) = (350.0, f64::NAN);
            for n in 0..(3000.0 / dt) as usize {
                t = m.advance(t, &mut s, dt, 1100.0).0;
                if at.is_nan() && t >= 473.15 {
                    at = (n + 1) as f64 * dt;
                }
            }
            println!("dt {dt}: crossed 473.15 K at {at} s, ended at {t:.2} K");
            seen.push((dt, at, t));
        }
        for w in seen.windows(2) {
            assert!((w[0].1 - w[1].1).abs() <= 2.0 * w[0].0, "{seen:?}");
            assert!((w[0].2 - w[1].2).abs() <= 1.0, "{seen:?}");
        }
    }

    /// SPEC-LIT §163.9: a cell at 213 K does nothing in an hour.
    #[test]
    fn a_frozen_cell_does_not_react() {
        let m = nmc(0.0);
        let mut s = m.initial_state();
        let (t, q) = m.advance(213.15, &mut s, 3600.0, 1100.0);
        println!("an hour at 213.15 K: T {t} K, q {q:e} J/kg");
        assert!(t - 213.15 < 1.0e-3 && q < 1.0, "T {t}, q {q}");
    }

    /// SPEC-LIT §163.8.
    #[test]
    fn a_bad_entry_is_refused_by_name() {
        let mut m = nmc(0.0);
        m.cathode.c0 = 0.0;
        let e = m.validate("reactions/nmc").unwrap_err().to_string();
        assert!(e.contains("reactions/nmc/cathode/c0") && e.contains("autocatalytic"), "{e}");
        let mut m = nmc(0.0);
        m.max_temperature_step = 0.0;
        let e = m.validate("reactions/nmc").unwrap_err().to_string();
        assert!(e.contains("maxTemperatureStep"), "{e}");
        let m = nmc(0.95);
        let e = m.validate("reactions/nmc").unwrap_err().to_string();
        assert!(e.contains("short") && e.contains("negative"), "{e}");
        nmc(0.51).validate("reactions/nmc").unwrap();
    }

    /// SPEC-LIT §163.12: the gate is 1/2 at its centre, rises through it and
    /// is all but shut at 25 C for the PSEP's Tg = 130 C, w = 2 K.
    #[test]
    fn the_gate_is_one_half_at_its_centre() {
        let g = ShortGate { temperature: 403.15, width: 2.0 };
        assert_eq!(g.value(403.15), 0.5);
        assert!(g.value(298.15) < 1.0e-22 && g.value(298.15) > 0.0, "{}", g.value(298.15));
        assert!(1.0 - g.value(443.15) < 1.0e-8, "{}", g.value(443.15));
        let mut last = 0.0;
        for i in 0..200 {
            let v = g.value(380.0 + 0.25 * f64::from(i));
            assert!(v >= last, "the gate falls at {} K", 380.0 + 0.25 * f64::from(i));
            last = v;
        }
        // far from the centre it saturates to 0 and 1, never NaN: exp overflows to inf and 1/inf is 0
        assert!(g.value(0.0) < 1.0e-80, "{}", g.value(0.0));
        assert_eq!(ShortGate { temperature: 403.15, width: 0.1 }.value(0.0), 0.0);
        assert_eq!(g.value(1.0e6), 1.0);
    }

    /// SPEC-LIT §163.12: a gate centre that is not finite, a width or an S0
    /// that is not positive, are refused naming the entry.
    #[test]
    fn a_bad_gate_or_limiter_is_refused_by_name() {
        for tg in [f64::NAN, f64::INFINITY] {
            let e = psep(0.0, tg).validate("reactions/nmc").unwrap_err().to_string();
            assert!(e.contains("reactions/nmc/shortCircuitGate/temperature") && e.contains("finite"), "{e}");
        }
        let mut m = psep(0.0, 403.15);
        m.short_gate = Some(ShortGate { temperature: 403.15, width: 0.0 });
        let e = m.validate("reactions/nmc").unwrap_err().to_string();
        assert!(e.contains("reactions/nmc/shortCircuitGate/width"), "{e}");
        let mut m = psep(0.0, 403.15);
        m.soc_limiter = Some(f64::NAN);
        let e = m.validate("reactions/nmc").unwrap_err().to_string();
        assert!(e.contains("reactions/nmc/socLimiter"), "{e}");
        psep(0.51, 403.15).validate("reactions/nmc").unwrap();
    }

    /// The four decompositions frozen (`A = 0`): what is left is the short.
    fn short_only(mut m: ThermalRunaway) -> ThermalRunaway {
        for s in [&mut m.sei, &mut m.anode, &mut m.cathode, &mut m.electrolyte] {
            s.a = 0.0;
        }
        m
    }

    /// SPEC-LIT §163.12: an intact cell at 25 C. Un-gated, the short alone
    /// releases the PSEP's 5.88 W (§2.3) and heats the cell by tens of kelvin
    /// in an hour; gated at 130 C, it releases no more in that hour than the
    /// gate's value at the hottest temperature reached times the un-gated
    /// rate there.
    #[test]
    fn a_gated_cell_at_25_c_releases_no_short_circuit_heat_beyond_the_gate() {
        let (c, t0) = (1100.0, 298.15);
        let open = short_only(nmc(0.0));
        let watts = open.rate(t0, &open.initial_state()) * 0.72;
        println!("un-gated short at 25 C: {watts:.4} W per 0.72 kg cell (PSEP 2.3: 5.88 W)");
        assert!((watts - 5.88).abs() < 0.005, "{watts} W against the PSEP's 5.88 W");
        let shut = short_only(psep(0.0, 403.15));
        let (mut s, mut t, mut q) = (shut.initial_state(), t0, 0.0);
        let (mut so, mut to, mut qo) = (open.initial_state(), t0, 0.0);
        for _ in 0..3600 {
            let (t1, dq) = shut.advance(t, &mut s, 1.0, c);
            (t, q) = (t1, q + dq);
            let (t1, dq) = open.advance(to, &mut so, 1.0, c);
            (to, qo) = (t1, qo + dq);
        }
        let g = shut.short_gate.unwrap().value(t);
        let k = 1.67e10 * (-1.40e-19 / (1.38e-23 * t)).exp();
        let bound = g * k * 0.96 * 0.75 * shut.short_heat * 3600.0;
        println!("an hour: gated {q:.3e} J/kg (bound {bound:.3e}), un-gated {qo:.4e} J/kg, {:.2} K", to - t0);
        assert!(q >= 0.0 && q <= bound * (1.0 + 1.0e-9), "gated {q} against the bound {bound}");
        assert!(qo > 1.0e4 && to - t0 > 10.0, "un-gated {qo} J/kg, {} K", to - t0);
    }

    /// SPEC-LIT §163.12: the limited drain has no step at an empty charge -
    /// the hard cut-off of (S163.5) does - and S never goes below 0.
    #[test]
    fn the_limiter_is_smooth_across_an_empty_charge() {
        let t = 450.0_f64;
        let state = |soc: f64| -> State { [0.1, 0.5, 0.3, 0.5, 0.5, soc] };
        let (hard, soft) = (nmc(0.0), psep(0.0, 403.15));
        let full = soft.short_heat * soft.short_rate(1.67e10 * (-1.40e-19 / (1.38e-23 * t)).exp(), t) * 0.5 * 0.5;
        let jump = |m: &ThermalRunaway| m.rate(t, &state(1.0e-12)) - m.rate(t, &state(0.0));
        println!("rate step at SOC 0+: hard {:.4e}, limited {:.4e} W/kg (drain heat at full charge {full:.4e})",
            jump(&hard), jump(&soft));
        assert!(jump(&hard) > 0.5 * full, "the hard cut-off should step: {}", jump(&hard));
        assert!(jump(&soft).abs() < 1.0e-6 * full, "the limiter steps: {}", jump(&soft));
        // below zero S is floored: only the (dc_pe + dc_ne) SOC term moves, by its own 1e-9
        assert!((soft.rate(t, &state(-1.0e-9)) - soft.rate(t, &state(0.0))).abs() < 1.0e-6 * full);
        // the root never leaves [0, se]
        for (se, ah) in [(1.0, 0.0), (1.0, 5.0), (1.0e-6, 1.0e3), (0.0, 1.0), (0.5, 0.4999)] {
            let s1 = limited_drain(se, ah, 1.0e-3);
            assert!((0.0..=se).contains(&s1), "se {se}, ah {ah}: {s1}");
            assert!((s1 * (s1 + 1.0e-3) - (se * (s1 + 1.0e-3) - ah * s1)).abs() <= 1.0e-12, "not a root: {s1}");
        }
        let mut s = soft.initial_state();
        let mut t = 453.15;
        for _ in 0..1200 {
            t = soft.advance(t, &mut s, 0.5, 1100.0).0;
            assert!(s[5] >= 0.0, "SOC {}", s[5]);
        }
    }

    /// SPEC-LIT §163.12: gated and limited, a cell still releases exactly what
    /// its variables say it spent, the short's share is h_ec(1 - eta)(SOC_0 -
    /// SOC_end) with SOC_end >= 0 - so never more than the cell holds - and
    /// the temperature rises by exactly q/c, at any step.
    #[test]
    fn a_gated_and_limited_cell_releases_no_more_than_it_holds() {
        let m = psep(0.0, 403.15);
        let c = 1100.0;
        for dt in [0.5, 0.05, 5.0] {
            let mut s = m.initial_state();
            let (mut t, mut q) = (453.15, 0.0);
            for _ in 0..(600.0 / dt) as usize {
                let (t1, dq) = m.advance(t, &mut s, dt, c);
                t = t1;
                q += dq;
            }
            let s0 = m.initial_state();
            let spent = m.sei.heat * (s0[0] - s[0]) + m.anode.heat * (s0[1] - s[1])
                + m.cathode.heat * (s[3] - s0[3]) + m.electrolyte.heat * (s0[4] - s[4]);
            let short = q - spent;
            println!("dt {dt}: T {t:.2} K, q {q:.6e} J/kg, short {short:.6e}, SOC_end {:.3e}", s[5]);
            assert!((0.0..1.0e-3).contains(&s[5]), "SOC_end {}", s[5]);
            assert!((short - m.short_heat * (1.0 - s[5])).abs() <= 1.0e-9 * m.short_heat, "{short}");
            assert!(short <= m.short_heat * (1.0 + 1.0e-12), "{short} above {}", m.short_heat);
            assert!(((t - 453.15) - q / c).abs() < 1.0e-6 * (q / c), "{t} against q/c {}", q / c);
        }
    }

    /// SPEC-LIT §163.12: the scheme converges as `maxTemperatureStep` falls.
    /// A cell started at 390 K - below the gate, the electrolyte warming it
    /// through it - is integrated in 0.25 s steps; the times its charge falls
    /// through 1/2 and its temperature through 473.15 K, at limits 4, 2, 1
    /// and 0.5 K, approach those at 1/32 K, each halving no farther off.
    #[test]
    fn the_gated_limited_scheme_converges_as_the_step_limit_falls() {
        let crossings = |mts: f64| -> (f64, f64) {
            let mut m = psep(0.0, 403.15);
            m.max_temperature_step = mts;
            let (mut s, mut t, dt) = (m.initial_state(), 390.0, 0.25);
            let (mut at_soc, mut at_t) = (f64::NAN, f64::NAN);
            for n in 0..40_000 {
                let (soc, t_old) = (s[5], t);
                t = m.advance(t, &mut s, dt, 1100.0).0;
                let t_n = n as f64 * dt;
                if at_soc.is_nan() && s[5] <= 0.5 {
                    at_soc = t_n + dt * (soc - 0.5) / (soc - s[5]);
                }
                if at_t.is_nan() && t >= 473.15 {
                    at_t = t_n + dt * (473.15 - t_old) / (t - t_old);
                }
                if !at_soc.is_nan() && !at_t.is_nan() {
                    break;
                }
            }
            (at_soc, at_t)
        };
        let reference = crossings(1.0 / 32.0);
        let mut errors = Vec::new();
        for mts in [4.0, 2.0, 1.0, 0.5] {
            let (a, b) = crossings(mts);
            let e = (a - reference.0).abs().max((b - reference.1).abs());
            println!("limit {mts} K: SOC 1/2 at {a:.4} s, 473.15 K at {b:.4} s, off by {e:.3e} s (reference {reference:?})");
            errors.push(e);
        }
        assert!(reference.0.is_finite() && reference.1.is_finite(), "{reference:?}");
        for w in errors.windows(2) {
            assert!(w[1] <= w[0], "a halving moved farther off: {errors:?}");
        }
        assert!(errors[3] <= 0.25 * errors[0], "three halvings gained less than 4x: {errors:?}");
    }
}
