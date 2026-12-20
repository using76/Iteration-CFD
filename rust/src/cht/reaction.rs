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
        pos(self.max_temperature_step, "maxTemperatureStep")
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
        let drain = if soc > 0.0 { k[4] * (1.0 - c_pe) * c_ne } else { 0.0 };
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
                let drain = if soc > 0.0 {
                    k[4] * (1.0 - 0.5 * (c_pe + c_pe1)) * (c_ne - 0.5 * d_ne) * h
                } else {
                    0.0
                };
                let soc1 = (soc * (d_pe - d_ne).exp() - drain).max(0.0);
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
        format!(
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
        )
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
        }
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
    /// time a cell at 380 K takes to cross 473.15 K, and the temperature it
    /// ends at, agree across deltaT 1, 0.5 and 0.1 s to one step.
    #[test]
    fn the_time_to_ignition_does_not_depend_on_the_step() {
        let m = nmc(0.0);
        let mut seen: Vec<(f64, f64, f64)> = Vec::new();
        for dt in [1.0, 0.5, 0.1] {
            let mut s = m.initial_state();
            let (mut t, mut at) = (380.0, f64::NAN);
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
}
