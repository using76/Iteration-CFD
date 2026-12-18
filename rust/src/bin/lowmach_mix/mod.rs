// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! `ofgpu-lowmach`'s non-reacting mixture - SPEC-LIT §133.13 (T20-SPC-01).
//!
//! A JSONC case whose `species` block lowers without a `chemistry` or a
//! `combustion` block (`io::case_chem::lower_species_route`) runs here as a
//! variable-density mixture with no reactions: §19/§86's [`Species`]
//! (mass-weighted, the inert member closed by `1 - sum`), §133.10's
//! [`GasMixture`] in `rho` (133.20), in the constraint (133.21) and in the
//! sealed `p0` (133.22), and (133.24)'s diffusion half as the molar change,
//! formed from the conductance the species equation itself assembles
//! ((133.26)). Every member takes the case's one constant `cp`, so no heat
//! release, no enthalpy diffusion and no `cp` field is registered. This
//! module only orders the library's calls, as `lowmach_chem::Reacting` does
//! with the chemistry pieces removed.
//!
//! Written from SPEC-LIT §19, §86, §133.10, §133.11 and §133.13. No
//! GPL-licensed source was consulted.

use ofgpu::device::DevBuf;
use ofgpu::energy::{GasMixture, GasState};
use ofgpu::field::{GpuScalarField, GpuSurfaceScalarField};
use ofgpu::field_ops::{self, update_inlet_outlet_scalar, FieldKernels};
use ofgpu::field_setup::harvest_scalar_field;
use ofgpu::fv::{self, FvKernels};
use ofgpu::io::case_chem::{LoweredMixture, MemberMasses};
use ofgpu::io::fields::RawScalarField;
use ofgpu::io::DivEntry;
use ofgpu::species::{Species, SpeciesCoeffs, SPECIES_BC_NAMES};
use ofgpu::timescheme::DdtScheme;
use ofgpu::turbulence::{FlowState, TurbKernels, TurbulenceControls};
use ofgpu::{Error, Gpu, GpuMesh, HostMesh, Result, Scalar};

use crate::lowmach_chem::calculated_seed;

/// The run settings §133.13 refuses with a non-reacting species case, by
/// name, before a field is set up. `reserved` is every other field the run
/// may write.
pub struct MixRunShape<'a> {
    pub transient: bool,
    pub ddt: DdtScheme,
    /// `-restartFrom`, `-restartWrite` or an output restart series.
    pub restart: bool,
    /// A motion block or `-rigidBody`.
    pub motion: bool,
    /// `physics.gravity` as lowered.
    pub gravity: [f64; 3],
    pub reserved: &'a [String],
}

fn refused(key: &str, msg: &str) -> Error {
    Error::Refused(format!("{key}: {msg} (SPEC-LIT §133.13)"))
}

/// §133.13's driver refusals (D1-D6), in this order, before a field is set
/// up.
pub fn refuse_settings(mix: &LoweredMixture, masses: &MemberMasses, shape: &MixRunShape<'_>) -> Result<()> {
    if !shape.transient {
        return Err(refused(
            "species",
            "a steady run with a non-reacting species case: the mass-weighted species and the \
             mixture density are run transient only until T20-SPC-03; run it with -endTime and \
             -deltaT",
        ));
    }
    if shape.ddt != DdtScheme::Euler {
        return Err(refused(
            "numerics.ddt",
            &format!(
                "{:?} with a non-reacting species case: the species and the mixture density keep \
                 one old level, so only Euler is run",
                shape.ddt
            ),
        ));
    }
    if shape.restart {
        return Err(refused(
            "restart",
            "a checkpoint (-restartFrom, -restartWrite or an output restart series) with a species \
             case: the .mcr format carries no mass fractions (T20-SPC-03)",
        ));
    }
    if shape.motion {
        return Err(refused(
            "motion",
            "a moving mesh with a species case: the species equations are not run on the ALE flux",
        ));
    }
    if shape.gravity.iter().any(|g| *g != 0.0) {
        let (xn, xw) = (&masses.inert.0, masses.inert.1);
        if let Some((n, w)) = masses.solved.iter().find(|(_, w)| *w != xw) {
            return Err(refused(
                "physics.gravity",
                &format!(
                    "non-zero with members whose molar masses differ ({n} {w} vs inert {xn} {xw}): \
                     the body force reads T only (densityRatio, SPEC-LIT §121.7), so the \
                     composition's buoyancy would be dropped; set gravity [0, 0, 0] until \
                     T20-SPC-02 makes the body force read the mixture density"
                ),
            ));
        }
    }
    for n in &mix.names {
        if shape.reserved.iter().any(|r| r == n) {
            return Err(refused("species.names", &format!("\"{n}\" is also the name of a field this run writes")));
        }
    }
    Ok(())
}

/// The non-reacting state of one run, and the pieces of §133.13's step.
pub struct Mixing<'m> {
    /// The mixture of the species set, handed to `GasState::use_mixture`.
    pub mixture: GasMixture,
    species: Species<'m>,
    fk: FieldKernels,
    fvk: FvKernels,
    tk: TurbKernels,
    /// Per solved member, `[n]`: (133.24)'s diffusion half, kg/(m3 s).
    net: Vec<DevBuf<Scalar>>,
    rho_face: GpuSurfaceScalarField,
    gamma: GpuSurfaceScalarField,
    flux: GpuSurfaceScalarField,
    /// Per solved member, the laminar diffusivity `D_k`, m2/s.
    d: Vec<Scalar>,
    sct: Scalar,
    /// Per solved member, the raw field it was set up from (its patch types).
    seeds: Vec<RawScalarField>,
}

impl<'m> Mixing<'m> {
    /// Build the set: one mass-weighted species equation per solved member,
    /// set up from `raws` (in the solved order), with `D_k` the case's `D`
    /// or `nu/Sc` and `Sc_t` the case's; the mixture from `masses`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu: &Gpu,
        hm: &HostMesh,
        m: &'m GpuMesh,
        mix: &LoweredMixture,
        masses: &MemberMasses,
        raws: Vec<RawScalarField>,
        nu: Scalar,
        ctrl: TurbulenceControls,
        conv: DivEntry,
    ) -> Result<Self> {
        if mix.diffusivity.len() + 1 != mix.names.len() {
            return Err(Error::Config(format!(
                "species: {} diffusivities for {} members (SPEC-LIT §133.13)",
                mix.diffusivity.len(),
                mix.names.len()
            )));
        }
        // One coefficient set per entry of `names`, as `Species::new` indexes
        // them; the inert member's is skipped there (it is not transported).
        let sc_t = mix.sct as Scalar;
        let mut solved_d = mix.diffusivity.iter();
        let coeffs: Vec<SpeciesCoeffs> = mix
            .names
            .iter()
            .map(|n| {
                if *n == mix.inert {
                    SpeciesCoeffs { sc_t, ..SpeciesCoeffs::default() }
                } else {
                    let d = solved_d.next().expect("one diffusivity per solved member, checked above");
                    SpeciesCoeffs { d: d.d(f64::from(nu)) as Scalar, sc_t }
                }
            })
            .collect();
        let mut species = Species::new(gpu, hm, m, &mix.names, &coeffs, &mix.inert, nu, ctrl)?;
        species.set_convection(conv);
        species.use_mass_weighting(gpu)?;
        let ns = species.n_solved();
        if raws.len() != ns {
            return Err(Error::Config(format!(
                "species: {} fields for {ns} solved species (SPEC-LIT §133.13)",
                raws.len()
            )));
        }
        // SPEC-LIT 120.15: a member's species boundary conditions are
        // lowered by the set; without one this is setup_scalar_field.
        for (i, raw) in raws.iter().enumerate() {
            species.setup_member(gpu, hm, i, raw)?;
        }
        species.initialise(gpu)?;
        let fk = FieldKernels::new(gpu)?;
        for i in 0..ns {
            field_ops::seed_old_time(gpu, &fk, species.get_mut(i).expect("i < n_solved").field_mut())?;
        }
        let same_order = masses.solved.len() == ns
            && masses.solved.iter().zip(species.names()).all(|((a, _), b)| a == b)
            && masses.inert.0 == species.inert_name();
        if !same_order {
            return Err(Error::Config(format!(
                "species: the molar masses {masses:?} are not in the solved order {:?} + {} \
                 (SPEC-LIT §133.13)",
                species.names(),
                species.inert_name()
            )));
        }
        let solved: Vec<(&str, f64)> = masses.solved.iter().map(|(n, w)| (n.as_str(), *w)).collect();
        let mixture = GasMixture::new(&solved, (masses.inert.0.as_str(), masses.inert.1))?;
        let d = (0..ns).map(|i| species.diffusivity(i).expect("i < n_solved")).collect();
        let n = m.n_cells;
        let mut net = Vec::with_capacity(ns);
        for _ in 0..ns {
            net.push(gpu.upload(&vec![0.0 as Scalar; n.max(1)])?);
        }
        Ok(Self {
            mixture,
            species,
            fk,
            fvk: FvKernels::new(gpu)?,
            tk: TurbKernels::new(gpu)?,
            net,
            rho_face: GpuSurfaceScalarField::zeros(gpu, m, "rhof")?,
            gamma: GpuSurfaceScalarField::zeros(gpu, m, "gammaY")?,
            flux: GpuSurfaceScalarField::zeros(gpu, m, "fluxY")?,
            d,
            sct: sc_t,
            seeds: raws,
        })
    }

    /// The solved members' fields, in [`GasMixture::names`] order.
    fn ys(&self) -> Vec<&GpuScalarField> {
        (0..self.species.n_solved())
            .map(|i| self.species.get(i).expect("i < n_solved").field())
            .collect()
    }

    /// Open a time step (from the second on) through the levels' one owner,
    /// `ScalarTransport` (SPEC-LIT 13.3, `Species::begin_time_step`), so
    /// (133.20)'s old levels hold the step's opening `Y`; the next species
    /// correct uses that opening instead of rotating again.
    pub fn open_step(&mut self, gpu: &Gpu) -> Result<()> {
        self.species.begin_time_step(gpu)
    }

    /// The species' `inletOutlet` faces switch on the previous flux, as
    /// `T`'s do.
    pub fn update_inlet_outlet(&mut self, gpu: &Gpu, phi: &GpuSurfaceScalarField) -> Result<()> {
        for i in 0..self.species.n_solved() {
            let st = self.species.get_mut(i).expect("i < n_solved");
            update_inlet_outlet_scalar(gpu, &self.fk, st.field_mut(), phi)?;
        }
        Ok(())
    }

    /// (133.19)-(133.20).
    pub fn update_density(&self, gpu: &Gpu, gas: &mut GasState, t: &GpuScalarField) -> Result<()> {
        gas.update_density_mixture(gpu, t, &self.ys())
    }

    /// (133.26), the molar change of (133.21): per solved member
    /// `S_k = (1/V) sum_f rho_f (D_k + nu_t,f/Sc_t) |S_f| snGrad(Y_k)`, with
    /// the conductance the species equation assembles (`face_diffusivity`
    /// on its own coefficients, times the linear face density). Nothing is
    /// registered on the energy equation: every member has the case's `cp`.
    pub fn before_flow(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        gas: &mut GasState,
        nut: &GpuScalarField,
        nu: Scalar,
    ) -> Result<()> {
        let nf = m.n_internal_faces;
        let nb = m.n_boundary_faces;
        fv::interpolate_linear(gpu, &self.fvk, &mut self.rho_face, gas.rho(), m)?;
        for i in 0..self.species.n_solved() {
            let Self { species, fk, fvk, tk, rho_face, gamma, flux, net, .. } = self;
            let st = species.get(i).expect("i < n_solved");
            let c = st.coeffs();
            ofgpu::turbulence::face_diffusivity(
                gpu,
                tk,
                &mut gamma.f,
                &mut gamma.bf,
                nut,
                m,
                c.alpha_laminar(nu),
                c.r_prt(),
            )?;
            field_ops::multiply_field(gpu, fk, &mut gamma.f, &rho_face.f, nf)?;
            field_ops::multiply_field(gpu, fk, &mut gamma.bf, &rho_face.bf, nb)?;
            fv::sn_grad_flux(gpu, fvk, flux, st.field(), &gamma.f, &gamma.bf, m)?;
            fv::fvc_div_surface(gpu, fvk, &mut net[i], flux, m)?;
        }
        let refs: Vec<&DevBuf<Scalar>> = self.net.iter().collect();
        gas.set_molar_change(gpu, &refs)
    }

    /// The species equations on the flux the pressure solve made, in
    /// `d(rho Y)/dt` with the density of this step.
    pub fn correct_species(
        &mut self,
        gpu: &Gpu,
        flow: &FlowState,
        nut: &GpuScalarField,
        gas: &GasState,
    ) -> Result<()> {
        self.species.correct_with_density(gpu, flow, nut, Some(gas.rho()))?;
        Ok(())
    }

    /// Whether every solved field holds finite values.
    pub fn finite(&self, gpu: &Gpu) -> Result<bool> {
        for y in self.ys() {
            if !gpu.download(&y.f)?.iter().all(|v| v.is_finite()) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// `T`, `rho` and every field of [`Self::field_names`], downloaded at
    /// full precision.
    pub fn snapshot(&self, gpu: &Gpu, t: &GpuScalarField, gas: &GasState) -> Result<Vec<(String, Vec<Scalar>)>> {
        let mut v = vec![("T".to_string(), gpu.download(&t.f)?), ("rho".to_string(), gpu.download(&gas.rho().f)?)];
        for (i, name) in self.species.names().iter().enumerate() {
            v.push((name.clone(), gpu.download(&self.species.get(i).expect("i < n_solved").field().f)?));
        }
        v.push((self.species.inert_name().to_string(), gpu.download(&self.species.inert().f)?));
        Ok(v)
    }

    /// The names [`Self::output`] writes, in order: the solved members, then
    /// the inert one.
    pub fn field_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.species.names().to_vec();
        v.push(self.species.inert_name().to_string());
        v
    }

    /// Every field of [`Self::field_names`], harvested for the writers.
    pub fn output(&self, gpu: &Gpu, hm: &HostMesh) -> Result<Vec<(String, RawScalarField)>> {
        const NONE: &str = "[0 0 0 0 0 0 0]";
        let mut out = Vec::with_capacity(self.seeds.len() + 1);
        for (i, seed) in self.seeds.iter().enumerate() {
            let mut r = seed.types_only();
            // SPEC-LIT 120.15: a baffle's partner is part of its entry, and
            // types_only keeps the type and the extra entries only.
            for (key, spec) in &seed.boundary {
                if let Some(dst) = r.boundary.get_mut(key) {
                    if SPECIES_BC_NAMES.contains(&spec.type_name.as_str()) {
                        dst.neighbour_patch.clone_from(&spec.neighbour_patch);
                    }
                }
            }
            harvest_scalar_field(gpu, &mut r, self.species.get(i).expect("i < n_solved").field(), hm)?;
            r.dimensions = NONE.to_string();
            out.push((self.species.names()[i].clone(), r));
        }
        let mut r = calculated_seed(&self.seeds[0]);
        harvest_scalar_field(gpu, &mut r, self.species.inert(), hm)?;
        r.dimensions = NONE.to_string();
        out.push((self.species.inert_name().to_string(), r));
        Ok(out)
    }

    /// One line for the start-up banner.
    pub fn describe(&self) -> String {
        format!(
            "non-reacting mixture (SPEC-LIT §133.13): {} solved species + inert {}, mass-weighted \
             (§86), D_k from {} to {} m2/s, Sc_t {}, cp constant for every member, composition \
             buoyancy not applied (T20-SPC-02)",
            self.species.n_solved(),
            self.species.inert_name(),
            self.d.iter().fold(Scalar::INFINITY, |a, &b| a.min(b)),
            self.d.iter().fold(0.0 as Scalar, |a, &b| a.max(b)),
            self.sct,
        )
    }
}

#[cfg(test)]
mod tests;
