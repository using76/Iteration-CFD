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
//! ((133.26)). Without `species.cp` every member takes the case's one
//! constant `cp`, so no heat release, no enthalpy diffusion and no `cp`
//! field is registered; with it (SPEC-LIT §133.14) the energy equation's
//! `cp` field is the mixture's (133.32) and (133.17) is registered with
//! constant member `cp`. Under gravity the body force and `G_b` read the
//! virtual temperature `T_v` of (133.29) ([`VirtualTemperature`], also used
//! by `lowmach_chem::Reacting` behind its key). This module only orders the
//! library's calls, as `lowmach_chem::Reacting` does with the chemistry
//! pieces removed.
//!
//! Written from SPEC-LIT §19, §54.4, §86, §133.10, §133.11, §133.13 and
//! §133.14. No GPL-licensed source was consulted.

use ofgpu::chem::source::SpeciesEnthalpy;
use ofgpu::device::DevBuf;
use ofgpu::energy::{Energy, GasMixture, GasState};
use ofgpu::field::{GpuScalarField, GpuSurfaceScalarField};
use ofgpu::field_ops::{self, update_inlet_outlet_scalar, FieldKernels};
use ofgpu::field_setup::harvest_scalar_field;
use ofgpu::fv::{self, FvKernels};
use ofgpu::io::case_chem::{LoweredMixture, MemberCp, MemberMasses};
use ofgpu::io::case_json::LoweredScalarField;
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
    pub reserved: &'a [String],
}

fn refused(key: &str, msg: &str) -> Error {
    Error::Refused(format!("{key}: {msg} (SPEC-LIT §133.13)"))
}

/// §133.13's driver refusals (D1-D4 and D6; D5, non-zero gravity with
/// members of different molar mass, is retired by §133.14), in this order,
/// before a field is set up.
pub fn refuse_settings(mix: &LoweredMixture, shape: &MixRunShape<'_>) -> Result<()> {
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
    for n in &mix.names {
        if shape.reserved.iter().any(|r| r == n) {
            return Err(refused("species.names", &format!("\"{n}\" is also the name of a field this run writes")));
        }
    }
    Ok(())
}

/// SPEC-LIT §133.14 (133.29): the virtual temperature the body force and
/// `G_b` read, on every cell and boundary face,
/// `T_v = T (1 + Σ_k c_k (Y_k - Y0_k))`, `c_k = (1/W_k - 1/W_N)/(1/W)_ref`.
/// Built once; no allocation after [`Self::new`].
pub struct VirtualTemperature {
    tv: GpuScalarField,
    fk: FieldKernels,
    /// `[max(n_cells, n_bf)]`: one member's `c_k (Y_k + (-Y0_k))`.
    work: DevBuf<Scalar>,
    /// `[max(n_cells, n_bf)]`: `-Y0_k`, refilled per member.
    shift: DevBuf<Scalar>,
    /// `c_k`, solved order.
    c: Vec<f64>,
    /// `Y0_k`, solved order.
    y0: Vec<f64>,
    n: usize,
    nb: usize,
}

impl VirtualTemperature {
    /// `y0` the solved members' reference fractions in `mixture.names()`
    /// order; `c_k = mixture.coefficient(k) / mixture.inverse_molar_mass(y0)`.
    /// Refused by name: `y0.len() != mixture.n_solved()`, a non-finite or
    /// out-of-[0, 1] `y0`.
    pub fn new(gpu: &Gpu, m: &GpuMesh, mixture: &GasMixture, y0: &[f64]) -> Result<Self> {
        if y0.len() != mixture.n_solved() {
            return Err(Error::Config(format!(
                "species.compositionBuoyancy: {} reference fractions for {} solved members {:?} \
                 (SPEC-LIT §133.14)",
                y0.len(),
                mixture.n_solved(),
                mixture.names()
            )));
        }
        for (n, v) in mixture.names().iter().zip(y0) {
            if !(v.is_finite() && (0.0..=1.0).contains(v)) {
                return Err(Error::Config(format!(
                    "species.compositionBuoyancy: the reference fraction of \"{n}\" (species.initial) \
                     is {v}, not a mass fraction in [0, 1] (SPEC-LIT §133.14)"
                )));
            }
        }
        let inv_ref = mixture.inverse_molar_mass(y0);
        let c = (0..mixture.n_solved()).map(|k| mixture.coefficient(k) / inv_ref).collect();
        let (n, nb) = (m.n_cells, m.n_boundary_faces);
        Ok(Self {
            tv: GpuScalarField::zeros(gpu, m, "Tv")?,
            fk: FieldKernels::new(gpu)?,
            work: gpu.zeros(n.max(nb).max(1))?,
            shift: gpu.zeros(n.max(nb).max(1))?,
            c,
            y0: y0.to_vec(),
            n,
            nb,
        })
    }

    /// `T_v = T (1 + Σ_k c_k (Y_k - Y0_k))`, formed as `acc = 1; acc += c_k
    /// (Y_k + (-Y0_k))` member by member in set order; `acc *= T` - on `.f`
    /// (`n_cells`) and `.bf` (`n_boundary_faces`), from `t`'s and `species`'
    /// current values. `species` must be the set built with the same mixture
    /// order (checked by count).
    pub fn update(&mut self, gpu: &Gpu, t: &GpuScalarField, species: &Species<'_>) -> Result<()> {
        if species.n_solved() != self.c.len() {
            return Err(Error::Config(format!(
                "species.compositionBuoyancy: a set of {} solved members for {} coefficients \
                 (SPEC-LIT §133.14)",
                species.n_solved(),
                self.c.len()
            )));
        }
        let Self { tv, fk, work, shift, c, y0, n, nb } = self;
        for (len, bf) in [(*n, false), (*nb, true)] {
            let acc = if bf { &mut tv.bf } else { &mut tv.f };
            field_ops::set_field(gpu, fk, acc, 1.0 as Scalar, len)?;
            for (k, (&ck, &y0k)) in c.iter().zip(y0.iter()).enumerate() {
                let y = species.get(k).expect("k < n_solved").field();
                field_ops::copy_field(gpu, fk, work, if bf { &y.bf } else { &y.f }, len)?;
                field_ops::set_field(gpu, fk, shift, -(y0k as Scalar), len)?;
                field_ops::add_field(gpu, fk, work, shift, len)?;
                field_ops::scale_field(gpu, fk, work, ck as Scalar, len)?;
                field_ops::add_field(gpu, fk, acc, work, len)?;
            }
            field_ops::multiply_field(gpu, fk, acc, if bf { &t.bf } else { &t.f }, len)?;
        }
        Ok(())
    }

    pub fn field(&self) -> &GpuScalarField {
        &self.tv
    }

    /// `c_k`, solved order (banner, tests); no caller in the driver yet.
    #[allow(dead_code)]
    pub fn coefficients(&self) -> &[f64] {
        &self.c
    }
}

/// The solved members' `species.initial` values in `names` order, looked up
/// by name in `fields` ([`LoweredScalarField::internal_uniform`]); a missing
/// name is an [`Error::Config`] naming it.
pub(crate) fn reference_fractions(names: &[String], fields: &[LoweredScalarField]) -> Result<Vec<f64>> {
    names
        .iter()
        .map(|n| {
            fields.iter().find(|f| f.name == *n).map(|f| f64::from(f.internal_uniform)).ok_or_else(|| {
                Error::Config(format!(
                    "species.compositionBuoyancy: the solved member \"{n}\" has no species.initial \
                     field to take its reference fraction from (SPEC-LIT §133.14)"
                ))
            })
        })
        .collect()
}

/// `species.cp`'s state (SPEC-LIT §133.14): the constant-cp table, the
/// mixture cp's cell and boundary buffers and (133.17)'s source.
struct MemberCpState {
    enthalpy: SpeciesEnthalpy,
    cp_c: DevBuf<Scalar>,
    cp_b: DevBuf<Scalar>,
    /// `[n_boundary_faces]` scratch of the boundary closure below.
    work_b: DevBuf<Scalar>,
    qhd: DevBuf<Scalar>,
    /// As stated, solved order then the inert (banner).
    values: Vec<(String, f64)>,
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
    /// `species.compositionBuoyancy` as lowered (SPEC-LIT §133.14).
    buoyancy_key: bool,
    /// Whether the case's gravity is non-zero ([`Self::set_gravity`]).
    gravity_on: bool,
    /// (133.29)'s `T_v`, built by [`Self::enable_composition_buoyancy`].
    tv: Option<VirtualTemperature>,
    /// `species.cp`'s state, built by [`Self::enable_member_cp`].
    cp: Option<MemberCpState>,
    /// The case's one constant `cp`, J/(kg K) (banner).
    case_cp: Scalar,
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
            buoyancy_key: mix.composition_buoyancy,
            gravity_on: false,
            tv: None,
            cp: None,
            case_cp: ofgpu::energy::GasProperties::default().cp,
        })
    }

    /// The run's gravity state and the case's one `cp`, for the banner
    /// (SPEC-LIT §133.14): call once at setup.
    pub fn set_run(&mut self, gravity_on: bool, case_cp: Scalar) {
        self.gravity_on = gravity_on;
        self.case_cp = case_cp;
    }

    /// SPEC-LIT §133.14: build `T_v` (133.29) against the reference
    /// fractions `y0` (solved order). Call only under non-zero gravity with
    /// `species.compositionBuoyancy`.
    pub fn enable_composition_buoyancy(&mut self, gpu: &Gpu, m: &GpuMesh, y0: &[f64]) -> Result<()> {
        self.tv = Some(VirtualTemperature::new(gpu, m, &self.mixture, y0)?);
        self.gravity_on = true;
        Ok(())
    }

    /// SPEC-LIT §133.14: `species.cp` - the constant-cp table
    /// ([`SpeciesEnthalpy::with_constant_cp`], solved order then the inert),
    /// the cell/boundary cp buffers and (133.17)'s buffer, and the energy
    /// registry's meters. Refused by name: a `cp` whose names are not the
    /// set's, in order.
    pub fn enable_member_cp(&mut self, gpu: &Gpu, m: &GpuMesh, cp: &MemberCp, energy: &mut Energy<'_>) -> Result<()> {
        let same_order = cp.solved.len() == self.species.n_solved()
            && cp.solved.iter().zip(self.species.names()).all(|((a, _), b)| a == b)
            && cp.inert.0 == self.species.inert_name();
        if !same_order {
            return Err(Error::Config(format!(
                "species.cp: {cp:?} is not in the solved order {:?} + {} (SPEC-LIT §133.14)",
                self.species.names(),
                self.species.inert_name()
            )));
        }
        let mut values: Vec<(String, f64)> = cp.solved.clone();
        values.push(cp.inert.clone());
        let v: Vec<f64> = values.iter().map(|(_, c)| *c).collect();
        let enthalpy = SpeciesEnthalpy::with_constant_cp(gpu, m, &v, &self.species)?;
        let (n, nb) = (m.n_cells, m.n_boundary_faces);
        let z = |len: usize| gpu.upload(&vec![0.0 as Scalar; len.max(1)]);
        self.cp = Some(MemberCpState { enthalpy, cp_c: z(n)?, cp_b: z(nb)?, work_b: z(nb)?, qhd: z(n)?, values });
        energy.sources_mut().use_meters(gpu)
    }

    /// (133.29) from the current `T` and `Y`; a no-op without `T_v`.
    pub fn update_virtual_temperature(&mut self, gpu: &Gpu, t: &GpuScalarField) -> Result<()> {
        match self.tv.as_mut() {
            Some(tv) => tv.update(gpu, t, &self.species),
            None => Ok(()),
        }
    }

    /// The temperature the body force and `G_b` read: `T_v` when built,
    /// else `t`.
    pub fn buoyancy_temperature<'a>(&'a self, t: &'a GpuScalarField) -> &'a GpuScalarField {
        self.tv.as_ref().map_or(t, VirtualTemperature::field)
    }

    /// A no-op without `species.cp`; else, in the reacting route's order:
    /// (133.32)'s mixture cp into the energy equation's cp field, then
    /// (133.17) with the laminar `D_k` registered on the metered registry.
    pub fn register_energy(&mut self, gpu: &Gpu, m: &GpuMesh, energy: &mut Energy<'_>, gas: &GasState) -> Result<()> {
        let Some(st) = self.cp.as_mut() else { return Ok(()) };
        st.enthalpy.mixture_cp(gpu, &self.species, energy.field(), &mut st.cp_c, &mut st.cp_b)?;
        // The boundary faces in (133.32)'s closure form, `cp_N + sum_k
        // (cp_k - cp_N) Y_k,b`, from the solved members' faces only: the
        // inert field's faces are zero-gradient (`Species` builds it with
        // the default kinds), so at a fixedValue inflow `Y_N,b` is the cell's
        // value, not `1 - sum_k Y_k,b`, and `mixture_cp`'s face sum would
        // not be the inflow's cp. The cells keep `mixture_cp`'s sum.
        let nb = m.n_boundary_faces;
        let cp_n = st.values.last().expect("the inert's cp").1;
        field_ops::set_field(gpu, &self.fk, &mut st.cp_b, cp_n as Scalar, nb)?;
        for (k, (_, cp_k)) in st.values[..st.values.len() - 1].iter().enumerate() {
            let y = self.species.get(k).expect("k < n_solved").field();
            field_ops::copy_field(gpu, &self.fk, &mut st.work_b, &y.bf, nb)?;
            field_ops::scale_field(gpu, &self.fk, &mut st.work_b, (cp_k - cp_n) as Scalar, nb)?;
            field_ops::add_field(gpu, &self.fk, &mut st.cp_b, &st.work_b, nb)?;
        }
        energy.set_cp_field(gpu, &st.cp_c, &st.cp_b)?;
        st.enthalpy.diffusion_source(gpu, m, &self.species, energy.field(), &gas.rho().f, &mut st.qhd)?;
        energy.sources_mut().register_enthalpy_diffusion(gpu, &st.qhd)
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
    /// registered on the energy equation here; `species.cp`'s registrations
    /// are [`Self::register_energy`]'s.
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
        let buoyancy = if !self.gravity_on {
            "composition buoyancy: no gravity".to_string()
        } else if self.tv.is_some() {
            "composition buoyancy on (T_v, reference species.initial at TRef, SPEC-LIT §133.14)".to_string()
        } else {
            debug_assert!(!self.buoyancy_key);
            "composition buoyancy off (species.compositionBuoyancy false): the body force reads T only".to_string()
        };
        let cp = match &self.cp {
            None => format!("cp {} J/(kg K) for every member", self.case_cp),
            Some(st) => {
                let v: Vec<String> = st.values.iter().map(|(n, c)| format!("{n} {c}")).collect();
                format!(
                    "cp per member (species.cp) {} J/(kg K), mixture cp = sum Y cp, (133.17) with \
                     laminar D; k_eff's turbulent part and the thermal wall function read the case cp",
                    v.join(", ")
                )
            }
        };
        format!(
            "non-reacting mixture (SPEC-LIT §133.13): {} solved species + inert {}, mass-weighted \
             (§86), D_k from {} to {} m2/s, Sc_t {}, {buoyancy}, {cp}",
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
