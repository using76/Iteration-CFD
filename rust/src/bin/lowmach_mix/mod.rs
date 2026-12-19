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
//! SPEC-LIT §133.15 (T20-SPC-03) adds `species.sources` ((133.33)-(133.35):
//! `mdot''' = massFlow/V_box` on the reaction source, its molar change and
//! the explicit dilution of every other member), `species.regions` (applied
//! to the raw fields before [`Mixing::new`]), `uniformFixedValue` inlets on
//! §120.1's timed path with one clock ([`Mixing::advance_boundaries`]),
//! steady runs, and the solved members in the `.mcr` checkpoint by name
//! ([`Mixing::restart_fields`], [`Mixing::restore`]).
//!
//! SPEC-LIT §133.18 (T20-SPC-06b) adds `species.transport.model:
//! "mixtureAveraged"` ([`Mixing::enable_mixture_averaged`]): every outer
//! iteration each member's `D_km` from the Lennard-Jones route (§133.17,
//! [`Mixing::update_diffusivities`]) into the species' laminar-diffusivity
//! hook, and in [`Mixing::before_flow`] the Hirschfelder-Curtiss fluxes with
//! the mass correction (133.45)-(133.47): the `ln Wbar` term and the
//! correction explicit in `su`, both in the molar change.
//!
//! Written from SPEC-LIT §19, §54.4, §86, §120.1, §133.10, §133.11, §133.13,
//! §133.14, §133.15, §133.17 and §133.18. No GPL-licensed source was consulted.

use ofgpu::chem::source::SpeciesEnthalpy;
use ofgpu::chem::transport::{LennardJones, LennardJonesSet};
use ofgpu::device::DevBuf;
use ofgpu::energy::{Energy, GasMixture, GasState};
use ofgpu::field::{GpuScalarField, GpuSurfaceScalarField};
use ofgpu::field_ops::{self, update_inlet_outlet_scalar, FieldKernels};
use ofgpu::field_setup::{harvest_scalar_field, setup_scalar_field_timed, BcInputs, F1Setup, TimedBcs};
use ofgpu::function1::{F1Clock, F1Kernels};
use ofgpu::fv::{self, FvKernels};
use ofgpu::io::case_chem::{LoweredMixture, LoweredSpeciesSource, MemberCp, MemberMasses};
use ofgpu::io::case_json::LoweredScalarField;
use ofgpu::io::fields::RawScalarField;
use ofgpu::io::DivEntry;
use ofgpu::mixdiff::{self, MixDiffKernels, MixDiffOut, MixDiffTable};
use ofgpu::restart::{RestartData, RestartField};
use ofgpu::species::{Species, SpeciesCoeffs, SPECIES_BC_NAMES};
use ofgpu::timescheme::DdtScheme;
use ofgpu::turbulence::{FlowState, TurbKernels, TurbulenceControls};
use ofgpu::{Error, Gpu, GpuMesh, HostMesh, Result, Scalar};

use crate::common::{find_restart_field, restart_scalar};
use crate::lowmach_chem::calculated_seed;

/// The run settings §133.13 and §133.15 refuse with a non-reacting species
/// case, by name, before a field is set up. `reserved` is every other field
/// the run may write or checkpoint.
pub struct MixRunShape<'a> {
    pub transient: bool,
    pub ddt: DdtScheme,
    /// `-sealed`: a closed domain whose `p0` follows its mass (D8).
    pub sealed: bool,
    /// A motion block or `-rigidBody`.
    pub motion: bool,
    pub reserved: &'a [String],
}

fn refused(key: &str, msg: &str) -> Error {
    Error::Refused(format!("{key}: {msg} (SPEC-LIT §133.13)"))
}

fn refused15(key: &str, msg: &str) -> Error {
    Error::Refused(format!("{key}: {msg} (SPEC-LIT §133.15)"))
}

/// §133.13's and §133.15's driver refusals, in this order, before a field
/// is set up: D2 (a transient ddt other than Euler), D4, D6, D7 and D8. D1
/// (steady runs) and D3 (checkpoints) are retired by §133.15 and D5 by
/// §133.14; their numbers stay unused.
pub fn refuse_settings(mix: &LoweredMixture, shape: &MixRunShape<'_>) -> Result<()> {
    if shape.transient && shape.ddt != DdtScheme::Euler {
        return Err(refused(
            "numerics.ddt",
            &format!(
                "{:?} with a non-reacting species case: the species and the mixture density keep \
                 one old level, so only Euler is run",
                shape.ddt
            ),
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
    if !shape.transient && mix.timed {
        return Err(refused15(
            "species.patches",
            "a steady run with a uniformFixedValue table inlet: a steady run has no time for the \
             table; run it with -endTime and -deltaT, or state a fixedValue",
        ));
    }
    if !shape.transient && shape.sealed && !mix.sources.is_empty() {
        return Err(refused15(
            "species.sources",
            "a steady run on a sealed domain (-sealed) with a volume source: the mass the source \
             adds has no outlet, so there is no steady state; run it with -endTime and -deltaT, \
             or open the domain",
        ));
    }
    Ok(())
}

/// The run's time, for the time-varying inlets (SPEC-LIT §120.1, §133.15):
/// `t_start` the run's `t0` (0, or the checkpoint's time), `dt` the f64 the
/// driver adds to its clock each step.
pub struct MixClock<'a> {
    pub t_start: f64,
    pub t_end: f64,
    pub dt: f64,
    pub case_dir: Option<&'a std::path::Path>,
}

/// One `species.sources` entry on the device (SPEC-LIT §133.15).
struct SourceEntry {
    /// The member, in the solved order.
    index: usize,
    /// `[n]`: `mdot'''` on the box's cells, 0 elsewhere, kg/(m3 s).
    rate: DevBuf<Scalar>,
    /// (133.35)'s `f_k = (1/W_N)/(1/W_k - 1/W_N)`.
    factor: Scalar,
    /// The member's name, `massFlow`, the cell count and `V_box` (banner).
    name: String,
    mass_flow: f64,
    cells: usize,
    volume: f64,
}

/// (133.33)-(133.35)'s state, built by [`Mixing::enable_sources`].
struct SourceState {
    entries: Vec<SourceEntry>,
    /// `[n]`: `Σ mdot'''` over the entries.
    total: DevBuf<Scalar>,
    /// `[n]`: scratch.
    work: DevBuf<Scalar>,
}

/// The members set up on the timed path and their one clock (SPEC-LIT
/// §120.1, §133.15 decision 4.8).
struct TimedState {
    k: F1Kernels,
    clock: F1Clock,
    /// `(solved index, its timed patches)`.
    members: Vec<(usize, TimedBcs)>,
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

/// SPEC-LIT §133.18's state, built by [`Mixing::enable_mixture_averaged`]:
/// every array is allocated there, none after (§81). Members are in
/// [`GasMixture`] order, the solved ones then the inert.
struct MixtureAveraged {
    names: Vec<String>,
    k: MixDiffKernels,
    table: MixDiffTable,
    /// (133.42)-(133.44) over the cells and over the boundary faces.
    out_c: MixDiffOut,
    out_b: MixDiffOut,
    /// Per member, `D_km` on every cell and boundary face, m2/s.
    d: Vec<GpuScalarField>,
    /// The closed inert `clamp(1 - Σ_i Y_i, 0, 1)` and `ln Wbar`, cells and
    /// faces; their faces are held as fixed values (`fr` 1, `refValue` the
    /// face), so `snGrad` reads them as the evaluated faces they are.
    y_inert: GpuScalarField,
    ln_wbar: GpuScalarField,
    /// Per member, (133.46)'s `F_j`, `G_j`, `Y_j,f` and `E_j` of the last
    /// [`Mixing::before_flow`].
    f: Vec<GpuSurfaceScalarField>,
    g: Vec<GpuSurfaceScalarField>,
    yf: Vec<GpuSurfaceScalarField>,
    e: Vec<GpuSurfaceScalarField>,
    /// (133.46)'s `C_f`, and scratch.
    c: GpuSurfaceScalarField,
    work: GpuSurfaceScalarField,
    /// `[n_local]`: `div(E_k)`, then its negative.
    div: DevBuf<Scalar>,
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
    /// `species.sources` (SPEC-LIT §133.15), built by [`Self::enable_sources`].
    sources: Option<SourceState>,
    /// The time-varying inlets (SPEC-LIT §133.15 decision 4.8); `None`
    /// without a non-empty [`TimedBcs`].
    timed: Option<TimedState>,
    /// `species.transport.model: "mixtureAveraged"` (SPEC-LIT §133.18),
    /// built by [`Self::enable_mixture_averaged`].
    ma: Option<MixtureAveraged>,
}

impl<'m> Mixing<'m> {
    /// Build the set: one mass-weighted species equation per solved member,
    /// set up from `raws` (in the solved order), with `D_k` the case's `D`
    /// or `nu/Sc` and `Sc_t` the case's; the mixture from `masses`. A member
    /// with a `uniformFixedValue` patch is set up on §120.1's timed path at
    /// `clock`'s start; the others through `Species::setup_member`.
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
        clock: &MixClock<'_>,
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
        // SPEC-LIT §133.15 decision 4.8: a member with a uniformFixedValue
        // patch takes §120.1's timed setup (no species boundary condition
        // rides with it on this route); every other member is unchanged.
        let f1 = F1Setup { t_start: clock.t_start, t_end: clock.t_end, case_dir: clock.case_dir };
        let mut timed_members = Vec::new();
        for (i, raw) in raws.iter().enumerate() {
            if raw.boundary.values().any(|p| p.type_name == "uniformFixedValue") {
                let field = species.get_mut(i).expect("i < n_solved").field_mut();
                let t = setup_scalar_field_timed(gpu, field, raw, hm, BcInputs::default(), &f1)?;
                if !t.is_empty() {
                    timed_members.push((i, t));
                }
            } else {
                species.setup_member(gpu, hm, i, raw)?;
            }
        }
        let timed = if timed_members.is_empty() {
            None
        } else {
            Some(TimedState {
                k: F1Kernels::new(gpu)?,
                clock: F1Clock::new(gpu, clock.t_start, clock.dt)?,
                members: timed_members,
            })
        };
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
            sources: None,
            timed,
            ma: None,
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

    /// SPEC-LIT §133.15 (133.33)-(133.35): per entry the rate on its cells
    /// ([`LoweredSpeciesSource::rates`], uploaded as `Scalar`), the member
    /// and `f_k = inverse_molar_mass(&[]) / coefficient(k)`, the per-cell
    /// total `Σ mdot'''` (device adds in file order) and one work buffer;
    /// then `Species::use_reaction_sources`. Allocates here only (§81). Call
    /// once, after [`Self::new`], only when sources exist. Refused by name
    /// (S1): a member whose molar mass is the inert member's; (S2): a box
    /// that selects no cell.
    pub fn enable_sources(&mut self, gpu: &Gpu, hm: &HostMesh, sources: &[LoweredSpeciesSource]) -> Result<()> {
        let n = hm.n_cells;
        let mut entries = Vec::with_capacity(sources.len());
        for s in sources {
            let c = self.mixture.coefficient(s.index);
            if c == 0.0 {
                return Err(refused15(
                    &format!("species.sources[{}]", s.entry),
                    &format!(
                        "\"{}\" and the inert member \"{}\" have one molar mass, so (133.35)'s \
                         (1/W_N)/(1/W_k - 1/W_N) is undefined; name a member of another molar mass",
                        s.species,
                        self.species.inert_name()
                    ),
                ));
            }
            let r = s.rates(hm)?;
            let mut host = vec![0.0 as Scalar; n.max(1)];
            for &cell in &r.cells {
                host[cell] = r.rate as Scalar;
            }
            entries.push(SourceEntry {
                index: s.index,
                rate: gpu.upload(&host)?,
                factor: (self.mixture.inverse_molar_mass(&[]) / c) as Scalar,
                name: s.species.clone(),
                mass_flow: s.mass_flow,
                cells: r.cells.len(),
                volume: r.volume,
            });
        }
        let mut total: DevBuf<Scalar> = gpu.zeros(n.max(1))?;
        for e in &entries {
            field_ops::add_field(gpu, &self.fk, &mut total, &e.rate, n)?;
        }
        let work = gpu.zeros(n.max(1))?;
        if !self.species.has_reaction_sources() {
            self.species.use_reaction_sources(gpu)?;
        }
        self.sources = Some(SourceState { entries, total, work });
        Ok(())
    }

    /// SPEC-LIT §133.18: `species.transport.model: "mixtureAveraged"`. The
    /// [`LennardJonesSet`] of `lj` (every member, by name) in [`GasMixture`]
    /// order with `masses`' molar masses, its [`MixDiffTable`], every array
    /// [`Self::update_diffusivities`] and [`Self::before_flow`] use, the
    /// laminar-diffusivity hook on every solved member and their sources
    /// `su` (kept if [`Self::enable_sources`] made them). Call once, after
    /// [`Self::new`] and the restore, before `enable_sources`. Refused by
    /// name: a member `lj` does not carry.
    pub fn enable_mixture_averaged(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        lj: &[(String, LennardJones)],
        masses: &MemberMasses,
    ) -> Result<()> {
        let (mut names, mut w, mut c) = (Vec::new(), Vec::new(), Vec::new());
        for (n, wk) in masses.solved.iter().chain(std::iter::once(&masses.inert)) {
            let Some((_, v)) = lj.iter().find(|(a, _)| a == n) else {
                return Err(Error::Refused(format!(
                    "species.transport.lennardJones: \"{n}\" has no constants (SPEC-LIT §133.18)"
                )));
            };
            names.push(n.clone());
            w.push(*wk);
            c.push(*v);
        }
        let set = LennardJonesSet::new(&names, &w, &c)?;
        let table = MixDiffTable::new(gpu, &set)?;
        let (nn, nb) = (names.len(), m.n_boundary_faces);
        let fixed = |name: &str| -> Result<GpuScalarField> {
            let mut f = GpuScalarField::zeros(gpu, m, name)?;
            field_ops::set_field(gpu, &self.fk, &mut f.fr, 1.0 as Scalar, nb)?;
            Ok(f)
        };
        let y_inert = fixed("maYInert")?;
        let ln_wbar = fixed("maLnWbar")?;
        let mut d = Vec::with_capacity(nn);
        for n in &names {
            d.push(GpuScalarField::zeros(gpu, m, &format!("{n}Dm"))?);
        }
        let surf = |tag: &str| -> Result<Vec<GpuSurfaceScalarField>> {
            names.iter().map(|n| GpuSurfaceScalarField::zeros(gpu, m, &format!("{n}{tag}"))).collect()
        };
        let (f, g, yf, e) = (surf("maF")?, surf("maG")?, surf("maYf")?, surf("maE")?);
        let ma = MixtureAveraged {
            k: MixDiffKernels::new(gpu)?,
            out_c: MixDiffOut::new(gpu, &table, m.n_cells)?,
            out_b: MixDiffOut::new(gpu, &table, nb)?,
            table,
            d,
            y_inert,
            ln_wbar,
            f,
            g,
            yf,
            e,
            c: GpuSurfaceScalarField::zeros(gpu, m, "maC")?,
            work: GpuSurfaceScalarField::zeros(gpu, m, "maWork")?,
            div: gpu.zeros(m.n_local())?,
            names,
        };
        self.species.use_laminar_diffusivity(gpu)?;
        if !self.species.has_reaction_sources() {
            self.species.use_reaction_sources(gpu)?;
        }
        self.ma = Some(ma);
        Ok(())
    }

    /// SPEC-LIT §133.18: (133.42)-(133.44) on the cells (`t.f` and the solved
    /// `f`) and on the boundary faces (`t.bf`, the solved `bf`) at the run's
    /// `p0`, each followed by its one status read (`mixdiff::max_status`, a
    /// host read: the driver captures no CUDA graph around it); refused by
    /// name when a `T` is below the 200 K floor or not finite. Then every
    /// member's `D_km`, the closed inert and `ln Wbar` into their fields and
    /// each solved member's `D_km` into its laminar field. A no-op (no
    /// launch) without the model.
    pub fn update_diffusivities(&mut self, gpu: &Gpu, m: &GpuMesh, t: &GpuScalarField, gas: &GasState) -> Result<()> {
        let Self { species, fk, ma, .. } = self;
        let Some(ma) = ma.as_mut() else { return Ok(()) };
        let ns = species.n_solved();
        for (bf, len) in [(false, m.n_cells), (true, m.n_boundary_faces)] {
            let ys: Vec<&DevBuf<Scalar>> = (0..ns)
                .map(|i| {
                    let y = species.get(i).expect("i < n_solved").field();
                    if bf { &y.bf } else { &y.f }
                })
                .collect();
            let tv = if bf { &t.bf } else { &t.f };
            let out = if bf { &mut ma.out_b } else { &mut ma.out_c };
            mixdiff::mixture_diffusivity(gpu, &ma.k, &ma.table, tv, &ys, gas.p0(), len, out)?;
            let (max, first) = mixdiff::max_status(gpu, &ma.k, out, len)?;
            if max != 0 {
                let at = if bf { format!("boundary face {first}") } else { format!("cell {first}") };
                let v = gpu.download(tv)?[first];
                let why = if v.is_finite() { "is below" } else { "is not finite, outside" };
                return Err(Error::Refused(format!(
                    "species.transport.model: mixtureAveraged: T = {v} K at {at} {why} the 200 K floor of \
                     the Lennard-Jones route (SPEC-LIT §133.17, §133.7)"
                )));
            }
            if len == 0 {
                continue;
            }
            for (k, dk) in ma.d.iter_mut().enumerate() {
                let dst = if bf { &mut dk.bf } else { &mut dk.f };
                gpu.stream().memcpy_dtod(&out.d(k, len)?, &mut dst.slice_mut(0..len))?;
            }
            for (src, dst) in [(out.ln_wbar(), &mut ma.ln_wbar), (out.y_inert(), &mut ma.y_inert)] {
                let to = if bf { &mut dst.bf } else { &mut dst.f };
                gpu.stream().memcpy_dtod(&src.slice(0..len), &mut to.slice_mut(0..len))?;
                if bf {
                    field_ops::copy_field(gpu, fk, &mut dst.ref_value, &dst.bf, len)?;
                }
            }
        }
        let (n, nb) = (m.n_cells, m.n_boundary_faces);
        for (k, dk) in ma.d.iter().take(ns).enumerate() {
            let lam = species.laminar_diffusivity_mut(k).expect("enable_mixture_averaged set every hook");
            field_ops::copy_field(gpu, fk, &mut lam.f, &dk.f, n)?;
            field_ops::copy_field(gpu, fk, &mut lam.bf, &dk.bf, nb)?;
        }
        Ok(())
    }

    /// SPEC-LIT §133.15 decision 4.8: the clock to the step's new time, then
    /// each timed member's patches and its boundary values. Call once per
    /// transient step, right after the driver's `t_phys += dt`. A no-op (no
    /// launch) without timed members.
    pub fn advance_boundaries(&mut self, gpu: &Gpu, m: &GpuMesh) -> Result<()> {
        let Some(t) = self.timed.as_mut() else { return Ok(()) };
        t.clock.advance(gpu, &t.k)?;
        for (i, bcs) in &t.members {
            let f = self.species.get_mut(*i).expect("i < n_solved").field_mut();
            bcs.apply_scalar(gpu, &t.k, &t.clock, f)?;
            field_ops::correct_boundary_conditions(gpu, &self.fk, f, m)?;
        }
        Ok(())
    }

    /// SPEC-LIT §133.15 decision 4.10: the solved members as
    /// `restart_scalar(<name>, f, bf)`, in the solved order.
    pub fn restart_fields(&self, gpu: &Gpu) -> Result<Vec<RestartField>> {
        let mut v = Vec::with_capacity(self.species.n_solved());
        for (i, name) in self.species.names().iter().enumerate() {
            let y = self.species.get(i).expect("i < n_solved").field();
            v.push(restart_scalar(name, &gpu.download(&y.f)?, &gpu.download(&y.bf)?));
        }
        Ok(v)
    }

    /// SPEC-LIT §133.15 decision 4.10, in this order: each solved member's
    /// `f` and `bf` from `rd`; its `inletOutlet` faces switched on `phi` (the
    /// restored flux, the one [`Self::update_inlet_outlet`] reads);
    /// `Species::initialise`; the checkpoint's `bf` written again over what
    /// `initialise` re-derived from the cold start (as the driver's own
    /// U/p/T restore does); `seed_old_time` per member. Call after `new` and
    /// before the first `update_density`. Refused by name (S4): a member `rd`
    /// does not carry.
    pub fn restore(&mut self, gpu: &Gpu, rd: &RestartData, phi: &GpuSurfaceScalarField) -> Result<()> {
        for i in 0..self.species.n_solved() {
            let name = self.species.names()[i].clone();
            let rf = find_restart_field(rd, &name).map_err(|_| {
                refused15(
                    "-restartFrom",
                    &format!(
                        "the checkpoint carries no field named \"{name}\": it was written by a run \
                         without this species set; start this case without -restartFrom"
                    ),
                )
            })?;
            let f = self.species.get_mut(i).expect("i < n_solved").field_mut();
            gpu.write(&mut f.f, &crate::common::from_restart_scalars(&rf.internal))?;
            gpu.write(&mut f.bf, &crate::common::from_restart_scalars(&rf.boundary))?;
        }
        self.update_inlet_outlet(gpu, phi)?;
        self.species.initialise(gpu)?;
        for i in 0..self.species.n_solved() {
            let rf = find_restart_field(rd, &self.species.names()[i])?;
            let bf = crate::common::from_restart_scalars(&rf.boundary);
            gpu.write(&mut self.species.get_mut(i).expect("i < n_solved").field_mut().bf, &bf)?;
        }
        for i in 0..self.species.n_solved() {
            field_ops::seed_old_time(gpu, &self.fk, self.species.get_mut(i).expect("i < n_solved").field_mut())?;
        }
        Ok(())
    }

    /// Test readout: per solved member `("<name>:b", bf)`.
    pub fn boundary_snapshot(&self, gpu: &Gpu) -> Result<Vec<(String, Vec<Scalar>)>> {
        let mut v = Vec::with_capacity(self.species.n_solved());
        for (i, name) in self.species.names().iter().enumerate() {
            v.push((format!("{name}:b"), gpu.download(&self.species.get(i).expect("i < n_solved").field().bf)?));
        }
        Ok(v)
    }

    /// Test readout (SPEC-LIT §133.18), empty without the model: from the
    /// last [`Self::before_flow`], over every internal and boundary face,
    /// `("MA:fluxSum", [max_f |Σ_k (-F_k + E_k)|])` and `("MA:fluxScale",
    /// [max_f Σ_k |-F_k + E_k|])`, every member counted (the inert's `E_N`
    /// included), summed on the host in f64.
    pub fn ma_snapshot(&self, gpu: &Gpu) -> Result<Vec<(String, Vec<Scalar>)>> {
        let Some(ma) = self.ma.as_ref() else { return Ok(Vec::new()) };
        let (mut sum, mut scale): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
        for (fj, ej) in ma.f.iter().zip(&ma.e) {
            let fv: Vec<Scalar> = [gpu.download(&fj.f)?, gpu.download(&fj.bf)?].concat();
            let ev: Vec<Scalar> = [gpu.download(&ej.f)?, gpu.download(&ej.bf)?].concat();
            sum.resize(fv.len(), 0.0);
            scale.resize(fv.len(), 0.0);
            for (i, (a, b)) in fv.iter().zip(&ev).enumerate() {
                let v = f64::from(*b) - f64::from(*a);
                sum[i] += v;
                scale[i] += v.abs();
            }
        }
        let max = |v: &[f64], abs: bool| v.iter().fold(0.0f64, |m, x| m.max(if abs { x.abs() } else { *x }));
        Ok(vec![
            ("MA:fluxSum".to_string(), vec![max(&sum, true) as Scalar]),
            ("MA:fluxScale".to_string(), vec![max(&scale, false) as Scalar]),
        ])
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
    /// are [`Self::register_energy`]'s. Under the mixture-averaged model
    /// (SPEC-LIT §133.18) the fluxes are (133.45)-(133.47) instead
    /// ([`Self::mixture_averaged_fluxes`]); the source arm and the molar
    /// change follow either way.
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
        if self.ma.is_some() {
            self.mixture_averaged_fluxes(gpu, m, gas, nut)?;
        } else {
            self.constant_d_fluxes(gpu, m, gas, nut, nu, nf, nb)?;
        }
        self.sources_and_molar_change(gpu, m, gas)
    }

    /// Today's (133.26) with the constant `D_k`: per solved member the
    /// species equation's own conductance times the linear face density,
    /// its `snGrad` flux and divergence into `net`.
    #[allow(clippy::too_many_arguments)]
    fn constant_d_fluxes(
        &mut self,
        gpu: &Gpu,
        m: &GpuMesh,
        gas: &GasState,
        nut: &GpuScalarField,
        nu: Scalar,
        nf: usize,
        nb: usize,
    ) -> Result<()> {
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
        Ok(())
    }

    /// SPEC-LIT §133.18 (133.46)-(133.47), at the opening `Y`: per member `j`
    /// (the inert included) the laminar `rho_f D_jm,f |S_f|` (`gamma_lam`,
    /// r = 0), `F_j` and `G_j` (`snGrad` of `Y_j` and of `ln Wbar`), `Y_j,f`;
    /// then `C`; `E_j = Y_j,f (C - G_j)`; per solved `k`, `su_k = -div(E_k)`
    /// and `net_k` = the divergence of the implicit flux (`gamma_lam` with
    /// r = 1/Sc_t, times `rho_f`) minus `div(E_k)`.
    fn mixture_averaged_fluxes(&mut self, gpu: &Gpu, m: &GpuMesh, gas: &GasState, nut: &GpuScalarField) -> Result<()> {
        let (n, nf, nb) = (m.n_cells, m.n_internal_faces, m.n_boundary_faces);
        let Self { species, fk, fvk, rho_face, gamma, flux, net, ma, .. } = self;
        let ma = ma.as_mut().expect("called with the model");
        fv::interpolate_linear(gpu, fvk, rho_face, gas.rho(), m)?;
        let ns = species.n_solved();
        let MixtureAveraged { k, d, y_inert, ln_wbar, f, g, yf, e, c, work, div, .. } = ma;
        let mul = |gpu: &Gpu, a: &mut GpuSurfaceScalarField, b: &GpuSurfaceScalarField| -> Result<()> {
            field_ops::multiply_field(gpu, fk, &mut a.f, &b.f, nf)?;
            field_ops::multiply_field(gpu, fk, &mut a.bf, &b.bf, nb)
        };
        let add = |gpu: &Gpu, a: &mut GpuSurfaceScalarField, b: &GpuSurfaceScalarField| -> Result<()> {
            field_ops::add_field(gpu, fk, &mut a.f, &b.f, nf)?;
            field_ops::add_field(gpu, fk, &mut a.bf, &b.bf, nb)
        };
        let copy = |gpu: &Gpu, a: &mut GpuSurfaceScalarField, b: &GpuSurfaceScalarField| -> Result<()> {
            field_ops::copy_field(gpu, fk, &mut a.f, &b.f, nf)?;
            field_ops::copy_field(gpu, fk, &mut a.bf, &b.bf, nb)
        };
        field_ops::set_field(gpu, fk, &mut c.f, 0.0 as Scalar, nf)?;
        field_ops::set_field(gpu, fk, &mut c.bf, 0.0 as Scalar, nb)?;
        for j in 0..d.len() {
            let y = if j < ns { species.get(j).expect("j < n_solved").field() } else { &*y_inert };
            mixdiff::gamma_lam(gpu, k, &mut gamma.f, &mut gamma.bf, nut, &d[j], m, 0.0 as Scalar)?;
            mul(gpu, gamma, rho_face)?;
            fv::sn_grad_flux(gpu, fvk, &mut f[j], y, &gamma.f, &gamma.bf, m)?;
            fv::sn_grad_flux(gpu, fvk, &mut g[j], ln_wbar, &gamma.f, &gamma.bf, m)?;
            fv::interpolate_linear(gpu, fvk, &mut yf[j], y, m)?;
            copy(gpu, work, &yf[j])?;
            mul(gpu, work, &g[j])?;
            add(gpu, work, &f[j])?;
            add(gpu, c, work)?;
        }
        for j in 0..d.len() {
            copy(gpu, &mut e[j], &g[j])?;
            field_ops::scale_field(gpu, fk, &mut e[j].f, -1.0 as Scalar, nf)?;
            field_ops::scale_field(gpu, fk, &mut e[j].bf, -1.0 as Scalar, nb)?;
            add(gpu, &mut e[j], c)?;
            mul(gpu, &mut e[j], &yf[j])?;
        }
        for i in 0..ns {
            fv::fvc_div_surface(gpu, fvk, div, &e[i], m)?;
            field_ops::scale_field(gpu, fk, div, -1.0 as Scalar, n)?;
            let r = species.get(i).expect("i < n_solved").coeffs().r_prt();
            mixdiff::gamma_lam(gpu, k, &mut gamma.f, &mut gamma.bf, nut, &d[i], m, r)?;
            mul(gpu, gamma, rho_face)?;
            fv::sn_grad_flux(gpu, fvk, flux, species.get(i).expect("i < n_solved").field(), &gamma.f, &gamma.bf, m)?;
            fv::fvc_div_surface(gpu, fvk, &mut net[i], flux, m)?;
            field_ops::add_field(gpu, fk, &mut net[i], div, n)?;
            let su = species.reaction_source_mut(i).expect("enable_mixture_averaged gave every member su");
            field_ops::set_field(gpu, fk, su, 0.0 as Scalar, n)?;
            field_ops::add_field(gpu, fk, su, div, n)?;
        }
        Ok(())
    }

    /// The molar change of `net` (133.26), with §133.15's source arm when
    /// sources exist; under the mixture-averaged model `su` already holds
    /// `-div(E_k)` and the arm adds to it.
    fn sources_and_molar_change(&mut self, gpu: &Gpu, m: &GpuMesh, gas: &mut GasState) -> Result<()> {
        let Some(src) = self.sources.as_mut() else {
            let refs: Vec<&DevBuf<Scalar>> = self.net.iter().collect();
            return gas.set_molar_change(gpu, &refs);
        };
        // SPEC-LIT §133.15 (133.34)-(133.35), lowmach_chem's external-source
        // algebra: `su_k += mdot'''`; `net_k += mdot''' + f_k mdot'''`, so
        // (133.21)'s molar sum gains `mdot'''/W_k`; then, after the molar
        // change and never into `net`, the dilution `su_i += -Y_i Σ mdot'''`
        // with `Y_i` as it stands here.
        let n = m.n_cells;
        let ns = self.species.n_solved();
        // SPEC-LIT §133.18: with the model `su` was zeroed and given
        // -div(E_k) by `mixture_averaged_fluxes`.
        let zero_su = self.ma.is_none();
        for i in (0..ns).filter(|_| zero_su) {
            let su = self.species.reaction_source_mut(i).expect("enable_sources gave every member su");
            field_ops::set_field(gpu, &self.fk, su, 0.0 as Scalar, n)?;
        }
        for e in &src.entries {
            let su = self.species.reaction_source_mut(e.index).expect("enable_sources gave every member su");
            field_ops::add_field(gpu, &self.fk, su, &e.rate, n)?;
            field_ops::add_field(gpu, &self.fk, &mut self.net[e.index], &e.rate, n)?;
            field_ops::copy_field(gpu, &self.fk, &mut src.work, &e.rate, n)?;
            field_ops::scale_field(gpu, &self.fk, &mut src.work, e.factor, n)?;
            field_ops::add_field(gpu, &self.fk, &mut self.net[e.index], &src.work, n)?;
        }
        let refs: Vec<&DevBuf<Scalar>> = self.net.iter().collect();
        gas.set_molar_change(gpu, &refs)?;
        for i in 0..ns {
            let y = self.species.get(i).expect("i < n_solved").field();
            field_ops::copy_field(gpu, &self.fk, &mut src.work, &y.f, n)?;
            field_ops::multiply_field(gpu, &self.fk, &mut src.work, &src.total, n)?;
            field_ops::scale_field(gpu, &self.fk, &mut src.work, -1.0 as Scalar, n)?;
            let su = self.species.reaction_source_mut(i).expect("enable_sources gave every member su");
            field_ops::add_field(gpu, &self.fk, su, &src.work, n)?;
        }
        Ok(())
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
                    // SPEC-LIT §133.15: a form-5 table writes back as its
                    // sub-dictionary (`types_only` keeps `extra` already).
                    if dst.dicts.is_empty() {
                        dst.dicts.clone_from(&spec.dicts);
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
        // SPEC-LIT §133.18: the clause names the model; without it the line
        // is today's byte for byte.
        let diffusion = match &self.ma {
            None => format!(
                "D_k from {} to {} m2/s",
                self.d.iter().fold(Scalar::INFINITY, |a, &b| a.min(b)),
                self.d.iter().fold(0.0 as Scalar, |a, &b| a.max(b)),
            ),
            Some(ma) => format!(
                "mixture-averaged diffusion (Hirschfelder-Curtiss with the mass correction, SPEC-LIT \
                 §133.17-§133.18), Lennard-Jones constants for {}",
                ma.names.join(", ")
            ),
        };
        let mut line = format!(
            "non-reacting mixture (SPEC-LIT §133.13): {} solved species + inert {}, mass-weighted \
             (§86), {diffusion}, Sc_t {}, {buoyancy}, {cp}",
            self.species.n_solved(),
            self.species.inert_name(),
            self.sct,
        );
        // SPEC-LIT §133.15: a clause only with the new state, so a case
        // without it prints the line above byte for byte.
        if let Some(src) = &self.sources {
            let v: Vec<String> = src
                .entries
                .iter()
                .map(|e| format!("{} {} kg/s over {} cells ({} m3)", e.name, e.mass_flow, e.cells, e.volume))
                .collect();
            line.push_str(&format!(", volume sources {} (SPEC-LIT §133.15)", v.join("; ")));
        }
        if let Some(t) = &self.timed {
            let v: Vec<&str> = t.members.iter().map(|(i, _)| self.species.names()[*i].as_str()).collect();
            line.push_str(&format!(", time-varying inlets on {} (§120.1, §133.15)", v.join(", ")));
        }
        line
    }
}

#[cfg(test)]
mod tests;
