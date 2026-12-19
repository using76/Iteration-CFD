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
//! Written from SPEC-LIT §19, §54.4, §86, §120.1, §133.10, §133.11, §133.13,
//! §133.14 and §133.15. No GPL-licensed source was consulted.

use ofgpu::chem::source::SpeciesEnthalpy;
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
        self.species.use_reaction_sources(gpu)?;
        self.sources = Some(SourceState { entries, total, work });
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
        for i in 0..ns {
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
        let mut line = format!(
            "non-reacting mixture (SPEC-LIT §133.13): {} solved species + inert {}, mass-weighted \
             (§86), D_k from {} to {} m2/s, Sc_t {}, {buoyancy}, {cp}",
            self.species.n_solved(),
            self.species.inert_name(),
            self.d.iter().fold(Scalar::INFINITY, |a, &b| a.min(b)),
            self.d.iter().fold(0.0 as Scalar, |a, &b| a.max(b)),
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
