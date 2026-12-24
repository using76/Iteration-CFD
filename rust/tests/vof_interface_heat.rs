// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 20.16 (SLO-02) - `phaseChangeModel InterfaceHeat` in `ofgpu-vof`,
//! through the public API, in both builds:
//!
//! * T1 - the kernels against an f64 twin, and the sum of the conductances of
//!   a staircase of faces against `A k/D` of the plane behind it;
//! * T2 - the heat used over `L` is the mass applied and the mass owed, and
//!   the enthalpy of the tank is accounted for;
//! * E1, E2 - the Stefan problem and the sucking interface, each against its
//!   similarity solution, on three meshes;
//! * E3 - an oblique surface against the level one, per true area;
//! * E4 - an interface whose own resistance decides the rate;
//! * E5, E7 - a sloshing tank at `T_sat` evaporates nothing and moves as
//!   without the model;
//! * E6 - a superheated tank at rest and at resonance, printed only and run
//!   on request (`--ignored`): it takes 20 to 60 minutes.
//!
//! A row that misses prints `[20.16] MISSED` and the test goes on; what fails
//! a test is a run that stops, a field that is not finite and, in f64, T1, T2
//! and E5. A machine without a card passes vacuously.
//!
//! No GPL-licensed source was consulted.

use std::f64::consts::PI;

use ofgpu::blockgen::{self, BlockSpec, GradedAxis};
use ofgpu::field_setup::{setup_scalar_field_with, setup_vector_field_with, BcInputs};
use ofgpu::fv::{self, FvKernels};
use ofgpu::io::case::{LinearSolverKind, Preconditioner, SolverControls};
use ofgpu::io::fields::{PatchFieldSpec, RawScalarField, RawVectorField};
use ofgpu::io::polymesh::PolyMeshRaw;
use ofgpu::vof::{PhaseChangeModel, Vof, VofControls, VofProperties, VofThermal};
use ofgpu::vof_interface_gravity::{cell_widths, twin as plane, InterfaceGravity};
use ofgpu::vof_interface_heat::{twin, KineticConstants, Kinetics, Link};
use ofgpu::vof_thinc::{ThincControls, ThincGeometry, ThincSurface};
use ofgpu::{DVec3, Gpu, GpuMesh, HostMesh, Result, Scalar, Vec3};

#[path = "shared/vof_tank_cases.rs"]
mod tank_cases;
use tank_cases::{below, mode, sway, w64, G, SINGLE};

fn row(gate: &str, what: &str, v: f64, tol: f64) -> bool {
    println!("[20.16] {gate} {what}: {v:.4e} (tol {tol:.1e})");
    let ok = v <= tol;
    if !ok {
        println!("[20.16] MISSED: {gate} {what}: {v:.4e} > {tol:.1e}");
    }
    ok
}

/// A box from the origin; a side is `wall`, `symmetry`, `open`, `empty` or
/// `cyclic`.
fn spec(n: [usize; 3], size: [f64; 3], types: [&str; 6]) -> BlockSpec {
    let axis = |i: usize| GradedAxis { lo: 0.0, hi: size[i] as Scalar, n: n[i], expansion: 1.0, two_sided: false };
    let mut b = BlockSpec {
        x: axis(0),
        y: axis(1),
        z: axis(2),
        windows: Vec::new(),
        patch_name: BlockSpec::default().patch_name,
        patch_type: types.map(|t| if t == "open" { "patch" } else { t }.into()),
        cyclic: Vec::new(),
    };
    for a in (0..3).filter(|a| types[2 * a] == "cyclic") {
        b.set_cyclic_axis(a).expect("an axis made cyclic once");
    }
    b
}

/// A run: the mesh, what each side is, and the state it starts from.
/// Temperatures are from `T_sat`.
#[derive(Clone)]
struct Setup {
    size: [f64; 3],
    n: [usize; 3],
    /// [`spec`]'s words.
    sides: [&'static str; 6],
    /// The sides held at a temperature; every other one is adiabatic.
    held: [Option<f64>; 6],
    props: VofProperties,
    cp: [f64; 2],
    kappa: [f64; 2],
    t_sat: f64,
    latent: f64,
    kinetics: Kinetics,
    lee: Option<f64>,
    phase_change: bool,
    thinc: bool,
    /// Gas that comes back is at `T_sat`, and then conducts to it as well;
    /// otherwise the opening is adiabatic whichever way the gas goes.
    saturated_backflow: bool,
    gravity: InterfaceGravity,
    p_tolerance: f64,
}

impl Setup {
    fn model(&self) -> PhaseChangeModel {
        let (t_sat, latent_heat) = (self.t_sat as Scalar, self.latent as Scalar);
        match self.lee {
            Some(r) => PhaseChangeModel::Lee { t_sat, latent_heat, r_evap: r as Scalar, r_cond: r as Scalar },
            None => PhaseChangeModel::InterfaceHeat { t_sat, latent_heat, kinetics: self.kinetics },
        }
    }

    fn mesh(&self) -> Result<(PolyMeshRaw, HostMesh)> {
        let s = spec(self.n, self.size, self.sides);
        Ok((blockgen::raw_mesh(&s)?, blockgen::build_mesh(&s)?))
    }

    fn solver(kind: LinearSolverKind, precon: Preconditioner, tolerance: f64) -> SolverControls {
        SolverControls {
            solver: kind,
            precon,
            tolerance: tolerance as Scalar,
            rel_tol: 0.0,
            max_iter: if SINGLE { 100 } else { 1000 },
            check_interval: 2,
            ..SolverControls::default()
        }
    }

    fn controls(&self) -> VofControls {
        let (kind, tight) = (LinearSolverKind::PBiCGStab, if SINGLE { 1e-6 } else { 1e-13 });
        VofControls {
            n_correctors: 2,
            max_sub_cycles: 200,
            u_solver: Self::solver(kind, Preconditioner::Diagonal, tight),
            // Not DIC: a line of cells is as many levels, one launch each.
            p_solver: SolverControls {
                check_interval: 1,
                ..Self::solver(LinearSolverKind::PCG, Preconditioner::Gamg, self.p_tolerance)
            },
            sn_grad: fv::SnGradScheme::Uncorrected,
            interface_gravity: self.gravity,
            ..VofControls::default()
        }
    }

    /// The solver at the state given, ready to step.
    fn build<'m>(
        &self,
        gpu: &Gpu,
        (raw, hm): &(PolyMeshRaw, HostMesh),
        m: &'m GpuMesh,
        alpha: &[f64],
        th: &[f64],
    ) -> Result<Vof<'m>> {
        let mut vof = Vof::new(gpu, hm, m, self.props, self.controls())?;
        vof.enable_energy(
            gpu,
            VofThermal {
                cp1: self.cp[0] as Scalar,
                cp2: self.cp[1] as Scalar,
                kappa1: self.kappa[0] as Scalar,
                kappa2: self.kappa[1] as Scalar,
                prt: 0.85,
                div_scheme: fv::DivScheme::Upwind,
                grad_t: fv::GradScheme::GAUSS,
                sn_grad: fv::SnGradScheme::Uncorrected,
                t_solver: Self::solver(LinearSolverKind::PBiCGStab, Preconditioner::Diagonal, if SINGLE { 1e-6 } else { 1e-14 }),
                marangoni: None,
            },
        )?;
        if self.phase_change {
            vof.enable_phase_change(gpu, self.model())?;
        }
        if self.thinc {
            let t = ThincControls { beta: 2.0, surface: ThincSurface::Linear };
            vof.enable_thinc(gpu, &ThincGeometry::new(raw, hm)?, t)?;
        }
        let ps = |t: &str| PatchFieldSpec { type_name: t.into(), ..Default::default() };
        let value = |t: &str, v: f64| PatchFieldSpec { value: vec![v as Scalar], inlet_value: vec![v as Scalar], ..ps(t) };
        let names = BlockSpec::default().patch_name;
        let own = |i: usize| matches!(self.sides[i], "empty" | "cyclic");
        let side = |i: usize| PatchFieldSpec { neighbour_patch: Some(names[i ^ 1].clone()), ..ps(self.sides[i]) };
        let scalar = |name: &str, internal: Vec<f64>, f: &dyn Fn(usize) -> PatchFieldSpec| {
            let internal = internal.iter().map(|v| *v as Scalar).collect();
            let mut raw = RawScalarField { name: name.into(), internal, ..Default::default() };
            for (i, p) in names.iter().enumerate() {
                raw.boundary.insert(p.clone(), if own(i) { side(i) } else { f(i) });
            }
            raw
        };
        let open = |i: usize| self.sides[i] == "open";
        // What comes back through an opening is saturated vapour, except on
        // the liquid's side of the 1-D cases, where nothing does.
        let gas = |i: usize| open(i) && self.sides[i ^ 1] != "open" && self.gas_leaves();
        let a = scalar("alpha", alpha.to_vec(), &|i| if gas(i) { value("inletOutlet", 0.0) } else { ps("zeroGradient") });
        setup_scalar_field_with(gpu, vof.alpha_mut(), &a, hm, BcInputs::default())?;
        let p = scalar("p_rgh", vec![0.0; hm.n_cells], &|i| {
            if open(i) { value("fixedValue", 0.0) } else { ps("zeroGradient") }
        });
        setup_scalar_field_with(gpu, vof.p_rgh_mut(), &p, hm, BcInputs::default())?;
        let t = scalar("T", th.iter().map(|v| self.t_sat + v).collect(), &|i| match self.held[i] {
            Some(v) => value("fixedValue", self.t_sat + v),
            None if gas(i) && self.saturated_backflow => value("inletOutlet", self.t_sat),
            None => ps("zeroGradient"),
        });
        setup_scalar_field_with(gpu, vof.temperature_mut().expect("on"), &t, hm, BcInputs::default())?;
        let mut u = RawVectorField { name: "U".into(), internal: vec![Vec3::ZERO], ..Default::default() };
        for (i, p) in names.iter().enumerate() {
            let t = match self.sides[i] {
                "wall" => "noSlip",
                "open" if gas(i) => "pressureInletOutletVelocity",
                "open" => "zeroGradient",
                other => other,
            };
            let t = if own(i) { side(i) } else { PatchFieldSpec { value_v: vec![Vec3::ZERO], ..ps(t) } };
            u.boundary.insert(p.clone(), t);
        }
        setup_vector_field_with(gpu, vof.u_mut(), &u, hm, BcInputs::default())?;
        vof.initialise_flux_from_velocity(gpu)?;
        vof.initialise(gpu)?;
        Ok(vof)
    }

    /// Whether the opening is above the gas: `ymax`.
    fn gas_leaves(&self) -> bool {
        self.sides[3] == "open"
    }
}

fn wide(gpu: &Gpu, b: &ofgpu::DevBuf<Scalar>, n: usize) -> Result<Vec<f64>> {
    Ok(gpu.download(b)?.iter().take(n).map(|&v| w64(v)).collect())
}

/// The fixture of SPEC-LIT 20.9's gate ST: liquid 10, vapour 1 kg/m^3, equal
/// `cp` and `kappa`, `St = 0.1`; no gravity, no surface tension.
fn stefan_setup(n: usize) -> Setup {
    Setup {
        size: [1e-3, 1e-5, 1e-5],
        n: [n, 1, 1],
        sides: ["wall", "open", "empty", "empty", "empty", "empty"],
        held: [Some(10.0), None, None, None, None, None],
        props: VofProperties { rho1: 10.0, rho2: 1.0, mu1: 1e-4, mu2: 1e-4, sigma: 0.0, g: Vec3::ZERO, c_alpha: 1.0 },
        cp: [1000.0; 2],
        kappa: [0.1; 2],
        t_sat: 373.15,
        latent: 1e5,
        kinetics: Kinetics::Equilibrium,
        lee: None,
        phase_change: true,
        thinc: false,
        saturated_backflow: true,
        gravity: InterfaceGravity::Mixture,
        p_tolerance: if SINGLE { 1e-6 } else { 1e-13 },
    }
}

/// A repeatable number in [0, 1).
fn scatter(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 11) as f64 / (1u64 << 53) as f64
}

/// The f64 planes of the solver's current `alpha`, as the kernels form them.
fn planes_of(gpu: &Gpu, vof: &Vof<'_>, hm: &HostMesh, m: &GpuMesh, alpha: &[f64]) -> Result<Vec<plane::Plane>> {
    let mut grad = gpu.zeros::<Vec3>(m.n_local())?;
    fv::fvc_grad_scalar_scheme(gpu, &FvKernels::new(gpu)?, &mut grad, vof.alpha(), m, vof.controls().grad_alpha)?;
    let v = |v: Vec3| DVec3::new(w64(v.x), w64(v.y), w64(v.z));
    let grad: Vec<DVec3> = gpu.download(&grad)?.iter().take(hm.n_cells).map(|g| v(*g)).collect();
    let l = (w64(m.total_volume) / hm.n_cells as f64).cbrt();
    Ok(plane::planes(hm, alpha, &grad, &cell_widths(hm), 1e-8 / l))
}

/// **T1.** The links, the mass they find and how it is shared out, against
/// the twin on a random state with a periodic pair, an eddy viscosity and
/// every kinetics; no conductance is negative.
#[test]
fn the_kernels_follow_the_twin() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let base = Setup {
        size: [0.012, 0.01, 0.009],
        n: [12, 10, 9],
        sides: ["cyclic", "cyclic", "wall", "open", "wall", "wall"],
        held: [None; 6],
        kappa: [0.6, 0.03],
        cp: [4000.0, 1000.0],
        ..stefan_setup(1)
    };
    let mesh = base.mesh()?;
    let hm = &mesh.1;
    let m = GpuMesh::upload(&gpu, hm)?;
    let mut seed = 20261223;
    let mut random = |f: &dyn Fn(f64) -> f64| -> Vec<f64> { (0..hm.n_cells).map(|_| f(scatter(&mut seed))).collect() };
    let alpha = random(&|x| (1.6 * x - 0.3).clamp(0.0, 1.0));
    let th = random(&|x| 40.0 * x - 15.0);
    let nu_t = random(&|x| 1e-4 * x);
    let sigma = 0.02;
    let molar_mass = 0.018;
    let all = [
        Kinetics::Equilibrium,
        Kinetics::Tanasawa { sigma, molar_mass },
        Kinetics::Schrage { sigma, molar_mass, p_ref: 1.013e5 },
    ];
    for kinetics in all {
        let s = Setup { kinetics, ..base.clone() };
        let mut vof = s.build(&gpu, &mesh, &m, &alpha, &th)?;
        let mut nut = ofgpu::field::GpuScalarField::zeros(&gpu, &m, "nut")?;
        gpu.write(&mut nut.f, &nu_t.iter().map(|v| *v as Scalar).collect::<Vec<_>>())?;
        let a0 = wide(&gpu, &vof.alpha().f, hm.n_cells)?;
        let t0 = wide(&gpu, &vof.temperature().expect("on").f, hm.n_cells)?;
        let th0: Vec<f64> = t0.iter().map(|t| t - w64(s.t_sat as Scalar)).collect();
        let dt = 1e-3;
        vof.solve_energy(&gpu, dt as Scalar, Some(&nut))?;

        let c = KineticConstants::new(kinetics, s.t_sat, s.latent, 1.0);
        let planes = planes_of(&gpu, &vof, hm, &m, &a0)?;
        let k: Vec<f64> = (0..hm.n_cells)
            .map(|c| {
                let i = usize::from(a0[c] < 0.5);
                s.kappa[i] + [10.0, 1.0][i] * s.cp[i] / 0.85 * nu_t[c]
            })
            .collect();
        let want = twin::links(hm, &a0, &planes, &k, &th0, &c, s.t_sat);
        let got = vof.interface_links(&gpu)?.expect("on");
        let (mut worst, mut count, mut least) = (0.0f64, [0; 2], f64::MAX);
        let mut err = |a: f64, b: f64, scale: f64| worst = worst.max((a - b).abs() / scale);
        for side in 0..2 {
            assert_eq!(got[side].len(), want[side].len());
            for (g, w) in got[side].iter().zip(&want[side]) {
                assert_eq!(g.side, w.side);
                if w.side == 0 {
                    assert_eq!(*g, Link::default());
                    continue;
                }
                count[side] += 1;
                for (a, b) in [(g.a_p, w.a_p), (g.a_n, w.a_n), (g.area, w.area)] {
                    err(a, b, b.max(1e-12));
                    least = least.min(a);
                }
                err(g.across, w.across, w.across.max(w.a_p + w.a_n));
                err(g.reference, w.reference, 10.0);
                least = least.min(g.across);
            }
        }
        let name = kinetics.name();
        println!("[20.16] T1 {name}: {count:?} crossing faces, internal and periodic; smallest entry {least:.3e}");
        assert!(count[0] > 200 && count[1] > 20 && least >= 0.0);
        assert!(row("T1", &format!("{name}: links against the twin"), worst, if SINGLE { 2e-2 } else { 1e-9 }) || SINGLE);

        // What the solve found, then what the next alpha step does with it.
        let largest = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let th1 = wide(&gpu, vof.superheat().expect("on"), hm.n_cells)?;
        let dt_by_l = dt / s.latent;
        let found = twin::found(hm, &got, &th1, dt_by_l);
        let pend = wide(&gpu, vof.pending_mass().expect("on"), hm.n_cells)?;
        let gap = |a: &[f64], b: &[f64]| a.iter().zip(b).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
        let bar = if SINGLE { 1e-4 } else { 1e-11 };
        assert!(row("T1", &format!("{name}: mass found"), gap(&pend, &found) / largest(&found), bar) || SINGLE);

        let rho1 = 10.0;
        let ask = twin::share_out(hm, &got, &pend, &a0, rho1);
        let v = &hm.geom64().v;
        let full = largest(v) * rho1;
        let applied: Vec<f64> = (0..hm.n_cells)
            .map(|c| ask[c].clamp(-(1.0 - a0[c]) * rho1 * v[c], a0[c] * rho1 * v[c]))
            .collect();
        let spilled = (0..hm.n_cells).filter(|&c| ask[c] != pend[c]).count();
        vof.solve_alpha(&gpu, dt as Scalar)?;
        let a1 = wide(&gpu, &vof.alpha().f, hm.n_cells)?;
        let moved: Vec<f64> = (0..hm.n_cells).map(|c| (a0[c] - a1[c]) * rho1 * v[c]).collect();
        println!("[20.16] T1 {name}: {spilled} cells asked for another mass than they owed");
        assert!(name != "none" || spilled > 20);
        assert!(row("T1", &format!("{name}: mass applied, of a full cell"), gap(&moved, &applied) / full, bar) || SINGLE);
        vof.solve_energy(&gpu, dt as Scalar, Some(&nut))?;
        let th2 = wide(&gpu, vof.superheat().expect("on"), hm.n_cells)?;
        let links = vof.interface_links(&gpu)?.expect("on");
        let now = twin::found(hm, &links, &th2, dt_by_l);
        let want: Vec<f64> = (0..hm.n_cells).map(|c| ask[c] - applied[c] + now[c]).collect();
        let pend = wide(&gpu, vof.pending_mass().expect("on"), hm.n_cells)?;
        assert!(row("T1", &format!("{name}: mass still owed"), gap(&pend, &want) / largest(&want), bar) || SINGLE);
    }
    Ok(())
}

/// The liquid fraction of a cell whose top edge runs from `z0` to `z1` above
/// its floor, in cells.
fn under_edge(z0: f64, z1: f64) -> f64 {
    let g = |z: f64| if z <= 0.0 { 0.0 } else if z < 1.0 { 0.5 * z * z } else { z - 0.5 };
    if (z1 - z0).abs() < 1e-12 { z0.clamp(0.0, 1.0) } else { (g(z1) - g(z0)) / (z1 - z0) }
}

/// **T1**, the staircase (SPEC-LIT 20.16): a face conducts through its area
/// projected on the plane over its cell's own distance to it, so on a linear
/// profile the faces under `A` pass `k G A` exactly, both sides.
#[test]
fn a_staircase_of_faces_conducts_as_the_plane_behind_it() -> Result<()> {
    let n = [40usize, 60, 1];
    let hm = blockgen::build_mesh(&spec(n, [40.0, 60.0, 1.0], ["wall", "wall", "wall", "wall", "empty", "empty"]))?;
    let x = hm.geom64();
    for (rise, run) in [(1.0, 2.0), (1.0, 1.0), (1.0, 5.0), (0.0, 1.0), (3.0, 10.0)] {
        let slope: f64 = rise / run;
        let top = |x: f64| 10.313 + slope * x;
        let alpha: Vec<f64> = (0..hm.n_cells)
            .map(|c| {
                let (a, y) = (x.c[c].x, x.c[c].y - 0.5);
                under_edge(top(a - 0.5) - y, top(a + 0.5) - y)
            })
            .collect();
        let normal = DVec3::new(-slope, 1.0, 0.0) / (1.0 + slope * slope).sqrt();
        let dist: Vec<f64> = (0..hm.n_cells).map(|c| normal.dot(DVec3::new(0.0, 10.313, 0.0) - x.c[c])).collect();
        let planes: Vec<plane::Plane> = (0..hm.n_cells)
            .map(|c| plane::Plane { n: if alpha[c] > 0.0 && alpha[c] < 1.0 { normal } else { DVec3::ZERO }, dist: dist[c] })
            .collect();
        // Each side's profile, linear in the distance from the plane.
        let (k, g) = ([0.7, 0.2], [3.0, -5.0]);
        let th: Vec<f64> = dist.iter().map(|d| if *d > 0.0 { g[0] * d } else { g[1] * d }).collect();
        let side = |c: usize| usize::from(alpha[c] < 0.5);
        let kc: Vec<f64> = (0..hm.n_cells).map(|c| k[side(c)]).collect();
        let l = twin::links(&hm, &alpha, &planes, &kc, &th, &KineticConstants::default(), 300.0);
        // Ten columns of a surface that repeats every `run` of them.
        let (mut q, mut area) = ([0.0f64; 2], 0.0);
        for (f, k) in l[0].iter().enumerate().filter(|(_, k)| k.side != 0) {
            let (p, m) = (hm.owner[f] as usize, hm.neighbour[f] as usize);
            if !(10.0..20.0).contains(&x.c[p].x) {
                continue;
            }
            for (c, a) in [(p, k.a_p), (m, k.a_n)] {
                // A cell on the wrong side of its own plane is one the
                // profile's two halves meet in.
                q[side(c)] += a * th[c];
            }
            area += k.area;
        }
        let a = 10.0 * (1.0 + slope * slope).sqrt();
        let want = [k[0] * g[0] * a, k[1] * g[1].abs() * a];
        println!("[20.16] T1 slope {slope}: area {area:.6} of {a:.6}, heat {q:?} of [{}, {}]", want[0], -want[1]);
        assert!((area / a - 1.0).abs() < 1e-12, "slope {slope}: the area is off by {:e}", area / a - 1.0);
        assert!((q[0] / want[0] - 1.0).abs() < 1e-12, "slope {slope}: the liquid's heat is off by {:e}", q[0] / want[0] - 1.0);
        assert!((q[1].abs() / want[1] - 1.0).abs() < 1e-12, "slope {slope}: the gas's heat is off");
    }
    Ok(())
}

/// **T2.** A box of superheated liquid under an oblique surface and warm gas,
/// adiabatic but for its open top: the heat used over `L` is what evaporated
/// and what is owed; the liquid's volume lost is the mass; and the enthalpy
/// above `T_sat` only leaves by the interface and the opening.
#[test]
fn heat_mass_and_enthalpy_are_accounted_for() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let base = Setup {
        size: [1.6e-3, 2.4e-3, 1e-4],
        n: [16, 24, 1],
        sides: ["wall", "wall", "wall", "open", "empty", "empty"],
        held: [None; 6],
        kappa: [0.4, 0.1],
        cp: [2000.0, 1000.0],
        // Under single a mass a cell can hold is 1e-7 of it.
        latent: 2e4,
        saturated_backflow: false,
        ..stefan_setup(1)
    };
    let mesh = base.mesh()?;
    let hm = &mesh.1;
    let m = GpuMesh::upload(&gpu, hm)?;
    let x = hm.geom64();
    let alpha = below(hm, base.n, base.size, 1, |_, x| 1.1e-3 + 0.4 * x);
    let th: Vec<f64> = alpha.iter().map(|a| 8.0 * a + 3.0 * (1.0 - a)).collect();
    let rc = [base.cp[0] * 10.0, base.cp[1]];
    for (thinc, kinetics) in [
        (false, Kinetics::Equilibrium),
        (true, Kinetics::Equilibrium),
        (false, Kinetics::Tanasawa { sigma: 0.05, molar_mass: 0.018 }),
        (false, Kinetics::Schrage { sigma: 0.05, molar_mass: 0.018, p_ref: 1.013e5 }),
    ] {
        let s = Setup { thinc, kinetics, ..base.clone() };
        let mut vof = s.build(&gpu, &mesh, &m, &alpha, &th)?;
        let enthalpy = |a: &[f64], th: &[f64]| -> f64 {
            (0..hm.n_cells).map(|c| (rc[1] + (rc[0] - rc[1]) * a[c]) * th[c] * x.v[c]).sum()
        };
        let a0 = wide(&gpu, &vof.alpha().f, hm.n_cells)?;
        let t0 = wide(&gpu, &vof.temperature().expect("on").f, hm.n_cells)?;
        let h0 = enthalpy(&a0, &t0.iter().map(|t| t - w64(s.t_sat as Scalar)).collect::<Vec<_>>());
        let volume = |a: &[f64]| -> f64 { (0..hm.n_cells).map(|c| a[c] * x.v[c]).sum() };
        let (dt, mut out, mut spilt) = (1e-5, 0.0, 0.0);
        let mut a = a0.clone();
        for _ in 0..200 {
            vof.step(&gpu, dt as Scalar)?;
            let th = wide(&gpu, vof.superheat().expect("on"), hm.n_cells)?;
            let q = wide(&gpu, &vof.rho_cp_phi().expect("on").bf, hm.n_boundary_faces)?;
            let l = wide(&gpu, &vof.alpha_phi().bf, hm.n_boundary_faces)?;
            for i in 0..hm.n_boundary_faces {
                out += dt * q[i] * th[hm.b_face_cells[i] as usize];
                spilt += dt * l[i];
            }
            a = wide(&gpu, &vof.alpha().f, hm.n_cells)?;
        }
        let th1 = wide(&gpu, vof.superheat().expect("on"), hm.n_cells)?;
        let k = vof.interface_heat(&gpu)?.expect("on");
        let name = format!("{}{}", kinetics.name(), if thinc { ", THINC" } else { "" });
        println!(
            "[20.16] T2 {name}: evaporated {:.4e} kg of {:.4e}, owed {:.2e}, heat out by the top {:.2e} of {h0:.2e} J",
            k.evaporated_mass,
            10.0 * volume(&a0),
            k.pending_mass,
            out
        );
        assert!(k.evaporated_mass > 1e-3 * 10.0 * volume(&a0), "T2 {name}: nothing evaporated");
        let ledger = (k.heat_mass - k.evaporated_mass - k.pending_mass).abs() / k.heat_mass.abs();
        let lost = (10.0 * (volume(&a0) - volume(&a) - spilt) - k.evaporated_mass).abs() / k.evaporated_mass;
        let closed = (h0 - enthalpy(&a, &th1) - out - s.latent * k.heat_mass).abs() / h0;
        let bar = if SINGLE { 1e-5 } else { 1e-12 };
        assert!(row("T2", &format!("{name}: heat over L against applied and owed"), ledger, bar) || SINGLE);
        assert!(row("T2", &format!("{name}: the liquid's loss against the mass"), lost, 10.0 * bar) || SINGLE);
        assert!(row("T2", &format!("{name}: enthalpy"), closed, 10.0 * bar) || SINGLE);
    }
    Ok(())
}

/// `erf` by its all-positive series, `2 x exp(-x^2)/sqrt(pi) sum (2 x^2)^n/(2n+1)!!`.
fn erf(x: f64) -> f64 {
    if x.abs() > 6.0 {
        return x.signum();
    }
    let (mut term, mut sum, mut n) = (1.0f64, 1.0f64, 0.0);
    while term > 1e-18 * sum {
        n += 1.0;
        term *= 2.0 * x * x / (2.0 * n + 1.0);
        sum += term;
    }
    2.0 / PI.sqrt() * x * (-x * x).exp() * sum
}

/// The root of a rising `f` between `lo` and `hi`.
fn root(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// A similarity solution of 1-D evaporation (SPEC-LIT 20.16): the interface
/// at `2 b sqrt(a t)`, `a` the diffusivity of the side that conducts.
#[derive(Clone, Copy)]
struct Similar {
    b: f64,
    a: f64,
    /// Half the interface's speed over the conducting side's, in `b`'s units.
    e: f64,
    hot: f64,
}

impl Similar {
    fn front(&self, t: f64) -> f64 {
        2.0 * self.b * (self.a * t).sqrt()
    }

    fn at_front(&self, x: f64) -> f64 {
        (x / (2.0 * self.b)).powi(2) / self.a
    }
}

/// Neumann's vapour layer on a hot wall, the vapour at rest.
fn stefan() -> Similar {
    let (a, hot) = (1e-4, 10.0);
    let b = root(|b| b * (b * b).exp() * erf(b) - 0.1 / PI.sqrt(), 1e-6, 2.0);
    Similar { b, a, e: 0.0, hot }
}

fn stefan_theta(s: &Similar, x: f64, t: f64) -> f64 {
    if x < s.front(t) { s.hot * (1.0 - erf(x / (2.0 * (s.a * t).sqrt())) / erf(s.b)) } else { 0.0 }
}

/// The sucking interface: superheated liquid that evaporates into vapour at
/// `T_sat` at rest, and is pushed away by it.
const SUCK: [f64; 6] = [100.0, 1.0, 2000.0, 0.1, 2e5, 5.0];

fn sucking() -> Similar {
    let [r1, r2, c, k, l, hot] = SUCK;
    let a = k / (r1 * c);
    let f = |b: f64| {
        let e = b * r2 / r1;
        r2 * l * b * a.sqrt() - k * hot * (-e * e).exp() / (PI.sqrt() * (1.0 - erf(e)) * a.sqrt())
    };
    let b = root(f, 1e-6, 200.0);
    Similar { b, a, e: b * r2 / r1, hot }
}

fn sucking_theta(s: &Similar, x: f64, t: f64) -> f64 {
    let v = (x - s.front(t)) / (2.0 * (s.a * t).sqrt());
    if v > 0.0 { s.hot * (erf(v + s.e) - erf(s.e)) / (1.0 - erf(s.e)) } else { 0.0 }
}

/// Both solutions put back into their equations by differences: the heat
/// equation of the side that conducts, moving at `u`, its two temperatures,
/// and the heat arriving at the front against the mass that leaves it.
#[test]
fn the_similarity_solutions_satisfy_their_equations() {
    let check = |name: &str, s: &Similar, theta: &dyn Fn(f64, f64) -> f64, side: f64, u: f64, k: f64, mass: f64| {
        let t = s.at_front(1e-3);
        let len = (s.a * t).sqrt();
        let front = |t: f64| s.front(t);
        let speed = (front(t * 1.0001) - front(t * 0.9999)) / (2e-4 * t);
        let (dx, dt) = (1e-3 * len, 1e-4 * t);
        for z in [0.1, 0.4, 0.9] {
            let x = front(t) + side * z * if side < 0.0 { front(t) } else { 2.0 * len };
            let tt = (theta(x, t + dt) - theta(x, t - dt)) / (2.0 * dt);
            let tx = (theta(x + dx, t) - theta(x - dx, t)) / (2.0 * dx);
            let txx = (theta(x + dx, t) - 2.0 * theta(x, t) + theta(x - dx, t)) / (dx * dx);
            let r = (tt + u * speed * tx - s.a * txx).abs() * t / s.hot;
            assert!(r < 1e-5, "{name}: the heat equation is off by {r:e} at {z}");
        }
        let d = |h: f64| (theta(front(t) + side * h, t)) / h;
        let q = k * (2.0 * d(1e-4 * len) - d(2e-4 * len));
        assert!((q / (mass * speed) - 1.0).abs() < 1e-5, "{name}: the front's heat is off by {:e}", q / (mass * speed) - 1.0);
        assert!(theta(front(t), t).abs() < 1e-9);
    };
    let s = stefan();
    assert!((s.b - 0.2200163).abs() < 1e-7 && (stefan_theta(&s, 0.0, 1.0) - s.hot).abs() < 1e-12);
    check("Stefan", &s, &|x, t| stefan_theta(&s, x, t), -1.0, 0.0, 0.1, 1.0 * 1e5);
    let s = sucking();
    assert!((sucking_theta(&s, 1.0, 1e-3) - s.hot).abs() < 1e-12);
    // The liquid is pushed at (1 - rho2/rho1) of the front's speed.
    check("sucking", &s, &|x, t| sucking_theta(&s, x, t), 1.0, 1.0 - SUCK[1] / SUCK[0], SUCK[3], SUCK[1] * SUCK[4]);
}

/// What a 1-D run leaves.
struct Line {
    /// Metres of vapour.
    vapour: f64,
    /// `T - T_sat` in the first cell.
    first: f64,
    mixed: usize,
    subs: i32,
    pending: f64,
}

/// `s` from `t0` to `t1` in `steps`; the front starts at `x0`.
fn line(gpu: &Gpu, s: &Setup, x0: f64, theta: impl Fn(f64) -> f64, time: f64, steps: usize) -> Result<Line> {
    let mesh = s.mesh()?;
    let hm = &mesh.1;
    let m = GpuMesh::upload(gpu, hm)?;
    let h = s.size[0] / s.n[0] as f64;
    let x: Vec<f64> = hm.c.iter().map(|c| w64(c.x)).collect();
    let alpha: Vec<f64> = x.iter().map(|x| ((x - x0) / h + 0.5).clamp(0.0, 1.0)).collect();
    let th: Vec<f64> = x.iter().map(|x| theta(*x)).collect();
    let mut vof = s.build(gpu, &mesh, &m, &alpha, &th)?;
    let mut subs = 0;
    for _ in 0..steps {
        subs = subs.max(vof.step(gpu, (time / steps as f64) as Scalar)?.n_sub_cycles);
    }
    let a = wide(gpu, &vof.alpha().f, hm.n_cells)?;
    let t = wide(gpu, &vof.temperature().expect("on").f, hm.n_cells)?;
    assert!(a.iter().chain(&t).all(|v| v.is_finite()), "a field is not finite");
    Ok(Line {
        vapour: a.iter().map(|a| (1.0 - a) * h).sum(),
        first: t[0] - w64(s.t_sat as Scalar),
        mixed: a.iter().filter(|a| **a > 1e-6 && **a < 1.0 - 1e-6).count(),
        subs,
        pending: vof.interface_heat(gpu)?.map_or(0.0, |k| k.pending_mass / k.evaporated_mass),
    })
}

/// The ways E1 and, but for the last, E2 are run; the last is SPEC-LIT 20.9's, with no bar.
type Way = (&'static str, bool, Option<f64>);
const WAYS: [Way; 3] = [("compression", false, None), ("THINC", true, None), ("Lee 1e5", false, Some(1e5))];

/// **E1.** 20.9's Stefan problem: the layer and the wall's flux within 2 %.
fn stefan_layer((way, thinc, lee): Way) -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let exact = stefan();
    let (t0, time) = (exact.at_front(1e-4), 1.239e-2);
    let t1 = t0 + time;
    let flux = 0.1 * exact.hot / (erf(exact.b) * (PI * exact.a * t1).sqrt());
    for (n, steps) in [(50, 620), (100, 1239), (200, 2478)] {
        let s = Setup { thinc, lee, ..stefan_setup(n) };
        let r = line(&gpu, &s, 1e-4, |x| stefan_theta(&exact, x, t0), time, steps)?;
        let h = 1e-3 / n as f64;
        let layer = r.vapour / exact.front(t1) - 1.0;
        let q = 0.1 * (exact.hot - r.first) / (0.5 * h) / flux - 1.0;
        println!(
            "[20.16] E1 {way} N {n}: layer {:+.2} %, wall flux {:+.2} %, {} mixed cells, {} sub-cycles, owed {:.1e}",
            100.0 * layer, 100.0 * q, r.mixed, r.subs, r.pending
        );
        if lee.is_none() {
            row("E1", &format!("{way} N {n}: layer thickness"), layer.abs(), 2e-2);
            row("E1", &format!("{way} N {n}: wall flux"), q.abs(), 2e-2);
        }
    }
    Ok(())
}

#[test]
fn e1_the_stefan_layer() -> Result<()> {
    stefan_layer(WAYS[0])
}

#[test]
fn e1_the_stefan_layer_with_thinc() -> Result<()> {
    stefan_layer(WAYS[1])
}

#[test]
fn e1_the_stefan_layer_of_lees_model() -> Result<()> {
    stefan_layer(WAYS[2])
}

/// **E2.** The sucking interface: the front's travel from 1 to 3 mm.
fn sucking_interface((way, thinc, lee): Way) -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let exact = sucking();
    let (x0, size) = (1e-3, 5e-3);
    let t0 = exact.at_front(x0);
    let time = 8.0 * t0;
    let layer = 2.0 * (exact.a * t0).sqrt();
    println!("[20.16] E2: b {:.4}, t0 {t0:.4e} s, the liquid's layer {layer:.3e} m at t0", exact.b);
    let mut errors = Vec::new();
    for n in [200usize, 400, 800] {
        let s = Setup {
            size: [size, 1e-5, 1e-5],
            n: [n, 1, 1],
            held: [None; 6],
            props: VofProperties { rho1: 100.0, rho2: 1.0, ..stefan_setup(1).props },
            cp: [SUCK[2]; 2],
            kappa: [SUCK[3]; 2],
            latent: SUCK[4],
            thinc,
            lee,
            ..stefan_setup(1)
        };
        // The front's first Courant number is 0.4.
        let steps = (time * exact.b * (exact.a / t0).sqrt() / (0.4 * size / n as f64)).ceil() as usize;
        let r = line(&gpu, &s, x0, |x| sucking_theta(&exact, x, t0), time, steps)?;
        let err = (r.vapour - x0) / (exact.front(t0 + time) - x0) - 1.0;
        println!(
            "[20.16] E2 {way} N {n}: travel {:+.2} %, {:.1} cells in the layer at t0, {steps} steps, {} mixed \
             cells, {} sub-cycles, owed {:.1e}",
            100.0 * err, layer * n as f64 / size, r.mixed, r.subs, r.pending
        );
        errors.push(err.abs());
    }
    for i in 0..2 {
        let order = (errors[i] / errors[i + 1]).log2();
        println!("[20.16] E2 {way}: order {order:.2} (0.7 to 1.5)");
        if !(0.7..=1.5).contains(&order) {
            println!("[20.16] MISSED: E2 {way}: order {order:.2}");
        }
    }
    row("E2", &format!("{way} N 800: the front's travel"), errors[2], 4e-2);
    Ok(())
}

#[test]
fn e2_the_sucking_interface() -> Result<()> {
    sucking_interface(WAYS[0])
}

#[test]
fn e2_the_sucking_interface_with_thinc() -> Result<()> {
    sucking_interface(WAYS[1])
}

/// **E3.** Hot vapour over saturated liquid at rest: a surface at the slope
/// 1/2 recedes along its normal as the level one does.
#[test]
fn e3_an_oblique_surface_evaporates_by_its_true_area() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let h = 1e-5;
    // St = 1 and a density ratio of 2, so that the surface crosses cells.
    let run = |thinc: bool, nx: usize, slope: f64| -> Result<(f64, f64)> {
        let (ny, y0) = (160usize, 60.3 * h);
        let s = Setup {
            size: [nx as f64 * h, ny as f64 * h, h],
            n: [nx, ny, 1],
            sides: ["symmetry", "symmetry", "symmetry", "open", "empty", "empty"],
            held: [None, None, None, Some(100.0), None, None],
            props: VofProperties { rho1: 2.0, ..stefan_setup(1).props },
            thinc,
            ..stefan_setup(1)
        };
        let mesh = s.mesh()?;
        let hm = &mesh.1;
        let m = GpuMesh::upload(&gpu, hm)?;
        let x = hm.geom64();
        let mid = 0.5 * s.size[0];
        let top = |x: f64| y0 + slope * (x - mid);
        let alpha: Vec<f64> = (0..hm.n_cells)
            .map(|c| {
                let (a, y) = (x.c[c].x, x.c[c].y - 0.5 * h);
                under_edge((top(a - 0.5 * h) - y) / h, (top(a + 0.5 * h) - y) / h)
            })
            .collect();
        let normal = 1.0 / (1.0 + slope * slope).sqrt();
        let th: Vec<f64> = (0..hm.n_cells)
            .map(|c| 100.0 * erf(((x.c[c].y - top(x.c[c].x)) * normal).max(0.0) / (8.0 * h)))
            .collect();
        let mut vof = s.build(&gpu, &mesh, &m, &alpha, &th)?;
        // The layer grows from 8 to 25 cells.
        for _ in 0..360 {
            vof.step(&gpu, 1e-6)?;
        }
        // The middle third, clear of the side walls.
        let a = wide(&gpu, &vof.alpha().f, hm.n_cells)?;
        let inside = |c: usize| nx < 3 || (x.c[c].x - mid).abs() < s.size[0] / 6.0;
        let lost: f64 = (0..hm.n_cells).filter(|&c| inside(c)).map(|c| (alpha[c] - a[c]) * h * h).sum();
        let wide = if nx < 3 { nx as f64 * h } else { (0..nx).filter(|i| ((*i as f64 + 0.5) * h - mid).abs() < s.size[0] / 6.0).count() as f64 * h };
        let k = vof.interface_heat(&gpu)?.expect("on");
        // Metres of recession along the normal, and the links' area over the true.
        Ok((lost / wide * normal, k.area / (s.size[0] / normal * h)))
    };
    for thinc in [false, true] {
        let way = if thinc { "THINC" } else { "compression" };
        let (level, _) = run(thinc, 1, 0.0)?;
        let (oblique, area) = run(thinc, 90, 0.5)?;
        println!(
            "[20.16] E3 {way}: recession {:.3} cells level, {:.3} oblique; the links' area {area:.4} of the plane's",
            level / h, oblique / h
        );
        row("E3", &format!("{way}: oblique against level, per area"), (oblique / level - 1.0).abs(), 5e-2);
    }
    Ok(())
}

/// **E4.** Everything at `T_sat + 10` and an interface of so small an
/// accommodation coefficient that it alone decides the rate.
#[test]
fn e4_the_resistance_of_the_interface() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (sigma, molar_mass, p_ref, hot): (f64, f64, f64, f64) = (4e-5, 0.018, 1.013e5, 10.0);
    let r = ofgpu::vof_interface_heat::R_GAS;
    let base = stefan_setup(100);
    let (t, l) = (base.t_sat, base.latent);
    let both = 2.0 * sigma / (2.0 - sigma) * (molar_mass / (2.0 * PI * r)).sqrt();
    let tanasawa = both * l * 1.0 / t.powf(1.5) * hot;
    let tg = t + hot;
    let ps = p_ref * (l * molar_mass / r * (1.0 / t - 1.0 / tg)).exp();
    let schrage = both * (ps - p_ref) / tg.sqrt();
    let (sg, mm) = (sigma as Scalar, molar_mass as Scalar);
    for (kinetics, want) in [
        (Kinetics::Tanasawa { sigma: sg, molar_mass: mm }, tanasawa),
        (Kinetics::Schrage { sigma: sg, molar_mass: mm, p_ref: p_ref as Scalar }, schrage),
    ] {
        let s = Setup { kinetics, held: [Some(hot), Some(hot), None, None, None, None], ..base.clone() };
        let mesh = s.mesh()?;
        let m = GpuMesh::upload(&gpu, &mesh.1)?;
        let alpha: Vec<f64> = mesh.1.c.iter().map(|c| if w64(c.x) < 5e-4 { 0.0 } else { 1.0 }).collect();
        let mut vof = s.build(&gpu, &mesh, &m, &alpha, &vec![hot; 100])?;
        let (dt, steps) = (1e-5, 200);
        for _ in 0..steps {
            vof.step(&gpu, dt as Scalar)?;
        }
        let k = vof.interface_heat(&gpu)?.expect("on");
        let rate = k.heat_mass / (steps as f64 * dt) / 1e-10;
        println!(
            "[20.16] E4 {}: {rate:.4e} kg/(m^2 s) against {want:.4e}; h_i d/k = {:.1e}",
            kinetics.name(),
            want * l / hot * 5e-4 / 0.1
        );
        row("E4", &format!("{}: the closed rate", kinetics.name()), (rate / want - 1.0).abs(), 2e-2);
    }
    Ok(())
}

/// A tank of SLO-01's kind with an open top: slip walls, `n` cells a metre.
fn open_tank(nx: usize, gravity: InterfaceGravity) -> Setup {
    Setup {
        size: [1.0, 0.7, 1.0 / nx as f64],
        n: [nx, 7 * nx / 10, 1],
        sides: ["symmetry", "symmetry", "symmetry", "open", "empty", "empty"],
        held: [None; 6],
        props: VofProperties {
            rho1: 998.2,
            rho2: 1.2,
            mu1: 1.002e-3,
            mu2: 1.8e-5,
            sigma: 0.0,
            g: Vec3::new(0.0, -G as Scalar, 0.0),
            c_alpha: 1.0,
        },
        cp: [4182.0, 1005.0],
        kappa: [0.6, 0.026],
        latent: 2.26e6,
        gravity,
        p_tolerance: if SINGLE { 1e-6 } else { 1e-10 },
        ..stefan_setup(1)
    }
}

/// **E5, E7.** 20.14's S3 under an open top, everything at `T_sat`: nothing
/// evaporates and the liquid's centroid goes where it goes without the model.
#[test]
fn e5_e7_a_saturated_slosh_evaporates_nothing() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let period = 2.0 * PI / (0.8 * mode(1, 1.0, 0.5).1);
    let motion = sway(2e-3, period)?;
    let g = DVec3::new(0.0, -G, 0.0);
    for (gravity, name) in [(InterfaceGravity::Mixture, "mixture"), (InterfaceGravity::Sharp, "sharp")] {
        let mut paths = Vec::new();
        for phase_change in [false, true] {
            let s = Setup { phase_change, ..open_tank(50, gravity) };
            let mesh = s.mesh()?;
            let hm = &mesh.1;
            let m = GpuMesh::upload(&gpu, hm)?;
            let alpha = below(hm, s.n, s.size, 1, |_, _| 0.5);
            let mut vof = s.build(&gpu, &mesh, &m, &alpha, &vec![0.0; hm.n_cells])?;
            vof.set_motion(&gpu, motion.frame(0.0, g))?;
            let steps = 800;
            let dt = 5.0 * period / steps as f64;
            let mut path = Vec::new();
            for i in 1..=steps {
                vof.set_motion(&gpu, motion.frame(i as f64 * dt, g))?;
                vof.step(&gpu, dt as Scalar)?;
                path.push(vof.tank_measure(&gpu)?.centroid);
            }
            paths.push(path);
            if let Some(k) = vof.interface_heat(&gpu)? {
                let liquid = 998.2 * vof.tank_measure(&gpu)?.liquid_volume;
                let mass = k.evaporated_mass.abs().max(k.heat_mass.abs()) + k.pending_mass.abs();
                assert!(k.area > 0.9 * 0.02, "E5: no interface was found");
                assert!(row("E5", &format!("{name}: |mass| over the liquid's"), mass / liquid, 1e-12) || SINGLE);
            }
        }
        let x0 = 0.5;
        let far = |f: &dyn Fn(usize) -> f64| (0..paths[0].len()).fold(0.0f64, |m, i| m.max(f(i)));
        let peak = far(&|i| (paths[0][i].x - x0).abs());
        let gap = far(&|i| (paths[0][i] - paths[1][i]).mag());
        assert!(peak > 1e-3, "E7: the tank did not slosh");
        row("E7", &format!("{name}: centroid path with against without, of its peak {peak:.2e} m"), gap / peak, 1e-12);
    }
    Ok(())
}

/// Nitrogen at 1 atm: the supervisor's textbook values, their source to be
/// checked in SLO-04. The tank is 0.2 m wide with 0.1 m of liquid.
fn nitrogen(n: [usize; 3], width: f64, gravity: InterfaceGravity) -> Setup {
    Setup {
        size: [width, 0.16, 0.01],
        n,
        sides: ["wall", "wall", "wall", "open", "empty", "empty"],
        props: VofProperties {
            rho1: 806.1,
            rho2: 4.612,
            mu1: 1.6e-4,
            mu2: 5.4e-6,
            sigma: 8.9e-3,
            g: Vec3::new(0.0, -G as Scalar, 0.0),
            c_alpha: 1.0,
        },
        cp: [2041.0, 1124.0],
        kappa: [0.146, 0.0075],
        t_sat: 77.355,
        latent: 1.992e5,
        p_tolerance: if SINGLE { 1e-6 } else { 1e-9 },
        ..open_tank(10, gravity)
    }
}

/// **E6.** The liquid 2 K above `T_sat`, five natural periods at rest and
/// swayed at resonance. No bar, and no answer yet: SPEC-LIT 20.16 says what of
/// the figures is the mesh.
#[test]
#[ignore = "R: recorded run, no bar, 20 to 60 minutes (SPEC-LIT 20.16)"]
fn e6_a_superheated_tank_at_rest_and_at_resonance() -> Result<()> {
    let Ok(gpu) = Gpu::new(0) else { return Ok(()) };
    let (hot, depth) = (2.0, 0.1);
    let period = 2.0 * PI / mode(1, 0.2, depth).1;
    let time = 5.0 * period;
    let g = DVec3::new(0.0, -G, 0.0);
    let half_space = {
        let s = nitrogen([1; 3], 0.2, InterfaceGravity::Mixture);
        let a = s.kappa[0] / (806.1 * s.cp[0]);
        // The layer of a level surface, conduction alone.
        println!("[20.16] E6: {time:.3} s, the layer of a surface at rest 2 sqrt(a t) = {:.2e} m", 2.0 * (a * time).sqrt());
        2.0 * s.kappa[0] * hot * (time / (PI * a)).sqrt() / s.latent * 0.2 * 0.01
    };
    println!("[20.16] E6: a half space at rest evaporates {half_space:.4e} kg");
    // One column of finer cells, at rest: what the meshes below do not see.
    for ny in [40usize, 80, 160, 320, 640, 1280] {
        let s = nitrogen([1, ny, 1], 0.2 / 50.0, InterfaceGravity::Sharp);
        let s = Setup { sides: ["symmetry", "symmetry", "wall", "open", "empty", "empty"], ..s };
        let mesh = s.mesh()?;
        let m = GpuMesh::upload(&gpu, &mesh.1)?;
        let alpha = below(&mesh.1, s.n, s.size, 1, |_, _| depth);
        let th: Vec<f64> = alpha.iter().map(|a| if *a >= 0.5 { hot } else { 0.0 }).collect();
        let mut vof = s.build(&gpu, &mesh, &m, &alpha, &th)?;
        for _ in 0..500 {
            vof.step(&gpu, (time / 500.0) as Scalar)?;
        }
        let mass = 50.0 * vof.interface_heat(&gpu)?.expect("on").heat_mass;
        println!("[20.16] E6 a column at rest, cells of {:.3} mm: {mass:.4e} kg, {:.3} of the half space", 160.0 / ny as f64, mass / half_space);
    }
    for (gravity, name) in [(InterfaceGravity::Mixture, "mixture"), (InterfaceGravity::Sharp, "sharp")] {
        for (nx, steps) in [(50usize, 800usize), (100, 1600)] {
            let mut masses = Vec::new();
            for (state, amplitude) in [("at rest", 0.0), ("at resonance", 2e-3)] {
                let clock = std::time::Instant::now();
                let s = nitrogen([nx, 4 * nx / 5, 1], 0.2, gravity);
                let mesh = s.mesh()?;
                let hm = &mesh.1;
                let m = GpuMesh::upload(&gpu, hm)?;
                let alpha = below(hm, s.n, s.size, 1, |_, _| depth);
                let th: Vec<f64> = alpha.iter().map(|a| if *a >= 0.5 { hot } else { 0.0 }).collect();
                let mut vof = s.build(&gpu, &mesh, &m, &alpha, &th)?;
                let motion = sway(amplitude, period)?;
                vof.set_motion(&gpu, motion.frame(0.0, g))?;
                let v0 = vof.tank_measure(&gpu)?.liquid_volume;
                let dt = time / steps as f64;
                let (mut most, mut now, mut area, mut mass) = (0.0f64, 0.0, 0.0, Vec::new());
                for i in 1..=steps {
                    vof.set_motion(&gpu, motion.frame(i as f64 * dt, g))?;
                    vof.step(&gpu, dt as Scalar)?;
                    if i % (steps / 100) == 0 {
                        let u = gpu.download(&vof.u().f)?;
                        let a = wide(&gpu, &vof.alpha().f, hm.n_cells)?;
                        let v = &hm.geom64().v;
                        now = (0..hm.n_cells).map(|c| 0.5 * 806.1 * a[c] * v[c] * w64(u[c].mag()).powi(2)).sum();
                        most = most.max(now);
                        let k = vof.interface_heat(&gpu)?.expect("on");
                        area += 0.01 * k.area;
                        if i % (steps / 5) == 0 {
                            mass.push(k.evaporated_mass);
                        }
                    }
                }
                let k = vof.interface_heat(&gpu)?.expect("on");
                let top = 806.1 * (v0 - vof.tank_measure(&gpu)?.liquid_volume) - k.evaporated_mass;
                println!(
                    "[20.16] E6 {name} {nx} x {} {state}: evaporated {:.4e} kg ({:.3} of the half space), by period \
                     {}, owed {:.1e}; the liquid's kinetic energy {now:.3e} J at the end, {most:.3e} at most; mean \
                     area {:.4} of the level one; liquid lost over the top {top:.1e} kg; {:.0} s",
                    4 * nx / 5,
                    k.evaporated_mass,
                    k.evaporated_mass / half_space,
                    mass.iter().map(|m| format!("{m:.3e}")).collect::<Vec<_>>().join(" "),
                    k.pending_mass,
                    area / (0.2 * 0.01),
                    clock.elapsed().as_secs_f64()
                );
                assert!(k.evaporated_mass.is_finite());
                masses.push(k.evaporated_mass);
            }
            println!("[20.16] E6 {name} {nx} x {}: resonance over rest {:.3}", 4 * nx / 5, masses[1] / masses[0]);
        }
    }
    Ok(())
}
