// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The capture gates themselves: one per module the registry marks `Gate`.
//!
//! `SPEC-LIT` 81.9. A gate may live anywhere in the tree - the registry looks
//! its name up across `src/`, and `src/species.rs` deliberately keeps its
//! own, to show that it can. Most live here, because most of them want the
//! same three lines of scaffolding and there is no reason to write those
//! nineteen times.
//!
//! Every gate here is the same shape and it is not an accident: build,
//! iterate, read back. What differs between two of them is the physics, and
//! that is the only thing that should differ.
//!
//! Provenance: ORIGINAL. The meshes are this crate's own generator, the
//! coefficients are each module's published defaults, and nothing here
//! computes physics - it compares this crate against itself. No GPL-licensed
//! source was consulted.

use crate::capture::{buf, capture_replays_bitwise, field};
use crate::error::Result;
use crate::field::{GpuScalarField, GpuSurfaceScalarField, GpuVectorField};
use crate::field_setup::{NutRoughness, WallFaces};
use crate::turbulence::{FlowState, TurbulenceControls};
use crate::wallfunctions::WallFunctionCoeffs;
use crate::{DevBuf, Gpu, GpuMesh, HostMesh, Scalar, Vec3};

fn gpu() -> Option<Gpu> {
    Gpu::new(0).ok()
}

/// A closed 4x4x4 box: the operators need a mesh, and nothing here is a
/// statement about a mesh.
fn box4() -> HostMesh {
    let (mut m, points, faces) =
        crate::mesh::topology::tests::box_mesh([4, 4, 4], Vec3::new(0.25, 0.25, 0.25));
    m.compute_geometry(&points, &faces).expect("geometry");
    m.build_cell_face_maps();
    m
}

/// Turbulence controls with **`fixed_iters` on**.
///
/// This is the whole reason the fixed-iteration mode exists. The adaptive
/// residual test DMAs a convergence flag to the host every `check_interval`
/// sweeps, and `SPEC-LIT` 81.3 now refuses that inside a capture by name
/// rather than letting the driver return an unattributed error. A gate that
/// forgot this line would fail with that message, which is the point.
fn fixed(dt: Scalar) -> TurbulenceControls {
    let mut ctrl = TurbulenceControls {
        steady: false,
        delta_t: dt,
        k_relax: 1.0,
        eps_relax: 1.0,
        nut_max_coeff: 1e8,
        ..Default::default()
    };
    ctrl.k_solver.fixed_iters = true;
    ctrl.k_solver.max_iter = 4;
    ctrl.k_solver.report_residuals = false;
    ctrl.epsilon_solver = ctrl.k_solver;
    ctrl
}

/// Wall distance and its gradient, for the models that need one. Values are
/// arbitrary and positive; a bitwise-replay gate is a statement about
/// determinism, not about a boundary layer.
fn wall_distance(gpu: &Gpu, n: usize) -> Result<(DevBuf<Scalar>, DevBuf<Vec3>)> {
    let y: Vec<Scalar> = (0..n).map(|i| 0.01 + 0.002 * (i % 7) as Scalar).collect();
    let g: Vec<Vec3> = (0..n).map(|_| Vec3::new(0.0, 1.0, 0.0)).collect();
    Ok((gpu.upload(&y)?, gpu.upload(&g)?))
}

/// A quiescent flow state: `U = 0`, `phi = 0`. Every cell then evolves by the
/// model's own equations, which is the cleanest thing to replay.
struct Quiet {
    u: GpuVectorField,
    phi: GpuSurfaceScalarField,
}

impl Quiet {
    fn new(gpu: &Gpu, m: &GpuMesh) -> Result<Self> {
        Ok(Self {
            u: GpuVectorField::zeros(gpu, m, "U")?,
            phi: GpuSurfaceScalarField::zeros(gpu, m, "phi")?,
        })
    }
    fn state(&self) -> FlowState<'_> {
        FlowState::new(&self.u, &self.phi, 1e-3)
    }
}

// ==========================================================================
//  The RAS two-equation family
// ==========================================================================

// ==========================================================================
//  81.9  The gates
// ==========================================================================

/// `SPEC-LIT` 39: Wilcox k-omega.
#[test]
fn the_k_omega_correction_replays_bitwise() {
    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let ctrl = fixed(1e-3);
    let wf = WallFaces::none(hm.n_boundary_faces);
    let rough = NutRoughness::none(hm.n_boundary_faces);
    let quiet = Quiet::new(&gpu, &mesh).expect("flow");
    let flow = quiet.state();

    let report = capture_replays_bitwise(
        &gpu,
        "k-omega (SPEC-LIT 39)",
        || {
            let mut m = crate::models::k_omega::KOmega::new(
                &gpu,
                &hm,
                &mesh,
                Default::default(),
                ctrl,
                WallFunctionCoeffs::default(),
                &wf,
                &rough,
            )?;
            gpu.write(&mut m.k_mut().f, &vec![0.05 as Scalar; hm.n_cells])?;
            gpu.write(&mut m.omega_mut().f, &vec![50.0 as Scalar; hm.n_cells])?;
            m.initialise(&gpu, &flow)?;
            Ok(m)
        },
        |m| m.correct(&gpu, &flow).map(|_| ()),
        |m| {
            Ok(vec![
                field(&gpu, "k", m.k())?,
                field(&gpu, "omega", m.omega())?,
                field(&gpu, "nut", m.nut())?,
            ])
        },
    )
    .expect("SPEC-LIT 81.7: k-omega must capture and replay bitwise");
    println!("  k-omega: {report}");
}

/// `SPEC-LIT` 143.3: Wilcox (2006) k-omega.
#[test]
fn the_k_omega_2006_correction_replays_bitwise() {
    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let ctrl = fixed(1e-3);
    let wf = WallFaces::none(hm.n_boundary_faces);
    let rough = NutRoughness::none(hm.n_boundary_faces);
    let quiet = Quiet::new(&gpu, &mesh).expect("flow");
    let flow = quiet.state();

    let report = capture_replays_bitwise(
        &gpu,
        "k-omega 2006 (SPEC-LIT 143.3)",
        || {
            let mut m = crate::models::k_omega_2006::KOmega2006::new(
                &gpu,
                &hm,
                &mesh,
                Default::default(),
                ctrl,
                WallFunctionCoeffs::default(),
                &wf,
                &rough,
            )?;
            gpu.write(&mut m.k_mut().f, &vec![0.05 as Scalar; hm.n_cells])?;
            gpu.write(&mut m.omega_mut().f, &vec![50.0 as Scalar; hm.n_cells])?;
            m.initialise(&gpu, &flow)?;
            Ok(m)
        },
        |m| m.correct(&gpu, &flow).map(|_| ()),
        |m| {
            Ok(vec![
                field(&gpu, "k", m.k())?,
                field(&gpu, "omega", m.omega())?,
                field(&gpu, "nut", m.nut())?,
            ])
        },
    )
    .expect("SPEC-LIT 81.7: k-omega 2006 must capture and replay bitwise");
    println!("  k-omega 2006: {report}");
}

/// `SPEC-LIT` 41: Launder-Sharma low-Reynolds k-epsilon.
#[test]
fn the_launder_sharma_correction_replays_bitwise() {
    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let ctrl = fixed(1e-3);
    let wf = WallFaces::none(hm.n_boundary_faces);
    let rough = NutRoughness::none(hm.n_boundary_faces);
    let quiet = Quiet::new(&gpu, &mesh).expect("flow");
    let flow = quiet.state();

    let report = capture_replays_bitwise(
        &gpu,
        "Launder-Sharma (SPEC-LIT 41)",
        || {
            let mut m = crate::models::launder_sharma::LaunderSharmaKE::new(
                &gpu,
                &hm,
                &mesh,
                Default::default(),
                ctrl,
                WallFunctionCoeffs::default(),
                &wf,
                &rough,
            )?;
            gpu.write(&mut m.k_mut().f, &vec![0.05 as Scalar; hm.n_cells])?;
            gpu.write(&mut m.epsilon_mut().f, &vec![0.2 as Scalar; hm.n_cells])?;
            m.initialise(&gpu, &flow)?;
            Ok(m)
        },
        |m| m.correct(&gpu, &flow).map(|_| ()),
        |m| {
            Ok(vec![
                field(&gpu, "k", m.k())?,
                field(&gpu, "epsilon", m.epsilon())?,
                field(&gpu, "nut", m.nut())?,
            ])
        },
    )
    .expect("SPEC-LIT 81.7: Launder-Sharma must capture and replay bitwise");
    println!("  Launder-Sharma: {report}");
}

/// `SPEC-LIT` 44: both k-epsilon variants, RNG and realizable. Two models in
/// one gate because the registry names one file.
#[test]
fn both_ke_variants_replay_bitwise() {
    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let ctrl = fixed(1e-3);
    let wf = WallFaces::none(hm.n_boundary_faces);
    let rough = NutRoughness::none(hm.n_boundary_faces);
    let quiet = Quiet::new(&gpu, &mesh).expect("flow");
    let flow = quiet.state();

    let r = capture_replays_bitwise(
        &gpu,
        "RNG k-epsilon (SPEC-LIT 44)",
        || {
            let mut m = crate::models::ke_variants::RngKe::new(
                &gpu,
                &hm,
                &mesh,
                Default::default(),
                ctrl,
                WallFunctionCoeffs::default(),
                &wf,
                &rough,
            )?;
            gpu.write(&mut m.k_mut().f, &vec![0.05 as Scalar; hm.n_cells])?;
            gpu.write(&mut m.epsilon_mut().f, &vec![0.2 as Scalar; hm.n_cells])?;
            m.initialise(&gpu, &flow)?;
            Ok(m)
        },
        |m| m.correct(&gpu, &flow).map(|_| ()),
        |m| {
            Ok(vec![
                field(&gpu, "k", m.k())?,
                field(&gpu, "epsilon", m.epsilon())?,
                field(&gpu, "nut", m.nut())?,
            ])
        },
    )
    .expect("SPEC-LIT 81.7: RNG k-epsilon must capture and replay bitwise");
    println!("  RNG k-epsilon: {r}");

    let r = capture_replays_bitwise(
        &gpu,
        "realizable k-epsilon (SPEC-LIT 44)",
        || {
            let mut m = crate::models::ke_variants::RealizableKe::new(
                &gpu,
                &hm,
                &mesh,
                Default::default(),
                ctrl,
                WallFunctionCoeffs::default(),
                &wf,
                &rough,
            )?;
            gpu.write(&mut m.k_mut().f, &vec![0.05 as Scalar; hm.n_cells])?;
            gpu.write(&mut m.epsilon_mut().f, &vec![0.2 as Scalar; hm.n_cells])?;
            m.initialise(&gpu, &flow)?;
            Ok(m)
        },
        |m| m.correct(&gpu, &flow).map(|_| ()),
        |m| {
            Ok(vec![
                field(&gpu, "k", m.k())?,
                field(&gpu, "epsilon", m.epsilon())?,
                field(&gpu, "nut", m.nut())?,
            ])
        },
    )
    .expect("SPEC-LIT 81.7: realizable k-epsilon must capture and replay bitwise");
    println!("  realizable k-epsilon: {r}");
}

/// `SPEC-LIT` 40: Menter k-omega SST.
#[test]
fn the_sst_correction_replays_bitwise() {
    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let ctrl = fixed(1e-3);
    let wf = WallFaces::none(hm.n_boundary_faces);
    let rough = NutRoughness::none(hm.n_boundary_faces);
    let quiet = Quiet::new(&gpu, &mesh).expect("flow");
    let flow = quiet.state();
    let (y, _gy) = wall_distance(&gpu, hm.n_cells).expect("y");

    let report = capture_replays_bitwise(
        &gpu,
        "k-omega SST (SPEC-LIT 40)",
        || {
            let mut m = crate::models::k_omega_sst::KOmegaSst::new(
                &gpu,
                &hm,
                &mesh,
                Default::default(),
                ctrl,
                WallFunctionCoeffs::default(),
                &wf,
                &y,
                &rough,
            )?;
            gpu.write(&mut m.k_mut().f, &vec![0.05 as Scalar; hm.n_cells])?;
            gpu.write(&mut m.omega_mut().f, &vec![50.0 as Scalar; hm.n_cells])?;
            m.initialise(&gpu, &flow)?;
            Ok(m)
        },
        |m| m.correct(&gpu, &flow).map(|_| ()),
        |m| {
            Ok(vec![
                field(&gpu, "k", m.k())?,
                field(&gpu, "omega", m.omega())?,
                field(&gpu, "nut", m.nut())?,
            ])
        },
    )
    .expect("SPEC-LIT 81.7: k-omega SST must capture and replay bitwise");
    println!("  k-omega SST: {report}");
}

/// `SPEC-LIT` 164: the scale-adaptive source on SST, on T-S2's sheared
/// fields - `Quiet` has no strain, so no source.
#[test]
fn the_sas_correction_replays_bitwise() {
    use crate::models::sas::fixture;
    let Some(gpu) = gpu() else { return };
    let hm = fixture::block([4, 4, 4], 1.0).expect("block");
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let shear = fixture::Flow::new(&gpu, &hm, &mesh, &fixture::u_of).expect("flow");
    let flow = shear.state();
    let active = std::cell::Cell::new(0usize);

    let report = capture_replays_bitwise(
        &gpu,
        "kOmegaSSTSAS (SPEC-LIT 164)",
        || {
            let mut m =
                fixture::model(&gpu, &hm, &mesh, fixed(1e-3), 0.3, Some(Default::default()))?;
            fixture::write_state(&gpu, &hm, &mut m)?;
            m.initialise(&gpu, &flow)?;
            Ok(m)
        },
        |m| m.correct(&gpu, &flow).map(|_| ()),
        |m| {
            let sas = m.sas().expect("attached");
            active.set(gpu.download(sas.q())?.iter().filter(|&&q| q > 0.0).count());
            Ok(vec![
                field(&gpu, "k", m.k())?,
                field(&gpu, "omega", m.omega())?,
                field(&gpu, "nut", m.nut())?,
                buf(&gpu, "u2", sas.u2())?,
                buf(&gpu, "Q_SAS", sas.q())?,
            ])
        },
    )
    .expect("SPEC-LIT 81.7: kOmegaSSTSAS must capture and replay bitwise");
    println!("  kOmegaSSTSAS: {report}; Q_SAS > 0 in {} of {} cells", active.get(), hm.n_cells);
    assert!(active.get() > 0, "the gate must replay a source that is on");
}

/// `SPEC-LIT` 56: Spalart-Allmaras.
#[test]
fn the_spalart_allmaras_correction_replays_bitwise() {
    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let ctrl = fixed(1e-3);
    let wf = WallFaces::none(hm.n_boundary_faces);
    let rough = NutRoughness::none(hm.n_boundary_faces);
    let quiet = Quiet::new(&gpu, &mesh).expect("flow");
    let flow = quiet.state();
    let (y, _gy) = wall_distance(&gpu, hm.n_cells).expect("y");

    let report = capture_replays_bitwise(
        &gpu,
        "Spalart-Allmaras (SPEC-LIT 56)",
        || {
            let mut m = crate::models::spalart_allmaras::SpalartAllmaras::new(
                &gpu,
                &hm,
                &mesh,
                Default::default(),
                ctrl,
                WallFunctionCoeffs::default(),
                &wf,
                &rough,
                &y,
            )?;
            gpu.write(&mut m.nu_tilda_mut().f, &vec![1e-3 as Scalar; hm.n_cells])?;
            m.initialise(&gpu, &flow)?;
            Ok(m)
        },
        |m| m.correct(&gpu, &flow).map(|_| ()),
        |m| {
            Ok(vec![
                field(&gpu, "nuTilda", m.nu_tilda())?,
                field(&gpu, "nut", m.nut())?,
            ])
        },
    )
    .expect("SPEC-LIT 81.7: Spalart-Allmaras must capture and replay bitwise");
    println!("  Spalart-Allmaras: {report}");
}

/// `SPEC-LIT` 88: the Langtry-Menter transition model, on SST.
///
/// The one thing here that a capture could have broken is §88.4's fixed
/// point: a loop whose trip count depended on a floating-point convergence
/// test would be a data-dependent loop inside the recorded region, and a
/// graph cannot hold one. The trip count is a launch parameter instead, so
/// the sequence is identical every replay - and this is the measurement that
/// says so rather than the argument.
#[test]
fn the_transition_correction_replays_bitwise() {
    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let ctrl = fixed(1e-3);
    let wf = WallFaces::none(hm.n_boundary_faces);
    let rough = NutRoughness::none(hm.n_boundary_faces);
    let quiet = Quiet::new(&gpu, &mesh).expect("flow");
    let flow = quiet.state();
    let (y, _gy) = wall_distance(&gpu, hm.n_cells).expect("y");

    let report = capture_replays_bitwise(
        &gpu,
        "kOmegaSSTLM (SPEC-LIT 88)",
        || {
            let mut m = crate::models::k_omega_sst::KOmegaSst::new(
                &gpu,
                &hm,
                &mesh,
                Default::default(),
                ctrl,
                WallFunctionCoeffs::default(),
                &wf,
                &y,
                &rough,
            )?;
            gpu.write(&mut m.k_mut().f, &vec![0.05 as Scalar; hm.n_cells])?;
            gpu.write(&mut m.omega_mut().f, &vec![50.0 as Scalar; hm.n_cells])?;
            // The two new equations get the SAME fixed-iteration solver the
            // other two have. Not a detail: a checking solve reads its end
            // back and waits for it, and a graph cannot
            // record that. The solve now refuses it by name before it
            // launches (§113.2); before that, the capture failed with
            // CUDA_ERROR_CAPTURED_EVENT. It is how this gate found that `LmControls`
            // defaults to a checking solver, which is right for a run and
            // wrong for a capture.
            let lmc = crate::models::transition::LmControls {
                gamma_solver: ctrl.k_solver,
                gamma_relax: 1.0,
                gamma_conv: ctrl.k_conv(),
                re_thetat_solver: ctrl.k_solver,
                re_thetat_relax: 1.0,
                re_thetat_conv: ctrl.k_conv(),
            };
            let mut lm = crate::models::transition::LangtryMenter::new(
                &gpu,
                &mesh,
                Default::default(),
                lmc,
                &y,
            )?;
            gpu.write(&mut lm.gamma_mut().f, &vec![0.3 as Scalar; hm.n_cells])?;
            gpu.write(&mut lm.re_thetat_mut().f, &vec![250.0 as Scalar; hm.n_cells])?;
            lm.initialise(&gpu, &mesh)?;
            m.set_transition(Some(lm))?;
            m.initialise(&gpu, &flow)?;
            Ok(m)
        },
        |m| m.correct(&gpu, &flow).map(|_| ()),
        |m| {
            let lm = m.transition().expect("attached");
            Ok(vec![
                field(&gpu, "k", m.k())?,
                field(&gpu, "omega", m.omega())?,
                field(&gpu, "nut", m.nut())?,
                field(&gpu, "gamma", lm.gamma())?,
                field(&gpu, "ReThetat", lm.re_thetat())?,
            ])
        },
    )
    .expect("SPEC-LIT 81.7: kOmegaSSTLM must capture and replay bitwise");
    println!("  kOmegaSSTLM: {report}");
}

/// `SPEC-LIT` 90: the 2015 one-equation gamma transition model, on SST.
///
/// The LM gate's reasoning with a fourth equation in the rotation:
/// `GammaControls` mirrors the k settings, which are adaptive, so a
/// checking solve is what a default `gamma` solve would be - and a checking
/// solve reads its end back and waits for it, and the solve
/// refuses that inside a capture by name (§113.2) rather than recording a
/// stale flag. The gate therefore hands `gamma` the SAME
/// fixed-iteration solver the other three equations get, which is right for
/// a capture and what the run's `system/fvSolution` would say.
#[test]
fn the_gamma_transition_correction_replays_bitwise() {
    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let ctrl = fixed(1e-3);
    let wf = WallFaces::none(hm.n_boundary_faces);
    let rough = NutRoughness::none(hm.n_boundary_faces);
    let quiet = Quiet::new(&gpu, &mesh).expect("flow");
    let flow = quiet.state();
    let (y, gy) = wall_distance(&gpu, hm.n_cells).expect("y");

    let report = capture_replays_bitwise(
        &gpu,
        "kOmegaSSTGamma (SPEC-LIT 90)",
        || {
            let mut m = crate::models::k_omega_sst::KOmegaSst::new(
                &gpu, &hm, &mesh, Default::default(), ctrl,
                WallFunctionCoeffs::default(), &wf, &y, &rough,
            )?;
            gpu.write(&mut m.k_mut().f, &vec![0.05 as Scalar; hm.n_cells])?;
            gpu.write(&mut m.omega_mut().f, &vec![50.0 as Scalar; hm.n_cells])?;
            let gcc = crate::models::menter_gamma::GammaControls {
                gamma_solver: ctrl.k_solver,
                gamma_relax: 1.0,
                gamma_conv: ctrl.k_conv(),
            };
            let mut gm = crate::models::menter_gamma::MenterGamma::new(
                &gpu, &mesh, Default::default(), gcc, &y, &gy,
            )?;
            gpu.write(&mut gm.gamma_mut().f, &vec![0.7 as Scalar; hm.n_cells])?;
            gm.initialise(&gpu, &mesh)?;
            m.set_gamma_transition(Some(gm))?;
            m.initialise(&gpu, &flow)?;
            Ok(m)
        },
        |m| m.correct(&gpu, &flow).map(|_| ()),
        |m| {
            let gm = m.gamma_transition().expect("attached");
            Ok(vec![
                field(&gpu, "k", m.k())?,
                field(&gpu, "omega", m.omega())?,
                field(&gpu, "nut", m.nut())?,
                field(&gpu, "gamma", gm.gamma())?,
            ])
        },
    )
    .expect("SPEC-LIT 81.7: kOmegaSSTGamma must capture and replay bitwise");
    println!("  kOmegaSSTGamma: {report}");
}

/// `SPEC-LIT` 6.5 and 16: the LES subgrid models.
#[test]
fn the_les_correction_replays_bitwise() {
    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let ctrl = fixed(1e-3);
    let wf = WallFaces::none(hm.n_boundary_faces);
    let quiet = Quiet::new(&gpu, &mesh).expect("flow");
    let flow = quiet.state();
    let (y, gy) = wall_distance(&gpu, hm.n_cells).expect("y");

    let report = capture_replays_bitwise(
        &gpu,
        "LES subgrid (SPEC-LIT 6.5)",
        || {
            crate::models::les::Les::new(
                &gpu,
                &hm,
                &mesh,
                crate::models::les::LesModel::Smagorinsky,
                Default::default(),
                Default::default(),
                ctrl,
                &wf,
                &y,
                &gy,
            )
        },
        |m| m.correct(&gpu, &flow),
        |m| Ok(vec![field(&gpu, "nut", m.nut())?]),
    )
    .expect("SPEC-LIT 81.7: LES must capture and replay bitwise");
    println!("  LES: {report}");
}

/// `SPEC-LIT` 162 (T20-TRB-04a): Vreman and Sigma, on a sheared field so
/// both kernels write non-zero `nu_t`.
#[test]
fn the_les_vreman_and_sigma_corrections_replay_bitwise() {
    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let ctrl = fixed(1e-3);
    let wf = WallFaces::none(hm.n_boundary_faces);
    let mut u = GpuVectorField::zeros(&gpu, &mesh, "U").expect("U");
    let cells: Vec<Vec3> = hm.c[..hm.n_cells]
        .iter()
        .map(|c| Vec3::new(3.0 * c.y + c.z * c.z, c.x * c.x - c.z, c.x * c.y))
        .collect();
    gpu.write(&mut u.f, &cells).expect("U cells");
    let phi = GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi").expect("phi");
    let flow = FlowState::new(&u, &phi, 1e-3);
    let (y, gy) = wall_distance(&gpu, hm.n_cells).expect("y");

    for model in [crate::models::les::LesModel::Vreman, crate::models::les::LesModel::Sigma] {
        let report = capture_replays_bitwise(
            &gpu,
            &format!("LES {} subgrid (SPEC-LIT 162)", model.name()),
            || {
                crate::models::les::Les::new(
                    &gpu,
                    &hm,
                    &mesh,
                    model,
                    Default::default(),
                    Default::default(),
                    ctrl,
                    &wf,
                    &y,
                    &gy,
                )
            },
            |m| m.correct(&gpu, &flow),
            |m| Ok(vec![field(&gpu, "nut", m.nut())?]),
        )
        .expect("SPEC-LIT 81.7: LES Vreman and Sigma must capture and replay bitwise");
        println!("  LES {}: {report}", model.name());
    }
}

/// `SPEC-LIT` 162.4 (T20-TRB-04b): kEqn's transported subgrid energy, on a
/// sheared field so the production, the sink and `nu_t` all move.
#[test]
fn the_les_keqn_correction_replays_bitwise() {
    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let ctrl = fixed(1e-3);
    let wf = WallFaces::none(hm.n_boundary_faces);
    let mut u = GpuVectorField::zeros(&gpu, &mesh, "U").expect("U");
    let cells: Vec<Vec3> = hm.c[..hm.n_cells]
        .iter()
        .map(|c| Vec3::new(3.0 * c.y + c.z * c.z, c.x * c.x - c.z, c.x * c.y))
        .collect();
    gpu.write(&mut u.f, &cells).expect("U cells");
    let phi = GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi").expect("phi");
    let flow = FlowState::new(&u, &phi, 1e-3);
    let (y, gy) = wall_distance(&gpu, hm.n_cells).expect("y");

    let report = capture_replays_bitwise(
        &gpu,
        "LES kEqn subgrid energy (SPEC-LIT 162.4)",
        || {
            let mut m = crate::models::les_keqn::LesKEqn::new(
                &gpu,
                &hm,
                &mesh,
                Default::default(),
                Default::default(),
                ctrl,
                WallFunctionCoeffs::default(),
                &wf,
                &y,
                &gy,
            )?;
            gpu.write(&mut m.k_mut().f, &vec![0.05 as Scalar; hm.n_cells])?;
            m.initialise(&gpu, &flow)?;
            Ok(m)
        },
        |m| m.correct(&gpu, &flow).map(|_| ()),
        |m| Ok(vec![field(&gpu, "k", m.k())?, field(&gpu, "nut", m.nut())?]),
    )
    .expect("SPEC-LIT 81.7: LES kEqn must capture and replay bitwise");
    println!("  LES kEqn: {report}");
}

/// `SPEC-LIT` 57: the DES length scale, on the SA background.
#[test]
fn the_des_correction_replays_bitwise() {
    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let n = hm.n_cells;
    let (y, gy) = wall_distance(&gpu, n).expect("y");
    let nut = gpu.upload(&vec![1e-4 as Scalar; n]).expect("nut");
    let grad_frob = gpu.upload(&vec![3.0 as Scalar; n]).expect("S");

    let report = capture_replays_bitwise(
        &gpu,
        "DES length scale, SA background (SPEC-LIT 57)",
        || {
            crate::models::des::DesLengthScale::new(
                &gpu,
                &mesh,
                &y,
                &gy,
                crate::models::des::DesBranch::Des97,
                crate::models::des::HybridDelta::MaxEdge,
                crate::models::des::HybridBackground::Sa,
                crate::models::des::DesCoeffs::sa(),
            )
        },
        |m| m.update_sa(&gpu, &nut, &grad_frob, &y, 1e-5, n),
        |m| {
            Ok(vec![
                buf(&gpu, "length", m.length())?,
                buf(&gpu, "shielding", m.shielding())?,
                buf(&gpu, "filterWidth", m.filter_width())?,
            ])
        },
    )
    .expect("SPEC-LIT 81.7: DES must capture and replay bitwise");
    println!("  DES: {report}");
}

/// `SPEC-LIT` 54: the psychrometric update.
#[test]
fn the_psychrometric_update_replays_bitwise() {
    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let n = hm.n_cells;

    let mut t = GpuScalarField::zeros(&gpu, &mesh, "T").expect("T");
    gpu.write(&mut t.f, &vec![300.0 as Scalar; n]).expect("T");
    let mut yv = GpuScalarField::zeros(&gpu, &mesh, "Yv").expect("Yv");
    gpu.write(&mut yv.f, &vec![0.008 as Scalar; n]).expect("Yv");

    let report = capture_replays_bitwise(
        &gpu,
        "psychrometrics (SPEC-LIT 54)",
        || crate::psychro::Psychrometrics::new(&gpu, &mesh, 101325.0),
        |p| p.update(&gpu, &t, &yv),
        |p| {
            Ok(vec![
                buf(&gpu, "w", &p.w)?,
                buf(&gpu, "rh", &p.rh)?,
                buf(&gpu, "h", &p.h)?,
                buf(&gpu, "v", &p.v)?,
                field(&gpu, "Tv", p.virtual_temperature_field())?,
            ])
        },
    )
    .expect("SPEC-LIT 81.7: psychrometrics must capture and replay bitwise");
    println!("  psychrometrics: {report}");
}

/// `SPEC-LIT` 24: momentum, one predictor.
#[test]
fn the_momentum_predictor_replays_bitwise() {
    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");

    let mut ctrl = crate::momentum::MomentumControls {
        nu: 1e-3,
        u_relax: 1.0,
        ..Default::default()
    };
    ctrl.u_solver.fixed_iters = true;
    ctrl.u_solver.max_iter = 4;
    ctrl.u_solver.report_residuals = false;

    let phi = GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi").expect("phi");
    let nut = GpuScalarField::zeros(&gpu, &mesh, "nut").expect("nut");

    let report = capture_replays_bitwise(
        &gpu,
        "momentum predictor (SPEC-LIT 24)",
        || {
            let m = crate::momentum::Momentum::new(&gpu, &mesh, ctrl, Default::default())?;
            let mut u = GpuVectorField::zeros(&gpu, &mesh, "U")?;
            let seed: Vec<Vec3> = (0..hm.n_cells)
                .map(|i| Vec3::new(0.1 + 0.01 * (i % 5) as Scalar, 0.0, 0.0))
                .collect();
            gpu.write(&mut u.f, &seed)?;
            Ok((m, u))
        },
        |(m, u): &mut (_, GpuVectorField)| m.solve(&gpu, u, &phi, &nut).map(|_| ()),
        |(_, u): &(_, GpuVectorField)| {
            let v = gpu.download(&u.f)?;
            let mut flat = Vec::with_capacity(v.len() * 3);
            for c in &v {
                flat.push(c.x);
                flat.push(c.y);
                flat.push(c.z);
            }
            Ok(vec![("U", flat)])
        },
    )
    .expect("SPEC-LIT 81.7: the momentum predictor must capture and replay bitwise");
    println!("  momentum: {report}");
}

// ==========================================================================
//  81.10  The refusal, measured
// ==========================================================================

/// **One module cannot be captured, and this runs the capture to prove it.**
///
/// A refusal written only in prose decays: the module is fixed, or made
/// worse, and the sentence beside it stays the same. So the refusal in
/// [`crate::capture::registry::REGISTRY`] is executed. It must fail, and it
/// must fail *naming the call that makes it impossible* - if it starts to
/// succeed, this test fails and the registry row is out of date in the good
/// direction.
///
/// `src/vof.rs` - `Vof::step` computes an alpha Courant number on the
/// device, **downloads it**, and divides the time step by it to get a
/// sub-cycle count it then loops over on the host. That is the
/// data-dependent trip count a graph cannot hold: the graph would record
/// whatever count the capture happened to see and replay that count for
/// ever. A **prescribed** `nAlphaSubCycles` is now read (T20-VOF-01,
/// `SPEC-LIT` 20.2), but the step still downloads the alpha Courant number
/// to guard that count against maxAlphaCo and to drive the adaptive step,
/// so the read-back and the refusal stand. Dropping the download under a
/// prescribed count with a fixed step is the remaining alternative.
///
/// It used to measure two, the second being the discrete-ordinates sweep of
/// a participating radiation model whose ordinate coupling ran through the
/// host. That module is no longer in this engine; what the test is FOR - a
/// refusal that is run rather than asserted - is unchanged. Since SPEC-LIT
/// 81.16 the step has a recorder of its own, whose gate follows; what is
/// refused here is [`Gpu::capture`] around it.
#[test]
fn the_refusal_is_measured_and_not_asserted() {
    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let n = hm.n_cells;

    let props = crate::vof::VofProperties {
        rho1: 1000.0,
        rho2: 1.0,
        mu1: 1e-3,
        mu2: 1.8e-5,
        sigma: 0.0,
        g: Vec3::new(0.0, 0.0, -9.81),
        c_alpha: 1.0,
    };
    let mut vctrl = crate::vof::VofControls {
        delta_t: 1e-4,
        adjust_time_step: false,
        max_sub_cycles: 1,
        report_continuity: false,
        ..Default::default()
    };
    vctrl.u_solver.fixed_iters = true;
    vctrl.u_solver.max_iter = 2;
    vctrl.u_solver.report_residuals = false;
    vctrl.p_solver = vctrl.u_solver;

    let mut v = crate::vof::Vof::new(&gpu, &hm, &mesh, props, vctrl).expect("vof");
    let a: Vec<Scalar> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
    gpu.write(&mut v.alpha_mut().f, &a).expect("alpha");
    v.initialise(&gpu).expect("init");
    v.step(&gpu, 1e-4).expect("one eager step");
    gpu.sync().expect("sync");

    let err = match gpu.capture(|_| v.step(&gpu, 1e-4).map(|_| ())) {
        Ok(_) => panic!(
            "Vof::step was CAPTURED by Gpu::capture, which would replay the \
             sub-cycle count and the numbers of the step it saw for ever; \
             SPEC-LIT 81.16 has the recorder for it"
        ),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("Gpu::download"),
        "VOF must be refused by the download guard and not by something else \
         - got: {err}"
    );
}

/// `src/vof.rs` - a whole step of `Vof` recorded by the recorder of SPEC-LIT
/// 81.16, solves that stop by their test and all, against the step launched
/// one by one: every field after every step, the time step another each time.
/// The refusal above is of [`Gpu::capture`], which holds no loop and no number
/// of the step; `tests/vof_step_graph.rs` runs this for every model and
/// setting.
#[test]
fn a_step_as_one_graph_replays_bitwise() {
    if gpu().is_none() || cfg!(feature = "single") {
        return;
    }
    let hm = box4();
    let run = |graph: bool| -> Vec<Vec<u64>> {
        let gpu = crate::Gpu::new(0).expect("a second handle");
        if graph {
            gpu.use_step_kernels();
        }
        let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
        let (rho1, rho2, mu1, mu2, c_alpha) = (1000.0, 1.0, 1e-3, 1.8e-5, 1.0);
        let props = crate::vof::VofProperties { rho1, rho2, mu1, mu2, sigma: 0.0, g: Vec3::new(0.0, 0.0, -9.81), c_alpha };
        let mut v = crate::vof::Vof::new(&gpu, &hm, &mesh, props, Default::default()).expect("vof");
        let a: Vec<Scalar> = (0..hm.n_cells).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
        gpu.write(&mut v.alpha_mut().f, &a).expect("alpha");
        v.initialise(&gpu).expect("init");
        if graph {
            v.enable_step_graph(&gpu).expect("a graph");
        }
        let mut out = Vec::new();
        for i in 0..9 {
            let p = v.step(&gpu, 1e-4 * (1 + i % 3) as Scalar).expect("a step");
            let mut all = vec![p.p_rgh.n_iterations as u64, f64::from(p.p_rgh.final_residual).to_bits()];
            for f in [&v.alpha().f, &v.p_rgh().f, &v.phi().f] {
                all.extend(gpu.download(f).expect("field").iter().map(|v| f64::from(*v).to_bits()));
            }
            for u in gpu.download(&v.u().f).expect("U") {
                all.extend([u.x, u.y, u.z].map(|v| f64::from(v).to_bits()));
            }
            out.push(all);
        }
        if graph {
            assert_eq!(v.step_graphs().expect("on").1, 8, "every step but the first is a graph");
        }
        out
    };
    let (plain, graph) = (run(false), run(true));
    assert!(plain[8][1] != 0, "the pressure was solved");
    for (i, (a, b)) in plain.iter().zip(&graph).enumerate() {
        assert_eq!(a.iter().zip(b).filter(|(a, b)| a != b).count(), 0, "step {i}: values that moved");
    }
}

/// **A `PCG` or `DIC` solve cannot be captured, and this says which call.**
///
/// `solver::solve` verifies that the matrix really is symmetric before it
/// runs conjugate gradients or an incomplete Cholesky on it - `SPEC-LIT` 8.2,
/// and the right thing to do, because CG on an asymmetric matrix does not
/// converge slowly, it converges to the wrong answer. The check ends in a
/// host read-back.
///
/// `solve`'s own doc comment has said so since it was written. Nothing held
/// it: `solver.rs`'s capture gate calls `solve_pbicgstab` directly and
/// `models/k_epsilon`'s runs the default, so no test in this crate had ever
/// captured a `PCG` solve. This one does, and requires it to fail naming the
/// call - so if the check ever moves onto the device, this test says so.
/// Since T20-BUO-01a `solve` refuses it itself, by the setting's name, before
/// the check's copy (R-S1, SPEC-LIT 113.2).
///
/// The consequence for a case is concrete and worth stating plainly: choosing
/// `PCG` in `fvSolution` costs that equation its CUDA graph, whatever
/// `fixed_iters` says.
#[test]
fn a_pcg_solve_is_not_capturable_and_says_which_call() {
    use crate::solver::{LinearSolverKind, Preconditioner, SolverControls};

    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let n = hm.n_cells;

    let k = crate::solver::SolverKernels::new(&gpu).expect("kernels");
    let mut w = crate::solver::SolverWorkspace::for_mesh(&gpu, &mesh).expect("workspace");
    let mut a = crate::ldu::GpuLduMatrix::new(&gpu, &mesh).expect("matrix");
    // A symmetric, diagonally dominant system, so the refusal below cannot be
    // the asymmetry refusal wearing the wrong name.
    gpu.write(&mut a.diag, &vec![4.0 as Scalar; n]).expect("diag");
    gpu.write(&mut a.source, &vec![1.0 as Scalar; n]).expect("b");
    let mut psi: crate::DevBuf<Scalar> = gpu.zeros(n).expect("psi");

    let base = SolverControls {
        tolerance: 1e-14,
        rel_tol: 0.0,
        max_iter: 4,
        fixed_iters: true,
        report_residuals: false,
        ..Default::default()
    };

    for (what, ctrl) in [
        (
            "PCG",
            SolverControls { solver: LinearSolverKind::PCG, precon: Preconditioner::Diagonal, ..base },
        ),
        (
            "DIC",
            SolverControls {
                solver: LinearSolverKind::PBiCGStab,
                precon: Preconditioner::Dic,
                ..base
            },
        ),
    ] {
        // Warm, outside the capture, so this is not the first launch.
        crate::solver::solve(&gpu, &k, &mut psi, &a, &mesh, &mut w, &ctrl).expect("warm");
        gpu.sync().expect("sync");

        let err = match gpu.capture(|_| {
            crate::solver::solve(&gpu, &k, &mut psi, &a, &mesh, &mut w, &ctrl).map(|_| ())
        }) {
            Ok(_) => panic!(
                "a {what} solve CAPTURED. If the symmetry check no longer \
                 reads back to the host, say so in SPEC-LIT 81.11 and in \
                 solve()'s own doc comment, both of which currently claim it \
                 does"
            ),
            Err(e) => e.to_string(),
        };
        // T20-BUO-01a: refused by name by `solve` itself (R-S1, SPEC-LIT
        // 113.2) before the check's copy, rather than by the download guard.
        let setting = if what == "PCG" { "solver PCG" } else { "preconditioner DIC" };
        assert!(
            err.contains("solver::solve was called inside a CUDA-graph capture")
                && err.contains(setting)
                && err.contains("SPEC-LIT 113.2"),
            "{what} must be refused by name, naming the call and the setting - \
             got: {err}"
        );
    }
}

// ----------------------------------------------------------------------
//  The pressure backend dispatch
// ----------------------------------------------------------------------

/// The selector, not the solver. `the_fixed_iteration_solve_replays_bitwise`
/// proves the Krylov solve captures; what this gate adds is the seam the
/// SIMPLE loop and every driver actually call - a solve reached through
/// `&mut dyn PressureBackend`, the trait object `choose_pressure_backend`
/// hands back. The selector dispatches that call to the Krylov solve (what
/// `src/solver.rs` gates) or to cuFFT, and the point here is that the
/// TRAIT-OBJECT call itself records into the graph: the shape every real
/// driver uses. The matrix is built by hand on the 4x4x4 box, diagonally
/// dominant WITH off-diagonals, so two fixed sweeps do real work - and as
/// everywhere in this file the test measures that a solve moves the field
/// before it asserts that a replay reproduces it.
#[test]
fn the_pressure_backend_dispatch_replays_bitwise() {
    use crate::pressure::{PbicgstabBackend, PressureBackend, SystemProbe};
    use crate::solver::{LinearSolverKind, Preconditioner, SolverControls};

    let Some(gpu) = gpu() else { return };
    let hm = box4();
    let mesh = GpuMesh::upload(&gpu, &hm).expect("mesh");
    let n = hm.n_cells;

    let ctrl = SolverControls {
        solver: LinearSolverKind::PBiCGStab,
        precon: Preconditioner::Diagonal,
        tolerance: 1e-14,
        rel_tol: 0.0,
        max_iter: 2,
        fixed_iters: true,
        report_residuals: false,
        ..Default::default()
    };

    let build = || {
        let mut backend = PbicgstabBackend::new(ctrl);
        backend.setup(&gpu, &hm, &mesh, &SystemProbe::default())?;
        let mut a = crate::ldu::GpuLduMatrix::new(&gpu, &mesh)?;
        a.zero(&gpu)?;
        gpu.write(&mut a.diag, &vec![4.0 as Scalar; n])?;
        let off = vec![-0.5 as Scalar; hm.n_internal_faces];
        gpu.write(&mut a.upper, &off.clone())?;
        gpu.write(&mut a.lower, &off)?;
        let src: Vec<Scalar> = (0..n).map(|i| 0.5 + 0.25 * ((i % 7) as Scalar)).collect();
        gpu.write(&mut a.source, &src)?;
        let p = gpu.zeros(n)?;
        Ok((backend, a, p))
    };

    // Does one solve move the field? Without this the comparison below is a
    // statement about a constant.
    {
        let mut m = build().expect("build");
        let before = gpu.download(&m.2).expect("p before");
        let b: &mut dyn PressureBackend = &mut m.0;
        b.solve(&gpu, &mut m.2, &m.1, &mesh).expect("solve one");
        let b: &mut dyn PressureBackend = &mut m.0;
        b.solve(&gpu, &mut m.2, &m.1, &mesh).expect("solve two");
        let after = gpu.download(&m.2).expect("p after");
        let moved = before
            .iter()
            .zip(&after)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert!(
            moved > n / 2,
            "only {moved} of {n} cells moved in two pressure-backend solves: \
             a bitwise replay comparison over a field that does not move \
             holds for a graph that launched nothing - SPEC-LIT §81.5"
        );
    }

    let report = capture_replays_bitwise(
        &gpu,
        "pressure backend dispatch (SPEC-LIT §81.9)",
        build,
        |m: &mut (PbicgstabBackend, crate::ldu::GpuLduMatrix, DevBuf<Scalar>)| {
            let b: &mut dyn PressureBackend = &mut m.0;
            b.solve(&gpu, &mut m.2, &m.1, &mesh).map(|_| ())
        },
        |(_, _, p): &(PbicgstabBackend, crate::ldu::GpuLduMatrix, DevBuf<Scalar>)| {
            Ok(vec![buf(&gpu, "p", p)?])
        },
    )
    .expect("SPEC-LIT §81.7: the pressure backend dispatch must capture and replay bitwise");
    println!("  pressure backend: {report}");
}
