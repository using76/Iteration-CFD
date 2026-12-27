// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 81.16 (SPD-04) - a step of `ofgpu-vof` as a CUDA graph is the
//! step launched one by one, to the bit of every field and of every number it
//! reports, whatever changes from step to step: the time step, the count of
//! sub-cycles, the tank's frame, the parts the surface layer's age is carried
//! in, and the iterations of every solve. What a graph cannot hold is refused
//! by name. A machine without a card passes vacuously; the single build has
//! no such graph and says so.
//!
//! No GPL-licensed source was consulted.

use ofgpu::contact_angle::{ContactAngleFaces, ContactAnglePatch};
use ofgpu::field_setup::{setup_scalar_field_with, BcInputs};
use ofgpu::io::case::{Preconditioner, SolverControls};
use ofgpu::io::fields::{PatchFieldSpec, RawScalarField};
use ofgpu::tank_motion::{Harmonic, MotionSource, TankMotion, TankMotionSpec};
use ofgpu::vof::{PhaseChangeModel, Vof, VofControls};
use ofgpu::vof_interface_gravity::InterfaceGravity;
use ofgpu::vof_interface_heat::Kinetics;
use ofgpu::vof_interface_layer::{Renewal, Strain, SurfaceLayer};
use ofgpu::{DVec3, Gpu, GpuMesh, Result, Scalar, Vec3};

#[path = "shared/vof_heat_cases.rs"]
mod heat_cases;
#[path = "shared/vof_tank_cases.rs"]
mod tank_cases;
use heat_cases::{nitrogen, Setup};
use tank_cases::{below, closed_tank_with, tank, w64, G, SINGLE};

/// A `Gpu`, one that takes the kernels a step is recorded from if `graph`.
fn card(graph: bool) -> Option<Gpu> {
    let gpu = Gpu::new(0).ok()?;
    if graph {
        gpu.use_step_kernels();
    }
    Some(gpu)
}

/// Every field a step leaves, in bits, by name.
fn fields(gpu: &Gpu, vof: &Vof<'_>) -> Result<Vec<(&'static str, Vec<u64>)>> {
    let bits = |v: Vec<Scalar>| v.into_iter().map(|v| w64(v).to_bits()).collect::<Vec<_>>();
    let vectors = |v: Vec<Vec3>| bits(v.into_iter().flat_map(|v| [v.x, v.y, v.z]).collect());
    let mut out = vec![
        ("alpha", bits(gpu.download(&vof.alpha().f)?)),
        ("U", vectors(gpu.download(&vof.u().f)?)),
        ("U faces", vectors(gpu.download(&vof.u().bf)?)),
        ("p_rgh", bits(gpu.download(&vof.p_rgh().f)?)),
        ("phi", bits(gpu.download(&vof.phi().f)?)),
        ("phi faces", bits(gpu.download(&vof.phi().bf)?)),
    ];
    if let Some(t) = vof.temperature() {
        out.push(("T", bits(gpu.download(&t.f)?)));
    }
    if let Some([liquid, gas]) = vof.superheat() {
        out.push(("liquid", bits(gpu.download(liquid)?)));
        out.push(("gas", bits(gpu.download(gas)?)));
    }
    if let Some(p) = vof.pending_mass() {
        out.push(("owed", bits(gpu.download(p)?)));
    }
    if let Some(a) = vof.layer_age() {
        out.push(("age", bits(gpu.download(a)?)));
    }
    Ok(out)
}

/// What a step is held to: its numbers, its rows, its fields.
type Step = (String, Vec<(&'static str, Vec<u64>)>);

fn after(gpu: &Gpu, vof: &mut Vof<'_>, dt: Scalar) -> Result<Step> {
    let p = vof.step(gpu, dt)?;
    let more = format!(
        "{p:?} {:?} {:?} {:?} {:?}",
        vof.tank_measure(gpu)?,
        vof.interface_heat(gpu)?,
        vof.layer_budget(gpu)?,
        vof.liquid_energy(gpu)?
    );
    Ok((more, fields(gpu, vof)?))
}

/// `run` launched one by one and as graphs, step by step; the graphs kept
/// and launched.
fn alike(what: &str, run: &dyn Fn(&Gpu, bool) -> Result<(Vec<Step>, (usize, u64))>) -> Result<Option<(usize, u64)>> {
    let (Some(plain), Some(graph)) = (card(false), card(true)) else { return Ok(None) };
    let (a, _) = run(&plain, false)?;
    let (b, graphs) = run(&graph, true)?;
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(&b).enumerate() {
        for ((name, x), (_, y)) in a.1.iter().zip(&b.1) {
            let off = x.iter().zip(y).filter(|(x, y)| x != y).count();
            assert_eq!(off, 0, "{what}: step {i}: {off} of {} values of {name} moved", x.len());
        }
        assert_eq!(a.0, b.0, "{what}: step {i}");
    }
    println!("[81.16] {what}: {} steps the same bits, {graphs:?} graphs kept and launched; {}", a.len(), a[a.len() - 1].0);
    Ok(Some(graphs))
}

/// The time step of step `i`: never the same twice in a row.
fn dt_of(i: usize, base: f64) -> Scalar {
    (base * (1.0 + 0.13 * (i % 5) as f64)) as Scalar
}

/// A tank that is pushed and turned.
fn rolling() -> Result<TankMotion> {
    let mut dofs: [Vec<Harmonic>; 6] = Default::default();
    dofs[0].push(Harmonic { amplitude: 0.01, period: 0.8, phase: 0.4 });
    dofs[5].push(Harmonic { amplitude: 0.05, period: 0.9, phase: 0.2 });
    let source = MotionSource::Harmonics { ramp_time: 0.0, dofs };
    TankMotion::new(&TankMotionSpec { centre: DVec3::new(0.2, 0.1, 0.05), source }, std::path::Path::new("."))
}

/// `steps` steps of a closed box of water and air.
fn water(
    gpu: &Gpu,
    graph: bool,
    steps: usize,
    motion: Option<&TankMotion>,
    each: bool,
    with: impl FnOnce(&mut VofControls),
    mut between: impl FnMut(&Gpu, &mut Vof<'_>, usize) -> Result<()>,
) -> Result<(Vec<Step>, (usize, u64))> {
    let (n, size) = ([14, 12, 6], [0.4, 0.3, 0.15]);
    let hm = tank(n, size, ["wall"; 6])?;
    let m = GpuMesh::upload(gpu, &hm)?;
    let alpha = below(&hm, n, size, 1, |z, x| 0.10 + 0.4 * x - 0.1 * z);
    let down = Vec3::new(0.0, -G as Scalar, 0.0);
    let mut vof = closed_tank_with(gpu, &hm, &m, down, "noSlip", alpha, |c| {
        c.u_solver.tolerance = 1e-10;
        with(c);
    })?;
    let g = DVec3::new(0.0, -G, 0.0);
    if let Some(mo) = motion {
        vof.set_motion(gpu, mo.frame(0.0, g))?;
    }
    vof.initialise_flux_from_velocity(gpu)?;
    vof.initialise(gpu)?;
    vof.measure_each_step(each);
    if graph {
        vof.enable_step_graph(gpu)?;
    }
    let (mut t, mut out) = (0.0, Vec::new());
    for i in 0..steps {
        let dt = dt_of(i, 4e-3);
        t += f64::from(dt);
        if let Some(mo) = motion {
            vof.set_motion(gpu, mo.frame(t, g))?;
        }
        between(gpu, &mut vof, i)?;
        out.push(after(gpu, &mut vof, dt)?);
    }
    Ok((out, vof.step_graphs().unwrap_or_default()))
}

fn leave(_: &Gpu, _: &mut Vof<'_>, _: usize) -> Result<()> {
    Ok(())
}

#[test]
fn a_tank_that_rolls_is_the_same_tank() -> Result<()> {
    if SINGLE {
        return Ok(());
    }
    let motion = rolling()?;
    for (precon, gravity) in [
        (Preconditioner::CartesianMg, InterfaceGravity::Mixture),
        (Preconditioner::CartesianMg, InterfaceGravity::Sharp),
        (Preconditioner::Dic, InterfaceGravity::Mixture),
    ] {
        let run = |gpu: &Gpu, graph: bool| {
            water(gpu, graph, 50, Some(&motion), true, |c| (c.p_solver.precon, c.interface_gravity) = (precon, gravity), leave)
        };
        if let Some((kept, launched)) = alike(&format!("rolling, {precon:?}, {gravity:?}"), &run)? {
            // Every step but the first is a graph, of which few were made.
            assert_eq!(launched, 49);
            assert!(kept <= 8, "{kept} graphs were recorded");
        }
    }
    Ok(())
}

#[test]
fn a_solve_ends_where_it_ended() -> Result<()> {
    if SINGLE {
        return Ok(());
    }
    // By the test after every iteration or every third, by minIter, by an
    // even and an odd maxIter with a turn of the loop to spare and without,
    // after one iteration, and after none.
    let ways: [(i32, i32, i32); 10] =
        [(1, 0, 1000), (3, 0, 1000), (1, 9, 1000), (2, 5, 12), (1, 0, 4), (1, 0, 5), (3, 0, 11), (1, 0, 2), (1, 0, 1), (1, 0, 0)];
    for precon in [Preconditioner::CartesianMg, Preconditioner::Diagonal] {
        for (check_interval, min_iter, max_iter) in ways {
            let set = |c: &mut SolverControls| (c.check_interval, c.min_iter, c.max_iter) = (check_interval, min_iter, max_iter);
            let run = |gpu: &Gpu, graph: bool| {
                water(gpu, graph, 5, None, false, |c| {
                    c.p_solver.precon = precon;
                    c.n_correctors = 2;
                    set(&mut c.p_solver);
                    set(&mut c.u_solver);
                }, leave)
            };
            alike(&format!("{precon:?}, a test every {check_interval}, minIter {min_iter}, maxIter {max_iter}"), &run)?;
        }
    }
    Ok(())
}

#[test]
fn what_moves_between_two_steps_is_seen() -> Result<()> {
    if SINGLE {
        return Ok(());
    }
    // The flux half as fast now and then, a frame that comes, stops and goes,
    // and a history that begins in the middle.
    let motion = rolling()?;
    let run = |gpu: &Gpu, graph: bool| {
        water(gpu, graph, 24, None, false, |c| c.p_solver.precon = Preconditioner::CartesianMg, |gpu, v, i| {
            if i % 5 == 3 {
                let half: Vec<Scalar> = gpu.download(&v.phi().f)?.iter().map(|v| 0.5 * v).collect();
                gpu.write(&mut v.phi_mut().f, &half)?;
            }
            match i {
                // A wall that the water wets, before the first graph.
                0 => {
                    let wall = ContactAnglePatch { theta_e: 40.0, theta_a: 55.0, theta_r: 30.0, ..Default::default() };
                    let mut faces = ContactAngleFaces::none(v.alpha().bf.len());
                    faces.set_patch(0, v.alpha().bf.len(), &wall);
                    v.set_contact_angle(gpu, &faces)?;
                }
                1..=7 => {}
                8..=15 => v.set_motion(gpu, motion.frame(0.01 * i as f64, DVec3::new(0.0, -G, 0.0)))?,
                _ => v.clear_motion(),
            }
            v.measure_each_step(i >= 12);
            Ok(())
        })
    };
    alike("moved between steps", &run)?;
    Ok(())
}

/// `steps` steps of a boiling tank, faster from step to step, so that the
/// sub-cycles and the parts of the layer's carrying change.
fn boiling(gpu: &Gpu, graph: bool, s: &Setup, steps: usize, dt: f64) -> Result<(Vec<Step>, (usize, u64))> {
    let mesh = s.mesh()?;
    let m = GpuMesh::upload(gpu, &mesh.1)?;
    let alpha: Vec<f64> = mesh.1.c.iter().map(|c| f64::from(w64(c.y) < 0.08 + 0.25 * w64(c.x))).collect();
    let warm: Vec<f64> = alpha.iter().map(|a| 2.0 * a).collect();
    let mut vof = s.build(gpu, &mesh, &m, &alpha, &warm)?;
    vof.measure_each_step(true);
    if graph {
        vof.enable_step_graph(gpu)?;
    }
    let mut out = Vec::new();
    for i in 0..steps {
        out.push(after(gpu, &mut vof, dt_of(i, dt))?);
    }
    Ok((out, vof.step_graphs().unwrap_or_default()))
}

#[test]
fn a_boiling_tank_is_the_same_tank() -> Result<()> {
    if SINGLE {
        return Ok(());
    }
    let layer = |strain, renewal| SurfaceLayer::Age { initial: 5.0, strain, renewal };
    for (what, layer) in [
        ("the layer resolved", SurfaceLayer::Resolved),
        ("the layer's age", layer(Strain::Resolved, None)),
        ("the layer's age, breaking", layer(Strain::Resolved, Some(Renewal::Breaking))),
    ] {
        for p_precon in [Preconditioner::CartesianMg, Preconditioner::Dic] {
            let s = Setup { layer, p_precon, ..nitrogen([20, 16, 1], 0.2, InterfaceGravity::Sharp) };
            let graphs = alike(&format!("boiling, {what}, {p_precon:?}"), &|gpu, graph| boiling(gpu, graph, &s, 50, 8e-3))?;
            // Two graphs a step, but the first.
            assert!(graphs.is_none_or(|(_, launched)| launched == 98), "{graphs:?}");
        }
    }
    Ok(())
}

#[test]
fn the_other_models_are_the_same_too() -> Result<()> {
    if SINGLE {
        return Ok(());
    }
    let base = Setup { p_precon: Preconditioner::CartesianMg, ..nitrogen([20, 16, 1], 0.2, InterfaceGravity::Mixture) };
    // One phase conducts and the other settles; Lee's; the temperature alone;
    // THINC.
    let flux = Setup { kinetics: Kinetics::Tanasawa { sigma: 0.01, molar_mass: 0.028 }, ..base.clone() };
    let lee = Setup { lee: Some(1.0), ..base.clone() };
    let heat = Setup { phase_change: false, ..base.clone() };
    let thinc = Setup { thinc: true, ..base.clone() };
    for (what, s) in [("Tanasawa", &flux), ("Lee", &lee), ("T alone", &heat), ("THINC", &thinc)] {
        alike(what, &|gpu, graph| boiling(gpu, graph, s, 12, 3e-3))?;
    }
    Ok(())
}

#[test]
fn a_cavitating_tank_is_the_same_tank() -> Result<()> {
    if SINGLE {
        return Ok(());
    }
    let (p_sat, u_inf, t_inf, c_c, c_v) = (400.0, 10.0, 10.0, 0.1, 0.1);
    for model in [
        PhaseChangeModel::Kunz { p_sat, u_inf, t_inf, c_c, c_v },
        PhaseChangeModel::Merkle { p_sat, u_inf, t_inf, c_c: 1e-4, c_v: 1e-4 },
        PhaseChangeModel::SchnerrSauer { p_sat, n: 1e10, c_c: 1e-5, c_v: 1e-5 },
    ] {
        let run = |gpu: &Gpu, graph: bool| {
            let (n, size) = ([14, 12, 6], [0.4, 0.3, 0.15]);
            let hm = tank(n, size, ["wall", "wall", "wall", "patch", "wall", "wall"])?;
            let m = GpuMesh::upload(gpu, &hm)?;
            let alpha = below(&hm, n, size, 1, |z, x| 0.10 + 0.4 * x - 0.1 * z);
            let down = Vec3::new(0.0, -G as Scalar, 0.0);
            let mut vof =
                closed_tank_with(gpu, &hm, &m, down, "noSlip", alpha, |c| c.p_solver.precon = Preconditioner::CartesianMg)?;
            // The vapour that is made leaves through the top.
            let mut p = RawScalarField { name: "p_rgh".into(), internal: vec![0.0; hm.n_cells], ..Default::default() };
            for (i, patch) in hm.patches.iter().enumerate() {
                let held = PatchFieldSpec { type_name: "fixedValue".into(), value: vec![0.0], ..Default::default() };
                let free = PatchFieldSpec { type_name: "zeroGradient".into(), ..Default::default() };
                p.boundary.insert(patch.name.clone(), if i == 3 { held } else { free });
            }
            setup_scalar_field_with(gpu, vof.p_rgh_mut(), &p, &hm, BcInputs::default())?;
            vof.enable_phase_change(gpu, model)?;
            vof.initialise_flux_from_velocity(gpu)?;
            vof.initialise(gpu)?;
            if graph {
                vof.enable_step_graph(gpu)?;
            }
            let out = (0..12).map(|i| after(gpu, &mut vof, dt_of(i, 2e-3))).collect::<Result<Vec<_>>>()?;
            Ok((out, vof.step_graphs().unwrap_or_default()))
        };
        alike(model.name(), &run)?;
    }
    Ok(())
}

#[test]
fn what_a_graph_cannot_hold_is_refused_by_name() -> Result<()> {
    let Some(gpu) = card(true) else { return Ok(()) };
    let (n, size) = ([8, 6, 4], [0.4, 0.3, 0.15]);
    let hm = tank(n, size, ["wall"; 6])?;
    let m = GpuMesh::upload(&gpu, &hm)?;
    let down = Vec3::new(0.0, -G as Scalar, 0.0);
    let refusal = |gpu: &Gpu, with: &dyn Fn(&mut VofControls)| -> Result<Option<String>> {
        let alpha = below(&hm, n, size, 1, |_, _| 0.1);
        let mut vof = closed_tank_with(gpu, &hm, &m, down, "noSlip", alpha, |c| with(c))?;
        Ok(vof.enable_step_graph(gpu).err().map(|e| e.to_string()))
    };
    if SINGLE {
        let e = refusal(&gpu, &|_| {})?.expect("refused");
        assert!(e.contains("single") && e.contains("118.4") && e.contains("81.16"), "{e}");
        return Ok(());
    }
    assert_eq!(refusal(&gpu, &|_| {})?, None);
    let cases: [(&str, &dyn Fn(&mut VofControls), &[&str]); 4] = [
        ("GAMG", &|c| c.p_solver.precon = Preconditioner::Gamg, &["-graph", "solvers/p_rgh", "GAMG", "81.16"]),
        ("fixed", &|c| c.u_solver.fixed_iters = true, &["-graph", "solvers/U", "fixed number", "81.16"]),
        ("backward", &|c| c.ddt = ofgpu::timescheme::DdtScheme::Backward, &["-graph", "backward", "81.16"]),
        ("outer", &|c| c.n_outer_correctors = 2, &["-graph", "nOuterCorrectors", "81.16"]),
    ];
    for (what, with, words) in cases {
        let e = refusal(&gpu, with)?.unwrap_or_else(|| panic!("{what} was taken"));
        assert!(words.iter().all(|w| e.contains(w)), "{what}: {e}");
    }
    // Without the kernels a step is recorded from.
    let plain = Gpu::new(0)?;
    let m = GpuMesh::upload(&plain, &hm)?;
    let alpha = below(&hm, n, size, 1, |_, _| 0.1);
    let mut vof = closed_tank_with(&plain, &hm, &m, down, "noSlip", alpha, |_| {})?;
    let e = vof.enable_step_graph(&plain).expect_err("refused").to_string();
    assert!(e.contains("use_step_kernels"), "{e}");
    Ok(())
}
