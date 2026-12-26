// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPD-02's gates for the ordered sweep of the fvDOM rows (SPEC-LIT §136.10):
//! against the Krylov solve on boxes and on meshes that are none; the row's own
//! residual after one sweep; the energy balance; the answer in parts of the
//! directions, bit for bit; the two keys; and a part of the directions a step.
//!
//! The same assertions in both builds, at the build's own tolerance. A machine
//! without a card passes the device rows vacuously.
//!
//! Provenance: ORIGINAL. No GPL-licensed source was consulted.

use std::collections::HashMap;

use ofgpu::blockgen::{self, BlockSpec, GradedAxis};
use ofgpu::io::polymesh::build_host_mesh;
use ofgpu::radiation::dom::{DomCondition, DomControls, DomMedium, DomPatch, DomReport, DomSolve};
use ofgpu::radiation::dom_quad::{Quadrature, SnOrder};
use ofgpu::radiation::dom_sweep::{DomSweep, SweepControls};
use ofgpu::radiation::p1::WallTemperature;
use ofgpu::radiation::sweep_order::flux;
use ofgpu::radiation::SIGMA_SB;
use ofgpu::solver::{LinearSolverKind, Preconditioner, SolverControls};
use ofgpu::{Gpu, GpuMesh, GpuScalarField, HostMesh, Result, Scalar, Vec3};

const SINGLE: bool = cfg!(feature = "single");

fn gpu() -> Option<Gpu> {
    Gpu::new(0).ok()
}

#[allow(clippy::useless_conversion)]
fn w64(x: Scalar) -> f64 {
    f64::from(x)
}

fn axis(lo: f64, hi: f64, n: usize, expansion: f64) -> GradedAxis {
    GradedAxis { lo: lo as Scalar, hi: hi as Scalar, n, expansion: expansion as Scalar, two_sided: false }
}

fn block(n: [usize; 3], size: [f64; 3], grading: f64, kinds: [&str; 6]) -> BlockSpec {
    BlockSpec {
        x: axis(0.0, size[0], n[0], grading),
        y: axis(0.0, size[1], n[1], 1.0),
        z: axis(0.0, size[2], n[2], 1.0 / grading),
        patch_name: BlockSpec::default().patch_name,
        patch_type: kinds.map(String::from),
        windows: Vec::new(),
        cyclic: Vec::new(),
    }
}

const WALLS: [&str; 6] = ["wall"; 6];
const PLUME: [&str; 6] = ["wall", "wall", "wall", "wall", "patch", "patch"];
const SLAB: [&str; 6] = ["wall", "wall", "symmetry", "symmetry", "symmetry", "symmetry"];

/// The box with its top turned by `theta` about its axis: warped faces, and
/// with enough of it a ray that goes round.
fn twisted(n: [usize; 3], theta: f64) -> Result<HostMesh> {
    let mut raw = blockgen::raw_mesh(&block(n, [1.0, 1.0, 0.2], 1.0, WALLS))?;
    for p in &mut raw.points {
        let a = theta * p.z / 0.2;
        let (x, y) = (p.x - 0.5, p.y - 0.5);
        p.x = 0.5 + x * a.cos() - y * a.sin();
        p.y = 0.5 + x * a.sin() + y * a.cos();
    }
    build_host_mesh(&raw)
}

/// Tetrahedra, six in every cell of an `n`-cubed lattice whose inner points
/// are moved by up to a fifth of a cell.
fn tets(n: usize) -> Result<HostMesh> {
    let id = |i: usize, j: usize, k: usize| (i + (n + 1) * (j + (n + 1) * k)) as u32;
    let mut points = Vec::new();
    let mut seed = 1u64;
    for k in 0..=n {
        for j in 0..=n {
            for i in 0..=n {
                points.push([i, j, k].map(|c| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let r = (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5;
                    let inside = [i, j, k].iter().all(|c| *c > 0 && *c < n);
                    (c as f64 + if inside { 0.4 * r } else { 0.0 }) / n as f64
                }));
            }
        }
    }
    let mut cells = Vec::new();
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                for (a, b, odd) in [(0, 1, false), (1, 2, false), (2, 0, false), (1, 0, true), (2, 1, true), (0, 2, true)] {
                    let mut at = [i, j, k];
                    let mut v = [id(i, j, k), 0, 0, id(i + 1, j + 1, k + 1)];
                    at[a] += 1;
                    v[1] = id(at[0], at[1], at[2]);
                    at[b] += 1;
                    v[2] = id(at[0], at[1], at[2]);
                    if !odd {
                        v.swap(1, 2);
                    }
                    cells.push(v);
                }
            }
        }
    }
    let mut count: HashMap<[u32; 3], usize> = HashMap::new();
    for t in &cells {
        for skip in 0..4 {
            let mut f: Vec<u32> = (0..4).filter(|i| *i != skip).map(|i| t[i]).collect();
            f.sort_unstable();
            *count.entry([f[0], f[1], f[2]]).or_default() += 1;
        }
    }
    let mut outer: Vec<([u32; 3], u32)> = count.into_iter().filter(|(_, n)| *n == 1).map(|(f, _)| (f, 0)).collect();
    outer.sort_unstable();
    let patch = [ofgpu::tetmesh::emit::EmitPatch { name: "wall".into(), type_name: "wall".into() }];
    build_host_mesh(&ofgpu::tetmesh::emit::to_poly_mesh(&points, &cells, &outer, &patch)?.raw)
}

/// Every patch by its kind: walls of emissivity `eps` at the field's `T`, open
/// sides at 300 K.
fn conditions(hm: &HostMesh, eps: f64) -> Vec<DomPatch> {
    use ofgpu::mesh::PatchKind;
    hm.patches
        .iter()
        .filter(|p| p.size > 0 && p.kind != PatchKind::Cyclic)
        .map(|p| DomPatch {
            patch: p.name.clone(),
            condition: match p.kind {
                PatchKind::Symmetry => DomCondition::Symmetry,
                PatchKind::Wall => DomCondition::GreyDiffuse { emissivity: eps, temperature: WallTemperature::FromField },
                _ => DomCondition::Open { t_inf: 300.0 },
            },
        })
        .collect()
}

/// A hot column that leans, over a floor that is not even.
fn heat(at: Vec3, phase: f64) -> Scalar {
    let (x, y, z) = (w64(at.x), w64(at.y), w64(at.z));
    let r2 = (x - 0.5 - 0.1 * z).powi(2) + (y - 0.4).powi(2);
    (320.0 + (1100.0 + 400.0 * phase.sin()) * (-12.0 * r2).exp() * (1.0 - 0.4 * z) + 15.0 * x) as Scalar
}

fn set_heat(g: &Gpu, hm: &HostMesh, t: &mut GpuScalarField, phase: f64) -> Result<()> {
    g.write(&mut t.f, &hm.c.iter().map(|c| heat(*c, phase)).collect::<Vec<_>>())?;
    g.write(&mut t.bf, &hm.b_cf.iter().map(|c| heat(*c, phase)).collect::<Vec<_>>())
}

fn field(g: &Gpu, hm: &HostMesh, m: &GpuMesh) -> Result<GpuScalarField> {
    let mut t = GpuScalarField::zeros(g, m, "T")?;
    set_heat(g, hm, &mut t, 0.0)?;
    Ok(t)
}

fn clear(kappa: f64) -> DomMedium {
    DomMedium { kappa, sigma_s: 0.0, a1: 0.0 }
}

fn cloudy(kappa: f64) -> DomMedium {
    DomMedium { kappa, sigma_s: 0.6, a1: 0.4 }
}

fn sweeping() -> SweepControls {
    SweepControls { tol: if SINGLE { 1e-6 } else { 1e-13 }, max_sweeps: 400, ..SweepControls::default() }
}

fn iterating() -> DomControls {
    DomControls {
        linear: SolverControls {
            solver: LinearSolverKind::PBiCGStab,
            precon: Preconditioner::Diagonal,
            tolerance: if SINGLE { 1e-10 } else { 1e-14 },
            rel_tol: 0.0,
            max_iter: 600,
            ..SolverControls::default()
        },
        tol: sweeping().tol,
        max_sweeps: 400,
    }
}

/// `(G, q, wall flux)` in f64, `q` by components.
struct Answer {
    g: Vec<f64>,
    q: Vec<f64>,
    wall: Vec<f64>,
}

fn wide(v: Vec<Scalar>) -> Vec<f64> {
    v.into_iter().map(w64).collect()
}

fn parts(v: Vec<Vec3>) -> Vec<f64> {
    v.iter().flat_map(|v| [w64(v.x), w64(v.y), w64(v.z)]).collect()
}

fn swept(g: &Gpu, d: &DomSweep) -> Result<Answer> {
    Ok(Answer { g: wide(g.download(d.g())?), q: parts(g.download(d.q())?), wall: wide(g.download(d.wall_flux())?) })
}

/// The largest difference over the range of `b`; a number that is none in
/// either is a failure and not a small difference.
fn off(a: &[f64], b: &[f64]) -> f64 {
    assert!(a.iter().chain(b).all(|v| v.is_finite()), "{} and {} values are not finite of {}",
        a.iter().filter(|v| !v.is_finite()).count(), b.iter().filter(|v| !v.is_finite()).count(), a.len());
    let (lo, hi) = b.iter().fold((f64::MAX, f64::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / (hi - lo)
}

/// The largest residual of (136.3) over the largest term of its row, every
/// cell of every direction, from the intensities the first sweep left and what
/// it let in; the medium does not scatter.
fn residual(g: &Gpu, hm: &HostMesh, quad: &Quadrature, t: &GpuScalarField, kappa: f64, d: &DomSweep) -> Result<f64> {
    let tc = g.download(&t.f)?;
    let mut worst = 0.0f64;
    for l in 0..quad.len() {
        let o = quad.dirs()[l].map(|v| v as Scalar);
        let (i, ib) = (wide(d.intensity(g, l)?), wide(d.incoming(g, l)?));
        let mut sum: Vec<f64> = (0..hm.n_cells)
            .map(|c| kappa * w64(hm.v[c]) * (i[c] - w64(SIGMA_SB) * w64(tc[c]).powi(4) / std::f64::consts::PI))
            .collect();
        let mut most: Vec<f64> = (0..hm.n_cells).map(|c| kappa * w64(hm.v[c]) * i[c]).collect();
        let mut put = |c: usize, v: f64| {
            sum[c] += v;
            most[c] = most[c].max(v.abs());
        };
        for f in 0..hm.n_internal_faces {
            let (a, b) = (hm.owner[f] as usize, hm.neighbour[f] as usize);
            let phi = w64(flux(o, &hm.sf[f]));
            let v = phi * if phi > 0.0 { i[a] } else { i[b] };
            put(a, v);
            put(b, -v);
        }
        for f in 0..hm.n_boundary_faces {
            let c = hm.b_face_cells[f] as usize;
            let phi = w64(flux(o, &hm.b_sf[f]));
            put(c, phi * if phi > 0.0 { i[c] } else { ib[f] });
        }
        assert!(sum.iter().chain(&most).all(|v| v.is_finite()), "direction {l} has a row that is no number");
        worst = sum.iter().zip(&most).map(|(s, m)| s.abs() / m).fold(worst, f64::max);
    }
    Ok(worst)
}

/// (136.3) and (136.4) in f64 on the host, for black sides and a medium that
/// does not scatter: every row again and again from the last values of all, by
/// no order, until nothing moves, which is after as many passes as the longest
/// path has cells.
fn on_the_host(g: &Gpu, hm: &HostMesh, quad: &Quadrature, t: &GpuScalarField, kappa: f64) -> Result<(Answer, usize)> {
    use ofgpu::mesh::PatchKind;
    let pi = std::f64::consts::PI;
    let black = |t: f64| w64(SIGMA_SB) * t.powi(4) / pi;
    let source: Vec<f64> = g.download(&t.f)?.iter().zip(&hm.v).map(|(t, v)| kappa * black(w64(*t)) * w64(*v)).collect();
    let mut ib: Vec<f64> = g.download(&t.bf)?.iter().map(|t| black(w64(*t))).collect();
    for p in hm.patches.iter().filter(|p| p.kind != PatchKind::Wall) {
        ib[p.start..p.start + p.size].fill(black(300.0));
    }
    let mut out = Answer { g: vec![0.0; hm.n_cells], q: vec![0.0; 3 * hm.n_cells], wall: vec![0.0; hm.n_boundary_faces] };
    let mut most = 0;
    for (d, w) in quad.dirs().iter().zip(quad.weights()) {
        let o = d.map(|v| v as Scalar);
        let inner: Vec<f64> = hm.sf.iter().map(|s| w64(flux(o, s))).collect();
        let outer: Vec<f64> = hm.b_sf.iter().map(|s| w64(flux(o, s))).collect();
        let mut down: Vec<f64> = hm.v.iter().map(|v| kappa * w64(*v)).collect();
        let mut fixed = source.clone();
        for (f, phi) in inner.iter().enumerate() {
            down[if *phi > 0.0 { hm.owner[f] } else { hm.neighbour[f] } as usize] += phi.abs();
        }
        for (f, phi) in outer.iter().enumerate() {
            let c = hm.b_face_cells[f] as usize;
            if *phi > 0.0 { down[c] += phi } else { fixed[c] -= phi * ib[f] }
        }
        let mut i = vec![0.0; hm.n_cells];
        for pass in 1.. {
            let mut next = fixed.clone();
            for (f, phi) in inner.iter().enumerate() {
                let (a, b) = (hm.owner[f] as usize, hm.neighbour[f] as usize);
                if *phi > 0.0 { next[b] += phi * i[a] } else { next[a] -= phi * i[b] }
            }
            next.iter_mut().zip(&down).for_each(|(n, d)| *n /= d);
            most = most.max(pass);
            if std::mem::replace(&mut i, next) == i {
                break;
            }
            assert!(pass < 1000, "the rows go round");
        }
        for (c, i) in i.iter().enumerate() {
            out.g[c] += w * i;
            (0..3).for_each(|a| out.q[3 * c + a] += w * i * d[a]);
        }
        for (f, phi) in outer.iter().enumerate() {
            if *phi == 0.0 {
                continue;
            }
            let on = w * phi / w64(hm.b_mag_sf[f]);
            out.wall[f] += on * if *phi > 0.0 { i[hm.b_face_cells[f] as usize] } else { ib[f] };
        }
    }
    Ok((out, most))
}

/// Swept against iterated. The gate is 1e-10 of the range, and 1e-5 under
/// `single`.
fn against(g: &Gpu, what: &str, hm: &HostMesh, medium: DomMedium, order: SnOrder, eps: f64) -> Result<(DomReport, DomSweep)> {
    let m = GpuMesh::upload(g, hm)?;
    let t = field(g, hm, &m)?;
    let quad = Quadrature::new(order)?;
    let conds = conditions(hm, eps);
    let mut s = DomSweep::new(g, hm, &m, &medium, &quad, &conds, sweeping())?;
    let rep = s.solve(g, &m, &t)?;
    let mut k = DomSolve::new(g, hm, &m, &medium, &quad, &conds, iterating())?;
    let mut ref_rep = k.solve(g, &m, &t)?;
    let mut b = Answer { g: wide(g.download(k.g())?), q: parts(g.download(k.q())?), wall: wide(g.download(k.wall_flux())?) };
    if !b.g.iter().all(|v| v.is_finite()) {
        println!("  {what}: MISSED by the iterated solve: no number, {ref_rep:?}");
        assert!(medium.sigma_s == 0.0 && eps == 1.0, "{what}: there is no reference");
        (b, ref_rep.sweeps) = on_the_host(g, hm, &quad, &t, medium.kappa)?;
    }
    let a = swept(g, &s)?;
    let r = [
        off(&a.g, &b.g),
        off(&a.q, &b.q),
        off(&a.wall, &b.wall),
    ];
    println!("  {what}, {order:?}: G {:.1e}, q {:.1e}, wall {:.1e}; {} sweeps ({} iterated); {}", r[0], r[1], r[2], rep.sweeps, ref_rep.sweeps, s.plan());
    assert!(rep.converged, "{what}: {rep:?}");
    let gate = if SINGLE { 1e-5 } else { 1e-10 };
    assert!(r.iter().all(|r| *r <= gate), "{what}: {r:?} against {gate:e} of the range; the reference {ref_rep:?}");
    Ok((rep, s))
}

/// Gate S1, boxes.
#[test]
fn a_box_is_swept_to_the_iterated_answer() -> Result<()> {
    let Some(g) = gpu() else { return Ok(()) };
    let run = |what: &str, spec: &BlockSpec, medium, order, eps| {
        let (rep, s) = against(&g, what, &blockgen::build_mesh(spec)?, medium, order, eps)?;
        assert!(s.plan().cartesian, "{what} is a box");
        assert_eq!(s.plan().lagged, 0);
        assert_eq!(s.plan().exact, rep.sweeps == 1, "{what}: {rep:?}");
        Ok::<_, ofgpu::Error>(rep.sweeps)
    };
    let slab = block([if SINGLE { 12 } else { 24 }, 1, 1], [1.0; 3], 1.0, SLAB);
    assert!(run("slab", &slab, clear(1.0), SnOrder::S8, 1.0)? > 1, "a mirror lags");
    assert_eq!(run("plume", &block([12, 11, 14], [1.0; 3], 1.0, PLUME), clear(1.0), SnOrder::S4, 1.0)?, 1);
    assert_eq!(run("graded box", &block([13, 6, 9], [1.0, 0.7, 1.0], 5.0, PLUME), clear(2.0), SnOrder::S8, 1.0)?, 1);
    let cube = block([8, 8, 8], [1.0; 3], 1.0, WALLS);
    assert!(run("cube, grey walls", &cube, clear(1.0), SnOrder::S2, 0.6)? > 1);
    assert!(run("cube, grey walls, scattering", &cube, cloudy(0.8), SnOrder::S4, 0.6)? > 1);
    Ok(())
}

/// Gate S1, any other mesh.
#[test]
fn any_mesh_is_swept_to_the_iterated_answer() -> Result<()> {
    let Some(g) = gpu() else { return Ok(()) };
    let run = |what: &str, hm: &HostMesh, medium, order, eps| {
        let (rep, s) = against(&g, what, hm, medium, order, eps)?;
        assert!(!s.plan().cartesian, "{what} is no box");
        assert_eq!(s.plan().exact, rep.sweeps == 1, "{what}: {rep:?}");
        Ok::<_, ofgpu::Error>(s.plan().lagged)
    };
    let t = tets(6)?;
    assert_eq!(run("tetrahedra", &t, clear(1.0), SnOrder::S4, 1.0)?, 0);
    run("tetrahedra, grey walls, scattering", &tets(4)?, cloudy(1.0), SnOrder::S4, 0.7)?;
    run("cut cells over a hill", &hill()?, clear(1.0), SnOrder::S4, 1.0)?;
    let lagged = run("twisted box", &twisted([8, 8, 3], 0.5)?, clear(1.0), SnOrder::S8, 1.0)?;
    assert!(lagged > 0, "the twist makes a ray go round");
    Ok(())
}

/// A block cut by a pyramid: the polyhedra of a site's ground.
fn hill() -> Result<HostMesh> {
    let (a, b, top) = (0.23, 0.77, [0.5, 0.52, 0.47]);
    let base = [[a, a, -0.1], [b, a, -0.1], [b, b, -0.1], [a, b, -0.1]];
    let mut text = String::from("solid hill\n");
    let mut put = |t: [[f64; 3]; 3]| {
        text += "facet normal 0 0 0\nouter loop\n";
        for p in t {
            text += &format!("vertex {} {} {}\n", p[0], p[1], p[2]);
        }
        text += "endloop\nendfacet\n";
    };
    for i in 0..4 {
        put([base[i], base[(i + 1) % 4], top]);
    }
    put([base[0], base[2], base[1]]);
    put([base[0], base[3], base[2]]);
    text += "endsolid hill\n";
    let s = ofgpu::surface::stl::parse_stl(text.as_bytes(), "hill", "the test")?;
    Ok(blockgen::build_cutcell_mesh(&block([12, 11, 10], [1.0; 3], 1.0, PLUME), &s)?.0)
}

/// Gates S2 and S3 where the first sweep is the answer: the rows' residual in
/// every direction, and what the medium sends out against what the sides take.
#[test]
fn one_sweep_solves_every_row_and_keeps_the_energy() -> Result<()> {
    let Some(g) = gpu() else { return Ok(()) };
    let long = blockgen::build_mesh(&block([37, 6, 5], [1.0; 3], 3.0, PLUME))?;
    let flat = blockgen::build_mesh(&block([24, 24, 26], [1.0; 3], 1.0, PLUME))?;
    for (what, hm) in [("long box", long), ("plume", flat), ("tetrahedra", tets(7)?), ("hill", hill()?)] {
        let m = GpuMesh::upload(&g, &hm)?;
        let t = field(&g, &hm, &m)?;
        for order in [SnOrder::S2, SnOrder::S4, SnOrder::S8] {
            let quad = Quadrature::new(order)?;
            let mut s = DomSweep::new(&g, &hm, &m, &clear(1.3), &quad, &conditions(&hm, 1.0), sweeping())?;
            let rep = s.solve(&g, &m, &t)?;
            assert_eq!((rep.sweeps, rep.converged, s.plan().exact), (1, true, true), "{what}");
            let r = residual(&g, &hm, &quad, &t, 1.3, &s)?;
            let a = swept(&g, &s)?;
            let tc = wide(g.download(&t.f)?);
            let wall: f64 = a.wall.iter().zip(&hm.b_mag_sf).map(|(w, s)| w * w64(*s)).sum();
            let (mut net, mut emit) = (0.0, 0.0);
            for c in 0..hm.n_cells {
                let (v, e) = (1.3 * w64(hm.v[c]), 4.0 * w64(SIGMA_SB) * tc[c].powi(4));
                net += v * (e - a.g[c]);
                emit += v * e;
            }
            let gap = (wall - net).abs() / emit;
            println!("  {what}, {order:?}, {} cells: row {r:.1e}, energy {gap:.1e}", hm.n_cells);
            assert!(r < if SINGLE { 1e-6 } else { 1e-13 }, "{what}, {order:?}: a row is off by {r:e}");
            assert!(gap <= if SINGLE { 1e-6 } else { 1e-13 }, "{what}, {order:?}: {wall:e} W against {net:e} W");
        }
    }
    Ok(())
}

/// Item 6: directions held a few at a time give the same bytes, with mirrors,
/// grey walls, scattering and lagged faces; and so does a cyclic pair, whose
/// answer is that of the row of boxes it stands for.
#[test]
fn a_few_directions_at_a_time_are_the_same_bytes() -> Result<()> {
    let Some(g) = gpu() else { return Ok(()) };
    let quad = Quadrature::new(SnOrder::S4)?;
    let slab = blockgen::build_mesh(&block([9, 4, 3], [1.0; 3], 1.0, SLAB))?;
    let mut ring = block([5, 6, 4], [1.0; 3], 1.0, WALLS);
    ring.set_cyclic_axis(1)?;
    let ring = blockgen::build_mesh(&ring)?;
    for (what, hm) in [("slab", slab), ("twisted", twisted([8, 8, 3], 0.9)?), ("cyclic", ring)] {
        let m = GpuMesh::upload(&g, &hm)?;
        let t = field(&g, &hm, &m)?;
        for per_step in [0, 25] {
            let ctrl = SweepControls { per_step: Some(per_step), ..sweeping() };
            let e = DomSweep::new(&g, &hm, &m, &cloudy(1.0), &quad, &conditions(&hm, 0.7), ctrl).err().expect("refused");
            assert!(e.to_string().contains("directionsPerStep"), "{e}");
        }
        let mut all = Vec::new();
        for at_once in [None, Some(7), Some(1)] {
            let ctrl = SweepControls { at_once, ..sweeping() };
            let mut s = DomSweep::new(&g, &hm, &m, &cloudy(1.0), &quad, &conditions(&hm, 0.7), ctrl)?;
            let rep = s.solve(&g, &m, &t)?;
            assert!(rep.converged, "{what}: {rep:?}");
            all.push((rep, swept(&g, &s)?));
        }
        for (rep, a) in &all[1..] {
            assert_eq!(*rep, all[0].0, "{what}");
            assert!(a.g == all[0].1.g && a.q == all[0].1.q && a.wall == all[0].1.wall, "{what}: bytes differ");
        }
    }
    Ok(())
}

/// Item 4: a cyclic pair is the box repeated without end: with a field that
/// repeats, the middle box of five has its answer.
#[test]
fn a_cyclic_pair_is_the_box_repeated() -> Result<()> {
    let Some(g) = gpu() else { return Ok(()) };
    let quad = Quadrature::new(SnOrder::S4)?;
    let solve = |boxes: usize| -> Result<Vec<f64>> {
        let mut spec = block([6, 5 * boxes, 6], [1.0, boxes as f64, 1.0], 1.0, WALLS);
        if boxes == 1 {
            spec.set_cyclic_axis(1)?;
        }
        let hm = blockgen::build_mesh(&spec)?;
        let m = GpuMesh::upload(&g, &hm)?;
        let mut t = field(&g, &hm, &m)?;
        let wave = |c: &Vec3| (700.0 + 300.0 * (std::f64::consts::TAU * w64(c.y)).sin() + 100.0 * w64(c.x)) as Scalar;
        g.write(&mut t.f, &hm.c.iter().map(wave).collect::<Vec<_>>())?;
        g.write(&mut t.bf, &hm.b_cf.iter().map(wave).collect::<Vec<_>>())?;
        let mut s = DomSweep::new(&g, &hm, &m, &clear(4.0), &quad, &conditions(&hm, 1.0), sweeping())?;
        let rep = s.solve(&g, &m, &t)?;
        assert_eq!(rep.sweeps == 1, boxes > 1, "{rep:?}");
        let got = wide(g.download(s.g())?);
        let mid = (boxes / 2) as f64;
        let mut row: Vec<([i64; 3], f64)> = (0..hm.n_cells)
            .filter(|c| (w64(hm.c[*c].y) - mid - 0.5).abs() < 0.5)
            .map(|c| ([w64(hm.c[c].x), w64(hm.c[c].y) - mid, w64(hm.c[c].z)].map(|v| (v * 1000.0).round() as i64), got[c]))
            .collect();
        row.sort_unstable_by_key(|(k, _)| *k);
        Ok(row.into_iter().map(|(_, v)| v).collect())
    };
    let r = off(&solve(1)?, &solve(9)?);
    println!("  a cyclic pair against nine boxes: {r:.1e}");
    assert!(r < 1e-4, "{r:e}");
    Ok(())
}

/// The weighted sum of grey gases, each swept from nothing.
#[test]
fn a_weighted_sum_of_gases_is_swept() -> Result<()> {
    use ofgpu::radiation::dom_sweep::DomMethod;
    use ofgpu::radiation::wsgg::{GreyGas, GreyGasSet, WsggDom};
    let Some(g) = gpu() else { return Ok(()) };
    let quad = Quadrature::new(SnOrder::S4)?;
    for (what, hm) in [("box", blockgen::build_mesh(&block([8, 7, 9], [1.0; 3], 1.0, PLUME))?), ("tetrahedra", tets(5)?)] {
        let m = GpuMesh::upload(&g, &hm)?;
        let t = field(&g, &hm, &m)?;
        let run = |method| -> Result<Answer> {
            let gases = [(0.3, 0.2), (0.4, 1.0), (0.2, 6.0)].map(|(a, kappa)| GreyGas { a, kappa }).to_vec();
            let mut w = WsggDom::with(&g, &hm, &m, GreyGasSet::new(gases)?, 0.0, 0.0, &quad, &conditions(&hm, 0.8), method)?;
            assert!(w.solve(&g, &m, &t)?.iter().all(|r| r.converged));
            Ok(Answer { g: wide(g.download(w.g())?), q: parts(g.download(w.q())?), wall: wide(g.download(w.wall_flux())?) })
        };
        let (a, b) = (run(DomMethod::Sweep(sweeping()))?, run(DomMethod::Krylov(iterating()))?);
        let r = [off(&a.g, &b.g), off(&a.q, &b.q), off(&a.wall, &b.wall)];
        println!("  three gases, {what}: G {:.1e}, q {:.1e}, wall {:.1e}", r[0], r[1], r[2]);
        assert!(r.iter().all(|r| *r <= if SINGLE { 1e-5 } else { 1e-10 }), "{what}: {r:?}");
    }
    Ok(())
}

/// Item 7 and gate S7: over the pulsation of a fire the mean of `G` with a
/// part of the directions a step is within 2 % of the mean with all of them,
/// at two step sizes; a part that is all of them is the sweep itself.
#[test]
fn a_part_of_the_directions_a_step_keeps_the_mean() -> Result<()> {
    let Some(g) = gpu() else { return Ok(()) };
    let quad = Quadrature::new(SnOrder::S4)?;
    for (what, hm) in [("box", blockgen::build_mesh(&block([10, 10, 12], [1.0; 3], 1.0, PLUME))?), ("tetrahedra", tets(5)?)] {
        let m = GpuMesh::upload(&g, &hm)?;
        let mut t = field(&g, &hm, &m)?;
        let conds = conditions(&hm, 1.0);
        for steps in [24, 48, 96] {
            let ctrl = |per_step| SweepControls { per_step, ..sweeping() };
            let mut some = DomSweep::new(&g, &hm, &m, &clear(1.0), &quad, &conds, ctrl(Some(4)))?;
            let mut every = DomSweep::new(&g, &hm, &m, &clear(1.0), &quad, &conds, ctrl(Some(24)))?;
            let mut all = DomSweep::new(&g, &hm, &m, &clear(1.0), &quad, &conds, ctrl(None))?;
            assert_eq!((some.parts(), every.parts(), all.parts()), (6, 1, 0));
            for s in [&mut some, &mut every] {
                s.solve(&g, &m, &t)?;
            }
            let (mut a, mut b) = (vec![0.0; hm.n_cells], vec![0.0; hm.n_cells]);
            let mut apart = 0.0f64;
            for n in 0..2 * steps {
                set_heat(&g, &hm, &mut t, std::f64::consts::TAU * n as f64 / steps as f64)?;
                some.step(&g, &m, &t)?;
                every.step(&g, &m, &t)?;
                all.solve(&g, &m, &t)?;
                assert!(g.download(every.g())? == g.download(all.g())?, "all of the directions a step are the sweep");
                let (x, y) = (wide(g.download(some.g())?), wide(g.download(all.g())?));
                apart = apart.max(off(&x, &y));
                x.iter().zip(&mut a).for_each(|(x, a)| *a += x);
                y.iter().zip(&mut b).for_each(|(y, b)| *b += y);
            }
            let r = a.iter().zip(&b).map(|(a, b)| (a / b - 1.0).abs()).fold(0.0, f64::max);
            println!("  {what}, {steps} steps a pulsation: the mean of G within {:.3} %, {}; one step within {:.1} % of the range",
                100.0 * r, if r < 0.02 { "met" } else { "MISSED" }, 100.0 * apart);
            // At 24 steps a direction is swept four times a pulsation, too few
            // for the mean of T^4: a recorded miss (SPEC-LIT §136.10).
            assert!(r < 0.02 || (steps == 24 && r < 0.03), "{what}, {steps} steps: {r}");
        }
    }
    Ok(())
}

/// The two keys on both routes, and what refuses them.
#[test]
fn the_keys_are_read_on_both_routes_and_refused_by_name() {
    use ofgpu::io::case_rad::{read_radiation_dir, JsonRadiation};
    let json = |text: &str| {
        let j: JsonRadiation = serde_json::from_str(&format!("{{ \"absorption\": {{ \"kappa\": 1.0 }}, {text} }}")).expect("parses");
        j.lower()
    };
    let dir = std::env::temp_dir().join(format!("ofgpu_radiation_sweep_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("constant")).expect("a scratch case");
    let dict = |text: &str| {
        std::fs::write(dir.join("constant/radiationProperties"), format!("absorptionCoefficient 1; {text}")).expect("written");
        read_radiation_dir(&dir).map(|l| l.expect("some"))
    };
    for (j, d, sweep, part) in [
        (r#""model": "fvDOM""#, "radiationModel fvDOM;", false, None),
        (r#""model": "fvDOM", "solver": "krylov""#, "radiationModel fvDOM; solver krylov;", false, None),
        (r#""model": "fvDOM", "solver": "sweep""#, "radiationModel fvDOM; solver sweep;", true, None),
        (
            r#""model": "fvDOM", "solver": "sweep", "directionsPerStep": 4"#,
            "radiationModel fvDOM; solver sweep; directionsPerStep 4;",
            true,
            Some(4),
        ),
    ] {
        for l in [json(j), dict(d)] {
            let l = l.expect("lowers");
            assert_eq!((l.sweep, l.directions_per_step), (sweep, part), "{j} {d}");
        }
    }
    for (j, d, words) in [
        (r#""model": "P1", "solver": "sweep""#, "radiationModel P1; solver sweep;", ["solver", "fvDOM only"]),
        (r#""model": "fvDOM", "solver": "kba""#, "radiationModel fvDOM; solver kba;", ["solver", "kba"]),
        (
            r#""model": "fvDOM", "directionsPerStep": 4"#,
            "radiationModel fvDOM; directionsPerStep 4;",
            ["directionsPerStep", "`sweep` only"],
        ),
        (
            r#""model": "fvDOM", "solver": "sweep", "directionsPerStep": 0"#,
            "radiationModel fvDOM; solver sweep; directionsPerStep 0;",
            ["directionsPerStep", "at least 1"],
        ),
    ] {
        for l in [json(j), dict(d)] {
            let e = l.expect_err(j).to_string();
            assert!(words.iter().all(|w| e.contains(w)), "{e}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Gate S4: one radiation solve as `ofgpu-lowmach` makes it by default, by
/// iteration and by sweep in turn, on the two coarser levels of the plume of
/// SPEC-LIT §110.4. For a card one can time on:
/// `cargo test --release --test radiation_sweep -- --ignored --nocapture`.
#[test]
#[ignore = "a timing, run by name (SPD-02 gate S4)"]
fn one_solve_of_the_plume_is_faster() -> Result<()> {
    let Some(g) = gpu() else { return Ok(()) };
    let quad = Quadrature::new(SnOrder::S4)?;
    for n in [[33, 33, 40], [66, 66, 80]] {
        let hm = blockgen::build_mesh(&block(n, [3.3, 3.3, 4.0], 1.0, PLUME))?;
        let m = GpuMesh::upload(&g, &hm)?;
        let mut t = field(&g, &hm, &m)?;
        let plume = |c: &Vec3| {
            let r2 = (w64(c.x) - 1.65).powi(2) + (w64(c.y) - 1.65).powi(2);
            (293.15 + 900.0 * (-r2 / (0.02 + 0.01 * w64(c.z))).exp()) as Scalar
        };
        g.write(&mut t.f, &hm.c.iter().map(plume).collect::<Vec<_>>())?;
        g.write(&mut t.bf, &vec![293.15 as Scalar; hm.n_boundary_faces])?;
        let conds = conditions(&hm, 1.0);
        let start = std::time::Instant::now();
        let mut s = DomSweep::new(&g, &hm, &m, &clear(1.0), &quad, &conds, SweepControls::default())?;
        let made = start.elapsed().as_secs_f64();
        let mut k = DomSolve::new(&g, &hm, &m, &clear(1.0), &quad, &conds, DomControls::default())?;
        g.sync()?;
        // The iterated solve starts from the last answer: how long it takes
        // depends on how far `T` has moved since.
        let was = g.download(&t.f)?;
        for (state, by) in [("from nothing", 0.0), ("T moved by 1 %", 0.01), ("T as it was", 0.0)] {
            let (mut iterated, mut swept) = (Vec::new(), Vec::new());
            for turn in 0..if state == "from nothing" { 1 } else { 5 } {
                let f = (1.0 + by * f64::from(turn % 2)) as Scalar;
                g.write(&mut t.f, &was.iter().map(|v| *v * f).collect::<Vec<_>>())?;
                g.sync()?;
                let start = std::time::Instant::now();
                k.solve(&g, &m, &t)?;
                g.sync()?;
                iterated.push(1e3 * start.elapsed().as_secs_f64());
                for _ in 0..5 {
                    let start = std::time::Instant::now();
                    s.solve(&g, &m, &t)?;
                    g.sync()?;
                    swept.push(1e3 * start.elapsed().as_secs_f64());
                }
            }
            // The first turn after "from nothing" has not moved yet.
            if by > 0.0 {
                iterated.remove(0);
            }
            iterated.sort_by(f64::total_cmp);
            swept.sort_by(f64::total_cmp);
            let (a, b) = (iterated[iterated.len() / 2], swept[swept.len() / 2]);
            println!("  {n:?}, {state}: iterated {a:.0} ms, swept {b:.2} ms, {:.0} times ({}); {iterated:.0?}, {:.1} to {:.1}",
                a / b, if a / b >= 20.0 { "20 met" } else { "20 MISSED" }, swept[0], swept[swept.len() - 1]);
        }
        println!("  made in {made:.2} s; {}", s.plan());
    }
    // Any other mesh: what its order costs once, and a sweep of it.
    let hm = tets(24)?;
    let m = GpuMesh::upload(&g, &hm)?;
    let t = field(&g, &hm, &m)?;
    let start = std::time::Instant::now();
    let mut s = DomSweep::new(&g, &hm, &m, &clear(1.0), &quad, &conditions(&hm, 1.0), SweepControls::default())?;
    let made = start.elapsed().as_secs_f64();
    let mut ms = Vec::new();
    for _ in 0..20 {
        let start = std::time::Instant::now();
        s.solve(&g, &m, &t)?;
        g.sync()?;
        ms.push(1e3 * start.elapsed().as_secs_f64());
    }
    ms.sort_by(f64::total_cmp);
    println!("  {} tetrahedra: made in {made:.2} s, swept {:.2} ms ({:.2} to {:.2}); {}", hm.n_cells, ms[10], ms[0], ms[19], s.plan());
    Ok(())
}

/// The slab of (136.12) at the 256 cells on which the iterated solve breaks
/// down under `single` (SPEC-LIT §136.7): the sweep has the step scheme's own
/// answer in both builds.
#[test]
fn a_long_slab_has_the_closed_form_in_both_builds() -> Result<()> {
    let Some(g) = gpu() else { return Ok(()) };
    let n = 256;
    let hm = blockgen::build_mesh(&block([n, 1, 1], [1.0; 3], 1.0, SLAB))?;
    let m = GpuMesh::upload(&g, &hm)?;
    let mut t = GpuScalarField::zeros(&g, &m, "T")?;
    g.write(&mut t.f, &vec![1000.0 as Scalar; n])?;
    for order in [SnOrder::S4, SnOrder::S8] {
        for tau in [0.1, 1.0, 10.0] {
            let quad = Quadrature::new(order)?;
            // The walls take the field's boundary values, 0 K.
            let mut s = DomSweep::new(&g, &hm, &m, &clear(tau), &quad, &conditions(&hm, 1.0), sweeping())?;
            let rep = s.solve(&g, &m, &t)?;
            assert!(rep.converged, "{rep:?}");
            let wall = wide(g.download(s.wall_flux())?);
            let p = hm.patches.iter().find(|p| p.name == "xMin").expect("the slab's wall");
            let got = wall[p.start] / (w64(SIGMA_SB) * 1000f64.powi(4));
            let want: f64 = quad
                .dirs()
                .iter()
                .zip(quad.weights())
                .filter(|(d, _)| d[0] < 0.0)
                .map(|(d, w)| -w * d[0].abs() * (-(n as f64) * (tau / (n as f64 * d[0].abs())).ln_1p()).exp_m1())
                .sum::<f64>()
                / std::f64::consts::PI;
            let r = (got / want - 1.0).abs();
            println!("  slab, 256 cells, {order:?}, tau {tau}: {got:.12} against {want:.12}, {r:.1e}, {} sweeps", rep.sweeps);
            assert!(r < if SINGLE { 1e-5 } else { 1e-10 }, "{r:e}");
        }
    }
    Ok(())
}
