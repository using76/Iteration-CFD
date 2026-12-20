// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! TET-09's integration test: the Delaunay refinement of SPEC-LIT §116.13
//! through the public API only, in both builds. The fixture is the unit
//! tests' sphere in a box: the level-3 icosphere remeshed to a size field
//! with `h = 0.25` on the sphere, `H = 0.5` and `g = 1.2`, in the domain box
//! [-2, 2]^3 (its 8 corner points), recovered by `recover_faces` and
//! refined from the hull. The bars are the same fixed ones: no kept
//! tetrahedron with `rho > 2` (116.17) or `R > c h(x_T)` (116.18) outside
//! the reported set; the split surface still recovered and the kept volume
//! still closing (116.16); the mean `edge / h(x)` in [0.85, 1.15]; the
//! count within 20 % of (116.20). Every number is evaluated in f64
//! (§116.2), so the printed lines match across builds.
//!
//! Provenance: ORIGINAL. Shewchuk (1998)'s radius-edge refinement and
//! Ruppert (1995)'s concentric shells as SPEC-LIT §116.13 derives them. No
//! GPL-licensed source was consulted.

use ofgpu::tetmesh::carve::CarveStart;
use ofgpu::tetmesh::recover::{delaunay_edges, recover_faces};
use ofgpu::tetmesh::refine::{mean_edge_ratio, predicted_count, quality, refine, Refined};
use ofgpu::tetmesh::remesh::{remesh, RemeshOptions};
use ofgpu::tetmesh::sizefield::{OctreeOptions, SizeField, SizeParams, SizeSource};
use ofgpu::tetmesh::surfprep::{prepare, TetSurface};
use ofgpu::tetmesh::{Point, TetRecoverSpec, TetRefineSpec};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

/// The level-3 icosphere of radius 1, one patch "sphere".
fn ico3() -> TetSurface {
    let t = (1.0 + 5.0f64.sqrt()) / 2.0;
    let v: [Point; 12] = [
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ];
    let f: [[u32; 3]; 20] = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    let unit = |p: Point| {
        let n = dot(p, p).sqrt();
        [p[0] / n, p[1] / n, p[2] / n]
    };
    let mut pts: Vec<Point> = v.iter().map(|&p| unit(p)).collect();
    let mut tris: Vec<[u32; 3]> = f.to_vec();
    for _ in 0..3 {
        let mut cache: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next = Vec::with_capacity(tris.len() * 4);
        for [a, b, c] in tris {
            let mut mid = |x: u32, y: u32| -> u32 {
                *cache.entry((x.min(y), x.max(y))).or_insert_with(|| {
                    let (p, q) = (pts[x as usize], pts[y as usize]);
                    pts.push(unit([
                        p[0] + 0.5 * (q[0] - p[0]),
                        p[1] + 0.5 * (q[1] - p[1]),
                        p[2] + 0.5 * (q[2] - p[2]),
                    ]));
                    pts.len() as u32 - 1
                })
            };
            let (ab, bc, ca) = (mid(a, b), mid(b, c), mid(c, a));
            next.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        tris = next;
    }
    let tri_patch = vec![0; tris.len()];
    TetSurface { points: pts, tris, tri_patch, patch_names: vec!["sphere".to_string()] }
}

struct Case {
    n_body: u32,
    field: SizeField,
    refined: Refined,
}

fn case() -> &'static Case {
    static CASE: OnceLock<Case> = OnceLock::new();
    CASE.get_or_init(|| {
        let s = ico3();
        let tris: Vec<[Point; 3]> = s.tris.iter().map(|t| t.map(|v| s.points[v as usize])).collect();
        let field = SizeField::build(
            SizeParams::new(0.5, 1.2, None).unwrap(),
            &[SizeSource::Patch { name: "sphere".to_string(), tris, distance: 0.0, size: 0.25 }],
            [-2.0; 3],
            [2.0; 3],
            OctreeOptions::default(),
        )
        .unwrap();
        let prep = prepare(&s, 60.0).unwrap();
        let r = remesh(&prep, &|x: Point| field.h(x), &RemeshOptions::default()).unwrap();
        let mut surf = r.surface.clone();
        let n_body = surf.tris.len() as u32;
        for k in 0..8u32 {
            let c = |b: u32| if (k >> b) & 1 == 1 { 2.0 } else { -2.0 };
            surf.points.push([c(0), c(1), c(2)]);
        }
        let fr = recover_faces(&surf, &r.feature_edges, &TetRecoverSpec::default()).unwrap();
        let refined = refine(
            &surf,
            fr,
            &CarveStart::Hull,
            &TetRefineSpec::default(),
            &|x: Point| field.h(x),
        )
        .unwrap();
        Case { n_body, field, refined }
    })
}

#[test]
fn the_build_width_is_reported() {
    println!(
        "Scalar is {} bytes; the tetmesh geometry is f64 in both builds",
        std::mem::size_of::<ofgpu::Scalar>()
    );
}

#[test]
fn refine_radius_edge_bound() {
    let c = case();
    let r = &c.refined;
    let fr = &r.recovery;
    let spec = TetRefineSpec::default();
    let h = |x: Point| c.field.h(x);
    let exempt: HashSet<usize> = r.exempt.iter().copied().collect();
    let mut violators = 0usize;
    for (k, t) in r.carved.tets.iter().enumerate() {
        let q = quality(t.map(|v| fr.points[v as usize]), &h);
        if q.violates(&spec) && !exempt.contains(&k) {
            violators += 1;
        }
    }
    let (present, total) = fr.recovered();
    let de = delaunay_edges(&fr.delaunay);
    let subs = fr.subsegments();
    let seg_present = subs.iter().filter(|s| de.contains(&(s[0], s[1]))).count();
    let body: Vec<[u32; 3]> = fr
        .subtris
        .iter()
        .zip(&fr.sub_parent)
        .filter(|(_, &p)| p < c.n_body)
        .map(|(s, _)| *s)
        .collect();
    let o = fr.points[body[0][0] as usize];
    let mut v_body = 0.0;
    for s in &body {
        let x = [0, 1, 2].map(|k| sub(fr.points[s[k] as usize], o));
        v_body += dot(x[0], cross(x[1], x[2]));
    }
    v_body /= 6.0;
    let e1 = rel(r.carved.volume, 64.0 - v_body);
    println!(
        "refine sphere: {} points, {} kept tets, {:?}; violators {violators} outside the reported \
         set of {}; subtriangles {present}/{total}, subsegments {seg_present}/{}; (116.16) rel {e1:.2e}",
        fr.points.len(),
        r.carved.tets.len(),
        r.stats,
        r.exempt.len(),
        subs.len()
    );
    assert_eq!(violators, 0);
    assert!(r.exempt.is_empty());
    assert_eq!(present, total);
    assert_eq!(seg_present, subs.len());
    assert!(e1 <= 1e-12, "(116.16) rel {e1:e}");
}

#[test]
fn refine_size_conformance() {
    let c = case();
    let r = &c.refined;
    let m = mean_edge_ratio(&r.recovery.points, &r.carved.tets, &|x: Point| c.field.h(x));
    let ok = (0.85..=1.15).contains(&m);
    println!(
        "refine size: mean edge/h(x) = {m:.4}, band [0.85, 1.15]: {}",
        if ok { "PASS" } else { "MISSED" }
    );
    assert!(ok, "mean edge/h {m}");
}

#[test]
fn refine_count_predicted() {
    let c = case();
    let r = &c.refined;
    let n = r.carved.tets.len() as f64;
    let np = predicted_count(&r.recovery.points, &r.carved.tets, &|x: Point| c.field.h(x));
    let dev = n / np - 1.0;
    let ok = dev.abs() <= 0.2;
    println!(
        "refine count: {n} kept tets against N_pred = {np:.1}, deviation {:+.2} %: {}",
        100.0 * dev,
        if ok { "PASS" } else { "MISSED" }
    );
    assert!(ok, "count deviation {dev}");
}

/// D17-U09: a point from its three coordinates' bit patterns.
fn pt_bits(b: [u64; 3]) -> Point {
    b.map(f64::from_bits)
}

/// D17-U09 T1 (docs/17 A31): two kept-sliver shapes near (5, 5, 5) with
/// ~0.1 m edges whose float (116.19) denominator rounds to exactly 0.0
/// while the exact one is +6.6605e-21 and -5.6049e-22 (the brief's
/// sliver oracle, exact rational arithmetic). Their circumcentres exist,
/// ~3e15 m away; the robust centre is within 1e-12 relative of the exact
/// one, and the pass reads it (rho, R and h rebuilt from it).
#[test]
fn a_sliver_whose_float_determinant_is_zero_has_a_robust_circumcentre() {
    use ofgpu::tetmesh::refine::{circumsphere, circumsphere_robust, pass_quality};
    let sets: [([[u64; 3]; 4], [u64; 3], f64); 2] = [
        (
            [
                [0x40130dec63c9dd05, 0x40128e28249511b4, 0x4014b2dcfa405892],
                [0x4012eac99cad53e6, 0x401246fb51993958, 0x40149e5eef18289e],
                [0x4013587c24a21d23, 0x40126fb25e5be6d6, 0x4014a645f2272e48],
                [0x4013225614c65e31, 0x40125c64cffde68d, 0x4014a29e35a6a141],
            ],
            [0xc2dcfd59a7a4a7fe, 0x430a426e0012298f, 0xc3253f878ba29c3b],
            3.132484689974025e15,
        ),
        (
            [
                [0x4016c55c48ab1a42, 0x40136e0d18a4ec31, 0x4010702e045f467e],
                [0x4016d8652db5976e, 0x40138f3c0ecfc4ef, 0x40102feadbb71541],
                [0x4016c22faf04d9ac, 0x40134d5c2c2bce94, 0x40107b585e50d6c1],
                [0x4016c91536535cea, 0x4013618f901f1e33, 0x401063ed3a364cea],
            ],
            [0xc3369c39a9e69775, 0xc2bc98ab16a5038b, 0xc31b050a9fdd08d6],
            6.642243452210766e15,
        ),
    ];
    let h = |_: Point| 0.25;
    for (k, (pb, cb, r_exact)) in sets.iter().enumerate() {
        let p = pb.map(pt_bits);
        let exact = pt_bits(*cb);
        let (naive, _) = circumsphere(p);
        assert!(!naive.iter().all(|x| x.is_finite()), "set {k}: the premise - the float centre is {naive:?}");
        let (c, r) = circumsphere_robust(p).unwrap_or_else(|| panic!("set {k}: no robust centre"));
        let worst = (0..3).map(|i| rel(c[i], exact[i])).fold(0.0, f64::max);
        println!("sliver set {k}: robust centre {c:?} radius {r:e}, worst relative error {worst:.3e} (bar 1e-12), radius {:.3e}", rel(r, *r_exact));
        assert!(worst <= 1e-12, "set {k}: centre {c:?} against {exact:?}: {worst:e}");
        assert!(rel(r, *r_exact) <= 1e-12, "set {k}: radius {r} against {r_exact}");
        let q = pass_quality(p, &h).unwrap_or_else(|| panic!("set {k}: the pass skipped a sliver"));
        assert_eq!((q.centre, q.radius), (c, r), "set {k}: the pass reads the robust centre");
        assert_eq!(q.rho, r / q.l_min, "set {k}: rho from the robust radius");
        assert_eq!(q.h, 0.25, "set {k}: h at the robust centre");
    }
}

/// D17-U09 T2: four exactly coplanar points (the exact denominator is 0)
/// have no circumsphere, so the robust path gives `None` and the pass
/// skips the flat tetrahedron; and on 1 000 seeded well-shaped tetrahedra,
/// where the float centre is finite, the pass reads `quality` itself, bit
/// for bit (the call-site rule, not the arithmetic).
#[test]
fn four_coplanar_points_have_no_circumsphere() {
    use ofgpu::tetmesh::refine::{circumsphere, circumsphere_robust, pass_quality};
    let flat: [Point; 4] = [[5.0, 5.0, 5.0], [5.25, 5.0, 5.0], [5.0, 5.25, 5.0], [5.125, 5.3, 5.0]];
    assert_eq!(circumsphere_robust(flat), None, "four coplanar points");
    assert!(pass_quality(flat, &|_: Point| 0.25).is_none(), "the pass skips a flat tetrahedron");
    let mut st = 2026_1220u64;
    let mut next = || {
        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    };
    let h = |x: Point| 0.1 + 0.01 * (x[0] + x[1] + x[2]);
    let mut n = 0;
    while n < 1000 {
        let o: Point = [0, 1, 2].map(|_| 10.0 * next());
        let mut p = [o; 4];
        for q in p.iter_mut().skip(1) {
            *q = [0, 1, 2].map(|k| o[k] + 2.0 * next() - 1.0);
        }
        let v = dot(sub(p[1], p[0]), cross(sub(p[2], p[0]), sub(p[3], p[0])));
        if v.abs() < 0.05 || !circumsphere(p).0.iter().all(|x| x.is_finite()) {
            continue;
        }
        assert_eq!(pass_quality(p, &h), Some(quality(p, &h)), "tetrahedron {n}: {p:?}");
        n += 1;
    }
}
