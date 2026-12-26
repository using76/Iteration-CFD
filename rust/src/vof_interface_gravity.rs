// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Gravity's face force at the interface's potential (SLO-01b, SPEC-LIT
//! §20.15): what a case states, the cell widths the reconstruction needs, and
//! an f64 host twin of the kernels in `cuda/vof_interface_gravity.cu`.
//!
//! §20.5's face force `-(g . x_f)(rho_N - rho_P)` is no discrete gradient on a
//! surface oblique to the mesh, and no `p_rgh` balances it. The option keeps
//! the mixture's jump on every face and takes `g . x` on the interface, which
//! at rest is one constant. [`crate::vof::Vof::new`] loads it for
//! [`InterfaceGravity::Sharp`] alone.
//!
//! Written from:
//!   ofgpu `SPEC-LIT.md` §20.15, which derives every expression here
//!   R. Scardovelli, S. Zaleski, *J. Comput. Phys.* 164 (2000) 228-237 -
//!     cited, NOT read: that the volume a plane cuts from a box has a closed
//!     inverse; the one here is derived in §20.15
//!   S. Popinet, *Annu. Rev. Fluid Mech.* 50 (2018) 49-75 - cited, NOT read:
//!     gravity as an interfacial force
//! No GPL-licensed source was consulted.

use crate::error::Result;
use crate::io::contract::unsupported_note;
use crate::mesh::HostMesh;
use crate::types::DVec3;

/// `<algorithm>/interfaceGravity` and JSONC's `vof.interfaceGravity`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InterfaceGravity {
    /// §20.5's face force: `g . x` at the face.
    #[default]
    Mixture,
    /// §20.15: `g . x` on the interface.
    Sharp,
}

impl InterfaceGravity {
    /// `raw`, the value of the entry `key`; anything but the two spellings is
    /// refused by name (SPEC-LIT 13.4), `mixture` under `-permissive`.
    pub fn parse(key: &str, raw: &str) -> Result<Self> {
        match raw.trim() {
            "mixture" => Ok(Self::Mixture),
            "sharp" => Ok(Self::Sharp),
            other => unsupported_note(
                key,
                other,
                &["mixture", "sharp"],
                "where gravity's face force takes g . x: at the face, or on the interface (SPEC-LIT 20.12, 20.15)",
                "mixture",
                Self::Mixture,
            ),
        }
    }
}

/// `w_i = 2 V/sum_f |Sf . e_i|` over all of a cell's faces: the sides of an
/// axis-aligned box exactly, of any other cell the box that stands for it.
pub fn cell_widths(hm: &HostMesh) -> Vec<DVec3> {
    let g = hm.geom64();
    let mut s = vec![DVec3::ZERO; hm.n_cells];
    let abs = |v: DVec3| DVec3::new(v.x.abs(), v.y.abs(), v.z.abs());
    for f in 0..hm.n_internal_faces {
        s[hm.owner[f] as usize] += abs(g.sf[f]);
        s[hm.neighbour[f] as usize] += abs(g.sf[f]);
    }
    for b in 0..hm.n_boundary_faces {
        s[hm.b_face_cells[b] as usize] += abs(g.b_sf[b]);
    }
    let w = |v: f64, s: f64| if s > 0.0 { 2.0 * v / s } else { 0.0 };
    s.iter().zip(g.v.iter()).map(|(s, &v)| DVec3::new(w(v, s.x), w(v, s.y), w(v, s.z))).collect()
}

/// SPEC-LIT 20.15 in f64 on the host, in both builds: a second statement of
/// the equations, not a call into the kernels.
pub mod twin {
    use super::*;

    /// A cell closer than this to a pure phase has no interface of its own.
    pub const EPS_T: f64 = 1e-6;

    /// The distance `D` from the centre of a box of sides `w` to the plane
    /// `n . x = D` that leaves the fraction `alpha` of it on the side
    /// `n . x < D`; `|n| = 1`.
    pub fn box_distance(alpha: f64, n: DVec3, w: DVec3) -> f64 {
        let mut m = [(n.x * w.x).abs(), (n.y * w.y).abs(), (n.z * w.z).abs()];
        m.sort_by(f64::total_cmp);
        let total = m[0] + m[1] + m[2];
        if total <= 0.0 {
            return 0.0;
        }
        let small = alpha <= 0.5;
        let a = if small { alpha.max(0.0) } else { (1.0 - alpha).max(0.0) };
        let t = cut_depth(a, m.map(|x| x / total));
        let d = (t - 0.5) * total;
        if small {
            d
        } else {
            -d
        }
    }

    /// The depth `t`, from the corner the plane enters by, of a cut of volume
    /// fraction `a <= 1/2`; `m` ascending with `m1 + m2 + m3 = 1`
    /// (20.15d).
    fn cut_depth(a: f64, m: [f64; 3]) -> f64 {
        let [mut m1, m2, m3] = m;
        // Under a rounding of the other two the extent says nothing.
        if m1 < 1e-15 {
            m1 = 0.0;
        }
        let m12 = m1 + m2;
        let v = 6.0 * m2 * m3 * a;
        if v < m1 * m1 {
            return (v * m1).cbrt();
        }
        if v < 3.0 * m2 * (m2 - m1) + m1 * m1 {
            return 0.5 * m1 + (v / 3.0 - m1 * m1 / 12.0).sqrt();
        }
        if m12 <= m3 && 2.0 * m3 * a >= m12 {
            return m3 * a + 0.5 * m12;
        }
        if m1 <= 0.0 {
            return m2;
        }
        // The third corner is behind the plane as well when V(m3) <= a.
        let e = m3 - m2;
        if m3 < m12 && v >= 3.0 * m3 * (m3 - m1) + m1 * m1 - e * e * e / m1 {
            let p = m1 * m2 - 0.25 * (m12 - m3) * (m12 - m3);
            let q = 1.5 * m3 * (0.5 - a) * (m1 * m2 / p) / p.sqrt();
            return 0.5 - 2.0 * p.sqrt() * (q.clamp(-1.0, 1.0).asin() / 3.0).sin();
        }
        let p = 2.0 * m1 * m2;
        let q = 1.5 * (0.5 * m12 - m3 * a) / p.sqrt();
        m12 - 2.0 * p.sqrt() * (q.clamp(-1.0, 1.0).asin() / 3.0).sin()
    }

    /// One cell's interface plane: `n` outward from the liquid and the
    /// distance `dist` from the cell's centre to it; `n = 0` without one.
    #[derive(Debug, Clone, Copy)]
    pub struct Plane {
        pub n: DVec3,
        pub dist: f64,
    }

    /// `A x = r` for a symmetric `A = [xx, yy, zz, xy, xz, yz]`.
    fn solve(a: [f64; 6], r: DVec3) -> DVec3 {
        let row = [DVec3::new(a[0], a[3], a[4]), DVec3::new(a[3], a[1], a[5]), DVec3::new(a[4], a[5], a[2])];
        let c = [row[1].cross(row[2]), row[2].cross(row[0]), row[0].cross(row[1])];
        (c[0] * r.x + c[1] * r.y + c[2] * r.z) / row[0].dot(c[0])
    }

    /// (20.15b) and (20.15c) for every cell: the plane whose normal is the
    /// gradient averaged over the cell and its neighbours, each neighbour
    /// with what it says across the face between them.
    pub fn planes(hm: &HostMesh, alpha: &[f64], grad: &[DVec3], width: &[DVec3], eps_n: f64) -> Vec<Plane> {
        let g = hm.geom64();
        let mut a = vec![[2.0, 2.0, 2.0, 0.0, 0.0, 0.0]; hm.n_cells];
        let mut r: Vec<DVec3> = grad.iter().map(|&v| v * 2.0).collect();
        let mut add = |c: usize, s: DVec3, other: DVec3| {
            let k = s / s.mag();
            let t = [1.0 - k.x * k.x, 1.0 - k.y * k.y, 1.0 - k.z * k.z, -k.x * k.y, -k.x * k.z, -k.y * k.z];
            for (x, y) in a[c].iter_mut().zip(t) {
                *x += y;
            }
            r[c] += other - k * k.dot(other);
        };
        for f in 0..hm.n_internal_faces {
            let (o, n) = (hm.owner[f] as usize, hm.neighbour[f] as usize);
            add(o, g.sf[f], grad[n]);
            add(n, g.sf[f], grad[o]);
        }
        for b in 0..hm.n_boundary_faces {
            if let Ok(n) = usize::try_from(hm.b_nbr_cell[b]) {
                add(hm.b_face_cells[b] as usize, g.b_sf[b], grad[n]);
            }
        }
        (0..hm.n_cells)
            .map(|c| {
                let v = solve(a[c], r[c]);
                if !(alpha[c] > EPS_T && alpha[c] < 1.0 - EPS_T && v.mag() > eps_n) {
                    return Plane { n: DVec3::ZERO, dist: 0.0 };
                }
                let n = v / -v.mag();
                Plane { n, dist: box_distance(alpha[c], n, width[c]) }
            })
            .collect()
    }

    /// (20.15e): every cell's `g . x` at the foot of the perpendicular from
    /// its centre on its own plane, and its weight; zeros without a plane.
    pub fn potentials(hm: &HostMesh, alpha: &[f64], planes: &[Plane], g: DVec3) -> Vec<(f64, f64)> {
        let x = hm.geom64();
        (0..hm.n_cells)
            .map(|c| {
                let p = &planes[c];
                if p.n.mag() == 0.0 {
                    return (0.0, 0.0);
                }
                (g.dot(x.c[c] + p.n * p.dist), alpha[c] * (1.0 - alpha[c]))
            })
            .collect()
    }

    /// (20.15f): the potential a face takes from its two cells'.
    pub fn face_potential(p: (f64, f64), n: (f64, f64), at_face: f64) -> f64 {
        let w = p.1 + n.1;
        if w > 0.0 {
            (p.1 * p.0 + n.1 * n.0) / w
        } else {
            at_face
        }
    }

    /// (20.15g): where the interface cuts the line from `P` to `N`, `d` long,
    /// as `x_P + s d`, and its normal there; `None` between two cells of one
    /// side. No kernel reads it: it is what evaporation at the surface needs
    /// of a face (docs/21, SLO-02).
    pub fn crossing(ap: f64, an: f64, p: &Plane, n: &Plane, d: DVec3) -> Option<(f64, DVec3)> {
        if (ap >= 0.5) == (an >= 0.5) {
            return None;
        }
        let least = 1e-6 * d.mag();
        let (cp, cn) = (p.n.dot(d), n.n.dot(d));
        let sp = (cp.abs() > least).then(|| ((p.dist / cp).clamp(0.0, 1.0), p.n));
        let sn = (cn.abs() > least).then(|| ((1.0 + n.dist / cn).clamp(0.0, 1.0), n.n));
        let (ep, en) = ((ap - 0.5).abs(), (an - 0.5).abs());
        Some(match (sp, sn) {
            (Some(a), Some(b)) if ep == en => {
                let m = a.1 + b.1;
                (0.5 * (a.0 + b.0), if m.mag() > 0.0 { m / m.mag() } else { a.1 })
            }
            (Some(a), Some(_)) if ep < en => a,
            (Some(_), Some(b)) => b,
            (Some(a), None) => a,
            (None, Some(b)) => b,
            // Two pure cells: the interface is their face.
            (None, None) => (0.5, d / if ap >= 0.5 { d.mag() } else { -d.mag() }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scatter(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The fraction of the box on the side `n . x < d` of the plane: the
    /// length of the `x` chord below it, integrated over the other two sides
    /// by nested Gauss-Legendre between the kinks, where it is a polynomial.
    fn fraction(d: f64, n: DVec3, w: DVec3) -> f64 {
        let mut m = [(n.x * w.x).abs(), (n.y * w.y).abs(), (n.z * w.z).abs()];
        m.sort_by(|a, b| b.total_cmp(a));
        let gl = [(-(0.6f64.sqrt()), 5.0 / 9.0), (0.0, 8.0 / 9.0), (0.6f64.sqrt(), 5.0 / 9.0)];
        let over = |kinks: &[f64], f: &dyn Fn(f64) -> f64| {
            let mut at: Vec<f64> = kinks.iter().map(|k| k.clamp(-0.5, 0.5)).chain([-0.5, 0.5]).collect();
            at.sort_by(f64::total_cmp);
            at.windows(2)
                .map(|p| {
                    let (c, h) = (0.5 * (p[0] + p[1]), 0.5 * (p[1] - p[0]));
                    h * gl.iter().map(|(x, q)| q * f(c + h * x)).sum::<f64>()
                })
                .sum::<f64>()
        };
        // Kinks of the inner integral in y, for m[0] u + m[1] v + m[2] y = d.
        let ends = |rest: f64, by: f64, half: f64| {
            if by > 0.0 { [(rest - half) / by, (rest + half) / by] } else { [0.0; 2] }
        };
        let chord = |r: f64| (r / m[0] + 0.5).clamp(0.0, 1.0);
        let slab = |r: f64| over(&ends(r, m[1], 0.5 * m[0]), &|v| chord(r - m[1] * v));
        let corner = |s: f64| ends(d + s * 0.5 * m[1], m[2], 0.5 * m[0]);
        let [a, b] = corner(1.0);
        let [c, e] = corner(-1.0);
        over(&[a, b, c, e], &|y| slab(d - m[2] * y))
    }

    /// T1 (SPEC-LIT 20.15): the closed inverse against a volume computed by
    /// quadrature that knows nothing of it, degenerate normals included.
    #[test]
    fn the_box_inversion_matches_brute_force() {
        let mut seed = 20261223u64;
        let (mut worst, mut rows) = ((0.0f64, String::new()), 0);
        for i in 0..20000 {
            let mut c = [0.0f64; 3].map(|_| 2.0 * scatter(&mut seed) - 1.0);
            for x in &mut c {
                match (scatter(&mut seed) * 10.0) as usize {
                    0 => *x = 0.0,
                    1 => *x *= 10f64.powf(-12.0 * scatter(&mut seed)),
                    2 => *x = x.signum() * 0.5,
                    _ => {}
                }
            }
            let v = DVec3::new(c[0], c[1], c[2]);
            if v.mag() == 0.0 {
                continue;
            }
            let n = v / v.mag();
            let w = DVec3::new(0.5 + scatter(&mut seed), 0.5 + scatter(&mut seed), 0.5 + scatter(&mut seed));
            let alpha = match i % 5 {
                0 => 1e-6,
                1 => 1.0 - 1e-6,
                2 => 0.5,
                _ => scatter(&mut seed),
            };
            let d = twin::box_distance(alpha, n, w);
            let e = (fraction(d, n, w) - alpha).abs();
            if !(e <= worst.0) {
                worst = (e, format!("alpha {alpha}, n {n:?}, w {w:?}, D {d}"));
            }
            assert!(d * (alpha - 0.5) >= 0.0, "alpha {alpha} at D {d}");
            rows += 1;
        }
        println!("[20.15] T1 {rows} cuts, the worst volume off by {:.3e} (tol 1e-10)", worst.0);
        assert!(worst.0 <= 1e-10, "{worst:?}");
        // One face of a unit cube, and the corner cut of volume 1/48.
        let one = DVec3::new(1.0, 1.0, 1.0);
        assert!((twin::box_distance(0.2, DVec3::new(0.0, -1.0, 0.0), one) + 0.3).abs() < 1e-15);
        let r = 3f64.sqrt();
        let d = twin::box_distance(1.0 / 48.0, one / r, one);
        assert!((d - (0.5 - 1.5) / r).abs() < 1e-14, "{d}");
    }

    /// The crossing by hand: a plane through each cell, both ways round.
    #[test]
    fn the_crossing_is_where_the_plane_cuts_the_line() {
        let ex = DVec3::new(1.0, 0.0, 0.0);
        let plane = |x: f64, dist: f64| twin::Plane { n: ex * x, dist };
        let none = twin::Plane { n: DVec3::ZERO, dist: 0.0 };
        let d = ex * 2.0;
        // Liquid at P, its surface 0.5 past the centre: a quarter of the way.
        assert_eq!(twin::crossing(0.6, 0.0, &plane(1.0, 0.5), &none, d), Some((0.25, ex)));
        // Gas at N, the surface 0.5 short of its centre.
        assert_eq!(twin::crossing(1.0, 0.3, &none, &plane(1.0, -0.5), d), Some((0.75, ex)));
        // The same two with the liquid at N.
        assert_eq!(twin::crossing(0.3, 1.0, &plane(-1.0, -0.5), &none, d), Some((0.25, ex * -1.0)));
        assert_eq!(twin::crossing(0.0, 0.6, &none, &plane(-1.0, 0.5), d), Some((0.75, ex * -1.0)));
        // The one nearer 1/2 decides; both, when neither is; the other, when
        // the nearer one's plane holds the line; the middle without either.
        assert_eq!(twin::crossing(0.6, 0.3, &plane(1.0, 0.5), &plane(1.0, -0.5), d), Some((0.25, ex)));
        assert_eq!(twin::crossing(0.75, 0.25, &plane(1.0, 0.5), &plane(1.0, -0.5), d), Some((0.5, ex)));
        let along = twin::Plane { n: DVec3::new(0.0, 1.0, 0.0), dist: 0.1 };
        assert_eq!(twin::crossing(0.6, 0.3, &along, &plane(1.0, -0.5), d), Some((0.75, ex)));
        assert_eq!(twin::crossing(1.0, 0.0, &none, &none, d), Some((0.5, ex)));
        assert_eq!(twin::crossing(0.0, 1.0, &none, &none, d), Some((0.5, ex * -1.0)));
        assert_eq!(twin::crossing(0.6, 0.0, &plane(1.0, 9.0), &none, d), Some((1.0, ex)));
        // Two cells of one side have none.
        assert_eq!(twin::crossing(0.6, 0.9, &plane(1.0, 0.5), &none, d), None);
    }

    #[test]
    fn the_cell_widths_are_the_sides_of_a_box() {
        let hm = crate::vof_thinc::fixtures::blocked([4, 3, 2], 0.25, ["wall"; 6]).1;
        for w in cell_widths(&hm) {
            assert!((w - DVec3::new(0.25, 0.25, 0.25)).mag() < 1e-7, "{w:?}");
        }
    }
}
