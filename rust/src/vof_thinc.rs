// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! THINC interface sharpening on polyhedral cells (T20-VOF-10a, SPEC-LIT
//! §20.13): what a case states, the geometric moments the reconstruction
//! needs, and an f64 host twin of the kernels in `cuda/vof_thinc.cu`.
//!
//! The option replaces the high-order face value of the alpha step - the
//! linear interpolate plus the compression term of §20.1 - with the face
//! average of a hyperbolic-tangent reconstruction of the upwind cell. The
//! Zalesak limiter of §20.2 is unchanged, and so is everything built from the
//! limited flux. [`crate::vof::Vof::enable_thinc`] turns it on; a run without
//! it loads and allocates nothing of this module.
//!
//! Written from:
//!   B. Xie, F. Xiao, "Toward efficient and accurate interface capturing on
//!     arbitrary hybrid unstructured grids: the THINC method with quadratic
//!     surface representation and Gaussian quadrature", *J. Comput. Phys.*
//!     (2017) - cited, NOT read: the tanh profile, the quadratic surface, the
//!     cell average as the constraint, the face average as the flux value
//!   Y.-L. Yoo, "Moment-based approximation of cell and face integrals in
//!     THINC/QQ reconstruction on unstructured grids", arXiv 2609.38215
//!     (2026) - equations only: the closed forms of both averages
//!   informed by a review of CaNS-Fizzy v2.0.0's README and
//!     docs/INFO_INPUT.md (MIT); no source file read
//!   ofgpu `SPEC-LIT.md` §20.13, which states every equation here; §2.1 and
//!     §2.2, whose face and cell decompositions the moments are taken over;
//!     §49.3, the precedent for handing a model the raw polyMesh
//! No GPL-licensed source was consulted.

use std::path::Path;

use crate::error::{Error, Result};
use crate::io::contract::unsupported_note;
use crate::io::dict::FoamDict;
use crate::io::polymesh::PolyMeshRaw;
use crate::mesh::HostMesh;
use crate::types::DVec3;
use crate::{Label, Scalar};

// ==========================================================================
//  What a case states
// ==========================================================================

/// SPEC-LIT 20.13: the interface surface of the THINC reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThincSurface {
    /// A plane: `Gauss THINC`.
    Linear,
    /// A quadratic with the resolution limiter: `Gauss THINCQQ`.
    Quadratic,
}

/// SPEC-LIT 20.13: what a THINC alpha step reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThincControls {
    /// The steepness of the tanh across one cell.
    pub beta: Scalar,
    pub surface: ThincSurface,
}

/// Why neither spelling of the compression term reaches a THINC step.
pub(crate) const THINC_NOTE: &str = "THINC replaces the interface compression of SPEC-LIT 20.1 (SPEC-LIT 20.13): no \
     compression flux is formed, so this entry would reach nothing";

/// The spellings of the alpha convection a case may name.
pub(crate) const ALPHA_DIV_MENU: [&str; 3] = ["Gauss linear", "Gauss THINC <beta>", "Gauss THINCQQ <beta>"];

impl ThincControls {
    pub const DEFAULT_BETA: Scalar = 1.5;
    /// The quadratic surface's resolution limit `c_K` (SPEC-LIT 20.13): a
    /// constant, not a case key.
    pub const CURVATURE_LIMIT: Scalar = 0.25;

    /// `beta` finite and in `[0.5, 5]`.
    pub fn validate(&self) -> Result<()> {
        self.check("")
    }

    fn check(&self, place: &str) -> Result<()> {
        if self.beta.is_finite() && (0.5..=5.0).contains(&self.beta) {
            return Ok(());
        }
        Err(Error::Config(format!("beta = {}{place}: SPEC-LIT 20.13 accepts 0.5 <= beta <= 5", self.beta)))
    }

    /// `None` when `raw` is not a THINC spelling (the caller then judges it
    /// as before); `Some(Ok)` for `Gauss THINC`, `Gauss THINC <beta>`, `Gauss
    /// THINCQQ` and `Gauss THINCQQ <beta>`; `Some(Err)` for a THINC spelling
    /// with a `beta` that does not read or is out of range, or with anything
    /// after it.
    pub fn parse(raw: &str) -> Option<Result<Self>> {
        Self::parse_in(raw, "")
    }

    /// [`Self::parse`], the errors naming the case entry `raw` stands in.
    pub(crate) fn parse_entry(raw: &str, entry: &str) -> Option<Result<Self>> {
        Self::parse_in(raw, &format!(" in {entry}"))
    }

    fn parse_in(raw: &str, place: &str) -> Option<Result<Self>> {
        let words: Vec<&str> = raw.split_whitespace().collect();
        let surface = match words.as_slice() {
            ["Gauss", "THINC", ..] => ThincSurface::Linear,
            ["Gauss", "THINCQQ", ..] => ThincSurface::Quadratic,
            _ => return None,
        };
        let beta = match &words[2..] {
            [] => Self::DEFAULT_BETA,
            [b] => match b.parse::<f64>() {
                Ok(v) => v as Scalar,
                Err(_) => {
                    return Some(Err(Error::Config(format!(
                        "beta = \"{b}\"{place}: not a number; SPEC-LIT 20.13 accepts 0.5 <= beta <= 5"
                    ))))
                }
            },
            _ => {
                return Some(Err(Error::Config(format!(
                    "\"{}\"{place}: SPEC-LIT 20.13 takes Gauss THINC <beta> or Gauss THINCQQ <beta>, beta optional \
                     and nothing after it",
                    words.join(" ")
                ))))
            }
        };
        let c = Self { beta, surface };
        Some(c.check(place).map(|()| c))
    }

    /// `Gauss THINC 1.5` / `Gauss THINCQQ 2`: the case's spelling of `self`.
    pub fn scheme_text(&self) -> String {
        let name = match self.surface {
            ThincSurface::Linear => "THINC",
            ThincSurface::Quadratic => "THINCQQ",
        };
        format!("Gauss {name} {}", self.beta)
    }

    /// What `divSchemes/div(phi,alpha.<phase1>)` (or `div(phi,alpha)`) names,
    /// `Ok(None)` without a THINC spelling there. Under THINC a named
    /// `div(phirb,alpha...)` and a `cAlpha` are refused by name (SPEC-LIT
    /// 13.4): no compression flux is formed for them to reach.
    pub fn from_case(case_dir: &Path, phase1: &str) -> Result<Option<Self>> {
        let sch = case_dir.join("system").join("fvSchemes");
        if !sch.exists() {
            return Ok(None);
        }
        let d = FoamDict::read(&sch)?;
        let Some((key, raw)) = crate::vof::named_alpha_div(&d, "phi", phase1)? else { return Ok(None) };
        let Some(ctrl) = Self::parse_entry(&raw, &key) else { return Ok(None) };
        let ctrl = ctrl?;
        if let Some((key, raw)) = crate::vof::named_alpha_div(&d, "phirb", phase1)? {
            unsupported_note(&key, &raw, &[], THINC_NOTE, "ignored", ())?;
        }
        let sol = case_dir.join("system").join("fvSolution");
        if sol.exists() {
            if let Some((key, raw, _)) = crate::vof::c_alpha_entry(&FoamDict::read(&sol)?, phase1)? {
                unsupported_note(&key, &raw, &[], THINC_NOTE, "ignored", ())?;
            }
        }
        Ok(Some(ctrl))
    }
}

// ==========================================================================
//  The geometric moments
// ==========================================================================

/// First and second moments of a cell or a face about its own centre:
/// `s = <xi>` and `M = <xi xi^T>` as `[xx, yy, zz, xy, xz, yz]`.
#[derive(Debug, Clone, Copy, Default)]
struct Moments {
    s: [f64; 3],
    m: [f64; 6],
}

impl Moments {
    /// Add `size` times the mean first and second moment of a simplex with
    /// vertices `v`: `mean x = S/k` and `mean x x^T = (sum v v^T + S S^T) /
    /// (k (k + 1))`, `S` the sum of the `k` vertices - the `A/12` of a
    /// triangle and the `V/20` of a tetrahedron.
    fn add_simplex(&mut self, size: f64, v: &[DVec3]) {
        let k = v.len() as f64;
        let mut sum = DVec3::ZERO;
        for &p in v {
            sum += p;
        }
        let q = size / (k * (k + 1.0));
        for p in v.iter().chain(std::iter::once(&sum)) {
            let (x, y, z) = (p.x, p.y, p.z);
            for (a, b) in self.m.iter_mut().zip([x * x, y * y, z * z, x * y, x * z, y * z]) {
                *a += q * b;
            }
        }
        let f = size / k;
        self.s[0] += f * sum.x;
        self.s[1] += f * sum.y;
        self.s[2] += f * sum.z;
    }

    fn over(mut self, size: f64) -> Self {
        self.s.iter_mut().chain(self.m.iter_mut()).for_each(|x| *x /= size);
        self
    }
}

/// SPEC-LIT 20.13: the first and second moments of every cell and face,
/// about the [`HostMesh`]'s own centres, in f64 in both builds.
#[derive(Debug, Clone)]
pub struct ThincGeometry {
    cells: Vec<Moments>,
    /// Internal faces, then boundary faces.
    faces: Vec<Moments>,
    volume: f64,
}

/// How far a recomputed volume, area or centre may lie from the mesh's.
const GEOMETRY_TOL: f64 = 1e-9;

/// The fan of a face about its vertex average, SPEC-LIT 2.1: `(Sf, Cf, summed
/// triangle area, vertex average)`.
fn face_fan(p: &[DVec3]) -> (DVec3, DVec3, f64, DVec3) {
    let mut avg = DVec3::ZERO;
    for &v in p {
        avg += v;
    }
    let avg = avg / p.len().max(1) as f64;
    let (mut sf, mut cf, mut area) = (DVec3::ZERO, DVec3::ZERO, 0.0f64);
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        let n = (a - avg).cross(b - avg) * 0.5;
        let t = n.mag();
        sf += n;
        cf += (avg + a + b) / 3.0 * t;
        area += t;
    }
    let cf = if area > 0.0 { cf / area } else { avg };
    (sf, cf, area, avg)
}

impl ThincGeometry {
    /// The moments of the mesh `hm`, from the raw polyMesh it was built from
    /// (SPEC-LIT 49.3's pattern).
    ///
    /// A face is integrated over the fan of triangles about its vertex
    /// average that gives its `Sf` and `Cf`, and averaged over that fan's
    /// area (`|Sf|` on a planar face). A cell is integrated over the pyramids
    /// of its volume (SPEC-LIT 2.2), each split into tetrahedra about the
    /// face centroid that is its base point, so the tetrahedra sum to the
    /// mesh's own `V` on a warped face too, and two neighbours share the same
    /// surface. Every vertex is taken relative to the centre first.
    ///
    /// Errors when the counts are not `hm`'s, or when a recomputed volume,
    /// area vector or centre is not `hm.geom64()`'s to 1e-9 relative.
    pub fn new(raw: &PolyMeshRaw, hm: &HostMesh) -> Result<Self> {
        let (nif, nf) = (hm.n_internal_faces, hm.n_internal_faces + hm.n_boundary_faces);
        let same = raw.faces.len() == nf && raw.owner.len() == nf && raw.neighbour.len() == nif;
        if !same || raw.points.len() != hm.n_points {
            return Err(Error::Mesh(format!(
                "ThincGeometry (SPEC-LIT 20.13): the raw mesh has {} points, {} faces and {} internal faces and the \
                 mesh {}, {nf} and {nif}",
                raw.points.len(),
                raw.faces.len(),
                raw.neighbour.len(),
                hm.n_points
            )));
        }
        let n_pt = raw.points.len();
        if raw.faces.iter().flatten().any(|&v| v < 0 || v as usize >= n_pt)
            || raw.owner.iter().chain(&raw.neighbour).any(|&c| c < 0 || c as usize >= hm.n_cells)
        {
            return Err(Error::Mesh("ThincGeometry (SPEC-LIT 20.13): the raw mesh names a point or a cell it does not have".into()));
        }
        let g = hm.geom64();
        // In the mesh's own frame: under `single` it may be stored about a
        // local origin (SPEC-LIT 118.7), and there this is the subtraction
        // the mesh's own sweep makes.
        let pts: Vec<DVec3> = raw.points.iter().map(|&p| hm.local64(p)).collect();
        let differs = |what: &str, i: usize, off: f64, scale: f64| -> Result<()> {
            if off <= GEOMETRY_TOL * scale {
                return Ok(());
            }
            Err(Error::Mesh(format!(
                "ThincGeometry (SPEC-LIT 20.13): {what} {i} of the raw mesh is not the mesh's (off by {off:.3e} at \
                 scale {scale:.3e}); it is another mesh's polyMesh"
            )))
        };

        let mut faces = Vec::with_capacity(nf);
        let mut poly: Vec<Vec<DVec3>> = Vec::with_capacity(nf);
        let mut sfs = Vec::with_capacity(nf);
        let mut cell_faces: Vec<Vec<usize>> = vec![Vec::new(); hm.n_cells];
        for (f, verts) in raw.faces.iter().enumerate() {
            let p: Vec<DVec3> = verts.iter().map(|&v| pts[v as usize]).collect();
            let (sf, cf, area, avg) = face_fan(&p);
            let (sf_m, cf_m) = if f < nif { (g.sf[f], g.cf[f]) } else { (g.b_sf[f - nif], g.b_cf[f - nif]) };
            differs("the area vector of face", f, (sf - sf_m).mag(), area)?;
            differs("the centre of face", f, (cf - cf_m).mag(), area.sqrt())?;
            let mut m = Moments::default();
            let o = avg - cf_m;
            for i in 0..p.len() {
                let (a, b) = (p[i], p[(i + 1) % p.len()]);
                let t = (a - avg).cross(b - avg).mag() * 0.5;
                m.add_simplex(t, &[o, a - cf_m, b - cf_m]);
            }
            faces.push(if area > 0.0 { m.over(area) } else { m });
            sfs.push((sf, cf));
            poly.push(p);
            cell_faces[raw.owner[f] as usize].push(f);
            if f < nif {
                cell_faces[raw.neighbour[f] as usize].push(f);
            }
        }

        let (mut cells, mut volume) = (Vec::with_capacity(hm.n_cells), 0.0f64);
        for (c, list) in cell_faces.iter().enumerate() {
            let mut apex = DVec3::ZERO;
            for &f in list {
                apex += sfs[f].1;
            }
            let x_c = g.c[c];
            let apex = apex / list.len().max(1) as f64 - x_c;
            let (mut v, mut m) = (0.0f64, Moments::default());
            for &f in list {
                let sign = if raw.owner[f] as usize == c { 1.0 } else { -1.0 };
                let base = sfs[f].1 - x_c;
                let p = &poly[f];
                for i in 0..p.len() {
                    let (a, b) = (p[i] - x_c, p[(i + 1) % p.len()] - x_c);
                    let t = (a - base).cross(b - base) * (sign / 6.0);
                    let vol = t.dot(base - apex);
                    v += vol;
                    m.add_simplex(vol, &[apex, base, a, b]);
                }
            }
            let v_m = g.v[c];
            differs("the volume of cell", c, (v - v_m).abs(), v_m)?;
            volume += v;
            cells.push(m.over(v));
        }
        Ok(Self { cells, faces, volume })
    }

    /// The volume the tetrahedra fill.
    pub fn total_volume(&self) -> f64 {
        self.volume
    }

    pub fn n_cells(&self) -> usize {
        self.cells.len()
    }

    /// Internal faces, then boundary faces.
    pub fn n_faces(&self) -> usize {
        self.faces.len()
    }

    /// `(s_c, M_c)`, `M_c` as `[xx, yy, zz, xy, xz, yz]`.
    pub fn cell(&self, c: usize) -> (DVec3, [f64; 6]) {
        let m = &self.cells[c];
        (DVec3::new(m.s[0], m.s[1], m.s[2]), m.m)
    }

    /// `(s_f, M_f)`; `f` counts the internal faces, then the boundary faces.
    pub fn face(&self, f: usize) -> (DVec3, [f64; 6]) {
        let m = &self.faces[f];
        (DVec3::new(m.s[0], m.s[1], m.s[2]), m.m)
    }
}

// ==========================================================================
//  The host twin
// ==========================================================================

/// SPEC-LIT 20.13 in f64 on the host, in both builds: what the tests hold
/// the kernels to. A second statement of the equations, not a call into them.
pub mod twin {
    use super::*;
    use std::f64::consts::PI;

    /// SPEC-LIT 20.13's `eps_T`: a cell closer than this to a pure phase is
    /// not an interface cell.
    pub const EPS_T: f64 = 1e-6;

    /// One cell's reconstruction.
    #[derive(Debug, Clone, Copy)]
    pub struct CellRecon {
        pub iface: bool,
        pub n: DVec3,
        pub k: [f64; 6],
        pub d: f64,
        pub bhat: f64,
    }

    fn apply(t: &[f64; 6], v: DVec3) -> DVec3 {
        DVec3::new(
            t[0] * v.x + t[3] * v.y + t[4] * v.z,
            t[3] * v.x + t[1] * v.y + t[5] * v.z,
            t[4] * v.x + t[5] * v.y + t[2] * v.z,
        )
    }

    fn contract(a: &[f64; 6], b: &[f64; 6]) -> f64 {
        (0..3).map(|i| a[i] * b[i]).sum::<f64>() + 2.0 * (3..6).map(|i| a[i] * b[i]).sum::<f64>()
    }

    /// The extent of a cell with moments `(s, m)` along the unit vector `n`:
    /// `sqrt(12 var(n . x))`, a box's side along its axis.
    pub fn extent(n: DVec3, s: DVec3, m: &[f64; 6]) -> f64 {
        (12.0 * (n.dot(apply(m, n)) - n.dot(s).powi(2))).sqrt()
    }

    /// One cell's reconstruction from its alpha, its own Gauss gradient, the
    /// face-ring sum `r_c` and the tensor of [`curvature_tensors`] (ignored
    /// by the linear surface; limited here for the quadratic one).
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct(
        alpha: f64,
        grad: DVec3,
        ring: DVec3,
        k_raw: [f64; 6],
        s_c: DVec3,
        m_c: [f64; 6],
        ctrl: ThincControls,
        eps_n: f64,
    ) -> CellRecon {
        if !(EPS_T..=1.0 - EPS_T).contains(&alpha) || grad.mag() <= eps_n {
            return CellRecon { iface: false, n: DVec3::ZERO, k: [0.0; 6], d: 0.0, bhat: 0.0 };
        }
        let dir = if ring.mag() > eps_n { ring } else { grad };
        let n = dir / dir.mag();
        let h = extent(n, s_c, &m_c);
        let beta = f64::from(ctrl.beta);
        let bhat = beta / h;
        let k = match ctrl.surface {
            ThincSurface::Linear => [0.0; 6],
            ThincSurface::Quadratic => {
                let size = h * contract(&k_raw, &k_raw).sqrt();
                let limit = f64::from(ThincControls::CURVATURE_LIMIT);
                let q = if size > limit { limit / size } else { 1.0 };
                k_raw.map(|x| q * x)
            }
        };
        let mean = n.dot(s_c) + 0.5 * contract(&k, &m_c);
        let d = (1.0 + PI * beta * beta / 24.0).sqrt() * (2.0 * alpha - 1.0).atanh() - bhat * mean;
        CellRecon { iface: true, n, k, d, bhat }
    }

    /// `r_c` for every cell of a host mesh: the cell's gradient plus those of
    /// its face neighbours.
    pub fn ring_sum(hm: &HostMesh, grad: &[DVec3]) -> Vec<DVec3> {
        let mut r = grad.to_vec();
        for (&o, &n) in hm.owner.iter().zip(&hm.neighbour) {
            r[o as usize] += grad[n as usize];
            r[n as usize] += grad[o as usize];
        }
        r
    }

    /// The face average of cell `u`'s reconstruction over face `f`: `q_f`.
    pub fn face_average(u: &CellRecon, alpha_u: f64, x_u: DVec3, x_f: DVec3, s_f: DVec3, m_f: [f64; 6]) -> f64 {
        if !u.iface {
            return alpha_u;
        }
        let xi = x_f - x_u;
        let slope = u.n + apply(&u.k, xi);
        let mean = u.n.dot(xi) + 0.5 * xi.dot(apply(&u.k, xi)) + slope.dot(s_f) + 0.5 * contract(&u.k, &m_f);
        let var = slope.dot(apply(&m_f, slope)) - slope.dot(s_f).powi(2);
        let z = (u.bhat * mean + u.d) / (1.0 + 0.5 * PI * u.bhat * u.bhat * var).sqrt();
        0.5 * (1.0 + z.tanh())
    }

    /// `K_c` before the limiter, for every cell: the symmetric part of the
    /// Gauss gradient of the face unit normals, boundary faces adding nothing.
    pub fn curvature_tensors(hm: &HostMesh, grad: &[DVec3], eps_n: f64) -> Vec<[f64; 6]> {
        let g = hm.geom64();
        let mut k = vec![[0.0f64; 6]; hm.n_cells];
        for f in 0..hm.n_internal_faces {
            let (o, n) = (hm.owner[f] as usize, hm.neighbour[f] as usize);
            let w = g.weights[f];
            let gf = grad[o] * w + grad[n] * (1.0 - w);
            let nf = gf / (gf.mag() + eps_n);
            let s = g.sf[f];
            let t = [
                s.x * nf.x,
                s.y * nf.y,
                s.z * nf.z,
                0.5 * (s.x * nf.y + s.y * nf.x),
                0.5 * (s.x * nf.z + s.z * nf.x),
                0.5 * (s.y * nf.z + s.z * nf.y),
            ];
            for i in 0..6 {
                k[o][i] += t[i];
                k[n][i] -= t[i];
            }
        }
        for (t, &v) in k.iter_mut().zip(g.v.iter()) {
            t.iter_mut().for_each(|x| *x /= v);
        }
        k
    }

    /// The Gauss gradient of a cell field: linear on internal faces, the
    /// cell's own value on boundary faces.
    pub fn gauss_grad(hm: &HostMesh, alpha: &[f64]) -> Vec<DVec3> {
        let g = hm.geom64();
        let mut out = vec![DVec3::ZERO; hm.n_cells];
        for f in 0..hm.n_internal_faces {
            let (o, n) = (hm.owner[f] as usize, hm.neighbour[f] as usize);
            let w = g.weights[f];
            let flux = g.sf[f] * (w * alpha[o] + (1.0 - w) * alpha[n]);
            out[o] += flux;
            out[n] -= flux;
        }
        for b in 0..hm.n_boundary_faces {
            let c = hm.b_face_cells[b] as usize;
            if hm.b_kind[b] != crate::mesh::PatchKind::Empty as Label {
                out[c] += g.b_sf[b] * alpha[c];
            }
        }
        for (x, &v) in out.iter_mut().zip(g.v.iter()) {
            *x = *x / v;
        }
        out
    }
}

/// Meshes that keep the polyMesh they were built from.
#[cfg(test)]
pub(crate) mod fixtures {
    use super::*;
    use crate::blockgen::{raw_mesh, BlockSpec, GradedAxis};
    use crate::io::polymesh::build_host_mesh;

    /// `axes` with the six patches of the given types, `-x +x -y +y -z +z`.
    pub fn block([x, y, z]: [GradedAxis; 3], types: [&str; 6]) -> (PolyMeshRaw, HostMesh) {
        let raw = raw_mesh(&BlockSpec {
            x,
            y,
            z,
            patch_name: ["left", "right", "bottom", "top", "front", "back"].map(String::from),
            patch_type: types.map(String::from),
            windows: Vec::new(),
            cyclic: Vec::new(),
        })
        .expect("the block");
        let hm = build_host_mesh(&raw).expect("its mesh");
        (raw, hm)
    }

    /// A uniform box from the origin, `n` cells of side `h`.
    pub fn blocked(n: [usize; 3], h: Scalar, types: [&str; 6]) -> (PolyMeshRaw, HostMesh) {
        block(n.map(|n| GradedAxis { lo: 0.0, hi: h * n as Scalar, n, ..GradedAxis::default() }), types)
    }

    /// `solid::prototype::jittered_block`'s displacement of the unit cube's
    /// interior points, the raw mesh kept.
    pub fn jittered_raw(n: usize, amplitude: f64) -> (PolyMeshRaw, HostMesh) {
        let h = 1.0 / n as f64;
        let (mut raw, _) = blocked([n, n, n], h as Scalar, ["patch"; 6]);
        let interior = |v: f64| v > 1e-6 && v < 1.0 - 1e-6;
        for p in raw.points.iter_mut() {
            if !(interior(p.x) && interior(p.y) && interior(p.z)) {
                continue;
            }
            let (a, b, c) = (7.0 * p.x, 5.0 * p.y, 3.0 * p.z);
            let d = DVec3::new(
                (a + 2.0 * b).sin() * c.cos(),
                (b + 2.0 * c).sin() * a.cos(),
                (c + 2.0 * a).sin() * b.cos(),
            );
            *p += d * (amplitude * h);
        }
        let hm = build_host_mesh(&raw).expect("the jittered mesh");
        (raw, hm)
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::{block, jittered_raw};
    use super::*;
    use crate::blockgen::GradedAxis;
    use crate::io::polymesh::build_host_mesh;
    use crate::mesh::{PatchInfo, PatchKind};
    use std::f64::consts::PI;

    /// The bounding box of a set of faces' points.
    fn extent(raw: &PolyMeshRaw, faces: impl Iterator<Item = usize>) -> [f64; 3] {
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for f in faces {
            for &v in &raw.faces[f] {
                for i in 0..3 {
                    let x = raw.points[v as usize].component(i);
                    lo[i] = lo[i].min(x);
                    hi[i] = hi[i].max(x);
                }
            }
        }
        std::array::from_fn(|i| hi[i] - lo[i])
    }

    /// L-T2 (SPEC-LIT 20.13): the moments of a graded box, of a tetrahedron
    /// and of a warped mesh, and the refusal of another mesh's polyMesh.
    #[test]
    fn the_thinc_geometry_has_the_moments_of_its_cells_and_faces() {
        let axis = |n, expansion| GradedAxis { n, expansion, ..GradedAxis::default() };
        let (raw, hm) = block([axis(5, 2.0), axis(4, 1.0), axis(3, 1.0)], ["patch"; 6]);
        let geo = ThincGeometry::new(&raw, &hm).expect("the box");
        assert_eq!((geo.n_cells(), geo.n_faces()), (hm.n_cells, hm.n_internal_faces + hm.n_boundary_faces));
        let (mut worst_c, mut worst_s, mut worst_f) = (0.0f64, 0.0f64, 0.0f64);
        for c in 0..hm.n_cells {
            let of = |&f: &usize| {
                raw.owner[f] as usize == c || raw.neighbour.get(f).is_some_and(|&n| n as usize == c)
            };
            let d = extent(&raw, (0..raw.faces.len()).filter(of));
            let (s, m) = geo.cell(c);
            let h_min = d.iter().fold(f64::INFINITY, |a, &b| a.min(b));
            worst_s = worst_s.max(s.mag() / h_min);
            for i in 0..3 {
                worst_c = worst_c.max((m[i] * 12.0 / (d[i] * d[i]) - 1.0).abs());
                worst_c = worst_c.max(m[3 + i].abs() * 12.0 / (h_min * h_min));
            }
        }
        for f in 0..hm.n_internal_faces {
            let d = extent(&raw, std::iter::once(f));
            let (s, m) = geo.face(f);
            let h = d.iter().fold(0.0f64, |a, &b| a.max(b));
            worst_f = worst_f.max(s.mag() / h);
            for i in 0..3 {
                worst_f = worst_f.max((m[i] * 12.0 - d[i] * d[i]).abs() / (h * h));
                worst_f = worst_f.max(m[3 + i].abs() * 12.0 / (h * h));
            }
        }
        println!("[20.13] L-T2 graded box: M_c {worst_c:.2e}, |s_c|/h {worst_s:.2e}, faces {worst_f:.2e}");
        assert!(worst_c <= 1e-12 && worst_f <= 1e-12, "moments off by {worst_c:e}, {worst_f:e}");
        assert!(worst_s <= 1e-14, "|s_c| = {worst_s:e} h_min");

        let raw = PolyMeshRaw {
            points: vec![
                DVec3::ZERO,
                DVec3::new(1.0, 0.0, 0.0),
                DVec3::new(0.0, 1.0, 0.0),
                DVec3::new(0.0, 0.0, 1.0),
            ],
            faces: vec![vec![0, 2, 1], vec![0, 1, 3], vec![0, 3, 2], vec![1, 2, 3]],
            owner: vec![0; 4],
            neighbour: Vec::new(),
            patches: vec![PatchInfo {
                name: "walls".into(),
                type_name: "wall".into(),
                kind: PatchKind::Wall,
                start: 0,
                size: 4,
                nbr_patch: None,
            }],
        };
        let hm = build_host_mesh(&raw).expect("one tetrahedron");
        let geo = ThincGeometry::new(&raw, &hm).expect("its moments");
        let (s, m) = geo.cell(0);
        let second = [
            m[0] - s.x * s.x,
            m[1] - s.y * s.y,
            m[2] - s.z * s.z,
            m[3] - s.x * s.y,
            m[4] - s.x * s.z,
            m[5] - s.y * s.z,
        ];
        let d = 3.0 / 80.0;
        let want = [d, d, d, -1.0 / 80.0, -1.0 / 80.0, -1.0 / 80.0];
        println!("[20.13] L-T2 tetrahedron: V {:.17}, central second moment {second:?}", geo.total_volume());
        assert!((geo.total_volume() - 1.0 / 6.0).abs() <= 1e-14);
        for (a, b) in second.iter().zip(want) {
            assert!((a - b).abs() <= 1e-14, "{second:?} against {want:?}");
        }

        let (raw, hm) = jittered_raw(6, 0.25);
        let geo = ThincGeometry::new(&raw, &hm).expect("the jittered block");
        let total: f64 = hm.geom64().v.iter().sum();
        let off = (geo.total_volume() / total - 1.0).abs();
        println!("[20.13] L-T2 jittered block: volume off by {off:.2e}");
        assert!(off <= 1e-13);
        let other = ThincGeometry::new(&jittered_raw(6, 0.20).0, &hm).expect_err("another mesh's polyMesh");
        assert!(other.to_string().contains("SPEC-LIT 20.13"), "{other}");
    }

    /// The nodes and weights of the `n`-point Gauss-Legendre rule on
    /// `[-1/2, 1/2]`: Newton on the three-term recurrence.
    fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
        (0..n)
            .map(|i| {
                let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
                let mut slope = 0.0;
                for _ in 0..100 {
                    let (mut p0, mut p1) = (1.0, x);
                    for k in 2..=n {
                        let k = k as f64;
                        (p0, p1) = (p1, ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k);
                    }
                    slope = n as f64 * (x * p1 - p0) / (x * x - 1.0);
                    let step = p1 / slope;
                    x -= step;
                    if step.abs() < 1e-16 {
                        break;
                    }
                }
                (0.5 * x, 1.0 / ((1.0 - x * x) * slope * slope))
            })
            .collect()
    }

    /// L-T3 (SPEC-LIT 20.13): the closed forms on a unit square cell, and
    /// how far the closure's cell average is from the exact one.
    #[test]
    fn the_qmms_closed_forms_hold() {
        let t = 1.0 / 12.0;
        let m_c = [t, t, t, 0.0, 0.0, 0.0];
        let recon = |alpha: f64, theta: f64, beta: f64| {
            let n = DVec3::new(theta.cos(), theta.sin(), 0.0);
            let ctrl = ThincControls { beta: beta as Scalar, surface: ThincSurface::Linear };
            twin::reconstruct(alpha, n, n * 5.0, [0.0; 6], DVec3::ZERO, m_c, ctrl, 1e-8)
        };
        // (a) bhat = beta and D = sqrt(1 + pi beta^2/24) atanh(2 alpha - 1).
        let beta = 1.5;
        for i in 0..=45 {
            let theta = PI / 4.0 * f64::from(i) / 45.0;
            for j in 1..100 {
                let alpha = f64::from(j) / 100.0;
                let r = recon(alpha, theta, beta);
                let d = (1.0 + PI * beta * beta / 24.0).sqrt() * (2.0 * alpha - 1.0).atanh();
                assert!(r.iface, "alpha {alpha} is an interface cell");
                assert!((r.bhat - beta).abs() <= 1e-15 * beta, "bhat {} at theta {theta}", r.bhat);
                assert!((r.d - d).abs() <= 1e-15 * d.abs(), "D {} against {d}", r.d);
            }
        }
        // (b) a face P does not vary over.
        for alpha in [0.02, 0.3, 0.5, 0.9] {
            let r = recon(alpha, 0.0, beta);
            let x_f = DVec3::new(0.5, 0.0, 0.0);
            let q = twin::face_average(&r, alpha, DVec3::ZERO, x_f, DVec3::ZERO, [0.0, t, t, 0.0, 0.0, 0.0]);
            let want = 0.5 * (1.0 + (r.bhat * 0.5 + r.d).tanh());
            assert!((q - want).abs() <= 1e-15, "q {q} against {want}");
        }
        // (c) the closure against the cell average of H itself.
        let gl = gauss_legendre(64);
        assert!((gl.iter().map(|p| p.1).sum::<f64>() - 1.0).abs() < 1e-13, "the quadrature rule");
        for (beta, bar) in [(1.5, 6e-3), (1.0, 3e-3)] {
            let mut worst = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..46 {
                let theta = PI / 4.0 * f64::from(i) / 45.0;
                for j in 1..100 {
                    let alpha = f64::from(j) / 100.0;
                    let r = recon(alpha, theta, beta);
                    let mut mean = 0.0;
                    for &(x, wx) in &gl {
                        for &(y, wy) in &gl {
                            mean += wx * wy * 0.5 * (1.0 + (r.bhat * (r.n.x * x + r.n.y * y) + r.d).tanh());
                        }
                    }
                    let e = (mean - alpha).abs();
                    if e > worst.0 {
                        worst = (e, theta, alpha);
                    }
                }
            }
            println!(
                "[20.13] L-T3 (c) beta {beta}: the closure is within {:.4e} of the cell average (theta {:.4}, alpha {:.2}; \
                 bar {bar:e})",
                worst.0, worst.1, worst.2
            );
            assert!(worst.0 <= bar, "beta {beta}: {worst:?} > {bar}");
        }
    }
}
