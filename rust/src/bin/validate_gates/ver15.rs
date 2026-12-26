// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! Gate VER-15 (docs/19 4.3): the VOF verification, four classical cases run
//! live at the harness level of docs/19 7-1 on the existing `ofgpu::vof`
//! library. Zalesak's slotted disc (one revolution) and Rider & Kothe's
//! reversed single vortex drive `Vof::solve_alpha` with a prescribed
//! stream-function flux; the damped capillary wave (Popinet's La 3000 case)
//! and the static drop run full `Vof::step`s. REDUCED: three meshes per case.
//! The gate values are the known-zero-limit orders log2(E(N_mid)/E(N_fine))
//! of the E1 shape errors and of the capillary wave's RMS amplitude error
//! against Prosperetti's (1981) closed form, evaluated live in double with
//! Weideman's Faddeeva approximation and Durand-Kerner roots; the static drop
//! is held to section 11's standing tolerances. A miss is registered through
//! the docs/19 4.1 registry and the run goes on.
//!
//! [`check_ver15_variant`] runs the same four cases, rows and bands with
//! opt-in options of the alpha step switched on ([`VOF10`]: SPEC-LIT 20.13's
//! THINC), under a gate and into a result document of its own; [`DEFAULT`] is
//! the VER-15 of docs/19.
//!
//! Written from:
//!   S. T. Zalesak, *J. Comput. Phys.* 31 (1979) 335-362, DOI
//!     `10.1016/0021-9991(79)90051-2` - the slotted disc and FCT
//!   W. J. Rider, D. B. Kothe, *J. Comput. Phys.* 141 (1998) 112-152, DOI
//!     `10.1006/jcph.1998.5906` - the reversed vortex and the E1 norm
//!   A. Prosperetti, *Phys. Fluids* 24 (1981) 1217-1223, DOI
//!     `10.1063/1.863522` - the closed form of the damped capillary wave
//!   S. Popinet, *J. Comput. Phys.* 228 (2009) 5838-5866, DOI
//!     `10.1016/j.jcp.2009.04.042` - the capillary-wave setup (La 3000), the
//!     RMS norm, and the static-droplet La 12000
//!   J. U. Brackbill, D. B. Kothe, C. Zemach, *J. Comput. Phys.* 100 (1992)
//!     335-354, DOI `10.1016/0021-9991(92)90240-Y` - CSF and the capillary
//!     time-step limit
//!   M. M. Francois et al., *J. Comput. Phys.* 213 (2006) 141-173, DOI
//!     `10.1016/j.jcp.2005.08.004` - the static drop and balanced force
//!   S. J. Cummins, M. M. Francois, D. B. Kothe, *Comput. Struct.* 83 (2005)
//!     425-434, DOI `10.1016/j.compstruc.2004.08.017` - the non-convergence
//!     of VOF curvature
//!   B. Lafaurie et al., *J. Comput. Phys.* 113 (1994) 134-147, DOI
//!     `10.1006/jcph.1994.1123` - the spurious-current Ca scale
//!   S. S. Deshpande, L. Anumolu, M. F. Trujillo, *Comput. Sci. Discov.* 5
//!     (2012) 014016, DOI `10.1088/1749-4699/5/1/014016` - algebraic-VOF
//!     behaviour on these tests
//!   J. A. C. Weideman, *SIAM J. Numer. Anal.* 31 (1994) 1497-1518, DOI
//!     `10.1137/0731077` - the Faddeeva approximation
//!   I. O. Kerner, *Numer. Math.* 8 (1966) 290-294, DOI `10.1007/BF02162564`
//!     - simultaneous root iteration
//!   P. J. Roache, *J. Fluids Eng.* 124 (2002) 4-10, DOI `10.1115/1.1436090`
//!     - the known-zero-limit order (docs/17 A137)
//!   docs/19 4.1, 4.3 (the case), 7-1 (the harness level), 8 (the result
//!     format)
//!
//! No GPL-licensed source was consulted.

use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use ofgpu::blockgen::{build_mesh, raw_mesh, BlockSpec, GradedAxis};
use ofgpu::error::IoContext;
use ofgpu::field::BcKind;
use ofgpu::fv::{DivScheme, SnGradScheme};
use ofgpu::io::case::{LinearSolverKind, Preconditioner, SolverControls};
use ofgpu::mesh::PatchKind;
use ofgpu::vof::{Vof, VofControls, VofProperties};
use ofgpu::vof_thinc::{ThincControls, ThincGeometry, ThincSurface};
use ofgpu::vv::Level;
use ofgpu::{vv, Error, Gpu, GpuMesh, HostMesh, Label, Result, Scalar, Vec3};

use super::ver01::{
    band_distance, parse_exact, Chart, Document, Engine, EngineEntry, Engines, Metric, Series,
};
use crate::{Checks, GateReport, How, Uncertainty, Verdict};

/// The gate's name: `validate.rs` opens the scope with this constant and
/// [`check_ver15`] reports under it, so the two cannot drift apart.
pub(crate) const GATE: &str =
    "docs/19 4.3 Gate VER-15 VOF verification: Zalesak and Rider-Kothe shape-error orders, the \
     damped capillary wave against Prosperetti (1981), the static drop's Laplace jump and \
     spurious currents";

/// The gate of [`VOF10`].
pub(crate) const GATE_VOF10: &str = "docs/20 W5 Gate VER-15-VOF10: VER-15's four cases with \
     T20-VOF-10's opt-in options on (default off)";

/// The options of the alpha step a run switches on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OptionSet {
    pub thinc: Option<ThincControls>,
}

impl OptionSet {
    pub(crate) const NONE: Self = Self { thinc: None };

    /// `label: scheme`, for the notes and the engine reason.
    fn describe(&self, label: &str) -> String {
        let scheme = self.thinc.map_or_else(|| "no option".to_string(), |t| t.scheme_text());
        format!("{label} = {scheme}")
    }

    /// Switch the options on, on a solver whose mesh came from `spec`.
    fn enable(&self, gpu: &Gpu, vof: &mut Vof<'_>, spec: &BlockSpec, hm: &HostMesh) -> Result<()> {
        if let Some(t) = self.thinc {
            vof.enable_thinc(gpu, &ThincGeometry::new(&raw_mesh(spec)?, hm)?, t)?;
        }
        Ok(())
    }
}

/// A named configuration; the default's name is empty.
type Config = (&'static str, OptionSet);

/// A VER-15 measurement: the default section, or an opt-in option section.
pub(crate) struct Variant {
    /// The document's `section` and its file stem under docs/vv/results and
    /// docs/vv/formulas.
    pub id: &'static str,
    pub gate: &'static str,
    /// The advection series, each both cases on all three meshes.
    pub advection: &'static [Config],
    /// The capillary wave's and the static drop's configuration.
    pub full_step: Config,
}

/// VER-15 as docs/19 4.3 has it.
pub(crate) const DEFAULT: Variant = Variant {
    id: "VER-15",
    gate: GATE,
    advection: &[("", OptionSet::NONE)],
    full_step: ("", OptionSet::NONE),
};

const THINC: OptionSet =
    OptionSet { thinc: Some(ThincControls { beta: ThincControls::DEFAULT_BETA, surface: ThincSurface::Linear }) };
const THINCQQ: OptionSet =
    OptionSet { thinc: Some(ThincControls { beta: ThincControls::DEFAULT_BETA, surface: ThincSurface::Quadratic }) };

/// VER-15 with SPEC-LIT 20.13's THINC: both surfaces in the advection cases,
/// the linear one in the full steps.
pub(crate) const VOF10: Variant = Variant {
    id: "VER-15-VOF10",
    gate: GATE_VOF10,
    advection: &[("THINC", THINC), ("THINCQQ", THINCQQ)],
    full_step: ("THINC", THINC),
};

impl Variant {
    /// What stands before the case in a row's name.
    fn prefix(&self, label: &str) -> String {
        tagged(self.id, label)
    }

    /// The result file.
    fn results_path(&self) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/vv/results").join(format!("{}.json", self.id))
    }

    /// Every configuration in a line, `None` when there is none to name.
    fn configurations(&self) -> Option<String> {
        if self.advection.iter().all(|a| a.1 == OptionSet::NONE) && self.full_step.1 == OptionSet::NONE {
            return None;
        }
        let adv: Vec<String> = self.advection.iter().map(|(l, o)| o.describe(l)).collect();
        let (l, o) = self.full_step;
        Some(format!(
            "Zalesak and Rider-Kothe with {}; capillary wave and static drop with {}",
            adv.join(" and "),
            o.describe(l)
        ))
    }
}

/// `what` with a configuration's label after it.
fn tagged(what: &str, label: &str) -> String {
    if label.is_empty() {
        what.to_string()
    } else {
        format!("{what} {label}")
    }
}

/// What the gate's rows are held against (docs/20 3 decision 4 = docs/17
/// A137 for the orders, section 11's standing tolerances for the drop).
const AGAINST: &str = "the formal first order of algebraic VOF advection and of CSF (Zalesak \
     1979, Rider & Kothe 1998, Brackbill 1992), the known-zero-limit orders \
     log2(E(N_mid)/E(N_fine)) within [0.7, 1.5]; Prosperetti's 1981 closed form for the \
     capillary wave; and section 11's standing tolerances for the static drop: \
     |dp/(sigma/R) - 1| <= 0.10, Ca <= 1e-2, no acceleration beyond 5 %";

/// The uncertainty line when the three-level study of the first missed
/// quantity does not close.
const STUDY_NOT_CLOSED: &str = "three meshes per case were run, but the docs/19 94 study of the \
     first missed quantity did not close (non-monotone, non-finite or a stopped run)";

/// The cost ladder of the brief's section 6, chosen once by the f64 wall
/// time of rung 0: 0 is the full REDUCED set; 1 halves the capillary wave to
/// t omega0 = 12.5; 2 also halves the static drop to t = 0.25.
const RUNG: usize = 0;

/// The sub-samples per cell side of the initial fractions.
const SUB: usize = 64;

/// Zalesak meshes, cells per side, coarse to fine.
const ZALESAK_N: [usize; 3] = [50, 100, 200];
/// Rider-Kothe meshes, coarse to fine.
const RK_N: [usize; 3] = [64, 128, 256];
/// The Rider-Kothe period.
const RK_T: f64 = 8.0;
/// Capillary-wave meshes, cells per wavelength, coarse to fine.
const CW_N: [usize; 3] = [16, 32, 64];
/// Static-drop meshes, cells per side, coarse to fine.
const DROP_N: [usize; 3] = [16, 32, 64];

/// The capillary wave: Laplace number, initial amplitude (lambda = 1).
const CW_LA: f64 = 3000.0;
const CW_A0: f64 = 0.01;
/// The capillary wave's sample count at rung 0 (t omega0 = 25).
const CW_SAMPLES: usize = 250;

/// The static drop: radius, Laplace number on D = 2R, end time at rung 0.
const DROP_R: f64 = 0.25;
const DROP_LA: f64 = 12000.0;
const DROP_T_END: f64 = 0.5;
/// The drop's history length.
const DROP_HIST: usize = 100;

/// The zero-limit order band of every gated order: p_f = 1.
const P_F: f64 = 1.0;

/// The rung's capillary samples and drop end time.
fn rung_cw_samples() -> usize {
    if RUNG >= 1 { CW_SAMPLES / 2 } else { CW_SAMPLES }
}
fn rung_drop_t_end() -> f64 {
    if RUNG >= 2 { 0.5 * DROP_T_END } else { DROP_T_END }
}

// ==========================================================================
//  Complex arithmetic and the closed form (f64 in both builds)
// ==========================================================================

/// A minimal complex number: what the closed form needs, nothing more.
#[derive(Clone, Copy, Debug, PartialEq)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    const ZERO: C64 = C64 { re: 0.0, im: 0.0 };
    const ONE: C64 = C64 { re: 1.0, im: 0.0 };
    const I: C64 = C64 { re: 0.0, im: 1.0 };

    fn new(re: f64, im: f64) -> Self {
        C64 { re, im }
    }
    fn real(re: f64) -> Self {
        C64 { re, im: 0.0 }
    }
    fn add(self, o: C64) -> C64 {
        C64::new(self.re + o.re, self.im + o.im)
    }
    fn sub(self, o: C64) -> C64 {
        C64::new(self.re - o.re, self.im - o.im)
    }
    fn mul(self, o: C64) -> C64 {
        C64::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    fn div(self, o: C64) -> C64 {
        let d = o.re * o.re + o.im * o.im;
        C64::new((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d)
    }
    fn neg(self) -> C64 {
        C64::new(-self.re, -self.im)
    }
    fn scale(self, s: f64) -> C64 {
        C64::new(self.re * s, self.im * s)
    }
    fn exp(self) -> C64 {
        let e = self.re.exp();
        C64::new(e * self.im.cos(), e * self.im.sin())
    }
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

/// Weideman (1994), N = 32: the Horner list `[a_N, ..., a_1]` and `L`,
/// built once (the brief's 4.1, steps 1-5).
fn weideman() -> &'static (Vec<f64>, f64) {
    static W: OnceLock<(Vec<f64>, f64)> = OnceLock::new();
    W.get_or_init(|| {
        let n = 32usize;
        let m = 2 * n;
        let l = (n as f64 / 2f64.sqrt()).sqrt();
        // F[0] <-> k = -M, then k = -M+1 ..= M-1.
        let mut f = vec![0.0f64; 2 * m];
        for (idx, k) in (-(m as i64) + 1..m as i64).enumerate() {
            let theta = k as f64 * PI / m as f64;
            let t = l * (0.5 * theta).tan();
            f[idx + 1] = (-t * t).exp() * (l * l + t * t);
        }
        let g: Vec<f64> = (0..2 * m).map(|j| f[(j + m) % (2 * m)]).collect();
        let mut list = Vec::with_capacity(n);
        for mm in (1..=n).rev() {
            let mut s = C64::ZERO;
            for (j, &gj) in g.iter().enumerate() {
                let ang = -2.0 * PI * (mm * j) as f64 / (2 * m) as f64;
                s = s.add(C64::new(ang.cos(), ang.sin()).scale(gj));
            }
            list.push(s.re / (2 * m) as f64);
        }
        (list, l)
    })
}

/// Faddeeva w(z) = exp(-z^2) erfc(-i z), Weideman (1994) with N = 32.
fn faddeeva_w(z: C64) -> C64 {
    if z.im < 0.0 {
        return z.mul(z).neg().exp().scale(2.0).sub(faddeeva_w(z.neg()));
    }
    let (list, l) = weideman();
    let iz = C64::I.mul(z);
    let den = C64::real(*l).sub(iz);
    let zz = C64::real(*l).add(iz).div(den);
    let mut p = C64::ZERO;
    for &a in list {
        p = p.mul(zz).add(C64::real(a));
    }
    p.scale(2.0).div(den.mul(den)).add(C64::real(1.0 / PI.sqrt()).div(den))
}

/// The monic quartic z^4 + c[0] z^3 + c[1] z^2 + c[2] z + c[3] at z.
fn quartic_at(c: &[f64; 4], z: C64) -> C64 {
    let mut s = C64::ONE;
    for &ci in c {
        s = s.mul(z).add(C64::real(ci));
    }
    s
}

/// Its derivative 4 z^3 + 3 c[0] z^2 + 2 c[1] z + c[2].
fn quartic_slope(c: &[f64; 4], z: C64) -> C64 {
    let mut s = C64::real(4.0);
    for (p, &ci) in c[..3].iter().enumerate() {
        s = s.mul(z).add(C64::real(ci * (3 - p) as f64));
    }
    s
}

/// The four roots of the monic quartic z^4 + c[0] z^3 + c[1] z^2 + c[2] z +
/// c[3]: Durand-Kerner (Kerner 1966) from (0.4 + 0.9i)^k, every root updated
/// from the previous iterate, until max |dz|/|z| <= 1e-15 or 500 iterations,
/// then 3 Newton steps per root. Err if any root is not finite.
fn quartic_roots(c: [f64; 4]) -> Result<[C64; 4]> {
    let seed = C64::new(0.4, 0.9);
    let mut z = [C64::ONE, seed, seed.mul(seed), seed.mul(seed).mul(seed)];
    for _ in 0..500 {
        let mut next = z;
        let mut worst = 0.0f64;
        for i in 0..4 {
            let mut den = C64::ONE;
            for j in 0..4 {
                if j != i {
                    den = den.mul(z[i].sub(z[j]));
                }
            }
            let d = quartic_at(&c, z[i]).div(den);
            next[i] = z[i].sub(d);
            worst = worst.max(d.abs() / z[i].abs().max(1e-300));
        }
        z = next;
        if worst <= 1e-15 {
            break;
        }
    }
    for _ in 0..3 {
        for zi in &mut z {
            *zi = zi.sub(quartic_at(&c, *zi).div(quartic_slope(&c, *zi)));
        }
    }
    if z.iter().any(|zi| !zi.is_finite()) {
        return Err(Error::Config(format!(
            "VER-15: the Prosperetti quartic {c:?} gave a non-finite root {z:?}"
        )));
    }
    Ok(z)
}

/// Prosperetti (1981), equal kinematic viscosities, g = 0, a0 = 1, as
/// written in Popinet 2009.
struct Prosperetti {
    rho1: f64,
    rho2: f64,
    sigma: f64,
    nu: f64,
    k: f64,
}

impl Prosperetti {
    /// sqrt(sigma k^3 / (rho1 + rho2)).
    fn omega0(&self) -> f64 {
        (self.sigma * self.k.powi(3) / (self.rho1 + self.rho2)).sqrt()
    }

    /// a(t)/a0 and |Im| of the summed complex value (the D row's guard).
    fn amplitude_with_residual(&self, t: f64) -> Result<(f64, f64)> {
        let beta = self.rho1 * self.rho2 / (self.rho1 + self.rho2).powi(2);
        let w02 = self.sigma * self.k.powi(3) / (self.rho1 + self.rho2);
        let eps = self.nu * self.k * self.k;
        let se = eps.sqrt();
        let c = [
            -4.0 * beta * se,
            2.0 * (1.0 - 6.0 * beta) * se * se,
            4.0 * (1.0 - 3.0 * beta) * se * se * se,
            (1.0 - 4.0 * beta) * eps * eps + w02,
        ];
        let z = quartic_roots(c)?;
        // erfc(x) = exp(-x^2) Re w(ix), x = sqrt(eps t) >= 0.
        let x = (eps * t).sqrt();
        let erfc = (-x * x).exp() * faddeeva_w(C64::new(0.0, x)).re;
        let a0 = 4.0 * (1.0 - 4.0 * beta) * eps * eps / (8.0 * (1.0 - 4.0 * beta) * eps * eps + w02);
        let mut tot = C64::real(a0 * erfc);
        let decay = (-eps * t).exp();
        for i in 0..4 {
            let mut zi_prod = C64::ONE;
            for j in 0..4 {
                if j != i {
                    zi_prod = zi_prod.mul(z[j].sub(z[i]));
                }
            }
            let coef = z[i].scale(w02).div(zi_prod.mul(z[i].mul(z[i]).sub(C64::real(eps))));
            let w = faddeeva_w(C64::I.mul(z[i]).scale(t.sqrt()));
            tot = tot.add(coef.mul(w).scale(decay));
        }
        Ok((tot.re, tot.im.abs()))
    }

    /// a(t)/a0.
    fn amplitude(&self, t: f64) -> Result<f64> {
        Ok(self.amplitude_with_residual(t)?.0)
    }
}

// ==========================================================================
//  Geometry and initial fields (f64, from hm.geom64())
// ==========================================================================

/// A cell's lattice index along one axis from its f64 centroid coordinate.
fn lattice(c: f64, lo: f64, h: f64) -> usize {
    ((c - lo) / h - 0.5).round() as usize
}

/// The stream-function flux of the brief's 2.2 on a uniform 2-D block of
/// `n` cells per unit length: per non-empty face the end points
/// cf -/+ (L/2) t snapped to the lattice, phi_f = dz (psi(P_a) - psi(P_b)),
/// so both faces at a corner read psi at the bitwise-same point and every
/// cell's net flux is zero to round-off. Empty faces carry 0.
fn stream_flux(
    hm: &HostMesh,
    n: usize,
    dz: f64,
    psi: impl Fn(f64, f64) -> f64,
) -> (Vec<f64>, Vec<f64>) {
    let g = hm.geom64();
    let nf = n as f64;
    let snap = |v: f64| (v * nf).round() / nf;
    let face = |sf: ofgpu::DVec3, cf: ofgpu::DVec3| -> f64 {
        let mag = (sf.x * sf.x + sf.y * sf.y + sf.z * sf.z).sqrt();
        let (nx, ny) = (sf.x / mag, sf.y / mag);
        let (tx, ty) = (-ny, nx);
        let half = 0.5 * mag / dz;
        let pa = (snap(cf.x - half * tx), snap(cf.y - half * ty));
        let pb = (snap(cf.x + half * tx), snap(cf.y + half * ty));
        dz * (psi(pa.0, pa.1) - psi(pb.0, pb.1))
    };
    let f: Vec<f64> = (0..hm.n_internal_faces).map(|i| face(g.sf[i], g.cf[i])).collect();
    let bf: Vec<f64> = (0..hm.n_boundary_faces)
        .map(|i| {
            if hm.b_kind[i] == PatchKind::Empty as Label {
                0.0
            } else {
                face(g.b_sf[i], g.b_cf[i])
            }
        })
        .collect();
    (f, bf)
}

/// max_c |sum_f phi_f| / max_f |phi_f|, owner +, neighbour -, boundary +.
fn solenoidal_defect(hm: &HostMesh, f: &[f64], bf: &[f64]) -> f64 {
    let mut d = vec![0.0f64; hm.n_cells];
    for (i, &v) in f.iter().enumerate() {
        d[hm.owner[i] as usize] += v;
        d[hm.neighbour[i] as usize] -= v;
    }
    for (i, &v) in bf.iter().enumerate() {
        d[hm.b_face_cells[i] as usize] += v;
    }
    let num = d.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
    let den = f.iter().chain(bf).fold(0.0f64, |a, &v| a.max(v.abs()));
    num / den
}

/// The exact-by-subsampling cell fraction on the unit square of `n` cells
/// per side: 64 x 64 sub-cell midpoints per cell overlapping `bbox =
/// [x_lo, x_hi, y_lo, y_hi]`, alpha = count/4096; every other cell is 0.
fn initial_fraction(
    hm: &HostMesh,
    n: usize,
    inside: impl Fn(f64, f64) -> bool,
    bbox: [f64; 4],
) -> Vec<f64> {
    let g = hm.geom64();
    let h = 1.0 / n as f64;
    let s = h / 64.0;
    (0..hm.n_cells)
        .map(|c| {
            let i = lattice(g.c[c].x, 0.0, h);
            let j = lattice(g.c[c].y, 0.0, h);
            let (x0, x1) = (i as f64 * h, (i + 1) as f64 * h);
            let (y0, y1) = (j as f64 * h, (j + 1) as f64 * h);
            if !(x1 > bbox[0] && x0 < bbox[1] && y1 > bbox[2] && y0 < bbox[3]) {
                return 0.0;
            }
            let mut count = 0usize;
            for b in 0..SUB {
                let y = (j as f64) * h + ((b as f64) + 0.5) * s;
                for a in 0..SUB {
                    let x = (i as f64) * h + ((a as f64) + 0.5) * s;
                    if inside(x, y) {
                        count += 1;
                    }
                }
            }
            count as f64 / 4096.0
        })
        .collect()
}

/// The slotted disc of the brief's F6, spelled exactly.
fn slotted_disc(x: f64, y: f64) -> bool {
    let dx = x - 0.5;
    let dy = y - 0.75;
    dx * dx + dy * dy <= 0.15 * 0.15 && !(dx.abs() < 0.025 && y < 0.85)
}

/// The Rider-Kothe circle: the disc without the slot.
fn rk_circle(x: f64, y: f64) -> bool {
    let dx = x - 0.5;
    let dy = y - 0.75;
    dx * dx + dy * dy <= 0.15 * 0.15
}

/// The static drop.
fn drop_disc(x: f64, y: f64) -> bool {
    let dx = x - 0.5;
    let dy = y - 0.5;
    dx * dx + dy * dy <= 0.25 * 0.25
}

/// E1 = sum_c |alpha_c - alpha0_c| * cell_area, Rider & Kothe's area L1.
fn shape_error(alpha: &[f64], alpha0: &[f64], cell_area: f64) -> f64 {
    let s: f64 = alpha.iter().zip(alpha0).map(|(&a, &b)| (a - b).abs()).sum();
    s * cell_area
}

/// The capillary wave's exact initial fraction on [0, 1/2] x [-1, 1] at `n`
/// cells per wavelength: phase 1 below eta(x) = a0 cos(kx), from the
/// antiderivative I_i = a0 (sin(k x1) - sin(k x0))/k of each column.
fn capillary_initial_fraction(hm: &HostMesh, n: usize, a0: f64) -> Vec<f64> {
    let g = hm.geom64();
    let h = 1.0 / n as f64;
    let k = 2.0 * PI;
    (0..hm.n_cells)
        .map(|c| {
            let i = lattice(g.c[c].x, 0.0, h);
            let j = lattice(g.c[c].y, -1.0, h);
            let (x0, x1) = (i as f64 * h, (i + 1) as f64 * h);
            let ii = a0 * ((k * x1).sin() - (k * x0).sin()) / k;
            if j == n {
                ii.max(0.0) / (h * h)
            } else if j + 1 == n {
                1.0 - (-ii).max(0.0) / (h * h)
            } else if j < n {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

/// The column heights eta_i = h sum_j alpha_ij - lambda, i = 0..n/2, summed
/// in cell order.
fn column_heights(hm: &HostMesh, n: usize, alpha: &[f64]) -> Vec<f64> {
    let g = hm.geom64();
    let h = 1.0 / n as f64;
    let mut col = vec![0.0f64; n / 2];
    for (c, &a) in alpha.iter().enumerate().take(hm.n_cells) {
        col[lattice(g.c[c].x, 0.0, h)] += a;
    }
    col.iter().map(|&s| h * s - 1.0).collect()
}

/// The cell average of cos(q k x) over column i of width h = 1/n.
fn cell_cos(n: usize, i: usize, q: f64) -> f64 {
    let h = 1.0 / n as f64;
    let kq = q * 2.0 * PI;
    ((kq * (i + 1) as f64 * h).sin() - (kq * i as f64 * h).sin()) / (kq * h)
}

/// The projection a = sum m_i eta_i / sum m_i^2 on the cell averages m_i of
/// cos kx: blind to a constant level and to the harmonics cos(n k x), n >= 2,
/// on the mirrored half period.
fn mode_amplitude(n: usize, eta: &[f64]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (i, &e) in eta.iter().enumerate() {
        let m = cell_cos(n, i, 1.0);
        num += m * e;
        den += m * m;
    }
    num / den
}

/// The partial jump mean(p, r_c <= R/2) - mean(p, r_c >= 3R/2), r_c the f64
/// centroid distance from `centre`.
fn partial_jump(hm: &HostMesh, p: &[f64], centre: [f64; 2], r: f64) -> f64 {
    let g = hm.geom64();
    let (mut si, mut ni, mut so, mut no) = (0.0f64, 0usize, 0.0f64, 0usize);
    for (c, &v) in p.iter().enumerate().take(hm.n_cells) {
        let rc = (g.c[c].x - centre[0]).hypot(g.c[c].y - centre[1]);
        if rc <= 0.5 * r {
            si += v;
            ni += 1;
        } else if rc >= 1.5 * r {
            so += v;
            no += 1;
        }
    }
    si / ni as f64 - so / no as f64
}

/// The running-maximum growth of the brief's 2.5 on a 100-sample history:
/// r1 = M(1/2)/M(1/4), r2 = M(1)/M(1/2), growth = max(r2 - r1, 0)/r1.
fn growth(history: &[f64]) -> f64 {
    let n = history.len();
    let m = |upto: usize| history[..upto].iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v));
    let (m4, m2, m1) = (m(n / 4), m(n / 2), m(n));
    let r1 = m2 / m4;
    let r2 = m1 / m2;
    (r2 - r1).max(0.0) / r1
}

/// Ca = mu max_{s > n/2} h_s / sigma, the second half of the history.
fn ca_second_half(history: &[f64], mu: f64, sigma: f64) -> f64 {
    let n = history.len();
    let mx = history[n / 2..].iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v));
    mu * mx / sigma
}

/// The known-zero-limit order log2(e_mid/e_fine) (docs/17 A137), `None` if
/// either error is not finite and strictly positive.
fn known_zero_order(e_mid: f64, e_fine: f64) -> Option<f64> {
    if e_mid.is_finite() && e_fine.is_finite() && e_mid > 0.0 && e_fine > 0.0 {
        Some((e_mid / e_fine).log2())
    } else {
        None
    }
}

/// `vv::observed_order` (Celik) on three levels given coarse to fine.
fn celik(n: &[usize; 3], v: &[f64; 3]) -> Option<f64> {
    vv::observed_order(&levels(n, v)).ok().and_then(|t| t.p).map(f64::from)
}

/// The three levels as `vv` takes them, finest first, h = 1/N.
fn levels(n: &[usize; 3], v: &[f64; 3]) -> [Level; 3] {
    std::array::from_fn(|l| Level {
        h: (1.0 / n[2 - l] as f64) as Scalar,
        value: v[2 - l] as Scalar,
    })
}

/// An order or a value for a note: three decimals, or n/a.
fn opt(p: Option<f64>) -> String {
    p.map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}"))
}

// ==========================================================================
//  The runs
// ==========================================================================

/// One advection run (Zalesak or Rider-Kothe) on one mesh. A stopped run
/// carries NaN in every measured quantity.
#[derive(Clone)]
struct AdvRun {
    n: usize,
    /// E1 at the end against the uploaded alpha0, and E1/A0.
    e1: f64,
    e1_rel: f64,
    /// alpha_bounds after the last call.
    lo: f64,
    hi: f64,
    /// The row's value: |V1 - V0 + out|/V0 for Zalesak (the balance with
    /// the boundary outflow), |V1 - V0|/V0 for Rider-Kothe.
    dvol: f64,
    /// (V1 - V0)/V0, the inventory change.
    inventory: f64,
    /// out/V0, the alpha volume that left through the boundary (Zalesak;
    /// 0 for Rider-Kothe, whose flux vanishes there).
    outflow: f64,
    /// The solenoidal defect of the uploaded flux.
    defect: f64,
    /// The largest sub-cycle count a call took.
    n_sub: i64,
}

/// One capillary-wave run on one mesh.
#[derive(Clone)]
struct CapRun {
    n: usize,
    /// Steps per sample, total steps, the step.
    m: usize,
    steps: usize,
    dt: f64,
    /// a_0/a0 at s = 0.
    a_init: f64,
    /// The RMS amplitude error over the samples, relative to a0.
    rms: f64,
    /// t_s omega0 and a_s/a0, s = 0..=S.
    t: Vec<f64>,
    a: Vec<f64>,
    /// The worst alpha excursion outside [0, 1] over the samples.
    excursion: f64,
    dvol: f64,
}

/// One static-drop run on one mesh.
#[derive(Clone)]
struct DropRun {
    n: usize,
    steps: usize,
    dt: f64,
    /// dp/(sigma/R) from the partial means, and section 11's alpha-split one.
    jump: f64,
    jump11: f64,
    ca: f64,
    growth: f64,
    /// The history's times and Ca(t) = mu h_s/sigma.
    t: Vec<f64>,
    ca_t: Vec<f64>,
    excursion: f64,
    dvol: f64,
}

/// Everything the document needs from one engine's run.
struct Ver15Runs {
    /// The Zalesak and the Rider-Kothe runs of each of the variant's
    /// advection series.
    advection: Vec<[Vec<AdvRun>; 2]>,
    cap: Vec<CapRun>,
    drop: Vec<DropRun>,
    /// The closed form at the nominal sample times s dt_s: t omega0 and
    /// a_ex/a0.
    exact_t: Vec<f64>,
    exact_a: Vec<f64>,
    /// This engine's notes, unprefixed.
    notes: Vec<String>,
}

/// Which advection case a run is.
#[derive(Clone, Copy, PartialEq)]
enum Adv {
    Zalesak,
    RiderKothe,
}

impl Adv {
    fn name(self) -> &'static str {
        match self {
            Adv::Zalesak => "Zalesak",
            Adv::RiderKothe => "Rider-Kothe",
        }
    }
}

/// A uniform 2-D block: [x0, x1] x [y0, y1] at `nx` x `ny` cells, one cell
/// of depth `h` deep, with the given six patch types.
fn block(x: [f64; 3], y: [f64; 3], h: f64, types: [&str; 6]) -> BlockSpec {
    let axis = |a: [f64; 3]| GradedAxis {
        lo: a[0] as Scalar,
        hi: a[1] as Scalar,
        n: a[2] as usize,
        expansion: 1.0,
        two_sided: false,
    };
    BlockSpec {
        x: axis(x),
        y: axis(y),
        z: GradedAxis { lo: 0.0, hi: h as Scalar, n: 1, expansion: 1.0, two_sided: false },
        patch_name: ["left", "right", "bottom", "top", "front", "back"].map(String::from),
        patch_type: types.map(String::from),
        windows: Vec::new(),
        cyclic: Vec::new(),
    }
}

/// f64 -> Scalar, once, at upload.
fn narrow(v: &[f64]) -> Vec<Scalar> {
    v.iter().map(|&x| x as Scalar).collect()
}

/// Scalar -> f64.
fn widen(v: &[Scalar]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

/// One advection run: the unit square at `n` cells per side, the
/// subsampled shape, the stream-function flux through `solve_alpha` for one
/// revolution (Zalesak) or to t = T with the flux reversed by
/// cos(pi t/T) at each step's midpoint (Rider-Kothe). A `solve_alpha` error
/// stops the run in either build: its quantities become NaN and a note and a
/// detail line say so.
fn run_advection(
    gpu: &Gpu,
    case: Adv,
    n: usize,
    (label, opts): Config,
    notes: &mut Vec<String>,
    missed: &mut Vec<String>,
) -> Result<AdvRun> {
    let h = 1.0 / n as f64;
    let nf = n as f64;
    let spec = block([0.0, 1.0, nf], [0.0, 1.0, nf], h, ["patch", "patch", "patch", "patch", "empty", "empty"]);
    let hm = build_mesh(&spec)?;
    let gm = GpuMesh::upload(gpu, &hm)?;
    let props = VofProperties {
        rho1: 1.0,
        rho2: 1.0,
        mu1: 0.0,
        mu2: 0.0,
        sigma: 0.0,
        g: Vec3::ZERO,
        c_alpha: 1.0,
    };
    let ctrl = VofControls {
        max_alpha_co: 0.5,
        n_limiter_iters: 3,
        report_continuity: false,
        ..VofControls::default()
    };
    let mut vof = Vof::new(gpu, &hm, &gm, props, ctrl)?;
    opts.enable(gpu, &mut vof, &spec, &hm)?;

    let bbox = [0.35, 0.65, 0.6, 0.9];
    let alpha0 = match case {
        Adv::Zalesak => initial_fraction(&hm, n, slotted_disc, bbox),
        Adv::RiderKothe => initial_fraction(&hm, n, rk_circle, bbox),
    };
    let a0_up = narrow(&alpha0);
    let alpha0 = widen(&a0_up);
    gpu.write(&mut vof.alpha_mut().f, &a0_up)?;
    crate::vof_scalar_bcs(gpu, vof.alpha_mut(), &hm, &[None; 6])?;

    // The flux, from the f64 geometry at the mesh's own depth.
    let dz = f64::from(h as Scalar);
    let (f, bf) = match case {
        Adv::Zalesak => stream_flux(&hm, n, dz, |x, y| {
            0.5 * ((x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5))
        }),
        Adv::RiderKothe => stream_flux(&hm, n, dz, |x, y| {
            let (sx, sy) = ((PI * x).sin(), (PI * y).sin());
            sx * sx * sy * sy / PI
        }),
    };
    let (f_up, bf_up) = (narrow(&f), narrow(&bf));
    let defect = solenoidal_defect(&hm, &widen(&f_up), &widen(&bf_up));
    gpu.write(&mut vof.phi_mut().f, &f_up)?;
    gpu.write(&mut vof.phi_mut().bf, &bf_up)?;
    vof.initialise(gpu)?;

    let area = h * h;
    let a_ref: f64 = alpha0.iter().sum::<f64>() * area;
    let v0 = f64::from(vof.phase_volume(gpu)?);
    let (steps, t_end) = match case {
        Adv::Zalesak => (20 * n, 2.0 * PI),
        Adv::RiderKothe => (40 * n, RK_T),
    };
    let dt_s = (t_end / steps as f64) as Scalar;
    let dt = f64::from(dt_s);
    let mut n_sub = 0i64;
    let mut stopped: Option<String> = None;
    // Zalesak's rotation crosses every side of the unit square, so the
    // inventory is not conserved by itself: the applied alpha flux on the
    // boundary faces (solve_alpha's sub-cycle-weighted alpha_phi) is summed
    // into the outflow, in f64, after every call.
    let is_empty: Vec<bool> =
        (0..hm.n_boundary_faces).map(|i| hm.b_kind[i] == PatchKind::Empty as Label).collect();
    let mut out = 0.0f64;
    for k in 0..steps {
        if case == Adv::RiderKothe {
            let s = (PI * (k as f64 + 0.5) * dt / RK_T).cos();
            let fs: Vec<Scalar> = f.iter().map(|&v| (v * s) as Scalar).collect();
            let bs: Vec<Scalar> = bf.iter().map(|&v| (v * s) as Scalar).collect();
            gpu.write(&mut vof.phi_mut().f, &fs)?;
            gpu.write(&mut vof.phi_mut().bf, &bs)?;
        }
        match vof.solve_alpha(gpu, dt_s) {
            Ok((ns, _)) => {
                n_sub = n_sub.max(i64::from(ns));
                if case == Adv::Zalesak {
                    let abf = gpu.download(&vof.alpha_phi().bf)?;
                    let s: f64 = abf
                        .iter()
                        .zip(&is_empty)
                        .filter(|(_, &e)| !e)
                        .map(|(&v, _)| f64::from(v))
                        .sum();
                    out += dt * s;
                }
            }
            Err(e) => {
                stopped = Some(format!("{} N={n}: stopped at step {}: {e}", tagged(case.name(), label), k + 1));
                break;
            }
        }
    }
    if let Some(s) = stopped {
        missed.push(format!("MISSED: {s}"));
        notes.push(s);
        let nan = f64::NAN;
        return Ok(AdvRun {
            n, e1: nan, e1_rel: nan, lo: nan, hi: nan, dvol: nan, inventory: nan, outflow: nan,
            defect, n_sub,
        });
    }
    let alpha = widen(&gpu.download(&vof.alpha().f)?);
    let (lo, hi) = vof.alpha_bounds(gpu)?;
    let v1 = f64::from(vof.phase_volume(gpu)?);
    let e1 = shape_error(&alpha, &alpha0, area);
    Ok(AdvRun {
        n,
        e1,
        e1_rel: e1 / a_ref,
        lo: f64::from(lo),
        hi: f64::from(hi),
        dvol: ((v1 - v0 + out) / v0).abs(),
        inventory: (v1 - v0) / v0,
        outflow: out / v0,
        defect,
        n_sub,
    })
}

/// The linear-solver controls of the full-step cases (the brief's 2.1):
/// p_rgh PCG + DIC, U PBiCGStab + Diagonal, absolute tolerances only.
fn full_step_controls(dt: Scalar) -> VofControls {
    let single = cfg!(feature = "single");
    VofControls {
        delta_t: dt,
        max_alpha_co: 0.5,
        n_correctors: 2,
        n_non_orth_correctors: 0,
        momentum_predictor: true,
        div_scheme: DivScheme::Central,
        sn_grad: SnGradScheme::Uncorrected,
        adjust_time_step: false,
        report_continuity: false,
        p_solver: SolverControls {
            solver: LinearSolverKind::PCG,
            precon: Preconditioner::Dic,
            tolerance: if single { 1.0e-6 } else { 1.0e-9 },
            rel_tol: 0.0,
            max_iter: 2000,
            ..SolverControls::default()
        },
        u_solver: SolverControls {
            tolerance: if single { 1.0e-6 } else { 1.0e-10 },
            rel_tol: 0.0,
            max_iter: 200,
            ..SolverControls::default()
        },
        ..VofControls::default()
    }
}

/// The capillary wave's velocity: symmetry-plane faces `Symmetry` (fr 0,
/// ref 0, what field_setup writes for one), walls no-slip, empty faces
/// empty.
fn mirror_velocity(gpu: &Gpu, vof: &mut Vof<'_>, hm: &HostMesh) -> Result<()> {
    let nbf = hm.n_boundary_faces;
    let mut kind = vec![BcKind::FixedValue as Label; nbf];
    let mut fr = vec![1.0 as Scalar; nbf];
    for i in 0..nbf {
        match hm.patches[hm.b_patch[i] as usize].kind {
            PatchKind::Symmetry => {
                kind[i] = BcKind::Symmetry as Label;
                fr[i] = 0.0;
            }
            PatchKind::Empty => {
                kind[i] = BcKind::Empty as Label;
                fr[i] = 0.0;
            }
            _ => {}
        }
    }
    let u = vof.u_mut();
    gpu.write(&mut u.bc_kind, &kind)?;
    gpu.write(&mut u.fr, &fr)?;
    gpu.write(&mut u.ref_value, &vec![Vec3::ZERO; nbf])?;
    gpu.write(&mut u.ref_grad, &vec![Vec3::ZERO; nbf])
}

/// Counts the unconverged solves of a full step into `(p, u)`.
fn count_unconverged(perf: &ofgpu::vof::VofPerformance, tally: &mut (usize, usize)) {
    if !perf.p_rgh.converged {
        tally.0 += 1;
    }
    tally.1 += perf.u.iter().filter(|s| !s.converged).count();
}

/// The note and detail line of a run with unconverged solves.
fn note_unconverged(
    what: &str,
    tally: (usize, usize),
    steps: usize,
    notes: &mut Vec<String>,
    missed: &mut Vec<String>,
) {
    if tally.0 + tally.1 > 0 {
        let line = format!(
            "UNCONVERGED: {what}: {} of {steps} p_rgh solves, {} of {} U solves",
            tally.0,
            tally.1,
            3 * steps
        );
        missed.push(format!("MISSED: {line}"));
        notes.push(line);
    }
}

/// The worst excursion of an alpha field outside [0, 1].
fn excursion(alpha: &[f64]) -> f64 {
    alpha.iter().fold(0.0f64, |a, &v| a.max(-v).max(v - 1.0))
}

/// The capillary wave's properties: Popinet's La = 3000 case, lambda = 1.
fn capillary_case() -> Prosperetti {
    Prosperetti { rho1: 1.0, rho2: 1.0, sigma: 1.0, nu: (1.0 / CW_LA).sqrt(), k: 2.0 * PI }
}

/// Brackbill's capillary step limit 0.5 sqrt(rho h^3/(2 pi sigma)), rho =
/// sigma = 1.
fn brackbill_dt(h: f64) -> f64 {
    0.5 * (h * h * h / (2.0 * PI)).sqrt()
}

/// The capillary wave's half wavelength [0, 1/2] x [-1, 1] at `n` cells per
/// wavelength: mirror planes left and right, walls top and bottom.
fn capillary_spec(n: usize) -> BlockSpec {
    block(
        [0.0, 0.5, (n / 2) as f64],
        [-1.0, 1.0, (2 * n) as f64],
        1.0 / n as f64,
        ["symmetryPlane", "symmetryPlane", "wall", "wall", "empty", "empty"],
    )
}

/// One capillary-wave run: the half wavelength [0, 1/2] x [-1, 1] with
/// mirror planes at x = 0 and 1/2, `n` cells per wavelength, `samples`
/// samples of `m` steps each; the amplitude projected on cos kx at every
/// sample and compared with a0 Prosperetti(t) at the host clock.
fn run_capillary(
    gpu: &Gpu,
    n: usize,
    samples: usize,
    pr: &Prosperetti,
    (label, opts): Config,
    notes: &mut Vec<String>,
    missed: &mut Vec<String>,
) -> Result<CapRun> {
    let h = 1.0 / n as f64;
    let spec = capillary_spec(n);
    let hm = build_mesh(&spec)?;
    // y = 0 and x = lambda/4 must be cell faces.
    let g = hm.geom64();
    let on = |a: f64, b: f64| (a - b).abs() <= 1e-9 * h;
    let y0_face = (0..hm.n_internal_faces).any(|i| on(g.cf[i].y, 0.0) && g.sf[i].y.abs() > 0.0);
    let xq_face = (0..hm.n_internal_faces).any(|i| on(g.cf[i].x, 0.25) && g.sf[i].x.abs() > 0.0);
    if n % 4 != 0 || !y0_face || !xq_face {
        return Err(Error::Config(format!(
            "VER-15: the capillary mesh N = {n} does not put a face at y = 0 ({y0_face}) and \
             at x = 1/4 ({xq_face})"
        )));
    }
    let gm = GpuMesh::upload(gpu, &hm)?;
    let mu = pr.nu as Scalar;
    let props = VofProperties {
        rho1: 1.0,
        rho2: 1.0,
        mu1: mu,
        mu2: mu,
        sigma: 1.0,
        g: Vec3::ZERO,
        c_alpha: 1.0,
    };
    let w0 = pr.omega0();
    let dt_sample = (25.0 / w0) / CW_SAMPLES as f64;
    let m = (dt_sample / brackbill_dt(h)).ceil() as usize;
    let dt_s = (dt_sample / m as f64) as Scalar;
    let dt = f64::from(dt_s);
    let mut vof = Vof::new(gpu, &hm, &gm, props, full_step_controls(dt_s))?;
    opts.enable(gpu, &mut vof, &spec, &hm)?;

    let alpha0 = narrow(&capillary_initial_fraction(&hm, n, CW_A0));
    gpu.write(&mut vof.alpha_mut().f, &alpha0)?;
    crate::vof_scalar_bcs(gpu, vof.alpha_mut(), &hm, &[None; 6])?;
    crate::vof_scalar_bcs(gpu, vof.p_rgh_mut(), &hm, &[None; 6])?;
    mirror_velocity(gpu, &mut vof, &hm)?;
    vof.initialise(gpu)?;
    if !vof.pressure_is_pinned() {
        return Err(Error::Config("VER-15: the capillary wave's p_rgh is not pinned".into()));
    }

    let name = format!("{} N={n}", tagged("capillary wave", label));
    let amp = |alpha: &[f64]| mode_amplitude(n, &column_heights(&hm, n, alpha)) / CW_A0;
    let a_first = widen(&gpu.download(&vof.alpha().f)?);
    let v0 = f64::from(vof.phase_volume(gpu)?);
    let mut t = vec![0.0f64];
    let mut a = vec![amp(&a_first)];
    let mut exc = excursion(&a_first);
    let mut clock = 0.0f64;
    let mut tally = (0usize, 0usize);
    let mut stopped: Option<String> = None;
    'outer: for s in 1..=samples {
        for j in 0..m {
            match vof.step(gpu, dt_s) {
                Ok(perf) => count_unconverged(&perf, &mut tally),
                Err(e) => {
                    let k = (s - 1) * m + j + 1;
                    stopped = Some(format!("{name}: stopped at step {k}: {e}"));
                    break 'outer;
                }
            }
            clock += dt;
        }
        let al = widen(&gpu.download(&vof.alpha().f)?);
        exc = exc.max(excursion(&al));
        t.push(clock);
        a.push(amp(&al));
    }
    let steps = samples * m;
    note_unconverged(&name, tally, steps, notes, missed);
    let nan = f64::NAN;
    if let Some(line) = stopped {
        missed.push(format!("MISSED: {line}"));
        notes.push(line);
        let a_init = a[0];
        let t = t.iter().map(|&x| x * w0).collect();
        return Ok(CapRun { n, m, steps, dt, a_init, rms: nan, t, a, excursion: nan, dvol: nan });
    }
    let v1 = f64::from(vof.phase_volume(gpu)?);
    // Popinet's RMS amplitude error over 0 < t omega0 <= 25, relative to a0.
    let mut ssq = 0.0f64;
    for s in 1..=samples {
        let ex = pr.amplitude(t[s])?;
        ssq += (a[s] - ex) * (a[s] - ex);
    }
    Ok(CapRun {
        n,
        m,
        steps,
        dt,
        a_init: a[0],
        rms: (ssq / samples as f64).sqrt(),
        t: t.iter().map(|&x| x * w0).collect(),
        a,
        excursion: exc,
        dvol: ((v1 - v0) / v0).abs(),
    })
}

/// The static drop's viscosity: La = sigma rho D/mu^2 = 12000, D = 2R.
fn drop_mu() -> f64 {
    (2.0 * DROP_R / DROP_LA).sqrt()
}

/// One static-drop run: the unit square at `n` cells per side, walls all
/// round, the subsampled drop R = 0.25 at the centre, `t_end` in steps of
/// at most Brackbill's limit, a multiple of 100; max |U| after every step,
/// 100 of them kept as the history.
fn run_drop(
    gpu: &Gpu,
    n: usize,
    t_end: f64,
    (label, opts): Config,
    notes: &mut Vec<String>,
    missed: &mut Vec<String>,
) -> Result<DropRun> {
    let h = 1.0 / n as f64;
    let nf = n as f64;
    let spec = block([0.0, 1.0, nf], [0.0, 1.0, nf], h, ["wall", "wall", "wall", "wall", "empty", "empty"]);
    let hm = build_mesh(&spec)?;
    let gm = GpuMesh::upload(gpu, &hm)?;
    let mu = drop_mu();
    let props = VofProperties {
        rho1: 1.0,
        rho2: 1.0,
        mu1: mu as Scalar,
        mu2: mu as Scalar,
        sigma: 1.0,
        g: Vec3::ZERO,
        c_alpha: 1.0,
    };
    let steps = DROP_HIST * (t_end / (DROP_HIST as f64 * brackbill_dt(h))).ceil() as usize;
    let dt_s = (t_end / steps as f64) as Scalar;
    let dt = f64::from(dt_s);
    let mut vof = Vof::new(gpu, &hm, &gm, props, full_step_controls(dt_s))?;
    opts.enable(gpu, &mut vof, &spec, &hm)?;
    let alpha0 = narrow(&initial_fraction(&hm, n, drop_disc, [0.25, 0.75, 0.25, 0.75]));
    gpu.write(&mut vof.alpha_mut().f, &alpha0)?;
    crate::vof_scalar_bcs(gpu, vof.alpha_mut(), &hm, &[None; 6])?;
    crate::vof_sealed_velocity(gpu, vof.u_mut(), &hm)?;
    crate::vof_scalar_bcs(gpu, vof.p_rgh_mut(), &hm, &[None; 6])?;
    vof.initialise(gpu)?;

    let v0 = f64::from(vof.phase_volume(gpu)?);
    let every = steps / DROP_HIST;
    let name = format!("{} N={n}", tagged("static drop", label));
    let (mut t, mut hist) = (Vec::with_capacity(DROP_HIST), Vec::with_capacity(DROP_HIST));
    let mut clock = 0.0f64;
    let mut tally = (0usize, 0usize);
    let mut stopped: Option<String> = None;
    for k in 1..=steps {
        match vof.step(gpu, dt_s) {
            Ok(perf) => count_unconverged(&perf, &mut tally),
            Err(e) => {
                stopped = Some(format!("{name}: stopped at step {k}: {e}"));
                break;
            }
        }
        clock += dt;
        let u = gpu.download(&vof.u().f)?;
        let umax = u.iter().take(hm.n_cells).fold(0.0f64, |a, v| {
            let (x, y, z) = (f64::from(v.x), f64::from(v.y), f64::from(v.z));
            a.max((x * x + y * y + z * z).sqrt())
        });
        if k % every == 0 {
            t.push(clock);
            hist.push(umax);
        }
    }
    note_unconverged(&name, tally, steps, notes, missed);
    let ca_t: Vec<f64> = hist.iter().map(|&u| mu * u).collect();
    let nan = f64::NAN;
    if let Some(line) = stopped {
        missed.push(format!("MISSED: {line}"));
        notes.push(line);
        return Ok(DropRun {
            n, steps, dt, jump: nan, jump11: nan, ca: nan, growth: nan, t, ca_t,
            excursion: nan, dvol: nan,
        });
    }
    let v1 = f64::from(vof.phase_volume(gpu)?);
    let p = widen(&gpu.download(&vof.p_rgh().f)?);
    let al = widen(&gpu.download(&vof.alpha().f)?);
    let exact = 1.0 / DROP_R;
    let jump = partial_jump(&hm, &p, [0.5, 0.5], DROP_R) / exact;
    // Section 11's split: alpha > 0.99 against alpha < 0.01.
    let (mut si, mut ni, mut so, mut no) = (0.0f64, 0usize, 0.0f64, 0usize);
    for (c, &a) in al.iter().enumerate().take(hm.n_cells) {
        if a > 0.99 {
            si += p[c];
            ni += 1;
        } else if a < 0.01 {
            so += p[c];
            no += 1;
        }
    }
    let jump11 = (si / ni as f64 - so / no as f64) / exact;
    Ok(DropRun {
        n,
        steps,
        dt,
        jump,
        jump11,
        ca: ca_second_half(&hist, mu, 1.0),
        growth: growth(&hist),
        t,
        ca_t,
        excursion: excursion(&al),
        dvol: ((v1 - v0) / v0).abs(),
    })
}

// ==========================================================================
//  The gate
// ==========================================================================

/// The precision class of a row.
#[derive(Clone, Copy)]
enum Class {
    /// `check_roundoff`: tol32 under single.
    R,
    /// `check_p`: the same tolerance in both builds.
    P,
}

/// The section's row bookkeeping: the detail lines, the row counts, and the
/// three levels of the first missed quantity that has them.
#[derive(Default)]
struct Tally {
    missed: Vec<String>,
    rows: usize,
    failed: usize,
    first_levels: Option<[Level; 3]>,
}

/// One row: taken through the class's method, and when it fails, a note
/// without the verdict word, a detail line, and the quantity's levels kept
/// for the study if it is the first missed one that has them.
#[allow(clippy::too_many_arguments)]
fn row(
    c: &mut Checks,
    t: &mut Tally,
    notes: &mut Vec<String>,
    class: Class,
    what: &str,
    v: f64,
    tol: f64,
    lv: Option<[Level; 3]>,
    shown: Option<String>,
) {
    let before = c.failures;
    match class {
        Class::R => c.check_roundoff(what, v as Scalar, tol),
        Class::P => c.check_p(what, v as Scalar, tol as Scalar),
    }
    t.rows += 1;
    if c.failures > before {
        t.failed += 1;
        let m = shown.unwrap_or_else(|| format!("{v:.4e}"));
        let line = format!("out of band: {what}: measured {m}");
        c.note(&line);
        notes.push(line);
        t.missed.push(format!("MISSED: {what}: measured {m}"));
        if t.first_levels.is_none() {
            t.first_levels = lv;
        }
    }
}

/// The order row of an advection case and its notes; `prefix` opens the row
/// names, `label` is the series' configuration.
fn advection_rows(
    c: &mut Checks,
    t: &mut Tally,
    notes: &mut Vec<String>,
    (prefix, label): (&str, &str),
    case: Adv,
    runs: &[AdvRun],
) {
    let (name, noted) = (case.name(), tagged(case.name(), label));
    let nn: [usize; 3] = std::array::from_fn(|l| runs[l].n);
    let volume_row = match case {
        Adv::Zalesak => {
            "phase volume balanced over one revolution (inventory change + boundary outflow)"
        }
        Adv::RiderKothe => "phase volume conserved over the reversed vortex",
    };
    let pick = |f: &dyn Fn(&AdvRun) -> f64| -> [f64; 3] { std::array::from_fn(|l| f(&runs[l])) };
    let lo = pick(&|r| (-r.lo).max(0.0));
    let hi = pick(&|r| (r.hi - 1.0).max(0.0));
    let e1 = pick(&|r| r.e1);
    for (l, r) in runs.iter().enumerate() {
        let n = r.n;
        notes.push(format!(
            "{noted} N={n}: E1 {:.4e}, E1/A0 {:.4e}, alpha in [{:.3e}, 1 + {:.3e}], inventory change \
             (V1 - V0)/V0 {:.4e}, boundary outflow/V0 {:.4e}, balance residual {:.3e}, largest n_sub {}",
            r.e1, r.e1_rel, r.lo, r.hi - 1.0, r.inventory, r.outflow, r.dvol, r.n_sub
        ));
        c.note(notes.last().map_or("", |s| s.as_str()));
        let nan_lo = if r.lo.is_nan() { f64::NAN } else { lo[l] };
        let nan_hi = if r.hi.is_nan() { f64::NAN } else { hi[l] };
        row(c, t, notes, Class::R, &format!("{prefix} {name} N={n}: min(alpha) >= 0"), nan_lo, 1e-12, None, None);
        row(c, t, notes, Class::R, &format!("{prefix} {name} N={n}: max(alpha) <= 1"), nan_hi, 1e-12, None, None);
        row(
            c, t, notes, Class::R,
            &format!("{prefix} {name} N={n}: {volume_row}"),
            r.dvol, 1e-9, None, None,
        );
    }
    let defect = runs.iter().fold(0.0f64, |a, r| a.max(r.defect));
    row(c, t, notes, Class::R, &format!("{prefix} {name}: the stream-function flux is solenoidal"), defect, 1e-12, None, None);
    let p = known_zero_order(e1[1], e1[2]);
    notes.push(format!(
        "{noted} orders: log2(E1({})/E1({})) {}, log2(E1({})/E1({})) {}, Celik {}",
        nn[0], nn[1], opt(known_zero_order(e1[0], e1[1])), nn[1], nn[2], opt(p), opt(celik(&nn, &e1))
    ));
    c.note(notes.last().map_or("", |s| s.as_str()));
    let what = format!("{prefix} {name}: order of E1, log2(E1({})/E1({})), within [0.7, 1.5]", nn[1], nn[2]);
    row(c, t, notes, Class::P, &what, band_distance(p, P_F), 0.0, Some(levels(&nn, &e1)), Some(opt(p)));
}

/// The capillary wave's rows and notes under `prefix` and `label`; `guard` is (|a(0) - 1|, max |Im|)
/// of the closed form over the finest run's sample times.
fn capillary_rows(
    c: &mut Checks,
    t: &mut Tally,
    notes: &mut Vec<String>,
    (prefix, label): (&str, &str),
    runs: &[CapRun],
    guard: (f64, f64),
) {
    let noted = tagged("capillary wave", label);
    let what = &format!("{prefix} Prosperetti closed form: a(0)/a0 = 1 and the imaginary parts vanish");
    let before = c.failures;
    c.require(what, guard.0 <= 1e-13 && guard.1 <= 1e-12);
    t.rows += 1;
    if c.failures > before {
        t.failed += 1;
        let m = format!("|a(0)/a0 - 1| {:.3e}, max |Im| {:.3e}", guard.0, guard.1);
        c.note(&format!("out of band: {what}: measured {m}"));
        t.missed.push(format!("MISSED: {what}: measured {m}"));
    }
    notes.push(format!(
        "Prosperetti closed form: |a(0)/a0 - 1| {:.3e}, max |Im| over the finest run's samples {:.3e}",
        guard.0, guard.1
    ));
    let nn: [usize; 3] = std::array::from_fn(|l| runs[l].n);
    let e: [f64; 3] = std::array::from_fn(|l| runs[l].rms);
    for r in runs {
        let n = r.n;
        notes.push(format!(
            "{noted} N={n}: {} steps of dt {:.6e} ({} per sample), RMS error {:.4e}, \
             a(0)/a0 - 1 = {:.3e}, worst alpha excursion {:.3e}, volume change {:.3e}",
            r.steps, r.dt, r.m, r.rms, r.a_init - 1.0, r.excursion, r.dvol
        ));
        c.note(notes.last().map_or("", |s| s.as_str()));
        row(
            c, t, notes, Class::R,
            &format!("{prefix} capillary wave N={n}: the projected initial amplitude equals a0"),
            (r.a_init - 1.0).abs(), 1e-12, None, None,
        );
        row(
            c, t, notes, Class::R,
            &format!("{prefix} capillary wave N={n}: phase volume conserved"),
            r.dvol, 1e-12, None, None,
        );
    }
    let p = known_zero_order(e[1], e[2]);
    notes.push(format!(
        "{noted} orders: log2(E(16)/E(32)) {}, log2(E(32)/E(64)) {}, Celik {}",
        opt(known_zero_order(e[0], e[1])), opt(p), opt(celik(&nn, &e))
    ));
    c.note(notes.last().map_or("", |s| s.as_str()));
    row(
        c, t, notes, Class::P,
        &format!(
            "{prefix} capillary wave: order of the RMS amplitude error, log2(E(32)/E(64)), within [0.7, 1.5]"
        ),
        band_distance(p, P_F), 0.0, Some(levels(&nn, &e)), Some(opt(p)),
    );
}

/// The static drop's rows and notes, and the recorded (not gated) orders.
fn drop_rows(
    c: &mut Checks,
    t: &mut Tally,
    notes: &mut Vec<String>,
    (prefix, label): (&str, &str),
    runs: &[DropRun],
) {
    let noted = tagged("static drop", label);
    let nn: [usize; 3] = std::array::from_fn(|l| runs[l].n);
    let je: [f64; 3] = std::array::from_fn(|l| (runs[l].jump - 1.0).abs());
    let ca: [f64; 3] = std::array::from_fn(|l| runs[l].ca);
    for (l, r) in runs.iter().enumerate() {
        let n = r.n;
        notes.push(format!(
            "{noted} N={n}: {} steps of dt {:.6e}, dp/(sigma/R) {:.4} (section 11's alpha split \
             {:.4}), Ca {:.4e}, growth {:.4}, worst alpha excursion {:.3e}, volume change {:.3e}",
            r.steps, r.dt, r.jump, r.jump11, r.ca, r.growth, r.excursion, r.dvol
        ));
        c.note(notes.last().map_or("", |s| s.as_str()));
        row(
            c, t, notes, Class::P,
            &format!("{prefix} static drop N={n}: Laplace jump |dp/(sigma/R) - 1|"),
            je[l], 0.10, Some(levels(&nn, &je)), None,
        );
        row(
            c, t, notes, Class::P,
            &format!("{prefix} static drop N={n}: spurious-current capillary number over the second half"),
            ca[l], 1e-2, Some(levels(&nn, &ca)), None,
        );
        row(
            c, t, notes, Class::P,
            &format!("{prefix} static drop N={n}: spurious currents do not accelerate"),
            r.growth, 0.05, None, None,
        );
        row(
            c, t, notes, Class::R,
            &format!("{prefix} static drop N={n}: phase volume conserved"),
            r.dvol, 1e-12, None, None,
        );
    }
    notes.push(format!(
        "{noted} recorded orders (not gated; VOF curvature is not expected to converge): jump \
         error log2 {} (Celik {}), Ca log2 {} (Celik {})",
        opt(known_zero_order(je[1], je[2])), opt(celik(&nn, &je)),
        opt(known_zero_order(ca[1], ca[2])), opt(celik(&nn, &ca))
    ));
    c.note(notes.last().map_or("", |s| s.as_str()));
}

/// The gate: four cases x three meshes, the rows, the result document, and
/// one registry verdict if anything missed. A miss, a stopped run or an
/// unconverged solve never returns Err; only a setup error does.
pub(crate) fn check_ver15(c: &mut Checks, gpu: &Gpu) -> Result<()> {
    check_ver15_variant(c, gpu, &DEFAULT)
}

/// [`check_ver15`] with `v`'s options on, under `v`'s gate and into `v`'s
/// document.
pub(crate) fn check_ver15_variant(c: &mut Checks, gpu: &Gpu, v: &Variant) -> Result<()> {
    let t0 = Instant::now();
    let mut notes: Vec<String> = Vec::new();
    let mut tally = Tally::default();
    let mut missed_runs: Vec<String> = Vec::new();
    notes.push(format!(
        "rung {RUNG}: capillary wave to t omega0 = {}, static drop to t = {}",
        rung_label_cw(),
        rung_label_drop()
    ));
    notes.extend(v.configurations().map(|t| format!("configurations: {t}")));
    for n in &notes {
        c.note(n);
    }

    let mut advection = Vec::new();
    for &(label, opts) in v.advection {
        let prefix = v.prefix(label);
        let mut series = |case: Adv, ns: [usize; 3]| -> Result<Vec<AdvRun>> {
            let mut runs = Vec::new();
            for n in ns {
                runs.push(run_advection(gpu, case, n, (label, opts), &mut notes, &mut missed_runs)?);
            }
            advection_rows(c, &mut tally, &mut notes, (&prefix, label), case, &runs);
            Ok(runs)
        };
        advection.push([series(Adv::Zalesak, ZALESAK_N)?, series(Adv::RiderKothe, RK_N)?]);
    }
    c.note(&format!("advection cases done at {:.1} s", t0.elapsed().as_secs_f64()));

    let pr = capillary_case();
    let samples = rung_cw_samples();
    let mut cap = Vec::new();
    for n in CW_N {
        cap.push(run_capillary(gpu, n, samples, &pr, v.full_step, &mut notes, &mut missed_runs)?);
    }
    // The D row's guard over the finest run's sample times (its host
    // clock); the chart's closed form on the nominal sample times s dt_s, a
    // pure f64 host quantity, so both engines write the same curve and the
    // one copy the document keeps does not depend on which engine ran last.
    let w0 = pr.omega0();
    let mut im_max = 0.0f64;
    for &tw in &cap[2].t {
        im_max = im_max.max(pr.amplitude_with_residual(tw / w0)?.1);
    }
    let guard = ((pr.amplitude(0.0)? - 1.0).abs(), im_max);
    let dt_sample = (25.0 / w0) / CW_SAMPLES as f64;
    let mut exact_t = Vec::with_capacity(samples + 1);
    let mut exact_a = Vec::with_capacity(samples + 1);
    for s in 0..=samples {
        let t = s as f64 * dt_sample;
        exact_t.push(t * w0);
        exact_a.push(pr.amplitude(t)?);
    }
    let prefix = v.prefix(v.full_step.0);
    let names = (prefix.as_str(), v.full_step.0);
    capillary_rows(c, &mut tally, &mut notes, names, &cap, guard);
    c.note(&format!("capillary wave done at {:.1} s", t0.elapsed().as_secs_f64()));

    let mut drops = Vec::new();
    for n in DROP_N {
        drops.push(run_drop(gpu, n, rung_drop_t_end(), v.full_step, &mut notes, &mut missed_runs)?);
    }
    drop_rows(c, &mut tally, &mut notes, names, &drops);
    notes.push(
        "bands: the orders are the known-zero-limit orders log2(E(N_mid)/E(N_fine)) of docs/20 3 \
         decision 4 (docs/17 A137, Roache 2002) within docs/19 4.1's [p_f - 0.3, p_f + 0.5] of the \
         formal first order of algebraic VOF advection and of CSF (Zalesak 1979, Rider & Kothe \
         1998, Brackbill 1992); the static drop's 0.10, 1e-2 and 5 % and the 1e-12/1e-9 bounds and \
         volume tolerances are section 11's standing rows and SPEC-LIT 145's full-step value"
            .to_string(),
    );

    let runs = Ver15Runs { advection, cap, drop: drops, exact_t, exact_a, notes };
    write_document(c, v, &runs)?;
    c.note(&format!("section wall time {:.1} s", t0.elapsed().as_secs_f64()));

    let mut detail = tally.missed;
    detail.extend(missed_runs);
    if !detail.is_empty() {
        let uncertainty = match tally.first_levels.map(|lv| vv::grid_study(&lv)) {
            Some(Ok(s)) => Uncertainty::Study(s),
            _ => Uncertainty::SingleMesh(STUDY_NOT_CLOSED),
        };
        c.report(GateReport {
            verdict: Verdict::Misses,
            how: How::Live,
            gate: v.gate,
            against: AGAINST,
            headline: format!(
                "{} of the {} {} rows leave their bands",
                tally.failed, tally.rows, v.id
            ),
            detail,
            uncertainty: Some(uncertainty),
        });
    }
    Ok(())
}

/// The rung's end points as the engine reason spells them.
fn rung_label_cw() -> &'static str {
    if RUNG >= 1 { "12.5" } else { "25" }
}
fn rung_label_drop() -> &'static str {
    if RUNG >= 2 { "0.25" } else { "0.5" }
}

// ==========================================================================
//  The result document (docs/19 8)
// ==========================================================================

/// A finite value, else `None` - a non-finite number never enters the
/// document.
fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// The largest of the values, NaN if any is NaN.
fn worst(vals: impl IntoIterator<Item = f64>) -> f64 {
    vals.into_iter().fold(0.0f64, |a, v| if a.is_nan() || v.is_nan() { f64::NAN } else { a.max(v) })
}

/// A series with every point whose x or y is not finite dropped, the pairs
/// kept aligned.
fn series(label: String, engine: &str, style: &str, x: &[f64], y: &[f64]) -> Series {
    let (xs, ys): (Vec<f64>, Vec<f64>) = x
        .iter()
        .zip(y)
        .filter(|(a, b)| a.is_finite() && b.is_finite())
        .map(|(&a, &b)| (a, b))
        .unzip();
    Series { label, engine: engine.to_string(), style: style.to_string(), x: xs, y: ys }
}

/// The metric rows of one engine: (label, value, expect), in the brief's
/// order, one per advection series where the variant has several.
fn metric_values(v: &Variant, runs: &Ver15Runs) -> Vec<(String, Option<f64>, f64)> {
    let e1 = |r: &[AdvRun]| -> [f64; 3] { std::array::from_fn(|l| r[l].e1) };
    let nn = |r: &[AdvRun]| -> [usize; 3] { std::array::from_fn(|l| r[l].n) };
    let ec: [f64; 3] = std::array::from_fn(|l| runs.cap[l].rms);
    let cn: [usize; 3] = std::array::from_fn(|l| runs.cap[l].n);
    let je: [f64; 3] = std::array::from_fn(|l| (runs.drop[l].jump - 1.0).abs());
    let ca: [f64; 3] = std::array::from_fn(|l| runs.drop[l].ca);
    let adv_exc = |r: &[AdvRun]| worst(r.iter().map(|a| worst([-a.lo, a.hi - 1.0])));
    let all_dv = worst(
        runs.advection.iter().flatten().flatten().map(|r| r.dvol)
            .chain(runs.cap.iter().map(|r| r.dvol))
            .chain(runs.drop.iter().map(|r| r.dvol)),
    );
    // (case with its configuration, runs), Zalesak then Rider-Kothe.
    let adv: Vec<[(String, &Vec<AdvRun>); 2]> = v
        .advection
        .iter()
        .zip(&runs.advection)
        .map(|((l, _), [z, r])| {
            [(tagged(Adv::Zalesak.name(), l), z), (tagged(Adv::RiderKothe.name(), l), r)]
        })
        .collect();
    let wave = tagged("capillary wave", v.full_step.0);
    let drop = tagged("static drop", v.full_step.0);

    let mut m: Vec<(String, Option<f64>, f64)> = Vec::new();
    for (name, r) in adv.iter().flatten() {
        let (n, e) = (nn(r), e1(r));
        m.push((format!("{name} order log2(E1({})/E1({}))", n[1], n[2]), known_zero_order(e[1], e[2]), 1.0));
    }
    m.push((format!("{wave} order log2(E(32)/E(64))"), known_zero_order(ec[1], ec[2]), 1.0));
    for (name, r) in adv.iter().flatten() {
        m.push((format!("{name} Celik order"), celik(&nn(r), &e1(r)), 1.0));
    }
    m.push((format!("{wave} Celik order"), celik(&cn, &ec), 1.0));
    for (name, r) in adv.iter().flatten() {
        m.push((format!("{name} E1/A0, N = {}", r[2].n), finite(r[2].e1_rel), 0.0));
    }
    for r in &runs.cap {
        m.push((format!("{wave} RMS error, N = {}", r.n), finite(r.rms), 0.0));
    }
    for (name, r) in adv.iter().flatten() {
        m.push((format!("{name} worst alpha excursion outside [0, 1]"), finite(adv_exc(r)), 0.0));
    }
    m.push((
        format!("{wave} worst alpha excursion outside [0, 1]"),
        finite(worst(runs.cap.iter().map(|r| r.excursion))),
        0.0,
    ));
    m.push((
        format!("{drop} worst alpha excursion outside [0, 1]"),
        finite(worst(runs.drop.iter().map(|r| r.excursion))),
        0.0,
    ));
    m.push(("worst relative phase-volume balance residual, all runs".into(), finite(all_dv), 0.0));
    for [(name, z), _] in &adv {
        m.push((format!("{name} boundary outflow / V0, N = {}", z[0].n), finite(z[0].outflow), 0.0));
    }
    for r in &runs.drop {
        m.push((format!("{drop} dp/(sigma/R), N = {}", r.n), finite(r.jump), 1.0));
    }
    for r in &runs.drop {
        m.push((format!("{drop} Ca, N = {}", r.n), finite(r.ca), 0.0));
    }
    for r in &runs.drop {
        m.push((format!("{drop} growth, N = {}", r.n), finite(r.growth), 0.0));
    }
    m.push((format!("{drop} jump-error order log2"), known_zero_order(je[1], je[2]), 0.0));
    m.push((format!("{drop} Ca order log2"), known_zero_order(ca[1], ca[2]), 0.0));
    m
}

/// The two engines' series in one list, f64 first: `mine` fresh, the other
/// engine's kept from the existing chart of the same title.
fn merge_series(prev: Option<&Document>, title: &str, engine: Engine, mine: Vec<Series>) -> Vec<Series> {
    let other = engine.other();
    let theirs: Vec<Series> = prev
        .and_then(|d| d.charts.iter().find(|ch| ch.title == title))
        .map(|ch| ch.series.iter().filter(|s| s.engine == other.key()).cloned().collect())
        .unwrap_or_default();
    let mut out = Vec::with_capacity(mine.len() + theirs.len());
    if other == Engine::F64 {
        out.extend(theirs);
        out.extend(mine);
    } else {
        out.extend(mine);
        out.extend(theirs);
    }
    out
}

/// The slope reference through the first point of `<base> (f64)`, else of
/// `<base> (single)`: same x, y = y0 (x/x0)^slope, dash, engine "ref".
/// Skipped when neither series has a point.
fn push_ref(series: &mut Vec<Series>, ref_label: &str, slope: f64, base: &str) {
    let want = |l: &str| format!("{base} ({l})");
    let src = series
        .iter()
        .find(|s| s.label == want("f64") && !s.x.is_empty())
        .or_else(|| series.iter().find(|s| s.label == want("single") && !s.x.is_empty()));
    let Some(s) = src else { return };
    let (x0, y0) = (s.x[0], s.y[0]);
    let r = Series {
        label: ref_label.to_string(),
        engine: "ref".to_string(),
        style: "dash".to_string(),
        x: s.x.clone(),
        y: s.x.iter().map(|&x| y0 * (x / x0).powf(slope)).collect(),
    };
    series.push(r);
}

/// A chart with the given axes.
fn chart(title: &str, x_label: &str, y_label: &str, logs: (bool, bool), caption: &str, series: Vec<Series>) -> Chart {
    Chart {
        title: title.to_string(),
        x_label: x_label.to_string(),
        y_label: y_label.to_string(),
        x_log: logs.0,
        y_log: logs.1,
        caption: caption.to_string(),
        series,
    }
}

/// The per-mesh h of three runs.
fn hs(n: &[usize]) -> Vec<f64> {
    n.iter().map(|&k| 1.0 / k as f64).collect()
}

/// The seven charts: `engine`'s series fresh, the other engine's kept.
fn build_charts(engine: Engine, v: &Variant, runs: &Ver15Runs, prev: Option<&Document>) -> Vec<Chart> {
    let (key, style) = (engine.key(), engine.style());
    let mut charts = Vec::new();
    for (which, (case, title, cap)) in [
        (
            Adv::Zalesak,
            "Zalesak slotted disc: shape error E1 after one revolution",
            "log-log E1 = sum |alpha - alpha0| h^2 after one revolution against h, with slope 1 \
             through the first point",
        ),
        (
            Adv::RiderKothe,
            "Rider-Kothe reversed vortex: shape error E1 at t = T = 8",
            "log-log E1 = sum |alpha - alpha0| h^2 at t = T = 8 against h, with slope 1 through the \
             first point",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mine: Vec<Series> = v
            .advection
            .iter()
            .zip(&runs.advection)
            .map(|((label, _), pair)| {
                let n: Vec<usize> = pair[which].iter().map(|r| r.n).collect();
                let e: Vec<f64> = pair[which].iter().map(|r| r.e1).collect();
                series(format!("{} ({key})", tagged(case.name(), label)), key, style, &hs(&n), &e)
            })
            .collect();
        let mut s = merge_series(prev, title, engine, mine);
        push_ref(&mut s, "slope 1", 1.0, &tagged(case.name(), v.advection[0].0));
        charts.push(chart(title, "h", "E1", (true, true), cap, s));
    }

    let title = "damped capillary wave: a/a0 against t omega0";
    let mine: Vec<Series> = runs
        .cap
        .iter()
        .map(|r| series(format!("{} ({key})", tagged(&format!("N = {}", r.n), v.full_step.0)), key, style, &r.t, &r.a))
        .collect();
    let mut s = vec![series("Prosperetti (1981)".into(), "exact", "line", &runs.exact_t, &runs.exact_a)];
    s.extend(merge_series(prev, title, engine, mine));
    charts.push(chart(
        title,
        "t omega0",
        "a/a0",
        (false, false),
        "the projected amplitude a/a0 at every sample against t omega0 per mesh, with Prosperetti's \
         closed form at the nominal sample times",
        s,
    ));

    let title = "damped capillary wave: RMS amplitude error against h";
    let n: Vec<usize> = runs.cap.iter().map(|r| r.n).collect();
    let e: Vec<f64> = runs.cap.iter().map(|r| r.rms).collect();
    let wave = tagged("capillary wave", v.full_step.0);
    let mine = vec![series(format!("{wave} ({key})"), key, style, &hs(&n), &e)];
    let mut s = merge_series(prev, title, engine, mine);
    push_ref(&mut s, "slope 1", 1.0, &wave);
    charts.push(chart(
        title,
        "h (1/cells per wavelength)",
        "RMS error of a/a0",
        (true, true),
        "log-log RMS amplitude error over 0 < t omega0 <= the rung's end against h, with slope 1 \
         through the first point",
        s,
    ));
    build_drop_charts(engine, v, runs, prev, &mut charts);
    charts
}

/// Charts 5-7, the static drop.
fn build_drop_charts(
    engine: Engine,
    v: &Variant,
    runs: &Ver15Runs,
    prev: Option<&Document>,
    charts: &mut Vec<Chart>,
) {
    let (key, style) = (engine.key(), engine.style());
    let drop = tagged("static drop", v.full_step.0);
    let n: Vec<usize> = runs.drop.iter().map(|r| r.n).collect();
    let h = hs(&n);

    let title = "static drop: Laplace jump dp/(sigma/R) against h";
    let j: Vec<f64> = runs.drop.iter().map(|r| r.jump).collect();
    let mut s = merge_series(prev, title, engine, vec![series(format!("{drop} ({key})"), key, style, &h, &j)]);
    s.push(series("exact".into(), "exact", "dash", &h, &[1.0; 3]));
    charts.push(chart(
        title,
        "h",
        "dp/(sigma/R)",
        (true, false),
        "the partial-mean jump dp/(sigma/R) at the end against h; the exact value is 1",
        s,
    ));

    let title = "static drop: spurious-current Ca against h";
    let ca: Vec<f64> = runs.drop.iter().map(|r| r.ca).collect();
    let s = merge_series(prev, title, engine, vec![series(format!("{drop} ({key})"), key, style, &h, &ca)]);
    charts.push(chart(
        title,
        "h",
        "Ca",
        (true, true),
        "log-log Ca = mu max|U|/sigma over the second half of the run against h",
        s,
    ));

    let title = "static drop: Ca(t) = mu max|U|/sigma";
    let mine: Vec<Series> = runs
        .drop
        .iter()
        .map(|r| series(format!("{} ({key})", tagged(&format!("N = {}", r.n), v.full_step.0)), key, style, &r.t, &r.ca_t))
        .collect();
    charts.push(chart(
        title,
        "t",
        "Ca",
        (false, true),
        "the spurious-current capillary number at the 100 history samples per mesh",
        merge_series(prev, title, engine, mine),
    ));
}

/// The engine reason of a run at the rung in force.
fn ran_reason(v: &Variant) -> String {
    let with = v.configurations().map(|t| format!("; {t}")).unwrap_or_default();
    format!(
        "ran: REDUCED rung {RUNG}; Zalesak N = 50/100/200, Rider-Kothe N = 64/128/256, capillary \
         wave N = 16/32/64 per wavelength to t omega0 = {}, static drop N = 16/32/64 to t = {}{with}",
        rung_label_cw(),
        rung_label_drop()
    )
}

/// The document, built whole: `engine`'s runs as the fresh half, the other
/// engine's parts kept from `existing` when it parses - read by
/// [`parse_exact`], so its numbers come back bit for bit - its engines
/// entry, its series, its metrics column matched by label and its prefixed
/// notes. The same inputs give byte-identical output.
fn build_document(engine: Engine, v: &Variant, runs: &Ver15Runs, existing: Option<&str>) -> Result<String> {
    let other = engine.other();
    let prev: Option<Document> = existing.and_then(parse_exact);

    let ran_entry = EngineEntry { label: engine.label().to_string(), comparable: true, reason: ran_reason(v) };
    let other_entry = prev
        .as_ref()
        .map(|d| match other {
            Engine::F64 => d.engines.f64_.clone(),
            Engine::Single => d.engines.single.clone(),
        })
        .unwrap_or_else(|| EngineEntry {
            label: other.label().to_string(),
            comparable: false,
            reason: format!("not run: run the {} section of ofgpu-validate built with this engine", v.id),
        });
    let engines = match engine {
        Engine::F64 => Engines { f64_: ran_entry, single: other_entry },
        Engine::Single => Engines { f64_: other_entry, single: ran_entry },
    };
    let charts = build_charts(engine, v, runs, prev.as_ref());

    let metrics: Vec<Metric> = metric_values(v, runs)
        .into_iter()
        .map(|(label, value, expect)| {
            let kept = prev.as_ref().and_then(|d| {
                d.metrics.iter().find(|m| m.label == label).and_then(|m| match other {
                    Engine::F64 => m.f64_,
                    Engine::Single => m.single,
                })
            });
            match engine {
                Engine::F64 => Metric { label, f64_: value, single: kept, expect },
                Engine::Single => Metric { label, f64_: kept, single: value, expect },
            }
        })
        .collect();

    let mine: Vec<String> = runs.notes.iter().map(|n| format!("{}: {n}", engine.key())).collect();
    let prefix = format!("{}: ", other.key());
    let theirs: Vec<String> = prev
        .as_ref()
        .map(|d| d.notes.iter().filter(|n| n.starts_with(&prefix)).cloned().collect())
        .unwrap_or_default();
    let notes = if other == Engine::F64 { [theirs, mine].concat() } else { [mine, theirs].concat() };

    let doc = Document { section: v.id.to_string(), engines, field: None, charts, metrics, notes };
    let mut text = serde_json::to_string_pretty(&doc).map_err(|e| {
        Error::Config(format!("{}: the result document does not serialise: {e}", v.id))
    })?;
    text.push('\n');
    Ok(text)
}

/// The result file, merged over whatever an earlier engine wrote.
fn write_document(c: &mut Checks, v: &Variant, runs: &Ver15Runs) -> Result<()> {
    let path = v.results_path();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).path(dir)?;
    }
    let existing = std::fs::read_to_string(&path).ok();
    if let Some(text) = &existing {
        if parse_exact(text).is_none() {
            c.note(&format!("the existing docs/vv/results/{}.json does not parse; starting fresh", v.id));
        }
    }
    let text = build_document(Engine::this(), v, runs, existing.as_deref())?;
    std::fs::write(&path, &text).path(&path)?;
    c.note(&format!("wrote docs/vv/results/{}.json", v.id));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(n: usize, ty: &str) -> HostMesh {
        let nf = n as f64;
        build_mesh(&block([0.0, 1.0, nf], [0.0, 1.0, nf], 1.0 / nf, [ty, ty, ty, ty, "empty", "empty"]))
            .expect("the mesh builds")
    }

    /// F1: Weideman's N = 32 against mpmath (40 digits).
    #[test]
    fn ver15_faddeeva_against_mpmath() {
        let cases = [
            ((0.0, 0.0), (1.0, 0.0)),
            ((1.0, 1.0), (0.30474420525691259246, 0.20821893820283162729)),
            ((0.0, 2.0), (0.25539567631050574387, 0.0)),
            ((-3.0, 0.5), (0.037126366054692344667, -0.19298375530036208839)),
            ((0.5, 6.0), (0.092176676457098191863, 0.0074826587378648864203)),
            ((3.0, -2.0), (-0.081339079928627360454, 0.12108616246299844894)),
            ((-1.5, -1.0), (-0.77911178423175669269, -0.31403409588864373626)),
            ((6.5, 0.1), (0.0013854766335428355443, 0.087842281840574339765)),
        ];
        for ((x, y), (re, im)) in cases {
            let w = faddeeva_w(C64::new(x, y));
            let err = C64::new(w.re - re, w.im - im).abs();
            assert!(err <= 1e-13, "w({x}+{y}i) = {w:?}, |error| {err:e}");
        }
    }

    /// F2: the Popinet quartic's coefficients and roots.
    #[test]
    fn ver15_quartic_roots_popinet() {
        let p = capillary_case();
        let beta = 0.25;
        let eps = p.nu * p.k * p.k;
        let se = eps.sqrt();
        let c = [
            -4.0 * beta * se,
            2.0 * (1.0 - 6.0 * beta) * se * se,
            4.0 * (1.0 - 3.0 * beta) * se * se * se,
            (1.0 - 4.0 * beta) * eps * eps + p.omega0() * p.omega0(),
        ];
        let want_c = [-0.84898409597423412, -0.72077399521718757131, 0.61192565873120093762, 124.0251067211992807];
        for (g, w) in c.iter().zip(want_c) {
            assert!((g - w).abs() <= 1e-12 * w.abs().max(1.0), "coefficient {g} against {w}");
        }
        let mut z = quartic_roots(c).expect("roots");
        z.sort_by(|a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)));
        let want = [
            C64::new(-2.1998394603677851, -2.3019210849094747),
            C64::new(-2.1998394603677851, 2.3019210849094747),
            C64::new(2.6243315083549024, -2.3122300584411906),
            C64::new(2.6243315083549024, 2.3122300584411906),
        ];
        for (g, w) in z.iter().zip(want) {
            assert!(g.sub(w).abs() <= 1e-12, "root {g:?} against {w:?}");
        }
    }

    /// F3: Popinet's case against mpmath.
    #[test]
    fn ver15_prosperetti_popinet_values() {
        let p = capillary_case();
        let w0 = p.omega0();
        assert!((w0 - 11.136655993663416).abs() <= 1e-12, "omega0 {w0}");
        let table = [
            (0.0, 1.0),
            (1.0, 0.60738357299695142589),
            (2.5, -0.48381998709698883955),
            (5.0, -0.14652216553586647516),
            (10.0, -0.33462145421742653957),
            (25.0, -0.057768793249308732386),
        ];
        for (tw, want) in table {
            let (a, im) = p.amplitude_with_residual(tw / w0).expect("amplitude");
            // t = 0 is held at the D row's 1e-13: Weideman's N = 32 gives
            // w(0) = 1 + 2.75e-14 (F1's own worst point), and a(0)/a0 =
            // A0 + sum coef_i w(0) carries it whole - the brief's 1e-14
            // here is below its own construction (the supervisor's double
            // pipeline gives 1.0000000000000275 too).
            let tol = if tw == 0.0 { 1e-13 } else { 1e-12 };
            assert!((a - want).abs() <= tol, "a/a0({tw}) = {a} against {want}");
            assert!(im <= 1e-12, "residual {im:e} at {tw}");
        }
    }

    /// F4: unequal densities against mpmath.
    #[test]
    fn ver15_prosperetti_unequal_densities() {
        let p = Prosperetti { rho1: 1000.0, rho2: 1.0, sigma: 1.0, nu: 0.02, k: 2.0 * PI };
        assert!((p.omega0() - 0.49779756029069406661).abs() <= 1e-12, "omega0 {}", p.omega0());
        for (t, want) in [
            (0.5, 0.97845085782178370228),
            (2.0, 0.81858322515635155329),
            (5.0, 0.49251091255070745132),
            (20.0, 0.027305630578144742066),
        ] {
            let a = p.amplitude(t).expect("amplitude");
            assert!((a - want).abs() <= 1e-12, "a/a0({t}) = {a} against {want}");
        }
    }

    /// F5: both stream-function fluxes are solenoidal; the rotation is
    /// exactly u(cf).sf; Rider-Kothe's walls carry nothing; empty faces 0.
    #[test]
    fn ver15_stream_flux_is_solenoidal() {
        let hm = unit(8, "patch");
        let g = hm.geom64();
        let dz = 1.0 / 8.0;
        let (f, bf) = stream_flux(&hm, 8, dz, |x, y| 0.5 * ((x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5)));
        assert!(solenoidal_defect(&hm, &f, &bf) <= 1e-15);
        let u = |p: ofgpu::DVec3, s: ofgpu::DVec3| -(p.y - 0.5) * s.x + (p.x - 0.5) * s.y;
        for i in 0..hm.n_internal_faces {
            assert!((f[i] - u(g.cf[i], g.sf[i])).abs() <= 1e-15, "internal face {i}");
        }
        for i in 0..hm.n_boundary_faces {
            if hm.b_kind[i] == PatchKind::Empty as Label {
                assert_eq!(bf[i], 0.0);
            } else {
                assert!((bf[i] - u(g.b_cf[i], g.b_sf[i])).abs() <= 1e-15, "boundary face {i}");
            }
        }
        let (f, bf) = stream_flux(&hm, 8, dz, |x, y| {
            let (sx, sy) = ((PI * x).sin(), (PI * y).sin());
            sx * sx * sy * sy / PI
        });
        assert!(solenoidal_defect(&hm, &f, &bf) <= 1e-15);
        let mx = f.iter().chain(&bf).fold(0.0f64, |a, &v| a.max(v.abs()));
        for i in 0..hm.n_boundary_faces {
            assert!(bf[i].abs() <= 1e-15 * mx, "wall face {i} carries {}", bf[i]);
            if hm.b_kind[i] == PatchKind::Empty as Label {
                assert_eq!(bf[i], 0.0);
            }
        }
    }

    /// F6: the exact sub-sample counts.
    #[test]
    fn ver15_initial_fraction_counts() {
        let zb = [0.35, 0.65, 0.6, 0.9];
        let db = [0.25, 0.75, 0.25, 0.75];
        type Shape = fn(f64, f64) -> bool;
        let cases: [(Shape, usize, [f64; 4], f64); 5] = [
            (slotted_disc, 16, zb, 60862.0),
            (slotted_disc, 50, zb, 596156.0),
            (rk_circle, 64, zb, 1185848.0),
            (drop_disc, 16, db, 205892.0),
            (drop_disc, 32, db, 823592.0),
        ];
        for (shape, n, bb, want) in cases {
            let hm = unit(n, "patch");
            let a = initial_fraction(&hm, n, shape, bb);
            let total: f64 = a.iter().map(|&v| v * 4096.0).sum();
            assert_eq!(total, want, "N = {n}");
            let g = hm.geom64();
            let h = 1.0 / n as f64;
            for (c, &v) in a.iter().enumerate() {
                assert!((0.0..=1.0).contains(&v));
                let (i, j) = (lattice(g.c[c].x, 0.0, h), lattice(g.c[c].y, 0.0, h));
                let (x0, y0) = (i as f64 * h, j as f64 * h);
                let (x1, y1) = ((i + 1) as f64 * h, (j + 1) as f64 * h);
                if !(x1 > bb[0] && x0 < bb[1] && y1 > bb[2] && y0 < bb[3]) {
                    assert_eq!(v, 0.0);
                }
            }
            if n == 50 {
                let area = want / (4096.0 * 2500.0);
                assert!((area - 0.05822070305889008).abs() <= 4e-5);
            }
        }
    }

    /// F7: the exact initial capillary profile projects to a0 and holds half
    /// the box.
    #[test]
    fn ver15_capillary_initial_profile() {
        for n in CW_N {
            let hm = build_mesh(&capillary_spec(n)).expect("mesh");
            let a = capillary_initial_fraction(&hm, n, CW_A0);
            let amp = mode_amplitude(n, &column_heights(&hm, n, &a));
            assert!((amp / CW_A0 - 1.0).abs() <= 1e-13, "N = {n}: a/a0 = {}", amp / CW_A0);
            let h = 1.0 / n as f64;
            let vol: f64 = a.iter().map(|&v| v * h * h).sum();
            assert!((vol - 0.5).abs() <= 1e-14, "N = {n}: volume {vol}");
        }
    }

    /// F8: the projection ignores a level and the second harmonic.
    #[test]
    fn ver15_mode_projection_ignores_level_and_harmonics() {
        let n = 16;
        let eta: Vec<f64> =
            (0..n / 2).map(|i| 0.01 * cell_cos(n, i, 1.0) + 0.003 * cell_cos(n, i, 2.0) + 0.002).collect();
        assert!((mode_amplitude(n, &eta) - 0.01).abs() <= 1e-15);
    }

    /// F9: E1 on a hand-made field.
    #[test]
    fn ver15_shape_error() {
        let mut a0 = vec![0.0f64; 16];
        a0[5] = 1.0;
        let mut a = a0.clone();
        a[5] = 0.75;
        a[10] = 0.5;
        assert_eq!(shape_error(&a, &a0, 1.0 / 16.0), 0.046875);
    }

    /// F10: the growth criterion and Ca.
    #[test]
    fn ver15_growth_and_ca() {
        let e: Vec<f64> = (1..=100).map(|s| (s as f64 / 25.0).exp()).collect();
        assert!((growth(&e) - 1.718281828459045).abs() <= 1e-12, "{}", growth(&e));
        let lin: Vec<f64> = (1..=100).map(|s| s as f64).collect();
        assert_eq!(growth(&lin), 0.0);
        assert_eq!(ca_second_half(&lin, 0.5, 2.0), 25.0);
    }

    /// F11: the partial jump on the N = 16 drop mesh.
    #[test]
    fn ver15_partial_jump() {
        let hm = unit(16, "wall");
        let g = hm.geom64();
        let r = |c: usize| (g.c[c].x - 0.5).hypot(g.c[c].y - 0.5);
        let p1: Vec<f64> = (0..hm.n_cells).map(|c| if r(c) <= 0.25 { 11.0 } else { 7.0 }).collect();
        assert!((partial_jump(&hm, &p1, [0.5, 0.5], DROP_R) - 4.0).abs() <= 1e-14);
        let p2: Vec<f64> = (0..hm.n_cells).map(|c| p1[c] + (g.c[c].x - 0.5)).collect();
        assert!((partial_jump(&hm, &p2, [0.5, 0.5], DROP_R) - 4.0).abs() <= 1e-14);
    }

    /// F12: the known-zero-limit order.
    #[test]
    fn ver15_known_zero_order() {
        assert_eq!(known_zero_order(0.4, 0.1), Some(2.0));
        assert_eq!(known_zero_order(0.1, 0.1), Some(0.0));
        assert_eq!(known_zero_order(0.0, 0.1), None);
        assert_eq!(known_zero_order(0.1, 0.0), None);
        assert_eq!(known_zero_order(f64::NAN, 0.1), None);
    }

    /// A deterministic run set in `seed`, no GPU: first-order errors on
    /// every case, 251 capillary samples, 100 drop samples.
    fn synthetic_runs(seed: f64) -> Ver15Runs {
        let adv = |ns: [usize; 3], b: f64| -> Vec<AdvRun> {
            ns.iter()
                .map(|&n| AdvRun {
                    n,
                    e1: b * (1.0 + seed) / n as f64,
                    e1_rel: 10.0 * b * (1.0 + seed) / n as f64,
                    lo: -1.0e-17 * (1.0 + seed),
                    hi: 1.0 + 2.0e-16,
                    dvol: 1.0e-15 * (1.0 + seed),
                    inventory: -2.0e-3,
                    outflow: 2.0e-3,
                    defect: 1.0e-17,
                    n_sub: 1,
                })
                .collect()
        };
        let cap: Vec<CapRun> = CW_N
            .iter()
            .map(|&n| {
                let t: Vec<f64> = (0..=250).map(|s| 0.1 * s as f64).collect();
                let a: Vec<f64> = t.iter().map(|&x| (x + seed).cos() * (-0.05 * x).exp()).collect();
                CapRun {
                    n, m: 3, steps: 750, dt: 0.003 / (1.0 + seed), a_init: 1.0 + 1.0e-15,
                    rms: 0.2 * (1.0 + seed) / n as f64, t, a, excursion: 4.0e-7, dvol: 1.0e-14,
                }
            })
            .collect();
        let drop: Vec<DropRun> = DROP_N
            .iter()
            .map(|&n| {
                let t: Vec<f64> = (1..=100).map(|s| 0.005 * s as f64).collect();
                let ca_t: Vec<f64> = t.iter().map(|&x| 1.0e-4 * x * (1.0 + seed)).collect();
                DropRun {
                    n, steps: 200, dt: 0.0025, jump: 1.0 + 0.5 / n as f64 + seed * 0.01,
                    jump11: 1.02, ca: 1.0e-4 * (1.0 + seed), growth: 0.0, t, ca_t,
                    excursion: 1.0e-6, dvol: 1.0e-14,
                }
            })
            .collect();
        let exact_t: Vec<f64> = (0..=250).map(|s| 0.1 * s as f64).collect();
        let exact_a: Vec<f64> = exact_t.iter().map(|&x| x.cos() * (-0.05 * x).exp()).collect();
        Ver15Runs {
            advection: vec![[adv(ZALESAK_N, 0.5), adv(RK_N, 0.8)]],
            cap,
            drop,
            exact_t,
            exact_a,
            notes: vec![format!("synthetic run, seed {seed}")],
        }
    }

    /// F13: two builds are byte-identical, the top-level keys are in docs/19
    /// 8's order, the section is VER-15.
    #[test]
    fn ver15_document_is_deterministic() {
        let a = build_document(Engine::F64, &DEFAULT, &synthetic_runs(0.0), None).expect("builds");
        let b = build_document(Engine::F64, &DEFAULT, &synthetic_runs(0.0), None).expect("builds");
        assert_eq!(a, b);
        let mut at = 0usize;
        for k in ["section", "engines", "field", "charts", "metrics", "notes"] {
            let p = a.find(&format!("\"{k}\":")).unwrap_or_else(|| panic!("no key {k}"));
            assert!(p >= at, "the key {k} is out of order");
            at = p;
        }
        let d: serde_json::Value = serde_json::from_str(&a).expect("parses");
        assert_eq!(d["section"], "VER-15");
        assert!(d["field"].is_null());
        assert_eq!(d["charts"].as_array().expect("charts").len(), 7);
        assert_eq!(d["metrics"].as_array().expect("metrics").len(), 28);
    }

    /// The series of one engine across every chart, by (chart, label).
    fn engine_series(doc: &Document, key: &str) -> Vec<(String, String, Vec<f64>, Vec<f64>)> {
        doc.charts
            .iter()
            .flat_map(|ch| {
                ch.series
                    .iter()
                    .filter(|s| s.engine == key)
                    .map(|s| (ch.title.clone(), s.label.clone(), s.x.clone(), s.y.clone()))
            })
            .collect()
    }

    /// F14: a single build over an f64 document keeps the f64 parts; an
    /// f64 build over that keeps the single parts; both entries comparable.
    #[test]
    fn ver15_merge_keeps_the_other_engine() {
        let f = build_document(Engine::F64, &DEFAULT, &synthetic_runs(0.0), None).expect("f64");
        let s = build_document(Engine::Single, &DEFAULT, &synthetic_runs(0.3), Some(&f)).expect("single");
        let (df, ds) = (parse_exact(&f).expect("f64 parses"), parse_exact(&s).expect("merged parses"));
        assert_eq!(engine_series(&df, "f64"), engine_series(&ds, "f64"), "the f64 series moved");
        assert!(!engine_series(&ds, "single").is_empty());
        for (mf, ms) in df.metrics.iter().zip(&ds.metrics) {
            assert_eq!(mf.label, ms.label);
            assert_eq!(mf.f64_.map(f64::to_bits), ms.f64_.map(f64::to_bits), "{}", mf.label);
        }
        let f64_notes: Vec<&String> = df.notes.iter().filter(|n| n.starts_with("f64: ")).collect();
        let kept: Vec<&String> = ds.notes.iter().filter(|n| n.starts_with("f64: ")).collect();
        assert_eq!(f64_notes, kept);
        assert!(ds.notes.iter().any(|n| n.starts_with("single: ")));
        assert!(ds.engines.f64_.comparable && ds.engines.single.comparable);

        let f2 = build_document(Engine::F64, &DEFAULT, &synthetic_runs(0.1), Some(&s)).expect("f64 again");
        let d2 = parse_exact(&f2).expect("parses");
        assert_eq!(engine_series(&ds, "single"), engine_series(&d2, "single"), "the single series moved");
        for (a, b) in ds.metrics.iter().zip(&d2.metrics) {
            assert_eq!(a.single.map(f64::to_bits), b.single.map(f64::to_bits), "{}", a.label);
        }
        let s_notes: Vec<&String> = ds.notes.iter().filter(|n| n.starts_with("single: ")).collect();
        let s_kept: Vec<&String> = d2.notes.iter().filter(|n| n.starts_with("single: ")).collect();
        assert_eq!(s_notes, s_kept);
        assert!(d2.engines.f64_.comparable && d2.engines.single.comparable);
        // One copy of the closed form, whoever wrote last.
        let exact = d2.charts[2].series.iter().filter(|x| x.engine == "exact").count();
        assert_eq!(exact, 1);
    }

    /// F15: a NaN error level and a NaN metric leave a parseable document:
    /// the point dropped with its x, the metric null.
    #[test]
    fn ver15_non_finite_values_stay_parseable() {
        let mut runs = synthetic_runs(0.0);
        runs.advection[0][0][1].e1 = f64::NAN;
        runs.advection[0][0][2].e1_rel = f64::NAN;
        let text = build_document(Engine::F64, &DEFAULT, &runs, None).expect("builds");
        let d: Document = serde_json::from_str(&text).expect("parses back");
        let s = &d.charts[0].series[0];
        assert_eq!(s.label, "Zalesak (f64)");
        assert_eq!(s.x.len(), 2);
        assert_eq!(s.y.len(), 2);
        assert_eq!(s.x, vec![1.0 / 50.0, 1.0 / 200.0]);
        let m = d.metrics.iter().find(|m| m.label == "Zalesak E1/A0, N = 200").expect("metric");
        assert!(m.f64_.is_none());
        let o = d.metrics.iter().find(|m| m.label == "Zalesak order log2(E1(100)/E1(200))").expect("order");
        assert!(o.f64_.is_none());
    }

    /// The ADDENDUM: the other engine's numbers survive a merge bit for bit,
    /// hard-to-round-trip decimals included.
    #[test]
    fn ver15_merge_carries_hard_floats_exactly() {
        let hard = [1.9890526944900786, 0.00018226124445810415, 2.821809500014937e+42];
        let mut runs = synthetic_runs(0.0);
        for (r, &v) in runs.advection[0][0].iter_mut().zip(&hard) {
            r.e1 = v;
        }
        runs.advection[0][0][2].e1_rel = hard[0];
        let f = build_document(Engine::F64, &DEFAULT, &runs, None).expect("f64");
        let s = build_document(Engine::Single, &DEFAULT, &synthetic_runs(0.3), Some(&f)).expect("single");
        let d = parse_exact(&s).expect("parses");
        let z = d.charts[0].series.iter().find(|x| x.label == "Zalesak (f64)").expect("series");
        let got: Vec<u64> = z.y.iter().map(|v| v.to_bits()).collect();
        let want: Vec<u64> = hard.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, want, "the f64 series lost bits in the merge");
        let m = d.metrics.iter().find(|m| m.label == "Zalesak E1/A0, N = 200").expect("metric");
        assert_eq!(m.f64_.map(f64::to_bits), Some(hard[0].to_bits()));
        // The bytes too: the merged text spells the f64 column as written.
        for v in hard {
            let spelled = serde_json::to_string(&v).expect("spells");
            assert!(s.contains(&spelled), "{spelled} is not in the merged text");
        }
        // And the reader agrees with serde_json on every string it meets.
        let back: serde_json::Value = serde_json::from_str(&s).expect("parses");
        let mine = serde_json::to_value(parse_exact(&s).expect("parses")).expect("value");
        assert_eq!(back["notes"], mine["notes"]);
        assert_eq!(back["engines"], mine["engines"]);
    }

    /// 64-bit FNV-1a.
    fn fnv1a(text: &str) -> u64 {
        text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
    }

    /// V-1: the default is VER-15 with no option; the T20-VOF-10 variant has
    /// both THINC surfaces in the advection cases and a document of its own.
    #[test]
    fn the_variants_are_spelled_once() {
        assert_eq!((DEFAULT.id, DEFAULT.gate), ("VER-15", GATE));
        assert_eq!(DEFAULT.advection, [("", OptionSet::NONE)]);
        assert_eq!(DEFAULT.full_step, ("", OptionSet::NONE));
        assert_eq!((VOF10.id, VOF10.gate), ("VER-15-VOF10", GATE_VOF10));
        let on = |surface| OptionSet { thinc: Some(ThincControls { beta: 1.5, surface }) };
        assert_eq!(
            VOF10.advection,
            [("THINC", on(ThincSurface::Linear)), ("THINCQQ", on(ThincSurface::Quadratic))]
        );
        assert_eq!(VOF10.full_step.1, on(ThincSurface::Linear));
        assert!(DEFAULT.results_path().ends_with("docs/vv/results/VER-15.json"));
        assert!(VOF10.results_path().ends_with("docs/vv/results/VER-15-VOF10.json"));
        assert_eq!(DEFAULT.prefix(DEFAULT.full_step.0), "VER-15");
        assert_eq!(VOF10.prefix(VOF10.advection[1].0), "VER-15-VOF10 THINCQQ");
    }

    /// V-2: a variant's document has its own id and keeps its own other
    /// half; the default's is byte for byte what it was before there were
    /// variants (length and FNV-1a of the text the code of 99cb86a built from
    /// this fixture).
    #[test]
    fn the_variant_document_has_its_own_id() {
        let two = |seed: f64| {
            let mut r = synthetic_runs(seed);
            let extra = synthetic_runs(seed + 0.7).advection.remove(0);
            r.advection.push(extra);
            r
        };
        let s = build_document(Engine::Single, &VOF10, &two(0.3), None).expect("single");
        assert!(s.trim_start_matches(['{', '\n', ' ']).starts_with("\"section\": \"VER-15-VOF10\""), "{}", &s[..80]);
        assert!(s.contains("not run: run the VER-15-VOF10 section"));
        let f = build_document(Engine::F64, &VOF10, &two(0.0), Some(&s)).expect("f64 over it");
        let (ds, df) = (parse_exact(&s).expect("parses"), parse_exact(&f).expect("parses"));
        assert!(!engine_series(&ds, "single").is_empty());
        assert_eq!(engine_series(&ds, "single"), engine_series(&df, "single"), "the single half moved");
        for (a, b) in ds.metrics.iter().zip(&df.metrics) {
            assert_eq!((&a.label, a.single.map(f64::to_bits)), (&b.label, b.single.map(f64::to_bits)));
        }
        let labels: Vec<&str> = df.charts[0].series.iter().map(|x| x.label.as_str()).collect();
        assert_eq!(
            labels,
            [
                "Zalesak THINC (f64)",
                "Zalesak THINCQQ (f64)",
                "Zalesak THINC (single)",
                "Zalesak THINCQQ (single)",
                "slope 1"
            ]
        );

        for (engine, len, hash) in [
            (Engine::F64, 80_471, 0x94bd_fc24_a479_2018),
            (Engine::Single, 80_540, 0x0761_ffc5_46c5_9ae2),
        ] {
            let text = build_document(engine, &DEFAULT, &synthetic_runs(0.0), None).expect("builds");
            assert_eq!((text.len(), fnv1a(&text)), (len, hash), "the default document moved");
        }
    }
}
