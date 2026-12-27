// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! Conjugate heat transfer - solid regions, anisotropic conduction, thermal
//! contact resistance and the fluid/solid interface. SPEC-LIT §46 and §47.
//!
//! Written from:
//!   H. S. Carslaw, J. C. Jaeger, *Conduction of Heat in Solids*, 2nd ed.,
//!     Oxford University Press (1959), ch. I (the anisotropic solid and its
//!     affine reduction) and ch. II (the two-semi-infinite-solids-in-contact
//!     solution, SPEC-LIT §47.12 Gate 3) - ISBN 0-19-853368-3
//!   S. V. Patankar, *Numerical Heat Transfer and Fluid Flow*, Hemisphere
//!     (1980) §4.2.3 - the HARMONIC face conductivity of SPEC-LIT §46.2,
//!     which this module generalises to a tensor in one expression
//!   H. Jasak, PhD thesis, Imperial College London (1996) §3.4.2-3.4.3 - the
//!     over-relaxed non-orthogonal split (SPEC-LIT §2.4) that §46.3 applies
//!     to the effective area vector `K Sf` rather than to `Sf`
//!   M. J. Gander, *SIAM J. Numer. Anal.* 44 (2006) 699-731 - the physical
//!     series conductance is the zeroth-order optimised-Schwarz weight
//!   F. Meng, J. W. Banks, W. D. Henshaw, D. W. Schwendeman, *J. Comput.
//!     Phys.* 344 (2017) 51-85, Theorem 1 - the amplification factor that
//!     rules out the Dirichlet-Neumann partition (SPEC-LIT §47.7). It is the
//!     reason this module has no `fr in {0,1}` mode at all.
//!   M. G. Cooper, B. B. Mikic, M. M. Yovanovich, *Int. J. Heat Mass
//!     Transfer* 12 (1969) 279-300 - the plastic contact conductance
//!     correlation [`cmy_contact_conductance`]
//!   M. M. Yovanovich, *IEEE Trans. Comp. Packag. Technol.* 28 (2005)
//!     182-206 - the review; the elastic and gas-gap regimes it covers are
//!     deliberately NOT implemented here, see that function's own doc
//!   I. Aavatsmark, *Comput. Geosci.* 6 (2002) 405-432, and K. Lipnikov
//!     *et al.*, *J. Comput. Phys.* 227 (2007) 492-512 - the two rigorous
//!     full-tensor schemes, named in the refusal of §46.4 because they are
//!     what would have to be implemented instead
//!   **Nek5000** (BSD-3, UChicago Argonne LLC; licence read) -
//!     DOCUMENTATION only, for the single-equation-over-the-union framing of
//!     SPEC-LIT §47.4. No Nek5000 source was read.
//!   **FDS** (NIST, US Government public domain; its `LICENSE.md` read
//!     verbatim in a local clone - this repository does not carry
//!     `reference/fds`, see `reference/PROVENANCE.md`) - the discipline
//!     that a solid/gas coupling is built
//!     from RESISTANCES, never from averaged temperatures. Its direction
//!     splitting and its `!$OMP CRITICAL` write-back are deliberately not
//!     taken.
//!   ofgpu `SPEC-LIT.md` §2.4, §3.2, §3.4, §4, §13.3, §13.4, §15.5, §26,
//!     §29.3, §31, §32.2, §46, §47, §49.3, §93
//!
//! OpenFOAM, SU2, preCICE, Code_Saturne, deal.II and MOOSE are GPL or LGPL
//! and were not opened. No permissively-licensed unstructured finite-volume
//! conjugate-heat-transfer implementation with a Robin-triple interface was
//! found to compare against; the derivation is SPEC-LIT §47.2's and rests on
//! that proof and on the gates. No GPL-licensed source was consulted.
//!
//! # The shape of it
//!
//! * [`Conductivity`] / [`SolidMaterial`] - §46.1 and §46.5. A scalar `k`, or
//!   `diag(kx,ky,kz)` in mesh axes; a full tensor is **refused by name**.
//! * [`ThermalMesh`] - §47.4. One `HostMesh` covering fluid and solid,
//!   concatenated region by region, with the interface faces marked
//!   [`PatchKind::Interface`] and their `b_nbr_cell` pointing across.
//! * [`Conduction`] - §46.2/§46.3. The face conductances, computed ONCE on
//!   the host because for a fixed mesh and a fixed `K` they are static, and
//!   the alignment/residual gate of §46.4 that decides whether the tensor
//!   path is representable at all.
//! * [`ConjugateInterfaces`] - §47.2. The one kernel that writes both sides'
//!   Robin triples, and the flux report that proves they cancel.
//! * [`ConjugateHeat`] - the conduction solver those pieces add up to, which
//!   is what the gates in `tests` and in `ofgpu-validate` actually run.
//!
//! # What is NOT here
//!
//! No Dirichlet-Neumann partition (§47.7 - Meng *et al.*'s Theorem 1 says
//! why). No patch-averaged heat-transfer coefficient (§47.8 - it needs a
//! reduction and is less accurate than the local form). No non-conformal
//! (AMI) interface (§47.4 - it wants a scatter). No radiative interface
//! exchange on this conduction path (§47.10; a conjugate case radiates
//! through `cht::flow`, §98.8). Each of those is refused by name where a
//! case can ask for it, rather than silently approximated.

use cudarc::driver::{CudaFunction, PushKernelArg};

use crate::device::{cfg_for, DevBuf, Gpu, KernelSet};
use crate::error::{Error, Result};
use crate::field::{BcKind, GpuScalarField};
use crate::field_ops::{self, FieldKernels};
use crate::fv::{self, FvKernels, SnGradScheme};
use crate::io::case::SolverControls;
use crate::io::polymesh::PolyMeshRaw;
use crate::ldu::GpuLduMatrix;
use crate::ldu_ops::{self, LduKernels};
#[cfg(feature = "single")]
use crate::mesh::HostGeom64;
use crate::mesh::{GpuMesh, HostMesh, PatchInfo, PatchKind};
use crate::progress::{self, At};
use crate::solver::{self, SolverKernels, SolverPerformance, SolverWorkspace};
use crate::timescheme::{self, DdtCoeffs, TimeKernels};
use crate::types::DVec3;
use crate::{Acc, Label, Scalar, Tensor, Vec3};

// ==========================================================================
//  §46.1, §46.3, §46.5  Materials
// ==========================================================================

/// A solid's thermal conductivity - SPEC-LIT §46.5.
///
/// Three spellings, and only two of them are implemented. The third exists
/// so that a case which asks for it is refused **by name** with the two that
/// are available, rather than silently given a diagonal approximation to a
/// full tensor - see [`Self::parse`] and SPEC-LIT §46.4.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Conductivity {
    /// `K = k I`. The only form whose face conductance is exactly the scalar
    /// `k |Sf|` the isotropic laplacian already takes.
    Isotropic(Scalar),
    /// `K = diag(kx, ky, kz)` in the **mesh** axes. Tier A on a hexahedral
    /// mesh whose faces are axis-aligned, because then `K Sf` is parallel to
    /// `Sf` and the anisotropy residual (S46.7) is identically zero.
    Diagonal(Vec3),
}

impl Conductivity {
    /// The full tensor, for the effective-area-vector arithmetic of §46.3.
    #[inline]
    pub fn tensor(self) -> Tensor {
        let d = match self {
            Self::Isotropic(k) => Vec3::new(k, k, k),
            Self::Diagonal(k) => k,
        };
        Tensor {
            xx: d.x, xy: 0.0, xz: 0.0,
            yx: 0.0, yy: d.y, yz: 0.0,
            zx: 0.0, zy: 0.0, zz: d.z,
        }
    }

    /// The largest and smallest principal conductivities, for reporting.
    #[inline]
    pub fn range(self) -> (Scalar, Scalar) {
        match self {
            Self::Isotropic(k) => (k, k),
            Self::Diagonal(k) => (
                k.x.min(k.y).min(k.z),
                k.x.max(k.y).max(k.z),
            ),
        }
    }

    #[inline]
    pub fn is_isotropic(self) -> bool {
        match self {
            Self::Isotropic(_) => true,
            Self::Diagonal(k) => k.x == k.y && k.y == k.z,
        }
    }

    /// Read a `kappaSolid` entry - SPEC-LIT §46.5 and §13.4.
    ///
    /// One value is isotropic, three are the mesh-axis diagonal, and **nine
    /// are an error naming the other two**. A full tensor on a skewed mesh is
    /// SPEC-LIT §46.4's tier D: the two-point flux loses positivity, the
    /// deferred correction is not guaranteed to converge, and the rigorous
    /// alternatives (Aavatsmark's MPFA, Lipnikov *et al.*'s nonlinear monotone
    /// FV) both break the one-off-diagonal-per-face LDU structure this solver
    /// is built on. Accepting nine numbers and using three of them would be
    /// exactly the silent substitution §13.4 exists to stop.
    pub fn parse(values: &[Scalar], setting: &str) -> Result<Self> {
        let k = match values.len() {
            1 => Self::Isotropic(values[0]),
            3 => Self::Diagonal(Vec3::new(values[0], values[1], values[2])),
            9 => {
                return crate::io::contract::unsupported(
                    setting,
                    "a full 9-component conductivity tensor",
                    &["kappaSolid <k>", "kappaSolid (kx ky kz)"],
                    "a scalar conductivity, or a diagonal one in the MESH axes - \
                     SPEC-LIT 46.4: a full tensor needs a multipoint (MPFA) or a \
                     nonlinear monotone flux approximation, neither of which fits \
                     the one-off-diagonal-per-face matrix this solver assembles, \
                     so it is refused rather than approximated by its diagonal",
                    Self::Isotropic(values[0]),
                );
            }
            n => {
                return Err(Error::Config(format!(
                    "{setting}: a conductivity has 1 (isotropic) or 3 (diagonal in \
                     the mesh axes) components; {n} were given"
                )))
            }
        };
        k.validate(setting)?;
        Ok(k)
    }

    /// Every principal conductivity must be strictly positive: a zero or
    /// negative one is not a degenerate material, it is a typo, and it would
    /// make `E . d` vanish or change sign.
    pub fn validate(self, setting: &str) -> Result<()> {
        let bad = match self {
            Self::Isotropic(k) => (!(k > 0.0)).then_some(k),
            Self::Diagonal(k) => [k.x, k.y, k.z].into_iter().find(|v| !(*v > 0.0)),
        };
        match bad {
            Some(v) => Err(Error::Config(format!(
                "{setting}: conductivity {v} is not positive"
            ))),
            None => Ok(()),
        }
    }
}

/// A solid material - SPEC-LIT §46.1.
#[derive(Debug, Clone)]
pub struct SolidMaterial {
    pub name: String,
    /// `rho_s`, kg/m^3
    pub rho: Scalar,
    /// `c_s`, J/(kg K)
    pub c: Scalar,
    pub k: Conductivity,
}

impl SolidMaterial {
    pub fn isotropic(name: &str, rho: Scalar, c: Scalar, k: Scalar) -> Self {
        Self { name: name.to_string(), rho, c, k: Conductivity::Isotropic(k) }
    }

    pub fn validate(&self) -> Result<()> {
        for (v, what) in [(self.rho, "rhoSolid"), (self.c, "cSolid")] {
            if !(v > 0.0) {
                return Err(Error::Config(format!(
                    "material '{}': {what} = {v} is not positive",
                    self.name
                )));
            }
        }
        self.k.validate(&format!("material '{}': kappaSolid", self.name))
    }

    /// `rho_s c_s`, the volumetric heat capacity `fvm_ddt_rho` weights with.
    #[inline]
    pub fn rho_c(&self) -> Scalar {
        self.rho * self.c
    }

    /// `alpha = k/(rho c)`, m^2/s. Reported at setup because it, and not `k`,
    /// is what sets the solid's thermal time constant.
    #[inline]
    pub fn diffusivity(&self) -> Scalar {
        self.k.range().1 / self.rho_c()
    }

    /// `e = sqrt(rho c k)`, J/(m^2 K s^1/2) - the thermal effusivity, which is
    /// what sets the interface temperature of two bodies suddenly brought into
    /// contact (SPEC-LIT §47.12 Gate 3, Carslaw & Jaeger ch. II).
    #[inline]
    pub fn effusivity(&self) -> Scalar {
        (self.rho_c() * self.k.range().0).sqrt()
    }
}

/// The Wiener pair for a layered stack - SPEC-LIT (S46.3).
///
/// `layers` is `(volume fraction, conductivity)`. Returns
/// `(k_parallel, k_perpendicular)`: arithmetic in plane, harmonic through
/// plane. These are the exact bounds for a laminate, not a fit, which is why
/// they are the right homogenisation for a die stack or a PCB.
///
/// The fractions are used as given and are NOT renormalised: a set that does
/// not sum to 1 is a mistake in the case, and normalising it silently would
/// hide which layer was mistyped.
pub fn wiener_pair(layers: &[(Scalar, Scalar)]) -> Result<(Scalar, Scalar)> {
    if layers.is_empty() {
        return Err(Error::Config("wiener_pair: no layers".to_string()));
    }
    let mut par = 0.0;
    let mut inv = 0.0;
    let mut sum_f = 0.0;
    for (i, &(f, k)) in layers.iter().enumerate() {
        if !(f > 0.0) || !(k > 0.0) {
            return Err(Error::Config(format!(
                "wiener_pair: layer {i} has fraction {f} and conductivity {k}; \
                 both must be positive"
            )));
        }
        par += f * k;
        inv += f / k;
        sum_f += f;
    }
    if (sum_f - 1.0).abs() > 1e-9 {
        return Err(Error::Config(format!(
            "wiener_pair: the layer volume fractions sum to {sum_f}, not 1"
        )));
    }
    Ok((par, 1.0 / inv))
}

// ==========================================================================
//  §47.5  Contact resistance
// ==========================================================================

/// The Cooper-Mikic-Yovanovich plastic contact conductance, (S47.12).
///
/// ```text
/// h_c   = 1.25 k_h (m_a/sigma) (P/H_c)^0.95
/// k_h   = 2 k_1 k_2/(k_1 + k_2)         harmonic-mean conductivity
/// sigma = sqrt(sigma_1^2 + sigma_2^2)   combined RMS roughness
/// m_a   = sqrt(m_1^2 + m_2^2)           combined mean absolute asperity slope
/// ```
///
/// `p` is the apparent contact pressure and `h_c_hardness` the microhardness
/// of the softer solid, in the same units. Returns W/(m^2 K).
///
/// **This is the plastic regime with no interstitial gas.** The elastic
/// regime (Mikic's), and the gas-gap conduction that dominates at low
/// pressure in air, are in Yovanovich (2005) and are deliberately **not**
/// implemented: a case that needs them should measure `R_c` and give it
/// directly, which is what ASTM D5470 exists to produce. Returning this
/// correlation's answer where a gas gap dominates would be wrong by an order
/// of magnitude and would look exactly like a correct number.
#[allow(clippy::too_many_arguments)]
pub fn cmy_contact_conductance(
    k1: Scalar,
    k2: Scalar,
    sigma1: Scalar,
    sigma2: Scalar,
    slope1: Scalar,
    slope2: Scalar,
    p: Scalar,
    h_c_hardness: Scalar,
) -> Result<Scalar> {
    for (v, what) in [
        (k1, "k1"),
        (k2, "k2"),
        (p, "pressure"),
        (h_c_hardness, "microhardness"),
    ] {
        if !(v > 0.0) {
            return Err(Error::Config(format!(
                "cmy_contact_conductance: {what} = {v} is not positive"
            )));
        }
    }
    let sigma = (sigma1 * sigma1 + sigma2 * sigma2).sqrt();
    let slope = (slope1 * slope1 + slope2 * slope2).sqrt();
    if !(sigma > 0.0) || !(slope > 0.0) {
        return Err(Error::Config(format!(
            "cmy_contact_conductance: combined roughness {sigma} and asperity \
             slope {slope} must both be positive - two perfectly smooth \
             surfaces have no contact resistance to correlate, so give Rc = 0 \
             directly"
        )));
    }
    let k_h = 2.0 * k1 * k2 / (k1 + k2);
    Ok(1.25 * k_h * (slope / sigma) * (p / h_c_hardness).powf(0.95))
}

/// The series resistance of a TIM stack, (S47.11):
/// `R_c = R_c1 + t/k + R_c2`, m^2 K/W.
///
/// This is exactly the line ASTM D5470 measures - `R_total` against
/// thickness, with `R_c1 + R_c2` the intercept - so the three numbers a user
/// types are the three numbers that standard reports.
pub fn tim_resistance(rc1: Scalar, thickness: Scalar, k_tim: Scalar, rc2: Scalar) -> Result<Scalar> {
    if !(k_tim > 0.0) {
        return Err(Error::Config(format!(
            "tim_resistance: kappaLayers = {k_tim} is not positive"
        )));
    }
    if thickness < 0.0 || rc1 < 0.0 || rc2 < 0.0 {
        return Err(Error::Config(
            "tim_resistance: thickness and contact resistances must be >= 0".to_string(),
        ));
    }
    Ok(rc1 + thickness / k_tim + rc2)
}

/// `sum_i t_i/k_i` for an OpenFOAM-style `thicknessLayers`/`kappaLayers`
/// pair - SPEC-LIT §47.9. The two lists must be the same length; a mismatch
/// is a case error, not a truncation.
pub fn layered_resistance(thicknesses: &[Scalar], kappas: &[Scalar]) -> Result<Scalar> {
    if thicknesses.len() != kappas.len() {
        return Err(Error::Config(format!(
            "thicknessLayers has {} entries and kappaLayers has {}; they name \
             the same layers and must match",
            thicknesses.len(),
            kappas.len()
        )));
    }
    let mut r = 0.0;
    for (i, (&t, &k)) in thicknesses.iter().zip(kappas).enumerate() {
        if t < 0.0 || !(k > 0.0) {
            return Err(Error::Config(format!(
                "layer {i}: thickness {t} must be >= 0 and kappa {k} must be > 0"
            )));
        }
        r += t / k;
    }
    Ok(r)
}

// ==========================================================================
//  §47.4  The concatenated thermal mesh
// ==========================================================================

/// Which side of the coupling a region is. The only thing this changes is
/// what `rho c` and what conductivity the region's cells get, and whether a
/// convective flux is allowed on its faces at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionKind {
    Fluid,
    Solid,
}

/// One region handed to [`ThermalMesh::build`].
#[derive(Debug)]
pub struct RegionInput<'a> {
    pub name: String,
    pub kind: RegionKind,
    pub mesh: &'a HostMesh,
}

/// Where a region ended up in the concatenated numbering.
#[derive(Debug, Clone)]
pub struct ThermalRegion {
    pub name: String,
    pub kind: RegionKind,
    pub cell_offset: usize,
    pub n_cells: usize,
    /// The region's own point count. `attach_points` refuses a raw whose
    /// points disagree with it, and it is what places region `r`'s points at
    /// the sum of the `n_points` of the regions before it - §47.4's
    /// concatenation, over points.
    pub n_points: usize,
    pub internal_face_offset: usize,
    pub n_internal_faces: usize,
    pub boundary_face_offset: usize,
    pub n_boundary_faces: usize,
    pub patch_offset: usize,
    pub n_patches: usize,
}

impl ThermalRegion {
    #[inline]
    pub fn cells(&self) -> std::ops::Range<usize> {
        self.cell_offset..self.cell_offset + self.n_cells
    }
}

/// A request to couple two patches - SPEC-LIT §47.4/§47.5.
#[derive(Debug, Clone)]
pub struct InterfaceRequest {
    pub region_a: usize,
    pub patch_a: String,
    pub region_b: usize,
    pub patch_b: String,
    /// `R_c`, m^2 K/W. Zero is perfect contact (S47.2), and needs no separate
    /// code path.
    pub r_c: Scalar,
}

impl InterfaceRequest {
    pub fn new(
        region_a: usize,
        patch_a: &str,
        region_b: usize,
        patch_b: &str,
        r_c: Scalar,
    ) -> Self {
        Self {
            region_a,
            patch_a: patch_a.to_string(),
            region_b,
            patch_b: patch_b.to_string(),
            r_c,
        }
    }
}

/// How exactly two patches must match to be a conjugate interface -
/// SPEC-LIT §47.4.
///
/// These are refusals, not warnings. A pair that fails any of them is not a
/// conformal interface, and the only honest alternatives are a conformal mesh
/// or the non-conformal (AMI) treatment that is tier D and not implemented.
///
/// The limits are `f64` in both builds and are compared against
/// measurements made in f64 on the [`HostMesh::geom64`] view, so the f32
/// build's floor is f64 round-off and not `2^-24` (SPEC-LIT §118.3).
#[derive(Debug, Clone, Copy)]
pub struct PairingTolerances {
    /// `|Cf_A - Cf_B| <= centroid * sqrt(|Sf|)`
    pub centroid: f64,
    /// `| |Sf|_A - |Sf|_B | <= area * |Sf|_A`
    pub area: f64,
    /// `n_A . n_B <= -1 + normal`
    pub normal: f64,
    /// `1 - (n_A . d_A)/|d_A| <= non_orth`, i.e. how far the cell-to-face
    /// offset may lean away from the face normal. The non-orthogonal
    /// correction is SUPPRESSED on an interface face (§47.3), so this is the
    /// gate that keeps the suppression harmless rather than silent.
    pub non_orth: f64,
}

impl Default for PairingTolerances {
    fn default() -> Self {
        Self {
            centroid: 1e-6,
            area: 1e-9,
            normal: 1e-9,
            // cos(5 degrees) = 0.99619, i.e. 1 - cos = 3.8e-3. A face leaning
            // further than that off its own normal loses more to the
            // suppressed correction than the coupling is worth.
            non_orth: 3.8e-3,
        }
    }
}

/// One matched face pair.
#[derive(Debug, Clone, Copy)]
pub struct InterfacePair {
    /// Boundary-face index in the CONCATENATED mesh, side A.
    pub bf_a: Label,
    pub bf_b: Label,
    pub r_c: Scalar,
}

/// What the pairing measured, printed at setup because §47.4's refusals are
/// only as good as the numbers behind them.
#[derive(Debug, Clone, Default)]
pub struct InterfaceReport {
    pub n_pairs: usize,
    pub worst_centroid: Scalar,
    pub worst_area: Scalar,
    pub worst_normal: Scalar,
    /// `max_bf (1 - (n . d)/|d|)`, the interface non-orthogonality.
    pub worst_non_orth: Scalar,
    pub total_area: Scalar,
}

impl InterfaceReport {
    /// The interface non-orthogonality in degrees, which is the unit the mesh
    /// report already prints its own in.
    pub fn non_orth_deg(&self) -> Scalar {
        (1.0 - self.worst_non_orth).clamp(-1.0, 1.0).acos().to_degrees()
    }
}

/// The concatenated thermal mesh of SPEC-LIT §47.4.
#[derive(Debug)]
pub struct ThermalMesh {
    pub host: HostMesh,
    pub regions: Vec<ThermalRegion>,
    pub pairs: Vec<InterfacePair>,
    /// One entry per [`InterfaceRequest`], in the order they were given: a
    /// human-readable name and the range of [`Self::pairs`] it produced. A
    /// stack with three interfaces wants three heat flows reported, not one
    /// sum over all of them.
    pub interface_ranges: Vec<(String, std::ops::Range<usize>)>,
    pub report: InterfaceReport,
    /// The concatenated point set, region by region - empty until
    /// [`Self::attach_points`] fills it. `HostMesh` keeps no points
    /// (SPEC-LIT §49.3), so the raw geometry is attached by the caller
    /// instead of being grown onto the mesh. The raws' own points, in f64
    /// (SPEC-LIT §118.2).
    pub points: Vec<DVec3>,
    /// The concatenated face polygons, in §47.4's layout - every region's
    /// internal faces first, then every region's boundary faces - empty
    /// until [`Self::attach_points`] fills it.
    pub faces: Vec<Vec<Label>>,
}

impl ThermalMesh {
    /// Concatenate the regions and pair the interfaces.
    ///
    /// The fluid block must come first if there is one, because everything
    /// that reads a fluid-mesh boundary-face index (every wall-function face
    /// list, every `nut` patch) needs those indices to mean the same thing in
    /// both meshes; §47.4 says so and [`Self::build`] enforces it.
    ///
    /// Each region's geometry is used **exactly as its own sweep computed
    /// it**. That is not laziness, it is the point: the sweep ran while the
    /// interface patches were still ordinary uncoupled boundaries, so
    /// `b_delta_coeffs` is the one-sided `1/(nf . (Cf - C_P))` that
    /// `C = kappa Delta` wants and `b_non_orth_corr` is zero. Both are
    /// properties of the construction rather than of a later correction.
    ///
    /// Under `single` the concatenated `host` carries an f64 shadow
    /// (`HostGeom64`, which exists only in that build) built by
    /// concatenating the regions' [`HostMesh::geom64`] views, so the guards
    /// that run on the concatenated mesh - the pairing in `couple` and
    /// [`Conduction::build`]'s anisotropy residual - see f64 geometry. The
    /// rule is all or nothing: when EVERY region mesh carries a fresh shadow
    /// the concatenated mesh does, and otherwise it has none and the view
    /// widens the stored `Scalar` arrays. `couple`'s `b_weights = 0.5` write
    /// is mirrored into the shadow. In the f64 build the view is the mesh's
    /// own arrays and there is nothing to shadow (SPEC-LIT §118.3).
    pub fn build(
        regions: &[RegionInput<'_>],
        interfaces: &[InterfaceRequest],
        tol: PairingTolerances,
    ) -> Result<Self> {
        if regions.is_empty() {
            return Err(Error::Mesh("ThermalMesh::build: no regions".to_string()));
        }
        if let Some(bad) = regions
            .iter()
            .position(|r| r.kind == RegionKind::Fluid)
            .filter(|&i| i != 0)
        {
            return Err(Error::Mesh(format!(
                "ThermalMesh::build: the fluid region '{}' is region {bad}; it must \
                 be region 0 so the fluid block keeps its existing cell and \
                 boundary-face numbering (SPEC-LIT 47.4) - every wall-function \
                 face list and every `nut` patch is indexed by it",
                regions[bad].name
            )));
        }
        if regions.iter().filter(|r| r.kind == RegionKind::Fluid).count() > 1 {
            return Err(Error::Mesh(
                "ThermalMesh::build: more than one fluid region. Multiple fluid \
                 regions coupled through a solid are not implemented; mesh them \
                 as one fluid region, or couple them through a solid whose two \
                 faces are separate interfaces"
                    .to_string(),
            ));
        }

        let mut blocks = Vec::with_capacity(regions.len());
        let mut host = HostMesh::default();

        for r in regions {
            let m = r.mesh;
            let block = ThermalRegion {
                name: r.name.clone(),
                kind: r.kind,
                cell_offset: host.n_cells,
                n_cells: m.n_cells,
                n_points: m.n_points,
                internal_face_offset: host.n_internal_faces,
                n_internal_faces: m.n_internal_faces,
                boundary_face_offset: host.n_boundary_faces,
                n_boundary_faces: m.n_boundary_faces,
                patch_offset: host.patches.len(),
                n_patches: m.patches.len(),
            };

            let co = block.cell_offset as Label;
            let bo = block.boundary_face_offset;

            host.owner.extend(m.owner.iter().map(|&c| c + co));
            host.neighbour.extend(m.neighbour.iter().map(|&c| c + co));

            host.v.extend_from_slice(&m.v);
            host.c.extend_from_slice(&m.c);

            host.sf.extend_from_slice(&m.sf);
            host.mag_sf.extend_from_slice(&m.mag_sf);
            host.cf.extend_from_slice(&m.cf);
            host.weights.extend_from_slice(&m.weights);
            host.delta_coeffs.extend_from_slice(&m.delta_coeffs);
            host.non_orth_corr.extend_from_slice(&m.non_orth_corr);

            host.b_face_cells.extend(m.b_face_cells.iter().map(|&c| c + co));
            host.b_sf.extend_from_slice(&m.b_sf);
            host.b_mag_sf.extend_from_slice(&m.b_mag_sf);
            host.b_cf.extend_from_slice(&m.b_cf);
            host.b_delta_coeffs.extend_from_slice(&m.b_delta_coeffs);
            host.b_non_orth_corr.extend_from_slice(&m.b_non_orth_corr);
            host.b_y.extend_from_slice(&m.b_y);
            // A cyclic couple INSIDE a region stays a cyclic couple; only its
            // cell index moves.
            host.b_nbr_cell
                .extend(m.b_nbr_cell.iter().map(|&c| if c < 0 { -1 } else { c + co }));
            let bol = bo as Label;
            if m.b_nbr_face.len() == m.n_boundary_faces {
                host.b_nbr_face
                    .extend(m.b_nbr_face.iter().map(|&f| if f < 0 { -1 } else { f + bol }));
            } else {
                host.b_nbr_face.extend(std::iter::repeat_n(-1, m.n_boundary_faces));
            }
            host.b_weights.extend_from_slice(&m.b_weights);
            host.b_kind.extend_from_slice(&m.b_kind);
            host.b_patch
                .extend(m.b_patch.iter().map(|&p| if p < 0 { -1 } else { p + block.patch_offset as Label }));

            for p in &m.patches {
                host.patches.push(PatchInfo {
                    name: format!("{}:{}", r.name, p.name),
                    type_name: p.type_name.clone(),
                    kind: p.kind,
                    start: p.start + bo,
                    size: p.size,
                    nbr_patch: p.nbr_patch.map(|n| n + block.patch_offset),
                });
            }

            host.n_cells += m.n_cells;
            host.n_internal_faces += m.n_internal_faces;
            host.n_boundary_faces += m.n_boundary_faces;
            host.n_points += m.n_points;

            blocks.push(block);
        }

        // The LDU invariant. Region r's cells occupy a contiguous ascending
        // range and each region's own faces are already sorted by
        // (owner, neighbour), so concatenating in region order is globally
        // upper-triangular - SPEC-LIT 47.4. Checked rather than asserted,
        // because a region whose own mesh was NOT ldu-ordered would otherwise
        // poison the whole thermal matrix silently.
        for f in 0..host.n_internal_faces {
            if host.owner[f] >= host.neighbour[f] {
                return Err(Error::Mesh(format!(
                    "ThermalMesh::build: internal face {f} has owner {} >= neighbour \
                     {}; a region's own mesh was not in upper-triangular order and \
                     the concatenation cannot repair it",
                    host.owner[f], host.neighbour[f]
                )));
            }
            if f > 0
                && (host.owner[f - 1], host.neighbour[f - 1]) > (host.owner[f], host.neighbour[f])
            {
                return Err(Error::Mesh(format!(
                    "ThermalMesh::build: internal faces {} and {f} are out of \
                     (owner, neighbour) order",
                    f - 1
                )));
            }
        }

        // SPEC-LIT §118.3: the f64 shadow of the concatenated host. Each
        // region's view is borrowed from its own shadow (the test below is
        // exactly "every region's view IS its shadow"), so the concatenation
        // of the views is the f64 geometry the concatenated `Scalar` arrays
        // were rounded from, in the same order. `skew_corr` is empty on the
        // concatenated host, so its shadow is empty too.
        #[cfg(feature = "single")]
        if regions.iter().all(|r| r.mesh.geom64_is_shadow()) {
            let mut g = HostGeom64::default();
            for r in regions {
                let s = r.mesh.geom64();
                g.v.extend_from_slice(&s.v);
                g.c.extend_from_slice(&s.c);
                g.sf.extend_from_slice(&s.sf);
                g.mag_sf.extend_from_slice(&s.mag_sf);
                g.cf.extend_from_slice(&s.cf);
                g.weights.extend_from_slice(&s.weights);
                g.delta_coeffs.extend_from_slice(&s.delta_coeffs);
                g.non_orth_corr.extend_from_slice(&s.non_orth_corr);
                g.b_sf.extend_from_slice(&s.b_sf);
                g.b_mag_sf.extend_from_slice(&s.b_mag_sf);
                g.b_cf.extend_from_slice(&s.b_cf);
                g.b_delta_coeffs.extend_from_slice(&s.b_delta_coeffs);
                g.b_non_orth_corr.extend_from_slice(&s.b_non_orth_corr);
                g.b_y.extend_from_slice(&s.b_y);
                g.b_weights.extend_from_slice(&s.b_weights);
            }
            host.geom64 = Some(Box::new(g));
        }

        let mut m = Self {
            host,
            regions: blocks,
            pairs: Vec::new(),
            interface_ranges: Vec::new(),
            report: InterfaceReport::default(),
            points: Vec::new(),
            faces: Vec::new(),
        };

        for req in interfaces {
            m.couple(req, tol)?;
        }

        m.host.build_cell_face_maps();
        Ok(m)
    }

    /// Attach the raw geometry every region was built from: §47.4's
    /// concatenation, over points and face polygons. Points are NOT merged
    /// across an interface - each region keeps its own copy - so region
    /// `r`'s point p lands at `P_r + p` with `P_r` the sum of the `n_points`
    /// of the regions before it, exactly the way `build` offsets cells and
    /// faces. The raw meshes stay the caller's (SPEC-LIT §49.3).
    ///
    /// Every region is checked BEFORE anything is written, so a refusal
    /// leaves `points`/`faces` empty.
    pub fn attach_points(&mut self, raws: &[&PolyMeshRaw]) -> Result<()> {
        if raws.len() != self.regions.len() {
            return Err(Error::Mesh(format!(
                "ThermalMesh::attach_points: {} raw meshes for {} regions",
                raws.len(),
                self.regions.len()
            )));
        }
        for (i, (r, raw)) in self.regions.iter().zip(raws).enumerate() {
            let checks = [
                (r.n_points, "points", raw.points.len()),
                (r.n_internal_faces + r.n_boundary_faces, "faces", raw.faces.len()),
                (r.n_internal_faces, "neighbours", raw.neighbour.len()),
                (r.n_internal_faces + r.n_boundary_faces, "owners", raw.owner.len()),
            ];
            for (want, what, got) in checks {
                if got != want {
                    return Err(Error::Mesh(format!(
                        "ThermalMesh::attach_points: region {i} ('{}') has {want} \
                         {what} but the raw mesh has {got}",
                        r.name
                    )));
                }
            }
        }

        let mut points = Vec::new();
        // §47.4's layout, over face polygons: every region's INTERNAL faces
        // first (in region order), then every region's boundary faces - so
        // region r's internal face f lands at `internal_face_offset_r + f`
        // and its boundary face bf at `n_if_total + boundary_face_offset_r +
        // bf`, aligned with `host.owner`/`host.b_face_cells`.
        let n_if_total: usize = self.regions.iter().map(|r| r.n_internal_faces).sum();
        let mut faces =
            vec![Vec::new(); n_if_total + self.host.n_boundary_faces];
        for (r, raw) in self.regions.iter().zip(raws) {
            let p_off = points.len() as Label;
            points.extend_from_slice(&raw.points);
            for (f, list) in raw.faces.iter().enumerate() {
                let global = if f < r.n_internal_faces {
                    r.internal_face_offset + f
                } else {
                    n_if_total + r.boundary_face_offset + (f - r.n_internal_faces)
                };
                faces[global] = list.iter().map(|&p| p + p_off).collect();
            }
        }
        self.points = points;
        self.faces = faces;
        Ok(())
    }

    /// The concatenated mesh as a `PolyMeshRaw`, ready for
    /// `io::vtu::write_vtu_points`: faces internal first (every region's own
    /// raw is internal first and the regions are in order), owners from
    /// `host.owner` then `host.b_face_cells`, patches verbatim - `couple`
    /// has already renamed them `<region>:<patch>` and re-kinded the
    /// interface ones, and `build_host_mesh` copies patches through without
    /// re-pairing anything but `Cyclic`.
    pub fn to_raw(&self) -> Result<PolyMeshRaw> {
        if self.points.is_empty() {
            return Err(Error::Mesh(
                "ThermalMesh::to_raw: no points were attached - call attach_points \
                 with every region's raw mesh first (SPEC-LIT §49.3)"
                    .to_string(),
            ));
        }
        let mut owner =
            Vec::with_capacity(self.host.n_internal_faces + self.host.n_boundary_faces);
        owner.extend_from_slice(&self.host.owner);
        owner.extend_from_slice(&self.host.b_face_cells);
        Ok(PolyMeshRaw {
            points: self.points.clone(),
            faces: self.faces.clone(),
            owner,
            neighbour: self.host.neighbour.clone(),
            patches: self.host.patches.clone(),
        })
    }

    fn patch_index(&self, region: usize, name: &str) -> Result<usize> {
        let block = self.regions.get(region).ok_or_else(|| {
            Error::Mesh(format!(
                "interface: region {region} does not exist ({} regions)",
                self.regions.len()
            ))
        })?;
        let want = format!("{}:{}", block.name, name);
        self.host
            .patches
            .iter()
            .enumerate()
            .skip(block.patch_offset)
            .take(block.n_patches)
            .find(|(_, p)| p.name == want)
            .map(|(i, _)| i)
            .ok_or_else(|| {
                let have: Vec<&str> = self
                    .host
                    .patches
                    .iter()
                    .skip(block.patch_offset)
                    .take(block.n_patches)
                    .map(|p| p.name.as_str())
                    .collect();
                Error::Mesh(format!(
                    "interface: region '{}' has no patch '{name}'. It has: {}",
                    block.name,
                    have.join(", ")
                ))
            })
    }

    /// Pair one interface, with every refusal SPEC-LIT §47.4 names.
    fn couple(&mut self, req: &InterfaceRequest, tol: PairingTolerances) -> Result<()> {
        let first_pair = self.pairs.len();
        if !(req.r_c >= 0.0) {
            return Err(Error::Mesh(format!(
                "interface {}/{} <-> {}/{}: Rc = {} is negative; a contact \
                 resistance cannot create heat",
                req.region_a, req.patch_a, req.region_b, req.patch_b, req.r_c
            )));
        }
        if req.region_a == req.region_b && req.patch_a == req.patch_b {
            return Err(Error::Mesh(format!(
                "interface: patch '{}' is coupled to itself",
                req.patch_a
            )));
        }

        let pa = self.patch_index(req.region_a, &req.patch_a)?;
        let pb = self.patch_index(req.region_b, &req.patch_b)?;

        let (sa, na) = (self.host.patches[pa].start, self.host.patches[pa].size);
        let (sb, nb) = (self.host.patches[pb].start, self.host.patches[pb].size);

        if na != nb {
            return Err(Error::Mesh(format!(
                "interface '{}' ({na} faces) <-> '{}' ({nb} faces): a conformal \
                 interface has the same number of faces on both sides. \
                 Non-conformal (AMI) interfaces are not implemented (SPEC-LIT \
                 47.4): the natural formulation scatters partial-face fluxes, \
                 which needs f64 atomics and is order-dependent",
                self.host.patches[pa].name, self.host.patches[pb].name
            )));
        }
        if na == 0 {
            return Err(Error::Mesh(format!(
                "interface '{}': the patch has no faces",
                self.host.patches[pa].name
            )));
        }

        // Pair by centroid. A host sort, once, at setup - SPEC-LIT 47.4. The
        // key is the rounded centroid so that two faces which ARE the same
        // face land next to each other whatever order the two meshes wrote
        // them in.
        //
        // SPEC-LIT §118.3: two passes. The first MEASURES on the f64 view
        // (`geom64` borrows `self.host`, so nothing is written while it is
        // alive) and refuses at the first face that fails; the second WRITES
        // what the first collected, in the same order. Every measurement is
        // f64 in both builds and meets the f64 limits of `tol`.
        struct Matched {
            bfa: usize,
            bfb: usize,
            dist: f64,
            area_err: f64,
            opp: f64,
            worst_orth: f64,
            aa: f64,
        }
        let matched: Vec<Matched> = {
            let g = self.host.geom64();
            let mut key_b: Vec<(usize, [i64; 3])> = (0..nb)
                .map(|k| (sb + k, centroid_key(g.b_cf[sb + k], tol.centroid)))
                .collect();
            key_b.sort_by_key(|&(_, k)| k);

            let mut used = vec![false; nb];
            let mut out = Vec::with_capacity(na);

            for k in 0..na {
                let bfa = sa + k;
                let key = centroid_key(g.b_cf[bfa], tol.centroid);

                // Any of the (up to 27) neighbouring keys can hold the match, so
                // search the quantised cell and its neighbours rather than only
                // the exact key.
                let mut best: Option<(usize, f64)> = None;
                for dx in -1..=1i64 {
                    for dy in -1..=1i64 {
                        for dz in -1..=1i64 {
                            let probe = [key[0] + dx, key[1] + dy, key[2] + dz];
                            let lo = key_b.partition_point(|&(_, kk)| kk < probe);
                            for &(bfb, kk) in key_b[lo..].iter() {
                                if kk != probe {
                                    break;
                                }
                                if used[bfb - sb] {
                                    continue;
                                }
                                let d = (g.b_cf[bfa] - g.b_cf[bfb]).mag();
                                if best.is_none_or(|(_, bd)| d < bd) {
                                    best = Some((bfb, d));
                                }
                            }
                        }
                    }
                }

                let scale = g.b_mag_sf[bfa].sqrt();
                let (bfb, dist) = best.ok_or_else(|| {
                    Error::Mesh(format!(
                        "interface '{}' face {k}: no face of '{}' lies within {} of its \
                         centre. A conjugate interface must be CONFORMAL and matched \
                         (SPEC-LIT 47.4); non-conformal (AMI) interfaces are not \
                         implemented",
                        self.host.patches[pa].name,
                        self.host.patches[pb].name,
                        tol.centroid * scale
                    ))
                })?;

                if dist > tol.centroid * scale {
                    return Err(Error::Mesh(format!(
                        "interface '{}' face {k}: nearest face of '{}' is {dist} away, \
                         tolerance {} - the two patches are not conformal",
                        self.host.patches[pa].name,
                        self.host.patches[pb].name,
                        tol.centroid * scale
                    )));
                }
                used[bfb - sb] = true;

                let (aa, ab) = (g.b_mag_sf[bfa], g.b_mag_sf[bfb]);
                let area_err = (aa - ab).abs() / aa;
                if area_err > tol.area {
                    return Err(Error::Mesh(format!(
                        "interface '{}' face {k}: areas {aa} and {ab} differ by {area_err} \
                         relative, tolerance {}. SPEC-LIT 47.2 uses side A's area on BOTH \
                         sides so the two coupled matrix entries are bitwise equal, which \
                         is only defensible while the two areas agree",
                        self.host.patches[pa].name, tol.area
                    )));
                }

                let nfa = g.b_sf[bfa].normalised();
                let nfb = g.b_sf[bfb].normalised();
                let opp = nfa.dot(nfb);
                if opp > -1.0 + tol.normal {
                    return Err(Error::Mesh(format!(
                        "interface '{}' face {k}: the two face normals have n_A . n_B = \
                         {opp}, not -1. The faces are the same face seen from opposite \
                         sides, so their outward normals must be opposed",
                        self.host.patches[pa].name
                    )));
                }

                let mut worst_orth: f64 = 0.0;
                for (bf, nf) in [(bfa, nfa), (bfb, nfb)] {
                    let d = g.b_cf[bf] - g.c[self.host.b_face_cells[bf] as usize];
                    let dm = d.mag();
                    if !(dm > 0.0) {
                        return Err(Error::Mesh(format!(
                            "interface face {bf}: the cell centre lies on the face"
                        )));
                    }
                    worst_orth = worst_orth.max(1.0 - nf.dot(d) / dm);
                }
                if worst_orth > tol.non_orth {
                    return Err(Error::Mesh(format!(
                        "interface '{}' face {k}: the cell-to-face offset leans {:.3} deg \
                         off the face normal, limit {:.3} deg. SPEC-LIT 47.3 SUPPRESSES \
                         the non-orthogonal correction on an interface face - across it \
                         kappa and grad T are both discontinuous, so neither the coupled \
                         interpolation nor the one-sided gradient is defensible - and \
                         this is the gate that keeps the suppression harmless. Use a \
                         conformal, near-orthogonal interface mesh",
                        self.host.patches[pa].name,
                        (1.0 - worst_orth).clamp(-1.0, 1.0).acos().to_degrees(),
                        (1.0 - tol.non_orth).clamp(-1.0, 1.0).acos().to_degrees(),
                    )));
                }

                out.push(Matched { bfa, bfb, dist, area_err, opp, worst_orth, aa });
            }
            out
        };

        let mut report = std::mem::take(&mut self.report);

        for p in &matched {
            let (bfa, bfb) = (p.bfa, p.bfb);
            report.worst_centroid = report.worst_centroid.max(p.dist as Scalar);
            report.worst_area = report.worst_area.max(p.area_err as Scalar);
            report.worst_normal = report.worst_normal.max((p.opp + 1.0) as Scalar);
            report.worst_non_orth = report.worst_non_orth.max(p.worst_orth as Scalar);
            report.total_area = (wide(report.total_area) + p.aa) as Scalar;
            report.n_pairs += 1;

            let ca = self.host.b_face_cells[bfa];
            let cb = self.host.b_face_cells[bfb];

            self.host.b_kind[bfa] = PatchKind::Interface as Label;
            self.host.b_kind[bfb] = PatchKind::Interface as Label;
            self.host.b_nbr_cell[bfa] = cb;
            self.host.b_nbr_cell[bfb] = ca;
            // SPEC-LIT §48.3: the FACE pairing too, so the symmetry check can
            // compare the two halves of the one coupled matrix entry.
            self.host.b_nbr_face[bfa] = bfb as Label;
            self.host.b_nbr_face[bfb] = bfa as Label;
            // The couple is one face folded in half. Its weight is only ever
            // read by a kernel branch an interface face does not take, but a
            // geometric value is still the honest thing to leave there.
            self.host.b_weights[bfa] = 0.5;
            self.host.b_weights[bfb] = 0.5;
            // SPEC-LIT §118.3: the same write into the f64 shadow, or the
            // shadow would no longer round to the stored array and the whole
            // view would fall back to widening it.
            #[cfg(feature = "single")]
            if let Some(g) = self.host.geom64.as_mut() {
                g.b_weights[bfa] = 0.5;
                g.b_weights[bfb] = 0.5;
            }

            self.pairs.push(InterfacePair {
                bf_a: bfa as Label,
                bf_b: bfb as Label,
                r_c: req.r_c,
            });
        }

        self.host.patches[pa].kind = PatchKind::Interface;
        self.host.patches[pb].kind = PatchKind::Interface;
        self.host.patches[pa].nbr_patch = Some(pb);
        self.host.patches[pb].nbr_patch = Some(pa);
        self.interface_ranges.push((
            format!(
                "{} <-> {}",
                self.host.patches[pa].name, self.host.patches[pb].name
            ),
            first_pair..self.pairs.len(),
        ));
        self.report = report;
        Ok(())
    }

    /// The flattened boundary-face range of one region's patch.
    ///
    /// The concatenated mesh renames patches `<region>:<patch>`, so a caller
    /// that knows a region's own patch name can still find its faces.
    pub fn patch_range(&self, region: usize, name: &str) -> Result<std::ops::Range<usize>> {
        let p = self.patch_index(region, name)?;
        let pi = &self.host.patches[p];
        Ok(pi.start..pi.start + pi.size)
    }

    /// `[n_cells]` region index of every cell - what the per-cell property
    /// arrays are built from.
    pub fn cell_region(&self) -> Vec<Label> {
        let mut r = vec![0 as Label; self.host.n_cells];
        for (i, block) in self.regions.iter().enumerate() {
            for c in block.cells() {
                r[c] = i as Label;
            }
        }
        r
    }

    /// `[n_bf]` `true` on a face this thermal mesh couples.
    pub fn interface_faces(&self) -> Vec<bool> {
        let mut f = vec![false; self.host.n_boundary_faces];
        for p in &self.pairs {
            f[p.bf_a as usize] = true;
            f[p.bf_b as usize] = true;
        }
        f
    }

    /// SPEC-LIT §93.1: the entries of a concatenated assembly that belong to
    /// ONE region, downloaded. The three offset/count pairs of
    /// [`ThermalRegion`] slice the six arrays of `a`; the region's boundary
    /// faces come with their `PatchKind::Interface` mask, because Gate 93-A
    /// compares the boundary coefficients only on the faces that are NOT
    /// interface faces (on those the union's Robin triple and a single
    /// region's ordinary patch differ by construction - §47.2).
    ///
    /// `Err` on a region index out of range.
    pub fn region_rows(&self, gpu: &Gpu, a: &GpuLduMatrix, region: usize) -> Result<RegionRows> {
        let Some(r) = self.regions.get(region) else {
            return Err(Error::Config(format!(
                "region_rows: region {region} out of range ({} regions)",
                self.regions.len()
            )));
        };
        let (c0, c1) = (r.cell_offset, r.cell_offset + r.n_cells);
        let (f0, f1) = (
            r.internal_face_offset,
            r.internal_face_offset + r.n_internal_faces,
        );
        let (b0, b1) = (
            r.boundary_face_offset,
            r.boundary_face_offset + r.n_boundary_faces,
        );
        let diag = gpu.download(&a.diag)?;
        let upper = gpu.download(&a.upper)?;
        let lower = gpu.download(&a.lower)?;
        let source = gpu.download(&a.source)?;
        let internal_coeffs = gpu.download(&a.internal_coeffs)?;
        let boundary_coeffs = gpu.download(&a.boundary_coeffs)?;
        Ok(RegionRows {
            diag: diag[c0..c1].to_vec(),
            source: source[c0..c1].to_vec(),
            upper: upper[f0..f1].to_vec(),
            lower: lower[f0..f1].to_vec(),
            internal_coeffs: internal_coeffs[b0..b1].to_vec(),
            boundary_coeffs: boundary_coeffs[b0..b1].to_vec(),
            interface_face: (b0..b1)
                .map(|bf| self.host.b_kind[bf] == PatchKind::Interface as Label)
                .collect(),
        })
    }
}

/// SPEC-LIT §93.1: the entries of a concatenated assembly that belong to ONE
/// region, downloaded.
#[derive(Debug, Clone)]
pub struct RegionRows {
    pub diag: Vec<Scalar>,
    pub source: Vec<Scalar>,
    pub upper: Vec<Scalar>,
    pub lower: Vec<Scalar>,
    pub internal_coeffs: Vec<Scalar>,
    pub boundary_coeffs: Vec<Scalar>,
    /// Per boundary face of the region: `b_kind == PatchKind::Interface`.
    pub interface_face: Vec<bool>,
}

/// `Ok(None)` when every entry agrees in every bit (`to_bits()`),
/// `Ok(Some((n_differing, first_index)))` otherwise; `Err` when the lengths
/// differ. Gate 93-A's comparator (SPEC-LIT §93.8): a bitwise claim has no
/// tolerance argument to weaken.
pub fn bitwise_mismatch(got: &[Scalar], want: &[Scalar]) -> Result<Option<(usize, usize)>> {
    if got.len() != want.len() {
        return Err(Error::Config(format!(
            "bitwise_mismatch: {} entries against {}",
            got.len(),
            want.len()
        )));
    }
    let (mut n, mut first) = (0usize, usize::MAX);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if g.to_bits() != w.to_bits() {
            n += 1;
            if first == usize::MAX {
                first = i;
            }
        }
    }
    Ok(if n == 0 { None } else { Some((n, first)) })
}

/// SPEC-LIT §93.8: the entries of `a` on NON-interface boundary faces,
/// compacted, with a map back to the ORIGINAL boundary-face index
/// (`out.1[j]` is the boundary face `out.0[j]` came from). `Err` when
/// `a.len() != interface_face.len()`.
pub fn non_interface_entries(
    a: &[Scalar],
    interface_face: &[bool],
) -> Result<(Vec<Scalar>, Vec<usize>)> {
    if a.len() != interface_face.len() {
        return Err(Error::Config(format!(
            "non_interface_entries: {} values against {} interface flags",
            a.len(),
            interface_face.len()
        )));
    }
    let (mut v, mut idx) = (Vec::new(), Vec::new());
    for (i, (&x, &is_interface)) in a.iter().zip(interface_face).enumerate() {
        if !is_interface {
            v.push(x);
            idx.push(i);
        }
    }
    Ok((v, idx))
}

/// Quantise a face centre so that two faces which are the same face hash
/// together. The bucket is the pairing tolerance itself, and the search
/// probes the 27 neighbouring buckets, so a match that straddles a bucket
/// boundary is still found. Evaluated in f64 on the `geom64` view, in both
/// builds (SPEC-LIT §118.3).
fn centroid_key(c: DVec3, tol: f64) -> [i64; 3] {
    let h = if tol > 0.0 { tol } else { 1e-9 };
    [
        (c.x / h).floor() as i64,
        (c.y / h).floor() as i64,
        (c.z / h).floor() as i64,
    ]
}

// ==========================================================================
//  §46.2, §46.3  The conduction coefficients
// ==========================================================================

/// A `Scalar` widened to the f64 the setup guards compute in: exact, and the
/// identity in the f64 build. Spelled once, behind an `allow`, because the
/// f64 lint set calls an identity conversion useless at every call site
/// (the house clippy gate counts diagnostics).
#[allow(clippy::useless_conversion)]
#[inline]
fn wide(x: Scalar) -> f64 {
    f64::from(x)
}

/// `K . v` for a symmetric conductivity tensor, in f64 (SPEC-LIT §118.3):
/// each component of `K` is widened exactly, then the product is formed in
/// the order it always was.
#[inline]
fn k_dot(k: Tensor, v: DVec3) -> DVec3 {
    DVec3::new(
        wide(k.xx) * v.x + wide(k.xy) * v.y + wide(k.xz) * v.z,
        wide(k.yx) * v.x + wide(k.yy) * v.y + wide(k.yz) * v.z,
        wide(k.zx) * v.x + wide(k.zy) * v.y + wide(k.zz) * v.z,
    )
}

/// The one-sided conductance of a face as seen from one cell -
/// SPEC-LIT (S46.4)/(S46.5).
///
/// ```text
/// E    = K Sf                      the effective area vector
/// Dhat = (E . E)/(E . d)           the two-point conductance, W/K
/// ```
///
/// `d` is the offset from that cell's centre to the face centre. Returns
/// `(Dhat, alignment, residual)` where
///
/// ```text
/// alignment = (E . d)/(|E| |d|)                    must be > 0
/// residual  = |E - Dhat nf (nf . d)| / (Dhat |d|)  the (S46.7) term this
///                                                  discretisation cannot carry
/// ```
///
/// `residual` is **identically zero** whenever `E` is parallel to the face
/// normal - which covers every isotropic `K` on any mesh, and every diagonal
/// `K` on an axis-aligned hexahedral one. That is exactly the supported
/// configuration of §46.4, and the number is what the refusal quotes.
///
/// All three numbers are f64 in both builds (SPEC-LIT §118.3): the caller
/// hands in the `geom64` view's `Sf` and `d`, so what the f32 build measures
/// here is f64 round-off and not one ulp at 1 in f32.
fn one_sided_conductance(k: Tensor, sf: DVec3, d: DVec3) -> (f64, f64, f64) {
    let e = k_dot(k, sf);
    let ee = e.dot(e);
    let ed = e.dot(d);
    let (me, md) = (ee.sqrt(), d.mag());
    if !(ed > 0.0) || !(me > 0.0) || !(md > 0.0) {
        return (0.0, if me > 0.0 && md > 0.0 { ed / (me * md) } else { 0.0 }, f64::INFINITY);
    }
    let dhat = ee / ed;
    let nf = sf.normalised();
    let r = e - nf * (dhat * nf.dot(d));
    (dhat, ed / (me * md), r.mag() / (dhat * md))
}

/// The static conduction coefficients of a thermal mesh -
/// SPEC-LIT §46.2/§46.3.
///
/// Computed on the host and uploaded: for a fixed mesh and a fixed `K`
/// they are as static as the mesh geometry. A `kappa` or `c` that is a
/// curve in `T` is rebuilt between two outer passes by
/// [`Conduction::rebuild`], from the same face arithmetic - SPEC-LIT
/// §100.6.
#[derive(Debug, Clone)]
pub struct Conduction {
    /// `[n_internal_faces]` the `gammaMagSf` argument of
    /// [`fv::fvm_laplacian`], i.e. `Dhat_f / deltaCoeffs[f]`.
    pub gamma_mag_sf: Vec<Scalar>,
    /// `[n_bf]` the same on the boundary.
    pub b_gamma_mag_sf: Vec<Scalar>,
    /// `[n_bf]` the cell-centre-to-face conductance `C = Dhat_b/|Sf|`,
    /// W/(m^2 K) - what the interface triple of §47.2 is built from.
    pub b_conductance: Vec<Scalar>,
    /// `[n_cells]` `rho_s c_s`, the `fvm_ddt_rho` weight.
    pub rho_c: Vec<Scalar>,
    /// The worst `(E . d)/(|E||d|)` over every face, §46.4.
    pub worst_alignment: Scalar,
    /// The worst anisotropy residual (S46.7), §46.4.
    pub worst_residual: Scalar,
}

/// How far off `residual` may be before the tensor path is refused.
///
/// Not a tuning knob: (S46.7) is *identically* zero in the supported
/// configuration, so anything above round-off means the case is off it. The
/// threshold is loose enough that a mesh generator's last-bit noise on `Sf`
/// and `C` cannot trip it and tight enough that a one-degree rotation of `K`
/// (residual ~ 1.7e-2) cannot pass.
///
/// The residual is measured in f64 on the [`HostMesh::geom64`] view in both
/// builds and compared with this f64 number, so the f32 build's floor is f64
/// round-off (about `2e-16`), not f32's `2^-23` (SPEC-LIT §118.3).
pub const ANISOTROPY_RESIDUAL_LIMIT: f64 = 1.0e-10;

/// The face half of [`Conduction::build`] and [`Conduction::rebuild`]:
/// both face loops, the two §46.4 metrics, and the faces they peak on.
struct Faces {
    gamma_mag_sf: Vec<Scalar>,
    b_gamma_mag_sf: Vec<Scalar>,
    b_conductance: Vec<Scalar>,
    /// The two §46.4 metrics are f64 in both builds (SPEC-LIT §118.3).
    worst_alignment: f64,
    worst_residual: f64,
    align_face: (usize, bool),
    resid_face: (usize, bool),
}

impl Conduction {
    /// The face half of [`Conduction::build`] and [`Conduction::rebuild`]:
    /// both face loops, the two §46.4 metrics, and the faces they peak on.
    ///
    /// SPEC-LIT §118.3: every number is computed in f64 on the
    /// [`HostMesh::geom64`] view, and each coefficient stored in a `Scalar`
    /// array is rounded ONCE, at the store.
    fn faces(m: &ThermalMesh, k: &[Tensor]) -> Faces {
        let h = &m.host;
        let g = h.geom64();
        let mut gamma_mag_sf = vec![0.0 as Scalar; h.n_internal_faces];
        let mut b_gamma_mag_sf = vec![0.0 as Scalar; h.n_boundary_faces];
        let mut b_conductance = vec![0.0 as Scalar; h.n_boundary_faces];
        let mut worst_alignment = f64::INFINITY;
        let mut worst_residual: f64 = 0.0;
        // The two metrics can peak on different faces, and a message that
        // names the wrong one sends the reader to the wrong place.
        let mut align_face = (0usize, false);
        let mut resid_face = (0usize, false);

        for f in 0..h.n_internal_faces {
            let (o, n) = (h.owner[f] as usize, h.neighbour[f] as usize);
            let sf = g.sf[f];
            let cf = g.cf[f];

            let (dp, ap, rp) = one_sided_conductance(k[o], sf, cf - g.c[o]);
            let (dn, an, rn) = one_sided_conductance(k[n], sf, g.c[n] - cf);

            if ap.min(an) < worst_alignment {
                worst_alignment = ap.min(an);
                align_face = (f, false);
            }
            if rp.max(rn) > worst_residual {
                worst_residual = rp.max(rn);
                resid_face = (f, false);
            }

            let dhat = if dp > 0.0 && dn > 0.0 {
                1.0 / (1.0 / dp + 1.0 / dn)
            } else {
                0.0
            };
            let delta = g.delta_coeffs[f];
            gamma_mag_sf[f] = (if delta > 0.0 { dhat / delta } else { 0.0 }) as Scalar;
        }

        for bf in 0..h.n_boundary_faces {
            let c = h.b_face_cells[bf] as usize;
            let sf = g.b_sf[bf];
            let (dhat, a, r) = one_sided_conductance(k[c], sf, g.b_cf[bf] - g.c[c]);

            if a < worst_alignment {
                worst_alignment = a;
                align_face = (bf, true);
            }
            if r > worst_residual {
                worst_residual = r;
                resid_face = (bf, true);
            }

            let delta = g.b_delta_coeffs[bf];
            b_gamma_mag_sf[bf] = (if delta > 0.0 { dhat / delta } else { 0.0 }) as Scalar;
            let mag = g.b_mag_sf[bf];
            b_conductance[bf] = (if mag > 0.0 { dhat / mag } else { 0.0 }) as Scalar;
        }
        Faces {
            gamma_mag_sf,
            b_gamma_mag_sf,
            b_conductance,
            worst_alignment,
            worst_residual,
            align_face,
            resid_face,
        }
    }

    /// §46.4's two refusals, on the metrics [`Self::faces`] measured.
    fn refuse_faces(f: &Faces) -> Result<()> {
        let (worst_alignment, worst_residual, align_face, resid_face) =
            (f.worst_alignment, f.worst_residual, f.align_face, f.resid_face);
        // SPEC-LIT 46.4's refusal. Both numbers are measured over every face
        // and both are quoted, because a case that fails one usually fails it
        // for a reason the other number explains.
        let name = |(f, b): (usize, bool)| {
            if b {
                format!("boundary face {f}")
            } else {
                format!("internal face {f}")
            }
        };
        if !(worst_alignment > 0.0) {
            return Err(Error::Config(format!(
                "conduction: the effective area vector K.Sf is not aligned with the \
                 cell-to-face offset - min (E.d)/(|E||d|) = {worst_alignment} at {}. \
                 The two-point flux loses positivity there and the deferred \
                 correction is not guaranteed to converge (SPEC-LIT 46.4). A face of \
                 zero area, or a cell centre lying ON its own face, reads the same \
                 way and is a broken mesh rather than a conductivity problem - check \
                 `HostMesh::check` first. Otherwise: use an isotropic kappaSolid, or \
                 a mesh aligned with the conductivity axes",
                name(align_face)
            )));
        }
        if worst_residual > ANISOTROPY_RESIDUAL_LIMIT {
            return Err(Error::Config(format!(
                "conduction: the anisotropy residual |E - Dhat n (n.d)|/(Dhat |d|) is \
                 {worst_residual} at {}, limit {ANISOTROPY_RESIDUAL_LIMIT} (the worst \
                 alignment on this mesh is {worst_alignment}, at {}). That term is \
                 the part of the anisotropic flux this two-point discretisation has \
                 nowhere to put (SPEC-LIT 46.4, S46.7): it vanishes exactly when the \
                 FACE NORMAL is an eigenvector of K, which covers an isotropic K on \
                 any mesh and a mesh-axis-diagonal K on a mesh whose faces are \
                 axis-aligned. Off that, a full tensor needs a multipoint (MPFA, \
                 Aavatsmark 2002) or a nonlinear monotone (Lipnikov et al. 2007) flux \
                 approximation, neither of which fits the one-off-diagonal-per-face \
                 matrix this solver assembles, so it is refused rather than \
                 approximated. Use an isotropic kappaSolid, or align the mesh with \
                 the conductivity axes",
                name(resid_face),
                name(align_face)
            )));
        }
        Ok(())
    }

    /// Build the coefficients for a thermal mesh whose cells carry `k` and
    /// `rho c` per region.
    ///
    /// The face conductance is the **series** of the two one-sided
    /// conductances,
    ///
    /// ```text
    /// 1/Dhat_f = 1/Dhat_P + 1/Dhat_N
    /// ```
    ///
    /// which is SPEC-LIT (S46.2) - Patankar's harmonic interface
    /// conductivity - and (S46.5)'s tensor form at once. For an isotropic `K`
    /// it reduces algebraically to `|Sf|/(d_P/k_P + d_N/k_N)`, which is
    /// exactly `k_f |Sf| Delta_f` with `k_f` the harmonically interpolated
    /// conductivity; for a uniform `K` it reduces to `k |Sf| Delta_f`. One
    /// expression covers the multi-material case and the anisotropic case and
    /// needs no branch.
    pub fn build(m: &ThermalMesh, k: &[Tensor], rho_c: Vec<Scalar>) -> Result<Self> {
        let h = &m.host;
        if k.len() != h.n_cells || rho_c.len() != h.n_cells {
            return Err(Error::Config(format!(
                "Conduction::build: the mesh has {} cells but k has {} entries and \
                 rho_c has {}",
                h.n_cells,
                k.len(),
                rho_c.len()
            )));
        }

        let f = Self::faces(m, k);
        Self::refuse_faces(&f)?;
        Ok(Self {
            gamma_mag_sf: f.gamma_mag_sf,
            b_gamma_mag_sf: f.b_gamma_mag_sf,
            b_conductance: f.b_conductance,
            rho_c,
            worst_alignment: f.worst_alignment as Scalar,
            worst_residual: f.worst_residual as Scalar,
        })
    }

    /// SPEC-LIT §100.6: the per-iteration half. The face arithmetic of
    /// [`Self::build`] on new per-cell tensors and `rho c`, written over
    /// this one in place and refused exactly where `build` refuses; a
    /// rebuild from the tensors a build was made from is that build to
    /// the bit.
    pub fn rebuild(&mut self, m: &ThermalMesh, k: &[Tensor], rho_c: &[Scalar]) -> Result<()> {
        let h = &m.host;
        if k.len() != h.n_cells || rho_c.len() != h.n_cells {
            return Err(Error::Config(format!(
                "Conduction::rebuild: the mesh has {} cells but k has {} entries and \
                 rho_c has {}",
                h.n_cells,
                k.len(),
                rho_c.len()
            )));
        }
        let f = Self::faces(m, k);
        Self::refuse_faces(&f)?;
        self.gamma_mag_sf = f.gamma_mag_sf;
        self.b_gamma_mag_sf = f.b_gamma_mag_sf;
        self.b_conductance = f.b_conductance;
        self.rho_c.clear();
        self.rho_c.extend_from_slice(rho_c);
        self.worst_alignment = f.worst_alignment as Scalar;
        self.worst_residual = f.worst_residual as Scalar;
        Ok(())
    }

    /// The common case: one material per region.
    pub fn uniform_per_region(
        m: &ThermalMesh,
        materials: &[SolidMaterial],
    ) -> Result<Self> {
        if materials.len() != m.regions.len() {
            return Err(Error::Config(format!(
                "Conduction::uniform_per_region: {} regions but {} materials",
                m.regions.len(),
                materials.len()
            )));
        }
        for mat in materials {
            mat.validate()?;
        }
        let mut k = vec![Tensor::ZERO; m.host.n_cells];
        let mut rho_c = vec![0.0 as Scalar; m.host.n_cells];
        for (block, mat) in m.regions.iter().zip(materials) {
            let kt = mat.k.tensor();
            let rc = mat.rho_c();
            for c in block.cells() {
                k[c] = kt;
                rho_c[c] = rc;
            }
        }
        Self::build(m, &k, rho_c)
    }
}

// ==========================================================================
//  §47.2  The interface, on the device
// ==========================================================================

struct ChtKernels {
    triples: CudaFunction,
    flux: CudaFunction,
}

impl ChtKernels {
    fn new(gpu: &Gpu) -> Result<Self> {
        let k = KernelSet::new(gpu, crate::kernels::CHT)?;
        Ok(Self {
            triples: k.func("chtInterfaceTriples")?,
            flux: k.func("chtInterfaceFlux")?,
        })
    }
}

/// The interface heat flux on each side, and what it says about the coupling.
#[derive(Debug, Clone, Copy, Default)]
pub struct InterfaceFlux {
    /// Heat flowing INTO region A across the interface, W.
    pub into_a: Scalar,
    /// Heat flowing INTO region B, W.
    pub into_b: Scalar,
    /// `sum |q_A|`, the scale the imbalance is measured against.
    pub scale: Scalar,
}

impl InterfaceFlux {
    /// SPEC-LIT §47.12 Gate 4. Round-off, and asserted as such.
    pub fn imbalance(&self) -> Scalar {
        if self.scale > 0.0 {
            (self.into_a + self.into_b).abs() / self.scale
        } else {
            0.0
        }
    }
}

/// Every conjugate interface of one thermal mesh, on the device.
pub struct ConjugateInterfaces {
    k: ChtKernels,
    solk: SolverKernels,
    n_pairs: usize,
    face_a: DevBuf<Label>,
    face_b: DevBuf<Label>,
    r_c: DevBuf<Scalar>,
    q_a: DevBuf<Scalar>,
    q_b: DevBuf<Scalar>,
    mag_a: DevBuf<Scalar>,
    partials: DevBuf<Acc>,
    out: DevBuf<Scalar>,
}

impl ConjugateInterfaces {
    pub fn new(gpu: &Gpu, m: &ThermalMesh) -> Result<Self> {
        let n = m.pairs.len();
        let face_a: Vec<Label> = m.pairs.iter().map(|p| p.bf_a).collect();
        let face_b: Vec<Label> = m.pairs.iter().map(|p| p.bf_b).collect();
        let r_c: Vec<Scalar> = m.pairs.iter().map(|p| p.r_c).collect();
        let mag_a: Vec<Scalar> = m
            .pairs
            .iter()
            .map(|p| m.host.b_mag_sf[p.bf_a as usize])
            .collect();

        let nparts = solver::reduce_partitions(n.max(1));
        Ok(Self {
            k: ChtKernels::new(gpu)?,
            solk: SolverKernels::new(gpu)?,
            n_pairs: n,
            face_a: gpu.upload(&face_a)?,
            face_b: gpu.upload(&face_b)?,
            r_c: gpu.upload(&r_c)?,
            q_a: gpu.zeros(n.max(1))?,
            q_b: gpu.zeros(n.max(1))?,
            mag_a: gpu.upload(&mag_a)?,
            partials: gpu.zeros(nparts.max(1))?,
            out: gpu.zeros(1)?,
        })
    }

    pub fn n_pairs(&self) -> usize {
        self.n_pairs
    }

    /// Per-pair contact resistance, m^2 K/W. Uniform, zonal or a field -
    /// SPEC-LIT §47.5.
    pub fn set_contact_resistance(&mut self, gpu: &Gpu, r_c: &[Scalar]) -> Result<()> {
        if r_c.len() != self.n_pairs {
            return Err(Error::Config(format!(
                "set_contact_resistance: {} pairs but {} values",
                self.n_pairs,
                r_c.len()
            )));
        }
        if let Some(bad) = r_c.iter().find(|v| !(**v >= 0.0)) {
            return Err(Error::Config(format!(
                "set_contact_resistance: Rc = {bad} is negative; a contact \
                 resistance cannot create heat"
            )));
        }
        gpu.write(&mut self.r_c, r_c)
    }

    /// Rewrite both sides' Robin triples and override `b_gamma_mag_sf` -
    /// SPEC-LIT (S47.5), (S47.8), (S47.9).
    ///
    /// **One launch**, writing both sides from one `h_G` and one `|Sf|`. That
    /// is what makes the two assembled fluxes cancel bitwise (§47.2
    /// consequence 2), and it is a requirement of the design, not an
    /// optimisation.
    ///
    /// On the faces it touches, `b_gamma_mag_sf` comes out holding
    /// `h_G |Sf|` - the coupled matrix coefficient itself, W/K - rather than
    /// `gamma |Sf|`. `fvLapBoundary`'s `OFPATCH_INTERFACE` branch takes it
    /// that way, and it is the only thing that reads it there. See that
    /// branch's own note for why the delta round trip was removed.
    ///
    /// Runs BEFORE the assembly and AFTER whatever produced `cond` on each
    /// side (the static solid conductance of [`Conduction`], or
    /// `wfThermalConductance` on a wall-function fluid face).
    pub fn update(
        &self,
        gpu: &Gpu,
        t: &mut GpuScalarField,
        m: &GpuMesh,
        cond: &DevBuf<Scalar>,
        b_gamma_mag_sf: &mut DevBuf<Scalar>,
    ) -> Result<()> {
        if self.n_pairs == 0 {
            return Ok(());
        }
        if cond.len() != m.n_boundary_faces || b_gamma_mag_sf.len() != m.n_boundary_faces {
            return Err(Error::Config(format!(
                "ConjugateInterfaces::update: the mesh has {} boundary faces, cond \
                 has {} and bGammaMagSf has {}",
                m.n_boundary_faces,
                cond.len(),
                b_gamma_mag_sf.len()
            )));
        }
        let nl = self.n_pairs as Label;
        let f = self.k.triples.clone();
        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(&mut t.fr)
                .arg(&mut t.ref_value)
                .arg(&mut t.ref_grad)
                .arg(&mut *b_gamma_mag_sf)
                .arg(&t.f)
                .arg(cond)
                .arg(&self.r_c)
                .arg(&self.face_a)
                .arg(&self.face_b)
                .arg(&m.b_face_cells)
                .arg(&m.b_mag_sf)
                .arg(&nl)
                .launch(cfg_for(self.n_pairs))?;
        }
        Ok(())
    }

    /// The heat crossing the interface, measured on each side independently
    /// from that side's own conductance and value fraction - SPEC-LIT §47.12
    /// Gate 4.
    ///
    /// The triples must be current: call after [`Self::update`] (or after
    /// [`ConjugateHeat::update_interfaces`], which does both).
    pub fn flux(
        &mut self,
        gpu: &Gpu,
        t: &GpuScalarField,
        m: &GpuMesh,
        cond: &DevBuf<Scalar>,
    ) -> Result<InterfaceFlux> {
        if self.n_pairs == 0 {
            return Ok(InterfaceFlux::default());
        }
        let nl = self.n_pairs as Label;
        let f = self.k.flux.clone();
        unsafe {
            gpu.stream()
                .launch_builder(&f)
                .arg(&mut self.q_a)
                .arg(&mut self.q_b)
                .arg(&t.f)
                .arg(&t.fr)
                .arg(cond)
                .arg(&self.face_a)
                .arg(&self.face_b)
                .arg(&m.b_face_cells)
                .arg(&m.b_mag_sf)
                .arg(&nl)
                .launch(cfg_for(self.n_pairs))?;
        }

        let n = self.n_pairs;
        solver::device_sum(gpu, &self.solk, &mut self.out, &self.q_a, &mut self.partials, n)?;
        let into_a = gpu.download(&self.out)?[0];
        solver::device_sum(gpu, &self.solk, &mut self.out, &self.q_b, &mut self.partials, n)?;
        let into_b = gpu.download(&self.out)?[0];
        solver::device_sum_mag(gpu, &self.solk, &mut self.out, &self.q_a, &mut self.partials, n)?;
        let scale = gpu.download(&self.out)?[0];

        Ok(InterfaceFlux { into_a, into_b, scale })
    }

    /// `mag_sf` of side A, the one area both sides use. Exposed for the
    /// tests that check the coupled matrix entries.
    pub fn area(&self) -> &DevBuf<Scalar> {
        &self.mag_a
    }

    /// The per-pair heat flows the last [`Self::flux`] computed, `(into_a,
    /// into_b)`, W. A mesh with several interfaces wants them reported one by
    /// one; [`InterfaceFlux`] is the sum over all of them.
    pub fn per_pair_flux(&self, gpu: &Gpu) -> Result<(Vec<Scalar>, Vec<Scalar>)> {
        if self.n_pairs == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut a = gpu.download(&self.q_a)?;
        let mut b = gpu.download(&self.q_b)?;
        a.truncate(self.n_pairs);
        b.truncate(self.n_pairs);
        Ok((a, b))
    }
}

// ==========================================================================
//  The conduction solver the gates run
// ==========================================================================

/// What a conjugate conduction solve is told.
#[derive(Debug, Clone)]
pub struct ConjugateControls {
    /// `DdtCoeffs::ZERO` is the steady (quasi-steady-solid) case -
    /// SPEC-LIT §46.1. It is a control flag, not a second code path.
    pub ddt: DdtCoeffs,
    pub relax: Scalar,
    pub n_non_orth_correctors: usize,
    pub solver: SolverControls,
}

impl Default for ConjugateControls {
    fn default() -> Self {
        Self {
            ddt: DdtCoeffs::ZERO,
            relax: 1.0,
            n_non_orth_correctors: 0,
            solver: SolverControls {
                tolerance: 1e-14,
                rel_tol: 0.0,
                max_iter: 5000,
                ..SolverControls::default()
            },
        }
    }
}

/// What one [`ConjugateHeat::correct`] did: the global solve, and SPEC-LIT
/// §8.4 applied to each region's own rows (the ranged reduction of
/// `solver::residual_ranged`). `regions` is empty when
/// `SolverControls::report_residuals` is off - the per-region numbers cost a
/// host round-trip each and are refused inside a capture the same way the
/// global residual is.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConjugatePerformance {
    pub global: SolverPerformance,
    /// One per `ThermalMesh::regions`, in that order. `initial_residual`/
    /// `final_residual` are the region's own §8.4 numbers before and after
    /// the linear solve; `n_iterations` is the global count (there is one
    /// solve); `converged` is `finish_solve`'s `abs || rel` criterion on the
    /// region's own numbers.
    pub regions: Vec<SolverPerformance>,
}

impl ConjugatePerformance {
    /// True only when the global solve converged AND every region was
    /// measured AND met the criterion. An unmeasured run
    /// (`report_residuals` off) is `false`: "not looked at" is not
    /// "converged" (the rule `SolverPerformance::converged` already
    /// follows).
    pub fn all_converged(&self) -> bool {
        self.global.converged
            && self.regions.iter().all(|r| r.converged)
            && !self.regions.is_empty()
    }
}

/// `(rho c) dT/dt = div(K grad T) + q'''` over a concatenated fluid+solid
/// mesh, with the interface of §47 - SPEC-LIT (S46.1) and (S47.10) with the
/// convective term left out.
///
/// This is the CONDUCTION half of (S47.10). The advective term and the
/// fluid-only sources belong to [`crate::energy::Energy`], which this work
/// deliberately does not modify: every existing thermal answer is therefore
/// unchanged by construction rather than by argument (SPEC-LIT §47.11). What
/// this type is for is the solid regions, the interface, and every gate in
/// §46.7 and §47.12 that does not need a flow field.
pub struct ConjugateHeat<'m> {
    m: &'m GpuMesh,
    t: GpuScalarField,
    a: GpuLduMatrix,
    ctrl: ConjugateControls,

    rho_c: DevBuf<Scalar>,
    gamma_mag_sf: DevBuf<Scalar>,
    /// Rewritten every `correct` from [`Self::b_gamma_base`] and then
    /// overridden on interface faces (S47.9). Kept separate so the override
    /// cannot accumulate.
    b_gamma_mag_sf: DevBuf<Scalar>,
    b_gamma_base: DevBuf<Scalar>,
    b_cond: DevBuf<Scalar>,
    q: DevBuf<Scalar>,
    /// SPEC-LIT §100.12's `S_P`, W/(m^3 K), `<= 0` per cell; assembled only
    /// once [`Self::set_implicit_source`] has been called.
    sp: DevBuf<Scalar>,
    implicit: bool,
    grad_t: DevBuf<Vec3>,

    interfaces: ConjugateInterfaces,

    fvk: FvKernels,
    lduk: LduKernels,
    fldk: FieldKernels,
    timek: TimeKernels,
    solk: SolverKernels,
    ws: SolverWorkspace,

    /// The regions of the thermal mesh, in build order - each one's rows are
    /// the contiguous cell range its per-region residual reduces over.
    regions: Vec<ThermalRegion>,
    /// The mean `|diag|` per cell of each region, of the matrix as solved
    /// (report-only); `None` until the first `correct` that reports.
    row_scale: Option<Vec<Scalar>>,
}

impl<'m> ConjugateHeat<'m> {
    pub fn new(
        gpu: &Gpu,
        m: &'m GpuMesh,
        tm: &ThermalMesh,
        cond: &Conduction,
        ctrl: ConjugateControls,
    ) -> Result<Self> {
        let b_gamma = gpu.upload(&cond.b_gamma_mag_sf)?;
        Ok(Self {
            m,
            t: GpuScalarField::zeros(gpu, m, "T")?,
            a: GpuLduMatrix::new(gpu, m)?,
            ctrl,
            rho_c: gpu.upload(&cond.rho_c)?,
            gamma_mag_sf: gpu.upload(&cond.gamma_mag_sf)?,
            b_gamma_mag_sf: gpu.upload(&cond.b_gamma_mag_sf)?,
            b_gamma_base: b_gamma,
            b_cond: gpu.upload(&cond.b_conductance)?,
            q: gpu.zeros(m.n_cells)?,
            sp: gpu.zeros(m.n_cells)?,
            implicit: false,
            grad_t: gpu.zeros(m.n_cells)?,
            interfaces: ConjugateInterfaces::new(gpu, tm)?,
            fvk: FvKernels::new(gpu)?,
            lduk: LduKernels::new(gpu)?,
            fldk: FieldKernels::new(gpu)?,
            timek: TimeKernels::new(gpu)?,
            solk: SolverKernels::new(gpu)?,
            ws: SolverWorkspace::for_mesh(gpu, m)?,
            regions: tm.regions.clone(),
            row_scale: None,
        })
    }

    pub fn field(&self) -> &GpuScalarField {
        &self.t
    }

    pub fn field_mut(&mut self) -> &mut GpuScalarField {
        &mut self.t
    }

    pub fn matrix(&self) -> &GpuLduMatrix {
        &self.a
    }

    /// Fold `internal_coeffs` into the diagonal and the uncoupled
    /// `boundary_coeffs` into the source, leaving the COUPLED ones in the
    /// matrix for `amul` - what [`Self::correct`] does between assembly and
    /// the solve. Exposed so a caller can look at, export or hand off the
    /// same matrix the solver sees.
    pub fn fold_boundary(&mut self, gpu: &Gpu) -> Result<()> {
        ldu_ops::add_boundary_contributions(gpu, &self.lduk, &mut self.a, self.m)
    }

    pub fn interfaces(&self) -> &ConjugateInterfaces {
        &self.interfaces
    }

    pub fn interfaces_mut(&mut self) -> &mut ConjugateInterfaces {
        &mut self.interfaces
    }

    /// The per-boundary-face conductance `C`, W/(m^2 K). Written by
    /// [`Conduction`] at setup for every face; a caller that owns the fluid
    /// side of an interface overwrites its own faces here - with
    /// `k_eff Delta` on a resolved mesh, or with
    /// [`crate::wallfunctions::thermal_wall_conductance`] on a wall-function
    /// one (SPEC-LIT §47.6).
    pub fn conductance_mut(&mut self) -> &mut DevBuf<Scalar> {
        &mut self.b_cond
    }

    pub fn conductance(&self) -> &DevBuf<Scalar> {
        &self.b_cond
    }

    /// SPEC-LIT §100.6: write a rebuilt [`Conduction`] into the operator -
    /// the face conductances, the boundary base [`Self::update_interfaces`]
    /// copies from, `C_b` and `rho c`. Between two `correct` calls, never
    /// inside a captured region.
    pub fn set_conduction(&mut self, gpu: &Gpu, cond: &Conduction) -> Result<()> {
        gpu.write(&mut self.gamma_mag_sf, &cond.gamma_mag_sf)?;
        gpu.write(&mut self.b_gamma_base, &cond.b_gamma_mag_sf)?;
        gpu.write(&mut self.b_gamma_mag_sf, &cond.b_gamma_mag_sf)?;
        gpu.write(&mut self.b_cond, &cond.b_conductance)?;
        gpu.write(&mut self.rho_c, &cond.rho_c)
    }

    /// The volumetric heat source `q'''`, W/m^3.
    pub fn source_mut(&mut self) -> &mut DevBuf<Scalar> {
        &mut self.q
    }

    /// SPEC-LIT §100.12: write the implicit part `S_P`, `<= 0` per cell, and
    /// assemble it from now on. Between two `correct` calls, never inside a
    /// captured region.
    pub fn set_implicit_source(&mut self, gpu: &Gpu, sp: &[Scalar]) -> Result<()> {
        gpu.write(&mut self.sp, sp)?;
        self.implicit = true;
        Ok(())
    }

    pub fn controls_mut(&mut self) -> &mut ConjugateControls {
        &mut self.ctrl
    }

    /// The regions of the thermal mesh, in build order.
    pub fn regions(&self) -> &[ThermalRegion] {
        &self.regions
    }

    /// The region's mean `|diag|` of the matrix as solved (the row scale;
    /// `Σ|diag|` divided by the region's cell count); `None` until the first
    /// `correct` that reports.
    pub fn row_scale(&self) -> Option<&[Scalar]> {
        self.row_scale.as_deref()
    }

    /// Rewrite the interface triples from the CURRENT `T`, then evaluate the
    /// boundary values. Called by [`Self::correct`]; exposed because the
    /// gates need to look at the triple before anything is solved.
    pub fn update_interfaces(&mut self, gpu: &Gpu) -> Result<()> {
        // The override is applied to a fresh copy of the static coefficients
        // every time, so a second call cannot compound it. Device to device -
        // the time loop is not allowed a host round trip.
        field_ops::copy_field(
            gpu,
            &self.fldk,
            &mut self.b_gamma_mag_sf,
            &self.b_gamma_base,
            self.m.n_boundary_faces,
        )?;
        self.interfaces
            .update(gpu, &mut self.t, self.m, &self.b_cond, &mut self.b_gamma_mag_sf)?;
        field_ops::correct_boundary_conditions(gpu, &self.fldk, &mut self.t, self.m)
    }

    /// The interface heat balance - SPEC-LIT §47.12 Gate 4.
    pub fn interface_flux(&mut self, gpu: &Gpu) -> Result<InterfaceFlux> {
        let cond = &self.b_cond;
        self.interfaces.flux(gpu, &self.t, self.m, cond)
    }

    /// Assemble `(rho c) dT/dt - div(K grad T) - q''' = 0`, `q''' = S_C + S_P T` (SPEC-LIT §100.12).
    pub fn assemble(&mut self, gpu: &Gpu) -> Result<()> {
        let m = self.m;
        self.a.zero(gpu)?;

        if self.ctrl.ddt != DdtCoeffs::ZERO {
            timescheme::fvm_ddt_rho(
                gpu,
                &self.timek,
                &mut self.a,
                m,
                &self.rho_c,
                &self.rho_c,
                &self.rho_c,
                &self.t.f0,
                &self.t.f00,
                self.ctrl.ddt,
                1.0,
            )?;
        }

        fv::fvm_laplacian(
            gpu,
            &self.fvk,
            &mut self.a,
            m,
            &self.gamma_mag_sf,
            &self.b_gamma_mag_sf,
            &self.t,
            -1.0,
        )?;

        if self.ctrl.n_non_orth_correctors > 0 {
            fv::fvc_grad_scalar(gpu, &self.fvk, &mut self.grad_t, &self.t, m)?;
            fv::fvm_laplacian_non_orth_correction(
                gpu,
                &self.fvk,
                &mut self.a,
                m,
                &self.gamma_mag_sf,
                &self.b_gamma_mag_sf,
                &self.t,
                &self.grad_t,
                SnGradScheme::Corrected,
                -1.0,
            )?;
        }

        fv::fvm_su(gpu, &self.fvk, &mut self.a, m, &self.q, 1.0)?;
        // SPEC-LIT §100.12: `diag[P] += -V_P S_P`, which strengthens it; a case
        // that never set one launches exactly what it launched before.
        if self.implicit {
            fv::fvm_sp(gpu, &self.fvk, &mut self.a, m, &self.sp, -1.0)?;
        }
        Ok(())
    }

    /// One outer pass: interface triples, assembly, solve, boundary values.
    ///
    /// There is **no coupling iteration**. The interface is implicit
    /// (SPEC-LIT §47.3), so the coupled system is solved as one matrix and
    /// one pass is the whole of it for a linear problem. That is the claim
    /// §47.12's Gate 1 measures.
    pub fn correct(&mut self, gpu: &Gpu) -> Result<ConjugatePerformance> {
        let m = self.m;
        if m.n_cells == 0 {
            return Ok(ConjugatePerformance::default());
        }

        // The per-region numbers cost one host round-trip each, so they are
        // gated on `report_residuals` exactly as `finish_solve` is - and a
        // capture never pays for them.
        let measure = self.ctrl.solver.report_residuals;
        let mut initial: Vec<Scalar> = Vec::new();
        let mut regions: Vec<SolverPerformance> = Vec::new();

        let mut perf = SolverPerformance::default();
        for _pass in 0..=self.ctrl.n_non_orth_correctors {
            self.update_interfaces(gpu)?;
            self.assemble(gpu)?;

            if self.ctrl.relax < 1.0 {
                ldu_ops::relax(gpu, &self.lduk, &mut self.a, m, &self.t.f, self.ctrl.relax)?;
            }
            ldu_ops::add_boundary_contributions(gpu, &self.lduk, &mut self.a, m)?;

            initial.clear();
            if measure {
                // The row scale is a property of the ASSEMBLED matrix, so it
                // is measured once, on the first reporting pass.
                if self.row_scale.is_none() {
                    let mut rs = Vec::with_capacity(self.regions.len());
                    for r in &self.regions {
                        let (o, n) = (r.cell_offset, r.n_cells);
                        // The MEAN |diag| of the region, not the sum: an
                        // interior cell's diag is `2 k |Sf|/Delta`, so the
                        // ratio of the means is the ratio of the `k`s, while
                        // a sum would also carry the regions' cell-count
                        // ratio and stop meaning conductivity at all.
                        let sum = solver::abs_sum_ranged(
                            gpu, &self.solk, &mut self.ws, &self.a.diag, o, n,
                        )?;
                        rs.push(if n == 0 { 0.0 } else { sum / n as Scalar });
                    }
                    self.row_scale = Some(rs);
                }
                for i in 0..self.regions.len() {
                    let (o, n) = (self.regions[i].cell_offset, self.regions[i].n_cells);
                    initial.push(solver::residual_ranged(
                        gpu, &self.solk, &mut self.ws, &self.t.f, &self.a, m, o, n,
                    )?);
                }
            }

            perf = solver::solve(
                gpu,
                &self.solk,
                &mut self.t.f,
                &self.a,
                m,
                &mut self.ws,
                &self.ctrl.solver,
            )?;

            regions.clear();
            if measure {
                for i in 0..self.regions.len() {
                    let (o, n) = (self.regions[i].cell_offset, self.regions[i].n_cells);
                    let last = solver::residual_ranged(
                        gpu, &self.solk, &mut self.ws, &self.t.f, &self.a, m, o, n,
                    )?;
                    let met = Self::region_met(&self.ctrl.solver, initial[i], last);
                    regions.push(SolverPerformance {
                        initial_residual: initial[i],
                        final_residual: last,
                        n_iterations: perf.n_iterations,
                        converged: met,
                    });
                }
            }

            field_ops::correct_boundary_conditions(gpu, &self.fldk, &mut self.t, m)?;
        }

        // The interface triple was built from the PREVIOUS iterate's `T_Q`,
        // which is exactly right for the assembly - `fvLapBoundary`'s coupled
        // branch never reads `refValue`, it multiplies `psi[nbr]` implicitly -
        // but leaves `refValue`, and therefore the reported face value, one
        // iterate stale. Refreshing here costs one launch and makes `t.bf`,
        // the interface flux report and the contact-resistance jump all
        // consistent with the solution that was just computed. It is NOT a
        // second coupling iteration: `T` is not touched.
        self.update_interfaces(gpu)?;
        Ok(ConjugatePerformance { global: perf, regions })
    }

    /// `finish_solve`'s criterion, applied to one region's own numbers: the
    /// absolute tolerance, or the relative one against the region's own
    /// initial residual.
    fn region_met(ctrl: &SolverControls, initial: Scalar, last: Scalar) -> bool {
        last <= ctrl.tolerance || (ctrl.rel_tol > 0.0 && last <= ctrl.rel_tol * initial)
    }

    /// Rotate the time levels, for a transient run.
    pub fn advance_time_step(&mut self, gpu: &Gpu) -> Result<()> {
        field_ops::store_old_time(gpu, &self.fldk, &mut self.t)
    }
}

/// Mark `T`'s boundary condition on every interface face -
/// `BcKind::CoupledTemperature`, SPEC-LIT §47.9.
///
/// A separate function rather than something [`ConjugateHeat::new`] does for
/// you, because the field's conditions are the CASE's business: a case that
/// builds a thermal mesh with an interface and then does not put
/// `coupledTemperature` on it has asked for an adiabatic wall, and that
/// should be visible in the field file rather than overridden here.
pub fn mark_coupled_faces(gpu: &Gpu, t: &mut GpuScalarField, tm: &ThermalMesh) -> Result<()> {
    if tm.pairs.is_empty() {
        return Ok(());
    }
    let mut kinds = gpu.download(&t.bc_kind)?;
    for p in &tm.pairs {
        kinds[p.bf_a as usize] = BcKind::CoupledTemperature as Label;
        kinds[p.bf_b as usize] = BcKind::CoupledTemperature as Label;
    }
    gpu.write(&mut t.bc_kind, &kinds)
}


// ==========================================================================
//  The multi-region conduction case, end to end - SPEC-LIT §46/§47.4
// ==========================================================================

/// What one run of a multi-region conduction case produced.
pub struct ChtSolution {
    pub mesh: ThermalMesh,
    /// `[n_cells]` the temperature field, in the concatenated numbering.
    pub t: Vec<Scalar>,
    /// `[n_bf]` the evaluated boundary values, including both sides of every
    /// interface - which is where the contact-resistance jump shows.
    pub bt: Vec<Scalar>,
    pub interface: InterfaceFlux,
    /// `[n_pairs]` the heat into each side, W, in `mesh.pairs` order - which
    /// `mesh.interface_ranges` slices back into one entry per declared
    /// interface.
    pub pair_flux: (Vec<Scalar>, Vec<Scalar>),
    /// Time steps taken; `1` for a steady solve.
    pub steps: usize,
    /// The last linear solve's final residual.
    pub residual: Scalar,
    /// One per region, in `mesh.regions` order: the LAST step's per-region
    /// §8.4 residuals (`ConjugatePerformance::regions`); empty when
    /// residuals were not reported.
    pub region_residuals: Vec<SolverPerformance>,
    /// The region's mean `|diag|` of the matrix as solved; empty when
    /// residuals were not reported.
    pub region_row_scale: Vec<Scalar>,
    /// `ConjugatePerformance::all_converged` of the last step.
    pub converged: bool,
    /// `[n_bf]` the cell-to-face conductance `C = Dhat_b/|Sf|`, W/(m^2 K),
    /// every triple was written from - what [`Self::patch_heat_flow`] is
    /// built from (SPEC-LIT §98.3).
    pub b_conductance: Vec<Scalar>,
    /// SPEC-LIT §98.3: the last step's Newton corrections of the radiating
    /// faces, `max_f |T_b - T*|` in K, one per pass; empty when no face
    /// radiates.
    pub external_passes: Vec<Scalar>,
    /// (S98.5) of the triples the last solve used; zero when no face
    /// radiates.
    pub external_residual: Scalar,
    /// SPEC-LIT §100.7: the last step's relative changes (S100.7), one per
    /// outer pass; empty when the case has no conduction curve.
    pub outer_changes: Vec<Scalar>,
    /// SPEC-LIT §100.12: `SUM_c (S_C + S_P T_c) V_c` over the arrays the last
    /// solve assembled, at the returned `T` - every volumetric watt the domain
    /// received; zero when the case has no source.
    pub source_power: Scalar,
    /// SPEC-LIT §163.7: one per region, the heat its reaction released over
    /// the whole run, J; empty when no region reacts.
    pub reaction_energy: Vec<Scalar>,
}

/// SPEC-LIT §163.10: what [`run_case_observed`] shows its observer after
/// every time step, and once before the first with `step == 0`.
pub struct StepReport<'a> {
    /// Steps taken; 0 is the initial state.
    pub step: usize,
    /// s.
    pub time: Scalar,
    /// `[n_cells]` the temperature at `time`, in the concatenated numbering.
    pub t: &'a [Scalar],
    pub mesh: &'a ThermalMesh,
    /// One per region, W: the reaction power of the step that ended at
    /// `time`; empty when no region reacts, zeros at step 0.
    pub reaction_power: &'a [Scalar],
    /// One per region: the volume mean state of charge of a reacting region,
    /// `None` on any other; empty when no region reacts.
    pub soc: &'a [Option<Scalar>],
}

/// The observer of [`run_case_observed`].
pub type StepObserver<'a> = dyn FnMut(&StepReport<'_>) -> Result<()> + 'a;

impl ChtSolution {
    /// `(name, into_a, into_b)` for each declared interface, W.
    pub fn interface_flows(&self) -> Vec<(String, Scalar, Scalar)> {
        self.mesh
            .interface_ranges
            .iter()
            .map(|(name, r)| {
                let a: Scalar = self.pair_flux.0[r.clone()].iter().sum();
                let b: Scalar = self.pair_flux.1[r.clone()].iter().sum();
                (name.clone(), a, b)
            })
            .collect()
    }

    /// The conductive heat flowing **INTO** the domain through one patch, W:
    /// `SUM_bf C_b |Sf|_b (T_b - T_P)` - the conduction twin of
    /// [`crate::cht::flow::ChtFlowSolution::patch_heat_flow`], and what
    /// Gate 98-A reads a fin's base heat flow with (§98.6). Not meaningful
    /// on an interface patch; use [`Self::interface_flows`] there.
    pub fn patch_heat_flow(&self, region: usize, patch: &str) -> Result<Scalar> {
        let h = &self.mesh.host;
        let mut q: Scalar = 0.0;
        for bf in self.mesh.patch_range(region, patch)? {
            let c = h.b_face_cells[bf] as usize;
            q += self.b_conductance[bf] * h.b_mag_sf[bf] * (self.bt[bf] - self.t[c]);
        }
        Ok(q)
    }

    /// The volume-averaged temperature of one region, K.
    pub fn region_mean(&self, region: usize) -> Scalar {
        let Some(b) = self.mesh.regions.get(region) else {
            return 0.0;
        };
        let mut num = 0.0;
        let mut den = 0.0;
        for c in b.cells() {
            num += self.t[c] * self.mesh.host.v[c];
            den += self.mesh.host.v[c];
        }
        if den > 0.0 {
            num / den
        } else {
            0.0
        }
    }

    pub fn region_range(&self, region: usize) -> (Scalar, Scalar) {
        let Some(b) = self.mesh.regions.get(region) else {
            return (0.0, 0.0);
        };
        b.cells().fold((Scalar::INFINITY, Scalar::NEG_INFINITY), |(lo, hi), c| {
            (lo.min(self.t[c]), hi.max(self.t[c]))
        })
    }
}

/// SPEC-LIT (S100.6): the per-cell tensors and `rho c` of `tm` at the cell
/// temperatures `t`. A region of numbers takes exactly what
/// [`Conduction::uniform_per_region`] gives it; a region with a curve takes
/// the curve's value at each cell, refused outside its range or where it is
/// not positive.
pub fn conduction_at(
    tm: &ThermalMesh,
    materials: &[SolidMaterial],
    curves: &[Option<crate::io::case_cht::ConductionCurves>],
    t: &[Scalar],
) -> Result<(Vec<Tensor>, Vec<Scalar>)> {
    let n = tm.host.n_cells;
    if materials.len() != tm.regions.len() || curves.len() != tm.regions.len() || t.len() != n {
        return Err(Error::Config(format!(
            "conduction_at: {} regions, {} materials, {} curve entries, {} cells, {} \
             temperatures",
            tm.regions.len(),
            materials.len(),
            curves.len(),
            n,
            t.len()
        )));
    }
    let mut k = vec![Tensor::ZERO; n];
    let mut rho_c = vec![0.0 as Scalar; n];
    for ((block, mat), cv) in tm.regions.iter().zip(materials).zip(curves) {
        let (kt, rc) = (mat.k.tensor(), mat.rho_c());
        let paths = cv.as_ref().map(|cv| (format!("{}/kappa", cv.path), format!("{}/c", cv.path)));
        for c in block.cells() {
            k[c] = kt;
            rho_c[c] = rc;
            let (Some(cv), Some((kp, cp))) = (cv, &paths) else { continue };
            if let Some(p) = &cv.kappa {
                let v = p.value(kp, t[c])?;
                if !(v > 0.0) || !v.is_finite() {
                    return Err(Error::Config(format!(
                        "{kp}: at T = {} K the curve gives kappa = {v:e}, which is not \
                         positive (SPEC-LIT 100.6)",
                        t[c]
                    )));
                }
                k[c] = Conductivity::Isotropic(v).tensor();
            }
            if let Some(p) = &cv.c {
                let v = p.value(cp, t[c])?;
                if !(v > 0.0) || !v.is_finite() {
                    return Err(Error::Config(format!(
                        "{cp}: at T = {} K the curve gives c = {v:e}, which is not \
                         positive (SPEC-LIT 100.6)",
                        t[c]
                    )));
                }
                rho_c[c] = mat.rho * v;
            }
        }
    }
    Ok((k, rho_c))
}

/// (S100.7)'s left side over its right side's `max|T|`: the largest move
/// of any cell over the largest temperature; zero on an empty field, NaN
/// where a cell holds one.
pub fn relative_change(t0: &[Scalar], t: &[Scalar]) -> Scalar {
    let (mut d, mut s) = (0.0 as Scalar, 0.0 as Scalar);
    for (a, b) in t0.iter().zip(t) {
        d = crate::simple::nan_propagating_max(d, (b - a).abs());
        s = s.max(b.abs());
    }
    if s > 0.0 || d.is_nan() {
        d / s
    } else {
        0.0
    }
}

/// SPEC-LIT §100.7's refusal: a step whose outer loop did not meet
/// (S100.7) in `outer.max_outer` passes.
pub fn outer_refused(
    case: &str,
    outer: &crate::io::case_cht::OuterControls,
    changes: &[Scalar],
    newton: &[Scalar],
) -> Error {
    let tail = |v: &[Scalar]| {
        let from = v.len().saturating_sub(4);
        v[from..].iter().map(|d| format!("{d:.3e}")).collect::<Vec<_>>().join(", ")
    };
    let h = if changes.is_empty() { newton } else { changes };
    let ratio = if h.len() >= 2 { h[h.len() - 1] / h[h.len() - 2] } else { Scalar::NAN };
    let faces = if newton.is_empty() {
        String::new()
    } else {
        format!("; the radiating faces' last corrections were [{}] K", tail(newton))
    };
    Error::Config(format!(
        "{case}: the outer loop did not meet max|T - T_prev| <= {:e} max|T| (S100.7) in \
         {} passes (SPEC-LIT 100.7); the last relative changes were [{}]{faces}, and the \
         last two contract by {ratio:.3} - near 1 is a stall, above 1 a divergence. \
         Raise numerics.outer.maxOuter or loosen numerics.outer.tolerance; a curve too \
         steep for this loop needs relaxation, which is not built",
        outer.tolerance,
        outer.max_outer,
        tail(changes)
    ))
}

/// SPEC-LIT §100.6: the faces whose triple is written from `C_b`, rewritten
/// from a rebuilt one - a fixed-flux face's `refGrad`, and every external
/// face's `(fr, refValue, refGrad)` about its current `t_star`.
fn refresh_faces(
    gpu: &Gpu,
    t: &mut GpuScalarField,
    cond: &Conduction,
    tm: &ThermalMesh,
    fixed_flux: &[(usize, Scalar)],
    external: &mut [ambient::ExternalFace],
) -> Result<()> {
    if fixed_flux.is_empty() && external.is_empty() {
        return Ok(());
    }
    let mut fr = gpu.download(&t.fr)?;
    let mut rv = gpu.download(&t.ref_value)?;
    let mut rg = gpu.download(&t.ref_grad)?;
    for &(bf, q) in fixed_flux {
        let c_b = cond.b_conductance[bf];
        let delta = tm.host.b_delta_coeffs[bf];
        rg[bf] = if c_b > 0.0 { q * delta / c_b } else { 0.0 };
    }
    for f in external.iter_mut() {
        f.c_b = cond.b_conductance[f.bf];
        let (a, b, c) = f.triple();
        fr[f.bf] = a;
        rv[f.bf] = b;
        rg[f.bf] = c;
    }
    gpu.write(&mut t.fr, &fr)?;
    gpu.write(&mut t.ref_value, &rv)?;
    gpu.write(&mut t.ref_grad, &rg)
}

/// Solve a lowered multi-region conduction case - SPEC-LIT §46's solid energy
/// equation over §47.4's concatenated mesh.
///
/// Every patch already carries a condition by the time this runs: the case
/// reader refuses a case in which one does not, so there is no default here
/// to get wrong.
pub fn run_case(gpu: &Gpu, case: &crate::io::case_cht::LoweredChtCase) -> Result<ChtSolution> {
    run_case_observed(gpu, case, None)
}

/// [`run_case`], showing `observer` the field after every time step - SPEC-LIT
/// §163.10. With `None`, and on a case with no reaction, it is `run_case` as
/// it always was: nothing is downloaded between steps.
pub fn run_case_observed(
    gpu: &Gpu,
    case: &crate::io::case_cht::LoweredChtCase,
    mut observer: Option<&mut StepObserver<'_>>,
) -> Result<ChtSolution> {
    use crate::io::case_cht::LoweredBc;

    // SPEC-LIT §60: a case with a fluid region belongs to
    // `crate::cht::flow::run_flow_case`, which solves §26's energy equation
    // over the concatenated mesh beside §5's SIMPLE loop. Running it here
    // would build the fluid as a conducting solid and call it a fluid - the
    // exact substitution §13.4 forbids.
    if case.has_fluid() {
        return Err(Error::Config(format!(
            "{}: this case has a fluid region, and `cht::run_case` solves \
             conduction only. Call `cht::flow::run_flow_case` (SPEC-LIT 59/60) \
             - `ofgpu-cht` dispatches on `LoweredChtCase::has_fluid` and does it \
             for you",
            case.name
        )));
    }

    let regions: Vec<RegionInput<'_>> = case
        .region_names
        .iter()
        .zip(&case.meshes)
        .map(|(name, m)| RegionInput {
            name: name.clone(),
            kind: RegionKind::Solid,
            mesh: m,
        })
        .collect();

    let mut tm = ThermalMesh::build(&regions, &case.interfaces, case.tolerances)?;
    // The raw geometry travels with the lowered case; attaching it gives
    // `ChtSolution.mesh.points` the real point set, which the per-region
    // point VTU writes from.
    let raws: Vec<&PolyMeshRaw> = case.raw.iter().collect();
    tm.attach_points(&raws)?;
    let mut cond = Conduction::uniform_per_region(&tm, &case.materials)?;
    let gm = GpuMesh::upload(gpu, &tm.host)?;

    let dt = case.delta_t;
    let ctrl = ConjugateControls {
        ddt: if case.steady {
            DdtCoeffs::ZERO
        } else {
            DdtCoeffs { a_n: 1.0 / dt, a_0: -1.0 / dt, a_00: 0.0 }
        },
        relax: 1.0,
        n_non_orth_correctors: case.n_non_orthogonal_correctors,
        solver: case.solver.clone(),
    };

    let mut cht = ConjugateHeat::new(gpu, &gm, &tm, &cond, ctrl)?;
    mark_coupled_faces(gpu, cht.field_mut(), &tm)?;

    let mut external: Vec<ambient::ExternalFace> = Vec::new();
    // SPEC-LIT §100.6: with a conduction curve the faces written from `C_b`
    // are rewritten every pass; without one these stay empty.
    let curved = case.conduction_curves.iter().any(Option::is_some);
    let mut fixed_flux: Vec<(usize, Scalar)> = Vec::new();
    let mut convective: Vec<ambient::ExternalFace> = Vec::new();

    // ---- the boundary conditions ----------------------------------------
    {
        let mut kind = gpu.download(&cht.field().bc_kind)?;
        let mut fr = gpu.download(&cht.field().fr)?;
        let mut rv = gpu.download(&cht.field().ref_value)?;
        let mut rg = gpu.download(&cht.field().ref_grad)?;

        for (region, patch, bc) in &case.patch_bcs {
            for bf in tm.patch_range(*region, patch)? {
                kind[bf] = bc.kind() as Label;
                match bc {
                    LoweredBc::FixedValue(v) => {
                        fr[bf] = 1.0;
                        rv[bf] = *v;
                        rg[bf] = 0.0;
                    }
                    LoweredBc::ZeroGradient => {
                        fr[bf] = 0.0;
                        rv[bf] = 0.0;
                        rg[bf] = 0.0;
                    }
                    // SPEC-LIT §32.2. `fvLapBoundary` assembles
                    // `bGammaMagSf (1 - fr) refGrad` = `(Dhat_b/Delta) refGrad`,
                    // and the flux wanted is `q |Sf|`, so
                    // `refGrad = q Delta/C_b` with `C_b = Dhat_b/|Sf|` the
                    // face's own conductance. Every factor is static on a
                    // fixed mesh with a fixed `K`, so it is written once here
                    // rather than rewritten each iteration - which is the ONLY
                    // difference from `Energy::update_fixed_flux`, whose
                    // `k_eff` moves with the turbulence.
                    LoweredBc::FixedFlux(q) => {
                        let c_b = cond.b_conductance[bf];
                        let delta = tm.host.b_delta_coeffs[bf];
                        fr[bf] = 0.0;
                        rv[bf] = *q;
                        rg[bf] = if c_b > 0.0 { q * delta / c_b } else { 0.0 };
                        if curved {
                            fixed_flux.push((bf, *q));
                        }
                    }
                    // SPEC-LIT §98.2-§98.3: (S98.1) on a face that only
                    // convects, written once because `C_b` is static; (S98.3)
                    // about the initial temperature on one that radiates,
                    // which the Newton passes below move.
                    LoweredBc::External(loss) => {
                        let face = ambient::ExternalFace {
                            bf,
                            c_b: cond.b_conductance[bf],
                            loss: *loss,
                            // SPEC-LIT §163.6: the region's own initial T.
                            t_star: case.region_initial_t.get(*region).copied().unwrap_or(case.initial_t),
                        };
                        let (a, b, c) = face.triple();
                        fr[bf] = a;
                        rv[bf] = b;
                        rg[bf] = c;
                        if loss.radiates() {
                            external.push(face);
                        } else if curved {
                            convective.push(face);
                        }
                    }
                    // SPEC-LIT §79.5. Unreachable through the reader - the
                    // condition is legal only on an `outlet`, an outlet is
                    // legal only on a FLUID region, and a case with a fluid
                    // region is `run_flow_case`'s and never this function's.
                    // Refused rather than defaulted, because a value fraction
                    // switched by a flux that does not exist would be
                    // `zeroGradient` under another name.
                    LoweredBc::InletOutlet(_) => {
                        return Err(Error::Config(format!(
                            "regions/{}/patches/{patch}/T: `inletOutlet` on a \
                             pure-conduction case. It switches on the sign of \
                             the face flux and a stack of solids has no flux \
                             at all (SPEC-LIT 79.5)",
                            tm.regions
                                .get(*region)
                                .map_or("?", |r| r.name.as_str())
                        )))
                    }
                    // SPEC-LIT §98.7 row 11 refuses this at lowering: the
                    // enclosure is a conjugate case's fluid volume, and a stack
                    // of solids has none.
                    LoweredBc::S2sWall { .. } => {
                        return Err(Error::Config(format!(
                            "regions/{}/patches/{patch}/T: `s2sWall` on a pure-conduction \
                             case - the enclosure it radiates in is a conjugate case's fluid \
                             volume (SPEC-LIT 98.7)",
                            tm.regions
                                .get(*region)
                                .map_or("?", |r| r.name.as_str())
                        )))
                    }
                }
            }
        }

        gpu.write(&mut cht.field_mut().bc_kind, &kind)?;
        gpu.write(&mut cht.field_mut().fr, &fr)?;
        gpu.write(&mut cht.field_mut().ref_value, &rv)?;
        gpu.write(&mut cht.field_mut().ref_grad, &rg)?;
    }

    // ---- the volumetric source ------------------------------------------
    // SPEC-LIT §100.11: each region's number and every number box, written
    // once - the array this block always wrote when the case has no box; a
    // table in t is written at the head of every step and a curve in T at the
    // head of every outer pass, below.
    let sources = volumetric::CellSources::build(&tm, &case.sources, &case.volumetric)?;
    if sources.fixed().iter().any(|q| *q != 0.0) {
        gpu.write(cht.source_mut(), sources.fixed())?;
    }
    let src_t = sources.in_temperature();
    let src_time = sources.in_time();
    // The arrays the last solve assembled - what `source_power` is formed from.
    let mut last_su: Vec<Scalar> = sources.fixed().to_vec();
    let mut last_sp: Vec<Scalar> = vec![0.0 as Scalar; tm.host.n_cells];

    // ---- the initial field ----------------------------------------------
    // SPEC-LIT §163.6: each region at its own initial temperature.
    let mut t0 = vec![case.initial_t; tm.host.n_cells];
    for (block, t) in tm.regions.iter().zip(&case.region_initial_t) {
        for c in block.cells() {
            t0[c] = *t;
        }
    }
    {
        let f = cht.field_mut();
        gpu.write(&mut f.f, &t0)?;
        gpu.write(&mut f.f0, &t0)?;
        gpu.write(&mut f.f00, &t0)?;
    }

    // ---- the reactions ---------------------------------------------------
    // SPEC-LIT §163.7: `Some` exactly when a region reacts. `t_host` is the
    // field at the head of the step, kept on the host only when a reaction or
    // an observer reads it.
    let mut reactions = reaction::CellReactions::build(&tm, &case.reactions, &case.materials)?;
    let n_regions = tm.regions.len();
    let mut reaction_power: Vec<Scalar> =
        if reactions.is_some() { vec![0.0; n_regions] } else { Vec::new() };
    let mut reaction_energy: Vec<Scalar> = reaction_power.clone();
    let mut react_su: Vec<Scalar> = Vec::new();
    let watched = reactions.is_some() || observer.is_some();
    let mut t_host = t0;
    let soc_of = |rx: &Option<reaction::CellReactions>| -> Vec<Option<Scalar>> {
        match rx {
            Some(rx) => (0..n_regions).map(|r| rx.region_soc(r, &tm.host.v)).collect(),
            None => Vec::new(),
        }
    };
    if let Some(obs) = observer.as_mut() {
        obs(&StepReport {
            step: 0,
            time: 0.0,
            t: &t_host,
            mesh: &tm,
            reaction_power: &reaction_power,
            soc: &soc_of(&reactions),
        })?;
    }

    // ---- the run ---------------------------------------------------------
    let steps = if case.steady {
        1
    } else {
        let n = (case.end_time / dt).round();
        if !(n >= 1.0) {
            return Err(Error::Config(format!(
                "run: endTime {} is shorter than one deltaT {}",
                case.end_time, dt
            )));
        }
        n as usize
    };

    let mut last = ConjugatePerformance::default();
    // SPEC-LIT §100.7 (§98.3's loop, generalised in place): a step with a
    // conduction curve or a radiating face takes outer passes BETWEEN two
    // `correct` calls, outside any captured region. A case with neither
    // takes the one `correct` per step it always took.
    let mut external_passes: Vec<Scalar> = Vec::new();
    let mut external_residual: Scalar = 0.0;
    let mut outer_changes: Vec<Scalar> = Vec::new();
    let outer = case.outer;
    // SPEC-LIT §100.12: a source curve in T makes the step nonlinear too.
    let nonlinear = curved || src_t;
    for step in 0..steps {
        // SPEC-LIT §100.11: a table in t at the step's end, where the implicit
        // step takes every other term; `None` on a steady case.
        let time = (!case.steady).then(|| (step + 1) as Scalar * dt);
        // SPEC-LIT (S163.7): every reacting cell integrated adiabatically over
        // this step from the field at its head; what it released enters the
        // conduction step as `rho q/dt`, explicit.
        if let Some(rx) = reactions.as_mut() {
            react_su = vec![0.0 as Scalar; tm.host.n_cells];
            reaction_power = rx.advance(&t_host, &tm.host.v, f64::from(dt), &mut react_su);
            for (e, p) in reaction_energy.iter_mut().zip(&reaction_power) {
                *e += *p * dt;
            }
            if !src_time && !src_t {
                let su: Vec<Scalar> =
                    sources.fixed().iter().zip(&react_su).map(|(a, b)| a + b).collect();
                gpu.write(cht.source_mut(), &su)?;
                last_su = su;
            }
        }
        if src_time && !src_t {
            let (mut su, sp) = sources.evaluate(None, time)?;
            for (a, b) in su.iter_mut().zip(&react_su) {
                *a += *b;
            }
            gpu.write(cht.source_mut(), &su)?;
            last_su = su;
            last_sp = sp;
        }
        if external.is_empty() && !nonlinear {
            last = cht.correct(gpu)?;
        } else {
            external_passes.clear();
            outer_changes.clear();
            let mut met = false;
            for pass in 0..outer.max_outer {
                let t_prev = if nonlinear {
                    let t = gpu.download(&cht.field().f)?;
                    if curved {
                        let (k, rho_c) =
                            conduction_at(&tm, &case.materials, &case.conduction_curves, &t)?;
                        cond.rebuild(&tm, &k, &rho_c)?;
                        cht.set_conduction(gpu, &cond)?;
                        refresh_faces(gpu, cht.field_mut(), &cond, &tm, &fixed_flux, &mut convective)?;
                        refresh_faces(gpu, cht.field_mut(), &cond, &tm, &[], &mut external)?;
                    }
                    // SPEC-LIT §100.12: the curve in T split about this pass's T.
                    if src_t {
                        let (mut su, sp) = sources.evaluate(Some(&t), time)?;
                        for (a, b) in su.iter_mut().zip(&react_su) {
                            *a += *b;
                        }
                        gpu.write(cht.source_mut(), &su)?;
                        cht.set_implicit_source(gpu, &sp)?;
                        last_su = su;
                        last_sp = sp;
                    }
                    Some(t)
                } else {
                    None
                };
                last = cht.correct(gpu)?;
                if case.steady {
                    progress::tell(At::iterations(pass as u64 + 1, outer.max_outer as u64));
                }
                let mut ok = true;
                if !external.is_empty() {
                    let r = ambient::relinearise(gpu, cht.field_mut(), &mut external)?;
                    external_passes.push(r.change);
                    external_residual = r.residual;
                    ok &= r.change <= outer.tolerance * r.scale;
                }
                if let Some(t0) = t_prev {
                    let t = gpu.download(&cht.field().f)?;
                    let d = relative_change(&t0, &t);
                    outer_changes.push(d);
                    ok &= d <= outer.tolerance;
                }
                if ok {
                    met = true;
                    break;
                }
            }
            if !met {
                return Err(if nonlinear || outer.stated {
                    outer_refused(&case.name, &outer, &outer_changes, &external_passes)
                } else {
                    ambient::newton_refused(&case.name, &external_passes)
                });
            }
        }
        if !case.steady {
            cht.advance_time_step(gpu)?;
            let t = |k: usize| k as f64 * f64::from(dt);
            progress::tell(At::steps(step as u64 + 1, Some(steps as u64), t(step + 1), t(steps)));
        }
        // SPEC-LIT §163.10: the field this step ended at - the head of the
        // next one, and what the observer is shown.
        if watched {
            t_host = gpu.download(&cht.field().f)?;
            if let Some(obs) = observer.as_mut() {
                obs(&StepReport {
                    step: step + 1,
                    time: time.unwrap_or(0.0),
                    t: &t_host,
                    mesh: &tm,
                    reaction_power: &reaction_power,
                    soc: &soc_of(&reactions),
                })?;
            }
        }
    }

    let interface = cht.interface_flux(gpu)?;
    let pair_flux = cht.interfaces().per_pair_flux(gpu)?;
    let t = gpu.download(&cht.field().f)?;
    let bt = gpu.download(&cht.field().bf)?;

    // SPEC-LIT §100.12: the power the last solve's sources delivered, at its T.
    let source_power = volumetric::delivered_power(&last_su, &last_sp, &t, &tm.host.v);

    Ok(ChtSolution {
        mesh: tm,
        t,
        bt,
        interface,
        pair_flux,
        steps,
        residual: last.global.final_residual,
        region_residuals: last.regions.clone(),
        region_row_scale: cht.row_scale().map(<[Scalar]>::to_vec).unwrap_or_default(),
        converged: last.all_converged(),
        b_conductance: cond.b_conductance.clone(),
        external_passes,
        external_residual,
        outer_changes,
        source_power,
        reaction_energy,
    })
}

pub mod ambient;
pub mod flow;
pub mod reaction;
pub mod volumetric;

#[cfg(test)]
mod tests;
