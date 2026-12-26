// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The mesh, on the host and on the device.
//!
//! A finite-volume mesh is a face-based graph: two parallel arrays `owner`
//! and `neighbour` naming the cells either side of each internal face, plus
//! geometry. That is already the right shape for a GPU - flat, static, and for
//! a fixed mesh uploaded exactly once.
//!
//! Two things are added on top:
//!
//! 1. A **cell -> face CSR** (`cf_offset`/`cf_face`/`cf_own`). The obvious way
//!    to assemble a diagonal is to *scatter* over faces
//!    (`diag[owner[f]] -= ...`), which on a GPU needs atomics on `f64` and
//!    gives non-deterministic rounding. Inverting the map lets every kernel
//!    *gather* instead: one thread per cell, no atomics, bitwise reproducible.
//!
//! 2. Boundary faces of every patch flattened into one contiguous range with a
//!    patch offset table, so one kernel covers all patches.
//!
//! This file defines the types. The geometry itself is in `mesh/geometry.rs`.
//!
//! Provenance: ORIGINAL - the mesh types and the LDU -> CSR inversion. The
//! addressing CONVENTION it stores (upper-triangular face order) is a property
//! of the case format it reads, not of anyone's source; the inversion itself is
//! designed here. `PROVENANCE.md`, *GPU plumbing and tooling - original*. No
//! GPL-licensed source was consulted.

use std::borrow::Cow;

use crate::device::{DevBuf, Gpu};
use crate::error::{Error, Result};
use crate::types::to_vec3;
use crate::types::{DVec3, GeomPoint};
#[cfg(feature = "single")]
use crate::types::to_dvec3;
use crate::{Label, Scalar, Vec3};

/// SPEC-LIT §118.2: the f64 geometry that the `Scalar` arrays were rounded
/// from. Single build only - in the f64 build the `Scalar` arrays ARE f64 and
/// there is nothing to shadow. Set by `compute_geometry`; `None` for a mesh
/// whose geometry came from anywhere else (the device sweep, a decomposed
/// sub-mesh, a hand-built `HostMesh`).
#[cfg(feature = "single")]
#[derive(Debug, Default, Clone)]
pub struct HostGeom64 {
    pub v: Vec<f64>,
    pub c: Vec<DVec3>,
    pub sf: Vec<DVec3>,
    pub mag_sf: Vec<f64>,
    pub cf: Vec<DVec3>,
    pub weights: Vec<f64>,
    pub delta_coeffs: Vec<f64>,
    pub non_orth_corr: Vec<DVec3>,
    pub skew_corr: Vec<DVec3>,
    pub b_sf: Vec<DVec3>,
    pub b_mag_sf: Vec<f64>,
    pub b_cf: Vec<DVec3>,
    pub b_delta_coeffs: Vec<f64>,
    pub b_non_orth_corr: Vec<DVec3>,
    pub b_y: Vec<f64>,
    pub b_weights: Vec<f64>,
}

/// A read-only f64 view of the 16 geometry arrays, in both builds
/// (SPEC-LIT §118.2).
///
/// In the f64 build every field borrows the mesh's own array, which IS f64.
/// Under `single` [`HostMesh::geom64`] borrows the f64 shadow
/// [`HostGeom64`] when one is present and every array still matches the
/// stored `Scalar` array bit for bit, and widens the stored arrays otherwise
/// - all or nothing, so a view never mixes the two precisions.
pub struct Geom64<'a> {
    pub v: Cow<'a, [f64]>,
    pub c: Cow<'a, [DVec3]>,
    pub sf: Cow<'a, [DVec3]>,
    pub mag_sf: Cow<'a, [f64]>,
    pub cf: Cow<'a, [DVec3]>,
    pub weights: Cow<'a, [f64]>,
    pub delta_coeffs: Cow<'a, [f64]>,
    pub non_orth_corr: Cow<'a, [DVec3]>,
    pub skew_corr: Cow<'a, [DVec3]>,
    pub b_sf: Cow<'a, [DVec3]>,
    pub b_mag_sf: Cow<'a, [f64]>,
    pub b_cf: Cow<'a, [DVec3]>,
    pub b_delta_coeffs: Cow<'a, [f64]>,
    pub b_non_orth_corr: Cow<'a, [DVec3]>,
    pub b_y: Cow<'a, [f64]>,
    pub b_weights: Cow<'a, [f64]>,
}

/// What a patch *is*, topologically. The physical boundary condition applied
/// to a given field is stored per face in `field.rs`; this only describes the
/// patch's geometric role.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchKind {
    /// Ordinary patch; whatever the field's BC says goes.
    Generic = 0,
    /// Wall: wall functions may target it.
    Wall = 1,
    /// 2-D front/back. Contributes nothing to any surface integral.
    Empty = 2,
    /// symmetry / symmetryPlane / slip.
    Symmetry = 3,
    /// Coupled to another patch on the same GPU.
    Cyclic = 4,
    /// Coupled across MPI. Unused in this single-GPU build.
    Processor = 5,
    /// A conformal fluid/solid (or solid/solid) conjugate interface -
    /// SPEC-LIT S47.4. Topologically a `Cyclic` couple with a zero transform:
    /// `b_nbr_cell` names the cell on the other side, in the CONCATENATED
    /// thermal-mesh numbering, so `lduAmul` and
    /// `lduAddBoundaryContributions` - which test `bNbrCell >= 0`, never
    /// "cyclic" - solve it implicitly with no new matrix code.
    ///
    /// It is a SEPARATE discriminant from [`Self::Cyclic`] for two reasons,
    /// both in S47.3. `fvLapNonOrth`'s cyclic branch interpolates the two
    /// cells' gradients across the couple, which is meaningless where `kappa`
    /// and `grad T` are both discontinuous, so an interface face is skipped
    /// there instead. And every OTHER kernel's cyclic branch reads
    /// `psi[nbr]` in place of the evaluated face value, which cannot
    /// represent the `R_c` temperature jump; an interface face falls into the
    /// uncoupled branch and is read from `bf[bf]`, the Robin face value of
    /// (S47.5), which can.
    ///
    /// No mesh this crate read before SPEC-LIT S47 carries it, so every
    /// existing case is unmoved by construction.
    Interface = 6,
    /// An axisymmetric wedge side, SPEC-LIT section 119. Until BC-04 every
    /// solver path treats it as `Symmetry`.
    Wedge = 7,
}

impl PatchKind {
    /// Map an OpenFOAM `type` string from `constant/polyMesh/boundary`.
    pub fn from_type(t: &str) -> Self {
        match t {
            "wall" | "mappedWall" => Self::Wall,
            "empty" => Self::Empty,
            "symmetry" | "symmetryPlane" => Self::Symmetry,
            "wedge" => Self::Wedge,
            // SPEC-LIT 120.13: `cyclicAMI` reaches here already imprinted
            // conformal by the polyMesh reader.
            "cyclic" | "cyclicAMI" | "cyclicSlip" => Self::Cyclic,
            "processor" | "processorCyclic" => Self::Processor,
            _ => Self::Generic,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Generic => "generic",
            Self::Wall => "wall",
            Self::Empty => "empty",
            Self::Symmetry => "symmetry",
            Self::Cyclic => "cyclic",
            Self::Processor => "processor",
            Self::Interface => "interface",
            Self::Wedge => "wedge",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PatchInfo {
    pub name: String,
    /// Raw OpenFOAM patch type string, kept verbatim for round-tripping.
    pub type_name: String,
    pub kind: PatchKind,
    /// Offset into the FLATTENED boundary-face arrays - not the global face
    /// index. `startFace - nInternalFaces` in OpenFOAM terms.
    pub start: usize,
    pub size: usize,
    /// For a cyclic patch, the index of the patch it couples to.
    pub nbr_patch: Option<usize>,
}

/// The mesh on the host, after reading polyMesh and computing the
/// finite-volume geometry. Exists only during setup and for the CPU reference.
#[derive(Debug, Default, Clone)]
pub struct HostMesh {
    pub n_cells: usize,
    pub n_internal_faces: usize,
    pub n_boundary_faces: usize,
    pub n_points: usize,

    // ---- lduAddressing ----------------------------------------------------
    /// `[n_internal_faces]`, equals `lduAddr().lowerAddr()`
    pub owner: Vec<Label>,
    /// `[n_internal_faces]`, equals `lduAddr().upperAddr()`
    pub neighbour: Vec<Label>,

    // ---- cell geometry ----------------------------------------------------
    /// `[n_cells]` cell volumes
    pub v: Vec<Scalar>,
    /// `[n_cells]` cell centres
    pub c: Vec<Vec3>,

    // ---- internal face geometry ------------------------------------------
    /// `[n_if]` outward area vector, owner -> neighbour
    pub sf: Vec<Vec3>,
    pub mag_sf: Vec<Scalar>,
    pub cf: Vec<Vec3>,
    /// `[n_if]` linear interpolation weight of the OWNER
    pub weights: Vec<Scalar>,
    /// `[n_if]` NON-ORTHOGONAL delta coefficients - what the laplacian and
    /// snGrad use. Coincides with `1/|d|` on an orthogonal mesh.
    pub delta_coeffs: Vec<Scalar>,
    pub non_orth_corr: Vec<Vec3>,
    /// `[n_if]` the SKEWNESS vector of SPEC-LIT S74.4,
    /// `s_f = Cf - (C_P + (1 - w) d)`: the offset from the point the
    /// interpolation weight actually places `psi_f` at - where the face plane
    /// cuts the line `P-N` - to the face CENTROID, which is the point
    /// Green-Gauss and the midpoint rule both assume it is.
    ///
    /// Exactly zero on a mesh whose faces are unskewed, because there `w` is
    /// `1/2` and `Cf` is the midpoint of `C_P C_N`. Non-zero at a 2:1
    /// refinement interface, where it is `0.1421 |d|`.
    pub skew_corr: Vec<Vec3>,

    // ---- boundary faces, all patches flattened ---------------------------
    pub b_face_cells: Vec<Label>,
    pub b_sf: Vec<Vec3>,
    pub b_mag_sf: Vec<Scalar>,
    pub b_cf: Vec<Vec3>,
    pub b_delta_coeffs: Vec<Scalar>,
    /// `[n_bf]` the over-relaxed explicit non-orthogonal correction vector
    /// (SPEC-LIT section 2.4), computed through the cyclic delta for a
    /// coupled face; `Vec3::ZERO` on every uncoupled boundary face, where the
    /// boundary condition is imposed directly on the face rather than
    /// interpolated across a `d` that could be non-collinear with `Sf`.
    pub b_non_orth_corr: Vec<Vec3>,
    /// `[n_bf]` wall-normal distance of the adjacent cell centre, `nf . delta`
    pub b_y: Vec<Scalar>,
    /// `[n_bf]` cyclic: the cell across the couple; `-1` otherwise
    pub b_nbr_cell: Vec<Label>,
    /// `[n_bf]` coupled: the boundary FACE on the other side of the couple;
    /// `-1` otherwise - SPEC-LIT §48.3.
    ///
    /// The pairing has always existed (`mesh/geometry.rs::cyclic_pairing`
    /// computes it, and `b_nbr_cell` is derived from it); it was thrown away
    /// after that one use. It is kept now because a coupled face's two
    /// `boundary_coeffs` are the two halves of ONE matrix entry pair, and
    /// `solver::matrix_is_symmetric` cannot compare them without knowing
    /// which face is which - which is the blind spot §48.3 closes.
    pub b_nbr_face: Vec<Label>,
    /// `[n_bf]` cyclic: interpolation weight; `1` otherwise
    pub b_weights: Vec<Scalar>,
    /// `[n_bf]` `PatchKind` of the owning patch, as `i32`
    pub b_kind: Vec<Label>,
    /// `[n_bf]` index of the owning patch
    pub b_patch: Vec<Label>,

    pub patches: Vec<PatchInfo>,

    /// The derived wedge of SPEC-LIT section 119.1; `None` when the mesh has
    /// no wedge patch. Set by `io::polymesh::build_host_mesh`.
    pub wedge: Option<wedge::WedgeInfo>,

    // ---- cell -> face CSR (built, not read) ------------------------------
    /// `[n_cells + 1]`
    pub cf_offset: Vec<Label>,
    /// `[2 * n_internal_faces]` internal face id
    pub cf_face: Vec<Label>,
    /// `[2 * n_internal_faces]` 1 if this cell is the face's owner
    pub cf_own: Vec<Label>,

    // ---- cell -> boundary face CSR ---------------------------------------
    /// `[n_cells + 1]`
    pub bcf_offset: Vec<Label>,
    /// `[n_boundary_faces]`
    pub bcf_face: Vec<Label>,

    // ---- the merged, GLOBAL-face-ordered row map - SPEC-LIT §70 ----------
    /// `[n_internal_faces + n_boundary_faces]` the GLOBAL id of every face,
    /// indexed by SLOT: slot `f` for internal face `f`, slot
    /// `n_internal_faces + bf` for boundary face `bf` - the polyMesh face
    /// numbering.
    ///
    /// **Empty means the identity**, which is what an undecomposed mesh has
    /// and what every mesh this crate can currently read gets. It exists so
    /// that the order a row of `A psi` is summed in is a property of the MESH
    /// rather than of the partition: cut an internal face and it becomes a
    /// boundary face on both sides, which moves its term between the two CSRs
    /// above and renumbers everything after it. See §70.1.
    pub global_face: Vec<Label>,

    /// `[n_cells + 1]` offsets into [`Self::rf_face`] - SPEC-LIT §70.2.
    pub rf_offset: Vec<Label>,
    /// `[2 * n_internal_faces + n_boundary_faces]` the face's index in its OWN
    /// array: an internal face id when [`Self::rf_flags`] has
    /// [`topology::RF_BOUNDARY`] clear, a boundary face id when it is set.
    ///
    /// Every cell's slice is ascending in GLOBAL face id. Under the identity
    /// map that is bit-for-bit `cf_face`'s slice followed by `bcf_face`'s, and
    /// §70.3 is the argument that it must be.
    pub rf_face: Vec<Label>,
    /// `[2 * n_internal_faces + n_boundary_faces]`
    /// [`topology::RF_OWNS`] | [`topology::RF_BOUNDARY`].
    pub rf_flags: Vec<Label>,

    /// SPEC-LIT §118.2: the f64 geometry the `Scalar` arrays were rounded
    /// from, set by `compute_geometry`; `None` for a mesh whose geometry came
    /// from anywhere else. Single build only; a driver that no longer needs
    /// the f64 view calls [`Self::release_geom64`].
    #[cfg(feature = "single")]
    pub geom64: Option<Box<HostGeom64>>,

    /// The world position of the LOCAL coordinate origin every stored
    /// position is measured from (SPEC-LIT 118.7): `x_world = x_local + O`,
    /// the add in f64. ZERO for every mesh built without a local origin -
    /// `build_host_mesh` and every blockgen path - and always ZERO in the
    /// f64 build, where nothing shifts.
    pub origin: DVec3,

    // ---- the processor-face marks - SPEC-LIT 139.8 (PAR-13a) -------------
    /// `[n_boundary_faces]` or EMPTY. EMPTY means "no processor face", which
    /// is every mesh except a decomposed part, so every mesh that predates
    /// this array means the same thing it always did. Per face:
    ///
    /// - `-1` not a processor face (a real boundary face, or an inherited
    ///   cyclic couple);
    /// - `1` a processor face whose GLOBAL owner cell is on this part;
    /// - `0` a processor face whose global owner is on the other part (this
    ///   part's cell is the whole mesh's neighbour).
    ///
    /// The mark is what lets a kernel put a processor face's term back where
    /// the whole mesh put it - in the internal-face position of the merged
    /// row (SPEC-LIT 70) - with the whole mesh's operands rebuilt exactly.
    pub b_proc: Vec<Label>,
    /// `[n_boundary_faces]` or EMPTY: the WHOLE mesh's `weights[g]` of a
    /// processor face - the owner-side weight, whichever side of the cut this
    /// part is on - and `0` on every other face.
    ///
    /// It has to be STORED because the side that does not own the global face
    /// carries `weight_from_offsets(b, a)` in `b_weights` instead (a
    /// recomputation, not a copy), and `1 - (1 - w)` is not `w` in floating
    /// point: the whole weight is not recoverable from the part's own. See
    /// SPEC-LIT 139.8's table of exact rebuilds.
    pub b_proc_w: Vec<Scalar>,
    /// `[n_boundary_faces]` or EMPTY. On a processor face the WHOLE mesh's
    /// centre `c` of the cell on the OTHER side of the cut (the ghost cell),
    /// copied; `Vec3::ZERO` on every other face.
    ///
    /// It has to be STORED because `fvDivCorrection` reads `C[owner]` and
    /// `C[neighbour]`, and on a part the ghost cell's centre is not on the
    /// device (`GpuMesh::c` is `n_cells` long) and cannot be rebuilt bitwise
    /// from face data. Filled together with [`Self::b_proc`] by `decompose`,
    /// face by face, so the two stay the same length by construction.
    /// SPEC-LIT 139.9.
    pub b_proc_c: Vec<Vec3>,
}

/// What `HostMesh::check` found. Printing it is the first thing every binary
/// does, because a mesh that does not close is not worth solving on.
///
/// Every real-valued field is f64 (SPEC-LIT §118.2), computed from the
/// `geom64` view - the identity in the f64 build.
#[derive(Debug, Clone)]
pub struct MeshReport {
    /// Computed in f64 (§118).
    pub total_volume: f64,
    /// Computed in f64 (§118).
    pub min_volume: f64,
    /// Computed in f64 (§118).
    pub max_volume: f64,
    pub min_volume_cell: usize,
    /// Maximum face non-orthogonality, degrees. Computed in f64 (§118).
    pub max_non_orth_deg: f64,
    /// Computed in f64 (§118).
    pub mean_non_orth_deg: f64,
    /// `max |sum_f s*Sf| / V^(2/3)` over cells. A correct mesh closes to
    /// round-off; anything above ~1e-10 means the face winding is wrong.
    /// Computed in f64 (§118).
    pub max_closure_error: f64,
    pub max_closure_cell: usize,
    /// `true` when owner < neighbour everywhere and faces are sorted by
    /// (owner, neighbour) - the upper-triangular order the LDU addressing and
    /// every gather kernel assume.
    pub ldu_ordered: bool,
    /// How many disjoint cell regions the internal faces leave the mesh in:
    /// 1 for a mesh that is one piece. Sealed pockets a mesher left behind -
    /// the case that forced this field - stand out as regions of a few cells
    /// beside the one the domain is made of. Per-cell labels: see
    /// `mesh::geometry::cell_regions`.
    pub n_regions: usize,
    /// Cells per region, largest first; empty on a mesh with no cells.
    pub region_sizes: Vec<usize>,
}

impl HostMesh {
    /// SPEC-LIT 120.13: a `cyclicAMI` pair is imprinted ONCE, from the mesh
    /// at rest, as the polyMesh is read; a mesh whose points move would need
    /// the two sides intersected again at every step, which this solver does
    /// not do. Every moving-mesh entry point (`MeshMotion::new`,
    /// `AleMesh::new`) calls this first, and it refuses by name, naming
    /// `who` and the patch.
    pub fn refuse_a_moving_cyclic_ami(&self, who: &str) -> Result<()> {
        match self.patches.iter().find(|p| p.type_name == "cyclicAMI") {
            Some(p) => Err(Error::Mesh(format!(
                "{who}: patch '{}' is cyclicAMI, a static interface imprinted once from the \
                 mesh at rest; on a moving mesh its two sides would have to be intersected \
                 again at every step, which this solver does not do. Mesh the interface \
                 conformal and write cyclic, or keep the mesh still (SPEC-LIT 120.13)",
                p.name
            ))),
            None => Ok(()),
        }
    }

    /// Invert `owner`/`neighbour` into the two CSR maps, and build the merged
    /// global-face-ordered row map on top of them.
    ///
    /// Within each cell the faces are kept in ascending face index so the
    /// gather order is deterministic, which is what makes results bitwise
    /// reproducible across runs. The merged map (SPEC-LIT §70) additionally
    /// makes that order a property of the MESH rather than of the partition,
    /// by keying it on the global face id instead of the local one.
    pub fn build_cell_face_maps(&mut self) {
        crate::mesh::topology::build_cell_face_maps(self)
    }

    /// Compute `v`, `c`, `sf`, `mag_sf`, `cf`, `weights`, `delta_coeffs`,
    /// `non_orth_corr`, `b_non_orth_corr` and the boundary metrics from raw
    /// points and faces.
    /// Mirrors `primitiveMesh` + `surfaceInterpolation`.
    ///
    /// Generic over the point type (SPEC-LIT §118.2): `Vec3` or, under
    /// `single`, `DVec3`. The sweep itself computes in f64 and rounds once
    /// into the `Scalar` arrays (§118).
    pub fn compute_geometry<P: GeomPoint>(
        &mut self,
        points: &[P],
        faces: &[Vec<Label>],
    ) -> Result<()> {
        crate::mesh::geometry::compute(self, points, faces)
    }

    /// A LOCAL stored position in WORLD coordinates (SPEC-LIT 118.7):
    /// `x_world = f64(x_local) + O`, the add in f64. The f64 build has no
    /// local origin, so the value comes back unchanged - no arithmetic is
    /// added, not even `+ 0.0`, which would turn `-0.0` into `+0.0`.
    pub fn world(&self, p: Vec3) -> DVec3 {
        #[cfg(feature = "single")]
        {
            to_dvec3(p) + self.origin
        }
        #[cfg(not(feature = "single"))]
        {
            let _ = self;
            p
        }
    }

    /// The same for a value of the [`Self::geom64`] view, which is local too
    /// (`world = local + origin`).
    pub fn world64(&self, p: DVec3) -> DVec3 {
        #[cfg(feature = "single")]
        {
            p + self.origin
        }
        #[cfg(not(feature = "single"))]
        {
            let _ = self;
            p
        }
    }

    /// A WORLD position as the mesh stores it, ONE rounding (118.7c): the
    /// subtraction in f64, then the single rounding of SPEC-LIT 118.2 into
    /// the stored `Scalar`. The f64 build returns the value unchanged.
    pub fn local(&self, w: DVec3) -> Vec3 {
        #[cfg(feature = "single")]
        {
            to_vec3(w - self.origin)
        }
        #[cfg(not(feature = "single"))]
        {
            let _ = self;
            w
        }
    }

    /// World -> local in f64, no rounding at all.
    pub fn local64(&self, w: DVec3) -> DVec3 {
        #[cfg(feature = "single")]
        {
            w - self.origin
        }
        #[cfg(not(feature = "single"))]
        {
            let _ = self;
            w
        }
    }

    pub fn check(&self) -> MeshReport {
        crate::mesh::geometry::check(self)
    }

    /// The f64 view of the 16 geometry arrays (SPEC-LIT §118.2). In the f64
    /// build this borrows the mesh's own arrays. Under `single` it borrows
    /// the shadow `HostGeom64` when every one of the 16 arrays still matches
    /// the stored `Scalar` array bit for bit, and widens the stored arrays
    /// otherwise - all or nothing.
    pub fn geom64(&self) -> Geom64<'_> {
        #[cfg(not(feature = "single"))]
        {
            Geom64 {
                v: Cow::Borrowed(&self.v),
                c: Cow::Borrowed(&self.c),
                sf: Cow::Borrowed(&self.sf),
                mag_sf: Cow::Borrowed(&self.mag_sf),
                cf: Cow::Borrowed(&self.cf),
                weights: Cow::Borrowed(&self.weights),
                delta_coeffs: Cow::Borrowed(&self.delta_coeffs),
                non_orth_corr: Cow::Borrowed(&self.non_orth_corr),
                skew_corr: Cow::Borrowed(&self.skew_corr),
                b_sf: Cow::Borrowed(&self.b_sf),
                b_mag_sf: Cow::Borrowed(&self.b_mag_sf),
                b_cf: Cow::Borrowed(&self.b_cf),
                b_delta_coeffs: Cow::Borrowed(&self.b_delta_coeffs),
                b_non_orth_corr: Cow::Borrowed(&self.b_non_orth_corr),
                b_y: Cow::Borrowed(&self.b_y),
                b_weights: Cow::Borrowed(&self.b_weights),
            }
        }
        #[cfg(feature = "single")]
        {
            if self.geom64_shadow_is_fresh() {
                // Unwrap is safe: `fresh` is exactly `self.geom64.is_some()`
                // AND every array matching.
                let g = self.geom64.as_ref().unwrap();
                Geom64 {
                    v: Cow::Borrowed(&g.v),
                    c: Cow::Borrowed(&g.c),
                    sf: Cow::Borrowed(&g.sf),
                    mag_sf: Cow::Borrowed(&g.mag_sf),
                    cf: Cow::Borrowed(&g.cf),
                    weights: Cow::Borrowed(&g.weights),
                    delta_coeffs: Cow::Borrowed(&g.delta_coeffs),
                    non_orth_corr: Cow::Borrowed(&g.non_orth_corr),
                    skew_corr: Cow::Borrowed(&g.skew_corr),
                    b_sf: Cow::Borrowed(&g.b_sf),
                    b_mag_sf: Cow::Borrowed(&g.b_mag_sf),
                    b_cf: Cow::Borrowed(&g.b_cf),
                    b_delta_coeffs: Cow::Borrowed(&g.b_delta_coeffs),
                    b_non_orth_corr: Cow::Borrowed(&g.b_non_orth_corr),
                    b_y: Cow::Borrowed(&g.b_y),
                    b_weights: Cow::Borrowed(&g.b_weights),
                }
            } else {
                Geom64 {
                    v: Cow::Owned(self.v.iter().map(|&x| f64::from(x)).collect()),
                    c: Cow::Owned(self.c.iter().map(|&p| to_dvec3(p)).collect()),
                    sf: Cow::Owned(self.sf.iter().map(|&p| to_dvec3(p)).collect()),
                    mag_sf: Cow::Owned(self.mag_sf.iter().map(|&x| f64::from(x)).collect()),
                    cf: Cow::Owned(self.cf.iter().map(|&p| to_dvec3(p)).collect()),
                    weights: Cow::Owned(self.weights.iter().map(|&x| f64::from(x)).collect()),
                    delta_coeffs: Cow::Owned(self.delta_coeffs.iter().map(|&x| f64::from(x)).collect()),
                    non_orth_corr: Cow::Owned(self.non_orth_corr.iter().map(|&p| to_dvec3(p)).collect()),
                    skew_corr: Cow::Owned(self.skew_corr.iter().map(|&p| to_dvec3(p)).collect()),
                    b_sf: Cow::Owned(self.b_sf.iter().map(|&p| to_dvec3(p)).collect()),
                    b_mag_sf: Cow::Owned(self.b_mag_sf.iter().map(|&x| f64::from(x)).collect()),
                    b_cf: Cow::Owned(self.b_cf.iter().map(|&p| to_dvec3(p)).collect()),
                    b_delta_coeffs: Cow::Owned(self.b_delta_coeffs.iter().map(|&x| f64::from(x)).collect()),
                    b_non_orth_corr: Cow::Owned(self.b_non_orth_corr.iter().map(|&p| to_dvec3(p)).collect()),
                    b_y: Cow::Owned(self.b_y.iter().map(|&x| f64::from(x)).collect()),
                    b_weights: Cow::Owned(self.b_weights.iter().map(|&x| f64::from(x)).collect()),
                }
            }
        }
    }

    /// `true` exactly when [`Self::geom64`] borrows an f64 array that is not
    /// merely a widening of the stored `Scalar` array: always in the f64
    /// build (the arrays ARE f64), and under `single` exactly when a fresh
    /// shadow is present.
    pub fn geom64_is_shadow(&self) -> bool {
        #[cfg(feature = "single")]
        {
            self.geom64_shadow_is_fresh()
        }
        #[cfg(not(feature = "single"))]
        {
            let _ = self;
            true
        }
    }

    /// The all-or-nothing freshness test of [`Self::geom64`], under `single`:
    /// the shadow exists, all 16 arrays have the stored lengths, and every
    /// element rounds to the stored `Scalar` bit for bit.
    #[cfg(feature = "single")]
    fn geom64_shadow_is_fresh(&self) -> bool {
        let same_bits = |a: &DVec3, b: &Vec3| {
            (a.x as f32).to_bits() == b.x.to_bits()
                && (a.y as f32).to_bits() == b.y.to_bits()
                && (a.z as f32).to_bits() == b.z.to_bits()
        };
        let same_scalar = |a: &f64, b: &Scalar| (*a as f32).to_bits() == b.to_bits();
        let Some(g) = &self.geom64 else { return false };
        g.v.len() == self.v.len()
            && g.c.len() == self.c.len()
            && g.sf.len() == self.sf.len()
            && g.mag_sf.len() == self.mag_sf.len()
            && g.cf.len() == self.cf.len()
            && g.weights.len() == self.weights.len()
            && g.delta_coeffs.len() == self.delta_coeffs.len()
            && g.non_orth_corr.len() == self.non_orth_corr.len()
            && g.skew_corr.len() == self.skew_corr.len()
            && g.b_sf.len() == self.b_sf.len()
            && g.b_mag_sf.len() == self.b_mag_sf.len()
            && g.b_cf.len() == self.b_cf.len()
            && g.b_delta_coeffs.len() == self.b_delta_coeffs.len()
            && g.b_non_orth_corr.len() == self.b_non_orth_corr.len()
            && g.b_y.len() == self.b_y.len()
            && g.b_weights.len() == self.b_weights.len()
            && g.v.iter().zip(&self.v).all(|(a, b)| same_scalar(a, b))
            && g.c.iter().zip(&self.c).all(|(a, b)| same_bits(a, b))
            && g.sf.iter().zip(&self.sf).all(|(a, b)| same_bits(a, b))
            && g.mag_sf.iter().zip(&self.mag_sf).all(|(a, b)| same_scalar(a, b))
            && g.cf.iter().zip(&self.cf).all(|(a, b)| same_bits(a, b))
            && g.weights.iter().zip(&self.weights).all(|(a, b)| same_scalar(a, b))
            && g.delta_coeffs.iter().zip(&self.delta_coeffs).all(|(a, b)| same_scalar(a, b))
            && g.non_orth_corr.iter().zip(&self.non_orth_corr).all(|(a, b)| same_bits(a, b))
            && g.skew_corr.iter().zip(&self.skew_corr).all(|(a, b)| same_bits(a, b))
            && g.b_sf.iter().zip(&self.b_sf).all(|(a, b)| same_bits(a, b))
            && g.b_mag_sf.iter().zip(&self.b_mag_sf).all(|(a, b)| same_scalar(a, b))
            && g.b_cf.iter().zip(&self.b_cf).all(|(a, b)| same_bits(a, b))
            && g.b_delta_coeffs.iter().zip(&self.b_delta_coeffs).all(|(a, b)| same_scalar(a, b))
            && g.b_non_orth_corr.iter().zip(&self.b_non_orth_corr).all(|(a, b)| same_bits(a, b))
            && g.b_y.iter().zip(&self.b_y).all(|(a, b)| same_scalar(a, b))
            && g.b_weights.iter().zip(&self.b_weights).all(|(a, b)| same_scalar(a, b))
    }

    /// A driver that no longer needs the f64 geometry may drop it (the view
    /// then widens the `Scalar` arrays). Does nothing in the f64 build.
    pub fn release_geom64(&mut self) {
        #[cfg(feature = "single")]
        {
            self.geom64 = None;
        }
        #[cfg(not(feature = "single"))]
        {
            let _ = self;
        }
    }

    /// Human-readable summary, in the same shape the C++ version printed so
    /// the two can be diffed.
    pub fn print_report(&self) {
        crate::mesh::geometry::print_report(self)
    }

    /// `+1` when `cell` owns `face`, `-1` when it is the neighbour.
    #[inline]
    pub fn face_sign(&self, cell: usize, face: usize) -> Scalar {
        if self.owner[face] as usize == cell {
            1.0
        } else {
            -1.0
        }
    }
}

/// The device-resident mirror. Uploaded once; its topology and addressing
/// are immutable thereafter; its sixteen geometry arrays are rewritten in
/// place by `mesh::ale::AleMesh::recompute_in_place` when the mesh moves,
/// through a shared borrow (SPEC-LIT 105.2). `total_volume` below is the
/// volume at upload and is stale after the first move
/// (`AleMesh::total_volume` re-folds it).
///
/// Every field is a separate `DevBuf` rather than a packed struct of raw
/// pointers: `cudarc` tracks stream dependencies per buffer when they are
/// passed with `.arg(&buf)`, and hand-rolling a pointer struct would throw
/// that tracking away - which is precisely the safety this port is for.
pub struct GpuMesh {
    pub n_cells: usize,
    pub n_internal_faces: usize,
    pub n_boundary_faces: usize,
    /// Ghost cells `n_cells .. n_cells + n_halo`; 0 on a whole mesh;
    /// SPEC-LIT 139.1. A decomposed part's `b_nbr_cell` entries point into
    /// this range, so every cell buffer this mesh solves on is `n_local()`
    /// long. Nothing exchanges the range here (PAR-10a): the halo only has
    /// to EXIST.
    pub n_halo: usize,

    pub owner: DevBuf<Label>,
    pub neighbour: DevBuf<Label>,

    pub v: DevBuf<Scalar>,
    pub c: DevBuf<Vec3>,

    pub sf: DevBuf<Vec3>,
    pub mag_sf: DevBuf<Scalar>,
    pub cf: DevBuf<Vec3>,
    pub weights: DevBuf<Scalar>,
    pub delta_coeffs: DevBuf<Scalar>,
    pub non_orth_corr: DevBuf<Vec3>,
    /// SPEC-LIT S74.4. Zero everywhere on an unskewed mesh, and read only by
    /// the `skewCorrected` path, which is not the default.
    pub skew_corr: DevBuf<Vec3>,

    pub b_face_cells: DevBuf<Label>,
    pub b_sf: DevBuf<Vec3>,
    /// SPEC-LIT 119.2, (119.2j): the boundary area vectors the least-squares
    /// reconstruction reads - `S'_f` on the two wedge patches, the face's own
    /// `S_f` on every other. `None` when the mesh has no wedge, and then
    /// `fvc_reconstruct` reads `b_sf` exactly as before.
    pub b_sf_recon: Option<DevBuf<Vec3>>,
    pub b_mag_sf: DevBuf<Scalar>,
    pub b_cf: DevBuf<Vec3>,
    pub b_delta_coeffs: DevBuf<Scalar>,
    pub b_non_orth_corr: DevBuf<Vec3>,
    pub b_y: DevBuf<Scalar>,
    pub b_nbr_cell: DevBuf<Label>,
    /// `[n_bf]` the face across the couple, `-1` otherwise - SPEC-LIT §48.3.
    pub b_nbr_face: DevBuf<Label>,
    /// Some face has one across a couple.
    pub coupled: bool,
    pub b_weights: DevBuf<Scalar>,
    pub b_kind: DevBuf<Label>,
    pub b_patch: DevBuf<Label>,

    pub cf_offset: DevBuf<Label>,
    pub cf_face: DevBuf<Label>,
    pub cf_own: DevBuf<Label>,
    pub bcf_offset: DevBuf<Label>,
    pub bcf_face: DevBuf<Label>,

    /// The merged, global-face-ordered row map - SPEC-LIT §70. One list per
    /// cell covering its internal AND boundary faces, ascending in global face
    /// id, so that the summation order of a row of `A psi` is a property of
    /// the mesh and not of how it was cut up.
    pub rf_offset: DevBuf<Label>,
    pub rf_face: DevBuf<Label>,
    pub rf_flags: DevBuf<Label>,

    /// Kept on the host for reporting only.
    pub patches: Vec<PatchInfo>,
    /// SPEC-LIT 119.2: the mesh's derived wedge of SPEC-LIT 119.1, host
    /// metadata only
    /// - no device buffer. `correct_boundary_conditions_vector` reads it to
    /// decide whether `fldWedgeRefGrad` has anything to rewrite.
    pub wedge: Option<wedge::WedgeInfo>,
    pub total_volume: Scalar,

    // ---- the processor-face marks - SPEC-LIT 139.8 (PAR-13a) -------------
    /// `[n_bf]` `-1` not a processor face, `1` this part holds the global
    /// face's owner, `0` it holds the neighbour. All-unmarked (`-1`) on a
    /// whole mesh, which is what makes the selection rule of the part twins -
    /// `n_proc_faces > 0` - false on every serial path.
    pub b_proc: DevBuf<Label>,
    /// `[n_bf]` the WHOLE mesh's `weights[g]` of a processor face, `0`
    /// elsewhere. Stored because the non-owning side's `b_weights` is a
    /// recomputation the whole weight cannot be recovered from.
    pub b_proc_w: DevBuf<Scalar>,
    /// How many boundary faces are processor faces: the entries of
    /// [`Self::b_proc`] that are `>= 0`, counted once at upload. Zero on a
    /// whole mesh and on every P = 1 part, so the part twins of the
    /// laplacian and the Gauss gradients launch ONLY here.
    pub n_proc_faces: usize,
    /// SPEC-LIT 139.9 (PAR-13b): `[n_bf]` the WHOLE mesh's centre of the cell
    /// on the other side of a processor cut (the ghost cell), ZERO elsewhere.
    /// Stored, not rebuilt: `GpuMesh::c` is `n_cells` long, so the ghost's
    /// centre is not on the device and no face metric gives it back.
    pub b_proc_c: DevBuf<Vec3>,
}

/// Everything a [`GpuMesh`] carries that is **not** geometry: the addressing,
/// the boundary bookkeeping and the §70 row map.
///
/// It exists so that there is exactly one of it. A `GpuMesh` can now be built
/// two ways - from a `HostMesh` that has run the host sweep, or from a
/// [`gpugeom::GpuGeometry`] the device sweep just filled - and §70's guarantee
/// is that a row's summation order is a property of the MESH. Two constructors
/// that each built their own row map would be two rules, and the second one
/// would be wrong the first time someone edited the first. SPEC-LIT §83.4.
struct GpuTopology {
    owner: DevBuf<Label>,
    neighbour: DevBuf<Label>,
    b_face_cells: DevBuf<Label>,
    b_nbr_cell: DevBuf<Label>,
    b_nbr_face: DevBuf<Label>,
    coupled: bool,
    b_kind: DevBuf<Label>,
    b_patch: DevBuf<Label>,
    cf_offset: DevBuf<Label>,
    cf_face: DevBuf<Label>,
    cf_own: DevBuf<Label>,
    bcf_offset: DevBuf<Label>,
    bcf_face: DevBuf<Label>,
    rf_offset: DevBuf<Label>,
    rf_face: DevBuf<Label>,
    rf_flags: DevBuf<Label>,
    // SPEC-LIT 139.8 (PAR-13a): the processor-face marks and the stored
    // whole-mesh weights, both face-sized, and the count of processor faces
    // the operators key on.
    b_proc: DevBuf<Label>,
    b_proc_w: DevBuf<Scalar>,
    n_proc_faces: usize,
    // SPEC-LIT 139.9 (PAR-13b): the stored ghost-cell centre of a processor
    // face, face-sized like the marks.
    b_proc_c: DevBuf<Vec3>,
}

impl GpuTopology {
    fn upload(gpu: &Gpu, m: &HostMesh) -> Result<Self> {
        // SPEC-LIT §70.3. Half the meshes in this crate's tests are written
        // out by hand and never call `build_cell_face_maps`, so the merged row
        // map may not be there. Uploading an empty one would give every row a
        // slice of length zero and make `amul` return `diag*psi` - wrong, and
        // wrong QUIETLY, which is the failure mode this project has been bitten
        // by before. Build it here instead, from the addressing the mesh does
        // carry. Three vectors, not a clone of the mesh.
        //
        // A device-built mesh reaches this by the same route and gets the same
        // answer BY CONSTRUCTION, because there is one copy of these lines:
        // the row map is a function of `owner`, `neighbour`, `b_face_cells`
        // and `global_face`, none of which the geometry sweep touches, so
        // where the geometry was computed cannot move it. §83.4.
        let rebuilt = if m.rf_offset.len() == m.n_cells + 1
            && m.rf_face.len() == 2 * m.n_internal_faces + m.n_boundary_faces
            && m.rf_flags.len() == m.rf_face.len()
        {
            None
        } else {
            Some(topology::row_face_map(
                m.n_cells,
                m.n_internal_faces,
                m.n_boundary_faces,
                &m.owner,
                &m.neighbour,
                &m.b_face_cells,
                &m.global_face,
            ))
        };
        let (rf_offset, rf_face, rf_flags) = match &rebuilt {
            Some((o, f, g)) => (o.as_slice(), f.as_slice(), g.as_slice()),
            None => (
                m.rf_offset.as_slice(),
                m.rf_face.as_slice(),
                m.rf_flags.as_slice(),
            ),
        };

        // SPEC-LIT 139.8 (PAR-13a). EMPTY means "no processor face" - every
        // mesh except a decomposed part, i.e. every mesh this crate could
        // read before PAR-13a - and uploads as all-unmarked, so nothing
        // about a whole mesh's upload moves. A length that is neither the
        // boundary-face count nor EMPTY is a part whose marks were cut or
        // pasted wrong; refuse by name rather than let a kernel read a mark
        // that is not there.
        let (b_proc, b_proc_w, b_proc_c, n_proc) = if m.b_proc.len() == m.n_boundary_faces {
            if m.b_proc_w.len() != m.n_boundary_faces {
                return Err(Error::Config(format!(
                    "mesh: b_proc_w has {} entries for {} boundary faces, \
                     and b_proc marks all of them; the two arrays are filled \
                     together by decompose and every consumer reads both",
                    m.b_proc_w.len(),
                    m.n_boundary_faces
                )));
            }
            // SPEC-LIT 139.9 (PAR-13b): the ghost-cell centres travel with
            // the marks; a full `b_proc` beside a short `b_proc_c` is a
            // kernel reading a centre that is not there.
            if m.b_proc_c.len() != m.n_boundary_faces {
                return Err(Error::Config(format!(
                    "mesh: b_proc_c has {} entries for {} boundary faces, \
                     and b_proc marks all of them; the two arrays are filled \
                     together by decompose and every consumer reads both",
                    m.b_proc_c.len(),
                    m.n_boundary_faces
                )));
            }
            let n = m.b_proc.iter().filter(|&&b| b >= 0).count();
            (
                gpu.upload(&m.b_proc)?,
                gpu.upload(&m.b_proc_w)?,
                gpu.upload(&m.b_proc_c)?,
                n,
            )
        } else if m.b_proc.is_empty() {
            (
                gpu.upload(&vec![-1 as Label; m.n_boundary_faces])?,
                gpu.upload(&vec![0.0 as Scalar; m.n_boundary_faces])?,
                gpu.upload(&vec![Vec3::ZERO; m.n_boundary_faces])?,
                0,
            )
        } else {
            return Err(Error::Config(format!(
                "mesh: b_proc has {} entries for {} boundary faces; it is \
                 either [n_boundary_faces] or EMPTY (no processor face, \
                 every mesh except a decomposed part), never anything else",
                m.b_proc.len(),
                m.n_boundary_faces
            )));
        };

        Ok(Self {
            owner: gpu.upload(&m.owner)?,
            neighbour: gpu.upload(&m.neighbour)?,
            b_face_cells: gpu.upload(&m.b_face_cells)?,
            b_nbr_cell: gpu.upload(&m.b_nbr_cell)?,
            // A mesh built before §48.3, or by hand in a test, may have no
            // pairing array at all. `-1` everywhere is "no couple", which is
            // what every consumer already means by it.
            b_nbr_face: if m.b_nbr_face.len() == m.n_boundary_faces {
                gpu.upload(&m.b_nbr_face)?
            } else {
                gpu.upload(&vec![-1 as Label; m.n_boundary_faces])?
            },
            coupled: m.b_nbr_face.len() == m.n_boundary_faces && m.b_nbr_face.iter().any(|f| *f >= 0),
            b_kind: gpu.upload(&m.b_kind)?,
            b_patch: gpu.upload(&m.b_patch)?,

            cf_offset: gpu.upload(&m.cf_offset)?,
            cf_face: gpu.upload(&m.cf_face)?,
            cf_own: gpu.upload(&m.cf_own)?,
            bcf_offset: gpu.upload(&m.bcf_offset)?,
            bcf_face: gpu.upload(&m.bcf_face)?,

            rf_offset: gpu.upload(rf_offset)?,
            rf_face: gpu.upload(rf_face)?,
            rf_flags: gpu.upload(rf_flags)?,

            b_proc,
            b_proc_w,
            n_proc_faces: n_proc,
            b_proc_c,
        })
    }
}

/// SPEC-LIT 119.2, (119.2j): the boundary area vectors the reconstruction
/// reads, on the host - `S'_f` on the front and back wedge patches, the
/// face's own `S_f` on every other. `None` when the mesh has no wedge.
///
/// All arithmetic is f64 through [`HostMesh::geom64`], each vector cast to
/// `Scalar` once. A mesh whose wedge is `Some` came through
/// `io::polymesh::build_host_mesh`, which populated the host geometry before
/// `derive_wedge` read it - so the f64 view here is the mesh's real
/// geometry, in either constructor.
fn b_sf_recon_host(m: &HostMesh) -> Option<Vec<Vec3>> {
    let w = m.wedge.as_ref()?;
    let g = m.geom64();
    let (back, front) = (&m.patches[w.back], &m.patches[w.front]);
    Some(
        g.b_sf
            .iter()
            .enumerate()
            .map(|(f, &sf)| {
                let d = if f >= front.start && f < front.start + front.size {
                    wedge::recon_area(sf, w.axis, w.theta, 1.0)
                } else if f >= back.start && f < back.start + back.size {
                    wedge::recon_area(sf, w.axis, w.theta, -1.0)
                } else {
                    sf
                };
                to_vec3(d)
            })
            .collect(),
    )
}

impl GpuMesh {
    /// The length every CELL buffer on this mesh has: the owned cells plus
    /// the halo of SPEC-LIT 139.1. Face buffers stay face-sized. On a whole
    /// mesh this is `n_cells`.
    #[inline]
    pub fn n_local(&self) -> usize {
        self.n_cells + self.n_halo
    }

    /// SPEC-LIT 139.1 (PAR-09): upload a decomposed part and give its halo
    /// room. A part IS an ordinary mesh - the upload is the plain
    /// [`GpuMesh::upload`], unchanged - and only the count is added, refused
    /// by name when some `b_nbr_cell` would point past the room asked for:
    /// the kernels read `psi[bNbrCell[f]]` unconditionally, and a short
    /// buffer is a read out of bounds rather than an error.
    pub fn upload_with_halo(gpu: &Gpu, m: &HostMesh, n_halo: usize) -> Result<Self> {
        let room = m.n_cells + n_halo;
        for (bf, &nbr) in m.b_nbr_cell.iter().enumerate() {
            if nbr >= 0 && (nbr as usize) >= room {
                return Err(Error::Config(format!(
                    "GpuMesh::upload_with_halo: boundary face {bf} names \
                     neighbour cell {nbr}, past n_cells + n_halo = {room}; \
                     n_halo = {n_halo} is too small for this part. The \
                     processor faces' neighbours live in the halo and every \
                     cell buffer must be n_cells + n_halo long"
                )));
            }
        }
        let mut g = Self::upload(gpu, m)?;
        g.n_halo = n_halo;
        Ok(g)
    }

    pub fn upload(gpu: &Gpu, m: &HostMesh) -> Result<Self> {
        let t = GpuTopology::upload(gpu, m)?;

        Ok(Self {
            n_cells: m.n_cells,
            n_internal_faces: m.n_internal_faces,
            n_boundary_faces: m.n_boundary_faces,
            n_halo: 0,

            owner: t.owner,
            neighbour: t.neighbour,

            v: gpu.upload(&m.v)?,
            c: gpu.upload(&m.c)?,

            sf: gpu.upload(&m.sf)?,
            mag_sf: gpu.upload(&m.mag_sf)?,
            cf: gpu.upload(&m.cf)?,
            weights: gpu.upload(&m.weights)?,
            delta_coeffs: gpu.upload(&m.delta_coeffs)?,
            non_orth_corr: gpu.upload(&m.non_orth_corr)?,
            // A mesh written out by hand in a test may never have run the
            // geometry sweep. Zero is what an unskewed mesh's skewness vector
            // IS, so an absent array and a uniform mesh give the same answer -
            // and a buffer of the right length, which the kernels index
            // unconditionally.
            skew_corr: if m.skew_corr.len() == m.n_internal_faces {
                gpu.upload(&m.skew_corr)?
            } else {
                gpu.upload(&vec![Vec3::ZERO; m.n_internal_faces])?
            },

            b_face_cells: t.b_face_cells,
            b_sf: gpu.upload(&m.b_sf)?,
            b_sf_recon: b_sf_recon_host(m).map(|v| gpu.upload(&v)).transpose()?,
            b_mag_sf: gpu.upload(&m.b_mag_sf)?,
            b_cf: gpu.upload(&m.b_cf)?,
            b_delta_coeffs: gpu.upload(&m.b_delta_coeffs)?,
            b_non_orth_corr: gpu.upload(&m.b_non_orth_corr)?,
            b_y: gpu.upload(&m.b_y)?,
            b_nbr_cell: t.b_nbr_cell,
            b_nbr_face: t.b_nbr_face,
            coupled: t.coupled,
            b_weights: gpu.upload(&m.b_weights)?,
            b_kind: t.b_kind,
            b_patch: t.b_patch,

            cf_offset: t.cf_offset,
            cf_face: t.cf_face,
            cf_own: t.cf_own,
            bcf_offset: t.bcf_offset,
            bcf_face: t.bcf_face,

            rf_offset: t.rf_offset,
            rf_face: t.rf_face,
            rf_flags: t.rf_flags,

            patches: m.patches.clone(),
            wedge: m.wedge.clone(),
            total_volume: m.v.iter().copied().sum(),

            b_proc: t.b_proc,
            b_proc_w: t.b_proc_w,
            n_proc_faces: t.n_proc_faces,
            b_proc_c: t.b_proc_c,
        })
    }

    /// The device-resident constructor: the topology from `m`, the geometry
    /// **moved** out of a [`gpugeom::GpuGeometry`] the device sweep just
    /// filled, and not one geometric array through the host.
    ///
    /// SPEC-LIT §83. `GpuMesh::upload` is how a mesh reaches the device when
    /// the geometry was computed on the host; this is how it reaches the
    /// device when the geometry never left it. §82.2 measured the two costs
    /// that removes at 13824 cells - the sixteen-array download inside
    /// `gpu_compute_geometry` and the sixteen-array upload inside
    /// `GpuMesh::upload` - and §83.3 measures what is left.
    ///
    /// The sixteen `DevBuf`s are moved, not copied: `g` is consumed, so there
    /// is no moment at which the same geometry exists twice on the device and
    /// no way to hand the same buffers to two meshes.
    ///
    /// **The row map is the same rule.** Both constructors go through the one
    /// private `GpuTopology::upload`, which is the only copy of §70.3's
    /// rebuild, so an adapted mesh cannot get a different row from a
    /// generated one.
    ///
    /// **Refused by name.** `m.v` must already hold the cell volumes.
    /// `total_volume` is `v.iter().sum()` - a fold in ascending cell id - and
    /// this constructor will not silently spend a device-to-host copy to get
    /// it, nor quietly substitute a tree reduction that would not be the same
    /// bits. **Alternative: `m.v = g.download_volumes(gpu)?` before the
    /// call**, which is the one array §83.3 accounts for and the same array
    /// `adapt::plan` needs anyway for the conservative weights of §75.6.
    pub fn from_device_geometry(
        gpu: &Gpu,
        m: &HostMesh,
        g: gpugeom::GpuGeometry,
    ) -> Result<Self> {
        let want = [
            ("cells", g.n_cells, m.n_cells),
            ("internal faces", g.n_internal_faces, m.n_internal_faces),
            ("boundary faces", g.n_boundary_faces, m.n_boundary_faces),
        ];
        for (what, got, exp) in want {
            if got != exp {
                return Err(Error::Mesh(format!(
                    "GpuMesh::from_device_geometry: the device geometry was computed for \
                     {got} {what} and the host mesh has {exp}. The two must be the same \
                     mesh; call mesh::gpugeom::gpu_geometry_resident on THIS mesh, or use \
                     GpuMesh::upload, which needs no device geometry"
                )));
            }
        }
        if m.v.len() != m.n_cells {
            return Err(Error::Mesh(format!(
                "GpuMesh::from_device_geometry: the host mesh carries {} cell volumes for \
                 {} cells, and `total_volume` is the ascending-cell-id fold of them. This \
                 constructor will not spend a hidden download to get it. Set `mesh.v = \
                 geometry.download_volumes(gpu)?` first - one array of the sixteen, which \
                 SPEC-LIT §83.3 accounts for - or use GpuMesh::upload",
                m.v.len(),
                m.n_cells
            )));
        }

        let t = GpuTopology::upload(gpu, m)?;

        Ok(Self {
            n_cells: m.n_cells,
            n_internal_faces: m.n_internal_faces,
            n_boundary_faces: m.n_boundary_faces,
            n_halo: 0,

            owner: t.owner,
            neighbour: t.neighbour,

            v: g.v,
            c: g.c,

            sf: g.sf,
            mag_sf: g.mag_sf,
            cf: g.cf,
            weights: g.weights,
            delta_coeffs: g.delta_coeffs,
            non_orth_corr: g.non_orth_corr,
            skew_corr: g.skew_corr,

            b_face_cells: t.b_face_cells,
            b_sf: g.b_sf,
            b_sf_recon: b_sf_recon_host(m).map(|v| gpu.upload(&v)).transpose()?,
            b_mag_sf: g.b_mag_sf,
            b_cf: g.b_cf,
            b_delta_coeffs: g.b_delta_coeffs,
            b_non_orth_corr: g.b_non_orth_corr,
            b_y: g.b_y,
            b_nbr_cell: t.b_nbr_cell,
            b_nbr_face: t.b_nbr_face,
            coupled: t.coupled,
            b_weights: g.b_weights,
            b_kind: t.b_kind,
            b_patch: t.b_patch,

            cf_offset: t.cf_offset,
            cf_face: t.cf_face,
            cf_own: t.cf_own,
            bcf_offset: t.bcf_offset,
            bcf_face: t.bcf_face,

            rf_offset: t.rf_offset,
            rf_face: t.rf_face,
            rf_flags: t.rf_flags,

            patches: m.patches.clone(),
            wedge: m.wedge.clone(),
            total_volume: m.v.iter().copied().sum(),

            b_proc: t.b_proc,
            b_proc_w: t.b_proc_w,
            n_proc_faces: t.n_proc_faces,
            b_proc_c: t.b_proc_c,
        })
    }
}

/// What [`check_empty_directions`] found on a mesh it does not accept: the
/// first cell whose count of `empty` faces is not the mesh's, that count, the
/// count a one-cell-thick mesh has on every cell (2, or 4 for a 1-D one), and
/// the names of the patches typed `empty`, in patch order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmptyLayerFinding {
    pub cell: usize,
    pub count: usize,
    pub expected: usize,
    pub patches: Vec<String>,
}

/// SPEC-LIT §34.1 (D17-U12 A1): an `empty` patch drops a direction only a one-cell-thick mesh lacks.
/// Ok when no face is empty, or every cell owns the same number (2 or 4) of empty faces;
/// otherwise the first offending cell, its count, and the empty patch names.
///
/// Reads only `patches` and `b_face_cells`, so a mesh built by hand (no
/// geometry, no `b_kind`) is checked the same as a loaded one; an `empty`
/// patch with no faces drops nothing and is not counted. `expected` is
/// 2 when the most common nonzero count is at most 2, else 4 (ties go to the
/// smaller count).
pub fn check_empty_directions(hm: &HostMesh) -> std::result::Result<(), EmptyLayerFinding> {
    let mut count = vec![0usize; hm.n_cells];
    let mut patches = Vec::new();
    for p in hm.patches.iter().filter(|p| p.kind == PatchKind::Empty) {
        patches.push(p.name.clone());
        for &c in &hm.b_face_cells[p.start..p.start + p.size] {
            count[c as usize] += 1;
        }
    }
    if count.iter().all(|&n| n == 0) {
        return Ok(());
    }
    // The most common nonzero count says which kind of mesh the case meant.
    let mut freq = [0usize; 7];
    for &n in &count {
        freq[n.min(6)] += 1;
    }
    let mode = (1..7).fold(1, |best, n| if freq[n] > freq[best] { n } else { best });
    let expected = if mode <= 2 { 2 } else { 4 };
    match count.iter().position(|&n| n != expected) {
        None => Ok(()),
        Some(cell) => Err(EmptyLayerFinding { cell, count: count[cell], expected, patches }),
    }
}

pub mod ale;
pub mod geometry;
pub mod gpuemit;
pub mod gpugeom;
pub mod imprint;
pub mod motion;
pub mod refined;
pub mod topology;
pub mod wedge;

#[cfg(test)]
mod tests {
    use super::PatchKind;

    /// SPEC-LIT section 119: `wedge` is its own kind, distinct from
    /// `symmetry`/`symmetryPlane`, and numbered 7 behind `Interface` 6.
    #[test]
    fn wedge_is_not_symmetry() {
        assert_eq!(PatchKind::from_type("wedge"), PatchKind::Wedge);
        assert_ne!(PatchKind::from_type("wedge"), PatchKind::Symmetry);
        assert_eq!(PatchKind::Wedge as i32, 7);
        assert_eq!(PatchKind::Wedge.as_str(), "wedge");
        assert_eq!(PatchKind::from_type("symmetry"), PatchKind::Symmetry);
        assert_eq!(PatchKind::from_type("symmetryPlane"), PatchKind::Symmetry);
        assert_eq!(PatchKind::Interface as i32, 6);
    }

    /// SPEC-LIT §34.1 (D17-U12 A1, T1): an `empty` patch is accepted only
    /// where every cell owns the same 2 (2-D) or 4 (1-D) empty faces.
    #[test]
    fn an_empty_patch_must_face_a_one_cell_thick_direction() {
        use super::{check_empty_directions, HostMesh};
        use crate::mesh::topology::tests::box_mesh;
        use crate::Vec3;
        let boxed = |n: [usize; 3], empty: &[&str]| -> HostMesh {
            let (mut m, _, _) = box_mesh(n, Vec3::new(1.0, 1.0, 1.0));
            for p in &mut m.patches {
                p.kind = if empty.contains(&p.name.as_str()) {
                    PatchKind::Empty
                } else {
                    PatchKind::Generic
                };
            }
            m
        };
        // 4 x 3 x 1, zmin/zmax empty: a 2-D mesh.
        assert_eq!(check_empty_directions(&boxed([4, 3, 1], &["zmin", "zmax"])), Ok(()));
        // 4 x 3 x 3, the same patches: the end layers own 1, the middle 0.
        let f = check_empty_directions(&boxed([4, 3, 3], &["zmin", "zmax"]))
            .expect_err("a three-layer mesh with empty zmin/zmax must be refused");
        assert!(f.cell < 12, "the first offending cell is in layer 0: {f:?}");
        assert_eq!((f.count, f.expected), (1, 2), "{f:?}");
        assert_eq!(f.patches, vec!["zmin".to_string(), "zmax".to_string()]);
        // 4 x 1 x 1, y and z empty: a 1-D mesh, 4 on every cell.
        let one_d = ["ymin", "ymax", "zmin", "zmax"];
        assert_eq!(check_empty_directions(&boxed([4, 1, 1], &one_d)), Ok(()));
        // 4 x 3 x 1 with ONLY zmin empty: 1 on every cell, not 2.
        let f = check_empty_directions(&boxed([4, 3, 1], &["zmin"]))
            .expect_err("one empty side of a 2-D mesh must be refused");
        assert_eq!((f.cell, f.count, f.expected), (0, 1, 2), "{f:?}");
        assert_eq!(f.patches, vec!["zmin".to_string()]);
        // No empty patch at all: nothing to check.
        assert_eq!(check_empty_directions(&boxed([4, 3, 3], &[])), Ok(()));
    }

    /// The device mirrors the host enum: every `.cu` that tests a patch kind
    /// carries the wedge define at 7 beside the symmetry define at 3
    /// (SPEC-LIT section 119.1).
    #[test]
    fn device_patch_kinds_match_the_host() {
        let root = env!("CARGO_MANIFEST_DIR");
        let kind_of = |file: &str, prefix: &str| -> i32 {
            let src = std::fs::read_to_string(format!("{root}/{file}")).unwrap();
            let line = src
                .lines()
                .find(|l| l.starts_with(prefix))
                .unwrap_or_else(|| panic!("{file}: no line starts with {prefix:?}"));
            line.split_whitespace().nth(2).unwrap().parse::<i32>().unwrap()
        };
        for file in ["cuda/fv.cu", "cuda/momentum.cu", "cuda/solid.cu", "cuda/vof.cu", "cuda/marangoni.cu"] {
            assert_eq!(kind_of(file, "#define OFPATCH_WEDGE "), 7, "{file}");
            assert_eq!(kind_of(file, "#define OFPATCH_SYMMETRY "), 3, "{file}");
        }
        assert_eq!(kind_of("cuda/parcels.cu", "#define OFP_PATCH_WEDGE "), 7);
        assert_eq!(kind_of("cuda/parcels.cu", "#define OFP_PATCH_SYMMETRY "), 3);
    }
}
