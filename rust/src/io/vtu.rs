// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! VTK XML unstructured-grid (`.vtu`) writer, plus the `.pvd` collection
//! (time series) format.
//!
//! Provenance: encoded directly from Kitware's published "VTK File Formats"
//! XML reference (the `UnstructuredGrid`/`vtkPolyhedron` sections and the
//! `AppendedData`/`header_type` binary-append convention it defines), and
//! from ParaView's documented `.pvd` "Collection" reader format. No VTK, ITK
//! or ParaView source was consulted - only the published format description.
//!
//! `write_vtu_points` is the same format written from a `PolyMeshRaw`: the
//! polyMesh's own shared points and real face polygons, the caller keeps the
//! raw geometry and hands it over (SPEC-LIT §49.3's pattern), so an
//! interchange reader sees the mesh the solver was actually built from.
//!
//! Cross-references into `SPEC-LIT.md`:
//! * The cell -> face CSR this writer walks (`cf_offset`/`cf_face`/`cf_own`,
//!   `bcf_offset`/`bcf_face`) is `HostMesh`'s own layout, motivated in
//!   `mesh/topology.rs` (SPEC section 1, `lduAddressing`).
//! * "A cell is just a polyhedron with more faces" (SPEC-LIT.md section
//!   24.5) is the same fact this writer leans on: `VTK_POLYHEDRON` (type 42)
//!   takes an arbitrary face list, so every mesh cell - hexahedron, merged
//!   cut cell, whatever `polyMesh` produced - is emitted the same way with no
//!   special case.
//! * Closure, `sum_f Sf = 0` exactly (SPEC-LIT.md section 24.3), is what
//!   guarantees a face's outward normal is unambiguous from its area vector
//!   alone, which is what the point-reconstruction below relies on.
//!
//! No GPL-licensed source was consulted.
//!
//! # Point reconstruction
//!
//! `HostMesh` is the finite-volume representation: it keeps face **centroids**
//! and **area vectors** (`cf`/`sf`, `b_cf`/`b_sf`), not the original polygon
//! vertices - those are consumed by `mesh/geometry.rs` and not retained (see
//! `mesh.rs`; there is no `points` field on `HostMesh` to fall back to).
//! So each face is re-synthesised as a planar quadrilateral, centred on the
//! face centroid, normal to the face's area vector, sized so the quad's area
//! equals `|Sf|`: a tangent frame `(t1, t2)` is built from the unit normal,
//! and the four corners are `centroid +/- (h*t1) +/- (h*t2)` with
//! `h = sqrt(|Sf|) / 2`. This is a faithful stand-in for area, centroid and
//! outward direction - the three quantities the solver actually carries - but
//! not for the true vertex count or shape of the original polygon; it is a
//! visualisation proxy, *DESIGN*, not a decoded mesh. Every face gets its own
//! four fresh points (nothing is shared with a neighbouring cell's copy of
//! the same physical face), which keeps this module a pure function of
//! `HostMesh`'s public fields and is legal for `VTK_POLYHEDRON`: faces are
//! not required to share vertex ids, only global point ids within `faces`
//! must also appear in that cell's `connectivity` slice, which they do by
//! construction below.

use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::error::{Error, IoContext, Result};
use crate::io::output_types::{FieldValues, OutputField};
use crate::io::polymesh::PolyMeshRaw;
use crate::mesh::HostMesh;
use crate::types::{to_vec3, DVec3};
use crate::{Label, Scalar, Vec3};

const VTK_POLYHEDRON: u8 = 42;

// ---------------------------------------------------------------------------
// Face reconstruction
// ---------------------------------------------------------------------------

/// An orthonormal frame `(t1, t2)` spanning the plane perpendicular to unit
/// vector `n`, with `t1 x t2 == n`. Picks whichever coordinate axis is least
/// aligned with `n` as the seed so the cross product never degenerates.
fn tangent_frame(n: Vec3) -> (Vec3, Vec3) {
    let seed = if n.x.abs() <= n.y.abs() && n.x.abs() <= n.z.abs() {
        Vec3::new(1.0, 0.0, 0.0)
    } else if n.y.abs() <= n.z.abs() {
        Vec3::new(0.0, 1.0, 0.0)
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    let t1 = n.cross(seed).normalised();
    let t2 = n.cross(t1);
    (t1, t2)
}

/// The four corners of the synthetic quad for a face with the given centroid
/// and (non-unit) outward area vector, wound so `cross(p1-p0, p3-p0)` points
/// along the outward normal (the VTK polyhedron convention).
fn face_quad(centroid: Vec3, area_vec: Vec3) -> [Vec3; 4] {
    let mag = area_vec.mag();
    if mag <= Scalar::MIN_POSITIVE {
        // Degenerate face (zero area); emit a vanishingly small quad rather
        // than propagate NaNs into the file.
        let eps = 1e-12 as Scalar;
        return [
            centroid + Vec3::new(-eps, -eps, 0.0),
            centroid + Vec3::new(eps, -eps, 0.0),
            centroid + Vec3::new(eps, eps, 0.0),
            centroid + Vec3::new(-eps, eps, 0.0),
        ];
    }
    let n = area_vec * (1.0 / mag);
    let (t1, t2) = tangent_frame(n);
    let h = mag.sqrt() * 0.5;
    [
        centroid - t1 * h - t2 * h,
        centroid + t1 * h - t2 * h,
        centroid + t1 * h + t2 * h,
        centroid - t1 * h + t2 * h,
    ]
}

/// Everything the XML `<Piece>` and the appended binary blocks are built
/// from: the points and the VTK `faces`/`connectivity` arrays.
struct Geometry {
    points: Vec<Vec3>,
    connectivity: Vec<i64>,
    offsets: Vec<i64>,
    types: Vec<u8>,
    faces: Vec<i64>,
    faceoffsets: Vec<i64>,
}

/// Fill `out` cell by cell on the threads of the machine: the bytes of cell
/// `c` stand from `at(c)` to `at(c + 1)`, and `cell` writes them.
fn over_cells(
    n: usize,
    out: &mut [u8],
    at: impl Fn(usize) -> usize + Sync,
    cell: impl Fn(usize, &mut [u8]) + Sync,
) {
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(16);
    let share = n.div_ceil(threads).max(4096);
    std::thread::scope(|s| {
        let (at, cell) = (&at, &cell);
        let mut rest = out;
        for first in (0..n).step_by(share) {
            let last = (first + share).min(n);
            let (mut mine, more) = rest.split_at_mut(at(last) - at(first));
            rest = more;
            s.spawn(move || {
                for c in first..last {
                    let (own, more) = mine.split_at_mut(at(c + 1) - at(c));
                    mine = more;
                    cell(c, own);
                }
            });
        }
    });
}

fn put_i64(out: &mut [u8], vals: impl IntoIterator<Item = usize>) {
    for (o, v) in out.chunks_exact_mut(8).zip(vals) {
        o.copy_from_slice(&(v as i64).to_le_bytes());
    }
}

/// What the mesh alone decides of a `.vtu`: its first six appended blocks -
/// points, connectivity, offsets, types, faces, faceoffsets - as they stand
/// in the file, each behind its byte count. A cell is a `VTK_POLYHEDRON` of
/// one synthetic quad a face, its internal faces first and its boundary faces
/// after them, each quad with four points of its own.
struct MeshBytes {
    bytes: Vec<u8>,
    /// Where each block begins: its `offset` in the XML.
    at: [u64; 6],
    n_points: usize,
}

impl MeshBytes {
    fn new(m: &HostMesh) -> Self {
        let n = m.n_cells;
        // The faces of the cells before `c`.
        let before = |c: usize| m.cf_offset[c] as usize + m.bcf_offset[c] as usize;
        let f = before(n);
        let len = [96 * f, 32 * f, 8 * n, n, 8 * n + 40 * f, 8 * n];
        let mut at = [0u64; 6];
        for k in 1..6 {
            at[k] = at[k - 1] + 8 + len[k - 1] as u64;
        }
        let mut bytes = vec![0u8; len.iter().sum::<usize>() + 8 * 6];
        let mut rest = &mut bytes[..];
        let [points, connectivity, offsets, types, faces, faceoffsets] = len.map(|l| {
            let (count, more) = std::mem::take(&mut rest).split_at_mut(8);
            count.copy_from_slice(&(l as u64).to_le_bytes());
            let (block, more) = more.split_at_mut(l);
            rest = more;
            block
        });

        over_cells(n, points, |c| 96 * before(c), |c, out| {
            let inner = (m.cf_offset[c] as usize..m.cf_offset[c + 1] as usize).map(|i| {
                let f = m.cf_face[i] as usize;
                (m.cf[f], if m.cf_own[i] != 0 { m.sf[f] } else { -m.sf[f] })
            });
            let outer = (m.bcf_offset[c] as usize..m.bcf_offset[c + 1] as usize).map(|i| {
                let bf = m.bcf_face[i] as usize;
                (m.b_cf[bf], m.b_sf[bf])
            });
            for ((centroid, area), out) in inner.chain(outer).zip(out.chunks_exact_mut(96)) {
                // The emitted centroid is the WORLD position (SPEC-LIT 118.7);
                // the area vector needs no shift - a translation moves no normal.
                let quad = face_quad(to_vec3(m.world(centroid)), area);
                let values = quad.iter().flat_map(|p| [p.x, p.y, p.z]);
                for (o, v) in out.chunks_exact_mut(8).zip(values) {
                    o.copy_from_slice(&(v as f64).to_le_bytes());
                }
            }
        });
        over_cells(n, connectivity, |c| 32 * before(c), |c, out| put_i64(out, 4 * before(c)..));
        put_i64(offsets, (0..n).map(|c| 4 * before(c + 1)));
        types.fill(VTK_POLYHEDRON);
        over_cells(n, faces, |c| 8 * c + 40 * before(c), |c, out| {
            let quads = before(c)..before(c + 1);
            put_i64(out, std::iter::once(quads.len()).chain(quads.flat_map(|q| {
                let id = 4 * q;
                [4, id, id + 1, id + 2, id + 3]
            })));
        });
        put_i64(faceoffsets, (0..n).map(|c| c + 1 + 5 * before(c + 1)));
        Self { bytes, at, n_points: 4 * f }
    }
}

/// A mesh's bytes and everything of the mesh they were made from, so that
/// "the same mesh" is a comparison and not a promise: a mesh that moved or
/// was made anew between two writes is another one.
struct KeptMesh {
    vectors: [Vec<Vec3>; 4],
    labels: [Vec<Label>; 5],
    origin: DVec3,
    mesh: Arc<MeshBytes>,
}

fn vectors_of(m: &HostMesh) -> [&[Vec3]; 4] {
    [&m.cf, &m.sf, &m.b_cf, &m.b_sf]
}

fn labels_of(m: &HostMesh) -> [&[Label]; 5] {
    [&m.cf_offset, &m.cf_face, &m.cf_own, &m.bcf_offset, &m.bcf_face]
}

impl KeptMesh {
    fn is_of(&self, m: &HostMesh) -> bool {
        let bits64 = |o: DVec3| [o.x, o.y, o.z].map(f64::to_bits);
        let bits = |p: &Vec3| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
        let same = |a: &[Vec3], b: &[Vec3]| {
            a.len() == b.len() && a.iter().zip(b).all(|(p, q)| bits(p) == bits(q))
        };
        bits64(self.origin) == bits64(m.origin)
            && self.labels.iter().zip(labels_of(m)).all(|(a, b)| a == b)
            && self.vectors.iter().zip(vectors_of(m)).all(|(a, b)| same(a, b))
    }
}

/// The most this module holds of a mesh between two writes: about a million
/// hexahedra, at 1.03 kB a cell and 0.2 kB more to know it again by. The
/// bytes of a larger mesh are made at every write and given back.
const KEEP_AT_MOST: usize = 1 << 30;

/// The bytes of `m`: those in `kept` where they are of the same mesh, else new
/// ones, which are kept in their place if they are no more than `most`.
fn mesh_bytes(kept: &mut Option<KeptMesh>, m: &HostMesh, most: usize) -> Arc<MeshBytes> {
    if let Some(k) = kept.as_ref().filter(|k| k.is_of(m)) {
        return k.mesh.clone();
    }
    // Given back before the new ones are made, so that two never stand.
    *kept = None;
    let mesh = Arc::new(MeshBytes::new(m));
    if mesh.bytes.len() <= most {
        *kept = Some(KeptMesh {
            vectors: vectors_of(m).map(<[_]>::to_vec),
            labels: labels_of(m).map(<[_]>::to_vec),
            origin: m.origin,
            mesh: mesh.clone(),
        });
    }
    mesh
}

// ---------------------------------------------------------------------------
// Appended-data block assembly
// ---------------------------------------------------------------------------

/// One `AppendedData` block: raw little-endian payload bytes. The `UInt64`
/// byte count prefix (`header_type="UInt64"`) is written separately once the
/// block's final offset within the appended section is known.
struct Block {
    bytes: Vec<u8>,
}

impl Block {
    fn f64(vals: impl IntoIterator<Item = f64>) -> Self {
        let mut bytes = Vec::new();
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self { bytes }
    }
    fn i64(vals: impl IntoIterator<Item = i64>) -> Self {
        let mut bytes = Vec::new();
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self { bytes }
    }
    fn u8(vals: impl IntoIterator<Item = u8>) -> Self {
        Self { bytes: vals.into_iter().collect() }
    }
}

/// Registers appended-data blocks in file order and hands back each one's
/// `offset` attribute (byte offset from the start of the appended section,
/// i.e. from the byte right after the leading `_` marker).
#[derive(Default)]
struct AppendedWriter {
    blocks: Vec<Block>,
    cursor: u64,
}

impl AppendedWriter {
    fn push(&mut self, block: Block) -> u64 {
        let offset = self.cursor;
        self.cursor += 8 + block.bytes.len() as u64; // UInt64 header_type
        self.blocks.push(block);
        offset
    }

    /// `[len:u64][bytes]` for every registered block, in order.
    fn write_to(&self, out: &mut std::fs::File) -> std::io::Result<()> {
        for b in &self.blocks {
            out.write_all(&(b.bytes.len() as u64).to_le_bytes())?;
            out.write_all(&b.bytes)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Write one serial `.vtu` (UnstructuredGrid, appended raw binary, little
/// endian, `header_type="UInt64"`). Cells are the mesh's polyhedra
/// (`VTK_POLYHEDRON`, type 42); `fields` become `CellData`, one value per
/// mesh cell.
pub fn write_vtu(
    path: &Path,
    m: &HostMesh,
    fields: &[OutputField],
    time: Option<Scalar>,
) -> Result<()> {
    for f in fields {
        if f.len() != m.n_cells {
            return Err(Error::Field {
                field: f.name.to_string(),
                msg: format!(
                    "has {} value(s), mesh has {} cell(s)",
                    f.len(),
                    m.n_cells
                ),
            });
        }
    }

    static KEPT: Mutex<Option<KeptMesh>> = Mutex::new(None);
    let geo = mesh_bytes(&mut KEPT.lock().unwrap_or_else(|e| e.into_inner()), m, KEEP_AT_MOST);
    let n_points = geo.n_points;
    let n_cells = m.n_cells;
    let [off_points, off_connectivity, off_offsets, off_types, off_faces, off_faceoffsets] = geo.at;

    let mut app = AppendedWriter { cursor: geo.bytes.len() as u64, ..Default::default() };

    let off_time = time.map(|t| app.push(Block::f64([t as f64])));

    struct FieldMeta {
        name: String,
        n_comp: usize,
        offset: u64,
    }
    let mut field_meta = Vec::with_capacity(fields.len());
    for f in fields {
        let (n_comp, block) = match &f.values {
            FieldValues::Scalar(v) => (1usize, Block::f64(v.iter().map(|&x| x as f64))),
            FieldValues::Vector(v) => (
                3usize,
                Block::f64(v.iter().flat_map(|p| [p.x as f64, p.y as f64, p.z as f64])),
            ),
            // VTK's `Tensors` DataArray: 9 components, row-major
            // `xx xy xz yx yy yz zx zy zz` - the crate's own Tensor field
            // order. A symmetric tensor is written in full (xy and yx both
            // present).
            FieldValues::Tensor(v) => (
                9usize,
                Block::f64(v.iter().flat_map(|t| {
                    [t.xx as f64, t.xy as f64, t.xz as f64, t.yx as f64, t.yy as f64,
                     t.yz as f64, t.zx as f64, t.zy as f64, t.zz as f64]
                })),
            ),
        };
        let offset = app.push(block);
        field_meta.push(FieldMeta { name: f.name.to_string(), n_comp, offset });
    }

    let mut xml = String::new();
    xml.push_str("<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n");
    xml.push_str("  <UnstructuredGrid>\n");
    xml.push_str(&format!(
        "    <Piece NumberOfPoints=\"{n_points}\" NumberOfCells=\"{n_cells}\">\n"
    ));

    if let Some(off) = off_time {
        xml.push_str("      <FieldData>\n");
        xml.push_str(&format!(
            "        <DataArray type=\"Float64\" Name=\"TIME\" NumberOfTuples=\"1\" format=\"appended\" offset=\"{off}\"/>\n"
        ));
        xml.push_str("      </FieldData>\n");
    }

    xml.push_str("      <Points>\n");
    xml.push_str(&format!(
        "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"appended\" offset=\"{off_points}\"/>\n"
    ));
    xml.push_str("      </Points>\n");

    xml.push_str("      <Cells>\n");
    xml.push_str(&format!(
        "        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"appended\" offset=\"{off_connectivity}\"/>\n"
    ));
    xml.push_str(&format!(
        "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"appended\" offset=\"{off_offsets}\"/>\n"
    ));
    xml.push_str(&format!(
        "        <DataArray type=\"UInt8\" Name=\"types\" format=\"appended\" offset=\"{off_types}\"/>\n"
    ));
    xml.push_str(&format!(
        "        <DataArray type=\"Int64\" Name=\"faces\" format=\"appended\" offset=\"{off_faces}\"/>\n"
    ));
    xml.push_str(&format!(
        "        <DataArray type=\"Int64\" Name=\"faceoffsets\" format=\"appended\" offset=\"{off_faceoffsets}\"/>\n"
    ));
    xml.push_str("      </Cells>\n");

    if !field_meta.is_empty() {
        let scalars = field_meta
            .iter()
            .find(|f| f.n_comp == 1)
            .map(|f| f.name.as_str());
        let vectors = field_meta
            .iter()
            .find(|f| f.n_comp == 3)
            .map(|f| f.name.as_str());
        // The first 9-component field names the block's Tensors attribute -
        // emitted ONLY when a tensor is present, so the bytes of a
        // scalar/vector-only CellData block are unchanged.
        let tensors = field_meta
            .iter()
            .find(|f| f.n_comp == 9)
            .map(|f| f.name.as_str());
        xml.push_str("      <CellData");
        if let Some(s) = scalars {
            xml.push_str(&format!(" Scalars=\"{s}\""));
        }
        if let Some(v) = vectors {
            xml.push_str(&format!(" Vectors=\"{v}\""));
        }
        if let Some(t) = tensors {
            xml.push_str(&format!(" Tensors=\"{t}\""));
        }
        xml.push_str(">\n");
        for f in &field_meta {
            xml.push_str(&format!(
                "        <DataArray type=\"Float64\" Name=\"{}\" NumberOfComponents=\"{}\" format=\"appended\" offset=\"{}\"/>\n",
                f.name, f.n_comp, f.offset
            ));
        }
        xml.push_str("      </CellData>\n");
    }

    xml.push_str("    </Piece>\n");
    xml.push_str("  </UnstructuredGrid>\n");
    xml.push_str("  <AppendedData encoding=\"raw\">\n_");

    let mut out = std::fs::File::create(path).path(path)?;
    out.write_all(xml.as_bytes()).path(path)?;
    out.write_all(&geo.bytes).path(path)?;
    app.write_to(&mut out).path(path)?;
    out.write_all(b"\n  </AppendedData>\n</VTKFile>\n").path(path)?;

    Ok(())
}

/// Write the live Lagrangian parcels as a serial `.vtp` (PolyData, appended
/// raw binary, little endian, `header_type="UInt64"`) - SPEC-LIT §66.13.
///
/// One VTK vertex per live parcel, in slot order, with the parcel state as
/// `PointData`. `.vtp` rather than `.vtu` because PolyData with a `Verts`
/// section is the conventional VTK form for a particle cloud and is what
/// ParaView's Glyph filter expects; it is the same appended-binary encoding
/// this module already writes, from the same published Kitware "VTK File
/// Formats" reference, so no new format was decoded.
///
/// **Dead slots are not written.** A parcel whose `cell` is negative has left
/// the domain or was never filled; emitting it would put a stale position in
/// the file and make the point count meaningless as a parcel count.
///
/// `uid` is emitted as `Float64` rather than as an integer array, because a
/// 64-bit identity does not survive `Float64` exactly and a reader that
/// silently rounds it would be worse than one that never had it: the
/// low-order half is written as `uidLow` alongside, so the full identity is
/// recoverable from the file. The identity is not a physical quantity - it is
/// there to follow one parcel across output times.
pub fn write_parcels_vtp(
    path: &Path,
    s: &crate::parcels::ParcelSnapshot,
    time: Option<Scalar>,
) -> Result<()> {
    let live = s.live();
    let n = live.len();

    let mut app = AppendedWriter::default();

    let off_points = app.push(Block::f64(
        // SPEC-LIT 118.9: the WORLD positions at f64, exactly as the snapshot
        // carries them - the f64 build's `x64` is the `Scalar` position, so
        // the bytes are the bytes this always wrote.
        live.iter().flat_map(|&i| [s.x64[i].x, s.x64[i].y, s.x64[i].z]),
    ));
    let off_connectivity = app.push(Block::i64((0..n as i64).collect::<Vec<_>>()));
    let off_offsets = app.push(Block::i64((1..=n as i64).collect::<Vec<_>>()));
    let off_time = time.map(|t| app.push(Block::f64([t as f64])));

    let off_u = app.push(Block::f64(
        live.iter()
            .flat_map(|&i| [s.u[i].x as f64, s.u[i].y as f64, s.u[i].z as f64]),
    ));
    let off_d = app.push(Block::f64(live.iter().map(|&i| s.d[i] as f64)));
    let off_t = app.push(Block::f64(live.iter().map(|&i| s.temperature[i] as f64)));
    let off_np = app.push(Block::f64(live.iter().map(|&i| s.n_p[i] as f64)));
    let off_cell = app.push(Block::i64(live.iter().map(|&i| i64::from(s.cell[i]))));
    let off_uid_hi = app.push(Block::f64(live.iter().map(|&i| (s.uid[i] >> 32) as f64)));
    let off_uid_lo = app.push(Block::f64(
        live.iter().map(|&i| (s.uid[i] & 0xffff_ffff) as f64),
    ));

    let mut xml = String::new();
    xml.push_str("<VTKFile type=\"PolyData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n");
    xml.push_str("  <PolyData>\n");
    xml.push_str(&format!(
        "    <Piece NumberOfPoints=\"{n}\" NumberOfVerts=\"{n}\" NumberOfLines=\"0\" \
         NumberOfStrips=\"0\" NumberOfPolys=\"0\">\n"
    ));

    if let Some(off) = off_time {
        xml.push_str("      <FieldData>\n");
        xml.push_str(&format!(
            "        <DataArray type=\"Float64\" Name=\"TIME\" NumberOfTuples=\"1\" format=\"appended\" offset=\"{off}\"/>\n"
        ));
        xml.push_str("      </FieldData>\n");
    }

    xml.push_str("      <Points>\n");
    xml.push_str(&format!(
        "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"appended\" offset=\"{off_points}\"/>\n"
    ));
    xml.push_str("      </Points>\n");

    xml.push_str("      <Verts>\n");
    xml.push_str(&format!(
        "        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"appended\" offset=\"{off_connectivity}\"/>\n"
    ));
    xml.push_str(&format!(
        "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"appended\" offset=\"{off_offsets}\"/>\n"
    ));
    xml.push_str("      </Verts>\n");

    xml.push_str("      <PointData Scalars=\"d\" Vectors=\"U\">\n");
    for (name, comps, off) in [
        ("U", 3, off_u),
        ("d", 1, off_d),
        ("T", 1, off_t),
        ("nP", 1, off_np),
        ("uidHigh", 1, off_uid_hi),
        ("uidLow", 1, off_uid_lo),
    ] {
        xml.push_str(&format!(
            "        <DataArray type=\"Float64\" Name=\"{name}\" NumberOfComponents=\"{comps}\" format=\"appended\" offset=\"{off}\"/>\n"
        ));
    }
    xml.push_str(&format!(
        "        <DataArray type=\"Int64\" Name=\"cell\" NumberOfComponents=\"1\" format=\"appended\" offset=\"{off_cell}\"/>\n"
    ));
    xml.push_str("      </PointData>\n");

    xml.push_str("    </Piece>\n");
    xml.push_str("  </PolyData>\n");
    xml.push_str("  <AppendedData encoding=\"raw\">\n_");

    let mut out = std::fs::File::create(path).path(path)?;
    out.write_all(xml.as_bytes()).path(path)?;
    app.write_to(&mut out).path(path)?;
    out.write_all(b"\n  </AppendedData>\n</VTKFile>\n").path(path)?;

    Ok(())
}

/// Write a ParaView `.pvd` "Collection" file listing a `.vtu` per time step.
/// `series` pairs each output time with the path to its `.vtu` (written as
/// given - relative paths are the caller's job if the two files must move
/// together).
pub fn write_pvd(path: &Path, series: &[(Scalar, std::path::PathBuf)]) -> Result<()> {
    let mut xml = String::new();
    xml.push_str("<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
    xml.push_str("  <Collection>\n");
    for (t, p) in series {
        let file = p.to_string_lossy().replace('\\', "/");
        xml.push_str(&format!(
            "    <DataSet timestep=\"{t}\" part=\"0\" file=\"{file}\"/>\n"
        ));
    }
    xml.push_str("  </Collection>\n");
    xml.push_str("</VTKFile>\n");
    std::fs::write(path, xml.as_bytes()).path(path)
}

// ---------------------------------------------------------------------------
// The polyMesh's own polygons
// ---------------------------------------------------------------------------

/// `n_cells = max(owner, neighbour) + 1` - the same derivation
/// `io::polymesh::build_host_mesh` makes, kept as its own pass so this
/// writer stays a function of `PolyMeshRaw` alone.
fn n_cells_of(raw: &PolyMeshRaw) -> usize {
    let mut n = 0i64;
    for &c in raw.owner.iter().chain(raw.neighbour.iter()) {
        n = n.max(i64::from(c) + 1);
    }
    n as usize
}

/// The per-cell face lists of a raw polyMesh, built with one counting pass:
/// every face appears once for its owner (all faces) and once for its
/// neighbour (internal faces only). `n_cells` must come from [`n_cells_of`].
fn raw_cell_faces(raw: &PolyMeshRaw, n_cells: usize) -> Result<Vec<Vec<usize>>> {
    let mut out: Vec<Vec<usize>> = vec![Vec::new(); n_cells];
    for (f, &c) in raw.owner.iter().enumerate() {
        let c = usize::try_from(c).map_err(|_| {
            Error::Mesh(format!("write_vtu_points: face {f} has negative owner {c}"))
        })?;
        // `n_cells` is max(owner, neighbour) + 1, so only a negative label
        // can fall outside it.
        out[c].push(f);
    }
    for (f, &c) in raw.neighbour.iter().enumerate() {
        let c = usize::try_from(c).map_err(|_| {
            Error::Mesh(format!("write_vtu_points: face {f} has negative neighbour {c}"))
        })?;
        out[c].push(f);
    }
    Ok(out)
}

/// The five VTK arrays from the polyMesh's own polygons, SHARING the
/// polyMesh's points: `connectivity` is each cell's distinct point ids in
/// ascending order, and every face is wound outward for the cell that emits
/// it - stored order for its owner, reversed for its neighbour (SPEC-LIT §1:
/// `Sf` is the outward area vector, owner -> neighbour). The same five
/// arrays `build_geometry` fills for `write_vtu`'s synthetic quads.
fn build_geometry_from_raw(raw: &PolyMeshRaw) -> Result<Geometry> {
    let n_cells = n_cells_of(raw);
    let cell_faces = raw_cell_faces(raw, n_cells)?;

    let mut geo = Geometry {
        points: raw.points.iter().map(|&p| to_vec3(p)).collect(),
        connectivity: Vec::new(),
        offsets: Vec::with_capacity(n_cells),
        types: vec![VTK_POLYHEDRON; n_cells],
        faces: Vec::new(),
        faceoffsets: Vec::with_capacity(n_cells),
    };

    for (c, fs) in cell_faces.iter().enumerate() {
        let mut pts: Vec<i64> = Vec::new();
        let mut records: Vec<i64> = Vec::new();
        for &f in fs {
            let list = &raw.faces[f];
            // A face is this cell's owner OR its neighbour, never both
            // (`owner[f] < neighbour[f]`), so exactly one winding applies.
            let outward = raw.owner[f] == c as Label;
            records.push(list.len() as i64);
            if outward {
                for &p in list.iter() {
                    records.push(p as i64);
                }
            } else {
                for &p in list.iter().rev() {
                    records.push(p as i64);
                }
            }
            for &p in list {
                let id = p as i64;
                if !pts.contains(&id) {
                    pts.push(id);
                }
            }
        }
        pts.sort_unstable();
        geo.connectivity.extend_from_slice(&pts);
        geo.offsets.push(geo.connectivity.len() as i64);
        geo.faces.push(fs.len() as i64);
        geo.faces.extend_from_slice(&records);
        geo.faceoffsets.push(geo.faces.len() as i64);
    }
    Ok(geo)
}

/// One named field's appended block, and the record the XML section is
/// written from.
struct FieldBlock {
    name: String,
    n_comp: usize,
    offset: u64,
}

fn push_field_block(app: &mut AppendedWriter, f: &OutputField) -> FieldBlock {
    let (n_comp, block) = match &f.values {
        FieldValues::Scalar(v) => (1usize, Block::f64(v.iter().map(|&x| x as f64))),
        FieldValues::Vector(v) => (
            3usize,
            Block::f64(v.iter().flat_map(|p| [p.x as f64, p.y as f64, p.z as f64])),
        ),
        // Nine row-major components `xx xy xz yx yy yz zx zy zz` - the same
        // published Kitware convention `write_vtu`'s tensor arm encodes.
        FieldValues::Tensor(v) => (
            9usize,
            Block::f64(v.iter().flat_map(|t| {
                [t.xx as f64, t.xy as f64, t.xz as f64, t.yx as f64, t.yy as f64,
                 t.yz as f64, t.zx as f64, t.zy as f64, t.zz as f64]
            })),
        ),
    };
    let offset = app.push(block);
    FieldBlock { name: f.name.to_string(), n_comp, offset }
}

/// One `<CellData>`/`<PointData>` section. `Scalars=`/`Vectors=`/`Tensors=`
/// name the first field of each arity, and `Tensors` is emitted only when a
/// tensor is present - the same attribute assembly `write_vtu` makes.
fn write_data_section(xml: &mut String, tag: &str, fields: &[FieldBlock]) {
    if fields.is_empty() {
        return;
    }
    let attribute = |n_comp: usize, spelling: &str| {
        fields
            .iter()
            .find(|f| f.n_comp == n_comp)
            .map(|f| format!(" {spelling}=\"{}\"", f.name))
    };
    xml.push_str(&format!("      <{tag}"));
    for (n_comp, spelling) in [(1usize, "Scalars"), (3, "Vectors"), (9, "Tensors")] {
        if let Some(a) = attribute(n_comp, spelling) {
            xml.push_str(&a);
        }
    }
    xml.push_str(">\n");
    for f in fields {
        xml.push_str(&format!(
            "        <DataArray type=\"Float64\" Name=\"{}\" NumberOfComponents=\"{}\" format=\"appended\" offset=\"{}\"/>\n",
            f.name, f.n_comp, f.offset
        ));
    }
    xml.push_str(&format!("      </{tag}>\n"));
}

/// Write one serial `.vtu` from the polyMesh's own points and polygons -
/// SPEC-LIT §44.1's `exact` interchange promise, kept with the real
/// polyhedra instead of [`write_vtu`]'s reconstructed quads. The raw
/// geometry is the caller's to keep (SPEC-LIT §49.3's pattern); this writer
/// never touches `HostMesh`.
///
/// Points are SHARED: `NumberOfPoints` is `raw.points.len()`, and a point
/// written for one cell's face is the same id its neighbour's copy of the
/// face uses. Every cell is a `VTK_POLYHEDRON` with its real faces wound
/// outward for the cell that emits them - stored order for its owner,
/// reversed for its neighbour, which is SPEC-LIT §1's `Sf` convention
/// (owner -> neighbour) read as a winding rule. `cell` fields become a
/// `<CellData>` block and `point` fields a `<PointData>` block; a tensor
/// field is 9 row-major components in either one, and the first
/// 9-component field of a block names its `Tensors` attribute.
pub fn write_vtu_points(
    path: &Path,
    raw: &PolyMeshRaw,
    cell: &[OutputField],
    point: &[OutputField],
    time: Option<Scalar>,
) -> Result<()> {
    let n_cells = n_cells_of(raw);
    let n_points = raw.points.len();
    for f in cell {
        if f.len() != n_cells {
            return Err(Error::Field {
                field: f.name.to_string(),
                msg: format!("has {} value(s), mesh has {} cell(s)", f.len(), n_cells),
            });
        }
    }
    for f in point {
        if f.len() != n_points {
            return Err(Error::Field {
                field: f.name.to_string(),
                msg: format!("has {} value(s), mesh has {} point(s)", f.len(), n_points),
            });
        }
    }

    let geo = build_geometry_from_raw(raw)?;

    let mut app = AppendedWriter::default();
    let off_points = app.push(Block::f64(
        geo.points.iter().flat_map(|p| [p.x as f64, p.y as f64, p.z as f64]),
    ));
    let off_connectivity = app.push(Block::i64(geo.connectivity.iter().copied()));
    let off_offsets = app.push(Block::i64(geo.offsets.iter().copied()));
    let off_types = app.push(Block::u8(geo.types.iter().copied()));
    let off_faces = app.push(Block::i64(geo.faces.iter().copied()));
    let off_faceoffsets = app.push(Block::i64(geo.faceoffsets.iter().copied()));
    let off_time = time.map(|t| app.push(Block::f64([t as f64])));

    let cell_blocks: Vec<FieldBlock> =
        cell.iter().map(|f| push_field_block(&mut app, f)).collect();
    let point_blocks: Vec<FieldBlock> =
        point.iter().map(|f| push_field_block(&mut app, f)).collect();

    let mut xml = String::new();
    xml.push_str("<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n");
    xml.push_str("  <UnstructuredGrid>\n");
    xml.push_str(&format!(
        "    <Piece NumberOfPoints=\"{n_points}\" NumberOfCells=\"{n_cells}\">\n"
    ));

    if let Some(off) = off_time {
        xml.push_str("      <FieldData>\n");
        xml.push_str(&format!(
            "        <DataArray type=\"Float64\" Name=\"TIME\" NumberOfTuples=\"1\" format=\"appended\" offset=\"{off}\"/>\n"
        ));
        xml.push_str("      </FieldData>\n");
    }

    xml.push_str("      <Points>\n");
    xml.push_str(&format!(
        "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"appended\" offset=\"{off_points}\"/>\n"
    ));
    xml.push_str("      </Points>\n");

    xml.push_str("      <Cells>\n");
    xml.push_str(&format!(
        "        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"appended\" offset=\"{off_connectivity}\"/>\n"
    ));
    xml.push_str(&format!(
        "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"appended\" offset=\"{off_offsets}\"/>\n"
    ));
    xml.push_str(&format!(
        "        <DataArray type=\"UInt8\" Name=\"types\" format=\"appended\" offset=\"{off_types}\"/>\n"
    ));
    xml.push_str(&format!(
        "        <DataArray type=\"Int64\" Name=\"faces\" format=\"appended\" offset=\"{off_faces}\"/>\n"
    ));
    xml.push_str(&format!(
        "        <DataArray type=\"Int64\" Name=\"faceoffsets\" format=\"appended\" offset=\"{off_faceoffsets}\"/>\n"
    ));
    xml.push_str("      </Cells>\n");

    write_data_section(&mut xml, "CellData", &cell_blocks);
    write_data_section(&mut xml, "PointData", &point_blocks);

    xml.push_str("    </Piece>\n");
    xml.push_str("  </UnstructuredGrid>\n");
    xml.push_str("  <AppendedData encoding=\"raw\">\n_");

    let mut out = std::fs::File::create(path).path(path)?;
    out.write_all(xml.as_bytes()).path(path)?;
    app.write_to(&mut out).path(path)?;
    out.write_all(b"\n  </AppendedData>\n</VTKFile>\n").path(path)?;

    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::topology::tests::box_mesh;
    use crate::mesh::HostMesh;
    // `Tensor` is named only by the tests (the writer reaches the variant
    // through `FieldValues`), so it is imported here and not above.
    use crate::Tensor;
    use crate::blockgen::{BlockSpec, GradedAxis};

    /// Minimal internal reader: pulls every `format="appended" offset="N"`
    /// DataArray out of the XML preamble (name -> byte offset) and hands back
    /// slices of the appended blob at those offsets, respecting the
    /// `UInt64` length prefix this writer used. Deliberately independent of
    /// the writer's internal `AppendedWriter`/`Block` types, so a bug that
    /// corrupts an offset or a length is not masked by re-using the same
    /// code to check it.
    struct Parsed {
        appended: Vec<u8>,
        offsets: std::collections::HashMap<String, u64>,
        n_points: usize,
        n_cells: usize,
    }

    /// Byte-string search, since the appended section is raw binary and
    /// cannot go through a UTF-8 `String` without `from_utf8_lossy` shifting
    /// offsets (invalid sequences get replaced by a multi-byte replacement
    /// character, changing the byte count).
    fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack.windows(needle.len()).position(|w| w == needle)
    }

    fn parse(bytes: &[u8]) -> Parsed {
        // Appended section starts right after "encoding=\"raw\">\n_"; find its
        // start in the raw bytes so binary data never passes through a
        // lossy UTF-8 conversion that could shift offsets.
        let marker = b"encoding=\"raw\">\n_";
        let marker_start = find_bytes(bytes, marker).expect("no AppendedData marker");
        let data_start = marker_start + marker.len();
        let end_marker = b"\n  </AppendedData>";
        let data_end =
            find_bytes(&bytes[data_start..], end_marker).expect("no AppendedData end") + data_start;
        let appended = bytes[data_start..data_end].to_vec();

        // The XML preamble (everything before the appended section) is plain
        // ASCII, so it is safe to parse as text.
        let text = std::str::from_utf8(&bytes[..marker_start]).expect("preamble is valid UTF-8");

        let mut offsets = std::collections::HashMap::new();
        for line in text.lines() {
            if !line.contains("format=\"appended\"") {
                continue;
            }
            let key = if let Some(i) = line.find("Name=\"") {
                let rest = &line[i + 6..];
                rest[..rest.find('"').unwrap()].to_string()
            } else if line.contains("Points") || line.contains("connectivity") {
                "points".to_string()
            } else {
                "unnamed".to_string()
            };
            let oi = line.find("offset=\"").unwrap() + 8;
            let rest = &line[oi..];
            let off: u64 = rest[..rest.find('"').unwrap()].parse().unwrap();
            offsets.insert(key, off);
        }

        let n_points = text
            .find("NumberOfPoints=\"")
            .map(|i| {
                let rest = &text[i + 16..];
                rest[..rest.find('"').unwrap()].parse().unwrap()
            })
            .unwrap();
        let n_cells = text
            .find("NumberOfCells=\"")
            .map(|i| {
                let rest = &text[i + 15..];
                rest[..rest.find('"').unwrap()].parse().unwrap()
            })
            .unwrap();

        Parsed { appended, offsets, n_points, n_cells }
    }

    fn block_at(p: &Parsed, offset: u64) -> &[u8] {
        let off = offset as usize;
        let len = u64::from_le_bytes(p.appended[off..off + 8].try_into().unwrap()) as usize;
        &p.appended[off + 8..off + 8 + len]
    }

    fn read_i64_block(p: &Parsed, name: &str) -> Vec<i64> {
        let off = p.offsets[name];
        block_at(p, off)
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn mesh_2x1x1() -> HostMesh {
        let (mut m, points, faces) = box_mesh([2, 1, 1], Vec3::new(1.0, 1.0, 1.0));
        m.compute_geometry(&points, &faces).expect("geometry");
        m.build_cell_face_maps();
        m
    }

    #[test]
    fn round_trips_and_offsets_are_consistent() {
        let m = mesh_2x1x1();
        let scalar_vals: Vec<Scalar> = (0..m.n_cells).map(|i| 1.5 * (i as Scalar) + 0.25).collect();
        let fields = vec![OutputField::scalar("p", &scalar_vals)];

        let dir = std::env::temp_dir();
        let path = dir.join("ofgpu_test_2x1x1.vtu");
        write_vtu(&path, &m, &fields, Some(0.5)).expect("write_vtu");

        let bytes = std::fs::read(&path).expect("read back");
        let p = parse(&bytes);

        assert_eq!(p.n_cells, m.n_cells);
        assert!(p.n_points > 0);

        // offsets: NumberOfComponents=3 connectivity length must equal the
        // last "offsets" entry.
        let offsets_arr = read_i64_block(&p, "offsets");
        assert_eq!(offsets_arr.len(), m.n_cells);
        let connectivity = read_i64_block(&p, "connectivity");
        assert_eq!(*offsets_arr.last().unwrap(), connectivity.len() as i64);

        // faces count per cell matches the mesh's own per-cell face count
        // from the cell -> face CSR (internal + boundary).
        let faces_arr = read_i64_block(&p, "faces");
        let faceoffsets_arr = read_i64_block(&p, "faceoffsets");
        assert_eq!(faceoffsets_arr.len(), m.n_cells);

        let mut cursor = 0usize;
        for c in 0..m.n_cells {
            let n_faces_from_file = faces_arr[cursor];
            let expected = (m.cf_offset[c + 1] - m.cf_offset[c]) as i64
                + (m.bcf_offset[c + 1] - m.bcf_offset[c]) as i64;
            assert_eq!(n_faces_from_file, expected, "cell {c} face count");

            // Walk this cell's face records to find the next cursor and
            // check faceoffsets is exact.
            let mut walk = cursor + 1;
            for _ in 0..n_faces_from_file {
                let n_pts = faces_arr[walk] as usize;
                walk += 1 + n_pts;
            }
            assert_eq!(walk as i64, faceoffsets_arr[c], "faceoffsets exact for cell {c}");
            cursor = walk;
        }
        assert_eq!(cursor, faces_arr.len(), "appended faces section length exact");

        // scalar field round-trips bit-exact through our own reader.
        let field_off = p.offsets["p"];
        let raw = block_at(&p, field_off);
        assert_eq!(raw.len(), m.n_cells * 8);
        let read_back: Vec<f64> = raw
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (i, &v) in scalar_vals.iter().enumerate() {
            assert_eq!(read_back[i], v as f64, "field value {i} bit-exact");
        }

        let _ = std::fs::remove_file(&path);
    }

    /// SPEC-LIT 44.10: the way the arrays were made before they were made in
    /// the file's own bytes, kept to hold the new way to it.
    ///
    /// Push one face's four fresh points and its `[numPts, id...]` entry into the
    /// running buffers, and record its ids in the cell's `connectivity` slice.
    fn emit_face(
        centroid: Vec3,
        area_vec: Vec3,
        points: &mut Vec<Vec3>,
        connectivity: &mut Vec<i64>,
        cell_faces: &mut Vec<i64>,
    ) {
        let quad = face_quad(centroid, area_vec);
        let base = points.len() as i64;
        points.extend_from_slice(&quad);
        cell_faces.push(4);
        for k in 0..4i64 {
            cell_faces.push(base + k);
            connectivity.push(base + k);
        }
    }

    fn build_geometry(m: &HostMesh) -> Geometry {
        let mut points = Vec::new();
        let mut connectivity = Vec::new();
        let mut offsets = Vec::with_capacity(m.n_cells);
        let mut types = Vec::with_capacity(m.n_cells);
        let mut faces = Vec::new();
        let mut faceoffsets = Vec::with_capacity(m.n_cells);

        for c in 0..m.n_cells {
            let mut cell_faces: Vec<i64> = Vec::new();
            let mut n_faces_cell: i64 = 0;

            let cf_start = m.cf_offset[c] as usize;
            let cf_end = m.cf_offset[c + 1] as usize;
            for i in cf_start..cf_end {
                let f = m.cf_face[i] as usize;
                let owns = m.cf_own[i] != 0;
                let area = if owns { m.sf[f] } else { -m.sf[f] };
                // The emitted centroid is the WORLD position (SPEC-LIT 118.7);
                // the area vector needs no shift - a translation moves no normal.
                emit_face(
                    to_vec3(m.world(m.cf[f])),
                    area,
                    &mut points,
                    &mut connectivity,
                    &mut cell_faces,
                );
                n_faces_cell += 1;
            }

            let bcf_start = m.bcf_offset[c] as usize;
            let bcf_end = m.bcf_offset[c + 1] as usize;
            for i in bcf_start..bcf_end {
                let bf = m.bcf_face[i] as usize;
                emit_face(
                    to_vec3(m.world(m.b_cf[bf])),
                    m.b_sf[bf],
                    &mut points,
                    &mut connectivity,
                    &mut cell_faces,
                );
                n_faces_cell += 1;
            }

            faces.push(n_faces_cell);
            faces.extend_from_slice(&cell_faces);
            faceoffsets.push(faces.len() as i64);

            offsets.push(connectivity.len() as i64);
            types.push(VTK_POLYHEDRON);
        }

        Geometry { points, connectivity, offsets, types, faces, faceoffsets }
    }

    /// The six blocks as the old way put them into a file.
    fn old_mesh_bytes(m: &HostMesh) -> Vec<u8> {
        let g = build_geometry(m);
        let mut app = AppendedWriter::default();
        app.push(Block::f64(g.points.iter().flat_map(|p| [p.x as f64, p.y as f64, p.z as f64])));
        app.push(Block::i64(g.connectivity));
        app.push(Block::i64(g.offsets));
        app.push(Block::u8(g.types));
        app.push(Block::i64(g.faces));
        app.push(Block::i64(g.faceoffsets));
        let mut out = Vec::new();
        for b in &app.blocks {
            out.extend_from_slice(&(b.bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&b.bytes);
        }
        out
    }

    /// The mesh's bytes are the old arrays one after another, on a mesh large
    /// enough for several threads; and a mesh that moved between two writes
    /// is written where it is, though its shape is the one that is kept.
    #[test]
    fn the_mesh_is_kept_between_writes_and_is_the_old_bytes() {
        let (mut m, points, faces) = box_mesh([23, 17, 31], Vec3::new(1.0, 0.7, 1.3));
        m.compute_geometry(&points, &faces).expect("geometry");
        m.build_cell_face_maps();
        let path = std::env::temp_dir().join(format!("ofgpu_kept_{}.vtu", std::process::id()));
        let hold = |m: &HostMesh, what: &str| {
            write_vtu(&path, m, &[], None).expect("write_vtu");
            let file = std::fs::read(&path).expect("read back");
            let tag = b"encoding=\"raw\">\n_";
            let from = find_bytes(&file, tag).expect("the appended section") + tag.len();
            let tail = b"\n  </AppendedData>\n</VTKFile>\n".len();
            assert!(file[from..file.len() - tail] == old_mesh_bytes(m)[..], "{what}");
        };
        hold(&m, "the first write");
        hold(&m, "the same mesh again");
        for f in m.cf.iter_mut().chain(&mut m.b_cf) {
            f.x += 0.25;
        }
        hold(&m, "moved");
        m.sf[5] = -m.sf[5];
        hold(&m, "one face turned");
        // Two meshes by turns, the second of another shape and so few cells
        // that one thread writes it; then one of as many cells as the first.
        let made = |n: [usize; 3]| {
            let (mut m, points, faces) = box_mesh(n, Vec3::new(1.0, 1.0, 1.0));
            m.compute_geometry(&points, &faces).expect("geometry");
            m.build_cell_face_maps();
            m
        };
        let (small, other) = (made([2, 1, 3]), made([31, 23, 17]));
        for turn in 0..2 {
            hold(&small, &format!("the small one, turn {turn}"));
            hold(&m, &format!("the large one, turn {turn}"));
        }
        hold(&other, "as many cells, connected otherwise");
        let mut shifted = made([2, 1, 3]);
        shifted.origin = DVec3::new(1000.0, -0.0, 0.1);
        hold(&shifted, "with an origin of its own");
        shifted.origin.y = 7.0;
        hold(&shifted, "and with another one");
        let _ = std::fs::remove_file(&path);
    }

    /// What is held between two writes: the bytes of the last mesh and no
    /// other, not made again while it is the same, and nothing of a mesh that
    /// is too large.
    #[test]
    fn one_mesh_is_held_and_none_that_is_too_large() {
        let a = mesh_2x1x1();
        let mut b = a.clone();
        let mut kept = None;
        let first = mesh_bytes(&mut kept, &a, 1 << 20);
        assert!(Arc::ptr_eq(&first, &mesh_bytes(&mut kept, &a, 1 << 20)), "made again");
        assert!(Arc::ptr_eq(&first, &mesh_bytes(&mut kept, &b, 1 << 20)), "an equal mesh");
        b.b_cf[0].z += 0.125;
        let moved = mesh_bytes(&mut kept, &b, 1 << 20);
        assert!(!Arc::ptr_eq(&first, &moved) && first.bytes != moved.bytes, "one centre moved");
        assert_eq!(Arc::strong_count(&first), 1, "the mesh before is still held");
        let len = moved.bytes.len();
        assert!(!Arc::ptr_eq(&moved, &mesh_bytes(&mut kept, &a, len - 1)));
        assert!(kept.is_none(), "a mesh above the limit is held");
        mesh_bytes(&mut kept, &a, len);
        assert!(kept.is_some(), "a mesh at the limit is not held");
    }

    #[test]
    fn rejects_mismatched_field_length() {
        let m = mesh_2x1x1();
        let too_short = vec![0.0 as Scalar; m.n_cells - 1];
        let fields = vec![OutputField::scalar("bad", &too_short)];
        let path = std::env::temp_dir().join("ofgpu_test_mismatch.vtu");
        let err = write_vtu(&path, &m, &fields, None).unwrap_err();
        match err {
            Error::Field { field, .. } => assert_eq!(field, "bad"),
            other => panic!("expected Error::Field, got {other:?}"),
        }
    }

    #[test]
    fn writes_pvd_collection() {
        let dir = std::env::temp_dir();
        let path = dir.join("ofgpu_test_series.pvd");
        let series = vec![
            (0.0 as Scalar, std::path::PathBuf::from("case_0.vtu")),
            (1.0 as Scalar, std::path::PathBuf::from("case_1.vtu")),
        ];
        write_pvd(&path, &series).expect("write_pvd");
        let text = std::fs::read_to_string(&path).expect("read pvd");
        assert!(text.contains("case_0.vtu"));
        assert!(text.contains("case_1.vtu"));
        assert!(text.contains("Collection"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn vector_field_has_three_components() {
        let m = mesh_2x1x1();
        let vecs: Vec<Vec3> = (0..m.n_cells)
            .map(|i| Vec3::new(i as Scalar, 2.0 * i as Scalar, -(i as Scalar)))
            .collect();
        let fields = vec![OutputField::vector("U", &vecs)];
        let path = std::env::temp_dir().join("ofgpu_test_vector.vtu");
        write_vtu(&path, &m, &fields, None).expect("write_vtu");
        let bytes = std::fs::read(&path).expect("read back");
        let p = parse(&bytes);
        let off = p.offsets["U"];
        let raw = block_at(&p, off);
        assert_eq!(raw.len(), m.n_cells * 3 * 8);
        let _ = std::fs::remove_file(&path);
    }

    /// FNV-1a 64 (Fowler-Noll-Vo), the byte-exactness guard for the
    /// pre-existing CellData path of `write_vtu`.
    fn fnv1a64(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    const PINNED_FNV1A: u64 = 0xe6a717026b8aeb14;

    /// The CellData path is byte-for-byte what it was before this unit: same
    /// 2x1x1 mesh, same scalar+vector fields, same time, same bytes.
    #[test]
    fn the_cell_data_path_writes_the_same_bytes_as_before_s2() {
        let m = mesh_2x1x1();
        let p_vals: Vec<Scalar> = (0..m.n_cells).map(|i| 1.5 * (i as Scalar) + 0.25).collect();
        let u_vals: Vec<Vec3> = (0..m.n_cells)
            .map(|i| Vec3::new(i as Scalar, 2.0 * i as Scalar, -(i as Scalar)))
            .collect();
        let fields = vec![
            OutputField::scalar("p", &p_vals),
            OutputField::vector("U", &u_vals),
        ];
        let path = std::env::temp_dir().join("ofgpu_s2_celldata_pin.vtu");
        write_vtu(&path, &m, &fields, Some(0.5)).expect("write_vtu");
        let bytes = std::fs::read(&path).expect("read back");
        let _ = std::fs::remove_file(&path);
        let got = fnv1a64(&bytes);
        assert_eq!(got, PINNED_FNV1A, "cell-data VTU bytes changed: fnv1a = {got:#018x}");
    }

    /// A tensor CellData field reads back bit-exact as 9 row-major
    /// components, and the block names it in its `Tensors` attribute.
    #[test]
    fn tensor_cell_data_has_nine_components_row_major() {
        let m = mesh_2x1x1();
        let tensors: Vec<Tensor> = (0..m.n_cells)
            .map(|i| Tensor {
                xx: i as Scalar + 1.0, xy: i as Scalar + 2.0, xz: i as Scalar + 3.0,
                yx: i as Scalar + 4.0, yy: i as Scalar + 5.0, yz: i as Scalar + 6.0,
                zx: i as Scalar + 7.0, zy: i as Scalar + 8.0, zz: i as Scalar + 9.0,
            })
            .collect();
        let p_vals = vec![0.5 as Scalar; m.n_cells];
        let fields = vec![
            OutputField::scalar("p", &p_vals),
            OutputField::tensor("S", &tensors),
        ];
        let path = std::env::temp_dir().join("ofgpu_s2_tensor_celldata.vtu");
        write_vtu(&path, &m, &fields, None).expect("write_vtu");
        let bytes = std::fs::read(&path).expect("read back");
        let p = parse(&bytes);

        assert!(
            find_bytes(&bytes, b"Tensors=\"S\"").is_some(),
            "CellData must carry Tensors=\"S\""
        );

        let raw = block_at(&p, p.offsets["S"]);
        assert_eq!(raw.len(), m.n_cells * 9 * 8);
        let read: Vec<f64> = raw
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (ci, t) in tensors.iter().enumerate() {
            let want = [t.xx, t.xy, t.xz, t.yx, t.yy, t.yz, t.zx, t.zy, t.zz];
            for (k, w) in want.iter().enumerate() {
                assert_eq!(read[ci * 9 + k], *w as f64, "cell {ci} component {k} row-major");
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    /// A 3x2x2 uniform block as a raw polyMesh: 36 points, 12 cells, 20
    /// internal faces, 32 boundary faces.
    fn raw_3x2x2() -> PolyMeshRaw {
        let axis = |n: usize| GradedAxis {
            lo: 0.0,
            hi: 1.0,
            n,
            expansion: 1.0,
            two_sided: false,
        };
        let spec = BlockSpec {
            x: axis(3),
            y: axis(2),
            z: axis(2),
            patch_type: ["patch", "patch", "patch", "patch", "patch", "patch"].map(String::from),
            ..Default::default()
        };
        crate::blockgen::raw_mesh(&spec).expect("raw 3x2x2")
    }

    /// The point writer shares the polyMesh's own points, emits one real
    /// `VTK_POLYHEDRON` per cell (8 distinct ids, 6 face records on a hex),
    /// and winds every face outward: the Newell normal of each face record,
    /// from the file's own points, points the same way as (face centroid -
    /// cell vertex mean).
    #[test]
    fn write_vtu_points_shares_points_and_winds_faces_outward() {
        let raw = raw_3x2x2();
        let n_cells = super::n_cells_of(&raw);
        let cells: Vec<Scalar> = (0..n_cells).map(|i| i as Scalar).collect();
        let tensors: Vec<Tensor> = (0..n_cells)
            .map(|_| Tensor {
                xx: 2.0, xy: 0.5, xz: 0.0,
                yx: 0.5, yy: 2.0, yz: 0.25,
                zx: 0.0, zy: 0.25, zz: 2.0,
            })
            .collect();
        let n_pts = raw.points.len();
        let u: Vec<Vec3> =
            (0..n_pts).map(|i| Vec3::new(i as Scalar, -(i as Scalar), 1.0)).collect();
        let tp: Vec<Scalar> = (0..n_pts).map(|i| 0.5 * (i as Scalar)).collect();
        let cell_fields =
            vec![OutputField::scalar("T", &cells), OutputField::tensor("S", &tensors)];
        let point_fields = vec![OutputField::vector("u", &u), OutputField::scalar("Tp", &tp)];

        let path = std::env::temp_dir().join("ofgpu_s2_points_geom.vtu");
        write_vtu_points(&path, &raw, &cell_fields, &point_fields, None).expect("write_vtu_points");
        let bytes = std::fs::read(&path).expect("read back");
        let _ = std::fs::remove_file(&path);
        let p = parse(&bytes);

        assert_eq!(p.n_points, n_pts, "points are shared");
        assert_eq!(p.n_points, 36);
        assert_eq!(p.n_cells, 12);

        // The file's points are the polyMesh's own, bit-exact.
        let pts_raw = block_at(&p, p.offsets["unnamed"]);
        assert_eq!(pts_raw.len(), p.n_points * 3 * 8);
        let flat: Vec<f64> = pts_raw
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let pts: Vec<Vec3> = flat
            .chunks_exact(3)
            .map(|t| Vec3::new(t[0] as Scalar, t[1] as Scalar, t[2] as Scalar))
            .collect();
        for (i, q) in raw.points.iter().enumerate() {
            assert_eq!(pts[i].x, q.x as Scalar, "point {i} is the polyMesh's own");
            assert_eq!(pts[i].y, q.y as Scalar);
            assert_eq!(pts[i].z, q.z as Scalar);
        }
        assert_winding_and_offsets(&p, &pts);
    }

    /// Walks every cell's `faces` records: 6 faces and 8 distinct ascending
    /// ids on every hex, `faceoffsets` exact, and every face's Newell normal
    /// - from the file's own points, in record order - has positive dot with
    /// (face centroid - cell vertex mean), i.e. the winding is outward.
    fn assert_winding_and_offsets(p: &Parsed, pts: &[Vec3]) {
        let connectivity = read_i64_block(p, "connectivity");
        let offsets = read_i64_block(p, "offsets");
        let faces = read_i64_block(p, "faces");
        let faceoffsets = read_i64_block(p, "faceoffsets");
        assert_eq!(*offsets.last().unwrap(), connectivity.len() as i64);

        let mut cursor = 0usize;
        for c in 0..p.n_cells {
            let lo = if c == 0 { 0 } else { offsets[c - 1] as usize };
            let hi = offsets[c] as usize;
            let ids = &connectivity[lo..hi];
            let mut distinct = ids.to_vec();
            distinct.sort_unstable();
            distinct.dedup();
            assert_eq!(distinct.len(), 8, "cell {c} has 8 distinct corner ids");
            assert_eq!(ids, &distinct[..], "cell {c} ids ascend");

            let mut vm = Vec3::ZERO;
            for &id in ids {
                vm = vm + pts[id as usize];
            }
            vm = vm * (1.0 / 8.0);
            assert_newell_outward(pts, &faces, &faceoffsets, c, &mut cursor, vm);
        }
        assert_eq!(cursor, faces.len(), "faces section walked to its end");
    }

    /// One cell's face records, starting at `faces[*cursor]` = the cell's
    /// face count: every record's Newell normal - computed from the file's
    /// own points, in the record's own order - has positive dot with (face
    /// centroid - cell vertex mean) `vm`, i.e. the winding is outward.
    /// Leaves `*cursor` at the next cell's record.
    fn assert_newell_outward(
        pts: &[Vec3],
        faces: &[i64],
        faceoffsets: &[i64],
        c: usize,
        cursor: &mut usize,
        vm: Vec3,
    ) {
        let n_faces = faces[*cursor] as usize;
        assert_eq!(n_faces, 6, "cell {c} has 6 face records");
        let mut walk = *cursor + 1;
        for k in 0..n_faces {
            let n_pts = faces[walk] as usize;
            let mut nrm = Vec3::ZERO;
            let mut cen = Vec3::ZERO;
            for i in 0..n_pts {
                let a = pts[faces[walk + 1 + i] as usize];
                let b = pts[faces[walk + 1 + (i + 1) % n_pts] as usize];
                nrm = nrm
                    + Vec3::new(
                        (a.y - b.y) * (a.z + b.z),
                        (a.z - b.z) * (a.x + b.x),
                        (a.x - b.x) * (a.y + b.y),
                    );
                cen = cen + a;
            }
            cen = cen * (1.0 / n_pts as Scalar);
            assert!(nrm.dot(cen - vm) > 0.0, "cell {c} face {k} is not wound outward");
            walk += 1 + n_pts;
        }
        assert_eq!(walk as i64, faceoffsets[c], "faceoffsets exact for cell {c}");
        *cursor = walk;
    }

    /// A cell field short of `n_cells` and a point field short of `n_points`
    /// are both refused, naming the offending field.
    #[test]
    fn write_vtu_points_refuses_wrong_lengths_by_name() {
        let raw = raw_3x2x2();
        let n_cells = super::n_cells_of(&raw);
        let short_cell = vec![0.0 as Scalar; n_cells - 1];
        let short_point = vec![0.0 as Scalar; raw.points.len() - 1];
        let path = std::env::temp_dir().join("ofgpu_s2_points_bad.vtu");

        let err = write_vtu_points(
            &path,
            &raw,
            &[OutputField::scalar("badcell", &short_cell)],
            &[],
            None,
        )
        .unwrap_err();
        match err {
            Error::Field { field, .. } => assert_eq!(field, "badcell"),
            other => panic!("expected Error::Field, got {other:?}"),
        }

        let err = write_vtu_points(
            &path,
            &raw,
            &[],
            &[OutputField::scalar("badpoint", &short_point)],
            None,
        )
        .unwrap_err();
        match err {
            Error::Field { field, .. } => assert_eq!(field, "badpoint"),
            other => panic!("expected Error::Field, got {other:?}"),
        }
    }

    /// The point VTU is read back by `../tools/vtu_read.py` - through `vtk`
    /// when it is installed, through the script's own appended-data parser
    /// otherwise, and the two must agree when both are available. Vacuously
    /// green only where `python` cannot even be spawned; any other failure
    /// is this test's failure. The artefact is left in `temp_dir()` on
    /// purpose: the Verify section re-runs the reader on it by hand.
    #[test]
    fn the_point_vtu_is_read_back_by_the_python_reader() {
        let raw = raw_3x2x2();
        let n_cells = super::n_cells_of(&raw);
        let cells: Vec<Scalar> = (0..n_cells).map(|i| i as Scalar).collect();
        let tensors: Vec<Tensor> = (0..n_cells)
            .map(|_| Tensor {
                xx: 2.0, xy: 0.5, xz: 0.0,
                yx: 0.5, yy: 2.0, yz: 0.25,
                zx: 0.0, zy: 0.25, zz: 2.0,
            })
            .collect();
        let n_pts = raw.points.len();
        let u: Vec<Vec3> =
            (0..n_pts).map(|i| Vec3::new(i as Scalar, -(i as Scalar), 1.0)).collect();
        let tp: Vec<Scalar> = (0..n_pts).map(|i| 0.5 * (i as Scalar)).collect();

        let path = std::env::temp_dir().join("ofgpu_s2_points.vtu");
        write_vtu_points(
            &path,
            &raw,
            &[OutputField::scalar("T", &cells), OutputField::tensor("S", &tensors)],
            &[OutputField::vector("u", &u), OutputField::scalar("Tp", &tp)],
            None,
        )
        .expect("write_vtu_points");

        let script =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tools/vtu_read.py");
        let out = std::process::Command::new("python")
            .arg(&script)
            .arg(&path)
            .arg("--points").arg("36")
            .arg("--cells").arg("12")
            .arg("--cell").arg("S:9")
            .arg("--cell").arg("T:1")
            .arg("--point").arg("u:3")
            .arg("--point").arg("Tp:1")
            .arg("--symmetric").arg("S")
            .output();
        let out = match out {
            Ok(o) => o,
            Err(e) => {
                eprintln!("python not spawnable ({e}); the python-reader check passes vacuously");
                return;
            }
        };
        assert!(
            out.status.success(),
            "tools/vtu_read.py rejected the point VTU: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
