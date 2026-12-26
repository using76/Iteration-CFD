// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.

//! Probes, forces on named walls and time averages - SPEC-LIT §166
//! (`output.probes`, `output.forces`, `output.average`).
//!
//! One [`Monitor`] for every driver: it is built once from the case's
//! [`MonitorSpec`], called at one place in the loop with a [`View`] of the
//! state the step left, and flushed where the driver writes fields or a
//! checkpoint. The numbers are formed on the card and leave it a block of
//! [`BLOCK_ROWS`] rows at a time, copied into pinned memory without a wait and
//! read a block later (§166.5); a step gains no transfer and no wait.
//!
//! Written from SPEC-LIT.md §166 (the probe's fixed sum (166.3), the traction
//! (166.4)-(166.6), the averages (166.7)-(166.9) after D. H. D. West, Comm.
//! ACM 22(9) (1979) 532-535), §158.10 (which cell a probe reads) and §13.4
//! (what is refused, by name).
//!
//! Provenance: LITERATURE. No GPL-licensed source was consulted.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cudarc::driver::{CudaEvent, CudaFunction, CudaStream, LaunchConfig, PinnedHostSlice, PushKernelArg};

use crate::device::{cfg_for, DevBuf, Gpu, KernelSet};
use crate::field::{GpuScalarField, GpuVectorField};
use crate::io::case_json::{JsonOutputAverage, JsonOutputForce, JsonOutputProbe};
use crate::io::fields::{PatchFieldSpec, RawScalarField, RawVectorField};
use crate::momentum::{BuoyancyCoeffs, BuoyancyForm};
use crate::mesh::{GpuMesh, HostMesh, PatchKind};
use crate::restart::{FieldKind, RestartData, RestartField};
use crate::types::{to_dvec3, DVec3};
use crate::{Error, Label, Result, Scalar, Vec3};

/// Rows the card gathers before one copy leaves it (SPEC-LIT §166.5).
pub const BLOCK_ROWS: usize = 64;

/// Numbers `monForce` writes for one entry: the pressure's force and moment,
/// then the friction's.
const FORCE_VALUES: usize = 12;
/// Threads of `monForce`'s one block (`MON_THREADS`).
const FOLD_THREADS: u32 = 256;

/// Faces to a block of `monForce`, and the most blocks. f64 is slow on the
/// cards this runs on and one block has one multiprocessor of them; the number
/// of blocks comes from the number of faces alone, so the order of a sum, and
/// its bits, are the same on every card.
const FACES_TO_A_BLOCK: usize = 2048;
const MOST_BLOCKS: usize = 64;

/// `monForce`'s flags, in the kernel's own order.
const HAS_P: i32 = 1;
const HAS_RHO: i32 = 2;
const P_RHO: i32 = 4;
const HAS_MU: i32 = 8;
const MU_KIN: i32 = 16;
const HAS_NUT: i32 = 32;
const COL_RATIO: i32 = 64;
const COL_LINEAR: i32 = 128;

/// The checkpoint field that holds the monitor's own few numbers.
const STATE: &str = "monitor state";

// ==========================================================================
//  1. What the case asks for
// ==========================================================================

/// One `output.probes[]` entry.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeSpec {
    pub name: String,
    pub point: DVec3,
    pub fields: Vec<String>,
    pub interval: u64,
}

/// `output.forces[].pressure`: the whole pressure, or the solver's own
/// variable (§166.3's table).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PressureChoice {
    Full,
    Solved,
}

/// `output.forces[].reference`, its two directions made unit vectors.
#[derive(Debug, Clone, PartialEq)]
pub struct Reference {
    pub u: f64,
    pub area: f64,
    pub length: f64,
    pub rho: f64,
    pub drag: DVec3,
    pub lift: DVec3,
}

/// One `output.forces[]` entry.
#[derive(Debug, Clone, PartialEq)]
pub struct ForceSpec {
    pub name: String,
    pub patches: Vec<String>,
    pub about: DVec3,
    pub pressure: PressureChoice,
    pub interval: u64,
    pub reference: Option<Reference>,
}

/// `output.average`.
#[derive(Debug, Clone, PartialEq)]
pub struct AverageSpec {
    pub from: f64,
    pub fields: Vec<String>,
    pub variance: bool,
}

/// The three blocks of SPEC-LIT §166.1, checked and lowered.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MonitorSpec {
    pub probes: Vec<ProbeSpec>,
    pub forces: Vec<ForceSpec>,
    pub average: Option<AverageSpec>,
}

fn refuse(key: &str, what: impl std::fmt::Display) -> Error {
    Error::Refused(format!("output.{key}: {what} (SPEC-LIT §166.1)"))
}

fn point(key: &str, v: &[f64]) -> Result<DVec3> {
    match v {
        [x, y, z] if v.iter().all(|c| c.is_finite()) => Ok(DVec3::new(*x, *y, *z)),
        _ => Err(refuse(key, "three finite numbers are needed")),
    }
}

fn direction(key: &str, v: &[f64]) -> Result<DVec3> {
    let d = point(key, v)?;
    let m = d.mag_sqr().sqrt();
    if m > 0.0 {
        Ok(d / m)
    } else {
        Err(refuse(key, "the zero vector has no direction"))
    }
}

/// A list's names: letters, digits and `_`, each used once.
fn check_names<'a>(key: &str, names: impl Iterator<Item = &'a str>) -> Result<()> {
    let mut seen: Vec<&str> = Vec::new();
    for n in names {
        if n.is_empty() || !n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(refuse(key, format_args!("\"{n}\" is not a name of letters, digits and _")));
        }
        if seen.contains(&n) {
            return Err(refuse(key, format_args!("the name \"{n}\" is used twice")));
        }
        seen.push(n);
    }
    Ok(())
}

fn check_list(key: &str, what: &str, list: &[String]) -> Result<()> {
    if list.is_empty() {
        return Err(refuse(key, format_args!("{what} names nothing")));
    }
    for (i, f) in list.iter().enumerate() {
        if list[..i].contains(f) {
            return Err(refuse(key, format_args!("{what} names \"{f}\" twice")));
        }
    }
    Ok(())
}

fn check_interval(key: &str, interval: Option<u64>) -> Result<u64> {
    match interval {
        Some(0) => Err(refuse(key, "an interval of 0 steps; it is a whole number of steps, 1 or more")),
        i => Ok(i.unwrap_or(1)),
    }
}

impl MonitorSpec {
    /// Lower the three blocks as they stand in a case or in a `-monitor`
    /// file. `None` when all three are absent.
    pub fn from_json(
        probes: Option<&[JsonOutputProbe]>,
        forces: Option<&[JsonOutputForce]>,
        average: Option<&JsonOutputAverage>,
    ) -> Result<Option<Self>> {
        if probes.is_none() && forces.is_none() && average.is_none() {
            return Ok(None);
        }
        let mut spec = Self::default();
        let list = probes.unwrap_or_default();
        check_names("probes", list.iter().map(|p| p.name.as_str()))?;
        for p in list {
            let key = format!("probes.{}", p.name);
            check_list(&key, "fields", &p.fields)?;
            spec.probes.push(ProbeSpec {
                name: p.name.clone(),
                point: point(&format!("{key}.point"), &p.point)?,
                fields: p.fields.clone(),
                interval: check_interval(&key, p.interval)?,
            });
        }
        let list = forces.unwrap_or_default();
        check_names("forces", list.iter().map(|p| p.name.as_str()))?;
        for f in list {
            let key = format!("forces.{}", f.name);
            check_list(&key, "patches", &f.patches)?;
            let pressure = match f.pressure.as_deref() {
                None | Some("full") => PressureChoice::Full,
                Some("solved") => PressureChoice::Solved,
                Some(other) => {
                    return Err(refuse(
                        &format!("{key}.pressure"),
                        format_args!("\"{other}\" is not supported by ofgpu; available: full, solved"),
                    ))
                }
            };
            let reference = match &f.reference {
                None => None,
                Some(r) => {
                    let key = format!("{key}.reference");
                    for (what, v) in [("U", r.u), ("area", r.area), ("length", r.length), ("rho", r.rho)] {
                        if !(v.is_finite() && v > 0.0) {
                            return Err(refuse(&key, format_args!("{what} {v} is not above zero")));
                        }
                    }
                    let drag = direction(&format!("{key}.drag"), &r.drag)?;
                    let lift = direction(&format!("{key}.lift"), &r.lift)?;
                    if drag.dot(lift).abs() > 1e-6 {
                        return Err(refuse(&key, "drag and lift are not at a right angle"));
                    }
                    Some(Reference { u: r.u, area: r.area, length: r.length, rho: r.rho, drag, lift })
                }
            };
            spec.forces.push(ForceSpec {
                name: f.name.clone(),
                patches: f.patches.clone(),
                about: point(&format!("{key}.about"), &f.about)?,
                pressure,
                interval: check_interval(&key, f.interval)?,
                reference,
            });
        }
        if let Some(a) = average {
            check_list("average", "fields", &a.fields)?;
            if !a.from.is_finite() {
                return Err(refuse("average.from", "a finite time is needed"));
            }
            spec.average =
                Some(AverageSpec { from: a.from, fields: a.fields.clone(), variance: a.variance });
        }
        Ok(Some(spec))
    }
}

// ==========================================================================
//  2. Which cell a point reads, and the fixed sum of its value
// ==========================================================================

/// The cell each point reads: the cell whose WORLD centre is nearest in f64,
/// a tie going to the lowest id (SPEC-LIT §158.10, §166.2). A point outside
/// the box of the world boundary-face centres is refused, naming `key`, the
/// point's name and the box; `cite` is the section the message names.
pub fn nearest_cells(
    hm: &HostMesh,
    key: &str,
    cite: &str,
    points: &[(&str, DVec3)],
) -> Result<Vec<usize>> {
    let g = hm.geom64();
    let Some(&first) = g.b_cf.first() else {
        return Err(Error::Refused(format!(
            "{key}: the mesh has no boundary face, so it has no box to place a probe in \
             (SPEC-LIT {cite})"
        )));
    };
    let (mut lo, mut hi) = (hm.origin + first, hm.origin + first);
    for &b in g.b_cf.iter() {
        let w = hm.origin + b;
        lo = lo.cmpt_min(w);
        hi = hi.cmpt_max(w);
    }
    let mut out = Vec::with_capacity(points.len());
    for &(name, q) in points {
        let inside = q.x >= lo.x
            && q.x <= hi.x
            && q.y >= lo.y
            && q.y <= hi.y
            && q.z >= lo.z
            && q.z <= hi.z;
        if !inside {
            return Err(Error::Refused(format!(
                "{key}: probe \"{name}\" at ({} {} {}) - lies outside the box of the mesh's \
                 boundary-face centres, ({} {} {}) to ({} {} {}) (SPEC-LIT {cite})",
                q.x, q.y, q.z, lo.x, lo.y, lo.z, hi.x, hi.y, hi.z
            )));
        }
        let mut best = 0usize;
        let mut best_d = f64::INFINITY;
        for i in 0..hm.n_cells {
            let d = ((hm.origin + g.c[i]) - q).mag_sqr();
            // Strictly less: a tie keeps the lowest id.
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        out.push(best);
    }
    Ok(out)
}

/// (166.3)'s sum for one point: `(index, coefficient)`, an index `>= 0` a
/// cell and `< 0` the boundary face `-(index + 1)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Stencil {
    pub cell: usize,
    pub terms: Vec<(Label, f64)>,
}

/// The inverse of a symmetric positive semi-definite 3x3 matrix on the span
/// it resolves: an eigenvalue below `1e-10` of the largest counts as zero
/// (§166.2). Jacobi rotations.
fn pseudo_inverse(mut m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..30 {
        let off = m[0][1].powi(2) + m[0][2].powi(2) + m[1][2].powi(2);
        let diag = m[0][0].powi(2) + m[1][1].powi(2) + m[2][2].powi(2);
        if off <= 1e-34 * diag {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if m[p][q] == 0.0 {
                continue;
            }
            let theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in &mut m {
                let (a, b) = (row[p], row[q]);
                row[p] = c * a - s * b;
                row[q] = s * a + c * b;
            }
            for k in 0..3 {
                let (a, b) = (m[p][k], m[q][k]);
                m[p][k] = c * a - s * b;
                m[q][k] = s * a + c * b;
            }
            for row in &mut v {
                let (a, b) = (row[p], row[q]);
                row[p] = c * a - s * b;
                row[q] = s * a + c * b;
            }
        }
    }
    let top = m[0][0].max(m[1][1]).max(m[2][2]);
    let mut out = [[0.0; 3]; 3];
    for k in 0..3 {
        if m[k][k] > 1e-10 * top {
            for (i, row) in out.iter_mut().enumerate() {
                for (j, x) in row.iter_mut().enumerate() {
                    *x += v[i][k] * v[j][k] / m[k][k];
                }
            }
        }
    }
    out
}

/// The probes' cells and sums (SPEC-LIT §166.2), each point refused by name
/// where it lies outside the mesh.
pub fn stencils(hm: &HostMesh, points: &[(&str, DVec3)]) -> Result<Vec<Stencil>> {
    let cells = nearest_cells(hm, "output.probes", "§166.2", points)?;
    let g = hm.geom64();
    let mut out = Vec::with_capacity(points.len());
    for (&(name, q), &cell) in points.iter().zip(&cells) {
        // One subtraction of the two world positions, so a point given as a
        // cell's own centre has `d == 0` to the bit.
        let d = q - (hm.origin + g.c[cell]);
        // The neighbours: across each internal face, and on each boundary
        // face that holds a value of its own.
        let mut near: Vec<(Label, DVec3)> = Vec::new();
        for f in 0..hm.n_internal_faces {
            let (o, n) = (hm.owner[f] as usize, hm.neighbour[f] as usize);
            if o == cell {
                near.push((n as Label, g.c[n] - g.c[cell]));
            } else if n == cell {
                near.push((o as Label, g.c[o] - g.c[cell]));
            }
        }
        for bf in (0..hm.n_boundary_faces).filter(|&bf| hm.b_face_cells[bf] as usize == cell) {
            let kind = hm.b_kind[bf];
            let holds = [PatchKind::Generic, PatchKind::Wall, PatchKind::Symmetry]
                .iter()
                .any(|&k| kind == k as Label);
            if !holds {
                continue;
            }
            let r = g.b_cf[bf] - g.c[cell];
            let n = g.b_sf[bf] / g.b_mag_sf[bf];
            // Beyond the face by more than the centre lies inside it: the
            // point is in a body.
            if d.dot(n) > 2.0 * r.dot(n) {
                return Err(Error::Refused(format!(
                    "output.probes: probe \"{name}\" at ({} {} {}) lies outside the mesh, beyond \
                     patch {} of the nearest cell, whose centre is ({} {} {}) (SPEC-LIT §166.2)",
                    q.x,
                    q.y,
                    q.z,
                    hm.patches[hm.b_patch[bf] as usize].name,
                    (hm.origin + g.c[cell]).x,
                    (hm.origin + g.c[cell]).y,
                    (hm.origin + g.c[cell]).z
                )));
            }
            near.push((-(bf as Label) - 1, r));
        }
        let mut m = [[0.0; 3]; 3];
        for (_, r) in &near {
            let w = 1.0 / r.mag_sqr();
            for (i, row) in m.iter_mut().enumerate() {
                for (j, x) in row.iter_mut().enumerate() {
                    *x += w * r.component(i) * r.component(j);
                }
            }
        }
        let inv = pseudo_inverse(m);
        // d . M^+, then c_j = w_j (d . M^+) . r_j.
        let e = |j: usize| (0..3).map(|i| d.component(i) * inv[i][j]).sum::<f64>();
        let e = DVec3::new(e(0), e(1), e(2));
        let terms = near
            .iter()
            .map(|&(k, r)| (k, e.dot(r) / r.mag_sqr()))
            .filter(|&(_, c)| c != 0.0)
            .collect();
        out.push(Stencil { cell, terms });
    }
    Ok(out)
}

// ==========================================================================
//  3. What a driver shows the monitor
// ==========================================================================

/// The pressure on a face, `s (p + p0 + h.x) + rho (q.x)`, `x` from the
/// mesh's own origin: `s` is the face density with `times_rho`, else
/// `scale`. The table of §166.3, one of these per cell of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PressureForm {
    pub times_rho: bool,
    pub scale: f64,
    pub p0: f64,
    pub h: DVec3,
    pub q: DVec3,
}

impl PressureForm {
    /// The solver's variable as it stands.
    pub fn plain() -> Self {
        Self { times_rho: false, scale: 1.0, p0: 0.0, h: DVec3::ZERO, q: DVec3::ZERO }
    }

    /// `scale (p + g . x)` with `x` from the origin of the case's
    /// coordinates.
    pub fn with_column(g: DVec3, hm: &HostMesh, scale: f64) -> Self {
        Self { scale, p0: g.dot(hm.origin), h: g, ..Self::plain() }
    }
}

/// The body force per unit of the solver's `p` that its gradient balances at
/// rest, from a value of the cell. A zero-gradient face holds the cell's own
/// `p`, half a cell from the wall; `pressure: "full"` adds `b . (x_f - x_P)`
/// there (§166.3), and nowhere else.
#[derive(Clone, Copy)]
pub struct HalfColumn<'a> {
    pub g: DVec3,
    /// The cell values `b` is a function of: the temperature or the density.
    pub of: &'a DevBuf<Scalar>,
    pub law: ColumnLaw,
    /// The solver's `p`, whose boundary condition says where the gradient is
    /// zero.
    pub p: &'a GpuScalarField,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ColumnLaw {
    /// `b = (t_ref/T - 1) g`, `T` floored at `t_min` (§9).
    Ratio { t_ref: f64, t_min: f64 },
    /// `b = -beta (v - v_ref) g`: (121.2), and `rho g` with `beta = -1`,
    /// `v_ref = 0`.
    Linear { v_ref: f64, beta: f64 },
}

impl<'a> HalfColumn<'a> {
    /// The buoyancy of §9 or §121, as the momentum equation takes it from the
    /// field `t`; `None` without gravity.
    #[allow(clippy::useless_conversion)]
    pub fn of_buoyancy(b: &BuoyancyCoeffs, t: &'a GpuScalarField, p: &'a GpuScalarField) -> Option<Self> {
        let t_ref = f64::from(b.t_ref);
        let law = match b.form {
            BuoyancyForm::DensityRatio => ColumnLaw::Ratio { t_ref, t_min: f64::from(b.t_min) },
            BuoyancyForm::Boussinesq { beta } => ColumnLaw::Linear { v_ref: t_ref, beta: f64::from(beta) },
        };
        (b.g.mag_sqr() > 0.0).then(|| Self { g: to_dvec3(b.g), of: &t.f, law, p })
    }

    /// `rho g`, of a solver whose `p` is the whole pressure.
    pub fn of_weight(g: Vec3, rho: &'a GpuScalarField, p: &'a GpuScalarField) -> Option<Self> {
        let law = ColumnLaw::Linear { v_ref: 0.0, beta: -1.0 };
        (g.mag_sqr() > 0.0).then(|| Self { g: to_dvec3(g), of: &rho.f, law, p })
    }
}

/// The state (166.4) and (166.5) are formed from.
pub struct Traction<'a> {
    /// The solver's pressure on the boundary faces; `None` in a program that
    /// solves none.
    pub p: Option<&'a DevBuf<Scalar>>,
    pub full: PressureForm,
    pub solved: PressureForm,
    /// Read into `full` alone.
    pub column: Option<HalfColumn<'a>>,
    pub rho: Option<&'a DevBuf<Scalar>>,
    /// The laminar viscosity's face values, or `mu0` everywhere.
    pub mu: Option<&'a DevBuf<Scalar>>,
    pub mu0: f64,
    /// The viscosity is kinematic: `rho (nu + nu_t)`; else `mu + rho nu_t`.
    pub kinematic: bool,
    pub nut: Option<&'a DevBuf<Scalar>>,
}

/// The state one step left.
pub struct View<'a> {
    pub u: &'a GpuVectorField,
    pub scalars: Vec<(&'a str, &'a GpuScalarField)>,
    pub traction: Traction<'a>,
}

impl<'a> View<'a> {
    fn scalar(&self, name: &str) -> Option<&'a GpuScalarField> {
        self.scalars.iter().find(|(n, _)| *n == name).map(|(_, f)| *f)
    }

    fn check(&self, key: &str, fields: &[String]) -> Result<()> {
        for f in fields {
            if f != "U" && self.scalar(f).is_none() {
                let mut names = vec!["U"];
                names.extend(self.scalars.iter().map(|(n, _)| *n));
                return crate::io::contract::refused(
                    &format!("output.{key}.fields"),
                    f,
                    &names,
                    "this run solves no field of that name (SPEC-LIT §166.1)",
                );
            }
        }
        Ok(())
    }
}

/// What the module has to know of the program around it.
#[derive(Debug, Clone)]
pub struct Program<'a> {
    pub name: &'a str,
    /// The run is a sequence of iterations, not of time steps.
    pub steady: bool,
    /// The mesh's points move (§105, §161).
    pub moving_mesh: bool,
    /// The axes and the frame the numbers are in, one line of the header.
    pub frame: &'a str,
    /// The force is per density: m^4/s^2, not N.
    pub per_density: bool,
    /// The words of `pressure: "full"` and `"solved"` in the header.
    pub full: &'a str,
    pub solved: &'a str,
    /// Fields that jump at the liquid surface: a probe reads the cell's own.
    pub cell_only: Vec<String>,
    /// Where the files go; `None` writes nothing.
    pub out: Option<PathBuf>,
}

// ==========================================================================
//  4. The files (SPEC-LIT §166.4)
// ==========================================================================

struct Csv {
    file: std::fs::File,
    path: PathBuf,
}

impl Csv {
    /// A new file with `header`; or, for a run that resumes at `resume`, the
    /// one that stands there with its later rows dropped.
    fn open(path: PathBuf, header: &str, resume: Option<f64>) -> Result<Self> {
        let io = |source| Error::Io { path: path.display().to_string(), source };
        let mut text = header.to_string();
        if let Some(t0) = resume.filter(|_| path.exists()) {
            let old = std::fs::read_to_string(&path).map_err(io)?;
            let Some(rows) = old.strip_prefix(header) else {
                return Err(Error::Refused(format!(
                    "{}: its header is not the one this run writes, so a resumed run cannot append \
                     to it; move the file away (SPEC-LIT §166.4)",
                    path.display()
                )));
            };
            // The checkpoint's time carries the build's own rounding.
            let last = t0 + 4.0 * f64::from(Scalar::EPSILON) * t0.abs();
            for row in rows.lines() {
                let at = row.split(',').next().and_then(|w| w.parse::<f64>().ok());
                if at.is_some_and(|at| at <= last) {
                    text.push_str(row);
                    text.push('\n');
                }
            }
        }
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(io)?;
        }
        std::fs::write(&path, text).map_err(io)?;
        let file = std::fs::OpenOptions::new().append(true).open(&path).map_err(io)?;
        Ok(Self { file, path })
    }

    fn add(&mut self, text: &str) -> Result<()> {
        self.file
            .write_all(text.as_bytes())
            .map_err(|source| Error::Io { path: self.path.display().to_string(), source })
    }
}

/// `text` with every value in the shortest form that reads back as itself.
fn push(line: &mut String, v: Option<f64>) {
    line.push(',');
    if let Some(v) = v {
        line.push_str(&format!("{v:e}"));
    }
}

/// The columns of one entry, `Fx_<name>` first (§166.4).
const FORCE_COLUMNS: [&str; 12] = [
    "Fx", "Fy", "Fz", "Mx", "My", "Mz", "frictionFx", "frictionFy", "frictionFz", "frictionMx",
    "frictionMy", "frictionMz",
];

/// The host's half of (166.6) and of the coefficients: the twelve columns,
/// and `Cd`, `Cl`, `Cm` with a reference.
fn force_row(v: &[f64], reference: Option<&Reference>, per_density: bool) -> Vec<f64> {
    let mut out: Vec<f64> = (0..6).map(|i| v[i] + v[6 + i]).collect();
    out.extend_from_slice(&v[6..12]);
    if let Some(r) = reference {
        let q = 0.5 * if per_density { 1.0 } else { r.rho } * r.u * r.u;
        let f = DVec3::new(out[0], out[1], out[2]);
        let m = DVec3::new(out[3], out[4], out[5]);
        out.push(f.dot(r.drag) / (q * r.area));
        out.push(f.dot(r.lift) / (q * r.area));
        out.push(m.dot(r.drag.cross(r.lift)) / (q * r.area * r.length));
    }
    out
}

// ==========================================================================
//  5. The monitor
// ==========================================================================

/// The probes of one field and one interval: one launch.
struct ProbeGroup {
    field: String,
    vector: bool,
    interval: u64,
    n: usize,
    column: DevBuf<Label>,
    cells: DevBuf<Label>,
    start: DevBuf<Label>,
    idx: DevBuf<Label>,
    coeff: DevBuf<f64>,
}

struct ForceEntry {
    spec: ForceSpec,
    n: usize,
    faces: DevBuf<Label>,
    /// The sums of the blocks, where there is more than one.
    parts: Option<DevBuf<f64>>,
    column: usize,
    /// `about` from the mesh's own origin.
    about: DVec3,
}

/// One averaged field: its mean (one array of `n` per component) and, with
/// `variance`, the variance or the six stresses; on cells and on faces.
struct Averaged {
    field: String,
    vector: bool,
    /// The seven exponents a written field's `dimensions` line holds.
    dimensions: [i32; 7],
    mean: [DevBuf<f64>; 2],
    var: Option<[DevBuf<f64>; 2]>,
}

struct Averages {
    spec: AverageSpec,
    weight: f64,
    fields: Vec<Averaged>,
    k: [CudaFunction; 4],
}

/// One column of `probes.csv`.
struct Column {
    interval: u64,
}

/// See the module head.
pub struct Monitor {
    stream: Arc<CudaStream>,
    probe_scalar: CudaFunction,
    probe_vector: CudaFunction,
    force: [CudaFunction; 2],
    groups: Vec<ProbeGroup>,
    columns: Vec<Column>,
    forces: Vec<ForceEntry>,
    average: Option<Averages>,
    per_density: bool,
    /// Numbers in a row, and the block on the card.
    width: usize,
    block: DevBuf<f64>,
    /// Steps since the run began, the checkpoint's included.
    steps: u64,
    /// `(t, step)` of the rows on the card, and of those on their way.
    rows: Vec<(f64, u64)>,
    sent: Vec<(f64, u64)>,
    host: PinnedHostSlice<f64>,
    /// Behind the copy into `host`. cudarc's own event of the pinned memory is
    /// recorded only where cudarc manages several streams, which this crate
    /// does not ask for, so `as_slice` alone waits for nothing.
    copied: Option<CudaEvent>,
    probes_csv: Option<Csv>,
    forces_csv: Option<Csv>,
}

fn due(step: u64, interval: u64) -> bool {
    step % interval == 0
}

fn force_blocks(faces: usize) -> usize {
    (faces / FACES_TO_A_BLOCK).clamp(1, MOST_BLOCKS)
}

fn one(n: usize) -> usize {
    n.max(1)
}

impl Monitor {
    /// Check `spec` against the run and set it up. `None` when nothing is
    /// asked for, or when the run writes nothing. `resume` is the checkpoint
    /// the run starts from.
    pub fn new(
        gpu: &Gpu,
        hm: &HostMesh,
        spec: Option<&MonitorSpec>,
        program: &Program<'_>,
        view: &View<'_>,
        resume: Option<&RestartData>,
    ) -> Result<Option<Self>> {
        let Some(spec) = spec else { return Ok(None) };
        let who = program.name;
        if spec.average.is_some() && program.steady {
            return Err(refuse(
                "average",
                format_args!(
                    "{who} runs steady here, and an average over iterations is not a time average; \
                     leave the block out or give the case a transient ddt"
                ),
            ));
        }
        if program.moving_mesh && (!spec.probes.is_empty() || spec.average.is_some()) {
            return Err(refuse(
                if spec.probes.is_empty() { "average" } else { "probes" },
                format_args!(
                    "the mesh of this {who} run moves, and a fixed point changes its cell and a cell its \
                     place; output.forces is available on it"
                ),
            ));
        }
        for p in &spec.probes {
            view.check(&format!("probes.{}", p.name), &p.fields)?;
        }
        for f in &spec.forces {
            if view.traction.p.is_none() && f.pressure == PressureChoice::Solved {
                return Err(refuse(
                    &format!("forces.{}.pressure", f.name),
                    format_args!("\"solved\": {who} solves no pressure; the friction is given without one"),
                ));
            }
        }
        if let Some(a) = &spec.average {
            view.check("average", &a.fields)?;
        }
        let kernels = KernelSet::new(gpu, crate::kernels::MONITOR)?;
        let (groups, columns, names) = Self::probe_groups(gpu, hm, spec, program)?;
        let mut width = columns.len();
        let mut forces = Vec::new();
        for f in &spec.forces {
            forces.push(Self::force_entry(gpu, hm, f, width)?);
            width += FORCE_VALUES;
        }
        let average = match &spec.average {
            Some(a) => Some(Averages::new(gpu, &kernels, hm, a, view)?),
            None => None,
        };
        let Some(out) = program.out.as_deref() else {
            println!("monitor: nothing (-noWrite)");
            return Ok(None);
        };
        let t0 = resume.map(|r| r.time);
        let clock = if program.steady { "iteration" } else { "t" };
        let probes_csv = if spec.probes.is_empty() {
            None
        } else {
            let header = probes_header(spec, program, clock, &names);
            Some(Csv::open(out.join("probes.csv"), &header, t0)?)
        };
        let forces_csv = if spec.forces.is_empty() {
            None
        } else {
            let header = forces_header(spec, program, clock, view.traction.p.is_some());
            Some(Csv::open(out.join("forces.csv"), &header, t0)?)
        };
        // `alloc_pinned` hands back memory that is not set; it is read only
        // after a copy has filled it.
        let host = unsafe { gpu.ctx().alloc_pinned::<f64>(one(width * BLOCK_ROWS))? };
        let mut me = Self {
            stream: gpu.stream().clone(),
            probe_scalar: kernels.func("monProbeScalar")?,
            probe_vector: kernels.func("monProbeVector")?,
            force: [kernels.func("monForce")?, kernels.func("monForceFold")?],
            groups,
            columns,
            forces,
            average,
            per_density: program.per_density,
            width,
            block: gpu.zeros(one(width * BLOCK_ROWS))?,
            steps: 0,
            rows: Vec::with_capacity(BLOCK_ROWS),
            sent: Vec::with_capacity(BLOCK_ROWS),
            host,
            copied: None,
            probes_csv,
            forces_csv,
        };
        if let Some(rd) = resume {
            me.restore(gpu, rd)?;
        }
        println!("{}", me.describe());
        Ok(Some(me))
    }

    fn describe(&self) -> String {
        let mut s = String::from("monitor (SPEC-LIT §166):");
        for c in [&self.probes_csv, &self.forces_csv].into_iter().flatten() {
            s.push_str(&format!(" {}", c.path.display()));
        }
        if let Some(a) = &self.average {
            s.push_str(&format!(" average of {} from t = {}", a.spec.fields.join(", "), a.spec.from));
            if a.spec.variance {
                s.push_str(", with variance");
            }
        }
        s
    }

    /// One group per field and interval, the columns in the case's order.
    #[allow(clippy::type_complexity)]
    fn probe_groups(
        gpu: &Gpu,
        hm: &HostMesh,
        spec: &MonitorSpec,
        program: &Program<'_>,
    ) -> Result<(Vec<ProbeGroup>, Vec<Column>, Vec<String>)> {
        let points: Vec<(&str, DVec3)> = spec.probes.iter().map(|p| (p.name.as_str(), p.point)).collect();
        let st = if points.is_empty() { Vec::new() } else { stencils(hm, &points)? };
        let (mut columns, mut names) = (Vec::new(), Vec::new());
        // (field, interval) -> its members, (probe, column).
        let mut plan: Vec<(String, u64, Vec<(usize, usize)>)> = Vec::new();
        for (i, p) in spec.probes.iter().enumerate() {
            for f in &p.fields {
                let at = columns.len();
                if f == "U" {
                    names.extend(["Ux", "Uy", "Uz"].iter().map(|c| format!("{c}_{}", p.name)));
                } else {
                    names.push(format!("{f}_{}", p.name));
                }
                while columns.len() < names.len() {
                    columns.push(Column { interval: p.interval });
                }
                match plan.iter_mut().find(|(g, k, _)| g == f && *k == p.interval) {
                    Some((_, _, list)) => list.push((i, at)),
                    None => plan.push((f.clone(), p.interval, vec![(i, at)])),
                }
            }
        }
        let mut groups = Vec::new();
        for (field, interval, list) in plan {
            let cell_only = program.cell_only.contains(&field);
            let (mut start, mut idx, mut coeff) = (vec![0 as Label], Vec::new(), Vec::new());
            for &(i, _) in &list {
                if !cell_only {
                    for &(k, c) in &st[i].terms {
                        idx.push(k);
                        coeff.push(c);
                    }
                }
                start.push(idx.len() as Label);
            }
            // An empty array has no address to hand a kernel.
            if idx.is_empty() {
                idx.push(0);
                coeff.push(0.0);
            }
            groups.push(ProbeGroup {
                vector: field == "U",
                field,
                interval,
                n: list.len(),
                column: gpu.upload(&list.iter().map(|&(_, c)| c as Label).collect::<Vec<_>>())?,
                cells: gpu.upload(&list.iter().map(|&(i, _)| st[i].cell as Label).collect::<Vec<_>>())?,
                start: gpu.upload(&start)?,
                idx: gpu.upload(&idx)?,
                coeff: gpu.upload(&coeff)?,
            });
        }
        Ok((groups, columns, names))
    }

    fn force_entry(gpu: &Gpu, hm: &HostMesh, f: &ForceSpec, column: usize) -> Result<ForceEntry> {
        let key = format!("output.forces.{}.patches", f.name);
        let mut faces: Vec<Label> = Vec::new();
        for name in &f.patches {
            let Some(p) = hm.patches.iter().find(|p| &p.name == name) else {
                let names: Vec<&str> = hm.patches.iter().map(|p| p.name.as_str()).collect();
                return crate::io::contract::refused(
                    &key,
                    name,
                    &names,
                    "the mesh has no patch of that name (SPEC-LIT §166.1)",
                );
            };
            if !matches!(p.kind, PatchKind::Generic | PatchKind::Wall | PatchKind::Symmetry) {
                return crate::io::contract::refused(
                    &key,
                    name,
                    &[],
                    &format!("a patch of type {} bounds nothing a force acts on (SPEC-LIT §166.3)", p.type_name),
                );
            }
            faces.extend((p.start..p.start + p.size).map(|i| i as Label));
        }
        if faces.is_empty() {
            return Err(refuse(&format!("forces.{}.patches", f.name), "the patches have no face"));
        }
        Ok(ForceEntry {
            spec: f.clone(),
            n: faces.len(),
            faces: gpu.upload(&faces)?,
            parts: match force_blocks(faces.len()) {
                1 => None,
                k => Some(gpu.zeros(FORCE_VALUES * k)?),
            },
            column,
            about: f.about - hm.origin,
        })
    }
}

impl Monitor {
    /// The state after one step that ended at `t` and was `dt` long (the
    /// iteration's number and 1 in a steady run). Launches only; every
    /// [`BLOCK_ROWS`] rows, one copy that is not waited for (§166.5).
    pub fn step(&mut self, gpu: &Gpu, m: &GpuMesh, t: f64, dt: f64, view: &View<'_>) -> Result<()> {
        gpu.refuse_during_capture("Monitor::step (output.probes, output.forces, output.average)")?;
        self.steps += 1;
        let step = self.steps;
        if let Some(a) = &mut self.average {
            a.step(gpu, t, dt, view)?;
        }
        let any = self.columns.iter().any(|c| due(step, c.interval))
            || self.forces.iter().any(|f| due(step, f.spec.interval));
        if !any {
            return Ok(());
        }
        let base = (self.rows.len() * self.width) as Label;
        for g in self.groups.iter().filter(|g| due(step, g.interval)) {
            Self::launch_group(gpu, &self.probe_scalar, &self.probe_vector, g, &mut self.block, base, view)?;
        }
        for f in self.forces.iter_mut().filter(|f| due(step, f.spec.interval)) {
            Self::launch_force(gpu, &self.force, f, &mut self.block, base, m, &view.traction, view.u)?;
        }
        self.rows.push((t, step));
        if self.rows.len() == BLOCK_ROWS {
            self.take()?;
            self.send()?;
        }
        Ok(())
    }

    fn launch_group(
        gpu: &Gpu,
        scalar: &CudaFunction,
        vector: &CudaFunction,
        g: &ProbeGroup,
        block: &mut DevBuf<f64>,
        base: Label,
        view: &View<'_>,
    ) -> Result<()> {
        let n = g.n as Label;
        let mut b = gpu.stream().launch_builder(if g.vector { vector } else { scalar });
        b.arg(block).arg(&base).arg(&g.column).arg(&g.cells).arg(&g.start).arg(&g.idx).arg(&g.coeff);
        if g.vector {
            b.arg(&view.u.f).arg(&view.u.bf);
        } else {
            let f = view.scalar(&g.field).ok_or_else(|| {
                Error::Config(format!("monitor: the run lost the field {} it began with", g.field))
            })?;
            b.arg(&f.f).arg(&f.bf);
        }
        b.arg(&n);
        // Safety: the arguments are `monProbeScalar`/`monProbeVector`'s, in
        // order; every index was formed from this mesh in `probe_groups`.
        unsafe { b.launch(cfg_for(g.n))? };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_force(
        gpu: &Gpu,
        [kernel, fold]: &[CudaFunction; 2],
        e: &mut ForceEntry,
        block: &mut DevBuf<f64>,
        base: Label,
        m: &GpuMesh,
        w: &Traction<'_>,
        u: &GpuVectorField,
    ) -> Result<()> {
        let form = match e.spec.pressure {
            PressureChoice::Full => w.full,
            PressureChoice::Solved => w.solved,
        };
        let mut flags = 0;
        let mut on = |bit: i32, yes: bool| flags |= if yes { bit } else { 0 };
        on(HAS_P, w.p.is_some());
        on(HAS_RHO, w.rho.is_some());
        on(P_RHO, form.times_rho);
        on(HAS_MU, w.mu.is_some());
        on(MU_KIN, w.kinematic);
        on(HAS_NUT, w.nut.is_some());
        let column_of = w.column.filter(|_| e.spec.pressure == PressureChoice::Full);
        let (g, c_ref, c_slope) = match column_of {
            None => (DVec3::ZERO, 0.0, 0.0),
            Some(c) => match c.law {
                ColumnLaw::Ratio { t_ref, t_min } => {
                    on(COL_RATIO, true);
                    (c.g, t_ref, t_min)
                }
                ColumnLaw::Linear { v_ref, beta } => {
                    on(COL_LINEAR, true);
                    (c.g, v_ref, beta)
                }
            },
        };
        // An array the flags do not name is not read; the wall coefficients
        // stand in for it so the kernel always has an address.
        let none = &m.b_delta_coeffs;
        let (column, n) = (e.column as Label, e.n as Label);
        let blocks = force_blocks(e.n) as u32;
        let cfg = LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (FOLD_THREADS, 1, 1), shared_mem_bytes: 0 };
        // Safety: `monForce`'s arguments in order; `faces` are boundary faces
        // of this mesh, and the twelve numbers of each block lie inside the
        // row or inside `parts`.
        unsafe {
            let (into, at): (&mut DevBuf<f64>, [Label; 2]) = match &mut e.parts {
                Some(p) => (p, [0, 0]),
                None => (&mut *block, [base, column]),
            };
            gpu.stream()
                .launch_builder(kernel)
                .arg(into)
                .arg(&at[0])
                .arg(&at[1])
                .arg(&e.faces)
                .arg(&u.f)
                .arg(&u.bf)
                .arg(w.p.unwrap_or(none))
                .arg(w.rho.unwrap_or(none))
                .arg(w.mu.unwrap_or(none))
                .arg(w.nut.unwrap_or(none))
                .arg(column_of.map_or(none, |c| c.of))
                .arg(column_of.map_or(none, |c| &c.p.fr))
                .arg(column_of.map_or(none, |c| &c.p.ref_grad))
                .arg(&m.c)
                .arg(&m.b_face_cells)
                .arg(&m.b_sf)
                .arg(&m.b_cf)
                .arg(&m.b_delta_coeffs)
                .arg(&flags)
                .arg(&form.scale)
                .arg(&form.p0)
                .arg(&w.mu0)
                .arg(&form.h.x)
                .arg(&form.h.y)
                .arg(&form.h.z)
                .arg(&form.q.x)
                .arg(&form.q.y)
                .arg(&form.q.z)
                .arg(&e.about.x)
                .arg(&e.about.y)
                .arg(&e.about.z)
                .arg(&g.x)
                .arg(&g.y)
                .arg(&g.z)
                .arg(&c_ref)
                .arg(&c_slope)
                .arg(&n)
                .launch(cfg)?;
        }
        if let Some(p) = &e.parts {
            let blocks = blocks as Label;
            // Safety: `monForceFold`'s arguments in order; `p` holds twelve
            // numbers for each of `blocks`.
            unsafe {
                gpu.stream()
                    .launch_builder(fold)
                    .arg(block)
                    .arg(&base)
                    .arg(&column)
                    .arg(p)
                    .arg(&blocks)
                    .launch(cfg_for(FORCE_VALUES))?;
            }
        }
        Ok(())
    }

    /// Start the copy of the rows on the card; the block is free for the next
    /// rows at once, since the stream keeps the order.
    fn send(&mut self) -> Result<()> {
        if self.rows.is_empty() {
            return Ok(());
        }
        self.stream.memcpy_dtoh(&self.block, &mut self.host)?;
        self.copied = Some(self.stream.record_event(None)?);
        std::mem::swap(&mut self.rows, &mut self.sent);
        self.rows.clear();
        Ok(())
    }

    /// Write the rows of the last copy to the files.
    fn take(&mut self) -> Result<()> {
        if self.sent.is_empty() {
            return Ok(());
        }
        // This waits for the copy alone, which a block later is done.
        if let Some(e) = self.copied.take() {
            e.synchronize()?;
        }
        let all = self.host.as_slice()?;
        let (mut probes, mut forces) = (String::new(), String::new());
        for (k, &(t, step)) in self.sent.iter().enumerate() {
            let v = &all[k * self.width..][..self.width];
            if self.columns.iter().any(|c| due(step, c.interval)) {
                probes.push_str(&format!("{t}"));
                for (c, &x) in self.columns.iter().zip(v) {
                    push(&mut probes, due(step, c.interval).then_some(x));
                }
                probes.push('\n');
            }
            if self.forces.iter().any(|f| due(step, f.spec.interval)) {
                forces.push_str(&format!("{t}"));
                for f in &self.forces {
                    let r = f.spec.reference.as_ref();
                    let row = force_row(&v[f.column..][..FORCE_VALUES], r, self.per_density);
                    for x in row {
                        push(&mut forces, due(step, f.spec.interval).then_some(x));
                    }
                }
                forces.push('\n');
            }
        }
        self.sent.clear();
        if let Some(c) = &mut self.probes_csv {
            c.add(&probes)?;
        }
        if let Some(c) = &mut self.forces_csv {
            c.add(&forces)?;
        }
        Ok(())
    }

    /// Bring every row to the files. Waits; for where the run waits already -
    /// a field write, a checkpoint, the end.
    pub fn flush(&mut self) -> Result<()> {
        self.take()?;
        self.send()?;
        self.take()
    }
}

impl Drop for Monitor {
    /// A run that stops on an error keeps the rows it had.
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

fn head(program: &Program<'_>, what: &str) -> String {
    format!(
        "# {what} of {}, SPEC-LIT 166 ({} build)\n# frame: {}\n",
        program.name,
        if cfg!(feature = "single") { "single" } else { "f64" },
        program.frame
    )
}

fn probes_header(spec: &MonitorSpec, program: &Program<'_>, clock: &str, names: &[String]) -> String {
    let mut s = head(program, "probes");
    for p in &spec.probes {
        let how: Vec<String> = p
            .fields
            .iter()
            .map(|f| {
                let cell = program.cell_only.contains(f);
                format!("{f} {}", if cell { "the cell's value" } else { "linear" })
            })
            .collect();
        s.push_str(&format!(
            "# {}: at ({} {} {}), every {} step(s); {}\n",
            p.name,
            p.point.x,
            p.point.y,
            p.point.z,
            p.interval,
            how.join(", ")
        ));
    }
    s.push_str(clock);
    for n in names {
        s.push(',');
        s.push_str(n);
    }
    s.push('\n');
    s
}

fn forces_header(spec: &MonitorSpec, program: &Program<'_>, clock: &str, pressure: bool) -> String {
    let mut s = head(program, "forces of the fluid on the walls");
    s.push_str(if program.per_density {
        "# unit: force / density, m^4/s^2; moment / density, m^5/s^2\n"
    } else {
        "# unit: N and N m\n"
    });
    s.push_str("# F and M: the whole force and moment; friction: the part of the wall shear in them\n");
    for f in &spec.forces {
        let p = match (pressure, f.pressure) {
            (false, _) => "none, this program solves no pressure: friction only",
            (true, PressureChoice::Full) => program.full,
            (true, PressureChoice::Solved) => program.solved,
        };
        s.push_str(&format!(
            "# {}: patches {}; moment about ({} {} {}); every {} step(s); pressure: {p}\n",
            f.name,
            f.patches.join(" "),
            f.about.x,
            f.about.y,
            f.about.z,
            f.interval
        ));
        if let Some(r) = &f.reference {
            s.push_str(&format!("# {}: Cd Cl Cm with U {}, area {}, length {}", f.name, r.u, r.area, r.length));
            if program.per_density {
                s.push_str(", per density: rho is not read");
            } else {
                s.push_str(&format!(", rho {}", r.rho));
            }
            s.push_str(&format!(
                ", drag ({} {} {}), lift ({} {} {})\n",
                r.drag.x, r.drag.y, r.drag.z, r.lift.x, r.lift.y, r.lift.z
            ));
        }
    }
    s.push_str(clock);
    for f in &spec.forces {
        let more: &[&str] = if f.reference.is_some() { &["Cd", "Cl", "Cm"] } else { &[] };
        for c in FORCE_COLUMNS.iter().chain(more) {
            s.push_str(&format!(",{c}_{}", f.name));
        }
    }
    s.push('\n');
    s
}

// ==========================================================================
//  6. The averages (SPEC-LIT §166.6)
// ==========================================================================

/// The part of a step of `dt` ending at `t` that lies after `from` (166.7).
pub fn step_weight(t: f64, dt: f64, from: f64) -> f64 {
    let w = (t - from).min(dt);
    if w <= 1e-9 * dt {
        0.0
    } else if w >= dt * (1.0 - 1e-9) {
        dt
    } else {
        w
    }
}

/// The exponents (kg m s K kmol A cd) of a field by its name; a name not in
/// the list is a pure number.
fn dimensions(field: &str, kinematic: bool) -> [i32; 7] {
    match field {
        "U" => [0, 1, -1, 0, 0, 0, 0],
        "p" if kinematic => [0, 2, -2, 0, 0, 0, 0],
        "p" | "p_rgh" => [1, -1, -2, 0, 0, 0, 0],
        "T" => [0, 0, 0, 1, 0, 0, 0],
        "rho" => [1, -3, 0, 0, 0, 0, 0],
        "k" => [0, 2, -2, 0, 0, 0, 0],
        "epsilon" => [0, 2, -3, 0, 0, 0, 0],
        "omega" => [0, 0, -1, 0, 0, 0, 0],
        "nut" | "nuTilda" => [0, 2, -1, 0, 0, 0, 0],
        _ => [0; 7],
    }
}

fn dimension_text(d: [i32; 7], power: i32) -> String {
    let d: Vec<String> = d.iter().map(|e| (e * power).to_string()).collect();
    format!("[{}]", d.join(" "))
}

const AXES: [&str; 3] = ["x", "y", "z"];
const STRESSES: [&str; 6] = ["xx", "yy", "zz", "xy", "xz", "yz"];

impl Averages {
    fn new(gpu: &Gpu, k: &KernelSet, hm: &HostMesh, spec: &AverageSpec, view: &View<'_>) -> Result<Self> {
        let n = [hm.n_cells, hm.n_boundary_faces];
        let mut fields = Vec::new();
        for f in &spec.fields {
            let vector = f == "U";
            // The device fields can be longer than the mesh (ghosts), never
            // shorter.
            let have = if vector { view.u.f.len() } else { view.scalar(f).map_or(0, |s| s.f.len()) };
            if have < n[0] {
                return Err(Error::Config(format!("monitor: the field {f} holds {have} of {} cells", n[0])));
            }
            let (c, v) = if vector { (3, 6) } else { (1, 1) };
            fields.push(Averaged {
                field: f.clone(),
                vector,
                dimensions: dimensions(f, view.traction.kinematic),
                mean: [gpu.zeros(one(c * n[0]))?, gpu.zeros(one(c * n[1]))?],
                var: if spec.variance {
                    Some([gpu.zeros(one(v * n[0]))?, gpu.zeros(one(v * n[1]))?])
                } else {
                    None
                },
            });
        }
        Ok(Self {
            spec: spec.clone(),
            weight: 0.0,
            fields,
            k: [
                k.func("monMeanScalar")?,
                k.func("monVarScalar")?,
                k.func("monMeanVector")?,
                k.func("monVarVector")?,
            ],
        })
    }

    /// (166.8), (166.9) over every averaged field.
    fn step(&mut self, gpu: &Gpu, t: f64, dt: f64, view: &View<'_>) -> Result<()> {
        let w = step_weight(t, dt, self.spec.from);
        if w == 0.0 {
            return Ok(());
        }
        self.weight += w;
        let a = w / self.weight;
        let b = 1.0 - a;
        for f in &mut self.fields {
            let scalar = view.scalar(&f.field);
            for side in 0..2 {
                let parts = if f.vector { 3 } else { 1 };
                let n = [view.u.n_cells, view.u.n_boundary_faces][side];
                if n == 0 {
                    continue;
                }
                debug_assert!(f.mean[side].len() >= parts * n);
                let nl = n as Label;
                let with_var = f.var.is_some();
                let kernel = &self.k[2 * usize::from(f.vector) + usize::from(with_var)];
                let mut l = gpu.stream().launch_builder(kernel);
                l.arg(&mut f.mean[side]);
                if let Some(v) = &mut f.var {
                    l.arg(&mut v[side]);
                }
                if f.vector {
                    l.arg(if side == 0 { &view.u.f } else { &view.u.bf });
                } else {
                    let s = scalar.ok_or_else(|| {
                        Error::Config(format!("monitor: the run lost the field {} it began with", f.field))
                    })?;
                    l.arg(if side == 0 { &s.f } else { &s.bf });
                }
                l.arg(&a);
                if with_var {
                    l.arg(&b);
                }
                l.arg(&nl);
                // Safety: the arguments of the kernel `kernel` names, in
                // order, each array at least as long as the kernel's `n` asks.
                unsafe { l.launch(cfg_for(n))? };
            }
        }
        Ok(())
    }

    /// Every array of the state as `(name, which field, variance?, component)`.
    fn parts(&self) -> Vec<(String, usize, bool, usize)> {
        let mut out = Vec::new();
        for (i, f) in self.fields.iter().enumerate() {
            if f.vector {
                out.extend((0..3).map(|c| (format!("{}Mean_{}", f.field, AXES[c]), i, false, c)));
            } else {
                out.push((format!("{}Mean", f.field), i, false, 0));
            }
            if f.var.is_some() {
                if f.vector {
                    out.extend((0..6).map(|c| (format!("{}Var_{}", f.field, STRESSES[c]), i, true, c)));
                } else {
                    out.push((format!("{}Var", f.field), i, true, 0));
                }
            }
        }
        out
    }
}

/// The averages as a driver writes them.
#[derive(Debug, Default)]
pub struct AverageFields {
    pub vectors: Vec<(String, RawVectorField)>,
    pub scalars: Vec<(String, RawScalarField)>,
}

impl AverageFields {
    /// The averages, after a driver's own fields, for its writers.
    pub fn push<'a>(
        &'a self,
        foam: &mut Vec<crate::io::FoamField<'a>>,
        vis: &mut Vec<crate::io::OutputField<'a>>,
    ) {
        for (name, f) in &self.vectors {
            foam.push(crate::io::FoamField::vector(name, f));
            vis.push(crate::io::OutputField::vector(name, &f.internal));
        }
        for (name, f) in &self.scalars {
            foam.push(crate::io::FoamField::scalar(name, f));
            vis.push(crate::io::OutputField::scalar(name, &f.internal));
        }
    }
}

/// [`Monitor::averages`], empty without a monitor.
pub fn averages_of(monitor: Option<&Monitor>, gpu: &Gpu, hm: &HostMesh) -> Result<AverageFields> {
    monitor.map_or_else(|| Ok(AverageFields::default()), |m| m.averages(gpu, hm))
}

/// The names the averages are written under.
pub fn average_names(spec: Option<&MonitorSpec>) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(a) = spec.and_then(|s| s.average.as_ref()) {
        for f in &a.fields {
            out.push(format!("{f}Mean"));
            if a.variance && f == "U" {
                out.extend(STRESSES.iter().map(|s| format!("{f}Var_{s}")));
            } else if a.variance {
                out.push(format!("{f}Var"));
            }
        }
    }
    out
}

/// The patch entries of a written average: a constraint patch keeps its own
/// type, every other one is `calculated` with the averaged face values.
fn patch_entries<T: Copy>(
    hm: &HostMesh,
    b: &[T],
    set: impl Fn(&mut PatchFieldSpec, Vec<T>),
) -> std::collections::BTreeMap<String, PatchFieldSpec> {
    let mut out = std::collections::BTreeMap::new();
    for p in &hm.patches {
        let mut s = PatchFieldSpec::default();
        if matches!(p.kind, PatchKind::Generic | PatchKind::Wall) {
            s.type_name = "calculated".to_string();
            set(&mut s, b[p.start..p.start + p.size].to_vec());
        } else {
            s.type_name = p.type_name.clone();
        }
        out.insert(p.name.clone(), s);
    }
    out
}

impl Monitor {
    /// The averages on the host, for the driver's writers; empty without an
    /// `average` block. Waits, as every field write does.
    pub fn averages(&self, gpu: &Gpu, hm: &HostMesh) -> Result<AverageFields> {
        let mut out = AverageFields::default();
        let Some(a) = &self.average else { return Ok(out) };
        if a.weight == 0.0 {
            println!("    averages: none yet, they start at t = {}; written as zero", a.spec.from);
        }
        let (n, nb) = (hm.n_cells, hm.n_boundary_faces);
        for f in &a.fields {
            let (c, b) = (gpu.download(&f.mean[0])?, gpu.download(&f.mean[1])?);
            let name = format!("{}Mean", f.field);
            let round = |v: &[f64]| v.iter().map(|&x| x as Scalar).collect::<Vec<Scalar>>();
            if f.vector {
                let zip = |v: &[f64], n: usize| -> Vec<Vec3> {
                    (0..n)
                        .map(|i| Vec3::new(v[i] as Scalar, v[n + i] as Scalar, v[2 * n + i] as Scalar))
                        .collect()
                };
                let raw = RawVectorField {
                    name: name.clone(),
                    dimensions: dimension_text(f.dimensions, 1),
                    internal: zip(&c, n),
                    boundary: patch_entries(hm, &zip(&b, nb), |s, v| s.value_v = v),
                    ..Default::default()
                };
                out.vectors.push((name, raw));
            } else {
                let raw_name = name.clone();
                out.scalars.push((raw_name, scalar_field(
                    hm,
                    name,
                    dimension_text(f.dimensions, 1),
                    &round(&c[..n]),
                    &round(&b[..nb]),
                )));
            }
            if let Some(v) = &f.var {
                let (c, b) = (gpu.download(&v[0])?, gpu.download(&v[1])?);
                let names: Vec<String> = if f.vector {
                    STRESSES.iter().map(|s| format!("{}Var_{s}", f.field)).collect()
                } else {
                    vec![format!("{}Var", f.field)]
                };
                for (k, name) in names.into_iter().enumerate() {
                    let raw = scalar_field(
                        hm,
                        name.clone(),
                        dimension_text(f.dimensions, 2),
                        &round(&c[k * n..][..n]),
                        &round(&b[k * nb..][..nb]),
                    );
                    out.scalars.push((name, raw));
                }
            }
        }
        Ok(out)
    }

    /// What a checkpoint carries: the count of steps, and the averages in f64
    /// with their weight (§166.6). Brings the rows to the files too, so a run
    /// that starts from it finds them.
    pub fn restart_fields(&mut self, gpu: &Gpu, hm: &HostMesh) -> Result<Vec<RestartField>> {
        self.flush()?;
        let (n, nb) = (hm.n_cells, hm.n_boundary_faces);
        let a = self.average.as_ref();
        let state = [
            self.steps as f64,
            a.map_or(0.0, |a| a.weight),
            a.map_or(0.0, |a| a.spec.from),
        ];
        // A few numbers in a cell field, over into the faces on a tiny mesh.
        let mut internal = state.to_vec();
        internal.resize(internal.len().max(n + nb), 0.0);
        let boundary = internal[n..][..nb].to_vec();
        internal.truncate(n);
        let field = |name: String, internal: Vec<f64>, boundary: Vec<f64>| RestartField {
            name,
            kind: FieldKind::CellScalar,
            internal,
            boundary,
        };
        let mut out = vec![field(STATE.to_string(), internal, boundary)];
        let Some(a) = a else { return Ok(out) };
        // One array of the state is several fields: brought in once.
        let mut held: Option<((usize, bool), [Vec<f64>; 2])> = None;
        for (name, i, var, c) in a.parts() {
            if held.as_ref().is_none_or(|(key, _)| *key != (i, var)) {
                let f = &a.fields[i];
                let from = if var { f.var.as_ref().unwrap_or(&f.mean) } else { &f.mean };
                held = Some(((i, var), [gpu.download(&from[0])?, gpu.download(&from[1])?]));
            }
            if let Some((_, [cells, faces])) = &held {
                out.push(field(
                    format!("average {name}"),
                    cells[c * n..][..n].to_vec(),
                    faces[c * nb..][..nb].to_vec(),
                ));
            }
        }
        Ok(out)
    }

    fn restore(&mut self, gpu: &Gpu, rd: &RestartData) -> Result<()> {
        let find = |name: &str| rd.fields.iter().find(|f| f.name == name);
        let Some(state) = find(STATE) else {
            if self.average.is_some() {
                println!("averages: the checkpoint carries none; they start anew (SPEC-LIT §166.6)");
            }
            return Ok(());
        };
        let mut v = state.internal.iter().chain(&state.boundary).copied();
        let mut next = || v.next().unwrap_or(0.0);
        let (steps, weight, from) = (next(), next(), next());
        self.steps = steps as u64;
        let Some(a) = &mut self.average else { return Ok(()) };
        let parts = a.parts();
        let found: Vec<&RestartField> =
            parts.iter().filter_map(|(name, ..)| find(&format!("average {name}"))).collect();
        if found.len() != parts.len() || from != a.spec.from {
            println!(
                "averages: the checkpoint's are of other fields or from another time; they start anew \
                 (SPEC-LIT §166.6)"
            );
            return Ok(());
        }
        a.weight = weight;
        for (i, f) in a.fields.iter_mut().enumerate() {
            for var in [false, true] {
                let to = if var {
                    match &mut f.var {
                        Some(v) => v,
                        None => continue,
                    }
                } else {
                    &mut f.mean
                };
                let of = || parts.iter().zip(&found).filter(|(p, _)| p.1 == i && p.2 == var);
                let cells: Vec<f64> = of().flat_map(|(_, r)| r.internal.iter().copied()).collect();
                let faces: Vec<f64> = of().flat_map(|(_, r)| r.boundary.iter().copied()).collect();
                gpu.write(&mut to[0], &cells)?;
                if !faces.is_empty() {
                    gpu.write(&mut to[1], &faces)?;
                }
            }
        }
        println!("averages: continued over {} s so far (SPEC-LIT §166.6)", a.weight);
        Ok(())
    }
}

fn scalar_field(hm: &HostMesh, name: String, dimensions: String, c: &[Scalar], b: &[Scalar]) -> RawScalarField {
    RawScalarField {
        name,
        dimensions,
        internal: c.to_vec(),
        boundary: patch_entries(hm, b, |s, v| s.value = v),
        ..Default::default()
    }
}

/// The three blocks a driver reads: the case's own, or the `-monitor` file's.
/// Both given are refused; `file` alone serves the drivers that read a case
/// as dictionaries.
pub fn spec_from(
    case: Option<&crate::io::case_json::JsonOutput>,
    file: Option<&Path>,
) -> Result<Option<MonitorSpec>> {
    let own = match case {
        Some(o) => MonitorSpec::from_json(o.probes.as_deref(), o.forces.as_deref(), o.average.as_ref())?,
        None => None,
    };
    let Some(path) = file else { return Ok(own) };
    if own.is_some() {
        return Err(Error::Refused(
            "-monitor: the case names output.probes, output.forces or output.average itself; give them \
             in one place (SPEC-LIT §166.1)"
                .to_string(),
        ));
    }
    let j: crate::io::case_json::JsonMonitor = crate::io::case_json::parse_jsonc_file(path)?;
    MonitorSpec::from_json(j.probes.as_deref(), j.forces.as_deref(), j.average.as_ref())
}

// ==========================================================================
//  7. The programs on a frozen velocity (§166.1's third row)
// ==========================================================================

impl Program<'_> {
    /// `ofgpu-sa`, `ofgpu-k-epsilon` and `ofgpu-k-omega`: iterations, a
    /// friction per density, no pressure.
    pub fn frozen_flow(name: &'static str, out: Option<PathBuf>) -> Self {
        Self {
            name,
            steady: true,
            moving_mesh: false,
            frame: "the case's axes, fixed",
            per_density: true,
            full: "",
            solved: "",
            cell_only: Vec::new(),
            out,
        }
    }
}

impl<'a> View<'a> {
    /// The state of a program that carries turbulence on a frozen velocity.
    pub fn frozen_flow(
        u: &'a GpuVectorField,
        scalars: Vec<(&'a str, &'a GpuScalarField)>,
        nu: Scalar,
        nut: &'a GpuScalarField,
    ) -> Self {
        Self {
            u,
            scalars,
            traction: Traction {
                p: None,
                full: PressureForm::plain(),
                solved: PressureForm::plain(),
                column: None,
                rho: None,
                mu: None,
                #[allow(clippy::useless_conversion)]
                mu0: f64::from(nu),
                kinematic: true,
                nut: Some(&nut.bf),
            },
        }
    }
}
