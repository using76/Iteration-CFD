// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The fvDOM rows solved by an ordered sweep (SPD-02, SPEC-LIT 136.10):
//! `radiation.solver sweep`.
//!
//! In the order in which a direction's ray meets the cells the matrix of
//! (136.3) is triangular, so one pass through the cells solves it. The rows,
//! the boundary table, the lag of reflecting walls, of mirrors and of the
//! in-scattering sum, and the stop on `change` are those of
//! [`super::dom::DomSolve`], which iterates on each direction instead.
//!
//! * A Cartesian box ([`crate::cartesian_mg::recognise`]) is swept by tiles of
//!   cells along x, all tiles of a plane `i + j + k` and all directions in one
//!   launch, each octant from its own corner.
//! * Any other mesh is swept by the levels of [`super::sweep_order`]. The
//!   weakest face of a cycle, and a cyclic patch, carry what they carried in
//!   the sweep before.
//!
//! Where no intensity of the sweep before enters a row (black walls, no
//! mirror, no scattering, nothing lagged) the first sweep is the answer, and
//! nothing is read back.
//!
//! Provenance: ORIGINAL - the launches and the storage, over K. R. Koch, R. S.
//! Baker, R. E. Alcouffe, Trans. Am. Nucl. Soc. 65 (1992) 198, R. S. Baker,
//! K. R. Koch, Nucl. Sci. Eng. 128 (1998) 312 and S. D. Pautz, Nucl. Sci. Eng.
//! 140 (2002) 111. No GPL-licensed source was consulted.

use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};

use super::dom::{
    DomControls, DomMedium, DomPatch, DomReport, DomRows, DomSolve, DEFAULT_MAX_SWEEPS, DEFAULT_SWEEP_TOL, KIND_CYCLIC,
    KIND_NONE, KIND_SYMMETRY, KIND_WALL,
};
use super::dom_quad::Quadrature;
use super::sweep_order::Orders;
use crate::cartesian_mg::{recognise, CartesianBox};
use crate::device::{cfg_for, DevBuf, Gpu, KernelSet, BLOCK};
use crate::error::{Error, Result};
use crate::field::GpuScalarField;
use crate::mesh::{GpuMesh, HostMesh};
use crate::radiation::SIGMA_SB;
use crate::{Acc, Label, Scalar, Vec3};

/// Cells and directions of a level that one block of [`FUSED_THREADS`] solves
/// together with the levels next to it.
const FUSED: usize = 1024;
const FUSED_THREADS: u32 = 512;

/// The controls of one [`DomSweep`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepControls {
    /// The stop on `change` (SPEC-LIT 136.7).
    pub tol: f64,
    /// The most sweeps of one solve.
    pub max_sweeps: usize,
    /// Directions whose intensities the card holds at a time; `None` holds all
    /// that fit in half of the memory that is free.
    pub at_once: Option<usize>,
    /// Directions [`DomSweep::step`] sweeps; the others keep their value.
    pub per_step: Option<usize>,
}

impl Default for SweepControls {
    fn default() -> Self {
        Self { tol: DEFAULT_SWEEP_TOL, max_sweeps: DEFAULT_MAX_SWEEPS, at_once: None, per_step: None }
    }
}

/// What a [`DomSweep`] found when it was made.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepPlan {
    /// The mesh is a Cartesian box.
    pub cartesian: bool,
    /// The first sweep is the answer.
    pub exact: bool,
    pub directions: usize,
    /// Directions held at a time.
    pub at_once: usize,
    /// Faces that lag, over all directions, and the directions that have one.
    pub lagged: usize,
    pub lagging: usize,
    /// Launches of one sweep that solve cells.
    pub launches: usize,
    /// Bytes a direction held on the card takes, and those of its order.
    pub direction_bytes: usize,
    pub order_bytes: usize,
}

impl std::fmt::Display for SweepPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mb = |b: usize| b as f64 / 1e6;
        write!(
            f,
            "sweep over {} in {} launches, {} directions ({} at a time, {:.1} MB each with {:.1} MB of order), ",
            if self.cartesian { "a Cartesian box" } else { "the cells' levels" },
            self.launches,
            self.directions,
            self.at_once,
            mb(self.direction_bytes),
            mb(self.order_bytes),
        )?;
        if self.lagged > 0 {
            write!(f, "{} faces lag a sweep in {} directions, ", self.lagged, self.lagging)?;
        }
        f.write_str(if self.exact { "one sweep is the answer" } else { "swept until G stands" })
    }
}

struct Kernels {
    /// `domBoundaryIntensity`, whose walls and open sides these are too.
    boundary: CudaFunction,
    seen: CudaFunction,
    source: CudaFunction,
    tiles: CudaFunction,
    level: CudaFunction,
    levels: CudaFunction,
    lag: CudaFunction,
    faces: CudaFunction,
    cells: CudaFunction,
    round_faces: CudaFunction,
}

/// The box in its own order, and the length of its tiles.
struct Tiles {
    n: [usize; 3],
    len: usize,
    v: DevBuf<Scalar>,
    s: DevBuf<Vec3>,
    outer_of: DevBuf<Label>,
}

/// Consecutive levels of one launch.
struct Step {
    from: usize,
    to: usize,
    items: usize,
}

/// A set of directions swept together.
struct Pass {
    n: usize,
    base: usize,
    dirs: DevBuf<Label>,
    /// `[levels][n]` and `[levels][n + 1]`: where a direction's cells of a
    /// level start, and how many cells the directions before it have there.
    at: DevBuf<i64>,
    before: DevBuf<Label>,
    steps: Vec<Step>,
    /// Its part of the lagged intensities.
    lag: std::ops::Range<usize>,
}

/// The solve: [`super::dom::DomSolve`]'s answer without its iterations.
pub struct DomSweep {
    k: Kernels,
    medium: DomMedium,
    weight: Scalar,
    ctrl: SweepControls,
    plan: SweepPlan,
    n: usize,
    n_if: usize,
    n_bf: usize,
    n_dirs: usize,
    n_seen: usize,
    /// Directions `inten` has room for.
    stored: usize,

    omega: DevBuf<Vec3>,
    w: DevBuf<Scalar>,
    cond_kind: DevBuf<Label>,
    eps: DevBuf<Scalar>,
    tw: DevBuf<Scalar>,
    fixed: DevBuf<Label>,
    sym_axis: DevBuf<Label>,
    /// `[n_bf]` a mirror's or a cyclic face's place in `seen`, else -1.
    seen_of: DevBuf<Label>,
    seen_from: DevBuf<Label>,
    seen_axis: DevBuf<Label>,
    /// `[n_seen][n_dirs]` what those faces see in this sweep, and leave.
    seen: DevBuf<Scalar>,
    left: DevBuf<Scalar>,
    refl: DevBuf<Scalar>,
    ib: DevBuf<Scalar>,

    /// `[n]` a cell's place in the sweep's own order.
    place: DevBuf<Label>,
    tiles: Option<Tiles>,
    cells: DevBuf<Label>,
    /// The groups that together are every direction.
    all: Vec<Pass>,
    /// The parts [`Self::step`] sweeps in turn, and which is next.
    parts: Vec<Pass>,
    next: usize,
    lag: DevBuf<Scalar>,
    lag_cell: DevBuf<Label>,
    lag_dir: DevBuf<Label>,

    inten: DevBuf<Scalar>,
    em: DevBuf<Scalar>,
    qs: DevBuf<Vec3>,
    acc: DevBuf<Acc>,
    wf_acc: DevBuf<Acc>,
    most: DevBuf<u64>,
    g: DevBuf<Scalar>,
    q: DevBuf<Vec3>,
    wall_flux: DevBuf<Scalar>,
}

impl Tiles {
    /// The box's area vectors, each towards the upper side; those of an
    /// `empty` side are nothing.
    fn new(gpu: &Gpu, hm: &HostMesh, b: &CartesianBox, kinds: &[Label], omega: &[[Scalar; 3]]) -> Result<Self> {
        let [nx, ny, nz] = b.n;
        let n = hm.n_cells;
        let none = Vec3::new(0.0, 0.0, 0.0);
        let mut s = vec![none; (nx + 1) * ny * nz + nx * (ny + 1) * nz + nx * ny * (nz + 1)];
        let mut off = 0.0f64;
        let mut turn = |v: &Vec3, a: usize| {
            let c = [f64::from(v.x), f64::from(v.y), f64::from(v.z)];
            off = off.max((c[(a + 1) % 3].abs() + c[(a + 2) % 3].abs()) / c[a].abs());
            if c[a] < 0.0 { Vec3::new(-v.x, -v.y, -v.z) } else { *v }
        };
        let first = [0, (nx + 1) * ny * nz, (nx + 1) * ny * nz + nx * (ny + 1) * nz];
        let mut side = 0;
        for a in 0..3 {
            let mut d = [nx, ny, nz];
            d[a] += 1;
            let at = |c: [usize; 3]| first[a] + c[0] + d[0] * (c[1] + d[1] * c[2]);
            for t in 0..n {
                let f = b.face_of[a * n + t];
                if f >= 0 {
                    let mut c = [t % nx, (t / nx) % ny, t / (nx * ny)];
                    c[a] += 1;
                    s[at(c)] = turn(&hm.sf[f as usize], a);
                }
            }
            let (o, w) = ((a + 1) % 3, (a + 2) % 3);
            for up in [0, b.n[a]] {
                for iw in 0..b.n[w] {
                    for io in 0..b.n[o] {
                        let bf = b.outer_of[side] as usize;
                        side += 1;
                        let mut c = [0; 3];
                        (c[a], c[o], c[w]) = (up, io, iw);
                        if kinds[bf] != KIND_NONE {
                            s[at(c)] = turn(&hm.b_sf[bf], a);
                        }
                    }
                }
            }
        }
        // Every ray crosses every face to the side its octant says.
        let least = omega.iter().flatten().fold(f64::INFINITY, |m, o| m.min(f64::from(*o).abs()));
        if off * 1.01 >= least {
            return Err(Error::Mesh(format!(
                "a face of the box leans by {off:.3e} and a direction's least cosine is {least:.3e}: its order is not \
                 the box's (SPEC-LIT 136.10)"
            )));
        }
        let v: Vec<Scalar> = b.cell_of.iter().map(|c| hm.v[*c as usize]).collect();
        // A tile's launch costs about as much as four cells of a thread, and
        // its length is what the two together are least at.
        let across = (ny + nz - 2) as f64;
        let len = if across == 0.0 { nx } else { ((4.0 * nx as f64 / across).sqrt().round() as usize).clamp(1, nx) };
        Ok(Self { n: b.n, len, v: gpu.upload(&v)?, s: gpu.upload(&s)?, outer_of: gpu.upload(&b.outer_of)? })
    }

    fn waves(&self) -> usize {
        self.n[0].div_ceil(self.len) + self.n[1] + self.n[2] - 2
    }
}

impl Pass {
    fn new(gpu: &Gpu, dirs: &[usize], base: usize, orders: Option<&Orders>, n_cells: usize, lag: &[Label]) -> Result<Self> {
        let n = dirs.len();
        let (mut at, mut before, mut steps) = (vec![0i64], vec![0 as Label], Vec::<Step>::new());
        if let Some(o) = orders {
            let levels = dirs.iter().map(|l| o.orders[o.of[*l].0].levels()).max().unwrap_or(0);
            (at, before) = (Vec::with_capacity(levels * n), Vec::with_capacity(levels * (n + 1)));
            for s in 0..levels {
                let mut items = 0;
                for l in dirs {
                    let (i, turned) = o.of[*l];
                    let order = &o.orders[i];
                    before.push(items as Label);
                    if s >= order.levels() {
                        at.push(0);
                        continue;
                    }
                    let level = if turned { order.levels() - 1 - s } else { s };
                    at.push((i * n_cells + order.start[level]) as i64);
                    items += order.start[level + 1] - order.start[level];
                }
                before.push(crate::solver::to_label(items)?);
                match steps.last_mut() {
                    Some(p) if p.items <= FUSED && items <= FUSED => {
                        p.to = s + 1;
                        p.items = p.items.max(items);
                    }
                    _ => steps.push(Step { from: s, to: s + 1, items }),
                }
            }
        }
        let of = |l: &Label| dirs.contains(&(*l as usize));
        let from = lag.iter().position(of).unwrap_or(0);
        let lag = from..from + lag[from..].iter().take_while(|l| of(l)).count();
        let dirs: Vec<Label> = dirs.iter().map(|l| *l as Label).collect();
        Ok(Self { n, base, dirs: gpu.upload(&dirs)?, at: gpu.upload(&at)?, before: gpu.upload(&before)?, steps, lag })
    }
}

impl DomSweep {
    /// The sweep of `medium` over `hm`/`m` in the directions of `quad`, with
    /// the conditions and the refusals of [`DomRows::new`]; only a cyclic pair,
    /// which that refuses, is taken here.
    pub fn new(
        gpu: &Gpu,
        hm: &HostMesh,
        m: &GpuMesh,
        medium: &DomMedium,
        quad: &Quadrature,
        patches: &[DomPatch],
        ctrl: SweepControls,
    ) -> Result<Self> {
        medium.check()?;
        let refused = |what: String| Err(Error::Config(format!("DomSweep: {what} (SPEC-LIT 136.10)")));
        if !ctrl.tol.is_finite() || ctrl.tol <= 0.0 {
            return refused(format!("the tolerance {} on change is refused; it must be finite and positive", ctrl.tol));
        }
        if ctrl.max_sweeps == 0 {
            return refused("a solve of 0 sweeps is refused".into());
        }
        let n_dirs = quad.len();
        if ctrl.at_once == Some(0) || ctrl.per_step.is_some_and(|p| p == 0 || p > n_dirs) {
            return refused(format!(
                "directionsPerStep {:?} and at_once {:?} are refused: a part of the {n_dirs} directions is 1 to {n_dirs} of them",
                ctrl.per_step, ctrl.at_once
            ));
        }
        let (n, n_bf) = (hm.n_cells, hm.n_boundary_faces);
        DomRows::check_mesh(m, n, hm.n_internal_faces, n_bf, "DomSweep")?;
        let (kind, eps, tw, fixed, axis) = DomRows::face_conditions(hm, patches, true)?;
        let omega: Vec<[Scalar; 3]> = quad.dirs().iter().map(|d| d.map(|v| v as Scalar)).collect();
        let weight: Vec<Scalar> = quad.weights().iter().map(|w| *w as Scalar).collect();

        // The faces that see an intensity of the sweep before.
        let mut seen_of = vec![-1 as Label; n_bf];
        let seeing: Vec<usize> = (0..n_bf).filter(|f| [KIND_SYMMETRY, KIND_CYCLIC].contains(&kind[*f])).collect();
        for (s, f) in seeing.iter().enumerate() {
            seen_of[*f] = s as Label;
        }
        let from: Vec<Label> =
            seeing.iter().map(|f| if kind[*f] == KIND_CYCLIC { seen_of[hm.b_nbr_face[*f] as usize] } else { seen_of[*f] }).collect();
        let mirror: Vec<Label> = seeing.iter().map(|f| if kind[*f] == KIND_CYCLIC { -1 } else { axis[*f] }).collect();

        // The order.
        let found = recognise(hm).ok();
        let tiles = found.as_ref().map(|b| Tiles::new(gpu, hm, b, &kind, &omega)).transpose()?;
        let orders = if tiles.is_none() { Some(Orders::new(hm, quad, &omega)?) } else { None };
        let place: Vec<Label> = match &found {
            Some(b) => {
                let mut p = vec![0; n];
                b.cell_of.iter().enumerate().for_each(|(t, c)| p[*c as usize] = t as Label);
                p
            }
            None => (0..n as Label).collect(),
        };
        let cells: Vec<Label> = orders.iter().flat_map(|o| o.orders.iter().flat_map(|o| o.cells.iter().copied())).collect();
        let (mut lag_cell, mut lag_dir, mut lagged, mut lagging) = (Vec::new(), Vec::new(), 0, 0);
        for (l, (i, _)) in orders.iter().flat_map(|o| o.of.iter().enumerate()) {
            let faces = &orders.as_ref().expect("it is being read").orders[*i].lagged;
            lagged += faces.len();
            lagging += usize::from(!faces.is_empty());
            let mut behind: Vec<Label> = faces
                .iter()
                .map(|f| if super::sweep_order::flux(omega[l], &hm.sf[*f]) > 0.0 { hm.owner[*f] } else { hm.neighbour[*f] })
                .collect();
            behind.sort_unstable();
            behind.dedup();
            lag_dir.extend(behind.iter().map(|_| l as Label));
            lag_cell.extend(behind);
        }

        // How many directions the card holds.
        let direction_bytes = n * std::mem::size_of::<Scalar>();
        let stored = match (ctrl.at_once, ctrl.per_step) {
            (None, Some(_)) => n_dirs,
            (Some(d), _) => d.min(n_dirs),
            _ => (gpu.mem_info()?.0 / 2 / direction_bytes.max(1)).clamp(1, n_dirs),
        };
        if ctrl.per_step.is_some() && stored < n_dirs {
            return refused(format!("directionsPerStep holds all {n_dirs} directions on the card, and only {stored} may be held"));
        }
        let dirs: Vec<usize> = (0..n_dirs).collect();
        let all = dirs
            .chunks(stored)
            .map(|d| Pass::new(gpu, d, d[0], orders.as_ref(), n, &lag_dir))
            .collect::<Result<Vec<_>>>()?;
        // Every k-th direction, so that a part looks every way.
        let k = ctrl.per_step.map_or(0, |p| n_dirs.div_ceil(p));
        let parts = (0..k)
            .map(|i| Pass::new(gpu, &(i..n_dirs).step_by(k).collect::<Vec<_>>(), 0, orders.as_ref(), n, &[]))
            .collect::<Result<Vec<_>>>()?;

        let black = (0..n_bf).all(|f| kind[f] != KIND_WALL || eps[f] == 1.0);
        let plan = SweepPlan {
            cartesian: tiles.is_some(),
            exact: black && seeing.is_empty() && medium.sigma_s == 0.0 && lagged == 0,
            directions: n_dirs,
            at_once: stored,
            lagged,
            lagging,
            launches: all.iter().map(|p| tiles.as_ref().map_or(p.steps.len(), Tiles::waves)).sum(),
            direction_bytes,
            order_bytes: cells.len() * std::mem::size_of::<Label>() / n_dirs,
        };
        let some = |v: Vec<Label>| if v.is_empty() { vec![0] } else { v };
        let n_seen = seeing.len();
        let set = KernelSet::new(gpu, crate::kernels::RADIATION)?;
        let f = |name: &str| set.func(name);
        Ok(Self {
            k: Kernels {
                boundary: f("domBoundaryIntensity")?,
                seen: f("swpSeen")?,
                source: f("swpSource")?,
                tiles: f("swpBox")?,
                level: f("swpLevel")?,
                levels: f("swpLevels")?,
                lag: f("swpLag")?,
                faces: f("swpFaces")?,
                cells: f("swpCells")?,
                round_faces: f("domRoundFaces")?,
            },
            medium: *medium,
            weight: 1.0,
            ctrl,
            plan,
            n,
            n_if: hm.n_internal_faces,
            n_bf,
            n_dirs,
            n_seen,
            stored,
            omega: gpu.upload(&omega.iter().map(|o| Vec3::new(o[0], o[1], o[2])).collect::<Vec<_>>())?,
            w: gpu.upload(&weight)?,
            cond_kind: gpu.upload(&kind)?,
            eps: gpu.upload(&eps)?,
            tw: gpu.upload(&tw)?,
            fixed: gpu.upload(&fixed)?,
            sym_axis: gpu.upload(&axis)?,
            seen_of: gpu.upload(&seen_of)?,
            seen_from: gpu.upload(&some(from))?,
            seen_axis: gpu.upload(&some(mirror))?,
            seen: gpu.zeros((n_seen * n_dirs).max(1))?,
            left: gpu.zeros((n_seen * n_dirs).max(1))?,
            refl: gpu.zeros(n_bf)?,
            ib: gpu.zeros(n_bf)?,
            place: gpu.upload(&place)?,
            tiles,
            cells: gpu.upload(&some(cells))?,
            all,
            parts,
            next: 0,
            lag: gpu.zeros(lag_cell.len().max(1))?,
            lag_cell: gpu.upload(&some(lag_cell))?,
            lag_dir: gpu.upload(&some(lag_dir))?,
            inten: gpu.zeros(n * stored)?,
            em: gpu.zeros(n)?,
            qs: gpu.zeros(if medium.sigma_s * medium.a1 != 0.0 { n } else { 1 })?,
            acc: gpu.zeros(if stored < n_dirs { 4 * n } else { 1 })?,
            wf_acc: gpu.zeros(n_bf)?,
            most: gpu.zeros(2)?,
            g: gpu.zeros(n)?,
            q: gpu.zeros(n)?,
            wall_flux: gpu.zeros(n_bf)?,
        })
    }

    /// One sweep over every direction: what is seen and scattered in, from the
    /// sweep before; the cells, in order; the sums of (136.4). Launches only,
    /// so it captures (SPEC-LIT 81). `from_zero`: `change` is against `G = 0`.
    pub fn sweep(&mut self, gpu: &Gpu, m: &GpuMesh, t: &GpuScalarField, from_zero: bool) -> Result<()> {
        self.check(m)?;
        self.before(gpu, m, t)?;
        let groups = std::mem::take(&mut self.all);
        let out = groups.iter().enumerate().try_for_each(|(i, p)| {
            if groups.len() > 1 {
                self.keep(gpu, p, false)?;
            }
            self.pass(gpu, m, p)?;
            if groups.len() > 1 {
                self.keep(gpu, p, true)?;
            }
            self.sum(gpu, m, p, i == 0, i + 1 == groups.len(), from_zero)
        });
        self.all = groups;
        out
    }

    /// Sweep until `change` is below the tolerance or the sweeps are spent
    /// (SPEC-LIT 136.7); the first sweep alone where it is the answer. The
    /// first sweep's change against `G = 0` is 1 and is not asked for.
    pub fn solve(&mut self, gpu: &Gpu, m: &GpuMesh, t: &GpuScalarField) -> Result<DomReport> {
        gpu.refuse_during_capture("the read of change in DomSweep::solve")?;
        self.next = 0;
        let mut report = DomReport { sweeps: 0, change: 1.0, converged: false, unconverged_solves: 0 };
        while report.sweeps < self.ctrl.max_sweeps {
            self.sweep(gpu, m, t, report.sweeps == 0)?;
            report.sweeps += 1;
            if self.plan.exact {
                return Ok(DomReport { change: 0.0, converged: true, ..report });
            }
            if report.sweeps == 1 && self.ctrl.max_sweeps > 1 && self.ctrl.tol < 1.0 {
                continue;
            }
            let v = gpu.download(&self.most)?;
            let (change, most) = (f64::from_bits(v[0]), f64::from_bits(v[1]));
            report.change = if change == 0.0 && most == 0.0 { 0.0 } else { change / most };
            if report.change < self.ctrl.tol {
                return Ok(DomReport { converged: true, ..report });
            }
        }
        eprintln!(
            "DomSweep: the sweep cap was reached - {} sweeps, change {:e} against tol {:e} (SPEC-LIT 136.7)",
            report.sweeps, report.change, self.ctrl.tol
        );
        Ok(report)
    }

    /// One sweep over the next part of the directions, the others left as
    /// they are, then the sums over all of them. Launches only.
    pub fn step(&mut self, gpu: &Gpu, m: &GpuMesh, t: &GpuScalarField) -> Result<()> {
        if self.parts.is_empty() {
            return Err(Error::Config("DomSweep::step: per_step was not given (SPEC-LIT 136.10)".into()));
        }
        self.check(m)?;
        self.before(gpu, m, t)?;
        let parts = std::mem::take(&mut self.parts);
        let out = self.pass(gpu, m, &parts[self.next]);
        self.next = (self.next + 1) % parts.len();
        self.parts = parts;
        out?;
        let all = std::mem::take(&mut self.all);
        let out = self.sum(gpu, m, &all[0], true, true, false);
        self.all = all;
        out
    }

    fn check(&self, m: &GpuMesh) -> Result<()> {
        DomRows::check_mesh(m, self.n, self.n_if, self.n_bf, "DomSweep")
    }

    fn scatters_forward(&self) -> bool {
        self.medium.sigma_s * self.medium.a1 != 0.0
    }

    fn before(&mut self, gpu: &Gpu, m: &GpuMesh, t: &GpuScalarField) -> Result<()> {
        let (nl, nbl, sl, dl) = (self.n as Label, self.n_bf as Label, self.n_seen as Label, self.n_dirs as Label);
        let sigma = SIGMA_SB * self.weight;
        let pi = std::f64::consts::PI as Scalar;
        let kappa = self.medium.kappa as Scalar;
        let part = self.medium.sigma_s / (4.0 * std::f64::consts::PI);
        let (c0, c1) = (part as Scalar, (part * self.medium.a1) as Scalar);
        // SAFETY: every buffer is as long as the count its kernel checks. The
        // three intensities a mirror would read in domBoundaryIntensity are G
        // in its place, [n_cells] too, and what it makes of them is not read.
        unsafe {
            if self.n_bf > 0 {
                gpu.stream()
                    .launch_builder(&self.k.boundary)
                    .arg(&mut self.ib)
                    .arg(&self.refl)
                    .arg(&self.cond_kind)
                    .arg(&self.eps)
                    .arg(&self.tw)
                    .arg(&self.fixed)
                    .arg(&t.bf)
                    .arg(&self.sym_axis)
                    .arg(&self.g)
                    .arg(&self.g)
                    .arg(&self.g)
                    .arg(&m.b_face_cells)
                    .arg(&m.b_mag_sf)
                    .arg(&sigma)
                    .arg(&pi)
                    .arg(&nbl)
                    .launch(cfg_for(self.n_bf))?;
            }
            if self.n_seen > 0 {
                gpu.stream()
                    .launch_builder(&self.k.seen)
                    .arg(&mut self.seen)
                    .arg(&self.left)
                    .arg(&self.seen_from)
                    .arg(&self.seen_axis)
                    .arg(&sl)
                    .arg(&dl)
                    .launch(cfg_for(self.n_seen * self.n_dirs))?;
            }
            if self.n > 0 {
                gpu.stream()
                    .launch_builder(&self.k.source)
                    .arg(&mut self.em)
                    .arg(&mut self.qs)
                    .arg(&t.f)
                    .arg(&self.g)
                    .arg(&self.q)
                    .arg(&m.v)
                    .arg(&self.place)
                    .arg(&kappa)
                    .arg(&sigma)
                    .arg(&pi)
                    .arg(&c0)
                    .arg(&c1)
                    .arg(&nl)
                    .launch(cfg_for(self.n))?;
            }
        }
        gpu.fill_zero(&mut self.refl)?;
        gpu.fill_zero(&mut self.wf_acc)?;
        gpu.fill_zero(&mut self.most)
    }

    /// The cells of one set of directions.
    fn pass(&mut self, gpu: &Gpu, m: &GpuMesh, p: &Pass) -> Result<()> {
        let beta = (self.medium.kappa + self.medium.sigma_s) as Scalar;
        let aniso = Label::from(self.scatters_forward());
        let (nd, n_dirs, stored, base) = (p.n as Label, self.n_dirs as Label, self.stored as Label, p.base as Label);
        if let Some(x) = &self.tiles {
            let ([nx, ny, nz], nb) = (x.n, x.n[0].div_ceil(x.len));
            let (nxl, nyl, nzl, len) = (nx as Label, ny as Label, nz as Label, x.len as Label);
            for wave in 0..x.waves() {
                // The tiles of the plane: ib + jj + kk = wave.
                let (b0, b1) = (wave.saturating_sub(ny + nz - 2), wave.min(nb - 1));
                let (j0, j1) = (wave.saturating_sub(b1 + nz - 1), (wave - b0).min(ny - 1));
                let (nib, njj) = (b1 + 1 - b0, j1 + 1 - j0);
                let (b0, nibl, j0, njl, wl) = (b0 as Label, nib as Label, j0 as Label, njj as Label, wave as Label);
                // SAFETY: the kernel leaves out what lies off the box.
                unsafe {
                    gpu.stream()
                        .launch_builder(&self.k.tiles)
                        .arg(&mut self.inten)
                        .arg(&self.em)
                        .arg(&self.qs)
                        .arg(&x.v)
                        .arg(&x.s)
                        .arg(&x.outer_of)
                        .arg(&self.ib)
                        .arg(&self.seen_of)
                        .arg(&self.seen)
                        .arg(&self.omega)
                        .arg(&p.dirs)
                        .arg(&beta)
                        .arg(&aniso)
                        .arg(&nxl)
                        .arg(&nyl)
                        .arg(&nzl)
                        .arg(&len)
                        .arg(&b0)
                        .arg(&nibl)
                        .arg(&j0)
                        .arg(&njl)
                        .arg(&wl)
                        .arg(&nd)
                        .arg(&n_dirs)
                        .arg(&stored)
                        .arg(&base)
                        .launch(cfg_for(p.n * nib * njj))?;
                }
            }
            return Ok(());
        }
        for s in &p.steps {
            let (from, to) = (s.from as Label, s.to as Label);
            let fused = s.items <= FUSED;
            let shape = if fused {
                LaunchConfig { grid_dim: (1, 1, 1), block_dim: (FUSED_THREADS, 1, 1), shared_mem_bytes: 0 }
            } else {
                LaunchConfig { grid_dim: (s.items.div_ceil(BLOCK as usize) as u32, 1, 1), ..cfg_for(1) }
            };
            // SAFETY: the tables of the pass hold every level the step names.
            unsafe {
                gpu.stream()
                    .launch_builder(if fused { &self.k.levels } else { &self.k.level })
                    .arg(&mut self.inten)
                    .arg(&self.em)
                    .arg(&self.qs)
                    .arg(&self.ib)
                    .arg(&self.seen_of)
                    .arg(&self.seen)
                    .arg(&self.omega)
                    .arg(&p.dirs)
                    .arg(&self.cells)
                    .arg(&p.at)
                    .arg(&p.before)
                    .arg(&m.rf_offset)
                    .arg(&m.rf_face)
                    .arg(&m.rf_flags)
                    .arg(&m.owner)
                    .arg(&m.neighbour)
                    .arg(&m.sf)
                    .arg(&m.b_sf)
                    .arg(&m.v)
                    .arg(&self.cond_kind)
                    .arg(&beta)
                    .arg(&aniso)
                    .arg(&nd)
                    .arg(&n_dirs)
                    .arg(&stored)
                    .arg(&base)
                    .arg(&from)
                    .arg(&to)
                    .launch(shape)?;
            }
        }
        Ok(())
    }

    /// The lagged intensities of a group, out of its place before the next one
    /// takes it (`keep`), or back into it.
    fn keep(&mut self, gpu: &Gpu, p: &Pass, keep: bool) -> Result<()> {
        if p.lag.is_empty() {
            return Ok(());
        }
        let (from, to) = (p.lag.start as Label, p.lag.end as Label);
        let (stored, base, keep) = (self.stored as Label, p.base as Label, Label::from(keep));
        // SAFETY: the range is the pass's part of the three arrays.
        unsafe {
            gpu.stream()
                .launch_builder(&self.k.lag)
                .arg(&mut self.inten)
                .arg(&mut self.lag)
                .arg(&self.lag_cell)
                .arg(&self.lag_dir)
                .arg(&from)
                .arg(&to)
                .arg(&stored)
                .arg(&base)
                .arg(&keep)
                .launch(cfg_for(p.lag.len()))?;
        }
        Ok(())
    }

    /// (136.4) over the directions of `p`, rounded with the last set.
    #[allow(clippy::too_many_arguments)]
    fn sum(&mut self, gpu: &Gpu, m: &GpuMesh, p: &Pass, first: bool, last: bool, from_zero: bool) -> Result<()> {
        let (nl, nbl, nd, n_dirs) = (self.n as Label, self.n_bf as Label, p.n as Label, self.n_dirs as Label);
        let (stored, base) = (self.stored as Label, p.base as Label);
        let (first, ends, from_zero) = (Label::from(first), Label::from(last), Label::from(from_zero));
        // SAFETY: every buffer is as long as the count its kernel checks;
        // `acc` is read and written only where there is more than one set.
        unsafe {
            if self.n_bf > 0 {
                gpu.stream()
                    .launch_builder(&self.k.faces)
                    .arg(&mut self.wf_acc)
                    .arg(&mut self.refl)
                    .arg(&mut self.left)
                    .arg(&self.inten)
                    .arg(&self.ib)
                    .arg(&self.seen_of)
                    .arg(&self.seen)
                    .arg(&self.omega)
                    .arg(&self.w)
                    .arg(&p.dirs)
                    .arg(&m.b_sf)
                    .arg(&m.b_mag_sf)
                    .arg(&m.b_face_cells)
                    .arg(&self.place)
                    .arg(&self.cond_kind)
                    .arg(&nd)
                    .arg(&n_dirs)
                    .arg(&stored)
                    .arg(&base)
                    .arg(&nbl)
                    .launch(cfg_for(self.n_bf))?;
                if last {
                    gpu.stream()
                        .launch_builder(&self.k.round_faces)
                        .arg(&mut self.wall_flux)
                        .arg(&self.wf_acc)
                        .arg(&nbl)
                        .launch(cfg_for(self.n_bf))?;
                }
            }
            if self.n > 0 {
                gpu.stream()
                    .launch_builder(&self.k.cells)
                    .arg(&mut self.g)
                    .arg(&mut self.q)
                    .arg(&mut self.acc)
                    .arg(&mut self.most)
                    .arg(&self.inten)
                    .arg(&self.omega)
                    .arg(&self.w)
                    .arg(&p.dirs)
                    .arg(&self.place)
                    .arg(&nd)
                    .arg(&stored)
                    .arg(&base)
                    .arg(&first)
                    .arg(&ends)
                    .arg(&from_zero)
                    .arg(&nl)
                    .launch(cfg_for(self.n))?;
            }
        }
        Ok(())
    }

    /// [`DomSolve::set_grey_gas`]: one grey gas of a weighted sum, as if made
    /// for it alone.
    pub fn set_grey_gas(&mut self, gpu: &Gpu, kappa: f64, weight: f64) -> Result<()> {
        let medium = DomMedium { kappa, ..self.medium };
        medium.check()?;
        if !weight.is_finite() {
            return Err(Error::Config(format!("DomSweep::set_grey_gas: weight {weight} is refused - it must be finite (SPEC-LIT §136.4)")));
        }
        self.medium = medium;
        self.weight = weight as Scalar;
        for b in [&mut self.inten, &mut self.left, &mut self.refl, &mut self.lag, &mut self.g, &mut self.wall_flux] {
            gpu.fill_zero(b)?;
        }
        gpu.fill_zero(&mut self.q)
    }

    /// `[n_cells]` `G` of (136.4).
    pub fn g(&self) -> &DevBuf<Scalar> {
        &self.g
    }

    /// `[n_cells]` `q` of (136.4).
    pub fn q(&self) -> &DevBuf<Vec3> {
        &self.q
    }

    /// `[n_bf]` `q_w . n` of (136.4); 0 on empty faces.
    pub fn wall_flux(&self) -> &DevBuf<Scalar> {
        &self.wall_flux
    }

    pub fn plan(&self) -> &SweepPlan {
        &self.plan
    }

    /// The parts [`Self::step`] sweeps in turn; 0 without `per_step`.
    pub fn parts(&self) -> usize {
        self.parts.len()
    }

    /// `[n_cells]` direction `l`'s intensity, in the mesh's order, for a test:
    /// refused where the card does not hold every direction.
    pub fn intensity(&self, gpu: &Gpu, l: usize) -> Result<Vec<Scalar>> {
        if self.stored < self.n_dirs {
            return Err(Error::Config("DomSweep::intensity: the card holds a part of the directions".into()));
        }
        let (all, place) = (gpu.download(&self.inten)?, gpu.download(&self.place)?);
        Ok(place.iter().map(|t| all[*t as usize * self.stored + l]).collect())
    }

    /// `[n_bf]` what came in through every face in direction `l` in the last
    /// sweep, for a test.
    pub fn incoming(&self, gpu: &Gpu, l: usize) -> Result<Vec<Scalar>> {
        let (mut ib, of, seen) = (gpu.download(&self.ib)?, gpu.download(&self.seen_of)?, gpu.download(&self.seen)?);
        for (v, s) in ib.iter_mut().zip(of).filter(|(_, s)| *s >= 0) {
            *v = seen[s as usize * self.n_dirs + l];
        }
        Ok(ib)
    }
}

/// An fvDOM solve, by iteration or by sweep.
pub enum Dom {
    Krylov(Box<DomSolve>),
    Sweep(Box<DomSweep>),
}

/// How an fvDOM solve is made.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DomMethod {
    Krylov(DomControls),
    Sweep(SweepControls),
}

macro_rules! either {
    ($self:ident, $d:ident => $e:expr) => {
        match $self {
            Self::Krylov($d) => $e,
            Self::Sweep($d) => $e,
        }
    };
}

impl Dom {
    pub fn new(
        gpu: &Gpu,
        hm: &HostMesh,
        m: &GpuMesh,
        medium: &DomMedium,
        quad: &Quadrature,
        patches: &[DomPatch],
        method: DomMethod,
    ) -> Result<Self> {
        Ok(match method {
            DomMethod::Krylov(c) => Self::Krylov(Box::new(DomSolve::new(gpu, hm, m, medium, quad, patches, c)?)),
            DomMethod::Sweep(c) => Self::Sweep(Box::new(DomSweep::new(gpu, hm, m, medium, quad, patches, c)?)),
        })
    }

    pub fn solve(&mut self, gpu: &Gpu, m: &GpuMesh, t: &GpuScalarField) -> Result<DomReport> {
        either!(self, d => d.solve(gpu, m, t))
    }

    pub fn set_grey_gas(&mut self, gpu: &Gpu, kappa: f64, weight: f64) -> Result<()> {
        either!(self, d => d.set_grey_gas(gpu, kappa, weight))
    }

    pub fn g(&self) -> &DevBuf<Scalar> {
        either!(self, d => d.g())
    }

    pub fn q(&self) -> &DevBuf<Vec3> {
        either!(self, d => d.q())
    }

    pub fn wall_flux(&self) -> &DevBuf<Scalar> {
        either!(self, d => d.wall_flux())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blockgen::{build_mesh, raw_mesh, BlockSpec, GradedAxis};
    use crate::radiation::dom::DomCondition;
    use crate::radiation::dom_quad::SnOrder;
    use crate::radiation::p1::WallTemperature;

    /// The registry's gate (`src/capture/registry.rs`) and SPEC-LIT 81's: two
    /// sweeps, the second over what the first left, replay bitwise - on a box
    /// and on one with a warped top, all directions at once and by groups.
    #[test]
    fn the_sweep_replays_under_capture() {
        let Ok(gpu) = Gpu::new(0) else { return };
        for (bent, at_once) in [(false, None), (false, Some(5)), (true, None), (true, Some(5))] {
            let report = crate::capture::capture_replays_bitwise(
                &gpu,
                "the ordered fvDOM sweep (SPEC-LIT 136.10)",
                || {
                    let axis = |n| GradedAxis { lo: 0.0, hi: 1.0, n, expansion: 1.0, two_sided: false };
                    let spec = BlockSpec {
                        x: axis(5),
                        y: axis(4),
                        z: axis(3),
                        patch_type: ["wall", "wall", "wall", "wall", "wall", "wall"].map(String::from),
                        ..BlockSpec::default()
                    };
                    let hm = if bent {
                        let mut raw = raw_mesh(&spec)?;
                        raw.points.iter_mut().for_each(|p| p.x += 0.2 * p.y * p.z);
                        crate::io::polymesh::build_host_mesh(&raw)?
                    } else {
                        build_mesh(&spec)?
                    };
                    let m = GpuMesh::upload(&gpu, &hm)?;
                    let grey = |p: &crate::mesh::PatchInfo| DomPatch {
                        patch: p.name.clone(),
                        condition: DomCondition::GreyDiffuse { emissivity: 0.6, temperature: WallTemperature::Fixed(500.0) },
                    };
                    let medium = DomMedium { kappa: 1.0, sigma_s: 0.5, a1: 0.3 };
                    let s = DomSweep::new(
                        &gpu,
                        &hm,
                        &m,
                        &medium,
                        &Quadrature::new(SnOrder::S4)?,
                        &hm.patches.iter().map(grey).collect::<Vec<_>>(),
                        SweepControls { at_once, ..SweepControls::default() },
                    )?;
                    assert_eq!(s.plan().cartesian, !bent);
                    let mut t = GpuScalarField::zeros(&gpu, &m, "T")?;
                    gpu.write(&mut t.f, &(0..hm.n_cells).map(|c| (400 + 7 * c) as Scalar).collect::<Vec<_>>())?;
                    Ok((s, m, t))
                },
                |(s, m, t): &mut (DomSweep, GpuMesh, GpuScalarField)| {
                    s.sweep(&gpu, m, t, false)?;
                    s.sweep(&gpu, m, t, false)
                },
                |(s, _, _): &(DomSweep, GpuMesh, GpuScalarField)| {
                    let q = gpu.download(&s.q)?.iter().flat_map(|v| [v.x, v.y, v.z]).collect();
                    let out = vec![
                        crate::capture::buf(&gpu, "G", &s.g)?,
                        ("q", q),
                        crate::capture::buf(&gpu, "wall flux", &s.wall_flux)?,
                        crate::capture::buf(&gpu, "I", &s.inten)?,
                    ];
                    Ok(out)
                },
            )
            .expect("SPEC-LIT 81.7: the sweep must capture and replay bitwise");
            println!("  sweep: {report}");
        }
    }
}
