// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! `preconditioner cartesianMG`: conjugate gradients on the cells of a
//! Cartesian box in the box's own order, preconditioned by a geometric
//! V-cycle on the assembled matrix (SPD-01, SPEC-LIT 141.13).
//!
//! [`recognise`] finds the box in the mesh itself: nx x ny x nz hexahedra
//! with faces along the axes, any spacing, numbered in any order. The index
//! maps and the levels ([`joined`]) are made once; a solve gathers the
//! matrix's coefficients and sums them onto the levels on the device. The
//! cycle is `f32` in both builds, the conjugate gradients the build's own
//! precision with the stopping rule of [`crate::solver::solve_pcg`]. Other
//! methods stay in the mesh's order and take the cycle alone
//! ([`CartesianMg::precondition`]).
//!
//! Provenance: ORIGINAL - the levels of a graded box, the carried excess of
//! the diagonal and the launch schedule, over the V-cycle of this
//! repository's `ultrafast-mode/THEORY.md` section 5. `PROVENANCE.md` has the
//! row. No GPL-licensed source was consulted.

use cudarc::driver::{CudaFunction, PushKernelArg};

use crate::device::{cfg_for, DevBuf, Gpu, Graph, KernelSet};
use crate::error::{Error, Result};
use crate::krylov::{self, Iteration, Krylov};
use crate::ldu::GpuLduMatrix;
use crate::mesh::{GpuMesh, HostMesh};
use crate::solver::{
    self, copy_scalar, device_norm_factor_rhs, device_sum_mag, one_block, reduce_geometry, to_label,
    vec_sub, SolverControls, SolverKernels, SolverPerformance, SolverWorkspace,
};
use crate::{Acc, Label, Scalar};

/// Ints of one level in the descriptor; `MG_LEVEL` of `cuda/cartesian_mg.cu`.
const LEVEL_INTS: usize = 24;
/// Levels of at most this many cells run together in one kernel.
const TAIL_CELLS: usize = 4096;
/// Threads of the block that runs them.
const TAIL_THREADS: u32 = 512;
/// A pair of cells is joined along an axis while the coupling between them,
/// one over the distance squared, is above this part of the level's strongest.
const JOIN: f64 = 0.3;

/// A mesh recognised as a full Cartesian box.
#[derive(Debug, Clone)]
pub struct CartesianBox {
    /// Cells along x, y and z.
    pub n: [usize; 3],
    /// `[cells]` the mesh cell at `i + nx*(j + ny*k)`.
    pub cell_of: Vec<Label>,
    /// `[3*cells]` the internal face to the upper neighbour along an axis,
    /// `-1` where there is none.
    pub face_of: Vec<Label>,
    /// The boundary face of every outer cell side: `-x`, `+x`, `-y`, ..., each
    /// side's cells in the order of the next axis, then the one after.
    pub outer_of: Vec<Label>,
    /// `[n + 1]` the planes between the cells, along each axis.
    pub planes: [Vec<f64>; 3],
}

const AXIS: [&str; 3] = ["x", "y", "z"];

/// The box a mesh is, or what stopped it from being one.
pub fn recognise(hm: &HostMesh) -> std::result::Result<CartesianBox, String> {
    let n = hm.n_cells;
    if n == 0 {
        return Err("the mesh has no cells".into());
    }
    let xyz = |v: &crate::Vec3| [f64::from(v.x), f64::from(v.y), f64::from(v.z)];
    // The axis and the direction of an area vector within 1e-3 of it.
    let axis_of = |s: [f64; 3]| -> Option<(usize, bool)> {
        let a = (0..3).max_by(|p, q| s[*p].abs().total_cmp(&s[*q].abs()))?;
        let straight = (0..3).all(|b| b == a || s[b].abs() <= 1e-3 * s[a].abs());
        (s[a] != 0.0 && straight).then_some((a, s[a] > 0.0))
    };

    // The six neighbours of every cell, by the faces between them.
    let none = -1 as Label;
    let (mut lo, mut hi, mut face) = (vec![none; 3 * n], vec![none; 3 * n], vec![none; 3 * n]);
    for f in 0..hm.n_internal_faces {
        let s = xyz(&hm.sf[f]);
        let Some((a, up)) = axis_of(s) else {
            return Err(format!("internal face {f} is not normal to an axis (its area vector is {s:?})"));
        };
        let (o, b) = (hm.owner[f] as usize, hm.neighbour[f] as usize);
        let (low, high) = if up { (o, b) } else { (b, o) };
        for (side, cell) in [(&mut hi, low), (&mut lo, high)] {
            if side[a * n + cell] != none {
                return Err(format!("cell {cell} has more than one neighbour on one side along {}", AXIS[a]));
            }
        }
        hi[a * n + low] = high as Label;
        lo[a * n + high] = low as Label;
        face[a * n + low] = f as Label;
    }
    let mut sides = Vec::with_capacity(hm.n_boundary_faces);
    for bf in 0..hm.n_boundary_faces {
        if hm.b_nbr_cell.get(bf).is_some_and(|c| *c >= 0) {
            return Err("it has a cyclic pair of patches, which cartesianMG does not take".into());
        }
        let s = xyz(&hm.b_sf[bf]);
        let Some(side) = axis_of(s) else {
            return Err(format!("boundary face {bf} is not normal to an axis (its area vector is {s:?})"));
        };
        sides.push(side);
    }

    // One corner, and the three edges from it.
    let corners: Vec<usize> = (0..n).filter(|c| (0..3).all(|a| lo[a * n + c] == none)).collect();
    let &[corner] = corners.as_slice() else {
        return Err(format!("{} cells have no neighbour on the lower side of every axis; a box has one", corners.len()));
    };
    let mut dim = [1usize; 3];
    for a in 0..3 {
        let mut c = corner;
        while hi[a * n + c] != none {
            c = hi[a * n + c] as usize;
            dim[a] += 1;
            if dim[a] > n {
                return Err(format!("the cells from the corner along {} form a ring", AXIS[a]));
            }
        }
    }
    let [nx, ny, nz] = dim;
    if nx.checked_mul(ny).and_then(|p| p.checked_mul(nz)) != Some(n) {
        return Err(format!("its edges have {nx} x {ny} x {nz} cells, which is not its {n} cells: part of the box is missing"));
    }

    // Walk it: every cell from its lower neighbour in the box's order.
    let mut cell_of = vec![none; n];
    let mut place = vec![none; n];
    let stride = [1, nx, nx * ny];
    for t in 0..n {
        let c = [t % nx, (t / nx) % ny, t / (nx * ny)];
        let cell = match (0..3).find(|a| c[*a] > 0) {
            None => corner as Label,
            Some(a) => hi[a * n + cell_of[t - stride[a]] as usize],
        };
        if cell == none || place[cell as usize] != none {
            return Err(format!("the cell at ({}, {}, {}) of its {nx} x {ny} x {nz} box is missing", c[0], c[1], c[2]));
        }
        cell_of[t] = cell;
        place[cell as usize] = t as Label;
        for a in 0..3 {
            let want = if c[a] > 0 { cell_of[t - stride[a]] } else { none };
            if lo[a * n + cell as usize] != want || (hi[a * n + cell as usize] == none) != (c[a] + 1 == dim[a]) {
                return Err(format!(
                    "cell {cell} at ({}, {}, {}) of its {nx} x {ny} x {nz} box is not joined to its neighbours along {}",
                    c[0], c[1], c[2], AXIS[a]
                ));
            }
        }
    }

    // The centres of a layer of cells lie in a plane, and so do the faces.
    let mut planes = [Vec::new(), Vec::new(), Vec::new()];
    for a in 0..3 {
        let centre: Vec<f64> = (0..dim[a]).map(|i| xyz(&hm.c[cell_of[i * stride[a]] as usize])[a]).collect();
        let between: Vec<f64> = (0..dim[a] - 1)
            .map(|i| xyz(&hm.cf[face[a * n + cell_of[i * stride[a]] as usize] as usize])[a])
            .collect();
        let p = &mut planes[a];
        match (between.first(), between.last()) {
            (Some(first), Some(last)) => {
                p.push(2.0 * centre[0] - first);
                p.extend_from_slice(&between);
                p.push(2.0 * centre[dim[a] - 1] - last);
            }
            _ => p.extend([centre[0] - 0.5, centre[0] + 0.5]),
        }
        if p.windows(2).any(|w| !(w[1] > w[0])) {
            return Err(format!("the planes between its cells do not rise along {}", AXIS[a]));
        }
        let slack = 1e-6 * (p[dim[a]] - p[0]);
        for (cell, t) in place.iter().enumerate() {
            let i = (*t as usize / stride[a]) % dim[a];
            let off = (xyz(&hm.c[cell])[a] - centre[i]).abs();
            if off > slack + 1e-3 * (p[i + 1] - p[i]) {
                return Err(format!("the centre of cell {cell} is {off:.3e} off its layer along {}", AXIS[a]));
            }
        }
    }

    let mut face_of = vec![none; 3 * n];
    for a in 0..3 {
        for t in 0..n {
            face_of[a * n + t] = face[a * n + cell_of[t] as usize];
        }
    }
    let first: [usize; 3] = [0, 2 * ny * nz, 2 * (ny * nz + nz * nx)];
    let mut outer_of = vec![none; 2 * (ny * nz + nz * nx + nx * ny)];
    for (bf, (a, up)) in sides.into_iter().enumerate() {
        let t = place[hm.b_face_cells[bf] as usize] as usize;
        let c = [t % nx, (t / nx) % ny, t / (nx * ny)];
        let (o, w) = ((a + 1) % 3, (a + 2) % 3);
        let slot = &mut outer_of[first[a] + usize::from(up) * dim[o] * dim[w] + c[o] + dim[o] * c[w]];
        if c[a] != if up { dim[a] - 1 } else { 0 } || *slot != none {
            return Err(format!("boundary face {bf} is not one of the box's sides"));
        }
        *slot = bf as Label;
    }
    if outer_of.contains(&none) {
        return Err("a cell at its side has no boundary face there".into());
    }
    Ok(CartesianBox { n: dim, cell_of, face_of, outer_of, planes })
}

fn centres(p: &[f64]) -> Vec<f64> {
    p.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect()
}

/// The first finer index of every coarser cell along each axis, `[m + 1]`:
/// neighbours no farther apart than `JOIN` allows of the level's nearest pair
/// are joined, paired from both ends with one, two or three in the middle, so
/// that a mirrored axis gives mirrored cells. On a graded axis the fine cells
/// join first, until the spacing is even.
pub fn joined(planes: &[Vec<f64>; 3]) -> [Vec<usize>; 3] {
    let gap: [Vec<f64>; 3] = std::array::from_fn(|a| centres(&planes[a]).windows(2).map(|w| w[1] - w[0]).collect());
    let least = gap.iter().flatten().copied().fold(f64::INFINITY, f64::min);
    let far = least / JOIN.sqrt();
    std::array::from_fn(|a| {
        let near = |i: usize| gap[a][i] <= far;
        let n = planes[a].len() - 1;
        let (mut l, mut r) = (0, n);
        let (mut low, mut high) = (vec![0], vec![n]);
        while r - l > 3 {
            l += if near(l) { 2 } else { 1 };
            low.push(l);
            if r - l > 1 {
                r -= if near(r - 2) { 2 } else { 1 };
                high.push(r);
            }
        }
        match r - l {
            3 => match (near(l), near(l + 1)) {
                (true, true) => {}
                (true, false) => low.push(l + 2),
                (false, true) => low.push(l + 1),
                (false, false) => low.extend([l + 1, l + 2]),
            },
            2 if !near(l) => low.push(l + 1),
            _ => {}
        }
        low.extend(high.into_iter().rev());
        low.dedup();
        low
    })
}

struct Kernels {
    gather: CudaFunction,
    coarsen: CudaFunction,
    coarsen_tail: CudaFunction,
    down: CudaFunction,
    restrict: CudaFunction,
    tail: CudaFunction,
    up: CudaFunction,
    last: CudaFunction,
    last_dot: CudaFunction,
    start: CudaFunction,
    direction: CudaFunction,
    update: CudaFunction,
    finish: CudaFunction,
    scatter: CudaFunction,
    off_mean: CudaFunction,
    take: CudaFunction,
    weigh: CudaFunction,
    give: CudaFunction,
}

/// The preconditioner of one mesh, with the vectors of the solve in the box's
/// order. Built once a run and attached with
/// [`SolverWorkspace::set_cartesian_mg`].
pub struct CartesianMg {
    k: Kernels,
    /// Its module's own Krylov kernels, whose stop word the cycle reads;
    /// the workspace takes them when this is attached.
    pub(crate) krylov: Option<Krylov>,
    begin: CudaFunction,
    /// Cells a side of every level, finest first; the last is one cell.
    sides: Vec<[usize; 3]>,
    /// The first level that runs in the one-block kernel.
    tail: usize,
    cell_of: DevBuf<Label>,
    face_of: DevBuf<Label>,
    outer_of: DevBuf<Label>,
    levels: DevBuf<Label>,
    maps: DevBuf<Label>,
    pool: DevBuf<f32>,
    /// Where level 0's residual and answer start in `pool`.
    r0: usize,
    x0: usize,
    /// Where the last level's one excess is: 0 if the matrix is singular.
    ex_last: usize,
    /// The sum of what `cmgStart` and `cmgFinish` then take the mean off.
    sum: DevBuf<Scalar>,
    /// The diagonal's magnitude, the weight of the second mean, and its sum.
    weight: DevBuf<Scalar>,
    total: DevBuf<Scalar>,
    a: DevBuf<Scalar>,
    r: DevBuf<Scalar>,
    q: DevBuf<Scalar>,
    e: DevBuf<Scalar>,
    p: DevBuf<Scalar>,
    p_new: DevBuf<Scalar>,
    /// The blocks' parts of `r.z`, written by the cycle.
    rz: DevBuf<Acc>,
    /// The launches of one cycle, recorded by the first; its arguments never
    /// change.
    graph: Option<Graph>,
    /// The coefficients are those of the matrix being solved.
    gathered: bool,
}

impl CartesianMg {
    /// The levels of `hm`, or a refusal that says what the mesh is not.
    pub fn new(gpu: &Gpu, hm: &HostMesh) -> Result<Self> {
        Self::for_field(gpu, hm, "p_rgh")
    }

    /// [`Self::new`] for `solvers/<field>`, which the refusal names.
    pub fn for_field(gpu: &Gpu, hm: &HostMesh, field: &str) -> Result<Self> {
        let b = recognise(hm).map_err(|why| {
            Error::Config(format!(
                "solvers/{field}/preconditioner cartesianMG needs a mesh that is a full box of cells with faces along \
                 the axes: {why}. Use preconditioner GAMG or DIC on this mesh (SPEC-LIT 141.13)"
            ))
        })?;
        Self::of_box(gpu, &b)
    }

    fn of_box(gpu: &Gpu, b: &CartesianBox) -> Result<Self> {
        let n: usize = b.n.iter().product();
        let mut planes = b.planes.clone();
        let (mut maps, mut consts): (Vec<Label>, Vec<f32>) = (Vec::new(), Vec::new());
        let mut desc: Vec<[usize; LEVEL_INTS]> = Vec::new();
        let mut sides = Vec::new();
        // A level's own maps to the finer one are written when the finer one
        // is joined; level 0 has none and is given zeros it never reads.
        let mut start = [0usize; 3];
        let mut ratio = [0usize; 3];
        loop {
            let side: [usize; 3] = std::array::from_fn(|a| planes[a].len() - 1);
            let cells: usize = side.iter().product();
            sides.push(side);
            let mut d = [0usize; LEVEL_INTS];
            d[..3].copy_from_slice(&side);
            d[3] = cells;
            d[7..10].copy_from_slice(&start);
            d[10..13].copy_from_slice(&ratio);
            if cells == 1 && sides.len() > 1 {
                desc.push(d);
                break;
            }
            let groups = joined(&planes);
            for a in 0..3 {
                d[4 + a] = maps.len();
                for (i, g) in groups[a].windows(2).enumerate() {
                    maps.extend((g[0]..g[1]).map(|_| i as Label));
                }
                start[a] = maps.len();
                maps.extend(groups[a].iter().map(|g| *g as Label));
                let coarse: Vec<f64> = groups[a].iter().map(|g| planes[a][*g]).collect();
                let (fine_c, coarse_c) = (centres(&planes[a]), centres(&coarse));
                ratio[a] = consts.len();
                let (n, m) = (fine_c.len(), coarse_c.len());
                consts.push(((fine_c[0] - planes[a][0]) / (coarse_c[0] - planes[a][0])) as f32);
                for i in 1..m {
                    let g = groups[a][i];
                    consts.push(((fine_c[g] - fine_c[g - 1]) / (coarse_c[i] - coarse_c[i - 1])) as f32);
                }
                consts.push(((planes[a][n] - fine_c[n - 1]) / (planes[a][n] - coarse_c[m - 1])) as f32);
                planes[a] = coarse;
            }
            desc.push(d);
        }
        // b (3), ex, di, r, x, t of every level behind the ratios.
        let mut len = consts.len();
        for d in &mut desc {
            for slot in 13..21 {
                d[slot] = len;
                len += d[3];
            }
        }
        to_label(len)?;
        let flat: Vec<Label> = desc.iter().flatten().map(|v| *v as Label).collect();
        let (r0, x0) = (desc[0][18], desc[0][19]);
        let mut pool = gpu.zeros::<f32>(len)?;
        let consts_dev = gpu.upload(&consts)?;
        gpu.stream().memcpy_dtod(&consts_dev, &mut pool.slice_mut(0..consts.len()))?;

        let tail = (1..sides.len())
            .find(|v| desc[*v][3] <= TAIL_CELLS)
            .expect("the last level is one cell");
        let set = KernelSet::new(gpu, crate::kernels::KRYLOV)?;
        let krylov = Krylov::of(gpu, &set)?;
        let f = |name: &str| set.func(name);
        Ok(Self {
            k: Kernels {
                gather: f("cmgGather")?,
                coarsen: f("cmgCoarsen")?,
                coarsen_tail: f("cmgCoarsenTail")?,
                down: f("cmgDown")?,
                restrict: f("cmgRestrict")?,
                tail: f("cmgTail")?,
                up: f("cmgUp")?,
                last: f("cmgLast")?,
                last_dot: f("cmgLastDot")?,
                start: f("cmgStart")?,
                direction: f("cmgDirection")?,
                update: f("cmgUpdate")?,
                finish: f("cmgFinish")?,
                scatter: f("cmgScatter")?,
                off_mean: f("cmgOffMean")?,
                take: f("cmgTake")?,
                weigh: f("cmgWeigh")?,
                give: f("cmgGive")?,
            },
            begin: krylov.start.clone(),
            krylov: Some(krylov),
            sides,
            tail,
            cell_of: gpu.upload(&b.cell_of)?,
            face_of: gpu.upload(&b.face_of)?,
            outer_of: gpu.upload(&b.outer_of)?,
            levels: gpu.upload(&flat)?,
            maps: gpu.upload(&maps)?,
            pool,
            r0,
            x0,
            ex_last: flat[flat.len() - LEVEL_INTS + 16] as usize,
            sum: gpu.zeros(1)?,
            weight: gpu.zeros(n)?,
            total: gpu.zeros(1)?,
            a: gpu.zeros(4 * n)?,
            r: gpu.zeros(n)?,
            q: gpu.zeros(n)?,
            e: gpu.zeros(n)?,
            p: gpu.zeros(n)?,
            p_new: gpu.zeros(n)?,
            rz: gpu.zeros(solver::reduce_partitions(n))?,
            graph: None,
            gathered: false,
        })
    }

    /// Cells a side of every level, finest first.
    pub fn sides(&self) -> &[[usize; 3]] {
        &self.sides
    }

    /// Cells of the mesh it was built for.
    pub fn n_cells(&self) -> usize {
        self.sides[0].iter().product()
    }

    /// What a driver says of it once: `field: cartesianMG as the ...`.
    pub fn line(&self, field: &str, method: &str) -> String {
        let [nx, ny, nz] = self.sides[0];
        format!(
            "{field}: cartesianMG as the preconditioner of {method}, a box of {nx} x {ny} x {nz} cells in {} levels \
             (SPEC-LIT 20.18, 141.13)",
            self.sides.len()
        )
    }

    /// The next solve has a matrix of its own.
    pub(crate) fn new_matrix(&mut self) {
        self.gathered = false;
    }

    fn cells(&self, v: usize) -> usize {
        self.sides[v].iter().product()
    }

    fn level_kernel(&mut self, gpu: &Gpu, f: &CudaFunction, v: usize, over: usize) -> Result<()> {
        let at = to_label(v)?;
        // SAFETY: the kernel reads the descriptor and the maps and writes one
        // level's part of `pool`, all of them this struct's.
        unsafe {
            gpu.stream()
                .launch_builder(f)
                .arg(&self.levels)
                .arg(&self.maps)
                .arg(&mut self.pool)
                .arg(&at)
                .launch(cfg_for(over))?;
        }
        Ok(())
    }

    fn tail_kernel(&mut self, gpu: &Gpu, f: &CudaFunction) -> Result<()> {
        let (tail, n_lev) = (to_label(self.tail)?, to_label(self.sides.len())?);
        let mut cfg = one_block();
        cfg.block_dim = (TAIL_THREADS, 1, 1);
        // SAFETY: as `level_kernel`, over the levels from `tail` on.
        unsafe {
            gpu.stream()
                .launch_builder(f)
                .arg(&self.levels)
                .arg(&self.maps)
                .arg(&mut self.pool)
                .arg(&tail)
                .arg(&n_lev)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// The matrix in the box's order and its sums on every level.
    fn gather(&mut self, gpu: &Gpu, a: &GpuLduMatrix) -> Result<()> {
        if self.gathered {
            return Ok(());
        }
        let n = self.n_cells();
        let nl = to_label(n)?;
        let round = 16.0 * Scalar::EPSILON;
        // SAFETY: `a` is the mesh's matrix, whose cells and faces the maps
        // index; the caller compared the sizes.
        unsafe {
            gpu.stream()
                .launch_builder(&self.k.gather)
                .arg(&mut self.a)
                .arg(&mut self.weight)
                .arg(&a.diag)
                .arg(&a.upper)
                .arg(&a.internal_coeffs)
                .arg(&self.cell_of)
                .arg(&self.face_of)
                .arg(&self.outer_of)
                .arg(&self.levels)
                .arg(&self.maps)
                .arg(&mut self.pool)
                .arg(&round)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        let (f, t) = (self.k.coarsen.clone(), self.k.coarsen_tail.clone());
        for v in 1..self.tail {
            self.level_kernel(gpu, &f, v, self.cells(v))?;
        }
        self.tail_kernel(gpu, &t)?;
        self.gathered = true;
        Ok(())
    }

    fn start(&mut self, gpu: &Gpu, src: &DevBuf<Scalar>) -> Result<()> {
        let n = self.n_cells();
        let nl = to_label(n)?;
        // The last level's arrays come after level 0's.
        let (mut finest, last) = self.pool.split_at_mut(self.ex_last);
        let ex_last = last.slice(0..1);
        let mut rf = finest.slice_mut(self.r0..self.r0 + n);
        // SAFETY: every array holds one value a cell, `sum` and `ex_last` one.
        unsafe {
            gpu.stream()
                .launch_builder(&self.k.start)
                .arg(&mut self.r)
                .arg(&mut self.e)
                .arg(&mut rf)
                .arg(src)
                .arg(&self.sum)
                .arg(&ex_last)
                .arg(&self.cell_of)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// `z = M^-1 r` on level 0, with the blocks' parts of `r.z` in `rz`.
    fn cycle(&mut self, gpu: &Gpu) -> Result<()> {
        // Nor is anything gained by a graph on the processor (SPEC-LIT 81.18).
        if gpu.is_capturing() || gpu.is_processor() {
            return self.launch_cycle(gpu);
        }
        if self.graph.is_none() {
            self.graph = gpu.capture(|_| self.launch_cycle(gpu))?;
        }
        match &self.graph {
            Some(g) => g.launch(),
            None => Err(Error::Config("cartesianMG: its cycle recorded no launch".into())),
        }
    }

    fn launch_cycle(&mut self, gpu: &Gpu) -> Result<()> {
        let Kernels { down, restrict, tail, up, last, last_dot, .. } = &self.k;
        let (down, restrict, tail, up, last, last_dot) =
            (down.clone(), restrict.clone(), tail.clone(), up.clone(), last.clone(), last_dot.clone());
        for v in 0..self.tail {
            if v > 0 {
                self.level_kernel(gpu, &restrict, v, self.cells(v))?;
            }
            self.level_kernel(gpu, &down, v, self.cells(v))?;
        }
        self.tail_kernel(gpu, &tail)?;
        for v in (0..self.tail).rev() {
            self.level_kernel(gpu, &up, v, self.cells(v))?;
            if v > 0 {
                self.level_kernel(gpu, &last, v, self.cells(v))?;
            }
        }
        let (cfg, _) = reduce_geometry(self.n_cells());
        // SAFETY: as `level_kernel`; `rz` holds one value a block.
        unsafe {
            gpu.stream()
                .launch_builder(&last_dot)
                .arg(&mut self.rz)
                .arg(&self.levels)
                .arg(&self.maps)
                .arg(&mut self.pool)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// `y = M^-1 x` in the mesh's order, for a test of the operator itself.
    pub fn apply(&mut self, gpu: &Gpu, a: &GpuLduMatrix, x: &DevBuf<Scalar>, y: &mut DevBuf<Scalar>) -> Result<()> {
        let n = self.n_cells();
        self.same_size(a.n_cells)?;
        self.new_matrix();
        krylov::begin(gpu, &self.begin)?;
        self.gather(gpu, a)?;
        gpu.fill_zero(&mut self.sum)?;
        self.start(gpu, x)?;
        self.cycle(gpu)?;
        let nl = to_label(n)?;
        let z = self.pool.slice(self.x0..self.x0 + n);
        // SAFETY: every array holds one value a cell.
        unsafe {
            gpu.stream()
                .launch_builder(&self.k.scatter)
                .arg(y)
                .arg(&z)
                .arg(&self.cell_of)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// The matrix for [`Self::precondition`].
    pub(crate) fn prepare(&mut self, gpu: &Gpu, a: &GpuLduMatrix) -> Result<()> {
        self.same_size(a.n_cells)?;
        self.gather(gpu, a)
    }

    /// Before the first iteration of a method in the mesh's order, on its
    /// first residual: a singular matrix has the mean off it.
    pub(crate) fn enter(&mut self, gpu: &Gpu, k: &SolverKernels, r: &mut DevBuf<Scalar>, partials: &mut DevBuf<Acc>, fixed: bool) -> Result<()> {
        let n = self.n_cells();
        let nl = to_label(n)?;
        if fixed {
            krylov::begin(gpu, &self.begin)?;
        }
        solver::device_sum(gpu, k, &mut self.total, &self.weight, partials, n)?;
        solver::device_sum(gpu, k, &mut self.sum, r, partials, n)?;
        let ex_last = self.pool.slice(self.ex_last..self.ex_last + 1);
        // SAFETY: `r` holds one value a cell.
        unsafe {
            gpu.stream()
                .launch_builder(&self.k.off_mean)
                .arg(r)
                .arg(&self.sum)
                .arg(&ex_last)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// `y = M^-1 x` in the mesh's order. Where the matrix is singular, `y` has
    /// no mean weighted by the diagonal.
    pub(crate) fn precondition(&mut self, gpu: &Gpu, k: &SolverKernels, y: &mut DevBuf<Scalar>, x: &DevBuf<Scalar>) -> Result<()> {
        let n = self.n_cells();
        let nl = to_label(n)?;
        let (cfg, nparts) = reduce_geometry(n);
        let mut rf = self.pool.slice_mut(self.r0..self.r0 + n);
        // SAFETY: every array holds one value a cell.
        unsafe {
            gpu.stream()
                .launch_builder(&self.k.take)
                .arg(&mut rf)
                .arg(x)
                .arg(&self.cell_of)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        self.cycle(gpu)?;
        let z = self.pool.slice(self.x0..self.x0 + n);
        let ex_last = self.pool.slice(self.ex_last..self.ex_last + 1);
        // SAFETY: as above; `rz` holds one value a block and is used no more.
        unsafe {
            gpu.stream()
                .launch_builder(&self.k.weigh)
                .arg(&mut self.rz)
                .arg(&z)
                .arg(&self.weight)
                .arg(&ex_last)
                .arg(&nl)
                .launch(cfg)?;
        }
        solver::finish_sum(gpu, k, &mut self.sum, &self.rz, nparts, 0.0)?;
        // SAFETY: as above.
        unsafe {
            gpu.stream()
                .launch_builder(&self.k.give)
                .arg(y)
                .arg(&z)
                .arg(&self.sum)
                .arg(&self.total)
                .arg(&ex_last)
                .arg(&self.cell_of)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }

    /// `1/D` and the diagonal's excess of every level, downloaded: what the
    /// coarse row sums are tested on.
    pub fn level_rows(&self, gpu: &Gpu, a: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let (d, p) = (gpu.download(&self.levels)?, gpu.download(&self.pool)?);
        let at = |slot: usize| d[a * LEVEL_INTS + slot] as usize;
        let n = at(3);
        Ok((p[at(17)..at(17) + n].to_vec(), p[at(16)..at(16) + n].to_vec()))
    }

    fn same_size(&self, n: usize) -> Result<()> {
        if n != self.n_cells() {
            return Err(Error::Config(format!(
                "cartesianMG was built for {} cells and the system has {n}; a mismatch of cells is refused",
                self.n_cells()
            )));
        }
        Ok(())
    }
}

/// The least tolerance the conjugate gradients solve to: 64 roundings of f64.
const FLOOR: Scalar = 64.0 * f64::EPSILON as Scalar;

/// [`crate::solver::solve_pcg`]'s float body with `cartesianMG`: its initial
/// residual, its norm, its test after every iteration and its closing
/// residual, with the iteration itself in the box's order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pcg(
    gpu: &Gpu,
    k: &SolverKernels,
    psi: &mut DevBuf<Scalar>,
    b: &DevBuf<Scalar>,
    a: &GpuLduMatrix,
    m: &GpuMesh,
    w: &mut SolverWorkspace,
    ctrl: &SolverControls,
) -> Result<SolverPerformance> {
    let mut mg = w
        .cartesian
        .take()
        .ok_or_else(|| Error::Config("solve_pcg: cartesianMG was selected without its levels".into()))?;
    // What rounding puts into the residual's sum in a closed box no direction
    // takes out again, and below it the directions grow without end. So an
    // f64 solve stops there; `single` stops by its refinement (SPEC-LIT 118.4).
    let floor = if cfg!(feature = "single") { 0.0 } else { FLOOR };
    let to = SolverControls { tolerance: ctrl.tolerance.max(floor), ..ctrl.clone() };
    let out = iterate(gpu, k, psi, b, a, m, w, &to, &mut mg);
    w.cartesian = Some(mg);
    let mut perf = out?;
    if to.tolerance > ctrl.tolerance {
        // For a solve in the graph of a step, whose end is read with it.
        crate::step_graph::asked(ctrl.tolerance);
        perf.converged &= perf.final_residual <= ctrl.tolerance.max(ctrl.rel_tol * perf.initial_residual);
    }
    Ok(perf)
}

#[allow(clippy::too_many_arguments)]
fn iterate(
    gpu: &Gpu,
    k: &SolverKernels,
    psi: &mut DevBuf<Scalar>,
    b: &DevBuf<Scalar>,
    a: &GpuLduMatrix,
    m: &GpuMesh,
    w: &mut SolverWorkspace,
    ctrl: &SolverControls,
    mg: &mut CartesianMg,
) -> Result<SolverPerformance> {
    let n = a.n_cells;
    mg.same_size(n)?;

    device_norm_factor_rhs(gpu, k, w, &*psi, b, a, m)?;
    vec_sub(gpu, k, &mut w.r, b, &w.apsi, n)?;
    device_sum_mag(gpu, k, &mut w.initial_res, &w.r, &mut w.partials, n)?;
    copy_scalar(gpu, k, &mut w.final_res, &w.initial_res)?;
    gpu.fill_zero(&mut w.flag)?;

    if ctrl.fixed_iters {
        krylov::begin(gpu, &mg.begin)?;
    }
    mg.gather(gpu, a)?;
    solver::device_sum(gpu, k, &mut mg.sum, &w.r, &mut w.partials, n)?;
    mg.start(gpu, &w.r)?;

    krylov::run(gpu, k, psi, b, a, m, w, ctrl, &mut Cg { mg, ctrl })
}

/// The iterations of [`pcg`], on the box's own vectors.
struct Cg<'a> {
    mg: &'a mut CartesianMg,
    ctrl: &'a SolverControls,
}

impl Iteration for Cg<'_> {
    fn advance(&mut self, gpu: &Gpu, (k, _): krylov::Kernels, _psi: &mut DevBuf<Scalar>, w: &mut SolverWorkspace, it: usize) -> Result<()> {
        let Self { mg, ctrl } = self;
        let n = mg.n_cells();
        let nl = to_label(n)?;
        let (cfg, nparts) = reduce_geometry(n);
        let np = to_label(nparts)?;
        let zero: Scalar = 0.0;

        // z = M^-1 r; beta = (r,z)/rho, rho = (r,z).
        mg.cycle(gpu)?;
        let [nx, ny, nz] = mg.sides[0].map(|s| s as Label);
        let first = Label::from(it == 0);
        let z = mg.pool.slice(mg.x0..mg.x0 + n);
        // SAFETY: scalars of the workspace and the partials just written;
        // every array holds one value a cell, `a` four, and the outputs are
        // arrays of their own.
        unsafe {
            gpu.stream()
                .launch_builder(&k.sum2_ratio)
                .arg(&mut w.num)
                .arg(&mut w.beta)
                .arg(&mut w.rho)
                .arg(&mg.rz)
                .arg(&np)
                .arg(&zero)
                .launch(one_block())?;
            gpu.stream()
                .launch_builder(&mg.k.direction)
                .arg(&mut w.partials)
                .arg(&mut mg.p_new)
                .arg(&mut mg.q)
                .arg(&mg.p)
                .arg(&z)
                .arg(&mg.a)
                .arg(&w.beta)
                .arg(&nx)
                .arg(&ny)
                .arg(&nz)
                .arg(&first)
                .launch(cfg)?;
            gpu.stream()
                .launch_builder(&k.sum2_divide)
                .arg(&mut w.den)
                .arg(&mut w.alpha)
                .arg(&w.rho)
                .arg(&w.partials)
                .arg(&np)
                .arg(&zero)
                .launch(one_block())?;
        }
        std::mem::swap(&mut mg.p, &mut mg.p_new);

        let mut rf = mg.pool.slice_mut(mg.r0..mg.r0 + n);
        // SAFETY: as above.
        unsafe {
            gpu.stream()
                .launch_builder(&mg.k.update)
                .arg(&mut w.partials)
                .arg(&mut mg.e)
                .arg(&mut mg.r)
                .arg(&mut rf)
                .arg(&mg.p)
                .arg(&mg.q)
                .arg(&w.alpha)
                .arg(&nl)
                .launch(cfg)?;
        }

        let iters = it + 1;
        if ctrl.fixed_iters || iters % ctrl.check_interval.max(1) as usize != 0 {
            return Ok(());
        }
        let iter = to_label(iters)?;
        // SAFETY: as above.
        unsafe {
            gpu.stream()
                .launch_builder(&k.sum2_converged)
                .arg(&mut w.final_res)
                .arg(&mut w.flag)
                .arg(&w.partials)
                .arg(&np)
                .arg(&zero)
                .arg(&w.initial_res)
                .arg(&w.norm_factor)
                .arg(&ctrl.tolerance)
                .arg(&ctrl.rel_tol)
                .arg(&iter)
                .arg(&ctrl.min_iter)
                .launch(one_block())?;
        }
        Ok(())
    }

    fn close(&mut self, gpu: &Gpu, k: &SolverKernels, psi: &mut DevBuf<Scalar>, w: &mut SolverWorkspace, last: bool) -> Result<()> {
        let mg = &mut *self.mg;
        let n = mg.n_cells();
        let (nl, last) = (to_label(n)?, Label::from(last));
        solver::device_dot(gpu, k, &mut mg.sum, &mg.e, &mg.weight, &mut w.partials, n)?;
        solver::device_sum(gpu, k, &mut mg.total, &mg.weight, &mut w.partials, n)?;
        let ex_last = mg.pool.slice(mg.ex_last..mg.ex_last + 1);
        // SAFETY: `psi` holds a value for each cell the map names.
        unsafe {
            gpu.stream()
                .launch_builder(&mg.k.finish)
                .arg(&mut *psi)
                .arg(&mg.e)
                .arg(&mg.sum)
                .arg(&mg.total)
                .arg(&ex_last)
                .arg(&mg.cell_of)
                .arg(&nl)
                .arg(&last)
                .launch(cfg_for(n))?;
        }
        Ok(())
    }
}
