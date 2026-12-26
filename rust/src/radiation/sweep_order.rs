// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The order in which a ray of each direction meets the cells of any mesh
//! (SPD-02, SPEC-LIT 136.10). Host only, made once a run.
//!
//! In a direction `Omega` a face hands the intensity of the cell it leaves to
//! the cell it enters. That is a graph; without a cycle its levels, the cells
//! that need none of one another, can be solved one after the other. In a
//! cycle the face with the least `|Omega . S|` is lagged: the cell behind it
//! is solved first, with what the face carried in the sweep before.
//!
//! Provenance: ORIGINAL, over the graph of each direction in S. D. Pautz,
//! Nucl. Sci. Eng. 140 (2002) 111. No GPL-licensed source was consulted.

use crate::error::{Error, Result};
use crate::mesh::HostMesh;
use crate::radiation::dom_quad::Quadrature;
use crate::{Label, Scalar};

/// The cells of a mesh in levels, for one direction and for its opposite,
/// which takes the levels from the last to the first.
#[derive(Debug, Clone, PartialEq)]
pub struct Order {
    /// `[n_cells]` level after level.
    pub cells: Vec<Label>,
    /// `[levels + 1]` where a level starts in `cells`.
    pub start: Vec<usize>,
    /// The faces whose cell behind is solved before the cell in front.
    pub lagged: Vec<usize>,
}

/// `Omega . S` of a face, rounded as `swpDot` of `cuda/domsweep.cu` rounds it.
pub fn flux(o: [Scalar; 3], s: &crate::Vec3) -> Scalar {
    o[0] * s.x + o[1] * s.y + o[2] * s.z
}

impl Order {
    /// Number of levels.
    pub fn levels(&self) -> usize {
        self.start.len() - 1
    }

    /// The levels for the internal faces' `flux`, positive from the owner to
    /// the neighbour.
    pub fn new(hm: &HostMesh, flux: &[Scalar]) -> Self {
        let n = hm.n_cells;
        let faces = |c: usize| {
            let r = hm.cf_offset[c] as usize..hm.cf_offset[c + 1] as usize;
            hm.cf_face[r.clone()].iter().zip(&hm.cf_own[r]).map(|(f, own)| (*f as usize, *own != 0))
        };
        // The flux out of a cell through its face, and the cell across.
        let out = |f: usize, own: bool| if own { flux[f] } else { -flux[f] };
        let across = |f: usize, own: bool| (if own { hm.neighbour[f] } else { hm.owner[f] }) as usize;

        // How many of its upstream cells a cell still waits for.
        let mut waits: Vec<u32> =
            (0..n).map(|c| faces(c).filter(|(f, own)| out(*f, *own) < 0.0).count() as u32).collect();
        const NOT: usize = usize::MAX;
        let mut turn = vec![NOT; n];
        let mut row: Vec<usize> = (0..n).filter(|c| waits[*c] == 0).collect();
        let mut done = 0;
        let mut lagged = vec![false; flux.len()];
        let mut lowest = 0;
        // Where the search for a cycle stands: every cell waits for the next.
        let mut path: Vec<(usize, usize)> = Vec::new();
        let mut on_path = vec![NOT; n];
        loop {
            while done < row.len() {
                let c = row[done];
                turn[c] = done;
                done += 1;
                for (f, own) in faces(c) {
                    if out(f, own) > 0.0 && !lagged[f] {
                        let d = across(f, own);
                        waits[d] -= 1;
                        if waits[d] == 0 {
                            row.push(d);
                        }
                    }
                }
            }
            if done == n {
                break;
            }
            // Every cell left waits for another one left: walk upstream until
            // a cell comes back, and lag the weakest face between.
            while path.last().is_some_and(|(c, _)| turn[*c] != NOT) {
                on_path[path.pop().map_or(0, |(c, _)| c)] = NOT;
            }
            let mut c = match path.pop() {
                Some((c, _)) => c,
                None => {
                    while turn[lowest] != NOT {
                        lowest += 1;
                    }
                    lowest
                }
            };
            on_path[c] = NOT;
            while on_path[c] == NOT {
                on_path[c] = path.len();
                let (f, own) = faces(c)
                    .find(|(f, own)| out(*f, *own) < 0.0 && !lagged[*f] && turn[across(*f, *own)] == NOT)
                    .expect("a cell that waits has a cell it waits for");
                path.push((c, f));
                c = across(f, own);
            }
            let from = on_path[c];
            let weakest = path[from..]
                .iter()
                .map(|(_, f)| *f)
                .min_by(|a, b| flux[*a].abs().total_cmp(&flux[*b].abs()).then(a.cmp(b)))
                .expect("a cycle has a face");
            lagged[weakest] = true;
            let into = if flux[weakest] > 0.0 { hm.neighbour[weakest] } else { hm.owner[weakest] } as usize;
            for (c, _) in path.drain(from + 1..) {
                on_path[c] = NOT;
            }
            waits[into] -= 1;
            if waits[into] == 0 {
                row.push(into);
            }
        }

        // The levels: a cell comes after every neighbour whose turn was before
        // its own. Behind a lagged face that is the cell in front, which has
        // to be read before it is solved anew.
        let mut level = vec![0usize; n];
        let mut n_levels = 1;
        for &c in &row {
            level[c] = faces(c)
                .filter(|(f, _)| flux[*f] != 0.0)
                .map(|(f, own)| across(f, own))
                .filter(|d| turn[*d] < turn[c])
                .map(|d| level[d] + 1)
                .max()
                .unwrap_or(0);
            n_levels = n_levels.max(level[c] + 1);
        }
        let mut start = vec![0usize; n_levels + 1];
        level.iter().for_each(|l| start[l + 1] += 1);
        for l in 0..n_levels {
            start[l + 1] += start[l];
        }
        let mut at = start.clone();
        let mut cells = vec![0 as Label; n];
        for c in 0..n {
            cells[at[level[c]]] = c as Label;
            at[level[c]] += 1;
        }
        let lagged = (0..flux.len())
            .filter(|f| {
                let (o, d) = (level[hm.owner[*f] as usize], level[hm.neighbour[*f] as usize]);
                (flux[*f] > 0.0 && o > d) || (flux[*f] < 0.0 && d > o)
            })
            .collect();
        Self { cells, start, lagged }
    }

    /// Check the order against a direction's own fluxes, however it was made:
    /// every cell is in it once, no face joins two cells of one level, and the
    /// faces that lag are those it names. `turned`: from the last level.
    pub fn check(&self, hm: &HostMesh, flux: &[Scalar], turned: bool) -> std::result::Result<(), String> {
        let mut level = vec![-1i64; hm.n_cells];
        for l in 0..self.levels() {
            for &c in &self.cells[self.start[l]..self.start[l + 1]] {
                if std::mem::replace(&mut level[c as usize], l as i64) != -1 {
                    return Err(format!("cell {c} is in it twice"));
                }
            }
        }
        if self.cells.len() != hm.n_cells || level.contains(&-1) {
            return Err("a cell is missing from it".into());
        }
        let mut lagged = self.lagged.iter();
        for (f, &v) in flux.iter().enumerate() {
            let step = level[hm.neighbour[f] as usize] - level[hm.owner[f] as usize];
            if v == 0.0 {
                continue;
            }
            if step == 0 {
                return Err(format!("face {f} joins two cells of one level"));
            }
            if ((step > 0) != (v > 0.0)) != turned && lagged.next() != Some(&f) {
                return Err(format!("face {f} lags and is not named"));
            }
        }
        match lagged.next() {
            Some(f) => Err(format!("face {f} is named and does not lag")),
            None => Ok(()),
        }
    }
}

/// The orders of a set of directions.
#[derive(Debug, Clone)]
pub struct Orders {
    pub orders: Vec<Order>,
    /// `[directions]` which of `orders` a direction takes, and whether from
    /// its last level.
    pub of: Vec<(usize, bool)>,
}

/// The work of `0..n`, on as many threads as the machine has.
fn each<T: Send>(n: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(n).min(8);
    if threads < 2 {
        return (0..n).map(work).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut all: Vec<(usize, T)> = std::thread::scope(|s| {
        let hands: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n {
                            return mine;
                        }
                        mine.push((i, work(i)));
                    }
                })
            })
            .collect();
        hands.into_iter().flat_map(|h| h.join().expect("an order's thread")).collect()
    });
    all.sort_by_key(|(i, _)| *i);
    all.into_iter().map(|(_, t)| t).collect()
}

impl Orders {
    /// The orders of `quad`'s directions, `omega` its own rounded to the
    /// build's precision. A direction and its opposite share one; so do all
    /// whose rays cross every face the same way, unless a face lags: which one
    /// does depends on the fluxes.
    pub fn new(hm: &HostMesh, quad: &Quadrature, omega: &[[Scalar; 3]]) -> Result<Self> {
        let half = omega.len() / 2;
        let opposite = |l: usize| quad.mirror(0, quad.mirror(1, quad.mirror(2, l)));
        let fluxes = |l: usize| -> Vec<Scalar> { hm.sf.iter().map(|s| flux(omega[l], s)).collect() };
        // Octants 0 to 3 are the opposites of 7 to 4. FNV-1a over the signs.
        let signs = each(half, |l| {
            hm.sf.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, s| {
                let v = flux(omega[l], s);
                (h ^ u64::from(v > 0.0) ^ (u64::from(v < 0.0) << 1)).wrapping_mul(0x100_0000_01b3)
            })
        });
        let first: Vec<usize> = (0..half).map(|l| (0..l).find(|k| signs[*k] == signs[l]).unwrap_or(l)).collect();
        let own: Vec<usize> = (0..half).filter(|l| first[*l] == *l).collect();
        let mut orders = each(own.len(), |i| Order::new(hm, &fluxes(own[i])));
        let mut of = vec![(0, false); omega.len()];
        for l in 0..half {
            let i = own.iter().position(|k| *k == first[l]).unwrap_or(0);
            of[l].0 = i;
        }
        let more: Vec<usize> = (0..half).filter(|l| first[*l] != *l && !orders[of[*l].0].lagged.is_empty()).collect();
        for (l, order) in more.iter().zip(each(more.len(), |i| Order::new(hm, &fluxes(more[i])))) {
            of[*l].0 = orders.len();
            orders.push(order);
        }
        for l in 0..half {
            of[opposite(l)] = (of[l].0, true);
        }
        for (l, r) in each(omega.len(), |l| orders[of[l].0].check(hm, &fluxes(l), of[l].1)).into_iter().enumerate() {
            r.map_err(|why| Error::Mesh(format!("the sweep's order of direction {l} is wrong: {why} (SPEC-LIT 136.10)")))?;
        }
        Ok(Self { orders, of })
    }
}
