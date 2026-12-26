// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Walls with a history (THEORY.md 16; cuda/wall.h): the modes of the slab of
//! fluid beside a wall, and the list of the cells that touch one.

use std::f64::consts::PI;

use crate::abi::{Level, Outside, Skin, Wall, FIRST, MODES};
use crate::case::{Behind, Case, Side, Thermal};

/// The response of a slab of depth L, insulated on its far side, to its wall:
/// after a step of the wall by 1 K the fluid lacks the share `share[n]` of
/// L rho cp for the mode `n`, which decays with `rate[n]` a/L^2.
#[derive(Debug, Clone, PartialEq)]
pub struct Modes {
    pub rate: [f64; MODES],
    pub share: [f64; MODES],
    /// What a unit of heat conducted in at the far side, as the rise of the
    /// slab's mean, takes from the mode; that of a lump is nearly 0.
    pub far: [f64; FIRST],
    /// The share of all modes beyond: the wall's own film, without delay.
    pub rest: f64,
}

/// The slab's modes are sin(x z/L), x = pi (n + 1/2), with the shares 2/x^2.
/// The first [`FIRST`] are themselves. Each lump takes twice as many as the one
/// before, with the sum of their shares W and the rate x^2 of x = 2 ln 2/(pi W):
/// then a row of such lumps gives, in the mean over the logarithm of the
/// time, the half space's heat 2 sqrt(a t/pi) exactly.
pub fn modes() -> Modes {
    let own = |n: usize| PI * (n as f64 + 0.5);
    let mut m = Modes { rate: [0.0; MODES], share: [0.0; MODES], far: [0.0; FIRST], rest: 1.0 };
    for n in 0..FIRST {
        (m.rate[n], m.share[n]) = (own(n).powi(2), 2.0 / own(n).powi(2));
        m.far[n] = if n % 2 == 0 { own(n) } else { -own(n) };
    }
    let mut from = FIRST;
    for n in FIRST..MODES {
        let w: f64 = (from..2 * from).map(|k| 2.0 / own(k).powi(2)).sum();
        (m.rate[n], m.share[n]) = ((2.0 * 2f64.ln() / (PI * w)).powi(2), w);
        from *= 2;
    }
    m.rest -= m.share.iter().sum::<f64>();
    m
}

/// One wall as a history has it: a side of the box, or the tank's.
#[derive(Debug, Clone)]
pub struct Patch {
    pub name: String,
    pub outside: Outside,
    /// K from the saturation the run starts at; NaN: the fluid's.
    pub start: f32,
}

/// Does any wall of the case have a history, or may boil? All its walls through which heat
/// passes are then solved with theirs, so that the heat of each is known.
pub fn with_history(case: &Case) -> bool {
    case.heat.as_ref().is_some_and(|q| q.boiling.is_some()) || walls(case).iter().any(|w| matches!(w.1, Thermal::Behind(_)))
}

fn walls(case: &Case) -> Vec<(String, Thermal)> {
    let Some(q) = &case.heat else { return Vec::new() };
    match &case.tank {
        Some(t) => vec![("tank".into(), t.wall)],
        None => (0..6).map(|s| (case.side_names[s].clone(), if case.sides[s] == Side::Wall { q.sides[s] } else { Thermal::Insulated })).collect(),
    }
}

/// The patches in the order of the history's columns, and which of them each
/// side of the box is. Sides of one name and one condition are one patch.
pub fn patches(case: &Case) -> (Vec<Patch>, [Option<usize>; 6]) {
    let (mut out, mut of): (Vec<Patch>, _) = (Vec::new(), [None; 6]);
    if !with_history(case) {
        return (out, of);
    }
    let t_sat = case.heat.as_ref().map_or(0.0, |q| q.t_sat);
    for (s, (name, t)) in walls(case).into_iter().enumerate() {
        let from = |t: f64| (t - t_sat) as f32;
        let mut o = Outside { kind: 0, layer: 0, q: 0.0, h: 0.0, t: 0.0, cap: 0.0 };
        let mut start = f32::NAN;
        let mut outside = |t: Behind| match t {
            Behind::Held(t) => start = from(t),
            Behind::Flux(q) => (o.kind, o.q) = (1, q as f32),
            Behind::Film(h, t) => (o.kind, o.h, o.t) = (2, h as f32, from(t)),
        };
        match t {
            Thermal::Insulated | Thermal::Inflow(_) => continue,
            Thermal::Held(t) => outside(Behind::Held(t)),
            Thermal::Flux(q) => outside(Behind::Flux(q)),
            Thermal::Behind(b) => {
                outside(b.behind);
                (o.layer, o.cap) = (i32::from(b.layer), b.capacity as f32);
                if let Some(t) = b.start {
                    start = from(t);
                }
            }
        }
        let same = out.iter().position(|p| p.name == name);
        of[s] = Some(same.unwrap_or(out.len()));
        if same.is_none() {
            out.push(Patch { name, outside: o, start });
        }
    }
    (out, of)
}

/// The faces of the walls with the cells beside them, for a box.
pub fn of_box(n: [usize; 3], l: &Level, h: [f64; 3], (list, of): &(Vec<Patch>, [Option<usize>; 6])) -> Vec<Skin> {
    let mut out = Vec::new();
    for (s, p) in of.iter().enumerate().filter_map(|(s, p)| p.map(|p| (s, p))) {
        let d = s / 2;
        let (e, f) = ((d + 1) % 3, (d + 2) % 3);
        for b in 0..n[f] {
            for a in 0..n[e] {
                let mut at = [0; 3];
                (at[d], at[e], at[f]) = (if s % 2 == 1 { n[d] - 1 } else { 0 }, a, b);
                let id: i32 = (0..3).map(|d| at[d] as i32 * l.s[d]).sum();
                let next = if n[d] > 1 { if s % 2 == 1 { id - l.s[d] } else { id + l.s[d] } } else { -1 };
                out.push(Skin { id, inner: -1, next, dir: s as i32, patch: p as i32, area: (1.0 / h[d]) as f32, ..blank(list[p].start) });
            }
        }
    }
    out
}

fn blank(start: f32) -> Skin {
    Skin { y: [[0.0; MODES]; 2], t: start, t0: start, wet: -1.0, area: 0.0, id: -1, inner: -1, next: -1, dir: 0, patch: 0 }
}

/// The same for a tank that is not its box: a face for every cell that a wall
/// cuts, and one for each closed side of the others. A cell of less than half
/// its size has too little fluid to hold a layer: the next one inward joins it.
pub fn of_tank(cells: &[Wall], cap: &[f32], open: &[Vec<f32>; 3], l: &Level, h: [f64; 3], two_d: bool, list: &[Patch]) -> Vec<Skin> {
    let mut out = Vec::new();
    let Some(p) = list.first() else { return out };
    let at = |id: i32| [id % l.s[1], id % l.s[2] / l.s[1], id / l.s[2]];
    // The cell next to `id` through its face of the side `s`, if there is one.
    let through = |id: i32, s: usize| {
        let d = s / 2;
        let face = if s % 2 == 1 { id + l.s[d] } else { id };
        let to = if s % 2 == 1 { id + l.s[d] } else { id - l.s[d] };
        let inside = if s % 2 == 1 { at(id)[d] + 1 < l.n[d] } else { at(id)[d] > 0 };
        (inside && open[d][face as usize] > 0.0 && cap[to as usize] > 0.0).then_some(to)
    };
    for w in cells.iter().filter(|w| w.layer == 0 && w.area > 0.0) {
        let mut put = |s: usize, area: f64| {
            let back = s ^ 1; // away from the wall
            let inner = if cap[w.id as usize] < 0.5 { through(w.id, back) } else { None };
            let next = through(inner.unwrap_or(w.id), back);
            out.push(Skin { id: w.id, inner: inner.unwrap_or(-1), next: next.unwrap_or(-1), dir: s as i32, area: area as f32, ..blank(p.start) });
        };
        if w.m != [0.0; 3] {
            let d = (0..3).fold(0, |m, d| if w.m[d].abs() > w.m[m].abs() { d } else { m });
            put(2 * d + usize::from(w.m[d] > 0.0), f64::from(w.area));
            continue;
        }
        let solid = |s: usize| {
            let (d, c) = (s / 2, at(w.id));
            let to = if s % 2 == 1 { w.id + l.s[d] } else { w.id - l.s[d] };
            let inside = if s % 2 == 1 { c[d] + 1 < l.n[d] } else { c[d] > 0 };
            !inside || cap[to as usize] == 0.0
        };
        let shut: Vec<usize> = (0..if two_d { 4 } else { 6 }).filter(|s| solid(*s)).collect();
        let whole: f64 = shut.iter().map(|s| 1.0 / h[s / 2]).sum();
        for s in &shut {
            put(*s, f64::from(w.area) / h[s / 2] / whole);
        }
        if shut.is_empty() { // a sliver's wall that this cell was given
            put(0, f64::from(w.area));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wall of fixed temperature: the modes against the half space's heat,
    /// 2 sqrt(x/pi) of L rho cp dT with x = a t/L^2, from the last lump's time
    /// to where the slab's far side is felt.
    #[test]
    fn modes_make_the_half_space() {
        let m = modes();
        assert!((m.share.iter().sum::<f64>() + m.rest - 1.0).abs() < 1e-12 && m.rest > 0.0 && m.rest < 2e-5);
        assert!(m.rate.windows(2).all(|w| w[1] > w[0]));
        let mut worst = 0.0f64;
        for i in 0..=400 {
            let x = 1e-8 * 1e7f64.powf(f64::from(i) / 400.0);
            let q = m.rest + (0..MODES).map(|n| m.share[n] * -(-m.rate[n] * x).exp_m1()).sum::<f64>();
            worst = worst.max((q / (2.0 * (x / PI).sqrt()) - 1.0).abs());
        }
        println!("largest error of the modes {worst:.4}");
        assert!(worst < 0.0125, "{worst}");
    }
}
