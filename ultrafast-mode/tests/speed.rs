// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! V7: speed, on a card that does nothing else.
//! `cargo test --release --test speed -- --ignored --nocapture`

mod common;

use std::time::Instant;

use common::{below, column, heated_column, tank_of, Gate, Tank, FLUIDS};
use ofgpu_ultrafast::solver::{Options, Solver};

/// `ofgpu-vof` (commit 060ab6a, f64, PCG with DIC, maxCo 0.4) on the same card
/// alone: steps/s on the two meshes, and wall seconds for the smaller to 0.3 s.
const THEIRS: [f64; 2] = [5.8, 0.7];
const THEIR_WALL: f64 = 119.0;

#[test]
#[ignore = "timing: needs the card for itself"]
fn v7_speed() {
    let mut g = Gate::new("V7");
    let ask = |q: &str| {
        let o = std::process::Command::new("nvidia-smi").args([q, "--format=csv,noheader"]).output();
        o.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default()
    };
    g.note(&format!("card before: {}", ask("--query-gpu=name,utilization.gpu,memory.used")));
    let others: Vec<String> = ask("--query-compute-apps=name").lines().filter(|l| l.contains("ofgpu") || l.contains("python")).map(String::from).collect();
    g.note(&format!("other solvers on it: {others:?}"));
    let go = |scale: usize, end: f64, co: f64| {
        let mut best = (0.0, 0.0f64);
        for _ in 0..3 {
            let mut s = Solver::new(column(scale, end), Options { max_co: co, ..Options::default() }).unwrap();
            let t = Instant::now();
            s.run_to(end, &mut |_| Ok(())).unwrap();
            let wall = t.elapsed().as_secs_f64();
            let rate = s.totals.steps as f64 / wall;
            if rate > best.0 {
                best = (rate, wall);
            }
        }
        best
    };
    for (scale, end, bar) in [(1, 0.3, 100.0), (2, 0.1, 25.0)] {
        let (rate, _) = go(scale, end, 0.4);
        let cells = 400_000.0 * (scale as f64).powi(3);
        g.above(&format!("{cells:.0} cells, maxCo 0.4: steps/s"), rate, bar);
        g.note(&format!("  {:.2e} cell updates/s, {:.0} times ofgpu-vof's {}", rate * cells, rate / THEIRS[scale - 1], THEIRS[scale - 1]));
    }
    for scale in [1, 2] {
        let (rate, wall) = go(scale, 0.3, Options::default().max_co);
        g.note(&format!("{} x 400000 cells to 0.3 s at the default maxCo: {wall:.3} s, {rate:.0} steps/s", scale * scale * scale));
        if scale == 1 {
            g.note(&format!("  {:.0} times faster to the same time than ofgpu-vof's {THEIR_WALL} s", THEIR_WALL / wall));
        }
    }
    g.judge(&[]);
}

/// H7: the same case with and without phase change, by turns, so that what
/// else the card does falls on both.
#[test]
#[ignore = "timing: needs the card for itself"]
fn h7_speed_with_phase_change() {
    let mut g = Gate::new("H7");
    let end = 0.3;
    for co in [0.4, Options::default().max_co] {
        let what = ["without phase change", "renewal none", "renewal breaking"];
        let mut best = [0.0f64; 3];
        for _ in 0..8 {
            for (m, best) in best.iter_mut().enumerate() {
                let case = if m > 0 { heated_column(1, end, ["", "none", "breaking"][m]) } else { column(1, end) };
                let cells = case.cells.iter().product::<usize>();
                let mut s = Solver::new(case, Options { max_co: co, ..Options::default() }).unwrap();
                if m > 0 {
                    s.set_superheats([&vec![2.0; cells], &vec![0.0; cells]]).unwrap();
                }
                let t = Instant::now();
                s.run_to(end, &mut |_| Ok(())).unwrap();
                *best = best.max(s.totals.steps as f64 / t.elapsed().as_secs_f64());
            }
        }
        for m in 0..3 {
            g.note(&format!("maxCo {co}, {}: {:.0} steps/s", what[m], best[m]));
        }
        for m in 1..3 {
            g.below(&format!("maxCo {co}, {}: slower by", what[m]), 1.0 - best[m] / best[0], 0.25);
        }
    }
    g.judge(&[]);
}

/// A lying cylinder against the box round it, moved alike, by turns: the
/// wall time of a step (THEORY.md 12.5).
#[test]
#[ignore = "timing: needs the card for itself"]
fn speed_of_a_round_tank() {
    let mut g = Gate::new("S");
    for scale in [1usize, 2] {
        let cells = [100 * scale, 64 * scale, 64 * scale];
        let h = 1.0 / cells[1] as f64;
        let size = cells.map(|n| n as f64 * h);
        for hot in [false, true] {
            let (mut best, mut steps) = ([f64::INFINITY; 2], [0; 2]);
            let mut more = 0.0;
            for _ in 0..4 {
                for (m, best) in best.iter_mut().enumerate() {
                    let end = 1.5 / scale as f64;
                    let mut t = if hot { tank_of(&FLUIDS[0], size, cells, end, "") } else { Tank { size, cells, two_d: false, end, ..Tank::default() } };
                    t.vof += &format!(
                        r#", "motion": {{ "centre": [{}, 0, 0.5], "rampTime": 0.2, "translation": {{ "z": [ {{ "amplitude": 0.03, "period": 1.2 }} ] }}, "rotation": {{ "z": [ {{ "amplitude": 3, "period": 1.7 }} ] }} }}"#,
                        0.5 * size[0]
                    );
                    if m == 1 {
                        t.vof += &format!(r#", "tank": {{ "shape": "cylinder", "axis": "x", "radius": 0.5, "length": {} }}"#, size[0]);
                    }
                    let mut s = Solver::new(t.case(), Options::default()).unwrap();
                    s.set_fractions(&below(cells, [h; 3], |_, _| 0.5)).unwrap();
                    if hot {
                        let n = cells.iter().product();
                        s.set_superheats([&vec![2.0; n], &vec![0.0; n]]).unwrap();
                    }
                    let clock = Instant::now();
                    s.run_to(end, &mut |_| Ok(())).unwrap();
                    *best = best.min(clock.elapsed().as_secs_f64() / s.totals.steps as f64);
                    steps[m] = s.totals.steps;
                    if m == 1 {
                        more = s.tank_memory() as f64 / cells.iter().product::<usize>() as f64;
                    }
                }
            }
            let n: usize = cells.iter().product();
            let what = format!("{n} cells{}: {:.2} ms a step in the box, {:.2} in the cylinder, {more:.0} bytes a cell more, {} and {} steps to {:.2} s; the ratio of a step", if hot { ", phase change" } else { "" }, 1e3 * best[0], 1e3 * best[1], steps[0], steps[1], 1.5 / scale as f64);
            g.below(&what, best[1] / best[0], 1.3);
        }
    }
    g.judge(&[]);
}
