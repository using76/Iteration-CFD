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

use common::{column, heated_column, Gate};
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
        let mut best = [0.0f64; 2];
        let mut memory = [0.0f64; 2];
        for _ in 0..8 {
            for heat in [false, true] {
                let case = if heat { heated_column(1, end) } else { column(1, end) };
                let cells = case.cells.iter().product::<usize>();
                let mut s = Solver::new(case, Options { max_co: co, ..Options::default() }).unwrap();
                if heat {
                    s.set_superheats([&vec![2.0; cells], &vec![0.0; cells]]).unwrap();
                }
                let t = Instant::now();
                s.run_to(end, &mut |_| Ok(())).unwrap();
                let rate = s.totals.steps as f64 / t.elapsed().as_secs_f64();
                best[usize::from(heat)] = best[usize::from(heat)].max(rate);
                memory[usize::from(heat)] = s.memory() as f64 / cells as f64;
            }
        }
        g.note(&format!("maxCo {co}: {:.0} steps/s without phase change, {:.0} with it; {:.0} and {:.0} bytes a cell", best[0], best[1], memory[0], memory[1]));
        g.below(&format!("maxCo {co}: slower by"), 1.0 - best[1] / best[0], 0.25);
    }
    g.judge(&[]);
}
