// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! V3 and V4 against `ofgpu-vof`, whose results lie in tests/data; V5 the
//! volume and the bounds over the same runs.

mod common;

use common::{column, path, path_error, reference, run, sloshing, Gate, Run, Tank};
use ofgpu_ultrafast::case::Case;
use ofgpu_ultrafast::solver::{Options, Solver};

fn volume(g: &mut Gate, what: &str, r: &Run) {
    if r.gone() > 0.0 {
        g.note(&format!("{what}: {:.1e} of the liquid left through the open side", r.gone()));
    }
    g.below(&format!("{what}: V5 relative change of volume"), r.drift(), 1e-5);
    g.below(&format!("{what}: V5 alpha outside [0, 1]"), r.outside(), 1e-6);
    // the device's own figure, against the field it ends with
    let a = r.solver.field(r.solver.g.a[0]).unwrap();
    let out = r.solver.packed(&a).iter().fold(0.0f32, |m, v| m.max(-v).max(v - 1.0));
    assert!(f64::from(out) <= r.outside() + 1e-9);
}

#[test]
fn v3_forced_sloshing() {
    let mut g = Gate::new("V3");
    let (r50, r100) = (reference("sloshing_50x40.csv"), reference("sloshing_100x80.csv"));
    g.note(&format!("ofgpu-vof on 50 x 40 against itself on 100 x 80: {:.2} %", 100.0 * path_error(&r50, &r100).0));
    for (cells, part) in [([50, 40, 1], 1.0), ([100, 80, 1], 1.0), ([50, 40, 1], 0.25)] {
        let o = Options::default();
        let r = run(sloshing(cells), Options { max_co: part * o.max_co, ..o }, None);
        let what = format!("{} x {}, maxCo {}", cells[0], cells[1], part * o.max_co);
        g.note(&format!("{what}: {} steps, largest distance from ofgpu-vof 100 x 80 {:.2e} m", r.raw.len() - 1, path_error(&path(&r.rows), &r100).1));
        if cells[0] == 50 {
            g.below(&format!("{what}: centroid path against ofgpu-vof 50 x 40"), path_error(&path(&r.rows), &r50).0, 0.05);
        }
        g.below(&format!("{what}: centroid path against ofgpu-vof 100 x 80"), path_error(&path(&r.rows), &r100).0, 0.10);
        volume(&mut g, &what, &r);
    }
    g.judge(&[]);
}

/// A 3-D tank with an open top, moved in all six coordinates. `motion` is the
/// inside of the block.
fn moved(motion: &str) -> Case {
    Tank {
        size: [0.8, 0.6, 0.4],
        cells: [40, 30, 20],
        open: true,
        two_d: false,
        end: 2.0,
        vof: format!(r#", "motion": {{ "centre": [0.4, -0.1, 0.2], {motion} }}"#),
        regions: r#"{ "box": { "min": [-1,-1,-1], "max": [2,0.26,1] }, "alpha": 1 }"#.into(), // whole cells, as ofgpu-vof fills them
        ..Tank::default()
    }
    .case()
}

#[test]
fn v3_six_motions_together() {
    let mut g = Gate::new("V3");
    let harmonics = r#""rampTime": 0.5,
        "translation": { "x": [ { "amplitude": 0.02, "period": 1.1 } ], "y": [ { "amplitude": 0.02, "period": 0.8 } ],
                         "z": [ { "amplitude": 0.015, "period": 0.9, "phase": 40 } ] },
        "rotation": { "x": [ { "amplitude": 4, "period": 1.0 } ], "y": [ { "amplitude": 6, "period": 1.3 } ],
                      "z": [ { "amplitude": 5, "period": 1.2 }, { "amplitude": 1, "period": 0.7 } ] }"#;
    let r = run(moved(harmonics), Options::default(), None);
    let (rms, most) = path_error(&path(&r.rows), &reference("six_motions_40x30x20.csv"));
    g.note(&format!("six motions: {} steps, largest centroid distance {most:.2e} m", r.raw.len() - 1));
    g.below("six motions, 40 x 30 x 20: centroid path against ofgpu-vof", rms, 0.05);
    volume(&mut g, "six motions", &r);
    // the same poses as a table
    let at = |t: f64| -> [f64; 6] {
        let ramp = if t < 0.5 { let s = t / 0.5; s * s * s * (10.0 + s * (6.0 * s - 15.0)) } else { 1.0 };
        let s = |a: f64, p: f64, f: f64| ramp * a * (2.0 * std::f64::consts::PI * t / p + f64::to_radians(f)).sin();
        [s(0.02, 1.1, 0.0), s(0.02, 0.8, 0.0), s(0.015, 0.9, 40.0), s(4.0, 1.0, 0.0), s(6.0, 1.3, 0.0), s(5.0, 1.2, 0.0) + s(1.0, 0.7, 0.0)]
    };
    for v in &r.rows {
        for (a, b) in at(v[0]).iter().zip(&v[1..7]) {
            assert!((a - b).abs() < 1e-12, "the pose at {} s: {a} for {b}", v[0]);
        }
    }
    let table = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("motion.csv");
    let text: String = (0..=105).map(|i| 0.02 * f64::from(i)).map(|t| at(t).iter().fold(format!("{t}"), |s, v| format!("{s},{v}")) + "\n").collect();
    std::fs::write(&table, text).unwrap();
    let b = run(moved(&format!("\"table\": {:?}", table.to_str().unwrap())), Options::default(), None);
    g.below("six motions from a table: centroid path against the harmonics", path_error(&path(&b.rows), &path(&r.rows)).0, 0.01);
    g.judge(&[]);
}

#[test]
fn v4_collapsing_column() {
    let mut g = Gate::new("V4");
    let there = reference("column_100x80x50.csv");
    for co in [Options::default().max_co, 0.4] {
        let r = run(column(1, 0.3), Options { max_co: co, ..Options::default() }, None);
        let what = format!("column 100 x 80 x 50, maxCo {co}");
        let (rms, most) = path_error(&path(&r.rows), &there);
        g.note(&format!("{what}: {} steps, centroid path {:.2} % of its excursion", r.raw.len() - 1, 100.0 * rms));
        g.below(&format!("{what}: largest centroid distance / 1 m"), most, 0.02);
        volume(&mut g, &what, &r);
    }
    g.judge(&[]);
}

/// Front of the water on the floor, as `ofgpu-vof -surge` has it: the last
/// cell half full and the point between it and the next where half is met.
fn front(s: &Solver) -> f64 {
    let a = s.field(s.g.a[0]).unwrap();
    let (n, h) = (s.case.cells[0], s.case.spacing()[0]);
    let x = |i: usize| (i as f64 + 0.5) * h;
    let v = |i: usize| f64::from(a[s.index(i, 0, 0)]);
    let i = (0..n).rev().find(|i| v(*i) >= 0.5).expect("some water");
    if i + 1 == n { x(i) } else { x(i) + h * ((v(i) - 0.5) / (v(i) - v(i + 1))).clamp(0.0, 1.0) }
}

#[test]
fn v4_dam_break() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let read = |p: &str| std::fs::read_to_string(root.join(p)).unwrap();
    let there: Vec<(f64, f64)> = read("tests/data/dam_front_60x36.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split_once(',').map(|(t, x)| (t.parse().unwrap(), x.parse().unwrap())).unwrap())
        .collect();
    let mut g = Gate::new("V4");
    for co in [Options::default().max_co, 0.4] {
        for cells in [[60, 36, 1], [120, 72, 1]] {
            let mut case = Case::read(&root.join("../cases/damBreak.jsonc")).unwrap();
            case.set_cells(cells).unwrap();
            let mut s = Solver::new(case, Options { max_co: co, ..Options::default() }).unwrap();
            let mut fronts = vec![(0.0, front(&s))];
            let (mut worst, mut line) = (0.0f64, String::new());
            for (t, x) in there.iter().filter(|r| r.1 < 0.24) {
                s.run_to(*t, &mut |_| Ok(())).unwrap();
                let f = front(&s);
                worst = worst.max((f / x - 1.0).abs());
                line += &format!(" {:.0}ms {:.1}/{:.1}", 1e3 * t, 1e3 * f, 1e3 * x);
                fronts.push((*t, f));
            }
            let what = format!("dam break {} x {}, maxCo {co}", cells[0], cells[1]);
            g.note(&format!("{what}: front mm, here/ofgpu-vof 60 x 36:{line}"));
            g.below(&format!("{what}: front against ofgpu-vof"), worst, 0.05);
            // The experiment, whose clock is known only from Z = 1.44 on.
            let (a, n) = (0.05, 2f64.sqrt());
            let when = |z: f64| {
                let i = fronts.iter().position(|f| f.1 / a >= z)?;
                let (p, q) = (fronts[i.checked_sub(1)?], fronts[i]);
                Some((p.0 + (z * a - p.1) / (q.1 - p.1) * (q.0 - p.0)) * n * (common::G / a).sqrt())
            };
            let zero = when(1.44).unwrap() - 1.19;
            let (mut sum, mut count) = (0.0f64, 0.0);
            for l in read("../reference/martin_moyce_1952/surge_front.csv").lines().filter(|l| l.starts_with("2.25,0,") || l.starts_with("1.125,0,")) {
                let v: Vec<f64> = l.split(',').map(|w| w.parse().unwrap()).collect();
                if let Some(t) = when(v[2]) {
                    if v[2] > 1.45 {
                        sum += (t - zero) / v[3] - 1.0;
                        count += 1.0;
                    }
                }
            }
            g.note(&format!("{what}: time to reach a station against Martin and Moyce's mean records, on average {:+.1} %", 100.0 * sum / count));
        }
    }
    g.judge(&[]);
}
