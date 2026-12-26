// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! V6: a mirrored case gives the mirrored result, the graph gives what the
//! kernels launched one by one give, and a second run gives the first: all bit
//! for bit.

mod common;

use common::{run, sloshing, Gate, Run, Tank};
use ofgpu_ultrafast::case::Case;
use ofgpu_ultrafast::solver::Options;

/// A column off the middle in x and in z, in a tank that rolls, pitches and
/// sways. `s` mirrors x and z.
fn tank(n: [usize; 3], s: [f64; 2], open: bool, hot: bool) -> (Case, Vec<f32>) {
    let size = [n[0] as f64 / 32.0, n[1] as f64 / 32.0, n[2] as f64 / 32.0];
    let mut t = Tank {
        size, cells: n, open, two_d: false, end: if hot { 2.5 } else { 0.6 },
        vof: format!(
            r#", "motion": {{ "centre": [{}, 0, {}], "rampTime": 0.1,
               "translation": {{ "x": [ {{ "amplitude": {}, "period": 0.7 }} ], "z": [ {{ "amplitude": {}, "period": 0.9 }} ] }},
               "rotation": {{ "z": [ {{ "amplitude": {}, "period": 0.8 }} ], "x": [ {{ "amplitude": {}, "period": 0.6 }} ] }} }}"#,
            0.5 * size[0], 0.5 * size[2], 0.02 * s[0], 0.01 * s[1], 4.0 * s[0], 3.0 * s[1]
        ),
        ..Tank::default()
    };
    if hot {
        t.phase = [r#", "cp": 4182, "kappa": 0.6"#.into(), r#", "cp": 1005, "kappa": 0.026"#.into()];
        t.vof += r#", "phaseChange": { "model": "InterfaceHeat", "TSat": 350, "latentHeat": 2.26e6, "renewal": "breaking" }"#;
        t.t = Some(352.0);
    }
    let a = common::below(n, [1.0 / 32.0; 3], |x, z| {
        // the function is mirrored about the middle, exactly on this mesh
        let (x, z) = (if s[0] < 0.0 { size[0] - x } else { x }, if s[1] < 0.0 { size[2] - z } else { z });
        if x < 0.4 * size[0] && z < 0.6 * size[2] { 0.7 * size[1] } else { 0.2 * size[1] }
    });
    (t.case(), a)
}

/// Largest difference of two runs' last states, the second mirrored, and
/// whether every bit agrees.
fn differ(a: &Run, b: &Run, flip: [bool; 2]) -> (f64, bool) {
    let (s, n) = (&a.solver, a.solver.case.cells);
    let (mut most, mut same) = (0.0f64, a.raw.len() == b.raw.len());
    let three = s.g.three == 1;
    let fields = |s: &ofgpu_ultrafast::solver::Solver, f: usize| s.field([s.g.a[0], s.g.p, s.g.q[0][0], s.g.q[0][1], s.g.q[0][2]][f]).unwrap();
    for f in 0..if three { 5 } else { 4 } {
        let (x, y) = (fields(s, f), fields(&b.solver, f));
        let up = |d: usize| usize::from(f == d + 2);
        for k in 0..n[2] + if three { up(2) } else { 0 } {
            for j in 0..n[1] + up(1) {
                for i in 0..n[0] + up(0) {
                    let i2 = if flip[0] { n[0] + up(0) - 1 - i } else { i };
                    let k2 = if flip[1] { n[2] + up(2) - 1 - k } else { k };
                    let sign = if (f == 2 && flip[0]) || (f == 4 && flip[1]) { -1.0 } else { 1.0 };
                    let (p, q) = (x[s.index(i, j, k)], sign * y[s.index(i2, j, k2)]);
                    same &= p == q;
                    most = most.max(f64::from((p - q).abs()));
                }
            }
        }
    }
    for (x, y) in a.raw.iter().zip(&b.raw) {
        same &= [0, 10, 12, 14, 15, 16, 18].iter().all(|c| x.v[*c] == y.v[*c]);
    }
    (most, same)
}

#[test]
fn v6_exactness() {
    let mut g = Gate::new("V6");
    let o = Options::default();
    for (n, open) in [([48, 40, 24], true), ([45, 33, 27], false)] {
        let go = |s: [f64; 2], graph: bool| {
            let (c, a) = tank(n, s, open, false);
            run(c, Options { graph, ..o }, Some(&a))
        };
        let first = go([1.0, 1.0], true);
        let what = format!("{n:?}, {} steps", first.raw.len() - 1);
        let mut row = |name: &str, r: Run, flip| {
            let (d, same) = differ(&first, &r, flip);
            g.below(&format!("{what}, {name}: largest difference{}", if same { ", every bit equal" } else { ", BITS DIFFER" }), d, 0.0);
            assert!(same || d > 0.0, "{name}: rows differ where the fields do not");
        };
        row("mirrored in x", go([-1.0, 1.0], true), [true, false]);
        row("mirrored in z", go([1.0, -1.0], true), [false, true]);
        row("mirrored in both", go([-1.0, -1.0], true), [true, true]);
        row("again", go([1.0, 1.0], true), [false, false]);
        row("-noGraph", go([1.0, 1.0], false), [false, false]);
    }
    let two = |graph| run(sloshing([50, 40, 1]), Options { graph, ..o }, None);
    let (d, same) = differ(&two(true), &two(false), [false, false]);
    g.below(&format!("sloshingTank, -noGraph: largest difference{}", if same { ", every bit equal" } else { ", BITS DIFFER" }), d, 0.0);
    assert!(same);
    g.judge(&[]);
}

/// The same with phase change, for longer than a natural period, so that the
/// surface breaks and is renewed by it.
#[test]
fn v6_exactness_of_evaporation() {
    let mut g = Gate::new("V6");
    for (n, open) in [([48, 40, 24], true), ([45, 33, 27], false)] {
        let go = |s: [f64; 2], graph: bool| {
            let (c, a) = tank(n, s, open, true);
            run(c, Options { graph, ..Options::default() }, Some(&a))
        };
        let first = go([1.0, 1.0], true);
        let end = first.raw[first.raw.len() - 1].v;
        assert!(end[43] > 0.0 && end[25] > 0.0, "nothing broke or evaporated: {end:?}");
        g.note(&format!("{n:?}: {} steps, the surface broke for {:.2} s", first.raw.len() - 1, end[43]));
        for (name, s, graph) in [("mirrored in x", [-1.0, 1.0], true), ("mirrored in z", [1.0, -1.0], true), ("again", [1.0, 1.0], true), ("-noGraph", [1.0, 1.0], false)] {
            let r = go(s, graph);
            let (mut d, same) = differ(&first, &r, [s[0] < 0.0, s[1] < 0.0]);
            for (x, y) in first.raw.iter().zip(&r.raw) {
                d = (24..44).fold(d, |d, c| d.max((x.v[c] - y.v[c]).abs()));
            }
            g.below(&format!("{n:?}, {name}: largest difference of fields and history{}", if same { ", every bit equal" } else { ", BITS DIFFER" }), d, 0.0);
        }
    }
    // The age is brought from a place whose rounding is not its mirror image's
    // (THEORY.md 10); the flow alone is exact.
    let known = ["[48, 40, 24]", "[45, 33, 27]"].map(|n| ["x", "z"].map(|d| format!("{n}, mirrored in {d}: largest difference of fields and history, BITS DIFFER")));
    g.judge(&known.iter().flatten().map(String::as_str).collect::<Vec<_>>());
}
