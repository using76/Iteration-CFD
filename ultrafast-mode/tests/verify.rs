// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The gates of `verify` (THEORY.md 11): V1, every figure of a report again
//! from the two histories; V3, planted faults, none of which may pass as
//! agreement; and what a plain run writes left as it is.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use ofgpu_ultrafast::compare::{compare, ALIKE, End, Table, What};

const FAST: &str = env!("CARGO_BIN_EXE_ofgpu-ultrafast");
const CASE: &str = "../cases/sloshingTank.jsonc";

fn place(name: &str) -> PathBuf {
    let p = Path::new(env!("CARGO_TARGET_TMPDIR")).join("verify").join(name);
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// The stand-in for `ofgpu-vof`, compiled once.
fn stand_in() -> &'static Path {
    static DONE: OnceLock<PathBuf> = OnceLock::new();
    DONE.get_or_init(|| {
        let exe = place("stand_in").join("ofgpu-vof.exe");
        let s = Command::new("rustc").args(["--edition", "2021", "tests/stand_in/vof.rs", "-o"]).arg(&exe).status().expect("rustc");
        assert!(s.success());
        exe
    })
}

/// The same as a build that knows the law of a breaking surface: `verify` finds
/// the name of its column in the program.
fn newer_stand_in() -> &'static Path {
    static DONE: OnceLock<PathBuf> = OnceLock::new();
    DONE.get_or_init(|| {
        let exe = stand_in().with_file_name("newer.exe");
        let program = [&std::fs::read(stand_in()).unwrap()[..], b"breakingLoss"].concat();
        std::fs::write(&exe, program).unwrap();
        exe
    })
}

/// A small tank of nitrogen that evaporates, open at the top.
fn nitrogen(dir: &Path) -> PathBuf {
    let p = dir.join("nitrogen.jsonc");
    let text = r#"{ "name": "nitrogen", // a remark
      "mesh": { "kind": "cartesian", "bounds": { "min": [0,0,0], "max": [1.2,0.8,0.8] }, "cells": [24,16,16],
        "boundaries": { "xmin": "x0", "xmax": "x1", "ymin": "y0", "ymax": "top", "zmin": "z0", "zmax": "z1" } },
      "physics": { "gravity": [0,-9.81,0], "buoyancy": "densityRatio" },
      "vof": { "phases": [ { "name": "LN2", "rho": 806.1, "mu": 1.6e-4, "cp": 2041, "kappa": 0.146 },
                           { "name": "GN2", "rho": 4.612, "mu": 5.4e-6, "cp": 1124, "kappa": 0.0075 } ], "sigma": 0,
        "phaseChange": { "model": "InterfaceHeat", "TSat": 77.355, "latentHeat": 1.992e5 },
        "motion": { "centre": [0.6,0,0.4], "rampTime": 1, "rotation": { "z": [ { "amplitude": 2, "period": 1.403 } ] } } },
      "patches": [ { "match": "top", "kind": "open", "p": { "type": "fixedValue", "value": 0 } }, { "match": ".*", "kind": "wall" } ],
      "initial": { "U": [0,0,0], "p": 0, "alpha": 0, "T": 77.355,
        "regions": [ { "box": { "min": [-1,-1,-1], "max": [2,0.4,2] }, "alpha": 1, "T": 79.355 } ] },
      "run": { "endTime": 2 } }"#;
    std::fs::write(&p, text).unwrap();
    p
}

fn plain(case: &Path, until: &str, max_co: &str, out: &Path) -> String {
    let r = Command::new(FAST).arg(case).args(["-endTime", until, "-maxCo", max_co, "-out"]).arg(out).output().unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    std::fs::read_to_string(out.join("tankHistory.csv")).unwrap()
}

struct Outcome {
    whole: bool,
    said: String,
    md: String,
    csv: String,
}

/// `verify` against a stand-in that hands over `history`.
fn verify(case: &Path, until: &str, out: &Path, history: &str, how: &str, more: &[&str]) -> Outcome {
    verify_by(stand_in(), case, until, out, history, how, more)
}
fn verify_by(with: &Path, case: &Path, until: &str, out: &Path, history: &str, how: &str, more: &[&str]) -> Outcome {
    let given = out.join("given.csv");
    std::fs::write(&given, history).unwrap();
    let r = Command::new(FAST).arg("verify").arg(case).arg("-with").arg(with).args(["-until", until, "-out"]).arg(out).args(more)
        .env("STAND_IN", how).env("STAND_IN_HISTORY", &given).env("STAND_IN_RUNS", out.join("runs"))
        .output().unwrap();
    let read = |n: &str| std::fs::read_to_string(out.join(n)).unwrap_or_default();
    let said = format!("{}{}", String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr));
    Outcome { whole: r.status.success(), said, md: read("verify.md"), csv: read("verify.csv") }
}
fn runs(out: &Path) -> String {
    std::fs::read_to_string(out.join("runs")).unwrap_or_default()
}

/// `history` with one column changed row by row.
fn edit(history: &str, column: &str, f: impl Fn(f64, f64) -> f64) -> String {
    let c = history.lines().next().unwrap().split(',').position(|n| n == column).unwrap();
    let mut out = String::new();
    for (i, l) in history.lines().enumerate() {
        let mut w: Vec<String> = l.split(',').map(String::from).collect();
        if i > 0 {
            w[c] = format!("{:e}", f(w[0].parse().unwrap(), w[c].parse().unwrap()));
        }
        out += &(w.join(",") + "\n");
    }
    out
}

/// `history` without some of its columns.
fn without(history: &str, names: &[&str]) -> String {
    let head: Vec<&str> = history.lines().next().unwrap().split(',').collect();
    let keep = |l: &str| l.split(',').zip(&head).filter(|(_, n)| !names.contains(n)).map(|(w, _)| w).collect::<Vec<_>>().join(",");
    history.lines().map(|l| keep(l) + "\n").collect()
}

fn verdicts(csv: &str) -> Vec<(String, String)> {
    csv.lines().skip(1).filter(|l| !l.starts_with("wall")).map(|l| {
        let w: Vec<&str> = l.split(',').collect();
        (w[0].to_string(), w[10].to_string())
    }).collect()
}

// V1. Nothing below is taken from src/compare.rs: it follows THEORY.md 11.

/// Column by name, straight between the rows, by a walk along the file.
fn sampled(file: &Path, name: &str, times: &[f64]) -> Option<Vec<f64>> {
    let text = std::fs::read_to_string(file).unwrap();
    let mut lines = text.lines();
    let c = lines.next()?.split(',').position(|n| n == name)?;
    let rows: Vec<(f64, f64)> = lines.map(|l| {
        let w: Vec<&str> = l.split(',').collect();
        (w[0].parse().unwrap(), w[c].parse().unwrap())
    }).collect();
    let mut i = 0;
    Some(times.iter().map(|t| {
        while i + 2 < rows.len() && rows[i + 1].0 < *t {
            i += 1;
        }
        let ((t0, a), (t1, b)) = (rows[i], rows[i + 1]);
        let s = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
        a * (1.0 - s) + b * s
    }).collect())
}

/// rms, largest and the first time above 5 % of a list of shares.
fn over(shares: &[f64], times: &[f64]) -> [f64; 3] {
    let rms = (shares.iter().map(|d| d * d).sum::<f64>() / shares.len() as f64).sqrt();
    let first = shares.iter().position(|d| *d > 0.05).map_or(-1.0, |i| times[i]);
    [rms, shares.iter().cloned().fold(0.0, f64::max), first]
}

/// quantity -> [fast, other, difference, scale, rms, largest, parted]
fn again(out: &Path, t: f64) -> Vec<(&'static str, [f64; 7])> {
    let files = [out.join("fast/tankHistory.csv"), out.join("accurate/case_jsonc/tankHistory.csv")];
    let times: Vec<f64> = (0..=4000).map(|i| t * i as f64 / 4000.0).collect();
    let get = |m: usize, n: &str| sampled(&files[m], n, &times);
    let both = |n: &str| Some([get(0, n)?, get(1, n)?]);
    let mut rows = Vec::new();
    let mut add = |name, v: [f64; 2], scale: f64, d: Vec<f64>, at: &[f64]| {
        let [rms, largest, first] = over(&d.iter().map(|d| d.abs() / scale).collect::<Vec<_>>(), at);
        rows.push((name, [v[0], v[1], v[0] - v[1], scale, rms, largest, first]));
    };
    let c = ["cx", "cy", "cz"].map(|n| both(n).unwrap());
    let n = times.len();
    let far = |m: usize| (0..n).map(|i| c.iter().map(|c| (c[m][i] - c[m][0]).powi(2)).sum::<f64>().sqrt()).fold(0.0, f64::max);
    let path = [far(0), far(1)];
    add("centroidPath", path, path[1], (0..n).map(|i| c.iter().map(|c| (c[0][i] - c[1][i]).powi(2)).sum::<f64>().sqrt()).collect(), &times);
    for (d, name) in ["excursionX", "excursionY", "excursionZ"].into_iter().enumerate() {
        let e = [0, 1].map(|m| c[d][m].iter().map(|v| (v - c[d][m][0]).abs()).fold(0.0, f64::max));
        let scale = if e[1] < 0.01 * path[1] { path[1] } else { e[1] };
        add(name, e, scale, (0..n).map(|i| c[d][0][i] - c[d][1][i]).collect(), &times);
    }
    let minus = |v: &[Vec<f64>; 2]| (0..v[0].len()).map(|i| v[0][i] - v[1][i]).collect::<Vec<_>>();
    let v = both("liquidVolume").unwrap();
    add("liquidVolume", [v[0][n - 1], v[1][n - 1]], v[1][0], minus(&v), &times);
    let v = both("interfaceArea").unwrap();
    let mean = [0, 1].map(|m| v[m].iter().sum::<f64>() / n as f64);
    add("interfaceArea", mean, mean[1], minus(&v), &times);
    if let Some(v) = both("evaporatedMass") {
        let last = [v[0][n - 1], v[1][n - 1]];
        add("evaporatedMass", last, last[1].abs(), minus(&v), &times);
        let part: Vec<f64> = (1..=20).map(|i| t * i as f64 / 20.0).collect();
        let rate = [0, 1].map(|m| (1..=20).map(|i| (v[m][200 * i] - v[m][200 * (i - 1)]) / (t / 20.0)).collect::<Vec<_>>());
        add("evaporationRate", last.map(|m| m / t), last[1].abs() / t, minus(&rate), &part);
    }
    rows
}

/// Compares both files of a report with the figures worked out above.
fn check_report(name: &str, out: &Path, r: &Outcome) {
    let t: f64 = r.csv.lines().nth(1).unwrap().split(',').nth(9).unwrap().parse().unwrap();
    let table: Vec<Vec<&str>> = r.md.lines().filter(|l| l.starts_with("| ")).map(|l| l.split('|').map(str::trim).collect()).collect();
    let mut worst = 0.0f64;
    let mut seen = 0;
    for line in r.csv.lines().skip(1).filter(|l| !l.starts_with("wall")) {
        let w: Vec<&str> = line.split(',').collect();
        // z of a 2-D case is not in the report.
        let want = again(out, t).into_iter().find(|a| a.0 == w[0]).unwrap_or_else(|| panic!("{}", w[0])).1;
        for (k, (word, want)) in w[2..9].iter().zip(want).enumerate() {
            let got: f64 = if word.is_empty() { -1.0 } else { word.parse().unwrap() };
            // The difference of two figures rounds as they do, not as itself.
            let size = if k == 2 { want.abs().max(1e-9 * w[3].parse::<f64>().unwrap().abs()) } else { want.abs() };
            // Along an axis on which nothing moves both are rounding: 1e-13 is let be.
            let off = (got - want).abs() / size.max(1e-7);
            assert!(off < 1e-6, "{name} {} column {k}: {got} and {want} again", w[0]);
            worst = worst.max(off);
        }
        // The same figures as the page shows them: 4 digits, percent 2.
        let row = &table[1 + seen];
        let k = if w[1] == "m" { 1e3 } else { 1.0 };
        for (cell, want, digits) in [(2, k * want[0], 1e-3), (3, k * want[1], 1e-3), (4, k * want[2], 1e-3), (5, 100.0 * want[4], 0.06), (6, 100.0 * want[5], 0.06)] {
            let text = row[cell].trim_end_matches(" %");
            if text.starts_with('<') {
                assert!(want < 1e-3 + 1e-9);
            } else {
                let got: f64 = text.parse().unwrap();
                assert!((got - want).abs() <= digits * want.abs() + 1e-12, "{name} {}: the page says {got}, again {want}", w[0]);
            }
        }
        seen += 1;
    }
    assert_eq!(table.len(), 1 + seen + 8, "{name}: tables of another shape:\n{}", r.md);
    println!("V1 {name}: {seen} quantities again from the two files, at most {worst:.1e} off (bar 1e-6)");
}

#[test]
fn v1_every_figure_comes_again_from_the_two_files() {
    for (name, end, co) in [("water", "2.5", "0.7"), ("nitrogen", "2", "0.7")] {
        let out = place(&format!("v1_{name}"));
        let case = if name == "water" { CASE.into() } else { nitrogen(&out) };
        // Another step makes a history that differs in every figure.
        let other = plain(&case, end, co, &out.join("other"));
        let r = verify(&case, end, &out, &other, "", &["-lang", "en"]);
        assert!(r.whole, "{}", r.said);
        check_report(name, &out, &r);
        // A plain run writes the same bytes as the run inside verify.
        plain(&case, end, "2", &out.join("plain"));
        let bytes = |run: &str| std::fs::read(out.join(run).join("tankHistory.csv")).unwrap();
        assert!(bytes("plain") == bytes("fast"));
        assert_eq!(std::fs::read_to_string(out.join("accurate/case_jsonc/tankHistory.csv")).unwrap(), other, "verify changed the other's history");
    }
}

#[test]
fn v3_planted_faults_never_pass_as_agreement() {
    let out = place("v3");
    let case = Path::new(CASE);
    let good = plain(case, "1", "2", &out.join("good"));
    let mut n = 0;
    let mut dir = || {
        n += 1;
        place(&format!("v3_{n}"))
    };
    let far = good.lines().skip(1).map(|l| (l.split(',').nth(11).unwrap().parse::<f64>().unwrap() - 0.5).abs()).fold(0.0, f64::max);
    let withheld = |r: &Outcome| !r.whole && !verdicts(&r.csv).is_empty() && verdicts(&r.csv).iter().all(|v| v.1 == "withheld");

    let r = verify(case, "1", &dir(), &good, "", &[]);
    assert!(r.whole && verdicts(&r.csv).iter().all(|v| v.1 == "agrees"), "the same history twice\n{}", r.said);

    // Its place shifted by 3 % of the excursion: the runs do not begin alike.
    let r = verify(case, "1", &dir(), &edit(&good, "cx", |_, x| x + 0.03 * far), "", &[]);
    assert!(withheld(&r) && r.md.contains("시작이 다릅니다"), "{}", r.md);
    println!("V3 centroid shifted by 3 %: no verdict, said to begin differently");
    // Its motion larger by 3 % is within the 5 %, and the page says 3 %.
    let r = verify(case, "1", &dir(), &edit(&good, "cx", |_, x| 0.5 + (x - 0.5) / 1.03), "", &["-lang", "en"]);
    assert!(r.whole && r.md.contains("agrees within 3.0 %"), "{}", r.md);
    println!("V3 motion larger by 3 %: \"agrees within 3.0 %\"");
    // By 8 % it parts.
    let r = verify(case, "1", &dir(), &edit(&good, "cx", |_, x| 0.5 + (x - 0.5) / 1.08), "", &["-lang", "en"]);
    assert!(verdicts(&r.csv).contains(&("centroidPath".into(), "parts".into())) && r.md.contains("parts from t = "), "{}", r.md);

    // Cut in the middle of a number, in the middle of the file, and at a line end.
    let half = good.lines().count() / 2;
    let lines: String = good.lines().take(half).map(|l| format!("{l}\n")).collect();
    for (what, text) in [("cut inside its last number", &good[..good.trim_end().len() - 3]), ("cut in the middle", &lines[..lines.len() - 9]), ("cut at a line end", &lines[..])] {
        let r = verify(case, "1", &dir(), text, "", &[]);
        assert!(withheld(&r) && r.md.contains("그때까지만 비교했고"), "{what}\n{}", r.md);
        assert_eq!(r.md.contains("손상됐습니다"), !what.ends_with("line end"), "{what}");
        println!("V3 history {what}: no verdict, compared until its last whole row");
    }
    let r = verify(case, "1", &dir(), "", "", &[]);
    assert!(!r.whole && r.md.contains("비교하지 못했습니다") && r.csv.lines().count() == 3, "{}", r.md);

    // Exit 1, at once and half way.
    let r = verify(case, "1", &dir(), &good, "refuses", &[]);
    assert!(!r.whole && r.md.contains("시작하지 못했습니다(종료 코드 1)") && r.md.contains("this case is not for me"), "{}", r.md);
    let r = verify(case, "1", &dir(), &good, "dies", &[]);
    assert!(withheld(&r) && r.md.contains("종료 코드 1") && r.md.contains("a planted fault"), "{}", r.md);
    println!("V3 a solver that exits with 1: its words, and no verdict");
    let r = verify(case, "1", &dir(), &good, "stranger", &[]);
    assert!(withheld(&r) && r.md.contains("밝히지 않았습니다"), "{}", r.md);
    println!("V3 a program that is not ofgpu-vof: no verdict");

    // The motion of another case.
    let r = verify(case, "1", &dir(), &edit(&good, "rz", |_, a| 1.1 * a), "", &[]);
    assert!(withheld(&r) && r.md.contains("탱크 움직임이 다릅니다"), "{}", r.md);
}

/// UF-16 (docs/17 C553): the lines that say where the other program is are passed on
/// with its name, and are never the reason it gave up.
#[test]
fn where_the_other_program_is_is_no_reason() {
    let out = place("tells");
    let case = Path::new(CASE);
    let good = plain(case, "1", "2", &out.join("good"));
    let passed = |r: &Outcome| r.said.lines().filter(|l| l.starts_with("progress: ") && l.ends_with(" of 1 s, the accurate solver")).count();
    let r = verify(case, "1", &out, &good, "tells", &[]);
    assert!(r.whole && passed(&r) >= 1, "{}", r.said);
    let log = std::fs::read_to_string(out.join("accurate/log.txt")).unwrap();
    assert!(!log.contains("progress: ") && !r.md.contains("progress: "), "{log}");
    let out = place("tells_and_dies");
    let r = verify(case, "1", &out, &good, "tellsAndDies", &[]);
    assert!(!r.whole && passed(&r) >= 1 && r.md.contains("`ofgpu-vof: a planted fault`"), "{}", r.md);
    let log = std::fs::read_to_string(out.join("accurate/log.txt")).unwrap();
    assert!(log.ends_with("ofgpu-vof: a planted fault\n") && !log.contains("progress: "), "{log}");
}

#[test]
fn v3_an_old_run_is_used_again_only_for_the_same_case_and_program() {
    let out = place("again");
    let case = Path::new(CASE);
    let good = plain(case, "1", "2", &out.join("good"));
    verify(case, "1", &out, &good, "", &[]);
    let r = verify(case, "1", &out, &good, "", &[]);
    assert!(r.whole && runs(&out) == "1" && r.said.contains("used again"), "{}", r.said);
    // A shorter one is part of it.
    assert!(verify(case, "0.5", &out, &good, "", &[]).whole && runs(&out) == "1");
    // A wrong version: the same program with one byte more.
    let newer = out.join("newer.exe");
    std::fs::copy(stand_in(), &newer).unwrap();
    use std::io::Write;
    std::fs::OpenOptions::new().append(true).open(&newer).unwrap().write_all(b"1").unwrap();
    let r = verify_by(&newer, case, "1", &out, &good, "", &[]);
    assert!(r.said.contains("its solver is another") && runs(&out) == "2", "{}", r.said);
    // Another case, another mesh, and a history touched since.
    let mut text = std::fs::read_to_string(case).unwrap();
    text.push(' ');
    let copy = out.join("copy.jsonc");
    std::fs::write(&copy, text).unwrap();
    let r = verify_by(&newer, &copy, "1", &out, &good, "", &[]);
    assert!(r.said.contains("its case is another") && runs(&out) == "3", "{}", r.said);
    let r = verify_by(&newer, &copy, "1", &out, &good, "", &["-accurateCells", "25", "20", "1"]);
    assert!(r.said.contains("its copy is another") && runs(&out) == "4" && r.md.contains("| 50 x 40 x 1 | 25 x 20 x 1 |"), "{}", r.said);
    std::fs::write(out.join("accurate/case_jsonc/tankHistory.csv"), edit(&good, "cx", |_, x| x * 1.03)).unwrap();
    let r = verify_by(&newer, &copy, "1", &out, &good, "", &["-accurateCells", "25", "20", "1"]);
    assert!(r.said.contains("its history is not the file it wrote") && runs(&out) == "5", "{}", r.said);
    // A run that died is never taken for a whole one.
    let died = place("died");
    verify(case, "1", &died, &good, "dies", &[]);
    assert!(verify(case, "1", &died, &good, "", &[]).whole && runs(&died) == "2");
}

#[test]
fn the_mass_is_judged_only_against_a_run_that_can_tell() {
    const OURS: [&str; 4] = ["energyLoss", "breakingLoss", "renewalVelocity", "breakingRatio"];
    let of = |r: &Outcome, name: &str| verdicts(&r.csv).into_iter().find(|v| v.0 == name).unwrap_or_else(|| panic!("{name}\n{}", r.said)).1;
    let mass = |r: &Outcome| {
        let (m, rate) = (of(r, "evaporatedMass"), of(r, "evaporationRate"));
        assert_eq!(m, rate);
        m
    };
    let en = ["-lang", "en"];

    // Before anything breaks, against a run that has only its cells of 50 mm:
    // 20 times the mass is not held against this solver, nor does the same agree.
    let out = place("judge");
    let case = nitrogen(&out);
    let good = plain(&case, "1", "2", &out.join("good"));
    let lawless = without(&good, &[OURS[0], OURS[1], OURS[2], OURS[3], "meanLayerAge"]);
    for f in [1.0, 0.05] {
        let r = verify(&case, "1", &place("judge_cells"), &edit(&lawless, "evaporatedMass", |_, m| f * m), "", &en);
        assert!(r.whole && mass(&r) == "noMeasure" && of(&r, "centroidPath") == "agrees", "{}", r.md);
        assert!(r.md.contains("The accurate run does not resolve the layer: mass not judged") && !r.md.contains("the models differ"), "{}", r.md);
        for n in OURS.iter().chain(&["meanLayerAge"]) {
            assert!(r.md.contains(&format!("`{n}`")) && of(&r, n) == "notCompared", "{n}\n{}", r.md);
        }
    }
    // Four cells in the layer, 0.53 mm after 1 s, or a law for it: judged, both ways.
    let law = without(&good, &OURS);
    let thin = ["-lang", "en", "-accurateCells", "24", "8000", "16"];
    for (history, more) in [(&lawless, &thin[..]), (&law, &en[..])] {
        let r = verify(&case, "1", &place("judge_same"), history, "", more);
        assert!(r.whole && mass(&r) == "agrees" && !r.md.contains("does not resolve the layer"), "{}", r.md);
        let r = verify(&case, "1", &place("judge_other"), &edit(history, "evaporatedMass", |_, m| 1.1 * m), "", more);
        assert!(r.whole && mass(&r) == "parts", "{}", r.md);
    }
    assert!(verify(&case, "1", &place("judge_law"), &law, "", &en).md.contains("from the same law"));

    // A surface that breaks, against a run without the law for it. The motion is judged.
    let out = place("breaks");
    let calm = std::fs::read_to_string(&case).unwrap();
    let wild = calm.replace("\"open\", \"p\": { \"type\": \"fixedValue\", \"value\": 0 }", "\"wall\"")
        .replace("\"amplitude\": 2,", "\"amplitude\": 6,")
        .replace("\"TSat\"", "\"layer\": \"age\", \"TSat\"");
    let case = out.join("wild.jsonc");
    std::fs::write(&case, &wild).unwrap();
    let good = plain(&case, "4", "2", &out.join("good"));
    let law = without(&good, &OURS);
    for f in [1.0, 0.05] {
        let r = verify(&case, "4", &place("breaks_law"), &edit(&law, "evaporatedMass", |_, m| f * m), "", &en);
        assert!(r.whole && mass(&r) == "otherModel" && of(&r, "centroidPath") == "agrees", "{}", r.md);
        assert!(r.md.contains("The evaporated mass is not judged: the models differ"), "{}", r.md);
    }
    // Compared up to a time before it breaks, the same case is judged.
    assert_eq!(mass(&verify(&case, "1", &place("breaks_later"), &law, "", &en)), "agrees");
    let copy = |dir: &Path| {
        let text = std::fs::read_to_string(dir.join("accurate/case.jsonc")).unwrap();
        serde_json::from_str::<serde_json::Value>(&text).unwrap()["vof"]["phaseChange"]["renewal"].clone()
    };
    // A build that does not know the key is not given it.
    assert_eq!(copy(&out.with_file_name("breaks_law")), serde_json::Value::Null);

    // With one law in both, the end alone is judged, by 25 % of the other's.
    let newer = newer_stand_in();
    let from = |r: &Outcome| r.md.contains("It broke: fast solver from ") && r.md.contains("one law (`renewal`)") && r.md.contains("one law stated twice, not a measured rate");
    for (f, said) in [(1.0, "agreesAtEnd"), (0.82, "agreesAtEnd"), (1.3, "agreesAtEnd"), (0.78, "partsAtEnd"), (1.4, "partsAtEnd")] {
        let to = place("breaks_both");
        let r = verify_by(newer, &case, "4", &to, &edit(&good, "evaporatedMass", |_, m| f * m), "", &en);
        assert!(r.whole && mass(&r) == said && from(&r) && !r.md.contains("the models differ"), "{f}\n{}", r.md);
        assert_eq!(copy(&to), "breaking");
    }
    // When it began, in each; a surface that did not break over there too.
    let late = edit(&good, "breakingLoss", |t, e| if t < 3.5 { 0.0 } else { e });
    let r = verify_by(newer, &case, "4", &place("breaks_late"), &late, "", &en);
    assert!(mass(&r) == "agreesAtEnd" && r.md.contains("; accurate solver from 3.5"), "{}", r.md);
    let r = verify_by(newer, &case, "4", &place("breaks_never"), &edit(&good, "breakingLoss", |_, _| 0.0), "", &en);
    assert!(mass(&r) == "agreesAtEnd" && r.md.contains("; accurate solver it did not"), "{}", r.md);
    // A build that knows it, on a case where it has none (a closure).
    let r = verify_by(newer, &case, "4", &place("breaks_closure"), &law, "", &en);
    assert_eq!(mass(&r), "otherModel");

    // Without the law here nothing sets the two apart, and both are told so.
    let none = out.join("none.jsonc");
    std::fs::write(&none, wild.replace("\"TSat\"", "\"renewal\": \"none\", \"strain\": \"none\", \"TSat\"")).unwrap();
    let theirs = plain(&none, "4", "2", &out.join("none"));
    let to = place("breaks_none");
    let r = verify_by(newer, &none, "4", &to, &without(&theirs, &OURS), "", &en);
    assert!(r.whole && mass(&r) == "agrees" && !r.md.contains("the models differ"), "{}", r.md);
    assert_eq!(copy(&to), "none");
    let to = place("breaks_none_old");
    assert_eq!(mass(&verify(&none, "4", &to, &without(&theirs, &OURS), "", &en)), "agrees");
    assert_eq!(copy(&to), serde_json::Value::Null);
    // One that broke by the law all the same is another model.
    let r = verify_by(newer, &none, "4", &place("breaks_there"), &good, "", &en);
    assert!(mass(&r) == "otherModel" && r.md.contains("in the fast solver it is off"), "{}", r.md);

    // Waves that mix the layer here and not there: named, and the mass is not judged
    // once they do. The other solver is not told of the key.
    let out = place("mixes");
    let case = out.join("mixes.jsonc");
    let text = calm.replace("\"TSat\"", "\"mixing\": \"waves\", \"TSat\"");
    std::fs::write(&case, &text).unwrap();
    let good = plain(&case, "2", "2", &out.join("good"));
    let theirs = without(&good, &["layerMixing"]);
    let waves = sampled(&out.join("good/tankHistory.csv"), "layerMixing", &[2.0]).unwrap()[0];
    assert!(waves > 1.5, "{waves}");
    for (with, more) in [(stand_in(), &OURS[..]), (newer, &[])] {
        let to = place("mixes_law");
        let r = verify_by(with, &case, "2", &to, &without(&theirs, more), "", &en);
        assert!(r.whole && mass(&r) == "otherModel" && of(&r, "centroidPath") == "agrees", "{}", r.md);
        assert!(r.md.contains("(`mixing`), and the accurate solver has none") && !r.md.contains("in neither"), "{}", r.md);
        let sent: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(to.join("accurate/case.jsonc")).unwrap()).unwrap();
        assert!(sent["vof"]["phaseChange"]["mixing"].is_null() && sent["vof"]["phaseChange"]["TSat"] == 77.355);
    }
    // A sway under which no wave mixes: one law in both, and judged.
    std::fs::write(&case, text.replace("\"amplitude\": 2,", "\"amplitude\": 0.02,").replace("\"TSat\"", "\"layer\": \"age\", \"TSat\"")).unwrap();
    let theirs = without(&plain(&case, "2", "2", &out.join("still")), &["layerMixing"]);
    let r = verify(&case, "2", &place("mixes_not"), &without(&theirs, &OURS), "", &en);
    assert!(mass(&r) == "agrees" && !r.md.contains("the models differ"), "{}", r.md);
}

#[test]
fn a_wall_without_a_temperature_is_insulated_in_both_runs() {
    let out = place("walls");
    let case = nitrogen(&out);
    let text = std::fs::read_to_string(&case).unwrap();
    // The wall's pattern covers the open side too, which has its own rule first.
    let some = text.replace("{ \"match\": \".*\"", "{ \"match\": \"x.\", \"kind\": \"wall\", \"T\": { \"type\": \"fixedValue\", \"value\": 79 } }, { \"match\": \".*\"");
    std::fs::write(&case, &some).unwrap();
    let good = plain(&case, "0.5", "2", &out.join("good"));
    let r = verify(&case, "0.5", &out, &good, "", &["-lang", "en"]);
    assert!(r.whole, "{}", r.said);
    // What the other program was given: the one bare wall rule, nothing else.
    let saw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(out.join("runs.case")).unwrap()).unwrap();
    let insulated = serde_json::json!({ "type": "zeroGradient" });
    assert_eq!(saw["patches"].as_array().unwrap().len(), 3);
    assert!(saw["patches"][0].get("T").is_none() && saw["patches"][0]["kind"] == "open", "{saw}");
    assert_eq!(saw["patches"][1]["T"]["value"], 79);
    assert_eq!(saw["patches"][2]["T"], insulated);
    // Both the report and a plain run name the walls.
    assert!(r.md.contains("(`y0`, `z0`, `z1`) were solved as insulated in both runs"), "{}", r.md);
    let say = |c: &Path| String::from_utf8(Command::new(FAST).arg(c).arg("-check").output().unwrap().stdout).unwrap();
    assert_eq!(say(&case).matches("no T is stated on the wall(s) y0, z0, z1: insulated here").count(), 1);

    // With T on every wall there is nothing to say, and the case goes as it is.
    let all = some.replace("\"kind\": \"wall\" }", "\"kind\": \"wall\", \"T\": { \"type\": \"zeroGradient\" } }");
    std::fs::write(&case, &all).unwrap();
    let r = verify(&case, "0.5", &out, &good, "", &["-lang", "en"]);
    assert!(r.whole && !r.md.contains("insulated in both") && !say(&case).contains("no T is stated"), "{}", r.md);
    assert_eq!(std::fs::read_to_string(out.join("runs.case")).unwrap(), all);
}

/// `ofgpu-vof` does not know `vof.tank`: such a case needs one of its own for it.
#[test]
fn a_tank_that_is_no_box_needs_a_case_for_the_other_solver() {
    let out = place("tank");
    let case = nitrogen(&out);
    let text = std::fs::read_to_string(&case).unwrap().replace("\"sigma\": 0,", "\"sigma\": 0, \"tank\": { \"shape\": \"cylinder\", \"axis\": \"x\", \"radius\": 0.4, \"length\": 1.2 },");
    let text = text.replace("\"top\", \"kind\": \"open\", \"p\": { \"type\": \"fixedValue\", \"value\": 0 }", "\"top\", \"kind\": \"wall\"");
    std::fs::write(&case, &text).unwrap();
    let r = verify(&case, "0.5", &out, "", "", &[]);
    assert!(!r.whole && r.said.contains("-accurateCase") && r.said.contains("-fine") && runs(&out).is_empty(), "{}", r.said);

    // The other case names a mesh in files beside itself.
    let good = plain(&case, "0.5", "2", &out.join("good"));
    assert!(good.lines().next().unwrap().ends_with(",wettedWallArea"));
    let mesh = out.join("given").join("cut").join("constant").join("polyMesh");
    std::fs::create_dir_all(&mesh).unwrap();
    std::fs::write(mesh.join("owner"), "FoamFile\n{\n}\n// * //\n\n5\n(\n0\n0\n1\n6\n6\n)\n// * //\n").unwrap();
    std::fs::write(mesh.join("points"), "some").unwrap();
    let own = out.join("given").join("own.jsonc");
    std::fs::write(&own, r#"{ "mesh": { "kind": "polymesh", "path": "cut" }, "vof": {}, "patches": [] }"#).unwrap();
    let with = ["-accurateCase", own.to_str().unwrap(), "-lang", "en"];
    let r = verify(&case, "0.5", &out, &good, "", &with);
    assert!(r.whole && r.md.contains("a case of its own") && r.md.contains("| 24 x 16 x 16 | 7 |"), "{}\n{}", r.said, r.md);
    let saw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(out.join("runs.case")).unwrap()).unwrap();
    assert!(Path::new(saw["mesh"]["path"].as_str().unwrap()).is_absolute() && saw["vof"].get("tank").is_none(), "{saw}");

    // The run is used again until the mesh in the files is another.
    assert_eq!(verify(&case, "0.5", &out, &good, "", &with).whole.then(|| runs(&out)).as_deref(), Some("1"));
    std::fs::write(mesh.join("points"), "other").unwrap();
    let r = verify(&case, "0.5", &out, &good, "", &with);
    assert!(r.said.contains("its mesh is another") && runs(&out) == "2", "{}", r.said);

    // A start further off than two meshes make it is told.
    let off = edit(&good, "liquidVolume", |_, v| 1.01 * v);
    std::fs::write(mesh.join("points"), "third").unwrap();
    assert!(!verify(&case, "0.5", &out, &off, "", &with).whole);
}

#[test]
fn a_case_refused_here_and_the_mesh_check() {
    let out = place("refused");
    let text = std::fs::read_to_string(CASE).unwrap().replace("\"densityRatio\"", "\"boussinesq\"");
    let case = out.join("case.jsonc");
    std::fs::write(&case, text).unwrap();
    let r = verify(&case, "1", &out, "", "", &[]);
    assert!(!r.whole && r.md.contains("받지 않았습니다") && runs(&out).is_empty(), "{}", r.md);

    let out = place("fine");
    let r = Command::new(FAST).args(["verify", CASE, "-fine", "-until", "1", "-out"]).arg(&out).output().unwrap();
    let md = std::fs::read_to_string(out.join("verify.md")).unwrap();
    assert!(r.status.success() && md.starts_with("# 격자 점검 보고서") && md.contains("**검증이 아닙니다.**"), "{md}");
    assert!(md.contains("| 50 x 40 x 1 | 75 x 60 x 1 |") && !md.contains("정확한 솔버"), "{md}");
}

#[test]
fn a_spill_a_missing_column_and_a_tank_at_rest() {
    let table = |head: &str, f: &dyn Fn(f64) -> String| {
        let rows: String = (0..=100).map(|i| f(i as f64 / 100.0) + "\n").collect();
        Table::parse(&format!("{head}\n{rows}")).unwrap()
    };
    let (long, short) = ("t,cx,cy,cz,liquidVolume,interfaceArea,evaporatedMass", "t,cx,cy,cz,liquidVolume,interfaceArea");
    // 1 % of the liquid spills from 0.6 s on in one, and evaporates in the other.
    let a = table(long, &|t| format!("{t},{},0,0,{},1,{}", 0.1 * t, 1.0 - if t > 0.6 { 0.01 } else { 0.0 }, 0.0));
    let b = table(long, &|t| format!("{t},{},0,0,{},1,{}", 0.1 * t, 1.0 - 0.01 * t, 10.0 * t));
    let c = compare(&a, &b, 1.0, 1000.0, true, false, ALIKE).unwrap();
    assert_eq!(c.end, End::Spill([Some(0.61), None]));
    assert_eq!(c.t, 0.61);
    // The second run sent only as far as the first one's spill, to rounding.
    let until = table(long, &|t| format!("{},{},0,0,{},1,0", 0.6099999999 * t, 0.061 * t, 1.0));
    assert!(matches!(compare(&a, &until, 1.0, 1000.0, true, false, ALIKE).unwrap().end, End::Spill([Some(_), None])));
    // Closed, or not asked so far, the same loss is no spill.
    assert_eq!(compare(&a, &b, 1.0, 1000.0, false, false, ALIKE).unwrap().end, End::Whole);
    assert_eq!(compare(&a, &b, 0.5, 1000.0, true, false, ALIKE).unwrap().end, End::Whole);
    // A column of one side alone is named, not set to zero.
    let d = table(short, &|t| format!("{t},{},0,0,1,1", 0.1 * t));
    let c = compare(&a, &d, 1.0, 1000.0, false, false, ALIKE).unwrap();
    assert_eq!(c.missing, [What::Mass, What::Rate]);
    assert!(c.rows.iter().all(|r| r.what != What::Mass));
    // At rest there is no excursion to be a share of.
    let e = table(short, &|t| format!("{t},0,0,0,1,1"));
    let c = compare(&e, &e, 1.0, 1000.0, false, false, ALIKE).unwrap();
    assert!(c.rows.iter().all(|r| r.rms.is_finite()) && c.rows[0].still);
    // Damage, by kind.
    for (text, why) in [("t,x\n0,1\n1,2\n1,3\n", "back"), ("t,x\n0,1\n1,a\n", "not a number"), ("t,x\n0,1\n1\n", "columns"), ("t,x\n0,1\n1,2", "short")] {
        let t = Table::parse(text).unwrap();
        assert!(t.damage.unwrap().contains(why), "{text:?}");
    }
    assert!(Table::parse("t,x\n0,\n1,2\n").unwrap().damage.is_none(), "an empty figure is no damage");
    assert!(Table::parse("a,b\n0,1\n").is_err() && Table::parse("").is_err());
}
