// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The gates of `map` (THEORY.md 19): M1, a map of 24 is 24 runs by hand, byte
//! for byte, and its figures are those of the runs' own files; M2, a map that
//! was killed and started again is the one that went through; M3, rows an hour
//! (ignored: for a card that does nothing else); and what is refused, by the
//! map and by `-check`, without a card.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Instant;

const EXE: &str = env!("CARGO_BIN_EXE_ofgpu-ultrafast");
const FILL: [f64; 2] = [0.4, 0.7];
const PERIOD: [f64; 4] = [1.0, 1.2, 1.4, 1.6];
const AMPLITUDE: [f64; 3] = [1.0, 3.0, 6.0];

fn place(name: &str) -> PathBuf {
    let p = Path::new(env!("CARGO_TARGET_TMPDIR")).join("map").join(name);
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn run(args: &[&str]) -> Output {
    Command::new(EXE).args(args).output().unwrap()
}
fn said(o: &Output) -> String {
    String::from_utf8_lossy(&[&o.stdout[..], &o.stderr[..]].concat()).into_owned()
}

/// A coarse tank of nitrogen that rolls about its length.
fn tank(vof: &str, level: f64, [period, amplitude]: [f64; 2]) -> String {
    format!(
        r#"{{ "name": "voyage", // a remark
      "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0,0,0], "max": [1.2,0.8,0.8] }}, "cells": [24,16,16],
        "boundaries": {{ "xmin": "x0", "xmax": "x1", "ymin": "y0", "ymax": "top", "zmin": "z0", "zmax": "z1" }} }},
      "physics": {{ "gravity": [0,-9.81,0], "buoyancy": "densityRatio" }},
      "vof": {{ "fluid": "nitrogen", "pressure": 101325, "phaseChange": {{ "model": "InterfaceHeat" }}, "loads": {{}}, {vof}
        "motion": {{ "centre": [0.6,0,0.4], "rampTime": 1, "rotation": {{ "x": [ {{ "amplitude": {amplitude}, "period": {period} }} ] }} }} }},
      "patches": [ {{ "match": ".*", "kind": "wall", "T": {{ "type": "zeroGradient" }} }} ],
      "initial": {{ "U": [0,0,0], "p": 0, "alpha": 0, "T": 77.355, "regions": [ {{ "box": {{ "min": [-1,-1,-1], "max": [2,{level},2] }}, "alpha": 1, "T": 78.355 }} ] }},
      "run": {{ "endTime": 9 }} }}"#
    )
}

struct Csv {
    names: Vec<String>,
    rows: Vec<Vec<String>>,
}
impl Csv {
    fn read(p: &Path) -> Self {
        let text = std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        let mut lines = text.lines().map(|l| l.split(',').map(String::from).collect::<Vec<_>>());
        Self { names: lines.next().unwrap(), rows: lines.collect() }
    }
    fn at(&self, name: &str) -> usize {
        self.names.iter().position(|n| n == name).unwrap_or_else(|| panic!("no column {name}"))
    }
    fn column(&self, name: &str) -> Vec<f64> {
        let c = self.at(name);
        self.rows.iter().map(|r| r[c].parse().unwrap_or(f64::NAN)).collect()
    }
}

/// The same command line for the maps of M1 and M2.
fn over(case: &Path, out: &Path) -> Vec<String> {
    let list = |v: &[f64]| v.iter().map(f64::to_string).collect::<Vec<_>>().join(",");
    let words = [
        "map", &case.display().to_string(), "-out", &out.display().to_string(), "-histories", "-lang", "en", "-over", &format!("fill={}", list(&FILL)),
        "-over", "roll.period=1:1.6:0.2", "-over", &format!("roll.amplitude={}", list(&AMPLITUDE)),
    ];
    words.map(String::from).to_vec()
}

/// One map that went through, for M1 and M2.
fn whole() -> (PathBuf, PathBuf) {
    static DONE: std::sync::OnceLock<(PathBuf, PathBuf)> = std::sync::OnceLock::new();
    DONE.get_or_init(|| {
        let dir = place("whole");
        let case = dir.join("voyage.jsonc");
        std::fs::write(&case, tank("", 0.4, [1.4, 2.0])).unwrap();
        let out = dir.join("map");
        let o = Command::new(EXE).args(over(&case, &out)).output().unwrap();
        assert!(o.status.success(), "{}", said(&o));
        println!("{}", said(&o).lines().rev().nth(1).unwrap_or(""));
        (case, out)
    })
    .clone()
}

#[test]
fn m1_a_map_is_its_runs_byte_for_byte() {
    let (_, out) = whole();
    let map = Csv::read(&out.join("map.csv"));
    assert_eq!(map.rows.len(), 24);
    let dir = place("singles");
    let (mut n, mut broke, mut held) = (0, 0, 0);
    for fill in FILL {
        for period in PERIOD {
            for amplitude in AMPLITUDE {
                // the case written by hand: the level is 0.8 m times the fill
                let case = dir.join(format!("{n}.jsonc"));
                std::fs::write(&case, tank("", (0.8 * fill * 1e6f64).round() / 1e6, [period, amplitude])).unwrap();
                let own = dir.join(n.to_string());
                let o = run(&[case.to_str().unwrap(), "-out", own.to_str().unwrap()]);
                assert!(o.status.success(), "{}", said(&o));
                let there = out.join("runs").join(format!("fill={fill}_roll.period={period}_roll.amplitude={amplitude}"));
                for file in ["tankHistory.csv", "tankLoads.csv"] {
                    let (a, b) = (std::fs::read(own.join(file)).unwrap(), std::fs::read(there.join(file)).unwrap());
                    assert!(a == b, "{file} of {}", there.display());
                }
                // the row against the files, worked out here
                let row = |k: &str| map.rows[n][map.at(k)].parse::<f64>().unwrap_or(f64::NAN);
                assert_eq!([row("run"), row("fill"), row("roll.period"), row("roll.amplitude")], [n as f64 + 1.0, fill, period, amplitude]);
                let h = Csv::read(&own.join("tankHistory.csv"));
                let (t, m) = (h.column("t"), h.column("evaporatedMass"));
                let last = m[m.len() - 1];
                assert_eq!((row("steps"), row("time")), (t.len() as f64 - 1.0, 9.0));
                assert_eq!(row("evaporatedMass"), last);
                assert!((row("meanRate") * 9.0 / last - 1.0).abs() < 1e-12);
                // 100 times 86400 s times the rate over the mass at the start; the density is the table's, to its nine digits
                let bor = 8.64e6 * last / 9.0 / (h.column("liquidVolume")[0] * 806.08373);
                assert!((row("borPerDay") / bor - 1.0).abs() < 1e-4, "{} against {bor}", row("borPerDay"));
                let w = row("naturalPeriod");
                let at = |x: f64| { let i = t.partition_point(|v| *v < x).max(1); m[i - 1] + (x - t[i - 1]) / (t[i] - t[i - 1]) * (m[i] - m[i - 1]) };
                let peak = (0..t.len()).filter(|i| t[*i] >= w).map(|i| (m[i] - at(t[i] - w)) / w).fold(f64::MIN, f64::max);
                assert!((row("peakRate") / peak - 1.0).abs() < 1e-9, "{} against {peak}", row("peakRate"));
                let f = Csv::read(&own.join("tankLoads.csv"));
                for (name, of) in [("largestForce", ["Fx", "Fy", "Fz"]), ("largestMoment", ["Mx", "My", "Mz"])] {
                    let c = of.map(|c| f.column(c));
                    let most = (0..c[0].len()).map(|i| c.iter().map(|c| c[i] * c[i]).sum::<f64>().sqrt()).fold(0.0, f64::max);
                    assert!((row(name) / most - 1.0).abs() < 1e-12, "{name}");
                }
                let loss = h.column("breakingLoss");
                let time: f64 = (1..t.len()).filter(|i| loss[*i] > 0.0).map(|i| t[i] - t[i - 1]).sum();
                assert!((row("brokenShare") - time / 9.0).abs() < 1e-9);
                let near = h.column("breakingRatio").into_iter().fold(0.0, f64::max);
                assert_eq!(row("breakingRatio"), near);
                assert_eq!(near > 1.0, time > 0.0);
                let close = near > 0.5 && time == 0.0;
                assert_eq!(map.rows[n][map.at("warnings")].contains("nearBreaking"), close, "{:?}", map.rows[n]);
                assert_eq!(map.rows[n][map.at("trust")] == "no", time > 0.0 || 5.0 * w > 9.0, "{:?}", map.rows[n]);
                assert!((row("liquidHeight") / (0.8 * fill) - 1.0).abs() < 1e-8);
                held += usize::from(close);
                broke += usize::from(time > 0.0);
                n += 1;
            }
        }
    }
    // the command stands in the report as it was typed, without the folder
    let command = format!("`command`: `ofgpu-ultrafast map {} -histories -lang en -over fill={} -over roll.period=1:1.6:0.2 -over roll.amplitude={}`",
        whole().0.display(), FILL.map(|v| v.to_string()).join(","), AMPLITUDE.map(|v| v.to_string()).join(","));
    let md = std::fs::read_to_string(out.join("map.md")).unwrap();
    assert!(md.lines().any(|l| l == command), "{command}\n{md}");
    // near to breaking is a note, not distrust, and the report says so
    let is = |r: &Vec<String>, trust: &str, codes: &str| r[map.at("trust")] == trust && r[map.at("warnings")] == codes;
    let (good, near) = (map.rows.iter().filter(|r| r[map.at("trust")] == "yes").count(), map.rows.iter().filter(|r| is(r, "yes", "nearBreaking")).count());
    assert!(near > 0 && !map.rows.iter().any(|r| is(r, "no", "nearBreaking")));
    assert!(md.contains(&format!("The figures of {good} can be trusted ({near} of them near to breaking); 0 failed.")), "{md}");
    assert!(md.contains("| yes (near to breaking) |") && !md.contains("no (near to breaking)"), "{md}");
    println!("[M1] 24 rows of a map against 24 runs by hand: the same bytes; {broke} of them broke, {held} were near to it");
    assert!(broke > 0 && broke < 24, "both kinds are to be here");
}

#[test]
fn m2_a_map_killed_and_started_again_is_the_whole_one() {
    let (case, out) = whole();
    let part = place("part");
    let journal = part.join("map.jsonl");
    let lines = || std::fs::read_to_string(&journal).unwrap_or_default().lines().filter(|l| !l.is_empty()).count();
    // killed, which is worse than Ctrl-C: nothing is written on the way out
    let mut child = Command::new(EXE).args(over(&case, &part)).stdout(std::process::Stdio::null()).spawn().unwrap();
    let start = Instant::now();
    while lines() < 5 && start.elapsed().as_secs() < 300 && child.try_wait().unwrap().is_none() {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    child.kill().unwrap();
    child.wait().unwrap();
    let had = lines();
    assert!((5..24).contains(&had), "{had} rows were done");
    // and a line cut short
    let mut text = std::fs::read_to_string(&journal).unwrap();
    text += "\n{\"key\":\"";
    std::fs::write(&journal, text).unwrap();
    let o = Command::new(EXE).args(over(&case, &part)).output().unwrap();
    assert!(o.status.success(), "{}", said(&o));
    assert!(said(&o).contains(&format!("{had} of them are done already")), "{}", said(&o));
    for file in ["map.csv", "map.md"] {
        assert_eq!(std::fs::read_to_string(part.join(file)).unwrap(), std::fs::read_to_string(out.join(file)).unwrap(), "{file}");
    }
    println!("[M2] killed after {had} rows and started again: map.csv and map.md are the same bytes");
    // A third start has nothing to do; another case has all of it to do.
    let o = Command::new(EXE).args(over(&case, &part)).output().unwrap();
    assert!(said(&o).contains("24 of them are done already") && !said(&o).contains("side by side"), "{}", said(&o));
    let other = part.join("other.jsonc");
    std::fs::write(&other, tank("", 0.4, [1.4, 2.0]) + " ").unwrap();
    let mut words = over(&other, &part);
    words.extend(["-endTime".to_string(), "0.05".into()]);
    let o = Command::new(EXE).args(words).output().unwrap();
    assert!(!said(&o).contains("done already"), "{}", said(&o));
}

/// M4: a tank whose motions all have the size 0 is solved once for each filling, whatever
/// their periods; every row stays, and is what the condition gives by itself.
#[test]
fn m4_a_still_tank_is_solved_once() {
    let dir = place("still");
    let case = dir.join("voyage.jsonc");
    std::fs::write(&case, tank("", 0.4, [1.4, 2.0])).unwrap();
    let out = dir.join("map");
    let (c, d) = (case.display().to_string(), out.display().to_string());
    let args = ["map", &c, "-out", &d, "-histories", "-lang", "en", "-over", "fill=0.4,0.7", "-over", "roll.period=1,1.2,1.6", "-over", "roll.amplitude=0,3"];
    let o = run(&[&args[..], &["-check"]].concat());
    let text = said(&o);
    assert!(o.status.success() && text.lines().any(|l| l == "8 of 8 can be run"), "{text}");
    let o = run(&args);
    let text = said(&o);
    assert!(o.status.success() && text.contains("8 to run") && text.contains("12 of 12 rows"), "{text}");
    let map = Csv::read(&out.join("map.csv"));
    assert_eq!(map.rows.len(), 12);
    let (first, last) = (map.at("trust"), map.at("sameRunAs"));
    assert_eq!(map.names[last..], ["sameRunAs", "program"]);
    assert!(map.rows.iter().all(|r| r[last + 1] == ofgpu_ultrafast::program_name()));
    let as_run: Vec<&str> = map.rows.iter().map(|r| r[last].as_str()).collect();
    assert_eq!(as_run, ["", "", "1", "", "1", "", "", "", "7", "", "7", ""]);
    for (row, of) in [(2, 0), (4, 0), (8, 6), (10, 6)] {
        assert_eq!(map.rows[row][first..last], map.rows[of][first..last]);
    }
    for (n, period) in [1.0, 1.2, 1.6].into_iter().enumerate() {
        let alone = dir.join(format!("{n}.jsonc"));
        std::fs::write(&alone, tank("", 0.32, [period, 0.0])).unwrap();
        let own = dir.join(n.to_string());
        let o = run(&[alone.to_str().unwrap(), "-out", own.to_str().unwrap()]);
        assert!(o.status.success(), "{}", said(&o));
        for file in ["tankHistory.csv", "tankLoads.csv"] {
            let there = out.join("runs").join(format!("fill=0.4_roll.period={period}_roll.amplitude=0"));
            assert!(std::fs::read(own.join(file)).unwrap() == std::fs::read(there.join(file)).unwrap(), "{file}, a period of {period} s");
        }
    }
    let table = std::fs::read(out.join("map.csv")).unwrap();
    let said_so = std::fs::read_to_string(out.join("map.md")).unwrap();
    assert!(said_so.contains(&format!("`program`: {}", ofgpu_ultrafast::program_name())) && said_so.contains("4 rows have the figures"), "{said_so}");
    // all of it is done: nothing is solved again
    let o = run(&args);
    assert!(said(&o).contains("12 of them are done already") && std::fs::read(out.join("map.csv")).unwrap() == table, "{}", said(&o));
}

#[test]
fn waves_that_mix_are_in_the_map() {
    let dir = place("mixes");
    let case = dir.join("voyage.jsonc");
    for (name, change) in [("on", "\"mixing\": \"waves\", "), ("off", "")] {
        std::fs::write(&case, tank("", 0.4, [1.4, 2.0]).replace("\"model\"", &format!("{change}\"model\""))).unwrap();
        let out = dir.join(name);
        let o = run(&["map", case.to_str().unwrap(), "-out", out.to_str().unwrap(), "-over", "roll.amplitude=0,1", "-endTime", "3", "-histories", "-lang", "en"]);
        assert!(o.status.success(), "{}", said(&o));
        let (map, md) = (Csv::read(&out.join("map.csv")), std::fs::read_to_string(out.join("map.md")).unwrap());
        assert_eq!(md.contains("diffusivity of the layer that waves mix") && md.contains("not tested in a ship's"), name == "on", "{md}");
        if name == "off" {
            assert!(map.rows.iter().all(|r| r[map.at("layerMixing")].is_empty()));
            continue;
        }
        let h = Csv::read(&out.join("runs/roll.amplitude=1/tankHistory.csv"));
        let (t, m) = (h.column("t"), h.column("layerMixing"));
        let mean = (1..t.len()).map(|i| m[i] * (t[i] - t[i - 1])).sum::<f64>() / 3.0;
        let mixing = map.column("layerMixing");
        assert!((mixing[0] - 1.0).abs() < 1e-9 && mean > 1.1 && (mixing[1] / mean - 1.0).abs() < 1e-9, "{mixing:?} {mean}");
    }
}

#[test]
fn a_row_that_cannot_run_stays_with_its_reason() {
    let dir = place("failed");
    let case = dir.join("c.jsonc");
    // the last value is far above saturation at its depth
    let boiling = tank(r#""gasSpace": {},"#, 0.4, [1.4, 2.0]).replace(r#""InterfaceHeat""#, r#""InterfaceHeat", "boiling": "poolBoiling""#);
    let boiling = boiling.replace(r#""zeroGradient""#, r#""fixedFluxTemperature", "q": 100"#);
    std::fs::write(&case, boiling).unwrap();
    let out = dir.join("map");
    let args = ["map", case.to_str().unwrap(), "-out", out.to_str().unwrap(), "-endTime", "0.5", "-over", "initial.regions[0].T=77.6,120", "-lang", "en"];
    let o = run(&args);
    assert!(!o.status.success(), "{}", said(&o));
    let map = std::fs::read_to_string(out.join("map.csv")).unwrap();
    let rows: Vec<&str> = map.lines().collect();
    assert_eq!(rows.len(), 3, "{map}");
    assert!(rows[1].contains(",no,closedAndBoiling;underFivePeriods"), "{map}");
    assert!(rows[2].contains(",failed,") && rows[2].contains("it would boil by itself, which is not solved"), "{map}");
    let md = std::fs::read_to_string(out.join("map.md")).unwrap();
    assert!(md.contains("## What failed"));
    // the reasons in words, in either language
    assert!(md.contains("no (boiled while closed, under five natural periods)") && !md.contains("underFivePeriods"), "{md}");
    let o = run(&[&args[..args.len() - 1], &["ko"]].concat());
    assert!(!o.status.success());
    let md = std::fs::read_to_string(out.join("map.md")).unwrap();
    assert!(md.contains("아니요 (밀폐된 채 벽에서 끓음, 고유 주기 다섯 번보다 짧음)") && !md.contains("closedAndBoiling"), "{md}");
}

#[test]
fn a_check_beside_the_map() {
    let dir = place("fine");
    let case = dir.join("c.jsonc");
    std::fs::write(&case, tank("", 0.4, [1.4, 2.0]).replace("[24,16,16]", "[18,12,12]")).unwrap();
    let out = dir.join("map");
    let args = ["map", case.to_str().unwrap(), "-out", out.to_str().unwrap(), "-endTime", "3", "-over", "roll.amplitude=0,2,4", "-verify", "2", "-fine"];
    let o = run(&args);
    assert!(o.status.success(), "{}", said(&o));
    let map = Csv::read(&out.join("map.csv"));
    let checked: Vec<_> = map.rows.iter().filter(|r| r[map.at("checkedBy")] == "fine").collect();
    assert_eq!(checked.len(), 2);
    for r in checked {
        let get = |k: &str| r[map.at(k)].parse::<f64>().unwrap();
        assert_eq!(get("checkedMass"), get("evaporatedMass"));
        assert!((get("massApart") - (get("checkedMass") - get("otherMass")) / get("otherMass")).abs() < 1e-9);
        assert!(out.join("verify").join(format!("roll.amplitude={}", r[1])).join("verify.md").is_file());
    }
    // again: what is checked is not checked twice, and the files are the same
    let before = std::fs::read(out.join("map.csv")).unwrap();
    let o = run(&args);
    assert!(o.status.success() && !said(&o).contains("checking"), "{}", said(&o));
    assert_eq!(std::fs::read(out.join("map.csv")).unwrap(), before);
}

/// Without a card: `CUDA_VISIBLE_DEVICES=-1` hides it.
fn blind(args: &[&str]) -> Output {
    Command::new(EXE).args(args).env("CUDA_VISIBLE_DEVICES", "-1").output().unwrap()
}

#[test]
fn check_refuses_what_a_run_refuses_and_needs_no_card() {
    let dir = place("check");
    let round = r#""tank": { "shape": "cylinder", "axis": "x", "radius": 0.4, "length": 1.0, "baffles": [ { "normal": "x", "at": 0.6 } ] },"#;
    let boils = |s: String| s.replace(r#""InterfaceHeat""#, r#""InterfaceHeat", "boiling": "poolBoiling""#).replace(r#""zeroGradient""#, r#""fixedFluxTemperature", "q": 100"#);
    let still = [1.4, 2.0];
    let cases = [
        ("rooms", tank(&(r#""gasSpace": {},"#.to_string() + round), 0.4, still), "part the closed tank into 2 rooms that share no opening, and vof.gasSpace is one gas at one pressure"),
        ("held", tank(round, 0.4, still), "part the tank into 2 rooms that share no opening, 2 of them closed all round"),
        ("full", tank(r#""gasSpace": {},"#, 2.0, still), "vof.gasSpace: the tank is full; there is no gas to hold the pressure"),
        ("fullBoiling", boils(tank("", 2.0, still)), "vof.phaseChange.boiling: the tank is full; there is no gas for the vapour to go to"),
        ("warm", boils(tank(r#""gasSpace": {},"#, 0.4, still)).replace("78.355", "82"), "above saturation at its depth, more than vof.phaseChange.bulkSuperheat"),
        ("point", tank(r#""pressurePoints": [ { "name": "far", "position": [0.6, 0.4, 0.4] } ],"#, 0.4, still), "from the nearest wall, more than a cell"),
    ];
    for (name, text, words) in cases {
        let case = dir.join(format!("{name}.jsonc"));
        std::fs::write(&case, text).unwrap();
        let (checked, ran) = (blind(&[case.to_str().unwrap(), "-check"]), run(&[case.to_str().unwrap(), "-noWrite"]));
        let of = |o: &Output| String::from_utf8_lossy(&o.stderr).trim().to_string();
        assert!(!checked.status.success() && !ran.status.success(), "{name}: {}", said(&checked));
        assert!(of(&checked).contains(words), "{name}: {}", of(&checked));
        assert_eq!(of(&checked), of(&ran), "{name}: the same words");
    }
    let good = dir.join("good.jsonc");
    std::fs::write(&good, tank("", 0.4, still)).unwrap();
    let o = blind(&[good.to_str().unwrap(), "-check"]);
    assert!(o.status.success() && said(&o).contains("the case can be run"), "{}", said(&o));
    let o = blind(&["map", good.to_str().unwrap(), "-check", "-over", "fill=0.3:0.7:0.1", "-over", "roll.period=1,2"]);
    assert!(o.status.success() && said(&o).contains("10 of 10 can be run"), "{}", said(&o));
    // the period of a box, omega^2 = g k tanh(k d) with k = pi / 1.2 m, at each fill once
    for (fill, d) in [(0.3, 0.24f64), (0.5, 0.4), (0.7, 0.56)] {
        let k = std::f64::consts::PI / 1.2;
        let own = 2.0 * std::f64::consts::PI / (9.81 * k * (k * d).tanh()).sqrt();
        let line = format!("  natural period, fill={fill} ({d} m high): {own:.4} s; the run is {:.1} of them", 9.0 / own);
        assert_eq!(said(&o).matches(&line).count(), 1, "{line}\n{}", said(&o));
        // and the wave across it, k = pi / 0.8 m
        let k = std::f64::consts::PI / 0.8;
        let across = 2.0 * std::f64::consts::PI / (9.81 * k * (k * d).tanh()).sqrt();
        for line in [format!("  natural period along the ship (x), fill={fill} ({d} m high): {own:.4} s, the longest\n"), format!("  natural period across the ship (z), fill={fill} ({d} m high): {across:.4} s\n")] {
            assert_eq!(said(&o).matches(&line).count(), 1, "{line}\n{}", said(&o));
        }
    }
    // plates across the way of the slosh shorten nothing, they lengthen it
    let plates = r#""tank": { "shape": "box", "baffles": [ { "normal": "x", "at": 0.6, "max": [1.2, 0.3, 0.8] } ] },"#;
    let plated = dir.join("plated.jsonc");
    std::fs::write(&plated, tank(plates, 0.4, still)).unwrap();
    let o = blind(&["map", plated.to_str().unwrap(), "-check", "-over", "roll.period=1,2"]);
    let period = |o: &Output| said(o).split("m high): ").nth(1).and_then(|w| w.split(' ').next()?.parse::<f64>().ok()).unwrap_or_else(|| panic!("{}", said(o)));
    let bare = blind(&["map", good.to_str().unwrap(), "-check", "-over", "roll.period=1,2"]);
    assert!(said(&bare).contains("natural period, the liquid (0.4 m high): "), "{}", said(&bare));
    println!("[check] a box 0.4 m full: {} s; with a plate to 0.3 m {} s", period(&bare), period(&o));
    assert!(period(&o) > 1.02 * period(&bare));
    // the way beside the plate stays; a slice has one way, a sphere two alike
    let way = |o: &Output, name: &str| {
        let text = said(o);
        let line = text.lines().find(|l| l.starts_with(&format!("  natural period {name}, the liquid ("))).unwrap_or_else(|| panic!("{name}\n{text}"));
        let (seconds, longest) = line.rsplit_once("): ").unwrap().1.split_once(" s").unwrap();
        (seconds.parse::<f64>().unwrap(), longest == ", the longest")
    };
    let (along, across) = ("along the ship (x)", "across the ship (z)");
    assert_eq!(way(&o, along), (period(&o), true));
    let beside = (way(&o, across).0 / way(&bare, across).0 - 1.0).abs();
    assert!(beside < 2e-3 && !way(&o, across).1, "{beside}");
    let slice = tank("", 0.4, still).replace("[24,16,16]", "[24,16,1]").replace(r#"{ "match": ".*""#, r#"{ "match": "z.", "kind": "empty" }, { "match": ".*""#).replace(r#""rotation": { "x""#, r#""rotation": { "z""#);
    let ball = tank(r#""tank": { "shape": "sphere", "radius": 0.4 },"#, 0.4, still);
    let ask = |name: &str, text: &str| {
        let case = dir.join(name);
        std::fs::write(&case, text).unwrap();
        let o = blind(&["map", case.to_str().unwrap(), "-check", "-over", "vof.pressure=1e5,1.1e5"]);
        assert!(o.status.success(), "{}", said(&o));
        o
    };
    let o = ask("slice.jsonc", &slice);
    assert!(way(&o, "across the ship (x)") == (period(&o), true) && said(&o).matches("natural period ").count() == 1, "{}", said(&o));
    let o = ask("ball.jsonc", &ball);
    assert!(way(&o, along) == (period(&o), true) && way(&o, across) == (period(&o), true), "{}", said(&o));
    assert!(!dir.join("good_map").exists(), "-check writes nothing");
    let o = blind(&["map", good.to_str().unwrap(), "-over", "fill=0.3,0.5"]);
    if std::env::var("OFGPU_DEVICE").is_ok_and(|v| v == "cpu") {
        assert!(o.status.success(), "{}", said(&o)); // the processor needs no card
        return println!("skipped: what is said without a card, for this run is on the processor");
    }
    assert!(!o.status.success() && said(&o).contains("no CUDA device"), "{}", said(&o));
}

#[test]
fn a_wrong_range_is_refused_by_its_name() {
    let dir = place("words");
    let case = dir.join("c.jsonc");
    std::fs::write(&case, tank("", 0.4, [1.4, 2.0])).unwrap();
    let two = dir.join("two.jsonc");
    std::fs::write(&two, tank("", 0.4, [1.4, 2.0]).replace(r#""period": 1.4 }"#, r#""period": 1.4 }, { "amplitude": 1, "period": 3 }"#)).unwrap();
    for (file, args, words) in [
        (&case, vec!["-over", "fill"], "it is <what>=<from>:<to>:<step>"),
        (&case, vec!["-over", "fill=0.2:0.9"], "a range is <from>:<to>:<step>"),
        (&case, vec!["-over", "fill=0.9:0.2:0.1"], "no steps of 0.1 go from 0.9 to 0.2"),
        (&case, vec!["-over", "fill=0.2,x"], "\"x\" is not a number"),
        (&case, vec!["-over", "fill=0.2,0.2"], "0.2 is there twice"),
        (&case, vec!["-over", "fill=0.2", "-over", "fill=0.3"], "stated twice"),
        (&case, vec!["-over", "fill=0,0.5"], "the share of the tank is between 0 and 1"),
        (&case, vec!["-over", "fill=0:1:0.00001"], "more than 10000 values"),
        (&case, vec!["-over", "pitch.period=1,2"], "the case states no harmonic for it (vof.motion.rotation.z); it states roll"),
        (&case, vec!["-over", "roll.phase=1,2"], "a move has .period and .amplitude"),
        (&two, vec!["-over", "roll.period=1,2"], "the case states 2 harmonics there; name one by its place, vof.motion.rotation.x[0].period"),
        (&case, vec!["-over", "vof.phaseChange.initialAge=1,2"], "the case states no such number"),
        (&case, vec!["-over", "vof.fluid=1,2"], "what the case states there is no number"),
        (&case, vec!["-over", "fill=0.5", "-verify", "2"], "-verify N goes with one of -with <ofgpu-vof> and -fine"),
        (&case, vec!["-cells", "9", "9", "9"], "map needs a case and one -over at least"),
    ] {
        let mut all = vec!["map", file.to_str().unwrap(), "-check"];
        all.extend(&args);
        let o = blind(&all);
        assert!(!o.status.success() && said(&o).contains(words), "{args:?}: {}", said(&o));
    }
    // a harmonic by its place in the file
    let o = blind(&["map", two.to_str().unwrap(), "-check", "-over", "vof.motion.rotation.x[1].period=2:4:1", "-over", "vof.pressure=1e5,1.2e5"]);
    assert!(o.status.success() && said(&o).contains("6 of 6 can be run"), "{}", said(&o));
}

#[test]
fn a_fill_is_a_share_of_the_tank() {
    let dir = place("fill");
    let round = r#""tank": { "shape": "cylinder", "axis": "x", "radius": 0.4, "length": 0.8, "heads": "hemisphere" },"#;
    let pi = std::f64::consts::PI;
    for (name, text, whole) in [
        ("box", tank("", 0.4, [1.4, 2.0]), 1.2 * 0.8 * 0.8),
        ("round", tank(round, 0.4, [1.4, 2.0]).replace("[1.2,0.8,0.8]", "[1.6,0.8,0.8]").replace("[24,16,16]", "[32,16,16]").replace("[0.6,0,0.4]", "[0.8,0,0.4]"), pi * 0.16 * 0.8 + 4.0 / 3.0 * pi * 0.064),
    ] {
        let case = dir.join(format!("{name}.jsonc"));
        std::fs::write(&case, text).unwrap();
        let out = dir.join(name);
        let o = run(&["map", case.to_str().unwrap(), "-out", out.to_str().unwrap(), "-endTime", "0.02", "-histories", "-over", "fill=0.15,0.5,0.85"]);
        assert!(o.status.success(), "{}", said(&o));
        for fill in [0.15, 0.5, 0.85] {
            let v = Csv::read(&out.join("runs").join(format!("fill={fill}")).join("tankHistory.csv")).column("liquidVolume")[0];
            println!("[fill] {name} {fill}: {:.6} of the tank", v / whole);
            assert!((v / whole - fill).abs() < 1e-3, "{name}: {fill} gives {}", v / whole);
        }
    }
}

/// Rows an hour against one process after another. For a card that does
/// nothing else: `-- --ignored`.
#[test]
#[ignore]
fn m3_rows_an_hour() {
    for (cells, n) in [([24, 16, 16], 24), ([48, 32, 32], 12), ([64, 40, 40], 12)] {
        let dir = place("speed");
        let case = dir.join("c.jsonc");
        std::fs::write(&case, tank("", 0.4, [1.4, 2.0]).replace("[24,16,16]", &format!("{cells:?}"))).unwrap();
        let amplitudes = format!("roll.amplitude=1:{}:1", n / 4);
        let args = |out: &Path, beside: &str| {
            ["map", case.to_str().unwrap(), "-histories", "-beside", beside, "-over", "fill=0.4,0.6", "-over", "roll.period=1.1,1.4", "-over", &amplitudes, "-out", out.to_str().unwrap()]
                .map(String::from)
        };
        let mut one = 0.0;
        for beside in ["1", "2", "4", "8"] {
            let clock = Instant::now();
            assert!(Command::new(EXE).args(args(&dir.join(beside), beside)).output().unwrap().status.success());
            let s = clock.elapsed().as_secs_f64();
            println!("[M3] {cells:?}, {n} runs of 9 s: {beside} side by side, {:.0} an hour", 3600.0 * f64::from(n) / s);
            one = if beside == "8" { s } else { one };
        }
        let clock = Instant::now();
        for r in std::fs::read_dir(dir.join("1/runs")).unwrap() {
            let r = r.unwrap().path().join("case.jsonc");
            assert!(run(&[r.to_str().unwrap(), "-out", dir.join("single").to_str().unwrap()]).status.success());
        }
        let s = clock.elapsed().as_secs_f64();
        println!("[M3] {cells:?}: one process after another, {:.0} an hour; the map is {:.1} times as fast", 3600.0 * f64::from(n) / s, s / one);
        assert!(one < s, "the map is no faster than the runs by themselves");
    }
}
