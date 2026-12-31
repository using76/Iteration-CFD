// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 81.17 (SPD-04b) - `ofgpu-lowmach -graph` writes the bytes the
//! program writes without it: every field, history and checkpoint and every
//! printed line but the clock's, the memory's and the option's own. What a
//! graph cannot hold is refused by name. A machine without a card passes
//! vacuously; the single build has no such graph and says so.
//!
//! No GPL-licensed source was consulted.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const SINGLE: bool = cfg!(feature = "single");

/// `OFGPU_LOWMACH_EXE` names another program: one from before the option.
fn exe() -> String {
    std::env::var("OFGPU_LOWMACH_EXE").unwrap_or_else(|_| env!("CARGO_BIN_EXE_ofgpu-lowmach").into())
}

fn run(case: &Path, args: &[&str]) -> Output {
    Command::new(exe()).arg(case).args(args).output().expect("run the program")
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ofgpu-spd04b-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("scratch dir");
    d
}

/// A shipped case with parts of its text replaced, each found once at least.
fn shipped(name: &str, swaps: &[(&str, &str)]) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases").join(name);
    let mut text = std::fs::read_to_string(path).expect("a shipped case").replace("\r\n", "\n");
    for (from, to) in swaps {
        assert!(text.contains(from), "{name} has no {from}");
        text = text.replace(from, to);
    }
    text
}

fn puff(precon: &str) -> String {
    let p = format!(r#""match": "p", "solver": "PCG", "preconditioner": "{precon}""#);
    shipped("nh3PuffBox.jsonc", &[
        ("[40, 20, 20]", "[20, 10, 10]"),
        (r#""match": "p", "solver": "PCG", "preconditioner": "DIC""#, &p),
    ])
}

/// The hot plume of the shipped case, in time.
fn plume(model: &str) -> String {
    let model = format!(r#""model": "{model}""#);
    shipped("plumeMcCaffrey.jsonc", &[
        ("[66, 66, 80]", "[33, 33, 12]"),
        (r#""ddt": "steadyState""#, r#""ddt": "Euler""#),
        (r#""kind": "SIMPLE""#, r#""kind": "PIMPLE", "correctors": 2"#),
        (r#""model": "kEpsilon""#, &model),
        (r#""relaxation": { "U": 0.7, "p": 0.3, "T": 0.7, "k": 0.7, "epsilon": 0.7, "omega": 0.7 }"#,
         r#""relaxation": { "U": 1, "p": 1, "T": 1, "k": 1, "epsilon": 1, "omega": 1 }"#),
    ])
}

/// A closed room with a warm wall.
fn room(ddt: &str, more: &str) -> String {
    let s = r#""solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-10, "relTol": 0"#;
    format!(
        r#"{{
  "name": "room",
  "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0, 0, 0], "max": [2, 1, 1.5] }}, "cells": [16, 8, 12],
    "boundaries": {{ "xmin": "warm", "xmax": "cool", "ymin": "sideA", "ymax": "sideB", "zmin": "floor", "zmax": "top" }} }},
  "physics": {{ "gravity": [0, 0, -9.81],
    "fluid": {{ "nu": 1.5e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }}, "buoyancy": "densityRatio" }},
  "patches": [
    {{ "match": "warm", "kind": "wall", "U": {{ "type": "fixedValue", "value": [0, 0, 0] }},
      "p": {{ "type": "zeroGradient" }}, "T": {{ "type": "fixedValue", "value": 313.15 }} }},
    {{ "match": ".*", "kind": "wall", "U": {{ "type": "fixedValue", "value": [0, 0, 0] }},
      "p": {{ "type": "zeroGradient" }}, "T": {{ "type": "zeroGradient" }} }}
  ],
  "initial": {{ "U": [0, 0, 0], "T": 293.15, "p": 0 }},{more}
  "numerics": {{ "algorithm": {{ "kind": "PIMPLE", "correctors": 2 }}, "ddt": "{ddt}",
    "div": {{ "default": "Gauss upwind", "div(phi,U)": "Gauss upwind", "div(phi,T)": "bounded Gauss upwind",
      "div(phi,Yi)": "bounded Gauss upwind" }},
    "grad": "Gauss linear", "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 1 }},
    "relaxation": {{ "U": 1, "p": 1, "T": 1, "Yi": 1 }},
    "solvers": [
      {{ "match": "p", "solver": "PCG", "preconditioner": "cartesianMG", "tolerance": 1e-9, "relTol": 0 }},
      {{ "match": "U", {s} }}, {{ "match": "T", {s} }}, {{ "match": "Yi", {s} }}
    ] }},
  "run": {{ "endTime": 1, "deltaT": 0.01 }}
}}
"#
    )
}

/// Ammonia let into the closed room, which its mass presses on.
const LET_IN: &str = r#"
  "species": { "names": ["NH3", "AIR"], "inert": "AIR", "W": { "NH3": 0.017031, "AIR": 0.0289647 },
    "cp": { "NH3": 2093.4, "AIR": 1006 }, "transport": { "D": { "NH3": 2.0e-5 } }, "initial": { "NH3": 0 },
    "sources": [ { "species": "NH3", "box": { "min": [0.5, 0.25, 0.25], "max": [1, 0.75, 0.5] }, "massFlow": 0.002 } ] },"#;

/// Every file a run left under `dir`, and what it printed but for what
/// differs from run to run or belongs to the option.
type Left = (BTreeMap<String, Vec<u8>>, Vec<String>);

fn files(dir: &Path, at: &Path, into: &mut BTreeMap<String, Vec<u8>>) {
    for e in std::fs::read_dir(at).expect("a directory") {
        let p = e.expect("an entry").path();
        if p.is_dir() {
            files(dir, &p, into);
        } else {
            let name = p.strip_prefix(dir).expect("below").to_string_lossy().replace('\\', "/");
            into.insert(name, std::fs::read(&p).expect("read"));
        }
    }
}

fn left_by(name: &str, text: &str, args: &[&str]) -> Option<Left> {
    let dir = scratch(name);
    let case = dir.join("case.jsonc");
    std::fs::write(&case, text).expect("write the case");
    let out = run(&case, args);
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    let why = String::from_utf8_lossy(&out.stderr).into_owned();
    if why.contains("no CUDA") || why.contains("CUDA_ERROR_NO_DEVICE") {
        return None;
    }
    assert!(out.status.success(), "{name} {args:?}: {}\n{}\n{why}", out.status, &said[said.len().saturating_sub(1500)..]);
    let mut all = BTreeMap::new();
    files(&dir, &dir, &mut all);
    let _ = std::fs::remove_dir_all(&dir);
    let own = |l: &str| ["done in ", "device memory: ", "CUDA graphs: ", "each step goes to the card"].iter().any(|w| l.starts_with(w));
    Some((all, said.lines().filter(|l| !own(l)).map(str::to_string).collect()))
}

/// The run with and without `-graph`, in the same place one after the other.
fn alike(name: &str, text: &str, args: &[&str]) {
    if SINGLE {
        return;
    }
    let with = [args, &["-graph"]].concat();
    let (Some(a), Some(b)) = (left_by(name, text, args), left_by(name, text, &with)) else { return };
    assert_eq!(a.0.keys().collect::<Vec<_>>(), b.0.keys().collect::<Vec<_>>(), "{name}: other files");
    assert!(a.0.len() > 4, "{name}: the run wrote {:?}", a.0.keys());
    for (file, x) in &a.0 {
        assert!(*x == b.0[file], "{name}: {file} differs");
    }
    for (x, y) in a.1.iter().zip(&b.1) {
        assert_eq!(x, y, "{name}: a printed line");
    }
    assert_eq!(a.1.len(), b.1.len(), "{name}: other lines");
    println!("[81.17] {name}: {} files and {} lines the same bytes", a.0.len(), a.1.len());
}

const TIME: [&str; 6] = ["-endTime", "0.2", "-deltaT", "0.01", "-check", "3"];

#[test]
fn a_puff_of_ammonia_is_the_same_puff() {
    for precon in ["cartesianMG", "DIC"] {
        alike(&format!("puff-{precon}"), &puff(precon), &[&TIME[..], &["-writeInterval", "0.05", "-restartWrite", "7"]].concat());
    }
}

#[test]
fn a_hot_plume_with_a_turbulence_model_is_the_same_plume() {
    for model in ["kEpsilon", "kOmegaSST"] {
        alike(&format!("plume-{model}"), &plume(model), &["-endTime", "0.04", "-deltaT", "0.002", "-check", "4"]);
    }
}

#[test]
fn a_plume_that_radiates_is_the_same_plume() {
    // P1 in every step, and in every third: two graphs.
    for every in ["1", "3"] {
        let solved = format!(r#""model": "P1", "every": {every}"#);
        let text = shipped("plumeMcCaffreyRad.jsonc", &[
            ("[66, 66, 80]", "[33, 33, 12]"),
            (r#""ddt": "steadyState""#, r#""ddt": "Euler""#),
            (r#""kind": "SIMPLE""#, r#""kind": "PIMPLE", "correctors": 2"#),
            (r#""model": "P1""#, &solved),
        ]);
        alike(&format!("radiates-{every}"), &text, &["-endTime", "0.03", "-deltaT", "0.002", "-check", "4"]);
    }
}

#[test]
fn a_closed_room_that_is_heated_has_the_same_pressure() {
    // p0 rises from step to step; a gas of one kind and a mixture, Euler and
    // backward, which weighs its time derivative by p0 itself.
    let heated = [&TIME[..], &["-sealed", "-heaterPower", "300"]].concat();
    alike("room", &room("Euler", ""), &heated);
    alike("room-backward", &room("backward", ""), &heated);
    alike("room-mixture", &room("Euler", LET_IN), &heated);
}

#[test]
fn a_steady_run_is_the_same_run() {
    let text = shipped("plume.jsonc", &[("[98, 42, 20]", "[49, 21, 10]")]);
    alike("steady", &text, &["-iters", "24", "-check", "5", "-writeEvery", "10"]);
}

#[test]
fn a_history_and_a_run_from_a_checkpoint_are_the_same() {
    if SINGLE {
        return;
    }
    let dir = scratch("again");
    let case = dir.join("case.jsonc");
    std::fs::write(&case, puff("cartesianMG")).expect("write the case");
    let watch = dir.join("watch.json");
    std::fs::write(&watch, r#"{ "probes": [ { "name": "a", "point": [0.5, 0.5, 0.25], "fields": ["U", "T", "p"] } ] }"#)
        .expect("write the monitor");
    let watch = watch.to_string_lossy().into_owned();
    let mut runs = Vec::new();
    for graph in [&[][..], &["-graph"]] {
        let first = run(&case, &[&["-endTime", "0.1", "-deltaT", "0.01", "-restartWrite", "10", "-monitor", &watch], graph].concat());
        assert!(first.status.success(), "{}", String::from_utf8_lossy(&first.stderr));
        let mut all = BTreeMap::new();
        files(&dir, &dir, &mut all);
        let from = all.keys().find(|k| k.ends_with(".mcr")).expect("a checkpoint").clone();
        let from = dir.join(from).to_string_lossy().into_owned();
        let next = run(&case, &[&["-endTime", "0.2", "-deltaT", "0.01", "-restartFrom", &from, "-monitor", &watch], graph].concat());
        assert!(next.status.success(), "{}", String::from_utf8_lossy(&next.stderr));
        files(&dir, &dir, &mut all);
        runs.push(all);
    }
    assert!(runs[0].keys().any(|k| k.ends_with("probes.csv")), "{:?}", runs[0].keys());
    for (file, x) in &runs[0] {
        assert!(*x == runs[1][file], "{file} differs");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn what_a_graph_cannot_hold_is_refused_by_name() {
    let refusal = |name: &str, text: &str, args: &[&str]| -> String {
        let dir = scratch(name);
        let case = dir.join("case.jsonc");
        std::fs::write(&case, text).expect("write the case");
        let out = run(&case, &[args, &["-graph"]].concat());
        let _ = std::fs::remove_dir_all(&dir);
        assert!(!out.status.success(), "{name} was taken");
        String::from_utf8_lossy(&out.stderr).into_owned() + &String::from_utf8_lossy(&out.stdout)
    };
    let text = puff("DIC");
    if SINGLE {
        let e = refusal("single", &text, &TIME);
        assert!(e.contains("single") && e.contains("118.4") && e.contains("81.17"), "{e}");
        return;
    }
    let gamg = puff("GAMG");
    let averaged = shipped("nh3PuffBox.jsonc", &[
        (r#""cp": { "NH3": 2093.4, "AIR": 1006 },"#, ""),
        (r#""transport": { "D": { "NH3": 2.0e-5 } }"#, r#""transport": { "model": "mixtureAveraged", "lennardJones": {
      "NH3": { "sigma": 2.900, "epsilonOverK": 558.3 }, "AIR": { "sigma": 3.711, "epsilonOverK": 78.6 } } }"#),
    ]);
    let rad = shipped("plumeMcCaffreyRad.jsonc", &[(r#""model": "P1""#, r#""model": "fvDOM""#)]);
    let model = plume("RNGkEpsilon");
    let log = scratch("log").join("p.csv").to_string_lossy().into_owned();
    let cases: [(&str, &str, &[&str], &[&str]); 5] = [
        ("gamg", &gamg, &TIME, &["-graph", "solvers/p", "GAMG", "81.16"]),
        ("plog", &text, &[&TIME[..], &["-pLog", &log]].concat(), &["-graph", "-pLog", "81.17"]),
        ("averaged", &averaged, &TIME, &["-graph", "mixtureAveraged", "81.17"]),
        ("radiation", &rad, &["-iters", "3"], &["-graph", "radiation", "81.17"]),
        ("model", &model, &["-endTime", "0.004", "-deltaT", "0.002"], &["-graph", "RNGkEpsilon", "81.17"]),
    ];
    for (name, text, args, words) in cases {
        let e = refusal(name, text, args);
        if e.contains("no CUDA") || e.contains("CUDA_ERROR_NO_DEVICE") {
            return;
        }
        assert!(words.iter().all(|w| e.contains(w)), "{name}: {e}");
    }
}
