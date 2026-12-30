// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The reader: what it takes, what it refuses and by which name; and the
//! program's own options.

use std::path::{Path, PathBuf};
use std::process::Command;

use ofgpu_ultrafast::case::{Case, Side, Thermal};
use ofgpu_ultrafast::history::{HEADER, HEAT_HEADER};
use ofgpu_ultrafast::device::{self, Device};
use ofgpu_ultrafast::{program_name, NUMERICS};

fn shipped(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases").join(name)
}

/// The shipped sloshing case with one piece of its text replaced.
fn with(from: &str, to: &str) -> Result<Case, String> {
    let text = std::fs::read_to_string(shipped("sloshingTank.jsonc")).unwrap();
    assert!(text.contains(from), "the shipped case has no {from}");
    Case::parse(&text.replacen(from, to, 1), Path::new(".")).map_err(|e| e.0)
}

#[test]
fn the_shipped_cases_are_read() {
    let c = Case::read(&shipped("sloshingTank.jsonc")).unwrap();
    assert_eq!((c.cells, c.max, c.end_time), ([50, 40, 1], [1.0, 0.8, 0.02], 3.0));
    assert_eq!((c.rho, c.mu), ([998.2, 1.2], [1.002e-3, 1.8e-5]));
    assert_eq!(c.sides, [Side::Wall, Side::Wall, Side::Wall, Side::Open(0.0), Side::Empty, Side::Empty]);
    assert!(c.motion.is_some() && c.two_d());
    assert!(c.notes.iter().any(|n| n.contains("numerics") && n.contains("interfaceGravity")) && c.notes.iter().any(|n| n.contains("sigma")));
    assert!(Case::read(&shipped("damBreak.jsonc")).unwrap().motion.is_none());
}

#[test]
fn a_box_fills_the_shares_it_covers() {
    // half a cell of water on top of whole ones, and a box that ends inside a
    // cell in two directions
    let mut c = with("\"max\": [2, 0.5, 1]", "\"max\": [0.51, 0.49, 1]").unwrap();
    c.set_cells([50, 40, 1]).unwrap();
    let a = c.fractions();
    let at = |i: usize, j: usize| f64::from(a[i + 50 * j]);
    assert_eq!((at(3, 3), at(3, 25), at(27, 3)), (1.0, 0.0, 0.0));
    assert!((at(3, 24) - 0.5).abs() < 1e-6 && (at(25, 3) - 0.5).abs() < 1e-6 && (at(25, 24) - 0.25).abs() < 1e-6);
}

#[test]
fn what_it_cannot_do_is_refused_by_name() {
    let phase = "\"motion\": {";
    for (from, to, name) in [
        (phase, "\"phaseChange\": {}, \"motion\": {", "phaseChange"),
        ("\"sigma\": 0.0728", "\"sigma\": -1", "vof.sigma"),
        ("\"sigma\": 0.0728", "\"sigma\": 0.0728, \"sigmaT\": 1", "sigmaT"),
        ("\"rho\": 998.2", "\"rho\": 0", "vof.phases"),
        ("\"kind\": \"cartesian\"", "\"kind\": \"polyMesh\"", "mesh.kind"),
        ("\"cells\": [50, 40, 1]", "\"cells\": [50, 40, 2]", "empty"),
        ("\"cells\": [50, 40, 1]", "\"cells\": [50, 0, 1]", "mesh.cells"),
        ("\"kind\": \"open\"", "\"kind\": \"inlet\"", "inlet"),
        ("\"match\": \".*\"", "\"match\": \"left.*\"", "rightWall"),
        ("\"rotation\": { \"z\"", "\"rotation\": { \"x\"", "rotation.x"),
        ("\"alpha\": 0,", "\"alpha\": 2,", "initial.alpha"),
        ("\"endTime\": 3", "\"endTime\": 0", "run.endTime"),
        ("\"initial\": {", "\"turbulence\": {}, \"initial\": {", "turbulence"),
    ] {
        match with(from, to) {
            Ok(_) => panic!("{to}: taken"),
            Err(e) => assert!(e.contains(name), "{to}: the message does not name {name}: {e}"),
        }
    }
}

fn program(args: &[&str]) -> (bool, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_ofgpu-ultrafast")).args(args).output().unwrap();
    (o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr))
}

#[test]
fn the_program_writes_what_ofgpu_vof_writes() {
    let case = shipped("sloshingTank.jsonc");
    let case = case.to_str().unwrap();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("written");
    let (ok, text) = program(&[case, "-coarsen", "2", "-endTime", "0.5", "-write", "0.25", "-out", dir.to_str().unwrap()]);
    assert!(ok, "{text}");
    for word in ["steps/s", "cell updates/s", "iterations a step", "drift", "NOT applied", "nothing was clipped"] {
        assert!(text.contains(word), "no \"{word}\" in\n{text}");
    }
    let h = std::fs::read_to_string(dir.join("tankHistory.csv")).unwrap();
    let mut lines = h.lines();
    assert_eq!(lines.next(), Some(HEADER));
    let about: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("program.json")).unwrap()).unwrap();
    let cells = Case::read(Path::new(case)).unwrap().cells.map(|n| n.div_ceil(2));
    let own = serde_json::json!({ "program": program_name(), "numerics": NUMERICS, "case": "sloshingTank.jsonc", "endTime": 0.5, "cells": cells });
    let own = if device::chosen() == Device::Cpu { let mut v = own; v["device"] = "cpu".into(); v } else { own };
    assert_eq!(about, own);
    let theirs = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../rust/src/bin/vof.rs")).unwrap();
    assert!(theirs.contains(HEADER), "ofgpu-vof's header has changed");
    let first: Vec<f64> = lines.next().unwrap().split(',').map(|w| w.parse().unwrap()).collect();
    assert_eq!(first.len(), 15);
    assert_eq!((first[0], first[8]), (0.0, -9.81));
    assert!((first[10] - 0.01).abs() < 1e-9 && (first[11] - 0.5).abs() < 1e-9 && (first[12] - 0.2504).abs() < 1e-7); // the half cell counts at its centre
    assert!((first[14] - 0.02).abs() < 1e-7, "a level surface has the tank's own area");
    let last = h.lines().last().unwrap();
    assert!(last.starts_with("0.5,"), "{last}");
    // three times, each a file of the size its header states: 25 x 20 cells of
    // 5 values and three lengths
    let pvd = std::fs::read_to_string(dir.join("sloshingTank.pvd")).unwrap();
    assert_eq!(pvd.matches("<DataSet").count(), 3);
    for i in 0..3 {
        let v = std::fs::read(dir.join(format!("sloshingTank_{i:04}.vti"))).unwrap();
        let at = v.windows(16).position(|w| w == b"encoding=\"raw\">\n").unwrap() + 17;
        assert_eq!(v[at - 1], b'_');
        assert_eq!(u64::from_le_bytes(v[at..at + 8].try_into().unwrap()), 4 * 500);
        assert!(v[at + 3 * 8 + 4 * 5 * 500..].starts_with(b"\n</AppendedData>"));
        let sum: f32 = v[at + 8..at + 8 + 2000].chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).sum();
        // 25 x 12.5 cells of water
        assert!((sum - 312.5).abs() < 1e-3, "{sum}");
    }
}

#[test]
fn options_it_does_not_know_are_refused() {
    let case = shipped("sloshingTank.jsonc");
    let case = case.to_str().unwrap();
    for (args, word) in [
        (vec![case, "-fast"], "-fast"),
        (vec![case, "-maxCo", "none"], "-maxCo"),
        (vec![case, "-maxCo", "-1"], "-maxCo"),
        (vec![case, "-coarsen", "2", "-cells", "10", "10", "1"], "-coarsen"),
        (vec![], "usage"),
    ] {
        let (ok, text) = program(&args);
        assert!(!ok && text.contains(word), "{args:?}: {text}");
    }
    let (ok, text) = program(&[case, "-check"]);
    assert!(ok && text.contains("can be run") && !text.contains("steps/s"));
}

/// The shipped sloshing case, water 2 K above saturation under vapour at it,
/// with one piece of its text replaced.
fn hot(from: &str, to: &str) -> Result<String, String> {
    let mut text = std::fs::read_to_string(shipped("sloshingTank.jsonc")).unwrap();
    for (a, b) in [
        ("\"motion\": {", "\"phaseChange\": { \"model\": \"InterfaceHeat\", \"TSat\": 350, \"latentHeat\": 2.26e6 }, \"motion\": {"),
        ("\"rho\": 998.2,", "\"rho\": 998.2, \"cp\": 4182, \"kappa\": 0.6,"),
        ("\"rho\": 1.2,", "\"rho\": 1.2, \"cp\": 1005, \"kappa\": 0.026,"),
        ("\"alpha\": 0,", "\"alpha\": 0, \"T\": 350,"),
        ("\"alpha\": 1", "\"alpha\": 1, \"T\": 352"),
        (from, to),
    ] {
        assert!(text.contains(a), "no {a} in the case");
        text = text.replacen(a, b, 1);
    }
    Case::parse(&text, Path::new(".")).map(|_| text).map_err(|e| e.0)
}

#[test]
fn phase_change_is_read() {
    let c = Case::parse(&hot("\"TSat\": 350", "\"TSat\": 350, \"kinetics\": \"none\", \"initialAge\": 4, \"layer\": \"age\"").unwrap(), Path::new(".")).unwrap();
    let q = c.heat.as_ref().unwrap();
    assert_eq!((q.t_sat, q.latent, q.initial_age, q.start), (350.0, 2.26e6, 4.0, 350.0));
    assert_eq!((q.cp, q.kappa), ([4182.0, 1005.0], [0.6, 0.026]));
    assert_eq!((&q.sides[0], &q.sides[3]), (&Thermal::Insulated, &Thermal::Inflow(350.0)));
    assert!(q.renewal, "breaking is the default");
    let c2 = Case::parse(&hot("\"TSat\": 350", "\"TSat\": 350, \"renewal\": \"breaking\"").unwrap(), Path::new(".")).unwrap();
    assert!(c2.heat.unwrap().renewal);
    let c3 = Case::parse(&hot("\"TSat\": 350", "\"TSat\": 350, \"renewal\": \"none\", \"strain\": \"none\"").unwrap(), Path::new(".")).unwrap();
    assert!(!c3.heat.unwrap().renewal);
    // without gravity or the liquid's viscosity the default is "none"
    let c4 = Case::parse(&hot("\"mu\": 1.002e-3", "\"mu\": 0").unwrap(), Path::new(".")).unwrap();
    assert!(!c4.heat.unwrap().renewal && c4.notes.iter().any(|n| n.contains("viscosity")));
    let [liquid, gas] = c.superheats();
    assert_eq!((liquid[0], gas[0], liquid[50 * 39], gas[50 * 39]), (2.0, 0.0, 0.0, 0.0));
    for (t, want) in [
        ("{ \"type\": \"zeroGradient\" }", Thermal::Insulated),
        ("{ \"type\": \"fixedValue\", \"value\": 360 }", Thermal::Held(360.0)),
        ("{ \"type\": \"fixedFluxTemperature\", \"q\": 50 }", Thermal::Flux(50.0)),
    ] {
        let c = Case::parse(&hot("\"kind\": \"wall\"", &format!("\"kind\": \"wall\", \"T\": {t}")).unwrap(), Path::new(".")).unwrap();
        assert_eq!(c.heat.unwrap().sides[0], want);
    }
}

#[test]
fn phase_change_it_cannot_do_is_refused_by_name() {
    let wall = |t: &str| format!("\"kind\": \"wall\", \"T\": {t}");
    for (from, to, name) in [
        ("\"InterfaceHeat\"", "\"Lee\"", "Lee"),
        ("\"TSat\": 350", "\"TSat\": 350, \"kinetics\": \"Schrage\"", "Schrage"),
        ("\"TSat\": 350", "\"TSat\": 350, \"kinetics\": \"Tanasawa\"", "Tanasawa"),
        ("\"TSat\": 350", "\"TSat\": 350, \"layer\": \"cell\"", "layer"),
        ("\"TSat\": 350", "\"TSat\": 350, \"initialAge\": -1", "initialAge"),
        ("\"TSat\": 350", "\"TSat\": 350, \"renewal\": \"smallEddy\"", "smallEddy"),
        ("\"TSat\": 350", "\"TSat\": 350, \"strain\": \"resolved\"", "vof.phaseChange.strain"),
        ("\"TSat\": 350,", "", "TSat"),
        ("\"latentHeat\": 2.26e6", "\"latentHeat\": 0", "latentHeat"),
        ("\"cp\": 4182, ", "", "cp"),
        ("\"kappa\": 0.026,", "", "kappa"),
        ("\"T\": 350,", "", "initial.T"),
        ("\"T\": 352", "\"T\": -1", "initial.T"),
        ("\"rho\": 998.2", "\"rho\": 0.5", "denser"),
        ("\"kind\": \"wall\"", &wall("{ \"type\": \"codedFixedValue\" }"), "codedFixedValue"),
        ("\"kind\": \"wall\"", &wall("{ \"type\": \"fixedValue\" }"), "value"),
        ("\"kind\": \"wall\"", &wall("{ \"type\": \"zeroGradient\", \"q\": 1 }"), "q"),
    ] {
        match hot(from, to) {
            Ok(_) => panic!("{to}: taken"),
            Err(e) => assert!(e.contains(name), "{to}: the message does not name {name}: {e}"),
        }
    }
    // Without phase change a temperature has nothing to act on.
    let e = with("\"alpha\": 0,", "\"alpha\": 0, \"T\": 350,").unwrap_err();
    assert!(e.contains("T"), "{e}");
}

#[test]
fn the_program_writes_the_heat() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("hot");
    std::fs::create_dir_all(&dir).unwrap();
    let case = dir.join("hot.jsonc");
    std::fs::write(&case, hot("\"TSat\"", "\"TSat\"").unwrap()).unwrap();
    let (ok, text) = program(&[case.to_str().unwrap(), "-endTime", "0.5", "-out", dir.to_str().unwrap()]);
    assert!(ok, "{text}");
    for word in ["not put into the flow", "evaporated", "% of the liquid a day", "the vapour left out of the flow"] {
        assert!(text.contains(word), "no \"{word}\" in\n{text}");
    }
    let theirs = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../rust/src/bin/vof.rs")).unwrap();
    let (shared, ours) = HEAT_HEADER.split_once(",meanLayerAge").unwrap();
    assert_eq!(ours, ",energyLoss,breakingLoss,renewalVelocity,breakingRatio");
    let shared = shared.strip_prefix(",liquidMassRate").unwrap();
    assert!(theirs.contains(&format!("\"{shared}\"")) && theirs.contains("liquidMassRate"), "ofgpu-vof's columns have changed");
    let h = std::fs::read_to_string(dir.join("tankHistory.csv")).unwrap();
    assert_eq!(h.lines().next(), Some(format!("{HEADER}{HEAT_HEADER}").as_str()));
    let last: Vec<f64> = h.lines().last().unwrap().split(',').map(|w| w.parse().unwrap()).collect();
    assert_eq!(last.len(), 27);
    assert!(last[15] < 0.0 && last[16] > 0.0 && last[17] > 0.0 && last[20] > 0.0 && last[21] > 0.0 && last[22] > 0.0, "{last:?}");
    // the temperature is the last of the file's fields
    let name = std::fs::read_to_string(&case).unwrap().split("\"name\": \"").nth(1).unwrap().split('"').next().unwrap().to_string();
    let v = std::fs::read(dir.join(format!("{name}_0000.vti"))).unwrap();
    let end = v.windows(16).rposition(|w| w == b"\n</AppendedData>").unwrap();
    let t: Vec<f32> = v[end - 8000..end].chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(t.len(), 2000);
    assert!((t[0] - 352.0).abs() < 1e-3 && (t[1999] - 350.0).abs() < 1e-3, "{} {}", t[0], t[1999]);
}
