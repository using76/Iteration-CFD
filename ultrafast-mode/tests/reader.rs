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

use ofgpu_ultrafast::case::{Case, Side};
use ofgpu_ultrafast::history::HEADER;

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
