// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! OUT-01 through the programs: ten steps are ten steps in either build
//! (`SPEC-LIT` 20.19), a run cut by a checkpoint has the whole run's times,
//! and `ofgpu-buoyant` finds its pressure solver in a sealed box under
//! `single` (§118.12).
//!
//! `#[ignore]`: they need a CUDA device. Run them with `--ignored`.
//!
//! No GPL-licensed source was consulted.

use std::path::{Path, PathBuf};
use std::process::Command;

const SINGLE: bool = cfg!(feature = "single");

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ofgpu-out01-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("scratch dir");
    d
}

fn run(exe: &str, case: &Path, args: &[&str]) -> String {
    let t0 = std::time::Instant::now();
    let out = Command::new(exe).arg(case).args(args).output().expect("run the program");
    eprintln!("{} {args:?}: {:.1} s", case.display(), t0.elapsed().as_secs_f64());
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let last = &text[text.len().saturating_sub(4000)..];
    assert!(out.status.success(), "{}\n{last}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    text
}

/// The named columns of a table of the monitor's.
fn columns(path: &Path, names: &[&str]) -> Vec<Vec<f64>> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let head: Vec<&str> = lines.next().expect("names").split(',').collect();
    let rows: Vec<Vec<f64>> = lines.map(|l| l.split(',').map(|w| w.parse().unwrap_or(f64::NAN)).collect()).collect();
    let of = |name: &&str| head.iter().position(|h| h == name).unwrap_or_else(|| panic!("{name}: {head:?}"));
    names.iter().map(of).map(|i| rows.iter().map(|r| r[i]).collect()).collect()
}

/// C472: under `single` ten steps of 0.0002 s left an eleventh of 2e-10 s, and
/// its pressure pushed on the wall with 1e6 N. A last step that the end leaves
/// a trace of goes with the one before.
#[test]
#[ignore = "needs a CUDA device"]
fn ten_steps_are_ten_steps() {
    let dir = scratch("steps");
    // (endTime, steps, the last one's length): whole, a trace over, half over.
    for (name, end, steps, last) in [("whole", 0.002, 10, 2e-4), ("trace", 0.002001, 10, 2.01e-4), ("half", 0.0021, 11, 1e-4)] {
        let case = dir.join(format!("{name}.jsonc"));
        let text = format!(
            r#"{{
  "name": "{name}",
  "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0, 0, 0], "max": [0.5, 1.125, 0.25] }}, "cells": [8, 36, 1],
    "boundaries": {{ "xmin": "left", "xmax": "right", "ymin": "floor", "ymax": "top", "zmin": "back", "zmax": "front" }} }},
  "physics": {{ "gravity": [0, -9.81, 0], "fluid": {{ "nu": 1e-6, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }}, "buoyancy": "densityRatio" }},
  "vof": {{
    "phases": [ {{ "name": "water", "rho": 1000, "mu": 1e-3 }}, {{ "name": "air", "rho": 1.2, "mu": 1.8e-5 }} ],
    "sigma": 0.0728, "alpha": {{ "cAlpha": 1, "maxAlphaCo": 0.5, "maxAlphaSubCycles": 10, "nAlphaLimiterIters": 3 }} }},
  "patches": [ {{ "match": "(back|front)", "kind": "empty" }},
    {{ "match": "top", "kind": "open", "p": {{ "type": "fixedValue", "value": 0 }} }}, {{ "match": ".*", "kind": "wall" }} ],
  "initial": {{ "U": [0, 0, 0], "p": 0, "alpha": 0, "regions": [ {{ "box": {{ "min": [-1, -1, -1], "max": [2, 1, 1] }}, "alpha": 1 }} ] }},
  "numerics": {{
    "algorithm": {{ "kind": "PIMPLE", "correctors": 3 }}, "ddt": "Euler",
    "div": {{ "default": "Gauss upwind", "div(rhoPhi,U)": "Gauss upwind" }}, "grad": "Gauss linear",
    "laplacian": {{ "snGrad": "uncorrected", "nonOrthogonalCorrectors": 0 }}, "relaxation": {{ "U": 1 }},
    "solvers": [
      {{ "match": "p_rgh", "solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-7, "relTol": 0, "maxIter": 1000 }},
      {{ "match": "U", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-10, "relTol": 0, "maxIter": 200 }} ] }},
  "run": {{ "endTime": {end}, "deltaT": 0.0002 }},
  "output": {{ "forces": [ {{ "name": "left", "patches": ["left"], "about": [0, 0, 0] }} ] }}
}}"#
        );
        std::fs::write(&case, text).expect("write the case");
        run(env!("CARGO_BIN_EXE_ofgpu-vof"), &case, &[]);
        let [t, f] = &columns(&dir.join(format!("{name}_jsonc/forces.csv")), &["t", "Fx_left"])[..] else { panic!("two columns") };
        let shortest = t.windows(2).map(|w| w[1] - w[0]).fold(t[0], f64::min);
        eprintln!("{name}: {} steps to t = {}, the shortest {shortest:e} s; Fx {:?}", t.len(), t[t.len() - 1], &f[f.len() - 3..]);
        assert_eq!(t.len(), steps, "{name}: t = {t:?}");
        assert!((t[steps - 1] - end).abs() < 1e-15, "{name} ends at {}", t[steps - 1]);
        assert!((t[steps - 1] - t[steps - 2] - last).abs() < 1e-12, "{name}: the last step");
        // The last row's force within the scatter of the rows before it.
        let (lo, hi) = f[1..steps - 1].iter().fold((f64::MAX, f64::MIN), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
        let scatter = (hi - lo).max(1e-3 * lo.abs());
        assert!((lo - scatter..=hi + scatter).contains(&f[steps - 1]), "{name}: {} N after {lo} to {hi} N", f[steps - 1]);
    }
}

/// C511: the checkpoint of `ofgpu-lowmach` keeps the clock of the run, so the
/// rows of a run cut by it are the whole run's to the byte.
#[test]
#[ignore = "needs a CUDA device"]
fn a_cut_run_has_the_whole_runs_times() {
    let dir = scratch("cut");
    let case = |name: &str| {
        let path = dir.join(format!("{name}.jsonc"));
        let wall = |patch: &str, t: &str| {
            format!(
                r#"{{ "match": "{patch}", "kind": "wall", "U": {{ "type": "fixedValue", "value": [0, 0, 0] }},
      "p": {{ "type": "zeroGradient" }}, "T": {t} }}"#
            )
        };
        let text = format!(
            r#"{{
  "name": "{name}",
  "mesh": {{ "kind": "cartesian", "bounds": {{ "min": [0, 0, 0], "max": [1, 1, 1] }}, "cells": [8, 8, 8],
    "boundaries": {{ "xmin": "a", "xmax": "b", "ymin": "c", "ymax": "d", "zmin": "e", "zmax": "f" }} }},
  "physics": {{ "gravity": [0, 0, -9.81], "fluid": {{ "nu": 1.5e-5, "Pr": 0.71, "Prt": 0.85, "TRef": 293.15 }}, "buoyancy": "densityRatio" }},
  "patches": [ {}, {} ],
  "initial": {{ "U": [0.1, 0, 0], "T": 293.15, "p": 0 }},
  "numerics": {{ "algorithm": {{ "kind": "PIMPLE", "correctors": 2 }}, "ddt": "Euler", "div": {{ "default": "Gauss upwind" }}, "grad": "Gauss linear",
    "laplacian": {{ "snGrad": "corrected", "nonOrthogonalCorrectors": 0 }}, "relaxation": {{ "U": 1, "p": 1, "T": 1 }},
    "solvers": [ {{ "match": "p", "solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-7, "relTol": 0, "maxIter": 300 }},
      {{ "match": "(U|T)", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 1e-7, "relTol": 0, "maxIter": 200 }} ] }},
  "run": {{ "endTime": 0.4, "deltaT": 0.005 }},
  "output": {{ "probes": [ {{ "name": "m", "point": [0.5, 0.5, 0.61], "fields": ["U", "T"] }} ],
    "forces": [ {{ "name": "all", "patches": ["a", "b", "c", "d", "e", "f"], "about": [0.5, 0.5, 0], "interval": 7 }} ],
    "average": {{ "from": 0.05, "fields": ["T"] }} }}
}}"#,
            wall("e", r#"{ "type": "fixedValue", "value": 350 }"#),
            wall(".*", r#"{ "type": "zeroGradient" }"#)
        );
        std::fs::write(&path, text).expect("write the case");
        path
    };
    let lowmach = env!("CARGO_BIN_EXE_ofgpu-lowmach");
    let to = |end: &'static str| ["-endTime", end, "-deltaT", "0.005", "-sealed"];
    let (whole, part) = (case("whole"), case("part"));
    run(lowmach, &whole, &to("0.4"));
    run(lowmach, &part, &[&to("0.26")[..], &["-restartWrite", "40"]].concat());
    let kept = dir.join("kept.mcr");
    std::fs::copy(dir.join("part_jsonc/restart.mcr"), &kept).expect("the checkpoint");
    run(lowmach, &part, &[&to("0.4")[..], &["-restartFrom", &kept.to_string_lossy()]].concat());
    for f in ["probes.csv", "forces.csv", "0.4/T", "0.4/U", "0.4/TMean"] {
        let read = |c: &str| std::fs::read(dir.join(c).join(f)).unwrap_or_else(|e| panic!("{c}/{f}: {e}"));
        assert!(read("whole_jsonc") == read("part_jsonc"), "{f} of the cut run differs");
    }
}

/// C500: the box in which the trial of the pressure solvers had no end under
/// `single`. It chooses, runs, and gives the answer of the solver named.
#[test]
#[ignore = "needs a CUDA device"]
fn the_trial_of_the_pressure_solvers_ends_in_a_sealed_box() {
    let dir = scratch("sealed");
    let tolerance = if SINGLE { "1e-5" } else { "1e-12" };
    let mut answers = Vec::new();
    for (name, more) in [("chosen", &[][..]), ("named", &["-backend", "pbicgstab"][..])] {
        let case = dir.join(name);
        let made = Command::new(env!("CARGO_BIN_EXE_ofgpu-generate-mesh")).arg("cavity").arg(&case).args(["4", "4", "8"]).output();
        assert!(made.expect("run the generator").status.success());
        let write = |file: &str, text: String| std::fs::write(case.join(file), text).expect("a case file");
        write(
            "constant/g",
            "FoamFile\n{\n    format ascii;\n    class uniformDimensionedVectorField;\n    object g;\n}\ndimensions [0 1 -2 0 0 0 0];\nvalue (0 0 -9.81);\n".into(),
        );
        let solution = std::fs::read_to_string(case.join("system/fvSolution")).expect("fvSolution");
        write("system/fvSolution", solution.replace("1e-08", tolerance).replace("0.01;", "0;").replace("0.1;", "0;"));
        let args = [&["-endTime", "0.0009765625", "-deltaT", "0.0001220703125", "-nCorrectors", "1", "-noPotential"][..], more].concat();
        let t0 = std::time::Instant::now();
        let text = run(env!("CARGO_BIN_EXE_ofgpu-buoyant"), &case, &args);
        text.lines().skip_while(|l| !l.starts_with("pressure backend")).take(5).for_each(|l| eprintln!("  {l}"));
        assert!(t0.elapsed().as_secs_f64() < 40.0, "{name}: the trial has no end");
        let u = std::fs::read_to_string(case.join("0.000976562/U")).expect("U");
        let at = u.find("\n(").expect("a list") + 2;
        let u: Vec<f64> = u[at..at + u[at..].find("\n)").expect("its end")]
            .split(|c: char| c.is_whitespace() || c == '(' || c == ')')
            .filter_map(|w| w.parse().ok())
            .collect();
        assert_eq!(u.len(), 3 * 128);
        answers.push(u);
    }
    let most = answers[1].iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let off = answers[0].iter().zip(&answers[1]).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("U chosen against named: off by {off:.2e} of {most:.2e} m/s");
    // The files hold six digits.
    let bar = if SINGLE { 1e-4 } else { 1e-6 };
    assert!(off <= bar * most, "off by {off:e} of {most:e}");
}
