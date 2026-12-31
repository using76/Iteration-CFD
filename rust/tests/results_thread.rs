// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 44.11 through the program `ofgpu-vof`, whose results are written
//! while it goes on:
//!
//! * killed in the middle of a write, at three places of the run: every time
//!   folder that stands holds the bytes of the run that was not cut, the
//!   checkpoint names a time that stands, and a run from it ends with those
//!   bytes;
//! * a write that cannot be made ends the run at a later step, the last one
//!   at its end, with the error and the exit code 1, and the times before it
//!   stand whole.
//!
//! A machine without a card passes vacuously.
//!
//! No GPL-licensed source was consulted.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

const CASE: &str = include_str!("../../cases/damBreak.jsonc");
/// Twelve writes of five steps each.
const ARGS: [&str; 4] = ["-endTime", "0.012", "-writeInterval", "0.001"];
/// A checkpoint after each.
const CHECKPOINTS: [&str; 2] = ["-restartWrite", "5"];

fn case(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ofgpu_results_thread_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("a scratch folder");
    // More cells, for writes that take a while.
    let text = CASE.replace("\"cells\": [60, 36, 1]", "\"cells\": [120, 72, 1]");
    assert_ne!(text, CASE, "the shipped case has other cells");
    std::fs::write(d.join("dam.jsonc"), text).expect("the case");
    d
}

fn program(dir: &Path, more: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_ofgpu-vof"));
    c.current_dir(dir).arg("dam.jsonc").args(ARGS).args(more);
    // Each step as one graph (81.16), where the build has it: many times
    // faster on a card that other programs use.
    if !cfg!(feature = "single") {
        c.arg("-graph");
    }
    c
}

fn text(o: &Output) -> String {
    format!("{}\n{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

type Folder = BTreeMap<String, Vec<u8>>;

/// The time folders under `root` - names that are numbers - with their files;
/// and the names that are neither a time nor known.
fn times(root: &Path) -> (BTreeMap<String, Folder>, Vec<String>) {
    let (mut out, mut other) = (BTreeMap::new(), Vec::new());
    for e in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.parse::<f64>().is_ok() {
            let files = std::fs::read_dir(e.path()).expect("a time folder").flatten().map(|f| {
                (f.file_name().to_string_lossy().into_owned(), std::fs::read(f.path()).expect("a field"))
            });
            out.insert(name, files.collect());
        } else if name.starts_with('.') {
            other.push(name);
        }
    }
    (out, other)
}

#[test]
fn a_killed_run_leaves_whole_times_and_goes_on_from_its_checkpoint() {
    if ofgpu::Gpu::new(0).is_err() {
        return;
    }
    let whole = case("whole");
    let done = program(&whole, &CHECKPOINTS).output().expect("run");
    assert!(done.status.success(), "{}", text(&done));
    let (want, left) = times(&whole.join("dam_jsonc"));
    assert_eq!((want.len(), left.len()), (12, 0));

    for k in 1..=3 {
        let dir = case("cut");
        let out = dir.join("dam_jsonc");
        let mut child = program(&dir, &CHECKPOINTS).stdout(Stdio::null()).stderr(Stdio::null()).spawn().expect("run");
        // Until a write is under way with 3 k times before it.
        let since = Instant::now();
        let cut = loop {
            let names: Vec<String> = std::fs::read_dir(&out)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect();
            let stand = names.iter().filter(|n| n.parse::<f64>().is_ok()).count();
            if stand >= 3 * k {
                if let Some(part) = names.iter().find(|n| n.ends_with(".part") && !n.contains("mcr")) {
                    child.kill().expect("kill");
                    break part.clone();
                }
            }
            assert!(child.try_wait().expect("the run").is_none(), "the run ended before it was cut");
            assert!(since.elapsed() < Duration::from_secs(600), "no write was seen");
        };
        child.wait().expect("the end of it");

        let (have, _) = times(&out);
        println!("cut {k}: at {cut}, {} times stand", have.len());
        assert!(have.len() >= 3 * k && have.len() < 12);
        for (t, files) in &have {
            assert!(want[t] == *files, "cut {k}: the folder {t} is not the uncut run's");
        }

        let on = program(&dir, &["-restartFrom", "dam_jsonc/restart.mcr"]).output().expect("go on");
        let said = text(&on);
        assert!(on.status.success(), "{said}");
        let at = said.split("(t = ").nth(1).and_then(|s| s.split(',').next()).expect("the checkpoint's time");
        let at: f64 = at.parse().expect("a time");
        assert!(have.keys().any(|t| (t.parse::<f64>().expect("a time") - at).abs() < 1e-9), "t = {at} does not stand");
        let (have, left) = times(&out);
        // It writes a few times more at first: its schedule starts from zero.
        for (t, files) in &want {
            assert!(have.get(t) == Some(files), "cut {k}: the run that went on has another {t}");
        }
        assert!(left.is_empty(), "{left:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
    let _ = std::fs::remove_dir_all(&whole);
}

#[test]
fn a_write_that_fails_ends_the_run_with_its_error() {
    if ofgpu::Gpu::new(0).is_err() {
        return;
    }
    for (blocked, stand, early) in [("0.004", 3, true), ("0.012", 11, false)] {
        let dir = case("blocked");
        let out = dir.join("dam_jsonc");
        std::fs::create_dir_all(&out).expect("the output folder");
        // A file where the folder in the making must go.
        std::fs::write(out.join(format!(".{blocked}.part")), "in the way").expect("block it");
        let run = program(&dir, &[]).output().expect("run");
        let said = text(&run);
        assert_eq!(run.status.code(), Some(1), "{said}");
        assert!(said.contains(&format!(".{blocked}.part")), "{said}");
        assert_eq!(said.contains("steps to t = "), !early, "where it stopped:\n{said}");
        let (have, _) = times(&out);
        assert_eq!(have.len(), stand, "{:?}", have.keys());
        assert!(have.values().all(|f| f.len() == 3), "each whole");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
