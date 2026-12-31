// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT 81.18 - `ofgpu-vof -device cpu`, the program itself against itself.
//!
//! G1: four shipped cases and GAMG against the card after one step and after twenty: every
//! file written and every line printed but the clock's. The checkpoint has every
//! bit of the state. It is judged where both have the same functions and no
//! contraction (`OFGPU_SAME_MATH=1` at the build); without, the size of the
//! difference is printed. G2: the same bytes for any count of threads and any
//! level of instructions. G6: it runs where no card is and opens no driver, and
//! what it does not do is refused by name.
//!
//! The engine is the one of `cpu/target/release`, built before. No GPL-licensed
//! source was consulted.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const EXE: &str = env!("CARGO_BIN_EXE_ofgpu-vof");
/// A case with its time step: at a fixed one, so that twenty are twenty. The
/// last is the second with GAMG for its pressure.
const CASES: [(&str, f64); 5] =
    [("damBreak", 0.0005), ("sloshingTank", 0.002), ("nitrogenTankAccurate", 0.001), ("closedNitrogenTank", 0.001), (GAMG, 0.002)];
const GAMG: &str = "sloshingTankGamg";
const SINGLE: bool = std::mem::size_of::<ofgpu::Scalar>() == 4;

/// A process that opens no window of its own.
fn quiet(program: impl AsRef<std::ffi::OsStr>) -> Command {
    #[allow(unused_mut)]
    let mut c = Command::new(program);
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000); // CREATE_NO_WINDOW
    c
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ofgpu-vof-engine-{}", std::process::id())).join(tag);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn has_card() -> bool {
    quiet("nvidia-smi").arg("-L").output().is_ok_and(|o| o.status.success() && !o.stdout.is_empty())
}

/// The program on a copy of a shipped case in `dir`.
fn program(dir: &Path, case: &str, more: &[&str], env: &[(&str, &str)]) -> Output {
    let name = format!("{case}.jsonc");
    let shipped = name.replace("Gamg", "");
    let mut text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases").join(&shipped)).unwrap();
    if case == GAMG {
        assert!(text.contains("\"DIC\""));
        text = text.replace("\"DIC\"", "\"GAMG\"");
    }
    std::fs::write(dir.join(&name), text.replace("\"adjustTimeStep\": true", "\"adjustTimeStep\": false")).unwrap();
    let mut c = quiet(EXE);
    c.current_dir(dir).arg(&name).args(more).env_remove("OFGPU_DEVICE").env_remove("OFGPU_CPU_THREADS").envs(env.iter().copied());
    c.output().unwrap()
}

/// What a run wrote, by the path of each file, and what it printed.
struct Ran {
    files: BTreeMap<String, Vec<u8>>,
    said: Vec<String>,
}

fn run(case: &str, dt: f64, steps: usize, tag: &str, env: &[(&str, &str)]) -> Ran {
    let dir = scratch(&format!("{case}-{steps}-{tag}"));
    let (dt, end, n) = (dt.to_string(), format!("{:.6}", dt * steps as f64), steps.to_string());
    let o = program(&dir, case, &["-deltaT", &dt, "-endTime", &end, "-reportEvery", "1", "-restartWrite", &n, "-tankHistory"], env);
    let said = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(o.status.success(), "{case}, {tag}: {said}{}", String::from_utf8_lossy(&o.stderr));
    let root = dir.join(format!("{case}_jsonc"));
    let (mut files, mut todo) = (BTreeMap::new(), vec![root.clone()]);
    while let Some(d) = todo.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            if e.path().is_dir() {
                todo.push(e.path());
            } else {
                files.insert(e.path().strip_prefix(&root).unwrap().display().to_string(), std::fs::read(e.path()).unwrap());
            }
        }
    }
    assert!(files.keys().any(|f| f.ends_with(".mcr")) && files.len() > 4, "{case}, {tag}: {:?}", files.keys());
    let clock = |l: &&str| !l.starts_with("ofgpu vof |") && !["steps/s", " ms", "elapsed"].iter().any(|w| l.contains(w));
    Ran { files, said: said.lines().filter(clock).map(String::from).collect() }
}

/// The numbers of a text file, of a field those of its cells; none of a checkpoint.
fn numbers(name: &str, b: &[u8]) -> Vec<f64> {
    if name.ends_with(".mcr") {
        return Vec::new();
    }
    let t = String::from_utf8_lossy(b).replace('\r', "");
    let t = t.split_once("\n(\n").map_or(&t[..], |(_, rest)| rest.split_once("\n)").map_or(rest, |(cells, _)| cells));
    t.split(|c: char| c.is_whitespace() || "(),;".contains(c)).filter_map(|w| w.parse().ok()).collect()
}

/// What differs, in words; empty if nothing does.
fn apart(a: &Ran, b: &Ran) -> Vec<String> {
    let mut out = Vec::new();
    assert_eq!(a.files.keys().collect::<Vec<_>>(), b.files.keys().collect::<Vec<_>>());
    for (name, x) in &a.files {
        let y = &b.files[name];
        if x == y {
            continue;
        }
        let (p, q) = (numbers(name, x), numbers(name, y));
        let most = p.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let far = p.iter().zip(&q).fold(0.0f64, |m, (v, w)| m.max((v - w).abs()));
        let count = x.iter().zip(y).filter(|(v, w)| v != w).count();
        out.push(if p.is_empty() { format!("{name}: {count} bytes of {}", x.len()) } else { format!("{name}: by {far:.1e} at most where the largest is {most:.1e}") });
    }
    let lines = a.said.iter().zip(&b.said).filter(|(p, q)| p != q).count();
    if lines > 0 || a.said.len() != b.said.len() {
        let first = a.said.iter().zip(&b.said).find(|(p, q)| p != q);
        out.push(format!("{lines} lines printed, the first:\n    {}\n    {}", first.map_or("", |f| f.0), first.map_or("", |f| f.1)));
    }
    out
}

#[test]
fn g1_against_the_card() {
    if !has_card() {
        return println!("[G1] skipped: no card to compare with");
    }
    let same = env!("OFGPU_SAME_MATH_BUILD") == "1";
    let mut missed = Vec::new();
    for (case, dt) in CASES {
        for steps in [1, 20] {
            let (card, cpu) = (run(case, dt, steps, "card", &[]), run(case, dt, steps, "cpu", &[("OFGPU_DEVICE", "cpu")]));
            let d = apart(&card, &cpu);
            let what = if d.is_empty() { format!("{} files and {} lines, bit for bit", card.files.len(), card.said.len()) } else { format!("\n  {}", d.join("\n  ")) };
            println!("[G1] {case}, {}, {steps} steps: {what}", if SINGLE { "f32" } else { "f64" });
            if same && !d.is_empty() {
                missed.push(format!("{case}, {steps} steps"));
            }
        }
    }
    println!("[G1] {}", if same { "the same functions on both, no contraction" } else { "the shipped cubins: differences are printed, not judged" });
    assert!(missed.is_empty(), "not the card's bits: {missed:?}");
}

#[test]
fn g2_threads_and_instructions() {
    for (case, dt) in CASES {
        let first = run(case, dt, 20, "1", &[("OFGPU_DEVICE", "cpu"), ("OFGPU_CPU_THREADS", "1")]);
        for (threads, level) in [("3", ""), ("8", ""), ("8", "base"), ("3", "avx2"), ("1", "base")] {
            let r = run(case, dt, 20, &format!("{threads}{level}"), &[("OFGPU_DEVICE", "cpu"), ("OFGPU_CPU_THREADS", threads), ("OFGPU_CPU_LEVEL", level)]);
            let d = apart(&first, &r);
            assert!(d.is_empty(), "{case}, {threads} threads {level}: {}", d.join("\n"));
        }
        println!("[G2] {case}, 20 steps: the same {} files with 1, 3 and 8 threads and every level", first.files.len());
    }
}

/// Where no card is: the option runs, and without it the error names it.
#[test]
fn g6_no_card() {
    let dir = scratch("g6");
    let none = [("CUDA_VISIBLE_DEVICES", "-1")];
    let short = ["-deltaT", "0.0005", "-endTime", "0.001"];
    let with = |more: &[&str]| program(&dir, "damBreak", &[&short[..], more].concat(), &none);
    let o = with(&["-device", "cpu", "-threads", "2"]);
    let said = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(o.status.success(), "{said}{}", String::from_utf8_lossy(&o.stderr));
    let first = said.lines().next().unwrap_or("");
    assert!(first.contains("processor, 2 threads") && !first.contains("MiB") && !first.contains("sm_"), "{first}");
    println!("[G6] {first}");
    let refusals: [(&[&str], &str); 7] = [
        (&[], "`-device cpu` runs it on the processor"),
        (&["-device", "gpu"], "`-device cpu` runs it on the processor"),
        (&["-threads", "2"], "-threads goes with -device cpu"),
        (&["-device", "tpu"], "-device: \"tpu\"; gpu or cpu"),
        (&["-device", "cpu", "-threads", "0"], "-threads: \"0\" is not a number from 1 to 1024"),
        (&["-device", "cpu", "-graph"], "leave -graph out"),
        (&["-device"], "missing value after -device"),
    ];
    for (more, word) in refusals {
        let o = with(more);
        let said = String::from_utf8_lossy(&o.stderr).into_owned();
        assert!(!o.status.success() && said.contains(word), "{more:?}: {said}");
        println!("[G6] {more:?}: {}", said.lines().find(|l| l.contains(word)).unwrap());
    }
}

/// A unit that the engine has not is an error with its name, not a kernel left out.
#[test]
fn g6_a_unit_that_is_not_there() {
    if std::env::var("VOF_ENGINE_CHILD").is_err() {
        let o = quiet(std::env::current_exe().unwrap())
            .args(["g6_a_unit_that_is_not_there", "--exact", "--nocapture"])
            .env("VOF_ENGINE_CHILD", "1")
            .env("OFGPU_DEVICE", "cpu")
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&o.stdout);
        assert!(o.status.success(), "{said}{}", String::from_utf8_lossy(&o.stderr));
        return said.lines().filter(|l| l.starts_with("[G6]")).for_each(|l| println!("{l}"));
    }
    let gpu = ofgpu::Gpu::new(0).unwrap();
    assert!(gpu.is_processor());
    let Err(e) = gpu.load(ofgpu::kernels::PRESSURE) else { panic!("pressure.cu is not for the engine") };
    assert!(e.to_string().contains("cuda/pressure.cu are not in the processor's engine"), "{e}");
    println!("[G6] {e}");
    #[cfg(windows)]
    {
        let ask = format!("(Get-Process -Id {}).Modules | Where-Object {{ $_.ModuleName -like 'nv*' }} | ForEach-Object {{ $_.FileName }}", std::process::id());
        let o = quiet("powershell").args(["-NoProfile", "-Command", &ask]).output().unwrap();
        let all: Vec<String> = String::from_utf8_lossy(&o.stdout).lines().map(|l| l.trim().to_lowercase()).filter(|l| !l.is_empty()).collect();
        println!("[G6] NVIDIA's names in the process: {all:?}");
        assert!(all.len() == 1 && all[0].ends_with("nvcuda.dll") && !all[0].contains("system32") && !all[0].contains("driverstore"), "{all:?}");
    }
}
