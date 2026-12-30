// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The gates of the processor's engine (cpu/README.md): G1, it against the card,
//! every field and every number after one step and after about fifty; G2, the
//! same bytes for any count of threads and any level of instructions; G6, it runs
//! where there is no card and never opens the driver.
//!
//! A process has one device, so each run is a process of its own: this program
//! again, for its test `child` alone.
//!
//! G1 is bit for bit where both have the same library functions, that is with
//! OFGPU_SAME_MATH=1 at the build; without, CUDA's sinf, asinf, cbrtf and the
//! others differ from ours by a unit in the last place or two, and what comes of
//! that is printed, not judged.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::*;
use ofgpu_ultrafast::abi::{Ctl, Row};
use ofgpu_ultrafast::case::Case;
use ofgpu_ultrafast::program_name;
use ofgpu_ultrafast::solver::{Options, Solver};

fn shipped(name: &str, cells: [usize; 3]) -> Case {
    let mut c = Case::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("cases").join(name)).expect("the shipped case");
    c.set_cells(cells).expect("the mesh");
    c
}

/// Water in a box, rolling, with an open top and loads; the column falls.
fn box_of_water() -> Case {
    Tank {
        size: [1.0, 0.8, 0.5], cells: [45, 34, 20], open: true, two_d: false, end: 1.0,
        vof: r#", "motion": { "centre": [0.5, 0, 0], "rampTime": 0.2, "rotation": { "z": [ { "amplitude": 6, "period": 1.2 } ], "y": [ { "amplitude": 3, "period": 0.9 } ] } },
             "loads": { "about": [0.1, 0.2, 0.3] }, "pressurePoints": [ { "name": "side", "position": [0, 0.07, 0.23] } ]"#.into(),
        regions: r#"{ "box": { "min": [-1,-1,-1], "max": [0.45,0.65,0.35] }, "alpha": 1 }, { "box": { "min": [-1,-1,-1], "max": [2,0.15,1] }, "alpha": 1 }"#.into(),
        ..Tank::default()
    }
    .case()
}

/// A shipped case in a lying cylinder with round heads and a plate; `wall` is what its wall passes.
fn rounded(name: &str, wall: &str) -> Case {
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("cases").join(name)).unwrap();
    let tank = format!(r#""gasSpace": {{}}, "tank": {{ "shape": "cylinder", "axis": "x", "centre": [0.6, 0.4, 0.4], "radius": 0.4, "length": 0.8, "heads": {{ "ellipsoid": 0.2 }}{wall},
        "baffles": [ {{ "normal": "x", "at": 0.6, "max": [2, 0.25, 2] }} ] }}"#);
    let mut c = Case::parse(&text.replacen(r#""gasSpace": {}"#, &tank, 1), Path::new(".")).expect("the case");
    c.set_cells([36, 24, 24]).expect("the mesh");
    c
}

/// Such a tank of nitrogen that evaporates at a pressure that stays.
fn round_tank() -> Case {
    let mut t = tank_of(&FLUIDS[0], [1.0, 0.5, 0.5], [40, 20, 20], 1.0, r#", "mixing": "waves""#);
    t.vof += r#", "tank": { "shape": "cylinder", "axis": "x", "centre": [0.5, 0.25, 0.25], "radius": 0.25, "length": 0.6, "heads": { "ellipsoid": 0.2 },
             "baffles": [ { "normal": "x", "at": 0.5, "max": [1, 0.15, 1] } ] },
             "motion": { "centre": [0.5, 0, 0.25], "rampTime": 0.1, "rotation": { "z": [ { "amplitude": 5, "period": 1.1 } ] } },
             "loads": { "about": [0.5, 0, 0.25] }"#;
    t.regions = r#"{ "box": { "min": [-1,-1,-1], "max": [9,0.21,9] }, "alpha": 1, "T": 79.355 }"#.into();
    t.case()
}

/// The cases of the gate, and the time over which each makes fifty steps: more
/// where the solver's own step is shorter than a fiftieth of it.
const CASES: [(&str, f64); 8] = [
    ("sloshing box", 0.6), ("box of water", 0.5), ("sealed nitrogen tank", 0.8), ("closed tank", 0.8), ("round tank with a plate", 0.5),
    ("closed round tank with a plate", 0.8), ("boiling walls", 0.8), ("boiling walls in a round tank", 0.8),
];
fn case(name: &str) -> Case {
    match name {
        "sloshing box" => sloshing([50, 40, 1]),
        "box of water" => box_of_water(),
        "sealed nitrogen tank" => {
            let mut t = tank_of(&FLUIDS[0], [1.2, 0.8, 0.8], [36, 24, 24], 1.0, "");
            t.vof += r#", "motion": { "centre": [0.6, 0, 0.4], "rampTime": 0.1, "rotation": { "z": [ { "amplitude": 4, "period": 1.4 } ] } }"#;
            t.regions = r#"{ "box": { "min": [-1,-1,-1], "max": [9,0.41,9] }, "alpha": 1, "T": 79.355 }"#.into();
            t.case()
        }
        "closed tank" => shipped("sealedNitrogenTank.jsonc", [36, 24, 24]),
        "round tank with a plate" => round_tank(),
        "closed round tank with a plate" => rounded("sealedNitrogenTank.jsonc", ""),
        "boiling walls in a round tank" => {
            rounded("warmHydrogenTank.jsonc", r#", "T": { "type": "externalConvection", "h": 0.05, "TInf": 300, "wall": { "rhoCpDelta": 1200 } }"#)
        },
        "boiling walls" => shipped("warmHydrogenTank.jsonc", [36, 24, 24]),
        n => panic!("{n}?"),
    }
}

fn bytes<T>(v: &[T]) -> &[u8] {
    // SAFETY: the plain structs of src/abi.rs and numbers, read as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

/// Does nothing unless a gate below started it.
#[test]
fn child() {
    let Ok(to) = std::env::var("UF_CHILD") else { return };
    let [dir, name, stop]: [&str; 3] = to.split('|').collect::<Vec<_>>().try_into().unwrap();
    let (dir, stop) = (Path::new(dir), stop.parse::<f64>().unwrap());
    let max_dt = if stop > 1e-3 { stop / 50.0 } else { 1e30 };
    let mut s = Solver::new(case(name), Options { max_dt, ..Options::default() }).unwrap();
    let mut rows = vec![s.initial_row().unwrap()];
    let mut loads: Vec<f64> = Vec::new();
    let mut c = s.run_with(stop, &mut |r, l| {
        rows.push(*r);
        loads.extend(l);
        Ok(())
    }).unwrap();
    (c.n_batch, c.batch_max) = (0, 0); // by the time a step takes, not by the flow
    std::fs::write(dir.join("pool"), bytes(&s.pool().unwrap())).unwrap();
    std::fs::write(dir.join("rows"), bytes(&rows)).unwrap();
    std::fs::write(dir.join("loads"), bytes(&loads)).unwrap();
    std::fs::write(dir.join("ctl"), bytes(&[c])).unwrap();
    std::fs::write(dir.join("skins"), bytes(&s.skins().unwrap())).unwrap();
    // Where each field begins in the pool.
    let (g, base) = (&s.g, s.g.l[0].b[0]);
    let mut at = vec![("p", g.p), ("phi", g.phi), ("F", g.f), ("Ap", g.ap), ("pd", g.pd), ("alpha", g.a[0]), ("alpha (last sweep)", g.a[1])];
    at.extend([("U", g.u[0]), ("V", g.u[1]), ("W", g.u[2]), ("u", g.q[0][0]), ("v", g.q[0][1]), ("w", g.q[0][2])]);
    at.extend([("T liquid", g.th[0][0]), ("T gas", g.th[0][1]), ("age", g.tau[0]), ("area", g.area), ("gas age", g.gas_age[0]), ("vapour", g.src)]);
    at.extend([("share", g.real[0]), ("planes", g.plane[0])]);
    let lines: Vec<String> = at.into_iter().filter(|a| a.1 >= base).map(|(n, a)| format!("{n}|{}|{}", (a - base) / 4, g.l[0].s[2] * (g.l[0].n[2] + g.three))).collect();
    std::fs::write(dir.join("names"), lines.join("\n")).unwrap();
}

struct Ran {
    dir: PathBuf,
}
fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ofgpu-ultrafast-engine-{}", std::process::id())).join(name);
    std::fs::create_dir_all(&d).unwrap();
    d
}
fn go(name: &str, stop: f64, tag: &str, env: &[(&str, &str)]) -> Ran {
    let dir = scratch(&format!("{name}-{stop}-{tag}").replace(' ', "_"));
    let mut c = Command::new(std::env::current_exe().unwrap());
    c.args(["child", "--exact", "--nocapture"]).env_remove("OFGPU_DEVICE").env("UF_CHILD", format!("{}|{name}|{stop}", dir.display()));
    let o = c.envs(env.iter().copied()).output().unwrap();
    assert!(o.status.success(), "{name}, {tag}: {}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    Ran { dir }
}
impl Ran {
    fn of(&self, what: &str) -> Vec<u8> {
        std::fs::read(self.dir.join(what)).unwrap()
    }
    fn f32s(&self) -> Vec<f32> {
        self.of("pool").chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }
    fn rows(&self) -> Vec<Vec<f64>> {
        let all: Vec<f64> = self.of("rows").chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
        all.chunks_exact(size_of::<Row>() / 8).map(<[f64]>::to_vec).collect()
    }
}
/// Every byte of a run but its time.
const PARTS: [&str; 5] = ["pool", "rows", "loads", "ctl", "skins"];

fn has_card() -> bool {
    Command::new("nvidia-smi").arg("-L").output().is_ok_and(|o| o.status.success() && !o.stdout.is_empty())
}

/// What differs between two runs, in words; empty if nothing does.
fn apart(a: &Ran, b: &Ran) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for what in PARTS {
        let (x, y) = (a.of(what), b.of(what));
        if x != y {
            let at = x.iter().zip(&y).position(|(p, q)| p != q);
            out.push(format!("{what}: {} and {} bytes, {} differ, the first at {at:?}", x.len(), y.len(), x.iter().zip(&y).filter(|(p, q)| p != q).count()));
        }
    }
    if out.is_empty() {
        return out;
    }
    let (x, y) = (a.f32s(), b.f32s());
    for l in std::fs::read_to_string(a.dir.join("names")).unwrap().lines() {
        let [n, at, len]: [&str; 3] = l.split('|').collect::<Vec<_>>().try_into().unwrap();
        let r = at.parse::<usize>().unwrap()..(at.parse::<usize>().unwrap() + len.parse::<usize>().unwrap()).min(x.len());
        let (p, q) = (&x[r.clone()], &y[r]);
        let count = p.iter().zip(q).filter(|(v, w)| v.to_bits() != w.to_bits()).count();
        if count > 0 {
            let most = |v: &mut dyn Iterator<Item = f32>| v.filter(|v| v.is_finite()).fold(0.0f32, |m, v| m.max(v.abs()));
            let far = most(&mut p.iter().zip(q).map(|(v, w)| v - w));
            out.push(format!("  {n}: {count} of {} values, by {far:.2e} at most where the largest is {:.2e}", p.len(), most(&mut p.iter().copied().filter(|v| v.abs() < 1e29))));
        }
    }
    let (x, y) = (a.rows(), b.rows());
    let mut cols: Vec<String> = Vec::new();
    for c in 0..66 {
        let far = x.iter().zip(&y).fold(0.0f64, |m, (p, q)| m.max((p[c] - q[c]).abs()));
        let most = x.iter().fold(0.0f64, |m, p| m.max(p[c].abs()));
        if far > 0.0 {
            cols.push(format!("{c}: {:.1e}", far / most));
        }
    }
    out.push(format!("  history, column: largest difference over the largest value: {}", cols.join(", ")));
    out
}

#[test]
fn g1_against_the_card() {
    if !has_card() {
        return println!("[G1] skipped: no card to compare with");
    }
    let same = program_name().contains("for tests");
    let mut missed = Vec::new();
    for (name, fifty) in CASES {
        for stop in [1e-5, fifty] {
            let (card, cpu) = (go(name, stop, "card", &[]), go(name, stop, "cpu", &[("OFGPU_DEVICE", "cpu")]));
            let (steps, d) = (cpu.rows().len() - 1, apart(&card, &cpu));
            println!("[G1] {name}, {steps} steps: {}", if d.is_empty() { "every field, the history and the loads bit for bit".into() } else { format!("\n  {}", d.join("\n  ")) });
            if same && !d.is_empty() {
                missed.push(format!("{name}, {steps} steps"));
            }
        }
    }
    println!("[G1] {}", if same { "the same library functions on both" } else { "the card has CUDA's library functions: differences are printed, not judged" });
    assert!(missed.is_empty(), "not the card's bits: {missed:?}");
}

#[test]
fn g2_threads_and_instructions() {
    for (name, stop) in CASES {
        let first = go(name, stop, "1", &[("OFGPU_DEVICE", "cpu"), ("OFGPU_CPU_THREADS", "1")]);
        for (threads, level) in [("3", ""), ("8", ""), ("16", ""), ("8", "base"), ("8", "avx2"), ("1", "base")] {
            let r = go(name, stop, &format!("{threads}{level}"), &[("OFGPU_DEVICE", "cpu"), ("OFGPU_CPU_THREADS", threads), ("OFGPU_CPU_LEVEL", level)]);
            let d = apart(&first, &r);
            assert!(d.is_empty(), "{name}, {threads} threads {level}: {}", d.join("\n"));
        }
        println!("[G2] {name}, {} steps: the same bytes with 1, 3, 8 and 16 threads and every level", first.rows().len() - 1);
    }
}

/// The program where no card is, and what it says without the option.
#[test]
fn g6_no_card() {
    const EXE: &str = env!("CARGO_BIN_EXE_ofgpu-ultrafast");
    let dir = scratch("g6");
    let run = |more: &[&str]| {
        let case = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases/sloshingTank.jsonc");
        Command::new(EXE).arg(case).args(["-endTime", "0.1", "-out"]).arg(&dir).args(more).env("CUDA_VISIBLE_DEVICES", "-1").env_remove("OFGPU_DEVICE").output().unwrap()
    };
    let o = run(&["-device", "cpu", "-threads", "2"]);
    let said = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(o.status.success() && said.contains("on the processor, 2 threads"), "{said}{}", String::from_utf8_lossy(&o.stderr));
    let about: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("program.json")).unwrap()).unwrap();
    assert_eq!(about["device"], "cpu");
    for (more, word) in [(&[][..], "`-device cpu`"), (&["-threads", "2"], "goes with -device cpu"), (&["-device", "tpu"], "gpu or cpu")] {
        let o = run(more);
        let said = String::from_utf8_lossy(&o.stderr).into_owned();
        assert!(!o.status.success() && said.contains(word), "{more:?}: {said}");
        println!("[G6] {more:?}: {}", said.lines().next().unwrap());
    }
}

/// In a process of the engine the driver's own library is never there.
#[test]
#[cfg(windows)]
fn g6_the_driver_stays_shut() {
    if std::env::var("UF_SHUT").is_err() {
        let o = Command::new(std::env::current_exe().unwrap()).args(["g6_the_driver_stays_shut", "--exact", "--nocapture"]).env("UF_SHUT", "1").env("OFGPU_DEVICE", "cpu").output().unwrap();
        assert!(o.status.success(), "{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        return print!("{}", String::from_utf8_lossy(&o.stdout).lines().filter(|l| l.starts_with("[G6]")).map(|l| format!("{l}\n")).collect::<String>());
    }
    let mut s = Solver::new(sloshing([50, 40, 1]), Options::default()).unwrap();
    let c: Ctl = s.run_to(0.02, &mut |_| Ok(())).unwrap();
    assert!(c.step > 0);
    let mine = std::process::id();
    let ask = format!("(Get-Process -Id {mine}).Modules | Where-Object {{ $_.ModuleName -like 'nv*' }} | ForEach-Object {{ $_.FileName }}");
    let o = Command::new("powershell").args(["-NoProfile", "-Command", &ask]).output().unwrap();
    let all: Vec<String> = String::from_utf8_lossy(&o.stdout).lines().map(|l| l.trim().to_lowercase()).filter(|l| !l.is_empty()).collect();
    println!("[G6] NVIDIA's names in the process: {all:?}");
    assert!(all.len() == 1 && all[0].ends_with("nvcuda.dll") && !all[0].contains("system32") && !all[0].contains("driverstore"), "{all:?}");
}
