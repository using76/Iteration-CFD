// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Compiles the kernels with the host's C++ compiler, once for each variant and
//! level of instructions, and writes the table that src/kernels.rs reads.

use std::env;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

include!("src/sources.rs");

/// A set of kernels: its name in an image, the file of cpu/shim that lists them,
/// and what the card's build defines for it.
const SETS: [(&str, &str, &[&str]); 4] = [
    ("uf", "uf.cpp", &[]),
    ("uf_tank", "uf.cpp", &["SHAPED_TANK"]),
    ("uf_closed", "uf.cpp", &["CLOSED_TANK"]),
    ("uf_tank_closed", "uf.cpp", &["SHAPED_TANK", "CLOSED_TANK"]),
];
/// The units of `rust/cuda` that `ofgpu-vof` loads; each is a set for either
/// precision, `<unit>.f64` and `<unit>.f32`. What else is there is not here:
/// the program says so by the unit's name.
const UNITS: &[&str] = &[
    "amg", "field", "fv", "ke_variants", "krylov", "ldu", "marangoni", "momentum", "monitor", "precon", "simple", "solver", "sst",
    "timescheme", "turbulence", "vof", "vof_buoyancy", "vof_gas_space", "vof_interface_gravity", "vof_interface_heat",
    "vof_interface_layer", "vof_motion", "vof_phase_change", "vof_thinc", "wallfunctions",
];
/// Kernels of one block whose loops, each with a barrier behind it, are shared
/// out over the lanes: one lane does all of each loop.
const ALONE: &[&str] = &["amgCoarseSolve", "amgCoarseLu", "cmgCoarsenTail", "cmgTail"];
/// Lowest first, as `Level` in src/kernels.rs. Of cl.exe and of g++ or clang.
const LEVELS: [(&str, &[&str], &[&str]); 3] = [
    ("base", &[], &["-msse2"]),
    ("avx2", &["/arch:AVX2"], &["-mavx2", "-mbmi", "-mbmi2"]),
    ("avx512", &["/arch:AVX512"], &["-mavx512f", "-mavx512cd", "-mavx512bw", "-mavx512dq", "-mavx512vl", "-mbmi", "-mbmi2"]),
];

/// cl.exe with INCLUDE, LIB and PATH as `vcvars64.bat` sets them: as in
/// ultrafast-mode/build.rs (house code).
#[cfg(windows)]
fn compiler() -> (PathBuf, Vec<(String, String)>) {
    use std::os::windows::process::CommandExt;
    let pf86 = env::var("ProgramFiles(x86)").unwrap_or_else(|_| r"C:\Program Files (x86)".into());
    let vswhere = Path::new(&pf86).join(r"Microsoft Visual Studio\Installer\vswhere.exe");
    let args = ["-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"];
    let out = Command::new(vswhere).args(args).output().expect("vswhere.exe: Visual Studio's C++ build tools are needed");
    let vcvars = Path::new(String::from_utf8_lossy(&out.stdout).trim()).join(r"VC\Auxiliary\Build\vcvars64.bat");
    // raw_arg: cmd.exe has quoting rules of its own.
    let line = format!("/C \"call \"{}\" >nul 2>&1 && set\"", vcvars.display());
    let out = Command::new("cmd").raw_arg(&line).output().expect("failed to run vcvars64.bat");
    let vars: Vec<(String, String)> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.split_once('='))
        .filter(|(k, _)| ["PATH", "INCLUDE", "LIB", "LIBPATH"].iter().any(|w| k.eq_ignore_ascii_case(w)))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    let path = vars.iter().find(|(k, _)| k.eq_ignore_ascii_case("PATH")).map(|(_, v)| v.clone()).unwrap_or_default();
    let cl = env::split_paths(&path).map(|p| p.join("cl.exe")).find(|p| p.exists()).expect("cl.exe is not where vcvars64.bat says");
    (cl, vars)
}

#[cfg(not(windows))]
fn compiler() -> (PathBuf, Vec<(String, String)>) {
    (env::var("CXX").unwrap_or_else(|_| "c++".into()).into(), Vec::new())
}

/// The kernels and the `__device__` variables of a unit, from its text after the
/// preprocessor, as the rows that shim/rust.cpp includes.
fn rows_of(text: &str) -> (String, String) {
    let text: String = text.lines().filter(|l| !l.trim_start().starts_with('#')).map(|l| format!("{} ", l.trim())).collect();
    // What stands outside of braces, and the braces' own text.
    let (mut items, mut depth, mut head, mut body) = (Vec::new(), 0, String::new(), String::new());
    for c in text.chars() {
        match c {
            '{' => {
                depth += 1;
                if depth > 1 {
                    body.push(c);
                }
            }
            '}' => {
                depth -= 1;
                if depth > 0 {
                    body.push(c);
                } else {
                    items.push((std::mem::take(&mut head), std::mem::take(&mut body)));
                }
            }
            ';' if depth == 0 => items.push((std::mem::take(&mut head), String::new())),
            _ if depth == 0 => head.push(c),
            _ => body.push(c),
        }
    }
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let words = |t: &str| t.split(|c| !is_word(c)).map(String::from).collect::<Vec<_>>();
    let name = |h: &str| h.split('(').next().and_then(|h| words(h).into_iter().rfind(|w| !w.is_empty())).unwrap_or_default();
    // Who waits for the other lanes, itself or by a function it calls.
    let mut waits = vec!["__syncthreads".to_string(), "__shfl_down_sync".into(), "__shfl_xor_sync".into()];
    for (h, b) in items.iter().filter(|(h, _)| h.contains('(')) {
        if words(b).iter().any(|w| waits.contains(w)) {
            waits.push(name(h));
        }
    }
    let (mut kernels, mut globals) = (String::new(), String::new());
    for (h, b) in &items {
        if h.contains("__global__") {
            let (n, tight) = (name(h), b.split_whitespace().collect::<String>());
            let mut first = tight.as_str();
            for gate in ["if(kryStop[0]!=0)return;", "if(kryStop[0]!=1)return;"] {
                first = first.strip_prefix(gate).unwrap_or(first);
            }
            let way = if ALONE.contains(&n.as_str()) {
                "ALONE"
            } else if waits.contains(&n) {
                "LAST_FIRST"
            } else if first.starts_with("if((blockIdx.x*blockDim.x+threadIdx.x)!=0)return;") {
                "ONE_LANE"
            } else {
                "EACH_LANE"
            };
            writeln!(kernels, "    KERNEL({n}, {way}),").unwrap();
        } else if h.contains("__device__") && !h.contains('(') && !h.contains("__constant__") {
            assert!(!h.contains('='), "a __device__ variable with a first value: {h}");
            let n = words(h.split('[').next().unwrap()).into_iter().rfind(|w| !w.is_empty()).unwrap();
            writeln!(globals, "    {{\"{n}\", &{n}, sizeof {n}}},").unwrap();
        }
    }
    assert!(!kernels.is_empty(), "a unit without kernels");
    (kernels, globals)
}

fn main() {
    let here = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let kernels = here.parent().unwrap().join("ultrafast-mode").join("cuda");
    let units = here.parent().unwrap().join("rust").join("cuda");
    let shim = here.join("shim");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/sources.rs");
    println!("cargo:rerun-if-changed={}", shim.display());
    println!("cargo:rerun-if-changed={}", kernels.display());
    println!("cargo:rerun-if-changed={}", units.display());
    println!("cargo:rerun-if-env-changed=CXX");
    assert_eq!(env::var("CARGO_CFG_TARGET_ARCH").as_deref(), Ok("x86_64"), "the shim is written for x86-64");
    let msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let (cxx, vars) = compiler();

    let define = |d: &str| format!("{}{d}", if msvc { "/D" } else { "-D" });
    let include = |d: &Path| format!("{}{}", if msvc { "/I" } else { "-I" }, d.display());
    // A compilation into an object that the library links. No contraction and no
    // reordering, as `-fmad=false` on the card. C4723: a division by 0 that the
    // program never comes to (loads.h). The run-time library is Rust's, release or not.
    let compile = |name: &str, level: &[&str], more: &[&str]| {
        let object = out_dir.join(format!("{name}.{}", if msvc { "obj" } else { "o" }));
        let mut c = Command::new(&cxx);
        c.envs(vars.iter().cloned()).current_dir(&shim);
        if msvc {
            c.args(["/nologo", "/c", "/std:c++17", "/O2", "/Ob3", "/fp:precise", "/utf-8", "/MD", "/GS-", "/W3", "/WX", "/wd4723"]).args(more).args(level);
            c.arg(format!("/Fo{}", object.display()));
        } else {
            c.args(["-c", "-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing", "-fno-math-errno", "-fPIC"]).args(level);
            c.arg("-o").arg(&object);
        }
        println!("cargo:rustc-link-arg={}", object.display());
        c
    };
    let mut jobs = Vec::new();
    for (set, file, defines) in SETS {
        for (level, cl, gcc) in LEVELS {
            let name = format!("{set}_{level}");
            let mut c = compile(&name, if msvc { cl } else { gcc }, &[]);
            c.arg(define("OFGPU_CPU")).arg(define(&format!("KERNELS=k_{name}"))).arg(define(&format!("EXPORT=ofgpu_set_{name}")));
            c.args(defines.iter().map(|d| define(d))).args([include(&shim), include(&kernels)]).arg(file);
            jobs.push((name, c));
        }
    }

    // The units of rust/. C4068: `#pragma unroll`; C4244, C4305: a double into a
    // float, which the single build of the card does as silently; C4101, C4189:
    // a name that is not used in one precision.
    let quiet = ["/wd4068", "/wd4244", "/wd4305", "/wd4101", "/wd4189"];
    let mut c = compile("shuffled", &[], &quiet);
    c.arg(define("SHUFFLED_HERE")).arg("rust.cpp");
    jobs.push(("shuffled".into(), c));
    for unit in UNITS {
        for (of, precision) in [("f64", None), ("f32", Some("OFGPU_SINGLE"))] {
            let source = units.join(format!("{unit}.cu"));
            let mut c = Command::new(&cxx);
            c.envs(vars.iter().cloned()).args(if msvc { &["/nologo", "/EP", "/TP"][..] } else { &["-E", "-P", "-x", "c++"] });
            let out = c.args(precision.map(define)).arg(include(&units)).arg(&source).output().expect("the C++ compiler");
            assert!(out.status.success(), "{unit}: {}", String::from_utf8_lossy(&out.stderr));
            let (rows, globals) = rows_of(&String::from_utf8_lossy(&out.stdout));
            for (kind, text) in [("rows", rows), ("globals", globals)] {
                std::fs::write(out_dir.join(format!("{unit}_{of}.{kind}")), text).unwrap();
            }
            for (level, cl, gcc) in LEVELS {
                let name = format!("{unit}_{of}_{level}");
                let mut c = compile(&name, if msvc { cl } else { gcc }, &quiet);
                c.arg(define(&format!("KERNELS=k_{name}"))).arg(define(&format!("EXPORT=ofgpu_set_{name}")));
                c.arg(define(&format!("UNIT=<{unit}.cu>"))).arg(define(&format!("ROWS_OF=<{unit}_{of}.rows>"))).arg(define(&format!("GLOBALS_OF=<{unit}_{of}.globals>")));
                c.args(precision.map(define)).args([include(&shim), include(&units), include(&out_dir)]).arg("rust.cpp");
                jobs.push((name, c));
            }
        }
    }
    // The longest first; they are taken from the end.
    jobs.sort_by_key(|(n, _)| n.starts_with("fv") || n.starts_with("uf"));
    // As many at a time as cargo was given jobs.
    let at_once = env::var("NUM_JOBS").ok().and_then(|n| n.parse().ok()).unwrap_or(1usize).max(1);
    let queue = std::sync::Mutex::new(jobs);
    std::thread::scope(|s| {
        for _ in 0..at_once {
            s.spawn(|| loop {
                let Some((name, mut c)) = queue.lock().unwrap().pop() else { break };
                let out = c.output().unwrap_or_else(|e| panic!("failed to run {}: {e}", cxx.display()));
                assert!(out.status.success(), "{name} ({}):\n{}{}", out.status, String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            });
        }
    });

    // The name of each set in an image, that of its functions, and which sources it is of.
    let mut sets: Vec<(String, String, u64)> = SETS.iter().map(|(set, ..)| (set.to_string(), set.to_string(), hash_of(&kernels))).collect();
    let of_units = hash_of(&units);
    sets.extend(UNITS.iter().flat_map(|u| ["f64", "f32"].map(|p| (format!("{u}.{p}"), format!("{u}_{p}"), of_units))));
    let mut t = String::from("extern \"C\" {\n");
    for (_, set, _) in &sets {
        for (level, ..) in LEVELS {
            writeln!(t, "    fn ofgpu_set_{set}_{level}() -> *const RawSet;").unwrap();
        }
    }
    writeln!(t, "}}\npub static SETS: [(&str, u64, [SetOf; {}]); {}] = [", LEVELS.len(), sets.len()).unwrap();
    for (name, set, hash) in &sets {
        let all: Vec<String> = LEVELS.iter().map(|(level, ..)| format!("ofgpu_set_{set}_{level}")).collect();
        writeln!(t, "    (\"{name}\", {hash:#018x}, [{}]),", all.join(", ")).unwrap();
    }
    t += "];\n";
    std::fs::write(out_dir.join("sets.rs"), t).unwrap();
    if !msvc {
        // What cudarc asks for first; glibc finds a loaded library by this name.
        println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libcuda.so");
    }
}
