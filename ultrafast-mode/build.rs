// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! Compiles `cuda/uf.cu` to CUBIN and embeds it. The pattern, and the capture
//! of the Visual Studio environment nvcc needs, are `rust/build.rs`'s (house
//! code); there is one translation unit here.
//!
//! No GPL-licensed source was consulted.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

include!("../cpu/src/sources.rs");

fn cuda_root() -> PathBuf {
    let stated = ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"].iter().filter_map(|v| env::var(v).ok()).map(PathBuf::from);
    let usual = if cfg!(windows) { r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" } else { "/usr/local/cuda" };
    stated
        .chain([PathBuf::from(usual)])
        .find(|p| p.join("bin").exists())
        .expect("CUDA toolkit not found: set CUDA_PATH to its root, the directory that holds bin/nvcc")
}

/// INCLUDE, LIB and PATH as `vcvars64.bat` sets them, so that a plain
/// `cargo build` works outside a developer prompt.
#[cfg(windows)]
fn host_env() -> Vec<(String, String)> {
    use std::os::windows::process::CommandExt;
    let pf86 = env::var("ProgramFiles(x86)").unwrap_or_else(|_| r"C:\Program Files (x86)".into());
    let vswhere = Path::new(&pf86).join(r"Microsoft Visual Studio\Installer\vswhere.exe");
    let args = ["-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"];
    let Ok(out) = Command::new(vswhere).args(args).output() else { return Vec::new() };
    let vcvars = Path::new(String::from_utf8_lossy(&out.stdout).trim()).join(r"VC\Auxiliary\Build\vcvars64.bat");
    if !vcvars.exists() {
        println!("cargo:warning=vcvars64.bat not found; relying on the ambient environment for cl.exe");
        return Vec::new();
    }
    // raw_arg: cmd.exe has quoting rules of its own.
    let line = format!("/C \"call \"{}\" >nul 2>&1 && set\"", vcvars.display());
    let out = Command::new("cmd").raw_arg(&line).output().expect("failed to run vcvars64.bat");
    let wanted = ["PATH", "INCLUDE", "LIB", "LIBPATH", "VCINSTALLDIR", "WINDOWSSDKDIR"];
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.split_once('='))
        .filter(|(k, _)| wanted.iter().any(|w| k.eq_ignore_ascii_case(w)))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

#[cfg(not(windows))]
fn host_env() -> Vec<(String, String)> {
    Vec::new()
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = cuda_root().join("bin").join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" });
    // 120 = Blackwell consumer. A CUBIN runs on one architecture alone.
    let arch = env::var("OFGPU_CUDA_ARCH").unwrap_or_else(|_| "120".into());
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cuda");
    println!("cargo:rerun-if-env-changed=OFGPU_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    // By this the processor's engine knows whether it has the same kernels.
    println!("cargo:rerun-if-changed=../cpu/src/sources.rs");
    println!("cargo:rustc-env=OFGPU_KERNELS={:016x}", hash_of(&manifest.join("cuda")));
    // For the comparison with it alone: see cpu/README.md.
    println!("cargo:rerun-if-env-changed=OFGPU_SAME_MATH");
    let same = env::var("OFGPU_SAME_MATH").is_ok_and(|v| v == "1");
    println!("cargo:rustc-env=OFGPU_SAME_MATH_BUILD={}", u8::from(same));
    if same {
        println!("cargo:rerun-if-changed=../cpu/shim");
    }

    // Once for a tank that is its box and once for one that is not, whose
    // openings the first then does not pay for (cuda/tank.h); and both again for
    // a closed tank (cuda/gas.h). Two at a time.
    std::thread::scope(|s| {
        let compile = |name: &str, define: &[&str]| {
            let cubin = out_dir.join(name);
            // -fmad=false: a contracted a*b + c*d rounds its two halves differently,
            // and a mirrored case would no longer give the mirrored bits.
            let out = Command::new(&nvcc)
                .args(["--cubin", "-std=c++17", "-fmad=false", "-Xcompiler=/wd4819"])
                .arg(format!("--gpu-architecture=sm_{arch}"))
                .args(define)
                .args(same.then_some("-DOFGPU_SAME_MATH"))
                .arg("-o")
                .arg(&cubin)
                .arg(manifest.join("cuda").join("uf.cu"))
                .envs(host_env())
                .output()
                .unwrap_or_else(|e| panic!("failed to run {}: {e}", nvcc.display()));
            let (so, se) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            assert!(out.status.success(), "nvcc failed on uf.cu\n{so}\n{se}");
            for line in se.lines().filter(|l| !l.trim().is_empty()) {
                println!("cargo:warning=nvcc: {line}");
            }
        };
        let shaped = s.spawn(move || {
            compile("uf_tank.cubin", &["-DSHAPED_TANK"]);
            compile("uf_tank_closed.cubin", &["-DSHAPED_TANK", "-DCLOSED_TANK"]);
        });
        compile("uf.cubin", &[]);
        compile("uf_closed.cubin", &["-DCLOSED_TANK"]);
        shaped.join().expect("nvcc failed on the kernels of a shaped tank");
    });
}
