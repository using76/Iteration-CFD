// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The processor in place of the card: `-device cpu`, `SPEC-LIT` 81.18.
//!
//! Provenance: ORIGINAL - carried over from `ultrafast-mode/src/device.rs` of
//! this repository. No GPL-licensed source was consulted.
//!
//! The engine of `cpu/` is a library with the entry points of the CUDA driver.
//! `-device cpu` (or `OFGPU_DEVICE=cpu`, for the tests) loads it by its full
//! path before the first call of the driver; cudarc then finds it under the
//! driver's name. Never one in place of the other unasked. A module's image is
//! there the name of its unit with the hash of `cuda/` ([`image`]), and a unit
//! or a kernel that the engine has not is an error with its name.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use cudarc::driver::sys;

use crate::error::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Gpu,
    Cpu,
}

const ENGINE: &str = if cfg!(windows) { "nvcuda.dll" } else { "libnvcuda.so" };
/// Its path, where it is in none of the usual places.
const ENGINE_AT: &str = "OFGPU_CPU_ENGINE";

/// What the command line said, before anything is loaded.
static ASKED: Mutex<(Option<Device>, Option<u32>)> = Mutex::new((None, None));
/// The program has the option, so an error may name it.
static OFFERED: AtomicBool = AtomicBool::new(false);

fn fail<T>(why: impl Into<String>) -> Result<T> {
    Err(Error::Config(why.into()))
}

fn asked() -> (Option<Device>, Option<u32>) {
    *ASKED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Takes `-device` or `-threads` with its value; false for any other option.
pub fn option(name: &str, value: impl FnOnce() -> Result<String>) -> Result<bool> {
    let mut to = asked();
    match name {
        "-device" => {
            to.0 = match value()?.as_str() {
                "gpu" => Some(Device::Gpu),
                "cpu" => Some(Device::Cpu),
                w => return fail(format!("-device: \"{w}\"; gpu or cpu")),
            }
        }
        "-threads" => {
            let w = value()?;
            let n = w.parse().ok().filter(|n| (1..=1024).contains(n));
            to.1 = Some(n.ok_or_else(|| Error::Config(format!("-threads: \"{w}\" is not a number from 1 to 1024")))?);
        }
        _ => return Ok(false),
    }
    *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = to;
    Ok(true)
}

/// Once the command line of a program with the option is read: threads are the
/// processor's, and so is no graph.
pub fn check(graph: bool) -> Result<()> {
    OFFERED.store(true, Relaxed);
    if chosen() == Device::Cpu {
        if graph {
            return fail(
                "-graph: a graph spares the queue of a card, and with -device cpu a launch waits in none; the numbers \
                 are the same without it, so leave -graph out (SPEC-LIT 81.18)",
            );
        }
    } else if asked().1.is_some() {
        return fail("-threads goes with -device cpu");
    }
    Ok(())
}

pub fn chosen() -> Device {
    asked().0.unwrap_or_else(|| if std::env::var("OFGPU_DEVICE").is_ok_and(|v| v == "cpu") { Device::Cpu } else { Device::Gpu })
}

/// Beside the program in a folder of its own, `cpu`, where nothing looks by
/// itself; or, for a program in the source tree, where cargo built it.
fn engine() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os(ENGINE_AT) {
        return Ok(p.into());
    }
    let exe = std::env::current_exe().and_then(|p| p.canonicalize()).map_err(|e| Error::Config(e.to_string()))?;
    let beside = exe.parent().into_iter().map(|d| d.join("cpu").join(ENGINE));
    let built = exe.ancestors().skip(1).map(|d| d.join("cpu").join("target").join("release").join(ENGINE));
    beside.chain(built).find(|p| p.is_file()).ok_or_else(|| {
        Error::Config(format!(
            "-device cpu: no cpu/{ENGINE} beside {}; build it with `cargo build --release` in cpu/, or name it in {ENGINE_AT}",
            exe.display()
        ))
    })
}

#[cfg(windows)]
fn load(p: &std::path::Path) -> bool {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut u8, flags: u32) -> *mut u8;
    }
    let name: Vec<u16> = p.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: a C string of a full path; the library stays for the program's life.
    unsafe { !LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), 0).is_null() }
}
#[cfg(not(windows))]
fn load(p: &std::path::Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    extern "C" {
        fn dlopen(name: *const std::ffi::c_char, flags: i32) -> *mut u8;
    }
    let name = std::ffi::CString::new(p.as_os_str().as_bytes()).expect("a path has no NUL");
    // SAFETY: as above; 2 is RTLD_NOW.
    unsafe { !dlopen(name.as_ptr(), 2).is_null() }
}

/// Loads the engine and sees that the driver's calls go to it.
fn start_engine() -> Result<()> {
    let p = engine()?;
    if !load(&p) {
        return fail(format!("-device cpu: {} does not load", p.display()));
    }
    // SAFETY: the library is loaded for good, and the function has this type in cpu/src/lib.rs.
    let threads = unsafe { sys::culib().get::<unsafe extern "C" fn(u32) -> i32>(b"ofgpuCpuThreads\0") };
    let Ok(threads) = threads else { return fail("-device cpu: the NVIDIA driver was opened before the engine") };
    let n = asked().1.or_else(|| std::env::var("OFGPU_CPU_THREADS").ok()?.parse().ok());
    // SAFETY: as above.
    if unsafe { threads(n.unwrap_or(0)) } != 0 {
        return fail("-threads: the engine does not take that number");
    }
    Ok(())
}

/// Before the first call of the driver: the engine, if it is asked for, and
/// whether it was. Of a machine without a driver it says so.
pub(crate) fn begin() -> Result<bool> {
    static STARTED: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    if chosen() == Device::Cpu {
        STARTED.get_or_init(|| start_engine().map_err(|e| e.to_string())).clone().map_err(Error::Config)?;
        return Ok(true);
    }
    // SAFETY: opens the driver's library, and asks nothing of it.
    if !unsafe { sys::is_culib_present() } {
        return fail(no_card("there is no NVIDIA driver on this machine"));
    }
    Ok(false)
}

/// Why there is no card, with what a program that has the option can do.
pub(crate) fn no_card(why: &str) -> String {
    let or = if OFFERED.load(Relaxed) { "; `-device cpu` runs it on the processor" } else { "" };
    format!("no CUDA device: {why}{or}")
}

/// The name of the unit of `cuda/` that `cubin` is.
fn unit(cubin: &[u8]) -> Option<&'static str> {
    crate::kernels::UNITS.iter().find(|(_, c)| *c == cubin).map(|(n, _)| *n)
}

/// What the engine takes for `cubin`: `OFGPU-CPU`, the unit's name and the hash
/// of the sources, each with a NUL.
pub(crate) fn image(cubin: &[u8]) -> Result<Vec<u8>> {
    let Some(name) = unit(cubin) else {
        return fail("-device cpu: this module is a card's alone (SPEC-LIT 81.18)");
    };
    Ok(format!("OFGPU-CPU\0{name}\0{}\0", env!("OFGPU_KERNELS")).into_bytes())
}

/// What the engine's refusal of `cubin` means.
pub(crate) fn refused(cubin: &[u8], e: cudarc::driver::DriverError) -> Error {
    use sys::cudaError_enum as code;
    let name = unit(cubin).unwrap_or("a module");
    let of = name.split('.').next().unwrap_or(name);
    Error::Config(match e.0 {
        code::CUDA_ERROR_NOT_FOUND => format!(
            "-device cpu: the kernels of cuda/{of}.cu are not in the processor's engine, which has those that \
             ofgpu-vof launches; run this on a card (SPEC-LIT 81.18)"
        ),
        code::CUDA_ERROR_NO_BINARY_FOR_GPU => {
            "-device cpu: the engine was built from other kernels than this program; build it again with `cargo build \
             --release` in cpu/"
                .into()
        }
        _ => format!("-device cpu: the engine does not load {name}: {e:?}"),
    })
}
