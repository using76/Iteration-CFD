// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Which device the kernels run on: the card, by NVIDIA's driver, or the
//! processor, by the engine of `cpu/`, a library with the same entry points.
//! `-device cpu` (or `OFGPU_DEVICE=cpu`, for the tests) loads it by its full
//! path before the first call of the driver; cudarc then finds it under the
//! driver's name. Never one in place of the other unasked (cpu/README.md).

use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{sys, CudaContext};

use crate::{fail, Error, Result};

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

/// Takes `-device` or `-threads` with its value; false for any other option.
pub fn option(name: &str, value: impl FnOnce() -> Result<String>) -> Result<bool> {
    let mut asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
    match name {
        "-device" => {
            asked.0 = match value()?.as_str() {
                "gpu" => Some(Device::Gpu),
                "cpu" => Some(Device::Cpu),
                w => return fail(format!("-device: \"{w}\"; gpu or cpu")),
            }
        }
        "-threads" => {
            let w = value()?;
            asked.1 = Some(w.parse().ok().filter(|n| (1..=1024).contains(n)).ok_or_else(|| Error(format!("-threads: \"{w}\" is not a number from 1 to 1024")))?);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Once the command line is read: threads are the processor's.
pub fn check() -> Result<()> {
    let threads = ASKED.lock().unwrap_or_else(|e| e.into_inner()).1;
    if threads.is_some() && chosen() == Device::Gpu { fail("-threads goes with -device cpu") } else { Ok(()) }
}

pub fn chosen() -> Device {
    let asked = ASKED.lock().unwrap_or_else(|e| e.into_inner()).0;
    asked.unwrap_or_else(|| if std::env::var("OFGPU_DEVICE").is_ok_and(|v| v == "cpu") { Device::Cpu } else { Device::Gpu })
}

/// Beside the program in a folder of its own, `cpu`, where nothing looks by
/// itself; or, for a program in the source tree, where cargo built it.
fn engine() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os(ENGINE_AT) {
        return Ok(p.into());
    }
    let exe = std::env::current_exe().and_then(|p| p.canonicalize()).map_err(|e| Error(e.to_string()))?;
    let beside = exe.parent().into_iter().map(|d| d.join("cpu").join(ENGINE));
    let built = exe.ancestors().skip(1).map(|d| d.join("cpu").join("target").join("release").join(ENGINE));
    beside.chain(built).find(|p| p.is_file()).ok_or_else(|| {
        Error(format!("-device cpu: no cpu/{ENGINE} beside {}; build it with `cargo build --release` in cpu/, or name it in {ENGINE_AT}", exe.display()))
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
    let n = ASKED.lock().unwrap_or_else(|e| e.into_inner()).1.or_else(|| std::env::var("OFGPU_CPU_THREADS").ok()?.parse().ok());
    // SAFETY: as above.
    if unsafe { threads(n.unwrap_or(0)) } != 0 {
        return fail("-threads: the engine does not take that number");
    }
    Ok(())
}

/// The device's context, for the first time or again.
pub fn context() -> Result<Arc<CudaContext>> {
    static ENGINE: OnceLock<Result<()>> = OnceLock::new();
    if chosen() == Device::Cpu {
        ENGINE.get_or_init(start_engine).clone()?;
        return CudaContext::new(0).map_err(|e| Error(format!("the processor's engine: {e:?}")));
    }
    const ELSE: &str = "`-device cpu` runs it on the processor";
    // SAFETY: opens the driver's library, and asks nothing of it.
    if !unsafe { sys::is_culib_present() } {
        return fail(format!("no CUDA device: there is no NVIDIA driver on this machine; {ELSE}"));
    }
    CudaContext::new(0).map_err(|e| Error(format!("no CUDA device: {e:?}; {ELSE}")))
}

/// What the engine says it is; None on the card.
pub fn processor() -> Option<String> {
    if chosen() == Device::Gpu || context().is_err() {
        return None;
    }
    let mut name = [0u8; 100];
    // SAFETY: the engine is loaded, and the length is the buffer's.
    let r = unsafe { sys::cuDeviceGetName(name.as_mut_ptr().cast(), 100, 0) };
    let words = std::ffi::CStr::from_bytes_until_nul(&name).ok()?.to_string_lossy().into_owned();
    (r == sys::CUresult::CUDA_SUCCESS).then_some(words)
}
