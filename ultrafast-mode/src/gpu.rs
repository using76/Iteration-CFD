// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The little of the CUDA driver API this program needs: a context, streams,
//! buffers that free themselves, pinned host memory and events.

use std::ffi::{c_void, CString};
use std::mem::{size_of, MaybeUninit};
use std::sync::Arc;

use cudarc::driver::{sys, CudaContext};

use crate::abi::Pod;
use crate::device::{self, Device};
use crate::{Error, Result};

pub static CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/uf.cubin"));
/// The same kernels for a tank that is not its box.
pub static CUBIN_TANK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/uf_tank.cubin"));
/// Both for a closed tank.
pub static CUBIN_CLOSED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/uf_closed.cubin"));
pub static CUBIN_TANK_CLOSED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/uf_tank_closed.cubin"));

pub(crate) fn ok(r: sys::CUresult, what: &str) -> Result<()> {
    if r == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error(format!("CUDA: {what}: {r:?}")))
    }
}

/// A context with its main stream and one copy of the kernels. The kernels'
/// constants live in the module, so every solver loads its own.
pub struct Gpu {
    pub ctx: Arc<CudaContext>,
    pub stream: sys::CUstream,
    module: sys::CUmodule,
}
// SAFETY: CUDA handles may be used from any thread that has the context current.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    /// `shaped`: the kernels for a tank that is not its box; `closed`: for one
    /// whose gas has a pressure of its own.
    pub fn new(shaped: bool, closed: bool) -> Result<Self> {
        let ctx = device::context()?;
        let mut stream = std::ptr::null_mut();
        let mut module = std::ptr::null_mut();
        let (kernels, name) = match (shaped, closed) {
            (false, false) => (CUBIN, "uf"),
            (true, false) => (CUBIN_TANK, "uf_tank"),
            (false, true) => (CUBIN_CLOSED, "uf_closed"),
            (true, true) => (CUBIN_TANK_CLOSED, "uf_tank_closed"),
        };
        // The processor's engine has them in itself: it is given their name and
        // the mark of the sources that this program was built from.
        let own = format!("OFGPU-CPU\0{name}\0{}\0", env!("OFGPU_KERNELS"));
        let on_cpu = device::chosen() == Device::Cpu;
        let kernels = if on_cpu { own.as_bytes() } else { kernels };
        // SAFETY: plain driver calls on out-parameters that outlive them.
        unsafe {
            ok(sys::cuStreamCreate(&mut stream, 0), "cuStreamCreate")?;
            let r = sys::cuModuleLoadData(&mut module, kernels.as_ptr() as *const c_void);
            if r != sys::CUresult::CUDA_SUCCESS && on_cpu {
                return Err(Error(format!("the processor's engine ({r:?}): it was built from other kernels than this program; build cpu/ again")));
            }
            if r != sys::CUresult::CUDA_SUCCESS {
                return Err(Error(format!(
                    "the kernels do not load ({r:?}): they were built for one GPU architecture; build again with \
                     OFGPU_CUDA_ARCH set to this card's"
                )));
            }
        }
        Ok(Self { ctx, stream, module })
    }

    pub fn function(&self, name: &str) -> Result<sys::CUfunction> {
        let c = CString::new(name).expect("a kernel name has no NUL");
        let mut f = std::ptr::null_mut();
        // SAFETY: the module is loaded and `c` is a C string.
        ok(unsafe { sys::cuModuleGetFunction(&mut f, self.module, c.as_ptr()) }, name)?;
        Ok(f)
    }

    /// Writes the module's constant `G`; no kernel that reads it may be running.
    pub fn set_global<T: Pod>(&self, name: &str, value: &T) -> Result<()> {
        let c = CString::new(name).expect("a name has no NUL");
        let (mut at, mut size) = (0, 0usize);
        // SAFETY: the size is checked against the device's before the copy.
        unsafe {
            ok(sys::cuModuleGetGlobal_v2(&mut at, &mut size, self.module, c.as_ptr()), name)?;
            if size != size_of::<T>() {
                return Err(Error(format!("{name}: {size} bytes on the device, {} on the host", size_of::<T>())));
            }
            ok(sys::cuMemcpyHtoD_v2(at, value as *const T as *const c_void, size), "cuMemcpyHtoD")
        }
    }

    pub fn zeros<T: Pod>(&self, len: usize) -> Result<Buf<T>> {
        let bytes = len.max(1) * size_of::<T>();
        let mut at = 0;
        // SAFETY: the allocation is owned by the Buf and freed once.
        unsafe {
            ok(sys::cuMemAlloc_v2(&mut at, bytes), &format!("no room for {:.1} MB", bytes as f64 / 1e6))?;
            ok(sys::cuMemsetD8_v2(at, 0, bytes), "cuMemsetD8")?;
        }
        Ok(Buf { at, len, _ctx: self.ctx.clone(), _t: std::marker::PhantomData })
    }

    pub fn sync(&self) -> Result<()> {
        // SAFETY: the stream is this Gpu's.
        ok(unsafe { sys::cuStreamSynchronize(self.stream) }, "cuStreamSynchronize")
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        // SAFETY: both were made in `new` and nothing uses them after this.
        unsafe {
            sys::cuStreamSynchronize(self.stream);
            sys::cuStreamDestroy_v2(self.stream);
            sys::cuModuleUnload(self.module);
        }
    }
}

/// Device memory.
pub struct Buf<T> {
    pub at: u64,
    pub len: usize,
    _ctx: Arc<CudaContext>,
    _t: std::marker::PhantomData<T>,
}
// SAFETY: a device address; see `Gpu`.
unsafe impl<T> Send for Buf<T> {}

impl<T: Pod> Buf<T> {
    /// Waits for the device: set-up and tests, never inside a run's step.
    pub fn read(&self, gpu: &Gpu) -> Result<Vec<T>> {
        gpu.sync()?;
        let mut v = vec![T::zeroed(); self.len];
        // SAFETY: both sides hold `len` values of T.
        ok(unsafe { sys::cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, self.at, self.len * size_of::<T>()) }, "cuMemcpyDtoH")?;
        Ok(v)
    }
    pub fn write(&self, gpu: &Gpu, v: &[T]) -> Result<()> {
        assert!(v.len() <= self.len);
        gpu.sync()?;
        // SAFETY: the source fits.
        ok(unsafe { sys::cuMemcpyHtoD_v2(self.at, v.as_ptr() as *const c_void, std::mem::size_of_val(v)) }, "cuMemcpyHtoD")
    }
}

impl<T> Drop for Buf<T> {
    fn drop(&mut self) {
        // SAFETY: allocated by `zeros`, freed once; the context is current on
        // any thread that got this far with a live Gpu.
        unsafe { sys::cuMemFree_v2(self.at) };
    }
}

/// Page-locked host memory, which the device copies into without the host.
pub struct Pinned<T> {
    at: *mut T,
    len: usize,
}
// SAFETY: plain memory, handed from thread to thread with its event.
unsafe impl<T> Send for Pinned<T> {}

impl<T: Pod> Pinned<T> {
    pub fn new(len: usize) -> Result<Self> {
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: freed once, in Drop.
        ok(unsafe { sys::cuMemAllocHost_v2(&mut p, len * size_of::<T>()) }, "cuMemAllocHost")?;
        Ok(Self { at: p as *mut T, len })
    }
    /// What the last finished copy brought.
    pub fn slice(&self) -> &[T] {
        // SAFETY: `len` values of a type that takes any bits.
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
    pub fn slice_mut(&mut self) -> &mut [T] {
        // SAFETY: as above, and borrowed alone.
        unsafe { std::slice::from_raw_parts_mut(self.at, self.len) }
    }
    /// Queue a copy of `len` values from device memory on `stream`.
    pub(crate) fn copy_from(&mut self, from: u64, len: usize, stream: sys::CUstream) -> Result<()> {
        assert!(len <= self.len);
        // SAFETY: the memory outlives the copy; the owner waits for the event.
        ok(unsafe { sys::cuMemcpyDtoHAsync_v2(self.at as *mut c_void, from, len * size_of::<T>(), stream) }, "cuMemcpyDtoHAsync")
    }
}
impl<T> Drop for Pinned<T> {
    fn drop(&mut self) {
        // SAFETY: allocated by `new`.
        unsafe { sys::cuMemFreeHost(self.at as *mut c_void) };
    }
}

pub struct Event(sys::CUevent);
// SAFETY: a driver handle.
unsafe impl Send for Event {}

impl Event {
    pub fn new() -> Result<Self> {
        let mut e = MaybeUninit::uninit();
        // Blocking: the waiting thread sleeps instead of spinning on a core.
        // SAFETY: `e` is written on success.
        unsafe {
            ok(sys::cuEventCreate(e.as_mut_ptr(), 0x1 | 0x2), "cuEventCreate")?;
            Ok(Self(e.assume_init()))
        }
    }
    pub(crate) fn record(&self, stream: sys::CUstream) -> Result<()> {
        // SAFETY: live handles.
        ok(unsafe { sys::cuEventRecord(self.0, stream) }, "cuEventRecord")
    }
    pub(crate) fn wait(&self) -> Result<()> {
        // SAFETY: a live handle.
        ok(unsafe { sys::cuEventSynchronize(self.0) }, "cuEventSynchronize")
    }
    /// Make `stream` wait for this event; the host does not.
    pub(crate) fn hold(&self, stream: sys::CUstream) -> Result<()> {
        // SAFETY: live handles.
        ok(unsafe { sys::cuStreamWaitEvent(stream, self.0, 0) }, "cuStreamWaitEvent")
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: created by `new`.
        unsafe { sys::cuEventDestroy_v2(self.0) };
    }
}
