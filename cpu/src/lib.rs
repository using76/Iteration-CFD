// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The solvers' own kernels on the processor. This library has the entry points
//! of the CUDA driver that `ofgpu-ultrafast` and cudarc's `CudaContext` call, by
//! their names and signatures (NVIDIA's CUDA Driver API reference), and does
//! what they say with the machine's memory and a team of threads. A program
//! loads it by its full path before its first call of the driver; README.md
//! says why that is enough and why it can never happen by accident.
//!
//! A launch, a copy and a graph are done when the call returns, so a stream has
//! nothing left to wait for and an event has always happened.
//!
//! What a call here does not know it refuses with the driver's own code. To add
//! a call: its name, `extern "C"`, the version `cudarc` asks for (`_v2`).
#![allow(non_snake_case)]
// The callers' contract is the driver's, and stated in its reference.
#![allow(clippy::missing_safety_doc)]

mod check;
pub mod cores;
pub mod graph;
pub mod kernels;
pub mod team;

use std::alloc::{alloc, dealloc, Layout};
use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ptr::{null_mut, NonNull};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

use graph::{Graph, Node};
use kernels::{Function, Launch, Module};

const SUCCESS: c_int = 0;
const INVALID_VALUE: c_int = 1;
const OUT_OF_MEMORY: c_int = 2;
const INVALID_DEVICE: c_int = 101;
const INVALID_IMAGE: c_int = 200;
/// NO_BINARY_FOR_GPU: here, an image of other sources than the engine's.
const OTHER_SOURCES: c_int = 209;
const NOT_FOUND: c_int = 500;
const NOT_SUPPORTED: c_int = 801;

// ---- the engine itself ------------------------------------------------------

/// How many threads, before the first launch; 0 for the physical cores. Not a
/// call of the driver: by it a program knows that it has the engine.
#[no_mangle]
pub extern "C" fn ofgpuCpuThreads(n: c_uint) -> c_int {
    if n <= 1024 && kernels::ask_threads(n) { SUCCESS } else { INVALID_VALUE }
}
/// The engine in words: its threads and its instructions.
#[no_mangle]
pub unsafe extern "C" fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: c_int) -> c_int {
    if dev != 0 || len < 1 {
        return INVALID_DEVICE;
    }
    let level = match kernels::level() {
        kernels::Level::Base => "SSE2",
        kernels::Level::Avx2 => "AVX2",
        kernels::Level::Avx512 => "AVX-512",
    };
    let s = format!("processor, {} threads, {level}", kernels::team().threads());
    let n = s.len().min(len as usize - 1);
    std::ptr::copy_nonoverlapping(s.as_ptr().cast(), name, n);
    *name.add(n) = 0;
    SUCCESS
}

// ---- device and context: one of each ------------------------------------------

const CONTEXT: *mut c_void = 0x0f_c9 as *mut c_void;
thread_local!(static CURRENT: Cell<*mut c_void> = const { Cell::new(null_mut()) });

#[no_mangle]
pub extern "C" fn cuInit(flags: c_uint) -> c_int {
    if flags == 0 { SUCCESS } else { INVALID_VALUE }
}
#[no_mangle]
pub unsafe extern "C" fn cuDriverGetVersion(v: *mut c_int) -> c_int {
    *v = 13000;
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuDeviceGetCount(n: *mut c_int) -> c_int {
    *n = 1;
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuDeviceGet(dev: *mut c_int, ordinal: c_int) -> c_int {
    *dev = 0;
    if ordinal == 0 { SUCCESS } else { INVALID_DEVICE }
}
/// The memory of the machine.
#[no_mangle]
pub unsafe extern "C" fn cuDeviceTotalMem_v2(bytes: *mut usize, _dev: c_int) -> c_int {
    *bytes = cores::memory().1;
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> c_int {
    (*free, *total) = cores::memory();
    SUCCESS
}
/// Every attribute is 0: no memory pools, and no size to rely on.
#[no_mangle]
pub unsafe extern "C" fn cuDeviceGetAttribute(v: *mut c_int, _what: c_int, _dev: c_int) -> c_int {
    *v = 0;
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuDevicePrimaryCtxRetain(ctx: *mut *mut c_void, _dev: c_int) -> c_int {
    *ctx = CONTEXT;
    SUCCESS
}
#[no_mangle]
pub extern "C" fn cuDevicePrimaryCtxRelease_v2(_dev: c_int) -> c_int {
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuCtxGetCurrent(ctx: *mut *mut c_void) -> c_int {
    *ctx = CURRENT.get();
    SUCCESS
}
#[no_mangle]
pub extern "C" fn cuCtxSynchronize() -> c_int {
    SUCCESS
}
#[no_mangle]
pub extern "C" fn cuCtxSetCurrent(ctx: *mut c_void) -> c_int {
    CURRENT.set(ctx);
    SUCCESS
}

fn words(code: c_int) -> (&'static CStr, &'static CStr) {
    match code {
        SUCCESS => (c"CUDA_SUCCESS", c"no error"),
        INVALID_VALUE => (c"CUDA_ERROR_INVALID_VALUE", c"invalid argument"),
        OUT_OF_MEMORY => (c"CUDA_ERROR_OUT_OF_MEMORY", c"out of memory"),
        INVALID_DEVICE => (c"CUDA_ERROR_INVALID_DEVICE", c"the engine is one device, 0"),
        INVALID_IMAGE => (c"CUDA_ERROR_INVALID_IMAGE", c"not an image of the engine's"),
        OTHER_SOURCES => (c"CUDA_ERROR_NO_BINARY_FOR_GPU", c"the engine was built from other kernels"),
        NOT_FOUND => (c"CUDA_ERROR_NOT_FOUND", c"named symbol not found"),
        NOT_SUPPORTED => (c"CUDA_ERROR_NOT_SUPPORTED", c"the engine does not do this"),
        _ => (c"CUDA_ERROR_UNKNOWN", c"unknown error"),
    }
}
#[no_mangle]
pub unsafe extern "C" fn cuGetErrorName(code: c_int, s: *mut *const c_char) -> c_int {
    *s = words(code).0.as_ptr();
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuGetErrorString(code: c_int, s: *mut *const c_char) -> c_int {
    *s = words(code).1.as_ptr();
    SUCCESS
}

// ---- modules ------------------------------------------------------------------

/// Before the name of a set and the hash of the sources in an image.
const MAGIC: &[u8] = b"OFGPU-CPU\0";

/// An image is `MAGIC`, the name of a set and the hash of its sources in 16
/// hexadecimal digits, each with a NUL.
#[no_mangle]
pub unsafe extern "C" fn cuModuleLoadData(module: *mut *mut Module, image: *const u8) -> c_int {
    // A cubin differs in its first byte; nothing is read past the first difference.
    if (0..MAGIC.len()).any(|i| *image.add(i) != MAGIC[i]) {
        return INVALID_IMAGE;
    }
    let name = CStr::from_ptr(image.add(MAGIC.len()).cast());
    let Some((set, sources)) = Module::find(name) else { return NOT_FOUND };
    let hash = CStr::from_ptr(image.add(MAGIC.len() + name.count_bytes() + 1).cast());
    if hash.to_str().ok().and_then(|h| u64::from_str_radix(h, 16).ok()) != Some(sources) {
        return OTHER_SOURCES;
    }
    *module = Box::into_raw(Module::load(set));
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuModuleUnload(module: *mut Module) -> c_int {
    drop(Box::from_raw(module));
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuModuleGetFunction(f: *mut *const Function, module: *const Module, name: *const c_char) -> c_int {
    let Some(k) = (*module).function(CStr::from_ptr(name)) else { return NOT_FOUND };
    *f = k;
    SUCCESS
}
/// The constants of a set of kernels are one struct, `G`.
#[no_mangle]
pub unsafe extern "C" fn cuModuleGetGlobal_v2(at: *mut u64, bytes: *mut usize, module: *const Module, name: *const c_char) -> c_int {
    if CStr::from_ptr(name) != c"G" {
        return NOT_FOUND;
    }
    if !at.is_null() {
        *at = (*module).constants();
    }
    if !bytes.is_null() {
        *bytes = (*module).bytes;
    }
    SUCCESS
}

// ---- memory: the machine's -----------------------------------------------------

static MEMORY: Mutex<Option<HashMap<usize, Layout>>> = Mutex::new(None);
/// Bytes the program holds as the device's, and the most it ever did.
static HELD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

const MARGIN: usize = 256;

unsafe fn take(bytes: usize) -> *mut u8 {
    // A field begins on a line of the caches as it does on the card. Rows are read
    // a little beyond their ends (shim/twins.h): room before and after.
    let Ok(l) = Layout::from_size_align(bytes + 2 * MARGIN, MARGIN) else { return null_mut() };
    if bytes == 0 {
        return null_mut();
    }
    let p = alloc(l);
    if p.is_null() {
        return p;
    }
    // Read and never used; numbers all the same.
    std::ptr::write_bytes(p, 0, MARGIN);
    std::ptr::write_bytes(p.add(bytes + MARGIN), 0, MARGIN);
    let at = p.add(MARGIN);
    MEMORY.lock().unwrap().get_or_insert_default().insert(at as usize, l);
    at
}
/// Every allocation, the host's too.
fn allocations() -> Vec<(*mut u8, usize)> {
    MEMORY.lock().unwrap().iter().flatten().map(|(at, l)| (*at as *mut u8, l.size() - 2 * MARGIN)).collect()
}
unsafe fn give_back(at: usize) -> c_int {
    let l = MEMORY.lock().unwrap().as_mut().and_then(|m| m.remove(&at));
    match l {
        Some(l) => {
            dealloc((at - MARGIN) as *mut u8, l);
            SUCCESS
        }
        None if at == 0 => SUCCESS,
        None => INVALID_VALUE,
    }
}
unsafe fn copy(to: *mut u8, from: *const u8, bytes: usize) -> c_int {
    if bytes > 0 && (to.is_null() || from.is_null()) {
        return INVALID_VALUE;
    }
    std::ptr::copy(from, to, bytes);
    kernels::written(to as u64, bytes);
    SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn cuMemAlloc_v2(at: *mut u64, bytes: usize) -> c_int {
    if bytes == 0 {
        return INVALID_VALUE;
    }
    *at = take(bytes) as u64;
    if *at == 0 {
        return OUT_OF_MEMORY;
    }
    HELD[1].fetch_max(HELD[0].fetch_add(bytes as u64, Relaxed) + bytes as u64, Relaxed);
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuMemFree_v2(at: u64) -> c_int {
    let bytes = MEMORY.lock().unwrap().as_ref().and_then(|m| m.get(&(at as usize))).map_or(0, |l| l.size() - 2 * MARGIN);
    HELD[0].fetch_sub(bytes as u64, Relaxed);
    give_back(at as usize)
}
#[no_mangle]
pub unsafe extern "C" fn cuMemAllocHost_v2(p: *mut *mut c_void, bytes: usize) -> c_int {
    *p = take(bytes.max(1)).cast();
    if (*p).is_null() { OUT_OF_MEMORY } else { SUCCESS }
}
/// The flags say how a card would reach it.
#[no_mangle]
pub unsafe extern "C" fn cuMemHostAlloc(p: *mut *mut c_void, bytes: usize, _flags: u32) -> c_int {
    cuMemAllocHost_v2(p, bytes)
}
#[no_mangle]
pub unsafe extern "C" fn cuMemFreeHost(p: *mut c_void) -> c_int {
    give_back(p as usize)
}
/// Not a pool the program could take from, for the device says it has none: what
/// `cuMemPoolGetAttribute` tells is of the allocations above.
#[no_mangle]
pub unsafe extern "C" fn cuDeviceGetMemPool(pool: *mut *mut c_void, _dev: c_int) -> c_int {
    token(pool)
}
#[no_mangle]
pub unsafe extern "C" fn cuMemPoolGetAttribute(_pool: *mut c_void, what: c_int, v: *mut u64) -> c_int {
    *v = match what {
        4 => 0, // RELEASE_THRESHOLD: what is freed goes back at once
        5 | 7 => HELD[0].load(Relaxed), // RESERVED_MEM_CURRENT, USED_MEM_CURRENT
        6 | 8 => HELD[1].load(Relaxed), // their highest
        _ => return NOT_SUPPORTED,
    };
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuMemsetD8Async(at: u64, v: u8, n: usize, _stream: *mut c_void) -> c_int {
    cuMemsetD8_v2(at, v, n)
}
#[no_mangle]
pub unsafe extern "C" fn cuMemcpyHtoDAsync_v2(to: u64, from: *const c_void, bytes: usize, _stream: *mut c_void) -> c_int {
    copy(to as *mut u8, from.cast(), bytes)
}
#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoD_v2(to: u64, from: u64, bytes: usize) -> c_int {
    copy(to as *mut u8, from as *const u8, bytes)
}
#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoDAsync_v2(to: u64, from: u64, bytes: usize, _stream: *mut c_void) -> c_int {
    copy(to as *mut u8, from as *const u8, bytes)
}
#[no_mangle]
pub unsafe extern "C" fn cuMemsetD8_v2(at: u64, v: u8, n: usize) -> c_int {
    std::ptr::write_bytes(at as *mut u8, v, n);
    kernels::written(at, n);
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuMemsetD32Async(at: u64, v: c_uint, n: usize, _stream: *mut c_void) -> c_int {
    if at % 4 != 0 {
        return INVALID_VALUE;
    }
    std::slice::from_raw_parts_mut(at as *mut u32, n).fill(v);
    kernels::written(at, 4 * n);
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuMemcpyHtoD_v2(to: u64, from: *const c_void, bytes: usize) -> c_int {
    copy(to as *mut u8, from.cast(), bytes)
}
#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoH_v2(to: *mut c_void, from: u64, bytes: usize) -> c_int {
    copy(to.cast(), from as *const u8, bytes)
}
#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoHAsync_v2(to: *mut c_void, from: u64, bytes: usize, _stream: *mut c_void) -> c_int {
    copy(to.cast(), from as *const u8, bytes)
}

// ---- streams and events ----------------------------------------------------------

/// A handle that is something and says nothing.
unsafe fn token(to: *mut *mut c_void) -> c_int {
    *to = NonNull::<u64>::dangling().as_ptr().cast();
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuStreamCreate(stream: *mut *mut c_void, _flags: c_uint) -> c_int {
    token(stream)
}
#[no_mangle]
pub extern "C" fn cuStreamDestroy_v2(_stream: *mut c_void) -> c_int {
    SUCCESS
}
#[no_mangle]
pub extern "C" fn cuStreamSynchronize(_stream: *mut c_void) -> c_int {
    SUCCESS
}
#[no_mangle]
pub extern "C" fn cuStreamWaitEvent(_stream: *mut c_void, _event: *mut c_void, _flags: c_uint) -> c_int {
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuEventCreate(event: *mut *mut c_void, _flags: c_uint) -> c_int {
    token(event)
}
#[no_mangle]
pub extern "C" fn cuEventDestroy_v2(_event: *mut c_void) -> c_int {
    SUCCESS
}
#[no_mangle]
pub extern "C" fn cuEventRecord(_event: *mut c_void, _stream: *mut c_void) -> c_int {
    SUCCESS
}
#[no_mangle]
pub extern "C" fn cuEventQuery(_event: *mut c_void) -> c_int {
    SUCCESS
}
#[no_mangle]
pub extern "C" fn cuEventSynchronize(_event: *mut c_void) -> c_int {
    SUCCESS
}

// ---- launches and graphs ------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn cuLaunchKernel(
    f: *const Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, _shared: c_uint, _stream: *mut c_void,
    params: *mut *mut c_void, extra: *mut *mut c_void,
) -> c_int {
    if f.is_null() || !extra.is_null() {
        return INVALID_VALUE;
    }
    let Some(l) = Launch::new(f, [gx, gy, gz], [bx, by, bz], params as *const *const c_void) else { return INVALID_VALUE };
    l.run();
    SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn cuGraphCreate(graph: *mut *mut Graph, _flags: c_uint) -> c_int {
    *graph = Box::into_raw(Box::default());
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuGraphDestroy(graph: *mut Graph) -> c_int {
    drop(Box::from_raw(graph));
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuGraphConditionalHandleCreate(handle: *mut u64, graph: *mut Graph, _ctx: *mut c_void, first: c_uint, _flags: c_uint) -> c_int {
    let g = &mut *graph;
    g.conditions.push(Box::new(first));
    *handle = &raw mut **g.conditions.last_mut().expect("just added") as u64;
    SUCCESS
}

/// CUgraphNodeParams of cuda.h, with the two kinds of nodes there are here.
#[repr(C)]
pub struct NodeParams {
    kind: c_int,
    _reserved: [c_int; 3],
    of: NodeOf,
    _reserved2: i64,
}
#[repr(C)]
union NodeOf {
    kernel: KernelNode,
    conditional: ConditionalNode,
    _all: [i64; 29],
}
/// CUDA_KERNEL_NODE_PARAMS_v3.
#[repr(C)]
#[derive(Clone, Copy)]
struct KernelNode {
    function: *const Function,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    _shared: c_uint,
    params: *const *const c_void,
    extra: *const *const c_void,
}
/// CUDA_CONDITIONAL_NODE_PARAMS.
#[repr(C)]
#[derive(Clone, Copy)]
struct ConditionalNode {
    handle: u64,
    kind: c_int,
    size: c_uint,
    bodies: *mut *mut Graph,
    _ctx: *mut c_void,
}
const KERNEL_NODE: c_int = 0;
const CONDITIONAL_NODE: c_int = 13;
const WHILE: c_int = 1;

/// The nodes run in the order in which they are added: what a node depends on
/// was there before it.
#[no_mangle]
pub unsafe extern "C" fn cuGraphAddNode_v2(
    node: *mut *mut c_void, graph: *mut Graph, _on: *const *mut c_void, _data: *const c_void, _count: usize, params: *mut NodeParams,
) -> c_int {
    let (g, p) = (&mut *graph, &mut *params);
    match p.kind {
        KERNEL_NODE => {
            let k = p.of.kernel;
            if !k.extra.is_null() {
                return INVALID_VALUE;
            }
            let Some(l) = Launch::new(k.function, k.grid, k.block, k.params) else { return INVALID_VALUE };
            g.nodes.push(Node::Launch(l));
        }
        CONDITIONAL_NODE => {
            let c = &mut p.of.conditional;
            if c.kind != WHILE || c.size != 1 {
                return NOT_SUPPORTED;
            }
            let mut body = Box::<Graph>::default();
            g.bodies.push(Box::new(&raw mut *body));
            c.bodies = &raw mut **g.bodies.last_mut().expect("just added");
            g.nodes.push(Node::While(c.handle as *const u32, body));
        }
        _ => return NOT_SUPPORTED,
    }
    token(node)
}
#[no_mangle]
pub unsafe extern "C" fn cuGraphInstantiateWithParams(exec: *mut *mut Graph, graph: *const Graph, _params: *mut c_void) -> c_int {
    *exec = Box::into_raw(Box::new((*graph).frozen()));
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuGraphExecDestroy(exec: *mut Graph) -> c_int {
    drop(Box::from_raw(exec));
    SUCCESS
}
#[no_mangle]
pub unsafe extern "C" fn cuGraphLaunch(exec: *const Graph, _stream: *mut c_void) -> c_int {
    (*exec).run();
    SUCCESS
}
