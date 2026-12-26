// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! A run is a list of kernels with loops whose conditions the kernels set.
//! The same list becomes one CUDA graph with conditional nodes, or is walked
//! by the host kernel by kernel (`-noGraph`), so the two cannot differ.
//!
//! Written from NVIDIA's CUDA Programming Guide, "CUDA Graphs", conditional
//! nodes, and the graph section of cuda.h 13.3 (read 2026-12-25): a body holds
//! kernel, empty, memcpy, memset, child and conditional nodes; a graph with
//! conditional nodes has one instance and is no child of another.

use std::ffi::c_void;
use std::mem::zeroed;

use cudarc::driver::sys;

use crate::gpu::{ok, Gpu};
use crate::Result;

#[derive(Clone, Copy, Debug)]
pub enum Arg {
    I(i32),
    P(u64),
}

#[derive(Clone, Debug)]
pub struct Kernel {
    pub name: &'static str,
    f: sys::CUfunction,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    args: Vec<u64>,
}

impl Kernel {
    pub fn new(gpu: &Gpu, name: &'static str, grid: [u32; 3], block: [u32; 3], args: &[Arg]) -> Result<Self> {
        // Little-endian: an int sits in the low half of its slot.
        let args = args.iter().map(|a| match a { Arg::I(i) => *i as u32 as u64, Arg::P(p) => *p }).collect();
        Ok(Self { name, f: gpu.function(name)?, grid, block, args })
    }
    fn pointers(&self) -> Vec<*mut c_void> {
        self.args.iter().map(|a| a as *const u64 as *mut c_void).collect()
    }
    pub fn launch(&self, gpu: &Gpu) -> Result<()> {
        let mut p = self.pointers();
        let ([a, b, c], [x, y, z]) = (self.grid, self.block);
        // SAFETY: the arguments match the kernel's: `Solver` builds both.
        let r = unsafe { sys::cuLaunchKernel(self.f, a, b, c, x, y, z, 0, gpu.stream, p.as_mut_ptr(), std::ptr::null_mut()) };
        ok(r, self.name)
    }
}

#[derive(Clone, Debug)]
pub enum Op {
    Run(Kernel),
    /// Run the body while `Ctl::cond[.0]` is not zero.
    While(usize, Vec<Op>),
}

/// An instantiated graph and the condition handles its kernels need.
pub struct Graph {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    pub nodes: usize,
}

impl Graph {
    /// `handles[i]` receives the handle of condition `i`; write them to the
    /// device's constants before the launch.
    pub fn new(gpu: &Gpu, ops: &[Op], handles: &mut [u64; 4]) -> Result<Self> {
        let mut graph = std::ptr::null_mut();
        // SAFETY: driver calls on handles made here.
        unsafe {
            ok(sys::cuGraphCreate(&mut graph, 0), "cuGraphCreate")?;
            let mut g = Self { graph, exec: std::ptr::null_mut(), nodes: 0 };
            g.fill(gpu, graph, ops, handles)?;
            let mut p: sys::CUDA_GRAPH_INSTANTIATE_PARAMS = zeroed();
            ok(sys::cuGraphInstantiateWithParams(&mut g.exec, graph, &mut p), &format!("cuGraphInstantiate ({:?})", p.result_out))?;
            Ok(g)
        }
    }

    /// Adds `ops` to `graph` as a chain.
    unsafe fn fill(&mut self, gpu: &Gpu, graph: sys::CUgraph, ops: &[Op], handles: &mut [u64; 4]) -> Result<()> {
        let mut last: Option<sys::CUgraphNode> = None;
        for op in ops {
            let mut p: sys::CUgraphNodeParams = zeroed();
            let mut ptrs;
            let mut body = None;
            match op {
                Op::Run(k) => {
                    ptrs = k.pointers();
                    p.type_ = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL;
                    let q = &mut p.__bindgen_anon_1.kernel;
                    q.func = k.f;
                    [q.gridDimX, q.gridDimY, q.gridDimZ] = k.grid;
                    [q.blockDimX, q.blockDimY, q.blockDimZ] = k.block;
                    q.kernelParams = ptrs.as_mut_ptr();
                }
                Op::While(c, ops) => {
                    let ctx = gpu.ctx.cu_ctx();
                    // The handle belongs to the outermost graph.
                    ok(sys::cuGraphConditionalHandleCreate(&mut handles[*c], self.graph, ctx, 0, 0), "cuGraphConditionalHandleCreate")?;
                    p.type_ = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_CONDITIONAL;
                    let q = &mut p.__bindgen_anon_1.conditional;
                    q.handle = handles[*c];
                    q.type_ = sys::CUgraphConditionalNodeType::CU_GRAPH_COND_TYPE_WHILE;
                    q.size = 1;
                    q.ctx = ctx;
                    body = Some(ops);
                }
            }
            let mut node = std::ptr::null_mut();
            let (deps, n) = last.as_ref().map_or((std::ptr::null(), 0), |l| (l as *const _, 1));
            ok(sys::cuGraphAddNode_v2(&mut node, graph, deps, std::ptr::null(), n, &mut p), "cuGraphAddNode")?;
            self.nodes += 1;
            if let Some(ops) = body {
                let inner = *p.__bindgen_anon_1.conditional.phGraph_out;
                self.fill(gpu, inner, ops, handles)?;
            }
            last = Some(node);
        }
        Ok(())
    }

    pub fn launch(&self, gpu: &Gpu) -> Result<()> {
        // SAFETY: a live graph on its own context.
        ok(unsafe { sys::cuGraphLaunch(self.exec, gpu.stream) }, "cuGraphLaunch")
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: created above; the owner has waited for the last launch.
        unsafe {
            if !self.exec.is_null() {
                sys::cuGraphExecDestroy(self.exec);
            }
            sys::cuGraphDestroy(self.graph);
        }
    }
}

/// `ops` launched one by one; `cond(i)` waits for the device and reads the
/// condition. Counts the launches.
pub fn walk(gpu: &Gpu, ops: &[Op], cond: &dyn Fn(usize) -> Result<bool>, launches: &mut u64) -> Result<()> {
    for op in ops {
        match op {
            Op::Run(k) => {
                k.launch(gpu)?;
                *launches += 1;
            }
            Op::While(c, body) => {
                while cond(*c)? {
                    walk(gpu, body, cond, launches)?;
                }
            }
        }
    }
    Ok(())
}
