// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The kernels of the shim: which sets there are, the level of instructions this
//! machine runs, modules with their own constants, and a launch.

use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::cores::Cores;
use crate::team::{Team, MOST_BLOCKS, WORTH};

/// `KernelRow` and `KernelSet` of shim/kernel.h.
#[repr(C)]
pub struct RawKernel {
    name: *const c_char,
    run: Run,
    sizes: *const u32,
    params: u32,
    /// A row of lanes at once, for the dear kernels: shim/twins.h.
    twin: Option<Run>,
}
type Run = unsafe extern "C" fn(*const *const c_void, *const u32, *const u32, u32, u32);
#[repr(C)]
pub struct RawSet {
    kernels: *const RawKernel,
    count: u32,
    constants: *mut u8,
    bytes: u64,
    globals: *const RawGlobal,
    global_count: u64,
}
/// `GlobalRow`: a `__device__` variable, which the kernels write.
#[repr(C)]
struct RawGlobal {
    name: *const c_char,
    at: *mut u8,
    bytes: u64,
}
impl RawSet {
    fn globals(&self) -> &'static [RawGlobal] {
        if self.global_count == 0 {
            return &[];
        }
        // SAFETY: a static table of the shim's, of so many rows.
        unsafe { std::slice::from_raw_parts(self.globals, self.global_count as usize) }
    }
}
// SAFETY: tables of constants; `constants` is written under `RUN` alone.
unsafe impl Sync for RawKernel {}
type SetOf = unsafe extern "C" fn() -> *const RawSet;
include!(concat!(env!("OUT_DIR"), "/sets.rs"));

/// Instructions a build of the kernels uses, lowest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Base,
    Avx2,
    Avx512,
}
pub const LOWER: &str = "OFGPU_CPU_LEVEL";
/// If set, a module says at its end where its time went, on stderr.
const PROFILE: &str = "OFGPU_CPU_PROFILE";
/// If set, the common source of every kernel, lane by lane, and no twin.
const PLAIN: &str = "OFGPU_CPU_PLAIN";

/// The shim's: a kernel with more sums over a block than lanes.h has room for.
#[no_mangle]
extern "C" fn ofgpuCpuTooMany(kernel: *const c_char) {
    // SAFETY: a name of the shim's table.
    let name = unsafe { CStr::from_ptr(kernel) }.to_string_lossy();
    eprintln!("the processor's engine: {name} asks for more sums over a block than there is room for (MOST_ASKS in cpu/shim/lanes.h)");
    std::process::exit(101);
}

/// The best this processor has, or what `OFGPU_CPU_LEVEL` lowers it to.
pub fn level() -> Level {
    static AT: OnceLock<Level> = OnceLock::new();
    *AT.get_or_init(|| {
        let two = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi1") && is_x86_feature_detected!("bmi2") && is_x86_feature_detected!("fma");
        let wide = ["f", "cd", "bw", "dq", "vl"].iter().all(|f| match *f {
            "f" => is_x86_feature_detected!("avx512f"),
            "cd" => is_x86_feature_detected!("avx512cd"),
            "bw" => is_x86_feature_detected!("avx512bw"),
            "dq" => is_x86_feature_detected!("avx512dq"),
            _ => is_x86_feature_detected!("avx512vl"),
        });
        let best = if two && wide { Level::Avx512 } else if two { Level::Avx2 } else { Level::Base };
        match std::env::var(LOWER).as_deref() {
            Ok("base") => Level::Base,
            Ok("avx2") => best.min(Level::Avx2),
            _ => best,
        }
    })
}

/// Threads the program asked for; 0: the physical cores.
static ASKED: AtomicU32 = AtomicU32::new(0);
static TEAM: OnceLock<Team> = OnceLock::new();

/// Before the first launch; false after it, unless it changes nothing.
pub fn ask_threads(n: u32) -> bool {
    match TEAM.get() {
        Some(t) => n == 0 || t.threads() == n as usize,
        None => {
            ASKED.store(n, Relaxed);
            true
        }
    }
}
pub fn team() -> &'static Team {
    TEAM.get_or_init(|| {
        let cores = Cores::read();
        let n = match ASKED.load(Relaxed) {
            0 => cores.physical(),
            n => n as usize,
        };
        let t = Team::new(n, &cores);
        t.join_here();
        t
    })
}

/// One of the sets, loaded: its constants are its own, as on a card.
pub struct Module {
    set: usize,
    id: u64,
    constants: Mutex<Box<[u64]>>,
    at: u64,
    pub bytes: usize,
    /// Goes up when the constants are written.
    version: AtomicU64,
    // Freed with the module; boxed, for the program holds their addresses.
    #[allow(clippy::vec_box)]
    functions: Mutex<Vec<Box<Function>>>,
}

/// A kernel of a module.
pub struct Function {
    module: *const Module,
    kernel: &'static RawKernel,
    run: Run,
    /// ns a block has taken of late: what decides how many threads are worth it.
    cost: AtomicU32,
    /// ns and launches since the start, for `PROFILE`.
    spent: [AtomicU64; 2],
}
// SAFETY: the module outlives its functions; the rest is constant or atomic.
unsafe impl Send for Function {}
unsafe impl Sync for Function {}

static MODULES: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// Which module's constants each set of kernels holds, and of which version;
/// held through a launch: one at a time.
static RUN: Mutex<[(u64, u64); SETS.len()]> = Mutex::new([(0, 0); SETS.len()]);

fn raw(set: usize) -> &'static RawSet {
    // SAFETY: the shim's functions return the address of a static table.
    unsafe { &*SETS[set].2[level() as usize]() }
}

impl Module {
    /// The place of a set by its name, and the hash of the sources it is of.
    pub fn find(name: &CStr) -> Option<(usize, u64)> {
        let set = SETS.iter().position(|s| Some(s.0) == name.to_str().ok())?;
        Some((set, SETS[set].1))
    }

    pub fn load(set: usize) -> Box<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let bytes = raw(set).bytes as usize;
        // A set has constants or variables, not both.
        let room = bytes + raw(set).globals().iter().map(|g| g.bytes as usize).sum::<usize>();
        let mut constants = vec![0u64; room.div_ceil(8)].into_boxed_slice();
        let at = constants.as_mut_ptr() as u64;
        let m = Box::new(Self {
            set, id: NEXT.fetch_add(1, Relaxed), constants: Mutex::new(constants), at, bytes, version: AtomicU64::new(1), functions: Mutex::default(),
        });
        MODULES.lock().unwrap().push(&raw const *m as usize);
        m
    }

    /// The variables of its kernels: into it, or back into them.
    ///
    /// # Safety
    /// No kernel of its set runs.
    unsafe fn move_globals(&self, out: bool) {
        let mut mine = self.at as *mut u8;
        for g in raw(self.set).globals() {
            let n = g.bytes as usize;
            if out {
                std::ptr::copy_nonoverlapping(g.at, mine, n);
            } else {
                std::ptr::copy_nonoverlapping(mine, g.at, n);
            }
            mine = mine.add(n);
        }
    }

    /// Where the constants lie, for the host to write.
    pub fn constants(&self) -> u64 {
        self.at
    }

    pub fn function(&self, name: &CStr) -> Option<*const Function> {
        let set = raw(self.set);
        // SAFETY: the table has `count` rows, and names are C strings.
        let kernel = (0..set.count as usize).map(|k| unsafe { &*set.kernels.add(k) }).find(|k| unsafe { CStr::from_ptr(k.name) } == name)?;
        let run = kernel.twin.filter(|_| std::env::var_os(PLAIN).is_none()).unwrap_or(kernel.run);
        let f = Box::new(Function { module: self, kernel, run, cost: AtomicU32::new(5000), spent: Default::default() });
        let at = &raw const *f;
        self.functions.lock().unwrap().push(f);
        Some(at)
    }
}

impl Module {
    /// The kernels by their wall time, the dearest first; one that the program
    /// asked for more than once has the time of all.
    fn tell(&self) {
        let mut all: Vec<(&CStr, u64, u64)> = Vec::new();
        for f in self.functions.lock().unwrap().iter() {
            // SAFETY: names are C strings of the shim's.
            let (name, [ns, n]) = (unsafe { CStr::from_ptr(f.kernel.name) }, f.spent.each_ref().map(|v| v.load(Relaxed)));
            match all.iter_mut().find(|a| a.0 == name) {
                Some(a) => (a.1, a.2) = (a.1 + ns, a.2 + n),
                None => all.push((name, ns, n)),
            }
        }
        all.sort_by_key(|a| std::cmp::Reverse(a.1));
        let sum = all.iter().map(|a| a.1).sum::<u64>().max(1) as f64;
        for (name, ns, n) in all.iter().filter(|a| a.2 > 0) {
            eprintln!("{:>5.1} %  {:>9.3} ms in {n:>7} launches, {:>8.1} us each  {}", 100.0 * *ns as f64 / sum, *ns as f64 * 1e-6, *ns as f64 * 1e-3 / *n as f64, name.to_string_lossy());
        }
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        let me = &raw const *self as usize;
        MODULES.lock().unwrap().retain(|m| *m != me);
        drop(self.constants.lock());
        if std::env::var_os(PROFILE).is_some() {
            self.tell();
        }
    }
}

/// The host wrote `len` bytes from `at` on: if constants of a module are among
/// them, they are to be read again.
pub fn written(at: u64, len: usize) {
    for m in MODULES.lock().unwrap().iter() {
        // SAFETY: a module leaves the list before it goes.
        let m = unsafe { &*(*m as *const Module) };
        if at < m.at + m.bytes as u64 && m.at < at + len as u64 {
            m.version.fetch_add(1, Relaxed);
        }
    }
}

/// Parameters of a kernel at most; vofIlEnergy has near forty.
const MOST_PARAMS: usize = 64;

/// A launch with its parameters copied, as a graph keeps it.
#[derive(Clone)]
pub struct Launch {
    function: *const Function,
    grid: [u32; 3],
    block: [u32; 3],
    params: Vec<u64>,
    /// Where each begins in `params`.
    starts: Vec<usize>,
}

impl Launch {
    /// None for a launch that the shim cannot do.
    ///
    /// # Safety
    /// `function` is one of `Module::function`, and `params` as the kernel has them.
    pub unsafe fn new(function: *const Function, grid: [u32; 3], block: [u32; 3], params: *const *const c_void) -> Option<Self> {
        let k = (*function).kernel;
        let blocks: u64 = grid.iter().map(|v| u64::from(*v)).product();
        // The lanes that lanes.h has room for, in whole warps where there are more than one.
        if blocks > u64::from(MOST_BLOCKS) || block[2] != 1 || u64::from(block[0]) * u64::from(block[1]) > 512 || k.params as usize > MOST_PARAMS {
            return None;
        }
        let (mut all, mut starts) = (Vec::new(), Vec::new());
        for p in 0..k.params as usize {
            let bytes = *k.sizes.add(p) as usize;
            starts.push(all.len());
            all.resize(all.len() + bytes.div_ceil(8), 0u64);
            std::ptr::copy_nonoverlapping((*params.add(p)).cast::<u8>(), all[starts[p]..].as_mut_ptr().cast::<u8>(), bytes);
        }
        Some(Self { function, grid, block, params: all, starts })
    }

    pub fn run(&self) {
        let team = team();
        // SAFETY: the program keeps a module as long as it launches its kernels.
        let (f, m) = unsafe { (&*self.function, &*(*self.function).module) };
        let mut held = RUN.lock().unwrap();
        let want = (m.id, m.version.load(Relaxed));
        if held[m.set] != want {
            // SAFETY: no kernel runs, and both sides have `bytes`; a module leaves the list before it goes.
            unsafe {
                if m.bytes > 0 {
                    std::ptr::copy_nonoverlapping(m.at as *const u8, raw(m.set).constants, m.bytes);
                } else if held[m.set].0 != m.id && !raw(m.set).globals().is_empty() {
                    let modules = MODULES.lock().unwrap();
                    if let Some(was) = modules.iter().map(|w| &*(*w as *const Module)).find(|w| w.id == held[m.set].0) {
                        was.move_globals(true);
                    }
                    m.move_globals(false);
                }
            }
            held[m.set] = want;
        }
        let mut params = [std::ptr::null::<c_void>(); MOST_PARAMS];
        for (p, s) in params.iter_mut().zip(&self.starts) {
            *p = self.params[*s..].as_ptr().cast();
        }
        let at = params.as_ptr() as usize;
        let blocks: u32 = self.grid.iter().product();
        let cost = f.cost.load(Relaxed) as f32;
        let most = (cost as f64 * f64::from(blocks) / WORTH).clamp(1.0, team.threads() as f64) as usize;
        let clock = Instant::now();
        let (grid, block) = (self.grid, self.block);
        // SAFETY: the parameters live to the end of the launch, and blocks are independent.
        team.run(blocks, most, &|a, b| unsafe { (f.run)(at as *const *const c_void, grid.as_ptr(), block.as_ptr(), a, b) });
        let took = clock.elapsed().as_nanos();
        f.spent[0].fetch_add(took as u64, Relaxed);
        f.spent[1].fetch_add(1, Relaxed);
        let now = took as f32 * most.min(blocks as usize).max(1) as f32 / blocks.max(1) as f32;
        f.cost.store((cost + 0.1 * (now - cost)).clamp(1.0, 1e9) as u32, Relaxed);
        drop(held);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A kernel that the shim's list forgets is found only when it is launched.
    #[test]
    fn every_kernel_of_the_sources_is_in_the_table() {
        // Those of rust/ are listed by build.rs from the sources themselves.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../ultrafast-mode/cuda");
        let mut names: Vec<String> = Vec::new();
        for f in std::fs::read_dir(dir).unwrap() {
            let text = std::fs::read_to_string(f.unwrap().path()).unwrap();
            names.extend(text.split("extern \"C\" __global__ void ").skip(1).map(|t| t.split('(').next().unwrap().to_string()));
        }
        names.sort();
        assert!(names.len() > 50, "{names:?}");
        for (set, named) in SETS.iter().enumerate().filter(|s| s.1.0.starts_with("uf")) {
            let r = raw(set);
            // SAFETY: the shim's table.
            let mut has: Vec<String> = (0..r.count as usize).map(|k| unsafe { CStr::from_ptr((*r.kernels.add(k)).name) }.to_str().unwrap().into()).collect();
            has.retain(|n| n != "asksTooOften"); // the shim's own
            has.sort();
            assert_eq!(has, names, "{}", named.0);
        }
    }

    /// A process of its own, for it ends there.
    #[test]
    fn a_kernel_that_asks_too_often_is_stopped_by_name() {
        if std::env::var_os("CPU_ASKS").is_some() {
            let m = Module::load(Module::find(c"uf").unwrap().0);
            // SAFETY: a kernel without parameters.
            unsafe { Launch::new(m.function(c"asksTooOften").unwrap(), [4, 1, 1], [32, 8, 1], std::ptr::null()) }.unwrap().run();
            panic!("it went on");
        }
        let o = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["a_kernel_that_asks_too_often", "--nocapture"]).env("CPU_ASKS", "1").output().unwrap();
        let said = String::from_utf8_lossy(&o.stderr).into_owned();
        assert!(o.status.code() == Some(101) && said.contains("asksTooOften asks for more sums") && !said.contains("it went on"), "{said}");
    }
}
