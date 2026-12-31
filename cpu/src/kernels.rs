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

use crate::check;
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
        let go = |run: Run| team.run(blocks, most, &|a, b| unsafe { run(at as *const *const c_void, grid.as_ptr(), block.as_ptr(), a, b) });
        if check::asked() && !std::ptr::fn_addr_eq(f.run, f.kernel.run) {
            let set = raw(m.set);
            let more: Vec<_> = set.globals().iter().map(|g| (g.at, g.bytes as usize)).chain((m.bytes > 0).then_some((set.constants, m.bytes))).collect();
            // SAFETY: nothing else runs, and the shim's names are C strings.
            unsafe { check::both(&CStr::from_ptr(f.kernel.name).to_string_lossy(), &more, &|| go(f.kernel.run), &|| go(f.run)) };
        } else {
            go(f.run);
        }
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

    /// Numbers that look like chance and are the same every time.
    struct Chance(u64);
    impl Chance {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }
    /// An argument of a kernel: an array that it may write, or a number.
    #[derive(Clone)]
    enum Arg {
        Reals(Vec<f64>),
        Floats(Vec<f32>),
        Ints(Vec<i32>),
        Real(f64),
        Int(i32),
    }
    use Arg::*;

    /// The arrays as they are after a launch of `run`.
    fn after(run: Run, single: bool, args: &[Arg], grid: u32) -> Vec<Vec<u8>> {
        let bytes = |r: f64| if single { (r as f32).to_le_bytes().to_vec() } else { r.to_le_bytes().to_vec() };
        let mut room: Vec<Vec<u64>> = Vec::new();
        for a in args {
            let b: Vec<u8> = match a {
                Reals(v) => v.iter().flat_map(|r| bytes(*r)).collect(),
                Floats(v) => v.iter().flat_map(|r| r.to_le_bytes()).collect(),
                Ints(v) => v.iter().flat_map(|r| r.to_le_bytes()).collect(),
                Real(r) => bytes(*r),
                Int(i) => i.to_le_bytes().to_vec(),
            };
            let mut words = vec![0u64; b.len().div_ceil(8) + 16];
            // SAFETY: there is room for them.
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), words.as_mut_ptr().cast(), b.len()) };
            room.push(words);
        }
        let at: Vec<u64> = room.iter_mut().map(|r| r.as_mut_ptr() as u64).collect();
        let params: Vec<*const c_void> = args.iter().zip(&at).map(|(a, at)| match a {
            Real(_) | Int(_) => *at as *const c_void,
            _ => (&raw const *at).cast(),
        }).collect();
        // SAFETY: the arguments are the kernel's, checked by its sizes below.
        unsafe { run(params.as_ptr(), [grid, 1, 1].as_ptr(), [256u32, 1, 1].as_ptr(), 0, grid) };
        room.iter().map(|r| r.iter().flat_map(|w| w.to_le_bytes()).collect()).collect()
    }

    /// Every twin of rust/'s kernels against the common source, on fields of chance
    /// over a box, at every level of instructions; and four of those that build.rs
    /// makes (src/wholes.rs), among them kernels with a branch for each kind of face.
    #[test]
    fn a_twin_has_the_bits_of_its_source() {
        // The common source and the twin of one kernel, at each level this processor has.
        let forms = |set: &str, kernel: &str| -> Vec<(usize, Run, Run)> {
            let of = SETS.iter().find(|s| s.0 == set).unwrap();
            (0..=level() as usize).map(|l| {
                // SAFETY: the shim's table.
                let k = unsafe { let r = &*of.2[l](); (0..r.count as usize).map(|k| &*r.kernels.add(k)).find(|k| CStr::from_ptr(k.name).to_str() == Ok(kernel)).unwrap() };
                (l, k.run, k.twin.expect("a twin"))
            }).collect()
        };
        let mut wrong = Vec::new();
        let mut held = 0;
        for (box_of, single) in [[37, 23, 5], [600, 9, 1], [1, 7, 300], [64, 64, 8]].iter().flat_map(|b| [(*b, false), (*b, true)]) {
            let mut c = Chance(box_of[0] as u64);
            let precision = if single { "f32" } else { "f64" };
            // The levels, each cell of the next one of two by two by two.
            let (mut lev, mut maps, mut at, mut n) = (Vec::<i32>::new(), Vec::<i32>::new(), 0usize, box_of);
            loop {
                let cells = n.iter().product::<usize>();
                let mut d = vec![0i32; 24];
                (0..3).for_each(|a| d[a] = n[a] as i32);
                d[3] = cells as i32;
                for a in 0..3 {
                    d[4 + a] = maps.len() as i32;
                    maps.extend((0..n[a] as i32).map(|i| i / 2));
                    if let Some(finer) = lev.len().checked_sub(24) {
                        d[7 + a] = maps.len() as i32;
                        let of = lev[finer + a];
                        maps.extend((0..=n[a] as i32).map(|i| (2 * i).min(of)));
                    }
                }
                for q in 0..8 {
                    d[13 + q] = at as i32;
                    at += cells;
                }
                lev.extend(d);
                if cells == 1 {
                    break;
                }
                n = n.map(|v| v.div_ceil(2));
            }
            let cells = box_of.iter().product::<usize>();
            let levels = lev.len() / 24;
            let mut reals = |n: usize, low: f64| Reals((0..n).map(|_| low + (1.0 - low) * c.next()).collect());
            let (pa, pb, pc, coef, sums) = (reals(cells, -1.0), reals(cells, -1.0), reals(cells, -1.0), reals(4 * cells, -1.0), reals(4096, 0.0));
            let mut c = Chance(7);
            let pool = Floats((0..at).map(|_| 2.0 * c.next() as f32 - 1.0).collect());
            let z = Floats((0..cells).map(|_| 2.0 * c.next() as f32 - 1.0).collect());
            let (l, m) = (Ints(lev), Ints(maps));
            let count = |v: usize| v.div_ceil(256) as u32;
            let mut try_it = |kernel: &str, unit: &str, args: Vec<Arg>, grid: u32| {
                for (level, plain, twin) in forms(&format!("{unit}.{precision}"), kernel) {
                    held += 1;
                    let before = after(noop, single, &args, grid);
                    let want = after(plain, single, &args, grid);
                    assert!(before != want, "{kernel} wrote nothing");
                    if want != after(twin, single, &args, grid) {
                        wrong.push(format!("{kernel}, {precision}, {box_of:?}, level {level}"));
                    }
                }
            };
            let mg = |v: i32| vec![l.clone(), m.clone(), pool.clone(), Int(v)];
            for v in 0..levels as i32 - 1 {
                for kernel in ["cmgDown", "cmgUp", "cmgLast"] {
                    try_it(kernel, "krylov", mg(v), count(cells));
                }
                try_it("cmgRestrict", "krylov", mg(v + 1), count(cells));
            }
            for tail in 1..levels as i32 {
                try_it("cmgTail", "krylov", vec![l.clone(), m.clone(), pool.clone(), Int(tail), Int(levels as i32)], 1);
            }
            // As many blocks as cells want, and fewer, whose lanes stride over the cells.
            for grid in [count(cells), 3] {
                try_it("cmgLastDot", "krylov", vec![sums.clone(), l.clone(), m.clone(), pool.clone()], grid);
                for first in [0, 1] {
                    let sides = box_of.map(|v| Int(v as i32));
                    let mut a = vec![sums.clone(), pa.clone(), pb.clone(), pc.clone(), z.clone(), coef.clone(), Reals(vec![0.37])];
                    a.extend(sides);
                    a.push(Int(first));
                    try_it("cmgDirection", "krylov", a, grid);
                }
            }

            // The faces of the box, in an order of chance, and those of its sides.
            let stride = [1, box_of[0], box_of[0] * box_of[1]];
            let place = |i: usize, a: usize| i / stride[a] % box_of[a];
            let mut faces: Vec<(usize, usize)> = (0..cells).flat_map(|i| (0..3).filter(move |a| place(i, *a) + 1 < box_of[*a]).map(move |a| (i, a))).collect();
            for k in (1..faces.len()).rev() {
                faces.swap(k, (c.next() * (k + 1) as f64) as usize);
            }
            let mut face_of = vec![-1i32; 3 * cells];
            let mut rows = vec![Vec::new(); cells];
            for (f, (i, a)) in faces.iter().enumerate() {
                face_of[a * cells + i] = f as i32;
                rows[*i].push(f as i32);
                rows[i + stride[*a]].push(f as i32);
            }
            let (mut outer_of, mut sides) = (Vec::new(), vec![Vec::new(); cells]);
            for a in 0..3 {
                let (o, p) = ((a + 1) % 3, (a + 2) % 3);
                for end in [0, box_of[a] - 1] {
                    for i in 0..box_of[o] * box_of[p] {
                        let cell = end * stride[a] + i % box_of[o] * stride[o] + i / box_of[o] * stride[p];
                        sides[cell].push(outer_of.len() as i32);
                        outer_of.push(outer_of.len() as i32);
                    }
                }
            }
            let list = |rows: &[Vec<i32>]| {
                let mut off = vec![0i32];
                rows.iter().for_each(|r| off.push(off.last().unwrap() + r.len() as i32));
                (Ints(off), Ints(rows.concat()))
            };
            let ((off, face), (side_off, side)) = (list(&rows), list(&sides));
            let own = Ints(vec![1; 2 * faces.len()]);
            let outer = outer_of.len();
            let mut reals = |n: usize, low: f64, none: f64| Reals((0..n).map(|_| if c.next() < none { 0.0 } else { low + (1.0 - low) * c.next() }).collect());
            // Diagonals of either sign, of none, and of less than the faces' sum.
            for (low, none, scale) in [(0.0, 0.0, 9.0), (-1.0, 0.1, 9.0), (0.0, 0.05, 2.0)] {
                let Reals(d) = reals(cells, low, none) else { unreachable!() };
                try_it("cmgGather", "krylov", vec![
                    coef.clone(), pa.clone(), Reals(d.iter().map(|d| scale * d).collect()), reals(faces.len(), -1.0, 0.0), reals(outer, -0.5, 0.3),
                    Ints((0..cells as i32).rev().collect()), Ints(face_of.clone()), Ints(outer_of.clone()), l.clone(), m.clone(), pool.clone(), Real(1e-6), Int(cells as i32),
                ], count(cells));
            }
            // Faces of the mixed kind alone, and with those that have a branch of their own among them.
            for apart in [0.0, 0.02, 0.5] {
                let mut d = Chance(11);
                let mut kinds = |own: &[i32]| Ints((0..outer).map(|_| if d.next() < apart { own[(d.next() * own.len() as f64) as usize] } else { [0, 1, 2, 3, 5, 9, 41, 50][(d.next() * 8.0) as usize] }).collect());
                let (of_scalar, of_vector) = (kinds(&[4, 7]), kinds(&[4, 6, 7, 37]));
                let mut e = Chance(12);
                let inner = Ints((0..outer).map(|_| (e.next() * cells as f64) as i32).collect());
                let beside = Ints((0..outer).map(|_| (e.next() * (cells + 1) as f64) as i32 - 1).collect());
                let (delta, weight) = (reals(outer, 0.5, 0.1), reals(outer, 0.0, 0.1));
                try_it("fldCorrectBcScalar", "field", vec![
                    reals(outer, -1.0, 0.0), pa.clone(), reals(outer, 0.0, 0.3), reals(outer, -1.0, 0.2), reals(outer, -1.0, 0.2), of_scalar, inner.clone(),
                    delta.clone(), beside.clone(), weight.clone(), reals(outer, -1.0, 0.0), Int(outer as i32),
                ], count(outer));
                try_it("fldCorrectBcVector", "field", vec![
                    reals(3 * outer, -1.0, 0.0), reals(3 * cells, -1.0, 0.0), reals(outer, 0.0, 0.3), reals(3 * outer, -1.0, 0.2), reals(3 * outer, -1.0, 0.2), reals(12 * outer, -1.0, 0.0),
                    of_vector, inner, delta, reals(3 * outer, -1.0, 0.1), beside, weight, Int(outer as i32),
                ], count(outer));
            }
            for none in [0.0, 0.3, 1.0] {
                try_it("fvReconstruct", "fv", vec![
                    reals(3 * cells, 0.0, 0.0), reals(faces.len(), -1.0, 0.0), reals(outer, -1.0, 0.0), reals(3 * faces.len(), -1.0, 0.1), reals(faces.len(), 0.1, none),
                    reals(3 * outer, -1.0, 0.1), reals(outer, 0.1, none), off.clone(), face.clone(), own.clone(), side_off.clone(), side.clone(), Int(cells as i32),
                ], count(cells));
            }
        }
        println!("{held} comparisons");
        wrong.sort();
        assert!(wrong.is_empty(), "OTHER BITS: {wrong:#?}");
        // None of the shim's twins is left out.
        for t in include_str!("wholes.rs").split("const TWINS").nth(1).unwrap().split("];").next().unwrap().split('"').skip(1).step_by(2).filter(|t| !t.ends_with(".h")) {
            assert!(include_str!("kernels.rs").contains(&format!("\"{t}\"")), "{t} is held against nothing");
        }
    }
    unsafe extern "C" fn noop(_: *const *const c_void, _: *const u32, _: *const u32, _: u32, _: u32) {}
}
