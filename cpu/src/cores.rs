// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The processor's cores: which share a last-level cache, which are the fast
//! ones, and how a thread is asked to stay near the others. Only asked: a
//! thread that is nailed to a core waits there while another program has it.

/// A logical processor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cpu {
    /// What the system calls it.
    id: u32,
    core: u32,
    cache: u32,
    /// The higher the faster; one value on a chip of one kind of cores.
    class: u32,
}

/// Cores for the team: how many there are, and of a count that fits, which
/// logical processors to prefer.
pub struct Cores {
    cpus: Vec<Cpu>,
    /// The cache that the calling thread is at.
    here: u32,
}

impl Cores {
    pub fn read() -> Self {
        let mut cpus = system::cpus();
        // The fast ones alone, where there are two kinds.
        let fast = cpus.iter().map(|c| c.class).max().unwrap_or(0);
        cpus.retain(|c| c.class == fast);
        let at = system::current();
        let here = cpus.iter().find(|c| Some(c.id) == at).or(cpus.first()).map_or(0, |c| c.cache);
        Self { cpus, here }
    }

    fn count(&self, of: impl Fn(&Cpu) -> bool) -> usize {
        let mut v: Vec<(u32, u32)> = self.cpus.iter().filter(|c| of(c)).map(|c| (c.cache, c.core)).collect();
        v.sort_unstable();
        v.dedup();
        v.len()
    }

    /// Physical cores, the fast ones of a hybrid chip.
    pub fn physical(&self) -> usize {
        match self.count(|_| true) {
            0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
            n => n,
        }
    }

    /// The logical processors that `threads` threads are to prefer: those of one
    /// last-level cache if its cores suffice; else none in particular.
    pub fn preferred(&self, threads: usize) -> Vec<u32> {
        let mut caches: Vec<u32> = self.cpus.iter().map(|c| c.cache).collect();
        caches.sort_unstable();
        caches.dedup();
        caches.sort_by_key(|c| *c != self.here);
        if caches.len() < 2 {
            return Vec::new();
        }
        let fits = caches.into_iter().find(|k| self.count(|c| c.cache == *k) >= threads);
        fits.map_or(Vec::new(), |k| self.cpus.iter().filter(|c| c.cache == k).map(|c| c.id).collect())
    }
}

/// The machine's memory, free and in all, bytes; zeros where the system does not say.
pub fn memory() -> (usize, usize) {
    system::memory()
}

/// Asks the system to run this thread on one of `cpus` when it can.
pub fn stay_near(cpus: &[u32]) {
    if !cpus.is_empty() {
        system::prefer(cpus);
    }
}

/// Windows: "CPU sets" (processthreadsapi.h), which say all of this and are a
/// preference, not an affinity mask.
#[cfg(windows)]
mod system {
    use super::Cpu;
    use std::ffi::c_void;

    /// SYSTEM_CPU_SET_INFORMATION of winnt.h, its one kind.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Set {
        size: u32,
        kind: u32,
        id: u32,
        group: u16,
        logical: u8,
        core: u8,
        cache: u8,
        node: u8,
        class: u8,
        flags: u8,
        scheduling: u32,
        tag: u64,
    }
    /// MEMORYSTATUSEX of sysinfoapi.h.
    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatus {
        size: u32,
        load: u32,
        total: u64,
        free: u64,
        _of_page_files: [u64; 5],
    }
    pub fn memory() -> (usize, usize) {
        let mut m = MemoryStatus { size: size_of::<MemoryStatus>() as u32, ..Default::default() };
        // SAFETY: the struct with its size, as the call asks.
        if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 { (0, 0) } else { (m.free as usize, m.total as usize) }
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetSystemCpuSetInformation(to: *mut c_void, len: u32, needs: *mut u32, process: *mut c_void, flags: u32) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn GetCurrentThread() -> *mut c_void;
        fn GetCurrentProcessorNumber() -> u32;
        fn GlobalMemoryStatusEx(to: *mut MemoryStatus) -> i32;
        fn SetThreadSelectedCpuSets(thread: *mut c_void, ids: *const u32, count: u32) -> i32;
    }

    fn sets() -> Vec<Set> {
        let mut bytes = 0u32;
        // SAFETY: the first call asks for the size alone, the second fills what was asked for.
        unsafe {
            GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0);
            let mut room = vec![0u64; (bytes as usize).div_ceil(8)];
            if bytes == 0 || GetSystemCpuSetInformation(room.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) == 0 {
                return Vec::new();
            }
            let (mut at, mut out) = (0usize, Vec::new());
            while at + size_of::<Set>() <= bytes as usize {
                let s = std::ptr::read_unaligned(room.as_ptr().cast::<u8>().add(at).cast::<Set>());
                if s.size == 0 {
                    break;
                }
                if s.kind == 0 {
                    out.push(s);
                }
                at += s.size as usize;
            }
            out
        }
    }

    pub fn cpus() -> Vec<Cpu> {
        // Cores and caches are numbered anew in each group of processors.
        sets().iter().map(|s| {
            let group = u32::from(s.group) << 8;
            Cpu { id: s.id, core: group | u32::from(s.core), cache: group | u32::from(s.cache), class: s.class.into() }
        }).collect()
    }
    pub fn current() -> Option<u32> {
        // SAFETY: takes nothing.
        let n = unsafe { GetCurrentProcessorNumber() };
        sets().iter().find(|s| s.group == 0 && u32::from(s.logical) == n).map(|s| s.id)
    }
    pub fn prefer(ids: &[u32]) {
        // SAFETY: the list lives through the call; a refusal changes nothing.
        unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), ids.as_ptr(), ids.len() as u32) };
    }
}

/// Elsewhere what Linux says in /sys. It has no preference that is not a mask,
/// so threads are left to the system there. Not tried on a machine yet.
#[cfg(not(windows))]
mod system {
    use super::Cpu;

    pub fn cpus() -> Vec<Cpu> {
        let read = |n: u32, what: &str| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{n}/{what}")).ok();
        let first = |s: String| s.split([',', '-']).next().and_then(|v| v.trim().parse::<u32>().ok());
        (0..4096)
            .map_while(|n| {
                let core = read(n, "topology/thread_siblings_list").and_then(first)?;
                let cache = read(n, "cache/index3/shared_cpu_list").and_then(first).unwrap_or(0);
                let class = read(n, "cpu_capacity").and_then(first).unwrap_or(0);
                Some(Cpu { id: n, core, cache, class })
            })
            .collect()
    }
    pub fn memory() -> (usize, usize) {
        let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let of = |what: &str| text.lines().find_map(|l| l.strip_prefix(what)?.split_whitespace().next()?.parse::<usize>().ok()).unwrap_or(0) * 1024;
        (of("MemAvailable:"), of("MemTotal:"))
    }
    pub fn current() -> Option<u32> {
        None
    }
    pub fn prefer(_: &[u32]) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chip(cores: u32, a_cache: u32, class: impl Fn(u32) -> u32) -> Vec<Cpu> {
        (0..2 * cores).map(|n| Cpu { id: 100 + n, core: n / 2, cache: n / 2 / a_cache, class: class(n / 2) }).collect()
    }

    #[test]
    fn threads_that_fit_one_cache_stay_at_it() {
        let c = Cores { cpus: chip(16, 8, |_| 0), here: 1 };
        assert_eq!(c.physical(), 16);
        assert_eq!(c.preferred(8), (116..132).collect::<Vec<u32>>());
        assert!(c.preferred(9).is_empty());
        let one = Cores { cpus: chip(8, 8, |_| 0), here: 0 };
        assert!(one.preferred(4).is_empty(), "one cache: nothing to prefer");
    }

    #[test]
    fn this_machine_has_cores() {
        let c = Cores::read();
        println!("{} physical cores; {} logical processors, preferred by 4 threads: {:?}", c.physical(), c.cpus.len(), c.preferred(4));
        assert!(c.physical() >= 1);
    }
}
