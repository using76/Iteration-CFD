// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The team of threads. A launch gives every thread its own run of blocks, the
//! same from launch to launch, so that it finds them in its own cache; who is
//! through takes from the others. The caller works too, and a thread that never
//! came - another program had its core - is not waited for: only blocks that
//! were taken are.
//!
//! Which thread does a block never shows in a result: blocks write places of
//! their own, or whole numbers added atomically.

use std::hint::spin_loop;
use std::sync::atomic::{fence, AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, OnceLock};
use std::thread::Thread;
use std::time::{Duration, Instant};

use crate::cores::{stay_near, Cores};

/// How long a thread without work watches for the next launch before it sleeps.
/// The launches of a step follow each other within microseconds.
const WATCH: Duration = Duration::from_micros(200);
/// The least work worth waking one more thread for, ns.
pub const WORTH: f64 = 3000.0;

type Work<'a> = &'a (dyn Fn(u32, u32) + Sync);
struct Job<'a>(Work<'a>);

/// Blocks still to be taken from one thread's part: 24 bits of the launch's
/// number, 20 of the first and 20 of the last. A claim is one exchange of the
/// whole word, so it cannot fall into another launch.
const FIELD: u32 = 20;
pub const MOST_BLOCKS: u32 = (1 << FIELD) - 1;
fn part(launch: u64, first: u32, last: u32) -> u64 {
    launch << (2 * FIELD) | u64::from(first) << FIELD | u64::from(last)
}

#[repr(align(128))]
struct Seat {
    part: AtomicU64,
    asleep: AtomicBool,
    thread: OnceLock<Thread>,
}

#[repr(align(128))]
struct Line<T>(T);

struct Shared {
    seats: Vec<Seat>,
    launch: Line<AtomicU64>,
    job: AtomicPtr<Job<'static>>,
    /// Blocks a claim takes at most.
    chunk: AtomicU32,
    /// Blocks not yet done.
    left: Line<AtomicU32>,
}

pub struct Team {
    shared: Arc<Shared>,
    near: Vec<u32>,
}

impl Shared {
    /// Takes blocks of launch `n` from seat `s` and does them; false when none are left.
    fn take(&self, n: u64, s: usize) -> bool {
        let seat = &self.seats[s].part;
        let mut was = seat.load(Acquire);
        loop {
            let (first, last) = ((was >> FIELD) as u32 & MOST_BLOCKS, was as u32 & MOST_BLOCKS);
            if was >> (2 * FIELD) != n & 0xff_ffff || first >= last {
                return false;
            }
            // A quarter of what is left, and no more than a sixteenth of a part: who
            // is held up holds up little, and a list with all its work at its
            // beginning (continueSurface) is shared all the same. A number from
            // another launch does no harm here.
            let to = first + (last - first).div_ceil(4).min(self.chunk.load(Relaxed).max(1));
            let job = self.job.load(Acquire);
            match seat.compare_exchange_weak(was, part(n & 0xff_ffff, to, last), AcqRel, Acquire) {
                Ok(_) => {
                    // SAFETY: the launch waits until these blocks are done, so its job lives.
                    unsafe { ((*job).0)(first, to) };
                    self.left.0.fetch_sub(to - first, Release);
                    return true;
                }
                Err(now) => was = now,
            }
        }
    }
    fn work(&self, n: u64, me: usize) {
        while self.take(n, me) {}
        let all = self.seats.len();
        for o in 1..all {
            while self.take(n, (me + o) % all) {}
        }
    }
}

impl Team {
    /// `threads` of them, the caller's among them.
    pub fn new(threads: usize, cores: &Cores) -> Self {
        let seat = |_| Seat { part: AtomicU64::new(0), asleep: AtomicBool::new(false), thread: OnceLock::new() };
        let shared = Arc::new(Shared {
            seats: (0..threads.max(1)).map(seat).collect(),
            launch: Line(AtomicU64::new(0)),
            job: AtomicPtr::new(std::ptr::null_mut()),
            chunk: AtomicU32::new(1),
            left: Line(AtomicU32::new(0)),
        });
        let near = cores.preferred(threads);
        for me in 1..threads {
            let (s, near) = (shared.clone(), near.clone());
            let t = std::thread::Builder::new().name(format!("ofgpu-cpu {me}")).spawn(move || {
                stay_near(&near);
                member(&s, me);
            });
            let t = t.expect("the system gives no more threads");
            shared.seats[me].thread.set(t.thread().clone()).expect("set once");
        }
        Self { shared, near }
    }

    pub fn threads(&self) -> usize {
        self.shared.seats.len()
    }

    /// The caller's place, beside the team.
    pub fn join_here(&self) {
        stay_near(&self.near);
    }

    /// `work(first, last)` over all of `blocks`, by at most `most` threads. One
    /// caller at a time.
    pub fn run(&self, blocks: u32, most: usize, work: Work) {
        assert!(blocks <= MOST_BLOCKS, "{blocks} blocks in one launch");
        let s = &*self.shared;
        let most = most.min(s.seats.len()).min(blocks as usize);
        if most < 2 {
            return work(0, blocks);
        }
        let n = s.launch.0.load(Relaxed) + 1;
        let job = Job(work);
        // The job before the parts: who takes a part finds it.
        s.job.store((&raw const job).cast_mut().cast(), Release);
        s.left.0.store(blocks, Relaxed);
        s.chunk.store(blocks / (16 * most as u32), Relaxed);
        for (m, seat) in s.seats.iter().enumerate() {
            let at = |m: usize| (blocks as usize * m.min(most) / most) as u32;
            seat.part.store(part(n & 0xff_ffff, at(m), at(m + 1)), Release);
        }
        s.launch.0.store(n, Release);
        fence(SeqCst); // against `member`, which says it sleeps and then looks once more
        for seat in &s.seats[1..most] {
            if seat.asleep.load(Relaxed) && seat.asleep.swap(false, AcqRel) {
                seat.thread.get().expect("a member has a thread").unpark();
            }
        }
        s.work(n, 0);
        let mut looks = 0u32;
        while s.left.0.load(Acquire) > 0 {
            looks += 1;
            // Who has the last blocks may be waiting for this very core.
            if looks % 4096 == 0 { std::thread::yield_now() } else { spin_loop() }
        }
    }
}

fn member(s: &Shared, me: usize) {
    let mut seen = 0;
    loop {
        let mut since = None;
        let mut looks = 0u32;
        let n = loop {
            let n = s.launch.0.load(Acquire);
            if n != seen {
                break n;
            }
            spin_loop();
            looks += 1;
            if looks % 64 == 0 && since.get_or_insert_with(Instant::now).elapsed() > WATCH {
                let seat = &s.seats[me];
                seat.asleep.store(true, Relaxed);
                fence(SeqCst);
                if s.launch.0.load(Relaxed) == seen {
                    std::thread::park();
                }
                seat.asleep.store(false, Relaxed);
                since = None;
            }
        };
        seen = n;
        s.work(n, me);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_block_is_done_once() {
        for threads in [1, 2, 3, 8] {
            let team = Team::new(threads, &Cores::read());
            for blocks in [0u32, 1, 2, 7, 64, 1000] {
                for round in 0..200 {
                    let done: Vec<AtomicU32> = (0..blocks).map(|_| AtomicU32::new(0)).collect();
                    team.run(blocks, if round % 3 == 0 { 2 } else { 64 }, &|a, b| {
                        for m in a..b {
                            done[m as usize].fetch_add(1, Relaxed);
                        }
                    });
                    assert!(done.iter().all(|d| d.load(Relaxed) == 1), "{threads} threads, {blocks} blocks");
                }
            }
        }
    }

    /// From the launch until each of the others is at its first block, while they
    /// watch and after they slept. Printed, not judged: the machine has other work.
    #[test]
    fn how_long_a_thread_takes_to_come() {
        for (threads, pause) in [(4, 0), (8, 0), (8, 2000)] {
            let team = Team::new(threads, &Cores::read());
            let mut v: Vec<u64> = (0..500).flat_map(|_| {
                std::thread::sleep(Duration::from_micros(pause));
                let came: Vec<AtomicU64> = (0..threads).map(|_| AtomicU64::new(0)).collect();
                let t = Instant::now();
                team.run(threads as u32, threads, &|a, _| {
                    // its own block, not one taken from another
                    if std::thread::current().name() == Some(&format!("ofgpu-cpu {a}")) {
                        came[a as usize].store(t.elapsed().as_nanos() as u64, Relaxed);
                    }
                    let own = Instant::now();
                    while own.elapsed() < Duration::from_micros(20) {}
                });
                came.into_iter().map(AtomicU64::into_inner).filter(|c| *c > 0).collect::<Vec<_>>()
            }).collect();
            v.sort_unstable();
            if v.is_empty() {
                println!("{threads} threads: none of the others came in time");
                continue;
            }
            let after = if pause > 0 { "asleep" } else { "watching" };
            println!("{threads} threads, {after}: {} ns in the median, {} at 90 %, {} comings", v[v.len() / 2], v[v.len() * 9 / 10], v.len());
        }
    }
}
