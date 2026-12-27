// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.

//! Where a loop of this library is, told to whoever watches (`SPEC-LIT` 31.5).
//!
//! `ofgpu-cht`'s loops are in the library and its lines on stderr are the
//! program's. A loop tells what it counts, on the thread it runs on; nobody
//! watching, it costs a look at one empty slot. Only numbers the host holds
//! are told: no launch, no read, no wait.
//!
//! Provenance: ORIGINAL. No GPL-licensed source was consulted.

use std::cell::RefCell;

/// Where a run is, as far as it knows.
#[derive(Debug, Clone, PartialEq)]
pub struct At {
    /// What is counted: `steps`, `iterations`.
    pub unit: &'static str,
    pub done: u64,
    pub of: Option<u64>,
    /// The time reached and the time to reach, s.
    pub time: Option<(f64, f64)>,
    /// Which part of the run this loop is, where it has several.
    pub part: Option<String>,
}

impl At {
    /// The iterations of a loop without a time.
    pub fn iterations(done: u64, of: u64) -> Self {
        Self { unit: "iterations", done, of: Some(of), time: None, part: None }
    }

    /// Time steps; `of` where their number is known beforehand.
    pub fn steps(done: u64, of: Option<u64>, t: f64, end: f64) -> Self {
        Self { unit: "steps", done, of, time: Some((t, end)), part: None }
    }
}

type Watcher = Box<dyn FnMut(At)>;

thread_local! {
    static WATCHER: RefCell<Option<Watcher>> = const { RefCell::new(None) };
    static PART: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Hand what this thread's loops tell to `watcher`, until [`unwatch`].
pub fn watch(watcher: Watcher) {
    WATCHER.with(|w| *w.borrow_mut() = Some(watcher));
}

pub fn unwatch() {
    WATCHER.with(|w| *w.borrow_mut() = None);
}

/// What the loops that follow are part of: a region, one solve of several.
pub fn part(name: Option<&str>) {
    PART.with(|p| *p.borrow_mut() = name.map(String::from));
}

pub fn part_now() -> Option<String> {
    PART.with(|p| p.borrow().clone())
}

/// A loop is at `at`.
pub fn tell(at: At) {
    WATCHER.with(|w| {
        if let Some(watcher) = w.borrow_mut().as_mut() {
            watcher(At { part: part_now(), ..at });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    #[test]
    fn a_loop_tells_whoever_watches() {
        tell(At::iterations(1, 9));
        let heard = Rc::new(RefCell::new(Vec::new()));
        let to = heard.clone();
        watch(Box::new(move |at| to.borrow_mut().push(at)));
        tell(At::iterations(2, 9));
        part(Some("die"));
        tell(At::steps(3, Some(4), 0.3, 0.4));
        part(None);
        unwatch();
        tell(At::iterations(5, 9));
        let die = At { part: Some("die".into()), ..At::steps(3, Some(4), 0.3, 0.4) };
        assert_eq!(*heard.borrow(), [At::iterations(2, 9), die]);
    }
}
