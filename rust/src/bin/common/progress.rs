// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.

//! The line on stderr that says where a run is (`SPEC-LIT` 31.5).
//!
//! ```text
//! progress: 1200 of 4000 steps, t = 0.6 of 2 s
//! ```
//!
//! Everything in it is a number the host's loop holds anyway: a line waits for
//! nothing, reads nothing from the card and is no part of a captured graph.
//!
//! Provenance: ORIGINAL. No GPL-licensed source was consulted.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

use ofgpu::progress::At;

use super::g;

/// Seconds of the clock between two lines, and before the first.
const EVERY: f64 = 2.0;

/// The line itself, each part left out where it is not known.
pub fn line(at: &At) -> String {
    let mut s = format!("progress: {}", at.done);
    if let Some(n) = at.of {
        s += &format!(" of {n}");
    }
    s += &format!(" {}", at.unit);
    if let Some((t, end)) = at.time {
        s += &format!(", t = {} of {} s", g(t), g(end));
    }
    if let Some(part) = &at.part {
        s += &format!(", {part}");
    }
    s
}

/// Which lines are due, by a clock that is handed in.
#[derive(Debug, Default)]
struct Due {
    /// When the last line was printed, and what it said.
    last: Option<(f64, At)>,
    /// What the run said last, printed or not.
    now: Option<At>,
}

impl Due {
    fn at(&mut self, clock: f64, at: At) -> Option<At> {
        self.now = Some(at.clone());
        if clock < self.last.as_ref().map_or(0.0, |(then, _)| *then) + EVERY {
            return None;
        }
        self.last = Some((clock, at.clone()));
        Some(at)
    }

    /// The end, if the run has printed a line and moved on since.
    fn end(&self) -> Option<At> {
        let (_, last) = self.last.as_ref()?;
        self.now.clone().filter(|now| now != last)
    }
}

/// The progress lines of one loop, from the moment it is made.
pub struct Progress {
    clock: Instant,
    due: Due,
}

impl Progress {
    pub fn start() -> Self {
        Self { clock: Instant::now(), due: Due::default() }
    }

    /// The run is at `at`: a line, if the last is two seconds old.
    pub fn at(&mut self, at: At) {
        let at = At { part: at.part.or_else(ofgpu::progress::part_now), ..at };
        if let Some(at) = self.due.at(self.clock.elapsed().as_secs_f64(), at) {
            eprintln!("{}", line(&at));
        }
    }

    /// The loop is over: where it ended, if it printed anything before.
    pub fn end(self) {
        if let Some(at) = self.due.end() {
            eprintln!("{}", line(&at));
        }
    }
}

/// `run` with a line for what the library's loops tell of themselves.
pub fn of_library<T>(run: impl FnOnce() -> ofgpu::Result<T>) -> ofgpu::Result<T> {
    let lines = Rc::new(RefCell::new(Progress::start()));
    let to = lines.clone();
    ofgpu::progress::watch(Box::new(move |at| to.borrow_mut().at(at)));
    let out = run();
    ofgpu::progress::unwatch();
    if let (Ok(_), Ok(lines)) = (&out, Rc::try_unwrap(lines)) {
        lines.into_inner().end();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// OUT-01: by a made clock, the first line after 2 s, then one in 2 s, and
    /// one at the end; a loop of less than 2 s prints nothing.
    #[test]
    fn a_line_in_two_seconds_and_one_at_the_end() {
        let at = |k: u64| At::steps(k, Some(100), k as f64 * 0.1, 10.0);
        let mut due = Due::default();
        // Ten steps a second for ten seconds.
        let printed: Vec<u64> = (1..=100).filter_map(|k| due.at(k as f64 * 0.1, at(k))).map(|a| a.done).collect();
        assert_eq!(printed, [20, 40, 60, 80, 100]);
        assert_eq!(due.end(), None, "the last line already said where it ended");

        let mut due = Due::default();
        let printed: Vec<u64> = (1..=5).filter_map(|k| due.at(k as f64 * 1.5, at(k))).map(|a| a.done).collect();
        assert_eq!(printed, [2, 4]);
        assert_eq!(due.end(), Some(at(5)));

        let mut due = Due::default();
        assert!((1..=19).all(|k| due.at(k as f64 * 0.1, at(k)).is_none()));
        assert_eq!(due.end(), None, "nothing was printed");
        assert_eq!(Due::default().end(), None);
    }

    /// Each part is left out where it is not known.
    #[test]
    fn the_line_says_what_is_known() {
        let text = |a: At| line(&a);
        assert_eq!(text(At::steps(1200, Some(4000), 0.6, 2.0)), "progress: 1200 of 4000 steps, t = 0.6 of 2 s");
        assert_eq!(text(At::steps(37, None, 1.25e-4, 0.5)), "progress: 37 steps, t = 0.000125 of 0.5 s");
        assert_eq!(text(At::iterations(3, 50)), "progress: 3 of 50 iterations");
        assert_eq!(text(At { unit: "steps", done: 3, of: None, time: None, part: None }), "progress: 3 steps");
        assert_eq!(
            text(At { part: Some("region die".into()), ..At::iterations(3, 50) }),
            "progress: 3 of 50 iterations, region die"
        );
    }
}
