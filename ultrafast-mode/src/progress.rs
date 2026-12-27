// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The line on stderr that says where a run is, as every program of `rust/`
//! prints it (`rust/SPEC-LIT.md` 31.5):
//!
//! ```text
//! progress: 1200 steps, t = 0.6 of 2 s, the fast solver
//! ```
//!
//! The first after 2 s, then one in 2 s at most, from numbers the host has
//! anyway. How many steps there will be is not known beforehand.

use std::cell::RefCell;
use std::time::Instant;

const EVERY: f64 = 2.0;

/// Steps done, the time they reached and the time to reach, s.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct At {
    pub steps: i64,
    pub t: f64,
    pub end: f64,
}

/// Six digits, as the other programs print them.
fn g(v: f64) -> String {
    format!("{v:.5e}").parse::<f64>().unwrap_or(v).to_string()
}

pub fn line(at: &At, part: Option<&str>) -> String {
    let part = part.map_or(String::new(), |p| format!(", {p}"));
    format!("progress: {} steps, t = {} of {} s{part}", at.steps, g(at.t), g(at.end))
}

/// Whether a program meant this line of its stderr for a bar: the form above,
/// where the total, the time and the part may each be there or not.
pub fn is_line(l: &str) -> bool {
    let number = |s: &str| s.bytes().take_while(u8::is_ascii_digit).count();
    let Some(l) = l.strip_prefix("progress: ") else { return false };
    let (n, l) = (number(l), &l[number(l)..]);
    let l = match l.strip_prefix(" of ") {
        Some(l) if number(l) > 0 => &l[number(l)..],
        Some(_) => return false,
        None => l,
    };
    let rest = [" steps", " iterations"].iter().find_map(|u| l.strip_prefix(u));
    n > 0 && rest.is_some_and(|r| r.is_empty() || r.strip_prefix(", ").is_some_and(|p| !p.trim().is_empty() && !p.starts_with(' ')))
}

/// Which lines are due, by a clock that is handed in, s.
#[derive(Debug)]
pub struct Due<T> {
    printed: Option<f64>,
    /// What came last and was not printed.
    held: Option<T>,
}

impl<T> Due<T> {
    /// Nothing before 2 s of the clock.
    pub fn new() -> Self {
        Self { printed: None, held: None }
    }
    /// `None` takes back what was not printed.
    pub fn take(&mut self, what: impl Into<Option<T>>) {
        self.held = what.into();
    }
    /// What is to be printed now.
    pub fn now(&mut self, clock: f64) -> Option<T> {
        if clock < self.printed.unwrap_or(0.0) + EVERY || self.held.is_none() {
            return None;
        }
        self.printed = Some(clock);
        self.held.take()
    }
    /// The end, if a line was printed and something came since.
    pub fn end(self) -> Option<T> {
        self.printed.and(self.held)
    }
}

impl<T> Default for Due<T> {
    fn default() -> Self {
        Self::new()
    }
}

thread_local! {
    static PART: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// What `run` does is this part of the whole; a part of it stands after it.
pub fn within<R>(name: &str, run: impl FnOnce() -> R) -> R {
    PART.with(|p| p.borrow_mut().push(name.to_string()));
    let r = run();
    PART.with(|p| p.borrow_mut().pop());
    r
}
pub fn part() -> Option<String> {
    PART.with(|p| Some(p.borrow().join(", ")).filter(|p| !p.is_empty()))
}

/// The progress lines of one loop, from the moment it is made.
pub struct Progress {
    clock: Instant,
    due: Due<At>,
}

impl Progress {
    pub fn start() -> Self {
        Self { clock: Instant::now(), due: Due::new() }
    }
    pub fn at(&mut self, at: At) {
        self.due.take(at);
        if let Some(at) = self.due.now(self.clock.elapsed().as_secs_f64()) {
            eprintln!("{}", line(&at, part().as_deref()));
        }
    }
    /// The loop went through: where it ended, if it printed anything before.
    pub fn end(self) {
        if let Some(at) = self.due.end() {
            eprintln!("{}", line(&at, part().as_deref()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_in_two_seconds_and_one_at_the_end() {
        // ten steps a second
        let told = |n: i64| {
            let (mut due, mut out) = (Due::new(), Vec::new());
            for k in 1..=n {
                due.take(k);
                out.extend(due.now(k as f64 * 0.1));
            }
            (out, due.end())
        };
        assert_eq!(told(100), (vec![20, 40, 60, 80, 100], None));
        assert_eq!(told(45), (vec![20, 40], Some(45)));
        assert_eq!(told(19), (vec![], None), "a loop of less than 2 s prints nothing");
        // what came between two lines is told when its time comes, once
        let mut due = Due::new();
        due.take("a");
        assert_eq!((due.now(2.0), due.now(5.0)), (Some("a"), None));
        due.take("b");
        due.take("c");
        assert_eq!((due.now(6.9), due.now(7.0), due.end()), (Some("c"), None, None));
    }

    #[test]
    fn the_line_and_what_is_none() {
        let at = |steps, t, end| At { steps, t, end };
        assert_eq!(line(&at(1200, 0.6, 2.0), None), "progress: 1200 steps, t = 0.6 of 2 s");
        assert_eq!(line(&at(37, 1.25e-4, 0.5), Some("run 3 of 12")), "progress: 37 steps, t = 0.000125 of 0.5 s, run 3 of 12");
        assert_eq!(line(&at(9, 1.234_567_8, 1_234.567_8), None), "progress: 9 steps, t = 1.23457 of 1234.57 s");
        let nested = within("check 1 of 2", || within("the fast solver", part));
        assert_eq!((nested.as_deref(), part()), (Some("check 1 of 2, the fast solver"), None));
        for l in ["progress: 5 steps", "progress: 5 of 20 iterations", "progress: 5 of 20 steps, t = 1 of 4 s, a wall, inside", "progress: 9 iterations, region die"] {
            assert!(is_line(l), "{l}");
        }
        for l in ["", "progress: half way", "progress: made", "progress: 5 of 20 steps done", "progress: 5 of steps", "progress: 5 of 20", "progress:  steps", "progress: 5 steps, ", " progress: 5 steps", "ofgpu-vof: progress: 5 steps"] {
            assert!(!is_line(l), "{l}");
        }
    }
}
