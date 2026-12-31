// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! `OFGPU_CPU_CHECK=1`, for tests: a kernel that has a second form (shim/whole.h,
//! shim/cmg_twins.h, shim/twins.h) runs every launch twice, first by its common source and then,
//! from the same memory, by that form. The program ends with the kernel's name
//! where a byte of the device's memory differs.
//!
//! For a program that calls from one thread. Launches wait for each other, but
//! copies, allocations and frees of another thread do not: what it writes between
//! the two runs looks like a difference, and what it frees ends the program. So
//! tests need `--test-threads=1`.

use std::sync::OnceLock;

pub fn asked() -> bool {
    static IT: OnceLock<bool> = OnceLock::new();
    *IT.get_or_init(|| std::env::var_os("OFGPU_CPU_CHECK").is_some())
}

/// All memory a kernel may write: where, and what is there.
struct Kept(Vec<(*mut u8, Vec<u8>)>);

impl Kept {
    /// # Safety
    /// `more` is alive, and nothing runs.
    unsafe fn of(more: &[(*mut u8, usize)]) -> Self {
        let keep = |(at, n): (*mut u8, usize)| (at, std::slice::from_raw_parts(at, n).to_vec());
        Self(crate::allocations().into_iter().chain(more.iter().copied()).map(keep).collect())
    }
}

/// # Safety
/// As `Kept::of`; `plain` and `other` are one launch.
pub unsafe fn both(name: &str, more: &[(*mut u8, usize)], plain: &dyn Fn(), other: &dyn Fn()) {
    let before = Kept::of(more);
    plain();
    let want = Kept::of(more);
    for (at, bytes) in &before.0 {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), *at, bytes.len());
    }
    other();
    for ((at, want), (_, was)) in want.0.iter().zip(&before.0) {
        let has = std::slice::from_raw_parts(*at, want.len());
        if has != &want[..] {
            let k = (0..want.len()).find(|k| has[*k] != want[*k]).unwrap();
            let count = (0..want.len()).filter(|k| has[*k] != want[*k]).count();
            let written = (0..want.len()).filter(|k| was[*k] != want[*k]).count();
            eprintln!("the processor's engine: {name} has OTHER BITS than its source, {count} bytes of {} from {k} on, where the source changes {written}", want.len());
            std::process::exit(101);
        }
    }
}
