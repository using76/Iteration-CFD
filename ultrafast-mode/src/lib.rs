// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! `ofgpu-ultrafast`: the two-phase tank of `ofgpu-vof`, on a uniform
//! Cartesian mesh, with every step on the GPU. The method is in THEORY.md.

pub mod abi;
pub mod boiling;
pub mod case;
pub mod compare;
pub mod device;
pub mod gas;
pub mod gpu;
pub mod history;
pub mod loads;
pub mod map;
pub mod motion;
pub mod output;
pub mod program;
pub mod progress;
// House code, kept as it is in rust/.
#[allow(clippy::if_same_then_else)]
pub mod regex;
pub mod report;
pub mod saturation;
pub mod sea;
pub mod solver;
pub mod tank;
pub mod verify;
pub mod wall;

/// Raised when an unchanged case gives other results; THEORY.md 6.5 says what
/// each number stands for.
pub const NUMERICS: u32 = 15;

/// Which program made a result: its name, its version, its numerics.
pub fn program_name() -> String {
    // Kernels built with OFGPU_SAME_MATH are for a comparison, not for results.
    let same = if env!("OFGPU_SAME_MATH_BUILD") == "1" { ", the library functions of cpu/shim: for tests" } else { "" };
    format!("{} {} numerics {NUMERICS}{same}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"))
}

/// One line for the user; nothing here is recovered from by its kind.
#[derive(Debug, Clone, PartialEq)]
pub struct Error(pub String);
pub type Result<T> = std::result::Result<T, Error>;

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

pub fn fail<T>(why: impl Into<String>) -> Result<T> {
    Err(Error(why.into()))
}
