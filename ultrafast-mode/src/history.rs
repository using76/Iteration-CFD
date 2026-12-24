// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! `tankHistory.csv`, with `ofgpu-vof`'s header and meanings (rust/SPEC-LIT.md
//! 20.14): the initial state, then one row per flow step.

use std::io::Write;
use std::path::Path;

use crate::abi::Row;
use crate::case::Case;
use crate::{Error, Result};

pub const HEADER: &str = "t,tx,ty,tz,rx,ry,rz,geffx,geffy,geffz,liquidVolume,cx,cy,cz,interfaceArea";

/// A device row in the file's units: t s; m and degrees; m/s^2; m^3; m; m^2.
pub fn columns(case: &Case, r: &Row) -> [f64; 15] {
    let h = case.spacing();
    let cell = h[0] * h[1] * h[2];
    let dims = if case.two_d() { 2 } else { 3 };
    // The device measures the gradient in units of the f32 spacing.
    let hmin = f64::from(h[..dims].iter().fold(f64::INFINITY, |m, v| m.min(*v)) as f32);
    let mut v = [0.0; 15];
    v.copy_from_slice(&r.v[..15]);
    for a in &mut v[4..7] {
        *a = a.to_degrees();
    }
    v[10] *= cell;
    for d in 0..3 {
        v[11 + d] = case.min[d] + v[11 + d] * h[d];
    }
    v[14] *= cell / hmin;
    v
}

pub struct History(std::io::BufWriter<std::fs::File>);

impl History {
    pub fn create(dir: &Path) -> Result<Self> {
        let p = dir.join("tankHistory.csv");
        let f = std::fs::File::create(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
        let mut w = std::io::BufWriter::new(f);
        writeln!(w, "{HEADER}").map_err(|e| Error(e.to_string()))?;
        Ok(Self(w))
    }
    pub fn row(&mut self, v: &[f64; 15]) -> Result<()> {
        let mut line = format!("{}", v[0]);
        for x in &v[1..] {
            line.push_str(&format!(",{x:e}"));
        }
        line.push('\n');
        self.0.write_all(line.as_bytes()).map_err(|e| Error(e.to_string()))
    }
    pub fn close(mut self) -> Result<()> {
        self.0.flush().map_err(|e| Error(e.to_string()))
    }
}
