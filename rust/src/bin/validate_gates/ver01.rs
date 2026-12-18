// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

//! Gate VER-01 (docs/19 4.3): the steady scalar convection-diffusion MMS,
//! the observed order of the four convection schemes on the exact
//! trigonometric field `vv::mms` carries. The harness level of docs/19 7-1:
//! this file drives `ofgpu::scalar_transport` directly - exact Dirichlet
//! face values, the exact source as a per-cell cell average through
//! `correct_with_source`, no solver, driver, kernel or numerics file
//! touched. REDUCED: three uniform levels N = 16/32/64 of the unit square,
//! 2-D (`VER01_2D`), at Gamma 0.05 and 0.005; the full five-level study is
//! deferred. The gate rows are the L2 orders only, each within
//! [p_f - 0.3, p_f + 0.5] of its scheme's formal order p_f; a miss is
//! reported through the registry and the run goes on.
//!
//! Written from:
//!   P. J. Roache, *J. Fluids Eng.* 124 (2002) 4-10, DOI `10.1115/1.1436090`
//!     - manufactured solutions as code verification
//!   K. Salari, P. Knupp, Sandia report SAND2000-1444 (2000), DOI
//!     `10.2172/759450` - the procedure: verify the code against phi itself
//!   C. J. Roy, C. C. Nelson, T. M. Smith, C. C. Ober, *Int. J. Numer.
//!     Meth. Fluids* 44 (2004) 599-620, DOI `10.1002/fld.660` - the
//!     trigonometric form of phi and the scheme orders
//!   docs/19 4.3 (the case), 7-1 (the harness level), 8 (the result format)
//!
//! No GPL-licensed source was consulted.

use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use ofgpu::blockgen::{build_mesh, BlockSpec, GradedAxis};
use ofgpu::error::IoContext;
use ofgpu::field::{BcKind, GpuScalarField, GpuSurfaceScalarField, GpuVectorField};
use ofgpu::fv::{DivScheme, GradScheme, Limiter, SnGradScheme};
use ofgpu::io::case::{LinearSolverKind, Preconditioner, SolverControls};
use ofgpu::io::schemes::DivEntry;
use ofgpu::reference as cpu;
use ofgpu::scalar_transport::{ScalarTransport, ScalarTransportCoeffs};
use ofgpu::timescheme::DdtScheme;
use ofgpu::turbulence::{FlowState, TurbulenceControls};
use ofgpu::vv::mms::{GAMMA0, VER01_2D};
use ofgpu::vv::Level;
use ofgpu::{vv, Error, Gpu, GpuMesh, Result, Scalar, Vec3};

use crate::{Checks, GateReport, How, Uncertainty, Verdict};

/// The gate's name: `validate.rs` opens the scope with this constant and
/// [`check_ver01`] reports under it, so the two cannot drift apart.
pub(crate) const GATE: &str =
    "docs/19 4.3 Gate VER-01 steady scalar convection-diffusion MMS: the observed order per \
     convection scheme";

/// What the gate's rows are held against: the formal order p_f of each
/// convection scheme on the MMS field, the observed L2 order within
/// [p_f - 0.3, p_f + 0.5] of it.
const AGAINST: &str = "the formal orders p_f of the four convection schemes on the MMS field - \
     upwind 1, linear/linearUpwind/vanLeer 2 (Roy et al. 2004) - the observed L2 order within \
     [p_f - 0.3, p_f + 0.5] on N = 16/32/64";

/// The four convection schemes, in the gate's order, with their formal
/// orders and the outer relaxation per Gamma, GAMMAS' order first
/// (Gamma 0.05, then 0.005): (label, scheme, p_f, [k_relax; 2]). The three
/// linear schemes run the undamped fixed point. The vanLeer limiter makes
/// the outer iteration nonlinear, and at Gamma 0.005 (cell Pe 3.7-14.6) the
/// undamped iteration cycles; k_relax 0.5 there contracts the cycle without
/// moving the steady fixed point and converges N = 32/64, while N = 16
/// keeps a residual cycle and stays UNCONVERGED. At Gamma 0.05 the undamped
/// vanLeer converges, so 1.0 stands.
const SCHEMES: [(&str, DivScheme, f64, [f64; 2]); 4] = [
    ("upwind", DivScheme::Upwind, 1.0, [1.0, 1.0]),
    ("linear", DivScheme::Central, 2.0, [1.0, 1.0]),
    ("linearUpwind", DivScheme::LinearUpwind, 2.0, [1.0, 1.0]),
    ("vanLeer", DivScheme::Limited(Limiter::VanLeer), 2.0, [1.0, 0.5]),
];

/// The two diffusivities, diffusion-dominated first, with their chart
/// labels: (Gamma, label).
const GAMMAS: [(f64, &str); 2] = [(GAMMA0, "Gamma 0.05"), (0.005, "Gamma 0.005")];

/// The three uniform levels, cells per side, coarse to fine - REDUCED.
const LEVELS_N: [usize; 3] = [16, 32, 64];

/// The speed of the case's velocity `VER01_2D.u0` = (1.0, 0.6, 0.0).
fn speed() -> f64 {
    (1.0_f64 + 0.6 * 0.6).sqrt()
}

// ==========================================================================
//  The result document (docs/19 8)
// ==========================================================================

/// Which build a document's fresh half came from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Engine {
    F64,
    Single,
}

impl Engine {
    pub(crate) fn key(self) -> &'static str {
        match self {
            Engine::F64 => "f64",
            Engine::Single => "single",
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Engine::F64 => "f64 (double-precision build)",
            Engine::Single => "single (f32 build, --features single)",
        }
    }

    pub(crate) fn style(self) -> &'static str {
        match self {
            Engine::F64 => "line",
            Engine::Single => "dots",
        }
    }

    pub(crate) fn other(self) -> Self {
        match self {
            Engine::F64 => Engine::Single,
            Engine::Single => Engine::F64,
        }
    }

    /// The engine this binary was built as.
    pub(crate) fn this() -> Self {
        if cfg!(feature = "single") {
            Engine::Single
        } else {
            Engine::F64
        }
    }
}

/// One (Gamma, scheme) series as the run measured it, coarse to fine.
struct SeriesRun {
    gamma_label: &'static str,
    scheme_label: &'static str,
    /// h = 1/N, coarse to fine.
    x: [f64; 3],
    /// The L2 errors on the three levels, same order.
    y: [f64; 3],
    /// The observed orders of L2, L1, Linf; `None` when the run is
    /// unconverged or an error is not finite - an order from such a level is
    /// not an order.
    p: [Option<f64>; 3],
    /// The outer loop's call count, the most of the three levels.
    calls: usize,
    /// The worst final residual over the three levels ...
    final_res: f64,
    /// ... and the N it happened on.
    final_res_n: usize,
    converged: bool,
}

/// `docs/vv/results/VER-01.json`, in the other session's key order - the
/// declaration order here IS the file's key order.
#[derive(Serialize, Deserialize)]
pub(crate) struct Document {
    pub(crate) section: String,
    pub(crate) engines: Engines,
    pub(crate) field: Option<()>,
    pub(crate) charts: Vec<Chart>,
    pub(crate) metrics: Vec<Metric>,
    pub(crate) notes: Vec<String>,
}

/// The two engines' status entries, `f64` first.
#[derive(Serialize, Deserialize)]
pub(crate) struct Engines {
    #[serde(rename = "f64")]
    pub(crate) f64_: EngineEntry,
    pub(crate) single: EngineEntry,
}

/// One engine's status.
#[derive(Serialize, Deserialize, Clone)]
pub(crate) struct EngineEntry {
    pub(crate) label: String,
    pub(crate) comparable: bool,
    pub(crate) reason: String,
}

/// One log-log chart: the L2 error against h for one Gamma.
#[derive(Serialize, Deserialize)]
pub(crate) struct Chart {
    pub(crate) title: String,
    pub(crate) x_label: String,
    pub(crate) y_label: String,
    pub(crate) x_log: bool,
    pub(crate) y_log: bool,
    pub(crate) caption: String,
    pub(crate) series: Vec<Series>,
}

/// One line of a chart.
#[derive(Serialize, Deserialize, Clone)]
pub(crate) struct Series {
    pub(crate) label: String,
    pub(crate) engine: String,
    pub(crate) style: String,
    pub(crate) x: Vec<f64>,
    pub(crate) y: Vec<f64>,
}

/// One observed-order row: the two engines' columns and the formal order.
#[derive(Serialize, Deserialize)]
pub(crate) struct Metric {
    pub(crate) label: String,
    #[serde(rename = "f64")]
    pub(crate) f64_: Option<f64>,
    pub(crate) single: Option<f64>,
    pub(crate) expect: f64,
}

// ==========================================================================
//  An exact reader for the merge (the brief's ADDENDUM)
// ==========================================================================

/// An existing result document, read so that every number comes back as
/// the f64 it was written from (shared by VER-01, VER-02 and VER-15).
/// serde_json without its `float_roundtrip` feature parses some decimal
/// strings 1 ulp off (VER-01/VER-02 lost the last digit of f64 columns on a
/// single merge, docs/17 A153), so the merge reads the text with this small
/// JSON reader - numbers through `str::parse::<f64>`, which rounds
/// correctly - into a `serde_json::Value`, and only then into `Document`. A
/// series point serde_json wrote as `null` (a non-finite f64) reads back as
/// NaN, which serialises to `null` again, so such a series survives the
/// merge too instead of failing the whole document. `None` when the text is
/// not one JSON value or not a `Document`.
pub(crate) fn parse_exact(text: &str) -> Option<Document> {
    let mut r = JsonReader { b: text.as_bytes(), at: 0 };
    let mut v = r.value()?;
    r.space();
    if r.at != r.b.len() {
        return None;
    }
    let mut held: Vec<[Vec<f64>; 2]> = Vec::new();
    if let Some(charts) = v.get_mut("charts").and_then(|c| c.as_array_mut()) {
        for ch in charts {
            let Some(series) = ch.get_mut("series").and_then(|s| s.as_array_mut()) else {
                continue;
            };
            for s in series {
                let mut take = |k: &str| -> Option<Vec<f64>> {
                    let a = s.get_mut(k)?.as_array_mut()?;
                    let out = a
                        .iter()
                        .map(|e| if e.is_null() { Some(f64::NAN) } else { e.as_f64() })
                        .collect::<Option<Vec<f64>>>()?;
                    a.clear();
                    Some(out)
                };
                let x = take("x")?;
                let y = take("y")?;
                held.push([x, y]);
            }
        }
    }
    let mut d: Document = serde_json::from_value(v).ok()?;
    let mut it = held.into_iter();
    for ch in &mut d.charts {
        for s in &mut ch.series {
            let [x, y] = it.next()?;
            s.x = x;
            s.y = y;
        }
    }
    Some(d)
}

/// A cursor over the document's bytes.
struct JsonReader<'a> {
    b: &'a [u8],
    at: usize,
}

impl JsonReader<'_> {
    fn space(&mut self) {
        while self.at < self.b.len() && matches!(self.b[self.at], b' ' | b'\n' | b'\r' | b'\t') {
            self.at += 1;
        }
    }

    fn eat(&mut self, lit: &[u8]) -> Option<()> {
        if self.b[self.at..].starts_with(lit) {
            self.at += lit.len();
            Some(())
        } else {
            None
        }
    }

    fn value(&mut self) -> Option<serde_json::Value> {
        use serde_json::Value;
        self.space();
        match *self.b.get(self.at)? {
            b'{' => {
                self.at += 1;
                let mut map = serde_json::Map::new();
                self.space();
                if self.eat(b"}").is_some() {
                    return Some(Value::Object(map));
                }
                loop {
                    self.space();
                    let k = self.string()?;
                    self.space();
                    self.eat(b":")?;
                    let v = self.value()?;
                    map.insert(k, v);
                    self.space();
                    if self.eat(b",").is_none() {
                        self.eat(b"}")?;
                        return Some(Value::Object(map));
                    }
                }
            }
            b'[' => {
                self.at += 1;
                let mut arr = Vec::new();
                self.space();
                if self.eat(b"]").is_some() {
                    return Some(Value::Array(arr));
                }
                loop {
                    arr.push(self.value()?);
                    self.space();
                    if self.eat(b",").is_none() {
                        self.eat(b"]")?;
                        return Some(Value::Array(arr));
                    }
                }
            }
            b'"' => self.string().map(Value::String),
            b't' => self.eat(b"true").map(|()| Value::Bool(true)),
            b'f' => self.eat(b"false").map(|()| Value::Bool(false)),
            b'n' => self.eat(b"null").map(|()| Value::Null),
            _ => self.number(),
        }
    }

    /// A number token: an integer stays an integer, anything with a
    /// fraction or an exponent is `str::parse::<f64>`, correctly rounded.
    fn number(&mut self) -> Option<serde_json::Value> {
        let start = self.at;
        while self.at < self.b.len() && matches!(self.b[self.at], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
            self.at += 1;
        }
        let tok = std::str::from_utf8(&self.b[start..self.at]).ok()?;
        if tok.is_empty() {
            return None;
        }
        if tok.contains(['.', 'e', 'E']) {
            let v: f64 = tok.parse().ok()?;
            serde_json::Number::from_f64(v).map(serde_json::Value::Number)
        } else if let Ok(i) = tok.parse::<i64>() {
            Some(serde_json::Value::Number(i.into()))
        } else {
            let u: u64 = tok.parse().ok()?;
            Some(serde_json::Value::Number(u.into()))
        }
    }

    /// A string with the JSON escapes, surrogate pairs included.
    fn string(&mut self) -> Option<String> {
        self.eat(b"\"")?;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let ch = *self.b.get(self.at)?;
            self.at += 1;
            match ch {
                b'"' => return String::from_utf8(out).ok(),
                b'\\' => {
                    let e = *self.b.get(self.at)?;
                    self.at += 1;
                    let simple = match e {
                        b'"' => Some(b'"'),
                        b'\\' => Some(b'\\'),
                        b'/' => Some(b'/'),
                        b'b' => Some(8),
                        b'f' => Some(12),
                        b'n' => Some(b'\n'),
                        b'r' => Some(b'\r'),
                        b't' => Some(b'\t'),
                        _ => None,
                    };
                    if let Some(s) = simple {
                        out.push(s);
                        continue;
                    }
                    if e != b'u' {
                        return None;
                    }
                    let mut cp = self.hex4()?;
                    if (0xD800..0xDC00).contains(&cp) {
                        self.eat(b"\\u")?;
                        let lo = self.hex4()?;
                        if !(0xDC00..0xE000).contains(&lo) {
                            return None;
                        }
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    let c = char::from_u32(cp)?;
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                }
                _ => out.push(ch),
            }
        }
    }

    fn hex4(&mut self) -> Option<u32> {
        let s = std::str::from_utf8(self.b.get(self.at..self.at + 4)?).ok()?;
        self.at += 4;
        u32::from_str_radix(s, 16).ok()
    }
}

/// The document, built whole: `engine`'s runs as the fresh half, the other
/// engine's parts kept from `existing` when it parses (its engines entry,
/// its series, its metrics column matched by label, its prefixed notes).
/// The same inputs give byte-identical output.
fn build_document(engine: Engine, runs: &[SeriesRun], existing: Option<&str>) -> Result<String> {
    let other = engine.other();
    let prev: Option<Document> = existing.and_then(parse_exact);

    let ran_entry = EngineEntry {
        label: engine.label().to_string(),
        comparable: true,
        reason: "ran: REDUCED, 3 levels N = 16/32/64".to_string(),
    };
    let idle_entry = |e: Engine| EngineEntry {
        label: e.label().to_string(),
        comparable: false,
        reason: "not run: run the VER-01 section of ofgpu-validate built with this engine"
            .to_string(),
    };
    let other_entry = prev
        .as_ref()
        .map(|d| match other {
            Engine::F64 => d.engines.f64_.clone(),
            Engine::Single => d.engines.single.clone(),
        })
        .unwrap_or_else(|| idle_entry(other));
    let engines = match engine {
        Engine::F64 => Engines { f64_: ran_entry, single: other_entry },
        Engine::Single => Engines { f64_: other_entry, single: ran_entry },
    };

    // Two charts, one per Gamma, this engine's four scheme series fresh,
    // the other engine's series kept through the matching chart title,
    // f64 first when both are present, then the two slope references
    // through the coarsest upwind and linear points.
    let mut charts: Vec<Chart> = Vec::new();
    for (gamma, gamma_label) in GAMMAS {
        let title = format!(
            "{gamma_label}: L2 error of phi, cell Pe {:.2} (N={}), {:.2} (N={})",
            speed() / gamma / LEVELS_N[0] as f64,
            LEVELS_N[0],
            speed() / gamma / LEVELS_N[2] as f64,
            LEVELS_N[2],
        );
        let mut mine: Vec<Series> = Vec::new();
        for (scheme_label, ..) in SCHEMES {
            let r = run_of(runs, gamma_label, scheme_label)?;
            mine.push(Series {
                label: format!("{scheme_label} ({})", engine.key()),
                engine: engine.key().to_string(),
                style: engine.style().to_string(),
                x: r.x.to_vec(),
                y: r.y.to_vec(),
            });
        }
        let theirs: Vec<Series> = prev
            .as_ref()
            .and_then(|d| d.charts.iter().find(|ch| ch.title == title))
            .map(|ch| {
                ch.series
                    .iter()
                    .filter(|s| s.engine == other.key())
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        let mut series = Vec::with_capacity(mine.len() + theirs.len() + 2);
        if other == Engine::F64 {
            series.extend(theirs);
            series.extend(mine);
        } else {
            series.extend(mine);
            series.extend(theirs);
        }
        for (ref_label, slope, base) in
            [("slope 1", 1.0, "upwind"), ("slope 2", 2.0, "linear")]
        {
            let want = |l: &str| format!("{base} ({l})");
            let src = series
                .iter()
                .find(|s| s.label == want("f64"))
                .or_else(|| series.iter().find(|s| s.label == want("single")));
            let Some(s) = src else {
                return Err(Error::Config(format!(
                    "VER-01: no {base} series for the {ref_label} reference"
                )));
            };
            let (h0, e0) = (s.x[0], s.y[0]);
            series.push(Series {
                label: ref_label.to_string(),
                engine: "ref".to_string(),
                style: "dash".to_string(),
                x: s.x.clone(),
                y: s.x.iter().map(|&h| e0 * (h / h0).powf(slope)).collect(),
            });
        }
        charts.push(Chart {
            title,
            x_label: "h".to_string(),
            y_label: "L2 error of phi".to_string(),
            x_log: true,
            y_log: true,
            caption: format!(
                "{gamma_label}: log-log L2 error of phi against h for the four convection \
                 schemes on N = {}/{}/{}, with slope 1 and slope 2 references through the \
                 coarsest upwind and linear points",
                LEVELS_N[0], LEVELS_N[1], LEVELS_N[2],
            ),
            series,
        });
    }
    build_document_rest(engine, other, runs, prev, engines, charts)
}

/// `build_document`'s second half: the metrics, the notes and the bytes.
fn build_document_rest(
    engine: Engine,
    other: Engine,
    runs: &[SeriesRun],
    prev: Option<Document>,
    engines: Engines,
    charts: Vec<Chart>,
) -> Result<String> {
    let mut metrics: Vec<Metric> = Vec::new();
    for (_, gamma_label) in GAMMAS {
        for (scheme_label, _, p_f, ..) in SCHEMES {
            let r = run_of(runs, gamma_label, scheme_label)?;
            for (norm, p) in [("L2", r.p[0]), ("L1", r.p[1]), ("Linf", r.p[2])] {
                let label = format!("observed order {norm}, {scheme_label}, {gamma_label}");
                let kept = prev.as_ref().and_then(|d| {
                    d.metrics
                        .iter()
                        .find(|m| m.label == label)
                        .and_then(|m| match other {
                            Engine::F64 => m.f64_,
                            Engine::Single => m.single,
                        })
                });
                let m = match engine {
                    Engine::F64 => Metric { label, f64_: p, single: kept, expect: p_f },
                    Engine::Single => Metric { label, f64_: kept, single: p, expect: p_f },
                };
                metrics.push(m);
            }
        }
    }

    let mut notes = vec![
        "REDUCED: three uniform levels N = 16/32/64 (h = 1/N) of the unit square, 2-D; the \
         full study, five levels N = 8..128, is deferred"
            .to_string(),
        "the error is e = phi_h - phi_cell_average over each cell's box, by the 4-point \
         Gauss-Legendre box rule of vv::mms; the source is injected as a cell average, so the \
         reference is the same average, and on a smooth field the cell-centre value and the \
         cell average differ by (h^2/24) lap(phi) + O(h^4), an O(h^2) term that changes a \
         second-order scheme's constant, not its order (upwind's first order dominates either \
         way)"
            .to_string(),
        "the gate rows are the L2 orders only, each within [p_f - 0.3, p_f + 0.5] of its \
         scheme's formal order p_f (upwind 1, linear/linearUpwind/vanLeer 2); the L1 and Linf \
         orders are recorded, not gated"
            .to_string(),
        "harness level: the gate drives ofgpu::scalar_transport directly with the exact MMS \
         source as a per-cell su through correct_with_source; no solver, driver, kernel or \
         numerics file is changed"
            .to_string(),
        "vanLeer alone runs under-relaxed at the stiff Gamma: k_relax 1.0 at Gamma 0.05, 0.5 \
         at Gamma 0.005, the other schemes 1.0 throughout. The limiter makes the outer \
         fixed-point iteration nonlinear and at cell Pe 3.7-14.6 the undamped iteration \
         cycles; damping contracts the cycle and does not move the steady fixed point, and \
         at 0.5 the N = 32 and 64 levels converge while N = 16 keeps a residual cycle and \
         its series is reported UNCONVERGED. A series that is unconverged, or that carries a \
         non-finite error, carries no observed order at all - its p entries are null and its \
         gate row misses"
            .to_string(),
    ];
    let prefix_other = format!("{}: ", other.key());
    if let Some(d) = &prev {
        for n in &d.notes {
            if n.starts_with(&prefix_other) {
                notes.push(n.clone());
            }
        }
    }
    notes.push(format!("{}: {}", engine.key(), engine_note(runs)));

    let doc = Document {
        section: "VER-01".to_string(),
        engines,
        field: None,
        charts,
        metrics,
        notes,
    };
    let mut text = serde_json::to_string_pretty(&doc).map_err(|e| {
        Error::Config(format!("VER-01: the result document does not serialise: {e}"))
    })?;
    text.push('\n');
    Ok(text)
}

/// The run of one (Gamma, scheme), refused by name when the gate never
/// produced it.
fn run_of<'r>(
    runs: &'r [SeriesRun],
    gamma_label: &str,
    scheme_label: &str,
) -> Result<&'r SeriesRun> {
    runs.iter()
        .find(|r| r.gamma_label == gamma_label && r.scheme_label == scheme_label)
        .ok_or_else(|| {
            Error::Config(format!(
                "VER-01: no run for {gamma_label}, {scheme_label}"
            ))
        })
}

/// One engine's note: the worst final residual with its scheme, Gamma and N,
/// the most outer calls, and every UNCONVERGED run.
fn engine_note(runs: &[SeriesRun]) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(w) = runs.iter().max_by(|a, b| a.final_res.total_cmp(&b.final_res)) {
        parts.push(format!(
            "worst final residual {:.3e} ({}, {}, N={})",
            w.final_res, w.scheme_label, w.gamma_label, w.final_res_n
        ));
    }
    if let Some(c) = runs.iter().map(|r| r.calls).max() {
        parts.push(format!("max outer calls {c}"));
    }
    for r in runs.iter().filter(|r| !r.converged) {
        parts.push(format!(
            "UNCONVERGED: {}, {}, N={}, residual {:.3e}",
            r.scheme_label, r.gamma_label, r.final_res_n, r.final_res
        ));
    }
    parts.join("; ")
}

// ==========================================================================
//  The gate
// ==========================================================================

/// One (Gamma, scheme, N) solve's outcome.
struct RunOut {
    l1: f64,
    l2: f64,
    linf: f64,
    calls: usize,
    final_res: f64,
    converged: bool,
}

/// One run: the unit square at N cells per side, the exact Dirichlet face
/// values, the exact source as a per-cell cell average, the outer loop to
/// `initial_residual` <= 1e-11 (f64) / 1e-5 (single), and the error against
/// the exact cell average, all in f64. `k_relax` is the scheme's table
/// entry for this Gamma - damping the outer iteration does not move its
/// steady fixed point.
fn run_one(
    gpu: &Gpu,
    n: usize,
    scheme: DivScheme,
    gamma: f64,
    k_relax: f64,
) -> Result<RunOut> {
    let h = 1.0 / n as f64;
    let hm = build_mesh(&BlockSpec {
        x: GradedAxis { lo: 0.0, hi: 1.0, n, expansion: 1.0, two_sided: false },
        y: GradedAxis { lo: 0.0, hi: 1.0, n, expansion: 1.0, two_sided: false },
        z: GradedAxis { lo: 0.0, hi: h as Scalar, n: 1, expansion: 1.0, two_sided: false },
        patch_name: ["left", "right", "bottom", "top", "front", "back"].map(String::from),
        patch_type: ["patch", "patch", "patch", "patch", "empty", "empty"].map(String::from),
        windows: Vec::new(),
        cyclic: Vec::new(),
    })?;
    let gm = GpuMesh::upload(gpu, &hm)?;
    let g = hm.geom64();
    let u = VER01_2D.u0;

    // The exact cell average and the matching source, f64, narrowed last.
    let mut exact_avg = Vec::with_capacity(hm.n_cells);
    let mut su = Vec::with_capacity(hm.n_cells);
    for i in 0..hm.n_cells {
        let (lo, hi) = cell_box(&g, i, h);
        exact_avg.push(VER01_2D.phi_cell_average(lo, hi, 0.0));
        su.push(VER01_2D.source_cell_average(lo, hi, 0.0, u, gamma) as Scalar);
    }
    let b_exact: Vec<Scalar> = (0..hm.n_boundary_faces)
        .map(|i| (VER01_2D.phi)([g.b_cf[i].x, g.b_cf[i].y, g.b_cf[i].z], 0.0) as Scalar)
        .collect();

    // The flow: U in every cell, the face flux U . Sf from the f64 geometry,
    // nut zero, nu = Gamma.
    let mut vel = GpuVectorField::zeros(gpu, &gm, "U")?;
    let uv = Vec3::new(u[0] as Scalar, u[1] as Scalar, u[2] as Scalar);
    gpu.write(&mut vel.f, &vec![uv; hm.n_cells])?;
    gpu.write(&mut vel.bf, &vec![uv; hm.n_boundary_faces])?;
    let mut flux = GpuSurfaceScalarField::zeros(gpu, &gm, "phi")?;
    let face_flux = |s: &ofgpu::DVec3| (u[0] * s.x + u[1] * s.y + u[2] * s.z) as Scalar;
    let flux_f: Vec<Scalar> = (0..hm.n_internal_faces).map(|i| face_flux(&g.sf[i])).collect();
    let flux_b: Vec<Scalar> = (0..hm.n_boundary_faces).map(|i| face_flux(&g.b_sf[i])).collect();
    gpu.write(&mut flux.f, &flux_f)?;
    gpu.write(&mut flux.bf, &flux_b)?;
    let nut_zero = GpuScalarField::zeros(gpu, &gm, "nut")?;
    let flow = FlowState::new(&vel, &flux, gamma as Scalar);

    // The scalar equation: relax by the scheme's table entry, steady,
    // uncorrected snGrad, PBiCGStab driven to the loop's floor.
    let mut ctrl = TurbulenceControls::default();
    ctrl.k_relax = k_relax as Scalar;
    ctrl.ddt = DdtScheme::SteadyState;
    ctrl.steady = true;
    ctrl.sn_grad = SnGradScheme::Uncorrected;
    ctrl.n_non_orth_correctors = 0;
    ctrl.grad_scheme = GradScheme::GAUSS;
    ctrl.k_solver = SolverControls {
        solver: LinearSolverKind::PBiCGStab,
        precon: Preconditioner::Diagonal,
        tolerance: solve_tol() as Scalar,
        rel_tol: 0.0,
        max_iter: 5000,
        ..SolverControls::default()
    };
    let mut heat = ScalarTransport::new(
        gpu,
        &hm,
        &gm,
        "phi",
        ScalarTransportCoeffs { pr: 1.0, prt: 1.0 },
        ctrl,
    )?;
    heat.set_convection(DivEntry { scheme, bounded: false });
    crate::upload_bc(
        gpu,
        heat.field_mut(),
        &cpu::CpuScalarBc::dirichlet(&b_exact),
        &hm,
        BcKind::Mixed,
    )?;
    heat.initialise(gpu)?;

    // The exact Dirichlet value must BE on the device before the first
    // solve, or everything after measures the wrong problem.
    let bf = gpu.download(&heat.field().bf)?;
    let tol_bc = if cfg!(feature = "single") { 1.0e-6 } else { 1.0e-12 };
    for i in 0..hm.n_boundary_faces {
        if cpu::is_empty_face(&hm, i) {
            continue;
        }
        if (f64::from(bf[i]) - f64::from(b_exact[i])).abs() > tol_bc {
            let p = hm.b_patch[i];
            return Err(Error::Config(format!(
                "VER-01: boundary face {i} of patch {} reads {} against the exact {}",
                hm.patches[p as usize].name,
                f64::from(bf[i]),
                f64::from(b_exact[i]),
            )));
        }
    }

    // The outer loop: the same implicit solve until its incoming residual
    // sits under the floor. A cap hit is a note, not an error.
    let su_buf = gpu.upload(&su)?;
    let target = if cfg!(feature = "single") { 1.0e-5 } else { 1.0e-11 };
    let mut calls = 0usize;
    let mut res = 0.0f64;
    while calls < 500 {
        let perf = heat.correct_with_source(gpu, &flow, &nut_zero, Some(&su_buf))?;
        calls += 1;
        res = f64::from(perf.initial_residual);
        if res <= target {
            break;
        }
    }
    let converged = res <= target;

    // The error against the exact cell average, f64 throughout.
    let got = gpu.download(&heat.field().f)?;
    let mut sabs = 0.0f64;
    let mut ssq = 0.0f64;
    let mut mx = 0.0f64;
    let mut vs = 0.0f64;
    for i in 0..hm.n_cells {
        let e = f64::from(got[i]) - exact_avg[i];
        let v = g.v[i];
        sabs += e.abs() * v;
        ssq += e * e * v;
        mx = mx.max(e.abs());
        vs += v;
    }
    Ok(RunOut {
        l1: sabs / vs,
        l2: (ssq / vs).sqrt(),
        linf: mx,
        calls,
        final_res: res,
        converged,
    })
}

/// The solve tolerance of the linear solver: 1e-13 in the f64 build, 1e-6
/// under single.
pub(crate) fn solve_tol() -> f64 {
    if cfg!(feature = "single") {
        1.0e-6
    } else {
        1.0e-13
    }
}

/// The cell's box in f64: centroid +/- h/2 in x and y, the true z extent.
pub(crate) fn cell_box(g: &ofgpu::mesh::Geom64<'_>, i: usize, h: f64) -> ([f64; 3], [f64; 3]) {
    let (cx, cy) = (g.c[i].x, g.c[i].y);
    ([cx - 0.5 * h, cy - 0.5 * h, 0.0], [cx + 0.5 * h, cy + 0.5 * h, h])
}

/// The distance of the observed order `p` from the band [p_f - 0.3,
/// p_f + 0.5]: 0 inside, otherwise the distance to the nearest edge, and
/// infinity when no order could be established.
pub(crate) fn band_distance(p: Option<f64>, p_f: f64) -> f64 {
    let (lo, hi) = (p_f - 0.3, p_f + 0.5);
    match p {
        None => f64::INFINITY,
        Some(p) if (lo..=hi).contains(&p) => 0.0,
        Some(p) if p < lo => lo - p,
        Some(p) => p - hi,
    }
}

/// The three levels as `vv` takes them: `levels[0]` the FINEST.
fn l2_levels(n: &[usize; 3], errs: &[f64; 3]) -> [Level; 3] {
    [
        Level { h: (1.0 / n[2] as f64) as Scalar, value: errs[2] as Scalar },
        Level { h: (1.0 / n[1] as f64) as Scalar, value: errs[1] as Scalar },
        Level { h: (1.0 / n[0] as f64) as Scalar, value: errs[0] as Scalar },
    ]
}

/// (94.2)-(94.5)'s order, or `None` when the behaviour is not monotone or
/// the fixed point did not close - both are the gate's miss, not an abort.
fn observed_p(levels: &[Level; 3]) -> Option<f64> {
    vv::observed_order(levels).ok().and_then(|t| t.p).map(f64::from)
}

/// An order for a note: three decimals, or n/a.
fn opt(p: Option<f64>) -> String {
    p.map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}"))
}

/// The gate: two diffusivities x four schemes x three levels, the L2 order
/// rows, the result document, and one registry verdict if anything missed.
#[allow(clippy::too_many_lines)]
pub(crate) fn check_ver01(c: &mut Checks, gpu: &Gpu) -> Result<()> {
    let t0 = Instant::now();
    let mut runs: Vec<SeriesRun> = Vec::new();
    let mut missed: Vec<String> = Vec::new();
    let mut first_missed: Option<[Level; 3]> = None;

    for (gi, (gamma, gamma_label)) in GAMMAS.iter().enumerate() {
        for (scheme_label, scheme, p_f, k_relax) in SCHEMES {
            let k_relax = k_relax[gi];
            let mut l2 = [0.0f64; 3];
            let mut l1 = [0.0f64; 3];
            let mut linf = [0.0f64; 3];
            let mut calls = 0usize;
            let mut res = 0.0f64;
            let mut res_n = LEVELS_N[0];
            let mut converged = true;
            for (li, &n) in LEVELS_N.iter().enumerate() {
                let out = run_one(gpu, n, scheme, *gamma, k_relax)?;
                l2[li] = out.l2;
                l1[li] = out.l1;
                linf[li] = out.linf;
                calls = calls.max(out.calls);
                if out.final_res > res {
                    res = out.final_res;
                    res_n = n;
                }
                converged &= out.converged;
                if !out.converged {
                    c.note(&format!(
                        "UNCONVERGED: {scheme_label}, {gamma_label}, N={n}, residual {:.3e}",
                        out.final_res
                    ));
                }
            }
            let levels = l2_levels(&LEVELS_N, &l2);
            // An order through an unconverged level or a non-finite error is
            // not an order: the series carries no p at all and the gate row
            // misses at infinity.
            let orders = if converged
                && l2.iter().chain(&l1).chain(&linf).all(|e| e.is_finite())
            {
                [
                    observed_p(&levels),
                    observed_p(&l2_levels(&LEVELS_N, &l1)),
                    observed_p(&l2_levels(&LEVELS_N, &linf)),
                ]
            } else {
                [None; 3]
            };
            let [pl2, pl1, plinf] = orders;
            c.note(&format!(
                "{gamma_label} {scheme_label}: L2 {:.3e} {:.3e} {:.3e} | p L2 {} L1 {} Linf {} \
                 | calls {calls} | worst residual {res:.3e}",
                l2[0],
                l2[1],
                l2[2],
                opt(pl2),
                opt(pl1),
                opt(plinf),
            ));
            c.note(&format!(
                "{gamma_label} {scheme_label}: pairwise L2 orders log2(E(N)/E(2N)) {:.3} {:.3}",
                (l2[0] / l2[1]).log2(),
                (l2[1] / l2[2]).log2(),
            ));

            // The gate row: the L2 order inside its formal band, and only
            // that - never widened.
            let what = format!(
                "VER-01: observed L2 order, {scheme_label}, {gamma_label}, within [{:.1}, {:.1}]",
                p_f - 0.3,
                p_f + 0.5
            );
            let err = band_distance(pl2, p_f);
            c.check_p(&what, err as Scalar, 0.0);
            if err > 0.0 {
                // The measured value goes in a note WITHOUT the verdict word
                // - §69.2 lets that word through the registry only, and the
                // registry prints it below, in the report's detail.
                c.note(&format!("out of band: {what}: measured {}", opt(pl2)));
                missed.push(format!("MISSED: {what}: measured {}", opt(pl2)));
                if first_missed.is_none() {
                    first_missed = Some(levels);
                }
            }
            runs.push(SeriesRun {
                gamma_label,
                scheme_label,
                x: [
                    1.0 / LEVELS_N[0] as f64,
                    1.0 / LEVELS_N[1] as f64,
                    1.0 / LEVELS_N[2] as f64,
                ],
                y: l2,
                p: [pl2, pl1, plinf],
                calls,
                final_res: res,
                final_res_n: res_n,
                converged,
            });
        }
    }
    write_document(c, &runs)?;
    c.note(&format!("section wall time {:.1} s", t0.elapsed().as_secs_f64()));

    if !missed.is_empty() {
        let levels = first_missed.expect("a miss recorded its levels");
        c.report(GateReport {
            verdict: Verdict::Misses,
            how: How::Live,
            gate: GATE,
            against: AGAINST,
            headline: format!(
                "{} of the 8 observed L2 orders leave the bands of docs/19 4.3",
                missed.len()
            ),
            detail: missed,
            uncertainty: Some(Uncertainty::Study(vv::grid_study(&levels)?)),
        });
    }
    Ok(())
}

/// The result file, merged over whatever an earlier engine wrote.
fn write_document(c: &mut Checks, runs: &[SeriesRun]) -> Result<()> {
    let results_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/vv/results");
    std::fs::create_dir_all(&results_dir).path(&results_dir)?;
    let path = results_dir.join("VER-01.json");
    let existing = std::fs::read_to_string(&path).ok();
    if let Some(text) = &existing {
        if parse_exact(text).is_none() {
            c.note("the existing docs/vv/results/VER-01.json does not parse; starting fresh");
        }
    }
    let text = build_document(Engine::this(), runs, existing.as_deref())?;
    std::fs::write(&path, &text).path(&path)?;
    c.note("wrote docs/vv/results/VER-01.json");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Eight synthetic runs, deterministic in (base, seed): one per
    /// Gamma x scheme, three levels with exact power-law errors, so a host
    /// test can build whole documents without a GPU.
    fn synthetic_runs(base: f64, seed: f64) -> Vec<SeriesRun> {
        let mut out = Vec::new();
        for (gi, (_gamma, gamma_label)) in GAMMAS.into_iter().enumerate() {
            for (si, (scheme_label, _scheme, p_f, _)) in SCHEMES.into_iter().enumerate() {
                let b = base * (1.0 + seed * (gi + 1) as f64 + (si as f64).powi(2));
                let n = LEVELS_N;
                out.push(SeriesRun {
                    gamma_label,
                    scheme_label,
                    x: [1.0 / n[0] as f64, 1.0 / n[1] as f64, 1.0 / n[2] as f64],
                    y: [b, b / 4.0, b / 16.0],
                    p: [Some(p_f - 0.02), Some(p_f - 0.01), Some(p_f + 0.03)],
                    calls: 2 + si,
                    final_res: 1.0e-13 * (si + 1) as f64,
                    final_res_n: n[2],
                    converged: true,
                });
            }
        }
        out
    }

    /// The band distance: 0 inside, the distance to the nearest edge
    /// outside, infinity with no order.
    #[test]
    fn ver01_band_distance() {
        for (p, want) in [(1.0, 0.0), (0.6, 0.1), (1.6, 0.1)] {
            assert!(
                (band_distance(Some(p), 1.0) - want).abs() <= 1e-12,
                "p_f 1, p {p}: got {}",
                band_distance(Some(p), 1.0)
            );
        }
        for (p, want) in [(1.7, 0.0), (2.5, 0.0), (2.6, 0.1)] {
            assert!(
                (band_distance(Some(p), 2.0) - want).abs() <= 1e-12,
                "p_f 2, p {p}: got {}",
                band_distance(Some(p), 2.0)
            );
        }
        assert!(band_distance(None, 1.0).is_infinite());
    }

    /// Two builds of the same synthetic run set are byte-identical, and the
    /// document carries exactly the keys of docs/19 8: two charts of four
    /// scheme series plus the two slope references, 24 metric rows.
    #[test]
    fn ver01_document_is_deterministic() {
        let runs = synthetic_runs(1.0e-4, 17.0);
        let a = build_document(Engine::F64, &runs, None).expect("the document builds");
        let b = build_document(Engine::F64, &runs, None).expect("the document builds");
        assert_eq!(a, b, "the same inputs gave different bytes");
        let d: serde_json::Value = serde_json::from_str(&a).expect("parses");
        let keys: Vec<&str> =
            d.as_object().expect("object").keys().map(|s| s.as_str()).collect();
        let want = ["section", "engines", "field", "charts", "metrics", "notes"];
        assert_eq!(keys.len(), want.len());
        for k in want {
            assert!(keys.contains(&k), "the top-level key {k} is missing");
        }
        // The parsed Value sorts keys, so the declared ORDER is checked on
        // the bytes: the six keys appear top-level in docs/19 8's order.
        let mut at = 0usize;
        for k in want {
            let needle = format!("\"{k}\":");
            let p = a.find(&needle).unwrap_or_else(|| panic!("no key {k} in the bytes"));
            assert!(p >= at, "the key {k} is out of docs/19 8's order");
            at = p;
        }
        let charts = d["charts"].as_array().expect("charts");
        assert_eq!(charts.len(), 2, "one chart per Gamma");
        assert_eq!(charts[0]["title"], "Gamma 0.05: L2 error of phi, cell Pe 1.46 (N=16), 0.36 (N=64)");
        assert_eq!(charts[0]["series"].as_array().expect("series").len(), 6);
        assert_eq!(charts[1]["series"].as_array().expect("series").len(), 6);
        assert_eq!(d["metrics"].as_array().expect("metrics").len(), 24);
        assert_eq!(charts[0]["series"][0]["label"], "upwind (f64)");
        assert_eq!(charts[0]["series"][4]["label"], "slope 1");
        assert_eq!(charts[0]["series"][4]["engine"], "ref");
        assert_eq!(charts[0]["series"][4]["style"], "dash");
    }

    /// The merge: a single build over an existing f64 document keeps the
    /// f64 values, series and prefixed notes and fills the single column;
    /// rebuilding f64 from the merged document keeps the single column in
    /// turn.
    #[test]
    fn ver01_merge_keeps_the_other_engine() {
        let f64_runs = synthetic_runs(1.0e-4, 17.0);
        let f64_doc = build_document(Engine::F64, &f64_runs, None).expect("f64 doc");
        let single_runs = synthetic_runs(5.0e-3, 23.0);
        let merged =
            build_document(Engine::Single, &single_runs, Some(&f64_doc)).expect("merged");
        let d: serde_json::Value = serde_json::from_str(&merged).expect("parses");
        let s0 = &d["charts"][0]["series"][0];
        assert_eq!(s0["label"], "upwind (f64)");
        assert_eq!(s0["engine"], "f64");
        assert_eq!(s0["style"], "line");
        assert_eq!(s0["y"][0], f64_runs[0].y[0], "the f64 series value moved");
        let series0 = d["charts"][0]["series"].as_array().expect("series");
        assert!(series0.iter().any(|s| s["engine"] == "single"), "no single series");
        assert_eq!(d["engines"]["f64"]["comparable"], true);
        assert_eq!(d["engines"]["single"]["comparable"], true);
        let notes = d["notes"].as_array().expect("notes");
        assert!(
            notes.iter().any(|n| n.as_str().unwrap_or("").starts_with("f64: ")),
            "the f64 notes were dropped"
        );
        assert!(
            notes.iter().any(|n| n.as_str().unwrap_or("").starts_with("single: ")),
            "no single notes"
        );
        let m0 = &d["metrics"][0];
        assert_eq!(m0["label"], "observed order L2, upwind, Gamma 0.05");
        assert_eq!(m0["f64"], f64_runs[0].p[0].expect("p"), "the f64 metric moved");
        assert_eq!(m0["single"], single_runs[0].p[0].expect("p"), "the single metric is empty");

        // Rebuilding f64 over the merged document keeps the single column.
        let f64_runs2 = synthetic_runs(2.0e-4, 17.0);
        let rebuilt = build_document(Engine::F64, &f64_runs2, Some(&merged)).expect("rebuilt");
        let r: serde_json::Value = serde_json::from_str(&rebuilt).expect("parses");
        assert_eq!(r["metrics"][0]["single"], single_runs[0].p[0].expect("p"));
        assert_eq!(r["engines"]["single"]["comparable"], true);
        let rnotes = r["notes"].as_array().expect("notes");
        assert!(
            rnotes.iter().any(|n| n.as_str().unwrap_or("").starts_with("single: ")),
            "the single notes were dropped on rebuild"
        );
        assert!(r["charts"][0]["series"].as_array().unwrap().iter().any(|s| s["engine"] == "single"));
    }
}


