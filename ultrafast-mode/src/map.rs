// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! `ofgpu-ultrafast map`: one case over every combination of ranges of its
//! numbers, several runs side by side in one process on one context
//! (THEORY.md 19), and a table of what each evaporated.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::case::{nine_digits, Case};
use crate::compare::SPILL;
use crate::history::{boiled, columns, gas_columns, heat_columns, layer_mixing, write_program, History, NEAR};
use crate::loads::{Reader, Record};
use crate::progress::{line, within, At, Due};
use crate::report::{figure, Lang};
use crate::device::{self, Device};
use crate::solver::{check, Options, Solver};
use crate::verify::{clock, comparable, deaf, listen, make_dir, mark, parse_case, read, write, Ask, Ran, STOP};
use crate::{fail, verify, Error, Result};

pub const USAGE: &str = "usage: ofgpu-ultrafast map <case.jsonc> -over <what>=<values> [-over ...] [options]
  -over WHAT=A:B:STEP   from A to B; WHAT=V1,V2,... takes a list. WHAT is
                          fill            the share of the tank the liquid fills at the start
                          roll.period     s; .amplitude: degrees, for surge, sway and heave m.
                                          surge, sway, heave, roll, pitch, yaw: x is the ship's length,
                                          across the picture in a 2-D case; the case states the harmonic
                          vof.pressure    or any other number of the case, by its place in the file:
                                          vof.motion.rotation.z[1].phase
  -cells nx ny nz       another mesh for the same box
  -endTime T            s, instead of run.endTime
  -maxCo C              largest Courant number of a flow step (default 2)
  -out DIR              where all of it goes (default: <case>_map beside the case)
  -beside N             runs side by side on the card (default 8; on the processor 1, for
                        each run has all of its threads)
  -histories            keep each run's case, tankHistory.csv and loads, in runs/
  -verify N             take the N rows that matter most, the largest, the middle one and
                        the one nearest to breaking first, to
    -with PATH          this ofgpu-vof, or
    -fine               this solver on cells of 1/1.5 the size
    -accurateCase FILE  ofgpu-vof's own case for the same tank; the values go into it too
  -lang ko|en           the language of map.md (default ko)
  -check                say how many runs it is and whether each can be run, stop; needs no card
  -device gpu|cpu, -threads N   as for a run
Ctrl-C keeps the rows that are done; the same command goes on with the others.";

/// Runs side by side unless told: THEORY.md 19.1.
const BESIDE: usize = 8;
const MOST_ROWS: usize = 10_000;
/// Fewer natural periods than these say little of a voyage.
const PERIODS: f64 = 5.0;
/// What names a file of the tank's motion, for the case is copied elsewhere.
const MOTION_FILES: [&str; 2] = ["/vof/motion/table", "/vof/motion/spectrum/rao"];
const SEED: &str = "vof.motion.spectrum.seed";
const MOVES: [&str; 6] = ["surge", "sway", "heave", "roll", "pitch", "yaw"];

/// The columns after the values; a figure that a run does not have is empty.
pub const FIGURES: [&str; 24] = [
    "trust", "warnings", "naturalPeriod", "time", "steps", "evaporatedMass", "meanRate", "peakRate", "peakRateAt", "borPerDay", "ventedMass",
    "pressureEnd", "largestAreaRatio", "brokenShare", "largestForce", "largestForceAt", "largestMoment", "largestMomentAt", "forceBalance", "lengthInTp",
    "breakingRatio", "liquidHeight", "layerMixing", "error",
];
/// What `-verify` adds after them: by whom, how far in time, the evaporated
/// mass there of this solver and of the other, their difference as a share of
/// the other's, the RMS distance of the centroids' paths over the excursion,
/// and what verify.csv says of the mass.
pub const CHECKED: [&str; 7] = ["checkedBy", "checkedTo", "checkedMass", "otherMass", "massApart", "pathApart", "verdict"];
/// Last: the number of the row whose run this one took its figures from, for
/// nothing moves in either and the rest is the same; and the program.
pub const LAST: [&str; 2] = ["sameRunAs", "program"];

struct Axis {
    name: String,
    values: Vec<f64>,
}

struct Cli {
    case: PathBuf,
    axes: Vec<Axis>,
    cells: Option<[usize; 3]>,
    end: Option<f64>,
    max_co: f64,
    out: Option<PathBuf>,
    beside: usize,
    histories: bool,
    verify: usize,
    with: Option<PathBuf>,
    fine: bool,
    accurate_case: Option<PathBuf>,
    lang: Lang,
    check: bool,
}

/// `fill=0.2:0.9:0.1` or `fill=0.2,0.5`.
fn axis(word: &str) -> Result<Axis> {
    let Some((name, list)) = word.split_once('=').filter(|(n, l)| !n.is_empty() && !l.is_empty()) else {
        return fail(format!("-over: \"{word}\"; it is <what>=<from>:<to>:<step> or <what>=<value>,<value>,..."));
    };
    let number = |w: &str| w.trim().parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| Error(format!("-over {name}: \"{w}\" is not a number")));
    let values = if list.contains(':') {
        let v = list.split(':').map(number).collect::<Result<Vec<_>>>()?;
        let [a, b, step] = v[..] else { return fail(format!("-over {name}: \"{list}\"; a range is <from>:<to>:<step>")) };
        let n = (b - a) / step;
        if !(step != 0.0 && n >= 0.0) {
            return fail(format!("-over {name}: no steps of {step} go from {a} to {b}"));
        }
        if n > MOST_ROWS as f64 {
            return fail(format!("-over {name}: more than {MOST_ROWS} values"));
        }
        (0..=(n + 1e-6) as usize).map(|i| nine_digits(a + i as f64 * step)).collect()
    } else {
        list.split(',').map(number).collect::<Result<Vec<_>>>()?
    };
    if let Some(i) = (1..values.len()).find(|i| values[..*i].contains(&values[*i])) {
        return fail(format!("-over {name}: {} is there twice", values[i]));
    }
    Ok(Axis { name: name.to_string(), values })
}

fn parse(args: &[String]) -> Result<Cli> {
    let mut c = Cli {
        case: PathBuf::new(), axes: Vec::new(), cells: None, end: None, max_co: 2.0, out: None, beside: 0, histories: false,
        verify: 0, with: None, fine: false, accurate_case: None, lang: Lang::Ko, check: false,
    };
    let mut it = args.iter();
    fn next<T: std::str::FromStr>(it: &mut std::slice::Iter<String>, opt: &str) -> Result<T> {
        let w = it.next().ok_or_else(|| Error(format!("{opt} needs a value\n{USAGE}")))?;
        w.parse().map_err(|_| Error(format!("{opt}: \"{w}\" is not a value it takes")))
    }
    let positive = |v: f64, opt: &str| if v.is_finite() && v > 0.0 { Ok(v) } else { fail(format!("{opt}: {v} is not above zero")) };
    while let Some(a) = it.next() {
        match a.as_str() {
            "-over" => {
                let x = axis(&next::<String>(&mut it, a)?)?;
                if c.axes.iter().any(|y| y.name == x.name) {
                    return fail(format!("-over {}: stated twice", x.name));
                }
                c.axes.push(x);
            }
            "-cells" => c.cells = Some([next(&mut it, a)?, next(&mut it, a)?, next(&mut it, a)?]),
            "-endTime" => c.end = Some(positive(next(&mut it, a)?, a)?),
            "-maxCo" => c.max_co = positive(next(&mut it, a)?, a)?,
            "-out" => c.out = Some(next(&mut it, a)?),
            "-beside" => c.beside = next::<usize>(&mut it, a)?.clamp(1, 64),
            "-histories" => c.histories = true,
            "-verify" => c.verify = next(&mut it, a)?,
            "-with" => c.with = Some(next(&mut it, a)?),
            "-fine" => c.fine = true,
            "-accurateCase" => c.accurate_case = Some(next(&mut it, a)?),
            "-check" => c.check = true,
            "-lang" => {
                c.lang = match next::<String>(&mut it, a)?.as_str() {
                    "ko" => Lang::Ko,
                    "en" => Lang::En,
                    l => return fail(format!("-lang: \"{l}\"; ko or en")),
                }
            }
            _ if device::option(a, || next(&mut it, a))? => {}
            _ if a.starts_with('-') => return fail(format!("{a}: no such option\n{USAGE}")),
            _ if c.case.as_os_str().is_empty() => c.case = a.into(),
            _ => return fail(format!("{a}: a second case\n{USAGE}")),
        }
    }
    if c.case.as_os_str().is_empty() || c.axes.is_empty() {
        return fail(format!("map needs a case and one -over at least\n{USAGE}"));
    }
    device::check()?;
    if c.beside == 0 {
        c.beside = if device::chosen() == Device::Cpu { 1 } else { BESIDE };
    }
    if (c.verify > 0) != (c.with.is_some() || c.fine) || c.with.is_some() && c.fine {
        return fail("-verify N goes with one of -with <ofgpu-vof> and -fine");
    }
    if c.accurate_case.is_some() && c.with.is_none() {
        return fail("-accurateCase is ofgpu-vof's; it goes with -with");
    }
    let rows = c.axes.iter().fold(1usize, |n, x| n.saturating_mul(x.values.len()));
    if rows > MOST_ROWS {
        return fail(format!("-over: {rows} combinations; at most {MOST_ROWS}"));
    }
    Ok(c)
}

/// Puts `value` where the case has a number.
fn put(case: &mut Value, name: &str, value: f64) -> Result<()> {
    let at = format!("/{}", name.replace('[', "/").replace(']', "").replace('.', "/"));
    match case.pointer_mut(&at) {
        Some(v) if v.is_number() => *v = json!(value),
        Some(_) => return fail(format!("-over {name}: what the case states there is no number")),
        None => return fail(format!("-over {name}: the case states no such number; write it in, and the map changes it")),
    }
    Ok(())
}

fn ship(case: &Case) -> Result<[usize; 3]> {
    crate::sea::ship_axes(case.up(), case.two_d())
        .ok_or_else(|| Error("-over: surge, sway, heave, roll, pitch and yaw need gravity along -y or -z; name the number by its place in the file".into()))
}

/// The one harmonic of a ship's move, as the place of its number in the file.
fn harmonic(v: &Value, case: &Case, name: &str, of: usize, what: &str) -> Result<String> {
    let axes = ship(case)?;
    let place = |m: usize| (if m < 3 { "translation" } else { "rotation" }, ["x", "y", "z"][axes[m % 3]]);
    let count = |m: usize| { let (k, x) = place(m); v["vof"]["motion"][k][x].as_array().map_or(0, Vec::len) };
    let (kind, axis) = place(of);
    match count(of) {
        1 => Ok(format!("vof.motion.{kind}.{axis}[0].{what}")),
        0 => {
            let has: Vec<&str> = (0..6).filter(|m| count(*m) > 0).map(|m| MOVES[m]).collect();
            let has = if has.is_empty() { "no harmonics at all".into() } else { has.join(", ") };
            fail(format!("-over {name}: the case states no harmonic for it (vof.motion.{kind}.{axis}); it states {has}"))
        }
        n => fail(format!("-over {name}: the case states {n} harmonics there; name one by its place, vof.motion.{kind}.{axis}[0].{what}")),
    }
}

/// The region that is the liquid at the start: one box that covers the tank
/// from its floor up to a level.
fn liquid(v: &Value, case: &Case, up: usize) -> Result<usize> {
    let regions = v["initial"]["regions"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let stated: Vec<usize> = (0..regions.len()).filter(|i| regions[*i].get("alpha").is_some()).collect();
    let covers = |r: &Value| {
        let of = |k: &str, d: usize| r["box"][k][d].as_f64().unwrap_or(f64::NAN);
        r["alpha"].as_f64() == Some(1.0) && (0..3).all(|d| of("min", d) <= case.min[d] && (d == up || of("max", d) >= case.max[d]))
    };
    match stated[..] {
        [i] if v["initial"]["alpha"].as_f64() == Some(0.0) && covers(&regions[i]) => Ok(i),
        _ => fail("-over fill: needs initial.alpha 0 and one region of alpha 1 whose box covers the tank from its floor; its top is what the map moves"),
    }
}

/// The case with a row's values in it, as text.
fn with_values(cli: &Cli, base: &Value, dir: &Path, row: &[f64], geometry: Option<&Case>) -> Result<(String, Case)> {
    let mut v = base.clone();
    if v.get("mesh").is_some_and(|m| m.get("path").is_some()) {
        let p = v["mesh"]["path"].as_str().unwrap_or_default();
        v["mesh"]["path"] = json!(std::path::absolute(dir.join(p)).map_err(|e| Error(e.to_string()))?);
    }
    for at in MOTION_FILES {
        if let Some(name) = v.pointer_mut(at) {
            let p = dir.join(name.as_str().unwrap_or_default());
            *name = json!(std::path::absolute(p).map_err(|e| Error(e.to_string()))?);
        }
    }
    let read = |v: &Value| match geometry {
        // ofgpu-vof's own case is not one that this solver reads
        Some(c) => Ok(c.clone()),
        None => Case::parse(&v.to_string(), dir),
    };
    let first = read(&v)?;
    let mut fill = None;
    for (a, value) in cli.axes.iter().zip(row) {
        let own = a.name.split_once('.').and_then(|(m, w)| Some((MOVES.iter().position(|x| *x == m)?, w)));
        match own {
            _ if a.name == "fill" => fill = Some(*value),
            Some((m, w)) if w == "period" || w == "amplitude" => put(&mut v, &harmonic(base, &first, &a.name, m, w)?, *value)?,
            Some(_) => return fail(format!("-over {}: a move has .period and .amplitude", a.name)),
            None => put(&mut v, &a.name, *value)?,
        }
    }
    if let Some(share) = fill {
        if !(share > 0.0 && share < 1.0) {
            return fail(format!("-over fill: {share}; the share of the tank is between 0 and 1"));
        }
        let case = read(&v)?;
        let Some(up) = case.up() else { return fail("-over fill: needs gravity along one axis, downwards") };
        let i = liquid(&v, &case, up)?;
        let regions = v["initial"]["regions"].as_array_mut().expect("looked at above");
        let old = regions[i]["box"]["max"][up].clone();
        let new = json!(nine_digits(case.filled(up, share)));
        // a temperature stated for the liquid or for the gas moves with it
        for r in regions.iter_mut() {
            for end in ["min", "max"] {
                if r["box"][end][up].as_f64() == old.as_f64() {
                    r["box"][end][up] = new.clone();
                }
            }
        }
    }
    if let Some(n) = cli.cells.filter(|_| geometry.is_none()) {
        v["mesh"]["cells"] = json!(n);
    }
    if let Some(t) = cli.end {
        v["run"]["endTime"] = json!(t);
    }
    let text = serde_json::to_string_pretty(&v).map_err(|e| Error(e.to_string()))?;
    let case = match geometry {
        Some(c) => c.clone(),
        None => Case::parse(&text, dir)?,
    };
    if let Some(m) = &case.motion {
        m.check_end(case.end_time)?;
    }
    Ok((text, case))
}

fn stopped<T>() -> Result<T> {
    fail("stopped")
}

/// The largest mean of a rate over a `window` of time, and when that window
/// ends, from what was made in all by each time.
pub fn peak_rate(made: &[(f64, f64)], window: f64) -> Option<(f64, f64)> {
    let mut from = 0;
    let mut most: Option<(f64, f64)> = None;
    for (t, m) in made {
        let start = t - window;
        if start < made[0].0 - 1e-9 * window {
            continue;
        }
        while from + 1 < made.len() && made[from + 1].0 <= start {
            from += 1;
        }
        let (a, b) = (made[from], made[(from + 1).min(made.len() - 1)]);
        let then = if b.0 > a.0 { a.1 + (start - a.0).max(0.0) / (b.0 - a.0) * (b.1 - a.1) } else { a.1 };
        let rate = (m - then) / window;
        if most.is_none_or(|(r, _)| rate > r) {
            most = Some((rate, *t));
        }
    }
    most
}

/// One run: its figures in the order of [`FIGURES`]. `dir`: where its files go;
/// `under`: where it is, for the thread that tells of all.
fn solve(case: Case, max_co: f64, dir: Option<&Path>, under: &dyn Fn(At)) -> Result<Vec<String>> {
    let mut s = Solver::new(case, Options { max_co, ..Options::default() })?;
    let mut history = dir.map(|d| History::create(d, &s.case)).transpose()?;
    dir.map(|d| write_program(d, &s.case, "case.jsonc")).transpose()?;
    let map = s.loads.clone();
    let mut loads = map.as_ref().map(|m| Ok((Reader::new(&s.case), Record::create(dir, &s.case, m)?))).transpose()?;
    let (mid, end, case) = (s.g.mid, s.case.end_time, s.case.clone());
    let first = s.initial_row()?;
    let v0 = columns(&case, &first)[10];
    let cell = case.spacing().iter().product::<f64>();
    if let Some(h) = &mut history {
        h.row(&case, &first, v0)?;
    }
    let (w1, still) = case.still(v0);
    let still = still * cell;
    let (mut last, mut largest, mut hottest, mut near) = (first, 0.0f64, 0.0f64, 0.0f64);
    let (mut made, mut mixed) = (vec![(0.0, 0.0)], 0.0);
    let done = s.run_with(end, &mut |r, of| {
        if STOP.load(Ordering::Relaxed) {
            return stopped();
        }
        if let (Some((reader, record)), Some(map)) = (&mut loads, &map) {
            record.row(&reader.row(&case, map, mid, of))?;
        }
        if let Some(h) = &mut history {
            h.row(&case, r, v0)?;
        }
        let heat = heat_columns(&case, r, v0);
        largest = largest.max(heat.map_or_else(|| columns(&case, r)[14], |q| q.area));
        if let Some(q) = heat {
            made.push((r.v[0], q.evaporated));
            near = near.max(q.near);
        }
        mixed += layer_mixing(&case, r).unwrap_or(0.0) * r.v[15];
        hottest = hottest.max(r.v[63]);
        last = *r;
        under(At { steps: r.v[22] as i64, t: r.v[0], end });
        Ok(())
    });
    if done.is_err() {
        s.gpu.sync()?; // steps are still under way, and their memory is about to go
    }
    done?;
    if let Some(h) = history {
        h.close()?;
    }
    let natural = if w1 > 0.0 { Some(2.0 * std::f64::consts::PI / w1) } else { None };
    let most = loads.as_ref().and_then(|(_, r)| r.most(&case, v0));
    if let Some((_, record)) = loads {
        record.finish(&case, v0)?;
    }
    let heat = heat_columns(&case, &last, v0);
    let (gas, gas0) = (gas_columns(&case, &last), gas_columns(&case, &first));
    let vented = case.gas.as_ref().and_then(|g| g.vent).and(gas).map(|g| g[5]);
    let kg = heat.map(|q| q.evaporated);
    let per_day = |m: f64| if v0 > 0.0 { 100.0 * 86400.0 * m / (case.rho[0] * v0 * end) } else { 0.0 };
    let bor = if case.gas.is_some() { vented } else { kg }.map(per_day);
    let peak = natural.and_then(|w| peak_rate(&made, w)).filter(|_| heat.is_some());

    let mut warnings = Vec::new();
    let mut warn = |yes: bool, code: &'static str| if yes { warnings.push(code) };
    warn(heat.is_some_and(|q| q.broke > 0.0), "surfaceBroke");
    warn(heat.is_some_and(|q| q.broke == 0.0 && near > NEAR), "nearBreaking");
    let rises = gas.zip(gas0).is_some_and(|(a, b)| a[0] > b[0]);
    warn(rises && boiled(&case, &last).is_some_and(|b| b > 0.0), "closedAndBoiling");
    warn(natural.is_none_or(|w| end < PERIODS * w * (1.0 - 1e-9)), "underFivePeriods");
    let sea = case.motion.as_ref().and_then(|m| m.sea.as_ref());
    warn(sea.is_some_and(|s| s.short(end)), "underHundredTp");
    warn(case.heat.as_ref().and_then(|q| q.boiling.as_ref()).is_some_and(|b| hottest > b.bulk), "liquidTooWarm");
    warn(v0 > 0.0 && last.v[24] * cell > SPILL * v0, "spilled");
    warn(s.totals.unconverged > 0, "pressureShort");

    let say = |v: Option<f64>| v.map(|v| format!("{v:e}")).unwrap_or_default();
    // Near to breaking is a note: most such runs hold on finer cells too (THEORY.md 9.4).
    let trust = if warnings.iter().all(|w| *w == "nearBreaking") { "yes" } else { "no" };
    Ok(vec![
        trust.into(), warnings.join(";"), say(natural), end.to_string(), s.totals.steps.to_string(), say(kg), say(kg.map(|m| m / end)),
        say(peak.map(|p| p.0)), say(peak.map(|p| p.1)), say(bor), say(vented), say(gas.map(|g| g[0])),
        say((still > 0.0).then(|| largest / still)), say(heat.map(|q| q.broke / end)),
        say(most.map(|m| m.0.value)), say(most.map(|m| m.0.t)), say(most.map(|m| m.1.value)), say(most.map(|m| m.1.t)),
        say(most.map(|m| m.2.worst.value)), say(sea.map(|s| end / s.tp)), say(heat.map(|_| near)), say(case.stands().map(|s| s.0)),
        say(layer_mixing(&case, &last).map(|_| mixed / end)), String::new(),
    ])
}

/// What a run that failed leaves in its row.
fn failed(why: &str) -> Vec<String> {
    let mut v = vec![String::new(); FIGURES.len()];
    v[0] = "failed".into();
    v[FIGURES.len() - 1] = why.split_whitespace().collect::<Vec<_>>().join(" ");
    v
}

struct Row {
    values: Vec<f64>,
    name: String,
    key: String,
    text: String,
    case: Option<Case>,
    figures: Option<Vec<String>>,
    checked: Option<Vec<String>>,
    /// The row whose run is this one's too.
    of: Option<usize>,
}

/// What a case in which nothing moves is but for the numbers of its motion:
/// two with the same are one run.
fn still(text: &str) -> Option<String> {
    let mut v: Value = serde_json::from_str(text).ok()?;
    let motion = v.pointer_mut("/vof/motion")?.as_object_mut()?;
    motion.remove("rampTime");
    for kind in ["translation", "rotation"] {
        for h in motion.get_mut(kind).and_then(Value::as_object_mut).into_iter().flat_map(|k| k.values_mut()).filter_map(Value::as_array_mut).flatten() {
            (h["period"], h["phase"]) = (json!(1), json!(0));
        }
    }
    Some(v.to_string())
}

/// Gives the figures and files of a run to all the rows it is the run of.
fn share(cli: &Cli, rows: &mut [Row], out: &Path) -> Result<()> {
    let pairs: Vec<(usize, usize)> = rows.iter().enumerate().filter_map(|(i, r)| Some((i, r.of?))).collect();
    // The first may have been another's before the ranges were changed.
    let both = pairs.iter().map(|(i, of)| (*i, *of)).chain(pairs.iter().map(|(i, of)| (*of, *i)));
    for (from, to) in both {
        if rows[to].figures.is_some() || rows[from].figures.is_none() {
            continue;
        }
        if cli.histories && rows[from].word("trust") != "failed" {
            let [a, b] = [from, to].map(|i| out.join("runs").join(&rows[i].name));
            make_dir(&b)?;
            for e in std::fs::read_dir(&a).map_err(|e| Error(format!("{}: {e}", a.display())))? {
                let name = e.map_err(|e| Error(e.to_string()))?.file_name();
                std::fs::copy(a.join(&name), b.join(&name)).map_err(|e| Error(format!("{}: {e}", b.join(&name).display())))?;
            }
            write(&b.join("case.jsonc"), rows[to].text.as_bytes())?;
        }
        rows[to].figures = rows[from].figures.clone();
    }
    Ok(())
}

impl Row {
    fn get(&self, name: &str) -> Option<f64> {
        self.word(name).parse().ok()
    }
    fn word(&self, name: &str) -> &str {
        let of = |list: &[&str], v: &Option<Vec<String>>| Some((list.iter().position(|n| *n == name)?, v.is_some()));
        match (of(&FIGURES, &self.figures), of(&CHECKED, &self.checked)) {
            (Some((i, true)), _) => &self.figures.as_ref().expect("asked")[i],
            (_, Some((i, true))) => &self.checked.as_ref().expect("asked")[i],
            _ => "",
        }
    }
}

/// `map.csv`'s text: the rows that are done, in the order of the values.
fn csv(axes: &[Axis], rows: &[Row]) -> String {
    let quoted = |w: &str| if w.contains([',', '"']) { format!("\"{}\"", w.replace('"', "\"\"")) } else { w.to_string() };
    let names = axes.iter().map(|a| a.name.as_str());
    let mut s = ["run"].into_iter().chain(names).chain(FIGURES).chain(CHECKED).chain(LAST).collect::<Vec<_>>().join(",") + "\n";
    let none = vec![String::new(); CHECKED.len()];
    for (i, r) in rows.iter().enumerate() {
        let Some(f) = &r.figures else { continue };
        let words = f.iter().chain(r.checked.as_ref().unwrap_or(&none)).map(|w| quoted(w));
        let last = [r.of.map(|o| (o + 1).to_string()).unwrap_or_default(), crate::program_name()];
        let line: Vec<String> = [(i + 1).to_string()].into_iter().chain(r.values.iter().map(f64::to_string)).chain(words).chain(last).collect();
        s += &(line.join(",") + "\n");
    }
    s
}

/// Puts a file in the place of another at once, so that no reader sees half.
fn replace(p: &Path, text: &str) -> Result<()> {
    let new = p.with_extension("new");
    write(&new, text.as_bytes())?;
    std::fs::rename(&new, p).map_err(|e| Error(format!("{}: {e}; is it open in another program?", p.display())))
}

/// Runs the command; `true` if every row is there and none failed.
pub fn command(args: &[String], plain: &dyn Fn(&Ask) -> Result<Ran>) -> Result<bool> {
    let cli = parse(args)?;
    let out = cli.out.clone().unwrap_or_else(|| {
        let stem = cli.case.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        cli.case.with_file_name(format!("{stem}_map"))
    });
    let bytes = read(&cli.case)?;
    let dir = cli.case.parent().unwrap_or(Path::new("")).to_path_buf();
    let base = parse_case(&bytes)?;
    // A wrong path is told before any waiting.
    let theirs = cli.accurate_case.as_deref().map(|p| parse_case(&read(p)?)).transpose()?;
    let solver = cli.with.as_deref().map(|p| read(p).map(|b| mark(&b))).transpose()?;
    let mut table = Vec::new();
    for name in MOTION_FILES.iter().filter_map(|at| base.pointer(at)?.as_str()) {
        table.extend(read(&dir.join(name))?);
    }
    let mine = std::env::current_exe().map_err(|e| Error(e.to_string())).and_then(|p| read(&p))?;
    // Rows of the card and of the processor differ in their last digits.
    let on = if device::chosen() == Device::Cpu { " cpu" } else { "" };
    let same = format!("{} {} {} {:?} {:?} {}{on}", mark(&mine), mark(&bytes), mark(&table), cli.cells, cli.end, cli.max_co);

    let mut rows = Vec::new();
    let mut count = vec![0usize; cli.axes.len()];
    loop {
        let values: Vec<f64> = cli.axes.iter().zip(&count).map(|(a, i)| a.values[*i]).collect();
        let name = cli.axes.iter().zip(&values).map(|(a, v)| format!("{}={v}", a.name.replace(['[', ']'], ""))).collect::<Vec<_>>().join("_");
        rows.push(Row { key: mark(format!("{same} {name}").as_bytes()), values, name, text: String::new(), case: None, figures: None, checked: None, of: None });
        // the last axis goes round first
        let Some(d) = (0..count.len()).rev().find(|d| count[*d] + 1 < cli.axes[*d].values.len()) else { break };
        count[d] += 1;
        count[d + 1..].fill(0);
    }
    for r in &mut rows {
        // A row that cannot be a case is a wrong command, but for what the
        // case itself refuses at these values.
        match with_values(&cli, &base, &dir, &r.values, None) {
            Ok((text, case)) => (r.text, r.case) = (text, Some(case)),
            Err(e) if e.0.starts_with("-over") => return Err(e),
            Err(e) => r.figures = Some(failed(&e.0)),
        }
    }
    let mut seen: HashMap<String, usize> = HashMap::new();
    for i in 0..rows.len() {
        let holds = rows[i].case.as_ref().and_then(|c| c.motion.as_ref()).is_some_and(|m| m.still());
        let Some(k) = holds.then(|| still(&rows[i].text)).flatten() else { continue };
        let first = *seen.entry(k).or_insert(i);
        rows[i].of = (first != i).then_some(first);
    }
    let twins = rows.iter().filter(|r| r.of.is_some()).count();
    let Some(case) = rows.iter().find_map(|r| r.case.clone()) else {
        return fail(rows[0].word("error").to_string());
    };
    if cli.with.is_some() {
        comparable(&case, theirs.is_some())?;
    }
    println!("map of {}: {} runs of {} x {} x {} cells to {} s", case.name, rows.len() - twins, case.cells[0], case.cells[1], case.cells[2], case.end_time);
    if twins > 0 {
        println!("  {} rows: in {twins} of them nothing moves, as in one before that is the same else; its run is theirs too", rows.len());
    }
    for a in &cli.axes {
        println!("  {}: {}", a.name, a.values.iter().map(f64::to_string).collect::<Vec<_>>().join(", "));
    }
    if let Some(s) = case.motion.as_ref().and_then(|m| m.sea.as_ref()) {
        println!("  the first of them:");
        s.describe(case.end_time).iter().for_each(|l| println!("    {l}"));
    }
    for n in &case.notes {
        println!("  note: {n}");
    }
    let inside = |c: &Case| {
        let up = c.up().unwrap_or(1);
        let level = |r: &crate::case::Region| (r.max[up] - c.min[up]) / c.spacing()[up];
        c.regions.iter().filter(|r| r.alpha == Some(1.0)).any(|r| (level(r) - level(r).round()).abs() > 1e-3 && r.max[up] < c.max[up])
    };
    let off = rows.iter().filter(|r| r.case.as_ref().is_some_and(inside)).count();
    if cli.with.is_some() && off > 0 {
        println!("  note: in {off} of them the liquid's level lies inside a cell. ofgpu-vof fills whole cells and starts from another volume there: a check may come to no verdict");
    }
    if cli.check {
        let mut bad = 0;
        for r in rows.iter_mut().filter(|r| r.of.is_none()) {
            if let Some(e) = r.case.as_ref().and_then(|c| check(c).err()) {
                r.figures = Some(failed(&e.0));
            }
            if r.figures.is_some() {
                bad += 1;
                println!("  {}: {}", r.name, r.word("error"));
            }
        }
        for line in periods(&cli, &rows) {
            println!("  {line}");
        }
        let runs = rows.len() - twins;
        println!("{} of {runs} can be run", runs - bad);
        return Ok(bad == 0);
    }

    make_dir(&out)?;
    let journal = Journal(out.join("map.jsonl"));
    let found = journal.read();
    let known = rows.iter().filter(|r| r.figures.is_some()).count();
    for r in &mut rows {
        let old = found.get(&r.key);
        let files = !cli.histories || out.join("runs").join(&r.name).join("tankHistory.csv").is_file();
        if let Some(f) = old.and_then(|o| o.0.as_ref()).filter(|f| f.len() == FIGURES.len() && r.figures.is_none() && (files || f[0] == "failed")) {
            r.figures = Some(f.clone());
        }
    }
    share(&cli, &mut rows, &out)?;
    let before = rows.iter().filter(|r| r.figures.is_some()).count() - known;
    if before > 0 {
        println!("{before} of them are done already: {}", journal.0.display());
    }
    listen();
    let whole = run_all(&cli, &mut rows, &out, &journal);
    let halted = STOP.load(Ordering::SeqCst);
    deaf();
    whole?;

    if cli.verify > 0 && !halted {
        let by = solver.unwrap_or_else(|| "fine".into());
        let wanted = chosen(&rows, cli.verify);
        for (nth, i) in wanted.iter().copied().enumerate() {
            let r = &mut rows[i];
            let key = format!("{} {by} {}", r.key, theirs.as_ref().map_or(String::new(), |t| mark(t.to_string().as_bytes())));
            r.checked = match found.get(&key).and_then(|o| o.1.clone()).filter(|c| c.len() == CHECKED.len()) {
                Some(c) => Some(c),
                None => {
                    println!("\nchecking {}", r.name);
                    let c = within(&format!("check {} of {}", nth + 1, wanted.len()), || compared(&cli, r, &out, theirs.as_ref(), plain));
                    if c.0 {
                        journal.add(&json!({ "key": key, "checked": c.1 }))?;
                    }
                    Some(c.1)
                }
            };
            replace(&out.join("map.csv"), &csv(&cli.axes, &rows))?;
        }
    }
    replace(&out.join("map.csv"), &csv(&cli.axes, &rows))?;
    write(&out.join("map.md"), report(&cli, &typed(args), &case, &rows).as_bytes())?;
    let (done, bad) = (rows.iter().filter(|r| r.figures.is_some()).count(), rows.iter().filter(|r| r.word("trust") == "failed").count());
    println!("{done} of {} rows, {bad} of them failed: {} and {}", rows.len(), out.join("map.csv").display(), out.join("map.md").display());
    if halted {
        println!("stopped; the same command goes on with the other {}", rows.len() - done);
    }
    let unsure = rows.iter().filter(|r| r.word("verdict") == "withheld" || r.word("verdict").starts_with("failed")).count();
    if unsure > 0 {
        println!("{unsure} of the checks came to nothing; {} says why", out.join("verify").display());
    }
    Ok(done == rows.len() && bad + unsure == 0)
}

/// The natural period at each fill, or at the case's own, with the plates
/// counted as a run counts them, and how many of them the run is long; then that
/// along and across the ship.
fn periods(cli: &Cli, rows: &[Row]) -> Vec<String> {
    let at = cli.axes.iter().position(|a| a.name == "fill");
    let mut out: Vec<String> = Vec::new();
    for r in rows.iter().filter(|r| r.figures.is_none()) {
        let Some((c, (height, volume))) = r.case.as_ref().and_then(|c| Some((c, c.stands()?))) else { continue };
        let w1 = c.still(volume).0;
        let of = at.map_or("the liquid".to_string(), |a| format!("fill={}", r.values[a]));
        let head = format!("natural period, {of} ({height} m high): ");
        let line = if w1 > 0.0 {
            let period = 2.0 * std::f64::consts::PI / w1;
            let short = if c.end_time < PERIODS * period * (1.0 - 1e-9) { format!(", fewer than {PERIODS}") } else { String::new() };
            format!("{head}{period:.4} s; the run is {:.1} of them{short}", c.end_time / period)
        } else {
            format!("{head}none")
        };
        // other axes change neither, or a line tells each period there is
        if out.contains(&line) {
            continue;
        }
        out.push(line);
        let ship = crate::sea::ship_axes(c.up(), c.two_d());
        for (d, w) in c.ways(volume) {
            let axis = ["x", "y", "z"][d];
            let way = match ship.map(|s| s.iter().position(|a| *a == d)) {
                Some(Some(0)) => format!("along the ship ({axis})"),
                Some(Some(1)) => format!("across the ship ({axis})"),
                _ => format!("along {axis}"),
            };
            let long = if w > 0.0 && w == w1 { ", the longest" } else { "" };
            let period = if w > 0.0 { format!("{:.4} s{long}", 2.0 * std::f64::consts::PI / w) } else { "none".into() };
            let line = format!("natural period {way}, {of} ({height} m high): {period}");
            if !out.contains(&line) {
                out.push(line);
            }
        }
    }
    out
}

/// What is done, a line of JSON a row: a line cut short is no line.
struct Journal(PathBuf);
type Done = (Option<Vec<String>>, Option<Vec<String>>);

impl Journal {
    fn read(&self) -> HashMap<String, Done> {
        let mut out: HashMap<String, Done> = HashMap::new();
        for line in std::fs::read_to_string(&self.0).unwrap_or_default().lines() {
            let Ok(v) = serde_json::from_str::<Value>(line) else { continue };
            let list = |k: &str| serde_json::from_value::<Vec<String>>(v[k].clone()).ok();
            let Some(key) = v["key"].as_str() else { continue };
            out.insert(key.to_string(), (list("figures"), list("checked")));
        }
        out
    }
    fn add(&self, v: &Value) -> Result<()> {
        use std::io::Write;
        let f = std::fs::OpenOptions::new().create(true).append(true).open(&self.0);
        // the line end first, for the file may end in a line cut short
        f.and_then(|mut f| f.write_all(format!("\n{v}").as_bytes())).map_err(|e| Error(format!("{}: {e}", self.0.display())))
    }
}

/// Solves the rows that have no figures yet.
fn run_all(cli: &Cli, rows: &mut [Row], out: &Path, journal: &Journal) -> Result<()> {
    let left: VecDeque<usize> = (0..rows.len()).filter(|i| rows[*i].figures.is_none() && rows[*i].of.is_none()).collect();
    let n = left.len();
    if n == 0 {
        return Ok(());
    }
    // Held as long as the map takes: the runs share it, and starting it anew
    // is most of what a run alone costs.
    let _context = device::context()?;
    let work: Vec<(usize, Case, Option<PathBuf>)> = left.iter().map(|i| {
        let r = &rows[*i];
        let dir = cli.histories.then(|| out.join("runs").join(&r.name));
        if let Some(d) = &dir {
            make_dir(d)?;
            write(&d.join("case.jsonc"), r.text.as_bytes())?;
        }
        Ok((*i, r.case.clone().expect("a row without figures is a case"), dir))
    }).collect::<Result<_>>()?;
    let queue = Mutex::new(work.into_iter().collect::<VecDeque<_>>());
    let beside = cli.beside.min(n);
    // Of each of them the run it is at, by its place among the `n`, and where that is.
    let (busy, under) = (AtomicUsize::new(beside), (0..beside).map(|_| Mutex::new(None)).collect::<Vec<Mutex<Option<(usize, At)>>>>());
    let place: HashMap<usize, usize> = left.iter().enumerate().map(|(k, i)| (*i, k + 1)).collect();
    let (send, results) = channel::<(usize, Result<Vec<String>>)>();
    let start = Instant::now();
    println!("{n} to run, {beside} side by side; Ctrl-C keeps what is done");
    std::thread::scope(|scope| {
        for u in &under {
            let (send, queue, busy, place) = (send.clone(), &queue, &busy, &place);
            let set = move |v| *u.lock().unwrap_or_else(|e| e.into_inner()) = v;
            scope.spawn(move || {
                while !STOP.load(Ordering::SeqCst) {
                    let Some((i, case, dir)) = queue.lock().unwrap_or_else(|e| e.into_inner()).pop_front() else { break };
                    let r = solve(case.clone(), cli.max_co, dir.as_deref(), &|at| set(Some((place[&i], at))));
                    set(None);
                    // No room beside the others: later, with fewer of them.
                    if r.as_ref().is_err_and(|e| e.0.contains("OUT_OF_MEMORY")) && busy.load(Ordering::SeqCst) > 1 {
                        queue.lock().unwrap_or_else(|e| e.into_inner()).push_front((i, case, dir));
                        break;
                    }
                    if STOP.load(Ordering::SeqCst) && r.is_err() || send.send((i, r)).is_err() {
                        break;
                    }
                }
                busy.fetch_sub(1, Ordering::SeqCst);
            });
        }
        drop(send);
        let (mut done, mut told, mut saved) = (0, 0.0, 0.0);
        let at = || under.iter().filter_map(|u| *u.lock().unwrap_or_else(|e| e.into_inner()));
        let left = |done: usize, now: f64| {
            let part: f64 = at().map(|(_, a)| a.t / a.end).sum();
            clock(now * (n as f64 / (done as f64 + part).max(1e-3) - 1.0).max(0.0))
        };
        let mut due = Due::new();
        loop {
            let got = results.recv_timeout(Duration::from_millis(200));
            let now = start.elapsed().as_secs_f64();
            // Of those side by side the one that began first.
            due.take(at().min_by_key(|(k, _)| *k));
            if let Some((k, a)) = due.now(now) {
                eprintln!("{}", line(&a, Some(&format!("run {k} of {n}"))));
            }
            match got {
                Ok((i, r)) => {
                    done += 1;
                    let lasting = !r.as_ref().is_err_and(|e| e.0.contains("CUDA"));
                    let r = r.unwrap_or_else(|e| failed(&e.0));
                    if lasting {
                        journal.add(&json!({ "key": rows[i].key, "name": rows[i].name, "program": crate::program_name(), "figures": r }))?;
                    }
                    rows[i].figures = Some(r);
                    share(cli, rows, out)?;
                    let r = &rows[i];
                    let what = match r.word("trust") {
                        "failed" => format!("failed: {}", r.word("error")),
                        _ => ["evaporatedMass", "borPerDay", "largestForce"].iter().zip(["kg evaporated", "% a day", "N"])
                            .filter_map(|(k, u)| r.get(k).map(|v| format!("{} {u}", figure(v)))).chain([r.word("warnings").to_string()])
                            .filter(|w| !w.is_empty()).collect::<Vec<_>>().join(", "),
                    };
                    println!("[{done}/{n}] {}: {what}; about {} left", r.name.replace('_', " "), left(done, now));
                    told = now;
                    // A reader may hold it open; the last one, after the loop, tells.
                    if now - saved > 2.0 {
                        saved = now;
                        let _ = replace(&out.join("map.csv"), &csv(&cli.axes, rows));
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    if now - told > (now / 10.0).clamp(5.0, 60.0) {
                        told = now;
                        println!("  {done} of {n} done, {} gone, about {} left", clock(now), left(done, now));
                    }
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        let wall = start.elapsed().as_secs_f64();
        println!("{done} runs in {wall:.1} s: {:.0} an hour", 3600.0 * done as f64 / wall);
        Ok(())
    })
}

/// The figure that the map is about: what the tank loses a day where the gas
/// can leave, else what evaporated, else the force or the surface.
fn main_figure(rows: &[Row]) -> &'static str {
    ["borPerDay", "evaporatedMass", "largestForce"].into_iter().find(|k| rows.iter().any(|r| r.get(k).is_some())).unwrap_or("largestAreaRatio")
}

/// The rows by a figure, the largest first; those without it are left out.
fn by(rows: &[Row], key: &str) -> Vec<usize> {
    let mut v: Vec<(usize, f64)> = rows.iter().enumerate().filter_map(|(i, r)| Some((i, r.get(key)?))).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v.into_iter().map(|p| p.0).collect()
}

/// The row nearest to breaking: of those that did not break the one with the
/// largest `breakingRatio`, or the one that broke for the shortest time. A case
/// without phase change has no such ratio, and there it is the steepest wave.
fn nearest(rows: &[Row]) -> Option<usize> {
    let whole = |i: &usize| rows[*i].get("brokenShare").is_none_or(|b| b == 0.0);
    let key = if rows.iter().any(|r| r.get("breakingRatio").is_some()) { "breakingRatio" } else { "largestAreaRatio" };
    by(rows, key).into_iter().find(whole).or_else(|| by(rows, "brokenShare").pop())
}

/// The `n` rows to check: the largest, the middle one, the one nearest to
/// breaking, then the next largest.
fn chosen(rows: &[Row], n: usize) -> Vec<usize> {
    let order = by(rows, main_figure(rows));
    let mut out: Vec<usize> = Vec::new();
    let order: Vec<usize> = order.into_iter().filter(|i| rows[*i].of.is_none()).collect();
    let first = [order.first().copied(), order.get(order.len() / 2).copied(), nearest(rows).map(|i| rows[i].of.unwrap_or(i))];
    for i in first.into_iter().flatten().chain(order) {
        if out.len() < n && !out.contains(&i) {
            out.push(i);
        }
    }
    out
}

/// `verify` on a row: whether it is to be kept, and [`CHECKED`].
fn compared(cli: &Cli, r: &Row, out: &Path, theirs: Option<&Value>, plain: &dyn Fn(&Ask) -> Result<Ran>) -> (bool, Vec<String>) {
    let by = if cli.fine { "fine" } else { "ofgpu-vof" };
    let run = || -> Result<Vec<String>> {
        let dir = out.join("verify").join(&r.name);
        make_dir(&dir)?;
        let file = dir.join("case.jsonc");
        write(&file, r.text.as_bytes())?;
        let mut args: Vec<String> = vec![file.display().to_string(), "-out".into(), dir.display().to_string(), "-maxCo".into(), cli.max_co.to_string()];
        args.extend(["-lang".to_string(), cli.lang.of(["ko", "en"]).to_string()]);
        if let (Some(v), Some(p)) = (theirs, &cli.accurate_case) {
            let own = dir.join("accurateCase.jsonc");
            write(&own, with_values(cli, v, p.parent().unwrap_or(Path::new("")), &r.values, r.case.as_ref())?.0.as_bytes())?;
            args.extend(["-accurateCase".to_string(), own.display().to_string()]);
        }
        match &cli.with {
            Some(p) => args.extend(["-with".to_string(), p.display().to_string()]),
            None => args.push("-fine".into()),
        }
        let whole = verify::command(&args, plain)?;
        let text = String::from_utf8_lossy(&read(&dir.join("verify.csv"))?).into_owned();
        let line = |name: &str| text.lines().map(|l| l.split(',').collect::<Vec<_>>()).find(|w| w[0] == name && w.len() == 11 && w[10] != "notCompared");
        let (mass, path) = (line("evaporatedMass"), line("centroidPath"));
        let word = |w: &Option<Vec<&str>>, i: usize| w.as_ref().map(|w| w[i].to_string()).unwrap_or_default();
        let share = |w: &Option<Vec<&str>>| w.as_ref().and_then(|w| Some(w[4].parse::<f64>().ok()? / w[5].parse::<f64>().ok()?)).map(|v| format!("{v:e}")).unwrap_or_default();
        let to = if mass.is_some() { word(&mass, 9) } else { word(&path, 9) };
        let verdict = if !whole { "withheld".into() } else if mass.is_some() { word(&mass, 10) } else { word(&path, 10) };
        Ok(vec![by.into(), to, word(&mass, 2), word(&mass, 3), share(&mass), word(&path, 6), verdict])
    };
    match run() {
        Ok(v) => (v[6] != "withheld", v),
        Err(e) => {
            println!("not checked: {e}");
            let mut v = vec![String::new(); CHECKED.len()];
            (v[0], v[6]) = (by.into(), format!("failed: {}", e.0.split_whitespace().collect::<Vec<_>>().join(" ")));
            (false, v)
        }
    }
}

/// The name of a figure and its unit, for a reader.
fn named(key: &str) -> [&'static str; 2] {
    match key {
        "borPerDay" => ["하루 증발률, %/일", "boil-off, % a day"],
        "evaporatedMass" => ["증발량, kg", "evaporated mass, kg"],
        "peakRate" => ["가장 빠른 증발, kg/s", "fastest evaporation, kg/s"],
        "largestForce" => ["가장 큰 힘, N", "largest force, N"],
        "largestMoment" => ["가장 큰 모멘트, N m", "largest moment, N m"],
        "largestAreaRatio" => ["수면 넓이의 최대 비율", "largest area over that at rest"],
        "pressureEnd" => ["끝의 압력, Pa", "pressure at the end, Pa"],
        "naturalPeriod" => ["고유 주기, s", "natural period, s"],
        "brokenShare" => ["부서진 시간의 비율", "share of the time broken"],
        "breakingRatio" => ["부서짐에 가까운 정도(1이면 부서짐)", "nearness to breaking (1 breaks)"],
        "layerMixing" => ["파도가 섞은 온도층의 열 확산, 분자 확산의 몇 배(시간 평균)", "diffusivity of the layer that waves mix over the molecular one, mean of time"],
        _ => ["", ""],
    }
}

/// A warning in a few words, for a table.
fn reason(code: &str) -> [&'static str; 2] {
    match code {
        "surfaceBroke" => ["수면이 부서짐", "the surface broke"],
        "nearBreaking" => ["부서짐에 가까움", "near to breaking"],
        "closedAndBoiling" => ["밀폐된 채 벽에서 끓음", "boiled while closed"],
        "underFivePeriods" => ["고유 주기 다섯 번보다 짧음", "under five natural periods"],
        "underHundredTp" => ["파도의 피크 주기 100번보다 짧음", "under 100 peak periods of the sea"],
        "liquidTooWarm" => ["액체가 너무 뜨거움", "liquid too warm"],
        "spilled" => ["액체가 넘침", "liquid spilled"],
        _ => ["압력을 오차까지 풀지 못함", "pressure short of its tolerance"],
    }
}

fn warning(code: &str) -> [&'static str; 2] {
    match code {
        "surfaceBroke" => [
            "수면이 부서졌습니다. 증발량은 잘해야 두 배 안팎으로 맞고, 약하게 부서지면 열 배 넘게 적을 수 있습니다.",
            "the surface broke: the mass is good to a factor of two at best, and may be ten times too low where it breaks weakly",
        ],
        "nearBreaking" => [
            "수면이 부서지지는 않았지만 부서짐에 가까웠습니다(`breakingRatio` 0.5 초과). 대부분은 셀을 줄여도 부서지지 않지만, 부서지면 몇 배 더 증발합니다. 셀 크기를 반으로 줄여 다시 풀어 확인하십시오.",
            "the surface did not break but came near to it (`breakingRatio` over 0.5): most such runs hold with finer cells too, but one that breaks evaporates several times as much; solve it again with cells of half the size",
        ],
        "closedAndBoiling" => [
            "밀폐 탱크의 압력이 오르는 동안 벽에서 끓었습니다. 비등 곡선은 압력이 일정한 풀의 것이라 이런 때의 근거가 없습니다.",
            "a closed tank boiled at its walls while its pressure rose; the boiling curve is that of a pool at a constant pressure, with nothing measured behind it here",
        ],
        "underFivePeriods" => [
            "고유 주기의 다섯 배보다 짧게 돌렸거나 고유 주기가 없습니다. 출렁임이 자리잡기 전이라 항해의 값이 아닙니다.",
            "the run is shorter than five natural periods, or there is none: the sloshing has not settled, and the figures are not those of a voyage",
        ],
        "underHundredTp" => [
            "파도의 피크 주기 100개보다 짧게 돌렸습니다. 이 바다 상태의 최댓값에 이르지 못한 값이며, 씨앗(`seed`)을 바꾸면 크게 달라집니다.",
            "the run is shorter than 100 peak periods of the sea: its largest values are not those of the sea state, and change much from seed to seed",
        ],
        "liquidTooWarm" => [
            "액체가 그 깊이의 포화 온도보다 `bulkSuperheat` 넘게 뜨거워졌습니다. 액체 속에서 끓는 것은 풀지 않습니다.",
            "liquid passed saturation at its depth by more than `bulkSuperheat`; boiling inside the liquid is not solved",
        ],
        "spilled" => [
            "액체가 열린 쪽으로 넘쳐 나갔습니다. 그 자리로 밀려든 기체의 에너지도 부서짐으로 잡히므로, 넘친 뒤의 증발량은 실제보다 적기보다 많게 나옵니다.",
            "liquid left through the open side; the gas that rushes in for it counts as breaking, so the evaporation after the spill is too high rather than too low",
        ],
        _ => ["압력을 정해진 오차까지 풀지 못한 스텝이 있습니다.", "in some steps the pressure was not solved to its tolerance"],
    }
}

/// Mean and standard deviation, the latter of two values at least.
fn spread(v: &[f64]) -> (f64, Option<f64>) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    (mean, (v.len() > 1).then(|| (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()))
}

/// The command as it was typed, on one line, but for `-out`: that is where the
/// report lies. What has a space in it stands in double quotes.
fn typed(args: &[String]) -> String {
    let mut line = "ofgpu-ultrafast map".to_string();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "-out" {
            it.next();
        } else if a.is_empty() || a.contains(char::is_whitespace) {
            line += &format!(" \"{a}\"");
        } else {
            line += &format!(" {a}");
        }
    }
    line
}

/// `map.md`.
fn report(cli: &Cli, command: &str, case: &Case, rows: &[Row]) -> String {
    let l = cli.lang;
    let mut s = String::new();
    let mut put = |line: &str| {
        s.push_str(line);
        s.push('\n');
    };
    let key = main_figure(rows);
    let title = l.of(named(key));
    let (done, bad): (Vec<&Row>, Vec<&Row>) = rows.iter().filter(|r| r.figures.is_some()).partition(|r| r.word("trust") != "failed");
    let held = done.iter().filter(|r| r.word("trust") == "yes").count();
    let near = done.iter().filter(|r| r.word("trust") == "yes" && !r.word("warnings").is_empty()).count();
    let near = if near > 0 { l.of([format!("(그 가운데 {near}개는 부서짐에 가까움)"), format!(" ({near} of them near to breaking)")]) } else { String::new() };
    let mesh = crate::report::mesh(case.cells, None);
    put(&format!("# {}: {}\n", l.of(["지도", "Map"]), case.name));
    put(&l.of([
        format!("조합 {}개 가운데 {}개를 풀었습니다({mesh} 셀, 각각 {} s까지). 값을 믿을 수 있는 것은 {held}개{near}, 실패한 것은 {}개입니다.\n", rows.len(), done.len(), case.end_time, bad.len()),
        format!("{} of {} combinations were solved ({mesh} cells, to {} s each). The figures of {held} can be trusted{near}; {} failed.\n", done.len(), rows.len(), case.end_time, bad.len()),
    ]));
    let twins = rows.iter().filter(|r| r.of.is_some()).count();
    if twins > 0 {
        put(&l.of([
            format!("움직임의 크기가 모두 0인 조건은 나머지가 같으면 한 번만 풀었습니다. {twins}개 줄은 `map.csv`의 `sameRunAs`에 적힌 줄의 값입니다.\n"),
            format!("Conditions in which nothing moves are solved once where the rest is the same: {twins} rows have the figures of the row that `sameRunAs` of `map.csv` names.\n"),
        ]));
    }
    put(&format!("`program`: {}\n", crate::program_name()));
    put(&format!("`command`: `{command}`\n"));
    put(l.of(["| 바꾼 값 | |\n|---|---|", "| varied | |\n|---|---|"]));
    for a in &cli.axes {
        put(&format!("| `{}` | {} |", a.name, a.values.iter().map(f64::to_string).collect::<Vec<_>>().join(", ")));
    }

    put(&format!("\n## {}\n", l.of(["가장 나쁜 조건", "The worst conditions"])));
    let names = cli.axes.iter().map(|a| format!("`{}`", a.name)).collect::<Vec<_>>().join(" | ");
    let dashes = "|---".repeat(cli.axes.len());
    let show = |v: Option<f64>| v.map(figure).unwrap_or("-".into());
    let values = |r: &Row| r.values.iter().map(f64::to_string).collect::<Vec<_>>().join(" | ");
    put(&format!("| {} | {names} | {} | {} |\n|---{dashes}|---|---|", l.of(["무엇이", "what"]), l.of(["값", "value"]), l.of(["믿을 수 있는가", "to be trusted"])));
    let yes = |r: &Row| {
        let word = l.of(if r.word("trust") == "yes" { ["예", "yes"] } else { ["아니요", "no"] });
        match r.word("warnings") {
            "" => word.to_string(),
            codes => format!("{word} ({})", codes.split(';').map(|w| l.of(reason(w))).collect::<Vec<_>>().join(", ")),
        }
    };
    for k in ["borPerDay", "evaporatedMass", "peakRate", "pressureEnd", "largestForce", "largestMoment", "largestAreaRatio", "breakingRatio", "brokenShare", "layerMixing"] {
        if let Some(r) = by(rows, k).first().map(|i| &rows[*i]).filter(|r| r.get(k).is_some_and(|v| v != 0.0)) {
            put(&format!("| {} | {} | {} | {} |", l.of(named(k)), values(r), show(r.get(k)), yes(r)));
        }
    }
    let order = by(rows, key);
    if order.len() > 1 {
        put(&l.of([format!("\n큰 순서로 다섯({title}):\n"), format!("\nThe five largest ({title}):\n")]));
        put(&format!("| {names} | {title} | {} | {} |\n{dashes}|---|---|---|", l.of(named("naturalPeriod")), l.of(["믿을 수 있는가", "to be trusted"])));
        for i in order.iter().take(5) {
            put(&format!("| {} | {} | {} | {} |", values(&rows[*i]), show(rows[*i].get(key)), show(rows[*i].get("naturalPeriod")), yes(&rows[*i])));
        }
    }

    put(&format!("\n## {}\n", l.of(["두 값씩 본 표", "Two values at a time"])));
    put(&l.of([
        format!("{title}. 나머지 값에 걸쳐 가장 큰 것을 적었습니다. `*`는 그 값을 믿을 수 없다는 표시, `-`는 값이 없다는 표시입니다.\n"),
        format!("{title}: the largest over the other values. `*` marks a figure that cannot be trusted, `-` one that is not there.\n"),
    ]));
    let cell = |fits: &dyn Fn(&Row) -> bool| {
        let most = by(rows, key).into_iter().map(|i| &rows[i]).find(|r| fits(r));
        most.map_or("-".into(), |r| format!("{}{}", show(r.get(key)), if r.word("trust") == "yes" { "" } else { " *" }))
    };
    // seeds beside another axis have a table of their own
    let seeds = cli.axes.iter().position(|a| a.name == SEED);
    let shown: Vec<usize> = (0..cli.axes.len()).filter(|a| cli.axes.len() == 1 || seeds != Some(*a)).collect();
    if let [one] = shown[..] {
        put(&format!("| `{}` | {title} |\n|---|---|", cli.axes[one].name));
        for v in &cli.axes[one].values {
            put(&format!("| {v} | {} |", cell(&|r| r.values[one] == *v)));
        }
        put("");
    }
    for (i, &a) in shown.iter().enumerate() {
        for &b in &shown[i + 1..] {
            // the longer one goes down the page
            let (down, over) = if cli.axes[a].values.len() < cli.axes[b].values.len() { (b, a) } else { (a, b) };
            let head: Vec<String> = cli.axes[over].values.iter().map(f64::to_string).collect();
            put(&format!("| `{}` \\ `{}` | {} |\n|---{}|", cli.axes[down].name, cli.axes[over].name, head.join(" | "), "|---".repeat(head.len())));
            for v in &cli.axes[down].values {
                let line: Vec<String> = cli.axes[over].values.iter().map(|w| cell(&|r| r.values[down] == *v && r.values[over] == *w)).collect();
                put(&format!("| **{v}** | {} |", line.join(" | ")));
            }
            put("");
        }
    }

    if let Some(at) = seeds.filter(|a| cli.axes[*a].values.len() > 1) {
        put(&format!("## {}\n", l.of(["씨앗에 따른 흩어짐", "The spread over the seeds"])));
        put(l.of([
            "같은 바다 상태를 씨앗만 바꾸어 다시 푼 것들의 평균과 표준 편차(n - 1로 나눔)입니다.\n",
            "The same sea state solved again with another seed each time: mean and standard deviation (over n - 1).\n",
        ]));
        let others = |r: &Row| r.values.iter().enumerate().filter(|(i, _)| *i != at).map(|(_, v)| *v).collect::<Vec<_>>();
        let names: String = cli.axes.iter().filter(|a| a.name != SEED).map(|a| format!(" `{}` |", a.name)).collect();
        put(&format!(
            "| {} |{names} {} |\n|---{}|---|---|---|---|---|",
            l.of(["무엇이", "what"]), l.of(["개수 | 평균 | 표준 편차 | 최소 | 최대", "runs | mean | standard deviation | least | largest"]), "|---".repeat(cli.axes.len() - 1)
        ));
        for k in [Some(key), Some("largestForce").filter(|k| *k != key)].into_iter().flatten() {
            for r in rows.iter().filter(|r| r.values[at] == cli.axes[at].values[0]) {
                let v: Vec<f64> = rows.iter().filter(|q| others(q) == others(r)).filter_map(|q| q.get(k)).collect();
                if v.is_empty() {
                    continue;
                }
                let (mean, spread) = spread(&v);
                let words: String = others(r).iter().map(|v| format!(" {v} |")).collect();
                let (lo, hi) = v.iter().fold((f64::MAX, f64::MIN), |m, v| (m.0.min(*v), m.1.max(*v)));
                put(&format!("| {} |{words} {} | {} | {} | {} | {} |", l.of(named(k)), v.len(), figure(mean), show(spread), figure(lo), figure(hi)));
            }
        }
        put("");
    }

    let checked: Vec<&Row> = rows.iter().filter(|r| r.checked.is_some()).collect();
    if !checked.is_empty() {
        put(&format!("## {}\n", l.of(["다른 계산과 비교", "Against another run"])));
        put(l.of(if cli.fine {
            ["같은 솔버를 더 잘게 나눈 격자로 돌려 비교했습니다. 검증이 아니라 격자에 얼마나 흔들리는지입니다.\n", "The same solver on finer cells: how far the answer depends on the cells, not a verification.\n"]
        } else {
            ["`ofgpu-vof`로 같은 조건을 풀어 비교했습니다. 보고서는 `verify/`에 있습니다.\n", "`ofgpu-vof` solved the same conditions; its reports are in `verify/`.\n"]
        }));
        put(&format!("| {names} | {} |\n{dashes}|---|---|---|---|---|", l.of(["여기 증발량, kg | 상대, kg | 차이, % | 무게중심 경로 차이, % | 판정", "mass here, kg | the other's, kg | apart, % | centroid's path apart, % | verdict"])));
        for r in &checked {
            let share = |k: &str| show(r.get(k).map(|v| 100.0 * v));
            put(&format!("| {} | {} | {} | {} | {} | {} |", values(r), show(r.get("checkedMass")), show(r.get("otherMass")), share("massApart"), share("pathApart"), r.word("verdict")));
        }
        put("");
    }
    if !bad.is_empty() {
        put(&format!("## {}\n", l.of(["실패한 것", "What failed"])));
        for r in bad.iter().take(20) {
            put(&format!("- {}: {}", r.name.replace('_', " "), r.word("error")));
        }
        if bad.len() > 20 {
            put(&l.of([format!("- 그 밖에 {}개. `map.csv`의 `error`에 이유가 있습니다.", bad.len() - 20), format!("- {} more; `map.csv` has the reasons in `error`.", bad.len() - 20)]));
        }
        put("");
    }

    put(&format!("## {}\n", l.of(["이 숫자가 말하지 않는 것", "What these numbers do not hold for"])));
    let mut seen: Vec<&str> = Vec::new();
    for w in done.iter().flat_map(|r| r.word("warnings").split(';')).filter(|w| !w.is_empty()) {
        if !seen.contains(&w) {
            seen.push(w);
        }
    }
    seen.sort_unstable();
    for w in seen {
        let n = done.iter().filter(|r| r.word("warnings").split(';').any(|x| x == w)).count();
        put(&l.of([format!("- {}, {n}개: {}", reason(w)[0], warning(w)[0]), format!("- {}, {n} rows: {}", reason(w)[1], warning(w)[1])]));
    }
    if case.heat.is_some() {
        put(l.of([
            "- 하루 증발률은 이 짧은 운동의 평균을 하루로 늘린 것입니다. 시작할 때의 온도와 수면 열 경계층의 나이에 매여 있으므로 항해의 증발률로 인용하지 마십시오.",
            "- A figure a day is the mean of this short motion drawn out to a day. It hangs on the temperatures and the age of the surface's layer at the start: do not quote it as the boil-off of a voyage.",
        ]));
        put(l.of([
            "- 가장 빠른 증발은 고유 주기 하나에 걸친 평균의 최댓값입니다. 처음부터 얇은 층(`initialAge` 0)으로 시작하면 첫 주기가 가장 빠르기 쉽습니다(`peakRateAt`).",
            "- The fastest evaporation is the largest mean over one natural period. A run that starts with a new layer (`initialAge` 0) tends to have it in its first period (`peakRateAt`).",
        ]));
        if case.heat.as_ref().is_some_and(|q| q.mixing) {
            put(l.of([
                "- 부서지지 않는 파도가 표면 온도층을 섞는 몫(`mixing`)이 들어 있습니다. 작은 탱크의 측정 아홉 개에서 나온 식이라 큰 배의 탱크에서는 확인되지 않았고, `ofgpu-vof`에는 없습니다. 섞은 정도는 `map.csv`의 `layerMixing`입니다.",
                "- What waves that do not break mix into the surface's layer (`mixing`) is in these figures: a law from nine measurements in small tanks, not tested in a ship's, and not in `ofgpu-vof`. `layerMixing` of `map.csv` says how much it was.",
            ]));
        }
    } else {
        put(l.of([
            "- 증발을 풀지 않은 케이스라 수면이 부서졌는지는 재지 않았습니다.",
            "- The case has no phase change, so nothing tells whether the surface broke.",
        ]));
    }
    if case.loads.is_some() {
        put(l.of([
            "- 힘과 모멘트는 탱크 벽 전체의 합입니다. 파도가 벽을 때리는 압력의 봉우리는 셀에 따라 달라지므로 이 지도에 없습니다.",
            "- Force and moment are sums over all of the tank's walls. Peaks of pressure where a wave hits depend on the cells and are not in this map.",
        ]));
    }
    put(&l.of([
        format!("- 모두 {mesh} 셀 한 격자에서 나온 값입니다. 격자에 따라 얼마나 달라지는지는 `-verify`가 고른 행에서만 봅니다."),
        format!("- All of it is from one mesh of {mesh} cells; how far it depends on the mesh is seen only in the rows `-verify` takes."),
    ]));
    put(l.of([
        "- `naturalPeriod`는 탱크의 긴 쪽으로 출렁이는 주기입니다. 짧은 쪽으로 흔드는 운동은 그보다 짧은 다른 고유 주기를 만납니다. 운동의 주기가 고유 주기에 가까운 곳에서는 값이 급히 변하므로 표의 사이값을 어림하지 마십시오.",
        "- `naturalPeriod` is that of the slosh along the tank's longer way; a motion across it meets another, shorter one. Near a natural period the figures change fast: do not interpolate the tables there.",
    ]));
    s
}
