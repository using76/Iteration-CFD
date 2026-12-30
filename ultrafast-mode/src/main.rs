// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! `ofgpu-ultrafast <case.jsonc> [options]`, and `ofgpu-ultrafast verify`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use serde_json::{json, Value};

use ofgpu_ultrafast::case::{nine_digits, Behind, Case, Side, Skin, Thermal};
use ofgpu_ultrafast::device;
use ofgpu_ultrafast::history::{boiled, skin_columns, columns, gas_columns, heat_columns, layer_mixing, write_program, HeatRow, History, NEAR};
use ofgpu_ultrafast::loads::{Reader, Record};
use ofgpu_ultrafast::output::Writer;
use ofgpu_ultrafast::progress::{At, Progress};
use ofgpu_ultrafast::saturation::{Fluid, Phase, FLUIDS};
use ofgpu_ultrafast::solver::{check, Options, Solver};
use ofgpu_ultrafast::verify::{self, Ask, Ran};
use ofgpu_ultrafast::{fail, map, Error, Result};

const USAGE: &str = "usage: ofgpu-ultrafast <case.jsonc> [options]
       ofgpu-ultrafast verify <case.jsonc> ...   (what it takes: ofgpu-ultrafast verify)
       ofgpu-ultrafast map <case.jsonc> ...      (the case over ranges of values: ofgpu-ultrafast map)
       ofgpu-ultrafast fluid [<name> <Pa>]       (a fluid at saturation, as JSON; alone, the fluids)
  -cells nx ny nz   another mesh for the same box
  -coarsen N        1/N of the case's cells along each axis
  -maxCo C          largest Courant number of a flow step (default 2)
  -endTime T        s, instead of run.endTime
  -out DIR          where the results go (default: <case>_ultrafast beside the case)
  -write DT         write the fields every DT s (default: at the end alone)
  -noWrite          write nothing
  -reportEvery N    a line every N steps (default 100)
  -check            read the case, print it, say whether it can be run, stop;
                    needs no card
  -noGraph          launch the kernels one by one (slow; for tests)
  -device gpu|cpu   the NVIDIA card (default), or the processor's cores: the same
                    kernels, and no card and no driver is touched
  -threads N        of -device cpu: how many (default: the physical cores)";

struct Cli {
    case: PathBuf,
    cells: Option<[usize; 3]>,
    coarsen: usize,
    end: Option<f64>,
    out: Option<PathBuf>,
    write: Option<f64>,
    no_write: bool,
    every: i64,
    check: bool,
    o: Options,
}

fn parse(args: &[String]) -> Result<Cli> {
    let mut c = Cli {
        case: PathBuf::new(), cells: None, coarsen: 1, end: None, out: None, write: None, no_write: false, every: 100,
        check: false, o: Options::default(),
    };
    let mut it = args.iter();
    fn next<'a, T: std::str::FromStr>(it: &mut impl Iterator<Item = &'a String>, opt: &str) -> Result<T> {
        let w = it.next().ok_or_else(|| Error(format!("{opt} needs a value\n{USAGE}")))?;
        w.parse().map_err(|_| Error(format!("{opt}: \"{w}\" is not a value it takes")))
    }
    let positive = |v: f64, opt: &str| if v.is_finite() && v > 0.0 { Ok(v) } else { fail(format!("{opt}: {v} is not above zero")) };
    while let Some(a) = it.next() {
        match a.as_str() {
            "-cells" => c.cells = Some([next(&mut it, a)?, next(&mut it, a)?, next(&mut it, a)?]),
            "-coarsen" => c.coarsen = next::<usize>(&mut it, a)?.max(1),
            "-maxCo" => c.o.max_co = positive(next(&mut it, a)?, a)?,
            "-endTime" => c.end = Some(positive(next(&mut it, a)?, a)?),
            "-out" => c.out = Some(next(&mut it, a)?),
            "-write" => c.write = Some(positive(next(&mut it, a)?, a)?),
            "-noWrite" => c.no_write = true,
            "-reportEvery" => c.every = next::<i64>(&mut it, a)?.max(1),
            "-check" => c.check = true,
            "-noGraph" => c.o.graph = false,
            _ if device::option(a, || next(&mut it, a))? => {}
            _ if a.starts_with('-') => return fail(format!("{a}: no such option\n{USAGE}")),
            _ if c.case.as_os_str().is_empty() => c.case = a.into(),
            _ => return fail(format!("{a}: a second case\n{USAGE}")),
        }
    }
    if c.case.as_os_str().is_empty() {
        return fail(USAGE);
    }
    device::check()?;
    if c.cells.is_some() && c.coarsen > 1 {
        return fail("-cells beside -coarsen: state the mesh once");
    }
    Ok(c)
}

/// `ofgpu-ultrafast fluid`: what `vof.fluid` would give a case, for a program to
/// read. Touches no GPU.
fn fluid(args: &[String]) -> Result<Value> {
    let [name, pressure] = args else {
        if args.is_empty() {
            let one = |f: Fluid| {
                let ((t0, t1), (p0, p1)) = (f.temperatures(), f.pressures());
                json!({ "name": f.name(), "temperature": [t0, t1], "pressure": [p0, p1] })
            };
            return Ok(FLUIDS.map(one).to_vec().into());
        }
        return fail("fluid: a name and an absolute pressure, Pa, or nothing for the list of fluids");
    };
    let fluid = Fluid::named(name).map_err(Error)?;
    let p: f64 = pressure.parse().map_err(|_| Error(format!("fluid: \"{pressure}\" is not a pressure, Pa")))?;
    let s = fluid.at_pressure(p).map_err(Error)?;
    let n = nine_digits;
    let phase = |q: Phase| json!({ "rho": n(q.rho), "mu": n(q.mu), "cp": n(q.cp), "kappa": n(q.kappa) });
    Ok(json!({
        "name": name, "pressure": p, "TSat": n(s.t), "latentHeat": n(s.latent), "sigma": n(s.sigma), "molarMass": n(s.molar_mass),
        "beta": n(fluid.expansion(&s)), "liquid": phase(s.liquid), "vapour": phase(s.vapour),
    }))
}

/// A wall with a history in words.
fn behind(b: &Skin) -> String {
    let mut s = match b.behind {
        Behind::Held(t) => format!("held at {t} K"),
        Behind::Flux(q) => format!("{q} W/m2 from outside"),
        Behind::Film(h, t) => format!("{h} W/(m2 K) to {t} K outside"),
    };
    if b.capacity > 0.0 {
        s += &format!(", its own heat {} J/(m2 K) from {}", b.capacity, b.start.map_or("the fluid's temperature".into(), |t| format!("{t} K")));
    }
    s + if b.layer { ", the layer by the time the fluid is at it" } else { ", the layer by the cells" }
}

fn describe(case: &Case) {
    let ([nx, ny, nz], h) = (case.cells, case.spacing());
    println!("case {}: {nx} x {ny} x {nz} cells of {:.4} x {:.4} x {:.4} mm{}", case.name, 1e3 * h[0], 1e3 * h[1], 1e3 * h[2], if case.two_d() { ", 2-D" } else { "" });
    for i in 0..2 {
        println!("  {}: rho {} kg/m3, mu {} Pa s", case.phases[i], case.rho[i], case.mu[i]);
    }
    if let Some(f) = &case.fluid {
        println!(
            "  {} at {} Pa: saturated at {:.5} K, molar mass {:.5} g/mol; where each number comes from:",
            f.fluid.name(), f.pressure, f.at.t, 1e3 * f.at.molar_mass
        );
        for (key, value, unit, own) in &f.values {
            println!("    {key} = {value} {unit} ({})", if *own { "the case" } else { "the table" });
        }
    }
    let names = ["x-", "x+", "y-", "y+", "z-", "z+"];
    let sides: Vec<String> = (0..6)
        .map(|s| match case.sides[s] {
            Side::Wall => format!("{} wall", names[s]),
            Side::Open(p) => format!("{} open at {p} Pa", names[s]),
            Side::Empty => format!("{} empty", names[s]),
        })
        .collect();
    println!("  sides: {}", sides.join(", "));
    if let Some(t) = &case.tank {
        println!("  tank: {}", t.describe(case.min, case.max));
    }
    if let Some(q) = &case.heat {
        println!(
            "  phase change: the heat that reaches the surface over the latent heat {} J/kg, saturation at {} K; cp {:?} J/(kg K), \
             kappa {:?} W/(m K); the surface's thermal layer from its age, {} s at the start",
            q.latent, q.t_sat, q.cp, q.kappa, q.initial_age
        );
        println!(
            "  renewal of the surface where it breaks: {}",
            if q.renewal {
                "breaking, from the energy the liquid loses (Lamont and Scott). A wave that does not break gets none. Within about a factor \
                 of two of experiments on chaotic waves; too low for a surface that breaks weakly"
            } else {
                "none. If the surface breaks up the mass is far too low and depends on the mesh (in one tank 1.4 to 2.5 times that at rest on \
                 24 to 144 cells, where the other gives 19 to 24); vof.phaseChange.renewal \"breaking\", the default, is for that"
            }
        );
        println!(
            "  mixing of its layer by waves that do not break: {}",
            if q.mixing {
                "waves, the law of Ludwig, Dreyer and Hopfinger, from the liquid's kinetic energy. It comes from nine tests in small tanks and is \
                 for a layer that is still thin; known to about 15 %"
            } else {
                "none. Over long gentle motion too little heat reaches the surface (a shut tank of hydrogen lost 8 % of what it \
                 had been pressed up by, measured 29 %); vof.phaseChange.mixing \"waves\" is for that"
            }
        );
        let walls: Vec<String> = (0..6)
            .filter_map(|s| match q.sides[s] {
                Thermal::Insulated => None,
                Thermal::Held(t) => Some(format!("{} held at {t} K", names[s])),
                Thermal::Flux(q) => Some(format!("{} {q} W/m2 into the tank", names[s])),
                Thermal::Inflow(t) => Some(format!("{} lets in gas of {t} K", names[s])),
                Thermal::Behind(b) => Some(format!("{} {}", names[s], behind(&b))),
            })
            .collect();
        let walls = match (&case.tank, q.sides) {
            (None, _) => walls,
            (Some(t), sides) => {
                let mut v = match t.wall {
                    Thermal::Held(t) => vec![format!("the tank's wall held at {t} K")],
                    Thermal::Flux(q) => vec![format!("{q} W/m2 into the tank through its wall")],
                    Thermal::Behind(b) => vec![format!("the tank's wall {}", behind(&b))],
                    _ => Vec::new(),
                };
                v.extend((0..6).filter_map(|s| match sides[s] {
                    Thermal::Inflow(t) => Some(format!("{} lets in gas of {t} K", names[s])),
                    _ => None,
                }));
                v
            }
        };
        println!("  heat through the sides: {}", if walls.is_empty() { "none".into() } else { walls.join(", ") });
        if let Some(b) = &q.boiling {
            println!(
                "  boiling at the walls: NBS Technical Note 317's curve for a pool of saturated liquid, whatever the wall's direction and roughness; \
                 measurements scatter round it by a factor of two or three, more in nucleate boiling. The vapour is at the surface within the step. Liquid \
                 more than {} K above saturation at its depth is told of, not solved",
                b.bulk
            );
        }
    }
    if let Some(m) = &case.motion {
        println!("  {}", m.describe());
        for line in m.sea.iter().flat_map(|s| s.describe(case.end_time)) {
            println!("  {line}");
        }
    }
    for n in &case.notes {
        println!("  note: {n}");
    }
}

fn run(cli: &Cli) -> Result<Ran> {
    let mut case = Case::read(&cli.case)?;
    if let Some(c) = cli.cells {
        case.set_cells(c)?;
    } else if cli.coarsen > 1 {
        case.set_cells(case.cells.map(|n| n.div_ceil(cli.coarsen)))?;
    }
    if let Some(t) = cli.end {
        case.end_time = t;
        case.motion.iter_mut().for_each(|m| m.end_at(t));
    }
    if let Some(m) = &case.motion {
        m.check_end(case.end_time)?;
    }
    println!("program: {}", ofgpu_ultrafast::program_name());
    describe(&case);
    if let Some(p) = if cli.check { None } else { device::processor() } {
        println!("on the {p}");
    }
    if cli.check {
        check(&case)?;
        println!("the case can be run");
        return Ok(Ran::default());
    }
    let out = cli.out.clone().unwrap_or_else(|| {
        let stem = cli.case.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        cli.case.with_file_name(format!("{stem}_ultrafast"))
    });
    let setup = Instant::now();
    let mut s = Solver::new(case, cli.o)?;
    let cells: usize = s.case.cells.iter().product();
    println!(
        "device memory {:.0} MB, {:.0} bytes a cell; {} levels; {} nodes in the graph; set up in {:.2} s",
        s.memory() as f64 / 1e6,
        s.memory() as f64 / cells as f64,
        s.g.nlev,
        s.nodes(),
        setup.elapsed().as_secs_f64()
    );
    if s.case.tank.is_some() {
        println!("  {:.0} MB of it for the tank's shape: the open shares of the cells and faces and the surface at the wall", s.tank_memory() as f64 / 1e6);
    }
    let (mut history, mut writer) = (None, None);
    if !cli.no_write {
        std::fs::create_dir_all(&out).map_err(|e| Error(format!("{}: {e}", out.display())))?;
        history = Some(History::create(&out, &s.case)?);
        write_program(&out, &s.case, &cli.case.file_name().map(|n| n.to_string_lossy()).unwrap_or_default())?;
        writer = Some(Writer::new(&s, &out)?);
    }
    let mut loads = s.loads.as_ref().map(|m| Ok((Reader::new(&s.case), Record::create((!cli.no_write).then_some(&out), &s.case, m)?))).transpose()?;
    let mid = s.g.mid;
    let map = s.loads.clone();
    let end = s.case.end_time;
    let case = s.case.clone();
    let first = s.initial_row()?;
    let v0 = columns(&case, &first)[10];
    if let Some(h) = &mut history {
        h.row(&case, &first, v0)?;
    }
    if let (Some(w), Some(_)) = (&mut writer, cli.write) {
        w.write(&s, 0.0)?;
    }

    let clock = Instant::now();
    let (mut worst, mut fastest, mut volume, mut gone, mut co, mut most) = (0.0f64, 0.0f64, v0, 0.0f64, 0.0f64, 0.0f64);
    let cell = case.spacing().iter().product::<f64>();
    let mut n_write = 0u64;
    let mut walls = 0.0f64; // J through walls with a history
    let mut mixed = (0.0f64, 0.0f64); // of the layer's diffusivity over the molecular one: over time, s, and the largest
    let mut heat: Option<HeatRow> = None;
    let mut limit = case.heat.as_ref().and_then(|q| q.boiling.as_ref()).map(|b| b.bulk);
    let mut last = first;
    let mut progress = Progress::start();
    loop {
        n_write += 1;
        let stop = cli.write.map_or(end, |d| (d * n_write as f64).min(end));
        // A write less than a step from the end is the end's: a sliver of a step
        // would divide the rounding of the liquid by next to nothing (THEORY.md 6.2).
        let stop = if end - stop < (1e-9 * end).max(last.v[15]) { end } else { stop };
        s.run_with(stop, &mut |r, of| {
            if let (Some((reader, record)), Some(map)) = (&mut loads, &map) {
                record.row(&reader.row(&case, map, mid, of))?;
            }
            let v = columns(&case, r);
            if let Some(h) = &mut history {
                h.row(&case, r, v0)?;
            }
            heat = heat_columns(&case, r, v0);
            most = heat.map_or(most, |q| most.max(q.near));
            mixed = layer_mixing(&case, r).map_or(mixed, |m| (mixed.0 + m * r.v[15], mixed.1.max(m)));
            walls += skin_columns(&case, r).map_or(0.0, |w| w.0.iter().sum::<f64>() * r.v[15]);
            last = *r;
            if let Some(most) = limit.filter(|m| r.v[63] > *m) {
                println!(
                    "note: at {:.4} s there is liquid {:.3} K above saturation at its depth, more than vof.phaseChange.bulkSuperheat ({most} K): it would \
                     boil by itself, which is not solved; the run goes on, and says this once",
                    v[0], r.v[63]
                );
                limit = None;
            }
            (volume, gone) = (v[10], r.v[24] * cell);
            worst = worst.max(r.v[21]);
            fastest = fastest.max(r.v[18]);
            co = co.max(r.v[19]);
            progress.at(At { steps: r.v[22] as i64, t: v[0], end });
            if r.v[22] as i64 % cli.every == 0 || v[0] >= end {
                println!(
                    "step {:>6}  t {:.5}  dt {:.3e}  Co {:.2}  pressure {:>2} iterations, dt div u {:.1e}  max |U| {:.3}  volume {:+.1e}",
                    r.v[22], v[0], r.v[15], r.v[19], r.v[16], r.v[17], r.v[18], v[10] / v0 - 1.0
                );
            }
            Ok(())
        })?;
        if let Some(w) = &mut writer {
            if cli.write.is_some() || stop >= end {
                w.write(&s, stop)?;
            }
        }
        if stop >= end {
            break;
        }
    }
    let wall = clock.elapsed().as_secs_f64();
    progress.end();
    if let Some(h) = history {
        h.close()?;
    }
    if let Some(w) = writer {
        w.finish()?;
        println!("results in {}", out.display());
    }
    let t = s.totals;
    println!(
        "{} steps to t = {end} s in {wall:.3} s: {:.1} steps/s, {:.3e} cell updates/s",
        t.steps,
        t.steps as f64 / wall,
        t.steps as f64 * cells as f64 / wall
    );
    println!(
        "pressure: {:.2} iterations a step, at most {}; {} steps short of the tolerance",
        t.iterations as f64 / t.steps.max(1) as f64,
        t.most_iterations,
        t.unconverged
    );
    println!(
        "transport: at most {} substeps in a step, Courant number at most {co:.2}; max |U| {fastest:.3} m/s",
        2 * t.most_pairs
    );
    println!(
        "liquid volume: {:.2e} of it left through the open side, drift {:+.2e} beyond that; alpha at most {worst:.1e} outside [0, 1]; \
         nothing was clipped",
        gone / v0,
        (volume + gone + heat.map_or(0.0, |q| q.evaporated / case.rho[0])) / v0 - 1.0
    );
    if let Some(q) = heat {
        let breaks = if q.broke > 0.0 { "; the surface broke, so it depends on the cells and the step too" } else { "" };
        println!(
            "evaporated: {:.4e} kg, {:.3} % of the liquid a day on average; it holds for this motion and this age of the layer alone{}; \
             {:.1e} kg more is owed and not yet out of the volume; the heat over the latent heat is {:.4e} kg",
            q.evaporated,
            if v0 > 0.0 { 100.0 * 86400.0 * q.evaporated / (case.rho[0] * v0 * end) } else { 0.0 },
            breaks,
            q.owed,
            q.by_heat
        );
        println!(
            "  the surface passes the heat of a layer {:.3} s old; warmest liquid {:+.3} K from saturation; the vapour {} the surface at \
             {:.1e} m/s at most",
            q.age, q.warmest, if case.gas.is_some() { "left" } else { "left out of the flow would leave" }, q.left_out
        );
        if let (Some([p, t_sat, mass, t, ..]), Some([p0, sat0, mass0, ..])) = (gas_columns(&case, &last), gas_columns(&case, &first)) {
            println!(
                "gas space: {p0:.1} Pa at the start, {p:.1} at the end; saturation {sat0:.4} and {t_sat:.4} K; {mass0:.5e} and {mass:.5e} kg \
                 of gas, at {t:.4} K in the mean"
            );
            println!(
                "  the volumes made and given way to add up to {:.1e} of what the surface makes, at most; the gas's cells missed {:.2e} J in \
                 all, set right in all of the gas",
                last.v[51], last.v[52] * case.rho[1] * case.heat.as_ref().map_or(0.0, |q| q.cp[1]) * cell
            );
        }
        if let (Some(set), Some([.., vented, _, _])) = (case.gas.as_ref().and_then(|g| g.vent), gas_columns(&case, &last)) {
            if vented > 0.0 && v0 > 0.0 {
                println!(
                    "boil-off: {vented:.4e} kg vented at {set:.1} Pa in a run of {end} s, {:.3} % of the liquid a day; it holds for this motion and \
                     this age of the layer alone{}",
                    100.0 * 86400.0 * vented / (case.rho[0] * v0 * end),
                    breaks
                );
            } else if vented > 0.0 {
                println!("vent: {vented:.4e} kg let out at {set:.1} Pa in a run of {end} s");
            } else {
                println!("vent: shut all the time, the pressure did not pass {set:.1} Pa");
            }
        }
        if q.broke > 0.0 {
            println!("  the surface broke, for {:.2} s of {end} s; at the end the liquid loses {:.2e} W/kg, {:.2e} of it by breaking", q.broke, q.loss, q.breaking);
        } else {
            let near = if most > NEAR { ". That is near to breaking: most such runs hold with finer cells too, but one that breaks evaporates several times as much, so solve it again with cells of half the size" } else { "" };
            println!("  the surface did not break: at most it lost {most:.2} times what a wave that holds may lose{near}");
        }
        if case.heat.as_ref().is_some_and(|q| q.mixing) {
            println!("  waves mixed the liquid's layer: its diffusivity was {:.2} times the molecular one in the mean of time, {:.2} times at most", mixed.0 / end, mixed.1);
        }
        if let Some((_, Some(t), held)) = skin_columns(&case, &last) {
            println!("walls: {walls:.4e} J went through them into the fluid; at the end they are at {t:.4} K in the mean and hold {held:+.4e} J of their own from the start");
        }
        if let Some(b) = boiled(&case, &last) {
            println!("  {b:.4e} kg of what evaporated boiled at the walls");
        }
        if gone > 0.0 {
            println!("  liquid left through the open side: the kinetic energy per kg it had beyond the mean is counted as lost, and so is what the gas that rushed in for it brought; both may count as breaking, so the evaporation after the spill is too high rather than too low");
        }
    }
    if let Some((_, record)) = loads {
        for line in record.finish(&case, v0)? {
            println!("{line}");
        }
    }
    if t.launches > 0 {
        println!("{} launches", t.launches);
    }
    Ok(Ran { steps: t.steps, wall })
}

/// The plain run that `verify` compares: what the command line alone would do.
fn plain(q: &Ask) -> Result<Ran> {
    let o = Options { max_co: q.max_co, ..Options::default() };
    let (case, out) = (q.case.to_path_buf(), Some(q.out.to_path_buf()));
    run(&Cli { case, cells: Some(q.cells), coarsen: 1, end: Some(q.until), out, write: None, no_write: false, every: 100, check: false, o })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let done = if args.first().is_some_and(|a| a == "verify") {
        match verify::command(&args[1..], &plain) {
            Ok(true) => Ok(()),
            Ok(false) => fail("the comparison is not whole; the report says why"),
            Err(e) => Err(e),
        }
    } else if args.first().is_some_and(|a| a == "map") {
        match map::command(&args[1..], &plain) {
            Ok(true) => Ok(()),
            Ok(false) => fail("the map is not whole; map.csv says which rows are missing, failed or could not be checked"),
            Err(e) => Err(e),
        }
    } else if args.first().is_some_and(|a| a == "fluid") {
        fluid(&args[1..]).map(|v| println!("{v}"))
    } else {
        parse(&args).and_then(|cli| run(&cli)).map(drop)
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ofgpu-ultrafast: {e}");
            ExitCode::FAILURE
        }
    }
}
