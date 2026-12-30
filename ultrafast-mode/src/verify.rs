// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! `ofgpu-ultrafast verify`: this solver, then `ofgpu-vof` on the same case in
//! a process of its own, or this solver on finer cells, and a report of how
//! far the two agree. It reads what the runs wrote and changes neither.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError, Sender};
use std::time::{Duration, Instant, SystemTime};

use serde_json::{json, Value};

use crate::case::{strip_jsonc, write_numbers, Case};
use crate::compare::{compare, Table, ALIKE, ALIKE_OWN_CASE};
use crate::progress::{is_line, part, within, Due};
use crate::report::{self, Lang, Report, Side};
use crate::sea::Sea;
use crate::{fail, Error, Result};

pub const USAGE: &str = "usage: ofgpu-ultrafast verify <case.jsonc> -with <ofgpu-vof> [options]
       ofgpu-ultrafast verify <case.jsonc> -fine [options]
  -with PATH              check against this ofgpu-vof
  -fine                   check against this solver on cells of 1/1.5 the size
  -until T                s, instead of run.endTime
  -cells nx ny nz         this solver's mesh (default: the case's)
  -accurateCells nx ny nz ofgpu-vof's mesh (default: the case's)
  -accurateCase FILE      ofgpu-vof's own case for the same tank; a case with
                          vof.tank needs it, for ofgpu-vof does not know the key
  -maxCo C                this solver's largest Courant number (default 2)
  -out DIR                where all of it goes (default: <case>_verify beside the case)
  -lang ko|en             the report's language (default ko)
  -device gpu|cpu, -threads N   as for a run; of this solver alone
Ctrl-C stops ofgpu-vof; what was compared until then is reported.";

/// What the caller's plain run is asked for, and what it tells.
pub struct Ask<'a> {
    pub case: &'a Path,
    pub cells: [usize; 3],
    pub until: f64,
    pub max_co: f64,
    pub out: &'a Path,
}
#[derive(Debug, Clone, Copy, Default)]
pub struct Ran {
    pub steps: i64,
    /// s of wall time in the time loop alone.
    pub wall: f64,
}

struct Cli {
    case: PathBuf,
    with: Option<PathBuf>,
    fine: bool,
    until: Option<f64>,
    cells: Option<[usize; 3]>,
    accurate: Option<[usize; 3]>,
    accurate_case: Option<PathBuf>,
    max_co: f64,
    out: Option<PathBuf>,
    lang: Lang,
}

fn parse(args: &[String]) -> Result<Cli> {
    let mut c = Cli {
        case: PathBuf::new(), with: None, fine: false, until: None, cells: None, accurate: None, accurate_case: None, max_co: 2.0, out: None, lang: Lang::Ko,
    };
    let mut it = args.iter();
    fn next<T: std::str::FromStr>(it: &mut std::slice::Iter<String>, opt: &str) -> Result<T> {
        let w = it.next().ok_or_else(|| Error(format!("{opt} needs a value\n{USAGE}")))?;
        w.parse().map_err(|_| Error(format!("{opt}: \"{w}\" is not a value it takes")))
    }
    let positive = |v: f64, opt: &str| if v.is_finite() && v > 0.0 { Ok(v) } else { fail(format!("{opt}: {v} is not above zero")) };
    while let Some(a) = it.next() {
        match a.as_str() {
            "-with" => c.with = Some(next(&mut it, a)?),
            "-fine" => c.fine = true,
            "-until" => c.until = Some(positive(next(&mut it, a)?, a)?),
            "-cells" => c.cells = Some([next(&mut it, a)?, next(&mut it, a)?, next(&mut it, a)?]),
            "-accurateCells" => c.accurate = Some([next(&mut it, a)?, next(&mut it, a)?, next(&mut it, a)?]),
            "-accurateCase" => c.accurate_case = Some(next(&mut it, a)?),
            "-maxCo" => c.max_co = positive(next(&mut it, a)?, a)?,
            "-out" => c.out = Some(next(&mut it, a)?),
            "-lang" => {
                c.lang = match next::<String>(&mut it, a)?.as_str() {
                    "ko" => Lang::Ko,
                    "en" => Lang::En,
                    l => return fail(format!("-lang: \"{l}\"; ko or en")),
                }
            }
            _ if crate::device::option(a, || next(&mut it, a))? => {}
            _ if a.starts_with('-') => return fail(format!("{a}: no such option\n{USAGE}")),
            _ if c.case.as_os_str().is_empty() => c.case = a.into(),
            _ => return fail(format!("{a}: a second case\n{USAGE}")),
        }
    }
    crate::device::check()?;
    if c.case.as_os_str().is_empty() || c.with.is_some() == c.fine {
        return fail(format!("verify needs a case and one of -with and -fine\n{USAGE}"));
    }
    if c.fine && (c.accurate.is_some() || c.accurate_case.is_some()) {
        return fail("-accurateCells and -accurateCase are ofgpu-vof's; -fine makes its own mesh");
    }
    if c.accurate.is_some() && c.accurate_case.is_some() {
        return fail("-accurateCells beside -accurateCase: that case states its own mesh");
    }
    Ok(c)
}

/// FNV-1a, 64 bits: tells one file from another, no more.
pub(crate) fn mark(bytes: &[u8]) -> String {
    format!("{:016x}", bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3)))
}

pub(crate) fn read(p: &Path) -> Result<Vec<u8>> {
    std::fs::read(p).map_err(|e| Error(format!("{}: {e}", p.display())))
}
pub(crate) fn write(p: &Path, bytes: &[u8]) -> Result<()> {
    std::fs::write(p, bytes).map_err(|e| Error(format!("{}: {e}", p.display())))
}
pub(crate) fn make_dir(p: &Path) -> Result<()> {
    std::fs::create_dir_all(p).map_err(|e| Error(format!("{}: {e}", p.display())))
}

/// A program by its contents: neither solver counts its builds.
fn version(p: &Path) -> Result<String> {
    let bytes = read(p)?;
    let when = std::fs::metadata(p).and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok());
    let day = when.map(|d| format!(", {} UTC", report::day(d.as_secs()))).unwrap_or_default();
    Ok(format!("{} ({:.1} MB{day})", mark(&bytes), bytes.len() as f64 / 1e6))
}

/// Whether this build of `ofgpu-vof` knows the law of a breaking surface: the
/// name of its column is then in the program's text. Asked before the run, for
/// a build without the law refuses `renewal`, and one with it has a default.
fn knows_renewal(p: &Path) -> Result<bool> {
    let name = b"breakingLoss";
    Ok(read(p)?.windows(name.len()).any(|w| w == name))
}

/// Refuses what `ofgpu-vof` has no law for; `own`: it has a case of its own for
/// the same tank.
pub(crate) fn comparable(case: &Case, own: bool) -> Result<()> {
    if case.gas.is_some() {
        return fail(
            "vof.gasSpace: ofgpu-vof holds the pressure of a tank constant and cannot follow this one, whose gas has a pressure of its own; \
             -fine compares this case with this solver's own run on finer cells",
        );
    }
    if crate::wall::with_history(case) {
        return fail(
            "patches: ofgpu-vof does not know externalConvection, \"layer\" and \"wall\" in T, or boiling at a wall, and solves another problem; -fine compares this \
             case with this solver's own run on finer cells",
        );
    }
    if case.expansion.is_some() {
        return fail(
            "vof.buoyancy: ofgpu-vof has no buoyancy inside a phase and solves another problem; -fine compares this case with this solver's \
             own run on finer cells",
        );
    }
    if case.tank.is_some() && !own {
        return fail(
            "ofgpu-vof does not know vof.tank, so it cannot read this case. Give it a case of its own for the same tank, on a mesh whose \
             cells the wall cuts, with -accurateCase <file> (ofgpu-generate-mesh -cutcell makes such a mesh), or use -fine, which shows \
             how far the answer depends on the cells",
        );
    }
    Ok(())
}

/// Runs the command; `true` if the two runs were compared as far as was asked.
pub fn command(args: &[String], plain: &dyn Fn(&Ask) -> Result<Ran>) -> Result<bool> {
    let cli = parse(args)?;
    let out = cli.out.clone().unwrap_or_else(|| {
        let stem = cli.case.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        cli.case.with_file_name(format!("{stem}_verify"))
    });
    let bytes = read(&cli.case)?;
    let theirs = cli.accurate_case.as_deref().map(read).transpose()?;
    // A wrong path is told before any waiting.
    let solver = cli.with.as_deref().map(|p| Ok::<_, Error>((p, version(p)?))).transpose()?;
    make_dir(&out)?;
    for old in ["verify.md", "verify.csv"] {
        let _ = std::fs::remove_file(out.join(old));
    }
    let mine = std::env::current_exe().map_err(|e| Error(e.to_string())).and_then(|p| version(&p))?;
    let on = crate::device::processor().map_or(String::new(), |p| format!(", on the {p}"));
    let mine = format!("{}, {mine}{on}", crate::program_name());

    let mut case = Case::read(&cli.case);
    if let (Ok(c), Some(n)) = (&mut case, cli.cells) {
        if let Err(e) = c.set_cells(n) {
            case = Err(e);
        }
    }
    let case = match case {
        Ok(c) => c,
        Err(e) => {
            // Nothing to set beside the other solver's figures: it is not run.
            let text = report::refused(cli.lang, &cli.case, &mine, &e);
            write(&out.join("verify.md"), text.as_bytes())?;
            println!("{text}\nreport in {}", out.join("verify.md").display());
            return Ok(false);
        }
    };
    if cli.with.is_some() {
        comparable(&case, theirs.is_some())?;
    }
    let until = cli.until.unwrap_or(case.end_time);
    let run = |cells: [usize; 3], name: &str, title: [&'static str; 2]| -> Result<Side> {
        let dir = out.join(name);
        make_dir(&dir)?;
        let _ = std::fs::remove_file(dir.join("tankHistory.csv"));
        let clock = Instant::now();
        let r = within(&format!("the {}", title[1]), || plain(&Ask { case: &cli.case, cells, until, max_co: cli.max_co, out: &dir }))?;
        Ok(Side {
            title, version: mine.clone(), options: format!("-endTime {until} -maxCo {}", cli.max_co), cells, count: None,
            steps: r.steps, wall: r.wall, whole: clock.elapsed().as_secs_f64(),
            table: Some(Table::read(&dir.join("tankHistory.csv"))?),
            history: format!("{name}/tankHistory.csv"), trouble: None, reused: false,
        })
    };
    let fast = run(case.cells, "fast", ["빠른 솔버", "fast solver"])?;
    println!("\nthe fast run is done: {:.2} s of wall time to t = {until} s; its history is {}\n", fast.wall, out.join("fast").join("tankHistory.csv").display());

    let other = match &solver {
        None => {
            let finer = |n: usize| (3 * n).div_ceil(2);
            let [nx, ny, nz] = case.cells;
            let cells = [finer(nx), finer(ny), if case.two_d() { nz } else { finer(nz) }];
            run(cells, "fine", ["더 잘게 나눈 격자", "finer cells"])?
        }
        Some((path, version)) => {
            // Past a spill there is nothing to compare, and its time is dear.
            let spill = fast.table.as_ref().filter(|_| report::is_open(&case)).and_then(|t| t.spills(case.rho[0]));
            if let Some(t) = spill {
                println!("liquid leaves the tank at t = {t} s: the accurate run goes no further");
            }
            let renewal = if knows_renewal(path)? { case.heat.as_ref().map(|q| q.renewal) } else { None };
            accurate(&cli, case.motion.as_ref().and_then(|m| m.sea.as_ref()), renewal, theirs.as_deref().unwrap_or(&bytes), (path, version), spill.map_or(until, |t| t.min(until)), &out)?
        }
    };

    let compared = match (&fast.table, &other.table) {
        (Some(a), Some(b)) => Some(compare(a, b, until, case.rho[0], report::is_open(&case), case.two_d(), if theirs.is_some() { ALIKE_OWN_CASE } else { ALIKE })?),
        _ => None,
    };
    // What the report asks of the case beyond what this solver keeps of it.
    let mut vof = parse_case(&bytes)?["vof"].take();
    if let Some(vof) = vof.as_object_mut() {
        write_numbers(vof)?;
    }
    let r = Report {
        lang: cli.lang, file: cli.case.clone(), own_case: cli.accurate_case.clone(), case, until, fine: cli.fine, fast, other, compared,
        tension: vof["sigma"].as_f64().is_some_and(|s| s != 0.0),
    };
    let text = r.markdown();
    write(&out.join("verify.md"), text.as_bytes())?;
    write(&out.join("verify.csv"), r.csv().as_bytes())?;
    println!("\n{text}");
    println!("report in {} and {}", out.join("verify.md").display(), out.join("verify.csv").display());
    Ok(r.whole())
}

pub(crate) fn parse_case(bytes: &[u8]) -> Result<Value> {
    serde_json::from_str(&strip_jsonc(&String::from_utf8_lossy(bytes))).map_err(|e| Error(format!("the case is not JSONC: {e}")))
}

/// The case as `ofgpu-vof` is to read it: the same bytes, unless its mesh is
/// another, it names a fluid, whose numbers are written out for a program that
/// does not know the name, it asks for the loads on the tank, which that program
/// does not give, or waves that mix the layer, which it does not know, it names a motion table beside itself or states a sea, which
/// becomes the table this solver made of it, in the file that `sea` names, it has the
/// layer's law, or a wall states no `T` where heat is solved: `ofgpu-vof` would hold it at its
/// starting temperature, and is told the insulated wall that this solver takes
/// it for. A mesh from files is named by its whole path.
///
/// `renewal` is the value this solver uses, where `ofgpu-vof` knows the key. It
/// reads it beside `"layer": "age"` alone and refuses it elsewhere; beside a
/// turbulence model it refuses "breaking", and its history then says that it
/// had no such law.
fn copy_for(cli: &Cli, sea: Option<(&Sea, &Path)>, renewal: Option<bool>, bytes: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut v = parse_case(bytes)?;
    let mut table = Vec::new();
    let mut same = true;
    if let Some(n) = cli.accurate {
        v["mesh"]["cells"] = json!(n);
        same = false;
    }
    if v["vof"].as_object_mut().map_or(Ok(None), write_numbers)?.is_some() {
        same = false;
    }
    if let Some(vof) = v["vof"].as_object_mut() {
        for own in ["loads", "pressurePoints"] {
            same &= vof.remove(own).is_none();
        }
    }
    let beside = |name: &str| {
        let p = cli.accurate_case.as_ref().unwrap_or(&cli.case).parent().unwrap_or(Path::new("")).join(name);
        std::path::absolute(&p).map_err(|e| Error(format!("{}: {e}", p.display())))
    };
    if let Some(name) = v["vof"]["motion"]["table"].as_str() {
        let p = beside(name)?;
        table = read(&p)?;
        v["vof"]["motion"]["table"] = json!(p);
        same = false;
    }
    if let (Some((sea, p)), Some(m)) = (sea, v["vof"]["motion"].as_object_mut()) {
        if m.remove("spectrum").is_some() {
            m.remove("rampTime"); // the table has it
            table = sea.table().into_bytes();
            m.insert("table".into(), json!(std::path::absolute(p).map_err(|e| Error(e.to_string()))?));
            same = false;
        }
    }
    if let Some(name) = v["mesh"]["path"].as_str() {
        v["mesh"]["path"] = json!(beside(name)?);
        same = false;
    }
    let closure = v.get("turbulence").is_some();
    if let Some(p) = v["vof"]["phaseChange"].as_object_mut() {
        if p.get("strain").is_some_and(|s| s != "none") {
            return fail(format!("vof.phaseChange.strain: {}; ofgpu-ultrafast has no such law, and the two would solve different problems; state \"none\"", p["strain"]));
        }
        let before = p.clone();
        p.remove("mixing"); // a law of this solver alone
        if renewal.is_none() || p.get("layer").is_none_or(|l| l != "age") {
            p.remove("renewal");
            p.remove("strain");
        } else if renewal == Some(true) && closure {
            p.remove("renewal");
        } else {
            p.insert("renewal".into(), json!(if renewal == Some(true) { "breaking" } else { "none" }));
        }
        same &= *p == before;
    }
    if v["vof"]["phaseChange"].is_object() {
        // A side has the first rule that matches it, so one that opens never
        // has a wall's rule, whatever that rule's pattern covers.
        for r in v["patches"].as_array_mut().into_iter().flatten().filter_map(Value::as_object_mut) {
            if r.get("kind").is_some_and(|k| k == "wall") && !r.contains_key("T") {
                r.insert("T".into(), json!({ "type": "zeroGradient" }));
                same = false;
            }
        }
    }
    let text = if same { bytes.to_vec() } else { serde_json::to_vec_pretty(&v).map_err(|e| Error(e.to_string()))? };
    Ok((text, table))
}

/// The cells of a mesh in files, one more than the last that owns a face, and
/// what tells the mesh from another.
fn mesh_in_files(dir: &Path) -> Result<(usize, String)> {
    let at = ["constant/polyMesh", "polyMesh", ""].iter().map(|d| dir.join(d)).find(|d| d.join("owner").is_file());
    let Some(at) = at else { return fail(format!("mesh.path: {} holds no constant/polyMesh", dir.display())) };
    let owner = read(&at.join("owner"))?;
    let text = String::from_utf8_lossy(&owner);
    let list = text.rsplit_once('(').map_or("", |(_, l)| l);
    let last = list.split_whitespace().map_while(|w| w.parse::<usize>().ok()).max();
    let Some(last) = last else { return fail(format!("{}: no list of owners in it", at.join("owner").display())) };
    Ok((last + 1, format!("{} {}", mark(&owner), mark(&read(&at.join("points"))?))))
}

pub(crate) static STOP: AtomicBool = AtomicBool::new(false);
extern "C" fn on_interrupt(_: i32) {
    STOP.store(true, Ordering::SeqCst);
}
extern "C" {
    // The C library's, on Windows and elsewhere.
    fn signal(which: i32, handler: usize) -> usize;
}
const SIGINT: i32 = 2;

/// From here on Ctrl-C sets [`STOP`], once; a second one ends the program.
pub(crate) fn listen() {
    STOP.store(false, Ordering::SeqCst);
    // SAFETY: the handler only stores to an atomic.
    unsafe { signal(SIGINT, on_interrupt as extern "C" fn(i32) as usize) };
}
pub(crate) fn deaf() {
    // SAFETY: 0 is the default action, SIG_DFL.
    unsafe { signal(SIGINT, 0) };
}

/// What a program says on its stderr but where it is, which goes to `tell`
/// (`crate::progress`). It may be stopped in the middle of such a line.
fn complaints(mut from: impl BufRead, tell: &Sender<String>) -> String {
    let (mut said, mut line) = (Vec::new(), Vec::new());
    while from.read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
        let text = String::from_utf8_lossy(&line);
        if is_line(text.trim_end()) {
            let _ = tell.send(text.trim_end().to_string());
        } else if text.ends_with('\n') || !text.starts_with("progress: ") {
            said.extend(&line);
        }
        line.clear();
    }
    String::from_utf8_lossy(&said).into_owned()
}

/// Runs `ofgpu-vof` on the case, or takes over a finished run of the same case
/// by the same program from the same folder.
fn accurate(cli: &Cli, sea: Option<&Sea>, renewal: Option<bool>, bytes: &[u8], (solver, version): (&Path, &str), until: f64, out: &Path) -> Result<Side> {
    let dir = out.join("accurate");
    make_dir(&dir)?;
    let motion = dir.join("motion.txt");
    let (text, table) = copy_for(cli, sea.map(|s| (s, motion.as_path())), renewal, bytes)?;
    let mesh = parse_case(&text)?["mesh"].take();
    let (cells, count, files) = match mesh["path"].as_str() {
        Some(dir) => {
            let (n, files) = mesh_in_files(Path::new(dir))?;
            ([0; 3], Some(n), files)
        }
        None => (serde_json::from_value::<[usize; 3]>(mesh["cells"].clone()).map_err(|e| Error(format!("mesh.cells: {e}")))?, None, String::new()),
    };
    let (file, record) = (dir.join("case.jsonc"), dir.join("run.json"));
    // Where ofgpu-vof writes for a file of that name.
    let history = dir.join("case_jsonc").join("tankHistory.csv");
    let key = json!({ "solver": version, "case": mark(bytes), "copy": mark(&text), "motionTable": mark(&table), "mesh": files });
    let mut side = Side {
        title: ["정확한 솔버", "accurate solver"], version: format!("ofgpu-vof {version}"),
        options: format!("-endTime {until} -tankHistory"), cells, count, steps: 0, wall: 0.0, whole: 0.0, table: None,
        history: "accurate/case_jsonc/tankHistory.csv".into(), trouble: None, reused: false,
    };

    if let Ok(old) = std::fs::read(&record).map_err(|_| ()).and_then(|b| serde_json::from_slice::<Value>(&b).map_err(|_| ())) {
        let to = old["until"].as_f64().unwrap_or(0.0);
        let why = if let Some(k) = ["solver", "case", "copy", "motionTable", "mesh"].iter().find(|k| old["key"][**k] != key[**k]) {
            format!("its {k} is another")
        } else if to < until {
            format!("it goes to {to} s alone")
        } else if std::fs::read(&history).map(|b| mark(&b)).ok().as_deref() != old["history"].as_str() {
            "its history is not the file it wrote".into()
        } else {
            println!("the accurate run in {} is of the same case by the same program: used again", dir.display());
            side.steps = old["steps"].as_i64().unwrap_or(0);
            side.wall = old["wall"].as_f64().unwrap_or(0.0);
            side.whole = old["whole"].as_f64().unwrap_or(0.0);
            side.options = format!("-endTime {to} -tankHistory");
            side.version = old["version"].as_str().unwrap_or(&side.version).to_string();
            side.table = Some(Table::read(&history)?);
            side.reused = true;
            return Ok(side);
        };
        println!("the accurate run in {} is not used: {why}", dir.display());
    }
    for old in [&record, &history] {
        let _ = std::fs::remove_file(old);
    }
    write(&file, &text)?;
    if sea.is_some() {
        write(&motion, &table)?;
    }

    let mut child = Command::new(std::path::absolute(solver).map_err(|e| Error(e.to_string()))?)
        .arg(&file)
        .args(["-endTime", &until.to_string(), "-tankHistory", "-reportEvery", "10"])
        .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn()
        .map_err(|e| Error(format!("{}: {e}", solver.display())))?;
    listen();
    let clock = Instant::now();
    let (send, lines) = channel::<String>();
    let from = child.stdout.take().expect("piped");
    std::thread::spawn(move || {
        for l in BufReader::new(from).split(b'\n').map_while(|l| l.ok()) {
            if send.send(String::from_utf8_lossy(&l).trim_end().to_string()).is_err() {
                break;
            }
        }
    });
    let from = child.stderr.take().expect("piped");
    let (tell, told) = channel::<String>();
    let complaints = std::thread::spawn(move || complaints(BufReader::new(from), &tell));
    println!("ofgpu-vof {version} on {} cells to t = {until} s", report::mesh(cells, count));
    let mut log = std::io::BufWriter::new(std::fs::File::create(dir.join("log.txt")).map_err(|e| Error(e.to_string()))?);
    let (mut progress, mut banner) = (Progress::new(until), None);
    let mut due = Due::new();
    let whose = within("the accurate solver", part).unwrap_or_default();
    let pass = |l: String| eprintln!("{l}, {whose}");
    loop {
        told.try_iter().for_each(|l| due.take(l));
        due.now(clock.elapsed().as_secs_f64()).into_iter().for_each(pass);
        match lines.recv_timeout(Duration::from_millis(200)) {
            Ok(l) => {
                let _ = writeln!(log, "{l}");
                if banner.is_none() && l.starts_with("ofgpu vof |") {
                    banner = Some(l);
                } else if let Some(said) = progress.line(&l, clock.elapsed().as_secs_f64()) {
                    println!("{said}");
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
        if STOP.load(Ordering::SeqCst) {
            let _ = child.kill();
        }
    }
    let status = child.wait().map_err(|e| Error(e.to_string()))?;
    deaf();
    side.whole = clock.elapsed().as_secs_f64();
    let complaints = complaints.join().unwrap_or_default();
    told.try_iter().for_each(|l| due.take(l));
    if status.success() {
        due.end().into_iter().for_each(pass);
    }
    let _ = write!(log, "{complaints}").and_then(|()| log.flush());

    side.steps = progress.steps;
    side.wall = progress.solved.unwrap_or(side.whole);
    side.trouble = if STOP.load(Ordering::SeqCst) {
        Some(report::Trouble::Stopped)
    } else if !status.success() {
        let said = complaints.lines().rev().map(str::trim).find(|l| !l.is_empty()).unwrap_or("").to_string();
        Some(report::Trouble::Died { code: status.code(), said })
    } else if banner.is_none() {
        Some(report::Trouble::Stranger)
    } else {
        None
    };
    if let Some(b) = &banner {
        // "ofgpu vof | <card> | <memory> | precision double"
        side.version += &format!(", {}", b.rsplit('|').next().unwrap_or("").trim());
    }
    match Table::read(&history) {
        Ok(t) => side.table = Some(t),
        Err(e) if side.trouble.is_none() => side.trouble = Some(report::Trouble::NoHistory(e.0)),
        Err(_) => {}
    }
    let sound = side.trouble.is_none() && side.table.as_ref().is_some_and(|t| t.damage.is_none() && t.end() >= until * (1.0 - 1e-6));
    if sound {
        let done = json!({
            "key": key, "until": until, "steps": side.steps, "wall": side.wall, "whole": side.whole, "version": side.version,
            "history": mark(&read(&history)?),
        });
        write(&record, done.to_string().as_bytes())?;
    }
    Ok(side)
}

/// `ofgpu-vof`'s lines, as progress.
struct Progress {
    until: f64,
    steps: i64,
    /// Wall time, step and the case's time of the first and the last line.
    seen: Vec<(f64, i64, f64)>,
    told: f64,
    solved: Option<f64>,
}

impl Progress {
    fn new(until: f64) -> Self {
        Self { until, steps: 0, seen: Vec::new(), told: 0.0, solved: None }
    }

    /// What to print for this line, if it is time to print something.
    fn line(&mut self, l: &str, now: f64) -> Option<String> {
        let words: Vec<&str> = l.split_whitespace().collect();
        let after = |w: &str| words.iter().position(|x| *x == w).and_then(|i| words.get(i + 1)).and_then(|w| w.parse::<f64>().ok());
        if words.first() != Some(&"step") {
            // "812 steps to t = 1 in 24.31 s (33.4 steps/s)"
            if words.get(1) == Some(&"steps") {
                self.solved = after("in");
                self.steps = words[0].parse().unwrap_or(self.steps);
            }
            return None;
        }
        let (step, t, dt) = (words.get(1)?.parse::<i64>().ok()?, after("=")?, after("dt")?);
        self.steps = step;
        self.seen.push((now, step, t));
        // The pace of the later half of what was seen, at the step of now: the
        // first steps are short, and the longer ones cost more.
        let (then, s0, _) = self.seen[self.seen.len() / 2];
        if step <= s0 || now <= then || dt <= 0.0 {
            return None;
        }
        let left = (self.until - t) / dt * (now - then) / (step - s0) as f64;
        if self.told == 0.0 {
            if step < 20 || now < 1.0 {
                return None;
            }
            self.told = now;
            return Some(format!(
                "from its first {step} steps the accurate run will take about {} of wall time; Ctrl-C stops it and reports what there is",
                clock(now + left)
            ));
        }
        if now - self.told < (now / 10.0).clamp(5.0, 60.0) {
            return None;
        }
        self.told = now;
        Some(format!("  accurate run: {:5.1} %  t {t:.4} of {} s, step {step}, {} gone, about {} left", 100.0 * t / self.until, self.until, clock(now), clock(left)))
    }
}

pub(crate) fn clock(s: f64) -> String {
    match s {
        s if s < 90.0 => format!("{s:.0} s"),
        s if s < 5400.0 => format!("{:.0} min", s / 60.0),
        s => format!("{:.1} h", s / 3600.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn where_a_program_is_is_no_complaint() {
        let of = |s: &str| {
            let (tell, told) = channel();
            let said = complaints(s.as_bytes(), &tell);
            (said, told.try_iter().collect::<Vec<_>>())
        };
        let (said, told) = of("a note\nprogress: 5 of 20 steps, t = 1 of 4 s\r\nit broke\nprogress: 9 steps\n");
        assert_eq!((said.as_str(), told), ("a note\nit broke\n", vec!["progress: 5 of 20 steps, t = 1 of 4 s".to_string(), "progress: 9 steps".to_string()]));
        // stopped in the middle of a line, and words that only begin alike
        assert_eq!(of("no\nprogress: 5 of 2"), ("no\n".into(), vec![]));
        assert_eq!(of("progress: half way\nno room"), ("progress: half way\nno room".into(), vec![]));
    }

    #[test]
    fn progress_reads_the_solvers_lines() {
        let mut p = Progress::new(1.0);
        let step = |n: i64, t: f64| format!("step {n:>5}  t = {t:>10}  dt      0.004  alphaCo 0.02  x1 sub  p_rgh 1e-9 -> 1e-9 in 3 iters");
        assert_eq!(p.line(&step(1, 0.001), 0.1), None);
        assert_eq!(p.line(&step(10, 0.036), 0.9), None);
        // 10 steps in 0.9 s, 231 of them to go after 1.8 s
        let said = p.line(&step(20, 0.076), 1.8).unwrap();
        assert!(said.contains("about 23 s"), "{said}");
        assert_eq!(p.line(&step(30, 0.116), 2.7), None);
        assert!(p.line(&step(125, 0.5), 11.25).unwrap().contains(" 50.0 %"));
        assert_eq!(p.line("250 steps to t = 1 in 22.10 s (11.3 steps/s)", 23.0), None);
        assert_eq!((p.steps, p.solved), (250, Some(22.1)));
    }

    #[test]
    fn the_copy_is_the_same_bytes_unless_it_must_not_be() {
        let mut cli = parse(&["-with", "x", "a/case.jsonc"].map(String::from)).unwrap();
        let text = br#"{ "mesh": { "cells": [4, 4, 1] }, /* a remark */ "vof": {} }"#;
        assert_eq!(copy_for(&cli, None, Some(true), text).unwrap().0, text);
        // The value this solver uses is stated, where the other one reads it.
        let of = |renewal, s: &str| copy_for(&cli, None, renewal, s.as_bytes()).map(|c| (parse_case(&c.0).unwrap()["vof"]["phaseChange"].take(), c.0 == s.as_bytes()));
        let aged = r#"{ "vof": { "phaseChange": { "layer": "age", "initialAge": 5 } } }"#;
        let none = r#"{ "vof": { "phaseChange": { "layer": "age", "strain": "none", "renewal": "none" } } }"#;
        assert_eq!(of(Some(true), aged).unwrap(), (json!({ "layer": "age", "initialAge": 5, "renewal": "breaking" }), false));
        assert_eq!(of(Some(false), aged).unwrap().0["renewal"], "none");
        assert!(of(Some(false), none).unwrap().1, "it states what is used: the same bytes");
        assert_eq!(of(Some(true), none).unwrap().0["renewal"], "breaking");
        // A build that does not know the keys, a case without the layer, a closure.
        assert_eq!(of(None, none).unwrap().0, json!({ "layer": "age" }));
        assert!(of(None, aged).unwrap().1);
        assert_eq!(of(Some(false), &none.replace("\"layer\": \"age\", ", "")).unwrap().0, json!({}));
        let closed = |s: &str| s.replacen('{', r#"{ "turbulence": { "model": "SST" },"#, 1);
        assert!(of(Some(true), &closed(aged)).unwrap().1);
        assert_eq!(of(Some(false), &closed(aged)).unwrap().0["renewal"], "none");
        assert!(of(Some(true), &none.replace("\"strain\": \"none\"", "\"strain\": \"resolved\"")).unwrap_err().to_string().contains("strain"));
        // A fluid's name becomes its numbers, and the case's own stay.
        let named = br#"{ "vof": { "fluid": "nitrogen", "pressure": 101325, "sigma": 0, "phaseChange": { "model": "InterfaceHeat", "TSat": 77.4 } } }"#;
        let copy = parse_case(&copy_for(&cli, None, None, named).unwrap().0).unwrap()["vof"].take();
        assert!(copy.get("fluid").is_none() && copy.get("pressure").is_none());
        assert_eq!((&copy["sigma"], &copy["phaseChange"]["TSat"]), (&json!(0), &json!(77.4)));
        for i in 0..2 {
            assert_eq!(copy["phases"][i].as_object().unwrap().len(), 5, "{copy}");
        }
        cli.accurate = Some([8, 8, 1]);
        assert_eq!(parse_case(&copy_for(&cli, None, None, text).unwrap().0).unwrap()["mesh"]["cells"], json!([8, 8, 1]));
    }

    #[test]
    fn a_sea_goes_over_as_its_table() {
        let dir = std::env::temp_dir().join(format!("uf-sea-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("ship.txt"), "2 90 0 1 1 1 0 0 0 0 0 0 0 0\n30 90 0 1 1 1 0 0 0 0 0 0 0 0\n").unwrap();
        let text = r#"{ "vof": { "motion": { "centre": [0, 0, 0], "rampTime": 1, "spectrum": { "Hs": 1, "Tp": 8, "heading": 90, "rao": "ship.txt" } } } }"#;
        let motion: crate::motion::JsonMotion = serde_json::from_value(parse_case(text.as_bytes()).unwrap()["vof"]["motion"].take()).unwrap();
        let sea = motion.lower(&dir, &crate::sea::Site { up: Some(1), two_d: false, end: 20.0, middle: [0.0; 3] }).unwrap().sea.unwrap();
        let cli = parse(&["-with", "x", "a/case.jsonc"].map(String::from)).unwrap();
        let p = dir.join("motion.txt");
        let (copy, table) = copy_for(&cli, Some((&sea, &p)), None, text.as_bytes()).unwrap();
        assert_eq!(parse_case(&copy).unwrap()["vof"]["motion"], json!({ "centre": [0, 0, 0], "table": p }));
        assert_eq!(table, sea.table().into_bytes());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
