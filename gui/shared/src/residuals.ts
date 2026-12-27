// Tolerant, per-binary parser for the lines the ofgpu drivers print. Every
// matcher below is lifted from the `println!` site in rust/src/bin/*.rs; the
// formats are documented in gui/PLAN.md §2. Unknown lines never throw - they
// are plain log text.
//
// Field names are normalised to: U, p, p_rgh, k, epsilon, omega, nuTilda, T,
// continuity, dk_k, dnuTilda_nuTilda. Non-residual quantities (fan operating
// points, Courant numbers, temperature ranges, wall time) become metrics.

import { FVDOM_CURE, RE_FVDOM_NO_NUMBER } from './runEnding'

export type ResidualStyle =
  | 'kEpsilon'
  | 'kOmega'
  | 'sa'
  | 'plume'
  | 'buoyant'
  | 'lowmach'
  | 'vof'
  | 'ultrafast'
  | 'datacentre'
  | 'compressible'
  | 'generic'
  | 'cht'
  | 'none'

export interface ParsedResidual {
  iter: number
  time: number | null
  wall: number | null
  fields: Record<string, number>
  solverIters: Record<string, number> | null
}

export interface ParsedMetric {
  iter: number | null
  time: number | null
  metrics: Record<string, number>
}

export type ParsedLine =
  | { kind: 'residual'; rec: ParsedResidual; raw: string }
  | { kind: 'metric'; rec: ParsedMetric; raw: string }
  | { kind: 'converged'; message: string }
  | { kind: 'written'; dir: string }
  | { kind: 'error'; message: string }
  | { kind: 'diverged'; raw: string }
  /** `fixed`: steps to an end time, all of which are done; a steady run may converge before its limit. */
  | { kind: 'iterating'; total: number; fixed?: true }
  /** The time a run goes on from, s (ofgpu-lowmach, whose step lines have none). */
  | { kind: 'startsAt'; time: number }
  | { kind: 'banner'; tag: string; device: string; memMB: number | null }
  | { kind: 'summary'; iterations: number; seconds: number }
  | { kind: 'runEnded'; word: RunEndWord; detail: string; exitCode: number }
  | { kind: 'none' }

/** The four ways a driver says its run ended (lowmach.rs `run_end_line`, SPEC-LIT §31.4). */
export const RUN_END_WORDS = ['budget', 'error', 'refused', 'diverged'] as const
export type RunEndWord = (typeof RUN_END_WORDS)[number]
/** The exit code each word is printed with. */
export const RUN_END_EXIT_CODES: Record<RunEndWord, number> = { budget: 0, error: 1, diverged: 2, refused: 3 }

export interface RunEnded {
  word: RunEndWord
  /** The first line of the reason; may itself contain ' | '. */
  detail: string
  /** The code the line names, as printed. */
  exitCode: number
}

const NUM = String.raw`[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:nan|NaN|inf|Inf|infinity)`
const num = (s: string): number => {
  const t = s.trim().toLowerCase()
  if (t === 'nan' || t === '+nan' || t === '-nan') return Number.NaN
  if (t === 'inf' || t === '+inf' || t === 'infinity') return Number.POSITIVE_INFINITY
  if (t === '-inf' || t === '-infinity') return Number.NEGATIVE_INFINITY
  return Number(t)
}

export const FIELD_ALIASES: Record<string, string> = {
  '|U|': 'U',
  Ux: 'Ux',
  Uy: 'Uy',
  Uz: 'Uz',
  '|p|': 'p',
  contErr: 'continuity',
  Continuity: 'continuity',
  continuity: 'continuity',
  eps: 'epsilon',
  ε: 'epsilon',
  epsilon: 'epsilon',
  omega: 'omega',
  ω: 'omega',
  nuTilda: 'nuTilda',
  k: 'k',
  T: 'T',
  U: 'U',
  p: 'p',
  p_rgh: 'p_rgh',
}

/** Compound tokens that would otherwise be torn apart by a generic pair scan. */
const PRE_SUBST: Array<[RegExp, string]> = [
  [/max dk\/k/g, 'dk_k'],
  [/max dnuTilda\/nuTilda/g, 'dnuTilda_nuTilda'],
  [/dp0\/dt/g, 'dp0_dt'],
  [/\|U\|/g, 'U'],
  [/\|p\|/g, 'p'],
  [/ε/g, 'epsilon'],
  [/ω/g, 'omega'],
]

const RE_CONVERGED = /^\s*converged(?::\s*(.*))?\s*$/
// Anchored at the start of the line. Every driver prints the results line as
// `written to <dir>` with only indentation before it (k_epsilon.rs:738,
// lowmach.rs:636, plume.rs:1042, vof.rs:840, buoyant.rs:1601), while the
// transient drivers also print `    restart checkpoint written to <file>
// (t = .., p0 = ..)` (lowmach.rs:685, vof.rs:784, buoyant.rs:1117). Unanchored,
// the second matched too and handed a .mcr file plus its trailing parenthesis
// to the run manager as a results directory.
// ofgpu-lowmach goes on behind the folder with `  M max .. mean ..`.
const RE_WRITTEN = /^\s*written to\s+(.+?)(?:\s+M max \S+ mean \S+)?\s*$/
// `<prog>: <message>` is the shape a driver prints its parse errors and its
// failures in (vof.rs:1255 `ofgpu-vof: {e}`, exit 2; par.rs:1670, cht.rs:136,
// datacentre.rs:147, regions.rs:38, exit 1). The same prefix also starts lines
// a run prints on its way to exit 0; those are listed below.
const RE_ERROR = /^\s*(error|ofgpu-[\w-]+|benchmark aborted):\s*(.+)$/
// T20-GUI-01: the lines a driver prints with its own name in front on a run
// that can exit 0. Each is an informational line, not an error, so a passing
// run does not end 'failed' (closeStatus fails an exit-0 run that carries an
// error). A line here is left to the log as plain text (no ParsedLine kind).
// Every entry is anchored to the driver's own fixed text from the line's start
// (and to its end where the line ends in fixed text), so the same words inside
// a failure message (`ofgpu-x: <error text>`) still make an error. A failing
// run's own error line (`error: ...`, `ofgpu-x: {e}`, the FAIL verdict) is
// never one of these.
const PASSING_RUN_LINES: readonly RegExp[] = [
  // SPEC-LIT 138.9 N1 / N1d: `{prog}: note: {head} Not used:` (bin/common/mod.rs:817
  // unused_notice, printed by par.rs:1534 and decompose.rs:571 before the gates run)
  /^\s*ofgpu-[\w-]+: note: .+ Not used:$/,
  // ofgpu-par's PASS verdict (par.rs:1654); FAIL (par.rs:1661) exits 1 and stays an error
  /^\s*ofgpu-par: PASS - /,
  // ofgpu-automesher -check: `checking layout {}` (automesher.rs:275), `checking {}` (automesher.rs:306)
  /^\s*ofgpu-automesher: checking .+ \(SPEC-LIT §92\.14\.5(?:, §97)?\)$/,
  // ofgpu-automesher -dryRun (automesher.rs:351)
  /^\s*ofgpu-automesher: dry run - the surface stages ran; meshing was not attempted\.$/,
  // ofgpu-automesher: `wrote {}` with or without a parenthesised count
  // (automesher.rs:417, 424, 432, 442, 492, 499, 507, 520)
  /^\s*ofgpu-automesher: wrote \S/,
  // ofgpu-automesher: `total {:.1} s` (automesher.rs:443, 521)
  /^\s*ofgpu-automesher: total \d+\.\d s$/,
  // ofgpu-automesher: a malformed OFGPU_RUN_ID is a warning, the run goes on
  // (automesher/identity.rs:81, called from automesher.rs:256)
  /^\s*ofgpu-automesher: OFGPU_RUN_ID='.*' is not a run id \(1 to 64 characters from \[A-Za-z0-9\._-\]\); the summary records run_id: null$/,
  // ofgpu-compressible's closing line `{DRIVER}: {n} steps|iterations[, residualControl met] in {:.2} s`
  // (compressible.rs:2067)
  /^\s*ofgpu-compressible: \d+ (?:steps|iterations)(?:, residualControl met)? in \d+\.\d\d s$/,
]
const RE_NAN = /\*\*\* NaN\/Inf \*\*\*/
/** The limit of a run of iterations or of fixed steps, as each program says it before the first. */
const RE_ITERATING = /^\s*(?:iterating (\d+) times|steady: up to (\d+) outer iterations|run: steady SIMPLE, (\d+) iterations)/
/** ofgpu-lowmach reads no residual: its steady run goes to the end of its count too (bin/lowmach.rs). */
const RE_FIXED_STEPS = /^\s*(?:steady: exactly (\d+) outer iterations|output final state: .*\(steady: the label is the iteration count \S+ \+ (\d+) |transient: endTime .* -> (\d+) steps |run: transient PIMPLE, (\d+) steps)/
const RE_STARTS_AT = new RegExp(String.raw`^output final state: .*\(transient: .*; t0 = (${NUM}) s\)`)
const RE_BANNER = /^ofgpu (\S+) \| (.+?) sm_(\d+) \| (\d+) MiB/
const RE_SUMMARY = new RegExp(String.raw`^\s*(\d+) iterations in (${NUM}) s`)
// `run ended: <word> | <detail> | exit code <n>` - the LAST line lowmach prints (lowmach.rs run_end_line).
const RE_RUN_ENDED = /^run ended: (budget|error|refused|diverged) \| (.*) \| exit code (\d+)\s*$/

// Steady drivers: "{it:>7}  epsilon res X (n)  k res X (n)  [T res X (n)]  max dk/k X"
const RE_STEADY = /^\s*(\d+)\s{2,}(\S.*)$/
const RE_PAIR = new RegExp(String.raw`(?<![\w/|])([A-Za-z_][\w]*)\s+res\s+(${NUM})(?:\s+\((\d+)\))?`, 'g')
const RE_CHANGE = new RegExp(String.raw`(?<![\w/])(dk_k|dnuTilda_nuTilda)\s+(${NUM})`, 'g')

// lowmach: "iter {n:6}  |U| res X  |p| res Y  contErr Z  T [a, b] K  rho [a, b] kg/m3  p0 P Pa  dp0/dt D Pa/s"
const RE_LOWMACH = new RegExp(
  String.raw`^\s*iter\s+(\d+)\s+U res (${NUM})\s+p res (${NUM})\s+contErr (${NUM})(?:\s+T \[(${NUM}), (${NUM})\] K)?(?:\s+rho \[(${NUM}), (${NUM})\] kg/m3)?(?:\s+p0 (${NUM}) Pa)?(?:\s+dp0_dt (${NUM}) Pa/s)?`,
)

// plume, transient: one line a report (bin/plume.rs)
const RE_PLUME_TRANS = new RegExp(String.raw`^\s*t = (${NUM}) s\s+step (\d+)\s+k (${NUM})\s+eps (${NUM})\s+T (${NUM})\s+T\[min,max\] (${NUM}) (${NUM})\s+wall (${NUM}) s\s*$`)

// buoyant: head line then two "res" lines
const RE_BUOY_HEAD_STEADY = new RegExp(String.raw`^\s*iteration (\d+)\s+wall (${NUM}) s\s*$`)
const RE_BUOY_HEAD_TRANS = new RegExp(String.raw`^\s*t = (${NUM}) s\s+step (\d+)\s+wall (${NUM}) s\s*$`)
const RE_BUOY_L1 = new RegExp(
  String.raw`^\s+res\s+Ux (${NUM}) \((\d+)\)\s+Uy (${NUM}) \((\d+)\)\s+Uz (${NUM}) \((\d+)\)\s+p (${NUM}) \((\d+)\)`,
)
const RE_BUOY_L2 = new RegExp(
  String.raw`^\s+k (${NUM}) \((\d+)\)\s+(epsilon|omega) (${NUM}) \((\d+)\)\s+T (${NUM}) \((\d+)\)\s+T\[min,max\] (${NUM}) (${NUM}) K\s+max \|sum_f phi\| (${NUM}) m3/s`,
)

// vof: "step {n:>5}  t = T  dt D  alphaCo C  xN sub  p_rgh A -> B in N iters  continuity C  alpha [a, b]"
const RE_VOF = new RegExp(
  String.raw`^\s*step\s+(\d+)\s+t =\s*(${NUM})\s+dt\s*(${NUM})\s+alphaCo\s*(${NUM})\s+x(\d+) sub\s+p_rgh (${NUM}) -> (${NUM}) in (\d+) iters(?: x\d+ outer)?\s+continuity (${NUM})\s+alpha \[(${NUM}), (${NUM})\]`,
)

// ofgpu-ultrafast (ultrafast-mode/src/main.rs run): "step {:>6}  t {}  dt {}  Co {}  pressure {:>2} iterations, dt div u {}  max |U| {}  volume {:+}"
const RE_ULTRAFAST = new RegExp(
  String.raw`^\s*step\s+(\d+)\s+t (${NUM})\s+dt (${NUM})\s+Co (${NUM})\s+pressure\s+(\d+) iterations, dt div u (${NUM})\s+max \|U\| (${NUM})\s+volume (${NUM})\s*$`,
)
// "results in {dir}" closes a plain run; "report in {dir}/verify.md[ and {dir}/verify.csv]" a verify run (verify.rs).
const RE_ULTRAFAST_RESULTS = /^results in (.+?)\s*$/
const RE_ULTRAFAST_REPORT = /^report in (.+?)[\\/]verify\.md(?: and .*)?$/

// ofgpu-compressible (rust/src/compressible/mod.rs OuterReport::line): the residuals each solve started from, the mass
// left over and the Mach numbers; nuTilda with Spalart-Allmaras, BOUNDS when cells were clipped.
const RE_COMPRESSIBLE = new RegExp(
  String.raw`^step (\d+) outer \d+(?: \(final\))?: Ux (${NUM}) Uy (${NUM}) Uz (${NUM}) p (${NUM}) h0 (${NUM}) mass (${NUM}) M_max (${NUM}) M_mean (${NUM})(?: nuTilda (${NUM}))?(?: BOUNDS (\d+) )?`,
)
// "    final state written at {t} to {dir}" and "ofgpu-compressible: {n} iterations, residualControl met in {} s" (bin/compressible.rs)
const RE_COMPRESSIBLE_WRITTEN = /^\s*final state written at \S+ to (.+?)\s*$/
const RE_COMPRESSIBLE_MET = /^ofgpu-compressible: \d+ \w+, (residualControl met) in /

// datacentre: "  iter {n:5}  fan1: Q = 0.1234 m^3/s, dp = 12.3 Pa  |  fan2: ..."
const RE_DC_HEAD = /^\s*iter\s+(\d+)\s+(.*)$/
const RE_DC_FAN = new RegExp(String.raw`([\w.-]+): Q = (${NUM}) m\^3/s, dp = (${NUM}) Pa`, 'g')
// "fields written to {folder} in {} s", once, after the last iteration (SPEC-LIT §55.9)
const RE_DC_WRITTEN = /^\s*fields written to (.+) in [\d.]+ s\s*$/

// generic / mockup-like: "Iter 1000: Continuity: 2.3e-3  U: 4.1e-4  k: 6.2e-4  epsilon: 8.1e-4"
const RE_GENERIC_HEAD = /^\s*(?:iter(?:ation)?|step)\s*:?\s*(\d+)\s*:?\s+(.*)$/i
const RE_GENERIC_PAIR = new RegExp(String.raw`(?<![\w/|])([A-Za-z_][\w|]*)\s*(?:res(?:idual)?)?\s*[:=]?\s+(${NUM})(?:\s+\((\d+)\))?`, 'g')
const GENERIC_SKIP = new Set(['iter', 'iteration', 'step', 'wall', 'time', 'in', 'iters', 'sub', 'max', 'min', 'pa', 'k'])

// cht: an iteration line carries the plain pairs the generic scan finds PLUS
// one `T[<region>]` pair per region - the brackets are what make the line cht's
// (grammar A; the demo's runCht prints exactly this shape):
//   iter     12  T res 1.200e-03 (4)  T[die] 3.100e-04  T[solder] 2.000e-04
const RE_CHT_HEAD = /^\s*(?:iter(?:ation)?|step|outer)\s*:?\s*(\d+)\b(.*)$/i
const RE_CHT_TAGGED = new RegExp(
  String.raw`(?<![\w/|\]])([A-Za-z_]\w*)\[([A-Za-z_][\w-]*)\]\s*(?:res(?:idual)?)?\s*[:=]?\s+(${NUM})(?:\s+\((\d+)\))?`,
  'g',
)
// cht grammar B - S1's end-of-run report line (src/bin/cht.rs §13.4.2):
//   region 'die'      row scale 1.000e+00 of largest | residual initial 4.1e-01 -> final 3.2e-15 | met
const RE_CHT_REGION_LINE = new RegExp(String.raw`^\s*region\s+'([^']+)'.*?\bresidual\b(.*)$`, 'i')
// S1's not-converged verdict line - RE_CONVERGED would read it as a converged
// event and the run manager would light the green dot on a failed run.
const RE_CHT_NOT_CONVERGED = /^\s*converged:\s*no\b/i

function normaliseName(raw: string): string {
  return FIELD_ALIASES[raw] ?? raw
}

function substitute(line: string): string {
  let s = line
  for (const [re, rep] of PRE_SUBST) s = s.replace(re, rep)
  return s
}

/** A driver's `run ended:` line, or null for every other line (an unknown word included). */
export function parseRunEndLine(line: string): RunEnded | null {
  const m = RE_RUN_ENDED.exec(line.replace(/\r$/, ''))
  if (!m) return null
  return { word: m[1] as RunEndWord, detail: m[2], exitCode: Number(m[3]) }
}

/** `progress: 1200 of 4000 steps, t = 0.6 of 2 s, <part>`, which every program writes on stderr at most every two seconds (SPEC-LIT 31.5). */
export interface ProgressLine {
  done: number
  total: number | null
  unit: 'steps' | 'iterations'
  /** Seconds of the flow, and the end of them; both or neither. */
  time: number | null
  end: number | null
  /** What it is of, in the program's own free words: a region, a sweep. */
  part: string | null
}
const RE_PROGRESS = new RegExp(String.raw`^progress: (\d+)(?: of (\d+))? (steps|iterations)(?:, t = (${NUM}) of (${NUM}) s)?(?:, (\S.*))?$`)
export function parseProgressLine(line: string): ProgressLine | null {
  const m = RE_PROGRESS.exec(line.replace(/\r$/, ''))
  return m && { done: Number(m[1]), total: m[2] === undefined ? null : Number(m[2]), unit: m[3] as ProgressLine['unit'], time: m[4] === undefined ? null : num(m[4]), end: m[5] === undefined ? null : num(m[5]), part: m[6] ?? null }
}

function parseCommon(line: string): ParsedLine | null {
  let m: RegExpMatchArray | null
  const ended = parseRunEndLine(line)
  if (ended) return { kind: 'runEnded', ...ended }
  if (RE_NAN.test(line)) return { kind: 'diverged', raw: line }
  if ((m = line.match(RE_CONVERGED))) return { kind: 'converged', message: m[1] ?? '' }
  if ((m = line.match(RE_WRITTEN))) return { kind: 'written', dir: m[1] }
  if ((m = line.match(RE_ERROR))) {
    if (PASSING_RUN_LINES.some((re) => re.test(line))) return null
    return { kind: 'error', message: m[2] }
  }
  if ((m = line.match(RE_ITERATING))) return { kind: 'iterating', total: Number(m[1] ?? m[2] ?? m[3]) }
  if ((m = line.match(RE_FIXED_STEPS))) return { kind: 'iterating', total: Number(m[1] ?? m[2] ?? m[3] ?? m[4]), fixed: true }
  if ((m = line.match(RE_STARTS_AT))) return { kind: 'startsAt', time: num(m[1]) }
  if ((m = line.match(RE_BANNER))) return { kind: 'banner', tag: m[1], device: m[2], memMB: Number(m[4]) }
  if ((m = line.match(RE_SUMMARY))) return { kind: 'summary', iterations: Number(m[1]), seconds: num(m[2]) }
  return null
}

function parseSteady(line: string): ParsedLine | null {
  const m = line.match(RE_STEADY)
  if (!m) return null
  const iter = Number(m[1])
  const rest = m[2]
  const fields: Record<string, number> = {}
  const solverIters: Record<string, number> = {}
  let found = false
  for (const p of rest.matchAll(RE_PAIR)) {
    const name = normaliseName(p[1])
    fields[name] = num(p[2])
    if (p[3] !== undefined) solverIters[name] = Number(p[3])
    found = true
  }
  for (const c of rest.matchAll(RE_CHANGE)) {
    fields[c[1]] = num(c[2])
    found = true
  }
  if (!found) return null
  return {
    kind: 'residual',
    rec: { iter, time: null, wall: null, fields, solverIters: Object.keys(solverIters).length ? solverIters : null },
    raw: line,
  }
}

function parseLowmach(line: string): ParsedLine | null {
  const m = line.match(RE_LOWMACH)
  if (!m) return null
  const fields: Record<string, number> = { U: num(m[2]), p: num(m[3]), continuity: num(m[4]) }
  return { kind: 'residual', rec: { iter: Number(m[1]), time: null, wall: null, fields, solverIters: null }, raw: line }
}

function lowmachMetrics(line: string): ParsedLine | null {
  const m = line.match(RE_LOWMACH)
  if (!m) return null
  const metrics: Record<string, number> = {}
  if (m[5] !== undefined) {
    metrics.Tmin = num(m[5])
    metrics.Tmax = num(m[6])
  }
  if (m[7] !== undefined) {
    metrics.rhoMin = num(m[7])
    metrics.rhoMax = num(m[8])
  }
  if (m[9] !== undefined) metrics.p0 = num(m[9])
  if (m[10] !== undefined) metrics.dp0_dt = num(m[10])
  if (!Object.keys(metrics).length) return null
  return { kind: 'metric', rec: { iter: Number(m[1]), time: null, metrics }, raw: line }
}

function parseVof(line: string): ParsedLine[] {
  const m = line.match(RE_VOF)
  if (!m) return []
  const step = Number(m[1])
  const t = num(m[2])
  const residual: ParsedLine = {
    kind: 'residual',
    rec: {
      iter: step,
      time: t,
      wall: null,
      fields: { p_rgh: num(m[6]), continuity: num(m[9]) },
      solverIters: { p_rgh: Number(m[8]) },
    },
    raw: line,
  }
  const metric: ParsedLine = {
    kind: 'metric',
    rec: {
      iter: step,
      time: t,
      metrics: { dt: num(m[3]), alphaCo: num(m[4]), subCycles: Number(m[5]), p_rghFinal: num(m[7]), alphaMin: num(m[10]), alphaMax: num(m[11]) },
    },
    raw: line,
  }
  return [residual, metric]
}

function parseUltrafast(line: string): ParsedLine[] {
  const dir = line.match(RE_ULTRAFAST_RESULTS) ?? line.match(RE_ULTRAFAST_REPORT)
  if (dir) return [{ kind: 'written', dir: dir[1] }]
  const m = line.match(RE_ULTRAFAST)
  if (!m) return []
  const [iter, time] = [Number(m[1]), num(m[2])]
  return [
    { kind: 'residual', rec: { iter, time, wall: null, fields: { continuity: num(m[6]) }, solverIters: { p: Number(m[5]) } }, raw: line },
    { kind: 'metric', rec: { iter, time, metrics: { dt: num(m[3]), Co: num(m[4]), Umax: num(m[7]), volumeDrift: num(m[8]) } }, raw: line },
  ]
}

function parseCompressible(line: string): ParsedLine[] {
  const dir = line.match(RE_COMPRESSIBLE_WRITTEN)
  if (dir) return [{ kind: 'written', dir: dir[1] }]
  const met = line.match(RE_COMPRESSIBLE_MET)
  if (met) return [{ kind: 'converged', message: met[1] }]
  const m = line.match(RE_COMPRESSIBLE)
  if (!m) return []
  const iter = Number(m[1])
  const [Ux, Uy, Uz] = [num(m[2]), num(m[3]), num(m[4])]
  const fields: Record<string, number> = { Ux, Uy, Uz, U: Math.max(Ux, Uy, Uz), p: num(m[5]), h0: num(m[6]), continuity: num(m[7]) }
  if (m[10] !== undefined) fields.nuTilda = num(m[10])
  const metrics: Record<string, number> = { M_max: num(m[8]), M_mean: num(m[9]) }
  if (m[11] !== undefined) metrics.clippedCells = Number(m[11])
  return [
    { kind: 'residual', rec: { iter, time: null, wall: null, fields, solverIters: null }, raw: line },
    { kind: 'metric', rec: { iter, time: null, metrics }, raw: line },
  ]
}

function parseDatacentre(line: string): ParsedLine | null {
  const dir = line.match(RE_DC_WRITTEN)
  if (dir) return { kind: 'written', dir: dir[1] }
  const m = line.match(RE_DC_HEAD)
  if (!m) return null
  const metrics: Record<string, number> = {}
  let found = false
  for (const f of m[2].matchAll(RE_DC_FAN)) {
    metrics[`${f[1]}.Q`] = num(f[2])
    metrics[`${f[1]}.dp`] = num(f[3])
    found = true
  }
  if (!found) return null
  return { kind: 'metric', rec: { iter: Number(m[1]), time: null, metrics }, raw: line }
}

function parseGeneric(line: string): ParsedLine | null {
  const m = line.match(RE_GENERIC_HEAD)
  if (!m) return null
  const fields: Record<string, number> = {}
  const solverIters: Record<string, number> = {}
  let found = false
  for (const p of m[2].matchAll(RE_GENERIC_PAIR)) {
    const rawName = p[1]
    if (GENERIC_SKIP.has(rawName.toLowerCase()) && !(rawName in FIELD_ALIASES)) continue
    const name = normaliseName(rawName)
    const v = num(p[2])
    if (!Number.isFinite(v) && !Number.isNaN(v)) continue
    fields[name] = v
    if (p[3] !== undefined) solverIters[name] = Number(p[3])
    found = true
  }
  if (!found) return null
  return {
    kind: 'residual',
    rec: { iter: Number(m[1]), time: null, wall: null, fields, solverIters: Object.keys(solverIters).length ? solverIters : null },
    raw: line,
  }
}

/**
 * cht grammar A: one iteration line whose `<field>[<region>]` pairs make it a
 * cht line. Without a tagged pair the line is the generic branch's, unchanged.
 * The plain pairs come from parseGeneric (which ignores bracketed names), the
 * tagged pairs merge into them under `${field}[${region}]` - no alias, no
 * `_`-split, so a series is named exactly what the driver printed.
 */
function parseChtHead(line: string): ParsedLine | null {
  const m = line.match(RE_CHT_HEAD)
  if (!m) return null
  const tagged: Record<string, number> = {}
  const taggedIters: Record<string, number> = {}
  let found = false
  for (const p of m[2].matchAll(RE_CHT_TAGGED)) {
    const name = `${p[1]}[${p[2]}]`
    const v = num(p[3])
    if (!Number.isFinite(v) && !Number.isNaN(v)) continue
    tagged[name] = v
    if (p[4] !== undefined) taggedIters[name] = Number(p[4])
    found = true
  }
  if (!found) return null
  const g = parseGeneric(line)
  const fields = g && g.kind === 'residual' ? g.rec.fields : {}
  const solverIters = g && g.kind === 'residual' && g.rec.solverIters ? g.rec.solverIters : {}
  Object.assign(fields, tagged)
  Object.assign(solverIters, taggedIters)
  return {
    kind: 'residual',
    rec: { iter: Number(m[1]), time: null, wall: null, fields, solverIters: Object.keys(solverIters).length ? solverIters : null },
    raw: line,
  }
}

/**
 * cht grammar B: S1's end-of-run region line. The LAST number on the line is
 * the region's final residual; `met` / `NOT met` becomes a 1/0 metric beside
 * it. iter stays null, so the pair rides the run's exit frame instead of
 * opening a new iteration on the chart.
 */
function parseChtRegionLine(line: string): ParsedLine | null {
  const m = line.match(RE_CHT_REGION_LINE)
  if (!m) return null
  const nums = [...m[2].matchAll(new RegExp(NUM, 'g'))]
  if (!nums.length) return null
  const last = num(nums[nums.length - 1][0])
  const met = /\bNOT\s+met\b/i.test(line) ? 0 : /\bmet\b/i.test(line) ? 1 : 0
  return {
    kind: 'metric',
    rec: { iter: null, time: null, metrics: { [`residual[${m[1]}]`]: last, [`met[${m[1]}]`]: met } },
    raw: line,
  }
}

/**
 * Stateful line parser. `feed(line)` returns zero or more parsed events. The
 * buoyant driver spreads one report over three lines, which is why this is a
 * class and not a pure function.
 */
export class LogLineParser {
  private buoyHead: { iter: number; time: number | null; wall: number | null } | null = null
  private buoyL1: { fields: Record<string, number>; iters: Record<string, number> } | null = null

  constructor(public readonly style: ResidualStyle) {}

  feed(rawLine: string): ParsedLine[] {
    const line = rawLine.replace(/\r$/, '')
    if (!line.trim()) return []
    // S1's `converged: no - ...` verdict reaches parseCommon otherwise (it
    // matches RE_CONVERGED) and would mark a failed run converged. `yes` (and
    // every other driver's verdict) still goes through.
    if (this.style === 'cht' && RE_CHT_NOT_CONVERGED.test(line)) return []
    const common = parseCommon(line)
    if (common) return [common]
    if (this.style === 'none') return []

    const s = substitute(line)
    switch (this.style) {
      case 'kEpsilon':
      case 'kOmega':
      case 'sa':
      case 'plume': {
        const r = parseSteady(s)
        if (r) return [r]
        const p = this.style === 'plume' ? s.match(RE_PLUME_TRANS) : null
        if (p) return [{ kind: 'residual', rec: { iter: Number(p[2]), time: num(p[1]), wall: num(p[8]), fields: { k: num(p[3]), epsilon: num(p[4]), T: num(p[5]) }, solverIters: null }, raw: line }]
        const b = this.feedBuoyant(s)
        if (b.length) return b
        return []
      }
      case 'lowmach': {
        const out: ParsedLine[] = []
        const r = parseLowmach(s)
        if (r) out.push(r)
        const mm = lowmachMetrics(s)
        if (mm) out.push(mm)
        return out
      }
      case 'buoyant':
        return this.feedBuoyant(s)
      case 'vof':
        return parseVof(s)
      case 'ultrafast':
        // The raw line: |U| keeps its bars.
        return parseUltrafast(line)
      case 'compressible':
        return parseCompressible(line)
      case 'datacentre': {
        const d = parseDatacentre(s)
        return d ? [d] : []
      }
      case 'cht': {
        const rl = parseChtRegionLine(s)
        if (rl) return [rl]
        const ch = parseChtHead(s)
        if (ch) return [ch]
        return this.feedGeneric(s)
      }
      case 'generic':
        return this.feedGeneric(s)
    }
    return []
  }

  /** The `generic` branch's body, shared with `cht`'s fall-through. */
  private feedGeneric(s: string): ParsedLine[] {
    const st = parseSteady(s)
    if (st) return [st]
    const lm = parseLowmach(s)
    if (lm) return [lm]
    const vf = parseVof(s)
    if (vf.length) return vf
    const b = this.feedBuoyant(s)
    if (b.length) return b
    const g = parseGeneric(s)
    return g ? [g] : []
  }

  private feedBuoyant(s: string): ParsedLine[] {
    let m: RegExpMatchArray | null
    if ((m = s.match(RE_BUOY_HEAD_STEADY))) {
      this.buoyHead = { iter: Number(m[1]), time: null, wall: num(m[2]) }
      this.buoyL1 = null
      return []
    }
    if ((m = s.match(RE_BUOY_HEAD_TRANS))) {
      this.buoyHead = { iter: Number(m[2]), time: num(m[1]), wall: num(m[3]) }
      this.buoyL1 = null
      return []
    }
    if (this.buoyHead && (m = s.match(RE_BUOY_L1))) {
      const ux = num(m[1])
      const uy = num(m[3])
      const uz = num(m[5])
      this.buoyL1 = {
        fields: { Ux: ux, Uy: uy, Uz: uz, U: Math.max(ux, uy, uz), p: num(m[7]) },
        iters: { Ux: Number(m[2]), Uy: Number(m[4]), Uz: Number(m[6]), p: Number(m[8]) },
      }
      return []
    }
    if (this.buoyHead && this.buoyL1 && (m = s.match(RE_BUOY_L2))) {
      const head = this.buoyHead
      const fields = { ...this.buoyL1.fields, k: num(m[1]), [m[3]]: num(m[4]), T: num(m[6]), continuity: num(m[10]) }
      const iters = { ...this.buoyL1.iters, k: Number(m[2]), [m[3]]: Number(m[5]), T: Number(m[7]) }
      this.buoyHead = null
      this.buoyL1 = null
      return [
        { kind: 'residual', rec: { iter: head.iter, time: head.time, wall: head.wall, fields, solverIters: iters }, raw: s },
        { kind: 'metric', rec: { iter: head.iter, time: head.time, metrics: { Tmin: num(m[8]), Tmax: num(m[9]) } }, raw: s },
      ]
    }
    return []
  }
}

/** Convenience for one-off classification with no cross-line state. */
export function classifyLine(line: string, style: ResidualStyle = 'generic'): ParsedLine[] {
  return new LogLineParser(style).feed(line)
}

/** Fixed series superset the residual chart declares up front, in display order. */
export const RESIDUAL_SERIES_ORDER = ['continuity', 'U', 'p', 'p_rgh', 'k', 'epsilon', 'omega', 'nuTilda', 'T', 'dk_k', 'dnuTilda_nuTilda'] as const

export const RESIDUAL_SERIES_COLORS: Record<string, string> = {
  continuity: '#2f7ce8',
  U: '#f2a33a',
  Ux: '#f2a33a',
  Uy: '#f7c46a',
  Uz: '#c98420',
  p: '#e0483f',
  p_rgh: '#e0483f',
  k: '#22a35c',
  epsilon: '#8a4fd6',
  omega: '#0ea5b7',
  nuTilda: '#b5651d',
  T: '#d6336c',
  dk_k: '#8a94a3',
  dnuTilda_nuTilda: '#8a94a3',
}

/** Problems the Problems panel raises from solver output (stderr and stdout). */
export const SOLVER_PROBLEM_PATTERNS: Array<{ re: RegExp; severity: 'error' | 'warning'; hint: string | null }> = [
  { re: new RegExp(`^\\s*error: .*${RE_FVDOM_NO_NUMBER.source}`), severity: 'error', hint: FVDOM_CURE },
  { re: /^\s*(error|ofgpu-[\w-]+|benchmark aborted):\s*(.+)$/, severity: 'error', hint: null },
  { re: /is not supported by ofgpu; available: /, severity: 'error', hint: 'Use one of the listed values in the case file.' },
  { re: /run it with (ofgpu-[\w-]+)/, severity: 'error', hint: 'Run the named driver instead.' },
  { re: /no patch named/, severity: 'error', hint: 'Check the patch names in mesh.boundaries / regions.' },
  { re: /\*\*\* NaN\/Inf \*\*\*/, severity: 'error', hint: 'The run diverged: lower relaxation factors or the time step.' },
  { re: /^\s*WARNING: /, severity: 'warning', hint: null },
  { re: /permissive/i, severity: 'warning', hint: 'Retry with -permissive to downgrade the refusal to a warning.' },
]
