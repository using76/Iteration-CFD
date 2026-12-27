import { describe, expect, it } from 'vitest'
import { LogLineParser, RUN_END_EXIT_CODES, classifyLine, parseRunEndLine } from './residuals'

// Every fixture line below is built from the println! format string in the
// named Rust source, with numbers in the exact shape `sci()` / `g()` print.

describe('steady drivers (k-epsilon, k-omega, sa, plume)', () => {
  it('parses the k-epsilon line (k_epsilon.rs:604)', () => {
    const out = classifyLine('    400  epsilon res 3.612e-04 (14)  k res 2.081e-04 (9)  max dk/k 1.734e-02', 'kEpsilon')
    expect(out).toHaveLength(1)
    const r = out[0]
    expect(r.kind).toBe('residual')
    if (r.kind !== 'residual') return
    expect(r.rec.iter).toBe(400)
    expect(r.rec.fields).toEqual({ epsilon: 3.612e-4, k: 2.081e-4, dk_k: 1.734e-2 })
    expect(r.rec.solverIters).toEqual({ epsilon: 14, k: 9 })
  })

  it('does not let "max dk/k" overwrite the k residual', () => {
    const out = classifyLine('      1  epsilon res 1.000e+00 (1)  k res 5.000e-01 (2)  max dk/k 9.000e-01', 'kEpsilon')
    expect(out[0].kind === 'residual' && out[0].rec.fields.k).toBe(0.5)
  })

  it('parses the k-omega line (k_omega.rs:412)', () => {
    const [r] = classifyLine('   1000  omega res 6.813e-01 (3)  k res 1.200e-03 (7)  max dk/k 2.000e-03', 'kOmega')
    expect(r.kind === 'residual' && r.rec.fields).toEqual({ omega: 0.6813, k: 1.2e-3, dk_k: 2e-3 })
  })

  it('parses the SA line (sa.rs:407)', () => {
    const [r] = classifyLine('     25  nuTilda res 4.410e-05 (11)  max dnuTilda/nuTilda 3.300e-02', 'sa')
    expect(r.kind === 'residual' && r.rec.fields).toEqual({ nuTilda: 4.41e-5, dnuTilda_nuTilda: 3.3e-2 })
  })

  it('parses the plume steady line with T (plume.rs:798) and the bare converged (plume.rs:916)', () => {
    const [r] = classifyLine('    200  epsilon res 1.100e-03 (5)  k res 2.200e-03 (6)  T res 3.300e-04 (2)  max dk/k 4.400e-02', 'plume')
    expect(r.kind === 'residual' && r.rec.fields).toEqual({ epsilon: 1.1e-3, k: 2.2e-3, T: 3.3e-4, dk_k: 4.4e-2 })
    expect(classifyLine('converged', 'plume')[0]).toEqual({ kind: 'converged', message: '' })
    expect(classifyLine('    120  max dk/k 5.000e-04', 'plume')[0].kind).toBe('residual')
  })
})

describe('lowmach (lowmach.rs:503)', () => {
  it('parses residuals and metrics, and flags NaN', () => {
    const line = 'iter     40  |U| res 0.0012  |p| res 3.400e-05  contErr 1e-07  T [300, 373.15] K  rho [0.95, 1.18] kg/m3  p0 101325 Pa  dp0/dt 0.5 Pa/s'
    const out = classifyLine(line, 'lowmach')
    expect(out.map((o) => o.kind)).toEqual(['residual', 'metric'])
    const r = out[0]
    expect(r.kind === 'residual' && r.rec.iter).toBe(40)
    expect(r.kind === 'residual' && r.rec.fields).toEqual({ U: 0.0012, p: 3.4e-5, continuity: 1e-7 })
    const m = out[1]
    expect(m.kind === 'metric' && m.rec.metrics).toEqual({ Tmin: 300, Tmax: 373.15, rhoMin: 0.95, rhoMax: 1.18, p0: 101325, dp0_dt: 0.5 })
    expect(classifyLine(line + '  *** NaN/Inf ***', 'lowmach')[0].kind).toBe('diverged')
  })
})

describe('buoyant (buoyant.rs:1300, three-line report)', () => {
  it('assembles the steady report', () => {
    const p = new LogLineParser('buoyant')
    expect(p.feed('iteration 12   wall 3.4 s')).toEqual([])
    expect(p.feed('    res  Ux 1.000e-03 (4)  Uy 2.000e-03 (5)  Uz 3.000e-03 (6)  p 4.000e-04 (30)')).toEqual([])
    const out = p.feed('         k 5.000e-04 (3)  epsilon 6.000e-04 (3)  T 7.000e-05 (2)   T[min,max] 293.15 1173.15 K   max |sum_f phi| 1.000e-09 m3/s')
    expect(out.map((o) => o.kind)).toEqual(['residual', 'metric'])
    const r = out[0]
    if (r.kind !== 'residual') throw new Error('expected residual')
    expect(r.rec.iter).toBe(12)
    expect(r.rec.wall).toBe(3.4)
    expect(r.rec.fields).toMatchObject({ Ux: 1e-3, Uy: 2e-3, Uz: 3e-3, U: 3e-3, p: 4e-4, k: 5e-4, epsilon: 6e-4, T: 7e-5, continuity: 1e-9 })
    expect(r.rec.solverIters).toMatchObject({ p: 30, k: 3 })
  })
  it('assembles the transient report with omega', () => {
    const p = new LogLineParser('buoyant')
    p.feed('t = 0.250 s   step 25   wall 10.0 s')
    p.feed('    res  Ux 1.000e-03 (4)  Uy 2.000e-03 (5)  Uz 3.000e-03 (6)  p 4.000e-04 (30)')
    const [r] = p.feed('         k 5.000e-04 (3)  omega 6.000e-04 (3)  T 7.000e-05 (2)   T[min,max] 293.15 300 K   max |sum_f phi| 1.000e-09 m3/s')
    expect(r.kind === 'residual' && r.rec.time).toBe(0.25)
    expect(r.kind === 'residual' && r.rec.fields.omega).toBe(6e-4)
  })
})

describe('vof (vof.rs:665)', () => {
  it('parses step lines into a residual and a metric', () => {
    const out = classifyLine('step    12  t =       0.01  dt     0.0005  alphaCo      0.3  x2 sub  p_rgh 1.2345678901234567e-03 -> 1.2e-05 in 14 iters  continuity 3.4e-09  alpha [-1.0e-06, 1]', 'vof')
    expect(out.map((o) => o.kind)).toEqual(['residual', 'metric'])
    const r = out[0]
    expect(r.kind === 'residual' && r.rec).toMatchObject({ iter: 12, time: 0.01, fields: { p_rgh: 1.2345678901234567e-3, continuity: 3.4e-9 } })
    const m = out[1]
    expect(m.kind === 'metric' && m.rec.metrics).toMatchObject({ dt: 0.0005, alphaCo: 0.3, subCycles: 2, alphaMax: 1 })
  })
})

describe('datacentre (datacentre.rs:546)', () => {
  it('turns fan lines into metrics, not residuals', () => {
    const [m] = classifyLine('  iter     3  crac1: Q = 0.1234 m^3/s, dp = 12.3 Pa  |  crac2: Q = 0.2000 m^3/s, dp = 8.0 Pa', 'datacentre')
    expect(m.kind).toBe('metric')
    expect(m.kind === 'metric' && m.rec.metrics).toEqual({ 'crac1.Q': 0.1234, 'crac1.dp': 12.3, 'crac2.Q': 0.2, 'crac2.dp': 8 })
  })
  it('GUI-23: the folder of the last state is a written one, however the program spells it', () => {
    expect(classifyLine('fields written to cases\\room.dc_jsonc\\60 in 0.064 s', 'datacentre')).toEqual([{ kind: 'written', dir: 'cases\\room.dc_jsonc\\60' }])
    expect(classifyLine('fields written to cases/a in b_jsonc/last in 1.250 s', 'datacentre')).toEqual([{ kind: 'written', dir: 'cases/a in b_jsonc/last' }])
  })
})

describe('common lines', () => {
  it('recognises converged, written, error, iterating, banner, summary', () => {
    expect(classifyLine('converged: every residualControl entry met', 'kEpsilon')[0]).toEqual({ kind: 'converged', message: 'every residualControl entry met' })
    expect(classifyLine('written to ../cases/ch/4000', 'kEpsilon')[0]).toEqual({ kind: 'written', dir: '../cases/ch/4000' })
    expect(classifyLine('    written to cases/plume_jsonc/0.5', 'plume')[0]).toEqual({ kind: 'written', dir: 'cases/plume_jsonc/0.5' })
    expect(classifyLine('  written to cases/dam_jsonc/0.2', 'vof')[0]).toEqual({ kind: 'written', dir: 'cases/dam_jsonc/0.2' })
    // ofgpu-lowmach says its largest Mach number behind the folder.
    expect(classifyLine('    written to cases/a b_jsonc/60  M max 0.0104008 mean 0.00901186', 'lowmach')[0]).toEqual({ kind: 'written', dir: 'cases/a b_jsonc/60' })
    // The transient drivers' checkpoint line ends in "written to <file> (...)"
    // too, and it names a .mcr file, not a results directory.
    expect(classifyLine('    restart checkpoint written to cases/plume_jsonc/restart.mcr (t = 0.5, p0 = 101325)', 'lowmach')).toEqual([])
    expect(classifyLine('  restart checkpoint written to r.mcr (t = 1, p0 = 2)', 'vof')).toEqual([])
    expect(classifyLine('phi loaded from the restart checkpoint - not re-derived from U', 'buoyant')).toEqual([])
    expect(classifyLine('error: no case directory given', 'kEpsilon')[0]).toEqual({ kind: 'error', message: 'no case directory given' })
    expect(classifyLine('ofgpu-vof: -endTime must be positive', 'vof')[0]).toEqual({ kind: 'error', message: '-endTime must be positive' })
    expect(classifyLine('benchmark aborted: out of memory', 'none')[0]).toEqual({ kind: 'error', message: 'out of memory' })
    expect(classifyLine('iterating 4000 times, relax k 0.7 epsilon 0.7', 'kEpsilon')[0]).toEqual({ kind: 'iterating', total: 4000 })
    // GUI-14: the limit of a run as ofgpu-buoyant, -lowmach and -compressible say it.
    for (const [line, total] of [
      ['steady: up to 700 outer iterations of 1 x [2 x SIMPLE + k-epsilon + T], stopping when every residual is below 1e-06', 700],
      ['output final state: duct/1000  (steady: the label is the iteration count 0 + 1000 (SPEC-LIT §44.9); 0/ is not written)', 1000],
      ['run: transient PIMPLE, 176 steps, ddt Euler (1st order implicit), deltaT 3.5935e-06', 176],
    ] as const) expect(classifyLine(line, 'kEpsilon')[0], line).toEqual({ kind: 'iterating', total, ...(total === 700 ? {} : { fixed: true }) })
    expect(classifyLine('ofgpu k-epsilon | NVIDIA GeForce RTX 5070 Ti sm_120 | 16303 MiB | precision double', 'kEpsilon')[0]).toEqual({
      kind: 'banner',
      tag: 'k-epsilon',
      device: 'NVIDIA GeForce RTX 5070 Ti',
      memMB: 16303,
    })
    expect(classifyLine('4000 iterations in 2.300e+01 s  ->  5.750e+00 ms/iteration  ->  8.696e+01 Mcell-iterations/s', 'kEpsilon')[0]).toEqual({ kind: 'summary', iterations: 4000, seconds: 23 })
  })
  it('ignores unrelated lines', () => {
    expect(classifyLine('nu = 1.5e-05 | Cmu 0.09 C1 1.44 C2 1.92 sigmak 1 sigmaEps 1.3', 'kEpsilon')).toEqual([])
    expect(classifyLine('mesh uploaded in 1.52 s', 'kEpsilon')).toEqual([])
    expect(classifyLine('', 'kEpsilon')).toEqual([])
  })
})

describe('generic style', () => {
  it('reads the mockup-style line with a Greek epsilon', () => {
    const [r] = classifyLine('Iter 1000: Continuity: 2.3e-3  U: 4.1e-4  k: 6.2e-4  ε: 8.1e-4', 'generic')
    expect(r.kind === 'residual' && r.rec).toMatchObject({ iter: 1000, fields: { continuity: 2.3e-3, U: 4.1e-4, k: 6.2e-4, epsilon: 8.1e-4 } })
  })
  it('falls through to the real formats too', () => {
    expect(classifyLine('    400  epsilon res 3.612e-04 (14)  k res 2.081e-04 (9)  max dk/k 1.734e-02', 'generic')[0].kind).toBe('residual')
    expect(classifyLine('iter     40  |U| res 0.0012  |p| res 3.400e-05  contErr 1e-07', 'generic')[0].kind).toBe('residual')
  })
})

describe('cht driver', () => {
  it('parses the per-region pairs of one iteration line into one record', () => {
    const out = classifyLine('iter     12  T res 1.200e-03 (4)  T[die] 3.100e-04  T[solder] 2.000e-04', 'cht')
    expect(out).toHaveLength(1)
    const r = out[0]
    expect(r.kind).toBe('residual')
    if (r.kind !== 'residual') return
    expect(r.rec.iter).toBe(12)
    expect(r.rec.fields).toEqual({ T: 1.2e-3, 'T[die]': 3.1e-4, 'T[solder]': 2.0e-4 })
    expect(r.rec.solverIters).toEqual({ T: 4 })
  })

  it("reads S1's report line as an end-of-run metric", () => {
    const die = classifyLine("    region 'die'      row scale 1.000e+00 of largest | residual initial 4.1e-01 -> final 3.2e-15 | met", 'cht')
    expect(die).toHaveLength(1)
    expect(die[0].kind).toBe('metric')
    if (die[0].kind !== 'metric') return
    expect(die[0].rec.metrics).toEqual({ 'residual[die]': 3.2e-15, 'met[die]': 1 })
    expect(die[0].rec.iter).toBeNull()
    const solder = classifyLine("    region 'solder'   row scale 2.4e-02 of largest   | residual initial 1.0e+00 -> final 2.7e-13 | NOT met", 'cht')
    expect(solder[0].kind).toBe('metric')
    if (solder[0].kind !== 'metric') return
    expect(solder[0].rec.metrics).toEqual({ 'residual[solder]': 2.7e-13, 'met[solder]': 0 })
    expect(solder[0].rec.iter).toBeNull()
  })

  it('a NOT-converged verdict is not a converged event', () => {
    expect(
      classifyLine("  converged: no - region 'solder' final 2.7e-13 > tolerance 1.000e-14; the global residual 3.2e-15 does not see it", 'cht'),
    ).toEqual([])
    expect(classifyLine('  converged: yes', 'cht')).toEqual([{ kind: 'converged', message: 'yes' }])
  })

  it('keeps every generic line', () => {
    const lines = [
      'Iter 1000: Continuity: 2.3e-3  U: 4.1e-4  k: 6.2e-4  ε: 8.1e-4',
      'iter     40  |U| res 0.0012  |p| res 3.400e-05  contErr 1e-07  T [300, 373.15] K  rho [0.95, 1.18] kg/m3  p0 101325 Pa  dp0/dt 0.5 Pa/s',
      'step    12  t =       0.01  dt     0.0005  alphaCo      0.3  x2 sub  p_rgh 1.2345678901234567e-03 -> 1.2e-05 in 14 iters  continuity 3.4e-09  alpha [-1.0e-06, 1]',
    ]
    for (const l of lines) expect(classifyLine(l, 'cht')).toEqual(classifyLine(l, 'generic'))
    // The lowmach line keeps generic's exact routing: parseLowmach's residual
    // (lowmachMetrics is the 'lowmach' style's own extra, and cht must stay
    // byte-for-byte what generic was).
    const lm = classifyLine(lines[1], 'cht')
    expect(lm).toHaveLength(1)
    expect(lm[0].kind === 'residual' && lm[0].rec.fields).toEqual({ U: 0.0012, p: 3.4e-5, continuity: 1e-7 })
  })
})

describe('run ended line (lowmach.rs run_end_line)', () => {
  const cases = [
    { line: 'run ended: budget | 30 iterations reached | exit code 0', word: 'budget', detail: '30 iterations reached', exitCode: 0 },
    { line: 'run ended: budget | endTime 0.03 s reached in 30 steps | exit code 0', word: 'budget', detail: 'endTime 0.03 s reached in 30 steps', exitCode: 0 },
    { line: 'run ended: diverged | diverged at outer iteration 12: a field went non-finite (NaN/Inf) | exit code 2', word: 'diverged', detail: 'diverged at outer iteration 12: a field went non-finite (NaN/Inf)', exitCode: 2 },
    { line: 'run ended: refused | -writeInterval: "10" is not supported by ofgpu | exit code 3', word: 'refused', detail: '-writeInterval: "10" is not supported by ofgpu', exitCode: 3 },
    { line: 'run ended: error | boom | exit code 1', word: 'error', detail: 'boom', exitCode: 1 },
  ] as const

  it.each(cases)('$word: $detail', ({ line, word, detail, exitCode }) => {
    expect(parseRunEndLine(line)).toEqual({ word, detail, exitCode })
    expect(RUN_END_EXIT_CODES[word]).toBe(exitCode)
    for (const style of ['lowmach', 'kEpsilon', 'none'] as const) {
      expect(classifyLine(line, style)).toEqual([{ kind: 'runEnded', word, detail, exitCode }])
    }
  })

  it('keeps a detail with " | " whole, keeps an empty detail, and drops a trailing CR', () => {
    expect(parseRunEndLine('run ended: error | a | b | exit code 1')).toEqual({ word: 'error', detail: 'a | b', exitCode: 1 })
    expect(parseRunEndLine('run ended: error |  | exit code 1')).toEqual({ word: 'error', detail: '', exitCode: 1 })
    expect(parseRunEndLine('run ended: budget | 30 iterations reached | exit code 0\r')).toEqual({ word: 'budget', detail: '30 iterations reached', exitCode: 0 })
  })

  it('does not mistake old or foreign lines for a run end', () => {
    expect(parseRunEndLine('run ended: timeout | x | exit code 4')).toBeNull()
    expect(parseRunEndLine('  run ended: budget | x | exit code 0')).toBeNull()
    expect(parseRunEndLine('run ended: budget | x')).toBeNull()
    expect(parseRunEndLine('converged')).toBeNull()
    expect(parseRunEndLine('error: boom')).toBeNull()
    expect(classifyLine('error: boom', 'lowmach')).toEqual([{ kind: 'error', message: 'boom' }])
  })
})

// T20-GUI-01: an exit-0 line a driver prints with its own name in front is
// not an error. Every fixture below is the driver's format string with its
// values filled in; the Rust source is named on each line.
describe('a passing run prints no error (T20-GUI-01)', () => {
  const errors = (line: string) => classifyLine(line, 'none').filter((e) => e.kind === 'error')

  it('T1: the notices N1 and N1d of SPEC-LIT 138.9 are not errors (common/mod.rs:817)', () => {
    const n1 =
      "ofgpu-par: note: cases/plume.jsonc: the case mode runs the MAP, HALO, REDUCTION and KRYLOV gates of SPEC-LIT 138.8 on the case's mesh with the gates' own systems and controls, and uses nothing else the case states (SPEC-LIT 138.9). Not used:"
    const n1d =
      "ofgpu-decompose: note: cases/channel: ofgpu-decompose runs the sweep, reduction and Krylov gates of SPEC-LIT 71.8, 72.8 and 73.8 on the case's mesh with the gates' own systems and controls, and uses nothing else the case states (SPEC-LIT 138.9). Not used:"
    expect(errors(n1)).toEqual([])
    expect(errors(n1d)).toEqual([])
    expect(errors(n1d + '\r')).toEqual([])
  })

  it('T2: the PASS verdict is not an error, the FAIL verdict is (par.rs:1654, par.rs:1661)', () => {
    expect(errors('ofgpu-par: PASS - 2 worlds, 4 rotations, every gate bit for bit (worst == 0) with the whole mesh\'s iteration counts, 3.2 s')).toEqual([])
    expect(classifyLine('ofgpu-par: FAIL - 1 of 4 rotations failed a gate, 3.2 s', 'none')).toEqual([
      { kind: 'error', message: 'FAIL - 1 of 4 rotations failed a gate, 3.2 s' },
    ])
  })

  it('T3: every other exit-0 line of the survey is not an error', () => {
    const lines = [
      'ofgpu-automesher: checking layout cases/site/mesh/regions.json (SPEC-LIT §92.14.5, §97)', // automesher.rs:275
      'ofgpu-automesher: checking cases/site (SPEC-LIT §92.14.5)', // automesher.rs:306
      'ofgpu-automesher: dry run - the surface stages ran; meshing was not attempted.', // automesher.rs:351
      'ofgpu-automesher: wrote cases/site/fluid/polyMesh (120345 cells, fluid)', // automesher.rs:417
      'ofgpu-automesher: wrote cases/site/mesh/regions.json (3 regions, 2 interfaces)', // automesher.rs:424
      'ofgpu-automesher: wrote cases/site/constant/polyMesh (120345 cells)', // automesher.rs:432
      'ofgpu-automesher: wrote cases/site/site_summary.json', // automesher.rs:442
      'ofgpu-automesher: total 12.3 s', // automesher.rs:443
      'ofgpu-automesher: wrote cases/box/constant/polyMesh (5120 tetrahedra, 640 prisms; dihedral 12.3456 .. 150.1234 degrees)', // automesher.rs:507
      "ofgpu-automesher: OFGPU_RUN_ID='a b' is not a run id (1 to 64 characters from [A-Za-z0-9._-]); the summary records run_id: null", // automesher/identity.rs:81
      'ofgpu-compressible: 200 steps in 4.56 s', // compressible.rs:2067
      'ofgpu-compressible: 350 iterations, residualControl met in 1.20 s', // compressible.rs:2067
    ]
    for (const line of lines) expect(errors(line), line).toEqual([])
  })

  it('T4: the failing-path lines are still errors', () => {
    expect(classifyLine('ofgpu-vof: -endTime must be positive', 'vof')).toEqual([{ kind: 'error', message: '-endTime must be positive' }])
    expect(classifyLine('error: no case directory given', 'kEpsilon')).toEqual([{ kind: 'error', message: 'no case directory given' }])
    expect(classifyLine('ofgpu-par: decompose: a mesh cannot be cut into 0 parts', 'none')).toEqual([
      { kind: 'error', message: 'decompose: a mesh cannot be cut into 0 parts' },
    ])
    expect(classifyLine('ofgpu-cht: no case directory given', 'cht')).toEqual([{ kind: 'error', message: 'no case directory given' }])
    // a note, a verdict or a summary only in its own shape: the same words
    // in a failing line stay an error
    expect(errors('ofgpu-par: the note: field is missing')).toHaveLength(1)
    expect(errors('ofgpu-vof: note: unexpected token')).toHaveLength(1)
    expect(errors('ofgpu-compressible: cannot start its worker thread: 200 steps in 4.56 s')).toHaveLength(1)
    expect(errors('ofgpu-vof: wrote nothing')).toHaveLength(1)
  })
})

// GUI-02: the fast solver's lines (ultrafast-mode/src/main.rs, src/verify.rs), and the outer-pass count ofgpu-vof adds.
describe('ultrafast (ultrafast-mode/src/main.rs)', () => {
  it('parses the step line', () => {
    const out = classifyLine('step     20  t 0.20000  dt 1.026e-2  Co 0.06  pressure  4 iterations, dt div u 4.9e-6  max |U| 0.037  volume -2.8e-9', 'ultrafast')
    expect(out).toHaveLength(2)
    expect(out[0]).toMatchObject({ kind: 'residual', rec: { iter: 20, time: 0.2, wall: null, fields: { continuity: 4.9e-6 }, solverIters: { p: 4 } } })
    expect(out[1]).toMatchObject({ kind: 'metric', rec: { iter: 20, time: 0.2, metrics: { dt: 1.026e-2, Co: 0.06, Umax: 0.037, volumeDrift: -2.8e-9 } } })
    expect(classifyLine('step    100  t 3.10000  dt 1.0e-2  Co 1.90  pressure 12 iterations, dt div u 1.6e-6  max |U| 2.105  volume +9.5e-11', 'ultrafast')).toHaveLength(2)
  })

  it('reads where the results and the report went, on either path separator', () => {
    expect(classifyLine('results in cases\\sloshingTank_ultrafast', 'ultrafast')).toEqual([{ kind: 'written', dir: 'cases\\sloshingTank_ultrafast' }])
    expect(classifyLine('report in cases\\a_verify\\verify.md and cases\\a_verify\\verify.csv', 'ultrafast')).toEqual([{ kind: 'written', dir: 'cases\\a_verify' }])
    expect(classifyLine('report in cases/a_verify/verify.md', 'ultrafast')).toEqual([{ kind: 'written', dir: 'cases/a_verify' }])
    // The words mean nothing in another driver's log.
    expect(classifyLine('results in cases/x', 'vof')).toEqual([])
  })

  it('keeps the exit line of a comparison that is not whole as the error it is', () => {
    expect(classifyLine('ofgpu-ultrafast: the comparison is not whole; the report says why', 'ultrafast')).toEqual([{ kind: 'error', message: 'the comparison is not whole; the report says why' }])
    expect(classifyLine('  note: vof.sigma = 0.0728 N/m is NOT applied: this solver has no surface tension force yet', 'ultrafast')).toEqual([])
  })
})

describe('vof with more than one outer pass (vof.rs, SPEC-LIT 20.11)', () => {
  it('still parses the step line', () => {
    const out = classifyLine('step    12  t =       0.01  dt     0.0005  alphaCo      0.3  x2 sub  p_rgh 1.2e-03 -> 1.2e-05 in 14 iters x3 outer  continuity 3.4e-09  alpha [-1.0e-06, 1]  T [77.3, 77.4]', 'vof')
    expect(out[0]).toMatchObject({ kind: 'residual', rec: { iter: 12, fields: { p_rgh: 1.2e-3, continuity: 3.4e-9 } } })
  })
})

describe('compressible (rust/src/compressible/mod.rs OuterReport::line)', () => {
  // Captured from cases/compressibleTube.jsonc -iters 40.
  const LOG = `step 1 outer 1 (final): Ux 1.000e0 Uy 1.000e0 Uz 1.000e0 p 1.000e0 h0 1.000e0 mass 2.271e-17 M_max 0.1440 M_mean 0.1440
step 10 outer 1 (final): Ux 4.103e-2 Uy 6.003e-2 Uz 6.847e-2 p 3.233e-2 h0 1.007e-1 mass 4.879e-17 M_max 0.1440 M_mean 0.1438
step 40 outer 1 (final): Ux 1.181e-2 Uy 1.490e-2 Uz 1.882e-2 p 1.109e-2 h0 1.825e-2 mass 5.834e-17 M_max 0.1440 M_mean 0.1431
    final state written at 0.0004 to cases\\compressibleTube_jsonc
ofgpu-compressible: 40 steps in 0.58 s`

  it('keeps the Mach numbers apart from the residuals', () => {
    const out = LOG.split('\n').flatMap((l) => classifyLine(l, 'compressible'))
    expect(out.map((o) => o.kind)).toEqual(['residual', 'metric', 'residual', 'metric', 'residual', 'metric', 'written'])
    expect(out[2]).toMatchObject({ rec: { iter: 10, fields: { Ux: 4.103e-2, Uy: 6.003e-2, Uz: 6.847e-2, U: 6.847e-2, p: 3.233e-2, h0: 0.1007, continuity: 4.879e-17 } } })
    expect(out[3]).toMatchObject({ rec: { iter: 10, metrics: { M_max: 0.144, M_mean: 0.1438 } } })
    expect(out[6]).toEqual({ kind: 'written', dir: 'cases\\compressibleTube_jsonc' })
  })

  it('takes the model, the clipped cells and the end of a steady run', () => {
    const out = classifyLine('step 7 outer 2: Ux 1.000e-1 Uy NaN Uz 1.000e-1 p 1.000e0 h0 1.000e0 mass 1.000e-9 M_max 2.0000 M_mean 1.5000 nuTilda 3.000e-4 BOUNDS 12 (T 12, p_abs 0, rho 0)', 'compressible')
    expect(out[0]).toMatchObject({ rec: { iter: 7, fields: { nuTilda: 3e-4, U: NaN } } })
    expect(out[1]).toMatchObject({ rec: { metrics: { M_max: 2, M_mean: 1.5, clippedCells: 12 } } })
    expect(classifyLine('ofgpu-compressible: 350 iterations, residualControl met in 1.20 s', 'compressible')).toEqual([{ kind: 'converged', message: 'residualControl met' }])
  })
})
