// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-14 2: the time told before a run, from the finished runs of this computer.
import { describe, expect, it } from 'vitest'
import { newTankCase, newTankForm, runCost, runExpectedWords, runSpeedOf, speedsLike, tankCost, tankExample, tankKindOf, tankMapTime, tankNotes, tankSpeeds, tankSummary, vofTakesGraph, withTankClosed, withTankEvaporation, withTankShape, type RunSpeed } from './index'

const parseJsoncish = (t: string) => JSON.parse(t.replace(/^\s*\/\/.*$/gm, '')) as unknown
const box = newTankForm()
const cells = box.cells.reduce((n, v) => n * v)
const speed = (over: Partial<RunSpeed> = {}): RunSpeed => ({ program: 'ofgpu-ultrafast', card: 'a card', cells, steps: 400, step: 0.02, rest: 3, tank: { round: false, heat: true, pressure: 'DIC' }, endTime: null, ...over })

describe('what a finished run says of its speed', () => {
  const run = { card: 'a card', took: 30, tank: null, seen: null }
  it('from its own closing line: the fast program, the accurate one, a map', () => {
    expect(runSpeedOf({ ...run, program: 'ofgpu-ultrafast', lines: ['case a b: 80 x 40 x 40 cells of 25.0 x 25.0 x 25.0 mm', '352 steps to t = 10 s in 0.704 s: 500.0 steps/s, 7e7 cell updates/s'] })).toMatchObject({ cells: 128000, steps: 352, step: 0.002, rest: 29.296 })
    expect(runSpeedOf({ ...run, program: 'ofgpu-vof', lines: ['mesh: 500 cells, 955 internal faces', '80 steps to t = 0.3 in 24.00 s (3.2 steps/s)'] })).toMatchObject({ cells: 500, steps: 80, step: 0.3, rest: 6 })
    expect(runSpeedOf({ ...run, program: 'ofgpu-ultrafast-map', lines: ['map of a: 240 runs of 50 x 25 x 25 cells to 6 s', '240 runs in 24.0 s: 36000 an hour'] })).toMatchObject({ cells: 31250, steps: 240, step: 0.1, rest: 6, endTime: 6 })
  })
  it('a map of a few rows says nothing: they do not go side by side', () => {
    const map = (n: number) => runSpeedOf({ ...run, program: 'ofgpu-ultrafast-map', lines: ['map of a: 20 runs of 50 x 25 x 25 cells to 6 s', `${n} runs in 24.0 s: 36000 an hour`] })
    expect([map(1), map(9), map(10)?.steps]).toEqual([null, null, 10])
  })
  it('else from the clock between its steps, and nothing without cells or steps', () => {
    expect(runSpeedOf({ ...run, program: 'ofgpu-lowmach', lines: ['mesh: 192 cells, 1'], seen: { steps: 50, seconds: 25 } })).toMatchObject({ step: 0.5, rest: 5 })
    expect(runSpeedOf({ ...run, program: 'ofgpu-lowmach', lines: ['mesh: 192 cells, 1'] })).toBeNull()
    expect(runSpeedOf({ ...run, program: 'ofgpu-lowmach', lines: [], seen: { steps: 50, seconds: 25 } })).toBeNull()
  })
  it('the kind of a tank', () => {
    // As the form writes them.
    for (const f of [box, withTankEvaporation(box, false), withTankShape(box, { shape: 'sphere', radius: 1 })]) expect(tankKindOf(parseJsoncish(newTankCase(f)))).toMatchObject({ round: f.shape !== 'box', heat: f.evaporation !== null })
    expect(tankKindOf({ vof: { tank: { shape: 'box', baffles: [{}] } } })).toMatchObject({ round: true, heat: false })
    expect([tankKindOf({ vof: {} }), tankKindOf({ mesh: {} })]).toEqual([{ round: false, heat: false, pressure: 'DIC' }, null])
  })
})

describe('the time told before a run', () => {
  it('is of the same program and kind within a factor of four in cells, and stays as it was without one', () => {
    const like = (over: Partial<RunSpeed>) => speedsLike([speed(over)], 'ofgpu-ultrafast', { round: false, heat: true }, cells).length
    expect([like({}), like({ cells: cells * 3.9 }), like({ cells: cells * 4.1 }), like({ cells: cells / 4.1 }), like({ program: 'ofgpu-vof' }), like({ tank: { round: true, heat: true, pressure: 'DIC' } }), like({ tank: { round: false, heat: false, pressure: 'DIC' } }), like({ tank: null })]).toEqual([1, 1, 0, 0, 0, 0, 0, 0])
    expect(tankCost(box, 0, [speed({ program: 'ofgpu-vof', cells: cells * 9 })])).toEqual(tankCost(box))
  })
  it('scales by the steps of this run, over the newest three', () => {
    const at = (step: number) => tankCost(box, 0, [speed({ step })]).fast
    expect(at(0.04).quiet - 3).toBeCloseTo(2 * (at(0.02).quiet - 3), 9)
    const four = [0.02, 0.06, 0.03, 0.9].map((step) => speed({ step }))
    const c = tankCost(box, 0, four).fast
    expect([c.measured, c.now, c.quiet, c.busy]).toEqual([true, at(0.02).now, at(0.02).quiet, at(0.06).busy])
    expect(tankCost({ ...box, endTime: 2 * box.endTime }, 0, [speed()]).fast.now - 3).toBeCloseTo(2 * (at(0.02).now - 3), 9)
    expect(tankCost(box, 0, four).accurate).toEqual(tankCost(box).accurate)
  })
  it('a map, the notes and the assistant\'s summary take them too', () => {
    const map = speed({ program: 'ofgpu-ultrafast-map', steps: 20, step: 1.5, rest: 2, endTime: box.endTime })
    expect(tankMapTime(box, 100, 'none', null, [map])).toEqual({ quiet: 152, busy: 152, now: 152, measured: true })
    expect(tankMapTime(box, 100, 'none', null, [speed()])).toEqual(tankMapTime(box, 100, 'none'))
    const vof = speed({ program: 'ofgpu-vof', step: 7, rest: 5 })
    const said = (s: RunSpeed[]) => tankNotes({ ...box, pressureSolver: { preconditioner: 'DIC', own: true } }, s).find((n) => n.code === 'pressureFaster')?.en
    expect(said([vof])).not.toBe(said([]))
    expect(JSON.stringify(tankSummary(box, [speed()]))).toContain('measured on this computer')
    expect(tankExample('shipHydrogen').form.shape).not.toBe('box')
  })
})

describe('GUI-23: ofgpu-vof with each step as one graph', () => {
  it('is a kind of its own: told from runs with -graph, where there is none from those without, and those never from it', () => {
    const run = (step: number, graph: boolean, more = 1) => speed({ program: 'ofgpu-vof', cells: cells * more, step, tank: { round: false, heat: box.evaporation !== null, pressure: 'DIC', ...(graph ? { graph } : {}) } })
    const told = (graph: boolean, ...s: RunSpeed[]) => tankCost(box, 0, tankSpeeds(box, s, graph)).accurate
    const [slow, fast] = [run(0.2, false), run(0.05, true)]
    expect(told(true, fast, slow)).toEqual(tankCost(box, 0, [fast]).accurate)
    expect(told(false, fast, slow)).toEqual(tankCost(box, 0, [slow]).accurate)
    // Nothing measured of it: the time without it, and without any run the table's.
    expect(told(true, slow)).toEqual(told(false, slow))
    expect(told(true, run(0.05, true, 9), slow)).toEqual(told(false, slow))
    expect(told(false, fast)).toEqual(tankCost(box).accurate)
    expect(told(true)).toEqual(tankCost(box).accurate)
    // The fast program's runs are left as they are, and a map checks its rows without the graph.
    expect(tankCost(box, 0, tankSpeeds(box, [speed(), fast], true)).fast).toEqual(tankCost(box, 0, [speed()]).fast)
    const map = speed({ program: 'ofgpu-ultrafast-map', steps: 20, step: 1.5, rest: 2, endTime: box.endTime })
    expect(tankMapTime(box, 100, 'vof', null, [map, fast, slow])).toEqual(tankMapTime(box, 100, 'vof', null, [map, slow]))
  })
  it('the cases that the program takes with it', () => {
    const of = (edit: (c: any) => void = () => {}, f = withTankEvaporation(box, false)) => {
      const c = parseJsoncish(newTankCase(f)) as any
      edit(c)
      return vofTakesGraph(c)
    }
    expect([of(), of(undefined, box), of((c) => (c.numerics.algorithm.outerCorrectors = 1)), of((c) => (c.vof.gasSpace = null)), of((c) => (c.vof.buoyancy = false))]).toEqual([true, true, true, true, true])
    expect([
      of((c) => (c.numerics.ddt = 'backward')), of((c) => (c.numerics.algorithm.outerCorrectors = 2)), of((c) => (c.vof.marangoni = { dSigmaDT: -1e-4 })),
      of((c) => (c.turbulence = { kind: 'RAS', model: 'kEpsilon' })), of(undefined, withTankClosed(box, true)), of(undefined, { ...box, buoyancy: true, beta: 5e-3 }),
      of((c) => (c.numerics.solvers.find((s: any) => new RegExp(`^(${s.match})$`).test('p_rgh')).preconditioner = 'GAMG')),
      of((c) => c.numerics.solvers.unshift({ match: 'U', solver: 'GAMG', preconditioner: 'none', tolerance: 1e-7 })),
    ]).toEqual(Array(8).fill(false))
    // GAMG on a field that this program does not solve is not in its way.
    expect(of((c) => c.numerics.solvers.unshift({ match: 'k', solver: 'GAMG', preconditioner: 'none', tolerance: 1e-7 }))).toBe(true)
    expect([vofTakesGraph({ mesh: {} }), vofTakesGraph(null)]).toEqual([false, false])
  })
})

describe('GUI-15: the time told before a run of any program with a pace', () => {
  const kind = 'double steady kEpsilon'
  const own = (over: Partial<RunSpeed> = {}): RunSpeed => ({ program: 'ofgpu-k-epsilon', card: 'a card', cells: 1000, steps: 100, step: 0.1, rest: 2, tank: null, endTime: null, kind, ...over })
  const of = (speeds: RunSpeed[], over: Partial<Parameters<typeof runCost>[1]> = {}) => runCost(speeds, { program: 'ofgpu-k-epsilon', kind, cells: 1000, steps: 300, steady: false, atMost: false, ...over })
  it('is the start and so many steps of a run like it, and nothing without one', () => {
    expect(of([own()])).toEqual({ quiet: 32, busy: 32, steps: 300, steady: false, atMost: false })
    for (const other of [{ program: 'ofgpu-sa' }, { cells: 4100 }, { cells: 240 }, { kind: 'single steady kEpsilon' }, { kind: undefined }]) expect(of([own(other)])).toBeNull()
    expect([of([]), of([own()], { cells: null }), of([own()], { steps: null })]).toEqual([null, null, null])
  })
  it('a step of another mesh costs between the same and as many times more as it has cells', () => {
    expect(of([own({ cells: 500 })])).toMatchObject({ quiet: 32, busy: 62 })
    expect(of([own({ cells: 2000 })])).toMatchObject({ quiet: 17, busy: 32 })
  })
  it('is over the newest three', () => {
    expect(of([0.1, 0.2, 0.15, 9].map((step) => own({ step })))).toMatchObject({ quiet: 32, busy: 62 })
  })
  it('in words: at most for a steady run, where it is from, and what may change it', () => {
    const [ko, en] = (['ko', 'en'] as const).map((l) => runExpectedWords({ quiet: 32, busy: 62, steps: 300, steady: true, atMost: true }, l))
    expect(ko.time).toBe('최대 32~62초 (반복 300번까지, 이 컴퓨터에서 전에 잰 값)')
    expect(en.time).toBe('at most 32~62 s (up to 300 iterations, measured on this computer)')
    expect([ko.note, en.note]).toEqual([expect.stringMatching(/그래픽카드가 그때보다 바쁘거나 한가하면 달라집니다.*수렴하면/), expect.stringMatching(/busier or freer.*converges/)])
    expect(runExpectedWords({ quiet: 32, busy: 32, steps: 300, steady: false, atMost: false }, 'ko').time).toBe('32초 (300스텝, 이 컴퓨터에서 전에 잰 값)')
    expect(runExpectedWords({ quiet: 32, busy: 32, steps: 300, steady: true, atMost: false }, 'en').time).toBe('32 s (300 iterations, measured on this computer)')
    expect(runExpectedWords({ quiet: 32, busy: 32, steps: null, steady: false, atMost: false }, 'ko').time).toBe('32초 (이 컴퓨터에서 전에 잰 값)')
  })
  it('a transient run that prints one step alone is timed by its closing table', () => {
    const lines = ['mesh: 384 cells, 976 internal faces', '  units of work                          200', '  writes                                 1', '  wall clock, TIME LOOP ALONE            31.262 s   (no setup, no IO)', '  wall clock, INCLUDING setup + writes   32.449 s   (of which IO 0.010 s)']
    const s = runSpeedOf({ program: 'ofgpu-buoyant', card: null, took: 32.7, tank: null, seen: null, lines, kind })!
    expect([s.steps, s.step, s.rest]).toEqual([200, expect.closeTo(0.15631, 6), expect.closeTo(1.438, 6)])
    expect(runSpeedOf({ program: 'ofgpu-plume', card: null, took: 11, tank: null, seen: null, lines: lines.map((l) => l.replace('units of work ', 'time steps    ')), kind })).toMatchObject({ steps: 200 })
  })
  it('the closing lines of the turbulence programs and of ofgpu-compressible', () => {
    const of1 = (line: string) => runSpeedOf({ program: 'ofgpu-sa', card: null, took: 50, tank: null, seen: null, lines: ['mesh: 384 cells, 976 internal faces', line] })
    expect(of1('40 iterations in 2.063e+00 s  ->  5.157e+01 ms/iteration  ->  7.446e-03 Mcell-iterations/s')).toMatchObject({ steps: 40, step: expect.closeTo(0.051575, 6) })
    expect(of1('ofgpu-compressible: 176 steps in 40.04 s')).toMatchObject({ steps: 176, step: expect.closeTo(0.2275, 6) })
  })
  it('of a run that stops once it converges, also what it would take if it did where one like it did', () => {
    const conv = own({ converged: 50 })
    expect(of([conv], { steady: true, atMost: true })).toEqual({ quiet: 32, busy: 32, steps: 300, steady: true, atMost: true, early: { steps: 50, seconds: 7 } })
    expect(of([conv], { steady: true, atMost: true, steps: 40 })).not.toHaveProperty('early')
    expect(of([conv], { steady: true })).not.toHaveProperty('early')
    const e = { quiet: 32, busy: 32, steps: 300, steady: true, atMost: true, early: { steps: 50, seconds: 7 } }
    expect(runExpectedWords(e, 'ko').note).toContain('전에 비슷한 계산은 50번째에 수렴했고, 이번에도 그렇다면 약 7초입니다')
    expect(runExpectedWords(e, 'en').note).toContain('an earlier run like it did at iteration 50, which would be about 7 s')
    expect(runSpeedOf({ program: 'ofgpu-sa', card: null, took: 30, tank: null, seen: { steps: 50, seconds: 25 }, lines: ['mesh: 500 cells, 1 internal'], converged: 51 })).toMatchObject({ converged: 51 })
  })
  it('a run states the kind it was of, and its cells where its log has none', () => {
    const run = { program: 'ofgpu-datacentre', card: null, took: 30, tank: null, seen: { steps: 50, seconds: 25 }, lines: ['room: 4320 cells'] }
    expect(runSpeedOf({ ...run, kind, cells: 4320 })).toMatchObject({ kind, cells: 4320, step: 0.5 })
    expect(runSpeedOf(run)).toBeNull()
  })
})
