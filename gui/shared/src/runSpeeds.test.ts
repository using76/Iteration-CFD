// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-14 2: the time told before a run, from the finished runs of this computer.
import { describe, expect, it } from 'vitest'
import { newTankCase, newTankForm, runSpeedOf, speedsLike, tankCost, tankExample, tankKindOf, tankMapTime, tankNotes, tankSummary, withTankEvaporation, withTankShape, type RunSpeed } from './index'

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
