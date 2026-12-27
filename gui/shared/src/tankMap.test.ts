// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-09 part B: the map of many conditions - its ranges, command, times, table and grid.
import { describe, expect, it } from 'vitest'
import {
  getBinary, newTankForm, parseTankMap, tankCost, TANK_MAP_FIGURES, TANK_MAP_WARNINGS, tankLevelAt, tankMapArgs, tankMapAsked, tankMapCommand, tankMapFits, tankMapAxes, tankMapAxis, tankMapCheck, tankMapFault, tankMapFigureWords, tankMapGrid, tankMapLabel, tankMapName, tankMapOver,
  tankMapProgress, tankMapRanges, tankMapRowTime, tankMapRuns, tankMapSnapped, tankMapTime, tankMapValues, tankMapWarning, tankMapWays, tankOfMapRow, withTankShape, type TankForm,
} from './index'

const f: TankForm = { ...newTankForm(), cells: [48, 32, 32], endTime: 10, motion: { centre: null, table: null, moves: { surge: [], sway: [], heave: [], roll: [{ amplitude: 4, period: 8, phase: 0 }], pitch: [{ amplitude: 1, period: 5, phase: 0 }, { amplitude: 1, period: 6, phase: 0 }], yaw: [] } } as unknown as TankForm['motion'] }
const fill = { name: 'fill', from: 20, to: 90, count: 8 }

describe('the ranges', () => {
  it('what can be varied: the fill, and the moves with one harmonic; none of a table', () => {
    expect(tankMapWays(f).map((w) => w.name)).toEqual(['fill', 'roll.period', 'roll.amplitude'])
    expect(tankMapWays({ ...f, motion: null }).map((w) => w.name)).toEqual(['fill'])
    expect(tankMapWays({ ...f, level: null, motion: null })).toEqual([])
  })
  it('a fill is a share of the volume on a face of the cells where ofgpu-vof can check it, and as asked where it cannot', () => {
    const v = tankMapValues(fill, f)
    expect(v).toHaveLength(8)
    for (const x of v) expect(x * 32).toBeCloseTo(Math.round(x * 32), 6)
    expect(tankMapSnapped(fill, f)).toBe(true)
    expect(tankMapSnapped({ ...fill, from: 25, to: 75, count: 3 }, f)).toBe(false)
    expect(tankMapValues(fill, withTankShape(f, { shape: 'cylinder' }))).toEqual([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    // The program refuses a value given twice.
    expect(tankMapValues({ ...fill, from: 50, to: 53, count: 8 }, f)).toEqual([0.5, 0.53125])
  })
  it('ranges that are no map say so', () => {
    expect(tankMapFault([], f)?.ko).toMatch(/하나 이상/)
    expect(tankMapFault([{ ...fill, from: 0 }], f)?.en).toMatch(/between 0 % and 100 %/)
    expect(tankMapFault([{ name: 'roll.period', from: 0, to: 9, count: 4 }], f)?.en).toMatch(/above zero/)
    expect(tankMapFault([{ name: 'roll.period', from: 1, to: 9, count: 200 }, { name: 'roll.amplitude', from: 1, to: 9, count: 51 }], f)?.en).toMatch(/10200 combinations; one map takes 10000/)
    expect(tankMapFault([fill], f)).toBeNull()
  })
  it('the command, and back from it: the button to go on asks for the same', () => {
    const ranges = [fill, { name: 'roll.period', from: 5, to: 13, count: 5 }]
    expect(tankMapRuns(ranges, f)).toBe(40)
    const over = tankMapOver(ranges, f)
    expect(over[1]).toBe('roll.period=5,7,9,11,13')
    const spec = getBinary('ofgpu-ultrafast-map')!
    const flat = (args: ReturnType<typeof tankMapArgs>) => ['map', 'a.jsonc', ...args.flatMap((a) => (a.value === true ? [a.flag] : [a.flag, ...String(a.value).split(' ')]))]
    for (const verify of ['none', 'vof', 'fine'] as const) {
      const args = tankMapArgs(over, verify, 'ko', { cells: [24, 16, 16], endTime: 4 })
      for (const a of args) expect(spec.flags.map((x) => x.name)).toContain(a.flag)
      const asked = tankMapAsked(flat(args))!
      expect(asked).toEqual({ over, verify, cells: [24, 16, 16], endTime: 4 })
      expect(tankMapArgs(asked.over, asked.verify, 'ko', asked)).toEqual(args)
    }
    // GUI-18: options the page does not set are kept too, so that "again" is the same map.
    const typed = tankMapAsked(['map', 'a.jsonc', '-over', over[1], '-maxCo', '1', '-histories', '-verify', '5', '-fine'])!
    expect(tankMapArgs(typed.over, typed.verify, 'en', typed)).toEqual([{ flag: '-over', value: over[1] }, { flag: '-maxCo', value: '1' }, { flag: '-histories', value: true }, { flag: '-verify', value: 5 }, { flag: '-fine', value: true }, { flag: '-lang', value: 'en' }])
    expect(tankMapRanges(over, f)?.map((r) => [r.name, r.count])).toEqual([['fill', 8], ['roll.period', 5]])
    expect(tankMapOver(tankMapRanges(over, f)!, f)).toEqual(over)
    expect(tankMapOver(tankMapRanges(['roll.period=5,6,9'], f)!, f)).toEqual(['roll.period=5,6,9'])
    // Another mesh has other faces: those fills are no longer what the page would ask for.
    expect(tankMapRanges(over, { ...f, cells: [48, 32, 20] })).toBeNull()
    expect(tankMapRanges(['vof.pressure=1e5,2e5'], f)).toBeNull()
    expect(tankMapAxis('fill=0.2:0.9:0.1')?.values).toEqual([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
  })
})

describe('GUI-18: the command in map.md', () => {
  const md = (line: string) => `# 지도: t\n\n\`program\`: ofgpu-ultrafast 0.1.0 numerics 14\n\n${line}\n\n| 바꾼 값 | |\n|---|---|`
  const said = (line: string, name = 'cases/my tank.jsonc') => tankMapCommand(md(`\`command\`: \`${line}\``), name)
  it('is read back as it was typed, with quotes around what has a space', () => {
    expect(said('ofgpu-ultrafast map "D:\\my work\\my tank.jsonc" -over fill=0.2,0.5 -cells 24 16 16 -over "roll.period=6, 8" -with "C:/Program Files/x/ofgpu-vof.exe" -verify 3 -maxCo 1')).toEqual({ over: ['fill=0.2,0.5', 'roll.period=6, 8'], verify: 'vof', cells: [24, 16, 16], endTime: null, more: [{ flag: '-maxCo', value: '1' }] })
    expect(said('ofgpu-ultrafast map -over fill=0.2 t.jsonc -endTime 5 -lang en', 'cases/t.jsonc')).toEqual({ over: ['fill=0.2'], verify: 'none', cells: null, endTime: 5 })
  })
  it('of another case, with an option nobody knows, cut short, or not there: none', () => {
    for (const line of ['ofgpu-ultrafast map other.jsonc -over fill=0.2', 'ofgpu-ultrafast map "my tank.jsonc" -over fill=0.2 -secret 3', 'ofgpu-ultrafast map "my tank.jsonc" -over fill=0.2 -verify 3 -with ofgpu-vof.exe -accurateCase ../other.jsonc', 'ofgpu-ultrafast map "my tank.jsonc" -over', 'ofgpu-ultrafast map -over fill=0.2', 'ofgpu-ultrafast map "my tank.jsonc"', 'rm "my tank.jsonc" -over fill=0.2']) expect(said(line), line).toBeNull()
    expect(tankMapCommand(md(''), 'cases/t.jsonc')).toBeNull()
  })
  it('belongs to the table beside it, or is not taken', () => {
    const t = parseTankMap('run,fill,roll.period,trust,error\n0,0.2,6,yes,\n1,0.2,8,yes,\n2,0.5,6,yes,')!
    expect([['fill=0.2,0.5', 'roll.period=6,8'], ['fill=0.2,0.5', 'roll.period=6,9'], ['fill=0.2,0.5'], ['fill=0.2', 'roll.period=6,8']].map((over) => tankMapFits(t, over))).toEqual([true, false, false, false])
  })
})

describe('how long', () => {
  it('is what the README measured, on a quiet card and a busy one', () => {
    expect(3600 / tankMapRowTime(24 * 16 * 16, 10, false)).toBeCloseTo(11400, -2)
    expect(3600 / tankMapRowTime(48 * 32 * 32, 10, false)).toBeCloseTo(6300, -2)
    expect(3600 / tankMapRowTime(48 * 32 * 32, 10, false, 0.95)).toBeGreaterThan(2682 * 0.9)
    expect(3600 / tankMapRowTime(48 * 32 * 32, 10, false, 0.95)).toBeLessThan(2682 * 1.1)
    expect(3600 / tankMapRowTime(48 * 32 * 32, 10, true, 0.95)).toBeCloseTo(670, -2)
    expect(tankMapRowTime(4e5, 10, false)).toBeGreaterThan(3 * tankMapRowTime(1e5, 10, false))
  })
  it('grows with the load and with what is checked, and the third figure is there only where the load is known', () => {
    const t = tankMapTime(f, 100, 'none', 0.5)
    expect(t.quiet).toBeLessThan(t.now!)
    expect(t.now!).toBeLessThan(t.busy)
    expect(tankMapTime(f, 100, 'none').now).toBeNull()
    expect(tankMapTime(f, 100, 'vof').quiet).toBeCloseTo(t.quiet + 3 * tankCost(f).accurate.quiet, 6)
    expect(tankMapTime(f, 100, 'fine').quiet).toBeGreaterThan(t.quiet)
    expect(tankCost(f, 0.8).accurate.now).toBe(tankCost(f).accurate.busy)
    expect(tankCost(f, 1).accurate.now).toBe(tankCost(f, 0.92).accurate.now)
  })
})

const HEAD_LINE = 'run,fill,roll.period,trust,warnings,naturalPeriod,time,steps,evaporatedMass,borPerDay,largestForce,lengthInTp,error,checkedBy,checkedTo,verdict'
const CSV = [
  HEAD_LINE,
  '0,0.2,6,yes,,3.1,10,900,0.01,120,1000,,,,,',
  '1,0.2,8,no,surfaceBroke;underFivePeriods,3.1,10,900,0.05,600,3000,,,vof,10,agreesAtEnd',
  '2,0.5,6,failed,,,,,,,,,"the step, as asked, is ""too"" small",,,',
  '3,0.5,8,yes,,2.4,10,900,,,2000,,,,,',
  '4,0.8,6,ye',
].join('\n')

describe('the table and the grid', () => {
  const t = parseTankMap(CSV)!
  const over = ['fill=0.2,0.5,0.8', 'roll.period=6,8']
  const axes = tankMapAxes(t, over)
  it('reads rows, reasons and quoted words; an empty figure is not there, and half a row is none', () => {
    expect(t.axes).toEqual(['fill', 'roll.period'])
    expect(t.rows).toHaveLength(4)
    expect(t.rows[1]).toMatchObject({ values: [0.2, 8], trust: 'no', warnings: ['surfaceBroke', 'underFivePeriods'], checkedBy: 'vof', verdict: 'agreesAtEnd' })
    expect(t.rows[2].error).toBe('the step, as asked, is "too" small')
    expect('evaporatedMass' in t.rows[3].figures).toBe(false)
    expect(parseTankMap('t,x\n1,2')).toBeNull()
  })
  it('shows what was solved and nothing between: failed, waiting and without a figure are no numbers', () => {
    const g = tankMapGrid(t, axes, { across: 1, down: 0, figure: 'evaporatedMass', held: [null, null] })
    expect(g.cells.map((r) => r.map((c) => c.value ?? c.why))).toEqual([[0.01, 0.05], ['failed', 'none'], ['waiting', 'waiting']])
    expect(g.cells[0].map((c) => c.trust)).toEqual([true, false])
    expect([g.worst, g.least, g.most]).toEqual([[0, 1], 0.01, 0.05])
  })
  it('a third value is held, or the largest over it is shown', () => {
    const three = parseTankMap(['run,fill,roll.period,roll.amplitude,trust,warnings,largestForce,error', '0,0.2,6,1,yes,,5,', '1,0.2,6,2,no,spilled,9,'].join('\n'))!
    const a3 = tankMapAxes(three, [])
    const at = (held: number | null) => tankMapGrid(three, a3, { across: 1, down: 0, figure: 'largestForce', held: [null, null, held] }).cells[0][0]
    expect([at(null).value, at(null).trust, at(1).value, at(1).trust]).toEqual([9, false, 5, true])
  })
})

describe('one row as a tank', () => {
  it('has the row’s fill and motion, and all else as it was', () => {
    const g = tankOfMapRow(f, ['fill', 'roll.period'], [0.5, 9])!
    expect(g.motion!.moves.roll).toEqual([{ amplitude: 4, period: 9, phase: 0 }])
    expect({ ...g, level: f.level, motion: f.motion }).toEqual(f)
    const round = withTankShape(f, { shape: 'cylinder' })
    expect(tankOfMapRow(round, ['fill'], [0.3])!.level).toBe(tankLevelAt(round, 0.3))
    expect(tankOfMapRow(f, ['pitch.period'], [5])).toBeNull()
    expect(tankOfMapRow(f, ['vof.pressure'], [1e5])).toBeNull()
    expect(tankMapLabel(['fill', 'roll.period'], [0.53125, 8])).toBe('fill0.53125_rollPeriod8')
  })
})

it('every warning and figure has words in both languages, and an unknown code is shown as it is', () => {
  for (const c of TANK_MAP_WARNINGS) for (const l of ['ko', 'en'] as const) expect(/[가-힣]/.test(tankMapWarning(c, l))).toBe(l === 'ko')
  for (const k of TANK_MAP_FIGURES) for (const l of ['ko', 'en'] as const) expect(/[가-힣]/.test(tankMapFigureWords(k, l).name)).toBe(l === 'ko')
  expect(TANK_MAP_WARNINGS).toHaveLength(8)
  expect(tankMapWarning('newOne', 'ko')).toBe('newOne')
  expect(tankMapName('constructor.period', 'ko')).toBe('constructor.period')
})

it('the progress and -check are read from what the program prints', () => {
  expect(tankMapProgress(['map of a: 4 runs of 10 s', '4 to run, 8 side by side; Ctrl-C keeps what is done'])).toEqual({ done: 0, total: 4, left: null, checking: false })
  expect(tankMapProgress(['[3/40] fill=0.2 roll.period=6: 12 % a day; about 5 min left'])).toEqual({ done: 3, total: 40, left: 300, checking: false })
  expect(tankMapProgress(['  9 of 40 done, 0 gone, about 1.2 h left'])?.left).toBeCloseTo(4320)
  expect(tankMapProgress(['[40/40] x: y; about 0 s left', '40 runs in 20 s: 7200 an hour', 'checking fill=0.2'])).toMatchObject({ done: 40, checking: true, left: null })
  const check = tankMapCheck({ ran: true, ok: false, lines: ['map of a: 2 runs of 10 s', '  fill=0.2: no', '1 of 2 can be run'] } as never)
  expect([check.ok, check.runs, check.bad, check.lines]).toEqual([false, 2, 1, ['fill=0.2: no']])
})
