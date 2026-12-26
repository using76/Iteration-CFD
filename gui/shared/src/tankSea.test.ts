// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-09 part C: the periods and the length of a run told rightly, and a sea as the tank's motion.
import { describe, expect, it } from 'vitest'
import {
  newTankCase, newTankForm, parseTankMap, parseTankRao, readTankForm, TANK_RAO_FORMAT, tankAccurateBar, tankEdits, tankMapFault, tankMapLabel, tankMapName, tankMapOver, tankMapPeriods, tankMapRanges, tankMapShort, tankMapShortSea, tankMapSpread,
  tankMapValue, tankMapValues, tankMapWays, tankNeedsFast, tankNotes, tankOfMapRow, tankSeaFrom, tankSeaKeys, tankSeaSaid, tankSummary, withTankSea, withTankShape, type TankForm,
} from './index'

const box: TankForm = { ...newTankForm(), endTime: 10 } // 2 x 1 x 1 m, half full
const sea: TankForm = { ...box, endTime: 900, motion: { ...withTankSea(box, { Hs: 4, Tp: 9, heading: 90, rao: 'ship.txt' }), pivot: [0, 0, -3] } }
const parse = (text: string) => JSON.parse(text.replace(/^\s*\/\/.*$/gm, '')) as Record<string, never>
const codes = (f: TankForm) => tankNotes(f).map((n) => n.code)
const S = 'vof.motion.spectrum.'

describe('the own period each way', () => {
  it('a box has both: w^2 = g k tanh(k h) along and across', () => {
    const T = (L: number) => (2 * Math.PI) / Math.sqrt(9.81 * (Math.PI / L) * Math.tanh((Math.PI * 0.5) / L))
    const own = tankMapPeriods(box, T(2))!
    expect(own.along).toBeCloseTo(T(2), 9)
    expect(own.across).toBeCloseTo(T(1), 9)
    expect(own.along! / own.across!).toBeGreaterThan(1.5)
  })
  it('another tank than the one that was run, or one that is no box, has the program’s number alone', () => {
    expect(tankMapPeriods(box, 3.3)).toBeNull()
    expect(tankMapPeriods(null, 2)).toBeNull()
    expect(tankMapPeriods(withTankShape(box, { shape: 'cylinder' }), 2)).toBeNull()
  })
})

describe('whether the run is long enough, before the start', () => {
  const fill = { name: 'fill', from: 20, to: 80, count: 7 }
  const period = (x: number) => (2 * Math.PI) / Math.sqrt(9.81 * (Math.PI / 2) * Math.tanh((Math.PI * x) / 2))
  it('counts the fills under five own periods and gives an end time that would do for all', () => {
    expect(tankMapShort([fill], { ...box, endTime: 1 })).toMatchObject({ n: 7, of: 7 })
    const x = tankMapValues(fill, box)
    const end = 5 * period(x[2]) - 0.01
    const short = tankMapShort([fill], { ...box, endTime: end })!
    expect(short.n).toBe(x.filter((v) => 5 * period(v) > end).length)
    expect(short.end).toBeGreaterThanOrEqual(5 * period(x[0]))
    expect(short.end).toBeLessThan(5 * period(x[0]) * 1.1)
    expect(tankMapShort([fill], { ...box, endTime: short.end })).toBeNull()
    expect(tankMapShort([{ name: 'roll.period', from: 1, to: 2, count: 3 }], { ...box, endTime: 1 })).toMatchObject({ n: 1, of: 1 })
  })
  it('says nothing where only a run would tell: the program counts the plates', () => {
    const plate = { kind: 'across' } as never
    expect(tankMapShort([fill], { ...box, endTime: 1, baffles: [plate] })).toBeNull()
  })
  it('a sea needs a hundred of its waves', () => {
    expect(tankMapShortSea([], sea)).toBeNull()
    expect(tankMapShortSea([{ name: `${S}Tp`, from: 8, to: 12, count: 5 }], sea)).toEqual({ n: 3, of: 5, end: 1200 })
    expect(tankMapShortSea([], box)).toBeNull()
  })
})

describe('a sea in the form', () => {
  it('goes into the case and back, and an unchanged one is no edit', () => {
    const text = newTankCase(sea)
    const json = parse(text)
    // The block's corner is the case's origin: the middle of the floor is at 1, 0.5.
    expect((json.vof as { motion: unknown }).motion).toEqual({ centre: [1, 0.5, -3], spectrum: { Hs: 4, Tp: 9, heading: 90, rao: 'ship.txt', seed: 1 } })
    const read = readTankForm(json)
    if (!read.ok) throw new Error(read.reason)
    expect(read.form.motion).toEqual(sea.motion)
    expect(tankEdits(json, read.form)).toEqual([])
    const next = { ...read.form, motion: { ...read.form.motion!, sea: { ...read.form.motion!.sea!, heading: 180, seed: 7 } } }
    expect(tankEdits(json, next)).toEqual([{ path: ['vof', 'motion', 'spectrum', 'heading'], value: 180 }, { path: ['vof', 'motion', 'spectrum', 'seed'], value: 7 }])
    expect(tankSeaKeys(json)).toEqual(['/vof/motion/spectrum'])
  })
  it('takes the place of harmonics, and they of it: the program refuses both together', () => {
    const json = parse(newTankCase(box))
    const read = readTankForm(json)
    if (!read.ok) throw new Error(read.reason)
    const paths = tankEdits(json, { ...read.form, motion: withTankSea(read.form, { rao: 'a.txt' }) }).map((e) => `${e.path.join('.')}${e.value === undefined ? ' gone' : ''}`)
    expect(paths).toContain('vof.motion.rotation gone')
    expect(paths).toContain('vof.motion.rampTime gone')
    expect(paths).toContain('vof.motion.spectrum')
  })
  it('without the ship’s file it is an error; a short one, or one near the liquid’s period, a warning', () => {
    expect(codes(sea)).not.toContain('noShip')
    expect(tankNotes({ ...sea, motion: withTankSea(sea, { rao: null }) }).find((n) => n.code === 'noShip')?.level).toBe('error')
    expect(codes({ ...sea, endTime: 899 })).toContain('seaPeaks')
    expect(codes(sea)).not.toContain('seaPeaks')
    // GUI-14 5 (C482): the end time that would do is the map's own number.
    expect([tankMapShortSea([], { ...sea, endTime: 899 })?.end, tankMapShortSea([], sea)]).toEqual([900, null])
    expect(codes({ ...sea, motion: withTankSea(sea, { Tp: 1.2 }) })).toContain('seaNear')
    expect(codes({ ...sea, motion: withTankSea(sea, { gamma: 12 }) })).toContain('seaGamma')
    expect(codes({ ...sea, motion: withTankSea(sea, { seed: 1.5 }) })).toContain('seaSeed')
    expect(codes({ ...sea, motion: withTankSea(sea, { duration: 100 }) })).toContain('seaShort')
  })
  it('a check by the accurate program stays possible: verify hands it the motion', () => {
    expect([tankAccurateBar(sea), tankNeedsFast(sea)]).toEqual([null, false])
    expect(codes(sea)).toContain('seaFast')
    expect(tankSummary(sea)).toMatchObject({ sea: { lengthInPeakPeriods: 100, wavesCome: 'from starboard' } })
  })
  it('the heading is where the waves go to, from the bow towards port', () => {
    expect([0, 45, 90, 135, 180, 270, -90, 360].map((h) => tankSeaFrom(h, 'en'))).toEqual(['from astern', 'from the starboard quarter', 'from starboard', 'from the starboard bow', 'from ahead', 'from port', 'from port', 'from astern'])
  })
})

describe('the ship’s file', () => {
  it('reads the format it shows, which says that it is no ship', () => {
    expect(parseTankRao(TANK_RAO_FORMAT)).toEqual({ ok: true, rao: { periods: [4, 25], headings: [90], madeUp: true } })
    expect(parseTankRao('5,0,1,1,1,1,1,1,0,0,0,0,0,0\r\n9,0,1,1,1,1,1,1,0,0,0,0,0,0\r\n')).toEqual({ ok: true, rao: { periods: [5, 9], headings: [0], madeUp: false } })
  })
  it('says what is wrong, as the program would', () => {
    const row = (T: number, h: number, a = 1) => `${T} ${h} ${a} 1 1 1 1 1 0 0 0 0 0 0`
    const fault = (text: string) => { const r = parseTankRao(text); return r.ok ? null : [r.ship, r.en] }
    expect(fault('time,x\n1,2')).toEqual([false, expect.stringMatching(/line 1: not fourteen/)])
    expect(fault(`${row(5, 0)}\n1 2 3`)).toEqual([true, expect.stringMatching(/line 2: not fourteen/)])
    expect(fault(`${row(5, 0)}\n${row(9, 0, -1)}`)).toEqual([true, expect.stringMatching(/line 2: .*sign goes into the phase/)])
    expect(fault(row(5, 0))).toEqual([true, expect.stringMatching(/two periods/)])
    expect(fault([row(5, 0), row(9, 0), row(5, 90)].join('\n'))).toEqual([true, expect.stringMatching(/every heading/)])
    expect(fault([row(5, 0), row(5, 0)].join('\n'))).toEqual([true, expect.stringMatching(/second row/)])
  })
})

it('the program’s words on the ship', () => {
  expect(tankSeaSaid([
    '  significant amplitudes, twice the standard deviation: roll 5.210 degrees, pitch 0.310, yaw 0.000; surge 0.010 m, sway 1.200, heave 1.900',
    '  largest acceleration at the middle of the tank, gravity apart: 1.320 m/s2 at 512.4 s', '  the run is 80.0 peak periods long',
  ])).toEqual({ significant: { roll: 5.21, pitch: 0.31, yaw: 0, surge: 0.01, sway: 1.2, heave: 1.9 }, acceleration: 1.32, at: 512.4, peaks: 80 })
  expect(tankSeaSaid(['prescribed motion'])).toBeNull()
})

describe('a sea on the map', () => {
  const ways = tankMapWays(sea)
  it('varies Hs, Tp, heading and seed; harmonics are not there', () => {
    expect(ways.map((w) => w.name)).toEqual(['fill', `${S}Hs`, `${S}Tp`, `${S}heading`, `${S}seed`])
    // The program varies what the case states: a seed left out is no way.
    expect(tankMapWays({ ...sea, motion: withTankSea(sea, { seed: null }) }).map((w) => w.name)).not.toContain(`${S}seed`)
    expect(tankMapOver([ways[4]], sea)).toEqual([`${S}seed=1,2,3,4,5`])
    expect(tankMapValues({ name: `${S}seed`, from: 0, to: 5, count: 3 }, sea)).toEqual([0, 3, 5])
    expect(tankMapFault([{ name: `${S}seed`, from: 0, to: 2, count: 3 }, { name: `${S}heading`, from: 0, to: 180, count: 3 }], sea)).toBeNull()
    expect(tankMapFault([{ name: `${S}Hs`, from: 0, to: 2, count: 3 }], sea)?.en).toMatch(/above zero/)
    expect(tankMapFault([{ name: `${S}seed`, from: -1, to: 2, count: 4 }], sea)?.en).toMatch(/whole number/)
    const over = tankMapOver(ways, sea)
    expect(tankMapOver(tankMapRanges(over, sea)!, sea)).toEqual(over)
  })
  it('names, units and the file of a row', () => {
    const [axes, values] = [[`${S}Hs`, `${S}heading`, `${S}seed`], [3, 135, 4]]
    expect(tankOfMapRow(sea, axes, values)!.motion!.sea).toEqual({ ...sea.motion!.sea!, Hs: 3, heading: 135, seed: 4 })
    expect(tankOfMapRow(box, axes, values)).toBeNull()
    expect(tankMapLabel(axes, values)).toBe('Hs3_heading135_seed4')
    expect(axes.map((a, i) => tankMapValue(a, values[i]))).toEqual(['3 m', '135°', '4'])
    expect(tankMapName(`${S}Tp`, 'ko')).toBe('파도의 피크 주기')
  })
  it('mean and spread over the seeds, over n - 1, for each sea state', () => {
    const table = parseTankMap([`run,${S}Hs,${S}seed,trust,warnings,largestForce,error`, '0,2,1,yes,,10,', '1,2,2,no,underHundredTp,14,', '2,2,3,yes,,12,', '3,4,1,yes,,30,', '4,4,2,failed,,,why', '5,4,3,failed,,,why'].join('\n'))!
    expect(tankMapSpread(table, 'largestForce')).toEqual({ names: [`${S}Hs`], rows: [{ values: [2], n: 3, mean: 12, deviation: 2, least: 10, most: 14 }, { values: [4], n: 1, mean: 30, deviation: null, least: 30, most: 30 }] })
    expect(tankMapSpread(table, 'peakRate')).toBeNull()
    expect(tankMapSpread({ ...table, rows: table.rows.filter((r) => r.values[1] === 1) }, 'largestForce')).toBeNull()
  })
})
