// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
import { describe, expect, it } from 'vitest'
import { newTankForm, tankNotes, tankPeriods, tankShortRun, tankSummary, withTankOwnPeriod, type TankForm } from './tank'
import { tankMapShort, tankMapToOwn } from './tankMap'
import { tankOwnOf, tankOwnPeriods, tankOwnSaid, type TankOwn } from './tankOwn'

const plate = (normal: 'along' | 'across' | 'up') => (normal === 'up' ? { normal, at: 0.25, min: [-0.5, -0.3, 0.25] as [number, number, number], max: [0.5, 0.3, 0.25] as [number, number, number], holes: [] } : { normal, at: 0, min: null, max: null, holes: [] })
const tank = (...normals: Array<'along' | 'across' | 'up'>): TankForm => ({
  ...newTankForm(), flat: false, size: [2, 1, 1], level: 0.5, cells: [32, 16, 16], evaporation: null, endTime: 12, baffles: normals.map(plate),
  motion: { pivot: [0, 0, 0], ramp: 0, table: null, sea: null, moves: { surge: [], sway: [], heave: [], roll: [{ amplitude: 2, period: 5, phase: 0 }], pitch: [{ amplitude: 2, period: 5, phase: 0 }], yaw: [] } },
})
const bare = tankPeriods(tank())
/** What the program of UF-16 says, and one before it. */
const said = (along: number | null, across: number | null) => ({ longest: Math.max(along ?? 0, across ?? 0), ways: { along, across } })
const older = (longest: number) => ({ longest, ways: null })

describe('C481, C568: the own period with plates', () => {
  it('reads what the program prints', () => {
    // From real runs: a box, a slice, a sphere end on, a full tank, a map's fill, and a program before UF-16.
    const real = ['  natural period, the liquid (0.4 m high): 1.5382 s; the run is 13.0 of them', '  natural period along the ship (x), the liquid (0.4 m high): 1.5382 s, the longest', '  natural period across the ship (z), the liquid (0.4 m high): 1.0580 s\r', '1 of 1 can be run']
    expect(tankOwnSaid(real)).toEqual({ longest: 1.5382, ways: { along: 1.5382, across: 1.058 } })
    expect(tankOwnSaid(['  natural period, the liquid (0.5 m high): 1.1818 s; the run is 16.9 of them', '  natural period across the ship (x), the liquid (0.5 m high): 1.1818 s, the longest'])).toEqual({ longest: 1.1818, ways: { along: null, across: 1.1818 } })
    expect(tankOwnSaid(['  natural period, fill=0.3 (0.24 m high): 1.6614 s; the run is 2.2 of them, fewer than 5', '  natural period along the ship (x), fill=0.3 (0.24 m high): 1.6614 s, the longest', '  natural period across the ship (y), fill=0.3 (0.24 m high): 1.6614 s, the longest'])).toEqual({ longest: 1.6614, ways: { along: 1.6614, across: 1.6614 } })
    expect(tankOwnSaid(['map of own: 1 run', '  natural period, the liquid (0.5 m high): 3.3074 s; the run is 302.4 of them', '1 of 1 can be run'])).toEqual({ longest: 3.3074, ways: null })
    expect(tankOwnSaid(['  natural period, the liquid (1 m high): none', '  natural period along the ship (x), the liquid (1 m high): none', '  natural period across the ship (z), the liquid (1 m high): none'])).toBeNull()
    expect(tankOwnSaid([])).toBeNull()
  })
  it('takes both directions as they are said, however near each other they lie', () => {
    expect(tankOwnOf(tank('along'), said(3.3074, 1.1829))).toMatchObject({ along: 3.3074, across: 1.1829, longest: 3.3074, plain: [] })
    // The shorter way behind a plate, and a lying one: the longest alone could not tell them.
    expect(tankOwnOf(tank('across'), said(1.9, 1.88))).toMatchObject({ along: 1.9, across: 1.88, plain: [] })
    expect(tankOwnOf(tank('up'), said(2.4, 1.4))).toMatchObject({ along: 2.4, across: 1.4, plain: [] })
    const flat: TankForm = { ...tank('across'), flat: true }
    expect(tankOwnOf(flat, said(null, 1.7))).toMatchObject({ along: null, across: 1.7, longest: 1.7, plain: [] })
    expect(tankOwnOf(tank(), said(2, 1))).toBeNull()
    expect(tankOwnOf(tank('along'), null)).toBeNull()
    expect(tankOwnOf({ ...tank('along'), level: 1 }, said(2, 1))).toBeNull()
  })
  it('of an older program, the longest where it is surely that direction’s; the rest is called without its plates', () => {
    expect(tankOwnOf(tank('along'), older(3.3))).toMatchObject({ along: 3.3, across: bare.across, plain: [] })
    expect(tankOwnOf({ ...tank('across'), flat: true }, older(1.7))).toMatchObject({ along: null, across: 1.7, plain: [] })
    const hidden = tankOwnOf(tank('across'), older(bare.along!))!
    expect(hidden).toMatchObject({ along: bare.along, across: bare.across, longest: bare.along, plain: ['across'] })
    // Even where the longest is far above both: it may be a slow swing of the shorter way.
    const both = tankOwnOf(tank('along', 'across'), older(9))!
    expect(both).toMatchObject({ along: bare.along, across: bare.across, longest: 9, plain: ['along', 'across'] })
    expect(tankOwnOf(tank('up'), older(2.6))!.plain).toEqual(['along', 'across'])
    expect(tankNotes(tank('across'), [], hidden).find((n) => n.code === 'platesPeriod')?.en).toMatch(/from side to side is that of the tank without its baffles.*longest of all is 1\.9/)
    expect(tankNotes(tank('along', 'across'), [], both).find((n) => n.code === 'platesPeriod')).toMatchObject({ en: "The liquid's own period is that of the tank without its baffles. With them it is longer: the longest is 9 s.", ko: '고유 주기는 칸막이가 없는 탱크의 값입니다. 칸막이가 있으면 더 길고, 가장 긴 고유 주기는 9 s입니다.' })
    expect(tankNotes(tank('up')).find((n) => n.code === 'platesPeriod')?.en).toBe("The liquid's own period is that of the tank without its baffles.")
  })
  it('the press, the map, the short run, the notes and the summary take it; for another tank it says nothing', () => {
    const f = tank('along')
    const own = tankOwnOf(f, said(bare.along! * 1.6, bare.across))! satisfies TankOwn
    const T = Number((bare.along! * 1.6).toPrecision(3))
    expect(withTankOwnPeriod(f, 'pitch', 0, own).motion!.moves.pitch[0].period).toBe(T)
    expect(withTankOwnPeriod(f, 'roll', 0, own)).toEqual(withTankOwnPeriod(f, 'roll', 0))
    expect(tankMapToOwn(f, own).maps.find((m) => m.move === 'pitch')!.own).toBe(T)
    // 12 s are six of the bare tank's and fewer than four of this one's.
    expect([tankShortRun(f), tankShortRun(f, own)?.own, tankMapShort([], f), tankMapShort([], f, own)?.n]).toEqual([null, bare.along! * 1.6, null, 1])
    const codes = (g: TankForm, o?: TankOwn) => tankNotes(g, [], o).map((n) => n.code)
    expect(codes(f, own)).toEqual(expect.arrayContaining(['shortRun', 'platesCounted']))
    expect(codes(f, own)).not.toContain('platesPeriod')
    expect(codes(f)).toContain('platesPeriod')
    expect(tankSummary(f, [], own).ownPeriod_s).toMatchObject({ along: Number((bare.along! * 1.6).toPrecision(4)), plates: 'counted, by ofgpu-ultrafast' })
    for (const g of [{ ...f, level: 0.4 }, tank('across'), tank()]) expect([tankOwnPeriods(g, own).counted, tankShortRun(g, own)]).toEqual([false, tankShortRun(g)])
  })
})
