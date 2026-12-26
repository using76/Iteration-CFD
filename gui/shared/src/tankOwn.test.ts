// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
import { describe, expect, it } from 'vitest'
import { newTankForm, tankNotes, tankPeriods, tankShortRun, tankSummary, withTankOwnPeriod, type TankForm } from './tank'
import { tankMapShort, tankMapToOwn } from './tankMap'
import { tankOwnPeriods, tankOwnSaid, tankOwnWith, type TankOwn } from './tankOwn'

const plate = (normal: 'along' | 'across' | 'up') => (normal === 'up' ? { normal, at: 0.25, min: [-0.5, -0.3, 0.25] as [number, number, number], max: [0.5, 0.3, 0.25] as [number, number, number], holes: [] } : { normal, at: 0, min: null, max: null, holes: [] })
const tank = (...normals: Array<'along' | 'across' | 'up'>): TankForm => ({
  ...newTankForm(), flat: false, size: [2, 1, 1], level: 0.5, cells: [32, 16, 16], evaporation: null, endTime: 12, baffles: normals.map(plate),
  motion: { pivot: [0, 0, 0], ramp: 0, table: null, sea: null, moves: { surge: [], sway: [], heave: [], roll: [{ amplitude: 2, period: 5, phase: 0 }], pitch: [{ amplitude: 2, period: 5, phase: 0 }], yaw: [] } },
})
const bare = tankPeriods(tank())
/** A program whose tank swings with these periods: the longest of the two, each longer by the plates in its way. */
const program = (by: { along?: number; across?: number; up?: [number, number] }) => {
  const asked: string[][] = []
  const ask = (plates: TankForm['baffles']) => {
    const has = (n: string) => plates.some((p) => p.normal === n)
    asked.push(plates.map((p) => p.normal))
    const [a, c] = [bare.along! * (has('along') ? by.along ?? 1 : 1) * (has('up') ? by.up?.[0] ?? 1 : 1), bare.across! * (has('across') ? by.across ?? 1 : 1) * (has('up') ? by.up?.[1] ?? 1 : 1)]
    return Promise.resolve(Math.max(a, c))
  }
  return { ask, asked }
}

describe('C481: the own period with plates', () => {
  it('reads what the program prints', () => {
    expect(tankOwnSaid(['map of own: 1 run', '  natural period, the liquid (0.5 m high): 3.3074 s; the run is 302.4 of them', '1 of 1 can be run'])).toBe(3.3074)
    expect(tankOwnSaid(['  natural period, the liquid (1 m high): none'])).toBeNull()
  })
  it('gives each direction its own, and leaves alone the one that no plate is in the way of', async () => {
    const one = (await tankOwnWith(tank('along'), program({ along: 1.6 }).ask))!
    expect(one).toMatchObject({ across: bare.across, plain: [] })
    expect([one.along, one.longest]).toEqual([bare.along! * 1.6, bare.along! * 1.6])
    const q = program({ along: 1.6, across: 3 })
    const two = (await tankOwnWith(tank('along', 'across'), q.ask))!
    expect(two).toMatchObject({ along: bare.along! * 1.6, across: bare.across! * 3, longest: bare.across! * 3, plain: [] })
    expect(q.asked).toHaveLength(3)
    expect(await tankOwnWith(tank(), q.ask)).toBeNull()
    expect(await tankOwnWith(tank('along'), () => Promise.resolve(null))).toBeNull()
  })
  it('says which it cannot tell apart, and never gives one direction the period of the other', async () => {
    const hidden = (await tankOwnWith(tank('across'), program({ across: 1.3 }).ask))!
    expect(hidden).toMatchObject({ along: bare.along, across: bare.across, longest: bare.along, plain: ['across'] })
    const lying = (await tankOwnWith(tank('up'), program({ up: [1.4, 1.2] }).ask))!
    expect(lying).toMatchObject({ longest: bare.along! * 1.4, plain: ['along', 'across'] })
    expect(tankNotes(tank('across'), [], hidden).find((n) => n.code === 'platesPeriod')?.en).toMatch(/from side to side is that of the tank without its baffles.*longest of all is 1\.9/)
    expect(tankNotes(tank('up'), [], lying).find((n) => n.code === 'platesPeriod')?.en).toBe("The liquid's own period is that of the tank without its baffles.")
  })
  it('the press, the map, the short run, the notes and the summary take it; for another tank it says nothing', async () => {
    const f = tank('along')
    const own = (await tankOwnWith(f, program({ along: 1.6 }).ask))! satisfies TankOwn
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
