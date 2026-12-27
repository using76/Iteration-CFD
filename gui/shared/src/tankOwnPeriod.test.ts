// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-12: a motion set to the liquid's own period, a run long enough for five of them, and the map from standing still to there.
import { describe, expect, it } from 'vitest'
import {
  newTankForm, TANK_EXAMPLE_IDS, TANK_MOVES, tankCost, tankExample, tankExtent, tankLevelAt, tankMapFault, tankMapOver, tankMapRanges, tankMapRuns, tankMapToOwn, tankMapValues, tankMapWays, tankMoveOwn, tankNotes, tankPeriods, tankResonances, tankShortRun, withTankOwnPeriod,
  type TankForm, type TankMove,
} from './index'

const one = (period: number, amplitude = 2) => ({ amplitude, period, phase: 0 })
const moving = (f: TankForm, moves: Partial<TankForm['motion'] & object>['moves'] | Partial<Record<TankMove, ReturnType<typeof one>[]>>): TankForm => ({ ...f, evaporation: null, motion: { pivot: [0, 0, 0], ramp: 2, table: null, sea: null, moves: { surge: [], sway: [], heave: [], roll: [], pitch: [], yaw: [], ...moves } } })
const tank = (over: Partial<TankForm>, fill: number): TankForm => {
  const f = { ...newTankForm(), flat: false, endTime: 1000, ...over }
  return { ...f, level: tankLevelAt(f, fill) }
}
const SHAPES: Record<string, Partial<TankForm>> = {
  box: { shape: 'box', size: [3, 1.4, 1.2] },
  upright: { shape: 'cylinder', axis: 'up', radius: 1, length: 2, headDepth: 0.4 },
  lyingAlong: { shape: 'cylinder', axis: 'along', radius: 1.1, length: 4, headDepth: 0.5 },
  lyingAcross: { shape: 'cylinder', axis: 'across', radius: 1.1, length: 4, headDepth: 0.5 },
  sphere: { shape: 'sphere', radius: 1.5 },
}

describe('G1: the period the button writes', () => {
  it('is that of the resonance finding, for every shape both ways at three fills, and the finding is there after the press', () => {
    const rows: string[] = []
    for (const [name, over] of Object.entries(SHAPES))
      for (const fill of [0.2, 0.5, 0.9])
        for (const [move, direction] of [['pitch', 'along'], ['surge', 'along'], ['roll', 'across'], ['sway', 'across']] as const) {
          const f = moving(tank(over, fill), { [move]: [{ ...one(77, 0.05), phase: 30 }] })
          const g = withTankOwnPeriod(f, move, 0)
          const [h] = g.motion!.moves[move]
          const [r] = tankResonances(g)
          expect([r.near, r.direction, r.own], `${name} ${fill} ${move}`).toEqual([true, direction, tankPeriods(f)[direction]])
          expect(h).toEqual({ amplitude: 0.05, phase: 30, period: Number(r.own.toPrecision(3)) })
          const said = tankNotes(g).find((n) => n.code === 'resonance')!
          expect(said.en).toContain(`period, ${h.period} s, is within 20 % of the liquid's own, ${h.period} s:`)
          expect(tankNotes(f).some((n) => n.code === 'resonance')).toBe(false)
          expect({ ...g, motion: { ...g.motion!, moves: { ...g.motion!.moves, [move]: f.motion!.moves[move] } } }).toEqual(f)
          if (move === 'pitch' || move === 'roll') rows.push(`${name} ${fill} ${direction} ${h.period}`)
        }
    expect(rows).toHaveLength(30)
    console.info(rows.join('\n'))
    // Thirty periods of round tanks, a fifth of a second each and more on a busy machine.
  }, 60_000)
  it('of several motions laid over each other only the pressed one changes, and the time told follows at once', () => {
    const f = moving(tank(SHAPES.box, 0.5), { roll: [one(9), one(5, 1)] })
    const g = withTankOwnPeriod(f, 'roll', 1)
    expect([g.motion!.moves.roll[0], g.motion!.moves.roll[1].amplitude]).toEqual([one(9), 1])
    const h = withTankOwnPeriod(tankExample('shipHydrogen').form, 'roll', 0)
    expect(tankCost(h).fast.busy).toBeGreaterThan(tankCost(tankExample('shipHydrogen').form).fast.busy)
  })
})

describe('G2: no own period, with its reason', () => {
  it.each(Object.keys(SHAPES))('%s: heave and yaw drive none; a full or an empty tank has no surface', (name) => {
    const f = moving(tank(SHAPES[name], 0.5), { roll: [one(9)], heave: [one(9)], yaw: [one(9)] })
    for (const move of ['heave', 'yaw'] as const) {
      expect(tankMoveOwn(f, move)).toEqual({ own: null, why: 'drive' })
      expect(withTankOwnPeriod(f, move, 0)).toBe(f)
    }
    for (const level of [null, 0, tankExtent(f)[2]]) {
      expect(tankMoveOwn({ ...f, level }, 'roll')).toEqual({ own: null, why: 'surface' })
      expect(tankMapToOwn({ ...f, level }).why).toBe('none')
    }
  })
  it('GUI-18: where the file sets the start the reason is that, and not a tank without a surface', () => {
    const f = { ...moving(tank(SHAPES.box, 0.5), { roll: [one(9)], heave: [one(9)] }), startAsWritten: true, level: null }
    expect([tankMoveOwn(f, 'roll'), tankMoveOwn(f, 'heave'), tankMoveOwn({ ...f, flat: true }, 'pitch')]).toEqual([{ own: null, why: 'start' }, { own: null, why: 'drive' }, { own: null, why: 'slice' }])
    expect([tankMapToOwn(f).why, tankMapToOwn(moving(f, { heave: [one(9)] })).why, tankMapToOwn(moving(f, { roll: [one(9, 0)] })).why]).toEqual(['start', 'none', 'none'])
  })
  it('a slice has none fore and aft; no map for a table, a sea, a still tank, or two motions in one direction', () => {
    const f = moving(tank(SHAPES.box, 0.5), { roll: [one(9)] })
    expect([tankMoveOwn({ ...f, flat: true }, 'pitch'), tankMoveOwn({ ...f, flat: true }, 'roll').own]).toEqual([{ own: null, why: 'slice' }, tankPeriods(f).across])
    const sea = { rao: 'a.csv', Hs: 2, Tp: 8, heading: 90, seed: 1, gamma: null, duration: null } as unknown as NonNullable<TankForm['motion']>['sea']
    const why = (motion: TankForm['motion']) => tankMapToOwn({ ...f, motion })
    expect([why(null), why({ ...f.motion!, table: 'm.csv' }), why({ ...f.motion!, sea }), tankMapToOwn(moving(f, { roll: [one(9), one(5)] })), tankMapToOwn(moving(f, { heave: [one(9)] })), tankMapToOwn(moving(f, { roll: [one(9, 0)] }))].map((q) => [q.maps.length, q.why]))
      .toEqual([[0, 'still'], [0, 'table'], [0, 'sea'], [0, 'several'], [0, 'none'], [0, 'none']])
  })
})

describe('a run shorter than five own periods', () => {
  it('is a finding with an end time that then clears it; a sea and a still tank are not asked', () => {
    for (const over of Object.values(SHAPES)) {
      const f = moving(tank(over, 0.5), { roll: [one(9)] })
      const own = Math.max(...Object.values(tankPeriods(f)).map((v) => v ?? 0))
      const at = (endTime: number) => ({ ...f, endTime })
      expect(tankShortRun(at(5.001 * own))).toBeNull()
      const short = tankShortRun(at(4.99 * own))!
      expect(short.own).toBe(own)
      expect(short.end).toBeGreaterThanOrEqual(5 * own)
      expect(short.end).toBeLessThan(5 * own * 1.13)
      expect(tankNotes(at(4.99 * own)).some((n) => n.code === 'shortRun')).toBe(true)
      expect(tankNotes(at(short.end)).some((n) => n.code === 'shortRun')).toBe(false)
      expect([tankShortRun({ ...at(0.1), motion: null }), tankShortRun(moving(at(0.1), { roll: [one(9, 0)] }))]).toEqual([null, null])
    }
  })
})

describe('G3: the map from standing still to the own period', () => {
  it.each(TANK_EXAMPLE_IDS)('%s: at most 12 runs, from size 0, the own period among them, and the form of the map takes it', (id) => {
    const f = tankExample(id).form
    const { maps, why } = tankMapToOwn(f)
    expect([why, maps.map((q) => q.move)]).toEqual([null, TANK_MOVES.filter((m) => f.motion!.moves[m].length)])
    for (const q of maps) {
      expect(tankMapRuns(q.ranges, f)).toBeLessThanOrEqual(12)
      expect(tankMapFault(q.ranges, f)).toBeNull()
      // Each is one the page shows, in its order, and it opens on them again.
      const names = q.ranges.map((r) => r.name)
      expect(tankMapWays(f).map((w) => w.name).filter((n) => names.includes(n))).toEqual(names)
      expect(tankMapRanges(tankMapOver(q.ranges, f), f)).toEqual(q.ranges)
      const of = (name: string) => tankMapValues(q.ranges.find((r) => r.name === name)!, f)
      expect(of(`${q.move}.amplitude`)[0]).toBe(0)
      expect(of(`${q.move}.amplitude`).at(-1)).toBe(f.motion!.moves[q.move][0].amplitude)
      expect(of(`${q.move}.period`)[1]).toBe(withTankOwnPeriod(f, q.move, 0).motion!.moves[q.move][0].period)
      for (const m of TANK_MOVES.filter((k) => k !== q.move && f.motion!.moves[k].length)) expect(of(`${m}.amplitude`)).toEqual([0])
    }
    console.info(maps.map((q) => `${id} ${q.move}: ${tankMapRuns(q.ranges, f)} runs, ${tankMapOver(q.ranges, f).join(' ')}`).join('\n'))
  })
})
