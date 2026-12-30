// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-09: cartesianMG in the cases of the form - where it goes in, what takes it out, what stays as a person wrote it.
import { describe, expect, it } from 'vitest'
import { cartesianMgFaults, newTankCase, newTankForm, readTankForm, tankCost, tankEdits, tankNotes, tankStepTime, tankTimeRange, TANK_SPEED, withTankPreconditioner, withTankPressure, type TankForm } from './index'

type Doc = { numerics: { solvers: Array<Record<string, unknown>> }; mesh: Record<string, unknown>; vof: Record<string, unknown> }
const doc = (f: TankForm): Doc => JSON.parse(newTankCase(f).replace(/^\/\/.*$/gm, '')) as Doc
const word = (f: TankForm) => doc(f).numerics.solvers[0].preconditioner
const read = (d: unknown): TankForm => {
  const r = readTankForm(d)
  if (!r.ok) throw new Error(r.reason)
  return r.form
}
const box = newTankForm()
const plate = { normal: 'across' as const, at: 0, min: null, max: [9, 9, 0.4] as [number, number, number], holes: [] }
const SHAPES: Array<[string, Partial<TankForm>, boolean]> = [
  ['box', {}, true], ['slice', { flat: true, size: [0.02, 1, 1], cells: [1, 40, 40] }, true], ['closed box', { top: 'closed', evaporation: null }, true],
  ['plate', { baffles: [plate] }, false], ['plate with a hole', { baffles: [{ ...plate, max: null, holes: [{ centre: [0, 0, 0.3], radius: 0.1 }] }] }, false],
  ['lying', { shape: 'cylinder' }, false], ['standing', { shape: 'cylinder', axis: 'up' }, false], ['ball', { shape: 'sphere' }, false],
]

describe('a new tank', () => {
  it('states cartesianMG where it is a box without plates, else DIC, and is read back so', () => {
    for (const [name, over, fits] of SHAPES) {
      const f = withTankPressure(null, { ...box, ...over })
      expect([name, word(f), f.pressureSolver]).toEqual([name, fits ? 'cartesianMG' : 'DIC', { preconditioner: fits ? 'cartesianMG' : 'DIC', own: true }])
      expect([name, read(doc(f)).pressureSolver]).toEqual([name, f.pressureSolver])
      // A form that was not brought up to its shape does not write a word that the program refuses.
      expect([name, word({ ...box, ...over })]).toEqual([name, fits ? 'cartesianMG' : 'DIC'])
      expect(cartesianMgFaults(doc(f))).toEqual({ faults: [], unsure: [] })
    }
  })
})

describe('a case in a file', () => {
  const change = (d: Doc, over: Partial<TankForm>) => {
    const file = read(d)
    return tankEdits(d, withTankPressure(file, { ...file, ...over })).filter((e) => e.path[0] === 'numerics')
  }
  const to = (value: string) => [{ path: ['numerics', 'solvers', 0, 'preconditioner'], value }]
  const with_ = (over: Record<string, unknown>, f = box): Doc => {
    const d = doc(f)
    Object.assign(d.numerics.solvers[0], over)
    return d
  }

  it("the form's own word goes with the shape in the same edit, there and back", () => {
    for (const [name, over, fits] of SHAPES.slice(2)) {
      expect([name, change(doc(box), over)]).toEqual([name, fits ? [] : to('DIC')])
      if (fits) continue
      const other = doc(withTankPressure(null, { ...box, ...over }))
      expect([name, change(other, { shape: 'box', baffles: [] })]).toEqual([name, to('cartesianMG')])
    }
    // There and back before it is saved: no edit at all, with either word in the file.
    for (const q of ['cartesianMG', 'DIC']) {
      const file = read(with_({ preconditioner: q }))
      const away = withTankPressure(file, { ...file, shape: 'sphere' })
      expect([q, away.pressureSolver?.preconditioner, tankEdits(with_({ preconditioner: q }), withTankPressure(file, { ...away, shape: 'box' }))]).toEqual([q, 'DIC', []])
    }
  })

  it('a box with DIC stays as it is until it is asked for, and is offered the other', () => {
    const d = with_({ preconditioner: 'DIC' })
    const f = read(d)
    expect(change(d, { endTime: 4, level: 0.3, size: [3, 1, 1] })).toEqual([])
    const note = tankNotes(f).find((n) => n.code === 'pressureFaster')
    expect([note?.ko, note?.en]).toEqual([expect.stringMatching(/예상 시간: .* → .*같고/), expect.stringMatching(/goes from .* to .*the same to the tolerance/)])
    expect(tankEdits(d, withTankPreconditioner(f, 'cartesianMG'))).toEqual(to('cartesianMG'))
    expect(tankNotes(withTankPreconditioner(f, 'cartesianMG')).some((n) => n.code === 'pressureFaster')).toBe(false)
    // ofgpu-vof does not run these: it gains nothing.
    const shut = { ...f, closed: { pressure: 2e5, vent: null }, top: 'closed' as const }
    const codes = (g: TankForm, knows?: { names: boolean; gas: boolean; single?: boolean }) => tankNotes(g, [], null, knows).map((n) => n.code).filter((c) => c === 'pressureFaster' || c === 'singleShut')
    expect([codes({ ...f, shape: 'sphere' }), codes(shut, { names: true, gas: false })]).toEqual([[], []])
    // A closed tank it runs since GUI-24, and the single build only with cartesianMG (SPEC-LIT 20.21).
    const single = { names: true, gas: true, single: true }
    expect([codes(shut), codes(shut, single), codes(f, single), codes(withTankPreconditioner(shut, 'cartesianMG'), single)]).toEqual([['pressureFaster'], ['singleShut'], ['pressureFaster'], []])
    expect(tankNotes(shut, [], null, single).find((n) => n.code === 'singleShut')?.level).toBe('warning')
  })

  it('what a person wrote is left alone where it fits, and told and offered where it does not', () => {
    for (const mine of [{ tolerance: 1e-10 }, { preconditioner: 'GAMG' }, { preconditioner: 'DIC', relTol: 0 }, { solver: 'PBiCGStab', preconditioner: 'DIC' }, { match: 'p_.*' }]) {
      for (const [name, over] of SHAPES.slice(2)) expect([mine, name, change(with_(mine), over)]).toEqual([mine, name, []])
    }
    const d = with_({ tolerance: 1e-10 })
    const round = withTankPressure(read(d), { ...read(d), shape: 'sphere' })
    expect(tankNotes(round).find((n) => n.code === 'pressureUnfit')?.level).toBe('warning')
    expect(tankEdits(d, withTankPreconditioner(round, 'DIC')).filter((e) => e.path[0] === 'numerics')).toEqual(to('DIC'))
    // One entry for the pressure and the velocity: another word there would be refused for U.
    const all = with_({ match: '.*', preconditioner: 'DIC' })
    expect([read(all).pressureSolver, tankNotes(read(all)).some((n) => n.code === 'pressureFaster')]).toEqual([null, false])
  })
})

describe('how long it takes', () => {
  it('meets the measured sizes, grows with the cells, and is a range', () => {
    for (const q of ['DIC', 'cartesianMG'] as const) for (const heat of [false, true]) {
      const at = TANK_SPEED.steps[q][heat ? 'heat' : 'cold']
      TANK_SPEED.cells.forEach((n, i) => {
        expect(tankStepTime(n, heat, q) * 1000).toBeCloseTo(at[i], 6)
        expect(tankStepTime(n, heat, q, 0.75) * 1000).toBeCloseTo(4 * at[i], 6)
      })
      const t = Array.from({ length: 24 }, (_, i) => tankStepTime(1000 * 1.5 ** i, heat, q))
      expect(t.every((v, i) => !i || v >= t[i - 1])).toBe(true)
      expect(at[2]).toBeGreaterThan(at[0])
    }
    expect(tankCost(withTankPreconditioner(box, 'DIC')).accurate.quiet).toBeGreaterThan(tankCost(box).accurate.quiet)
  })
  it('says a range in one unit where it can', () => {
    const say = (quiet: number, busy: number) => [tankTimeRange({ quiet, busy }, 'ko'), tankTimeRange({ quiet, busy }, 'en')]
    expect(say(720, 2400)).toEqual(['12~40분', '12~40 min'])
    expect(say(50, 180)).toEqual(['50초~3분', '50 s~3 min'])
    expect(say(30, 30.2)).toEqual(['30초', '30 s'])
  })
})
