// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
import { describe, expect, it } from 'vitest'
import { newTankForm, parseTankHistory, tankCellsFor, tankCost, tankEdits, tankExtent, tankFluidOf, TANK_FLUIDS, tankLevelAt, tankNotes, tankPeriods, tankResonances, tankRunWords, tankVolume, thinTankHistory, withTankFluid, type TankForm } from './tank'

const G = 9.81
const round = (over: Partial<TankForm>): TankForm => ({ ...newTankForm(), flat: false, ...over })
/** omega^2 R/g of the first wave, from the form's period. */
const K = (T: number | null, R: number) => ((2 * Math.PI) / T!) ** 2 * (R / G)

describe('the tank form: shape and volume', () => {
  it('the volumes of full, half full and capped tanks are the textbook ones', () => {
    const sphere = round({ shape: 'sphere', radius: 2 })
    expect(tankVolume(sphere, 4)).toBeCloseTo((4 / 3) * Math.PI * 8, 9)
    expect(tankVolume(sphere, 2)).toBeCloseTo((2 / 3) * Math.PI * 8, 9)
    expect(tankVolume(sphere, 1)).toBeCloseTo((Math.PI * 1 * (6 - 1)) / 3, 9)
    for (const axis of ['along', 'up'] as const) {
      const c = round({ shape: 'cylinder', axis, radius: 1, length: 3, headDepth: 0.4 })
      const whole = Math.PI * 3 + (4 / 3) * Math.PI * 0.4
      expect(tankVolume(c, tankExtent(c)[2])).toBeCloseTo(whole, 9)
      expect(tankVolume(c, tankExtent(c)[2] / 2)).toBeCloseTo(whole / 2, 9)
      expect(tankLevelAt(c, 0.5)).toBeCloseTo(tankExtent(c)[2] / 2, 5)
      expect(tankVolume(c, tankLevelAt(c, 0.8)) / whole).toBeCloseTo(0.8, 4)
    }
    expect(tankExtent(round({ shape: 'cylinder', axis: 'along', radius: 1, length: 3, headDepth: 0.4 }))).toEqual([3.8, 2, 2])
  })

  it('cells: one across a slice, the size asked for elsewhere', () => {
    expect(tankCellsFor(round({ size: [2, 1, 0.5] }), 0.05)).toEqual([40, 20, 10])
    expect(tankCellsFor(round({ flat: true, size: [0.02, 1, 0.8] }), 0.02)).toEqual([1, 50, 40])
  })
})

describe("the tank form: the liquid's own period", () => {
  it('a box has the period of its formula, and 1.18 s for cases/sloshingTank.jsonc', () => {
    const f = round({ flat: true, size: [0.02, 1, 0.8], level: 0.5 })
    expect(tankPeriods(f).across).toBeCloseTo(1.18, 2)
    expect(tankPeriods(f).along).toBeNull()
    const long = tankPeriods(round({ size: [2, 1, 1], level: 0.5 }))
    expect(long.along!).toBeGreaterThan(long.across!)
  })

  it('round tanks: within 1.5 % of the closed or published values', () => {
    // An upright cylinder: omega^2 R/g = 1.8412 tanh(1.8412 h/R), the first zero of J1'.
    const upright = tankPeriods(round({ shape: 'cylinder', axis: 'up', radius: 1, length: 2, headDepth: 0, level: 0.8 }))
    const want = 1.8412 * Math.tanh(1.8412 * 0.8)
    expect(Math.abs(K(upright.across, 1) / want - 1)).toBeLessThan(0.015)
    expect(upright.along!).toBeCloseTo(upright.across!, 6)
    // Half full: a sphere 1.5602, a lying cylinder across 1.3557 (McIver, J. Fluid Mech. 201 (1989) 243).
    expect(Math.abs(K(tankPeriods(round({ shape: 'sphere', radius: 1.5, level: 1.5 })).across, 1.5) / 1.5602 - 1)).toBeLessThan(0.015)
    expect(Math.abs(K(tankPeriods(round({ shape: 'cylinder', axis: 'along', radius: 1, length: 4, headDepth: 0, level: 1 })).across, 1) / 1.3557 - 1)).toBeLessThan(0.015)
  })

  it('a motion within 20 % of the period it drives is warned of, in either direction and no other', () => {
    const at = (move: 'roll' | 'pitch' | 'heave', period: number): boolean => {
      const f = round({ size: [2, 1, 1], level: 0.5 })
      const none = { surge: [], sway: [], heave: [], roll: [], pitch: [], yaw: [] }
      f.motion = { pivot: [0, 0, 0], ramp: 0, table: null, sea: null, moves: { ...none, [move]: [{ amplitude: 2, period, phase: 0 }] } }
      expect(tankResonances(f).some((r) => r.near)).toBe(tankNotes(f).some((n) => n.code === 'resonance'))
      return tankResonances(f).some((r) => r.near)
    }
    const own = tankPeriods(round({ size: [2, 1, 1], level: 0.5 }))
    expect([at('roll', own.across! * 1.19), at('roll', own.across! * 0.81), at('roll', own.across! * 1.21), at('roll', own.across! * 0.79)]).toEqual([true, true, false, false])
    expect([at('pitch', own.along!), at('pitch', own.across!), at('heave', own.across!)]).toEqual([true, false, false])
  })
})

describe('the tank form: fluids and times', () => {
  it('a fluid by name brings its own numbers and is recognised by them', () => {
    for (const q of TANK_FLUIDS) {
      const f = withTankFluid(newTankForm(), q.id)
      expect(tankFluidOf(f)).toBe(q.id)
      expect(f.evaporation?.boilingT ?? null).toBe(q.boiling?.T ?? null)
      expect(q.source).toMatch(/\.(rs|jsonc)/)
    }
    expect(tankFluidOf({ ...newTankForm(), liquid: { ...TANK_FLUIDS[0].liquid, rho: 800 } })).toBeNull()
  })

  it('the estimated times are those measured, within a factor of two', () => {
    // cases/sloshingTank.jsonc: 25 s in ofgpu-vof for 3 s of motion.
    const f = round({ flat: true, size: [0.02, 1, 0.8], level: 0.5, cells: [1, 50, 40], endTime: 3, accurateStep: 0.004 })
    const { quiet, busy } = tankCost({ ...f, evaporation: null, pressureSolver: { preconditioner: 'DIC', own: true } }).accurate
    expect([quiet < 2 * 25, busy > 25 / 2]).toEqual([true, true])
    // Its own measurements stand in tankSpeed.test.ts.
    expect(tankCost(f).fast.quiet).toBeLessThan(3)
  })
})

describe('tankHistory.csv', () => {
  const text = 't,cx,meanHTC\n0,0.5,\n1e-1,5.1e-1,2\n0.2,0.4'
  it('keeps the numbers of the file, an empty place as null, and no row that is still being written', () => {
    expect(parseTankHistory(text)).toEqual({ columns: ['t', 'cx', 'meanHTC'], rows: [[0, 0.5, null], [0.1, 0.51, 2]], total: 2 })
    expect(parseTankHistory('')).toEqual({ columns: [], rows: [], total: 0 })
  })
  it('thinned, every row left is a row of the file, with its peaks and its end', () => {
    const rows: Array<Array<number | null>> = Array.from({ length: 5000 }, (_, i) => [i / 100, i === 1234 ? 9 : Math.sin(i / 50), 0])
    const h = { columns: ['t', 'cx', 'cy'], rows, total: 5000 }
    const thin = thinTankHistory(h, 600)
    expect(thin.rows.length).toBeLessThanOrEqual(602)
    expect(thin.rows.every((r) => rows.includes(r))).toBe(true)
    expect(thin.rows).toContain(rows[1234])
    expect(thin.rows.at(-1)).toBe(rows[4999])
    expect(thin.total).toBe(5000)
  })
  it("a run's own words on its surface are found in its log", () => {
    const w = tankRunWords(['step 1 t 0.1', 'evaporated: 1e-3 kg, 2 % of the liquid a day on average', '  the surface broke, for 0.5 s of 2 s; at the end', '  note: vof.sigma = 0.0728 N/m is NOT applied'])
    expect(w.broke).toBe(true)
    expect(w.said).toHaveLength(3)
    expect(tankRunWords(['step 1']).broke).toBeNull()
  })
})

describe('the edits of a form', () => {
  it('a case the form cannot show is refused with a reason', () => {
    expect(() => tankEdits({ name: 'x' }, newTankForm())).toThrow(/no vof block/)
  })
})

describe('a level inside a cell', () => {
  const note = (f: TankForm) => tankNotes(f).find((n) => n.code === 'levelCells' || n.code === 'levelMiddle')
  const box = (level: number, up: number): TankForm => ({ ...newTankForm(), shape: 'box', size: [1, 1, 1], cells: [25, 25, up], level, top: 'open' })

  it('says why the two programs differ and names a height on a cell face, which silences it', () => {
    for (const [level, up, want] of [[0.51, 25, '0.52'], [0.5, 25, '0.52'], [0.005, 25, '0.04'], [0.995, 25, '0.96'], [0.5, 999, '0.500501'], [0.34, 3, '0.333333']] as const) {
      const n = note(box(level, up))
      expect(n, `${level} of ${up}`).toBeDefined()
      expect(n!.ko).toContain(`높이를 ${want} m`)
      expect(n!.ko).toContain('칸을 통째로')
      expect(n!.en).toContain(`level of ${want} m`)
      expect(n!.en).toContain('whole cells')
      expect(note(box(Number(want), up)), want).toBeUndefined()
    }
  })

  it('stays away where only the fast program runs, and where the level is on a face', () => {
    expect(note(box(0.52, 25))).toBeUndefined()
    expect(note({ ...box(0.51, 25), top: 'closed' })).toBeUndefined()
    expect(note({ ...box(0.51, 25), shape: 'cylinder' })).toBeUndefined()
  })
})
