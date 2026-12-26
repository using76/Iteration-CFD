// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-07: boiling at a tank's walls, from the case to the form and back, its warnings and its results.
import { describe, expect, it } from 'vitest'
import { newTankCase, newTankForm, readTankForm, tankAccurateBar, tankCost, tankEdits, tankNamedBar, tankNotes, tankSummary, withTankClosed, withTankEvaporation, withTankFluid, withTankSaturated, type TankForm, type TankWall } from './tank'
import { tankBoilingBar, tankBoilingCurve, tankBoilingFaults, tankBoilingKeys, withoutBoiling, withTankBoiling } from './tankBoiling'
import type { TankSaturated } from './tankFluid'
import { tankWallFaults, tankWallHeat, tankWallLimits, withBoilingDefault, withTankWall } from './tankWalls'

// `ofgpu-ultrafast fluid <name> 101325`.
const N2: TankSaturated = { name: 'nitrogen', pressure: 101325, TSat: 77.354995, latentHeat: 199176.051, sigma: 0.00891636531, molarMass: 0.02801348, beta: 0.00567054887, liquid: { rho: 806.084424, mu: 0.000160661427, cp: 2041.49296, kappa: 0.144772669 }, vapour: { rho: 4.61213717, mu: 5.44401239e-6, cp: 1123.92614, kappa: 0.00718755094 } }
const H2: TankSaturated = { name: 'parahydrogen', pressure: 101325, TSat: 20.2712507, latentHeat: 446066.072, sigma: 0.00192933335, molarMass: 0.00201588, beta: 0.0167142225, liquid: { rho: 70.8280952, mu: 0.0000131865856, cp: 9728.97026, kappa: 0.100643485 }, vapour: { rho: 1.33860287, mu: 1.083292e-6, cp: 12027.6907, kappa: 0.0166978869 } }

const parse = (text: string): { vof: Record<string, unknown> & { phaseChange: Record<string, unknown> } } => JSON.parse(text.replace(/^\s*\/\/.*$/gm, ''))
const T = N2.TSat
/** Nitrogen at rest from the table, liquid and gas at boiling. */
const still = (wall: TankWall, over: Partial<TankForm> = {}): TankForm => {
  const f = withTankSaturated(withTankEvaporation(newTankForm(), true), N2)
  return { ...f, motion: null, evaporation: { ...f.evaporation!, liquidT: T, gasT: T }, wall, ...over }
}
const on = (f: TankForm) => withTankBoiling(f, true)
const codes = (f: TankForm) => tankNotes(f).map((n) => n.code)
const hot: TankWall = { kind: 'temperature', T: T + 5, layer: 'age' }

describe('the curve', () => {
  it("is the program's: its critical fluxes of THEORY 17.1 and the heat of two runs with a floor held above boiling", () => {
    const [n, h] = [tankBoilingCurve(N2), tankBoilingCurve(H2)]
    expect(n.critical / 1.98e5).toBeCloseTo(1, 2)
    expect(h.critical / 8.84e4).toBeCloseTo(1, 2)
    // 0.96 m2 of floor under 0.4 m of nitrogen for 1 s, held 3 K above boiling at the gas's pressure: 5397.7 J (ofgpu-ultrafast, UF-07b).
    const slope = (T * (1 / N2.vapour.rho - 1 / N2.liquid.rho)) / N2.latentHeat
    const deep = 3 - slope * N2.liquid.rho * 9.81 * 0.4
    expect((n.nucleate * deep ** 2.5) / (5397.7 / 0.96)).toBeCloseTo(1, 1)
  })
})

describe('the form', () => {
  it('writes the keys and the name of the fluid, reads them back, and takes them out again', () => {
    const f = on(still(hot))
    expect(tankBoilingBar(f)).toBeNull()
    const doc = parse(newTankCase(f))
    expect(doc.vof.phaseChange).toMatchObject({ boiling: 'poolBoiling' })
    expect(doc.vof.phaseChange).not.toHaveProperty('bulkSuperheat')
    expect(doc.vof.fluid).toBe('nitrogen')
    const r = readTankForm(doc, N2)
    if (!r.ok) throw new Error(JSON.stringify(r))
    expect(r.form.evaporation).toMatchObject({ boiling: true, bulkSuperheat: null })
    expect(tankEdits(doc, r.form, N2)).toEqual([])
    const more = { ...r.form, evaporation: { ...r.form.evaporation!, bulkSuperheat: 3 } }
    expect(tankEdits(doc, more, N2)).toEqual([{ path: ['vof', 'phaseChange', 'bulkSuperheat'], value: 3 }])
    expect(tankEdits(doc, withTankBoiling(r.form, false), N2)).toContainEqual({ path: ['vof', 'phaseChange', 'boiling'], value: undefined })
  })

  it('a stated "none" stays as it is; a word it does not know is not shown as off', () => {
    const doc = parse(newTankCase({ ...still(hot), fluid: { ...N2, named: true } }))
    doc.vof.phaseChange.boiling = 'none'
    const r = readTankForm(doc, N2)
    if (!r.ok) throw new Error(JSON.stringify(r))
    expect([r.form.evaporation!.boiling, tankEdits(doc, r.form, N2)]).toEqual([false, []])
    doc.vof.phaseChange.boiling = 'film'
    expect(readTankForm(doc, N2)).toMatchObject({ ok: false, reason: expect.stringMatching(/"film"/) })
  })

  it('says why not: no evaporation, no wall that passes heat, numbers of the user\'s own', () => {
    expect(tankBoilingBar({ ...still(hot), evaporation: null })).toBe('evaporation')
    expect(tankBoilingBar(still({ kind: 'insulated' }))).toBe('wall')
    expect(tankBoilingBar(still({ kind: 'insulated', own: { capacity: 5, start: null } }))).toBeNull()
    expect(tankBoilingBar({ ...still(hot), sigma: 0.01 })).toBe('fluid')
    expect(tankBoilingBar({ ...still(hot), fluid: null })).toBe('fluid')
  })

  it('is for the fast program alone, and takes 31 % longer', () => {
    const [f, g] = [still({ kind: 'temperature', T: T + 5 }, { top: 'open' }), on(still({ kind: 'temperature', T: T + 5 }, { top: 'open' }))]
    expect([tankAccurateBar(f), tankAccurateBar(g), tankNamedBar({ ...g, fluid: { ...N2, named: true } })]).toEqual([null, 'walls', false])
    expect(tankSummary(g)).toMatchObject({ onlyFastSolver: 'walls', wallBoiling: { computed: true, liquidMayBeAboveBoiling_K: 2 } })
    expect((tankCost(g).fast.quiet - 1) / (tankCost(f).fast.quiet - 1)).toBeCloseTo(1.31, 6)
  })

  it('is switched on by the change that makes the wall hot enough, once, and off with what it needs', () => {
    const f = still({ kind: 'insulated' })
    const warm = withTankWall(f, 'temperature')
    expect(withBoilingDefault(f, warm, false).evaporation!.boiling).toBe(false)
    const auto = withBoilingDefault(warm, { ...warm, wall: hot }, false)
    expect(auto.evaporation!.boiling).toBe(true)
    // Switched off by hand it stays off, also when the wall changes again.
    const off = withTankBoiling(auto, false)
    expect(withBoilingDefault(auto, off, false)).toBe(off)
    expect(withBoilingDefault(off, { ...off, wall: { ...hot, T: T + 8 } as TankWall }, false).evaporation!.boiling).toBe(false)
    expect(withBoilingDefault(auto, withTankWall(auto, 'insulated'), false).evaporation!.boiling).toBe(false)
    expect(withBoilingDefault(auto, withTankFluid(auto, 'LN2'), false).evaporation!.boiling).toBe(false)
    // In a case that is there a change elsewhere does not switch it on; in a new tank it does. Liquid the run would refuse: neither.
    const own = still({ kind: 'insulated', own: { capacity: 2000, start: null } }, { motion: newTankForm().motion })
    const gas = { ...own, evaporation: { ...own.evaporation!, gasT: 200 } }
    expect([withBoilingDefault(own, gas, false).evaporation!.boiling, withBoilingDefault(own, gas, true).evaporation!.boiling]).toEqual([false, true])
    expect(withBoilingDefault(warm, { ...warm, wall: hot, evaporation: { ...warm.evaporation!, liquidT: T + 3 } }, false).evaporation!.boiling).toBe(false)
  })
})

describe('the warnings', () => {
  it('the threshold is where the curve passes more than the layer conducts, and falls with the time the layer has', () => {
    const boils = (dT: number, endTime: number) => tankWallLimits(still({ kind: 'temperature', T: T + dT, layer: 'age' }, { endTime })).boils !== null
    // e dT/sqrt(pi t) = A dT^2.5 at dT = (e/(A sqrt(pi t)))^(2/3).
    const e = Math.sqrt(N2.liquid.kappa * N2.liquid.rho * N2.liquid.cp)
    for (const t of [1, 10, 100]) {
      const at = (e / (tankBoilingCurve(N2).nucleate * Math.sqrt(Math.PI * t))) ** (2 / 3)
      expect([boils(0.97 * at, t), boils(1.03 * at, t)], `${t} s, ${at} K`).toEqual([false, true])
    }
  })

  it('what is outside does not boil liquid through insulation, whatever the fluid and however long the run; a bare wall does', () => {
    const table = [
      N2, H2,
      { name: 'normalHydrogen' as const, pressure: 101325, TSat: 20.3689, latentHeat: 448711, sigma: 0.00194868, molarMass: 0.00201588, beta: 0.0166834, liquid: { rho: 70.8483, mu: 1.31761e-05, cp: 9772.46, kappa: 0.103624 }, vapour: { rho: 1.33217, mu: 1.08882e-06, cp: 12036.5, kappa: 0.017445 } },
      { name: 'carbonDioxide' as const, pressure: 700000, TSat: 223.781, latentHeat: 338681, sigma: 0.0142267, molarMass: 0.0440098, beta: 0.00328619, liquid: { rho: 1152.22, mu: 0.000226845, cp: 1973.22, kappa: 0.168206 }, vapour: { rho: 18.3722, mu: 1.1342e-05, cp: 956.481, kappa: 0.0117801 } },
      { name: 'methane' as const, pressure: 101325, TSat: 111.667, latentHeat: 510828, sigma: 0.0129591, molarMass: 0.0160428, beta: 0.003473, liquid: { rho: 422.356, mu: 0.00011786, cp: 3481.08, kappa: 0.183773 }, vapour: { rho: 1.81641, mu: 4.41591e-06, cp: 2217.68, kappa: 0.011491 } },
      { name: 'oxygen' as const, pressure: 101325, TSat: 90.1878, latentHeat: 213056, sigma: 0.0132297, molarMass: 0.0319988, beta: 0.00437159, liquid: { rho: 1141.17, mu: 0.000194672, cp: 1699.36, kappa: 0.150775 }, vapour: { rho: 4.46711, mu: 6.95032e-06, cp: 970.678, kappa: 0.00814559 } },
    ]
    for (const t of table) for (const endTime of [10, 600]) {
      const was = { ...withTankSaturated(withTankEvaporation(newTankForm(), true), t), endTime }
      const said = (wall: TankWall) => [codes({ ...was, wall }).includes('wallBoils'), withBoilingDefault(was, { ...was, wall }, true).evaporation!.boiling]
      expect(was.evaporation!.liquidT - was.evaporation!.boilingT).toBeCloseTo(1, 6)
      expect([said({ kind: 'outside', h: 0.05, TInf: 300 }), said({ kind: 'flux', q: 10 })], `${t.name} ${endTime} s`).toEqual([[false, false], [false, false]])
    }
  })
  it('switched on in a new tank by a wall held at 85 K, by one with its own heat from 120 K, and by a bare one', () => {
    const was = withTankSaturated(withTankEvaporation(newTankForm(), true), N2)
    const on = (wall: TankWall, over: Partial<TankForm> = {}) => withBoilingDefault({ ...was, ...over }, { ...was, ...over, wall }, true).evaporation!.boiling
    expect(on({ kind: 'temperature', T: 85, layer: 'age' })).toBe(true)
    expect(on({ kind: 'insulated', own: { capacity: 1200, start: 120 } })).toBe(true)
    expect(on({ kind: 'outside', h: 5, TInf: 300 }, { endTime: 100 })).toBe(true)
  })

  it('a wall with a heat of its own: warm at the start it boils, as warm as the liquid it does not; and one too hot to be wetted counts', () => {
    const own = (start: number) => tankWallLimits(still({ kind: 'insulated', own: { capacity: 1200, start } })).boils
    expect([own(T), own(T + 10), own(T + 100)]).toEqual([null, expect.closeTo(10, 6), expect.closeTo(100, 6)])
  })

  it('off: that heat is left out. On: how far it may be wrong, and in a closed tank that the cells count', () => {
    const f = still(hot)
    expect(codes(f)).toContain('wallBoils')
    expect(codes(on(f))).toContain('boilingCurve')
    expect(codes(on(f))).not.toEqual(expect.arrayContaining(['wallBoils']))
    expect(codes(on(f))).not.toContain('boilingCells')
    const long = { ...f, endTime: 600 }
    expect([codes(long).includes('wallThins'), codes(on(long)).includes('wallThins')]).toEqual([true, false])
    const shut = on(withTankClosed(f, true))
    expect(codes(shut)).toContain('boilingCells')
    expect(codes({ ...shut, closed: { ...shut.closed!, vent: 101325 } })).not.toContain('boilingCells')
    const said = tankNotes(shut).find((n) => n.code === 'boilingCells')!
    for (const s of [said.ko, said.en]) for (const v of ['403', '511', '592', '0.33', '0.41', '0.46']) expect(s).toContain(v)
    // Numbers of the user's own: the warning names the way there.
    expect(tankNotes({ ...f, sigma: 0.01 }).find((n) => n.code === 'wallBoils')!.ko).toContain('목록에서')
  })

  it('liquid further above boiling than the run takes is an error, by the limit the case states', () => {
    const at = (dT: number, bulkSuperheat: number | null) => {
      const f = on(still(hot))
      return codes({ ...f, evaporation: { ...f.evaporation!, liquidT: T + dT, bulkSuperheat } }).includes('tooWarm')
    }
    expect([at(2, null), at(2.1, null), at(2.1, 3), at(3.1, 3)]).toEqual([false, true, false, true])
    expect(codes(still(hot, { evaporation: { ...still(hot).evaporation!, liquidT: T + 5 } }))).not.toContain('tooWarm')
  })

  it('a plate without a hole: refused in a closed tank and under a held pressure alike (UF-08), but for an open top above it', () => {
    const plate = { normal: 'across' as const, at: 0, min: null, max: null, holes: [] }
    const f = still({ kind: 'insulated' }, { baffles: [plate] })
    const level = (g: TankForm) => tankNotes(g).find((n) => n.code === 'plateDivides')?.level
    expect([level(withTankClosed(f, true)), level({ ...f, top: 'closed' }), level(f), level({ ...f, top: 'closed', baffles: [{ ...plate, holes: [{ centre: [0, 0, 0.2], radius: 0.1 }] }] })]).toEqual(['error', 'error', undefined, undefined])
  })
})

describe('the case', () => {
  const doc = (q: Record<string, unknown>, rest?: (d: Record<string, never>) => void) => {
    const d = { physics: { gravity: [0, -9.81, 0] }, vof: { fluid: 'nitrogen', pressure: 1e5, phaseChange: { model: 'InterfaceHeat', ...q }, tank: { T: { type: 'fixedValue', value: 80 } } } } as unknown as Record<string, never>
    rest?.(d)
    return d
  }
  it('names the places of the keys, and gives the schema a case without them', () => {
    const d = doc({ boiling: 'none', bulkSuperheat: 1 })
    expect(tankBoilingKeys(d)).toEqual(['/vof/phaseChange/boiling', '/vof/phaseChange/bulkSuperheat'])
    expect(tankBoilingKeys(withoutBoiling(d))).toEqual([])
    expect(tankBoilingKeys({ vof: { phaseChange: { model: 'Lee', boiling: 'poolBoiling' } } })).toEqual([])
  })
  it('a wall of the box held at 0 K is a fault, with and without the layer', () => {
    const at = (T: unknown, model = 'InterfaceHeat') => tankWallFaults({ vof: { phaseChange: { model } }, patches: [{ match: '.*', kind: 'wall', T }] })
    expect(at({ type: 'fixedValue', value: 0 })).toEqual([{ pointer: '/patches/0/T/value', message: '0; it is above zero' }])
    expect(at({ type: 'fixedValue', value: 0, layer: 'age' })).toHaveLength(1)
    expect(at({ type: 'fixedValue', value: 80 })).toEqual([])
  })
  it('takes boiling at a tank whose wall passes heat', () => {
    expect(tankBoilingFaults(doc({ boiling: 'poolBoiling' }))).toEqual([])
    expect(tankBoilingFaults(doc({ boiling: 'poolBoiling' }, (d) => delete (d.vof as Record<string, unknown>).fluid))).toHaveLength(1)
  })
})

it('the results carry what boiled at the walls, and nothing where the table has no such column', () => {
  const h = { columns: ['t', 'evaporatedMass', 'wallHeat', 'wallStored', 'wallBoiled'], rows: [[0, 0, 0, 0, 0], [1, 2, 10, -6, 1.5]] }
  expect(tankWallHeat(h)).toMatchObject({ boiled: 1.5 })
  expect(tankWallHeat({ columns: h.columns.slice(0, 4), rows: h.rows.map((r) => r.slice(0, 4)) })).not.toHaveProperty('boiled')
})
