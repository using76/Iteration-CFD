// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
import { describe, expect, it } from 'vitest'
import { newTankCase, newTankForm, readTankForm, tankEdits, tankFluidOf, tankNotes, tankOwnNumbers, tankSummary, withTankEvaporation, withTankFluid, withTankSaturated, type TankEdit, type TankForm } from './tank'
import { barOf, barRange, namedFluidFault, paOf, TANK_CRYOGENS, TANK_FLUID_LINE, tankFluidClaim, tankFluidLine, tankFluidWords, TankSaturatedSchema, withTankNumbers, type TankSaturated } from './tankFluid'

/** As `ofgpu-ultrafast fluid nitrogen 101325`, `... 300000` and `carbonDioxide 700000` printed them (e793bb1). */
const N2: TankSaturated = { TSat: 77.354995, latentHeat: 199176.051, liquid: { cp: 2041.49296, kappa: 0.144772669, mu: 0.000160661427, rho: 806.084424 }, molarMass: 0.02801348, name: 'nitrogen', pressure: 101325, sigma: 0.00891636531, vapour: { cp: 1123.92614, kappa: 0.00718755094, mu: 5.44401239e-6, rho: 4.61213717 } }
const N2_3: TankSaturated = { TSat: 87.9072631, latentHeat: 183961.86, liquid: { cp: 2117.58557, kappa: 0.123929018, mu: 0.000110029794, rho: 755.711696 }, molarMass: 0.02801348, name: 'nitrogen', pressure: 300000, sigma: 0.00656557023, vapour: { cp: 1233.53355, kappa: 0.00855527138, mu: 6.30085462e-6, rho: 12.6702524 } }
const CO2: TankSaturated = { TSat: 223.780936, latentHeat: 338681.245, liquid: { cp: 1973.22152, kappa: 0.168206332, mu: 0.000226844876, rho: 1152.21869 }, molarMass: 0.0440098, name: 'carbonDioxide', pressure: 700000, sigma: 0.0142266567, vapour: { cp: 956.480907, kappa: 0.0117801192, mu: 0.0000113420198, rho: 18.3722017 } }

type Doc = { vof: Record<string, unknown> & { phases?: Array<Record<string, unknown>>; phaseChange?: Record<string, unknown> } }
const parse = (text: string): Doc => JSON.parse(text.replace(/^\s*\/\/.*$/gm, '')) as Doc
/** What the server's applyTankEdits does, on the value. */
function apply(doc: unknown, edits: TankEdit[]): Doc {
  const out = structuredClone(doc) as Doc
  for (const e of edits) {
    let at = out as unknown as Record<string | number, unknown>
    for (const k of e.path.slice(0, -1)) at = (at[k] ??= {}) as Record<string | number, unknown>
    const last = e.path.at(-1)!
    if (e.value === undefined) delete at[last]
    else at[last] = e.value
  }
  return out
}
const read = (doc: unknown, table: TankSaturated | null = null): TankForm => {
  const r = readTankForm(doc, table)
  if (!r.ok) throw new Error(r.reason)
  return r.form
}
/** The same tank, naming its fluid and stating no number of it. */
const byName = (over: Record<string, unknown> = {}): Doc => {
  const doc = parse(newTankCase(withTankSaturated(newTankForm(), N2)))
  const { TSat: _t, latentHeat: _l, ...change } = doc.vof.phaseChange!
  const { phases: _p, sigma: _s, ...rest } = doc.vof
  return { ...doc, vof: { fluid: 'nitrogen', pressure: 101325, ...rest, phaseChange: change, ...over } }
}

describe('a fluid of the table in the form', () => {
  const f = withTankSaturated(newTankForm(), N2)

  it('brings every number and is known by them', () => {
    expect(TankSaturatedSchema.parse(N2)).toEqual(N2)
    expect(f).toMatchObject({ liquid: { name: 'nitrogenLiquid', ...N2.liquid }, gas: { name: 'nitrogenVapour', ...N2.vapour }, sigma: N2.sigma, evaporation: { boilingT: 77.354995, latentHeat: 199176.051, liquidT: 78.354995, gasT: 77.354995 }, fluid: { named: false, pressure: 101325 } })
    expect(tankFluidOf(f)).toBe('nitrogen')
    expect(tankFluidOf({ ...f, liquid: { ...f.liquid, rho: 800 } })).toBeNull()
    expect(tankFluidOf({ ...f, sigma: 0 })).toBeNull()
    expect(tankSummary(f)).toMatchObject({ fluid: 'nitrogen', pressure_bar: 1.01325, boilingT_K: 77.354995 })
    expect(tankFluidOf(withTankFluid(f, 'water'))).toBe('water')
  })

  it('another pressure keeps how far from boiling the liquid was; another fluid starts anew', () => {
    const warm = { ...f, evaporation: { ...f.evaporation!, liquidT: 80.354995, gasT: 90.354995 } }
    expect(withTankSaturated(warm, N2_3).evaporation).toMatchObject({ boilingT: 87.9072631, liquidT: 90.907263, gasT: 100.907263 })
    expect(withTankSaturated(warm, CO2).evaporation).toMatchObject({ boilingT: 223.780936, liquidT: 224.780936, gasT: 223.780936 })
  })

  it('evaporation goes off and on with the table, not with the round numbers', () => {
    const off = withTankEvaporation(f, false)
    expect(tankFluidOf(off)).toBe('nitrogen')
    expect(withTankEvaporation({ ...off, liquid: { ...off.liquid, cp: null, kappa: null }, gas: { ...off.gas, cp: null, kappa: null } }, true)).toEqual({ ...f, evaporation: { ...f.evaporation!, liquidT: 78.354995 } })
  })

  it('a new case holds the numbers and no key ofgpu-vof does not know', () => {
    const doc = parse(newTankCase(f))
    expect([doc.vof.fluid, doc.vof.pressure]).toEqual([undefined, undefined])
    expect(doc.vof.phases![0]).toEqual({ name: 'nitrogenLiquid', ...N2.liquid })
    // A box states no length of a cylinder.
    const inFile = { ...f, length: 2, headDepth: 0 }
    expect(read(doc, N2)).toEqual(inFile)
    // Without the table the numbers are still the case's own.
    expect(read(doc)).toEqual({ ...inFile, fluid: null })
    expect(read(doc, N2_3).fluid).toBeNull()
  })
})

describe('a case that names its fluid', () => {
  it('is read with the numbers of the table, and is left as it is', () => {
    const doc = byName()
    const f = read(doc, N2)
    expect(f).toMatchObject({ liquid: { name: 'nitrogenLiquid', rho: 806.084424 }, sigma: 0.00891636531, evaporation: { boilingT: 77.354995 }, fluid: { named: true } })
    expect(tankEdits(doc, f, N2)).toEqual([])
    // Both programs read the name; only beside an older ofgpu-vof is there anything to say, and nothing where it runs no such tank.
    const told = (g: TankForm, reads?: boolean) => tankNotes(g, [], null, reads === undefined ? undefined : { names: reads, gas: reads }).some((n) => n.code === 'named')
    expect([told(f), told(f, true), told(f, false), told({ ...f, shape: 'cylinder' }, false), told({ ...f, fluid: { ...f.fluid!, named: false } }, false)]).toEqual([false, false, true, false, false])
    expect(readTankForm(doc)).toMatchObject({ ok: false, code: 'fluid' })
  })

  it('a change elsewhere, another pressure and another fluid keep the name and write no number', () => {
    const doc = byName()
    const f = read(doc, N2)
    expect(tankEdits(doc, { ...f, endTime: 3 }, N2)).toEqual([{ path: ['run', 'endTime'], value: 3 }])
    expect(tankEdits(doc, withTankSaturated(f, N2_3), N2)).toEqual([{ path: ['vof', 'pressure'], value: 300000 }, { path: ['initial', 'T'], value: 87.907263 }, { path: ['initial', 'regions', 0, 'T'], value: 88.907263 }, { path: ['patches', 0, 'T', 'inletValue'], value: 87.907263 },
      // C388: the two of physics.fluid that the file states follow its fluid.
      { path: ['physics', 'fluid', 'nu'], value: 1.45597579847e-7 }, { path: ['physics', 'fluid', 'TRef'], value: 87.9072631 }].sort((a, b) => order(a) - order(b)))
    const co2 = apply(doc, tankEdits(doc, withTankSaturated(f, CO2), N2))
    expect(co2.vof).toEqual({ ...doc.vof, fluid: 'carbonDioxide', pressure: 700000 })
    expect(read(co2, CO2)).toEqual(withTankSaturated(f, CO2))
  })

  it('a number of its own stays through another pressure, is told, and goes when it is set to the table\'s', () => {
    const doc = byName({ phases: [{ rho: 800 }, {}], sigma: 0 })
    const f = read(doc, N2)
    expect(tankOwnNumbers(f)).toEqual(['liquid.rho', 'sigma'])
    expect(tankFluidOf(f)).toBe('nitrogen')
    const next = apply(doc, tankEdits(doc, withTankSaturated(f, N2_3), N2))
    expect(next.vof).toMatchObject({ pressure: 300000, phases: [{ rho: 800 }, {}], sigma: 0 })
    expect(apply(doc, tankEdits(doc, { ...f, liquid: { ...f.liquid, rho: N2.liquid.rho } }, N2)).vof.phases).toEqual([{}, {}])
  })

  it('a number set in the form is written beside the name, in a case that had no phases', () => {
    const doc = byName()
    const f = read(doc, N2)
    const edits = tankEdits(doc, { ...f, gas: { ...f.gas, rho: 5 } }, N2)
    expect(edits).toEqual([{ path: ['vof', 'phases'], value: [{}, { rho: 5 }] }])
    expect(read(apply(doc, edits), N2).gas.rho).toBe(5)
  })

  it('written as numbers it is the case with those numbers and without the name; water does the same', () => {
    const doc = byName()
    const f = read(doc, N2)
    const plain = apply(doc, tankEdits(doc, { ...f, fluid: { ...f.fluid!, named: false } }, N2))
    expect(plain.vof).toEqual(withTankNumbers(doc, N2).vof)
    expect(read(plain, N2)).toEqual({ ...f, fluid: { ...f.fluid!, named: false } })
    const water = apply(doc, tankEdits(doc, withTankFluid(f, 'water'), N2))
    expect(water.vof).toMatchObject({ phases: [{ name: 'water', rho: 998.2 }, { name: 'air', rho: 1.2 }], sigma: 0.0728 })
    expect(Object.keys(water.vof)).not.toContain('fluid')
  })

  it('a case with a temperature and no evaporation: the table gives cp and kappa, and they are written with the other numbers', () => {
    const doc = byName({ phaseChange: undefined })
    expect(withTankNumbers(doc, N2).vof).toMatchObject({ phases: [N2.liquid, N2.vapour] })
    const f = read(doc, N2)
    expect([f.evaporation, tankEdits(doc, f, N2)]).toEqual([null, []])
    const plain = apply(doc, tankEdits(doc, { ...f, fluid: { ...f.fluid!, named: false } }, N2))
    expect(plain.vof.phases).toEqual([{ name: 'nitrogenLiquid', ...N2.liquid }, { name: 'nitrogenVapour', ...N2.vapour }])
    // Another fluid in the numbers takes all of its own; evaporation off takes the two away with the temperature.
    expect(apply(plain, tankEdits(plain, withTankSaturated(read(plain, N2), CO2), N2)).vof.phases).toMatchObject([CO2.liquid, CO2.vapour])
    const numbers = apply(byName(), tankEdits(byName(), { ...read(byName(), N2), fluid: { ...N2, named: false } }, N2))
    expect(apply(numbers, tankEdits(numbers, withTankEvaporation(read(numbers, N2), false), N2)).vof.phases![0]).not.toHaveProperty('cp')
    // No temperature, no cp; a molar mass only where the kinetics read it; nothing for a cavitation model.
    const cold = withTankNumbers({ vof: { fluid: 'nitrogen', pressure: 101325, phaseChange: { model: 'Kunz', pSat: 1 } }, initial: { T: null } }, N2)
    expect(cold.vof).toMatchObject({ phaseChange: { model: 'Kunz', pSat: 1 } })
    expect((cold.vof as Doc['vof']).phaseChange).not.toHaveProperty('TSat')
    expect((cold.vof as Doc['vof']).phases![0]).not.toHaveProperty('cp')
    const molar = (kinetics?: string) => ((withTankNumbers(byName({ phaseChange: { model: 'InterfaceHeat', kinetics } }), N2).vof as Doc['vof']).phaseChange!).molarMass
    expect([molar(), molar('none'), molar('Tanasawa'), molar('Schrage')]).toEqual([undefined, undefined, N2.molarMass, N2.molarMass])
  })

  it('evaporation off and on again states no number either', () => {
    const doc = byName()
    const f = read(doc, N2)
    const off = apply(doc, tankEdits(doc, withTankEvaporation(f, false), N2))
    expect(off.vof.phaseChange).toBeUndefined()
    const on = apply(off, tankEdits(off, withTankEvaporation(read(off, N2), true), N2))
    expect(on.vof.phaseChange).toEqual({ model: 'InterfaceHeat', layer: 'age' })
    expect(on.vof.phases).toBeUndefined()
  })
})
it('a warmer vapour on an open side: written whole where the file states no temperature, left where it has its own', () => {
  const doc = byName()
  const f = read(doc, N2)
  const edit = (T: unknown) => {
    const d = structuredClone(doc) as Doc & { patches: Array<Record<string, unknown>> }
    if (T === undefined) delete d.patches[0].T
    else d.patches[0].T = T
    const now = read(d, N2)
    return tankEdits(d, { ...now, evaporation: { ...now.evaporation!, gasT: 90 } }, N2).filter((e) => e.path[0] === 'patches')
  }
  expect(f.top).toBe('open')
  expect(edit(undefined)).toEqual([{ path: ['patches', 0, 'T'], value: { type: 'inletOutlet', inletValue: 90 } }])
  expect(edit({ type: 'inletOutlet', inletValue: 80 })).toEqual([{ path: ['patches', 0, 'T', 'inletValue'], value: 90 }])
  expect(edit({ type: 'fixedValue', value: 100 })).toEqual([])
})
const TOP = ['name', 'mesh', 'vof', 'patches', 'initial', 'run']
const order = (e: { path: Array<string | number> }) => TOP.indexOf(String(e.path[0]))

describe('the words about a fluid', () => {
  it('the comment beside the numbers names it, and the keys go before the comment', () => {
    const line = tankFluidLine(N2_3)
    expect(TANK_FLUID_LINE.exec(`{\n    ${line}\r\n "a": 1}`)?.slice(1)).toEqual(['nitrogen', '300000'])
    expect(tankFluidClaim(line, { vof: {} })).toEqual({ name: 'nitrogen', pressure: 300000, named: false })
    expect(tankFluidClaim(line, byName())).toEqual({ name: 'nitrogen', pressure: 101325, named: true })
    expect(tankFluidClaim('// nitrogen at 300000 Pa', { vof: {} })).toBeNull()
  })

  it('a refusal in Korean has the pressure in bar and the range the user may choose from', () => {
    const low = tankFluidWords('ofgpu-ultrafast: 400000 Pa: no liquid below the triple point; the range of carbonDioxide is 216.592000 to 273.715380 K, 517964.460000 to 3537589.000000 Pa\r\n')
    expect(low.ko).toBe('이산화탄소 4 bar: 이렇게 낮으면 액체가 없습니다(삼중점 아래). 쓸 수 있는 절대압력은 5.18~35.3 bar입니다')
    expect(low.en).toBe('400000 Pa: no liquid below the triple point; the range of carbonDioxide is 216.592000 to 273.715380 K, 517964.460000 to 3537589.000000 Pa (5.18 to 35.3 bar)')
    expect(tankFluidWords('9000000000 Pa: above 0.9 of the critical temperature, or not a number; the range of nitrogen is 63.151000 to 113.572800 K, 12519.781848 to 1792757.705133 Pa').ko).toMatch(/^질소 90000 bar: 임계온도의 0\.9배보다 .* 0\.126~17\.9 bar입니다$/)
    expect(tankFluidWords('something new')).toEqual({ ko: 'something new', en: 'something new' })
  })

  it('bar and Pa go to and fro, and the range in bar lies inside the one in Pa', () => {
    for (const bar of [1.01325, 5.18, 7, 0.3, 12.345]) expect(barOf(paOf(bar))).toBe(bar)
    expect(barRange([517964.46, 3537589])).toEqual([5.18, 35.3])
    const [a, b] = barRange([12519.78, 1792757.7])
    expect(paOf(a)).toBeGreaterThanOrEqual(12519.78)
    expect(paOf(b)).toBeLessThanOrEqual(1792757.7)
  })

  it('the faults that need no table', () => {
    const at = (vof: Record<string, unknown>) => namedFluidFault({ vof })?.pointer ?? null
    expect(at({})).toBeNull()
    for (const name of TANK_CRYOGENS) expect(at({ fluid: name, pressure: 1 })).toBeNull()
    expect([at({ pressure: 1 }), at({ fluid: 5, pressure: 1 }), at({ fluid: 'LN2', pressure: 1 }), at({ fluid: 'nitrogen' }), at({ fluid: 'nitrogen', pressure: '1' })]).toEqual(['/vof/pressure', '/vof/fluid', '/vof/fluid', '/vof/pressure', '/vof/pressure'])
  })
})
