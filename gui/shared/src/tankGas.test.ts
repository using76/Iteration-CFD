// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-05: a tank closed at a pressure of its own, its vent, buoyancy, and the boil-off with its words.
import { describe, expect, it } from 'vitest'
import { newTankCase, newTankForm, readTankForm, tankAccurateBar, tankChecksFine, tankEdits, tankNamedBar, tankNotes, tankRunWords, tankStatesName, tankSummary, withTankClosed, withTankEvaporation, withTankFluid, withTankSaturated, withTankShape, type TankEdit, type TankForm } from './tank'
import { TANK_GENTLE_PRESSURE, tankBoilOff, tankGasFaults, tankGentlyShaken } from './tankGas'
import type { TankSaturated } from './tankFluid'

const N2: TankSaturated = { TSat: 77.354995, latentHeat: 199176.051, liquid: { cp: 2041.49296, kappa: 0.144772669, mu: 0.000160661427, rho: 806.084424 }, molarMass: 0.02801348, name: 'nitrogen', pressure: 101325, sigma: 0.00891636531, vapour: { cp: 1123.92614, kappa: 0.00718755094, mu: 5.44401239e-6, rho: 4.61213717 } }
const N2_3: TankSaturated = { TSat: 87.9072631, latentHeat: 183961.86, liquid: { cp: 2117.58557, kappa: 0.123929018, mu: 0.000110029794, rho: 755.711696 }, molarMass: 0.02801348, name: 'nitrogen', pressure: 300000, sigma: 0.00656557023, vapour: { cp: 1233.53355, kappa: 0.00855527138, mu: 6.30085462e-6, rho: 12.6702524 } }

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
const errors = (f: TankForm) => tankNotes(f).filter((n) => n.level === 'error').map((n) => n.code)
const f = withTankSaturated(newTankForm(), N2)

describe('closing a tank', () => {
  it('shuts the top, switches evaporation on, and opens without a trace', () => {
    const c = withTankClosed(withTankEvaporation({ ...f, top: 'open' }, false), true)
    expect(c).toMatchObject({ top: 'closed', closed: { pressure: null, vent: null } })
    expect(c.evaporation).not.toBeNull()
    expect(errors(c)).toEqual([])
    expect(withTankClosed(c, false).closed).toBeNull()
    expect(withTankEvaporation({ ...c, buoyancy: true, beta: 1e-3 }, false)).toMatchObject({ closed: null, buoyancy: false, beta: null })
    expect(withTankFluid(c, 'water')).toMatchObject({ closed: null, buoyancy: false })
  })

  it('a table fluid goes by its name into a closed or buoyant tank: the numbers have no beta and no other pressure', () => {
    const c: TankForm = { ...withTankClosed(f, true), closed: { pressure: null, vent: 150000 }, buoyancy: true }
    expect(tankStatesName(c)).toBe(true)
    const doc = parse(newTankCase(c))
    expect(doc.vof).toMatchObject({ fluid: 'nitrogen', pressure: 101325, gasSpace: { vent: { setPressure: 150000 } }, buoyancy: true, phaseChange: { model: 'InterfaceHeat', layer: 'age' } })
    for (const k of ['phases', 'sigma']) expect(doc.vof[k]).toBeUndefined()
    expect(doc.vof.phaseChange).not.toHaveProperty('TSat')
    const back = read(doc, N2)
    expect(back).toMatchObject({ closed: { pressure: null, vent: 150000 }, buoyancy: true, beta: null, fluid: { named: true } })
    expect(tankEdits(doc, back, N2)).toEqual([])
    expect(tankNamedBar(back)).toBe(false)
    // Without a vent, and with its own beta.
    expect(parse(newTankCase(withTankClosed(f, true))).vof.gasSpace).toEqual({})
    expect(parse(newTankCase({ ...c, beta: 4e-3 })).vof.phases).toEqual([{ beta: 4e-3 }, {}])
  })

  it('numbers of its own state the pressure and beta themselves', () => {
    const own = withTankClosed({ ...withTankFluid(newTankForm(), 'LH2') }, true)
    expect(own.closed?.pressure).toBe(101325)
    expect(errors(own)).toEqual([])
    expect(errors({ ...own, closed: { pressure: null, vent: null } })).toEqual(['gasPressure'])
    expect(errors({ ...own, buoyancy: true })).toEqual(['beta'])
    const doc = parse(newTankCase({ ...own, buoyancy: true, beta: 0.017, closed: { pressure: 101325, vent: 120000 } }))
    expect(doc.vof).toMatchObject({ gasSpace: { pressure: 101325, vent: { setPressure: 120000 } }, buoyancy: true })
    expect(doc.vof.fluid).toBeUndefined()
    expect(doc.vof.phases![0].beta).toBe(0.017)
    expect(read(doc)).toMatchObject({ beta: 0.017, buoyancy: true, closed: { pressure: 101325, vent: 120000 } })
  })

  it('an existing case with numbers is closed, given a vent, and opened again; keys the form does not know stay', () => {
    const doc = parse(newTankCase(f))
    const shut = apply(doc, tankEdits(doc, { ...withTankClosed(read(doc, N2), true), buoyancy: true }, N2))
    expect(shut.vof).toMatchObject({ fluid: 'nitrogen', pressure: 101325, gasSpace: {}, buoyancy: true })
    expect(shut.vof.phases).toBeUndefined()
    const g = read(shut, N2)
    const noted = structuredClone(shut)
    noted.vof.gasSpace = { vent: { setPressure: 150000, mode: 'hold', note: 'x' } }
    const h = read(noted, N2)
    expect(tankEdits(noted, h, N2)).toEqual([])
    expect(tankEdits(noted, { ...h, closed: { pressure: null, vent: 160000 } }, N2)).toEqual([{ path: ['vof', 'gasSpace', 'vent', 'setPressure'], value: 160000 }])
    // Without the vent nothing of the vent is left, which the program would refuse.
    expect(apply(noted, tankEdits(noted, { ...h, closed: { pressure: null, vent: null } }, N2)).vof.gasSpace).toEqual({})
    const open = apply(shut, tankEdits(shut, { ...withTankClosed(g, false), buoyancy: false }, N2))
    expect('gasSpace' in open.vof || 'buoyancy' in open.vof).toBe(false)
  })

  it('a closed case written in numbers keeps them, whatever else changes', () => {
    const base = parse(newTankCase(withTankClosed(withTankFluid(newTankForm(), 'LH2'), true)))
    const r = read(base)
    expect(tankEdits(base, { ...r, endTime: 3 })).toEqual([{ path: ['run', 'endTime'], value: 3 }])
  })

  it('another pressure of the table is the pressure a closed tank starts at', () => {
    expect(withTankSaturated({ ...withTankClosed(f, true), closed: { pressure: 5, vent: 400000 } }, N2_3)).toMatchObject({ fluid: { pressure: 300000 }, closed: { pressure: null, vent: 400000 } })
  })
})

describe('what the form says of it', () => {
  it('the wrong: an open top, no evaporation, a vent under the start, a number the table must give', () => {
    const c = withTankClosed(f, true)
    expect(errors({ ...c, top: 'open' })).toEqual(['closedOpen'])
    expect(errors({ ...c, evaporation: null })).toContain('gasHeat')
    expect(errors({ ...c, closed: { pressure: null, vent: 1e5 } })).toEqual(['ventLow'])
    expect(errors({ ...c, fluid: { ...c.fluid!, named: true }, gas: { ...c.gas, rho: 5 } })).toEqual(['closedOwn'])
  })

  it('GUI-24: "Accurate" runs it too, and the check still compares it with itself on finer cells', () => {
    const c = withTankClosed(f, true)
    const warm = { ...f, buoyancy: true }
    expect([tankAccurateBar(c), tankAccurateBar(warm), tankAccurateBar({ ...c, buoyancy: true })]).toEqual([null, null, null])
    expect([c, warm, { ...f, top: 'open' as const }].map(tankChecksFine)).toEqual([true, true, false])
    const note = tankNotes(c).find((n) => n.code === 'closed')!
    expect(note.ko).toMatch(/"빠르게"와 "정확하게"가 모두.*다른 프로그램의 확인이 아닙니다.*직접/)
    expect(note.en).toMatch(/Both "Fast" and "Accurate".*not a second opinion.*yourself/)
    expect(tankNotes(warm).map((n) => n.code)).toEqual(expect.arrayContaining(['buoyancy', 'buoyancyWall']))
    const s = tankSummary({ ...c, closed: { pressure: null, vent: 150000 } })
    expect(s).toMatchObject({ gasPressure: { closed: true, start_bar: 1.01325, vent_bar: 1.5 }, onlyFastSolver: null, checkedAgainst: 'the fast solver on finer cells' })
    expect((s.estimatedWallTime_s as { accurate: unknown }).accurate).not.toBeNull()
    expect(tankSummary(f)).toMatchObject({ checkedAgainst: 'ofgpu-vof' })
    // What makes it a tank of the fast program besides still does.
    expect(tankAccurateBar({ ...c, wall: { kind: 'outside', h: 0.1, TInf: 300 } })).toBe('walls')
    expect(tankAccurateBar({ ...c, wall: { kind: 'flux', q: 5 } })).toBeNull()
    expect(tankAccurateBar(withTankShape(c, { shape: 'sphere' }))).toBe('shape')
    expect(tankAccurateBar({ ...f, top: 'closed' })).toBe('sealed')
  })

  it('GUI-24: with an ofgpu-vof that does not know the keys it is as before', () => {
    const c = withTankClosed(f, true)
    const warm = { ...f, buoyancy: true }
    expect([tankAccurateBar(c, false), tankAccurateBar(warm, false), tankAccurateBar(f, false)]).toEqual(['closed', 'buoyancy', null])
    expect([tankSummary(c, [], null, false), tankSummary(warm, [], null, false)].map((s) => s.onlyFastSolver)).toEqual(['closed', 'buoyancy'])
    expect((tankSummary(c, [], null, false).estimatedWallTime_s as { accurate: unknown }).accurate).toBeNull()
    const note = (g: TankForm, code: string) => tankNotes(g, [], null, { names: true, gas: false }).find((n) => n.code === code)!
    expect(note(c, 'closed').ko).toMatch(/이 컴퓨터의 ofgpu-vof.*옛 판/)
    expect(note(c, 'closed').en).toMatch(/ofgpu-vof on this computer is an older one.*build it anew.*not a second opinion/i)
    expect(note(warm, 'buoyancy').en).toMatch(/older one/)
    // What the accurate one alone needs is not asked of it.
    expect(tankNotes({ ...c, level: 0.51 }, [], null, { names: true, gas: false }).map((n) => n.code)).not.toContain('levelCells')
    expect(tankNotes({ ...c, level: 0.51 }).map((n) => n.code)).toContain('levelCells')
  })

  it('GUI-24: no program runs a closed tank whose surface has no layer of its own', () => {
    const c = withTankClosed(f, true)
    expect(errors({ ...c, evaporation: { ...c.evaporation!, layer: 'none' } })).toEqual(['closedLayer'])
    expect(errors({ ...f, buoyancy: true, evaporation: { ...f.evaporation!, layer: 'none' } })).toEqual([])
  })

  it('GUI-24: a file that does not say how the surface has its layer: as both programs take it in a closed tank, as ofgpu-vof in a buoyant one', () => {
    const without = (g: TankForm) => { const doc = parse(newTankCase(g)); delete doc.vof.phaseChange!.layer; return doc }
    const shut = without(withTankClosed(f, true))
    expect(read(shut, N2).evaporation!.layer).toBe('age')
    // Nothing to write: "age" is the default of both.
    expect(tankEdits(shut, { ...read(shut, N2), endTime: 7 }, N2)).toEqual([{ path: ['run', 'endTime'], value: 7 }])
    expect(read(without({ ...f, buoyancy: true }), N2).evaporation!.layer).toBe('none')
  })

  it('GUI-24: heat stated through the walls of a tank that is not closed is nothing to the accurate program, and said', () => {
    const q = (g: TankForm, v: number) => tankNotes({ ...g, wall: { kind: 'flux', q: v } }).filter((n) => n.code === 'fluxNotAccurate').length
    expect([q(f, 50), q({ ...f, buoyancy: true }, 50), q(f, 0), q(withTankClosed(f, true), 50), q({ ...f, evaporation: null }, 50)]).toEqual([1, 1, 0, 0, 0])
  })
})

describe('GUI-15: the pressure of a shut tank shaken gently', () => {
  const at = (columns: string[], ...rows: number[][]) => tankGentlyShaken({ columns, rows, total: rows.length })
  const SHUT = ['t', 'ty', 'breakingLoss', 'p0']
  it('is for a shut tank that moved and was whole for most of its time', () => {
    expect(at(SHUT, [0, 0, 0, 1e5], [1, 0.1, 0, 1e5], [10, 0, 0, 9e4])).toBe(true)
    // Broken for 4 s of 10, then for 6; the row says it of the time since the row before.
    expect(at(SHUT, [0, 0, 0, 1e5], [6, 0.1, 0, 1e5], [10, 0, 2, 9e4])).toBe(true)
    expect(at(SHUT, [0, 0, 0, 1e5], [4, 0.1, 0, 1e5], [10, 0, 2, 9e4])).toBe(false)
    // Standing still, its pressure held, or no longer than its start.
    expect(at(SHUT, [0, 0, 0, 1e5], [10, 0, 0, 1.1e5])).toBe(false)
    expect(at(['t', 'ty', 'breakingLoss'], [0, 0, 0], [10, 0.1, 0])).toBe(false)
    expect(at(SHUT, [0, 0.1, 0, 1e5])).toBe(false)
  })
  it('is said with the two numbers of the test and what happens when shaken hard', () => {
    for (const words of Object.values(TANK_GENTLE_PRESSURE)) for (const w of ['869', '8 %', '29 %', '15']) expect(words).toContain(w)
  })
})

describe('the boil-off a day', () => {
  const run = (columns: string[], end: number[], over: object = {}) => ({ history: { columns, rows: [columns.map(() => 0), end] }, reached: 10, liquidMass: 400, broke: false, ...over })
  it('counts the vented gas of a closed tank and the evaporated mass of a held one', () => {
    expect(tankBoilOff(run(['t', 'evaporatedMass', 'p0', 'ventedMass'], [10, 0.5, 2e5, 0.2]))).toMatchObject({ of: 'vented', kg: 0.2, perDay: expect.closeTo(432, 6), seconds: 10 })
    expect(tankBoilOff(run(['t', 'evaporatedMass'], [10, 0.5]))).toMatchObject({ of: 'evaporated', perDay: expect.closeTo(1080, 6) })
    expect(tankBoilOff(run(['t', 'evaporatedMass', 'p0', 'ventedMass'], [10, 0.5, 2e5, 0]))).toBeNull()
    expect(tankBoilOff(run(['t', 'evaporatedMass'], [10, 0.5], { liquidMass: null }))).toBeNull()
  })
  it('never comes without the length of the run, what it holds for, and what it is not', () => {
    const q = tankBoilOff(run(['t', 'evaporatedMass'], [10, 0.5]))!.caveat
    expect(q.ko).toMatch(/10초.*이 움직임과 이만큼 지난 온도층에만.*BOR\)이 아닙니다/)
    expect(q.en).toMatch(/10 s.*this motion and this age of the warm layer alone.*not a ship's daily/)
    expect(q.en).not.toContain('cells')
    expect(tankBoilOff(run(['t', 'evaporatedMass'], [10, 0.5], { broke: true }))!.caveat.en).toContain('depends strongly on the cells and the time step')
  })
})

it('a vent above the table, as the program says it', () => {
  const fault = tankGasFaults({ vof: { phaseChange: {}, gasSpace: { vent: { setPressure: 3e6 } } } }, { name: 'nitrogen', pressure: 101325, highest: 1792758 }, false)
  expect(fault).toEqual([{ pointer: '/vof/gasSpace/vent/setPressure', message: '3000000 Pa; the tables of the gas end at 1792758 Pa, 0.9 of the critical temperature of nitrogen' }])
})

it("the program's own lines on the vent and the boil-off are kept with a run", () => {
  const log = ['step 1', 'boil-off: 1.4e-1 kg vented at 103000.0 Pa in a run of 1 s, 1511.752 % of the liquid a day; it holds for this motion and this age of the layer alone', 'vent: shut all the time, the pressure did not pass 150000 Pa', '  the surface did not break']
  expect(tankRunWords(log)).toEqual({ said: log.slice(1).map((l) => l.trim()), broke: false })
})
