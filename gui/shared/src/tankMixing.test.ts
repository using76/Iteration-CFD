// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-16 1 to 3: what waves that do not break mix into the surface's layer, and the evaporated mass with it and without.
import { describe, expect, it } from 'vitest'
import {
  newTankCase, newTankForm, parseTankHistory, parseTankMap, readTankForm, TANK_GENTLE_PRESSURE, TANK_GENTLE_PRESSURE_MIXED, tankAccurateBar, tankBoilOff, tankEdits, tankGentleWords, tankMapFigures, tankMapFigureWords,
  tankMixed, tankMixingBar, tankMixingFaults, tankMixingKeys, tankMixingWithheld, tankMixingWords, tankNotes, tankOtherWay, tankOtherWayKey, tankOtherWayPath, tankRange, tankStillKey, tankWay, withoutMixing, withTankEvaporation, withTankMixing,
} from './index'

type Doc = { physics: { gravity: number[] }; vof: Record<string, unknown> & { phases: Array<Record<string, unknown>>; phaseChange: Record<string, unknown> } }
const parse = (text: string) => JSON.parse(text.replace(/^\s*\/\/.*$/gm, '')) as Doc
const f = withTankEvaporation(newTankForm(), true)
const doc = (change: Record<string, unknown> = {}) => {
  const d = parse(newTankCase(f))
  Object.assign(d.vof.phaseChange, change)
  return d
}

describe('the key', () => {
  it('is refused where the program refuses it, in its words', () => {
    const why = (d: unknown) => tankMixingFaults(d).map((e) => `${e.pointer.slice(1).replaceAll('/', '.')}: ${e.message}`)
    expect([why(doc()), why(doc({ mixing: 'none' })), why(doc({ mixing: 'waves' })), why(doc({ mixing: 'waves', renewal: 'breaking' }))]).toEqual([[], [], [], []])
    expect(why(doc({ mixing: 'swell' }))).toEqual(['vof.phaseChange.mixing: "swell"; ofgpu-ultrafast knows "waves" and "none"'])
    expect(why(doc({ mixing: true }))).toEqual(['vof.phaseChange.mixing: invalid type: boolean `true`, expected a string'])
    const law = ['vof.phaseChange.mixing: "waves" is the law of a surface that does not break and needs "renewal": "breaking" for the one that does, which needs gravity and a viscosity of the liquid']
    expect(why(doc({ mixing: 'waves', renewal: 'none' }))).toEqual(law)
    const [still, thin] = [doc({ mixing: 'waves' }), doc({ mixing: 'waves' })]
    still.physics.gravity = [0, 0, 0]
    thin.vof.phases[0].mu = 0
    expect([why(still), why(thin)]).toEqual([law, law])
    // A fluid by name brings its viscosity.
    delete thin.vof.phases[0].mu
    Object.assign(thin.vof, { fluid: 'nitrogen', pressure: 101325 })
    expect(why(thin)).toEqual([])
  })
  it("is of the one model, and is taken out for a reader that does not know it", () => {
    expect(tankMixingKeys(doc({ mixing: 'none' }))).toEqual(['/vof/phaseChange/mixing'])
    expect([tankMixingKeys(doc()), tankMixingKeys(doc({ model: 'Lee', mixing: 'waves' })), tankMixingKeys(null)]).toEqual([[], [], []])
    expect(withoutMixing(doc({ mixing: 'waves' }))).toEqual(doc())
  })
})

describe('the form', () => {
  it('writes it, reads it back and takes it out again; the other program needs it gone', () => {
    const on = withTankMixing(f, true)
    const d = parse(newTankCase(on))
    expect(d.vof.phaseChange.mixing).toBe('waves')
    expect(parse(newTankCase(f)).vof.phaseChange).not.toHaveProperty('mixing')
    const r = readTankForm(d, null)
    if (!r.ok) throw new Error(r.reason)
    expect([r.form.evaporation!.mixing, tankEdits(d, r.form)]).toEqual([true, []])
    expect(tankEdits(d, withTankMixing(r.form, false))).toEqual([{ path: ['vof', 'phaseChange', 'mixing'], value: undefined }])
    expect(tankNotes(on).find((n) => n.code === 'mixing')?.en).toMatch(/small tanks.*not been tested.*ship/)
    // The check can still hold the motion of the two programs together.
    expect(tankAccurateBar({ ...on, top: 'open' })).toBeNull()
  })
  it('a stated "none" stays; another word is not shown as off', () => {
    const d = doc({ mixing: 'none' })
    const r = readTankForm(d, null)
    if (!r.ok) throw new Error(r.reason)
    expect([r.form.evaporation!.mixing, tankEdits(d, r.form)]).toEqual([false, []])
    expect(readTankForm(doc({ mixing: 'swell' }), null)).toMatchObject({ ok: false })
  })
  it('says why it cannot be on, and goes off with what it needs', () => {
    const e = f.evaporation!
    expect([tankMixingBar(f), tankMixingBar({ ...f, evaporation: null }), tankMixingBar({ ...f, evaporation: { ...e, renewal: 'none' } }), tankMixingBar({ ...f, evaporation: { ...e, layer: 'none' } })]).toEqual([null, 'evaporation', 'renewal', 'layer'])
    expect(tankNotes({ ...f, evaporation: { ...e, mixing: true, renewal: 'none' } }).filter((n) => n.level === 'error').map((n) => n.code)).toEqual(['mixingRenewal'])
  })
})

const CSV = (rows: Array<[number, number, number]>) => parseTankHistory(['t,evaporatedMass,layerMixing', ...rows.map((r) => r.join()), ''].join('\n'))
describe('what a run says of it', () => {
  it('the mean of time and the most, as the program prints them', () => {
    expect(tankMixed(CSV([[0, 0, 1], [1, 0.1, 1], [3, 0.2, 4], [4, 0.3, 2]]))).toEqual({ mean: 2.75, most: 4 })
    expect(tankMixed(parseTankHistory('t,evaporatedMass\n0,0\n1,0.1'))).toBeNull()
    expect(tankMixingWords({ mean: 2.754, most: 4.02 })).toEqual({ ko: expect.stringMatching(/평균 2\.75배.*4\.02배/), en: expect.stringMatching(/2\.75 times.*mean.*4\.02 times/) })
    expect(tankMixingWords({ mean: 1, most: 1 }).en).toMatch(/nothing/)
  })
  it('the words beside a shut tank follow the run', () => {
    expect([tankGentleWords(false), tankGentleWords(true)]).toEqual([TANK_GENTLE_PRESSURE, TANK_GENTLE_PRESSURE_MIXED])
    for (const [l, off, name] of [['ko', '예측으로 쓰지', '파도가 섞는'], ['en', 'as a prediction', 'mix']] as const) {
      expect(TANK_GENTLE_PRESSURE[l]).toContain(name)
      for (const s of ['8 %', '29 %', '869', off]) expect(TANK_GENTLE_PRESSURE[l]).toContain(s)
      for (const s of ['70', '23', '11 %', '65', '29', '21', '869', off]) expect(TANK_GENTLE_PRESSURE_MIXED[l]).toContain(s)
      expect(TANK_GENTLE_PRESSURE_MIXED[l]).not.toContain('8 %만')
      // GUI-18: the one gentle experiment the law was not made from.
      for (const s of ['10.1 %', '1.4', '2.8 %', '2.1', '4.2 %']) expect(TANK_GENTLE_PRESSURE_MIXED[l]).toContain(s)
    }
  })
  it('a report that leaves the mass out because of it is told from one that leaves it out for the breaking law', () => {
    expect(tankMixingWithheld('# x\n\n- **The evaporated mass is not judged: the models differ.** The fast run has a law (`mixing`), which')).toBe(true)
    expect(tankMixingWithheld('- **증발량은 판정하지 않습니다. 두 솔버의 모형이 다릅니다.** 식(`mixing`)이 켜져 있고')).toBe(true)
    expect(tankMixingWithheld('**The evaporated mass is not judged: the models differ.** The accurate run has no `renewal`.\n\n`mixing` is off')).toBe(false)
  })
  it('a map has it as a figure and not as a value that was varied', () => {
    const t = parseTankMap('run,roll.amplitude,trust,warnings,evaporatedMass,layerMixing,error,program\n0,1,yes,,0.2,3.5,,x\n1,2,yes,,0.3,,,x\n')!
    expect([t.axes, t.rows[0].values, t.rows[0].figures.layerMixing, t.rows[1].figures.layerMixing]).toEqual([['roll.amplitude'], [1], 3.5, undefined])
    expect(tankMapFigures(t)).toContain('layerMixing')
    expect(tankMapFigureWords('layerMixing', 'ko').name).toMatch(/파도가 섞은/)
  })
})

describe('the two ways', () => {
  it('the twin is the case with the switch the other way round', () => {
    const on = doc({ mixing: 'waves' })
    expect([tankOtherWay(doc()), tankOtherWay(doc({ mixing: 'none' })), tankOtherWay(on)]).toEqual(['waves', 'waves', 'none'])
    expect([tankOtherWay(doc({ renewal: 'none' })), tankOtherWay(doc({ layer: 'none' })), tankOtherWay({ vof: {} })]).toEqual([null, null, null])
    expect(tankOtherWayPath('cases/a.jsonc')).toBe('cases/a_mixing/otherWay.jsonc')
    expect(tankOtherWayKey(on)).toBe(tankOtherWayKey(doc()))
    expect(tankOtherWayKey(on)).toBe(tankOtherWayKey({ ...doc({ mixing: 'none' }), name: 'x' }))
    const rolls = doc()
    delete rolls.vof.motion
    expect(tankOtherWayKey(rolls)).not.toBe(tankOtherWayKey(doc()))
    expect(tankStillKey(rolls)).toBe(tankStillKey(doc()))
  })
  const way = (mass: number, over: { vented?: number; mix?: number } = {}) => {
    const history = parseTankHistory(`t,evaporatedMass${over.vented === undefined ? '' : ',p0,ventedMass'}\n0,0${over.vented === undefined ? '' : ',1e5,0'}\n10,${mass}${over.vented === undefined ? '' : `,1.2e5,${over.vented}`}\n`)
    return tankWay({ history, reached: 10, liquidMass: 400, broke: false })!
  }
  it('mass, rate and boil-off from the least to the most, whichever run had it', () => {
    const r = tankRange(way(0.2), way(0.5))
    expect(r).toMatchObject({ same: false, mass: [0.2, 0.5], perHour: [expect.closeTo(72, 9), expect.closeTo(180, 9)], perDay: [expect.closeTo(432, 6), expect.closeTo(1080, 6)] })
    expect(tankRange(way(0.5), way(0.2))).toEqual(r)
    expect(r.line.ko).toMatch(/0\.2에서 0\.5 kg/)
    expect(r.line.en).toMatch(/from 0\.2 to 0\.5 kg/)
    expect(r.why.ko).toMatch(/잰.*배/)
    expect(r.why.en).toMatch(/measured/)
    // GUI-18: nobody may read it as the truth lying between them.
    expect(r.noBounds).toEqual({ ko: '이 두 값은 한계가 아닙니다. 실제 값은 둘보다 클 수 있습니다.', en: 'The two are no bounds: the true value can be larger than both.' })
    for (const l of ['ko', 'en'] as const) expect(r.why[l]).toMatch(/10\.1 %.*1\.4.*2\.8 %.*2\.1.*4\.2 %/)
  })
  it('within 5 % it does not matter', () => {
    for (const [a, b, same] of [[1, 1.04, true], [1.04, 1, true], [1, 1.06, false], [-0.2, -0.192, true], [-0.1, 0.1, false], [0, 0, true]] as const) expect([a, b, tankRange(way(a), way(b)).same]).toEqual([a, b, same])
    expect(tankRange(way(1), way(1.02)).line.en).toMatch(/this law does not matter here.*does not say that the figure is right/)
    expect(tankRange(way(1), way(1.02)).line.ko).toMatch(/이 식은.*상관없습니다.*맞다는 뜻은 아닙니다/)
    // The vent of one of them opened: that is a difference whatever evaporated.
    const vent = tankRange(way(1, { vented: 0 }), way(1.01, { vented: 0.1 }))
    expect(vent).toMatchObject({ same: false, perDay: [0, expect.closeTo(216, 6)], of: 'vented' })
    expect(tankRange(way(1, { vented: 0 }), way(1.01, { vented: 0 })).perDay).toBeNull()
  })
  it('is of the same figures as the page itself', () => {
    const history = parseTankHistory('t,evaporatedMass\n0,0\n10,0.5\n')
    expect(way(0.5).perDay).toBe(tankBoilOff({ history, reached: 10, liquidMass: 400, broke: false })!.perDay)
  })
})
