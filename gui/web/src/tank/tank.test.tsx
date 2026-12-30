// The tank tab (GUI-02): the form says what a tank is before it says what a solver needs, the plots draw
// the numbers of the table, and a result carries its state and the program's own warnings.
import { TANK_GENTLE_PRESSURE, TANK_GENTLE_PRESSURE_ACCURATE, TANK_GENTLE_PRESSURE_MIXED, TANK_MIXING_WITHHELD, TANK_OLDER, tankNotes, tankRange, type TankWay, type TankWays, withTankMixing, newTankForm, parseTankHistory, tankBoilOff, tankVolume, ViewerCommandSchema, withTankBoiling, withTankClosed, withTankEvaporation, withTankFluid, withTankSaturated, withTankShape, type TankForm, type TankSaturated, type TankResult, type TankStill, tankTimesStill, type TankResultsReply } from '@cfd/shared'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { tx, type UiKey } from '../i18n/extra'
import type { Translate } from '../app/hooks'
import { TankDrawing } from './TankDrawing'
import { estimateText, TankFormView, wallTime, type TankFluids } from './TankFormView'
import { range, strokes, tickLabels, ticks } from './TankPlot'
import { evaporation, plotLines, TankResultsView, TankVerifyView } from './TankResultsView'
import { keepsTank, tankViewCommands } from './tankView'
import { tankAccurateBlocked, tankRunArgs, tankRunBuild, tankRunGraph } from './tankRun'

const ko = ((k: UiKey, p?: Record<string, string | number>) => tx('ko', k, p)) as Translate
const en = ((k: UiKey, p?: Record<string, string | number>) => tx('en', k, p)) as Translate
const text = (html: string) => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ')

const CSV = [
  't,tx,ty,tz,rx,ry,rz,geffx,geffy,geffz,liquidVolume,cx,cy,cz,interfaceArea,liquidMassRate,evaporatedMass,liquidHeat,vapourHeat,interfaceAreaLinks,meanHTC,borPerDay',
  '0,0,0,0,0,0,0,0,0,-9.81,0.5,0.5,0.25,0.125,1,0,0,0,0,1,0,0',
  '0.5,0,0,0,0,0,0,0,0,-9.81,0.5,0.5,0.2512345,0.1262,1.0123456,-0.001234567,0.00031,0,0,1,0,2.5',
  '1,0,0,0,0,0,0,0,0,-9.81,0.5,0.5,0.2498765,0.1259,1.0234567,-0.00234567,0.00125,0,0,1,0,4.75',
  '',
].join('\n')
const h = parseTankHistory(CSV)!
const result = (c: Partial<TankResult> = {}): TankResult => ({
  kind: 'fast', dir: 'cases/a_ultrafast', nearBreaking: false, source: 'cases/a_ultrafast/tankHistory.csv', history: { ...h, total: h.rows.length } as TankResult['history'], reached: 1, endTime: 1, state: 'whole', runId: null, stale: false, said: [], broke: false, liquidMass: 400, viewer: null, boilOff: null, walls: null, loads: null, pressures: null, made: { numerics: 13, older: false }, gentle: false, mixing: null, ...c,
})
const withBoilOff = (c: Partial<TankResult> = {}): TankResult => {
  const r = result(c)
  return { ...r, boilOff: tankBoilOff(r) }
}
const reply = (results: TankResult[], c: Partial<TankResultsReply> = {}): TankResultsReply => ({ path: 'cases/a.jsonc', axes: [0, 1, 2], flat: false, liquid: 'water', shaped: false, plates: [], ownPeriod: null, results, verify: null, still: null, ways: null, ...c })
const show = (data: TankResultsReply, t = ko, other: TankResultsReply | null = null) => renderToStaticMarkup(<TankResultsView data={data} other={other} t={t} onOpenFile={() => {}} onView={() => {}} />)

describe('the tank form', () => {
  const form = newTankForm()
  const render = (f: TankForm, t = ko, isNew = true) => renderToStaticMarkup(<TankFormView form={f} isNew={isNew} t={t} onChange={() => {}} />)

  it('leaves the solver words to "자세히"', () => {
    for (const f of [form, withTankEvaporation(form, true)]) {
      const html = render(f)
      const front = text(html.slice(0, html.indexOf('data-testid="tank-details"')))
      for (const word of ['표면장력', '위상', '점도', '열전도도', '온도층', 'renewal', 'alpha', 'sigma']) expect(front).not.toContain(word)
      expect(text(html)).toContain('표면장력')
    }
  })

  it('the gas: held or closed, a vent in bar, buoyancy and its number, in both languages', () => {
    const closed = withTankClosed(form, true)
    const own = { ...withTankFluid(form, 'LH2'), evaporation: withTankEvaporation(withTankFluid(form, 'LH2'), true).evaporation }
    expect(render(form)).toContain('data-testid="tank-gas"')
    expect(render(form)).not.toContain('data-testid="tank-vent"')
    const html = render({ ...closed, closed: { ...closed.closed!, vent: 150000 }, buoyancy: true })
    expect(html).toMatch(/data-testid="tank-vent"[^>]*value="1.5"/)
    expect(html).toMatch(/data-testid="tank-gas-start"[^>]*value="1.01325"/)
    expect(html).toContain('data-testid="tank-beta"')
    expect(text(html)).toContain('빠른 계산만 풉니다')
    expect(text(render({ ...withTankClosed(own, true), buoyancy: true }, en))).not.toMatch(/[가-힣]|tank\.[a-z]/)
  })

  it('GUI-06: heat from outside: the coefficient and the temperature, what they are, two sums that are not kept, the warnings, in both languages', () => {
    const hot = withTankEvaporation(withTankFluid(form, 'LH2'), true)
    const f: TankForm = { ...hot, wall: { kind: 'outside', h: 0.05, TInf: 300, own: { capacity: 1200, start: null } } }
    const html = render(f)
    expect(html).toMatch(/data-testid="tank-wallU"[^>]*value="0.05"/)
    expect(html).toMatch(/data-testid="tank-outsideT"[^>]*value="300"/)
    expect(html).toMatch(/data-testid="tank-wallOwn"[^>]*value="1200"/)
    for (const id of ['tank-work-u-0', 'tank-work-own-2', 'tank-wallStart', 'tank-wallLayer']) expect(html).toContain(`data-testid="${id}"`)
    expect(text(html)).toContain('바깥이 1 K 더 따뜻할 때')
    expect(text(html)).toContain('26.85 °C')
    expect(text(render(f, en))).not.toMatch(/[가-힣]|tank\.[a-z]/)
    for (const [wall, ids] of [[{ kind: 'insulated' }, ['tank-wallOwn']], [{ kind: 'temperature', T: 25, layer: 'age' }, ['tank-wallLayer']]] as const) for (const id of ['tank-wallOwn', 'tank-wallLayer']) expect(render({ ...hot, wall }).includes(`data-testid="${id}"`), `${wall.kind} ${id}`).toBe((ids as readonly string[]).includes(id))
    expect(render(hot)).not.toContain('data-testid="tank-wallU"')
  })

  it('GUI-07: boiling at the walls: offered where the program takes it, the reason in one line elsewhere, its limit under the details, in both languages', () => {
    const table = { name: 'parahydrogen', pressure: 101325, TSat: 20.27, latentHeat: 4.46e5, sigma: 1.9e-3, molarMass: 2.016e-3, liquid: { rho: 70.8, mu: 1.3e-5, cp: 9729, kappa: 0.1 }, vapour: { rho: 1.34, mu: 1.08e-6, cp: 12028, kappa: 0.0167 } } as const
    const f: TankForm = { ...withTankSaturated(withTankEvaporation(form, true), table), wall: { kind: 'outside', h: 0.05, TInf: 300 } }
    const off = (html: string) => /<button[^>]*disabled=""[^>]*>계산함/.test(html.slice(html.indexOf('data-testid="tank-boiling"')))
    expect(off(render(f))).toBe(false)
    expect(render(f)).not.toContain('tank-bulkSuperheat')
    const none = render({ ...f, wall: { kind: 'insulated' } })
    expect([off(none), text(none).includes('열이 지나는 벽이 있어야 합니다')]).toEqual([true, true])
    const own = render({ ...f, sigma: 5e-3 })
    expect([off(own), text(own).includes('유체를 목록에서 고르고')]).toEqual([true, true])
    const on = withTankBoiling(f, true)
    const html = render(on)
    expect(html.indexOf('tank-bulkSuperheat')).toBeGreaterThan(html.indexOf('data-testid="tank-details"'))
    const said = (t = ko) => renderToStaticMarkup(<TankFormView form={on} isNew t={t} onChange={() => {}} boilingSet />)
    expect(text(said())).toContain('"계산함"으로 바꿨습니다'.replaceAll('"', '&quot;'))
    expect(html).not.toContain('tank-boiling-set')
    expect(text(said(en))).not.toMatch(/[가-힣]|tank\.[a-z]/)
  })

  it('C402: liquid colder than boiling reads as below it', () => {
    const f = withTankEvaporation(form, true)
    const at = (dT: number, t = ko) => text(render({ ...f, evaporation: { ...f.evaporation!, liquidT: f.evaporation!.boilingT + dT } }, t))
    expect(at(-0.0269)).toContain('끓는점보다 0.0269 K 낮음')
    expect(at(-0.0269, en)).toContain('0.0269 K below boiling')
    expect(at(1)).toContain('끓는점보다 1 K 높음')
  })

  it('says how much liquid is in it, from its shape', () => {
    const f = withTankShape(form, { shape: 'sphere', radius: 2 })
    const html = render(f)
    const kg = Number(/data-testid="tank-mass">([\d.e+]+) kg/.exec(html)![1])
    expect(kg / (tankVolume(f, f.level!) * f.liquid.rho)).toBeCloseTo(1, 3)
  })

  it('shows the own period beside the motion and says when they are near', () => {
    const own = (f: TankForm) => /class="tank-own([^"]*)"/.exec(render(f))![1]
    const shake = (period: number): TankForm => ({ ...form, motion: { pivot: [0, 0, 0], ramp: 0, table: null, sea: null, moves: { surge: [], sway: [{ amplitude: 0.1, period, phase: 0 }], heave: [], roll: [], pitch: [], yaw: [] } } })
    const natural = Number(/data-testid="tank-own-across">([\d.]+) s/.exec(render(form))![1])
    expect(own(shake(natural * 1.1))).toContain('near')
    expect(own(shake(natural * 1.6))).not.toContain('near')
  })

  it('says that the own period leaves out the vapour where it is heavy', () => {
    for (const [fluid, heavy] of [['LCO2', true], ['LH2', true], ['LN2', false], ['water', false]] as const) expect(render(withTankFluid(form, fluid)).includes('증기의 무게는 넣지 않았습니다')).toBe(heavy)
  })

  it('both languages, no key shown as it is', () => {
    for (const t of [ko, en]) expect(text(render(withTankEvaporation({ ...form, baffles: [{ normal: 'across', at: 0, min: null, max: null, holes: [] }] }, true), t))).not.toMatch(/tank\.[a-z]/)
    expect(text(render(withTankEvaporation(form, true), en))).not.toMatch(/[가-힣]/)
  })

  it('draws the liquid inside the wall, plates and two views; a slice has one', () => {
    const f: TankForm = { ...withTankShape(form, { shape: 'cylinder', axis: 'along' }), baffles: [{ normal: 'across', at: 0, min: null, max: null, holes: [] }] }
    const html = renderToStaticMarkup(<TankDrawing form={f} t={ko} />)
    expect(html.match(/<svg/g)).toHaveLength(2)
    expect(html.match(/tank-plate/g)).toHaveLength(1)
    expect(html).not.toContain('NaN')
    expect(renderToStaticMarkup(<TankDrawing form={{ ...form, flat: true }} t={ko} />).match(/<svg/g)).toHaveLength(1)
  })
})

describe('the fluid and its pressure (GUI-04)', () => {
  /** As `ofgpu-ultrafast fluid nitrogen 300000` printed it. */
  const N2: TankSaturated = { TSat: 87.9072631, latentHeat: 183961.86, liquid: { cp: 2117.58557, kappa: 0.123929018, mu: 0.000110029794, rho: 755.711696 }, molarMass: 0.02801348, name: 'nitrogen', pressure: 300000, sigma: 0.00656557023, vapour: { cp: 1233.53355, kappa: 0.00855527138, mu: 6.30085462e-6, rho: 12.6702524 } }
  const ranges = (['nitrogen', 'parahydrogen', 'normalHydrogen', 'carbonDioxide', 'methane', 'oxygen'] as const).map((name) => ({ name, pressure: name === 'carbonDioxide' ? ([517964.46, 3537589] as [number, number]) : ([12519.78, 1792757.7] as [number, number]), temperature: [60, 100] as [number, number] }))
  const table = (ask: TankFluids['ask'] = null): TankFluids => ({ ranges, ask, onAsk: () => {}, onDrop: () => {} })
  const card = (f: TankForm, fluids?: TankFluids, t = ko) => {
    const html = renderToStaticMarkup(<TankFormView form={f} isNew t={t} onChange={() => {}} fluids={fluids} />)
    return html.slice(html.indexOf('data-testid="tank-card-fill"'), html.indexOf('data-testid="tank-card-motion"'))
  }
  const listed = (html: string) => [...html.slice(html.indexOf('tank-fluid'), html.indexOf('</select>')).matchAll(/<option value="([^"]+)"/g)].map((m) => m[1])
  const f = withTankSaturated(newTankForm(), N2)

  it('six cryogens, water and own numbers, with the pressure and what it makes of the liquid', () => {
    const html = card(f, table())
    expect(listed(html)).toEqual(['nitrogen', 'parahydrogen', 'normalHydrogen', 'carbonDioxide', 'methane', 'oxygen', 'water', 'custom'])
    expect(html).toMatch(/data-testid="tank-pressure"[^>]*value="3"/)
    const words = text(html)
    for (const w of ['87.907 K (-185.2 °C)', '184 kJ/kg', '755.7 / 12.67 kg/m³', '0.126~17.9 bar', '3 bar에서']) expect(words).toContain(w)
    expect(text(card(f, table(), en))).not.toMatch(/[가-힣]|tank\.[a-z]/)
  })

  it('C387: the rows of the table that missed their bar are named beside the fluid', () => {
    const of = (name: TankSaturated['name']) => text(card({ ...f, fluid: { ...f.fluid!, name } }, table()))
    expect(of('nitrogen')).not.toContain('기준(3 %)')
    for (const name of ['parahydrogen', 'normalHydrogen', 'methane', 'carbonDioxide'] as const) expect(of(name)).toContain('기준(3 %)')
  })

  it('a closed tank of a table fluid starts at the pressure of the fluid', () => {
    const html = card({ ...withTankClosed(f, true), buoyancy: true }, table())
    expect(html).not.toContain('tank-fluid-missed')
    const all = renderToStaticMarkup(<TankFormView form={{ ...withTankClosed(f, true), buoyancy: true }} isNew t={ko} onChange={() => {}} fluids={table()} />)
    expect(all).toMatch(/data-testid="tank-gas-start">3 bar/)
    expect(text(all)).toContain('비워 두면 물성표의 값')
    expect(text(all)).toContain('계산하는 동안 압력을 따라 바뀝니다')
    expect(text(all)).not.toContain('계산하는 동안 바뀌지 않습니다')
  })

  it('without the program: the round numbers, and that there is no pressure to set', () => {
    const html = card(newTankForm())
    expect(listed(html)).toEqual(['LN2', 'LH2', 'LCO2', 'water', 'custom'])
    expect(html).not.toContain('data-testid="tank-pressure"')
    expect(text(html)).toContain('압력은 여기서 정할 수 없습니다')
  })

  it('a case with the round numbers keeps them, by their name, beside the table', () => {
    const html = card(newTankForm(), table())
    expect(listed(html)).toEqual(['nitrogen', 'parahydrogen', 'normalHydrogen', 'carbonDioxide', 'methane', 'oxygen', 'LN2', 'water', 'custom'])
    expect(text(html)).toContain('액화질소 (LN2), 어림값')
  })

  it('a refused pressure stays in its box with the words, and what the tank still holds', () => {
    const html = card(f, table({ name: 'carbonDioxide', pressure: 400000, words: { ko: '이산화탄소 4 bar: 액체가 없습니다', en: 'no liquid' } }))
    expect(html).toMatch(/data-testid="tank-pressure"[^>]*value="4"/)
    expect(text(html)).toContain('이산화탄소 4 bar: 액체가 없습니다. 탱크는 아직 액화질소 (LN2), 3 bar의 값입니다.')
    expect(text(card(f, table({ name: 'carbonDioxide', pressure: 400000, words: { ko: 'x', en: 'no liquid' } }), en))).toContain('no liquid. The tank still has')
  })

  it('numbers stated beside the name are told', () => {
    const named = { ...f, sigma: 0, liquid: { ...f.liquid, rho: 700 }, fluid: { ...f.fluid!, named: true } }
    expect(text(card(named, table()))).toContain('이 파일에 적힌 값을 쓰는 것: 액체 밀도, 표면장력')
    expect(text(card(f, table()))).not.toContain('이 파일에 적힌 값')
  })
})

describe('the buttons', () => {
  const form = newTankForm()
  it('command lines: pictures at equal steps, the check against the accurate program or, for a round tank, finer cells', () => {
    const f = { ...form, endTime: 12 }
    expect(tankRunArgs('fast', f, 30, 'ko')).toContainEqual({ flag: '-write', value: 0.4 })
    expect(tankRunArgs('accurate', f, 30, 'ko')).toContainEqual({ flag: '-writeInterval', value: 0.4 })
    // C603: the run is the ofgpu-vof that the page was told of; the other two have one build.
    expect((['accurate', 'fast', 'verify'] as const).map((a) => tankRunBuild(a, { accuratePrecision: 'single' }))).toEqual([{ precision: 'single' }, {}, {}])
    expect(tankRunBuild('accurate', null)).toEqual({})
    // GUI-23: with -graph where the server says that this program takes this case with it, also when a run is started again.
    const graph = (action: 'fast' | 'accurate' | 'verify', accurateGraph: boolean, args = tankRunArgs(action, f, 30, 'ko')) => tankRunGraph(action, args, { accurateGraph }).filter((a) => a.flag === '-graph').length
    expect([graph('accurate', true), graph('accurate', false), graph('fast', true), graph('verify', true)]).toEqual([1, 0, 0, 0])
    expect([graph('accurate', true, [{ flag: '-graph', value: true }]), graph('accurate', false, [{ flag: '-graph', value: true }])]).toEqual([1, 0])
    expect(tankRunGraph('accurate', tankRunArgs('accurate', f, 30, 'ko'), null)).toEqual(tankRunArgs('accurate', f, 30, 'ko'))
    expect(tankRunArgs('accurate', f, 0, 'ko').map((a) => a.flag)).not.toContain('-writeInterval')
    // C402: all the digits, or the last picture falls a sliver before the end.
    for (const endTime of [10, 1.4, 7.3]) expect(30 * Number(tankRunArgs('fast', { ...form, endTime }, 30, 'ko')[0].value)).toBeCloseTo(endTime, 13)
    expect(tankRunArgs('verify', withTankShape(f, { shape: 'box' }), 30, 'ko')[0]).toEqual({ flag: '-with', value: 'ofgpu-vof' })
    // The accurate program evaporates only where the vapour can leave.
    expect(tankRunArgs('verify', { ...f, top: 'closed' }, 30, 'ko')[0]).toEqual({ flag: '-fine', value: true })
    expect(tankRunArgs('verify', { ...withTankEvaporation(f, false), top: 'closed' }, 30, 'ko')[0]).toEqual({ flag: '-with', value: 'ofgpu-vof' })
    // A closed tank and buoyancy it runs by itself (GUI-24), but the check does not compare with it there yet (docs/17 C609).
    expect(tankRunArgs('verify', withTankClosed(f, true), 30, 'ko')[0]).toEqual({ flag: '-fine', value: true })
    expect(tankRunArgs('verify', { ...f, buoyancy: true }, 30, 'ko')[0]).toEqual({ flag: '-fine', value: true })
    expect(tankRunArgs('verify', withTankShape(f, { shape: 'sphere' }), 30, 'en')).toEqual([{ flag: '-fine', value: true }, { flag: '-lang', value: 'en' }])
  })
  it('GUI-24: "Accurate" runs a closed tank and buoyancy; what it cannot run, and what an older one or the file lacks, is said', () => {
    const here = { accurate: true, accurateNames: true, accurateGas: true, accurateLacks: [] as string[] }
    const why = (f: TankForm, over: Partial<typeof here> = {}, t = ko) => tankAccurateBlocked(f, { ...here, ...over }, t)
    const shut = withTankClosed(withTankEvaporation(form, true), true)
    const warm = { ...withTankEvaporation(form, true), buoyancy: true }
    expect([why(shut), why(warm), tankAccurateBlocked(shut, null, ko)]).toEqual([null, null, null])
    expect([why(shut, { accurateGas: false }), why(warm, { accurateGas: false })]).toEqual([expect.stringMatching(/밀폐 탱크를 모르는 옛 판.*새로 빌드/), expect.stringMatching(/부력을 모르는 옛 판.*새로 빌드/)])
    expect([why(shut, { accurateGas: false }, en), why(warm, { accurateGas: false }, en)]).toEqual([expect.stringMatching(/older one.*closed tank.*[Bb]uild it anew/), expect.stringMatching(/older one.*buoyancy.*[Bb]uild it anew/)])
    expect(why(shut, { accurateLacks: ['numerics', 'run.deltaT'] })).toMatch(/numerics, run\.deltaT.*"빠르게"/)
    expect(why(shut, { accurate: false })).toContain('ofgpu-vof')
    expect(why(withTankShape(shut, { shape: 'sphere' }))).toMatch(/둥근 탱크/)
    // The check of these goes on finer cells: it hands ofgpu-vof neither the tank without the mixing nor the sea as a table.
    const mixed = withTankMixing(shut, true)
    const sea = { ...shut, motion: { ...form.motion!, moves: {}, sea: { Hs: 4, Tp: 9, heading: 90, rao: 'ship.rao', seed: 1 } } } as unknown as TankForm
    for (const f of [mixed, sea]) for (const t of [ko, en]) expect([why(f, {}, t), why({ ...f, closed: null, top: 'open' }, {}, t)]).toEqual([expect.not.stringMatching(/"검증"을 누르면|"Check" (runs|hands)/), expect.stringMatching(/"검증"을 누르면|"Check" (runs|hands)/)])
    // The time told goes with the button.
    expect([estimateText(shut, ko).includes('정확하게'), estimateText(shut, ko, [], false).includes('정확하게')]).toEqual([true, false])
    for (const t of [ko, en]) expect(text(renderToStaticMarkup(<TankFormView form={shut} isNew t={t} onChange={() => {}} />))).not.toMatch(/(오르는 탱크|떠오르는 흐름)\. 빠른 계산만|(pressure|rise)\. Fast solver alone/)
  })
  it('times in a unit a person would take', () => {
    expect([wallTime(12.4, 'ko'), wallTime(200, 'ko'), wallTime(7200, 'en'), wallTime(0.3, 'en')]).toEqual(['12초', '3.3분', '2 h', '<1 s'])
  })
})

describe('the 3-D view', () => {
  const s = { result: result({ viewer: 'cases/a_ultrafast/a.pvd' }), axes: [0, 1, 2] as [number, number, number], name: 'a', other: false, flat: false, liquid: 'LN2', shaped: false, plates: [] }
  it('a whole tank shows the liquid surface inside clear walls; a slice is coloured by the liquid', () => {
    expect(tankViewCommands(s, ko)).toEqual([
      { type: 'load', path: 'cases/a_ultrafast/a.pvd', timeIndex: 'last', field: 'alpha.LN2' },
      { type: 'setRepresentation', mode: 'surface', opacity: 0.12 },
      { type: 'addIsoSurface', id: 'tank-liquid', field: 'alpha.LN2', values: [0.5], color: '#3f86e0', label: '액체' },
    ])
    expect(tankViewCommands({ ...s, flat: true }, ko)).toHaveLength(1)
  })
  it('a tank of its own shape shows its own wall and its plates in place of the block', () => {
    const plate = { axis: 'x' as const, position: 0.5, min: null, max: [0, 1, 0.8] as [number, number, number], holes: [{ centre: [0.5, 0, 0.3] as [number, number, number], radius: 0.1 }] }
    const shaped = { ...s, shaped: true, plates: [plate] }
    const cmds = tankViewCommands(shaped, en)
    for (const c of cmds) expect(ViewerCommandSchema.safeParse(c).success).toBe(true)
    expect(cmds.slice(3)).toEqual([
      { type: 'addIsoSurface', id: 'tank-wall', field: 'open', values: [0.5], opacity: 0.18, color: '#8fa3ba', label: 'Tank wall' },
      { type: 'setRepresentation', mode: 'surface', opacity: 0 },
      { type: 'addPlate', id: 'tank-baffle-1', ...plate, label: 'Baffle 1' },
    ])
    // C378: the liquid lets a plate that stands in it be seen; without plates it is solid.
    const liquid = (c: ReturnType<typeof tankViewCommands>) => c.find((x) => 'id' in x && x.id === 'tank-liquid') as { opacity?: number }
    expect(liquid(cmds).opacity).toBeLessThan(0.7)
    expect(liquid(tankViewCommands({ ...shaped, plates: [] }, en)).opacity).toBeUndefined()
    // ofgpu-vof runs a plain box alone.
    expect(tankViewCommands({ ...shaped, result: result({ kind: 'accurate', viewer: 'cases/a_jsonc' }) }, en)).toHaveLength(3)
    expect(tankViewCommands({ ...shaped, flat: true }, en).map((c) => c.type)).toEqual(['load', 'addPlate'])
  })
  it('a finished tank run does not take the screen from its tab', () => {
    const tabs = [{ id: 'tank:cases/a.jsonc', kind: 'tank' as const, path: 'cases/a.jsonc' }]
    expect(keepsTank(tabs, { casePath: 'cases/a.jsonc' })).toBe(true)
    // GUI-11: nor does the same tank standing still, whose answer is on that tab.
    expect(keepsTank(tabs, { casePath: 'cases/a_still/standingStill.jsonc' })).toBe(true)
    expect(keepsTank(tabs, { casePath: 'cases/b.jsonc' })).toBe(false)
    expect(keepsTank([], { casePath: 'cases/a.jsonc' })).toBe(false)
    expect(keepsTank(tabs, undefined)).toBe(false)
    // GUI-13: nor from the page that shows its probes and forces.
    expect(keepsTank([{ id: 'monitors:cases/b.jsonc', kind: 'monitors' as const, path: 'cases/b.jsonc' }], { casePath: 'cases/b.jsonc' })).toBe(true)
  })
})

describe('the results', () => {
  it('the plotted numbers are those of the table', () => {
    const cells = CSV.trim().split('\n').slice(1).map((r) => r.split(',').map(Number))
    const col = (name: string) => cells.map((r) => r[CSV.split('\n')[0].split(',').indexOf(name)])
    const shown = [{ result: result(), axes: [0, 1, 2] as [number, number, number], name: 'a', other: false, flat: false, liquid: 'water', shaped: false, plates: [] }]
    for (const name of ['cx', 'cy', 'cz', 'interfaceArea', 'evaporatedMass', 'borPerDay']) {
      const [line] = plotLines(shown, (s) => s.result.history.rows.map((r) => r[s.result.history.columns.indexOf(name)]), ko)
      expect(line.x).toEqual(col('t'))
      expect(line.y).toEqual(col(name))
    }
    // And what is drawn is at the place of the number: the y pixels undo to the values.
    const [line] = plotLines(shown, (s) => s.result.history.rows.map((r) => r[11 + 1]), ko)
    expect(strokes(line, (v) => v * 100, (v) => v * 1000)[0].split(' ').map((p) => Number(p.split(',')[1]))).toEqual(col('cy').map((v) => Number((v * 1000).toFixed(1))))
  })

  it('evaporation: kg as in the table, its mean an hour, percent of the first liquid a day', () => {
    expect(evaporation(result())).toEqual({ mass: 0.00125, perHour: 4.5 })
    expect(withBoilOff().boilOff!.perDay).toBeCloseTo((100 * 0.00125 / 400) * 86400, 9)
    expect(withBoilOff({ liquidMass: null }).boilOff).toBeNull()
    const html = text(show(reply([withBoilOff()])))
    expect(html).toContain('27 %')
    expect(html).toContain('0.00125 kg')
    expect(html).toContain('4.5 kg/h')
    expect(html).toContain('1초 계산을 하루로 늘린 값입니다. 이 움직임과 이만큼 지난 온도층에만 맞습니다. 실제 배의 하루 증발률(BOR)이 아닙니다.')
    expect(html).toContain('cases/a_ultrafast/tankHistory.csv')
  })

  it('a stopped run, a changed case and a broken surface say so', () => {
    const plain = show(reply([result()]))
    expect(plain).not.toContain('tank-stale')
    expect(plain).not.toContain('tank-broke')
    const html = show(reply([result({ state: 'stopped', endTime: 3, stale: true, broke: true, said: ['the surface broke at 0.7 s'] }), result({ kind: 'accurate', dir: 'cases/a_jsonc' })]))
    expect(text(html)).toContain('이 계산은 1 s에서 멈췄습니다')
    expect(html).toContain('tank-stale')
    expect(html).toContain('tank-broke')
    expect(html).toContain('the surface broke at 0.7 s')
    // Both programs renew the layer where the surface breaks now: either is marked by its own run.
    expect(html.match(/data-testid="tank-broke"/g)).toHaveLength(1)
    expect(show(reply([result({ kind: 'accurate', broke: true })]))).toContain('tank-broke')
  })

  it('two programs and another tank over each other: colours by program, dashes for the other tank, named', () => {
    const html = show(reply([result(), result({ kind: 'accurate', dir: 'cases/a_jsonc' })]), ko, reply([result({ dir: 'cases/b_ultrafast' })], { path: 'cases/b.jsonc' }))
    const plot = /data-testid="tank-plot-mass".*?<\/figure>/.exec(html)![0]
    expect([...plot.matchAll(/<polyline class="tank-line ([^"]+)"/g)].map((m) => m[1])).toEqual(['fast', 'accurate', 'fast other'])
    expect(text(html)).toContain('빠르게 (b)')
  })

  it('no evaporation in the table: no such plot; none at all: what to press', () => {
    const bare = parseTankHistory(CSV.trim().split('\n').map((l) => l.split(',').slice(0, 15).join(',')).join('\n') + '\n')!
    const html = show(reply([result({ history: { ...bare, total: bare.rows.length } as TankResult['history'] })]))
    expect(html).toContain('tank-plot-area')
    expect(html).not.toContain('tank-plot-rate')
    expect(html).not.toContain('tank-bor-note')
    expect(text(show(reply([])))).toContain('아직 결과가 없습니다')
  })

  it('the report has its verdict on top, once', () => {
    const v = { dir: 'cases/a_verify', source: 'cases/a_verify/verify.md', markdown: '# 검증\n\n**믿어도 됩니다.**\n\n| 양 | 차이 |\n|---|---|\n| 무게중심 | 0.2 % |\n', verdict: '**믿어도 됩니다.**', stale: true, made: { numerics: 13, older: false }, runs: [result(), result({ kind: 'accurate' })], mixingWithheld: false }
    const html = renderToStaticMarkup(<TankVerifyView data={reply([], { verify: v })} t={ko} onOpenFile={() => {}} />)
    expect(html.indexOf('tank-verdict')).toBeLessThan(html.indexOf('tank-report'))
    expect(html.match(/믿어도 됩니다/g)).toHaveLength(1)
    expect(html).toContain('<table')
    expect(html).toContain('이 검증 뒤에')
  })

  it('a closed tank: pressure, saturation, temperatures, vented gas, and the boil-off with its words beside it', () => {
    const head = 't,liquidVolume,interfaceArea,evaporatedMass,borPerDay,breakingLoss,p0,TSat,gasMass,gasTemperature,liquidTemperature,ventedMass,ventRate,owedMass'
    const at = (end: string) => parseTankHistory(`${head}\n0,0.5,1,0,0,0,101325,77.355,2,78,77.4,0,0,0\n10,0.5,1,0.4,9,1e-3,150000,80.94,2.1,79,77.9,${end},0\n`)!
    const of = (end: string, broke: boolean) => withBoilOff({ history: { ...at(end), total: 2 } as TankResult['history'], reached: 10, endTime: 10, broke })
    const html = show(reply([of('0.2,0.03', true)]))
    const words = text(html)
    for (const w of ['1.01325 → 1.5 bar', '77.355 → 80.94 K', '78 → 79 K', '77.4 → 77.9 K', '0.2 kg', '432 %', '10초 계산을 하루로 늘린 값', '이만큼 지난 온도층에만', 'BOR)이 아닙니다', '칸 크기와 시간 간격에 따라서도']) expect(words).toContain(w)
    // The words are in the page itself, in the same box as the figure.
    const box = /<div class="tank-boiloff".*?<\/div>/.exec(html)![0]
    expect(text(box)).toMatch(/432 %.*10초 계산/)
    for (const id of ['p0', 'tsat', 'gasT', 'liquidT', 'vented', 'ventRate']) expect(html).toContain(`tank-plot-${id}"`)
    expect(html).not.toContain('tank-plot-bor"')
    const e = text(show(reply([of('0.2,0.03', true)]), en))
    expect(e).toMatch(/432 % A run of 10 s stretched to a day\. It holds for this motion and this age of the warm layer alone\. It is not a ship&#x27;s daily boil-off rate \(BOR\)\. The surface broke, so it depends strongly on the cells and the time step too\./)
    expect(e).not.toMatch(/[가-힣]/)
    // Nothing let out: no figure at all.
    const shut = show(reply([of('0,0', false)]))
    expect(shut).not.toContain('tank-boiloff')
    expect(text(shut)).toContain('내보낸 기체 없음')
  })

  it('GUI-06: the heat of the walls: its mean, their temperature, what they hold, and a line that adds up', () => {
    const walls = { intoFluid: 14000, stored: -13600, outside: 400, mean: 1400, byWall: { x0: 1400 } }
    const history = { columns: ['t', 'evaporatedMass', 'wallHeat', 'wallTemperature', 'wallStored'], rows: [[0, 0, 0, null, 0], [5, 1e-3, 900, 30, -9000], [10, 2e-3, 1900, 27.9, -13600]], total: 3 } as TankResult['history']
    const html = show(reply([result({ walls, history })]))
    expect(html).toContain('data-testid="tank-wall-mean">1400 W<')
    expect(text(html)).toContain('30 → 27.9 K')
    expect(html).toContain('data-testid="tank-wall-stored">-13.6 kJ<')
    expect(text(html)).toContain('14 kJ = 바깥에서 온 열 400 J + 벽이 스스로 내놓은 열 13.6 kJ')
    for (const id of ['wallHeat', 'wallT', 'wallStored']) expect(html).toContain(`tank-plot-${id}`)
    expect(text(show(reply([result({ walls: { ...walls, stored: 600, outside: 14600 }, history })]), en))).toContain('14 kJ = from outside 14.6 kJ − kept by the walls 600 J')
    expect(show(reply([result()]))).not.toContain('tank-wall-facts')
  })

  it('GUI-07: what boiled at the walls, its share of what evaporated, and a line that adds up, also where the surface condenses', () => {
    const of = (boiled: number, all: number, t = ko) => {
      const history = { columns: ['t', 'evaporatedMass', 'wallHeat', 'wallStored', 'wallBoiled'], rows: [[0, 0, 0, 0, 0], [10, all, 1900, -13600, boiled]], total: 2 } as TankResult['history']
      return show(reply([result({ walls: { intoFluid: 14000, stored: -13600, outside: 400, mean: 1400, byWall: { x0: 1400 }, boiled }, history })]), t)
    }
    const html = of(0.03, 0.04)
    expect(text(html)).toContain('0.03 kg (증발량의 75 %)')
    expect(text(html)).toContain('증발량 0.04 kg = 벽에서 끓은 양 0.03 kg + 수면에서 증발한 양 0.01 kg')
    expect(html).toContain('tank-plot-wallBoiled')
    expect(text(of(0.04, 0.03, en))).toContain('Evaporated 0.03 kg = boiled at the walls 0.04 kg − turned back to liquid at the surface 0.01 kg')
    expect(text(of(0.04, 0.03, en))).not.toMatch(/% of what evaporated|[가-힣]/)
    expect(show(reply([result()]))).not.toContain('tank-boiled')
  })

  it('UF-11: near to breaking is a note, not the warning of a broken surface', () => {
    const html = show(reply([result({ broke: false, nearBreaking: true })]))
    expect(text(html)).toMatch(/부서짐에 가까웠습니다.*반으로 줄여 다시 계산해 보세요\./)
    expect(html).not.toContain('tank-broke')
    expect(show(reply([result({ broke: false })]))).not.toContain('tank-near-breaking')
  })

  it('GUI-11: how many times more than standing still: a line with both masses and its caveats, or the button that finds out', () => {
    const said = (moved: number, still: number, broke = false, numerics = 13): TankStill => ({ state: 'there', runId: null, source: 'cases/a_still/x.csv', moved, still, said: tankTimesStill({ moved, still, broke, time: 60, liquidMass: 6e4, numerics }) })
    const of = (still: TankStill, t = ko, onStill: (() => void) | undefined = () => {}) => renderToStaticMarkup(<TankResultsView data={reply([result()], { still })} other={null} t={t} onStill={onStill} onOpenFile={() => {}} onView={() => {}} />)
    expect(text(of(said(0.4244, 0.2682)))).toMatch(/가만히 있을 때의 약 1\.58배 흔들린 탱크 0\.424 kg, 가만히 둔 탱크 0\.268 kg 60초 동안을 비교한 값입니다/)
    expect(text(of(said(0.272, 0.2703)))).toMatch(/거의 같습니다 \(1\.01배\)/)
    expect(text(of(said(22.59, 0.2703, true), en))).toMatch(/About 80 times as much as standing still.*factor of two at best/)
    // What an earlier version computed is given no ratio.
    expect(text(of(said(0.4244, 0.2682, false, 9)))).toMatch(/이전 판의 계산식으로 낸 결과는.*0\.156 kg 더 증발했습니다/)
    const q = (state: TankStill['state']): TankStill => ({ state, runId: null, source: null, still: null, moved: 1, said: null })
    for (const state of ['missing', 'old'] as const) expect(of(q(state))).toContain('data-testid="tank-still-run"')
    for (const state of ['running', 'changed', 'wait'] as const) expect(of(q(state))).not.toContain('tank-still-run')
    for (const state of ['missing', 'old', 'running', 'changed', 'wait'] as const) expect(text(of(q(state), en))).not.toMatch(/[가-힣]|tank\.still/)
    expect(show(reply([result()]))).not.toContain('tank-still')
  })

  it('GUI-15: a result and a check of an earlier version of the program say so, with the same run offered again', () => {
    const old = { made: { numerics: 9, older: true } }
    const other = reply([result(old)])
    const of = (r: TankResult, t = ko, over: TankResultsReply | null = null) => renderToStaticMarkup(<TankResultsView data={reply([r])} other={over} t={t} onAgain={() => {}} onOpenFile={() => {}} onView={() => {}} />)
    expect(text(of(result(old)))).toContain(TANK_OLDER.ko)
    expect(text(of(result(old), en))).toContain(TANK_OLDER.en)
    expect(of(result(old))).toContain('data-testid="tank-again"')
    for (const r of [result(), result({ kind: 'accurate', made: null })]) expect(of(r)).not.toContain('tank-older')
    // A tank laid over is another case: said, and not run from here.
    expect(of(result(), ko, other)).toMatch(/data-testid="tank-older"/)
    expect(of(result(), ko, other)).not.toContain('tank-again')
    const gas = parseTankHistory('t,evaporatedMass,p0,TSat\n0,0,101325,77.3\n10,0.1,100000,77.2\n')!
    const shut = result({ history: gas, gentle: true })
    expect(text(show(reply([shut])))).toMatch(new RegExp(`bar .*${TANK_GENTLE_PRESSURE.ko.slice(0, 30)}`))
    expect(text(show(reply([shut]), en))).toContain(TANK_GENTLE_PRESSURE.en.slice(0, 40))
    expect(show(reply([result({ history: gas })]))).not.toContain('tank-gentle')
    // GUI-24: beside the accurate one in its own words, for the numbers of NASA's test are not its own.
    const both = text(show(reply([shut, { ...shut, kind: 'accurate', made: null }])))
    for (const w of [TANK_GENTLE_PRESSURE, TANK_GENTLE_PRESSURE_ACCURATE]) expect(both.split(w.ko.slice(0, 60)).length).toBe(2)
    const v = { dir: 'cases/a_verify', source: 'cases/a_verify/verify.md', markdown: '# v', verdict: '**v**', stale: false, made: { numerics: null, older: true }, runs: [], mixingWithheld: false }
    const check = (made: TankResult['made']) => renderToStaticMarkup(<TankVerifyView data={reply([], { verify: { ...v, made: made! } })} t={ko} onAgain={() => {}} onOpenFile={() => {}} />)
    expect(check(old.made)).toMatch(/tank-older.*data-testid="tank-again".*tank-verdict/)
    expect(check({ numerics: 13, older: false })).not.toContain('tank-older')
    // The check of such a tank draws its pressure too: said once.
    expect(renderToStaticMarkup(<TankVerifyView data={reply([], { verify: { ...v, made: { numerics: 13, older: false }, runs: [shut, { ...shut, dir: 'cases/a_verify/fine' }] } })} t={ko} onOpenFile={() => {}} />).match(/data-testid="tank-gentle"/g)).toHaveLength(1)
  })

  it('GUI-10: an evaporated amount below zero is said to be gas that turned back into liquid', () => {
    const of = (mass: number, t = ko) => show(reply([result({ history: { columns: ['t', 'evaporatedMass'], rows: [[0, 0], [10, mass]], total: 2 } })]), t)
    expect(text(of(-8.5))).toMatch(/-8\.5 kg.*음수는 증발이 아니라/)
    expect(text(of(-8.5, en))).toMatch(/turned back into liquid/)
    expect(of(8.5)).not.toContain('tank-condensed')
  })

  it('C388: the ticks of a narrow range do not read the same', () => {
    expect(tickLabels([1.01325, 1.013255, 1.01326])).toEqual(['1.01325', '1.013255', '1.01326'])
    expect(tickLabels(ticks(0, 1, 4))).toEqual(['0', '0.5', '1'])
    // The last digits of a quantity that stands still are not blown up to the height of the plot.
    const still = range([{ name: 'a', kind: 'fast', other: false, x: [0, 1], y: [1, 1 + 2e-9] }], 'y')!
    expect(still[1] - still[0]).toBeCloseTo(0.1, 6)
  })

  it('ticks are round and inside', () => {
    expect(ticks(0, 1, 4)).toEqual([0, 0.5, 1])
    expect(ticks(-0.013, 0.021, 4)).toEqual([-0.01, 0, 0.01, 0.02])
  })
})

describe('GUI-16: what waves that do not break mix into the warm layer', () => {
  const way = (mass: number): TankWay => ({ mass, perHour: mass * 3600, perDay: mass * 2, of: 'evaporated' })
  const ways = (c: Partial<TankWays> = {}): TankWays => ({ state: 'missing', runId: null, source: null, on: false, own: way(0.2), other: null, range: null, ...c })
  const both = (a: number, b: number) => ways({ state: 'there', source: 'x.csv', other: way(b), range: tankRange(way(a), way(b)) })
  const page = (w: TankWays | null, t = ko, c: Partial<TankResult> = {}) => renderToStaticMarkup(<TankResultsView data={reply([result(c)], { ways: w })} other={null} t={t} onWays={() => {}} onOpenFile={() => {}} onView={() => {}} />)

  it('the switch is with the evaporation, off, and says why it cannot be on', () => {
    const f = withTankEvaporation(newTankForm(), true)
    const html = (form: TankForm, t = ko) => renderToStaticMarkup(<TankFormView form={form} isNew t={t} onChange={() => {}} />)
    const heat = (h: string) => h.slice(h.indexOf('data-testid="tank-boiling"'), h.indexOf('data-testid="tank-details"'))
    expect(html(withTankEvaporation(newTankForm(), false))).not.toContain('data-testid="tank-mixing"')
    expect(text(heat(html(f)))).toMatch(/작은 탱크/)
    expect(text(heat(html(withTankMixing(f, true), en)))).toMatch(/small tanks/)
    const bare = html({ ...f, evaporation: { ...f.evaporation!, renewal: 'none' } })
    expect(heat(bare)).toMatch(/data-testid="tank-mixing".*disabled=""[^>]*data-value="on"/)
    expect(tankNotes(withTankMixing(f, true)).some((n) => n.code === 'mixing')).toBe(true)
  })

  it('the run says how much was mixed, and its pressure note is of that run', () => {
    expect(text(page(null, ko, { mixing: { mean: 2.75, most: 4 } }))).toMatch(/평균 2\.75배, 가장 클 때 4배 잘 전하는/)
    expect(text(page(null, en, { mixing: { mean: 2.75, most: 4 } }))).toMatch(/conducted heat 2\.75 times as well in the mean/)
    expect(page(null)).not.toContain('tank-mixed')
    expect(text(page(null, ko, { gentle: true, mixing: { mean: 2, most: 3 } }))).toContain(TANK_GENTLE_PRESSURE_MIXED.ko.slice(0, 60))
    expect(text(page(null, ko, { gentle: true }))).toContain(TANK_GENTLE_PRESSURE.ko.slice(0, 60))
  })

  it('one press for the other way, and then from ... to ... with the reason', () => {
    expect(page(ways())).toMatch(/data-testid="tank-ways"[^>]*data-state="missing".*data-testid="tank-ways-run"/)
    expect(page(ways({ state: 'running' }))).not.toContain('tank-ways-run')
    const there = text(page(both(0.2, 0.5)))
    expect(there).toMatch(/0\.2에서 0\.5 kg.*720에서 1800 kg\/h.*이 두 값은 한계가 아닙니다\. 실제 값은 둘보다 클 수 있습니다\..*잰 것은 없습니다.*0\.4에서 1 %/)
    expect(text(page(both(0.5, 0.2), en))).toMatch(/from 0\.2 to 0\.5 kg.*from 720 to 1800 kg\/h.*no bounds: the true value can be larger than both.*nothing was measured.*from 0\.4 to 1 %/)
    expect(text(page(both(0.5, 0.51), en))).toMatch(/does not matter here.*no bounds/)
    expect(page(null)).not.toContain('tank-ways')
    for (const s of ['missing', 'old', 'running', 'changed', 'wait'] as const) expect(text(page(ways({ state: s }), en))).not.toMatch(/[가-힣]|tank\.[a-z]/)
  })

  it('GUI-17: the large figures are the range once it is there, and one run alone stands small beside it', () => {
    const big = (h: string) => text([...h.matchAll(/<dl class="tank-facts big"[^>]*>.*?<\/dl>/g)].map((m) => m[0]).join(' '))
    const c: Partial<TankResult> = { boilOff: { of: 'evaporated', kg: 0.00125, perDay: 0.4, seconds: 1, caveat: { ko: '주의', en: 'caveat' } } }
    const own = 'data-testid="tank-own-run"'
    // One run alone: as before, with what offers the range next to its figures.
    const alone = page(ways(), en, c)
    expect(big(alone)).toMatch(/Evaporated 0\.00125 kg Per hour \(mean\) 4\.5 kg\/h $/)
    expect(alone).toMatch(/<\/dl><div class="tank-still" data-testid="tank-ways"/)
    expect(alone).not.toContain(own)
    const html = page(both(0.00125, 0.005), en, c)
    expect(big(html)).toMatch(/Evaporated from 0\.00125 to 0\.005 kg Per hour \(mean\) from 4\.5 to 18 kg\/h.*of the starting liquid from 0\.0025 to 0\.01 %/)
    expect(text(html.slice(html.indexOf(own)))).toMatch(/^[^A-Z]*The run of this case alone: 0\.00125 kg, 4\.5 kg\/h, 0\.4 % a day/)
    expect(html).toContain('caveat')
    expect(big(page(both(0.00125, 0.005), ko, c))).toMatch(/0\.00125에서 0\.005 kg/)
    // Every number once.
    expect(text(html).match(/from 4\.5 to 18 kg\/h/g)).toHaveLength(1)
    // Two ends with the same digits are one number.
    expect(big(page(both(0.500001, 0.500002), en))).toMatch(/Evaporated 0\.5 kg/)
    // A vent that opened in the other run alone: its share has the words that go with it.
    const vent = { ...way(0.005), of: 'vented' as const }
    const once = page(ways({ state: 'there', other: vent, range: tankRange({ ...way(0.00125), perDay: null, of: 'vented' }, vent) }), en, { boilOff: null })
    expect(big(once)).toMatch(/gas vented, of the starting liquid from 0 to 0\.01 %/)
    expect(text(once)).toMatch(/not a ship's daily|not a ship&#x27;s daily/)
    // A tank laid over has its own range.
    const other = renderToStaticMarkup(<TankResultsView data={reply([result(c)], { ways: ways() })} other={reply([result(c)], { path: 'cases/b.jsonc', ways: both(0.00125, 0.005) })} t={en} onOpenFile={() => {}} onView={() => {}} />)
    expect(big(other.slice(other.indexOf('tank-result-fast-other')))).toMatch(/from 0\.00125 to 0\.005 kg/)
  })

  it('a check that left the mass out for it says so; its twin keeps the tank open', () => {
    const v = { dir: 'd', source: 'd/verify.md', markdown: '# v', verdict: '**v**', stale: false, made: { numerics: 13, older: false }, runs: [] }
    const of = (mixingWithheld: boolean, t = ko) => text(renderToStaticMarkup(<TankVerifyView data={reply([], { verify: { ...v, mixingWithheld } })} t={t} onOpenFile={() => {}} />))
    expect(of(true)).toContain(TANK_MIXING_WITHHELD.ko)
    expect(of(true, en)).toContain(TANK_MIXING_WITHHELD.en)
    expect(of(false)).not.toContain(TANK_MIXING_WITHHELD.ko)
    expect(keepsTank([{ id: 'tank:cases/a.jsonc', kind: 'tank' as const, path: 'cases/a.jsonc' }], { casePath: 'cases/a_mixing/otherWay.jsonc' })).toBe(true)
  })
})
