// The tank tab (GUI-02): the form says what a tank is before it says what a solver needs, the plots draw
// the numbers of the table, and a result carries its state and the program's own warnings.
import { newTankForm, parseTankHistory, tankVolume, ViewerCommandSchema, withTankEvaporation, withTankFluid, withTankSaturated, withTankShape, type TankForm, type TankSaturated, type TankResult, type TankResultsReply } from '@cfd/shared'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { tx, type UiKey } from '../i18n/extra'
import type { Translate } from '../app/hooks'
import { TankDrawing } from './TankDrawing'
import { TankFormView, wallTime, type TankFluids } from './TankFormView'
import { strokes, ticks } from './TankPlot'
import { evaporation, plotLines, TankResultsView, TankVerifyView } from './TankResultsView'
import { keepsTank, tankViewCommands } from './tankView'
import { tankProgress, tankRunArgs } from './tankRun'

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
  kind: 'fast', dir: 'cases/a_ultrafast', source: 'cases/a_ultrafast/tankHistory.csv', history: { ...h, total: h.rows.length } as TankResult['history'], reached: 1, endTime: 1, state: 'whole', runId: null, stale: false, said: [], broke: false, liquidMass: 400, viewer: null, ...c,
})
const reply = (results: TankResult[], c: Partial<TankResultsReply> = {}): TankResultsReply => ({ path: 'cases/a.jsonc', axes: [0, 1, 2], flat: false, liquid: 'water', shaped: false, plates: [], results, verify: null, ...c })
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

  it('says how much liquid is in it, from its shape', () => {
    const f = withTankShape(form, { shape: 'sphere', radius: 2 })
    const html = render(f)
    const kg = Number(/data-testid="tank-mass">([\d.e+]+) kg/.exec(html)![1])
    expect(kg / (tankVolume(f, f.level!) * f.liquid.rho)).toBeCloseTo(1, 3)
  })

  it('shows the own period beside the motion and says when they are near', () => {
    const own = (f: TankForm) => /class="tank-own([^"]*)"/.exec(render(f))![1]
    const shake = (period: number): TankForm => ({ ...form, motion: { pivot: [0, 0, 0], ramp: 0, table: null, moves: { surge: [], sway: [{ amplitude: 0.1, period, phase: 0 }], heave: [], roll: [], pitch: [], yaw: [] } } })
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
    expect(tankRunArgs('accurate', f, 0, 'ko').map((a) => a.flag)).not.toContain('-writeInterval')
    expect(tankRunArgs('verify', withTankShape(f, { shape: 'box' }), 30, 'ko')[0]).toEqual({ flag: '-with', value: 'ofgpu-vof' })
    // The accurate program evaporates only where the vapour can leave.
    expect(tankRunArgs('verify', { ...f, top: 'closed' }, 30, 'ko')[0]).toEqual({ flag: '-fine', value: true })
    expect(tankRunArgs('verify', { ...withTankEvaporation(f, false), top: 'closed' }, 30, 'ko')[0]).toEqual({ flag: '-with', value: 'ofgpu-vof' })
    expect(tankRunArgs('verify', withTankShape(f, { shape: 'sphere' }), 30, 'en')).toEqual([{ flag: '-fine', value: true }, { flag: '-lang', value: 'en' }])
  })
  it('time left from the share done; the check from its own line', () => {
    expect(tankProgress({ time: 3, endTime: 12 }, 10, null)).toEqual({ share: 0.25, left: 30 })
    expect(tankProgress({ time: null, endTime: 12 }, 10, null)).toEqual({ share: null, left: null })
    expect(tankProgress({ time: 12, endTime: 12 }, 50, '  accurate run:  50.0 %  t 0.4 of 3 s').left).toBeCloseTo(50, 9)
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
    expect(keepsTank(tabs, { casePath: 'cases/b.jsonc' })).toBe(false)
    expect(keepsTank([], { casePath: 'cases/a.jsonc' })).toBe(false)
    expect(keepsTank(tabs, undefined)).toBe(false)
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
    expect(evaporation(result())).toEqual({ mass: 0.00125, perHour: 4.5, perDay: (100 * 0.00125 / 400) * 86400 })
    expect(evaporation(result({ liquidMass: null }))!.perDay).toBeNull()
    const html = text(show(reply([result()])))
    expect(html).toContain('0.00125 kg')
    expect(html).toContain('4.5 kg/h')
    expect(html).toContain('이 움직임과 이 시간에만 해당')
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
    expect(text(html)).toContain('정확한 계산에는 부서지는 수면의 증발 법칙이 없어')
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
    const v = { dir: 'cases/a_verify', source: 'cases/a_verify/verify.md', markdown: '# 검증\n\n**믿어도 됩니다.**\n\n| 양 | 차이 |\n|---|---|\n| 무게중심 | 0.2 % |\n', verdict: '**믿어도 됩니다.**', stale: true, runs: [result(), result({ kind: 'accurate' })] }
    const html = renderToStaticMarkup(<TankVerifyView data={reply([], { verify: v })} t={ko} onOpenFile={() => {}} />)
    expect(html.indexOf('tank-verdict')).toBeLessThan(html.indexOf('tank-report'))
    expect(html.match(/믿어도 됩니다/g)).toHaveLength(1)
    expect(html).toContain('<table')
    expect(html).toContain('이 검증 뒤에')
  })

  it('ticks are round and inside', () => {
    expect(ticks(0, 1, 4)).toEqual([0, 0.5, 1])
    expect(ticks(-0.013, 0.021, 4)).toEqual([-0.01, 0, 0.01, 0.02])
  })
})
