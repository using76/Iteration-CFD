// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-08: the force on the tank and the pressure points in the form, the drawing and the results.
import { newTankForm, newTankPoint, tankNotes, withTankShape, type TankForm, type TankLoads, type TankPressure, type TankResult, type TankResultsReply } from '@cfd/shared'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { tx, type UiKey } from '../i18n/extra'
import type { Translate } from '../app/hooks'
import { TankDrawing } from './TankDrawing'
import { FasterCard, TankFormView } from './TankFormView'
import { range, ticks } from './TankPlot'
import { TankResultsView } from './TankResultsView'

const ko = ((k: UiKey, p?: Record<string, string | number>) => tx('ko', k, p)) as Translate
const en = ((k: UiKey, p?: Record<string, string | number>) => tx('en', k, p)) as Translate
const text = (html: string) => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ')
const plain = /[가-힣]|tank\.[a-z]/

describe('the form', () => {
  const render = (f: TankForm, t = ko) => renderToStaticMarkup(<TankFormView form={f} isNew t={t} onChange={() => {}} />)
  const f = newTankForm()

  it('asks for the force, on for a new tank, and keeps the point of the moments under the details', () => {
    const html = render(f)
    expect(text(html)).toContain('탱크가 받는 힘')
    expect(html).toMatch(/data-testid="tank-loads"/)
    expect(html.indexOf('data-testid="tank-about"')).toBeGreaterThan(html.indexOf('data-testid="tank-details"'))
    expect(html).not.toContain('data-testid="tank-about-2"')
    expect(render({ ...f, loads: { about: [0, 0, 0.5], patches: null } })).toMatch(/data-testid="tank-about-2"[^>]*value="0.5"/)
    expect(render({ ...f, loads: null })).not.toContain('data-testid="tank-about"')
  })

  it('a point is a name, a wall and a height; three numbers are for who wants them, and open for a point off the walls', () => {
    const g = { ...f, points: [newTankPoint(f)] }
    const html = render(g)
    expect(html).toMatch(/data-testid="tank-point-name-0"[^>]*value="P1"|value="P1"[^>]*data-testid="tank-point-name-0"/)
    expect(html).toContain('data-testid="tank-point-height-0"')
    expect(html).toMatch(/<option value="port" selected="">왼쪽 벽/)
    expect(html).not.toContain('<option value="top"')
    expect(html).not.toMatch(/<details open=""><summary>자리를/)
    const off = render({ ...g, points: [{ name: 'a', at: [0, 0, 0.5] }] })
    expect(off).toMatch(/<details open=""><summary>자리를/)
    expect(off).toContain('숫자로 적은 자리')
    expect(off).not.toContain('data-testid="tank-point-height-0"')
    const two = { ...withTankShape(g, { flat: true }), baffles: [{ normal: 'across' as const, at: 0, min: null, max: null, holes: [] }] }
    expect(render(two)).toContain('칸막이 1의 왼쪽 면')
    expect(render(two)).not.toContain('data-testid="tank-point-0-0"')
    expect(text(render(two, en))).not.toMatch(plain)
  })

  it('the drawing shows each point in both views, by its name', () => {
    const html = renderToStaticMarkup(<TankDrawing form={{ ...f, points: [{ name: 'P1', at: [0, 0.5, 0] }] }} t={ko} />)
    expect(html).toContain('data-testid="tank-dot-1-0"')
    expect(html).toContain('data-testid="tank-dot-0-0"')
    expect(html.match(/>P1</g)).toHaveLength(2)
    // Two points that one view shows at one place are named together there.
    const two = renderToStaticMarkup(<TankDrawing form={{ ...f, points: [{ name: 'P1', at: [0, 0.5, 0] }, { name: 'P2', at: [0, -0.5, 0] }] }} t={ko} />)
    expect(two).toContain('>P1, P2<')
    expect([two.match(/>P1</g)?.length, two.match(/>P2</g)?.length]).toEqual([1, 1])
  })
})

describe('GUI-09: the faster way to solve the pressure', () => {
  const card = (f: TankForm, t = ko) => renderToStaticMarkup(<FasterCard notes={tankNotes(f)} t={t} disabled={false} onPress={() => {}} />)
  const f = { ...newTankForm(), pressureSolver: { preconditioner: 'DIC', own: true } }
  it('is offered for a box with DIC with what it gains, in both languages, and for no other tank', () => {
    expect(text(card(f))).toMatch(/예상 시간: .+ → .+더 빠르게 바꾸기/)
    expect(text(card(f, en))).toMatch(/goes from .+ to .+Make it faster/)
    expect(text(card(f, en))).not.toMatch(plain)
    for (const g of [newTankForm(), withTankShape(f, { shape: 'sphere' })]) expect(card(g)).toBe('')
  })
})

describe('the results', () => {
  const curve = (v: number[]) => ({ t: [0, 1, 2], v })
  const loads = (c: Partial<TankLoads> = {}): TankLoads => ({
    source: 'tankLoads.csv', rows: 3, force: { value: 12345, t: 1, parts: [1, 2, 3], impact: null }, moment: { value: 678, t: 2, impact: null }, frictionShare: 1e-4, gasLeftOut: null,
    balance: { worst: 0.004, window: 1, at: 2, run: 0.001, by: 'program' }, whole: [curve([1, 2, 3]), curve([4, 5, 6]), curve([-12000, -11000, -10000])],
    walls: [{ name: 'portWall', place: 'port', plate: null, impact: null, force: [curve([0, 0, 0]), curve([7, 8, 9]), curve([0, 0, 0])] }, { name: 'baffle0', place: 'plate', plate: 1, impact: null, force: [curve([0, 0, 0]), curve([0, 0, 0]), curve([0, 0, 0])] }], ...c,
  })
  const point = (c: Partial<TankPressure> = {}): TankPressure => ({ name: 'P1', largest: { value: 10400, t: 1 }, steps: 3, lasts: 0.004, peaks: 20, tenth: 3700, impulse: 95, impulseLasts: 0.12, impact: 'steps', curve: curve([0, 10400, 100]), ...c })
  const result = (c: Partial<TankResult>): TankResult => ({
    kind: 'fast', dir: 'cases/a_ultrafast', nearBreaking: false, source: 'cases/a_ultrafast/tankHistory.csv', history: { columns: ['t'], rows: [[0], [2]], total: 2 } as TankResult['history'], reached: 2, endTime: 2, state: 'whole', runId: null, stale: false, said: [], broke: false, liquidMass: 400, viewer: null, boilOff: null, walls: null, loads: null, pressures: null, made: null, gentle: false, mixing: null, ...c,
  })
  const show = (c: Partial<TankResult>, t = ko, ownPeriod: TankResultsReply['ownPeriod'] = null) => {
    const data: TankResultsReply = { path: 'cases/a.jsonc', axes: [0, 1, 2], flat: false, liquid: 'water', shaped: false, plates: [], ownPeriod, results: [result(c)], verify: null, still: null, ways: null }
    return renderToStaticMarkup(<TankResultsView data={data} other={null} t={t} onOpenFile={() => {}} onView={() => {}} />)
  }

  it('GUI-20 C587: in a tank with plates the own period that hits and forces go by is said to have them in it, or not', () => {
    for (const [t, counted, plain] of [[ko, /칸막이까지 셈한 값/, /칸막이를 빼고 셈한 값/], [en, /own period with the baffles/, /own period without the baffles/]] as const) {
      expect(text(show({ loads: loads() }, t, 'counted'))).toMatch(counted)
      expect(text(show({ loads: loads() }, t, 'plain'))).toMatch(plain)
      expect(show({ loads: loads() }, t)).not.toContain('tank-load-period')
      expect(show({}, t, 'plain')).not.toContain('tank-load-period')
    }
  })

  it('the largest force and moment with their times, and curves for the whole tank or a wall', () => {
    const html = show({ loads: loads() })
    expect(text(html)).toMatch(/가장 큰 힘 12\.35 kN \( ?1 s ?\)/)
    expect(text(html)).toMatch(/가장 큰 모멘트 678 N·m \( ?2 s ?\)/)
    for (const id of ['force-along', 'force-across', 'force-up']) expect(html).toContain(`data-testid="tank-plot-${id}"`)
    expect(html).toContain('<option value="portWall">왼쪽 벽 (좌현) (portWall)</option>')
    expect(html).toContain('칸막이 1</option>')
    expect(show({})).not.toContain('tank-load')
    expect(html).not.toMatch(/tank-(force|moment)-hit|설계 값/)
    for (const impact of ['steps', 'broke', 'short'] as const) {
      expect(text(show({ loads: loads({ moment: { value: 678, t: 2, impact } }) }))).toMatch(/가장 큰 모멘트: 파도가 부딪힌.*인용하지 마세요/)
      expect(show({ loads: loads({ force: { value: 9, t: 2, parts: [9, 0, 0], impact } }) }).match(/설계 값이 아닙니다/g)).toHaveLength(3)
    }
    const unsure = show({ loads: loads({ force: { value: 9, t: 2, parts: [9, 0, 0], impact: 'noPeriod' } }), pressures: { source: 'p', rows: 3, points: [point({ impact: 'noPeriod' })] } }, en)
    expect(text(unsure).match(/cannot be told.*?do not design by it or quote it/g)).toHaveLength(2)
    expect(text(unsure)).not.toMatch(plain)
  })

  it('a plot has a scale: never one tick alone', () => {
    expect(ticks(1450, 2650, 4)).toEqual([1500, 2000, 2500])
    // Noise beside a force of 1000 N stays small.
    const noise = [{ name: 'a', kind: 'fast' as const, other: false, x: [0, 1], y: [-0.1, 0.1] }]
    expect([range(noise, 'y', 10), range(noise, 'y')]).toEqual([[-5, 5], [expect.closeTo(-0.108, 9), expect.closeTo(0.108, 9)]])
  })

  it('says that the weight of the liquid is in the force', () => {
    expect(text(show({ loads: loads() }))).toContain('액체의 무게도')
    expect(text(show({ loads: loads() }, en))).toContain('weight of the liquid is in it')
  })

  it('says whether the forces add up, and that the gas of a closed tank is left out', () => {
    expect(text(show({ loads: loads() }))).toContain('힘의 합이 맞습니다')
    const bad = show({ loads: loads({ balance: { worst: 0.034, window: 1, at: 2, run: 0.001, by: 'program' } }) })
    expect(text(bad)).toMatch(/맞지 않습니다.*3\.4 %.*쓰지 마세요/)
    expect(bad).toMatch(/notice-card warning" data-testid="tank-force-sum"/)
    const closed = text(show({ loads: loads({ gasLeftOut: { first: 101325, last: 120000, least: 101325, most: 120000 } }) }))
    expect(closed).toMatch(/기체 자체의 압력은.*들어 있지 않습니다.*1\.0\d+ ~ 1\.2 bar/)
    expect(text(show({ loads: loads() }))).not.toContain('밀폐 탱크라서')
    expect(text(show({ loads: loads() }))).toMatch(/마찰.*쓰지 마세요/)
  })

  it('a peak of a hit never stands without its words, the mean of the highest tenth and the impulse', () => {
    const html = show({ pressures: { source: 'p', rows: 3, points: [point(), point({ name: 'P2', impact: null, steps: 400, largest: { value: 4000, t: 1 } })] } })
    const [hit, calm] = [html.slice(html.indexOf('tank-pressure-P1'), html.indexOf('tank-pressure-P2')), html.slice(html.indexOf('tank-pressure-P2'), html.indexOf('tank-impact-why'))]
    expect(text(hit)).toMatch(/10\.4 kPa.*3스텝.*3\.7 kPa.*95 Pa·s/)
    expect(text(hit)).toMatch(/커지므로 설계 값으로 쓰거나 인용하지 마세요/)
    expect(text(calm)).not.toContain('설계 값')
    expect(text(html)).toContain('설계 값이 아닙니다')
    expect(show({ pressures: { source: 'p', rows: 3, points: [point({ impact: null })] } })).not.toContain('tank-impact-why')
    expect(text(show({ loads: loads({ gasLeftOut: { first: 1e5, last: 1e5, least: 1e5, most: 1e5 } }), pressures: { source: 'p', rows: 3, points: [point()] } }, en))).not.toMatch(plain)
  })
})
