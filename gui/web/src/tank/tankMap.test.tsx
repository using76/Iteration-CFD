// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-09 part B: the page of the map - its ranges and the time before a start, and what came out.
import { TANK_GENTLE_PRESSURE_MIXED, newTankForm, parseTankMap, tankMapCheck, tankMapWays, type TankForm, type TankMapReply } from '@cfd/shared'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { tx, type UiKey } from '../i18n/extra'
import type { Translate } from '../app/hooks'
import { cardLoad, loadText } from './TankFormView'
import { TankMapBar, TankMapSetup, TankMapView, type TankMapSetupProps } from './TankMapTab'

const ko = ((k: UiKey, p?: Record<string, string | number>) => tx('ko', k, p)) as Translate
const en = ((k: UiKey, p?: Record<string, string | number>) => tx('en', k, p)) as Translate
const text = (html: string) => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ')
const f: TankForm = { ...newTankForm(), motion: { ...newTankForm().motion!, table: null, moves: { surge: [], sway: [], heave: [], roll: [{ amplitude: 4, period: 8, phase: 0 }], pitch: [], yaw: [] } } }

describe('before the start', () => {
  const render = (over: Partial<TankMapSetupProps> = {}, t = ko) =>
    renderToStaticMarkup(<TankMapSetup form={f} ranges={tankMapWays(f).slice(0, 2)} verify="none" check={null} dirty={false} load={null} disabled={null} t={t} onRanges={() => {}} onVerify={() => {}} onStart={() => {}} {...over} />)

  it('says how many runs and how long, and the time at the present load where the card tells it', () => {
    expect(text(render())).toMatch(/조합 48개 · 예상 시간 \(어림값\) [\d.]+(초|분)?~[\d.]+(초|분|시간)/)
    expect(text(render())).not.toContain('지금은')
    expect(text(render({ load: 0.85 }))).toMatch(/지금은 다른 프로그램이 그래픽카드의 85 %를 쓰고 있어 약 [\d.]+(초|분)/)
    expect(text(render({ load: 0.5 }, en))).toMatch(/48 combinations .*other programs use 50 % of the graphics card now, so about/)
    expect(text(render({}, en))).not.toMatch(/[가-힣]|tank\.[a-z]/)
  })
  it('a load is one of other programs only while no run of ours is on the card', () => {
    expect([cardLoad({ state: 'ready', load: 97 }), cardLoad({ state: 'ready', load: 0 }), cardLoad({ state: 'busy', load: 97 }), cardLoad({ state: 'absent', load: null }), cardLoad(null)]).toEqual([0.97, null, null, null, null])
    expect(loadText(0.97, 200, en)).toMatch(/the estimate can be far off/)
  })
  it('shows which fills are run, why a map cannot start, and which conditions cannot be run', () => {
    expect(render()).toContain('data-testid="tank-map-fill"')
    expect(text(render({ ranges: [] }))).toContain('바꿔 볼 값을 하나 이상 고르세요')
    expect(render({ ranges: [] })).toMatch(/disabled=""[^>]*data-testid="tank-map-start"/)
    const check = { ran: true, ok: false, lines: ['fill=0.2: the reason'], runs: 48, bad: 6 } as TankMapSetupProps['check']
    expect(text(render({ check }))).toMatch(/48개 가운데 6개는 돌릴 수 없습니다.*fill=0\.2: the reason/)
    expect(text(render({ dirty: true }))).toContain('저장하고 모두 돌리기')
  })
})

const CSV = ['run,fill,roll.period,trust,warnings,naturalPeriod,time,steps,evaporatedMass,borPerDay,largestForce,error,checkedBy,checkedTo,massApart,verdict',
  '0,0.2,6,yes,,3.1,10,900,0.01,120,1000,,,,,', '1,0.2,8,no,surfaceBroke,3.1,10,900,0.05,600,3000,,vof,10,-0.031,agreesAtEnd', '2,0.5,6,failed,,,,,,,,the reason,,,,', '3,0.5,8,yes,,2.4,10,900,,,2000,,,,,'].join('\n')
const data = (over: Partial<TankMapReply> = {}): TankMapReply => ({
  path: 'cases/t.jsonc', dir: 'cases/t_map', source: 'cases/t_map/map.csv', table: parseTankMap(CSV), report: '# Map', runId: 'r', asked: { over: ['fill=0.2,0.5,0.8', 'roll.period=6,8'], verify: 'vof', cells: null, endTime: null },
  state: 'whole', wanted: 6, progress: null, stale: false, made: { numerics: 13, older: false }, error: null, ...over,
})

describe('what came out', () => {
  const render = (d = data(), t = ko) => renderToStaticMarkup(<TankMapView data={d} busy={false} t={t} onOpen={() => {}} onOpenFile={() => {}} onAgain={() => {}} />)
  const cell = (html: string, y: number, x: number) => new RegExp(`<button[^>]*data-testid="tank-map-cell-${y}-${x}"[^>]*>(.*?)</button>`).exec(html)!

  it('GUI-15: a map of an earlier version of the program says so and offers the same map again', () => {
    const old = { made: { numerics: null, older: true } }
    expect(render(data(old))).toMatch(/data-testid="tank-older".*이전 판의 계산식.*data-testid="tank-again".*tank-map-summary/)
    expect(text(render(data(old), en))).toContain('An earlier version of the program made this result')
    expect(render(data({ ...old, asked: null }))).not.toContain('tank-again')
    expect(render()).not.toContain('tank-older')
  })
  it('GUI-15: the pressure at the end of a shut tank that broke for less than half of the time has its caution', () => {
    const at = (share: string) => render(data({ table: parseTankMap(`run,fill,trust,warnings,pressureEnd,brokenShare,error\n0,0.2,yes,,96000,${share},\n1,0.5,yes,,95000,0.9,`) }))
    expect(text(at('0.1'))).toContain('NASA의 액체수소 시험(869번)')
    expect(at('0.1').match(/data-testid="tank-gentle"/g)).toHaveLength(1)
    expect(at('0.6')).not.toContain('tank-gentle')
    // With another figure on the map it stands above the chosen condition, which has the pressure too.
    expect(render(data({ table: parseTankMap('run,fill,trust,warnings,evaporatedMass,pressureEnd,brokenShare,error\n0,0.2,yes,,1,96000,0,') }))).toMatch(/data-testid="tank-gentle".*tank-map-detail/)
  })
  it('GUI-16: a map with what waves mix shows it as a figure, not as a value that was varied, and its caution is of that law', () => {
    const table = parseTankMap('run,fill,trust,warnings,pressureEnd,brokenShare,layerMixing,error\n0,0.2,yes,,96000,0,2.5,\n1,0.5,yes,,95000,0,3.1,')!
    expect(table.axes).toEqual(['fill'])
    const html = text(render(data({ table })))
    expect(html).toContain(TANK_GENTLE_PRESSURE_MIXED.ko.slice(0, 60))
    expect(html).toContain('파도가 섞은 온도층')
    expect(text(render(data({ table: parseTankMap('run,fill,trust,warnings,pressureEnd,brokenShare,layerMixing,error\n0,0.2,yes,,96000,0,,') })))).not.toContain(TANK_GENTLE_PRESSURE_MIXED.ko.slice(0, 60))
  })
  it('a cell: the figure, the worst marked, an untrusted one hatched and starred; without a figure it is empty, never zero', () => {
    const html = render()
    // Three fills across, two periods down.
    expect(text(cell(html, 0, 0)[1]).trim()).toBe('120')
    expect(cell(html, 1, 0)[0]).toMatch(/class="tank-map-cell h12 untrusted worst on"/)
    expect(text(cell(html, 1, 0)[1])).toMatch(/600 \*.*가장 큼/)
    expect(cell(html, 1, 0)[0]).toMatch(/aria-label="600 %, 가장 큼, 값을 그대로 믿을 수 없습니다: 수면이 부서졌습니다/)
    expect(text(cell(html, 0, 1)[1])).toContain('실패')
    for (const [y, x] of [[1, 1], [0, 2], [1, 2]]) expect(cell(html, y, x)[1]).toBe('')
    expect(cell(html, 0, 2)[0]).toContain('아직 풀지 않음')
  })
  it('UF-11: a trusted row may carry a warning: a note on its card, no star, not counted; plates ask the program for the period', () => {
    const csv = ['run,fill,trust,warnings,evaporatedMass,breakingRatio,liquidHeight,error', '0,0.3,yes,nearBreaking,2,0.7,0.24,', '1,0.6,yes,,1,0.1,,'].join('\n')
    const html = render(data({ table: parseTankMap(csv), wanted: 2 }))
    expect(html).toMatch(/<p class="tank-hint" data-code="nearBreaking">수면이 부서지지는 않았지만/)
    expect(cell(html, 0, 0)[0]).not.toContain('untrusted')
    expect(text(cell(html, 0, 0)[1])).not.toContain('*')
    expect(text(html)).not.toMatch(/믿을 수 없는 조건|개는 (그대로 )?믿/)
    const lines = ['  natural period, fill=0.3 (0.24 m high): 1.6614 s; the run is 7.2 of them', '  natural period, fill=0.6 (0.4 m high): 13.1 s; the run is 2.2 of them, fewer than 5', '  natural period, fill=0.9 (0.7 m high): none', '3 of 3 can be run']
    const check = tankMapCheck({ ran: true, ok: true, lines })
    expect(check).toMatchObject({ runs: 3, bad: 0, lines: [], short: { n: 1, of: 3, end: 66 } })
    const plated = { ...f, baffles: [{ axis: 'x', at: 1, from: [0, 0], to: [1, 0.3] }] as unknown as TankForm['baffles'] }
    const setup = (c: typeof check | null) => renderToStaticMarkup(<TankMapSetup form={plated} ranges={[{ name: 'fill', from: 0.3, to: 0.9, count: 3 }]} verify="none" check={c} dirty={false} load={null} disabled={null} t={ko} onRanges={() => {}} onVerify={() => {}} onStart={() => {}} />)
    expect(setup(null)).not.toContain('tank-map-short')
    expect(text(setup(check))).toMatch(/3.*1.*66초 이상|66/)
    expect(setup(check)).toContain('tank-map-short')
    expect(tankMapCheck({ ran: true, ok: true, lines: ['3 of 3 can be run'] }).short).toBeNull()
  })
  it('GUI-11: times standing still, with its caveats beside it; the ranges say how to get it', () => {
    const table = parseTankMap(CSV)!
    const html = render(data({ table: { ...table, rows: table.rows.map((r, i) => ({ ...r, figures: { time: 10, ...(i ? { timesStill: 2 + i } : {}) } })) } }))
    expect(text(cell(html, 1, 0)[1])).toMatch(/^ *3 /)
    expect(html).toContain('data-testid="tank-map-still-note"')
    const setup = (over: Partial<TankMapSetupProps>) => renderToStaticMarkup(<TankMapSetup form={f} ranges={tankMapWays(f)} verify="none" check={null} dirty={false} load={null} disabled={null} t={en} onRanges={() => {}} onVerify={() => {}} onStart={() => {}} {...({} as object)} {...over} />)
    expect(setup({})).toContain('tank-map-from-still')
    expect(setup({ ranges: [{ name: 'roll.amplitude', from: 0, to: 6, count: 3 }] })).not.toContain('tank-map-from-still')
    expect(setup({ form: { ...f, evaporation: null } })).not.toContain('tank-map-from-still')
  })
  it('the evaporation drawn out to a day never stands without the sentence that it is no voyage’s', () => {
    for (const [t, words] of [[ko, /10초 동안의 평균.*어떤 항해의 증발률\(BOR\)도 아니니/], [en, /mean of 10 s drawn out to a day.*no voyage&#x27;s boil-off/]] as const) {
      const html = render(data(), t)
      expect(html).toContain('data-testid="tank-map-bor-note"')
      expect(text(html)).toMatch(words)
      expect(html).toContain('data-testid="tank-map-bor"')
    }
    expect(text(render(data(), en)).replace('Map', '')).not.toMatch(/[가-힣]|tank\.[a-z]/)
  })
  it('the chosen condition: why it is not to be trusted, the second opinion, and its tank', () => {
    const html = render()
    const detail = text(html.slice(html.indexOf('data-testid="tank-map-detail"')))
    expect(detail).toMatch(/20 %.*8 s.*수면이 부서졌습니다.*정확한 계산과 견줌 ?: ?맞음 ?, 증발량 차이 3\.1 %/)
    expect(detail).toContain('설계값으로 쓰지 마세요')
    expect(html).toMatch(/data-testid="tank-map-open"/)
    expect(text(html.slice(html.indexOf('data-testid="tank-map-checked"'))).slice(0, 80)).toMatch(/다시 계산한 조건: +20 %, 8 s/)
    const stale = render(data({ stale: true }))
    expect(text(stale)).toContain('고치기 전 탱크의 결과입니다')
    expect(stale).toMatch(/disabled=""[^>]*data-testid="tank-map-open"/)
  })
  it('one value alone is one line, and nothing is shown of a table that is not there', () => {
    const one = parseTankMap(['run,fill,trust,warnings,largestForce,error', '0,0.2,yes,,5,', '1,0.5,yes,,9,'].join('\n'))
    const html = render(data({ table: one, asked: { over: ['fill=0.2,0.5'], verify: 'none', cells: null, endTime: null }, wanted: 2 }))
    expect(html).not.toContain('tank-map-down')
    expect(html).toContain('data-testid="tank-map-peak-note"')
    expect(text(cell(html, 0, 1)[1])).toMatch(/9/)
    expect(render(data({ table: null }))).toBe('')
  })
})

it('a running map shows how far it is with the program’s own time left, and that the page may be closed', () => {
  const bar = (progress: TankMapReply['progress']) => text(renderToStaticMarkup(<TankMapBar data={data({ state: 'running', progress })} t={ko} />))
  expect(bar({ done: 12, total: 40, left: 300, checking: false })).toMatch(/40개 가운데 12개 끝남 · 약 5분 남음\. 이 화면을 닫아도 계속 돕니다/)
  expect(bar({ done: 40, total: 40, left: null, checking: true })).toContain('중요한 조건을 다시 계산하는 중')
})

it('GUI-19: the bar is the rows alone, and not the condition a line names; the checks have no share', () => {
  const bar = (progress: TankMapReply['progress'], part: string, t: typeof ko) => renderToStaticMarkup(<TankMapBar data={data({ state: 'running', progress })} part={part} t={t} />)
  const [rows, checks] = [{ done: 3, total: 12, left: 23, checking: false }, { done: 12, total: 12, left: null, checking: true }]
  const half = bar(rows, 'run 4 of 12', ko)
  expect(half).toContain('width:25%')
  expect(text(half)).toMatch(/12개 가운데 3개 끝남 · 약 23초 남음\. 이 화면을/)
  expect(text(bar(rows, 'run 4 of 12', en))).toMatch(/3 of 12 done · about 23 s left\. It goes on/)
  const checking = bar(checks, 'check 1 of 2, the finer cells', ko)
  expect(checking).toContain('indeterminate')
  expect(text(checking)).toMatch(/중요한 조건을 다시 계산하는 중 \(확인 2개 중 1번째, 더 잘게 나눈 칸\)\. 이 화면을/)
  expect(text(bar(checks, 'check 1 of 2, the finer cells', en))).toMatch(/Computing the important ones again \(check 1 of 2, finer cells\)\. It goes on/)
  // The run may be a moment ahead of the table that was read, and the other way round.
  expect(text(bar(checks, 'run 12 of 12', ko))).not.toContain('12번째')
})
