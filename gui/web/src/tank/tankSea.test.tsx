// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-09 part C: the page tells the own period each way and a run that is too short before its start, and takes a sea.
import { newTankForm, parseTankMap, parseTankRao, TANK_RAO_FORMAT, tankMapWays, withTankSea, type TankForm, type TankMapReply, type TankSeaReply } from '@cfd/shared'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import type { Translate } from '../app/hooks'
import { tx, type UiKey } from '../i18n/extra'
import { MotionCard } from './TankFormView'
import { TankMapSetup, TankMapView, type TankMapSetupProps } from './TankMapTab'
import { SeaDrawing } from './TankSea'

const ko = ((k: UiKey, p?: Record<string, string | number>) => tx('ko', k, p)) as Translate
const en = ((k: UiKey, p?: Record<string, string | number>) => tx('en', k, p)) as Translate
const text = (html: string) => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ')
const box: TankForm = { ...newTankForm(), endTime: 10 }
const sea = (over: Parameters<typeof withTankSea>[1] = {}, endTime = 900): TankForm => ({ ...box, endTime, motion: withTankSea(box, { Hs: 4, Tp: 9, heading: 90, rao: 'ship.txt', ...over }) })

describe('the own period of a row', () => {
  const T = (L: number) => (2 * Math.PI) / Math.sqrt(9.81 * (Math.PI / L) * Math.tanh((Math.PI * 0.5) / L))
  const render = (t: Translate, over: { form?: TankForm | null; natural?: number; stale?: boolean } = {}) => {
    const table = parseTankMap(`run,fill,trust,warnings,naturalPeriod,largestForce,error\n0,0.5,yes,,${over.natural ?? T(2)},5,\n`)
    const data = { path: 'c.jsonc', dir: 'c_map', source: 'c_map/map.csv', table, report: null, runId: null, asked: null, state: 'whole', wanted: 1, progress: null, stale: over.stale ?? false, error: null } as TankMapReply
    const html = renderToStaticMarkup(<TankMapView data={data} form={over.form === undefined ? box : over.form} busy={false} t={t} onOpen={() => {}} onOpenFile={() => {}} />)
    return text(html.slice(html.indexOf('data-testid="tank-map-detail"')))
  }
  it('a box: both ways, each with its size, and that the shorter way is quicker', () => {
    expect(render(ko)).toMatch(new RegExp(`앞뒤로\\(2 m\\) 출렁이는 주기 ${T(2).toPrecision(3)} s 액체가 좌우로\\(1 m\\) 출렁이는 주기 ${T(1).toPrecision(3)} s.*짧은 쪽으로 출렁이는 주기가 더 짧습니다.*롤과 좌우 이동은 좌우로`))
    expect(render(en)).toMatch(new RegExp(`fore and aft \\(2 m\\) ${T(2).toPrecision(3)} s .*side to side \\(1 m\\) ${T(1).toPrecision(3)} s.*shorter way of the tank the period is shorter`))
  })
  it('no box, or not the tank that was run: the program’s number alone, said to be the longest way’s', () => {
    for (const over of [{ form: { ...box, shape: 'cylinder' } as TankForm }, { natural: 3 }, { form: null }, { stale: true }]) {
      expect(render(ko, over)).toMatch(/스스로 출렁이는 가장 긴 주기 .*가장 긴 쪽으로 출렁이는 주기입니다. 짧은 쪽으로는 이보다 짧은/)
      expect(render(ko, over)).not.toContain('좌우로(1 m)')
    }
  })
})

describe('before the start of a map', () => {
  const render = (form: TankForm, over: Partial<TankMapSetupProps> = {}, t = ko) =>
    renderToStaticMarkup(<TankMapSetup form={form} ranges={tankMapWays(form).slice(0, 2)} verify="none" check={null} dirty={false} load={null} disabled={null} t={t} onRanges={() => {}} onVerify={() => {}} onStart={() => {}} {...over} />)
  it('a run under five own periods is told, with how many fills and the end time that would do; the start stays open', () => {
    const html = render({ ...box, endTime: 1 })
    expect(text(html).replaceAll('&quot;', '"')).toMatch(/계산 시간 1초로는 채움 8가지 가운데 8가지에서 .*"믿을 수 없음"으로 나옵니다\. 계산 시간을 \d+초 이상으로/)
    expect(html).not.toMatch(/disabled=""[^>]*data-testid="tank-map-start"/)
    const long = Number(/계산 시간을 (\d+)초 이상/.exec(text(html))![1])
    expect(render({ ...box, endTime: long })).not.toContain('tank-map-short')
    expect(text(render({ ...box, endTime: 1 }, {}, en))).toMatch(/at 8 of the 8 fills/)
  })
  it('a sea: its ways, its length, and the ship of the first combination', () => {
    const check = { ran: true, ok: true, lines: [], runs: 5, bad: 0, short: null, sea: { significant: { surge: 0, sway: 1, heave: 1, roll: 5.21, pitch: 0.31, yaw: 0 }, acceleration: 1.32, at: 512, peaks: 100 } }
    const html = render(sea(), { ranges: tankMapWays(sea()).slice(4), check })
    expect(html).not.toContain('tank-map-short')
    for (const id of ['Hs', 'Tp', 'heading', 'seed']) expect(html).toContain(`data-testid="tank-map-vof.motion.spectrum.${id}"`)
    expect(text(html)).toMatch(/첫 조합에서 배가 이렇게 움직입니다.*5\.21°.*0\.31°.*1\.32 m\/s²/)
    expect(text(render(sea({}, 90), { ranges: tankMapWays(sea()).slice(4) }))).toMatch(/90초는 파도 100개보다 짧습니다.*900초 이상이면/)
    expect(render(sea({ seed: null }))).toContain('tank-map-no-seed')
    // The accurate program can check it: verify hands it the motion.
    expect(html).not.toMatch(/disabled=""[^>]*data-value="vof"/)
  })
  it('the mean and the spread over the seeds, never one seed’s value alone', () => {
    const table = parseTankMap(['run,vof.motion.spectrum.Hs,vof.motion.spectrum.seed,trust,warnings,largestForce,lengthInTp,error', '0,2,1,yes,,10,100,', '1,2,2,yes,,14,100,', '2,2,3,no,underHundredTp,12,100,'].join('\n'))
    const data = { path: 'c.jsonc', dir: 'c_map', source: 'c_map/map.csv', table, report: null, runId: null, asked: null, state: 'whole', wanted: 3, progress: null, stale: false, error: null } as TankMapReply
    const html = renderToStaticMarkup(<TankMapView data={data} busy={false} t={ko} onOpen={() => {}} onOpenFile={() => {}} />)
    expect(text(html.slice(html.indexOf('data-testid="tank-map-spread"')))).toMatch(/씨앗에 따른 흩어짐.*2 m 3 12 2 10 14/)
    expect(html).toMatch(/aria-label="[^"]*파도 100개보다 짧은 계산입니다/)
    expect(text(html)).toMatch(/파도 몇 개 분량인가\(피크 주기로\) 100/)
  })
})

describe('the sea in the form', () => {
  const whole = parseTankRao(TANK_RAO_FORMAT)
  const file = { name: 'ship.txt', rao: whole.ok ? whole.rao : null, fault: null }
  const reply = (over: Partial<TankSeaReply> = {}): TankSeaReply => ({ files: [file], ship: file, said: null, lines: [], refused: null, ...over })
  const render = (form: TankForm, r: TankSeaReply | null, t = ko) => renderToStaticMarkup(<MotionCard form={form} isNew t={t} onChange={() => {}} sea={{ reply: r, onAgain: () => {} }} />)
  it('is a third kind of motion, and hides the harmonics', () => {
    expect(render(box, null)).not.toContain('data-testid="tank-sea"')
    expect(render(box, null)).toMatch(/data-value="sea"/)
    const html = render(sea(), reply())
    expect(html).not.toContain('data-testid="tank-add-roll"')
    for (const id of ['hs', 'tp', 'heading', 'seed', 'ship', 'point', 'drawing']) expect(html).toContain(`data-testid="tank-sea-${id}"`)
  })
  it('without a file it says that nothing is run and what to do; a broken one says why', () => {
    expect(text(render(sea({ rao: null }), reply({ files: [], ship: null })))).toMatch(/작업 폴더에 응답 파일이 없습니다.*응답 파일이 있어야 계산합니다/)
    const bad = { name: 'ship.txt', rao: null, fault: { ko: '3번째 줄: 숫자 14개가 아닙니다', en: 'line 3' } }
    expect(text(render(sea(), reply({ files: [bad], ship: bad })))).toMatch(/ship\.txt \(읽을 수 없음\).*ship\.txt: 3번째 줄/)
    expect(text(render(sea(), reply({ refused: 'heading: 200 degrees' })))).toContain('이 바다를 받지 않습니다: heading: 200 degrees')
  })
  it('the example is no ship’s, a file that says so of itself is told, and the sign of the phase stands there', () => {
    for (const [t, example, madeUp, phase] of [[ko, '실제 어떤 배의 응답도 아닙니다', '지어낸 값이라고 적혀 있습니다', '양수가 파도의 마루보다 앞서는'], [en, 'They are no real ship&#x27;s', 'numbers are made up', 'A positive phase leads the crest']] as const) {
      const said = text(render(sea(), reply(), t))
      for (const w of [example, madeUp, phase]) expect(said).toContain(w)
    }
    expect(text(render(sea(), reply(), en))).not.toMatch(/[가-힣]|tank\.[a-z]/)
  })
  it('shows the ship in the sea, and offers a run that is long enough', () => {
    const said = { significant: { surge: 0, sway: 1, heave: 1, roll: 5.21, pitch: 0.31, yaw: 0 }, acceleration: 1.32, at: 5, peaks: 10 }
    expect(text(render(sea({}, 90), reply({ said })))).toMatch(/롤\), 유의값 5\.21° .*피치\), 유의값 0\.31° .*1\.32 m\/s².*파도 100개\(900초\)로/)
    expect(render(sea(), reply())).not.toContain('tank-sea-long')
  })
  it('draws the waves on the side they come from', () => {
    const tip = (h: number) => /M([\d.]+),([\d.]+) L([\d.]+),([\d.]+)/.exec(renderToStaticMarkup(<SeaDrawing heading={h} t={en} />))!.slice(1).map(Number)
    const [x0, y0, x1, y1] = tip(90) // from starboard: below, going up
    expect([x0, x1, y0 > 60, y1 < y0]).toEqual([90, 90, true, true])
    const [a0, , a1] = tip(180) // from ahead: on the right, going left
    expect(a0 > 90 && a1 < a0).toBe(true)
  })
})
