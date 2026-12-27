// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-12: the button to the liquid's own period, its undo, and the map from standing still to there, as they are on the page.
import { newTankForm, tankOwnKey, type TankOwn, tankExample, tankMapRuns, tankMapToOwn, tankShortRun, withTankOwnPeriod, type TankForm } from '@cfd/shared'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import type { Translate } from '../app/hooks'
import { tx, type UiKey } from '../i18n/extra'
import { estimateText, TankFormView } from './TankFormView'
import { TankMapSetup } from './TankMapTab'
import { pressed, takeBack } from './tankPress'

const ko = ((k: UiKey, p?: Record<string, string | number>) => tx('ko', k, p)) as Translate
const en = ((k: UiKey, p?: Record<string, string | number>) => tx('en', k, p)) as Translate
const text = (html: string) => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ')
const ship = tankExample('shipHydrogen').form
const button = (html: string, id: string) => new RegExp(`<button[^>]*data-testid="${id}"[^>]*>`).exec(html)?.[0] ?? null
const one = { amplitude: 1, period: 9, phase: 0 }

describe('on the motion', () => {
  const show = (f: TankForm, t = ko) => renderToStaticMarkup(<TankFormView form={f} isNew t={t} onChange={() => {}} />)
  it('a button with the period on each motion and the honest line; pressed, it says that it is there', () => {
    const html = show(ship)
    expect(button(html, 'tank-to-own-roll-0')).not.toContain('disabled')
    expect(text(html)).toMatch(/액체의 고유 주기로 맞추기 \(3\.27초\).*\(6\.44초\).*두 배 안팎.*열 배 넘게 적게/)
    const there = show(withTankOwnPeriod(ship, 'roll', 0), en)
    expect(button(there, 'tank-to-own-roll-0')).toContain('disabled')
    expect(text(there)).toMatch(/at the liquid&#x27;s own period \(3\.27 s\).*factor of two at best.*ten times too low/)
    expect(text(there)).not.toMatch(/tank\.toOwn/)
  })
  it('G2: disabled with its reason, or absent with it', () => {
    const f = { ...ship, motion: { ...ship.motion!, moves: { ...ship.motion!.moves, heave: [one] } } }
    expect(button(show(f), 'tank-to-own-heave-0')).toContain('disabled')
    expect(text(show(f))).toContain('액체를 한쪽으로 밀지 않아')
    expect(button(show({ ...f, level: null }), 'tank-to-own-roll-0')).toContain('disabled')
    expect(text(show({ ...f, level: null }, en))).toContain('no free surface')
    // GUI-18: where the file sets the start there is a surface; only its height is not known here.
    const set = { ...f, startAsWritten: true, level: null }
    expect(button(show(set), 'tank-to-own-roll-0')).toContain('disabled')
    expect(text(show(set))).toMatch(/액체의 처음 모양을 파일이 여러 영역으로 정해/)
    expect(text(show(set, en))).toMatch(/The file sets the start of the liquid in regions/)
    for (const t of [ko, en]) expect(text(show(set, t))).not.toMatch(/자유 수면이 없어|no free surface/)
    const table = show({ ...ship, motion: { ...ship.motion!, table: 'm.csv' } })
    expect([table.includes('tank-to-own-roll'), text(table).includes('표에 적혀 있어')]).toEqual([false, true])
    const sea = show({ ...ship, motion: { ...ship.motion!, sea: { rao: null, Hs: 2, Tp: 8, heading: 90, seed: 1, gamma: null, duration: null } as unknown as NonNullable<TankForm['motion']>['sea'] } })
    expect([sea.includes('tank-to-own-roll'), sea.includes('data-testid="tank-to-own-sea"')]).toEqual([false, true])
  })
  it('the time told is that of the new setting', () => {
    const next = withTankOwnPeriod(ship, 'roll', 0)
    expect(estimateText(next, ko)).not.toBe(estimateText(ship, ko))
    expect(show(next)).toContain(estimateText(next, ko))
  })
})

describe('taking a press back', () => {
  it('gives the very form before it, press by press, also after a save; not once something else was changed', () => {
    const brief = { ...ship, endTime: 5 }
    const own = withTankOwnPeriod(brief, 'roll', 0)
    const long = { ...own, endTime: tankShortRun(own)!.end }
    let all = pressed([], brief, own)
    all = pressed(all, own, long)
    // The server hands back an equal form.
    const first = takeBack(all, structuredClone(long))!
    expect(first.form).toBe(own)
    expect(takeBack(first.rest, own)!.form).toBe(brief)
    expect(takeBack(first.rest, brief)).toBeNull()
    expect(takeBack(all, { ...long, name: 'other' })).toBeNull()
    // A press after another change starts anew.
    expect(pressed(all, { ...long, endTime: 80 }, own)).toHaveLength(1)
  })
})

describe('C481: a tank with plates', () => {
  const plated: TankForm = { ...ship, baffles: [{ normal: 'across', at: 0, min: null, max: null, holes: [{ centre: [0, 0, 1], radius: 0.5 }] }] }
  const counted: TankOwn = { key: tankOwnKey(plated), along: 6.44, across: 5.55, longest: 6.44, plain: [] }
  const show = (f: TankForm, own: TankOwn | null, t = ko) => renderToStaticMarkup(<TankFormView form={f} isNew t={t} onChange={() => {}} counted={own} />)
  it('until the program has said it the period is that without them and is called that; then the form, the press and the map take the new one', () => {
    const before = show(plated, null)
    expect(text(before)).toMatch(/좌우로 3\.27 s 칸막이는 빼고 셈한 값/)
    expect(text(before)).toContain('맞추기 (3.27초)')
    const after = show(plated, counted)
    expect(text(after)).toMatch(/좌우로 5\.55 s 칸막이까지 셈한 값/)
    expect(text(after)).toContain('맞추기 (5.55초)')
    expect(text(show(plated, counted, en))).toMatch(/side to side 5\.55 s with the baffles/)
    expect(text(show(plated, { ...counted, across: 3.27, plain: ['across'] }, en))).toMatch(/side to side 3\.27 s without the baffles.*6\.44 s with the baffles/)
    // Said of another tank it is not taken.
    expect(text(show({ ...plated, level: plated.level! * 0.9 }, counted))).not.toContain('5.55')
    expect(show(ship, null)).not.toContain('tank-own-plates')
    const map = renderToStaticMarkup(<TankMapSetup form={plated} counted={counted} ranges={[]} verify="none" check={null} dirty={false} load={null} disabled={null} t={ko} onRanges={() => {}} onVerify={() => {}} onStart={() => {}} />)
    expect(text(map)).toContain('고유 주기 5.55초')
  })
})

it('C572: where the file sets the start, or there is no surface, there is no box of periods without one', () => {
  const show = (f: TankForm) => renderToStaticMarkup(<TankFormView form={f} isNew t={ko} onChange={() => {}} />)
  expect(show(ship)).toContain('tank-own-period')
  for (const f of [{ ...ship, startAsWritten: true, level: null }, { ...ship, level: null }]) {
    const html = show(f)
    expect(html).not.toContain('tank-own-period')
    expect(text(html)).not.toContain('액체가 스스로 출렁이는 주기')
    // Why there is none stands with the button.
    expect(html).toContain('tank-to-own-why-roll-0')
  }
})

describe('on the page of the map', () => {
  const show = (f: TankForm, t = ko, on: (n: number) => void = () => {}) => renderToStaticMarkup(<TankMapSetup form={f} ranges={tankMapToOwn(f).maps[0]?.ranges ?? []} verify="none" check={null} dirty={false} load={null} disabled={null} t={t} onRanges={(r) => on(tankMapRuns(r, f))} onVerify={() => {}} onStart={() => on(-1)} />)
  it('says the runs and the time before anything starts, and what is held still', () => {
    const html = show(ship)
    expect(text(html)).toMatch(/롤\): 잔잔할 때부터 고유 주기까지 \(고유 주기 3\.27초, 12개, [\d.]+(초|분)?~[\d.]+(초|분)\)/)
    expect(text(html)).toMatch(/계산은 "모두 돌리기"를|계산은 &quot;모두 돌리기&quot;를/)
    expect(text(html)).toMatch(/나머지 움직임은 크기 0.*두 배 안팎.*5배까지/)
    // Filled in, the plan of the map itself says the same number.
    expect(text(html)).toContain('조합 12개')
    const other = text(show({ ...ship, motion: { ...ship.motion!, moves: { ...ship.motion!.moves, pitch: [] } } }, en))
    expect(other).toContain('From gentle to its own period (own period 3.27 s, 12 runs, ')
    expect(other).not.toMatch(/[가-힣]|tank\.(map|toOwn)|held at size 0/)
  })
  it('without one it says why', () => {
    expect(text(show({ ...ship, startAsWritten: true, level: null }, en))).toMatch(/The file sets the start of the liquid in regions/)
    expect(text(show({ ...ship, motion: null }))).toContain('탱크가 움직이지 않습니다')
    expect(text(show({ ...ship, motion: { ...ship.motion!, table: 'm.csv' } }, en))).toContain('The motion is in a table')
    expect(show(newTankForm())).toContain('tank-map-to-own-roll')
  })
})
