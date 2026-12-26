// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
import { newTankForm, tankNotes, withTankSea, type RunInfo, type RunPace, type RunSpeed, type TankForm } from '@cfd/shared'
import { describe, expect, it } from 'vitest'
import { tx, type UiKey } from '../../i18n/extra'
import { estimateNote, estimateText, LongEnough } from '../../tank/TankFormView'
import { progressText } from './RunProgress'

const T = (l: 'ko' | 'en') => (k: UiKey, v?: Record<string, string | number>) => tx(l, k, v)
const at = Date.parse('2026-12-26T10:00:00Z')
const run = (pace: RunPace | null, over: Partial<RunInfo> = {}) => ({ status: 'running', time: 4, endTime: 10, iter: 40, targetIter: null, startedAt: new Date(at - 90_000).toISOString(), beganAt: new Date(at - 60_000).toISOString(), endedAt: null, pace, ...over }) as RunInfo
const pace: RunPace = { at, done: 4, unit: 's', quick: 0.1, slow: 0.1, gap: 1000 }

describe('GUI-14 1: how far a run is, in words', () => {
  it('share, the time left and whose pace it is, the time gone since its process began', () => {
    const say = (r: RunInfo, now = at) => (['ko', 'en'] as const).map((l) => progressText(r, now, T(l), l))
    expect(say(run(pace))).toEqual(['40 % · 약 60초 남음(이 계산의 속도로 잼) · 60초 지남', "40 % · about 60 s left at this run's pace · 60 s gone"])
    expect(say(run({ ...pace, slow: 0.5 }))[0]).toContain('속도가 크게 바뀌는 중')
    expect(say(run(pace), at + 30_000)[0]).toContain('30초째 다음 단계가 나오지 않음')
    expect(say(run(null))[1]).toContain('too early to say')
    expect(say(run({ ...pace, unit: 'steps' }, { endTime: null, targetIter: 10, time: null }))[0]).toContain('최대 60초 남음')
    // No end is known: nothing but the time gone.
    expect(say(run(pace, { endTime: null }))).toEqual(['60초 지남', '60 s gone'])
    expect(say(run(null, { status: 'queued' }))[0]).toBe('차례를 기다리는 중')
  })
})

describe('GUI-14 2 and 5: the tank page', () => {
  const box = newTankForm()
  const cells = box.cells.reduce((n, v) => n * v)
  const timed: RunSpeed = { program: 'ofgpu-ultrafast', card: 'a card', cells, steps: 400, step: 0.02, rest: 3, tank: { round: false, heat: true, pressure: 'DIC' }, endTime: null }
  it('says which time was measured on this computer', () => {
    expect(estimateText(box, T('ko'))).not.toContain('전에 잰 값')
    expect(estimateText(box, T('ko'), [timed])).toMatch(/^빠르게 \S+ \(이 컴퓨터에서 전에 잰 값\), 정확하게 [^(]+$/)
    expect(estimateNote(box, T('ko'), [timed])).toContain('같은 종류의 탱크')
  })
  it('a sea under a hundred peak periods is told to be short, and the end that would do is a press away', () => {
    const sea: TankForm = { ...box, motion: withTankSea(box, { Tp: 9, rao: 'cases/ship.rao' } as never), endTime: 500 }
    expect(tankNotes(sea).map((n) => n.code)).toContain('seaPeaks')
    const pressed: TankForm[] = []
    const at = (endTime: number) => LongEnough({ code: 'seaPeaks', form: { ...sea, endTime }, t: T('ko'), onPress: (f) => pressed.push(f) })
    at(500)!.props.onClick()
    expect(pressed.map((f) => f.endTime)).toEqual([900])
    expect(at(900)).toBeNull()
  })
})
