// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
import { NO_MONITOR, type FieldInfo, type MonitorCaseReply, type MonitorResultsReply, type MonitorSpec, type RunInfo } from '@cfd/shared'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { tx, type UiKey } from '../i18n/extra'
import { fieldOptions } from '../viewer/ui/Toolbar'

const T = (l: 'ko' | 'en') => (k: UiKey, v?: Record<string, string | number>) => tx(l, k, v)
const field = (name: string, components: 1 | 3) => ({ name, components }) as FieldInfo

const reply: MonitorCaseReply = {
  path: 'cases/a.jsonc', file: 'cases/a.jsonc', dictionaries: false, hash: 'h', spec: NO_MONITOR, unread: null, runArgs: { 'ofgpu-vof': [] }, endTime: 1, notes: [],
  facts: {
    programs: [{ name: 'ofgpu-vof', fields: ['U', 'alpha.water', 'p_rgh', 'rho'], steady: false, steadyBy: null, pressure: true, perDensity: false }],
    patches: [{ name: 'left', type: 'wall', carries: true }, { name: 'back', type: 'empty', carries: false }], box: { min: [0, 0, 0], max: [1, 1, 1] }, moving: false, vent: false, twoPhase: true,
  },
}
const spec: MonitorSpec = { probes: [{ name: 'p1', point: [2, 0, 0], fields: ['U'], interval: 1 }], forces: [{ name: 'hull', patches: ['left'], about: [0, 0, 0], pressure: 'full', interval: 1, reference: null }], average: { from: 0.2, fields: ['U'], variance: true } }

describe('GUI-13 5: averages in the viewer\'s field list', () => {
  it('have names a reader knows', () => {
    const of = (l: 'ko' | 'en') => fieldOptions(l, [field('UMean', 3), field('pMean', 1), field('UVar_xx', 1), field('TVar', 1)]).map((o) => o.label).join('|')
    expect(of('ko')).toContain('평균 속도')
    expect(of('ko')).toContain('평균 압력')
    expect(of('ko')).toContain('속도 변동 분산 xx')
    expect(of('en')).toContain('Mean velocity')
    expect(of('en')).toContain('Variance of the temperature')
  })
})

describe('GUI-13 2 to 4: the page', () => {
  it('offers the program\'s fields and the case\'s walls, and says a fault beside its entry', async () => {
    const { MonitorSetup } = await import('./MonitorSetup')
    const html = renderToStaticMarkup(<MonitorSetup reply={reply} spec={spec} program="ofgpu-vof" picked={null} t={T('ko')} locale="ko" onSpec={() => undefined} />)
    for (const s of ['액체 비율', 'left', '계수 (Cd, Cl, Cm)', '격자 밖에 있습니다', '빠른 계산']) expect(html).toContain(s)
    expect(html).not.toContain('>back<')
    // Off by default: no reference is asked for.
    expect(html).not.toContain('기준 면적')
    const en = renderToStaticMarkup(<MonitorSetup reply={reply} spec={spec} program="ofgpu-vof" picked={null} t={T('en')} locale="en" onSpec={() => undefined} />)
    expect(en).toContain('Coefficients (Cd, Cl, Cm)')
    expect(en).not.toMatch(/[가-힣]/)
  })

  it('shows figures with the count of periods, the header in words and no # line', async () => {
    const { MonitorResults } = await import('./MonitorResults')
    const stats = { rows: 9, mean: 1.5, least: { value: 1, t: 0.1 }, most: { value: 2, t: 0.3 }, last: { value: 1.2, t: 1 }, swing: { frequency: 2.5, periods: 3 } }
    const curve = (column: string, quantity: string, part: 'all' | 'pressure' | 'friction' | null, unit: string) => ({ column, quantity, part, unit, t: [0, 1], v: [1, 2], stats })
    const r: MonitorResultsReply = {
      path: 'cases/a.jsonc', dir: 'cases/a_jsonc', runId: null, state: 'ended', stale: null, from: null, averages: { from: 0.2, fields: ['U'], variance: true, reached: 1 },
      tables: [{ kind: 'forces', source: 'cases/a_jsonc/forces.csv', program: 'ofgpu-vof', single: false, steady: false, frame: 'tank', perDensity: false, rows: 9, reached: 1, entries: [{ name: 'hull', point: null, patches: ['left'], about: [0, 0, 0], interval: 1, pressure: 'whole', reference: null, cellOnly: [], curves: [curve('Fx_hull', 'Fx', 'all', 'N'), curve('pressureFx_hull', 'Fx', 'pressure', 'N'), curve('frictionFx_hull', 'Fx', 'friction', 'N')] }] }],
    }
    const html = renderToStaticMarkup(<MonitorResults r={r} t={T('ko')} locale="ko" onFrom={() => undefined} onView={() => undefined} />)
    for (const s of ['2.5 Hz', '3주기', '주기가 적어', '탱크와 함께 움직이는', '0.2', '난류 모델', 'forces.csv']) expect(html).toContain(s)
    expect(html).not.toContain('# ')
  })
})

describe('GUI-15: the time before the run', () => {
  it('is told in both languages, with what it leaves open', async () => {
    const { RunExpectedLine } = await import('../components/common/RunProgress')
    const { useUiStore } = await import('../state/uiStore')
    const of = (locale: 'ko' | 'en') => {
      useUiStore.getInitialState().locale = locale
      return renderToStaticMarkup(<RunExpectedLine expected={{ quiet: 32, busy: 62, steps: 300, steady: true, atMost: true }} />)
    }
    const was = useUiStore.getInitialState().locale
    expect(of('ko')).toMatch(/예상 시간.*최대 32~62초 \(반복 300번까지, 이 컴퓨터에서 전에 잰 값\).*바쁘거나/)
    expect(of('en')).toMatch(/Expected time.*at most 32~62 s \(up to 300 iterations, measured on this computer\).*busier/)
    useUiStore.getInitialState().locale = was
    expect(renderToStaticMarkup(<RunExpectedLine expected={null} />)).toBe('')
  })
})

describe('GUI-16: a run in parts', () => {
  it('names the part whose share and time left it gives', async () => {
    const { progressText, RunTook } = await import('../components/common/RunProgress')
    const run = { status: 'running', binary: 'ofgpu-cht', startedAt: new Date(0).toISOString(), endedAt: null, iter: 37, targetIter: 200, endTime: null, time: null, part: 'region die', pace: { at: 60_000, done: 37, unit: 'steps', quick: 1, slow: 1, gap: 2000, part: 'region die' } } as unknown as RunInfo
    expect(progressText(run, 60_000, T('ko'), 'ko')).toMatch(/^region die: 18 % · 이 부분은 최대 2.7분 남음.* · 60초 지남$/)
    expect(progressText(run, 60_000, T('en'), 'en')).toMatch(/^region die: 18 % · at most .* left of this part/)
    expect(progressText({ ...run, pace: { ...run.pace!, done: 200 } }, 60_000, T('en'), 'en')).toMatch(/^region die: 100 % · this part is done/)
    // Its number of iterations is that of one part.
    expect(renderToStaticMarkup(<RunTook run={{ ...run, status: 'done', endedAt: new Date(9000).toISOString() }} />)).not.toContain('37')
  })
})
