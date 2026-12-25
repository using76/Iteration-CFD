// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The facts over the picture belong to the results in it: the run named is
// the one that wrote them, and no run at all when that one is not known.
import { STRING_TABLES, sessionTitle, type RunInfo, type ViewerDataset } from '@cfd/shared'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { RUN_1 } from '../../state/fixtures'
import { buildSyntheticSphereInBox } from '../data/syntheticSphereInBox'
import { runOfDataset } from '../datasetRun'
import { LayerPanel } from './LayerPanel'
import { overlayLines } from './OverlayInfo'
import { Toolbar } from './Toolbar'

const run = (id: string, over: Partial<RunInfo>): RunInfo => ({ ...RUN_1, id, status: 'done', written: [], lastResidual: null, ...over })
const byId = (...runs: RunInfo[]) => Object.fromEntries(runs.map((r) => [r.id, r]))
const HYDROGEN = run('h', { binary: 'ofgpu-ultrafast', casePath: 'cases/hydrogen.jsonc', outputRoot: 'cases/hydrogen_ultrafast', startedAt: '2026-01-01T00:00:00Z', iter: 90, targetIter: null, lastResidual: { continuity: 2e-6 } })
const NITROGEN = run('n', { binary: 'ofgpu-vof', casePath: 'cases/nitrogen.jsonc', outputRoot: 'cases/nitrogen_jsonc', startedAt: '2026-01-02T00:00:00Z', iter: 7 })
const shown = (path: string, meta: ViewerDataset['meta'] = {}): ViewerDataset => ({ ...buildSyntheticSphereInBox().manifest, path, name: 'written inside', cellCount: 2000, meta: { caseName: 'written inside', ...meta } })

describe('runOfDataset', () => {
  it('finds the run by where the results lie, not by which ran last', () => {
    const runs = byId(HYDROGEN, NITROGEN)
    expect(runOfDataset(runs, 'cases/hydrogen_ultrafast')?.id).toBe('h')
    expect(runOfDataset(runs, 'cases/hydrogen_ultrafast/a_0030.vti')?.id).toBe('h')
    expect(runOfDataset(runs, 'cases/nitrogen.jsonc')?.id).toBe('n')
    // The case file shows <case>_jsonc, which the fast solver did not write.
    expect(runOfDataset(runs, 'cases/hydrogen.jsonc')).toBeNull()
    expect(runOfDataset(runs, 'cases/hydrogen_ultrafast2')).toBeNull()
    expect(runOfDataset(runs, 'cases')).toBeNull()
  })

  it('takes the newest run that can have written them, the closest folder, and solvers alone', () => {
    const later = (id: string, over: Partial<RunInfo>) => run(id, { ...NITROGEN, id, startedAt: '2026-01-03T00:00:00Z', ...over })
    const at = (...more: RunInfo[]) => runOfDataset(byId(NITROGEN, ...more), 'cases/nitrogen_jsonc')?.id
    expect(at(later('x', {}))).toBe('x')
    expect(at(later('x', { status: 'failed' }))).toBe('n')
    expect(at(later('x', { status: 'failed', written: ['cases\\nitrogen_jsonc\\0.5'] }))).toBe('x')
    expect(at(later('x', { status: 'queued' }))).toBe('n')
    expect(at(later('x', { binary: 'ofgpu-automesher' }))).toBe('n')
    expect(at(later('x', { outputRoot: 'cases' }))).toBe('n')
  })
})

describe('the facts over the picture', () => {
  it('name the case shown and its run', () => {
    const m = shown('cases/hydrogen_ultrafast', { caseJsonc: 'cases/hydrogen.jsonc', model: 'laminar' })
    expect(overlayLines('ko', m, HYDROGEN)).toEqual([['케이스', 'hydrogen'], ['솔버', 'ultrafast (laminar)'], ['메쉬', '2,000 셀'], ['반복', '90'], ['잔차 (continuity)', '2.0e-6']])
  })

  it('without a known run say nothing of a solver, and without results nothing', () => {
    expect(overlayLines('en', shown('results/old'), null)).toEqual([['Case', 'written inside'], ['Mesh', '2,000 cells']])
    expect(overlayLines('en', null, HYDROGEN)).toEqual([])
  })
})

describe('the words of the viewer', () => {
  it('are of the screen language', () => {
    const tools = renderToStaticMarkup(<Toolbar locale="ko" fields={[{ name: 'U', components: 3 }, { name: 'p_rgh', components: 1 }, { name: 'open', components: 1 }] as never} fieldValue="" onField={() => {}} tool="pan" onTool={() => {}} representation="surface" onRepresentation={() => {}} settingsOpen={false} onToggleSettings={() => {}} disabled={false} />)
    const layers = renderToStaticMarkup(<LayerPanel locale="ko" layers={[{ spec: { type: 'iso', id: 'a' }, visible: true, result: null, summary: 'iso T=300' }] as never} onToggle={() => {}} onRemove={() => {}} clip={null} onClipChange={() => {}} />)
    const words = (html: string) => html.replace(/<[^>]*>/g, '\n').split('\n').map((s) => s.trim()).filter(Boolean)
    expect(words(tools)).toEqual(['속도 크기', '속도 X', '속도 Y', '속도 Z', '압력 (p_rgh)', 'open', '표면', '표면 + 격자선', '표면 + 유선', '격자선', '단면', '등가면', '윤곽', '점'])
    expect(words(layers)).toEqual(['레이어', '등가면 T=300'])
  })

  it('have a Korean and an English text each', () => {
    const viewer = (l: 'ko' | 'en') => Object.keys(STRING_TABLES[l]).filter((k) => k.startsWith('viewer.')).sort()
    expect(viewer('ko')).toEqual(viewer('en'))
  })

  it('an untitled conversation follows the screen; a named one does not', () => {
    expect([sessionTitle('en', '새 대화'), sessionTitle('ko', 'New chat'), sessionTitle('en', '탱크')]).toEqual(['New chat', '새 대화', '탱크'])
  })
})
