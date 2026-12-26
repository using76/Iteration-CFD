// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The run panel's automesher stages: the summary the log names, and the emit
// stage's counters where they are not zero.
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { automesherSummaryPath, EMIT_COUNTERS, meshStageRows } from '@cfd/shared'
import { MeshStagesView } from './MeshStages'

const emit = { stage: 'emit', seconds: 1.25, n_cells: 900, n_prisms: 12, n_layer_points: 8, inflate_rounds: 2, n_cut: 0, n_collapsed: 0, n_tapered: 3, coverage: 0.972 }

describe('MeshStages', () => {
  it('finds the summary the run says it wrote', () => {
    expect(automesherSummaryPath(['--- emit: 1.2 s', 'ofgpu-automesher: wrote cases/ball\\ball_summary.json', 'done'])).toBe('cases/ball/ball_summary.json')
    expect(automesherSummaryPath(['--- emit: 1.2 s'])).toBeNull()
  })

  it('shows the emit counters that are not zero, and none on a mesh without wall layers', () => {
    const html = renderToStaticMarkup(<MeshStagesView locale="en" rows={meshStageRows({ stages: [{ stage: 'remesh', seconds: 0.5, n_points: 4 }, emit] })} />)
    expect(html).toContain('title="n_prisms">Prisms 12<')
    expect(html).toContain('97.2 %')
    expect(html).toContain('title="n_tapered"')
    expect(html).not.toContain('n_cut')
    expect(html).toContain('remesh 0.5 s')
    expect(meshStageRows({ stages: [{ ...emit, n_prisms: 0, inflate_rounds: 1, coverage: 1 }] })[0].counters).toEqual([])
    expect(meshStageRows({ tool: 'x' })).toEqual([])
    expect(renderToStaticMarkup(<MeshStagesView locale="ko" rows={[]} />)).toBe('')
  })

  it('knows the counters the mesher writes', () => {
    const rust = readFileSync(new URL('../../../../../rust/src/automesher/driver.rs', import.meta.url), 'utf8')
    for (const k of EMIT_COUNTERS) expect(rust, k).toContain(`"${k}": ${k}`)
  })
})
