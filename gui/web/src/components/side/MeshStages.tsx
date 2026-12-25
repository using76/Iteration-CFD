// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// An ofgpu-automesher run's stages in the run panel: how long each took and,
// on the last one, what the wall layers came to. MeshStagesView draws the
// rows; MeshStages reads them from the summary the run's log names.
import { automesherSummaryPath, meshStageRows, type EmitCounter, type Locale, type MeshStageRow } from '@cfd/shared'
import { useEffect, useState } from 'react'
import { api } from '../../api/rest'
import { tx, type UiKey } from '../../i18n/extra'

const LABEL: Record<EmitCounter, UiKey> = {
  n_prisms: 'meshStages.n_prisms',
  n_layer_points: 'meshStages.n_layer_points',
  inflate_rounds: 'meshStages.inflate_rounds',
  n_cut: 'meshStages.n_cut',
  n_collapsed: 'meshStages.n_collapsed',
  n_tapered: 'meshStages.n_tapered',
  coverage: 'meshStages.coverage',
}

const shown = (name: EmitCounter, v: number): string => (name === 'coverage' ? `${(100 * v).toFixed(1)} %` : v.toLocaleString('en-US'))

export function MeshStagesView({ locale, rows }: { locale: Locale; rows: MeshStageRow[] }) {
  if (!rows.length) return null
  return (
    <div className="par-report" data-testid="mesh-stages">
      <div className="par-report-head">{tx(locale, 'meshStages.title')}</div>
      {rows.map((r) => (
        <div key={r.stage} className="mesh-stage" data-stage={r.stage}>
          <span className="par-report-meta">
            {r.stage}
            {r.seconds === null ? '' : ` ${r.seconds.toFixed(1)} s`}
          </span>
          {r.counters.map((c) => (
            <span key={c.name} title={c.name}>
              {tx(locale, LABEL[c.name])} {shown(c.name, c.value)}
            </span>
          ))}
        </div>
      ))}
    </div>
  )
}

/** The run's own log is asked, not the page's copy: that one is empty for a run that ended before the page was opened. */
export function MeshStages({ locale, runId, ended }: { locale: Locale; runId: string; ended: boolean }) {
  const [rows, setRows] = useState<MeshStageRow[]>([])
  useEffect(() => {
    setRows([])
    if (!ended) return
    let live = true
    const read = async () => {
      const { lines } = await api.runLog(runId, '^ofgpu-automesher: wrote .*_summary[.]json')
      const path = automesherSummaryPath(lines.map((l) => l.text))
      const next = path === null ? [] : meshStageRows(JSON.parse((await api.readFile(path)).content))
      if (live) setRows(next)
    }
    // A summary that is gone or outside the workspace: the log still has the run's own lines.
    read().catch(() => undefined)
    return () => {
      live = false
    }
  }, [runId, ended])
  return <MeshStagesView locale={locale} rows={rows} />
}
