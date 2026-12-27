import { useMemo } from 'react'
import { parseParReport, runOfParts, type RunInfo } from '@cfd/shared'
import { formatDuration, useLocale, useNow, useT } from '../../app/hooks'
import { runName } from '../../app/runName'
import { pickActiveRun, selectRunData, sortRuns, useSessionStore } from '../../state/sessionStore'
import { useUiStore } from '../../state/uiStore'
import { actions } from '../../ws/actions'
import { Icon } from '../common/Icon'
import { runGoneMs, RunProgress } from '../common/RunProgress'
import { MeshStages } from './MeshStages'
import { ParReport } from './ParReport'

export function runStatusPill(status: RunInfo['status']): string {
  switch (status) {
    case 'running':
      return 'pill-accent'
    case 'queued':
      return 'pill-muted'
    case 'done':
      return 'pill-ok'
    case 'killed':
      return 'pill-warn'
    default:
      return 'pill-danger'
  }
}

export function statusKey(status: RunInfo['status']): 'run.running_short' | 'run.queued' | 'run.done' | 'run.failed' | 'run.killed' | 'run.diverged' {
  switch (status) {
    case 'running':
      return 'run.running_short'
    case 'queued':
      return 'run.queued'
    case 'done':
      return 'run.done'
    case 'failed':
      return 'run.failed'
    case 'killed':
      return 'run.killed'
    case 'diverged':
      return 'run.diverged'
  }
}

/** Of its process alone: the wait for the card is no part of what it took. */
export function runElapsedMs(run: RunInfo, now: number): number {
  return runGoneMs(run, now)
}

export function viewerPathFor(run: RunInfo): string | null {
  return run.written[0] ?? run.outputRoot ?? run.casePath
}

export function RunsPane() {
  const t = useT()
  const runs = useSessionStore((s) => s.runs)
  const activeRunId = useUiStore((s) => s.activeRunId)
  const setActiveRun = useUiStore((s) => s.setActiveRun)
  const setTerminalRun = useUiStore((s) => s.setTerminalRun)
  const setBottomTab = useUiStore((s) => s.setBottomTab)
  const openResidualsTab = useUiStore((s) => s.openResidualsTab)
  const list = useMemo(() => sortRuns(runs), [runs])
  const anyRunning = list.some((r) => r.status === 'running' || r.status === 'queued')
  const now = useNow(anyRunning ? 1000 : null)
  const active = pickActiveRun(list, activeRunId)
  const locale = useLocale()
  // ofgpu-par is a gate driver: its decomposition report is read from the
  // active run's log (PAR-17), and only for that binary.
  const parRunId = active?.binary === 'ofgpu-par' ? active.id : null
  const parLogs = useSessionStore(selectRunData(parRunId)).logs
  const parReport = useMemo(() => (parRunId ? parseParReport(parLogs.map((l) => l.text)) : null), [parRunId, parLogs])
  if (!list.length) return <div className="empty-note">{t('runs.empty')}</div>
  return (
    <div data-testid="runs-pane">
      {list.map((r) => (
        <div key={r.id} className={`run-row${active?.id === r.id ? ' active' : ''}`} onClick={() => setActiveRun(r.id)} data-testid="run-row">
          <div className="run-row-head">
            <span className={`pill ${runStatusPill(r.status)}`}>{t(statusKey(r.status))}</span>
            <span className="truncate" title={r.argv.join(' ')}>
              {runName(r, locale)}
            </span>
          </div>
          <div className="run-row-meta">
            <span>{r.targetIter ? `${r.iter.toLocaleString()} / ${r.targetIter.toLocaleString()}` : r.time !== null ? `t = ${r.time}${r.endTime !== null ? ` / ${r.endTime}` : ''}` : runOfParts(r.binary) ? '' : `${t('runs.iter')} ${r.iter.toLocaleString()}`}</span>
            {r.status === 'running' ? null : <span>{formatDuration(runElapsedMs(r, now))}</span>}
            {r.casePath ? <span className="truncate">{r.casePath}</span> : null}
          </div>
          {r.status === 'running' ? <RunProgress run={r} bare /> : null}
          <div className="run-row-actions" onClick={(e) => e.stopPropagation()}>
            {r.status === 'running' || r.status === 'queued' ? (
              <button className="btn btn-sm btn-danger" onClick={() => actions.stopRun(r.id)}>
                <Icon name="stop" size={11} /> {t('run.stop')}
              </button>
            ) : null}
            <button
              className="btn btn-sm"
              onClick={() => {
                setTerminalRun(r.id)
                setBottomTab('terminal')
              }}
            >
              <Icon name="terminal" size={11} /> {t('runs.openLog')}
            </button>
            <button className="btn btn-sm" onClick={() => openResidualsTab(r.id)}>
              <Icon name="chart" size={11} /> {t('tab.residuals')}
            </button>
            {viewerPathFor(r) ? (
              <button className="btn btn-sm" onClick={() => actions.openInViewer(viewerPathFor(r)!, r.id)}>
                <Icon name="cube" size={11} /> {t('tab.viewer')}
              </button>
            ) : null}
          </div>
          {parReport && r.id === parRunId ? <ParReport locale={locale} report={parReport} /> : null}
          {r.binary === 'ofgpu-automesher' && active?.id === r.id ? <MeshStages locale={locale} runId={r.id} ended={r.endedAt !== null} /> : null}
        </div>
      ))}
    </div>
  )
}
