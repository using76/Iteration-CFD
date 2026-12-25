// uPlot residual chart: log/linear Y, iteration/time X, fixed series
// superset plus dynamic fields, 100 ms batched setData, auto-follow unless
// the user zoomed, legend like the mockup, CSV export.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import { formatDuration, useDismiss, useLocale, useNow, useT } from '../app/hooks'
import { runName } from '../app/runName'
import { api } from '../api/rest'
import { Icon } from '../components/common/Icon'
import { pickActiveRun, selectRunData, sortRuns, useSessionStore } from '../state/sessionStore'
import { useUiStore, type ChartKind } from '../state/uiStore'
import { hasTimeAxis, initialYScale, isSurfaceKey, metricsAsResidualRecords, pairKeys, seriesColor, seriesKeys, shapeResidualsPair, slotKeys, sweepsAsResidualRecords, type XAxis } from './series'

const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹'
const BATCH_MS = 100
const MAX_POINTS = 4000

function sup(n: number): string {
  const s = String(Math.abs(n))
  return (n < 0 ? '⁻' : '') + [...s].map((c) => SUP[Number(c)]).join('')
}

function fmtLogTick(v: number): string {
  if (v <= 0 || !Number.isFinite(v)) return ''
  const e = Math.log10(v)
  return Math.abs(e - Math.round(e)) < 1e-6 ? `10${sup(Math.round(e))}` : ''
}

function fmtX(v: number): string {
  if (Math.abs(v) >= 1000 && Number.isInteger(v)) return `${(v / 1000).toFixed(v % 1000 ? 1 : 0)}K`
  return Number.isInteger(v) ? String(v) : v.toPrecision(3)
}

function cssVar(name: string, fallback: string): string {
  if (typeof getComputedStyle !== 'function') return fallback
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback
}

export interface ResidualsChartProps {
  runId: string | null
  compareRunId?: string | null
  active?: boolean
  compact?: boolean
  /** What the tab draws: residuals, the run's metric lines, or its per-patch surface integrals. */
  chart?: ChartKind
}

export function ResidualsChart({ runId: runIdProp, compareRunId: compareRunIdProp = null, active = true, compact = false, chart = 'residuals' }: ResidualsChartProps) {
  const t = useT()
  const locale = useLocale()
  // Compare overlay and CSV export stay residuals-only; everything else is the same uPlot path.
  const metrics = chart !== 'residuals'
  const compareRunId = metrics ? null : compareRunIdProp
  const runs = useSessionStore((s) => s.runs)
  const uiActiveRunId = useUiStore((s) => s.activeRunId)
  const setActiveRun = useUiStore((s) => s.setActiveRun)
  const setCompareRun = useUiStore((s) => s.setCompareRun)
  const theme = useUiStore((s) => s.theme)
  const metricSlots = useUiStore((s) => s.metricSlots)
  const metricMode = useUiStore((s) => s.metricMode)
  const runList = useMemo(() => sortRuns(runs), [runs])
  const run = useMemo(() => (runIdProp ? (runs[runIdProp] ?? null) : pickActiveRun(runList, uiActiveRunId)), [runIdProp, runs, runList, uiActiveRunId])
  const runId = run?.id ?? null
  const residualRecs = useSessionStore((s) => selectRunData(runId)(s).residuals)
  const metricRecs = useSessionStore((s) => selectRunData(runId)(s).metrics)
  const residuals = useMemo(() => {
    if (chart === 'residuals') return residualRecs
    if (chart === 'metrics' && metricMode === 'sweeps') return sweepsAsResidualRecords(residualRecs)
    return metricsAsResidualRecords(metricRecs)
  }, [chart, metricMode, metricRecs, residualRecs])
  const compareResiduals = useSessionStore((s) => selectRunData(compareRunId)(s).residuals)

  const [yScale, setYScale] = useState<'log' | 'linear'>(initialYScale(chart))
  const [xAxis, setXAxis] = useState<XAxis>('iter')
  const [hidden, setHidden] = useState<Set<string>>(new Set())
  const [follow, setFollow] = useState(true)
  const [fieldsOpen, setFieldsOpen] = useState(false)
  const closeFields = useCallback(() => setFieldsOpen(false), [])
  const fieldsRef = useDismiss(fieldsOpen, closeFields)

  // Keys per chart: residuals keep the pair logic; metrics apply the slot picks
  // (sweeps mode has nothing to pick); surface narrows to <patch>.<quantity>.
  const keyed = useMemo(() => {
    if (chart === 'residuals') return { keys: pairKeys(residuals, compareResiduals, compareRunId), right: null as string | null }
    if (chart === 'surface') return { keys: seriesKeys(residuals).filter(isSurfaceKey), right: null }
    if (metricMode === 'sweeps') return { keys: seriesKeys(residuals), right: null }
    return slotKeys(seriesKeys(residuals), metricSlots)
  }, [chart, residuals, compareResiduals, compareRunId, metricMode, metricSlots])
  const keys = keyed.keys
  const rightKey = keyed.right
  const keysSig = keys.join('|')
  const timeAvailable = useMemo(() => hasTimeAxis(residuals), [residuals])
  const effectiveX: XAxis = xAxis === 'time' && timeAvailable ? 'time' : 'iter'

  const hostRef = useRef<HTMLDivElement | null>(null)
  const plotRef = useRef<uPlot | null>(null)
  const dirtyRef = useRef(true)
  const followRef = useRef(follow)
  followRef.current = follow
  const latest = useRef({ residuals, compareResiduals, keys, yScale, effectiveX, compareRunId })
  latest.current = { residuals, compareResiduals, keys, yScale, effectiveX, compareRunId }

  // (Re)create the plot when the series set, scale or theme changes.
  useEffect(() => {
    const host = hostRef.current
    if (!host || !keys.length) return
    const fg = cssVar('--fg-muted', '#5f6b7a')
    const grid = cssVar('--border', '#e1e6ed')
    const opts: uPlot.Options = {
      width: Math.max(100, host.clientWidth),
      height: Math.max(80, host.clientHeight),
      cursor: { drag: { x: true, y: false } },
      legend: { show: false },
      scales: { x: { time: false }, y: yScale === 'log' ? { distr: 3, log: 10 } : { distr: 1 }, ...(rightKey ? { y2: { distr: 1 } } : {}) },
      axes: [
        { stroke: fg, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid, width: 1 }, values: (_u, vals) => vals.map(fmtX), label: compact ? undefined : effectiveX === 'time' ? t('residuals.xTime') : t('residuals.iterations'), labelFont: '12px ' + cssVar('--font-ui', 'sans-serif'), font: '11px ' + cssVar('--font-ui', 'sans-serif'), size: compact ? 28 : 44 },
        { stroke: fg, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid, width: 1 }, values: (_u, vals) => vals.map((v) => (yScale === 'log' ? fmtLogTick(v) : v.toPrecision(2))), font: '11px ' + cssVar('--font-ui', 'sans-serif'), size: compact ? 40 : 52 },
        // The right axis slot 2's pick draws on (show_metric slot 2); linear, no grid.
        ...(rightKey
          ? [{ scale: 'y2', side: 1 as const, stroke: fg, grid: { show: false }, ticks: { stroke: grid, width: 1 }, font: '11px ' + cssVar('--font-ui', 'sans-serif'), size: compact ? 40 : 52 }]
          : []),
      ],
      series: [
        { label: effectiveX },
        ...keys.map((k, i) => {
          // A compare series keeps its base key's primary colour and draws dashed.
          const prefix = compareRunId !== null && k.startsWith(compareRunId + ':') ? compareRunId : null
          const base = prefix ? k.slice(prefix.length + 1) : null
          const baseIdx = base === null ? -1 : keys.indexOf(base)
          return {
            label: k,
            stroke: base === null || baseIdx < 0 ? seriesColor(k, i) : seriesColor(base, baseIdx),
            width: 1.5,
            spanGaps: true,
            show: !hidden.has(k),
            ...(base !== null ? { dash: [6, 4] } : {}),
            // Slot 2's pick moves to the second axis.
            ...(k === rightKey ? { scale: 'y2' } : {}),
          }
        }),
      ],
      hooks: {
        setSelect: [
          (u) => {
            if (u.select.width > 0) setFollow(false)
          },
        ],
      },
    }
    const shaped = shapeResidualsPair(residuals, compareResiduals, keys, compareRunId, { log: yScale === 'log', xAxis: effectiveX, maxPoints: MAX_POINTS })
    const plot = new uPlot(opts, [shaped.x, ...shaped.ys] as uPlot.AlignedData, host)
    plotRef.current = plot
    dirtyRef.current = false
    const ro = new ResizeObserver(() => {
      if (host.clientWidth > 0 && host.clientHeight > 0) plot.setSize({ width: host.clientWidth, height: host.clientHeight })
    })
    ro.observe(host)
    return () => {
      ro.disconnect()
      plot.destroy()
      plotRef.current = null
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [keysSig, yScale, effectiveX, theme, compact, runId, compareRunId, rightKey])

  useEffect(() => {
    dirtyRef.current = true
  }, [residuals])

  // Batched redraw.
  useEffect(() => {
    const id = setInterval(() => {
      const plot = plotRef.current
      if (!plot || !dirtyRef.current) return
      dirtyRef.current = false
      const { residuals: recs, compareResiduals: cmp, keys: ks, yScale: ys, effectiveX: ex, compareRunId: cr } = latest.current
      const shaped = shapeResidualsPair(recs, cmp, ks, cr, { log: ys === 'log', xAxis: ex, maxPoints: MAX_POINTS })
      plot.setData([shaped.x, ...shaped.ys] as uPlot.AlignedData, followRef.current)
    }, BATCH_MS)
    return () => clearInterval(id)
  }, [])

  useEffect(() => {
    const plot = plotRef.current
    if (!plot) return
    keys.forEach((k, i) => plot.setSeries(i + 1, { show: !hidden.has(k) }))
  }, [hidden, keys])

  useEffect(() => {
    if (follow && plotRef.current) {
      dirtyRef.current = true
      plotRef.current.setScale('x', { min: plotRef.current.data[0][0] ?? 0, max: plotRef.current.data[0].at(-1) ?? 1 })
    }
  }, [follow])

  useEffect(() => {
    if (active && plotRef.current && hostRef.current) {
      const host = hostRef.current
      if (host.clientWidth > 0) plotRef.current.setSize({ width: host.clientWidth, height: host.clientHeight })
    }
  }, [active])

  const toggleKey = (k: string) =>
    setHidden((h) => {
      const n = new Set(h)
      if (n.has(k)) n.delete(k)
      else n.add(k)
      return n
    })

  const running = run?.status === 'running' || run?.status === 'queued'
  const now = useNow(running ? 1000 : null)

  const titleKey = chart === 'residuals' ? 'residuals.title' : chart === 'surface' ? 'residuals.surfaceTitle' : metricMode === 'sweeps' ? 'residuals.sweepsTitle' : 'residuals.metricsTitle'

  return (
    <div className={`residuals${compact ? ' compact' : ''}`} data-testid="residuals-chart" data-chart={chart} data-run-id={runId ?? ''}>
      <div className="residuals-head">
        <span className="title">
          <Icon name="chart" size={14} className="muted" /> {t(titleKey)}
        </span>
        {run ? (
          <span className="faint truncate mono" style={{ fontSize: 'var(--fs-xs)' }}>
            {runName(run, locale)} · {run.targetIter ? `${run.iter.toLocaleString()} / ${run.targetIter.toLocaleString()}` : run.iter.toLocaleString()}
            {running ? ` · ${formatDuration(now - Date.parse(run.startedAt))}` : ''}
            {/* F32-19: the build this run used; runs from before the field ran double. */}
            {` · ${run.precision ?? 'double'}`}
          </span>
        ) : null}
        {compareRunId ? (
          <span className="faint mono" style={{ fontSize: 'var(--fs-xs)' }}>{t('residuals.vs', { run: compareRunId })}</span>
        ) : null}
        <span className="grow" />
        {!follow ? (
          <button className="btn btn-sm" onClick={() => setFollow(true)} title={t('residuals.follow')}>
            <Icon name="refresh" size={11} /> {t('residuals.follow')}
          </button>
        ) : null}
      </div>
      <div className="residuals-body">
        {!runId ? (
          <div className="residuals-empty">{runList.length ? t('residuals.noRun') : t('residuals.empty')}</div>
        ) : !keys.length ? (
          <div className="residuals-empty">{t('residuals.empty')}</div>
        ) : null}
        <div ref={hostRef} className="residuals-plot" />
        {keys.length ? (
          <div className="residuals-legend" data-testid="residuals-legend">
            {keys.map((k, i) => (
              <button key={k} className={hidden.has(k) ? 'off' : ''} onClick={() => toggleKey(k)}>
                <i style={{ background: seriesColor(k, i) }} />
                <span>{k === 'epsilon' ? 'ε' : k === 'omega' ? 'ω' : k === 'continuity' ? 'Continuity' : k}</span>
              </button>
            ))}
          </div>
        ) : null}
      </div>
      <div className="residuals-foot">
        <label>
          {t('residuals.yscale')}
          <select className="select" value={yScale} onChange={(e) => setYScale(e.target.value as 'log' | 'linear')} data-testid="residuals-yscale">
            <option value="log">{t('residuals.log')}</option>
            <option value="linear">{t('residuals.linear')}</option>
          </select>
        </label>
        {timeAvailable ? (
          <label>
            X
            <select className="select" value={xAxis} onChange={(e) => setXAxis(e.target.value as XAxis)}>
              <option value="iter">{t('residuals.xIter')}</option>
              <option value="time">{t('residuals.xTime')}</option>
            </select>
          </label>
        ) : null}
        <div ref={fieldsRef} style={{ position: 'relative' }}>
          <label>
            {t('residuals.fields')}
            <button className="select" style={{ minWidth: 70, textAlign: 'left' }} onClick={() => setFieldsOpen(!fieldsOpen)} disabled={!keys.length}>
              {hidden.size === 0 ? t('residuals.all') : `${keys.length - hidden.size}/${keys.length}`}
            </button>
          </label>
          {fieldsOpen ? (
            <div className="popover fields-pop">
              {keys.map((k, i) => (
                <label key={k}>
                  <input type="checkbox" checked={!hidden.has(k)} onChange={() => toggleKey(k)} />
                  <i className="dot" style={{ background: seriesColor(k, i) }} />
                  {k}
                </label>
              ))}
            </div>
          ) : null}
        </div>
        {!compact ? (
          <label>
            {t('residuals.run')}
            <select className="select" value={runId ?? ''} onChange={(e) => setActiveRun(e.target.value || null)} style={{ maxWidth: 160 }}>
              {!runId ? <option value="">—</option> : null}
              {runList.map((r) => (
                <option key={r.id} value={r.id}>
                  {runName(r, locale)} ({r.status})
                </option>
              ))}
            </select>
          </label>
        ) : null}
        {!compact && !metrics ? (
          <label>
            {t('residuals.compare')}
            <select
              className="select"
              value={compareRunId ?? ''}
              onChange={(e) => setCompareRun(e.target.value || null)}
              style={{ maxWidth: 160 }}
              data-testid="residuals-compare"
            >
              <option value="">{t('residuals.compareNone')}</option>
              {runList
                .filter((r) => r.id !== runId)
                .map((r) => (
                  <option key={r.id} value={r.id}>
                    {runName(r, locale)} ({r.status})
                  </option>
                ))}
            </select>
          </label>
        ) : null}
        <span className="grow" />
        {runId && !metrics ? (
          <a className="btn btn-sm" href={api.residualsCsvUrl(runId)} download={`${runId}-residuals.csv`} data-testid="residuals-export" title={t('residuals.export')}>
            <Icon name="download" size={12} /> {compact ? 'CSV' : t('residuals.export')}
          </a>
        ) : null}
      </div>
    </div>
  )
}
