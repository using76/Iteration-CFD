// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The page 측정 (GUI-13), its results: every column of probes.csv and forces.csv as a curve with its figures, and what
// the file's first lines say of axes, units and pressure in plain words.
import { averageFieldName, MONITOR_FEW_PERIODS, monitorFieldWord, type Locale, type MonitorCurve, type MonitorEntry, type MonitorResultsReply, type MonitorTable } from '@cfd/shared'
import { useState } from 'react'
import { api } from '../api/rest'
import type { Translate } from '../app/hooks'
import { Icon } from '../components/common/Icon'
import { Choice, Num, shown } from '../tank/fields'
import { TankPlot } from '../tank/TankPlot'

type Part = 'all' | 'pressure' | 'friction'

/** What a curve is of, in words: a velocity along x, the force along y, the moment about z. */
function titleOf(c: MonitorCurve, t: Translate, ko: boolean): string {
  const v = /^U([xyz])$/.exec(c.quantity)
  if (v) return t('monitor.along', { what: monitorFieldWord('U', ko)!, axis: v[1] })
  const f = /^([FM])([xyz])$/.exec(c.quantity)
  if (f) return t(f[1] === 'F' ? 'monitor.forceAlong' : 'monitor.momentAbout', { axis: f[2] })
  if (/^C[dlm]$/.test(c.quantity)) return t(`monitor.${c.quantity as 'Cd' | 'Cl' | 'Cm'}`)
  const w = monitorFieldWord(c.quantity, ko)
  return w ? `${w} (${c.quantity})` : c.quantity
}

function Figures({ c, x, t }: { c: MonitorCurve; x: string; t: Translate }) {
  const s = c.stats
  if (!s) return <p className="tank-hint">{t('monitor.noRows')}</p>
  const at = (v: { value: number; t: number }) => (
    <>
      {shown(v.value, 5)} <small>({shown(v.t, 5)}{x})</small>
    </>
  )
  return (
    <dl className="monitor-figures" data-testid={`monitor-figures-${c.column}`}>
      <div><dt>{t('monitor.mean')}</dt><dd>{shown(s.mean, 5)}</dd></div>
      <div><dt>{t('monitor.least')}</dt><dd>{at(s.least)}</dd></div>
      <div><dt>{t('monitor.most')}</dt><dd>{at(s.most)}</dd></div>
      {s.swing ? (
        <div>
          <dt>{t('monitor.frequency')}</dt>
          <dd>
            {shown(s.swing.frequency)} Hz <small>({t('monitor.periods', { n: s.swing.periods })})</small>
            {s.swing.periods < MONITOR_FEW_PERIODS ? <em>{t('monitor.few')}</em> : null}
          </dd>
        </div>
      ) : null}
    </dl>
  )
}

/** Forces along the three axes, moments, a velocity: what is measured alike is drawn alike, so that the round-off of one that is zero is no storm. */
const kindOf = (q: string) => (/^F[xyz]$/.test(q) ? 'F' : /^M[xyz]$/.test(q) ? 'M' : /^U[xyz]$/.test(q) ? 'U' : /^C[dl]$/.test(q) ? 'C' : null)

function Entry({ e, table, part, t, ko }: { e: MonitorEntry; table: MonitorTable; part: Part; t: Translate; ko: boolean }) {
  const parted = e.curves.some((c) => c.part === 'pressure')
  const curves = e.curves.filter((c) => c.part === null || !parted || c.part === part)
  const spanOf = (c: MonitorCurve) => {
    const kind = kindOf(c.quantity)
    const most = kind ? Math.max(...e.curves.filter((o) => kindOf(o.quantity) === kind).flatMap((o) => (o.stats ? [Math.abs(o.stats.least.value), Math.abs(o.stats.most.value)] : []))) : 0
    return Number.isFinite(most) ? 1e-6 * most : 0
  }
  const xLabel = t(table.steady ? 'monitor.iteration' : 'monitor.time')
  const x = table.steady ? '' : ' s'
  const facts = [
    e.point ? t('monitor.at', { at: e.point.map((v) => shown(v, 6)).join(', ') }) : null,
    e.patches ? t('monitor.on', { walls: e.patches.join(', '), about: (e.about ?? []).map((v) => shown(v, 6)).join(', ') }) : null,
    e.interval !== null && e.interval > 1 ? t('monitor.everyN', { n: e.interval }) : null,
    e.cellOnly.length ? t('monitor.cellOnly', { fields: e.cellOnly.join(', ') }) : null,
    e.pressure ? t(`monitor.p.${e.pressure}`) : null,
    e.reference ? t(e.reference.rho === null ? 'monitor.refPerDensity' : 'monitor.refSaid', { U: shown(e.reference.U), area: shown(e.reference.area), length: shown(e.reference.length), rho: shown(e.reference.rho ?? 0), drag: e.reference.drag.join(' '), lift: e.reference.lift.join(' ') }) : null,
  ].filter((s) => s !== null)
  return (
    <section data-testid={`monitor-entry-${e.name}`}>
      <h4 className="monitor-entry">{e.name}</h4>
      <p className="tank-hint">{facts.join(' ')}</p>
      <div className="tank-plots">
        {curves.map((c) => (
          <div key={c.column} className="monitor-plot">
            <TankPlot id={c.column} title={titleOf(c, t, ko)} unit={c.unit ?? ''} xLabel={xLabel} xUnit={x} span={spanOf(c)} lines={[{ name: c.column, kind: 'fast', other: false, x: c.t, y: c.v }]} />
            <Figures c={c} x={x} t={t} />
          </div>
        ))}
      </div>
    </section>
  )
}

export function MonitorResults({ r, t, locale, onFrom, onView }: { r: MonitorResultsReply; t: Translate; locale: Locale; onFrom(v: number | null): void; onView(): void }) {
  const ko = locale === 'ko'
  const [part, setPart] = useState<Part>('all')
  // A steady run takes none, whatever the case asks of a run in time.
  const a = r.tables.some((table) => table.steady) ? null : r.averages
  return (
    <div data-testid="monitor-results">
      {r.stale ? <div className="notice-card warning" data-testid="monitor-stale"><Icon name="warning" size={14} /><span className="grow">{t(r.stale === 'run' ? 'monitor.staleRun' : 'monitor.staleCase')}</span></div> : null}
      {a ? (
        <div className="notice-card info" data-testid="monitor-averages">
          <Icon name="info" size={14} />
          <span className="grow">
            {a.reached !== null && a.reached <= a.from ? t('monitor.averagesNotYet', { from: shown(a.from, 6), reached: shown(a.reached, 6) }) : t('monitor.averagesFrom', { from: shown(a.from, 6), names: a.fields.flatMap((f) => [averageFieldName(`${f}Mean`, ko) ?? `${f}Mean`, ...(a.variance ? [averageFieldName(`${f}Var`, ko) ?? `${f}Var`] : [])]).join(', ') })}
            {a.variance ? ` ${t('monitor.varianceNote')}` : ''}
          </span>
        </div>
      ) : null}
      {r.tables.length ? (
        <div className="tank-over monitor-over">
          <label>
            {t(r.tables[0].steady ? 'monitor.figuresFromIteration' : 'monitor.figuresFrom')} <Num id="monitor-figures-from" empty value={r.from} unit={r.tables[0].steady ? '' : 's'} label={t('monitor.figuresFrom')} onChange={onFrom} />
          </label>
          <span className="tank-hint grow">{t('monitor.figuresFromHint')}</span>
          <button type="button" className="btn btn-sm" data-testid="monitor-open-3d" disabled={r.state === 'running'} onClick={onView}><Icon name="cube" size={12} /> {t('explorer.openViewer')}</button>
        </div>
      ) : null}
      {r.tables.map((table) => (
        <section key={table.kind} className="tank-card monitor-table" data-testid={`monitor-table-${table.kind}`}>
          <h3>
            {t(table.kind === 'probes' ? 'monitor.probes' : 'monitor.forces')}
            <a className="btn btn-sm" href={api.monitorCsvUrl(r.path, table.kind)} download={`${table.kind}.csv`} data-testid={`monitor-csv-${table.kind}`} title={table.source}><Icon name="download" size={12} /> {table.kind}.csv</a>
            {table.kind === 'forces' && table.entries.some((e) => e.curves.some((c) => c.part === 'pressure')) ? (
              <Choice<Part> id="monitor-part" label={t('monitor.part')} value={part} options={[{ value: 'all', label: t('monitor.partAll') }, { value: 'pressure', label: t('monitor.partPressure') }, { value: 'friction', label: t('monitor.partFriction') }]} onChange={setPart} />
            ) : null}
          </h3>
          <p className="tank-hint">
            {table.program}{table.single ? ` (${t('monitor.single')})` : ''}, {t(table.steady ? 'monitor.rowsSteady' : 'monitor.rows', { n: table.rows, reached: shown(table.reached, 5) })} {table.frame ? t(`monitor.frame.${table.frame}`) : ''} {table.kind === 'forces' ? t(table.perDensity ? 'monitor.unitPerDensity' : 'monitor.unitN') : ''}
          </p>
          {table.entries.map((e) => <Entry key={e.name} e={e} table={table} part={part} t={t} ko={ko} />)}
        </section>
      ))}
    </div>
  )
}
