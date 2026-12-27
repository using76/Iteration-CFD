// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Many conditions of one tank at once (GUI-09): the ranges, how many runs they are and how long, and what came out as a
// map of two values. The run belongs to the server: it goes on when this page is closed.
import {
  TANK_BREAKING, TANK_MOVES, tankMapMove, tankMapToOwn, tankAccurateBar, TANK_MAP_BINARY, TANK_MAP_CHECKED, tankMapArgs, tankMapAxes, tankMapFault, tankMapFigures, tankMapFigureWords, tankMapGrid, tankMapName, TANK_MOSTLY_BROKEN, tankMapOver, tankMapRanges, tankMapRuns, tankMapSnapped, tankMapTime,
  tankMapUnit, tankMapValue, tankMapValues, tankMapWarning, tankMapWays, tankNeedsFast, tankTime, tankTimeRange, runPartWords, type RunSpeed, type TankOwn, tankMapPeriods, tankMapShort, tankMapShortSea, tankMapSpread, tankOfMapRow, tankExtent, type RunInfo, type TankForm, type TankMapAsked, type TankMapCheck, type TankMapFigure, type TankMapRange, type TankMapReply, type TankMapRow, type TankMapVerify,
} from '@cfd/shared'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api/rest'
import type { Translate } from '../app/hooks'
import { Markdown } from '../assistant/Markdown'
import { Icon } from '../components/common/Icon'
import { Card, Choice, Num, Pick, Row, shown } from './fields'
import { GentleCard, OlderCard } from './TankResultsView'
import { loadText, localeOf } from './TankFormView'
import { SeaSaid } from './TankSea'
import { latest } from './tankFluids'

/** One value that can be varied: off, or from, to and in how many steps. */
function Range({ way, range, form, t, onChange }: { way: TankMapRange; range: TankMapRange | null; form: TankForm; t: Translate; onChange(r: TankMapRange | null): void }) {
  const locale = localeOf(t)
  const unit = { '%': '%', s: 's', deg: '°', m: 'm', '': '' }[tankMapUnit(way.name)]
  const id = `tank-map-${way.name}`
  const name = tankMapName(way.name, locale)
  const set = (change: Partial<TankMapRange>) => range && onChange({ ...range, exact: undefined, ...change })
  return (
    <div className="tank-map-range">
      <label>
        <input type="checkbox" checked={range !== null} data-testid={id} onChange={(e) => onChange(e.target.checked ? way : null)} /> {name}
      </label>
      {range ? (
        <>
          <span className="tank-value">
            <Num id={`${id}-from`} label={`${name}: ${t('tank.map.from')}`} value={range.from} unit={unit} onChange={(v) => v !== null && set({ from: v })} />
            {t('tank.map.to')}
            <Num id={`${id}-to`} label={`${name}: ${t('tank.map.last')}`} value={range.to} unit={unit} onChange={(v) => v !== null && set({ to: v })} />
            <Num id={`${id}-count`} label={`${name}: ${t('tank.map.count')}`} value={range.count} unit={t('tank.map.count')} step="1" onChange={(v) => v !== null && Number.isInteger(v) && v >= 1 && v <= 200 && set({ count: v })} />
          </span>
          <small>
            {tankMapValues(range, form).map((v) => tankMapValue(way.name, v)).join(', ')}
            {tankMapSnapped(range, form) ? `. ${t('tank.map.snapped')}` : ''}
          </small>
        </>
      ) : null}
    </div>
  )
}

export interface TankMapSetupProps {
  form: TankForm
  ranges: TankMapRange[]
  verify: TankMapVerify
  check: TankMapCheck | null
  /** The check is under way: on a busy card it takes a while (C483). */
  asking?: boolean
  /** The file has not got the form's changes yet: it is saved as the map starts. */
  dirty: boolean
  load: number | null
  /** What this computer's finished runs were timed at. */
  speeds?: readonly RunSpeed[]
  /** The own periods with the plates, by the program. */
  counted?: TankOwn | null
  disabled: string | null
  t: Translate
  onRanges(r: TankMapRange[]): void
  onVerify(v: TankMapVerify): void
  onStart(): void
}

export function TankMapSetup({ form, ranges, verify, check, asking = false, dirty, load, speeds = [], counted, disabled, t, onRanges, onVerify, onStart }: TankMapSetupProps) {
  const locale = localeOf(t)
  const ways = tankMapWays(form)
  const toOwn = tankMapToOwn(form, counted)
  const fault = tankMapFault(ranges, form)
  const runs = tankMapRuns(ranges, form)
  const time = tankMapTime(form, runs, verify, load, speeds)
  const fast = tankNeedsFast(form)
  const n = String(Math.min(runs, TANK_MAP_CHECKED))
  // With plates and several fills only the program's check of the map knows the periods.
  const brief = fault ? null : (tankMapShort(ranges, form, counted) ?? check?.short ?? null)
  const briefSea = fault ? null : tankMapShortSea(ranges, form)
  return (
    <Card title={t('tank.map.title')} id="map">
      <p className="tank-hint">{t('tank.map.intro')}</p>
      <div className="tank-to-own" data-testid="tank-map-to-own">
        {toOwn.maps.map((q) => {
          const words = { move: tankMapMove(q.move, locale), T: String(q.own), n: String(tankMapRuns(q.ranges, form)), time: tankTimeRange(tankMapTime(form, tankMapRuns(q.ranges, form), verify, null, speeds), locale) }
          return (
            <button key={q.move} type="button" className="btn btn-sm" data-testid={`tank-map-to-own-${q.move}`} onClick={() => onRanges(q.ranges)}>
              {t(toOwn.maps.length > 1 ? 'tank.map.toOwnOf' : 'tank.map.toOwn', words)} <small>{t('tank.map.toOwnPlan', words)}</small>
            </button>
          )
        })}
        {toOwn.why === null ? (
          <small className="tank-hint">{t('tank.map.toOwnHint')} {TANK_MOVES.filter((k) => form.motion!.moves[k].length).length > 1 ? `${t('tank.map.toOwnAlone')} ` : ''}{t('tank.toOwnHonest')} {t('tank.map.toOwnSlow', { times: String(TANK_BREAKING) })}</small>
        ) : (
          <small className="tank-hint" data-testid="tank-map-to-own-why">{t('tank.map.toOwnNot')} {t(({ still: 'tank.map.toOwnStill', table: 'tank.toOwnTable', sea: 'tank.toOwnSea', several: 'tank.map.toOwnSeveral', start: 'tank.toOwnStart', none: 'tank.map.toOwnNone' } as const)[toOwn.why])}</small>
        )}
      </div>
      {ways.map((w) => (
        <Range key={w.name} way={w} range={ranges.find((r) => r.name === w.name) ?? null} form={form} t={t} onChange={(r) => onRanges(ways.flatMap((x) => (x.name === w.name ? (r ? [r] : []) : (ranges.find((y) => y.name === x.name) ?? []))))} />
      ))}
      {form.motion?.sea?.seed === null ? <p className="tank-hint" data-testid="tank-map-no-seed">{t('tank.map.noSeed')}</p> : null}
      {ways.length < 2 ? <p className="tank-hint">{t('tank.map.noMotion')}</p> : null}
      {form.evaporation && ways.some((r) => r.name.endsWith('.amplitude')) && !ranges.some((r) => r.name.endsWith('.amplitude') && Math.min(r.from, r.to) === 0) ? <p className="tank-hint" data-testid="tank-map-from-still">{t('tank.map.fromStill')}</p> : null}
      <Row label={t('tank.map.verify')} hint={t(verify === 'none' ? 'tank.map.verifyNone' : verify === 'vof' ? 'tank.map.verifyVof' : 'tank.map.verifyFine')}>
        <Choice
          id="tank-map-verify"
          label={t('tank.map.verify')}
          value={verify}
          onChange={onVerify}
          options={[{ value: 'none', label: t('tank.map.no') }, { value: 'fine', label: t('tank.map.fine', { n }) }, { value: 'vof', label: t('tank.map.vof', { n }), disabled: fast, title: fast ? t('tank.checkFineHint') : undefined }]}
        />
      </Row>
      {fault ? (
        <p className="tank-bad" data-testid="tank-map-fault">{fault[locale]}</p>
      ) : (
        <p data-testid="tank-map-plan">
          <b>{t('tank.map.runs', { n: String(runs) })}</b> · {t('tank.estimate')} {tankTimeRange(time, locale)}{time.measured ? ` (${t('tank.measuredHere')})` : ''}
          {time.now !== null && load !== null && !time.measured ? ` · ${loadText(load, time.now, t)}` : ''}
          <small className="tank-hint tank-map-note">{t(time.measured ? 'tank.estimateOwn' : 'tank.map.estimateNote')}</small>
        </p>
      )}
      {brief || briefSea ? (
        <div className="notice-card warning" data-testid="tank-map-short">
          <span className="grow">
            {brief ? <p>{t(ranges.some((r) => r.name === 'fill') ? 'tank.map.short' : 'tank.map.shortOne', { end: shown(form.endTime), n: String(brief.n), of: String(brief.of), do: shown(brief.end) })}</p> : null}
            {briefSea ? <p>{t(briefSea.of > 1 ? 'tank.map.shortSea' : 'tank.map.shortSeaOne', { end: shown(form.endTime), n: String(briefSea.n), of: String(briefSea.of), do: shown(briefSea.end) })}</p> : null}
          </span>
        </div>
      ) : null}
      {check?.sea && !fault ? (
        <>
          <p className="tank-hint">{t('tank.map.seaFirst')}</p>
          <SeaSaid said={check.sea} t={t} />
        </>
      ) : null}
      {asking && !fault ? <p className="tank-hint" role="status" data-testid="tank-map-asking"><span className="spinner" /> {t('tank.map.asking')}</p> : null}
      {check && !fault ? (
        check.ran && check.bad === 0 && check.ok ? (
          <p className="tank-hint" data-testid="tank-map-check">{t('tank.map.allRun')}</p>
        ) : (
          <div className="notice-card warning" data-testid="tank-map-check">
            <span className="grow">{!check.ran || !check.runs ? check.lines.join(' ') : t('tank.map.someBad', { n: String(check.bad), of: String(check.runs) })}</span>
            {check.runs ? (
              <details>
                <summary>{t('tank.checkLines')}</summary>
                <pre className="tank-said">{check.lines.slice(0, 40).join('\n')}</pre>
              </details>
            ) : null}
          </div>
        )
      ) : null}
      <button className="btn btn-primary" disabled={fault !== null || disabled !== null} title={disabled ?? undefined} data-testid="tank-map-start" onClick={onStart}>
        <Icon name="zap" size={13} /> {t(dirty ? 'tank.map.saveStart' : 'tank.map.start')}
      </button>
    </Card>
  )
}

/** The place of a value on the 13 steps of the colour scale. */
const shade = (v: number, least: number, most: number) => (most > least ? Math.round((12 * (v - least)) / (most - least)) : 6)

function Detail({ row, axes, tank, stale, busy, t, onOpen }: { row: TankMapRow; axes: string[]; tank: TankForm | null; stale: boolean; busy: boolean; t: Translate; onOpen(row: TankMapRow): void }) {
  const locale = localeOf(t)
  const natural = row.figures.naturalPeriod
  const ways = natural === undefined ? null : tankMapPeriods(tank, natural)
  const size = tank ? tankExtent(tank) : [0, 0, 0]
  const verdict = ({ agrees: 'tank.map.agrees', agreesAtEnd: 'tank.map.agrees', parts: 'tank.map.apart', partsAtEnd: 'tank.map.apart' } as const)[row.verdict as 'agrees'] ?? 'tank.map.withheld'
  return (
    <section className="tank-card" data-testid="tank-map-detail">
      <h3>{axes.map((a, i) => `${tankMapName(a, locale)} ${tankMapValue(a, row.values[i])}`).join(', ')}</h3>
      {row.trust === 'failed' ? (
        <div className="notice-card error"><span className="grow">{t('tank.map.failedRow')}: {row.error}</span></div>
      ) : row.trust === 'no' ? (
        <div className="notice-card warning">
          <span className="grow">
            <b>{t('tank.map.untrusted')}</b>
            <ul>{row.warnings.map((w) => <li key={w} data-code={w}>{tankMapWarning(w, locale)}</li>)}</ul>
          </span>
        </div>
      ) : (
        <>
          <p className="tank-hint">{t('tank.map.trusted')}</p>
          {row.warnings.map((w) => <p key={w} className="tank-hint" data-code={w}>{tankMapWarning(w, locale)}.</p>)}
        </>
      )}
      <dl className="tank-facts">
        {tankMapFigures({ rows: [row] }).map((k) => {
          const w = tankMapFigureWords(k, locale)
          return [<dt key={k}>{w.name}</dt>, <dd key={`${k}v`}>{shown(row.figures[k]!)} {w.unit}</dd>]
        })}
        {natural === undefined
          ? null
          : ways
            ? (['along', 'across'] as const).map((d) => ways[d] === null ? null : [<dt key={d}>{t(d === 'along' ? 'tank.map.naturalAlong' : 'tank.map.naturalAcross', { n: shown(size[d === 'along' ? 0 : 1]) })}</dt>, <dd key={`${d}v`} data-testid={`tank-map-natural-${d}`}>{shown(ways[d]!, 3)} s</dd>])
            : [<dt key="p">{t('tank.map.naturalLongest')}</dt>, <dd key="pv" data-testid="tank-map-natural">{shown(natural, 3)} s</dd>]}
        {row.figures.lengthInTp !== undefined ? [<dt key="l">{t('tank.sea.length')}</dt>, <dd key="lv">{shown(row.figures.lengthInTp, 3)}</dd>] : null}
      </dl>
      {natural !== undefined && (!ways || (ways.along !== null && ways.across !== null && size[0] !== size[1])) ? <p className="tank-hint" data-testid="tank-map-natural-hint">{t(ways ? 'tank.map.naturalWays' : 'tank.map.naturalHint')}</p> : null}
      {row.figures.borPerDay !== undefined ? <p className="tank-hint" data-testid="tank-map-bor">{t('tank.map.bor', { time: shown(row.figures.time ?? 0) })}</p> : null}
      {row.figures.largestForce !== undefined ? <p className="tank-hint">{t('tank.map.peak')}</p> : null}
      {row.checkedBy ? (
        <p data-testid="tank-map-verdict">
          {t(row.checkedBy === 'fine' ? 'tank.map.byFine' : 'tank.map.byVof')}: {t(verdict)}
          {row.figures.massApart !== undefined ? `, ${t('tank.map.massApart', { n: shown(100 * Math.abs(row.figures.massApart), 2) })}` : ''}
        </p>
      ) : null}
      <button className="btn" disabled={stale || busy} title={stale ? t('tank.map.openStale') : undefined} data-testid="tank-map-open" onClick={() => onOpen(row)}>
        <Icon name="file" size={12} /> {t('tank.map.open')}
      </button>
    </section>
  )
}

/** Its pressure at the end needs the words of a shut tank that is shaken gently. */
const mixed = (r: TankMapRow) => r.figures.layerMixing !== undefined
const gentle = (r: TankMapRow) => r.figures.pressureEnd !== undefined && (r.figures.brokenShare ?? 0) < TANK_MOSTLY_BROKEN

export function TankMapView({ data, form = null, busy, t, onOpen, onOpenFile, onAgain }: { data: TankMapReply; form?: TankForm | null; busy: boolean; t: Translate; onOpen(row: TankMapRow): void; onOpenFile(path: string): void; onAgain?(): void }) {
  const locale = localeOf(t)
  const table = data.table
  const axes = useMemo(() => tankMapAxes(table, data.asked?.over ?? []), [table, data.asked])
  const [picked, setPicked] = useState<{ across: string; down: string } | null>(null)
  const [figure, setFigure] = useState<TankMapFigure | null>(null)
  const [held, setHeld] = useState<Record<string, number>>({})
  const [cell, setCell] = useState<[number, number] | null>(null)
  /** A re-computed condition chosen from their list: its row, which no cell need show. */
  const [direct, setDirect] = useState<number | null>(null)
  if (!table) return null
  const figures = tankMapFigures(table)
  const key = figure && figures.includes(figure) ? figure : figures[0]
  // The longer way goes across the page, unless other two are chosen.
  const order = axes.map((_, i) => i).filter((i) => i < 2).sort((a, b) => axes[b].values.length - axes[a].values.length)
  const find = (name: string | undefined, or: number | undefined) => { const i = axes.findIndex((a) => a.name === name); return i < 0 ? (or ?? null) : i }
  const across = find(picked?.across, order[0]) ?? 0
  const down = axes.length < 2 ? null : [find(picked?.down, order[1])!, ...axes.keys()].find((i) => i !== across)!
  const others = axes.flatMap((a, i) => (i === across || i === down ? [] : [{ ...a, i }]))
  const grid = key && axes.length ? tankMapGrid(table, axes, { across, down, figure: key, held: axes.map((a) => held[a.name] ?? null) }) : null
  const checked = table.rows.flatMap((r, i) => (r.checkedBy ? [i] : []))
  const at = direct !== null && direct < table.rows.length ? null : grid && cell && cell[0] < grid.down.length && cell[1] < grid.across.length ? cell : (grid?.worst ?? null)
  const row = at && grid ? grid.cells[at[0]][at[1]].row : at === null && direct !== null ? (table.rows[direct] ? direct : null) : null
  const words = key ? tankMapFigureWords(key, locale) : null
  const spread = key ? tankMapSpread(table, key) : null
  const untrusted = table.rows.filter((r) => r.trust === 'no').length
  const failed = table.rows.filter((r) => r.trust === 'failed').length
  const names = axes.map((a) => ({ value: a.name, label: tankMapName(a.name, locale) }))
  return (
    <div data-testid="tank-map">
      {data.stale ? <div className="notice-card warning">{t('tank.map.stale')}</div> : null}
      <OlderCard made={data.made} t={t} busy={busy} onAgain={data.asked ? onAgain : undefined} />
      <p data-testid="tank-map-summary">
        {t('tank.map.done', { n: String(table.rows.length), of: String(Math.max(data.wanted, table.rows.length)) })}
        {untrusted ? ` ${t('tank.map.untrustedCount', { n: String(untrusted) })}` : ''}
        {failed ? ` ${t('tank.map.failedCount', { n: String(failed) })}` : ''}
      </p>
      {grid && words && key ? (
        <>
          <div className="tank-map-picks">
            <label>{t('tank.map.show')} <Pick id="tank-map-figure" value={key} label={t('tank.map.show')} options={figures.map((k) => ({ value: k, label: tankMapFigureWords(k, locale).name }))} onChange={(v) => setFigure(v as TankMapFigure)} /></label>
            {down !== null ? (
              <>
                <label>{t('tank.map.across')} <Pick id="tank-map-across" value={axes[across].name} label={t('tank.map.across')} options={names} onChange={(v) => { setCell(null); setPicked({ across: v, down: v === axes[down].name ? axes[across].name : axes[down].name }) }} /></label>
                <label>{t('tank.map.down')} <Pick id="tank-map-down" value={axes[down].name} label={t('tank.map.down')} options={names} onChange={(v) => { setCell(null); setPicked({ down: v, across: v === axes[across].name ? axes[down].name : axes[across].name }) }} /></label>
              </>
            ) : null}
            {others.map((a) => (
              <label key={a.name}>
                {tankMapName(a.name, locale)}{' '}
                <Pick id={`tank-map-held-${a.name}`} value={held[a.name] === undefined ? '' : String(held[a.name])} label={tankMapName(a.name, locale)} options={[{ value: '', label: t('tank.map.worstOf') }, ...a.values.map((v) => ({ value: String(v), label: tankMapValue(a.name, v) }))]} onChange={(v) => setHeld(({ [a.name]: _, ...rest }) => (v === '' ? rest : { ...rest, [a.name]: Number(v) }))} />
              </label>
            ))}
          </div>
          <figure className="tank-plot tank-map-figure">
            <figcaption>
              <b>{words.name}{words.unit ? `, ${words.unit}` : ''}</b> {others.some((a) => held[a.name] === undefined) ? <span>{t('tank.map.overOthers')}</span> : null}
            </figcaption>
            {key === 'timesStill' ? <div className="notice-card warning" data-testid="tank-map-still-note"><span className="grow">{t('tank.map.stillNote')}</span></div> : null}
            {key === 'borPerDay' ? <div className="notice-card warning" data-testid="tank-map-bor-note"><span className="grow">{t('tank.map.bor', { time: shown(table.rows[0]?.figures.time ?? 0) })}</span></div> : null}
            {key === 'pressureEnd' && table.rows.some(gentle) ? <GentleCard t={t} mixed={table.rows.some(mixed)} /> : null}
            {key === 'largestForce' || key === 'largestMoment' ? <div className="notice-card warning" data-testid="tank-map-peak-note"><span className="grow">{t('tank.map.peak')}</span></div> : null}
            <div className="tank-map-scroll">
              <table className="tank-map-grid">
                <thead>
                  <tr>
                    <th scope="col"><small>{down === null ? '' : `${tankMapName(axes[down].name, locale)} ↓ `}{tankMapName(axes[across].name, locale)} →</small></th>
                    {grid.across.map((v) => <th key={v} scope="col">{tankMapValue(axes[across].name, v)}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {grid.cells.map((line, y) => (
                    <tr key={y}>
                      <th scope="row">{down === null ? '' : tankMapValue(axes[down].name, grid.down[y])}</th>
                      {line.map((c, x) => {
                        const worst = grid.worst?.[0] === y && grid.worst[1] === x
                        const on = at?.[0] === y && at[1] === x
                        const said = c.value === null ? t(({ failed: 'tank.map.cellFailed', waiting: 'tank.map.cellWaiting', none: 'tank.map.cellNone' } as const)[c.why ?? 'none']) : `${shown(c.value, 3)} ${words.unit}${worst ? `, ${t('tank.map.worst')}` : ''}${c.trust ? '' : `, ${t('tank.map.untrusted')}: ${table.rows[c.row!].warnings.map((w) => tankMapWarning(w, locale)).join('; ')}`}`
                        return (
                          <td key={x}>
                            <button type="button" className={`tank-map-cell${c.value === null ? ' empty' : ` h${shade(c.value, grid.least, grid.most)}`}${c.value !== null && !c.trust ? ' untrusted' : ''}${worst ? ' worst' : ''}${on ? ' on' : ''}`} disabled={c.row === null} title={said} aria-label={said} aria-pressed={on} data-testid={`tank-map-cell-${y}-${x}`} onClick={() => { setDirect(null); setCell([y, x]) }}>
                              {c.value === null ? (c.why === 'failed' ? <span>{t('tank.map.failedShort')}</span> : '') : <span>{shown(c.value, 3)}{c.trust ? '' : ' *'}</span>}
                              {worst ? <em>{t('tank.map.worst')}</em> : null}
                            </button>
                          </td>
                        )
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="tank-legend" data-testid="tank-map-legend">
              <span>{shown(grid.least, 3)} <i className="tank-map-scale" /> {shown(grid.most, 3)} {words.unit}</span>
              <span><i className="tank-map-cell untrusted key" /> * {t('tank.map.legendUntrusted')}</span>
              <span><i className="tank-map-cell empty key" /> {t('tank.map.legendEmpty')}</span>
            </div>
            <p className="tank-hint">{t('tank.map.between')}</p>
          </figure>
          {spread ? (
            <section className="tank-card" data-testid="tank-map-spread">
              <h3>{t('tank.map.spread')}: {words.name}{words.unit ? `, ${words.unit}` : ''}</h3>
              <p className="tank-hint">{t('tank.map.spreadHint')}</p>
              <div className="tank-map-scroll">
                <table className="tank-map-spread">
                  <thead>
                    <tr>
                      {spread.names.map((a) => <th key={a} scope="col">{tankMapName(a, locale)}</th>)}
                      {(['runs', 'mean', 'deviation', 'least', 'most'] as const).map((k) => <th key={k} scope="col">{t(`tank.map.spread.${k}`)}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {spread.rows.map((r) => (
                      <tr key={r.values.join()}>
                        {r.values.map((v, i) => <th key={i} scope="row">{tankMapValue(spread.names[i], v)}</th>)}
                        <td>{r.n}</td><td>{shown(r.mean, 3)}</td><td>{r.deviation === null ? '' : shown(r.deviation, 2)}</td><td>{shown(r.least, 3)}</td><td>{shown(r.most, 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          ) : null}
        </>
      ) : <p className="tank-empty">{t('tank.map.nothing')}</p>}
      {checked.length ? (
        <p className="tank-map-checked" data-testid="tank-map-checked">
          {t('tank.map.checkedRows')}{' '}
          {checked.map((i) => (
            <button key={i} type="button" className="btn btn-sm" aria-pressed={row === i} onClick={() => setDirect(i)}>{table.axes.map((a, j) => tankMapValue(a, table.rows[i].values[j])).join(', ')}</button>
          ))}
        </p>
      ) : null}
      {row !== null && key !== 'pressureEnd' && gentle(table.rows[row]) ? <GentleCard t={t} mixed={mixed(table.rows[row])} /> : null}
      {row !== null ? <Detail row={table.rows[row]} axes={table.axes} tank={form && !data.stale ? tankOfMapRow(form, table.axes, table.rows[row].values, data.asked ?? undefined) : null} stale={data.stale} busy={busy} t={t} onOpen={onOpen} /> : null}
      {data.report ? (
        <details data-testid="tank-map-report">
          <summary>{t('tank.map.report')}</summary>
          <article className="tank-report"><Markdown text={data.report} /></article>
        </details>
      ) : null}
      <p className="tank-hint">
        {t('tank.from', { file: data.source })}{' '}
        <button className="btn btn-sm" onClick={() => onOpenFile(data.source)}><Icon name="file" size={12} /> {t('tank.map.openTable')}</button>
      </p>
    </div>
  )
}

export function TankMapBar({ data, part, t }: { data: TankMapReply; part?: string; t: Translate }) {
  const p = data.progress
  const share = p && p.total > 0 && !p.checking ? p.done / p.total : null
  // Of the run's own lines, which may be ahead of `data` by a moment.
  const at = p?.checking && part?.startsWith('check ') ? runPartWords(part, localeOf(t)) : null
  return (
    <div className="tank-map-bar" data-testid="tank-map-progress">
      <div className={`progress${share === null ? ' indeterminate' : ''}`}><i style={share === null ? undefined : { width: `${100 * share}%` }} /></div>
      <span className="tank-hint">
        {p?.checking ? `${t('tank.map.checkingRows')}${at ? ` (${at})` : ''}` : p ? `${t('tank.map.progress', { n: String(p.done), of: String(p.total) })}${p.left === null ? '' : ` · ${t('tank.left', { time: tankTime(p.left, localeOf(t)) })}`}` : t('tank.queued')}. {t('tank.map.closable')}
      </span>
    </div>
  )
}

/** What the page of the map keeps and asks for. `start` saves the form first and gives the path it is in, or null. */
export function TankMapPane({ path, form, dirty, run, going, active, load, speeds, counted, blocked, t, onStart, onOpenTank, onOpenFile, onError }: {
  path: string
  form: TankForm
  dirty: boolean
  run: RunInfo | null
  going: boolean
  active: boolean
  load: number | null
  speeds: readonly RunSpeed[]
  counted: TankOwn | null
  blocked: string | null
  t: Translate
  onStart(binary: string, args: ReturnType<typeof tankMapArgs>): Promise<void>
  onOpenTank(path: string): void
  onOpenFile(path: string): void
  onError(err: unknown): void
}) {
  const locale = localeOf(t)
  const [data, setData] = useState<TankMapReply | null>(null)
  const [ranges, setRanges] = useState<TankMapRange[] | null>(null)
  const [verify, setVerify] = useState<TankMapVerify | null>(null)
  const [check, setCheck] = useState<TankMapCheck | null>(null)
  const [asking, setAsking] = useState(false)
  const [busy, setBusy] = useState(false)
  const live = run !== null && (run.status === 'running' || run.status === 'queued')
  const fetchMap = useCallback(async () => setData(await api.tankMap(path).catch(() => null)), [path])
  useEffect(() => {
    void fetchMap()
    if (!live || !active) return
    const id = setInterval(() => void fetchMap(), 2500)
    return () => clearInterval(id)
  }, [fetchMap, live, active, run?.id, run?.status])

  // The page opens on what was asked for last, where it can state it; then on the fill and the first move.
  const last = useMemo(() => (data?.asked ? tankMapRanges(data.asked.over, form) : null), [data?.asked, form])
  const now = ranges ?? last ?? tankMapWays(form).slice(0, 2)
  const how = tankAccurateBar(form) && verify === 'vof' ? 'fine' : (verify ?? 'none')
  const over = tankMapFault(now, form) ? null : tankMapOver(now, form)

  const asker = useRef<ReturnType<typeof latest<{ path: string; over: string[] }, TankMapCheck>> | null>(null)
  asker.current ??= latest((q) => api.tankMapCheck(q), (_, a) => {
    setCheck(a)
    setAsking(false)
  })
  const word = over && !dirty && !going ? JSON.stringify(over) : null
  useEffect(() => {
    setCheck(null)
    setAsking(Boolean(word && active))
    if (!word || !active) return
    const id = setTimeout(() => asker.current!.ask({ path, over: JSON.parse(word) as string[] }), 500)
    return () => {
      clearTimeout(id)
      asker.current!.drop()
    }
  }, [word, path, active])

  const start = async (words: readonly string[], v: TankMapVerify, as: TankMapAsked | null = null) => {
    setBusy(true)
    await onStart(TANK_MAP_BINARY, tankMapArgs(words, v, locale, as))
    setBusy(false)
  }
  const open = async (row: TankMapRow) => {
    if (!data?.table) return
    setBusy(true)
    try {
      onOpenTank((await api.tankMapCase({ path, axes: data.table.axes, values: row.values })).path)
    } catch (err) {
      onError(err)
    } finally {
      setBusy(false)
    }
  }
  const asked = data?.asked ?? null
  return (
    <div className="tank-map">
      {data?.state === 'running' ? <TankMapBar data={data} part={run?.part} t={t} /> : null}
      {data?.state === 'stopped' && asked && !live ? (
        <div className="notice-card warning" data-testid="tank-map-stopped">
          <span className="grow">
            {t('tank.map.stopped', { n: String(data.table?.rows.length ?? 0), of: String(data.wanted) })} {data.stale ? t('tank.map.stoppedStale') : ''}
            {data.error ? <small> {data.error}</small> : null}
          </span>
          <button className="btn btn-sm btn-primary" disabled={busy || going || blocked !== null || dirty} title={dirty ? t('tank.unsaved') : undefined} data-testid="tank-map-go-on" onClick={() => void start(asked.over, asked.verify, asked)}>
            <Icon name="play" size={12} /> {t('tank.map.goOn')}
          </button>
        </div>
      ) : null}
      <TankMapSetup form={form} ranges={now} verify={how} check={check} asking={asking} dirty={dirty} load={going ? null : load} speeds={speeds} counted={counted} disabled={blocked ?? (busy || going ? t('tank.running') : null)} t={t} onRanges={setRanges} onVerify={setVerify} onStart={() => over && void start(over, how)} />
      {data ? <TankMapView key={data.asked?.over.join() ?? ''} data={data} form={dirty ? null : form} busy={busy} t={t} onOpen={(r) => void open(r)} onOpenFile={onOpenFile} onAgain={going || dirty || blocked !== null || !asked ? undefined : () => void start(asked.over, asked.verify, asked)} /> : null}
    </div>
  )
}
