// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// What the runs of a tank gave, each number with the table it is from, whether
// that run came to its end, and what the program itself said of it.
import { barOf, type TankPlate, type TankResult, type TankResultsReply, type TankVerify } from '@cfd/shared'
import { basename, type Translate } from '../app/hooks'
import { Markdown } from '../assistant/Markdown'
import { Icon } from '../components/common/Icon'
import { shown } from './fields'
import { PlotLegend, TankPlot, type PlotLine } from './TankPlot'

/** A result with the name of the tank it is of; `other` is the one laid over. */
export interface ShownResult {
  result: TankResult
  axes: [number, number, number]
  name: string
  other: boolean
  flat: boolean
  liquid: string | null
  /** The case's own tank inside the block, and its baffles. */
  shaped: boolean
  plates: TankPlate[]
}

export function column(r: TankResult, name: string, factor = 1): Array<number | null> | null {
  const i = r.history.columns.indexOf(name)
  return i < 0 ? null : r.history.rows.map((v) => (v[i] === null ? null : factor === 1 ? v[i] : v[i]! * factor))
}

const last = (v: Array<number | null> | null): number | null => v?.at(-1) ?? null

/** Evaporated mass at the last row and its mean per hour. */
export function evaporation(r: TankResult): { mass: number; perHour: number } | null {
  const mass = last(column(r, 'evaporatedMass'))
  if (mass === null || !(r.reached > 0)) return null
  return { mass, perHour: (mass / r.reached) * 3600 }
}

/** What a closed tank's gas did, from the first row to the last. */
function GasFacts({ r, t }: { r: TankResult; t: Translate }) {
  const p = column(r, 'p0', 1e-5)
  if (!p) return null
  const span = (v: Array<number | null> | null, digits: number) => (v ? `${shown(v[0] ?? NaN, digits)} → ${shown(last(v) ?? NaN, digits)}` : '?')
  const vented = last(column(r, 'ventedMass'))
  return (
    <dl className="tank-facts" data-testid="tank-gas-facts">
      <dt>{t('tank.gasPressure')}</dt>
      <dd data-testid="tank-p0">{span(p, 6)} bar</dd>
      <dt>{t('tank.saturation')}</dt>
      <dd>{span(column(r, 'TSat'), 5)} K</dd>
      <dt>{t('tank.gasTemperature')}</dt>
      <dd>{span(column(r, 'gasTemperature'), 5)} K</dd>
      <dt>{t('tank.liquidTemperature')}</dt>
      <dd>{span(column(r, 'liquidTemperature'), 5)} K</dd>
      <dt>{t('tank.vented')}</dt>
      <dd data-testid="tank-vented">{vented ? `${shown(vented)} kg` : t('tank.ventedNone')}</dd>
    </dl>
  )
}

/** 1.43e4 J as "14.3 kJ". */
const energy = (J: number): string => (Math.abs(J) >= 1e6 ? `${shown(J / 1e6)} MJ` : Math.abs(J) >= 1e3 ? `${shown(J / 1e3)} kJ` : `${shown(J)} J`)

/** The heat of walls with a history: how much on the mean, how warm they are, and where it came from. */
function WallFacts({ r, t }: { r: TankResult; t: Translate }) {
  const w = r.walls
  if (!w) return null
  // The first row is the start, before the walls had a temperature.
  const T = column(r, 'wallTemperature')?.filter((v) => v !== null) ?? []
  const parts = { into: energy(w.intoFluid), outside: energy(w.outside) }
  return (
    <div data-testid="tank-wall-facts">
      <dl className="tank-facts">
        <dt>{t('tank.wallHeatMean')}</dt>
        <dd data-testid="tank-wall-mean">{shown(w.mean)} W</dd>
        {T.length ? (
          <>
            <dt>{t('tank.wallTemperature')}</dt>
            <dd>{shown(T[0]!, 5)} → {shown(T.at(-1)!, 5)} K</dd>
          </>
        ) : null}
        <dt>{t('tank.wallStored')}</dt>
        <dd data-testid="tank-wall-stored">{energy(w.stored)}</dd>
      </dl>
      <p className="tank-hint" data-testid="tank-wall-sum">{w.stored > 0 ? t('tank.wallSumKept', { ...parts, kept: energy(w.stored) }) : t('tank.wallSum', { ...parts, gave: energy(-w.stored) })}</p>
    </div>
  )
}

/** What boiled at the walls, and how much of the evaporated mass that is. */
function BoiledFacts({ r, t }: { r: TankResult; t: Translate }) {
  const boiled = r.walls?.boiled
  const mass = last(column(r, 'evaporatedMass'))
  if (boiled === undefined || mass === null) return null
  // The evaporated mass is the balance of the surface and the walls: vapour that condenses at the surface comes off it.
  const back = boiled > mass * (1 + 1e-6)
  return (
    <div data-testid="tank-boiled-facts">
      <dl className="tank-facts">
        <dt>{t('tank.wallBoiled')}</dt>
        <dd data-testid="tank-boiled">{shown(boiled)} kg{!back && mass > 0 ? ` (${t('tank.wallBoiledShare', { p: shown((100 * boiled) / mass, 3) })})` : ''}</dd>
      </dl>
      <p className="tank-hint" data-testid="tank-boiled-sum">{back ? t('tank.boiledBack', { all: shown(mass), walls: shown(boiled), back: shown(boiled - mass) }) : t('tank.boiledSum', { all: shown(mass), walls: shown(boiled), surface: shown(mass - boiled) })}</p>
    </div>
  )
}

/** The boil-off a day. The words beside it are part of it: a run of some seconds is no ship's daily rate. */
function BoilOff({ r, t }: { r: TankResult; t: Translate }) {
  const q = r.boilOff
  if (!q) return null
  return (
    <div className="tank-boiloff" data-testid="tank-boiloff">
      <dl className="tank-facts">
        <dt>{t(q.of === 'vented' ? 'tank.borVented' : 'tank.bor')}</dt>
        <dd>{shown(q.perDay, 3)} %</dd>
      </dl>
      <p data-testid="tank-bor-note">{/[가-힣]/.test(t('tank.bor')) ? q.caveat.ko : q.caveat.en}</p>
    </div>
  )
}

export function lineName(s: ShownResult, t: Translate): string {
  return `${t(s.result.kind === 'fast' ? 'tank.fast' : 'tank.accurate')}${s.other ? ` (${s.name})` : ''}`
}

function RunSummary({ s, t, onOpenFile, onView }: { s: ShownResult; t: Translate; onOpenFile(path: string): void; onView(s: ShownResult): void }) {
  const r = s.result
  const e = evaporation(r)
  const time = { t: shown(r.reached), end: r.endTime === null ? '?' : shown(r.endTime) }
  const state = r.state === 'whole' ? t('tank.stateWhole', time) : r.state === 'running' ? t('tank.stateRunning', time) : t('tank.stateStopped', time)
  return (
    <section className="tank-card" data-testid={`tank-result-${r.kind}${s.other ? '-other' : ''}`}>
      <h3>
        {lineName(s, t)} <span className={`pill ${r.state === 'whole' ? 'pill-ok' : r.state === 'running' ? 'pill-accent' : 'pill-warn'}`}>{state}</span>
      </h3>
      {r.state === 'stopped' ? <div className="notice-card warning">{t('tank.stoppedNote', time)}</div> : null}
      {r.stale ? <div className="notice-card warning" data-testid="tank-stale">{t('tank.stale')}</div> : null}
      {e ? (
        <>
          <dl className="tank-facts big">
            <dt>{t('tank.evaporated')}</dt>
            <dd data-testid="tank-evaporated">{shown(e.mass)} kg</dd>
            <dt>{t('tank.perHour')}</dt>
            <dd>{shown(e.perHour)} kg/h</dd>
          </dl>
          <GasFacts r={r} t={t} />
          <WallFacts r={r} t={t} />
          <BoiledFacts r={r} t={t} />
          <BoilOff r={r} t={t} />
          {r.broke ? <div className="notice-card warning" data-testid="tank-broke">{t('tank.broke')}</div> : null}
        </>
      ) : null}
      {r.said.length ? (
        <details>
          <summary>{t('tank.said')}</summary>
          <pre className="tank-said">{r.said.join('\n')}</pre>
        </details>
      ) : null}
      <p className="tank-hint">
        {t('tank.from', { file: r.source })}
        {r.history.rows.length < r.history.total ? `. ${t('tank.thinned', { n: r.history.rows.length, total: r.history.total })}` : ''}
      </p>
      <div className="tank-actions">
        <button className="btn btn-sm" onClick={() => onOpenFile(r.source)}>
          <Icon name="list" size={12} /> {t('tank.csv')}
        </button>
        {r.viewer ? (
          <button className="btn btn-sm" data-testid="tank-view3d" onClick={() => onView(s)}>
            <Icon name="cube" size={12} /> {t('tank.view3d')}
          </button>
        ) : null}
      </div>
    </section>
  )
}

const C = ['cx', 'cy', 'cz'] as const

/** The plots' lines; exported so a test can hold them against the file. */
export function plotLines(shownResults: ShownResult[], y: (s: ShownResult) => Array<number | null> | null, t: Translate, x: (s: ShownResult) => Array<number | null> | null = (s) => column(s.result, 't')): PlotLine[] {
  return shownResults.flatMap((s) => {
    const [xs, ys] = [x(s), y(s)]
    return xs && ys && ys.some((v) => v !== null) ? [{ name: lineName(s, t), kind: s.result.kind, other: s.other, x: xs, y: ys }] : []
  })
}

export function TankPlots({ results, flat, t }: { results: ShownResult[]; flat: boolean; t: Translate }) {
  const time = `${t('tank.time')}, s`
  const centre = (axis: 0 | 1 | 2) => (s: ShownResult) => column(s.result, C[s.axes[axis]])
  const own = (name: string, factor = 1) => plotLines(results, (s) => column(s.result, name, factor), t)
  const rate = plotLines(results, (s) => column(s.result, 'liquidMassRate', -3600), t)
  return (
    <>
      <PlotLegend lines={results.map((s) => ({ name: lineName(s, t), kind: s.result.kind, other: s.other }))} />
      <div className="tank-plots">
        <TankPlot path id="path" title={t('tank.path')} unit="m" xLabel={`${t('tank.across')}, m`} lines={plotLines(results, centre(2), t, centre(1))} />
        <TankPlot id="across" title={t('tank.across')} unit="m" xLabel={time} lines={plotLines(results, centre(1), t)} />
        <TankPlot id="up" title={t('tank.up')} unit="m" xLabel={time} lines={plotLines(results, centre(2), t)} />
        {flat ? null : <TankPlot id="along" title={t('tank.along')} unit="m" xLabel={time} lines={plotLines(results, centre(0), t)} />}
        <TankPlot id="area" title={t('tank.area')} unit="m²" xLabel={time} lines={plotLines(results, (s) => column(s.result, 'interfaceArea'), t)} />
        <TankPlot id="mass" title={t('tank.evaporated')} unit="kg" xLabel={time} lines={plotLines(results, (s) => column(s.result, 'evaporatedMass'), t)} />
        <TankPlot id="rate" title={t('tank.rate')} unit="kg/h" xLabel={time} lines={rate} />
        {/* What a closed tank loses is what its vent lets out: the evaporation there is no boil-off. */}
        <TankPlot id="bor" title={t('tank.borPlot')} unit="%" xLabel={time} lines={plotLines(results, (s) => (column(s.result, 'p0') ? null : column(s.result, 'borPerDay')), t)} />
        <TankPlot id="p0" title={t('tank.gasPressure')} unit="bar" xLabel={time} lines={own('p0', 1e-5)} />
        <TankPlot id="tsat" title={t('tank.saturation')} unit="K" xLabel={time} lines={own('TSat')} />
        <TankPlot id="gasT" title={t('tank.gasTemperature')} unit="K" xLabel={time} lines={own('gasTemperature')} />
        <TankPlot id="liquidT" title={t('tank.liquidTemperature')} unit="K" xLabel={time} lines={own('liquidTemperature')} />
        <TankPlot id="vented" title={t('tank.vented')} unit="kg" xLabel={time} lines={own('ventedMass')} />
        <TankPlot id="ventRate" title={t('tank.ventRate')} unit="kg/h" xLabel={time} lines={own('ventRate', 3600)} />
        <TankPlot id="wallHeat" title={t('tank.wallHeat')} unit="W" xLabel={time} lines={own('wallHeat')} />
        <TankPlot id="wallT" title={t('tank.wallTemperature')} unit="K" xLabel={time} lines={own('wallTemperature')} />
        <TankPlot id="wallStored" title={t('tank.wallStored')} unit="kJ" xLabel={time} lines={own('wallStored', 1e-3)} />
        <TankPlot id="wallBoiled" title={t('tank.wallBoiled')} unit="kg" xLabel={time} lines={own('wallBoiled')} />
      </div>
    </>
  )
}

const named = (d: TankResultsReply, results: TankResult[], other: boolean): ShownResult[] => results.map((result) => ({ result, axes: d.axes, name: basename(d.path).replace(/\.jsonc$/i, ''), other, flat: d.flat, liquid: d.liquid, shaped: d.shaped, plates: d.plates }))

export interface TankResultsViewProps {
  data: TankResultsReply
  other: TankResultsReply | null
  t: Translate
  /** A run of this tank is going on. */
  going?: boolean
  onOpenFile(path: string): void
  onView(s: ShownResult): void
}

export function TankResultsView({ data, other, t, going, onOpenFile, onView }: TankResultsViewProps) {
  const all = [...named(data, data.results, false), ...(other ? named(other, other.results, true) : [])]
  if (!all.length) return <p className="tank-empty" data-testid="tank-none">{t(going ? 'tank.waiting' : 'tank.none')}</p>
  return (
    <div data-testid="tank-results">
      <div className="tank-cards">
        {all.map((s) => (
          <RunSummary key={s.result.dir} s={s} t={t} onOpenFile={onOpenFile} onView={onView} />
        ))}
      </div>
      <TankPlots results={all} flat={data.flat} t={t} />
    </div>
  )
}

/** `verify.md` as a page, the report's own verdict on top. */
export function TankVerifyView({ data, t, going, onOpenFile }: { data: TankResultsReply; t: Translate; going?: boolean; onOpenFile(path: string): void }) {
  const v: TankVerify | null = data.verify
  if (!v) return <p className="tank-empty">{t(going ? 'tank.checking' : 'tank.noVerify')}</p>
  const rest = v.verdict ? v.markdown.replace(v.verdict, '') : v.markdown
  const runs = named(data, v.runs, false)
  const fine = v.runs.length === 2 && v.runs[0].kind === v.runs[1].kind
  // Against the fast program on finer cells both runs are its own: the finer one is drawn dashed under its folder's name.
  const pair = fine ? [runs[0], { ...runs[1], other: true, name: basename(v.runs[1].dir) }] : runs
  return (
    <div data-testid="tank-verify">
      {v.stale ? <div className="notice-card warning">{t('tank.reportStale')}</div> : null}
      {v.verdict ? (
        <div className="tank-verdict" data-testid="tank-verdict">
          <Markdown text={v.verdict} />
        </div>
      ) : null}
      {runs.length === 2 ? <TankPlots results={pair} flat={data.flat} t={t} /> : null}
      <article className="tank-report">
        <Markdown text={rest} />
      </article>
      <p className="tank-hint">{t('tank.from', { file: v.source })}</p>
      <button className="btn btn-sm" onClick={() => onOpenFile(v.source)}>
        <Icon name="file" size={12} /> {t('tank.openFile')}
      </button>
    </div>
  )
}
