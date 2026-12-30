// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// What the runs of a tank gave, each number with the table it is from, whether
// that run came to its end, and what the program itself said of it.
import { useState } from 'react'
import { barOf, NEAR_BREAKING, tankBoilOffCaveat, tankGentleWords, tankMixingWords, TANK_MIXING_WITHHELD, TANK_OLDER, type TankCurve, type TankMade, type TankPlate, type TankRange, type TankResult, type TankResultsReply, type TankStill, type TankVerify, type TankWallLoad, type TankWays } from '@cfd/shared'
import { basename, type Translate } from '../app/hooks'
import { Markdown } from '../assistant/Markdown'
import { Icon } from '../components/common/Icon'
import { Pick, shown } from './fields'
import { localeOf } from './TankFormView'
import { PlotLegend, TankPlot, type PlotLine } from './TankPlot'

/** A result with the name of the tank it is of; `other` is the one laid over. */
export interface ShownResult {
  result: TankResult
  axes: [number, number, number]
  name: string
  other: boolean
  flat: boolean
  liquid: string | null
  /** The fast run beside the same tank standing still. */
  still?: TankStill | null
  /** The fast run beside the same tank with what waves mix the other way round. */
  ways?: TankWays | null
  /** The case's own tank inside the block, and its baffles. */
  shaped: boolean
  plates: TankPlate[]
  ownPeriod?: TankResultsReply['ownPeriod']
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

/** How many times more than the same tank standing still, or the button that finds out. */
export function StillFacts({ q, t, busy, onRun }: { q: TankStill; t: Translate; busy: boolean; onRun?(): void }) {
  const locale = localeOf(t)
  const said = q.state === 'there' ? q.said : null
  return (
    <div className="tank-still" data-testid="tank-still" data-state={q.state}>
      {said ? (
        <>
          <p className="tank-still-line" data-testid="tank-still-line">{said.line[locale]}</p>
          <p className="tank-hint">{t('tank.still.masses', { moved: shown(q.moved!, 3), still: shown(q.still!, 3) })}</p>
          {said.cautions.map((c) => <p className="tank-hint" key={c.en}>{c[locale]}</p>)}
        </>
      ) : <TwinMissing of="still" state={q.state} t={t} busy={busy} onRun={onRun} />}
    </div>
  )
}

/** Why the run to hold beside this one is not there, and the button that computes it. */
function TwinMissing({ of, state, t, busy, onRun }: { of: 'still' | 'ways'; state: TankStill['state']; t: Translate; busy: boolean; onRun?(): void }) {
  return (
    <>
      <p>{t(`tank.${of}.${state === 'there' ? 'missing' : state}`)}</p>
      {onRun && (state === 'missing' || state === 'old') ? (
        <button className="btn btn-sm" data-testid={`tank-${of}-run`} disabled={busy} onClick={onRun}><Icon name="zap" size={12} /> {t(`tank.${of}.button`)}</button>
      ) : null}
    </>
  )
}

/** "from 0.2 to 0.5 kg", or one number where the two ends have the same digits. */
function fromTo([lo, hi]: [number, number], unit: string, t: Translate): string {
  const [a, b] = [shown(lo, 3), shown(hi, 3)]
  return a === b ? `${a} ${unit}` : t('tank.ways.from', { lo: a, hi: b, unit })
}

/** Why the evaporation above is from ... to ..., with what waves mix into the warm layer and without, or the button that finds the range. */
export function WaysFacts({ q, t, busy, onRun }: { q: TankWays; t: Translate; busy: boolean; onRun?(): void }) {
  const locale = localeOf(t)
  const r = q.state === 'there' ? q.range : null
  return (
    <div className="tank-still" data-testid="tank-ways" data-state={q.state}>
      {r ? (
        <>
          {r.same ? <p className="tank-still-line" data-testid="tank-ways-line">{r.line[locale]}</p> : null}
          <p data-testid="tank-ways-no-bounds">{r.noBounds[locale]}</p>
          <p className="tank-hint">{r.why[locale]}</p>
        </>
      ) : <TwinMissing of="ways" state={q.state} t={t} busy={busy} onRun={onRun} />}
    </div>
  )
}

/** What a closed tank's gas did, from the first row to the last. */
/** Beside a pressure that falls too little: a shut tank, shaken without breaking. */
export const GentleCard = ({ t, mixed, kind = 'fast' }: { t: Translate; mixed: boolean; kind?: TankResult['kind'] }) => <div className="notice-card warning" data-testid="tank-gentle"><span className="grow">{tankGentleWords(mixed, kind)[localeOf(t)]}</span></div>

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
function BoilOff({ r, range, t }: { r: TankResult; range: TankRange | null; t: Translate }) {
  const q = r.boilOff
  const both = range?.perDay ?? null
  if (!q && !both) return null
  return (
    <div className="tank-boiloff" data-testid="tank-boiloff">
      <dl className={both ? 'tank-facts big' : 'tank-facts'}>
        <dt>{t((both ? range!.of : q!.of) === 'vented' ? 'tank.borVented' : 'tank.bor')}</dt>
        <dd>{both ? fromTo(both, '%', t) : `${shown(q!.perDay, 3)} %`}</dd>
      </dl>
      <p data-testid="tank-bor-note">{(q?.caveat ?? tankBoilOffCaveat(r.reached, r.broke))[localeOf(t)]}</p>
    </div>
  )
}

/** 12345 N as "12.35 kN". */
const big = (v: number, unit: string, digits = 4): string => (Math.abs(v) >= 1e6 ? `${shown(v / 1e6, digits)} M${unit}` : Math.abs(v) >= 1e3 ? `${shown(v / 1e3, digits)} k${unit}` : `${shown(v, digits)} ${unit}`)

/** The force and the moment on the tank, whether they add up, and what is left out of them. */
function LoadFacts({ r, t }: { r: TankResult; t: Translate }) {
  const q = r.loads
  if (!q) return null
  const off = q.balance && (q.balance.worst ?? q.balance.run)
  const gas = q.gasLeftOut
  return (
    <div className="tank-loads" data-testid="tank-load-facts">
      <h4>{t('tank.load.card')}</h4>
      <dl className="tank-facts">
        <dt>{t('tank.load.force')}</dt>
        <dd data-testid="tank-force">{big(q.force.value, 'N')} ({t('tank.load.at', { t: shown(q.force.t) })})</dd>
        <dt>{t('tank.load.moment')}</dt>
        <dd data-testid="tank-moment">{big(q.moment.value, 'N·m')} ({t('tank.load.at', { t: shown(q.moment.t) })})</dd>
      </dl>
      {(['force', 'moment'] as const).map((k) => {
        const why = q[k].impact
        return why ? <p className="tank-bad" key={k} data-testid={`tank-${k}-hit`}>{t(`tank.load.${k}`)}: {t(why === 'noPeriod' ? 'tank.load.noPeriod' : 'tank.load.impactSteps')}</p> : null
      })}
      {off === null ? null : off < 0.01 ? (
        <p className="tank-hint" data-testid="tank-force-sum">{t('tank.load.sumOk', { p: shown(100 * off, 2) })}</p>
      ) : (
        <div className="notice-card warning" data-testid="tank-force-sum">{t('tank.load.sumBad', { p: shown(100 * off, 2) })}</div>
      )}
      <p className="tank-hint" data-testid="tank-force-gauge">{gas ? t('tank.load.closedGauge', { span: gas.most - gas.least > 1e-5 * gas.most ? `${barOf(gas.least, 5)} ~ ${barOf(gas.most, 5)}` : barOf(gas.first, 5) }) : t('tank.load.gauge')}</p>
      <p className="tank-hint">{t('tank.load.friction')}</p>
    </div>
  )
}

/** The points of the walls. A largest value that a wave's hit made is never shown without the words that go with it. */
function PointFacts({ r, t }: { r: TankResult; t: Translate }) {
  const q = r.pressures
  if (!q?.points.length) return null
  return (
    <div className="tank-loads" data-testid="tank-point-facts">
      <h4>{t('tank.load.points')}</h4>
      {q.points.map((p) => (
        <div className="tank-item" key={p.name} data-testid={`tank-pressure-${p.name}`} data-impact={p.impact ?? ''}>
          <b>{p.name}</b>
          <dl className="tank-facts">
            <dt>{t('tank.load.largest')}</dt>
            <dd>{big(p.largest.value, 'Pa')} ({t('tank.load.at', { t: shown(p.largest.t) })})</dd>
            {p.impact ? (
              <>
                <dt>{t('tank.load.steps')}</dt>
                <dd>{t('tank.load.stepsOf', { n: p.steps, s: shown(p.lasts, 2) })}</dd>
              </>
            ) : null}
            <dt>{t('tank.load.tenth')}</dt>
            <dd>{big(p.tenth, 'Pa')}</dd>
            <dt>{t('tank.load.impulse')}</dt>
            <dd>{big(p.impulse, 'Pa·s')} ({t('tank.load.overs', { s: shown(p.impulseLasts, 2) })})</dd>
          </dl>
          {p.impact ? <p className="tank-bad" data-testid={`tank-impact-${p.name}`}>{t(p.impact === 'noPeriod' ? 'tank.load.noPeriod' : 'tank.load.impactSteps')}</p> : null}
        </div>
      ))}
      {q.points.some((p) => p.impact) ? <div className="notice-card warning" data-testid="tank-impact-why">{t('tank.load.impactWhy')}</div> : null}
      <p className="tank-hint">{t('tank.load.pointsGauge')} {t('tank.load.impulseHint')}</p>
    </div>
  )
}

/** The wall of a column of tankLoads.csv in the reader's words, with the name it has in the file. */
const wallName = (w: Wall, t: Translate): string => (w.place === 'plate' ? t('tank.load.plate', { n: w.plate ?? 0 }) : w.place ? `${t(`tank.load.${w.place}`)} (${w.name})` : w.name)
type Wall = Omit<TankWallLoad, 'force' | 'impact'>

/** The force on the whole tank or one of its walls along the ship's axes, and the pressure at every point, over time. */
function LoadPlots({ results, flat, t }: { results: ShownResult[]; flat: boolean; t: Translate }) {
  const [wall, setWall] = useState('')
  const walls = results.flatMap((s) => s.result.loads?.walls ?? []).filter((w, i, all) => all.findIndex((o) => o.name === w.name) === i)
  const points = [...new Set(results.flatMap((s) => s.result.pressures?.points.map((p) => p.name) ?? []))]
  const time = `${t('tank.time')}, s`
  const lines = (of: (s: ShownResult) => TankCurve | undefined, factor = 1) => plotLines(results, (s) => of(s)?.v.map((v) => v * factor) ?? null, t, (s) => of(s)?.t ?? null)
  const force = (axis: 0 | 1 | 2) => (s: ShownResult) => {
    const q = s.result.loads
    return (wall === '' ? q?.whole : q?.walls.find((w) => w.name === wall)?.force)?.[s.axes[axis]]
  }
  const unit = (n: ReturnType<typeof lines>): [ReturnType<typeof lines>, string] => {
    const kilo = n.some((l) => l.y.some((v) => v !== null && Math.abs(v) >= 1e4))
    return kilo ? [n.map((l) => ({ ...l, y: l.y.map((v) => v && v / 1000) })), 'k'] : [n, '']
  }
  // A force of a hundredth of the largest one is drawn as small as it is: along an axis with none there is the last digits' noise.
  const span = 0.01 * Math.max(...results.map((s) => s.result.loads?.force.value ?? 0))
  // The largest value on this wall, or on the whole tank, was a hit: said at its curves.
  const hit = results.some((s) => (wall === '' ? s.result.loads?.force : s.result.loads?.walls.find((w) => w.name === wall))?.impact)
  if (!walls.length && !points.length && !results.some((s) => s.result.loads)) return null
  return (
    <>
      {results.some((s) => s.result.loads) ? (
        <div className="tank-over">
          <label>
            {t('tank.load.shown')}{' '}
            <Pick id="tank-load-wall" label={t('tank.load.shown')} value={wall} options={[{ value: '', label: t('tank.load.whole') }, ...walls.map((w) => ({ value: w.name, label: wallName(w, t) }))]} onChange={setWall} />
          </label>
        </div>
      ) : null}
      <div className="tank-plots" data-testid="tank-load-plots">
        {(['along', 'across', 'up'] as const).map((d, i) => {
          if (flat && i === 0) return null
          const [l, k] = unit(lines(force(i as 0 | 1 | 2)))
          return <TankPlot key={d} id={`force-${d}`} title={t(`tank.load.F${d}`)} unit={`${k}N`} xLabel={time} lines={l} span={span / (k ? 1000 : 1)} note={hit ? ` · ${t('tank.load.notDesign')}` : undefined} />
        })}
        {points.map((name) => {
          const of = (s: ShownResult) => s.result.pressures?.points.find((p) => p.name === name)
          const [l, k] = unit(lines((s) => of(s)?.curve))
          return <TankPlot key={name} id={`pressure-${name}`} title={t('tank.load.p', { name })} unit={`${k}Pa`} xLabel={time} lines={l} note={results.some((s) => of(s)?.impact) ? ` · ${t('tank.load.notDesign')}` : undefined} />
        })}
      </div>
    </>
  )
}

export function lineName(s: ShownResult, t: Translate): string {
  return `${t(s.result.kind === 'fast' ? 'tank.fast' : 'tank.accurate')}${s.other ? ` (${s.name})` : ''}`
}

/** An earlier version of the program made it: said where its figures stand, with the same run offered again. */
export function OlderCard({ made, t, busy, onAgain }: { made: TankMade | null; t: Translate; busy: boolean; onAgain?(): void }) {
  if (!made?.older) return null
  return (
    <div className="notice-card warning" data-testid="tank-older">
      <span className="grow">{TANK_OLDER[localeOf(t)]}</span>
      {onAgain ? (
        <button className="btn btn-sm" disabled={busy} data-testid="tank-again" onClick={onAgain}>
          <Icon name="play" size={12} /> {t('tank.again')}
        </button>
      ) : null}
    </div>
  )
}

function RunSummary({ s, t, busy, onStill, onWays, onAgain, onOpenFile, onView }: { s: ShownResult; t: Translate; busy: boolean; onStill?(): void; onWays?(): void; onAgain?(r: TankResult): void; onOpenFile(path: string): void; onView(s: ShownResult): void }) {
  const r = s.result
  const e = evaporation(r)
  // Neither is known to be right, and the truth may lie outside both: once both are there, neither stands alone in large figures.
  const range = r.kind === 'fast' && s.ways?.state === 'there' ? s.ways.range : null
  const time = { t: shown(r.reached), end: r.endTime === null ? '?' : shown(r.endTime) }
  const state = r.state === 'whole' ? t('tank.stateWhole', time) : r.state === 'running' ? t('tank.stateRunning', time) : t('tank.stateStopped', time)
  return (
    <section className="tank-card" data-testid={`tank-result-${r.kind}${s.other ? '-other' : ''}`}>
      <h3>
        {lineName(s, t)} <span className={`pill ${r.state === 'whole' ? 'pill-ok' : r.state === 'running' ? 'pill-accent' : 'pill-warn'}`}>{state}</span>
      </h3>
      {r.state === 'stopped' ? <div className="notice-card warning">{t('tank.stoppedNote', time)}</div> : null}
      {r.stale ? <div className="notice-card warning" data-testid="tank-stale">{t('tank.stale')}</div> : null}
      <OlderCard made={r.made} t={t} busy={busy} onAgain={s.other || !onAgain ? undefined : () => onAgain(r)} />
      {e ? (
        <>
          <dl className="tank-facts big">
            <dt>{t('tank.evaporated')}</dt>
            <dd data-testid="tank-evaporated">{range ? fromTo(range.mass, 'kg', t) : `${shown(e.mass)} kg`}</dd>
            <dt>{t('tank.perHour')}</dt>
            <dd>{range ? fromTo(range.perHour, 'kg/h', t) : `${shown(e.perHour)} kg/h`}</dd>
          </dl>
          {range ? (
            <p className="tank-hint" data-testid="tank-own-run">
              {t('tank.ways.own', { figures: [`${shown(e.mass)} kg`, `${shown(e.perHour)} kg/h`, ...(r.boilOff ? [t('tank.ways.aDay', { p: shown(r.boilOff.perDay, 3) })] : [])].join(', ') })} {t(s.ways!.on ? 'tank.ways.on' : 'tank.ways.off')}
            </p>
          ) : null}
          {r.kind === 'fast' && s.ways ? <WaysFacts q={s.ways} t={t} busy={busy} onRun={s.other ? undefined : onWays} /> : null}
          {range ? <BoilOff r={r} range={range} t={t} /> : null}
          {e.mass < 0 ? <p className="tank-hint" data-testid="tank-condensed">{t('tank.condensed')}</p> : null}
          {r.mixing ? <p className="tank-hint" data-testid="tank-mixed">{tankMixingWords(r.mixing)[localeOf(t)]}</p> : null}
          {r.kind === 'fast' && s.still ? <StillFacts q={s.still} t={t} busy={busy} onRun={s.other ? undefined : onStill} /> : null}
          <GasFacts r={r} t={t} />
          {r.gentle ? <GentleCard t={t} mixed={r.mixing !== null} kind={r.kind} /> : null}
          <WallFacts r={r} t={t} />
          <BoiledFacts r={r} t={t} />
          {range ? null : <BoilOff r={r} range={null} t={t} />}
          {r.broke ? <div className="notice-card warning" data-testid="tank-broke">{t('tank.broke')}</div> : null}
          {r.nearBreaking ? <p className="tank-hint" data-testid="tank-near-breaking">{localeOf(t) === 'ko' ? NEAR_BREAKING.ko : NEAR_BREAKING.en}.</p> : null}
        </>
      ) : null}
      <LoadFacts r={r} t={t} />
      <PointFacts r={r} t={t} />
      {s.ownPeriod && (r.loads || r.pressures) ? <p className="tank-hint" data-testid="tank-load-period">{t(s.ownPeriod === 'counted' ? 'tank.load.ownCounted' : 'tank.load.ownPlain')}</p> : null}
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

const named = (d: TankResultsReply, results: TankResult[], other: boolean): ShownResult[] => results.map((result) => ({ result, axes: d.axes, name: basename(d.path).replace(/\.jsonc$/i, ''), other, flat: d.flat, liquid: d.liquid, still: d.still, ways: d.ways, shaped: d.shaped, plates: d.plates, ownPeriod: d.ownPeriod }))

export interface TankResultsViewProps {
  data: TankResultsReply
  other: TankResultsReply | null
  t: Translate
  /** A run of this tank is going on. */
  going?: boolean
  /** Compute the same tank standing still. */
  onStill?(): void
  /** Compute the same tank with what waves mix the other way round. */
  onWays?(): void
  /** The same run once more, by the program that is here now. */
  onAgain?(r: TankResult): void
  onOpenFile(path: string): void
  onView(s: ShownResult): void
}

export function TankResultsView({ data, other, t, going, onStill, onWays, onAgain, onOpenFile, onView }: TankResultsViewProps) {
  const all = [...named(data, data.results, false), ...(other ? named(other, other.results, true) : [])]
  if (!all.length) return <p className="tank-empty" data-testid="tank-none">{t(going ? 'tank.waiting' : 'tank.none')}</p>
  return (
    <div data-testid="tank-results">
      <div className="tank-cards">
        {all.map((s) => (
          <RunSummary key={s.result.dir} s={s} t={t} busy={going === true} onStill={onStill} onWays={onWays} onAgain={onAgain} onOpenFile={onOpenFile} onView={onView} />
        ))}
      </div>
      <LoadPlots results={all} flat={data.flat} t={t} />
      <TankPlots results={all} flat={data.flat} t={t} />
    </div>
  )
}

/** `verify.md` as a page, the report's own verdict on top. */
export function TankVerifyView({ data, t, going, busy, onAgain, onOpenFile }: { data: TankResultsReply; t: Translate; going?: boolean; busy?: boolean; onAgain?(): void; onOpenFile(path: string): void }) {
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
      <OlderCard made={v.made} t={t} busy={busy === true} onAgain={onAgain} />
      {v.runs.some((r) => r.gentle) ? <GentleCard t={t} mixed={v.runs.some((r) => r.mixing !== null)} /> : null}
      {v.mixingWithheld ? <div className="notice-card warning" data-testid="tank-mixing-withheld"><span className="grow">{TANK_MIXING_WITHHELD[localeOf(t)]}</span></div> : null}
      {v.verdict ? (
        <div className="tank-verdict" data-testid="tank-verdict">
          <Markdown text={v.verdict} />
        </div>
      ) : null}
      {runs.length === 2 ? (
        <>
          <LoadPlots results={pair} flat={data.flat} t={t} />
          <TankPlots results={pair} flat={data.flat} t={t} />
        </>
      ) : null}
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
