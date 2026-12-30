// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The tank form: a function of the form's value, in the words of the person who
// carries the liquid. The solver's own terms are under "자세히".
import {
  withTankSea, TANK_BREAKING, TANK_MAX_LOAD, tankNoteText, tankTime, tankTimeRange, tankMapShortSea, tankShortRun, tankOwnPeriods, type TankOwn, type RunSpeed, type TankCostRange, type TankNote, barOf, barRange, paOf, TANK_ALIAS, TANK_CRYOGENS, TANK_FLUID_MISSED, TANK_FLUIDS, TANK_MOVE_DRIVES, TANK_MOVES, TANK_START_PRESSURE, tankMoveOwn, tankOwnRounded, withTankOwnPeriod, tankAccurateStep, newTankPoint, tankBoilingBar, tankMixingBar, withTankMixing, tankCellsFor, tankCellSize, tankCost, tankExtent, tankFluidOf, tankGasStart, tankLevelAt, tankNeedsFast, tankOwnNumbers, tankPlaceHasHeight, tankPointOn, tankPointPlace, TANK_MAX_POINTS, tankWallPlaces, tankResonances, tankStatesName, tankVolume, tankWords, withTankBoiling, withTankClosed, withTankEvaporation, withTankFluid, withTankShape, withTankWall, withWallOwn, wallCapacityOf, wallUOf,
  type TankBaffle, type TankCryogen, type TankFluid, type TankFluidId, type TankFluidRange, type TankForm, type TankMove, type TankPhase, type TankWall, type TankWallPlace, type TankWords,
} from '@cfd/shared'
import { memo, useDeferredValue, useState, type ReactNode } from 'react'
import type { Translate } from '../app/hooks'
import type { UiKey } from '../i18n/extra'
import { Icon } from '../components/common/Icon'
import { Card, Choice, Num, Pick, Row, shown } from './fields'
import { SeaPart, type TankSeaProps } from './TankSea'

export interface TankFormViewProps {
  form: TankForm
  /** A tank with a file keeps its kind (whole or slice). */
  isNew: boolean
  t: Translate
  onChange(form: TankForm): void
  /** A change made by a press that offers a value: it can be taken back in one step. */
  onPress?(form: TankForm): void
  /** Boiling at the walls was switched on by a change of the tank, not by its own switch: said beside it. */
  boilingSet?: boolean
  /** What this computer's finished runs were timed at. */
  speeds?: readonly RunSpeed[]
  /** The own periods with the plates, once the program has given them. */
  counted?: TankOwn | null
  /** The fast program's table of fluids; none = no such program here, and then the round numbers without a pressure. */
  fluids?: TankFluids
  /** The ofgpu-vof of this computer runs a closed tank and buoyancy; false only of an older one. */
  accurateGas?: boolean
  /** The ship's files, and the ship in this sea. */
  sea?: TankSeaProps
  /** Above the cards of a new tank: what it begins as. */
  start?: ReactNode
}

export interface TankFluids {
  /** Null: no program on this machine that has the table. */
  ranges: TankFluidRange[] | null
  /** A fluid and pressure asked for that the form does not hold: still on its way, or refused with these words. */
  ask: { name: TankCryogen; pressure: number; words: TankWords | null } | null
  onAsk(name: TankCryogen, pressure: number): void
  /** Another choice was made: an open question is no longer wanted. */
  onDrop(): void
}

/** "약 12초", "약 3분": a wall time in the words of the page. */
export const wallTime = tankTime

export const localeOf = (t: Translate): 'ko' | 'en' => (/[가-힣]/.test(t('tank.new')) ? 'ko' : 'en')

type Kind = 'box' | 'lying' | 'standing' | 'sphere'
const kindOf = (f: TankForm): Kind => (f.shape !== 'cylinder' ? f.shape : f.axis === 'up' ? 'standing' : 'lying')

export function ShapeCard({ form: f, isNew, t, onChange }: TankFormViewProps) {
  const resize = (c: Parameters<typeof withTankShape>[1]) => onChange(withTankShape(f, c))
  const kind = kindOf(f)
  const pos = (g: (v: number) => void) => (v: number | null) => {
    if (v !== null && v > 0) g(v)
  }
  const plate = (i: number, c: Partial<TankBaffle>) => onChange({ ...f, baffles: f.baffles.map((b, k) => (k === i ? { ...b, ...c } : b)) })
  const ext = tankExtent(f)
  return (
    <Card id="shape" title={t('tank.shape')}>
      {isNew ? (
        <Row label={t('tank.scope')} hint={f.flat ? t('tank.sliceHint') : undefined}>
          <Choice
            id="tank-flat" label={t('tank.scope')} value={f.flat ? 'slice' : 'whole'}
            options={[{ value: 'whole', label: t('tank.whole') }, { value: 'slice', label: t('tank.slice'), title: t('tank.sliceHint') }]}
            onChange={(v) => {
              const flat = v === 'slice'
              if (flat === f.flat) return
              const cell = Math.min(...tankCellSize(f))
              const depth = flat ? Number(cell.toPrecision(2)) : ext[1]
              const g = withTankShape(f, { flat, size: [depth, f.size[1], f.size[2]], length: depth, axis: 'along', ...(flat && f.shape === 'sphere' ? { shape: 'cylinder' as const } : {}), ...(flat ? { headDepth: 0 } : {}) })
              onChange({ ...g, cells: tankCellsFor(g, cell), baffles: flat ? g.baffles.filter((b) => b.normal !== 'along') : g.baffles, motion: flat && g.motion ? { ...g.motion, moves: { ...g.motion.moves, surge: [], pitch: [], yaw: [] } } : g.motion })
            }}
          />
        </Row>
      ) : null}
      <Row label={t('tank.kind')}>
        <Choice
          id="tank-shape" label={t('tank.kind')} value={kind}
          options={(['box', 'lying', 'standing', 'sphere'] as const).map((k) => ({ value: k, label: t(`tank.${k}`), disabled: f.flat && (k === 'standing' || k === 'sphere') }))}
          onChange={(k) => {
            const g = withTankShape(f, k === 'box' || k === 'sphere' ? { shape: k } : { shape: 'cylinder', axis: k === 'standing' ? 'up' : 'along' })
            // A round tank has its own wall all round; a new box starts open, for the accurate program (tankAccurateBar).
            onChange({ ...g, top: k !== 'box' ? 'closed' : isNew ? 'open' : f.top })
          }}
        />
      </Row>
      {f.shape === 'box' ? (
        ([0, 1, 2] as const).map((i) => (
          <Row key={i} label={t(i === 0 ? (f.flat ? 'tank.thickness' : 'tank.length') : i === 1 ? 'tank.width' : 'tank.height')}>
            <Num id={`tank-size-${i}`} value={f.size[i]} unit="m" onChange={pos((v) => resize({ size: f.size.map((s, k) => (k === i ? v : s)) as TankForm['size'] }))} />
          </Row>
        ))
      ) : (
        <>
          <Row label={t('tank.radius')}>
            <Num id="tank-radius" value={f.radius} unit="m" onChange={pos((v) => resize({ radius: v, headDepth: f.headDepth === f.radius ? v : f.headDepth }))} />
          </Row>
          {f.shape === 'cylinder' ? (
            <Row label={t(f.flat ? 'tank.thickness' : 'tank.straight')}>
              <Num id="tank-length" value={f.length} unit="m" onChange={pos((v) => resize({ length: v }))} />
            </Row>
          ) : null}
          {f.shape === 'cylinder' && !f.flat ? (
            <>
              <Row label={t('tank.head')} hint={t('tank.headHint')}>
                <Num id="tank-head" value={f.headDepth} unit="m" onChange={(v) => v !== null && v >= 0 && resize({ headDepth: v })} />
              </Row>
              {f.axis === 'up' ? null : (
                <Row label={t('tank.lies')}>
                  <Choice id="tank-axis" label={t('tank.lies')} value={f.axis} options={[{ value: 'along', label: t('tank.alongShip') }, { value: 'across', label: t('tank.acrossShip') }]} onChange={(axis) => resize({ axis })} />
                </Row>
              )}
            </>
          ) : null}
        </>
      )}
      <Row label={t('tank.top')}>
        <Choice id="tank-top" label={t('tank.top')} value={f.top} options={[{ value: 'closed', label: t('tank.closed') }, { value: 'open', label: t('tank.open') }]} onChange={(top) => onChange({ ...f, top })} />
      </Row>
      <details open={f.baffles.length > 0}>
        <summary>
          {t('tank.baffles')} {f.baffles.length ? `(${f.baffles.length})` : ''} <small>{t('tank.bafflesHint')}</small>
        </summary>
        {f.baffles.map((b, i) => {
          const hole = b.holes.length === 1 && 'radius' in b.holes[0] ? b.holes[0] : null
          return (
            <div className="tank-item" key={i} data-testid={`tank-baffle-${i}`}>
              <Pick
                label={t('tank.baffles')} value={b.normal}
                options={(['across', 'along', 'up'] as const).map((n) => ({ value: n, label: t(n === 'along' ? 'tank.baffleAlong' : n === 'across' ? 'tank.baffleAcross' : 'tank.baffleUp'), disabled: f.flat && n === 'along' }))}
                onChange={(normal) => plate(i, { normal, at: normal === 'up' ? Number((ext[2] / 2).toPrecision(3)) : 0, min: null, max: null, holes: [] })}
              />
              <button type="button" className="icon-btn" title={t('common.close')} onClick={() => onChange({ ...f, baffles: f.baffles.filter((_, k) => k !== i) })}>
                <Icon name="trash" size={13} />
              </button>
              <Row label={t(b.normal === 'up' ? 'tank.baffleAtUp' : 'tank.baffleAt')}>
                <Num value={b.at} unit="m" onChange={(v) => v !== null && plate(i, { at: v })} />
              </Row>
              {b.normal === 'up' ? null : (
                <>
                  <Row label={t('tank.baffleTop')} hint={t('tank.toWall')}>
                    <Num empty value={b.max?.[2] ?? null} unit="m" onChange={(v) => plate(i, { max: v === null ? null : [b.max?.[0] ?? ext[0] / 2, b.max?.[1] ?? ext[1] / 2, v] })} />
                  </Row>
                  {b.holes.length && !hole ? (
                    <p className="tank-hint">{t('tank.ownHoles', { n: b.holes.length })}</p>
                  ) : (
                    <Row label={t('tank.hole')}>
                      <Num empty value={hole?.radius ?? null} unit="m" onChange={(v) => plate(i, { holes: v === null || v <= 0 ? [] : [{ centre: hole?.centre ?? [0, 0, Number((ext[2] / 4).toPrecision(3))], radius: v }] })} />
                    </Row>
                  )}
                  {hole ? (
                    <Row label={t('tank.holeAt')}>
                      <Num value={hole.centre[2]} unit="m" onChange={(v) => v !== null && plate(i, { holes: [{ ...hole, centre: [hole.centre[0], hole.centre[1], v] }] })} />
                    </Row>
                  ) : null}
                </>
              )}
            </div>
          )
        })}
        <button type="button" className="btn btn-sm" data-testid="tank-add-baffle" onClick={() => onChange({ ...f, baffles: [...f.baffles, { normal: 'across', at: 0, min: null, max: null, holes: [] }] })}>
          <Icon name="plus" size={12} /> {t('tank.addBaffle')}
        </button>
      </details>
    </Card>
  )
}

const isRound = (id: string): id is TankFluid['id'] => TANK_FLUIDS.some((q) => q.id === id)
const isCryogen = (id: string | null): id is TankCryogen => (TANK_CRYOGENS as readonly (string | null)[]).includes(id)
const OWN_LABEL = { 'liquid.rho': 'tank.ownLiquidRho', 'gas.rho': 'tank.ownGasRho', 'liquid.mu': 'tank.ownLiquidMu', 'gas.mu': 'tank.ownGasMu', 'liquid.cp': 'tank.ownLiquidCp', 'gas.cp': 'tank.ownGasCp', 'liquid.kappa': 'tank.ownLiquidKappa', 'gas.kappa': 'tank.ownGasKappa', sigma: 'tank.sigma', 'evaporation.boilingT': 'tank.boilingT', 'evaporation.latentHeat': 'tank.latent' } as const satisfies Record<string, UiKey>

/** What is in the tank, at what pressure, and what that makes of it. */
function FluidRows({ form: f, t, onChange, fluids }: TankFormViewProps) {
  const locale = localeOf(t)
  const ask = fluids?.ask ?? null
  const held = tankFluidOf(f)
  const shownId = ask?.name ?? held
  const table = fluids?.ranges ?? null
  // With the table a cryogen's round numbers are offered only where the case has them; without it they are all there is.
  const round = TANK_FLUIDS.map((q) => q.id).filter((id) => !table || id === 'water' || id === shownId)
  const options: Array<{ value: TankFluidId | 'custom'; label: string; disabled?: boolean }> = [
    ...(table ? TANK_CRYOGENS.filter((n) => table.some((r) => r.name === n)).map((n) => ({ value: n, label: t(`tank.${n}`) })) : isCryogen(shownId) ? [{ value: shownId, label: t(`tank.${shownId}`) }] : []),
    ...round.map((id) => ({ value: id, label: table && id !== 'water' ? t('tank.round', { name: t(`tank.${id}`) }) : t(`tank.${id}`) })),
    { value: 'custom', label: t('tank.custom'), disabled: f.fluid === null },
  ]
  const own = f.fluid?.named ? tankOwnNumbers(f) : []
  const range = isCryogen(shownId) ? table?.find((r) => r.name === shownId) : undefined
  const sat = isCryogen(held) ? f.fluid : null
  return (
    <>
      <Row label={t('tank.fluid')}>
        <Pick
          id="tank-fluid" label={t('tank.fluid')} value={shownId ?? 'custom'} options={options}
          onChange={(id) => {
            if (isCryogen(id)) return fluids?.onAsk(id, TANK_START_PRESSURE[id])
            fluids?.onDrop()
            onChange(id === 'custom' ? { ...f, fluid: null } : withTankFluid(f, id))
          }}
        />
      </Row>
      {isCryogen(shownId) && table ? (
        <Row label={t('tank.pressure')} hint={range ? t('tank.pressureHint', { low: barRange(range.pressure)[0], high: barRange(range.pressure)[1] }) : undefined}>
          <Num id="tank-pressure" value={barOf(ask?.pressure ?? f.fluid?.pressure ?? TANK_START_PRESSURE[shownId], 9)} unit="bar" onChange={(v) => v !== null && v > 0 && fluids?.onAsk(shownId, paOf(v))} />
        </Row>
      ) : null}
      {ask?.words ? (
        <p className="tank-bad" role="alert" data-testid="tank-fluid-said">
          {tankWords(ask.words, locale)}. {sat ? t('tank.stillAt', { fluid: t(`tank.${sat.name}`), bar: barOf(sat.pressure) }) : null}
        </p>
      ) : null}
      {sat ? (
        <dl className="tank-facts" data-testid="tank-saturation">
          <dt>{t('tank.boils')}</dt>
          <dd data-testid="tank-boils">{shown(sat.TSat, 5)} K ({shown(sat.TSat - 273.15, 4)} °C)</dd>
          <dt>{t('tank.latent')}</dt>
          <dd>{shown(sat.latentHeat / 1000)} kJ/kg</dd>
          <dt>{t('tank.densities')}</dt>
          <dd>{shown(f.liquid.rho)} / {shown(f.gas.rho)} kg/m³</dd>
        </dl>
      ) : null}
      {sat ? <p className="tank-hint">{t('tank.source', { src: t(f.closed ? 'tank.src.tableClosed' : 'tank.src.table', { bar: barOf(sat.pressure) }) })}</p> : held && isRound(held) ? <p className="tank-hint">{t('tank.source', { src: t(`tank.src.${held}`) })}</p> : null}
      {sat && TANK_FLUID_MISSED[sat.name] ? <p className="tank-hint" data-testid="tank-fluid-missed">{tankWords(TANK_FLUID_MISSED[sat.name]!, locale)}.</p> : null}
      {own.length ? <p className="tank-hint" data-testid="tank-own-numbers">{t('tank.ownNumbers', { what: own.map((k) => t(OWN_LABEL[k as keyof typeof OWN_LABEL])).join(', ') })}</p> : null}
      {held && held in TANK_ALIAS ? <p className="tank-hint" data-testid="tank-no-pressure">{t(table ? 'tank.roundHint' : 'tank.noPressure')}</p> : null}
    </>
  )
}

export function FillCard(p: TankFormViewProps) {
  const { form: f, t, onChange } = p
  const whole = tankVolume(f, tankExtent(f)[2])
  const filled = f.level === null ? null : tankVolume(f, f.level)
  const share = filled === null ? null : (100 * filled) / whole
  return (
    <Card id="fill" title={t('tank.fill')}>
      <FluidRows {...p} />
      {f.startAsWritten ? (
        <p className="tank-hint" data-testid="tank-start-as-written">{t('tank.startAsWritten')}</p>
      ) : f.level === null || share === null || filled === null ? (
        <>
          <p className="tank-hint">{t('tank.levelOther')}</p>
          <button type="button" className="btn btn-sm" data-testid="tank-set-level" onClick={() => onChange({ ...f, level: tankLevelAt(f, 0.5) })}>
            {t('tank.setLevel')}
          </button>
        </>
      ) : (
        <>
          <Row label={t('tank.percent')}>
            <input type="range" min={1} max={99} step={1} value={Math.round(share)} aria-label={t('tank.percent')} data-testid="tank-fill-slider" onChange={(e) => onChange({ ...f, level: tankLevelAt(f, Number(e.target.value) / 100) })} />
            <Num id="tank-percent" value={Number(share.toPrecision(3))} unit="%" onChange={(v) => v !== null && v > 0 && v < 100 && onChange({ ...f, level: tankLevelAt(f, v / 100) })} />
          </Row>
          <Row label={t('tank.level')}>
            <Num id="tank-level" value={f.level} unit="m" onChange={(v) => v !== null && v > 0 && onChange({ ...f, level: v })} />
          </Row>
          <dl className="tank-facts">
            <dt>{t('tank.volume')}</dt>
            <dd data-testid="tank-volume">{shown(filled)} m³</dd>
            <dt>{t('tank.mass')}</dt>
            <dd data-testid="tank-mass">{shown(filled * f.liquid.rho)} kg</dd>
          </dl>
        </>
      )}
    </Card>
  )
}

const unitOf = (m: TankMove) => (m === 'roll' || m === 'pitch' || m === 'yaw' ? '°' : 'm')

/** A round tank's period takes a fifth of a second to find: it follows the typing and does not hold it up. */
function OwnPeriod({ form, counted, t }: { form: TankForm; counted?: TankOwn | null; t: Translate }) {
  const f = useDeferredValue(form)
  return <OwnPeriodBox f={f} counted={counted} t={t} />
}

const OwnPeriodBox = memo(function OwnPeriodBox({ f, counted, t }: { f: TankForm; counted?: TankOwn | null; t: Translate }) {
  const own = tankOwnPeriods(f, counted)
  const near = tankResonances(f, counted).filter((r) => r.near)
  // The file sets the start, or there is no free surface: the buttons beside the motions say so.
  if (own.along === null && own.across === null) return null
  return (
    <div className={`tank-own${near.length ? ' near' : ''}`} data-testid="tank-own-period">
      <span>
        {t('tank.ownPeriod')}
        <small>{t('tank.ownPeriodHint')}</small>
        {f.gas.rho > 0.01 * f.liquid.rho ? <small data-testid="tank-own-vapour">{t('tank.ownPeriodVapour')}</small> : null}
      </span>
      {(['across', 'along'] as const).map((d) =>
        own[d] === null ? null : (
          <span key={d}>
            {t(d === 'across' ? 'tank.sideways' : 'tank.foreAft')} <b data-testid={`tank-own-${d}`}>{shown(own[d]!, 3)} s</b>
            {f.baffles.length ? <em data-testid={`tank-own-plates-${d}`}> {t(own.plain.includes(d) ? 'tank.ownPlain' : 'tank.ownCounted')}</em> : null}
            {near.some((r) => r.direction === d) ? <em> {t('tank.near')}</em> : null}
          </span>
        ),
      )}
    </div>
  )
})

/** One press to the period of the sway that this move drives; without one, why. */
function ToOwn({ form, counted, move, i, t, onPress }: { form: TankForm; counted?: TankOwn | null; move: TankMove; i: number; t: Translate; onPress(form: TankForm): void }) {
  const late = useDeferredValue(form)
  const q = tankMoveOwn(late, move, counted)
  const there = q.own !== null && late.motion?.moves[move][i]?.period === tankOwnRounded(q.own)
  return (
    <div className="tank-to-own">
      <button type="button" className="btn btn-sm" disabled={q.own === null || there} data-testid={`tank-to-own-${move}-${i}`} onClick={() => onPress(withTankOwnPeriod(form, move, i, counted))}>
        {q.own === null ? t('tank.toOwnNone') : t(there ? 'tank.toOwnThere' : 'tank.toOwn', { T: String(tankOwnRounded(q.own)) })}
      </button>
      {q.own === null ? <small className="tank-hint" data-testid={`tank-to-own-why-${move}-${i}`}>{t(({ drive: 'tank.toOwnDrive', slice: 'tank.toOwnSlice', start: 'tank.toOwnStart', surface: 'tank.toOwnSurface' } as const)[q.why])}</small> : null}
    </div>
  )
}

export function MotionCard({ form: f, t, onChange, onPress, sea, counted }: TankFormViewProps) {
  const m = f.motion
  const offered = f.flat ? (['roll', 'sway', 'heave'] as const) : (['roll', 'pitch', 'sway', 'surge', 'heave', 'yaw'] as const)
  // Well off the liquid's own period, so the first thing seen is not a resonance.
  const guess = () => Number(((tankOwnPeriods(f, counted).across ?? 2) * 1.5).toPrecision(2))
  const kind = !m ? 'still' : m.sea ? 'sea' : 'moving'
  const set = (move: TankMove, i: number, c: Partial<{ amplitude: number; period: number; phase: number }> | null) => {
    if (!m) return
    const list = c === null ? m.moves[move].filter((_, k) => k !== i) : m.moves[move].map((h, k) => (k === i ? { ...h, ...c } : h))
    onChange({ ...f, motion: { ...m, moves: { ...m.moves, [move]: list } } })
  }
  return (
    <Card id="motion" title={t('tank.motion')}>
      <Row label={t('tank.motion')}>
        <Choice
          id="tank-moving" label={t('tank.motion')} value={kind} options={[{ value: 'still', label: t('tank.still') }, { value: 'moving', label: t('tank.moving') }, { value: 'sea', label: t('tank.sea') }]}
          onChange={(v) => v !== kind && onChange({ ...f, motion: v === 'still' ? null : v === 'sea' ? withTankSea(f, {}) : { pivot: [0, 0, 0], ramp: guess(), table: null, sea: null, moves: { surge: [], sway: [], heave: [], roll: [{ amplitude: 3, period: guess(), phase: 0 }], pitch: [], yaw: [] } } })}
        />
      </Row>
      {m?.sea ? <SeaPart form={f} sea={m.sea} t={t} onChange={onChange} reply={sea?.reply ?? null} onAgain={sea?.onAgain ?? (() => {})} onTake={sea?.onTake} /> : null}
      {m && !m.table && !m.sea
        ? TANK_MOVES.flatMap((move) =>
            m.moves[move].map((h, i) => (
              <div className="tank-item" key={`${move}${i}`} data-testid={`tank-move-${move}-${i}`}>
                <b>{t(`tank.${move}`)}</b>
                <button type="button" className="icon-btn" title={t('common.close')} onClick={() => set(move, i, null)}>
                  <Icon name="trash" size={13} />
                </button>
                <Row label={t('tank.amplitude')}>
                  <Num id={`tank-amplitude-${move}-${i}`} value={h.amplitude} unit={unitOf(move)} onChange={(v) => v !== null && set(move, i, { amplitude: v })} />
                </Row>
                <Row label={t('tank.period')}>
                  <Num id={`tank-period-${move}-${i}`} value={h.period} unit="s" onChange={(v) => v !== null && v > 0 && set(move, i, { period: v })} />
                </Row>
                <ToOwn form={f} counted={counted} move={move} i={i} t={t} onPress={onPress ?? onChange} />
              </div>
            )),
          )
        : null}
      {m && !m.table && !m.sea ? (
        <>
          {TANK_MOVES.some((k) => TANK_MOVE_DRIVES[k] && m.moves[k].length) ? <p className="tank-hint" data-testid="tank-to-own-honest">{t('tank.toOwnHonest')}</p> : null}
          <div className="tank-adds" role="group" aria-label={t('tank.addMove')}>
            <span className="tank-hint">{t('tank.addMove')}</span>
            {offered.map((move) => (
              <button key={move} type="button" className="btn btn-sm" data-testid={`tank-add-${move}`} disabled={m.moves[move].length >= 8} onClick={() => onChange({ ...f, motion: { ...m, moves: { ...m.moves, [move]: [...m.moves[move], { amplitude: unitOf(move) === 'm' ? 0.1 : 3, period: guess(), phase: 0 }] } } })}>
                {t(`tank.${move}`)}
              </button>
            ))}
          </div>
          <Row label={t('tank.ramp')}>
            <Num value={m.ramp} unit="s" onChange={(v) => v !== null && v >= 0 && onChange({ ...f, motion: { ...m, ramp: v } })} />
          </Row>
        </>
      ) : null}
      {m?.table ? <p className="tank-hint">{t('tank.table')}: <code>{m.table}</code>. {t('tank.toOwnTable')}</p> : null}
      {m?.sea ? <p className="tank-hint" data-testid="tank-to-own-sea">{t('tank.toOwnSea')}</p> : null}
      <OwnPeriod form={f} counted={counted} t={t} />
    </Card>
  )
}

export function HeatCard({ form: f, t, onChange, boilingSet }: TankFormViewProps) {
  const noBoiling = tankBoilingBar(f)
  const noMixing = tankMixingBar(f)
  const q = f.evaporation
  const set = (c: Partial<NonNullable<TankForm['evaporation']>>) => q && onChange({ ...f, evaporation: { ...q, ...c } })
  const odd = f.wall.kind === 'unstated' || f.wall.kind === 'asWritten' ? f.wall.kind : null
  return (
    <Card id="heat" title={t('tank.heat')}>
      <Row label={t('tank.heat')}>
        <Choice id="tank-evaporation" label={t('tank.heat')} value={q ? 'on' : 'off'} options={[{ value: 'off', label: t('tank.heatOff') }, { value: 'on', label: t('tank.heatOn'), disabled: !q && tankFluidOf(f) === 'water' }]} onChange={(v) => onChange(withTankEvaporation(f, v === 'on'))} />
      </Row>
      {q ? (
        <>
          {f.startAsWritten ? (
            <dl className="tank-facts" data-testid="tank-start-temperatures">
              <dt>{t('tank.liquidTSurface')}</dt>
              <dd>{shown(q.liquidT, 5)} K ({t(q.liquidT < q.boilingT ? 'tank.below' : 'tank.above', { dT: shown(Math.abs(q.liquidT - q.boilingT), 3) })})</dd>
              <dt>{t('tank.gasTMean')}</dt>
              <dd>{shown(q.gasT, 5)} K</dd>
            </dl>
          ) : (
            <>
              <Row label={t('tank.liquidT')} hint={t(q.liquidT < q.boilingT ? 'tank.below' : 'tank.above', { dT: shown(Math.abs(q.liquidT - q.boilingT), 3) })}>
                <Num id="tank-liquidT" value={q.liquidT} unit="K" onChange={(v) => v !== null && v > 0 && set({ liquidT: v })} />
              </Row>
              <Row label={t('tank.gasT')}>
                <Num id="tank-gasT" value={q.gasT} unit="K" onChange={(v) => v !== null && v > 0 && set({ gasT: v })} />
              </Row>
            </>
          )}
          <Row label={t('tank.wall')}>
            <Pick
              id="tank-wall" label={t('tank.wall')} value={f.wall.kind}
              options={[...(odd ? [{ value: odd as TankWall['kind'], label: t(`tank.${odd}`), disabled: true }] : []), { value: 'insulated', label: t('tank.insulated') }, { value: 'temperature', label: t('tank.wallT') }, { value: 'flux', label: t('tank.wallQ') }, { value: 'outside', label: t('tank.wallOutside') }]}
              onChange={(kind) => kind !== 'unstated' && kind !== 'asWritten' && onChange(withTankWall(f, kind))}
            />
            {f.wall.kind === 'temperature' ? <Num id="tank-wallT" value={f.wall.T} unit="K" onChange={(v) => v !== null && v > 0 && onChange({ ...f, wall: { ...(f.wall as WallOf<'temperature'>), T: v } })} /> : null}
            {f.wall.kind === 'flux' ? <Num id="tank-wallQ" value={f.wall.q} unit="W/m²" onChange={(v) => v !== null && onChange({ ...f, wall: { ...(f.wall as WallOf<'flux'>), q: v } })} /> : null}
          </Row>
          {f.wall.kind === 'outside' ? <OutsideRows wall={f.wall} t={t} onWall={(wall) => onChange({ ...f, wall })} /> : null}
          <Row label={t('tank.boiling')} hint={t(noBoiling === null ? 'tank.boilingHint' : noBoiling === 'fluid' ? 'tank.boilingNoFluid' : 'tank.boilingNoWall')}>
            <Choice id="tank-boiling" label={t('tank.boiling')} value={q.boiling ? 'on' : 'off'} options={[{ value: 'off', label: t('tank.boilingOff') }, { value: 'on', label: t('tank.boilingOn'), disabled: noBoiling !== null && !q.boiling }]} onChange={(v) => onChange(withTankBoiling(f, v === 'on'))} />
          </Row>
          <Row label={t('tank.mixing')} hint={t(noMixing === null ? 'tank.mixingHint' : noMixing === 'layer' ? 'tank.mixingNoLayer' : 'tank.mixingNoRenewal')}>
            <Choice id="tank-mixing" label={t('tank.mixing')} value={q.mixing ? 'on' : 'off'} options={[{ value: 'off', label: t('tank.mixingOff') }, { value: 'on', label: t('tank.mixingOn'), disabled: noMixing !== null && !q.mixing }]} onChange={(v) => onChange(withTankMixing(f, v === 'on'))} />
          </Row>
          {boilingSet && q.boiling ? <p className="tank-hint" role="status" data-testid="tank-boiling-set">{t('tank.boilingSet')}</p> : null}
        </>
      ) : null}
      <GasRows form={f} t={t} onChange={onChange} />
    </Card>
  )
}

type WallOf<K extends TankWall['kind']> = Extract<TankWall, { kind: K }>

/** A number worked out from others the user has at hand. Those are asked for here and are in no file. */
function WorkOut({ id, title, asks, result, unit, t, onUse }: { id: string; title: string; asks: Array<{ label: string; unit: string }>; result(v: Array<number | null>): number | null; unit: string; t: Translate; onUse(v: number): void }) {
  const [v, setV] = useState<Array<number | null>>(asks.map(() => null))
  const out = result(v)
  return (
    <details className="tank-workout" data-testid={id}>
      <summary>{title}</summary>
      {asks.map((a, i) => (
        <Row key={a.label} label={a.label}>
          <Num id={`${id}-${i}`} empty value={v[i]} unit={a.unit} onChange={(x) => setV(v.map((o, k) => (k === i ? x : o)))} />
        </Row>
      ))}
      <button type="button" className="btn btn-sm" data-testid={`${id}-use`} disabled={out === null} onClick={() => out !== null && onUse(out)}>
        {out === null ? t('tank.workNone') : t('tank.workUse', { v: `${out} ${unit}` })}
      </button>
      <p className="tank-hint">{t('tank.workHint')}</p>
    </details>
  )
}

function OutsideRows({ wall: w, t, onWall }: { wall: WallOf<'outside'>; t: Translate; onWall(w: TankWall): void }) {
  return (
    <>
      <Row label={t('tank.outsideT')} hint={t('tank.celsius', { c: shown(w.TInf - 273.15, 4) })}>
        <Num id="tank-outsideT" value={w.TInf} unit="K" onChange={(v) => v !== null && v > 0 && onWall({ ...w, TInf: v })} />
      </Row>
      <Row label={t('tank.wallU')} hint={t('tank.wallUHint')}>
        <Num id="tank-wallU" value={w.h} unit="W/(m²·K)" onChange={(v) => v !== null && v >= 0 && onWall({ ...w, h: v })} />
      </Row>
      <WorkOut id="tank-work-u" title={t('tank.workU')} asks={[{ label: t('tank.insulationK'), unit: 'W/(m·K)' }, { label: t('tank.insulationD'), unit: 'mm' }]} result={([k, d]) => wallUOf(k, d)} unit="W/(m²·K)" t={t} onUse={(h) => onWall({ ...w, h })} />
      <OwnHeatRows wall={w} t={t} onWall={onWall} />
    </>
  )
}

/** The wall's own heat and where it starts; a wall held at a temperature has no use for either. */
function OwnHeatRows({ wall: w, t, onWall }: { wall: WallOf<'outside' | 'insulated' | 'flux'>; t: Translate; onWall(w: TankWall): void }) {
  const set = (capacity: number | null) => onWall(withWallOwn(w, capacity === null ? null : { capacity, start: w.own?.start ?? null }))
  return (
    <>
      <Row label={t('tank.wallOwn')} hint={t('tank.wallOwnHint')}>
        <Num id="tank-wallOwn" empty value={w.own?.capacity ?? null} unit="J/(m²·K)" onChange={(v) => (v === null || v > 0) && set(v)} />
      </Row>
      <WorkOut id="tank-work-own" title={t('tank.workOwn')} asks={[{ label: t('tank.metalRho'), unit: 'kg/m³' }, { label: t('tank.metalCp'), unit: 'J/(kg·K)' }, { label: t('tank.metalD'), unit: 'mm' }]} result={([rho, cp, d]) => wallCapacityOf(rho, cp, d)} unit="J/(m²·K)" t={t} onUse={set} />
      {w.own ? (
        <Row label={t('tank.wallStart')} hint={t('tank.wallStartHint')}>
          <Num id="tank-wallStart" empty value={w.own.start} unit="K" onChange={(v) => (v === null || v > 0) && onWall({ ...w, own: { ...w.own!, start: v } })} />
        </Row>
      ) : null}
    </>
  )
}

/** The gas above the liquid: its pressure held, or a closed tank with or without a vent; and whether what is warm rises. */
function GasRows({ form: f, t, onChange }: Omit<TankFormViewProps, 'isNew'>) {
  const g = f.closed
  const start = tankGasStart(f)
  const cannot = f.evaporation === null && tankFluidOf(f) === 'water'
  // The name gives the pressure and how the liquid expands; without it both are the user's to say.
  const byName = tankStatesName(f)
  return (
    <>
      <Row label={t('tank.gasPressure')} hint={t(g ? 'tank.gasClosedHint' : 'tank.gasHeldHint')}>
        <Choice id="tank-gas" label={t('tank.gasPressure')} value={g ? 'closed' : 'held'} options={[{ value: 'held', label: t('tank.gasHeld') }, { value: 'closed', label: t('tank.gasClosed'), disabled: cannot }]} onChange={(v) => onChange(withTankClosed(f, v === 'closed'))} />
      </Row>
      {g ? (
        <>
          {byName || (g.pressure === null && f.fluid) ? (
            <Row label={t('tank.gasStart')} hint={t('tank.gasStartHint')}>
              <b data-testid="tank-gas-start">{start === null ? '?' : barOf(start)} bar</b>
            </Row>
          ) : (
            <Row label={t('tank.gasStart')}>
              <Num id="tank-gas-start" empty value={g.pressure === null ? null : barOf(g.pressure, 9)} unit="bar" onChange={(v) => (v === null || v > 0) && onChange({ ...f, closed: { ...g, pressure: v === null ? null : paOf(v) } })} />
            </Row>
          )}
          <Row label={t('tank.vent')} hint={t('tank.ventHint')}>
            <Num id="tank-vent" empty value={g.vent === null ? null : barOf(g.vent, 9)} unit="bar" onChange={(v) => (v === null || v > 0) && onChange({ ...f, closed: { ...g, vent: v === null ? null : paOf(v) } })} />
          </Row>
        </>
      ) : null}
      <Row label={t('tank.buoyancy')} hint={t('tank.buoyancyHint')}>
        <Choice id="tank-buoyancy" label={t('tank.buoyancy')} value={f.buoyancy ? 'on' : 'off'} options={[{ value: 'off', label: t('tank.buoyancyOff') }, { value: 'on', label: t('tank.buoyancyOn'), disabled: cannot }]} onChange={(v) => onChange({ ...(v === 'on' && !f.evaporation ? withTankEvaporation(f, true) : f), buoyancy: v === 'on', ...(v === 'on' ? {} : { beta: null }) })} />
      </Row>
      {f.buoyancy ? (
        <Row label={t('tank.beta')} hint={byName ? t('tank.betaTable') : undefined}>
          <Num id="tank-beta" empty value={f.beta} unit="1/K" onChange={(v) => (v === null || v >= 0) && onChange({ ...f, beta: v })} />
        </Row>
      ) : null}
    </>
  )
}

/** A wall in the reader's words; a side of a plate by the way the plate stands. */
export function placeName(f: TankForm, w: TankWallPlace, t: Translate): string {
  const plate = /^plate(\d+)([-+])$/.exec(w)
  return plate ? t(`tank.load.plate${f.baffles[Number(plate[1])].normal}${plate[2] as '-' | '+'}`, { n: Number(plate[1]) + 1 }) : t(`tank.load.${w as 'fore'}`)
}

/** Whether the force on the tank is written, and the points of the walls whose pressure is. */
export function LoadsCard({ form: f, t, onChange }: TankFormViewProps) {
  // The wall last chosen for a point: on an edge two walls have the same place, and the list must not jump between them.
  const [chosen, setChosen] = useState<Record<number, TankWallPlace | null>>({})
  const places = tankWallPlaces(f)
  const set = (i: number, c: Partial<TankForm['points'][number]>) => onChange({ ...f, points: f.points.map((p, k) => (k === i ? { ...p, ...c } : p)) })
  return (
    <Card id="loads" title={t('tank.load.card')}>
      <Row label={t('tank.load.on')} hint={t('tank.load.hint')}>
        <Choice id="tank-loads" label={t('tank.load.on')} value={f.loads ? 'on' : 'off'} options={[{ value: 'off', label: t('tank.load.off') }, { value: 'on', label: t('tank.load.yes') }]} onChange={(v) => (v === 'on') !== (f.loads !== null) && onChange({ ...f, loads: v === 'on' ? { about: null, patches: null } : null })} />
      </Row>
      <p className="tank-label">
        {t('tank.load.points')} <small>{t('tank.load.pointsHint')}</small>
      </p>
      {f.points.map((p, i) => {
        const was = chosen[i]
        const same = (w: TankWallPlace) => tankPointOn(f, w, p.at[2], p.at).every((v, k) => Math.abs(v - p.at[k]) < 1e-9)
        const w = was && places.includes(was) && same(was) ? was : tankPointPlace(f, p.at)
        return (
          <div className="tank-item" key={i} data-testid={`tank-point-${i}`}>
            <b>{p.name}</b>
            <button
              type="button" className="icon-btn" title={t('common.close')}
              onClick={() => {
                setChosen({})
                onChange({ ...f, points: f.points.filter((_, k) => k !== i) })
              }}
            >
              <Icon name="trash" size={13} />
            </button>
            <Row label={t('tank.load.name')}>
              <input type="text" className="tank-text" value={p.name} aria-label={t('tank.load.name')} data-testid={`tank-point-name-${i}`} onChange={(e) => set(i, { name: e.target.value })} />
            </Row>
            <Row label={t('tank.load.wall')}>
              <Pick
                id={`tank-point-wall-${i}`} label={t('tank.load.wall')} value={w ?? 'own'}
                options={[...places.map((x) => ({ value: x as TankWallPlace | 'own', label: placeName(f, x, t) })), ...(w ? [] : [{ value: 'own' as const, label: t('tank.load.own'), disabled: true }])]}
                onChange={(x) => {
                  if (x === 'own') return
                  setChosen({ ...chosen, [i]: x })
                  set(i, { at: tankPointOn(f, x, p.at[2]) })
                }}
              />
            </Row>
            {w && tankPlaceHasHeight(f, w) ? (
              <Row label={t('tank.load.height')}>
                <Num
                  id={`tank-point-height-${i}`} value={p.at[2]} unit="m"
                  onChange={(v) => {
                    if (v === null || v < 0) return
                    setChosen({ ...chosen, [i]: w })
                    set(i, { at: tankPointOn(f, w, v, p.at) })
                  }}
                />
              </Row>
            ) : null}
            <details open={!w}>
              <summary>{t('tank.load.xyz')}</summary>
              {([0, 1, 2] as const).filter((d) => !(f.flat && d === 0)).map((d) => (
                <Row key={d} label={t(`tank.load.${(['along', 'across', 'up'] as const)[d]}`)}>
                  <Num id={`tank-point-${i}-${d}`} value={p.at[d]} unit="m" onChange={(v) => v !== null && set(i, { at: p.at.map((x, k) => (k === d ? v : x)) as [number, number, number] })} />
                </Row>
              ))}
            </details>
          </div>
        )
      })}
      <button type="button" className="btn btn-sm" data-testid="tank-add-point" disabled={f.points.length >= TANK_MAX_POINTS} onClick={() => onChange({ ...f, points: [...f.points, newTankPoint(f)] })}>
        <Icon name="plus" size={12} /> {t('tank.load.add')}
      </button>
    </Card>
  )
}

/** "빠르게 12초, 정확하게 25분"; without the second for a tank the accurate program does not know. */
/** The time at the load of the card as it is now; past the busiest card measured it is "or more". */
export function loadText(load: number, seconds: number, t: Translate): string {
  return t(load >= TANK_MAX_LOAD ? 'tank.loadNowMost' : 'tank.loadNow', { n: String(Math.round(100 * load)), time: wallTime(seconds, localeOf(t)) })
}

/** The share of the card that other programs take, where the server knows it: not while a run of its own is on the card, and nothing for a card that is as good as idle. */
export const cardLoad = (gpu: { state: string; load?: number | null } | null): number | null => (gpu?.state === 'ready' && gpu.load != null && gpu.load >= 5 ? gpu.load / 100 : null)

/** Beside a note that the run ends too soon, of the liquid's own periods or of a sea's waves: the end that would do, in one press. */
export function LongEnough({ code, form, counted, t, onPress }: { code: string; form: TankForm; counted?: TankOwn | null; t: Translate; onPress(form: TankForm): void }) {
  const short = code === 'shortRun' ? tankShortRun(form, counted) : code === 'seaPeaks' ? tankMapShortSea([], form) : null
  if (!short) return null
  return (
    <button className="btn btn-sm" data-testid="tank-long-enough" onClick={() => onPress({ ...form, endTime: short.end })}>
      {t('tank.longEnough', { end: String(short.end) })}
    </button>
  )
}

/** What each button is told to take; from this computer's own runs where there are such (GUI-14), and said so. `gas`: the ofgpu-vof here runs a closed tank and buoyancy. */
export function estimateText(f: TankForm, t: Translate, speeds: readonly RunSpeed[] = [], gas = true): string {
  const cost = tankCost(f, 0, speeds)
  const locale = localeOf(t)
  const said = (c: TankCostRange) => `${tankTimeRange(c, locale)}${c.measured ? ` (${t('tank.measuredHere')})` : ''}`
  return `${t('tank.fast')} ${said(cost.fast)}${!tankNeedsFast(f, gas) ? `, ${t('tank.accurate')} ${said(cost.accurate)}` : ''}`
}

/** Where the times come from: the table, this computer's runs, or both. */
export function estimateNote(f: TankForm, t: Translate, speeds: readonly RunSpeed[] = [], gas = true): string {
  const { fast, accurate } = tankCost(f, 0, speeds)
  const own = [fast, ...(tankNeedsFast(f, gas) ? [] : [accurate])].map((c) => c.measured === true)
  return [...(own.includes(false) ? [t('tank.estimateNote')] : []), ...(own.includes(true) ? [t('tank.estimateOwn')] : [])].join('. ')
}

/** Beside "Accurate" of a tank in a file: the same answer sooner, for one press. */
export function FasterCard({ notes, t, disabled, onPress }: { notes: TankNote[]; t: Translate; disabled: boolean; onPress(): void }) {
  const n = notes.find((q) => q.code === 'pressureFaster')
  return n ? (
    <div className="notice-card info" data-testid="tank-faster">
      <Icon name="zap" size={14} />
      <span className="grow">{tankNoteText(n, localeOf(t))}</span>
      <button className="btn btn-sm" disabled={disabled} data-testid="tank-pressure-mg" onClick={onPress}>
        {t('tank.pressureMg')}
      </button>
    </div>
  ) : null
}

export function RunCard({ form: f, t, speeds, accurateGas: gas, onChange }: TankFormViewProps) {
  const size = tankCellSize(f)
  const cell = Math.max(...size.filter((_, i) => !(f.flat && i === 0)))
  return (
    <Card id="run" title={t('tank.run')}>
      <Row label={t('tank.endTime')}>
        <Num id="tank-end" value={f.endTime} unit="s" onChange={(v) => v !== null && v > 0 && onChange({ ...f, endTime: v })} />
      </Row>
      <Row label={t('tank.cell')} hint={t('tank.cellHint')}>
        <Num
          id="tank-cell" value={Number((1000 * cell).toPrecision(4))} unit="mm"
          onChange={(v) => {
            if (v === null || !(v > 0)) return
            const g = { ...f, cells: tankCellsFor(f, v / 1000) }
            onChange({ ...g, accurateStep: f.accurateStep === null ? null : tankAccurateStep(g) })
          }}
        />
      </Row>
      <dl className="tank-facts">
        <dt>{t('tank.cells')}</dt>
        <dd data-testid="tank-cells">
          {tankCost(f).cells.toLocaleString('en-US')} ({f.cells.filter((_, i) => !(f.flat && i === 0)).join(' × ')})
        </dd>
        <dt title={estimateNote(f, t, speeds, gas)}>{t('tank.estimate')}</dt>
        <dd data-testid="tank-estimate" title={estimateNote(f, t, speeds, gas)}>{estimateText(f, t, speeds, gas)}</dd>
      </dl>
      {f.motion ? <p className="tank-hint" data-testid="tank-estimate-breaks">{t('tank.estimateBreaks', { times: String(TANK_BREAKING) })}</p> : null}
    </Card>
  )
}

/** A held wall by the cells is what a file without the key has, and what the accurate program runs too: the key goes. */
const heldLayer = (w: TankWall, layer: 'age' | 'none'): TankWall => {
  if (w.kind === 'temperature' && layer === 'none') return { kind: 'temperature', T: w.T }
  return { ...w, layer } as TankWall
}

/** The solver's own terms. */
export function DetailsCard({ form: f, t, onChange }: TankFormViewProps) {
  const q = f.evaporation
  const m = f.motion
  const phase = (key: 'liquid' | 'gas'): ReactNode => {
    const p = f[key]
    const num = (k: keyof Omit<TankPhase, 'name'>, label: UiKey, unit: string) => (
      <Row label={t(label)}>
        <Num value={p[k]} unit={unit} onChange={(v) => v !== null && v > 0 && onChange({ ...f, [key]: { ...p, [k]: v } })} />
      </Row>
    )
    return (
      <div className="tank-item">
        <b>{t(key === 'liquid' ? 'tank.fill' : 'tank.gas')}</b> <code>{p.name}</code>
        {num('rho', 'tank.density', 'kg/m³')}
        {num('mu', 'tank.viscosity', 'Pa·s')}
        {q ? num('cp', 'tank.cp', 'J/(kg·K)') : null}
        {q ? num('kappa', 'tank.kappa', 'W/(m·K)') : null}
      </div>
    )
  }
  return (
    <details className="tank-card" data-testid="tank-details">
      <summary>{t('tank.more')}</summary>
      <div className="tank-pair">
        {phase('liquid')}
        {phase('gas')}
      </div>
      <Row label={t('tank.sigma')}>
        <Num value={f.sigma} unit="N/m" onChange={(v) => v !== null && v >= 0 && onChange({ ...f, sigma: v })} />
      </Row>
      {q ? (
        <>
          <Row label={t('tank.boilingT')}>
            <Num value={q.boilingT} unit="K" onChange={(v) => v !== null && v > 0 && onChange({ ...f, evaporation: { ...q, boilingT: v } })} />
          </Row>
          <Row label={t('tank.latent')}>
            <Num value={q.latentHeat} unit="J/kg" onChange={(v) => v !== null && v > 0 && onChange({ ...f, evaporation: { ...q, latentHeat: v } })} />
          </Row>
          <Row label={t('tank.layer')}>
            <Choice label={t('tank.layer')} value={q.layer} options={[{ value: 'age', label: t('tank.layerAge') }, { value: 'none', label: t('tank.layerNone') }]} onChange={(layer) => onChange({ ...f, evaporation: { ...q, layer, mixing: q.mixing && layer === 'age' } })} />
          </Row>
          {q.layer === 'age' ? (
            <Row label={t('tank.age0')}>
              <Num value={q.layerAge} unit="s" onChange={(v) => v !== null && v >= 0 && onChange({ ...f, evaporation: { ...q, layerAge: v } })} />
            </Row>
          ) : null}
          {q.layer === 'age' ? (
            <Row label={t('tank.renewal')}>
              <Pick
                label={t('tank.renewal')} value={q.renewal ?? 'default'} options={[{ value: 'default', label: t('tank.renewalDefault') }, { value: 'breaking', label: t('tank.renewalOn') }, { value: 'none', label: t('tank.renewalOff') }]}
                onChange={(v) => onChange({ ...f, evaporation: { ...q, renewal: v === 'default' ? null : v, mixing: q.mixing && v !== 'none' } })}
              />
            </Row>
          ) : null}
          {q.boiling ? (
            <Row label={t('tank.bulkSuperheat')} hint={t('tank.bulkSuperheatHint')}>
              <Num id="tank-bulkSuperheat" empty value={q.bulkSuperheat} unit="K" onChange={(v) => (v === null || v > 0) && onChange({ ...f, evaporation: { ...q, bulkSuperheat: v } })} />
            </Row>
          ) : null}
          {f.wall.kind === 'insulated' || f.wall.kind === 'flux' ? <OwnHeatRows wall={f.wall} t={t} onWall={(wall) => onChange({ ...f, wall })} /> : null}
          {f.wall.kind === 'temperature' || f.wall.kind === 'outside' || ('own' in f.wall && f.wall.own) ? (
            <Row label={t('tank.wallLayer')} hint={t(f.wall.kind === 'temperature' && !q.boiling ? 'tank.wallLayerHeldHint' : 'tank.wallLayerHint')}>
              <Choice
                id="tank-wallLayer" label={t('tank.wallLayer')} value={f.wall.layer ?? (f.wall.kind === 'temperature' ? 'none' : 'age')} options={[{ value: 'age', label: t('tank.wallLayerAge') }, { value: 'none', label: t('tank.layerNone') }]}
                onChange={(layer) => onChange({ ...f, wall: heldLayer(f.wall, layer) })}
              />
            </Row>
          ) : null}
        </>
      ) : null}
      {m ? (
        <>
          {([2, 1, 0] as const).filter((i) => !(f.flat && i === 0) && !(m.sea && i === 2)).map((i) => (
            <Row key={i} label={t(i === 2 ? 'tank.pivot' : i === 1 ? 'tank.pivotAcross' : 'tank.pivotAlong')}>
              <Num value={m.pivot[i]} unit="m" onChange={(v) => v !== null && onChange({ ...f, motion: { ...m, pivot: m.pivot.map((x, k) => (k === i ? v : x)) as [number, number, number] } })} />
            </Row>
          ))}
          {TANK_MOVES.flatMap((move) =>
            m.moves[move].map((h, i) => (
              <Row key={`${move}${i}`} label={`${t(`tank.${move}`)}: ${t('tank.phase')}`}>
                <Num value={h.phase} unit="°" onChange={(v) => v !== null && onChange({ ...f, motion: { ...m, moves: { ...m.moves, [move]: m.moves[move].map((x, k) => (k === i ? { ...x, phase: v } : x)) } } })} />
              </Row>
            )),
          )}
          {m.sea ? (
            <>
              {(['gamma', 'ramp', 'duration'] as const).map((k) => (
                <Row key={k} label={t(({ gamma: 'tank.sea.gamma', ramp: 'tank.ramp', duration: 'tank.sea.duration' } as const)[k])} hint={t(({ gamma: 'tank.sea.gammaHint', ramp: 'tank.sea.rampHint', duration: 'tank.sea.durationHint' } as const)[k])}>
                  <Num id={`tank-sea-${k}`} empty value={m.sea![k]} unit={k === 'gamma' ? '' : 's'} onChange={(v) => (v === null || v >= 0) && onChange({ ...f, motion: { ...m, sea: { ...m.sea!, [k]: v } } })} />
                </Row>
              ))}
            </>
          ) : <Row label={t('tank.table')} hint={t('tank.tableHint')}>
            <input
              type="text" className="tank-text" defaultValue={m.table ?? ''} key={m.table ?? ''} spellCheck={false} aria-label={t('tank.table')} data-testid="tank-table"
              onBlur={(e) => {
                const table = e.target.value.trim() || null
                if (table !== m.table) onChange({ ...f, motion: { ...m, table } })
              }}
            />
          </Row>}
        </>
      ) : null}
      {f.loads ? (
        <>
          <Row label={t('tank.load.about')} hint={t('tank.load.aboutHint')}>
            <Choice id="tank-about" label={t('tank.load.about')} value={f.loads.about ? 'own' : 'usual'} options={[{ value: 'usual', label: t('tank.load.aboutUsual') }, { value: 'own', label: t('tank.load.aboutOwn') }]} onChange={(v) => onChange({ ...f, loads: { ...f.loads!, about: v === 'own' ? (f.loads!.about ?? f.motion?.pivot ?? [0, 0, tankExtent(f)[2] / 2]) : null } })} />
          </Row>
          {f.loads.about
            ? ([0, 1, 2] as const).filter((d) => !(f.flat && d === 0)).map((d) => (
                <Row key={`about${d}`} label={`${t('tank.load.about')}: ${t(`tank.load.${(['along', 'across', 'up'] as const)[d]}`)}`}>
                  <Num id={`tank-about-${d}`} value={f.loads!.about![d]} unit="m" onChange={(v) => v !== null && onChange({ ...f, loads: { ...f.loads!, about: f.loads!.about!.map((x, k) => (k === d ? v : x)) as [number, number, number] } })} />
                </Row>
              ))
            : null}
        </>
      ) : null}
      {([0, 1, 2] as const).filter((i) => !(f.flat && i === 0)).map((i) => (
        <Row key={i} label={`${t('tank.cells')}: ${t(i === 0 ? 'tank.length' : i === 1 ? 'tank.width' : 'tank.height')}`}>
          <Num value={f.cells[i]} unit="" step="1" onChange={(v) => v !== null && Number.isInteger(v) && v > 0 && onChange({ ...f, cells: f.cells.map((n, k) => (k === i ? v : n)) as TankForm['cells'] })} />
        </Row>
      ))}
      <Row label={t('tank.accurateStep')}>
        <Num empty value={f.accurateStep} unit="s" onChange={(v) => (v === null || v > 0) && onChange({ ...f, accurateStep: v })} />
      </Row>
    </details>
  )
}

export function TankFormView(p: TankFormViewProps) {
  return (
    <div className="tank-form" data-testid="tank-form">
      {p.start}
      <ShapeCard {...p} />
      <FillCard {...p} />
      <MotionCard {...p} />
      <HeatCard {...p} />
      <LoadsCard {...p} />
      <RunCard {...p} />
      <DetailsCard {...p} />
    </div>
  )
}
