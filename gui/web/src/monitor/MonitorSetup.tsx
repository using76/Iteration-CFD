// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The page 측정 (GUI-13), its setting: points, forces on walls and averages, each with what the case and its program
// have to offer, and beside each entry what the program would refuse of it.
import { MONITOR_FILE, monitorFaults, monitorFieldWord, type Locale, type MonitorCaseReply, type MonitorForce, type MonitorNote, type MonitorProbe, type MonitorReference, type MonitorSpec } from '@cfd/shared'
import type { Translate } from '../app/hooks'
import { Icon } from '../components/common/Icon'
import { Card, Choice, Num, Row, shown } from '../tank/fields'

const AXES = ['+x', '-x', '+y', '-y', '+z', '-z'] as const
type Axis = (typeof AXES)[number]
const vectorOf = (a: Axis): number[] => [0, 1, 2].map((k) => ('xyz'.indexOf(a[1]) === k ? (a[0] === '-' ? -1 : 1) : 0))
/** The axis a direction lies on; null where it lies on none. */
const axisOf = (v: readonly number[]): Axis | null => AXES.find((a) => vectorOf(a).every((c, k) => c === Math.sign(v[k]) * (v[k] !== 0 ? 1 : 0))) ?? null

/** A name no entry has yet. */
const freeName = (stem: string, list: ReadonlyArray<{ name: string }>): string => {
  let i = 1
  while (list.some((e) => e.name === `${stem}${i}`)) i++
  return `${stem}${i}`
}
const swap = <T,>(list: readonly T[], i: number, next: T): T[] => list.map((e, k) => (k === i ? next : e))
const toggle = (list: readonly string[], order: readonly string[], one: string): string[] => {
  const on = list.includes(one) ? list.filter((x) => x !== one) : [...list, one]
  return [...order.filter((x) => on.includes(x)), ...on.filter((x) => !order.includes(x))]
}

function Notes({ notes, at, ko }: { notes: readonly MonitorNote[]; at: string; ko: boolean }) {
  const own = notes.filter((n) => n.pointer === at || n.pointer.startsWith(`${at}/`))
  return own.length ? <div className="tank-bad" role="alert" data-testid="monitor-fault">{[...new Set(own.map((n) => (ko ? n.ko : n.en)))].map((s) => <div key={s}>{s}</div>)}</div> : null
}

function Three({ value, onChange, label, id }: { value: readonly number[]; onChange(v: number[]): void; label: string; id: string }) {
  return (
    <span className="monitor-three">
      {['x', 'y', 'z'].map((c, k) => (
        <span key={c}>
          <i>{c}</i>
          <Num id={`${id}-${c}`} label={`${label} ${c}`} unit="" value={value[k] ?? 0} onChange={(v) => v !== null && onChange([0, 1, 2].map((j) => (j === k ? v : (value[j] ?? 0))))} />
        </span>
      ))}
      <span className="tank-unit">m</span>
    </span>
  )
}

/** One of several, any number of them: chips that are on or off. */
function Several({ all, on, words, onChange, label, id }: { all: readonly string[]; on: readonly string[]; words(name: string): string; onChange(v: string[]): void; label: string; id: string }) {
  // What the file names and the case has not got stays in sight, to be taken off.
  const shownNames = [...all, ...on.filter((n) => !all.includes(n))]
  return (
    <span className="monitor-chips" role="group" aria-label={label} data-testid={id}>
      {shownNames.map((n) => (
        <label key={n} className={on.includes(n) ? (all.includes(n) ? 'on' : 'on gone') : ''}>
          <input type="checkbox" checked={on.includes(n)} onChange={() => onChange(toggle(on, all, n))} data-value={n} />
          {words(n)}
        </label>
      ))}
    </span>
  )
}

/** Points lie well inside the box to begin with. */
const middle = (r: MonitorCaseReply): number[] => (r.facts.box ? r.facts.box.min.map((v, k) => Number(((v + r.facts.box!.max[k]) / 2).toPrecision(4))) : [0, 0, 0])

export interface MonitorSetupProps {
  reply: MonitorCaseReply
  spec: MonitorSpec
  /** The program whose fields are offered and whose refusals are shown. */
  program: string | null
  /** The centre of the cell last pressed in the 3-D view; `noCentre` where one was pressed on a mesh whose view knows none. */
  picked: number[] | 'noCentre' | null
  t: Translate
  locale: Locale
  onSpec(next: MonitorSpec): void
  onOpenView?(): void
}

export function MonitorSetup({ reply, spec, program, picked, t, locale, onSpec, onOpenView }: MonitorSetupProps) {
  const ko = locale === 'ko'
  const { facts } = reply
  const p = facts.programs.find((q) => q.name === program) ?? null
  const notes = monitorFaults(spec, facts, p)
  const fields = p?.fields ?? []
  const word = (n: string) => {
    const w = monitorFieldWord(n, ko)
    return w ? `${w} (${n})` : n
  }
  const probes = (list: MonitorProbe[]) => onSpec({ ...spec, probes: list })
  const forces = (list: MonitorForce[]) => onSpec({ ...spec, forces: list })
  const walls = facts.patches?.filter((q) => q.carries).map((q) => q.name) ?? []
  const typed = facts.patches === null
  const speed = fields.includes('U') ? ['U'] : fields.slice(0, 1)
  const direction = (f: MonitorForce, i: number, r: MonitorReference, key: 'drag' | 'lift') => (
    <Row label={t(`monitor.${key}`)} hint={axisOf(r[key]) ? undefined : t('monitor.offAxis', { v: r[key].map((v) => shown(v)).join(', ') })}>
      <Choice<Axis | ''> id={`monitor-${key}-${i}`} label={t(`monitor.${key}`)} value={axisOf(r[key]) ?? ''} options={AXES.map((a) => ({ value: a, label: a }))} onChange={(a) => a && forces(swap(spec.forces, i, { ...f, reference: { ...r, [key]: vectorOf(a) } }))} />
    </Row>
  )
  return (
    <div className="tank-form">
      {facts.twoPhase ? <div className="notice-card info" data-testid="monitor-fast"><Icon name="info" size={14} /><span className="grow">{t('monitor.notFast')}</span></div> : null}
      <Notes notes={notes.filter((n) => n.pointer === '/output' || n.pointer === '/output/probes')} at="/output" ko={ko} />

      <Card id="probes" title={t('monitor.probes')}>
        <p className="tank-hint">{t('monitor.probesHint')}</p>
        {facts.box ? <p className="tank-hint" data-testid="monitor-box">{t('monitor.box', { min: facts.box.min.map((v) => shown(v)).join(', '), max: facts.box.max.map((v) => shown(v)).join(', ') })}</p> : <p className="tank-hint">{t('monitor.noBox')}</p>}
        {spec.probes.map((q, i) => {
          const set = (next: Partial<MonitorProbe>) => probes(swap(spec.probes, i, { ...q, ...next }))
          return (
            <div className="tank-item" key={i} data-testid={`monitor-probe-${i}`}>
              <button className="icon-btn" title={t('monitor.remove')} aria-label={t('monitor.remove')} onClick={() => probes(spec.probes.filter((_, k) => k !== i))}><Icon name="close" size={12} /></button>
              <Row label={t('monitor.name')} hint={t('monitor.nameHint')}><input type="text" className="tank-text" value={q.name} data-testid={`monitor-probe-name-${i}`} onChange={(e) => set({ name: e.target.value })} /></Row>
              <Row label={t('monitor.place')}><Three id={`monitor-probe-${i}`} label={t('monitor.place')} value={q.point} onChange={(point) => set({ point })} /></Row>
              <div className="tank-adds">
                <button className="btn btn-sm" disabled={!Array.isArray(picked)} data-testid={`monitor-pick-${i}`} onClick={() => Array.isArray(picked) && set({ point: picked.map((v) => Number(v.toPrecision(6))) })}>
                  <Icon name="cube" size={12} /> {Array.isArray(picked) ? t('monitor.usePicked', { at: picked.map((v) => shown(v)).join(', ') }) : t('monitor.pick')}
                </button>
                {Array.isArray(picked) ? null : <span className="tank-hint">{t(picked === 'noCentre' ? 'monitor.pickNone' : 'monitor.pickHow')} {picked === null && onOpenView ? <button className="btn btn-sm" onClick={onOpenView}>{t('monitor.openView')}</button> : null}</span>}
              </div>
              <div className="monitor-label">{t('monitor.fields')}</div>
              <Several id={`monitor-fields-${i}`} label={t('monitor.fields')} all={fields} on={q.fields} words={word} onChange={(v) => set({ fields: v })} />
              <Row label={t('monitor.every')}><Num value={q.interval} step="1" unit={t('monitor.steps')} onChange={(v) => v !== null && Number.isInteger(v) && set({ interval: v })} /></Row>
              <Notes notes={notes} at={`/output/probes/${i}`} ko={ko} />
            </div>
          )
        })}
        <button className="btn btn-sm" data-testid="monitor-add-probe" disabled={!p} onClick={() => probes([...spec.probes, { name: freeName('p', spec.probes), point: middle(reply), fields: speed, interval: 1 }])}><Icon name="plus" size={12} /> {t('monitor.addProbe')}</button>
      </Card>

      <Card id="forces" title={t('monitor.forces')}>
        <p className="tank-hint">{t('monitor.forcesHint')} {p && !p.pressure ? t('monitor.frictionOnly') : ''} {p?.perDensity ? t('monitor.perDensity') : ''}</p>
        {spec.forces.map((f, i) => {
          const set = (next: Partial<MonitorForce>) => forces(swap(spec.forces, i, { ...f, ...next }))
          const r = f.reference
          return (
            <div className="tank-item" key={i} data-testid={`monitor-force-${i}`}>
              <button className="icon-btn" title={t('monitor.remove')} aria-label={t('monitor.remove')} onClick={() => forces(spec.forces.filter((_, k) => k !== i))}><Icon name="close" size={12} /></button>
              <Row label={t('monitor.name')} hint={t('monitor.nameHint')}><input type="text" className="tank-text" value={f.name} data-testid={`monitor-force-name-${i}`} onChange={(e) => set({ name: e.target.value })} /></Row>
              <div className="monitor-label">{t('monitor.walls')} <small>{t(typed ? 'monitor.noWalls' : 'monitor.wallsHint')}</small></div>
              <Several id={`monitor-walls-${i}`} label={t('monitor.walls')} all={walls} on={f.patches} words={(n) => n} onChange={(v) => set({ patches: v })} />
              <Row label={t('monitor.about')}><Three id={`monitor-about-${i}`} label={t('monitor.about')} value={f.about} onChange={(about) => set({ about })} /></Row>
              {!p || p.pressure ? (
                <Row label={t('monitor.pressure')} hint={t(f.pressure === 'solved' ? 'monitor.solvedHint' : 'monitor.fullHint')}>
                  <Choice id={`monitor-pressure-${i}`} label={t('monitor.pressure')} value={f.pressure} options={[{ value: 'full', label: t('monitor.full') }, { value: 'solved', label: t('monitor.solved') }]} onChange={(pressure) => set({ pressure })} />
                </Row>
              ) : null}
              <Row label={t('monitor.every')}><Num value={f.interval} step="1" unit={t('monitor.steps')} onChange={(v) => v !== null && Number.isInteger(v) && set({ interval: v })} /></Row>
              <label className="monitor-check"><input type="checkbox" checked={r !== null} data-testid={`monitor-reference-${i}`} onChange={(e) => set({ reference: e.target.checked ? { U: 1, area: 1, length: 1, rho: 1, drag: [1, 0, 0], lift: [0, 1, 0] } : null })} /> {t('monitor.coefficients')}</label>
              {r ? (
                <div className="tank-workout">
                  <p className="tank-hint">{t('monitor.coefficientsHint')}</p>
                  {([['U', 'm/s'], ['area', 'm²'], ['length', 'm'], ['rho', 'kg/m³']] as const).map(([k, unit]) => (
                    <Row key={k} label={t(`monitor.ref.${k}`)} hint={k === 'rho' && p?.perDensity ? t('monitor.rhoUnread') : undefined}><Num id={`monitor-ref-${k}-${i}`} value={r[k]} unit={unit} onChange={(v) => v !== null && set({ reference: { ...r, [k]: v } })} /></Row>
                  ))}
                  {direction(f, i, r, 'drag')}
                  {direction(f, i, r, 'lift')}
                </div>
              ) : null}
              <Notes notes={notes} at={`/output/forces/${i}`} ko={ko} />
            </div>
          )
        })}
        <button className="btn btn-sm" data-testid="monitor-add-force" disabled={!p || (!typed && !walls.length)} onClick={() => forces([...spec.forces, { name: freeName('wall', spec.forces), patches: [], about: [0, 0, 0], pressure: 'full', interval: 1, reference: null }])}><Icon name="plus" size={12} /> {t('monitor.addForce')}</button>
      </Card>

      <Card id="average" title={t('monitor.average')}>
        <p className="tank-hint">{t('monitor.averageHint')}</p>
        <label className="monitor-check"><input type="checkbox" checked={spec.average !== null} data-testid="monitor-average" disabled={!spec.average && (!p || p.steady)} onChange={(e) => onSpec({ ...spec, average: e.target.checked ? { from: 0, fields: speed, variance: false } : null })} /> {t('monitor.averageOn')}</label>
        {!spec.average && p?.steady ? <p className="tank-hint">{t('monitor.averageSteady')}</p> : null}
        {spec.average ? (
          <>
            <Row label={t('monitor.from')} hint={t('monitor.fromHint')}><Num id="monitor-from" value={spec.average.from} unit="s" onChange={(v) => v !== null && onSpec({ ...spec, average: { ...spec.average!, from: v } })} /></Row>
            <div className="monitor-label">{t('monitor.fields')}</div>
            <Several id="monitor-average-fields" label={t('monitor.fields')} all={fields} on={spec.average.fields} words={word} onChange={(v) => onSpec({ ...spec, average: { ...spec.average!, fields: v } })} />
            <label className="monitor-check"><input type="checkbox" checked={spec.average.variance} data-testid="monitor-variance" onChange={(e) => onSpec({ ...spec, average: { ...spec.average!, variance: e.target.checked } })} /> {t('monitor.variance')}</label>
            <Notes notes={notes} at="/output/average" ko={ko} />
          </>
        ) : null}
      </Card>
      {reply.dictionaries ? <p className="tank-hint">{t('monitor.dictionaries', { file: MONITOR_FILE })}</p> : null}
    </div>
  )
}
