// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// A sea in the tank form (GUI-09c): the waves, where they come from, the ship's response file, and what the program says of
// the ship in them before anything is run.
import { TANK_RAO_FORMAT, TANK_SEA_PEAKS, tankSeaFrom, type TankForm, type TankSea, type TankSeaReply, type TankSeaSaid, type TankWords } from '@cfd/shared'
import { useRef, useState } from 'react'
import type { Translate } from '../app/hooks'
import { Icon } from '../components/common/Icon'
import { Num, Pick, Row, shown } from './fields'

const lang = (t: Translate): 'ko' | 'en' => (/[가-힣]/.test(t('tank.new')) ? 'ko' : 'en')

/** The ship from above, bow to the right and port up, and the waves with the way they go. */
export function SeaDrawing({ heading, t }: { heading: number; t: Translate }) {
  const a = (-heading * Math.PI) / 180
  const [x, y] = [Math.cos(a), Math.sin(a)]
  // Crests on the side the waves come from, across their way.
  const at = (along: number, side: number) => `${(90 - x * along - y * side).toFixed(1)},${(60 - y * along + x * side).toFixed(1)}`
  return (
    <figure className="tank-sea-view" data-testid="tank-sea-drawing">
      <svg viewBox="0 0 180 120" role="img" aria-label={`${t('tank.sea.drawing')}: ${tankSeaFrom(heading, lang(t))}`}>
        <path className="tank-ship" d="M62 52 H104 Q118 54 122 60 Q118 66 104 68 H62 Z" />
        {[38, 45, 52].map((d) => <polyline key={d} className="tank-crest" points={`${at(d, -14)} ${at(d, 14)}`} />)}
        <path className="tank-wave-way" d={`M${at(52, 0)} L${at(26, 0)} M${at(32, -5)} L${at(26, 0)} L${at(32, 5)}`} />
        <text x="126" y="63" className="tank-tick">{t('tank.sea.bow')}</text>
      </svg>
      <figcaption>{tankSeaFrom(heading, lang(t))}</figcaption>
    </figure>
  )
}

/** The ship in this sea, in the program's own numbers. */
export function SeaSaid({ said, lines, t }: { said: TankSeaSaid; lines?: readonly string[]; t: Translate }) {
  return (
    <div data-testid="tank-sea-said">
      <dl className="tank-facts">
        <dt>{t('tank.sea.roll')}</dt><dd>{shown(said.significant.roll, 3)}°</dd>
        <dt>{t('tank.sea.pitch')}</dt><dd>{shown(said.significant.pitch, 3)}°</dd>
        <dt>{t('tank.sea.acceleration')}</dt><dd>{shown(said.acceleration, 3)} m/s²</dd>
        <dt>{t('tank.sea.length')}</dt><dd>{shown(said.peaks, 3)}</dd>
      </dl>
      <p className="tank-hint">{t('tank.sea.significant')}</p>
      {lines?.length ? (
        <details>
          <summary>{t('tank.checkLines')}</summary>
          <pre className="tank-said">{lines.join('\n')}</pre>
        </details>
      ) : null}
    </div>
  )
}

export interface TankSeaProps {
  reply: TankSeaReply | null
  /** Look for the files again. */
  onAgain(): void
  /** Put a file from the person's computer beside the case; without it there is no button. */
  onTake?(file: File): Promise<{ rao: string } | { fault: TankWords }>
}

export function SeaPart({ form: f, sea, t, onChange, reply, onAgain, onTake }: { form: TankForm; sea: TankSea; t: Translate; onChange(form: TankForm): void } & TankSeaProps) {
  const locale = lang(t)
  const set = (c: Partial<TankSea>) => onChange({ ...f, motion: { ...f.motion!, sea: { ...sea, ...c } } })
  const files = reply?.files ?? []
  // A file the case names from elsewhere is a choice too.
  const known = sea.rao === null || files.some((x) => x.name === sea.rao)
  const ship = reply?.ship && reply.ship.name === sea.rao ? reply.ship : (files.find((x) => x.name === sea.rao) ?? null)
  const whole = TANK_SEA_PEAKS * sea.Tp
  const picker = useRef<HTMLInputElement>(null)
  const [taking, setTaking] = useState<{ fault: TankWords | null } | null>(null)
  const take = async (file: File) => {
    setTaking({ fault: null })
    const r = await onTake!(file).catch((err: unknown) => ({ fault: { ko: `${file.name}: ${t('tank.sea.takeFailed')} ${err instanceof Error ? err.message : ''}`, en: `${file.name}: ${t('tank.sea.takeFailed')} ${err instanceof Error ? err.message : ''}` } }))
    setTaking('fault' in r ? r : null)
    if ('fault' in r) return
    set({ rao: r.rao })
    onAgain()
  }
  return (
    <div data-testid="tank-sea">
      <Row label={t('tank.sea.hs')} hint={t('tank.sea.hsHint')}>
        <Num id="tank-sea-hs" value={sea.Hs} unit="m" onChange={(v) => v !== null && set({ Hs: v })} />
      </Row>
      <Row label={t('tank.sea.tp')}>
        <Num id="tank-sea-tp" value={sea.Tp} unit="s" onChange={(v) => v !== null && set({ Tp: v })} />
      </Row>
      <Row label={t('tank.sea.heading')} hint={t('tank.sea.headingHint')}>
        <Num id="tank-sea-heading" value={sea.heading} unit="°" onChange={(v) => v !== null && set({ heading: v })} />
      </Row>
      <SeaDrawing heading={sea.heading} t={t} />
      <Row label={t('tank.sea.seed')} hint={t('tank.sea.seedHint')}>
        <Num id="tank-sea-seed" empty value={sea.seed} unit="" step="1" onChange={(v) => set({ seed: v })} />
      </Row>
      <Row label={t('tank.sea.ship')}>
        <Pick
          id="tank-sea-ship" label={t('tank.sea.ship')} value={sea.rao ?? ''} onChange={(v) => set({ rao: v || null })}
          options={[{ value: '', label: t(files.length ? 'tank.sea.choose' : 'tank.sea.noFile') }, ...files.map((x) => ({ value: x.name, label: x.fault ? `${x.name} (${t('tank.sea.badFile')})` : x.name })), ...(known ? [] : [{ value: sea.rao!, label: sea.rao! }])]}
        />
        <button type="button" className="icon-btn" title={t('tank.sea.again')} aria-label={t('tank.sea.again')} data-testid="tank-sea-again" onClick={onAgain}><Icon name="refresh" size={13} /></button>
      </Row>
      {onTake ? (
        <div className="tank-take">
          <span className="tank-hint">{t('tank.sea.takeHint')}</span>
          <button type="button" className="btn btn-sm" data-testid="tank-sea-take" disabled={taking !== null && taking.fault === null} onClick={() => picker.current?.click()}>{t('tank.sea.take')}</button>
          <input
            ref={picker} type="file" hidden accept=".txt,.csv,.dat,.rao" data-testid="tank-sea-file" aria-label={t('tank.sea.take')}
            onChange={(e) => {
              const file = e.target.files?.[0]
              // The same file, mended, may be chosen again.
              e.target.value = ''
              if (file) void take(file)
            }}
          />
        </div>
      ) : null}
      {taking?.fault ? <p className="tank-bad" role="alert" data-testid="tank-sea-take-fault">{taking.fault[locale]}</p> : null}
      {sea.rao === null ? <p className="tank-bad" data-testid="tank-sea-none">{t('tank.sea.none')}</p> : null}
      {ship?.fault ? <p className="tank-bad" data-testid="tank-sea-fault">{ship.name}: {ship.fault[locale]}</p> : null}
      {ship?.rao ? (
        <p className="tank-hint" data-testid="tank-sea-table">
          {t('tank.sea.table', { from: shown(ship.rao.periods[0]), to: shown(ship.rao.periods[1]), headings: ship.rao.headings.map((h) => `${shown(h)}°`).join(', ') })}
        </p>
      ) : null}
      {ship?.rao?.madeUp ? <div className="notice-card warning" data-testid="tank-sea-made-up"><span className="grow">{t('tank.sea.madeUp')}</span></div> : null}
      <p className="tank-hint">{t('tank.sea.phase')}</p>
      <p className="tank-hint" data-testid="tank-sea-example"><b>{t('tank.sea.example')}</b></p>
      <details>
        <summary>{t('tank.sea.format')}</summary>
        <p className="tank-hint">{t('tank.sea.formatHint')}</p>
        <pre className="tank-said">{TANK_RAO_FORMAT}</pre>
      </details>
      <Row label={t('tank.sea.point')} hint={t('tank.sea.pointHint')}>
        <Num id="tank-sea-point" value={f.motion!.pivot[2]} unit="m" onChange={(v) => v !== null && onChange({ ...f, motion: { ...f.motion!, pivot: [f.motion!.pivot[0], f.motion!.pivot[1], v] } })} />
      </Row>
      {reply?.refused && ship?.rao ? <p className="tank-bad" data-testid="tank-sea-refused">{t('tank.sea.refused')}: {reply.refused}</p> : null}
      {reply?.said && ship?.rao ? <SeaSaid said={reply.said} lines={reply.lines} t={t} /> : null}
      {sea.Tp > 0 && f.endTime < whole * (1 - 1e-9) ? (
        <button type="button" className="btn btn-sm" data-testid="tank-sea-long" onClick={() => onChange({ ...f, endTime: Number(whole.toPrecision(6)) })}>{t('tank.sea.long', { n: String(TANK_SEA_PEAKS), time: shown(whole) })}</button>
      ) : null}
    </div>
  )
}
