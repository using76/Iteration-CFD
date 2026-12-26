// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// What a new tank begins as (GUI-10): the plain box, or one of three cargoes whose published sizes and chosen values are
// told apart here, before anything is saved or run.
import { TANK_CHOSEN, TANK_EXAMPLE_IS, TANK_EXAMPLE_TITLES, tankExample, tankSay, type TankExampleId } from '@cfd/shared'
import type { Translate } from '../app/hooks'
import { useMemo } from 'react'
import { Card } from './fields'
import { localeOf } from './TankFormView'

export function TankStart({ example, t, onStart }: { example: TankExampleId | null; t: Translate; onStart(id: TankExampleId | null): void }) {
  const locale = localeOf(t)
  const button = (id: TankExampleId | null, title: string) => (
    <button key={id ?? 'box'} type="button" className={`btn btn-sm${id === example ? ' btn-primary' : ''}`} aria-pressed={id === example} data-testid={`tank-start-${id ?? 'box'}`} onClick={() => onStart(id)}>
      {title}
    </button>
  )
  return (
    <Card id="start" title={t('tank.start.title')}>
      <div className="tank-starts">
        {button(null, t('tank.start.box'))}
        {TANK_EXAMPLE_TITLES.map((e) => button(e.id, tankSay(e.title, locale)))}
      </div>
      <p className="tank-hint">{t('tank.start.hint')}</p>
      {example ? <About id={example} t={t} /> : null}
    </Card>
  )
}

/** On a saved tank: what it began from, folded away. */
export function TankBegunCard({ id, t }: { id: TankExampleId; t: Translate }) {
  return (
    <details className="tank-card" data-testid="tank-begun">
      <summary>{t('tank.start.begun', { title: tankSay(tankExample(id).title, localeOf(t)) })}</summary>
      <p className="tank-hint">{t('tank.start.begunHint')}</p>
      <About id={id} t={t} />
    </details>
  )
}

function About({ id, t }: { id: TankExampleId; t: Translate }) {
  const locale = localeOf(t)
  const x = useMemo(() => tankExample(id), [id])
  return (
    <div data-testid="tank-start-about" data-example={x.id}>
      <p><b>{tankSay(TANK_EXAMPLE_IS, locale)}</b></p>
      <dl className="tank-facts tank-start-facts">
        {x.facts.map((f) => (
          <div key={f.what.en} data-chosen={!f.by.length}>
            <dt>{tankSay(f.what, locale)}</dt>
            <dd>
              {tankSay(f.value, locale)}{' '}
              {f.by.length ? f.by.map((i) => (
                <a key={i} className="tank-by" href={x.sources[i].url} target="_blank" rel="noreferrer" title={x.sources[i].title}>{t('tank.start.published', { n: String(i + 1) })}</a>
              )) : <span className="tank-by chosen">{tankSay(TANK_CHOSEN, locale)}</span>}
            </dd>
          </div>
        ))}
      </dl>
      {x.cautions.map((c) => (
        <div key={c.en} className="notice-card warning"><span className="grow">{tankSay(c, locale)}</span></div>
      ))}
      <ol className="tank-hint tank-sources">
        {x.sources.map((s) => (
          <li key={s.url}><a href={s.url} target="_blank" rel="noreferrer">{s.title}</a></li>
        ))}
      </ol>
    </div>
  )
}
