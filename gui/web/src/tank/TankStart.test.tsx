// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-10: a new tank's page offers the cargoes, says beside each number whether it is published or our choice, and the
// sea's part offers a file from the computer.
import { newTankForm, TANK_EXAMPLE_IDS, tankExample, withTankSea, type TankForm } from '@cfd/shared'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import type { Translate } from '../app/hooks'
import { tx, type UiKey } from '../i18n/extra'
import { MotionCard } from './TankFormView'
import { TankStart } from './TankStart'

const ko = ((k: UiKey, p?: Record<string, string | number>) => tx('ko', k, p)) as Translate
const en = ((k: UiKey, p?: Record<string, string | number>) => tx('en', k, p)) as Translate
const text = (html: string) => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ')
const times = (s: string, re: RegExp) => s.match(re)?.length ?? 0

describe('what a new tank begins as', () => {
  it('the plain box is chosen, and the three cargoes stand beside it', () => {
    const html = renderToStaticMarkup(<TankStart example={null} t={ko} onStart={() => {}} />)
    for (const id of ['box', ...TANK_EXAMPLE_IDS]) expect(html).toContain(`data-testid="tank-start-${id}"`)
    expect(html).toMatch(/aria-pressed="true"[^>]*data-testid="tank-start-box"/)
    expect(html).not.toContain('tank-start-about')
    expect(text(html)).toMatch(/액체질소 실험 용기.*액화수소 배 탱크.*액화이산화탄소 배 탱크/)
  })
  it.each(TANK_EXAMPLE_IDS)('%s: every number is either published, with a link, or our choice, and the cautions stand there', (id) => {
    const { facts, sources, cautions } = tankExample(id)
    for (const [t, chosen, lang] of [[ko, /우리가 고른 값/g, 'ko'], [en, /our choice/g, 'en']] as const) {
      const html = renderToStaticMarkup(<TankStart example={id} t={t} onStart={() => {}} />)
      const said = text(html)
      // One of the cautions speaks of "our choice" as well.
      const spoken = times(cautions.map((c) => c[lang]).join(' '), chosen)
      expect(times(said, chosen)).toBe(facts.filter((f) => !f.by.length).length + spoken)
      expect(times(said, lang === 'ko' ? /공개된 값 \[/g : /published \[/g)).toBe(facts.reduce((n, f) => n + f.by.length, 0))
      for (const s of sources) expect(html).toContain(`href="${s.url}"`)
      for (const c of cautions) expect(html.replaceAll('&#x27;', "'")).toContain(c[lang])
      expect(said).toMatch(lang === 'ko' ? /그 배나 그 실험이 아니며/ : /not that ship or that test/)
      if (lang === 'en') expect(said).not.toMatch(/[가-힣]/)
    }
  })
  it('a file of the ship can be added from the computer where the page can take one', () => {
    const plain = newTankForm()
    const f: TankForm = { ...plain, motion: withTankSea(plain, { rao: null }) }
    const render = (onTake?: () => Promise<{ rao: string }>) => renderToStaticMarkup(<MotionCard form={f} isNew t={ko} onChange={() => {}} sea={{ reply: null, onAgain: () => {}, onTake }} />)
    expect(render(async () => ({ rao: 'a.txt' }))).toMatch(/tank-sea-take.*type="file"/s)
    expect(render()).not.toContain('tank-sea-take')
  })
})
