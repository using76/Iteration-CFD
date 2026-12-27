// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-20: the offer of the faster solve of the pressure beside a run: one sentence, a number for a large mesh alone, and
// the way back once it is pressed.
import type { PressureOffer } from '@cfd/shared'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { tx, type UiKey } from '../i18n/extra'
import { PressureOfferView, type PressureOfferViewProps } from './PressureCard'

const [ko, en] = (['ko', 'en'] as const).map((l) => (k: UiKey, v?: Record<string, string | number>) => tx(l, k, v)) as [PressureOfferViewProps['t'], PressureOfferViewProps['t']]
const offer: PressureOffer = { file: 'cases/a.jsonc', hash: 'h', fields: ['p', 'G'], cells: 348_480, drivers: ['ofgpu-lowmach'] }
const show = (over: Partial<PressureOfferViewProps>) => renderToStaticMarkup(<PressureOfferView offer={null} pressed={null} error={null} disabled={false} t={ko} onPress={() => {}} onUndo={() => {}} {...over} />)

describe('GUI-20: the offer', () => {
  it('says how much faster on a large mesh, and no number on a small one, in both languages', () => {
    expect(show({ offer })).toMatch(/3~7배쯤.*허용 오차까지 풉니다/)
    expect(show({ offer, t: en })).toMatch(/about 3 to 7 times faster.*still solved to the tolerance in the file/)
    for (const t of [ko, en]) {
      const small = show({ offer: { ...offer, cells: 49_999 }, t })
      expect(small).toContain('pressure-press')
      expect(small.replace(/<[^>]*>/g, '')).not.toMatch(/\d/)
    }
    expect(show({ offer })).toContain('p, G')
  })
  it('pressed, it names the file and has the way back alone; without an offer there is nothing', () => {
    const html = show({ offer, pressed: { file: 'cases/a.jsonc', hash: 'n', before: '{}' } })
    expect(html).toContain('pressure-undo')
    expect(html).toContain('cases/a.jsonc')
    expect(html).not.toContain('pressure-faster')
    expect(show({})).toBe('')
  })
})
