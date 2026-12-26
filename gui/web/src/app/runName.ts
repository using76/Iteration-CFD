// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
import type { Locale, RunInfo } from '@cfd/shared'
import { tx, type UiKey } from '../i18n/extra'

/** What a tank's button puts before the case's name in its run's label, by program. */
const TANK_RUN_WORD: Record<string, UiKey> = { 'ofgpu-ultrafast': 'tank.fast', 'ofgpu-vof': 'tank.accurate', 'ofgpu-ultrafast-verify': 'tank.check', 'ofgpu-ultrafast-map': 'tank.map' }

export const tankRunLabel = (binary: string, name: string, locale: Locale): string => `${tx(locale, TANK_RUN_WORD[binary])}: ${name}`

/** A run's name in the language of the screen: the label of a tank's run holds the word of the language it was started in. */
export function runName(run: Pick<RunInfo, 'binary' | 'label'>, locale: Locale): string {
  const key = TANK_RUN_WORD[run.binary]
  const label = run.label
  if (!label || !key) return label ?? run.binary
  const word = [tx('ko', key), tx('en', key)].find((w) => label.startsWith(`${w}: `))
  return word ? tankRunLabel(run.binary, label.slice(word.length + 2), locale) : label
}
