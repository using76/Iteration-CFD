// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Which ofgpu-ultrafast made a result (GUI-15). The program gives its numerics a number, raised when an unchanged case gives
// other figures (ultrafast-mode/THEORY.md 6.5), and writes it into program.json, map.csv and verify.md. What the present
// program's number is only that program says; it is not kept here.
import type { TankWords } from './tankFluid'

export interface TankMade {
  /** The number the result states; null for one of a program that did not write it yet. */
  numerics: number | null
  /** The program that is here now has a larger one. False while that is not known. */
  older: boolean
}

/** The number in the program's own name, "ofgpu-ultrafast 0.1.0 numerics 13", wherever in a text that stands first. */
export function tankNumerics(text: unknown): number | null {
  const m = typeof text === 'string' ? /ofgpu-ultrafast \S+ numerics (\d+)/.exec(text) : null
  return m ? Number(m[1]) : null
}

export const tankMade = (numerics: number | null, now: number | null): TankMade => ({ numerics, older: now !== null && (numerics ?? 0) < now })

export const TANK_OLDER: TankWords = {
  ko: '이 결과는 이전 판의 계산식으로 낸 것입니다. 다시 계산하면 달라질 수 있습니다.',
  en: 'An earlier version of the program made this result, by other formulas. Run it again and the figures may change.',
}

/** From these numerics on a round tank that rolls calmly evaporates as one that stands still; before, up to twice as much (docs/17 C446). */
export const TANK_STILL_SURE = 10
