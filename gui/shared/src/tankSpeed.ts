// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// How long a step of ofgpu-vof takes on a tank of the form. All the numbers behind the time that "accurate" is told to take
// are here; a faster ofgpu-vof renews them with server/scripts/tank-speed.ts, whose `fit` prints TANK_SPEED.

/**
 * One step on a card that has nothing else to do, ms, at the sizes of `cells`. Other programs that take the share L of the
 * card's time make a step 1 / (1 - L) times as long: ms x (1 - L) agreed within a factor of 1.6 over the loads measured.
 */
export interface TankSpeed {
  cells: number[]
  /** Before the first step and after the last, s. */
  round: number
  /** The loads it was measured at, %. */
  measuredAt: [number, number]
  steps: Record<'DIC' | 'cartesianMG', Record<'cold' | 'heat', number[]>>
}

export const TANK_SPEED: TankSpeed = {"cells":[2000,48778,393588],"round":1.7,"measuredAt":[67,92],"steps":{"DIC":{"cold":[27.1,54.2,111],"heat":[28.3,52.1,99.2]},"cartesianMG":{"cold":[15.3,18.3,26.1],"heat":[21.2,21.2,32.4]}}}

/** Of the range that is told: other programs that take four fifths of the card's time. */
export const TANK_BUSY = 0.8

/** The busiest card that the times were measured on: beyond it a time is told as "or more". */
export const TANK_MAX_LOAD = 0.92

/**
 * The map of many conditions, 8 side by side (ultrafast-mode/README.md and THEORY.md 19.1): rows of 10 s an hour in a box on
 * a quiet card, and at 48 x 32 x 32 cells beside other work that took 95 % of it. A tank that is not a box was measured on
 * that busy card alone, 670 an hour against 2,682. Before its first step a row takes `start` s.
 */
export const TANK_MAP_SPEED = { cells: [6144, 49152, 102400], anHour: [11400, 6300, 6300], start: 0.06, busyLoad: 0.95, busyTimes: 6338 / 2682, notABox: 2682 / 670 }

/** One row of a map, s. */
export function tankMapRowTime(cells: number, endTime: number, notABox: boolean, load = 0): number {
  const { cells: n, anHour, start, busyLoad, busyTimes, notABox: times } = TANK_MAP_SPEED
  const last = n.length - 1
  const i = n.findIndex((v) => cells < v)
  const at = (k: number) => 3600 / anHour[k] - start
  const ten = i === 0 ? at(0) : i < 0 ? (at(last) * cells) / n[last] : at(i - 1) * (at(i) / at(i - 1)) ** (Math.log(cells / n[i - 1]) / Math.log(n[i] / n[i - 1]))
  return (start + (ten * endTime) / 10) * (notABox ? times : 1) * (1 + ((busyTimes - 1) * Math.min(load, 1)) / busyLoad)
}

/** A step, s, on a card of which other programs take the share `load`. Between two sizes a power of the cells; beyond the largest by their number. */
export function tankStepTime(cells: number, heat: boolean, preconditioner: string, load = 0): number {
  const n = TANK_SPEED.cells
  const at = TANK_SPEED.steps[preconditioner === 'cartesianMG' ? 'cartesianMG' : 'DIC'][heat ? 'heat' : 'cold']
  const last = n.length - 1
  const i = n.findIndex((v) => cells < v)
  const ms = i === 0 ? at[0] : i < 0 ? (at[last] * cells) / n[last] : at[i - 1] * (at[i] / at[i - 1]) ** (Math.log(cells / n[i - 1]) / Math.log(n[i] / n[i - 1]))
  return ms / 1000 / (1 - Math.min(load, TANK_MAX_LOAD))
}

/**
 * ofgpu-ultrafast. `box` and `round` (a tank that is no box, or has baffles) are [a step, s; more for each cell, s] with nothing
 * else on the card, from ultrafast-mode/THEORY.md 17 (2026-12-25: 409,600 and 3,276,800 cells); `busyTimes` is how much longer a
 * step takes while other programs use 99 % of it, from the runs of 2026-12-26 in tankSpeed.test.ts, which also gave
 * `moreSteps`: steps taken over steps guessed. `round_s` is all that is no step, the studio's own part with it, s.
 */
export const TANK_FAST_SPEED = { box: [3e-4, 4.1e-9], round: [1.2e-3, 4.9e-9], busyTimes: { box: 5, round: 8 }, moreSteps: 1.4, round_s: { quiet: 1, busy: 4 } } as const

/** A run whose surface breaks took up to so many times the steps of one that does not, on the same cells to the same second. */
export const TANK_BREAKING = 5

/** From the click to the result, s, for `steps` steps. */
export function tankFastTime(cells: number, steps: number, notABox: boolean, load = 0): number {
  const kind = notABox ? 'round' : 'box'
  const { [kind]: [a, b], busyTimes, round_s } = TANK_FAST_SPEED
  const share = Math.min(load, 1)
  return round_s.quiet + (round_s.busy - round_s.quiet) * share + steps * (a + b * cells) * (1 + (busyTimes[kind] - 1) * share)
}
