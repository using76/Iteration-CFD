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

/** A step, s, on a card of which other programs take the share `load`. Between two sizes a power of the cells; beyond the largest by their number. */
export function tankStepTime(cells: number, heat: boolean, preconditioner: string, load = 0): number {
  const n = TANK_SPEED.cells
  const at = TANK_SPEED.steps[preconditioner === 'cartesianMG' ? 'cartesianMG' : 'DIC'][heat ? 'heat' : 'cold']
  const last = n.length - 1
  const i = n.findIndex((v) => cells < v)
  const ms = i === 0 ? at[0] : i < 0 ? (at[last] * cells) / n[last] : at[i - 1] * (at[i] / at[i - 1]) ** (Math.log(cells / n[i - 1]) / Math.log(n[i] / n[i - 1]))
  return ms / 1000 / (1 - load)
}
