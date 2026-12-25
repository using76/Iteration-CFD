// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The tank tab's buttons as command lines, and how far such a run is.
import { tankNeedsFast, type RunInfo, type TankForm } from '@cfd/shared'

export type TankAction = 'fast' | 'accurate' | 'verify'
export const TANK_BINARIES: Record<TankAction, string> = { fast: 'ofgpu-ultrafast', accurate: 'ofgpu-vof', verify: 'ofgpu-ultrafast-verify' }

type Args = Array<{ flag: string; value: string | number | boolean | null }>

/** The command line of a button: pictures at `frames` equal steps of time, step lines often enough for the bar. The step has all its digits: a rounded one leaves a sliver before the end. */
export function tankRunArgs(action: TankAction, form: TankForm, frames: number, locale: 'ko' | 'en'): Args {
  const every = form.endTime / Math.max(1, frames)
  if (action === 'fast') return [...(frames > 0 ? [{ flag: '-write', value: every }] : []), { flag: '-reportEvery', value: 20 }]
  if (action === 'accurate') return [...(frames > 0 ? [{ flag: '-writeInterval', value: every }] : []), { flag: '-tankHistory', value: true }, { flag: '-reportEvery', value: 20 }]
  return [tankNeedsFast(form) ? { flag: '-fine', value: true } : { flag: '-with', value: 'ofgpu-vof' }, { flag: '-lang', value: locale }]
}

/** How far a run is, 0..1, and what is left of it, s; the check reports its long half itself. */
export function tankProgress(run: Pick<RunInfo, 'time' | 'endTime'>, elapsed: number, checkLine: string | null): { share: number | null; left: number | null } {
  const said = checkLine ? /accurate run:\s*([\d.]+) %/.exec(checkLine) : null
  if (said) {
    const share = Number(said[1]) / 100
    return { share, left: share > 0.01 ? (elapsed / share) * (1 - share) : null }
  }
  if (run.time === null || !run.endTime) return { share: null, left: null }
  const share = Math.min(run.time / run.endTime, 1)
  return { share, left: share > 0.02 ? (elapsed / share) * (1 - share) : null }
}
