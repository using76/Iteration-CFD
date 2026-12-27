// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The tank tab's buttons as command lines.
import { tankNeedsFast, type RunPrecision, type TankCaseReply, type TankForm } from '@cfd/shared'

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

/** "Accurate" with each step as one graph where the server says that its program takes this case so (GUI-23): the same numbers, sooner. The case may have changed since a run that is started again. */
export const tankRunGraph = (action: TankAction, args: Args, reply: Pick<TankCaseReply, 'accurateGraph'> | null): Args => (action === 'accurate' ? [...args.filter((a) => a.flag !== '-graph'), ...(reply?.accurateGraph ? [{ flag: '-graph', value: true }] : [])] : args)

/** The build a button asks for: "Accurate" runs the ofgpu-vof the page was told of. The other two have one build. */
export const tankRunBuild = (action: TankAction, reply: Pick<TankCaseReply, 'accuratePrecision'> | null): { precision?: RunPrecision } => (action === 'accurate' && reply ? { precision: reply.accuratePrecision } : {})
