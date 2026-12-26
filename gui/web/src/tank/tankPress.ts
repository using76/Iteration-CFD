// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Taking back a press that offered a value (GUI-12): the form as it was, for as long as nothing else was changed since.
import type { TankForm } from '@cfd/shared'

export interface TankPress {
  before: TankForm
  /** The form the press left, as text: a save hands back an equal one that is another object. */
  after: string
}
const MOST = 20

export const pressed = (all: readonly TankPress[], before: TankForm, after: TankForm): TankPress[] => [...(takeBack(all, before) ? all : []), { before, after: JSON.stringify(after) }].slice(-MOST)

/** The form before the last press and the presses before that one; null once something else was changed. */
export function takeBack(all: readonly TankPress[], now: TankForm): { form: TankForm; rest: TankPress[] } | null {
  const last = all.at(-1)
  return last && last.after === JSON.stringify(now) ? { form: last.before, rest: all.slice(0, -1) } : null
}
