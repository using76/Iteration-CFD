// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The liquid's own periods in a tank with plates (GUI-17), as ofgpu-ultrafast works them out: asked on a case of the same
// shape, level and plates outside the workspace, so nothing need be saved. A fraction of a second, and no GPU.
import fsp from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { TANK_OWN_ARGS, tankOwnKey, tankOwnProbe, tankOwnSaid, tankOwnWith, type TankForm, type TankOwn } from '@cfd/shared'
import { runFastProgram } from './tank.js'

const answers = new Map<string, Promise<TankOwn | null>>()
const MOST = 200

export function tankOwn(form: TankForm, exe: string | null): Promise<TankOwn | null> {
  if (!exe || !form.baffles.length || form.level === null) return Promise.resolve(null)
  const key = `${exe} ${tankOwnKey(form)}`
  const had = answers.get(key)
  if (had) return had
  if (answers.size >= MOST) answers.clear()
  const answer = tankOwnWith(form, (plates) => period(form, plates, exe)).catch(() => null)
  answers.set(key, answer)
  // None now may be one later: another build of the program, or a machine that was too busy.
  void answer.then((a) => a ?? answers.delete(key))
  return answer
}

async function period(form: TankForm, plates: TankForm['baffles'], exe: string): Promise<number | null> {
  const at = await fsp.mkdtemp(path.join(os.tmpdir(), 'tank-own-'))
  try {
    const file = path.join(at, 'own.jsonc')
    // On wide cells a plate may lie on no face that the program takes: then on the tank's own.
    for (const fine of [false, true]) {
      await fsp.writeFile(file, tankOwnProbe(form, plates, fine), 'utf8')
      const T = tankOwnSaid((await runFastProgram(exe, ['map', file, ...TANK_OWN_ARGS], at)).lines)
      if (T !== null) return T
    }
    return null
  } finally {
    await fsp.rm(at, { recursive: true, force: true })
  }
}
