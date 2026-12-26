// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Which ofgpu-ultrafast made a result, and which one is here now (GUI-15). The program names itself on the first line of its
// -check, which starts no GPU and takes about 0.1 s: it is asked once for each build. The number is kept nowhere in the studio.
import fs from 'node:fs'
import fsp from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { newTankCase, newTankForm, tankNumerics } from '@cfd/shared'
import { runFastProgram } from './tank.js'

const kept = new Map<string, Promise<number | null>>()

async function ask(exe: string): Promise<{ sure: boolean; numerics: number | null }> {
  const at = await fsp.mkdtemp(path.join(os.tmpdir(), 'tank-program-'))
  try {
    const file = path.join(at, 'tank.jsonc')
    await fsp.writeFile(file, newTankCase(newTankForm()), 'utf8')
    const said = await runFastProgram(exe, [file, '-check'], at)
    return { sure: said.ok, numerics: tankNumerics(said.lines.find((l) => l.startsWith('program: '))) }
  } finally {
    await fsp.rm(at, { recursive: true, force: true })
  }
}

/** The number of the numerics of the program at `exe`; null without one, and from one that does not say it yet. */
export function presentNumerics(exe: string | null): Promise<number | null> {
  const built = exe ? fs.statSync(exe, { throwIfNoEntry: false })?.mtimeMs : undefined
  if (!exe || built === undefined) return Promise.resolve(null)
  const key = `${exe} ${built}`
  const had = kept.get(key)
  if (had) return had
  // An answer that did not come, as on a full machine, is asked for again.
  const now = ask(exe).then((a) => (a.sure || kept.delete(key), a.numerics), () => (kept.delete(key), null))
  kept.set(key, now)
  return now
}

/** The number in the program.json beside a run's history. One that is older than the run `since`, ms, is not this run's. */
export async function numericsOf(dir: string, since: number | null): Promise<number | null> {
  const file = path.join(dir, 'program.json')
  const s = await fsp.stat(file).catch(() => null)
  if (!s || (since !== null && s.mtimeMs < since - 2000)) return null
  try {
    const { numerics } = JSON.parse(await fsp.readFile(file, 'utf8')) as { numerics?: unknown }
    return typeof numerics === 'number' ? numerics : null
  } catch {
    return null
  }
}
