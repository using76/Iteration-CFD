// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Whether an ofgpu-vof reads a fluid's name (GUI-21, SPEC-LIT 20.20) and has the option -graph (GUI-23, 81.16). The program has
// no option that tells it, so it is given a case of a fluid that nobody knows, with -graph: one that reads the key refuses the
// name, an older one the key, and one without the option that, before it comes to the file. It says so before it starts a GPU,
// in some hundredths of a second, and is asked once for each build.
import { execFile } from 'node:child_process'
import fs from 'node:fs'
import fsp from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { scrubbedEnv } from '../env.js'

/** null: there is no program, or its answer is neither of the two. */
export interface VofKnows { names: boolean | null; graph: boolean | null }
const kept = new Map<string, Promise<VofKnows>>()

async function tell(exe: string, args: string[]): Promise<string> {
  const at = await fsp.mkdtemp(path.join(os.tmpdir(), 'vof-names-'))
  try {
    const file = path.join(at, 'name.jsonc')
    await fsp.writeFile(file, '{ "vof": { "fluid": "?", "pressure": 1 } }', 'utf8')
    return await new Promise<string>((resolve) => {
      execFile(exe, [file, ...args], { cwd: at, timeout: 20_000, windowsHide: true, env: scrubbedEnv(process.env) }, (_err, stdout, stderr) => resolve(`${stdout}\n${stderr}`))
    })
  } finally {
    await fsp.rm(at, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
  }
}

async function ask(exe: string, told: typeof tell): Promise<VofKnows> {
  const first = await told(exe, ['-noWrite', '-graph'])
  const old = /unknown option -graph/.test(first)
  const said = old ? await told(exe, ['-noWrite']) : first
  const names = /is not a fluid known here/.test(said) ? true : /unknown field `fluid`/.test(said) ? false : null
  return { names, graph: old ? false : names === null ? null : true }
}

export function vofKnows(exe: string | null, told = tell): Promise<VofKnows> {
  const built = exe ? fs.statSync(exe, { throwIfNoEntry: false }) : undefined
  if (!exe || !built) return Promise.resolve({ names: null, graph: null })
  // A program built anew in the same place is another one (docs/17 C589).
  const key = `${exe} ${built.size} ${built.mtimeMs}`
  const had = kept.get(key)
  if (had) return had
  const answer = ask(exe, told).catch(() => ({ names: null, graph: null }))
  kept.set(key, answer)
  // None now may be one later: a machine that was too busy.
  void answer.then((a) => a.names ?? kept.delete(key))
  return answer
}

/** null: what the program says of the case itself then stands. */
export const vofReadsNames = (exe: string | null, told = tell): Promise<boolean | null> => vofKnows(exe, told).then((k) => k.names)
