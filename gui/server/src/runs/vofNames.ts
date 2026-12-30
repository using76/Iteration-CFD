// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Whether an ofgpu-vof reads a fluid's name (GUI-21, SPEC-LIT 20.20), has the option -graph (GUI-23, 81.16) and runs a closed tank
// and buoyancy (GUI-24, 20.21). The program has no option that tells it, so it is given, with -graph, a case of a fluid by name in
// a closed tank with a key that nobody knows. It refuses the first key that it does not know: the last where it has all, and before
// the file the option. It says so before it starts a GPU, in some hundredths of a second, and is asked once for each build.
import { execFile } from 'node:child_process'
import fs from 'node:fs'
import fsp from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { scrubbedEnv } from '../env.js'

/** null: there is no program, or its answer is none of these. `gas`: vof.gasSpace and vof.buoyancy, which came together. */
export interface VofKnows { names: boolean | null; graph: boolean | null; gas: boolean | null }
const NOTHING: VofKnows = { names: null, graph: null, gas: null }
const kept = new Map<string, Promise<VofKnows>>()

async function tell(exe: string, args: string[]): Promise<string> {
  const at = await fsp.mkdtemp(path.join(os.tmpdir(), 'vof-names-'))
  try {
    const file = path.join(at, 'name.jsonc')
    await fsp.writeFile(file, '{ "vof": { "fluid": "nitrogen", "pressure": 101325, "gasSpace": { "?": 1 } } }', 'utf8')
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
  const refused = /unknown field `(fluid|gasSpace|\?)`/.exec(said)?.[1]
  return refused ? { names: refused !== 'fluid', graph: !old, gas: refused === '?' } : { ...NOTHING, graph: old ? false : null }
}

export function vofKnows(exe: string | null, told = tell): Promise<VofKnows> {
  const built = exe ? fs.statSync(exe, { throwIfNoEntry: false }) : undefined
  if (!exe || !built) return Promise.resolve(NOTHING)
  // A program built anew in the same place is another one (docs/17 C589).
  const key = `${exe} ${built.size} ${built.mtimeMs}`
  const had = kept.get(key)
  if (had) return had
  const answer = ask(exe, told).catch(() => NOTHING)
  kept.set(key, answer)
  // None now may be one later: a machine that was too busy.
  void answer.then((a) => a.names ?? kept.delete(key))
  return answer
}
