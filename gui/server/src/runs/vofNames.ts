// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Whether an ofgpu-vof reads a fluid's name (GUI-21, SPEC-LIT 20.20). The program has no option that tells it, so it is given a
// case of a fluid that nobody knows: one that reads the key refuses the name, an older one the key. It says so while it reads
// the file, before it starts a GPU, in some hundredths of a second, and is asked once for each build.
import { execFile } from 'node:child_process'
import fs from 'node:fs'
import fsp from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { scrubbedEnv } from '../env.js'

const kept = new Map<string, Promise<boolean | null>>()

async function ask(exe: string): Promise<boolean | null> {
  const at = await fsp.mkdtemp(path.join(os.tmpdir(), 'vof-names-'))
  try {
    const file = path.join(at, 'name.jsonc')
    await fsp.writeFile(file, '{ "vof": { "fluid": "?", "pressure": 1 } }', 'utf8')
    const said = await new Promise<string>((resolve) => {
      execFile(exe, [file, '-noWrite'], { cwd: at, timeout: 20_000, windowsHide: true, env: scrubbedEnv(process.env) }, (_err, stdout, stderr) => resolve(`${stdout}\n${stderr}`))
    })
    return /is not a fluid known here/.test(said) ? true : /unknown field `fluid`/.test(said) ? false : null
  } finally {
    await fsp.rm(at, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
  }
}

/** null: there is no program, or its answer is neither of the two; what it says of the case itself then stands. */
export function vofReadsNames(exe: string | null, asked = ask): Promise<boolean | null> {
  const built = exe ? fs.statSync(exe, { throwIfNoEntry: false }) : undefined
  if (!exe || !built) return Promise.resolve(null)
  // A program built anew in the same place is another one (docs/17 C589).
  const key = `${exe} ${built.size} ${built.mtimeMs}`
  const had = kept.get(key)
  if (had) return had
  const answer = asked(exe).catch(() => null)
  kept.set(key, answer)
  // None now may be one later: a machine that was too busy.
  void answer.then((a) => a ?? kept.delete(key))
  return answer
}
