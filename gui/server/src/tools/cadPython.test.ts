// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Which way the CAD tools call Python (docs/17 C433). The interpreter asked is a fake: nothing of this computer's Python
// is asked or changed. The tool that then runs is a real process, node on a script that prints what it was given.
import fsp from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { silentLogger, type Logger } from '../log.js'
import { cadPythonEnv, forgetCadPython, runCadTool, runPyTool } from './pytool.js'
import type { SpawnCapture } from './shell.js'

const said: string[] = []
const log: Logger = { ...silentLogger, info: (m) => void said.push(m) }
const calls: string[] = []
const REASON = "ImportError: cannot import name 'DelimitedList' from 'pyparsing'"
/** An interpreter that has CadQuery always, only without the user's own folder, or never. */
const fake = (has: 'always' | 'withoutFolder' | 'never') => async (argv: string[], opts: { env?: NodeJS.ProcessEnv }): Promise<SpawnCapture> => {
  const alone = opts.env?.PYTHONNOUSERSITE === '1'
  calls.push(`${argv.slice(1).join(' ')}${alone ? ' alone' : ''}`)
  const ok = has === 'always' || (has === 'withoutFolder' && alone)
  return { exitCode: ok ? 0 : 1, signal: null, stdout: '', stderr: ok ? '' : REASON, timedOut: false, truncated: false }
}

let root: string
beforeEach(async () => {
  root = await fsp.mkdtemp(path.join(os.tmpdir(), 'cad-python-'))
  said.length = calls.length = 0
  forgetCadPython()
})
afterEach(async () => {
  forgetCadPython()
  await fsp.rm(root, { recursive: true, force: true })
})
const PLAIN = { PYTHONIOENCODING: 'utf-8' }

describe('the Python of the CAD tools', () => {
  it('works as it is: called as it always was, found out once, and nothing is said', async () => {
    const config = { python: 'python' }
    expect(await cadPythonEnv(config, log, fake('always'))).toEqual(PLAIN)
    expect(await cadPythonEnv(config, log, fake('always'))).toEqual(PLAIN)
    expect(calls).toEqual(['-c import cadquery'])
    expect(said).toEqual([])
  })

  it("works only without the user's own folder: called that way from then on, and the log says so in one line", async () => {
    const config = { python: 'python' }
    const both = await Promise.all([cadPythonEnv(config, log, fake('withoutFolder')), cadPythonEnv(config, log, fake('withoutFolder'))])
    expect(both).toEqual([{ ...PLAIN, PYTHONNOUSERSITE: '1' }, { ...PLAIN, PYTHONNOUSERSITE: '1' }])
    expect(await cadPythonEnv(config, log, fake('never'))).toEqual({ ...PLAIN, PYTHONNOUSERSITE: '1' })
    expect(calls).toEqual(['-c import cadquery', '-c import cadquery alone'])
    expect(said).toHaveLength(1)
    expect(said[0]).toMatch(/PYTHONNOUSERSITE=1/)
    expect(said[0]).toContain('DelimitedList')
  })

  it('works neither way: called as it always was, so the tool gives its own message with the reason, and it is asked again', async () => {
    const config = { python: 'python' }
    expect(await cadPythonEnv(config, log, fake('never'))).toEqual(PLAIN)
    expect(said).toEqual([])
    // CadQuery may be installed while the studio is up.
    expect(await cadPythonEnv(config, log, fake('always'))).toEqual(PLAIN)
    expect(calls).toHaveLength(3)
  })

  it('another interpreter is asked for itself', async () => {
    await cadPythonEnv({ python: 'a' }, log, fake('withoutFolder'))
    expect(await cadPythonEnv({ python: 'b' }, log, fake('always'))).toEqual(PLAIN)
  })

  it("the CAD tools take it and every other Python tool stays as it is", async () => {
    await fsp.writeFile(path.join(root, 'tool.cjs'), "console.log(String(process.env.PYTHONNOUSERSITE))")
    const ctx = { config: { python: process.execPath } as never, workspaceRoot: root, signal: new AbortController().signal }
    await cadPythonEnv(ctx.config, log, fake('withoutFolder'))
    const [cad, other] = [await runCadTool(ctx, 'tool.cjs', []), await runPyTool(ctx, 'tool.cjs', [])]
    expect(cad.ok && cad.run.stdout.trim()).toBe('1')
    expect(other.ok && other.run.stdout.trim()).toBe(process.env.PYTHONNOUSERSITE ?? 'undefined')
  })
})
