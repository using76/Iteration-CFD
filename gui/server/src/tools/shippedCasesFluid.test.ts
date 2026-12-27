// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-17: every case file that the repository ships, those of the fast program too, goes through case_validate with the fluid
// table connected (shippedCases.test.ts has cases/ alone, without the table, and the drivers suggested). A new file is
// in it as soon as it is there. Where no ofgpu-ultrafast is built the table's answers are those of shippedFluids.json, which
// the test holds against the program where there is one; `UPDATE_FLUIDS=1` writes them anew.
import type { ChildProcess, ExecFileException } from 'node:child_process'
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { tankFluidClaim } from '@cfd/shared'
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'
import { parseJsonc } from '../formats/casejsonc.js'
import { getCaseSchema } from '../registry/schema.js'
import { findBinary } from '../runs/dispatch.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { setSchemaValidator, validateCaseText } from './case.js'
import { setTankFluidProgram } from './tankFluid.js'

const RECORD = path.join(import.meta.dirname, 'fixtures', 'shippedFluids.json')
const EXE = findBinary({ binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }, 'ofgpu-ultrafast', 'single')
const recorded = () => JSON.parse(fs.readFileSync(RECORD, 'utf8')) as Record<string, unknown>
/** `ofgpu-ultrafast fluid ...`; throws where the program is older than the command. */
const program = (...args: string[]) => JSON.parse(execFileSync(EXE!, ['fluid', ...args], { encoding: 'utf8' })) as unknown
const knows = (() => {
  try {
    return EXE !== null && Array.isArray(program())
  } catch {
    return false
  }
})()

const { replay } = vi.hoisted(() => ({ replay: { on: false, missing: [] as string[], answer: (_: string): unknown => undefined } }))
vi.mock('node:child_process', async (load) => {
  const real = await load<typeof import('node:child_process')>()
  type Done = (err: ExecFileException | null, stdout: string, stderr: string) => void
  const execFile = (exe: string, args: string[], opts: object, done: Done): ChildProcess | undefined => {
    if (!replay.on) return real.execFile(exe, args, opts, done as never)
    const asked = args.join(' ')
    const said = replay.answer(asked)
    if (said === undefined) replay.missing.push(asked)
    return void queueMicrotask(() => (said === undefined ? done(new Error(`not recorded: ${asked}`), '', '') : done(null, JSON.stringify(said), '')))
  }
  return { ...real, execFile }
})

/** The files that are in the repository or would be with the next commit: what a run left beside a case is neither. */
const FILES = execFileSync('git', ['ls-files', '-co', '--exclude-standard', '--', 'cases/*.jsonc', 'ultrafast-mode/cases/*.jsonc', 'ultrafast-mode/experiments/*.jsonc'], { cwd: REPO_ROOT, encoding: 'utf8' })
  .split('\n').filter((f) => f !== '' && fs.existsSync(path.join(REPO_ROOT, f))).sort()
/** What the check refuses, and rightly. */
const REFUSED: Record<string, { why: string; says: RegExp }> = {
  'cases/dust/rembeVented.jsonc': { why: 'its polyMesh is generated and is not in the repository', says: /mesh|polyMesh/i },
  'cases/turekHron/cfd1.jsonc': { why: 'a skeleton of the benchmark, without mesh, physics and patches', says: /required property/ },
  'cases/turekHron/fsi1.jsonc': { why: 'a skeleton of the benchmark, without mesh, physics and patches', says: /required property/ },
}
const textOf = (file: string) => fs.readFileSync(path.join(REPO_ROOT, file), 'utf8')
/** What the cases ask of the table: the list of the fluids, and each fluid at its pressure. */
const asks = [...new Set(['fluid', ...FILES.flatMap((f) => {
  const { json, errors } = parseJsonc(textOf(f))
  const q = errors.length ? null : tankFluidClaim(textOf(f), json)
  return q ? [`fluid ${q.name} ${q.pressure}`] : []
})])]

beforeAll(() => {
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  setSchemaValidator((json) => schema.validate(json))
  if (knows && process.env.UPDATE_FLUIDS) fs.writeFileSync(RECORD, `${JSON.stringify(Object.fromEntries(asks.map((a) => [a, program(...a.split(' ').slice(1))])), null, 1)}\n`)
  const answers = recorded()
  replay.answer = (asked) => answers[asked]
})
afterAll(() => {
  setTankFluidProgram(() => null)
  setSchemaValidator(null)
})

describe('every shipped case', () => {
  it('has the fluids it names in the record', () => {
    const answers = recorded()
    expect(asks.filter((a) => answers[a] === undefined), 'not recorded: run this test with UPDATE_FLUIDS=1 and OFGPU_BIN_DIR').toEqual([])
    if (!knows) return
    // Another build may differ in the last digits.
    const digits = (v: unknown): unknown => JSON.parse(JSON.stringify(v), (_, x: unknown) => (typeof x === 'number' ? Number(x.toPrecision(5)) : x))
    for (const a of asks) expect(digits(program(...a.split(' ').slice(1))), a).toEqual(digits(answers[a]))
  })
  it.each([['the record', true], ['the program', false]] as const)('passes the check with the table from %s, but for the files named here', async (_, on) => {
    if (!on && !knows) return
    replay.on = on
    replay.missing = []
    // For the record any file that exists: it is never started.
    setTankFluidProgram(() => (on ? process.execPath : EXE))
    const wrong: string[] = []
    const refused = new Set<string>()
    for (const f of FILES) {
      const { errors, warnings } = await validateCaseText(textOf(f), f, REPO_ROOT)
      if (warnings.some((w) => /^not checked/.test(w.message))) wrong.push(`${f}: ${warnings.find((w) => /^not checked/.test(w.message))!.message}`)
      if (!errors.length) continue
      const known = REFUSED[f]
      if (known && errors.some((e) => known.says.test(e.message))) refused.add(f)
      else wrong.push(`${f}: ${errors.slice(0, 2).map((e) => `${e.pointer}: ${e.message}`).join(' | ')}`)
    }
    replay.on = false
    expect(replay.missing).toEqual([])
    expect(wrong, wrong.join('\n')).toEqual([])
    expect([...refused].sort()).toEqual(Object.keys(REFUSED))
    expect(FILES.length).toBeGreaterThanOrEqual(67)
  }, 120_000)
})
