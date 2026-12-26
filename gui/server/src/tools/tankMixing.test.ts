// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-16: vof.phaseChange.mixing in case_validate, the tank tools and the run manager, held against ofgpu-ultrafast itself
// (`-check`) where it is built; and a case of the fast program alone without vof.sigma.
import { spawnSync } from 'node:child_process'
import fsp from 'node:fs/promises'
import path from 'node:path'
import type { TankCaseReply, TankSaveReply } from '@cfd/shared'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { parseJsonc } from '../formats/casejsonc.js'
import { getCaseSchema } from '../registry/schema.js'
import { findBinary } from '../runs/dispatch.js'
import { createRunManager } from '../runs/manager.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { setSchemaValidator, validateCaseText } from './case.js'
import type { ToolContext } from './context.js'
import { runTool } from './index.js'
import { tankSet } from './tank.js'
import { setTankFluidProgram } from './tankFluid.js'

const EXE = findBinary({ binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }, 'ofgpu-ultrafast', 'single')
type T = Record<string, unknown>
type Doc = T & { vof: T & { phaseChange: T; phases: T[] }; physics: T }
let ws: TempWorkspace
let ctx: ToolContext
let base: Doc
let knows = false
const tool = async (over: T) => runTool('tank_set', { ...Object.fromEntries(Object.keys(tankSet.schema.shape).map((k) => [k, null])), ...over }, ctx)
const file = (p: string) => path.join(ws.root, p)
const made = (f: (d: Doc) => void): string => {
  const d = structuredClone(base)
  f(d)
  return JSON.stringify(d)
}
const says = async (text: string): Promise<string | null> => {
  await fsp.writeFile(file('cases/said.jsonc'), text)
  const r = spawnSync(EXE!, [file('cases/said.jsonc'), '-check'], { encoding: 'utf8' })
  return r.status === 0 ? null : r.stderr.trim().replace(/^ofgpu-ultrafast: /, '')
}
beforeAll(async () => {
  ws = await makeWorkspace()
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  setSchemaValidator((json) => schema.validate(json))
  setTankFluidProgram(() => EXE)
  ctx = { config: { ...ws.config, demo: false, binDir: EXE ? path.dirname(EXE) : null }, hub: fakeHub(), runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', overrides: {}, locale: 'en' } } as unknown as ToolContext
  await tool({ path: 'cases/m.jsonc', create: true, fluid: 'LN2', evaporation: true })
  base = parseJsonc(await fsp.readFile(file('cases/m.jsonc'), 'utf8')).json as Doc
  delete base.vof.loads
  // A program from before UF-14 refuses the key.
  knows = !!EXE && (await says(made((d) => (d.vof.phaseChange.mixing = 'waves')))) === null
})
afterAll(async () => {
  setTankFluidProgram(() => null)
  await ws.cleanup()
})

const put = (q: T, more?: (d: Doc) => void) => (d: Doc) => {
  Object.assign(d.vof.phaseChange, q)
  more?.(d)
}
const ROWS: Array<[string, (d: Doc) => void]> = [
  ['waves', put({ mixing: 'waves' })], ['none', put({ mixing: 'none' })], ['another word', put({ mixing: 'swell' })], ['true', put({ mixing: true })], ['a number', put({ mixing: 1.5 })], ['null', put({ mixing: null })],
  ['beside renewal none', put({ mixing: 'waves', renewal: 'none' })], ['beside renewal breaking', put({ mixing: 'waves', renewal: 'breaking' })], ['none beside renewal none', put({ mixing: 'none', renewal: 'none' })],
  ['no gravity', put({ mixing: 'waves' }, (d) => (d.physics.gravity = [0, 0, 0]))], ['no viscosity', put({ mixing: 'waves' }, (d) => (d.vof.phases[0].mu = 0))], ['none, no gravity', put({ mixing: 'none' }, (d) => (d.physics.gravity = [0, 0, 0]))],
  ['nu', put({ mixing: 'waves' }, (d) => { delete d.vof.phases[0].mu; d.vof.phases[0].nu = 2e-7 })], ['nu 0', put({ mixing: 'waves' }, (d) => { delete d.vof.phases[0].mu; d.vof.phases[0].nu = 0 })],
  ['layer none', put({ mixing: 'waves', layer: 'none' })], ['strain resolved', put({ mixing: 'waves', layer: 'age', strain: 'resolved' })],
]

describe('case_validate', () => {
  it('takes and refuses what ofgpu-ultrafast does of mixing, in its words', async (test) => {
    if (!knows) return test.skip()
    const missed: string[] = []
    for (const [name, f] of ROWS) {
      const text = made(f)
      const said = await says(text)
      const mine = (await validateCaseText(text, 'cases/x.jsonc', ws.root)).errors
      if ((said === null) !== (mine.length === 0)) missed.push(`${name}: program ${said}; mine ${JSON.stringify(mine)}`)
      else if (said?.startsWith('vof.phaseChange.mixing: ') && !mine.some((e) => e.pointer === '/vof/phaseChange/mixing' && said.endsWith(`: ${e.message}`))) missed.push(`${name}: program ${said}; mine ${JSON.stringify(mine)}`)
    }
    expect(missed).toEqual([])
  }, 60_000)

  it('says who reads the key, whatever it holds, and does not send the case to ofgpu-vof', async () => {
    for (const mixing of ['waves', 'none']) {
      const r = await validateCaseText(made(put({ mixing })), 'cases/x.jsonc', ws.root)
      expect(r.errors).toEqual([])
      expect(r.warnings.find((w) => w.pointer === '/vof/phaseChange/mixing')?.message).toMatch(/only ofgpu-ultrafast reads this key.*verify/)
      expect(r.suggestedDrivers).toEqual(['ofgpu-ultrafast'])
    }
    expect((await validateCaseText(made(put({ model: 'Lee', mixing: 'waves' })), 'cases/x.jsonc', ws.root)).errors).not.toEqual([])
  })

  // C547: the twelve cases of a published experiment state no surface tension.
  it('a case of the fast program alone may leave vof.sigma out; one that ofgpu-vof runs may not', async () => {
    const shipped = 'ultrafast-mode/experiments/cylinder_1.2_50.jsonc'
    const text = await fsp.readFile(path.join(REPO_ROOT, shipped), 'utf8')
    expect((await validateCaseText(text, shipped, REPO_ROOT)).errors).toEqual([])
    expect((await validateCaseText(made((d) => delete d.vof.sigma), 'cases/x.jsonc', ws.root)).errors.map((e) => e.pointer)).toContain('/vof/sigma')
    expect((await validateCaseText(made(put({ mixing: 'waves' }, (d) => (d.vof.sigma = -1))), 'cases/x.jsonc', ws.root)).errors.map((e) => e.pointer)).toContain('/vof/sigma')
  })
})

describe('the tank tools', () => {
  it('tank_set switches it on when asked and never by itself; the program takes the file', async () => {
    const at = async () => (parseJsonc(await fsp.readFile(file('cases/s.jsonc'), 'utf8')).json as Doc).vof.phaseChange.mixing
    const first = (await tool({ path: 'cases/s.jsonc', create: true, fluid: 'LN2', evaporation: true })).data as TankSaveReply
    expect([await at(), first.summary]).toMatchObject([undefined, { waveMixing: { computed: false, cannotBecause: null } }])
    const on = (await tool({ path: 'cases/s.jsonc', create: false, waveMixing: true })).data as TankSaveReply
    expect([await at(), on.schemaErrors, on.notes.some((n) => n.code === 'mixing')]).toEqual(['waves', [], true])
    if (knows) expect(on.check.ok).toBe(true)
    expect(((await runTool('tank_read', { path: 'cases/s.jsonc' }, ctx)).data as TankCaseReply).form?.evaporation?.mixing).toBe(true)
    await tool({ path: 'cases/s.jsonc', create: false, endTime_s: 3 })
    expect(await at()).toBe('waves')
    await tool({ path: 'cases/s.jsonc', create: false, waveMixing: false })
    expect(await at()).toBeUndefined()
    expect((await tool({ path: 'cases/w.jsonc', create: true, fluid: 'water', waveMixing: true })).error?.message).toMatch(/no evaporation/)
  }, 60_000)

  it('ofgpu-vof is not started on it, and is told where the check takes the key out', async () => {
    await fsp.writeFile(file('cases/v.jsonc'), made(put({ mixing: 'waves' })))
    const runs = await createRunManager({ config: ws.config })
    try {
      const start = (binary: string, args: Array<{ flag: string; value: string | true }>) => runs.start({ binary, casePath: 'cases/v.jsonc', positionals: [], args, label: null })
      await expect(start('ofgpu-vof', [])).rejects.toThrow(/vof\.phaseChange\.mixing.*ofgpu-ultrafast-verify.*-with ofgpu-vof/)
      const check = await start('ofgpu-ultrafast-verify', [{ flag: '-with', value: 'ofgpu-vof' }]).then(() => null, (e: Error) => e.message)
      expect(check ?? '').not.toMatch(/mixing/)
    } finally {
      await runs.shutdown()
    }
  })
})
