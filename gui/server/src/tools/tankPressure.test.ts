// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-09: what case_validate says of cartesianMG, against ofgpu-vof itself where a build of SPD-01 is there; the tools and
// the bytes of older cases.
import { spawnSync } from 'node:child_process'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { newTankCase, newTankForm, withTankPreconditioner, withTankPressure, type TankCaseReply, type TankForm, type TankSaveReply } from '@cfd/shared'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { parseJsonc } from '../formats/casejsonc.js'
import { getCaseSchema } from '../registry/schema.js'
import { findBinary } from '../runs/dispatch.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { setSchemaValidator, validateCaseText } from './case.js'
import type { ToolContext } from './context.js'
import { runTool } from './index.js'
import { tankSet } from './tank.js'

const EXE = findBinary({ binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }, 'ofgpu-vof', 'double')
type T = Record<string, unknown>
type Doc = T & { vof: T; mesh: T; patches: T[]; numerics: { solvers: T[] } }

let ws: TempWorkspace
let ctx: ToolContext
let knows = false
const run = async (text: string): Promise<string | null> => {
  const file = path.join(ws.root, 'cases', 'run.jsonc')
  await fsp.writeFile(file, text)
  const p = spawnSync(EXE!, [file, '-endTime', '1e-6', '-noWrite'], { encoding: 'utf8' })
  return p.status === 0 ? null : p.stderr
}
const tank = (over: Partial<TankForm> = {}): TankForm => withTankPressure(null, { ...newTankForm(), evaporation: null, loads: null, motion: null, cells: [16, 8, 8], ...over })
const made = (f: (d: Doc) => void, form = tank()): string => {
  const d = parseJsonc(newTankCase(form)).json as Doc
  f(d)
  return JSON.stringify(d)
}
beforeAll(async () => {
  ws = await makeWorkspace()
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  setSchemaValidator((json) => schema.validate(json))
  ctx = { config: { ...ws.config, demo: false, binDir: null }, hub: fakeHub(), runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', locale: 'en' } } as unknown as ToolContext
  knows = EXE !== null && (await run(made(() => undefined))) === null
}, 60_000)
afterAll(() => ws.cleanup())

const solver = (over: T, i = 0) => (d: Doc) => void Object.assign(d.numerics.solvers[i], over)
/** name, the change, where it is refused (null: taken). */
const ROWS: Array<[string, (d: Doc) => void, string | null]> = [
  ['a box', () => undefined, null],
  ['a graded box', (d) => void (d.mesh.grading = { x: { expansion: 4 } }), null],
  ['a box with a window', (d) => void (d.mesh.regions = [{ name: 'win', on: 'xmax', shape: { kind: 'box', min: [1.9, 0.2, 0.2], max: [2.1, 0.6, 0.6] } }]), null],
  ['a cyclic pair', (d) => void (d.mesh.cyclic = [{ a: 'foreWall', b: 'aftWall', transform: 'translate' }]), '/numerics/solvers/0/preconditioner'],
  ['another solver', solver({ solver: 'PBiCGStab' }), '/numerics/solvers/0/solver'],
  ['GAMG as the solver', solver({ solver: 'GAMG' }), '/numerics/solvers/0/solver'],
  ['the velocity', solver({ preconditioner: 'cartesianMG' }, 1), '/numerics/solvers/1/preconditioner'],
  ['all fields', (d) => void (d.numerics.solvers = [{ ...d.numerics.solvers[0], match: '.*' }]), '/numerics/solvers/0/preconditioner'],
]

describe('case_validate', () => {
  it('refuses cartesianMG where ofgpu-vof does, in its words, and takes it where it does', async () => {
    for (const [name, f, at] of ROWS) {
      const text = made(f)
      const { errors } = await validateCaseText(text, 'cases/x.jsonc', ws.root)
      expect([name, errors.map((e) => e.pointer)]).toEqual([name, at ? [at] : []])
      if (!knows) continue
      const said = await run(text)
      expect([name, said !== null]).toEqual([name, at !== null])
      if (at) expect([name, said!.replace(/\s+/g, ' ')]).toEqual([name, expect.stringContaining(errors[0].message)])
    }
  }, 120_000)

  it('of every shape the form can make: a box runs with it, the others do not state it', async () => {
    const plate = { normal: 'across' as const, at: 0, min: null, max: [9, 9, 0.4] as [number, number, number], holes: [] }
    for (const [name, form, fits] of [
      ['box', {}, true], ['closed', { top: 'closed' }, true], ['slice', { flat: true, size: [0.05, 1, 1], cells: [1, 16, 16] }, true],
      ['plate', { baffles: [plate] }, false], ['cylinder', { shape: 'cylinder', radius: 0.5, length: 1, headDepth: 0 }, false], ['ball', { shape: 'sphere', radius: 0.5, cells: [16, 16, 16] }, false],
    ] as Array<[string, Partial<TankForm>, boolean]>) {
      const text = made(() => undefined, tank(form))
      expect([name, /cartesianMG/.test(text)]).toEqual([name, fits])
      expect([name, (await validateCaseText(text, 'cases/x.jsonc', ws.root)).errors]).toEqual([name, []])
      if (knows && fits) expect([name, await run(text)]).toEqual([name, null])
      // Written by hand into a shape it does not fit: told, though the fast program runs the tank all the same.
      if (!fits) expect([name, (await validateCaseText(made(solver({ preconditioner: 'cartesianMG' }), tank(form)), 'cases/x.jsonc', ws.root)).warnings.some((w) => /full box of cells/.test(w.message))]).toEqual([name, true])
    }
  }, 120_000)

  it('a case of another program is told that the word is ofgpu-vof\'s', async () => {
    const text = await fsp.readFile(path.join(REPO_ROOT, 'cases', 'plume.jsonc'), 'utf8')
    const { errors } = await validateCaseText(text.replace(/"preconditioner":\s*"[^"]*"/, '"preconditioner": "cartesianMG"'), 'cases/x.jsonc', ws.root)
    expect(errors.map((e) => e.message)).toEqual([expect.stringMatching(/p_rgh of ofgpu-vof only/)])
  })
})

describe('the tank tools', () => {
  const p = 'cases/s.jsonc'
  const set = async (over: T) => runTool('tank_set', { ...Object.fromEntries(Object.keys(tankSet.schema.shape).map((k) => [k, null])), path: p, create: false, ...over }, ctx)
  const word = async () => ((parseJsonc(await fsp.readFile(path.join(ws.root, p), 'utf8')).json as Doc).numerics.solvers[0].preconditioner)

  it('tank_set makes a box with cartesianMG, takes it out with a plate and puts it back, and does as it is told', async () => {
    expect([(await set({ create: true })).ok, await word()]).toEqual([true, 'cartesianMG'])
    expect([((await set({ shape: 'sphere', radius_m: 0.5 })).data as TankSaveReply).edited.includes('/numerics/solvers/0/preconditioner'), await word()]).toEqual([true, 'DIC'])
    expect((await set({ pressureSolver: 'cartesianMG' })).error?.message).toMatch(/full box of cells/)
    expect([(await set({ shape: 'box', size_m: [2, 1, 1] })).ok, await word()]).toEqual([true, 'cartesianMG'])
    expect([((await set({ pressureSolver: 'DIC' })).data as TankSaveReply).edited, await word()]).toEqual([['/numerics/solvers/0/preconditioner'], 'DIC'])
    // It stays so, and tank_read offers the other.
    expect([((await set({ endTime_s: 3 })).data as TankSaveReply).edited, await word()]).toEqual([['/run/endTime'], 'DIC'])
    expect(((await runTool('tank_read', { path: p }, ctx)).data as TankCaseReply).notes.map((n) => n.code)).toContain('pressureFaster')
  })

  it('an older case keeps every byte when it is opened and saved, and one word changes when asked', async () => {
    const old = await fsp.readFile(path.join(REPO_ROOT, 'cases', 'sloshingTank.jsonc'), 'utf8')
    await fsp.writeFile(path.join(ws.root, p), old)
    expect(((await set({})).data as TankSaveReply).edited).toEqual([])
    expect(await fsp.readFile(path.join(ws.root, p), 'utf8')).toBe(old)
    await set({ pressureSolver: 'cartesianMG' })
    expect(await fsp.readFile(path.join(ws.root, p), 'utf8')).toBe(old.replace('"DIC"', '"cartesianMG"'))
  })
})

it('withTankPreconditioner of a form without an entry of its own changes nothing', () => {
  const f = { ...tank(), pressureSolver: null }
  expect(withTankPreconditioner(f, 'DIC')).toBe(f)
})
