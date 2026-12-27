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
})

/** GUI-20: the same of the programs whose pressure is `p`; a build before SPD-03 refuses the word there. */
describe('case_validate of ofgpu-lowmach and ofgpu-buoyant, against the programs', () => {
  const exeOf = (name: string) => findBinary({ binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }, name, 'double')
  const [LOWMACH, BUOYANT, MESHER] = ['ofgpu-lowmach', 'ofgpu-buoyant', 'ofgpu-generate-mesh'].map(exeOf)
  /** Null where the program takes it; its lines on the levels are handed over too. */
  const start = (exe: string, at: string, args = ['-iters', '1']) => {
    const p = spawnSync(exe, [at, ...args], { encoding: 'utf8' })
    return { said: p.status === 0 ? null : p.stderr.replace(/\s+/g, ' '), lines: `${p.stdout}${p.stderr}`.split('\n').filter((l) => /cartesianMG as the preconditioner/.test(l)).map((l) => l.trim().split(',')[0]) }
  }
  /** What a build before SPD-03 says of the word on p. */
  const OLD = /p_rgh of ofgpu-vof only/
  const MG = { solver: 'PCG', preconditioner: 'cartesianMG' }
  const set = (match: string, over: T) => (d: Doc) => void Object.assign(d.numerics.solvers.find((r) => r.match === match)!, over)
  const noP1 = (d: Doc) => void delete d.radiation
  const first = (match: string, over: T = MG) => (d: Doc) => void d.numerics.solvers.unshift({ match, tolerance: 1e-8, relTol: 0.01, maxIter: 200, ...over })
  const both = (...fs: Array<(d: Doc) => void>) => (d: Doc) => fs.forEach((f) => f(d))
  const of = (template: string, f: (d: Doc) => void, cells: number[]) => fsp.readFile(path.join(REPO_ROOT, 'cases', template), 'utf8').then((t) => {
    const d = parseJsonc(t).json as Doc
    Object.assign(d.mesh, { cells })
    f(d)
    return JSON.stringify(d)
  })
  /** name, the change, where it is refused (null: taken), the fields that are solved with it. */
  const RAD: Array<[string, (d: Doc) => void, string | null, string[]]> = [
    ['as it is', () => undefined, null, []],
    ['a box', set('p', MG), null, ['p: PCG']],
    ['PBiCGStab', set('p', { ...MG, solver: 'PBiCGStab' }), null, ['p: PBiCGStab']],
    ['GAMG as the solver', set('p', { ...MG, solver: 'GAMG' }), '/numerics/solvers/0/solver', []],
    ['the velocity', set('U', MG), '/numerics/solvers/1/preconditioner', []],
    ['G with P1', set('G', MG), null, ['G: PCG']],
    ['G with P1 and GAMG', first('G', { ...MG, solver: 'GAMG' }), '/numerics/solvers/0/solver', []],
    ['G without P1', both(set('G', MG), noP1), null, []],
    ['G and GAMG without P1', both(set('G', { ...MG, solver: 'GAMG' }), noP1), null, []],
    ['one entry for the two', first('(p|G)'), null, ['G: PCG', 'p: PCG']],
    ['p and nothing that is read', first('p.*'), null, ['p: PCG']],
    ['all fields', first('.*'), '/numerics/solvers/0/preconditioner', []],
    ['one that the model does not read', first('omega'), null, []],
    ['the same with the model that does', both(first('omega'), (d) => void ((d.turbulence as T).model = 'kOmegaSST')), '/numerics/solvers/0/preconditioner', []],
    ['k', first('k'), '/numerics/solvers/0/preconditioner', []],
  ]
  it('ofgpu-lowmach, of a .jsonc: p and G, the solver, the other fields', async () => {
    const file = path.join(ws.root, 'cases', 'run.jsonc')
    await fsp.writeFile(file, await of('plumeMcCaffreyRad.jsonc', set('p', MG), [12, 12, 10]))
    const knowsP = LOWMACH !== null && !OLD.test(start(LOWMACH, file).said ?? '')
    for (const [name, f, at, lines] of RAD) {
      const text = await of('plumeMcCaffreyRad.jsonc', f, [12, 12, 10])
      const { errors } = await validateCaseText(text, 'cases/x.jsonc', ws.root)
      expect([name, errors.map((e) => e.pointer)]).toEqual([name, at ? [at] : []])
      if (!knowsP) continue
      await fsp.writeFile(file, text)
      const r = start(LOWMACH!, file)
      expect([name, r.said !== null, r.lines.sort()]).toEqual([name, at !== null, lines.map((l) => l.replace(': ', ': cartesianMG as the preconditioner of '))])
      if (at) expect([name, r.said]).toEqual([name, expect.stringContaining(errors[0].message)])
    }
  }, 240_000)

  it('C596: ofgpu-compressible names a solver that its p does not take before it comes to cartesianMG', async () => {
    const COMPRESSIBLE = exeOf('ofgpu-compressible')
    const file = path.join(ws.root, 'cases', 'gas.jsonc')
    for (const [name, solver, at] of [['PCG', 'PCG', ['solver', 'preconditioner']], ['CG', 'CG', ['solver', 'preconditioner']], ['GAMG', 'GAMG', ['solver', 'preconditioner']], ['PBiCGStab', 'PBiCGStab', ['preconditioner']]] as const) {
      const d = parseJsonc(await fsp.readFile(path.join(REPO_ROOT, 'cases', 'sodShockTube.jsonc'), 'utf8')).json as Doc
      set('p', { solver, preconditioner: 'cartesianMG' })(d)
      const text = JSON.stringify(d)
      const { errors } = await validateCaseText(text, 'cases/gas.jsonc', ws.root)
      expect([name, errors.map((e) => e.pointer)]).toEqual([name, at.map((k) => `/numerics/solvers/0/${k}`)])
      if (!COMPRESSIBLE) continue
      await fsp.writeFile(file, text)
      const { said } = start(COMPRESSIBLE, file)
      expect([name, said]).toEqual([name, expect.stringContaining(errors[0].message)])
    }
  }, 60_000)

  it('C603: ofgpu-compressible takes PBiCGStab on T and p alone, and no DIC, whatever stands beside it', async () => {
    const COMPRESSIBLE = exeOf('ofgpu-compressible')
    const file = path.join(ws.root, 'cases', 'gas.jsonc')
    const rows: Array<[string, string, string, string[]]> = [
      ['p', 'PCG', 'DIC', ['solver', 'preconditioner']], ['p', 'PCG', 'DILU', ['solver']], ['p', 'CG', 'diagonal', ['solver']], ['p', 'PPCG', 'none', ['solver']], ['p', 'GAMG', 'DILU', ['solver']],
      ['p', 'PBiCGStab', 'DIC', ['preconditioner']], ['p', 'PBiCGStab', 'FDIC', ['preconditioner']], ['p', 'PBiCGStab', 'DILU', []], ['p', 'BiCGStab', 'diagonal', []],
      ['T', 'PCG', 'DILU', ['solver']], ['T', 'GAMG', 'DILU', ['solver']], ['T', 'PBiCGStab', 'DIC', ['preconditioner']], ['T', 'PBiCGStab', 'none', []],
    ]
    for (const [field, solver, preconditioner, at] of rows) {
      const name = `${field} ${solver} ${preconditioner}`
      const d = parseJsonc(await fsp.readFile(path.join(REPO_ROOT, 'cases', 'sodShockTube.jsonc'), 'utf8')).json as Doc
      set(field, { solver, preconditioner })(d)
      const i = d.numerics.solvers.findIndex((r) => r.match === field)
      const text = JSON.stringify(d)
      const { errors } = await validateCaseText(text, 'cases/gas.jsonc', ws.root)
      expect([name, errors.map((e) => e.pointer)]).toEqual([name, at.map((k) => `/numerics/solvers/${i}/${k}`)])
      if (!COMPRESSIBLE) continue
      await fsp.writeFile(file, text)
      const { said } = start(COMPRESSIBLE, file)
      expect([name, said]).toEqual([name, at.length ? expect.stringContaining(errors.find((e) => said?.includes(e.message))?.message ?? 'one of the messages') : null])
    }
  }, 120_000)

  it('ofgpu-lowmach, of a cyclic pair and of a mesh that is graded', async () => {
    for (const [name, template, cells, f, at] of [['cyclic', 'channelPeriodicWF.jsonc', [8, 6, 4], () => undefined, '/numerics/solvers/0/preconditioner'], ['graded', 'plumeMcCaffrey.jsonc', [12, 12, 10], (d: Doc) => void (d.mesh.grading = { z: { expansion: 4 } }), null]] as Array<[string, string, number[], (d: Doc) => void, string | null]>) {
      const text = await of(template, both(set('p', MG), f), cells)
      const { errors } = await validateCaseText(text, 'cases/x.jsonc', ws.root)
      expect([name, errors.map((e) => e.pointer)]).toEqual([name, at ? [at] : []])
      if (!LOWMACH) continue
      const file = path.join(ws.root, 'cases', 'run.jsonc')
      await fsp.writeFile(file, text)
      const { said } = start(LOWMACH, file)
      if (OLD.test(said ?? '')) continue
      expect([name, said]).toEqual([name, at ? expect.stringContaining(errors[0].message) : null])
    }
  }, 60_000)

  it('ofgpu-buoyant, of a folder: the words of its system/fvSolution', async () => {
    if (!MESHER) return
    const make = (dir: string, ...more: string[]) => expect(spawnSync(MESHER, ['plume', path.join(ws.root, 'cases', dir), '16', '8', '10', ...more]).status).toBe(0)
    make('duct')
    make('ring', '-cyclic', 'y')
    const file = (dir: string) => path.join(ws.root, 'cases', dir, 'system', 'fvSolution')
    const base = (await fsp.readFile(file('duct'), 'utf8')).replace(/\r\n/g, '\n')
    const word = (t: string, key: string, solver: string, precon = 'cartesianMG') => t.replace(new RegExp(`(\\n    ${key}\\s*\\{[^}]*?solver\\s+)\\w+(;\\s*preconditioner\\s+)[^;]+;`), `$1${solver}$2${precon};`)
    const add = (key: string, solver = 'PCG') => base.replace(/solvers\s*\{/, `solvers\n{\n    ${key} { solver ${solver}; preconditioner cartesianMG; tolerance 1e-8; relTol 0.01; maxIter 200; } // mine\n`)
    const rows: Array<[string, string, string, string | null, string[]]> = [
      ['as it is', 'duct', base, null, []],
      ['a box', 'duct', word(base, 'p', 'PCG'), null, ['p: PCG']],
      ['PBiCGStab', 'duct', word(base, 'p', 'PBiCGStab'), null, ['p: PBiCGStab']],
      ['a word inside', 'duct', word(base, 'p', 'PCG', '{ preconditioner cartesianMG; }').replace('; };', '; }'), null, ['p: PCG']],
      ['GAMG', 'duct', word(base, 'p', 'GAMG'), '/system/fvSolution/solvers/p/solver', []],
      ['the velocity', 'duct', word(base, 'U', 'PCG'), '/system/fvSolution/solvers/U/preconditioner', []],
      ['a model that is not there', 'duct', word(base, 'omega', 'PCG'), null, []],
      ['G', 'duct', add('G'), null, []],
      ['a pattern after every plain key', 'duct', add('".*"'), null, []],
      ['a pattern that governs p', 'duct', add('"(p|p_rgh)"').replace('\n    p\n', '\n    pUnread\n'), null, ['p: PCG']],
      ['a cyclic pair', 'ring', word(base, 'p', 'PCG'), '/system/fvSolution/solvers/p/preconditioner', []],
    ]
    for (const [name, dir, text, at, lines] of rows) {
      await fsp.writeFile(file(dir), text)
      const { errors } = (await runTool('case_validate', { path: `cases/${dir}` }, ctx)).data as { errors: Array<{ pointer: string; message: string }> }
      expect([name, errors.map((e) => e.pointer)]).toEqual([name, at ? [at] : []])
      if (!BUOYANT) continue
      const r = start(BUOYANT, path.join(ws.root, 'cases', dir))
      if (OLD.test(r.said ?? '')) continue
      expect([name, r.said !== null, r.lines]).toEqual([name, at !== null, lines.map((l) => l.replace(': ', ': cartesianMG as the preconditioner of '))])
      if (at) expect([name, r.said]).toEqual([name, expect.stringContaining(errors[0].message)])
    }
  }, 240_000)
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
