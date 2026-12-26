// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { BINARIES, TOOL_NAMES, monitorFields, NO_MONITOR, type MonitorCaseReply, type MonitorResultsReply, type MonitorSaveReply, type MonitorSpec } from '@cfd/shared'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { parseJsonc } from '../formats/casejsonc.js'
import { createRunManager } from '../runs/manager.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { setSchemaValidator, validateCaseText } from './case.js'
import type { ToolContext } from './context.js'
import { runTool } from './index.js'
import { jsoncFacts } from './monitorFacts.js'
import { STATIC_SYSTEM } from '../prompts/system.js'

const PROGRAMS = ['ofgpu-lowmach', 'ofgpu-buoyant', 'ofgpu-vof', 'ofgpu-compressible', 'ofgpu-k-epsilon', 'ofgpu-k-omega', 'ofgpu-sa']
let ws: TempWorkspace
let ctx: ToolContext
beforeAll(async () => {
  ws = await makeWorkspace()
  for (const n of ['sloshingTank', 'zpgPlateSA', 'plume', 'sodShockTube']) await fsp.copyFile(path.join(REPO_ROOT, 'cases', `${n}.jsonc`), path.join(ws.root, 'cases', `${n}.jsonc`))
  setSchemaValidator(() => [])
  ctx = { config: { ...ws.config, demo: false }, hub: fakeHub(), runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', effort: 'high', notifyOnRunEnd: true, locale: 'ko' } } as unknown as ToolContext
})
afterAll(async () => {
  setSchemaValidator(null)
  await ws.cleanup()
})

const caseText = (name: string) => fsp.readFile(path.join(ws.root, 'cases', `${name}.jsonc`), 'utf8')
/** The shipped case with an `output` block after its name. */
const withOutput = (text: string, name: string, output: unknown) => {
  const after = text.replace(`"name": "${name}",`, `"name": "${name}",\n  "output": ${JSON.stringify(output)},`)
  expect(after).not.toBe(text)
  return after
}
const checked = async (name: string, output: unknown) => (await validateCaseText(withOutput(await caseText(name), name, output), `cases/${name}.jsonc`, ws.root)).errors.map((e) => `${e.pointer} ${e.message}`)
const data = <T>(r: { ok: boolean }): T => {
  if (!r.ok) throw new Error(JSON.stringify(r))
  return (r as unknown as { data: T }).data
}

describe('GUI-13 1: the seven programs take -monitor', () => {
  it('and no other', () => {
    expect(BINARIES.filter((b) => b.flags.some((f) => f.name === '-monitor')).map((b) => b.name).sort()).toEqual([...PROGRAMS].sort())
  })
})

describe('GUI-13 3: refused before the run, in the programs\' words', () => {
  const p = { name: 'a', point: [0.5, 0.4, 0.01], fields: ['p_rgh'] }
  it.each([
    ['a point outside the box', { probes: [{ ...p, point: [0.5, 1.4, 0.01] }] }, /\/output\/probes\/0\/point .*lies outside the box of the mesh's boundary-face centres, \(0 0 0\) to \(1 0\.8 0\.02\)/],
    ['an unknown field', { probes: [{ ...p, fields: ['U', 'q'] }] }, /\/output\/probes\/0\/fields\/1 .*"q" is not supported by ofgpu; available: U, alpha\.water, p_rgh, rho/],
    ['a patch that carries nothing', { forces: [{ name: 'f', patches: ['back'], about: [0, 0, 0] }] }, /\/output\/forces\/0\/patches\/0 .*a patch of type empty bounds nothing a force acts on/],
    ['no such patch', { forces: [{ name: 'f', patches: ['hull'], about: [0, 0, 0] }] }, /the mesh has no patch of that name/],
  ])('%s', async (_, output, said) => {
    expect((await checked('sloshingTank', output)).join('\n')).toMatch(said)
  })

  it('an average of a steady run', async () => {
    const steady = (await caseText('sodShockTube')).replace(/"ddt":\s*"[^"]*"/, '"ddt": "steadyState"')
    expect(steady).toContain('steadyState')
    const r = await validateCaseText(withOutput(steady, 'sodShockTube', { average: { fields: ['p'] } }), 'cases/sodShockTube.jsonc', ws.root)
    expect(r.errors.map((e) => e.message).join('\n')).toContain('output.average: ofgpu-compressible runs steady here, and an average over iterations is not a time average')
  })

  it('a case with a vent, and one whose mesh moves', async () => {
    const vent = (await caseText('sodShockTube')).replace('"name": "sodShockTube",', '"name": "sodShockTube",\n  "vent": {},')
    const a = await validateCaseText(withOutput(vent, 'sodShockTube', { forces: [{ name: 'f', patches: ['left'], about: [0, 0, 0] }] }), 'cases/v.jsonc', ws.root)
    expect(a.errors.map((e) => e.message).join('\n')).toContain('a case with a vent changes its mesh when the membrane opens')
    const moves = (await caseText('zpgPlateSA')).replace('"name": "zpgPlateSA",', '"name": "zpgPlateSA",\n  "motion": {},')
    const b = await validateCaseText(withOutput(moves, 'zpgPlateSA', { probes: [{ name: 'a', point: [1, 0.5, 0.005], fields: ['U'] }] }), 'cases/m.jsonc', ws.root)
    expect(b.errors.map((e) => e.message).join('\n')).toContain('a fixed point changes its cell and a cell its place; output.forces is available on it')
  })

  it('at the start of a run: with a moving body, without an end time, and named twice', async () => {
    const runs = await createRunManager({ config: { ...ws.config, demo: true }, dispatch: () => { throw new Error('started') } })
    const cases = path.join(ws.root, 'cases')
    await fsp.writeFile(path.join(cases, 'body.json'), '{}')
    await fsp.writeFile(path.join(cases, 'probed.jsonc'), withOutput(await caseText('zpgPlateSA'), 'zpgPlateSA', { probes: [{ name: 'a', point: [1, 0.5, 0.005], fields: ['U'] }], average: { fields: ['U'] } }))
    await fsp.writeFile(path.join(cases, 'm.jsonc'), '{ "probes": [{ "name": "b", "point": [1, 0.5, 0.005], "fields": ["U"] }] }')
    const start = async (casePath: string, args: Array<{ flag: string; value: string | number }>) => {
      try {
        const run = await runs.start({ binary: 'ofgpu-lowmach', casePath, positionals: [], args, label: null })
        await runs.wait(run.id, { maxMs: 5000 })
        return 'started'
      } catch (e) {
        return (e as Error).message
      }
    }
    try {
      expect(await start('cases/probed.jsonc', [{ flag: '-endTime', value: 1 }, { flag: '-rigidBody', value: 'cases/body.json' }])).toContain('the mesh of this ofgpu-lowmach run moves')
      expect(await start('cases/probed.jsonc', [])).toContain('runs steady here')
      expect(await start('cases/probed.jsonc', [{ flag: '-endTime', value: 1 }, { flag: '-monitor', value: 'cases/m.jsonc' }])).toContain('give them in one place')
      expect(await start('cases/probed.jsonc', [{ flag: '-endTime', value: 1 }])).toBe('started')
      expect(await start('cases/zpgPlateSA.jsonc', [{ flag: '-monitor', value: 'cases/m.jsonc' }])).toBe('started')
    } finally {
      await runs.shutdown()
    }
  })

  it('the fast tank program, which knows no output block, is not offered for such a case', async () => {
    const text = await caseText('sloshingTank')
    expect((await validateCaseText(text, 'cases/sloshingTank.jsonc', ws.root)).suggestedDrivers).toContain('ofgpu-ultrafast')
    const r = await validateCaseText(withOutput(text, 'sloshingTank', { probes: [p] }), 'cases/sloshingTank.jsonc', ws.root)
    expect(r.suggestedDrivers).not.toContain('ofgpu-ultrafast')
    expect(r.suggestedDrivers).toContain('ofgpu-vof')
    expect(r.errors).toEqual([])
  })
})

describe('GUI-13 2: set without JSON', () => {
  const spec: MonitorSpec = { probes: [{ name: 'wall', point: [0.01, 0.4, 0.01], fields: ['p_rgh', 'U'], interval: 1 }], forces: [{ name: 'side', patches: ['leftWall'], about: [0, 0, 0], pressure: 'full', interval: 2, reference: null }], average: { from: 0.5, fields: ['U'], variance: true } }

  it('a case\'s own facts are offered, and what is saved keeps every other byte and comment', async () => {
    const { readMonitorCase, saveMonitor } = await import('./monitor.js')
    const before = await caseText('sloshingTank')
    const q = data<MonitorCaseReply>(await readMonitorCase('cases/sloshingTank.jsonc', ctx))
    expect(q.facts.programs.map((x) => [x.name, x.steady])).toEqual([['ofgpu-vof', false]])
    expect(q.facts.programs[0].fields).toEqual(['U', 'alpha.water', 'p_rgh', 'rho'])
    expect(q.facts.patches!.filter((x) => x.carries).map((x) => x.name).sort()).toEqual(['atmosphere', 'leftWall', 'lowerWall', 'rightWall'])
    expect(q.facts.box).toEqual({ min: [0, 0, 0], max: [1, 0.8, 0.02] })
    // In the mesher's order, an opening before its side (GUI-14): the program lists them so.
    const plume = await jsoncFacts(parseJsonc(await caseText('plume')).json, 'cases/plume.jsonc', ws.root, ['ofgpu-lowmach'])
    expect(plume.patches!.map((x) => x.name)).toEqual(['wallXMin', 'outlet', 'wallYMin', 'wallYMax', 'inlet', 'floor', 'ceiling'])
    expect(q.spec).toEqual(NO_MONITOR)
    // Saved unchanged: not a byte.
    data(await saveMonitor({ path: q.path, spec: q.spec, baseHash: q.hash }, ctx))
    expect(await caseText('sloshingTank')).toBe(before)

    const s = data<MonitorSaveReply>(await saveMonitor({ path: q.path, spec, baseHash: q.hash }, ctx))
    const after = await caseText('sloshingTank')
    for (const line of before.split('\n').filter((l) => l.includes('//'))) expect(after).toContain(line)
    expect((parseJsonc(after).json as { output: unknown }).output).toEqual({ probes: [{ name: 'wall', point: [0.01, 0.4, 0.01], fields: ['p_rgh', 'U'] }], forces: [{ name: 'side', patches: ['leftWall'], about: [0, 0, 0], interval: 2 }], average: { from: 0.5, fields: ['U'], variance: true } })
    expect(s.spec).toEqual(spec)
    // One number changed is one place of the file; a comment inside the block stays.
    const noted = after.replace('"name": "wall",', '"name": "wall", // the hot corner')
    await fsp.writeFile(path.join(ws.root, 'cases', 'sloshingTank.jsonc'), noted)
    const again = data<MonitorCaseReply>(await readMonitorCase(q.path, ctx))
    data(await saveMonitor({ path: q.path, spec: { ...spec, probes: [{ ...spec.probes[0], interval: 5 }] }, baseHash: again.hash }, ctx))
    const last = await caseText('sloshingTank')
    expect(last).toContain('// the hot corner')
    expect(last.split('\n').filter((l) => !noted.split('\n').includes(l)).join('').replace(/\s/g, '')).toMatch(/^("fields":\["p_rgh","U"\],)?"interval":5$/)
    // All taken away: the file is what it was, but for the notes that went with the block.
    data(await saveMonitor({ path: q.path, spec: NO_MONITOR, baseHash: null }, ctx))
    expect(parseJsonc(await caseText('sloshingTank')).json).toEqual(parseJsonc(before).json)
  })

  it('the same page for a folder of dictionaries writes monitor.jsonc and says how to run it', async () => {
    const { readMonitorCase, saveMonitor } = await import('./monitor.js')
    const dir = path.join(ws.root, 'cases', 'duct')
    for (const d of ['constant/polyMesh', 'system', '0']) await fsp.mkdir(path.join(dir, d), { recursive: true })
    await fsp.writeFile(path.join(dir, 'constant/polyMesh/boundary'), '2\n(\n    inlet\n    {\n        type patch;\n        nFaces 1;\n        startFace 0;\n    }\n    sides\n    {\n        type empty;\n        nFaces 4;\n        startFace 1;\n    }\n)\n')
    await fsp.writeFile(path.join(dir, 'constant/polyMesh/points'), '4\n(\n(0 0 0)\n(2 0 0)\n(2 1 0)\n(0 1 0.5)\n)\n')
    await fsp.writeFile(path.join(dir, 'constant/momentumTransport'), 'simulationType RAS;\nRAS { model kEpsilon; }\n')
    await fsp.writeFile(path.join(dir, '0/U'), '')
    const q = data<MonitorCaseReply>(await readMonitorCase('cases/duct', ctx))
    expect([q.dictionaries, q.file, q.facts.box]).toEqual([true, 'cases/duct/monitor.jsonc', { min: [0, 0, 0], max: [2, 1, 0.5] }])
    expect(q.facts.patches).toEqual([{ name: 'inlet', type: 'patch', carries: true }, { name: 'sides', type: 'empty', carries: false }])
    expect(q.facts.programs.find((x) => x.name === 'ofgpu-k-epsilon')).toMatchObject({ steady: true, steadyBy: 'program', pressure: false, fields: ['U', 'k', 'epsilon', 'nut'] })
    const one: MonitorSpec = { probes: [{ name: 'mid', point: [1, 0.5, 0.2], fields: ['U'], interval: 1 }], forces: [], average: null }
    data(await saveMonitor({ path: q.path, spec: one, baseHash: q.hash }, ctx))
    expect(parseJsonc(await fsp.readFile(path.join(dir, 'monitor.jsonc'), 'utf8')).json).toEqual({ probes: [{ name: 'mid', point: [1, 0.5, 0.2], fields: ['U'] }] })
    expect(data<MonitorCaseReply>(await readMonitorCase('cases/duct', ctx)).runArgs['ofgpu-k-epsilon']).toEqual([{ flag: '-monitor', value: 'cases/duct/monitor.jsonc' }])
  })

  it('fields are those the program solves for the model', () => {
    expect(monitorFields('ofgpu-lowmach', { model: 'kOmegaSST' })).toEqual(['U', 'p', 'T', 'rho', 'k', 'omega', 'nut'])
    expect(monitorFields('ofgpu-buoyant', { model: 'WALE' })).toEqual(['U', 'p', 'T', 'nut'])
    expect(monitorFields('ofgpu-compressible', { model: 'SpalartAllmaras' })).toEqual(['U', 'p', 'T', 'rho', 'nuTilda', 'nut'])
  })
})

const PROBES = `# probes of ofgpu-vof, SPEC-LIT 166 (f64 build)
# frame: the tank's axes, which move with it (SPEC-LIT 20.14)
# wall: at (0.01 0.4 0.01), every 1 step(s); p_rgh the cell's value, U linear
t,p_rgh_wall,Ux_wall,Uy_wall,Uz_wall
`
const FORCES = `# forces of the fluid on the walls of ofgpu-vof, SPEC-LIT 166 (f64 build)
# frame: the tank's axes, which move with it (SPEC-LIT 20.14)
# unit: N and N m
# F and M: the whole force and moment; friction: the part of the wall shear in them
# side: patches leftWall rightWall; moment about (0 0 0); every 1 step(s); pressure: p_rgh with the column g_eff.x
# side: Cd Cl Cm with U 2, area 0.5, length 1, rho 998.2, drag (1 0 0), lift (0 1 0)
t,Fx_side,Fy_side,Fz_side,Mx_side,My_side,Mz_side,frictionFx_side,frictionFy_side,frictionFz_side,frictionMx_side,frictionMy_side,frictionMz_side,Cd_side,Cl_side,Cm_side
`

describe('GUI-13 4 to 7: what came out', () => {
  it('curves, figures, parts and words of both tables; the tool gives the numbers of the file', async () => {
    const { monitorResults } = await import('./monitor.js')
    const dir = path.join(ws.root, 'cases', 'plume_jsonc')
    await fsp.mkdir(dir, { recursive: true })
    const v = [3.0000000000000004, -1.2345678901234567, 7.5]
    await fsp.writeFile(path.join(dir, 'probes.csv'), PROBES + v.map((x, i) => `${i / 10},${x},1e0,2e0,3e0\n`).join(''))
    await fsp.writeFile(path.join(dir, 'forces.csv'), FORCES + v.map((x, i) => `${i / 10},${x},0,0,0,0,0,1e0,0,0,0,0,0,1e-1,2e-1,3e-1\n`).join(''))
    const r = data<MonitorResultsReply>(await monitorResults('cases/plume.jsonc', {}, ctx))
    const [p, f] = r.tables
    expect(p).toMatchObject({ kind: 'probes', program: 'ofgpu-vof', single: false, steady: false, frame: 'tank', rows: 3, reached: 0.2 })
    expect(p.entries[0]).toMatchObject({ name: 'wall', point: [0.01, 0.4, 0.01], interval: 1, cellOnly: ['p_rgh'] })
    const q = p.entries[0].curves[0]
    expect([q.column, q.quantity, q.unit, q.v]).toEqual(['p_rgh_wall', 'p_rgh', 'Pa', v])
    expect(q.stats).toMatchObject({ rows: 3, least: { value: v[1], t: 0.1 }, most: { value: 7.5, t: 0.2 }, last: { value: 7.5, t: 0.2 } })
    expect(q.stats!.mean).toBeCloseTo((v[0] / 2 + v[1] + v[2] / 2) / 2, 12)
    expect(f).toMatchObject({ perDensity: false })
    expect(f.entries[0]).toMatchObject({ name: 'side', patches: ['leftWall', 'rightWall'], about: [0, 0, 0], pressure: 'whole', reference: { U: 2, area: 0.5, length: 1, rho: 998.2, drag: [1, 0, 0], lift: [0, 1, 0] } })
    const fx = f.entries[0].curves.filter((c) => c.quantity === 'Fx')
    expect(fx.map((c) => [c.part, c.column, c.unit])).toEqual([['all', 'Fx_side', 'N'], ['pressure', 'pressureFx_side', 'N'], ['friction', 'frictionFx_side', 'N']])
    expect(fx[1].v).toEqual(v.map((x) => x - 1))
    expect(f.entries[0].curves.find((c) => c.quantity === 'Cd')).toMatchObject({ unit: '', part: null })

    const tool = data<{ tables: Array<{ columns: Record<string, { least: number; atLeast: number }> }> }>(await runTool('monitor_read', { path: 'cases/plume.jsonc' }, ctx))
    expect(tool.tables[0].columns.p_rgh_wall).toMatchObject({ least: v[1], atLeast: 0.1, most: 7.5, last: 7.5 })
  })

  it('the assistant sets and reads them, and is told how', async () => {
    expect([...TOOL_NAMES]).toEqual(expect.arrayContaining(['monitor_set', 'monitor_read']))
    const r = await runTool('monitor_set', { path: 'cases/plume.jsonc', probes: [{ name: 'top', point: [0.5, 0.5, 0.5], fields: ['T'] }] }, ctx)
    data(r)
    expect((parseJsonc(await caseText('plume')).json as { output: { probes: unknown } }).output.probes).toEqual([{ name: 'top', point: [0.5, 0.5, 0.5], fields: ['T'] }])
    const bad = await runTool('monitor_set', { path: 'cases/plume.jsonc', probes: [{ name: 'top', point: [0.5, 0.5, 0.5], fields: ['TT'] }] }, ctx)
    expect(bad.ok).toBe(false)
    expect(JSON.stringify(bad)).toContain('this run solves no field of that name')
    expect(STATIC_SYSTEM).toMatch(/monitor_read shows[\s\S]*monitor_set writes/)
  })
})
