// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-20: the offer of cartesianMG in a case of ofgpu-lowmach or ofgpu-buoyant: where it is made and where not, that the
// button changes the entry of p (and of G with P1) and no other byte, and that new cases have it.
import { spawnSync } from 'node:child_process'
import fsp from 'node:fs/promises'
import path from 'node:path'
import type { PressureOffer, PressurePressed } from '@cfd/shared'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { boxMesh } from '../formats/fullBox.js'
import { getCaseSchema } from '../registry/schema.js'
import { findBinary } from '../runs/dispatch.js'
import { createRunManager } from '../runs/manager.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { judgeCase, setSchemaValidator } from './case.js'
import type { ToolContext } from './context.js'
import { runTool } from './index.js'
import { jsoncPressureWarning, pressPressure, readPressureOffer } from './pressure.js'

const MESHER = findBinary({ binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }, 'ofgpu-generate-mesh', 'double')
let ws: TempWorkspace
let ctx: ToolContext
beforeAll(async () => {
  ws = await makeWorkspace()
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  setSchemaValidator((json) => schema.validate(json))
  ctx = { config: { ...ws.config, demo: false, binDir: null }, hub: fakeHub(), runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', locale: 'en' } } as unknown as ToolContext
})
afterAll(() => ws.cleanup())

const judge = (rel: string) => judgeCase(rel, ws.root)
const offerOf = async (rel: string) => ((await readPressureOffer(rel, ctx, judge)).data as { offer: PressureOffer | null }).offer
const press = async (rel: string, hash: string) => pressPressure({ path: rel, hash }, ctx, judge)
const shipped = async (name: string) => (await fsp.readFile(path.join(REPO_ROOT, 'cases', name), 'utf8')).replace(/\r\n/g, '\n')
const put = async (rel: string, text: string) => {
  await fsp.writeFile(path.join(ws.root, rel), text)
  return rel
}
const textOf = (rel: string) => fsp.readFile(path.join(ws.root, rel), 'utf8')
/** The lines that are not the same in both, of texts with as many lines. */
const changed = (a: string, b: string): Array<[string, string]> => {
  const [x, y] = [a.split('\n'), b.split('\n')]
  expect(y.length).toBe(x.length)
  return x.flatMap((l, i) => (l === y[i] ? [] : [[l.trim(), y[i].trim()] as [string, string]]))
}

describe('the offer of a .jsonc', () => {
  it('a box with DIC has it; the button changes two words of p, and undo gives every byte back', async () => {
    const text = await shipped('plume.jsonc')
    const rel = await put('cases/a.jsonc', text)
    const offer = (await offerOf(rel))!
    expect(offer).toMatchObject({ file: rel, fields: ['p'], cells: 98 * 42 * 20, drivers: ['ofgpu-lowmach'] })
    const r = await press(rel, offer.hash)
    const p = r.data as PressurePressed
    const after = await textOf(rel)
    const lines = changed(text, after)
    expect(lines).toHaveLength(1)
    expect(lines[0][1]).toBe(lines[0][0].replace('PBiCGStab', 'PCG').replace('DIC', 'cartesianMG'))
    expect([p.file, p.before, await offerOf(rel)]).toEqual([rel, text, null])
    expect((await press(rel, offer.hash)).error?.code).toBe('CONFLICT')
    expect(((await runTool('case_validate', { path: rel }, ctx)).data as { ok: boolean }).ok).toBe(true)
  })

  it('with P1 the entry of G goes with it', async () => {
    const text = await shipped('plumeMcCaffreyRad.jsonc')
    const rel = await put('cases/g.jsonc', text)
    const offer = (await offerOf(rel))!
    expect(offer).toMatchObject({ fields: ['p', 'G'], cells: 66 * 66 * 80 })
    await press(rel, offer.hash)
    const lines = changed(text, await textOf(rel))
    expect(lines.map(([, b]) => /"match": "(\w)",\s+"solver": "PCG",\s+"preconditioner": "cartesianMG"/.exec(b)?.[1])).toEqual(['p', 'G'])
  })

  it('an entry of other fields too is left as it is, with one of its own before it that has its tolerances', async () => {
    const text = (await shipped('plume.jsonc')).replace(/"solvers": \[[\s\S]*?\n(\s*)\]/, '"solvers": [\n      // every field\n      { "match": ".*", "solver": "PBiCGStab", "preconditioner": "diagonal", "tolerance": 3e-9, "relTol": 0.02, "maxIter": 321 } // mine\n$1]')
    const rel = await put('cases/all.jsonc', text)
    await press(rel, (await offerOf(rel))!.hash)
    const own = '      { "match": "p", "solver": "PCG", "preconditioner": "cartesianMG", "tolerance": 3e-9, "relTol": 0.02, "maxIter": 321 },\n'
    const after = await textOf(rel)
    expect(after).toContain(own)
    expect(after.replace(own.trimStart() + '      ', '')).toBe(text)
    expect(((await runTool('case_validate', { path: rel }, ctx)).data as { ok: boolean }).ok).toBe(true)
  })

  it('is told once in case_validate, with a number only for a large mesh; not where it cannot be or need not be', async () => {
    const plume = await shipped('plume.jsonc')
    const warned = async (text: string) => {
      const rel = await put('cases/w.jsonc', text)
      const r = (await runTool('case_validate', { path: rel }, ctx)).data as { warnings: Array<{ pointer: string; message: string }> }
      const about = r.warnings.filter((w) => /cartesianMG/.test(w.message))
      expect((await offerOf(rel)) === null).toBe(!about.some((w) => /Offer it/.test(w.message)))
      return about.map((w) => w.message)
    }
    const cells = (n: string) => plume.replace(/"cells":\s*\[[^\]]*\]/, `"cells": [${n}]`)
    expect(await warned(cells('98, 42, 20'))).toEqual([expect.stringMatching(/3 to 7 times.*Not for a run with -graph/)])
    expect(await warned(cells('40, 20, 20'))).toEqual([expect.not.stringMatching(/times/)])
    const none: Array<[string, string]> = [
      ['a row of cells', cells('300, 1, 1')],
      ['GAMG', plume.replace('"preconditioner": "DIC"', '"preconditioner": "GAMG"')],
      ['another program', await shipped('sodShockTube.jsonc')],
      ['a cyclic pair', await shipped('channelPeriodicWF.jsonc')],
      ['a wedge', await shipped('pipeTurb576.jsonc')],
      ['a sector', await shipped('dust/sphere20LCloud.jsonc')],
      ['a tank, which has its own', await shipped('sloshingTank.jsonc')],
      ['an error in the case', plume.replace('"kEpsilon"', '"kNothing"')],
    ]
    for (const [name, text] of none) expect([name, await warned(text)]).toEqual([name, []])
    // A mesh that moves: nothing else keeps the offer from it.
    const of = async (text: string) => (await jsoncPressureWarning(text, 'kEpsilon', 'cases/w.jsonc', ws.root, ['ofgpu-lowmach'])).length
    expect([await of(plume), await of(plume.replace('"mesh": {', '"motion": { "kind": "x" },\n  "mesh": {'))]).toEqual([1, 0])
  })

  it('a new case of the assistant has it from the start, unless its solvers are given', async () => {
    await put('cases/plume.jsonc', await shipped('plume.jsonc'))
    await put('cases/channelPeriodicWF.jsonc', await shipped('channelPeriodicWF.jsonc'))
    const create = async (name: string, template: string, overrides: Array<{ pointer: string; valueJson: string }> = []) => {
      const r = await runTool('case_create', { path: `cases/${name}.jsonc`, template, overrides }, ctx)
      expect([name, r.ok, (r.data as { valid: boolean }).valid]).toEqual([name, true, true])
      return textOf(`cases/${name}.jsonc`)
    }
    expect(await create('n1', 'plume')).toMatch(/"match": "p",\s+"solver": "PCG", "preconditioner": "cartesianMG"/)
    expect(await create('n2', 'plume', [{ pointer: '/mesh/cells', valueJson: '[10,8,6]' }])).toMatch(/cartesianMG/)
    expect(await create('n3', 'plume', [{ pointer: '/numerics/solvers/0/preconditioner', valueJson: '"DIC"' }])).not.toMatch(/cartesianMG/)
    expect(await create('n4', 'channelPeriodicWF')).not.toMatch(/cartesianMG/)
  })
})

describe('the offer of a folder', () => {
  const make = (dir: string, kind: string, ...more: string[]) => expect(spawnSync(MESHER!, [kind, path.join(ws.root, dir), '16', '8', '10', ...more]).status).toBe(0)

  it('its mesh is looked at: a full box, graded too; no box with a hole in it, with a cyclic pair or with one point moved', async () => {
    if (!MESHER) return
    const mesh = (dir: string) => boxMesh(path.join(ws.root, dir, 'constant', 'polyMesh'))
    make('cases/f', 'room')
    expect(await mesh('cases/f')).toEqual({ box: true, cyclic: false, cells: [16, 8, 10] })
    make('cases/fg', 'big', '-grading', 'z=4')
    expect(await mesh('cases/fg')).toEqual({ box: true, cyclic: false, cells: [16, 8, 10] })
    make('cases/fc', 'plume', '-cyclic', 'y')
    expect((await mesh('cases/fc'))!.cyclic).toBe(true)
    // A block in the middle of the room, by twelve triangles.
    const [a, b] = [[2, 1, 1], [3, 2, 2]]
    const v = (i: number) => [0, 1, 2].map((k) => (i >> k & 1 ? b : a)[k]).join(' ')
    const faces = [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]]
    await put('cases/block.stl', `solid s\n${faces.map((f) => `facet normal 0 0 0\nouter loop\n${f.map((i) => `vertex ${v(i)}`).join('\n')}\nendloop\nendfacet`).join('\n')}\nendsolid s\n`)
    make('cases/fh', 'room', '-stl', path.join(ws.root, 'cases/block.stl'))
    expect((await mesh('cases/fh'))!.box).toBe(false)
    const points = 'cases/f/constant/polyMesh/points'
    const was = await textOf(points)
    const lines = was.split('\n')
    const at = lines.findIndex((l) => /^\([-\d]/.test(l)) + 40
    lines[at] = lines[at].replace(/^\(\S+/, '(0.0123')
    await put(points, lines.join('\n'))
    expect((await mesh('cases/f'))!.box).toBe(false)
    await put(points, was)
    expect((await mesh('cases/f'))!.box).toBe(true)
  }, 60_000)

  it('the button changes p of system/fvSolution and nothing else; a pattern gets an entry of its own before it', async () => {
    if (!MESHER) return
    make('cases/b', 'room')
    const file = 'cases/b/system/fvSolution'
    const text = await textOf(file)
    const offer = (await offerOf('cases/b'))!
    expect(offer).toMatchObject({ file, fields: ['p'], cells: 1280 })
    expect(offer.drivers).toEqual(expect.arrayContaining(['ofgpu-buoyant', 'ofgpu-lowmach']))
    expect(((await runTool('case_validate', { path: 'cases/b' }, ctx)).data as { warnings: Array<{ pointer: string }> }).warnings.map((w) => w.pointer)).toEqual(['/system/fvSolution/solvers/p/preconditioner'])
    await press('cases/b', offer.hash)
    expect(changed(text, await textOf(file))).toEqual([[expect.stringMatching(/^solver\s+PBiCGStab;$/), expect.stringMatching(/^solver\s+PCG;$/)], [expect.stringMatching(/^preconditioner\s+DIC;$/), expect.stringMatching(/^preconditioner\s+cartesianMG;$/)]])
    expect(await offerOf('cases/b')).toBeNull()

    const pattern = 'solvers\n{\n    /* all { of } them */\n    ".*"\n    {\n        solver PBiCGStab; // p too\n        preconditioner DIC;\n        tolerance 2e-7;\n    }\n}\nSIMPLE { }\n'
    await put(file, pattern)
    await press('cases/b', (await offerOf('cases/b'))!.hash)
    const own = 'p\n    {\n        solver PCG; // p too\n        preconditioner cartesianMG;\n        tolerance 2e-7;\n    }\n    '
    expect(await textOf(file)).toBe(pattern.replace('".*"', `${own}".*"`))
    // What is not read here is not changed here.
    await put(file, pattern.replace('tolerance 2e-7;', '$all;'))
    expect(await offerOf('cases/b')).toBeNull()
  }, 60_000)

  it('a preset that the studio makes for these programs has it from the start, and a folder that was there keeps its solvers', async () => {
    if (!MESHER) return
    const runs = await createRunManager({ config: { ...ws.config, demo: false, binDir: path.dirname(MESHER) } })
    const live = { ...ctx, runs } as ToolContext
    const mesh = async (outputDir: string, kind: string, over = {}) => (await runTool('mesh_generate', { kind, outputDir, cells: [16, 8, kind === 'channel' ? 1 : 10], waitSeconds: 60, stl: null, cutcell: null, wallModel: null, Ks: null, Cs: null, cyclic: null, permissive: null, ...over }, live)).data as { status: string; pressure?: string }
    try {
      expect(await mesh('cases/p1', 'room')).toMatchObject({ status: 'done', pressure: expect.stringMatching(/cartesianMG/) })
      expect(await textOf('cases/p1/system/fvSolution')).toMatch(/\bp\s*\{\s*solver\s+PCG;\s*preconditioner\s+cartesianMG;/)
      const was = (await textOf('cases/p1/system/fvSolution')).replace('cartesianMG', 'DIC')
      await put('cases/p1/system/fvSolution', was)
      expect((await mesh('cases/p1', 'room')).pressure).toBeUndefined()
      expect(await textOf('cases/p1/system/fvSolution')).toBe(was)
      // Made for the programs of a frozen flow, which solve no pressure; and one with a cyclic pair.
      expect((await mesh('cases/p2', 'channel')).pressure).toBeUndefined()
      expect((await mesh('cases/p3', 'plume', { cyclic: ['y'] })).pressure).toBeUndefined()
      expect(await textOf('cases/p2/system/fvSolution')).not.toMatch(/cartesianMG/)
    } finally {
      await runs.shutdown()
    }
  }, 120_000)
})
