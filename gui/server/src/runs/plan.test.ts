// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-15: how large a run is before it starts, read off the cases that are in the repository, and what is told of its time.
import fsp from 'node:fs/promises'
import path from 'node:path'
import type { RunSpeed } from '@cfd/shared'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { guiRunPreview, applyRunSetting } from '../tools/guiRun.js'
import { runStart } from '../tools/run.js'
import type { ToolContext } from '../tools/context.js'
import { expectedRun } from '../tools/runExpected.js'
import { runPlan } from './plan.js'
import { REPO_ROOT } from './test-helpers.js'

let ws: TempWorkspace
beforeEach(async () => {
  ws = await makeWorkspace()
  for (const f of ['plume.jsonc', 'coldAisle.dc.jsonc', 'sloshingTank.jsonc']) await fsp.copyFile(path.join(REPO_ROOT, 'cases', f), path.join(ws.root, 'cases', f))
})
afterEach(() => ws.cleanup())
const arg = (flag: string, value: string | number | boolean) => ({ flag, value })
const plan = (binary: string, casePath: string, args: Array<{ flag: string; value: string | number | boolean }> = [], precision = 'double') => runPlan(ws.root, { binary, casePath, args, precision })

describe('GUI-15: how large a run is', () => {
  it('a steady case runs to its endTime at most, or as long as -iters says', async () => {
    const p = await plan('ofgpu-k-epsilon', 'cases/plume.jsonc')
    expect(p).toMatchObject({ steady: true, atMost: true, kind: 'double steady kEpsilon' })
    expect(p!.cells).toBeGreaterThan(0)
    expect((await plan('ofgpu-k-epsilon', 'cases/plume.jsonc', [arg('-iters', 30)]))!.steps).toBe(30)
  })
  it('lowmach takes 1000 iterations or -iters, whatever the case says, and with -endTime the steps that this needs', async () => {
    expect(await plan('ofgpu-lowmach', 'cases/plume.jsonc')).toMatchObject({ steps: 1000, steady: true, atMost: false })
    expect(await plan('ofgpu-lowmach', 'cases/plume.jsonc', [arg('-endTime', 0.4), arg('-deltaT', 0.005)], 'single')).toMatchObject({ steps: 80, steady: false, atMost: false, kind: 'single transient kEpsilon' })
    expect((await plan('ofgpu-lowmach', 'cases/plume.jsonc', [arg('-endTime', 0.4), arg('-deltaT', 0.005), arg('-restartFrom', 'x')]))!.steps).toBeNull()
  })
  it('what makes a step dearer is in its kind, what makes a run longer is not', async () => {
    const kind = async (args: Parameters<typeof plan>[2]) => (await plan('ofgpu-lowmach', 'cases/plume.jsonc', args))!.kind
    expect(await kind([arg('-iters', 5), arg('-reportEvery', 1), arg('-noWrite', true)])).toBe(await kind([]))
    expect(await kind([arg('-heaterPower', -6)])).toBe(`${await kind([])} -heaterPower -6`)
    // It is kept with the speed, where no path belongs.
    expect(await kind([arg('-rigidBody', 'cases/secretBody.json')])).toBe(`${await kind([])} -rigidBody`)
  })
  it('GUI-20 C543: a run with cartesianMG on p is of another kind than the same with DIC, whose kind stays as it was kept', async () => {
    const kind = async (binary: string, at: string) => (await plan(binary, at))!.kind
    const text = await fsp.readFile(path.join(ws.root, 'cases/plume.jsonc'), 'utf8')
    await fsp.writeFile(path.join(ws.root, 'cases/fast.jsonc'), text.replace('"preconditioner": "DIC"', '"preconditioner": "cartesianMG"'))
    expect([await kind('ofgpu-lowmach', 'cases/plume.jsonc'), await kind('ofgpu-lowmach', 'cases/fast.jsonc')]).toEqual(['double steady kEpsilon', 'double steady kEpsilon p cartesianMG'])
    // A frozen flow solves no pressure.
    expect(await kind('ofgpu-k-epsilon', 'cases/fast.jsonc')).toBe(await kind('ofgpu-k-epsilon', 'cases/plume.jsonc'))
    const dir = path.join(ws.root, 'cases/room')
    for (const d of ['system', 'constant/polyMesh']) await fsp.mkdir(path.join(dir, d), { recursive: true })
    const entry = (w: string) => fsp.writeFile(path.join(dir, 'system/fvSolution'), `solvers { ".*" { solver PBiCGStab; preconditioner diagonal; } p { solver PCG; preconditioner ${w}; } }`)
    await entry('DIC')
    const was = await kind('ofgpu-buoyant', 'cases/room')
    await entry('cartesianMG')
    expect(await kind('ofgpu-buoyant', 'cases/room')).toBe(`${was} p cartesianMG`)
  })
  it('a data centre is solved once and once for each supply temperature', async () => {
    expect(await plan('ofgpu-datacentre', 'cases/coldAisle.dc.jsonc')).toMatchObject({ cells: 4320, steps: 3600, each: 600, steady: true, atMost: false })
  })
  it('a folder is read as the program reads it', async () => {
    const dir = path.join(ws.root, 'cases/duct')
    for (const d of ['system', 'constant/polyMesh']) await fsp.mkdir(path.join(dir, d), { recursive: true })
    await fsp.writeFile(path.join(dir, 'constant/polyMesh/owner'), 'FoamFile\n{\n    note "nPoints: 525  nCells: 384  nFaces: 1280  nInternalFaces: 1024";\n    object owner;\n}\n0\n(\n)\n')
    await fsp.writeFile(path.join(dir, 'system/controlDict'), 'startFrom startTime;\nendTime 200; // iterations\ndeltaT 0.5;\n')
    await fsp.writeFile(path.join(dir, 'system/fvSchemes'), 'ddtSchemes\n{\n    default steadyState;\n}\n')
    await fsp.writeFile(path.join(dir, 'constant/momentumTransport'), 'simulationType RAS;\nRAS\n{\n    model kEpsilon;\n}\n')
    expect(await plan('ofgpu-k-epsilon', 'cases/duct')).toMatchObject({ cells: 384, steps: 200, atMost: true, kind: 'double steady kEpsilon' })
    await fsp.writeFile(path.join(dir, 'system/fvSchemes'), 'ddtSchemes { default Euler; }\n')
    expect(await plan('ofgpu-k-epsilon', 'cases/duct')).toMatchObject({ steps: 400, steady: false, atMost: false })
    expect(await plan('ofgpu-buoyant', 'cases/duct', [arg('-endTime', 20)])).toMatchObject({ steps: 40, steady: false })
  })
  it('nothing for a program without a pace, a tank, or a case that is not there', async () => {
    expect([await plan('ofgpu-cht', 'cases/plume.jsonc'), await plan('ofgpu-vof', 'cases/sloshingTank.jsonc'), await plan('ofgpu-lowmach', 'cases/none.jsonc')]).toEqual([null, null, null])
  })
})

describe('GUI-15: what is told before a run', () => {
  const setup = (speeds: RunSpeed[], locale: 'ko' | 'en' = 'en'): ToolContext => ({
    config: ws.config, hub: fakeHub(), runs: Object.assign(fakeRuns(), { speeds: () => speeds }), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root,
    settings: { autoApprove: 'reads', effort: 'high', notifyOnRunEnd: true, locale }, toolUseId: 'toolu_1',
  })
  const speed = async (over: Partial<RunSpeed> = {}): Promise<RunSpeed> => {
    const p = (await plan('ofgpu-lowmach', 'cases/plume.jsonc'))!
    return { program: 'ofgpu-lowmach', card: null, cells: p.cells!, steps: 50, step: 0.02, rest: 3, tank: null, endTime: null, kind: p.kind, ...over }
  }
  const q = { binary: 'ofgpu-lowmach', casePath: 'cases/plume.jsonc', args: [arg('-iters', 100)] }
  it('from a run like it, and nothing without one', async () => {
    expect(await expectedRun(q, setup([]))).toBeNull()
    expect(await expectedRun(q, setup([await speed()]))).toEqual({ quiet: 5, busy: 5, steps: 100, steady: true, atMost: false })
    expect(await expectedRun({ ...q, precision: 'single' }, setup([await speed()]))).toBeNull()
  })
  it('a tank from runs of such a tank here, never from the table in the program', async () => {
    const tank = { binary: 'ofgpu-vof', casePath: 'cases/sloshingTank.jsonc', args: [] }
    expect(await expectedRun(tank, setup([]))).toBeNull()
    const own: RunSpeed = { program: 'ofgpu-vof', card: null, cells: 500, steps: 100, step: 0.01, rest: 2, tank: { round: false, heat: false, pressure: 'DIC' }, endTime: null }
    expect(await expectedRun(tank, setup([own]))).toMatchObject({ steps: null, atMost: false })
    const fast: RunSpeed = { ...own, program: 'ofgpu-ultrafast', step: 0.001 }
    const verify = (args: typeof q.args, speeds = [own, fast]) => expectedRun({ ...tank, binary: 'ofgpu-ultrafast-verify', args }, setup(speeds))
    expect(await verify([arg('-with', 'ofgpu-vof'), arg('-lang', 'ko')])).not.toBeNull()
    expect(await verify([arg('-with', 'ofgpu-vof')], [own])).toBeNull()
    // Another mesh or another step than the case's: nothing is known of it.
    expect([await verify([arg('-fine', true)]), await verify([arg('-with', 'ofgpu-vof'), arg('-cells', '8 8 8')]), await expectedRun({ ...tank, args: [arg('-maxCo', 0.1)] }, setup([own]))]).toEqual([null, null, null])
    expect(await expectedRun({ ...tank, precision: 'single' }, setup([own]))).toBeNull()
  })
  it('the tool that starts a run and the card that asks for it both say it', async () => {
    const input = { ...q, positionals: null, label: null, precision: null }
    const speeds = [await speed()]
    expect((await runStart.run(input, setup(speeds))).data).toMatchObject({ expected: expect.stringMatching(/^5 s \(100 iterations, measured on this computer\)\. .*busier or freer/) })
    expect((await runStart.run(input, setup([]))).data).not.toHaveProperty('expected')
    expect(await runStart.preview!(input, setup(speeds, 'ko'))).toMatch(/^ofgpu-lowmach cases\/plume\.jsonc -iters 100\n예상 시간: 5초 \(반복 100번, 이 컴퓨터에서 전에 잰 값\)/)
    expect(await runStart.preview!(input, setup([]))).toBe('ofgpu-lowmach cases/plume.jsonc -iters 100')
    // The same card when the assistant presses the screen's own button.
    const ctx = setup(speeds)
    ctx.hub.getUiState = () => ({ case: { path: q.casePath } }) as never
    applyRunSetting({ type: 'set_run_setting', binary: 'ofgpu-lowmach', flag: '-iters', value: 100 }, ctx)
    expect(await guiRunPreview({ type: 'start_run' }, ctx)).toBe(await runStart.preview!(input, ctx))
  })
})
