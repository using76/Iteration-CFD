// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// C481, C568: the own periods in a tank with plates are those that ofgpu-ultrafast's own `map -check` prints for the very case.
import { execFileSync } from 'node:child_process'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { newTankCase, newTankForm, tankOwnPeriods, tankOwnSaid, tankPeriods, tankShortRun, withTankOwnPeriod, withTankShape, type TankCaseReply, type TankOwnSaid, type TankResultsReply, type TankForm } from '@cfd/shared'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { findBinary } from '../runs/dispatch.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import type { ToolContext } from './context.js'
import { runTool } from './index.js'
import { readTank, tankResults } from './tank.js'
import { tankOwn } from './tankOwn.js'

const EXE = findBinary({ binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }, 'ofgpu-ultrafast', 'single')
let ws: TempWorkspace
const ctx = (binDir: string | null) => ({ config: { ...ws.config, demo: false, binDir }, hub: fakeHub(), runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', overrides: {}, locale: 'en' } }) as unknown as ToolContext
beforeAll(async () => {
  ws = await makeWorkspace()
})
afterAll(() => ws.cleanup())

const hole = [{ centre: [0, 0, 0.3] as [number, number, number], radius: 0.12 }]
const box: TankForm = {
  ...newTankForm(), flat: false, size: [2, 1, 1], level: 0.5, cells: [64, 32, 32], evaporation: null, endTime: 12,
  motion: { pivot: [0, 0, 0], ramp: 0, table: null, sea: null, moves: { surge: [], sway: [], heave: [], roll: [], pitch: [{ amplitude: 2, period: 5, phase: 0 }], yaw: [] } },
}
const plate = (normal: 'along' | 'across', holes = hole) => ({ normal, at: 0, min: null, max: null, holes })
const round = { ...withTankShape(box, { shape: 'cylinder', axis: 'along', radius: 1, length: 4, headDepth: 0.5 }), level: 1, cells: [64, 32, 32] as [number, number, number] }
/** The case itself, on its own cells, held against the program. */
const printed = async (f: TankForm): Promise<TankOwnSaid> => {
  const file = path.join(ws.root, 'cases', 'said.jsonc')
  await fsp.writeFile(file, newTankCase(f))
  return tankOwnSaid(execFileSync(EXE!, ['map', file, '-over', 'run.endTime=1000', '-check'], { encoding: 'utf8' }).split('\n'))!
}

describe('the own period with plates', () => {
  it.each([
    ['one plate across the length of a box', { ...box, baffles: [plate('along')] }],
    ['one of each', { ...box, baffles: [plate('along'), plate('across')] }],
    ['one across the short way, which the longest does not show', { ...box, baffles: [plate('across')] }],
    ['one that lies', { ...box, baffles: [{ normal: 'up', at: 0.25, min: [-0.5, -0.5, 0.25], max: [0.5, 0.5, 0.25], holes: [] }] }],
    ['one in a slice', { ...box, motion: null, flat: true, size: [1, 2, 1], cells: [1, 64, 32], baffles: [{ ...plate('across', []), min: [-0.5, 0, 0], max: [0.5, 0, 0.35] }] }],
    ['one in a sphere', { ...withTankShape({ ...box, endTime: 5 }, { shape: 'sphere', radius: 1 }), level: 1, cells: [32, 32, 32], baffles: [plate('along', [{ centre: [0, 0, 0.6], radius: 0.3 }])] }],
    ['one in a round tank', { ...round, baffles: [plate('along', [{ centre: [0, 0, 0.6], radius: 0.3 }])] }],
  ] as Array<[string, TankForm]>)('%s: as the program prints it', async (_, f) => {
    if (!EXE) return
    const own = await tankOwn(f, EXE)
    const { longest: T, ways } = await printed(f)
    expect(own).toMatchObject({ longest: T, plain: [], ...ways })
    expect(ways).not.toBeNull()
    // A plate makes no swing faster; one with a small hole that stands across it makes it far slower.
    for (const d of ['along', 'across'] as const) {
      const bare = tankPeriods(f)[d]
      if (bare !== null) expect(ways![d]!).toBeGreaterThan((f.baffles.some((b) => b.normal === d) ? 1.1 : 0.98) * bare)
    }
    if (f.flat) expect(ways!.along).toBeNull()
    // The press gives the program's own number for the direction the plate stands in, and the other is as it was.
    if (f.baffles.length === 1 && f.baffles[0].normal === 'along') {
      expect(Math.abs(own!.across! / tankPeriods(f).across! - 1)).toBeLessThan(0.02)
      expect(withTankOwnPeriod(f, 'pitch', 0, own).motion!.moves.pitch[0].period).toBe(Number(T.toPrecision(3)))
      expect(tankShortRun(f, own)!.own).toBe(T)
    }
  })
  it('without a plate the program prints what the form has already, and is not asked', async () => {
    if (!EXE) return
    expect(await tankOwn(box, EXE)).toBeNull()
    expect(Math.abs((await printed(box)).longest / tankOwnPeriods(box).longest! - 1)).toBeLessThan(1e-4)
  })
  it('tank_read counts them; the page is not kept waiting; without a program all is as before', async () => {
    const f = { ...box, baffles: [plate('along')] }
    const file = 'cases/plated.jsonc'
    await fsp.writeFile(path.join(ws.root, file), newTankCase(f))
    const codes = (r: unknown) => ((r as { data: TankCaseReply }).data.notes).map((n) => n.code)
    const none = await runTool('tank_read', { path: file }, ctx(path.join(ws.root, 'nothing')))
    expect(codes(none)).toContain('platesPeriod')
    if (!EXE) return
    const has = ctx(path.dirname(EXE))
    expect(codes(await readTank(file, has))).toContain('platesPeriod')
    const told = await runTool('tank_read', { path: file }, has)
    expect(codes(told)).toEqual(expect.arrayContaining(['platesCounted', 'shortRun']))
    expect((told.data as TankCaseReply).summary!.ownPeriod_s).toMatchObject({ along: Number((await printed(f)).longest.toPrecision(4)), plates: 'counted, by ofgpu-ultrafast' })
  })

  it('GUI-20 C587: the results judge a hit and average the forces by the period with the plates, and say which it was', async () => {
    const f: TankForm = { ...box, loads: { about: null, patches: null }, motion: null, baffles: [plate('along'), plate('across')] }
    await fsp.writeFile(path.join(ws.root, 'cases', 'hits.jsonc'), newTankCase(f))
    const dir = path.join(ws.root, 'cases', 'hits_ultrafast')
    await fsp.mkdir(dir, { recursive: true })
    const head = ['F', 'M', 'frictionF', 'frictionM'].flatMap((k) => ['x', 'y', 'z'].map((c) => k + c)).concat(['groundFx', 'groundFy', 'groundFz', 'balanceFx', 'balanceFy', 'balanceFz'])
    // A peak of 0.2 s, once: longer than a tenth of the bare tank's period, shorter than a tenth of that with the plates.
    const n = Array.from({ length: 3000 }, (_, i) => i / 100)
    await fsp.writeFile(path.join(dir, 'tankLoads.csv'), `t,${head.join(',')}\n${n.map((t) => [t, 0, 0, -8000 - 4000 * Math.exp(-(((t - 9) / 0.12) ** 2)), ...head.slice(3).map(() => 0)].join(',')).join('\n')}\n`)
    await fsp.writeFile(path.join(dir, 'tankHistory.csv'), `t,cx,cy,cz\n${n.map((t) => `${t},1,1,1`).join('\n')}\n`)
    const of = async (binDir: string | null) => (await tankResults('cases/hits.jsonc', ctx(binDir))).data as TankResultsReply
    const plain = await of(path.join(ws.root, 'nothing'))
    expect([plain.ownPeriod, plain.results[0].loads!.balance!.window, plain.results[0].loads!.force.impact]).toEqual(['plain', tankOwnPeriods(f).longest, null])
    if (!EXE) return
    const has = await of(path.dirname(EXE))
    const { longest, ways } = await printed(f)
    expect([0.1 * tankPeriods(f).across! < 0.2, 0.1 * Math.min(ways!.along!, ways!.across!) > 0.2]).toEqual([true, true])
    expect([has.ownPeriod, has.results[0].loads!.balance!.window, has.results[0].loads!.force.impact]).toEqual(['counted', longest, 'short'])
    expect(JSON.stringify((await runTool('tank_results', { path: 'cases/hits.jsonc' }, ctx(path.dirname(EXE)))).data)).toMatch(/own period with the plates/)
  })
  it('GUI-20 C589: a program built anew in the same place is asked again', async () => {
    if (!EXE) return
    const f = { ...box, baffles: [plate('along')] }
    const copy = path.join(ws.root, path.basename(EXE))
    await fsp.copyFile(EXE, copy)
    const first = await tankOwn(f, copy)
    expect(first).not.toBeNull()
    expect(await tankOwn(f, copy)).toBe(first)
    await fsp.writeFile(copy, 'no program any more')
    expect(await tankOwn(f, copy)).toBeNull()
    await fsp.copyFile(EXE, copy)
    expect(await tankOwn(f, copy)).toEqual(first)
  })
})
