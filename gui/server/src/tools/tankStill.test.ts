// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-11: the same tank standing still. What is written beside the case, which runs may be held against each other, and
// that nothing is left of a run that was stopped.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { newTankCase, newTankForm, TANK_MAP_BINARY, tankExtent, tankOtherWayPath, type TankMapReply, tankStillPath, withTankMixing, type RunInfo, type TankForm, type TankResultsReply } from '@cfd/shared'
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { parseJsonc } from '../formats/casejsonc.js'
import type { ToolContext } from './context.js'
import { tankResults, tankResultsTool } from './tank.js'
import { tankMap } from './tankMap.js'
import { startTankTwin, startTankStill } from './tankStill.js'

let ws: TempWorkspace
let ctx: ToolContext
let runs: RunInfo[]
let end: (status: RunInfo['status']) => void
const T0 = Date.parse('2026-12-26T00:00:00Z')
const CASE = 'cases/t.jsonc'
const TWIN = tankStillPath(CASE)
const file = (rel: string) => path.join(ws.root, rel)
const there = (rel: string) => fsp.stat(file(rel)).then(() => true, () => false)
const put = async (rel: string, text: string, minutes: number, numerics = 13) => {
  await fsp.mkdir(path.dirname(file(rel)), { recursive: true })
  if (rel.endsWith('tankHistory.csv')) await put(rel.replace('tankHistory.csv', 'program.json'), JSON.stringify({ numerics }), minutes)
  await fsp.writeFile(file(rel), text)
  await fsp.utimes(file(rel), new Date(T0 + 6e4 * minutes), new Date(T0 + 6e4 * minutes))
}
const NAME = 'ofgpu-ultrafast 0.1.0 numerics 13'
const table = (mass: number, end = 1) => `t,liquidVolume,evaporatedMass,breakingLoss\n0,1,0,0\n${end},1,${mass},0\n`
const form = (change: Partial<TankForm> = {}): TankForm => ({ ...newTankForm(), endTime: 1, ...change })
let count = 0
const run = (casePath: string, minutes: number, argv: string[] = [], status: RunInfo['status'] = 'done'): RunInfo =>
  ({ id: `r${++count}`, binary: 'ofgpu-ultrafast', casePath, outputRoot: casePath.replace(/\.jsonc$/, '_ultrafast'), status, startedAt: new Date(T0 + 6e4 * minutes).toISOString(), argv: [casePath, ...argv], logLines: 0, endTime: 1, error: null }) as unknown as RunInfo
const still = async () => ((await tankResults(CASE, ctx)).data as TankResultsReply).still
/** The moving tank, run whole. */
const moving = async (mass: number, f = form()) => {
  await put(CASE, newTankCase(f), 0)
  await put('cases/t_ultrafast/tankHistory.csv', table(mass), 2 + ++count / 100)
}

beforeAll(async () => {
  ws = await makeWorkspace()
  const fake = fakeRuns()
  ctx = {
    config: { ...ws.config, demo: false, binDir: null }, hub: fakeHub(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', locale: 'ko' },
    runs: {
      ...fake, list: () => runs, get: (id: string) => runs.find((r) => r.id === id), log: () => ({ lines: [] }),
      start: async (o: { casePath: string; args: Array<{ flag: string; value: string }> }) => {
        const r = run(o.casePath, 5, o.args.flatMap((a) => [a.flag, ...String(a.value).split(' ')]), 'running')
        runs.push(r)
        return r
      },
      wait: (id: string) => new Promise((resolve) => { end = (status) => { const r = runs.find((x) => x.id === id)!; r.status = status; resolve(r) } }),
    },
  } as unknown as ToolContext
})
afterAll(() => ws.cleanup())
beforeEach(async () => {
  runs = []
  for (const f of await fsp.readdir(file('cases'))) if (/^[tu]/.test(f)) await fsp.rm(file(`cases/${f}`), { recursive: true })
})

describe('the same tank standing still', () => {
  it('is written beside the case in a folder of its own, the same but for the motion, with the options of the moving run', async () => {
    await moving(0.3)
    runs = [run(CASE, 1, ['-write', '0.1', '-cells', '10', '20', '20', '-maxCo', '1'])]
    expect(await still()).toMatchObject({ state: 'missing', moved: 0.3, said: null })
    const before = await fsp.readFile(file(CASE), 'utf8')
    expect((await startTankStill({ path: CASE }, ctx)).ok).toBe(true)
    expect(await fsp.readFile(file(CASE), 'utf8')).toBe(before)
    const [mine, twin] = [parseJsonc(before).json, parseJsonc(await fsp.readFile(file(TWIN), 'utf8')).json] as Array<{ $schema?: string; vof: Record<string, unknown> }>
    expect(twin.vof.motion).toBeUndefined()
    expect({ ...twin, vof: { ...twin.vof, motion: mine.vof.motion }, $schema: mine.$schema }).toEqual(mine)
    expect(runs[1].argv.slice(1)).toEqual(['-cells', '10', '20', '20', '-maxCo', '1'])
    expect(await still()).toMatchObject({ state: 'running', runId: runs[1].id })
    expect((await startTankStill({ path: CASE }, ctx)).error?.message).toMatch(/already/)
    end('done')
  })

  it('gives the ratio once it is whole, and none for another state of the case, other options or a run that is not at its end', async () => {
    await moving(0.6)
    await startTankStill({ path: CASE }, ctx)
    await put(TWIN.replace('.jsonc', '_ultrafast/tankHistory.csv'), table(0.3), 6)
    await fsp.utimes(file(TWIN), new Date(T0 + 2e5), new Date(T0 + 2e5))
    end('done')
    const q = await still()
    expect([q!.state, q!.still, q!.moved, q!.said!.ratio]).toEqual(['there', 0.3, 0.6, 2])
    expect(q!.source).toBe('cases/t_still/standingStill_ultrafast/tankHistory.csv')
    const told = (await tankResultsTool.run({ path: CASE }, ctx)).data as { besideStandingStill: { say: { ko: string } } }
    expect(told.besideStandingStill.say.ko).toBe('가만히 있을 때의 약 2배')
    // One of the two by an earlier version of the program: they are not held against each other.
    await put(TWIN.replace('.jsonc', '_ultrafast/tankHistory.csv'), table(0.3), 6, 9)
    expect(await still()).toMatchObject({ state: 'old', said: null })
    await put(TWIN.replace('.jsonc', '_ultrafast/tankHistory.csv'), table(0.3), 6)
    // Another motion of the same tank: the twin still serves. Another fill: it does not.
    const own = form()
    await moving(0.9, { ...own, motion: { ...own.motion!, moves: { ...own.motion!.moves, roll: [{ amplitude: 1, period: 3, phase: 0 }] } } })
    expect((await still())!.said!.ratio).toBe(3)
    await moving(0.9, form({ level: 0.25 }))
    expect(await still()).toMatchObject({ state: 'old', said: null })
    await moving(0.6)
    runs = [run(CASE, 1, ['-maxCo', '1']), ...runs]
    expect((await still())!.state).toBe('old')
    runs.shift()
    await put(TWIN.replace('.jsonc', '_ultrafast/tankHistory.csv'), table(0.3, 0.5), 6)
    expect((await still())!.state).toBe('missing')
    await put('cases/t_ultrafast/tankHistory.csv', table(0.6, 0.5), 2)
    expect((await still())!.state).toBe('wait')
    await fsp.utimes(file(CASE), new Date(T0 + 6e5), new Date(T0 + 6e5))
    expect((await still())!.state).toBe('changed')
  })

  it('leaves nothing behind when its run is stopped, and nobody else’s file is taken away', async () => {
    await moving(0.3)
    await put('cases/t_still/notes.txt', 'mine', 0)
    for (const status of ['killed', 'failed'] as const) {
      await startTankStill({ path: CASE }, ctx)
      await put(TWIN.replace('.jsonc', '_ultrafast/tankHistory.csv'), table(0.1, 0.2), 6)
      end(status)
      // The case is the last to go.
      await expect.poll(() => there(TWIN)).toBe(false)
      expect([await there(TWIN.replace('.jsonc', '_ultrafast')), await there('cases/t_still/notes.txt'), await there(CASE), await there('cases/t_ultrafast/tankHistory.csv')]).toEqual([false, true, true, true])
    }
    await fsp.rm(file('cases/t_still/notes.txt'))
    await startTankStill({ path: CASE }, ctx)
    end('killed')
    await expect.poll(() => there('cases/t_still')).toBe(false)
  })

  it('another case of the folder that is this tank without its motion serves as well', async () => {
    await moving(0.6)
    await put('cases/u.jsonc', newTankCase(form({ motion: null, name: 'other', loads: null })), 0)
    await put('cases/u_ultrafast/tankHistory.csv', table(0.2), 2)
    expect(await still()).toMatchObject({ state: 'there', source: 'cases/u_ultrafast/tankHistory.csv', still: 0.2 })
    await put('cases/u.jsonc', newTankCase(form({ motion: null, cells: [30, 20, 20] })), 0)
    expect((await still())!.state).toBe('missing')
  })

  it('a condition of its own map with an amplitude of 0 serves too, and every other gets the figure; a map of another fill does not', async () => {
    await moving(0.6)
    const f = form()
    const move = Object.entries(f.motion!.moves).find(([, h]) => h.length === 1)![0]
    const fill = f.level! / tankExtent(f)[2]
    const head = `run,fill,${move}.amplitude,trust,warnings,evaporatedMass,time,error,program`
    const over = [`fill=${fill}`, `${move}.amplitude=0,4`]
    const drawn = async (at: number) => put('cases/t_map/map.csv', [head, `0,${at},0,yes,,0.2,1,,${NAME}`, `1,${at},4,yes,,0.5,1,,${NAME}`].join('\n'), 3 + ++count / 100)
    await drawn(fill)
    runs = [{ id: 'm', binary: TANK_MAP_BINARY, outputRoot: 'cases/t_map', status: 'done', startedAt: new Date(T0 + 12e4).toISOString(), argv: ['map', CASE, ...over.flatMap((o) => ['-over', o])], logLines: 0, error: null } as unknown as RunInfo]
    expect(await still()).toMatchObject({ state: 'there', source: 'cases/t_map/map.csv', still: 0.2, said: { ratio: 3 } })
    expect(((await tankMap(CASE, ctx)).data as TankMapReply).table!.rows.map((r) => r.figures.timesStill)).toEqual([undefined, 2.5])
    await drawn(fill / 2)
    expect((await still())!.state).toBe('missing')
  })

  it('there is no question without evaporation or without motion', async () => {
    for (const f of [form({ evaporation: null }), form({ motion: null })]) {
      await moving(0.3, f)
      expect(await still()).toBeNull()
      expect((await startTankStill({ path: CASE }, ctx)).ok).toBe(false)
      expect(await there('cases/t_still')).toBe(false)
    }
  })
})

// GUI-16 3: the same tank with vof.phaseChange.mixing the other way round.
describe('with what waves mix and without', () => {
  const OTHER = tankOtherWayPath(CASE)
  const ways = async () => ((await tankResults(CASE, ctx)).data as TankResultsReply).ways
  const mixed = (mass: number) => `t,liquidVolume,evaporatedMass,breakingLoss,layerMixing\n0,1,0,0,1\n1,1,${mass},0,3\n`
  const start = () => startTankTwin('mixing', { path: CASE }, ctx)

  it('the twin is the case with the switch turned, the motion kept, in a folder of its own', async () => {
    await moving(0.3)
    runs = [run(CASE, 1, ['-write', '0.1', '-maxCo', '1'])]
    expect(await ways()).toMatchObject({ state: 'missing', on: false, own: { mass: 0.3 }, range: null })
    const alone = ((await tankResultsTool.run({ path: CASE }, ctx)).data as { runs: Array<Record<string, unknown>> }).runs[0]
    expect([alone.evaporatedMass_kg, 'thisRunAlone' in alone]).toEqual([0.3, false])
    const before = await fsp.readFile(file(CASE), 'utf8')
    expect((await start()).ok).toBe(true)
    expect(await fsp.readFile(file(CASE), 'utf8')).toBe(before)
    const [mine, twin] = [parseJsonc(before).json, parseJsonc(await fsp.readFile(file(OTHER), 'utf8')).json] as Array<{ $schema?: string; vof: { phaseChange: object } }>
    expect(twin).toEqual({ ...mine, $schema: twin.$schema, vof: { ...mine.vof, phaseChange: { ...mine.vof.phaseChange, mixing: 'waves' } } })
    expect(runs[1].argv.slice(1)).toEqual(['-maxCo', '1'])
    expect(await ways()).toMatchObject({ state: 'running', runId: runs[1].id })
    expect((await start()).error?.message).toMatch(/already/)
    // The two twins are two runs: the still one is not asked to wait for this.
    expect((await still())!.state).toBe('missing')
    end('killed')
    await expect.poll(() => there('cases/t_mixing')).toBe(false)
  })

  it('gives the range once both are whole, whichever way the case has it, and tells the assistant', async () => {
    await moving(0.2)
    await start()
    await put(OTHER.replace('.jsonc', '_ultrafast/tankHistory.csv'), mixed(0.5), 6)
    await fsp.utimes(file(OTHER), new Date(T0 + 2e5), new Date(T0 + 2e5))
    end('done')
    expect(await ways()).toMatchObject({ state: 'there', on: false, source: 'cases/t_mixing/otherWay_ultrafast/tankHistory.csv', range: { same: false, mass: [0.2, 0.5] } })
    const told = (await tankResultsTool.run({ path: CASE }, ctx)).data as { withAndWithoutWaveMixing: { say: { en: string } }; runs: Array<Record<string, unknown>> }
    expect(told.withAndWithoutWaveMixing).toMatchObject({ say: { en: 'The two runs give an evaporated mass from 0.2 to 0.5 kg.' }, sayWithIt: { en: 'The two are no bounds: the true value can be larger than both.' }, evaporatedMass_kg: [0.2, 0.5], meanEvaporation_kg_per_h: [720, 1800], why: expect.stringMatching(/nothing was measured in a ship/) })
    // GUI-17: the run's own figures are the range too, and what it gave alone is named as that.
    expect(told.runs[0]).toMatchObject({ evaporatedMass_kg: { from: 0.2, to: 0.5 }, meanEvaporation_kg_per_h: { from: 720, to: 1800 }, thisRunAlone: { evaporatedMass_kg: 0.2, meanEvaporation_kg_per_h: 720, note: expect.stringMatching(/one of the two runs/) } })
    // Another motion is another tank here.
    const own = form()
    await moving(0.2, { ...own, motion: { ...own.motion!, moves: { ...own.motion!.moves, roll: [{ amplitude: 1, period: 3, phase: 0 }] } } })
    expect(await ways()).toMatchObject({ state: 'old', range: null })
    // The case with the switch on: a neighbour without it is its other way.
    await put(CASE, newTankCase(withTankMixing(form(), true)), 0)
    await put('cases/t_ultrafast/tankHistory.csv', mixed(0.5), 2 + ++count / 100)
    await put('cases/u.jsonc', newTankCase(form({ name: 'other' })), 0)
    await put('cases/u_ultrafast/tankHistory.csv', table(0.49), 2)
    expect(await ways()).toMatchObject({ state: 'there', on: true, source: 'cases/u_ultrafast/tankHistory.csv', range: { same: true, mass: [0.49, 0.5] } })
    const r = (await tankResults(CASE, ctx)).data as TankResultsReply
    expect(r.results[0].mixing).toEqual({ mean: 3, most: 3 })
    expect(((await tankResultsTool.run({ path: CASE }, ctx)).data as typeof told).runs[0].waveMixing).toMatchObject({ meanTimes: 3, mostTimes: 3 })
  })

  it('is no question of a tank that stands still, evaporates nothing, or would not take the switch', async () => {
    const e = form().evaporation!
    for (const f of [form({ motion: null }), form({ evaporation: null }), form({ evaporation: { ...e, renewal: 'none' } })]) {
      await moving(0.3, f)
      expect(await ways()).toBeNull()
      expect((await start()).ok).toBe(false)
      expect(await there('cases/t_mixing')).toBe(false)
    }
  })
})
