// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-09 part B: the map of many conditions on the server - what stands on disk and how far a run is, -check asked of
// the program itself (no card), and a row opened as a case of its own.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { TANK_MAP_BINARY, tankMapArgs, type RunInfo, type TankCaseReply, type TankMapCheck, type TankMapReply } from '@cfd/shared'
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { parseJsonc } from '../formats/casejsonc.js'
import { getCaseSchema } from '../registry/schema.js'
import { buildArgv, findBinary } from '../runs/dispatch.js'
import { createRunManager } from '../runs/manager.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { setSchemaValidator } from './case.js'
import type { ToolContext } from './context.js'
import { readTank } from './tank.js'
import { setTankFluidProgram } from './tankFluid.js'
import { checkTankMap, openMapRow, tankMap } from './tankMap.js'

const EXE = findBinary({ binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }, 'ofgpu-ultrafast', 'single')
const OVER = ['fill=0.25,0.5', 'roll.period=4,8']
const HEAD = 'run,fill,roll.period,trust,warnings,evaporatedMass,error'
const ROWS = ['0,0.25,4,yes,,0.01,', '1,0.25,8,no,surfaceBroke,0.02,', '2,0.5,4,failed,,,the reason', '3,0.5,8,yes,,0.03,']

let ws: TempWorkspace
let ctx: ToolContext
let runs: RunInfo[]
let log: string[]
const T0 = Date.parse('2026-12-26T00:00:00Z')
const at = async (rel: string, minutes: number) => fsp.utimes(path.join(ws.root, rel), new Date(T0 + 6e4 * minutes), new Date(T0 + 6e4 * minutes))
const put = async (rel: string, text: string, minutes: number) => {
  await fsp.mkdir(path.dirname(path.join(ws.root, rel)), { recursive: true })
  await fsp.writeFile(path.join(ws.root, rel), text)
  await at(rel, minutes)
}
const run = (status: RunInfo['status'], minutes: number, over = OVER, more: string[] = []): RunInfo =>
  ({ id: `r${minutes}`, binary: TANK_MAP_BINARY, outputRoot: 'cases/t_map', status, startedAt: new Date(T0 + 6e4 * minutes).toISOString(), argv: ['map', 'cases/t.jsonc', ...over.flatMap((o) => ['-over', o]), ...more], logLines: log.length, error: null }) as unknown as RunInfo
const map = async () => (await tankMap('cases/t.jsonc', ctx)).data as TankMapReply

beforeAll(async () => {
  ws = await makeWorkspace()
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  setSchemaValidator((json) => schema.validate(json))
  setTankFluidProgram(() => EXE)
  const fake = fakeRuns()
  ctx = {
    config: { ...ws.config, demo: false, binDir: EXE ? path.dirname(EXE) : null }, hub: fakeHub(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads' },
    runs: { ...fake, list: () => runs, log: () => ({ lines: log.map((text, i) => ({ n: i + 1, text })) }) },
  } as unknown as ToolContext
})
afterAll(async () => {
  setTankFluidProgram(() => null)
  setSchemaValidator(null)
  await ws.cleanup()
})
beforeEach(async () => {
  runs = []
  log = []
  for (const f of await fsp.readdir(path.join(ws.root, 'cases'))) if (f.startsWith('t')) await fsp.rm(path.join(ws.root, 'cases', f), { recursive: true })
  await fsp.copyFile(path.join(REPO_ROOT, 'ultrafast-mode', 'cases', 'nitrogenTank.jsonc'), path.join(ws.root, 'cases', 't.jsonc'))
  await at('cases/t.jsonc', 0)
})

describe('what stands beside the case', () => {
  it('nothing, a running map, one that stopped, a whole one, and one of another tank', async () => {
    expect(await map()).toMatchObject({ state: 'none', table: null, stale: false, wanted: 0 })
    // It runs, and the table there is still that of an earlier map.
    await put('cases/t_map/map.csv', [HEAD, ...ROWS].join('\n'), 5)
    log = ['map of t: 4 runs of 10 s', '4 to run, 8 side by side; Ctrl-C keeps what is done', '[1/4] fill=0.25: x; about 2 min left']
    runs = [run('running', 10)]
    expect(await map()).toMatchObject({ state: 'running', table: null, wanted: 4, progress: { done: 1, total: 4, left: 120 }, asked: { over: OVER, verify: 'none' }, report: null })
    await put('cases/t_map/map.csv', [HEAD, ...ROWS.slice(0, 2)].join('\n'), 11)
    expect((await map()).table?.rows).toHaveLength(2)
    // Its rows are done and 60 lines of a check have pushed them out of what is read here: it does not wait for its turn (GUI-19).
    log = Array.from({ length: 80 }, (_, i) => `  step    ${100 * i}  t ${i}  dt 2.848e-2`)
    runs = [{ ...run('running', 10, OVER, ['-verify', '1', '-fine']), iter: 4, targetIter: 4 }]
    expect((await map()).progress).toEqual({ done: 4, total: 4, left: null, checking: true })
    // Stopped by hand: what is done stays, and it can go on.
    runs = [run('killed', 10)]
    expect(await map()).toMatchObject({ state: 'stopped', wanted: 4, progress: null, error: null })
    // Whole although the program ended with 1: one row failed.
    await put('cases/t_map/map.csv', [HEAD, ...ROWS].join('\n'), 12)
    await put('cases/t_map/map.md', '# Map', 12)
    runs = [run('failed', 10)]
    expect(await map()).toMatchObject({ state: 'whole', error: null, report: '# Map', stale: false })
    await at('cases/t.jsonc', 13)
    expect((await map()).stale).toBe(true)
  })

  it('a map that never began says why; a table without a run of the studio is shown', async () => {
    log = ['Error: something is wrong', '']
    runs = [run('failed', 10)]
    expect(await map()).toMatchObject({ state: 'stopped', table: null, error: 'Error: something is wrong' })
    runs = []
    await put('cases/t_map/map.csv', [HEAD, ...ROWS].join('\n'), 5)
    expect(await map()).toMatchObject({ state: 'whole', runId: null, asked: null, wanted: 4 })
  })

  // GUI-18; docs/17 C544.
  it('a map made outside the studio is asked for again by the command in its map.md, where that is of this table', async () => {
    const md = (over: string[]) => `# 지도: t\n\n\`command\`: \`ofgpu-ultrafast map D:\\\\work\\\\t.jsonc ${over.map((o) => `-over ${o}`).join(' ')} -cells 24 16 16 -maxCo 1\`\n`
    const asked = { over: OVER, verify: 'none', cells: [24, 16, 16], endTime: null, more: [{ flag: '-maxCo', value: '1' }] }
    await put('cases/t_map/map.csv', [HEAD, ...ROWS].join('\n'), 5)
    await put('cases/t_map/map.md', md(OVER), 5)
    expect(await map()).toMatchObject({ state: 'whole', runId: null, asked, wanted: 4 })
    // One that was stopped can go on.
    await put('cases/t_map/map.csv', [HEAD, ...ROWS.slice(0, 2)].join('\n'), 5)
    expect(await map()).toMatchObject({ state: 'stopped', asked, wanted: 4 })
    await put('cases/t_map/map.md', md(['fill=0.3,0.6', 'roll.period=4,8']), 5)
    expect(await map()).toMatchObject({ state: 'whole', asked: null })
    // The studio's own run is what counts, until a later map is made without it.
    await put('cases/t_map/map.csv', [HEAD, ...ROWS].join('\n'), 12)
    await put('cases/t_map/map.md', md(OVER), 12)
    runs = [{ ...run('done', 10, ['fill=0.25,0.5']), endedAt: new Date(T0 + 6e4 * 12).toISOString() }]
    expect((await map()).asked).toMatchObject({ over: ['fill=0.25,0.5'] })
    await at('cases/t_map/map.md', 20)
    expect(await map()).toMatchObject({ state: 'whole', runId: null, asked })
  })
})

it('the command line has every value, and a map with ofgpu-vof is refused for a tank it has no numbers of', async () => {
  const m = await createRunManager({ config: ws.config, dispatch: () => { throw new Error('not spawned in this test') } })
  try {
    const start = (verify: 'vof' | 'fine') => m.start({ binary: TANK_MAP_BINARY, casePath: 'cases/t.jsonc', positionals: [], args: tankMapArgs(OVER, verify, 'ko'), label: null })
    const r = await start('fine')
    expect(r.outputRoot).toBe('cases/t_map')
    const argv = buildArgv({ casePath: 'cases/t.jsonc', positionals: [], args: tankMapArgs(OVER, 'fine', 'ko', { cells: [24, 16, 16], endTime: 4 }) }, TANK_MAP_BINARY)
    expect(argv.join(' ')).toBe('cases/t.jsonc -over fill=0.25,0.5 -over roll.period=4,8 -cells 24 16 16 -endTime 4 -verify 3 -fine -lang ko')
    await m.wait(r.id, { maxMs: 5000 })
    await fsp.writeFile(path.join(ws.root, 'cases', 't.jsonc'), (await fsp.readFile(path.join(ws.root, 'cases', 't.jsonc'), 'utf8')).replace(/"motion"/, '"buoyancy": true, "motion"'))
    await expect(start('vof')).rejects.toThrow(/ofgpu-ultrafast/)
  } finally {
    await m.shutdown()
  }
})

describe.skipIf(!EXE)('with the program', () => {
  it('-check counts them, and says which cannot be run', async () => {
    const f = ((await readTank('cases/t.jsonc', ctx)).data as TankCaseReply).form!
    const move = Object.entries(f.motion!.moves).find(([, h]) => h.length === 1)![0]
    const check = async (over: string[]) => (await checkTankMap({ path: 'cases/t.jsonc', over }, ctx)).data as TankMapCheck
    expect(await check(['fill=0.25,0.5,0.75', `${move}.period=2,3`])).toMatchObject({ ran: true, ok: true, runs: 6, bad: 0 })
    // GUI-11: the tank standing still, for the times it evaporates more.
    expect(await check([`${move}.amplitude=0,3`])).toMatchObject({ ran: true, ok: true, runs: 2, bad: 0 })
    const bad = await check(['fill=0.5,1.5'])
    expect(bad.ok).toBe(false)
    expect(bad.lines.join(' ')).toMatch(/1\.5/)
    expect(await fsp.readdir(path.join(ws.root, 'cases'))).not.toContain('t_map')
  })

  it('a row opens as a file of its own: the row’s values and nothing else changed, the same file twice, never over another', async () => {
    const before = await fsp.readFile(path.join(ws.root, 'cases', 't.jsonc'), 'utf8')
    const f = ((await readTank('cases/t.jsonc', ctx)).data as TankCaseReply).form!
    const move = Object.entries(f.motion!.moves).find(([, h]) => h.length === 1)![0] as 'roll'
    const open = (axes: string[], values: number[]) => openMapRow({ path: 'cases/t.jsonc', axes, values }, ctx)
    const one = (await open(['fill', `${move}.period`], [0.25, 3.5])).data as { path: string; created: boolean }
    expect(one).toEqual({ path: `cases/t_fill0.25_${move}Period3.5.jsonc`, created: true })
    const g = ((await readTank(one.path, ctx)).data as TankCaseReply).form!
    expect(g.motion!.moves[move][0]).toEqual({ ...f.motion!.moves[move][0], period: 3.5 })
    expect(g.level! / g.size[2]).toBeCloseTo(0.25, 7)
    const text = await fsp.readFile(path.join(ws.root, one.path), 'utf8')
    const lines = [before, text].map((t) => t.replace(/\r\n/g, '\n').split('\n'))
    expect(lines[0].length).toBe(lines[1].length)
    expect(lines[0].filter((l, i) => l !== lines[1][i]).length).toBeLessThanOrEqual(3)
    expect(parseJsonc(text).errors ?? []).toEqual([])
    expect(await fsp.readFile(path.join(ws.root, 'cases', 't.jsonc'), 'utf8')).toBe(before)
    expect((await open(['fill', `${move}.period`], [0.25, 3.5])).data).toEqual({ ...one, created: false })
    await fsp.writeFile(path.join(ws.root, one.path), `${text}// mine\n`)
    expect((await open(['fill', `${move}.period`], [0.25, 3.5])).data).toEqual({ path: one.path.replace('.jsonc', '_2.jsonc'), created: true })
    expect(await fsp.readFile(path.join(ws.root, one.path), 'utf8')).toContain('// mine')
    expect((await open(['vof.pressure'], [1e5])).error?.message).toMatch(/does not show vof\.pressure/)
  })
})
