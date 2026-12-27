// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-23: ofgpu-vof with each step as one graph (-graph, SPEC-LIT 81.16): whether the program here has the option, for which
// tank the studio takes it, and the time told for it.
import { spawnSync } from 'node:child_process'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { newTankCase, newTankForm, withTankEvaporation, type RunSpeed, type TankCaseReply } from '@cfd/shared'
import { afterAll, beforeAll, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { findBinary } from '../runs/dispatch.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { vofKnows } from '../runs/vofNames.js'
import type { ToolContext } from './context.js'
import { applyRunSetting, resetRunDrafts } from './guiRun.js'
import { runTool } from './index.js'
import { expectedRun } from './runExpected.js'
import { readTank } from './tank.js'

const BIN = process.env.OFGPU_BIN_DIR ?? null
const VOF = findBinary({ binDir: BIN, workspaceRoot: REPO_ROOT }, 'ofgpu-vof')
const form = withTankEvaporation({ ...newTankForm(), loads: null }, false)
let ws: TempWorkspace
let ctx: ToolContext
let speeds: RunSpeed[] = []
beforeAll(async () => {
  ws = await makeWorkspace()
  const runs = { ...fakeRuns(), speeds: () => speeds }
  ctx = { config: { ...ws.config, demo: true }, hub: fakeHub(), runs, datasets: fakeDatasets(), sessionId: 'graph', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', effort: 'high', notifyOnRunEnd: true, locale: 'en' }, toolUseId: 'toolu_1' }
  await fsp.writeFile(path.join(ws.root, 'cases', 'plain.jsonc'), newTankCase(form))
  await fsp.writeFile(path.join(ws.root, 'cases', 'backward.jsonc'), newTankCase(form).replace('"Euler"', '"backward"'))
})
afterAll(() => ws.cleanup())

const NAME = 'ofgpu-vof: vof.fluid: "?" is not a fluid known here; the fluids are "nitrogen"'
it('one question tells both, the name and the option; an older program is asked again without the option', async () => {
  const asked: string[] = []
  const program = (answers: Record<string, string>) => async (_exe: string, args: string[]) => (asked.push(args.join(' ')), answers[args.join(' ')] ?? '')
  const of = async (name: string, answers: Record<string, string>) => {
    const exe = path.join(ws.root, `${name}.exe`)
    await fsp.writeFile(exe, name)
    return vofKnows(exe, program(answers))
  }
  expect(await of('new', { '-noWrite -graph': NAME })).toEqual({ names: true, graph: true })
  expect(asked.splice(0)).toEqual(['-noWrite -graph'])
  expect(await of('older', { '-noWrite -graph': 'ofgpu-vof: unknown option -graph', '-noWrite': NAME })).toEqual({ names: true, graph: false })
  expect(asked.splice(0)).toEqual(['-noWrite -graph', '-noWrite'])
  expect(await of('oldest', { '-noWrite -graph': 'ofgpu-vof: unknown option -graph', '-noWrite': 'unknown field `fluid`, expected one of' })).toEqual({ names: false, graph: false })
  expect(await of('silent', {})).toEqual({ names: null, graph: null })
  expect(await vofKnows(null)).toEqual({ names: null, graph: null })
})

it('the tank page and the assistant are told where "Accurate" takes -graph: by the case, the build and the program', async () => {
  const told = async (file: string, of = ctx) => ((await readTank(`cases/${file}.jsonc`, of)).data as TankCaseReply).accurateGraph
  expect([await told('plain'), await told('backward')]).toEqual([true, false])
  const read = await runTool('tank_read', { path: 'cases/plain.jsonc' }, ctx)
  expect(read.data).toMatchObject({ accurateGraph: true })
  applyRunSetting({ type: 'set_run_setting', precision: 'single' } as never, ctx)
  expect(await told('plain')).toBe(false)
  resetRunDrafts()
  const here = (binDir: string | null) => ({ ...ctx, config: { ...ctx.config, demo: false, binDir } })
  expect(await told('plain', here(null))).toBe(false)
  if (VOF && BIN) expect(await told('plain', here(BIN))).toBe((await vofKnows(VOF)).graph === true)
})

it('the program here takes with -graph what it is given with it: a tank without evaporation and one with', async () => {
  if (!VOF || !(await vofKnows(VOF)).graph) return
  for (const heat of [false, true]) {
    const file = path.join(ws.root, 'cases', `taken${heat}.jsonc`)
    await fsp.writeFile(file, newTankCase({ ...withTankEvaporation(form, heat), cells: [8, 8, 8], endTime: 0.02 }))
    const r = spawnSync(VOF, [file, '-graph', '-noWrite'], { encoding: 'utf8' })
    expect([r.status, /CUDA graphs: \d+ recorded and kept, (\d+) launched/.exec(r.stdout)?.[1]], r.stderr).toEqual([0, expect.stringMatching(/^[1-9]/)])
  }
}, 60_000)

it('the time told for a run with -graph is that of such runs, or without them that of the runs without it', async () => {
  const n = form.cells.reduce((a, b) => a * b)
  const run = (step: number, graph: boolean): RunSpeed => ({ program: 'ofgpu-vof', card: 'a card', cells: n, steps: 100, step, rest: 1, tank: { round: false, heat: false, pressure: 'DIC', ...(graph ? { graph } : {}) }, endTime: null })
  const told = async (graph: boolean, ...s: RunSpeed[]) => {
    speeds = s
    return expectedRun({ binary: 'ofgpu-vof', casePath: 'cases/plain.jsonc', args: graph ? [{ flag: '-graph', value: true }] : [] }, ctx)
  }
  const [slow, fast] = [await told(false, run(0.2, false)), await told(true, run(0.05, true))]
  expect(slow!.quiet / fast!.quiet).toBeGreaterThan(3)
  expect(await told(true, run(0.05, true), run(0.2, false))).toEqual(fast)
  expect(await told(false, run(0.05, true), run(0.2, false))).toEqual(slow)
  expect(await told(true, run(0.2, false))).toEqual(slow)
  expect(await told(false, run(0.05, true))).toBeNull()
})
