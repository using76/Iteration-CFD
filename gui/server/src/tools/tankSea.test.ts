// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-09 part C: a sea on the server - the ship's files of a workspace, the program's words on the ship before anything is
// saved or run, a save that refuses a file that is not there, and ofgpu-vof, which gets a sea through verify alone. One
// list of wrong seas is held against the program itself (`-check`) where it is built.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { newTankForm, TANK_RAO_FORMAT, tankMapArgs, type TankCaseReply, type TankForm, type TankMapCheck, type TankSaveReply, type TankSeaReply, withTankSea } from '@cfd/shared'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { getCaseSchema } from '../registry/schema.js'
import { findBinary } from '../runs/dispatch.js'
import { createRunManager } from '../runs/manager.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { setSchemaValidator, validateCaseText } from './case.js'
import type { ToolContext } from './context.js'
import { changeTank, checkTank, readTank, saveTank } from './tank.js'
import { setTankFluidProgram } from './tankFluid.js'
import { checkTankMap } from './tankMap.js'
import { tankSea } from './tankSea.js'

const EXE = findBinary({ binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }, 'ofgpu-ultrafast', 'single')
// Made-up numbers of no ship, from 0 to 180 degrees.
const RAO = [0, 90, 180].flatMap((b) => [3, 6, 9, 12, 25].map((T) => `${T} ${b}  0.1 0.2 0.3  ${b === 90 ? 1 : 0.1} ${b === 90 ? 0.1 : 0.5} 0  0 90 0 -90 90 0`)).join('\n')

let ws: TempWorkspace
let ctx: ToolContext
const form = (over: Parameters<typeof withTankSea>[1] = {}): TankForm => {
  const f = { ...newTankForm(), endTime: 90 }
  return { ...f, motion: withTankSea(f, { Hs: 3, Tp: 9, heading: 90, rao: 'ships/a.txt', ...over }) }
}
const ask = async (f: TankForm, at = 'cases/new.jsonc') => (await tankSea({ path: at, form: f }, ctx)).data as TankSeaReply

beforeAll(async () => {
  ws = await makeWorkspace()
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  setSchemaValidator((json) => schema.validate(json))
  setTankFluidProgram(() => EXE)
  ctx = { config: { ...ws.config, demo: false, binDir: EXE ? path.dirname(EXE) : null }, hub: fakeHub(), runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', locale: 'en' } } as unknown as ToolContext
  await fsp.mkdir(path.join(ws.root, 'cases', 'ships'))
  await fsp.mkdir(path.join(ws.root, 'cases', 'x_jsonc'))
  for (const [at, text] of [['cases/ships/a.txt', RAO], ['cases/ships/form.txt', TANK_RAO_FORMAT], ['short.csv', RAO.split('\n').slice(0, 14).join('\n')], ['notes.txt', 'nothing of a ship'], ['cases/x_jsonc/c.txt', RAO]]) await fsp.writeFile(path.join(ws.root, at), text)
})
afterAll(async () => {
  setTankFluidProgram(() => null)
  setSchemaValidator(null)
  await ws.cleanup()
})

it('lists the files that are, or nearly are, a ship’s; no others, and none of a result folder', async () => {
  const r = await ask(form({ rao: null }))
  expect(r.files.map((f) => [f.name, f.rao?.headings ?? f.fault?.en])).toEqual([['ships/a.txt', [0, 90, 180]], ['ships/form.txt', [90]], ['../short.csv', expect.stringMatching(/every heading/)]])
  expect(r.files[1].rao?.madeUp).toBe(true)
  expect(r).toMatchObject({ ship: null, said: null, refused: null })
  expect((await ask(form({ rao: 'gone.txt' }))).ship).toMatchObject({ rao: null, fault: { ko: '이 자리에 파일이 없습니다.' } })
})

it('no file, no run: neither the save nor a run of the program goes on', async () => {
  const save = (f: TankForm) => saveTank({ path: 'cases/none.jsonc', form: f, baseHash: null, create: true }, ctx)
  expect(await save(form({ rao: null }))).toMatchObject({ ok: false, error: { message: expect.stringMatching(/without the file nothing is run/) } })
  expect(await save(form({ rao: 'gone.txt' }))).toMatchObject({ ok: false, error: { message: expect.stringMatching(/gone\.txt: There is no such file/) } })
})

it('the assistant states a sea as a person does', () => {
  const f = changeTank(newTankForm(), { sea: { Hs_m: 5, Tp_s: 11, heading_deg: 180, rao: 'ships/a.txt', seed: 2 }, pivotHeight_m: -4 })
  expect(f.motion).toMatchObject({ pivot: [0, 0, -4], table: null, sea: { Hs: 5, Tp: 11, heading: 180, rao: 'ships/a.txt', seed: 2 }, moves: { roll: [] } })
  expect(changeTank(f, { motion: [{ move: 'roll', amplitude: 2, period_s: 5, phase_deg: 0 }] }).motion).toMatchObject({ sea: null, moves: { roll: [{ period: 5 }] } })
})

describe.skipIf(!EXE)('with the program', () => {
  it('says how the ship moves before the tank is saved, and the same of the saved tank and of its map', async () => {
    const r = await ask(form())
    expect(r.refused).toBeNull()
    expect(r.said!.peaks).toBe(10)
    expect(r.said!.significant.roll).toBeGreaterThan(1)
    expect(r.said!.acceleration).toBeGreaterThan(0.05)
    expect(r.lines.join('\n')).toMatch(/JONSWAP[^]*peak periods long/)
    const saved = await saveTank({ path: 'cases/sea.jsonc', form: form(), baseHash: null, create: true }, ctx)
    expect(saved.ok).toBe(true)
    const { check, schemaErrors, form: back } = saved.data as TankSaveReply
    expect([check.ok, schemaErrors]).toEqual([true, []])
    expect(back!.motion!.sea).toEqual(form().motion!.sea)
    for (const said of [`roll ${r.said!.significant.roll.toFixed(3)} degrees`, `apart: ${r.said!.acceleration.toFixed(3)} m/s2`]) expect(check.lines.join('\n')).toContain(said)
    const map = (await checkTankMap({ path: 'cases/sea.jsonc', over: ['vof.motion.spectrum.seed=1,2,3', 'vof.motion.spectrum.heading=90,120,200'] }, ctx)).data as TankMapCheck
    expect(map).toMatchObject({ runs: 9, bad: 3, sea: { significant: r.said!.significant } })
    expect(((await readTank('cases/sea.jsonc', ctx)).data as TankCaseReply).form!.motion).toEqual(form().motion)
  })
  it('gives the program’s own words where it refuses: a heading or waves that the file has not', async () => {
    expect((await ask(form({ heading: 200 }))).refused).toMatch(/200 degrees.*not extrapolated/)
    expect((await ask(form({ Tp: 30 }))).refused).toMatch(/% of the wave's energy lies at periods outside/)
  })
  it('case_validate refuses the seas the program refuses, and warns that ofgpu-vof does not read one', async () => {
    const text = await fsp.readFile(path.join(ws.root, 'cases', 'sea.jsonc'), 'utf8')
    const ROWS: Array<[string, string, string]> = [
      ['as it is', '"Hs": 3', '"Hs": 3'], ['Hs zero', '"Hs": 3', '"Hs": 0'], ['no Tp', '"Tp": 9,', ''], ['no heading', '"heading": 90,', ''], ['waves the ship’s file has not (C431)', '"Tp": 9', '"Tp": 30'], ['a heading outside', '"heading": 90', '"heading": 181'], ['the edge', '"heading": 90', '"heading": 180'], ['another key', '"Hs": 3', '"Hs": 3, "hs": 3'],
      ['gamma 0.5', '"Hs": 3', '"Hs": 3, "gamma": 0.5'], ['gamma 1', '"Hs": 3', '"Hs": 3, "gamma": 1'], ['seed 1.5', '"Hs": 3', '"Hs": 3, "seed": 1.5'], ['seed 0', '"Hs": 3', '"Hs": 3, "seed": 0'], ['seed below zero', '"Hs": 3', '"Hs": 3, "seed": -1'], ['a short sea', '"Hs": 3', '"Hs": 3, "duration": 50'], ['a long sea', '"Hs": 3', '"Hs": 3, "duration": 500'],
      ['no file named', '"rao": "ships/a.txt"', '"gamma": 3'], ['a file that is not there', 'ships/a.txt', 'ships/b.txt'], ['a broken file', 'ships/a.txt', '../short.csv'], ['no point', '"centre"', '"x"'], ['beside a table', '"spectrum"', '"table": "a.txt", "spectrum"'], ['ramp zero', '"spectrum"', '"rampTime": 0, "spectrum"'], ['ramp below zero', '"spectrum"', '"rampTime": -1, "spectrum"'],
    ]
    const apart: string[] = []
    for (const [name, from, to] of ROWS) {
      expect(text, name).toContain(from)
      const changed = text.replace(from, to)
      await fsp.writeFile(path.join(ws.root, 'cases', 'row.jsonc'), changed)
      const program = await checkTank(path.join(ws.root, 'cases', 'row.jsonc'), ctx)
      const ours = await validateCaseText(changed, 'cases/row.jsonc', ws.root)
      if (program.ok !== !ours.errors.length) apart.push(`${name}: the program ${program.ok ? 'takes' : 'refuses'} it (${program.lines.at(-1)}), the studio says ${JSON.stringify(ours.errors)}`)
      if (name === 'as it is') expect(ours.warnings).toContainEqual({ pointer: '/vof/motion/spectrum', message: expect.stringMatching(/only ofgpu-ultrafast.*as a table from ofgpu-ultrafast-verify/) })
    }
    expect(apart).toEqual([])
  })
  it('case_validate gives the program’s own words on the ship in the sea, and says so where there is no program to ask (C431)', async () => {
    const far = (await fsp.readFile(path.join(ws.root, 'cases', 'sea.jsonc'), 'utf8')).replace('"Tp": 9', '"Tp": 30')
    const at = '/vof/motion/spectrum'
    expect((await validateCaseText(far, 'cases/far.jsonc', ws.root)).errors).toEqual([{ pointer: at, message: expect.stringMatching(/% of the wave's energy lies at periods outside/) }])
    // One the form cannot show, with a graded mesh, is asked for just the same.
    const hand = far.replace('"kind": "cartesian",', '"kind": "cartesian", "grading": [1, 1, 1],')
    expect(hand).not.toBe(far)
    expect((await validateCaseText(hand, 'cases/far.jsonc', ws.root)).errors).toContainEqual({ pointer: at, message: expect.stringMatching(/% of the wave's energy/) })
    setTankFluidProgram(() => null)
    try {
      const r = await validateCaseText(far, 'cases/far.jsonc', ws.root)
      expect([r.errors, r.warnings.filter((w) => w.pointer === at && /not checked/.test(w.message)).length]).toEqual([[], 1])
    } finally {
      setTankFluidProgram(() => EXE)
    }
  })
  it('ofgpu-vof is not started on a sea by itself; a check against it is, and so is a map', async () => {
    const runs = await createRunManager({ config: ws.config, dispatch: () => { throw new Error('not spawned in this test') } })
    try {
      const start = (binary: string, args: ReturnType<typeof tankMapArgs>) => runs.start({ binary, casePath: 'cases/sea.jsonc', positionals: [], args, label: null })
      await expect(start('ofgpu-vof', [])).rejects.toThrow(/moves its tank by a sea.*-with ofgpu-vof/)
      await runs.wait((await start('ofgpu-ultrafast-verify', [{ flag: '-with', value: 'ofgpu-vof' }])).id, { maxMs: 5000 })
      await runs.wait((await start('ofgpu-ultrafast-map', tankMapArgs(['vof.motion.spectrum.seed=1,2'], 'vof', 'en'))).id, { maxMs: 5000 })
      expect(runs.list()).toHaveLength(2)
    } finally {
      await runs.shutdown()
    }
  })
})
