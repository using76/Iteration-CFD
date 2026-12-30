// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-22 (docs/17 C601): a folder of dictionaries that names its fluid, as case_validate judges it and as ofgpu-vof does; and an
// ofgpu-vof from before SPEC-LIT 20.20 named before a run is made of such a folder.
import { spawnSync } from 'node:child_process'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { findBinary } from '../runs/dispatch.js'
import { createRunManager } from '../runs/manager.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { vofKnows } from '../runs/vofNames.js'
import type { ToolContext } from './context.js'
import { runTool } from './index.js'
import { setTankFluidProgram, tankFluidRanges } from './tankFluid.js'

const at = { binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }
const [VOF, MESHER, FAST] = [findBinary(at, 'ofgpu-vof'), findBinary(at, 'ofgpu-generate-mesh'), findBinary(at, 'ofgpu-ultrafast', 'single')]
const knows = MESHER !== null && (await vofKnows(VOF)).names === true
const table = (await tankFluidRanges(FAST)) !== null

const HEAD = 'FoamFile { version 2.0; format ascii; class dictionary; object transportProperties; }\n'
const PHASES = 'phases (water air);\nwater { rho 998.2; mu 1.002e-03; }\nair { rho 1.2; mu 1.8e-05; }\nsigma 0.0728;\n'
type Row = [name: string, text: string, key: string | null, words: string, needsTable?: boolean]
const ROWS: Row[] = [
  ['no name', PHASES, null, ''],
  ['a name and its pressure', `${PHASES}fluid nitrogen;\npressure 101325;`, null, ''],
  ['a name in quotes and a pressure with its dimensions', `${PHASES}fluid "nitrogen";\npressure pressure [1 -1 -2 0 0 0 0] 101325;`, null, ''],
  ['the entries of a block are not those of the file', `${PHASES}other { fluid helium; pressure x; }`, null, ''],
  ['what a comment says is not stated', `${PHASES}// fluid helium;\n/* pressure 1; */`, null, ''],
  ['a name nobody knows', `${PHASES}fluid helium;\npressure 101325;`, 'fluid', '"helium" is not a fluid known here; the fluids are "nitrogen"'],
  ['a pressure alone', `${PHASES}pressure 101325;`, 'pressure', 'belongs to fluid, which the case does not state'],
  ['a name alone', `${PHASES}fluid nitrogen;`, 'pressure', 'missing; fluid needs the absolute pressure of the tank, Pa'],
  ['a pressure in a word', `${PHASES}fluid nitrogen;\npressure ambient;`, 'pressure', '"ambient"; it is a number, Pa, absolute'],
  ['under the triple point', `${PHASES}fluid carbonDioxide;\npressure 101325;`, 'pressure', 'no liquid below the triple point; the range of carbonDioxide is', true],
  ['above 0.9 of the critical temperature', `${PHASES}fluid nitrogen;\npressure 3e6;`, 'pressure', 'the range of nitrogen is', true],
]

let ws: TempWorkspace
let ctx: ToolContext
const DIR = 'cases/dam'
const put = (text: string, file = 'transportProperties') => fsp.writeFile(path.join(ws.root, DIR, 'constant', file), HEAD + text)
type Reply = { ok: boolean; errors: Array<{ pointer: string; message: string }>; warnings: Array<{ pointer: string }>; suggestedDrivers: string[] }
const validate = async () => (await runTool('case_validate', { path: DIR }, ctx)).data as Reply
const vofSays = (): string | null => {
  const r = spawnSync(VOF!, [path.join(ws.root, DIR), '-endTime', '0.0002', '-noWrite'], { encoding: 'utf8', windowsHide: true, timeout: 60_000 })
  return r.status === 0 ? null : `${r.stdout}\n${r.stderr}`
}
beforeAll(async () => {
  ws = await makeWorkspace()
  ctx = { config: { ...ws.config, demo: false, binDir: null }, hub: fakeHub(), runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', locale: 'en' } } as unknown as ToolContext
  if (knows) expect(spawnSync(MESHER!, ['damBreak', path.join(ws.root, DIR), '12', '8', '1']).status).toBe(0)
  else {
    for (const d of ['0', 'system', 'constant/polyMesh']) await fsp.mkdir(path.join(ws.root, DIR, d), { recursive: true })
    await fsp.writeFile(path.join(ws.root, DIR, '0', 'alpha.water'), '')
    await fsp.writeFile(path.join(ws.root, DIR, 'constant', 'polyMesh', 'boundary'), 'walls\n{\n    type wall;\n}\n')
  }
})
afterAll(async () => {
  setTankFluidProgram(() => null)
  await ws.cleanup()
})

describe('a folder that names its fluid (C601)', () => {
  it('is judged as ofgpu-vof judges it, in its words', async () => {
    setTankFluidProgram(() => FAST)
    for (const [name, text, key, words, needsTable] of ROWS) {
      if (needsTable && !table) continue
      await put(text)
      const r = await validate()
      expect([name, r.ok, r.errors]).toEqual([name, key === null, key === null ? [] : [{ pointer: `/constant/transportProperties/${key}`, message: expect.stringContaining(words) }]])
      expect([name, r.suggestedDrivers]).toEqual([name, ['ofgpu-vof']])
      if (!knows) continue
      const said = vofSays()
      expect([name, said]).toEqual([name, key === null ? null : expect.stringContaining(`constant/transportProperties: ${key}: `)])
      if (key !== null) expect([name, said]).toEqual([name, expect.stringContaining(words)])
    }
  }, 120_000)

  it('is a two-phase case by the name alone, and is not guessed at where the table or a file is out of reach', async () => {
    const alpha = path.join(ws.root, DIR, '0', 'alpha.water')
    await put('fluid nitrogen;\npressure 101325;')
    await fsp.rename(alpha, path.join(ws.root, DIR, '0', 'gone'))
    expect((await validate()).suggestedDrivers).toEqual(['ofgpu-vof'])
    await fsp.rename(path.join(ws.root, DIR, '0', 'gone'), alpha)
    setTankFluidProgram(() => null)
    const r = await validate()
    expect([r.ok, r.warnings.map((w) => w.pointer)]).toEqual([true, ['/constant/transportProperties/fluid']])
    await put(`${PHASES}#include "more"\nfluid helium;\npressure 1;`)
    expect((await validate()).errors).toEqual([])
  })

  it('the program reads physicalProperties where transportProperties is not there', async () => {
    const plain = path.join(ws.root, DIR, 'constant', 'transportProperties')
    await fsp.rm(plain)
    await put(`${PHASES}fluid helium;\npressure 1;`, 'physicalProperties')
    expect((await validate()).errors.map((e) => e.pointer)).toEqual(['/constant/physicalProperties/fluid'])
    if (knows) expect(vofSays()).toContain('constant/physicalProperties: fluid: "helium" is not a fluid known here')
    await fsp.rm(path.join(ws.root, DIR, 'constant', 'physicalProperties'))
  }, 60_000)

  it('an older ofgpu-vof is named before the run, for a folder with a name alone', async () => {
    const start = async (reads: boolean | null, text: string) => {
      await put(text)
      const runs = await createRunManager({ config: { ...ws.config, demo: false }, dispatch: () => { throw new Error('not spawned in this test') }, vofKnows: async () => ({ names: reads, graph: reads, gas: reads }) })
      try {
        return await runs.start({ binary: 'ofgpu-vof', casePath: DIR, args: [], positionals: [], label: null, sessionId: null } as never).then((r) => String(r.status), (e: Error) => e.message)
      } finally {
        await runs.shutdown()
      }
    }
    const named = `${PHASES}fluid nitrogen;\npressure 101325;`
    const old = await start(false, named)
    for (const words of ['constant/transportProperties names its fluid (fluid)', 'too old to read', 'cargo build --release', 'ofgpu-ultrafast fluid nitrogen 101325']) expect(old).toContain(words)
    for (const [reads, text] of [[true, named], [null, named], [false, PHASES]] as const) expect(await start(reads, text)).not.toContain('too old')
  })
})
