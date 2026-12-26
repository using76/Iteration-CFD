// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-10 on the server: the assistant begins a tank from a cargo as the form does, the file it writes is an ordinary case
// that case_validate and the program's own -check take, and the fluids in the table of examples are the program's.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { TANK_EXAMPLE_IDS, tankExample, type TankSaveReply } from '@cfd/shared'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { getCaseSchema } from '../registry/schema.js'
import { findBinary } from '../runs/dispatch.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { setSchemaValidator, validateCaseText } from './case.js'
import type { ToolContext } from './context.js'
import { runTool } from './index.js'
import { saveTank, tankSet } from './tank.js'
import { setTankFluidProgram, tankFluidAt } from './tankFluid.js'

const EXE = findBinary({ binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }, 'ofgpu-ultrafast', 'single')
let ws: TempWorkspace
let ctx: ToolContext
const set = (over: Record<string, unknown>) => runTool('tank_set', { ...Object.fromEntries(Object.keys(tankSet.schema.shape).map((k) => [k, null])), create: true, ...over }, ctx)

beforeAll(async () => {
  ws = await makeWorkspace()
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  setSchemaValidator((json) => schema.validate(json))
  setTankFluidProgram(() => EXE)
  ctx = { config: { ...ws.config, demo: false, binDir: EXE ? path.dirname(EXE) : null }, hub: fakeHub(), runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', locale: 'ko' } } as never
})
afterAll(async () => {
  setTankFluidProgram(() => null)
  setSchemaValidator(null)
  await ws.cleanup()
})

describe('tank_set begins from a cargo', () => {
  it.each(TANK_EXAMPLE_IDS)('%s: the form’s own tank, with its published and its chosen numbers told apart, in a case without a fault', async (example) => {
    const at = `cases/${example}.jsonc`
    const r = await set({ path: at, example })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    const data = r.data as TankSaveReply & { startedFrom: { published: string[]; ourChoice: string[]; cautions: string[]; whatItIs: string } }
    const { form } = tankExample(example)
    const wrote = { ...data.form!, fluid: { ...data.form!.fluid!, named: false } }
    expect(wrote).toEqual({ ...form, name: example })
    expect(data.startedFrom.published.length + data.startedFrom.ourChoice.length).toBe(tankExample(example).facts.length)
    expect(data.startedFrom.published.every((l) => /https:/.test(l))).toBe(true)
    expect([data.startedFrom.whatItIs, ...data.startedFrom.cautions].join(' ')).toMatch(/그 배나 그 실험이 아니며/)
    const text = await fsp.readFile(path.join(ws.root, at), 'utf8')
    // C441: the file says what it began from, and a later save keeps it.
    const facts = tankExample(example).facts
    expect(data.begunFrom).toMatchObject({ example, published: { length: facts.filter((f) => f.by.length).length }, ourChoice: { length: facts.filter((f) => !f.by.length).length } })
    const later = (await saveTank({ path: at, form: { ...data.form!, endTime: 70 }, baseHash: data.hash, create: false }, ctx)).data as TankSaveReply
    expect([later.edited, later.begunFrom]).toEqual([['/run/endTime'], data.begunFrom])
    const report = await validateCaseText(text, at, ws.root)
    expect(report.errors).toEqual([])
    if (EXE) expect([data.check!.ran, data.check!.ok, data.check!.lines.filter((l) => !data.check!.ok && l)]).toEqual([true, true, []])
  })

  it('what the user states goes over the example; an example is no change of a tank that is there', async () => {
    const r = await set({ path: 'cases/fuller.jsonc', example: 'shipHydrogen', fillPercent: 90, endTime_s: 100 })
    const f = (r.data as TankSaveReply).form!
    expect([f.radius, f.level! > tankExample('shipHydrogen').form.level!, f.endTime, f.wall.kind, f.fluid!.name]).toEqual([4.4, true, 100, 'outside', 'parahydrogen'])
    expect((await set({ path: 'cases/fuller.jsonc', create: false, example: 'labNitrogen' })).error?.message).toMatch(/example begins a new tank/)
  })

  it.skipIf(!EXE)('the numbers of the fluids are the program’s', async () => {
    for (const id of TANK_EXAMPLE_IDS) {
      const { named: _, ...t } = tankExample(id).form.fluid!
      expect(await tankFluidAt(EXE, t.name, t.pressure)).toEqual({ table: t })
    }
  })
})
