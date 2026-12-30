// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-24: a closed tank and buoyancy in ofgpu-vof (SPEC-LIT 20.21): what the check says of such a case with a schema that has the
// keys and with one that has not, what an ofgpu-vof is asked to know them by, what is started on it, and what the tank page is
// told. Held against the two programs where they are built.
import { spawnSync } from 'node:child_process'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { newTankCase, newTankForm, withTankClosed, withTankEvaporation, type TankCaseReply, type TankForm } from '@cfd/shared'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { parseJsonc } from '../formats/casejsonc.js'
import { loadCaseSchema } from '../registry/schema.js'
import { findBinary } from '../runs/dispatch.js'
import { createRunManager } from '../runs/manager.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { vofKnows, type VofKnows } from '../runs/vofNames.js'
import { setSchemaValidator, validateCaseText } from './case.js'
import { readTank } from './tank.js'
import type { ToolContext } from './context.js'

const at = { binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }
const VOF = findBinary(at, 'ofgpu-vof')
const FAST = findBinary(at, 'ofgpu-ultrafast', 'single')

type J = Record<string, any>
let ws: TempWorkspace
const schemas: Record<'old' | 'new', ReturnType<typeof loadCaseSchema>> = {} as never
/** docs/schema/case-1.json without the keys of 20.21 and with them, whichever of the two is in the tree. */
async function schemaOf(knows: boolean): Promise<ReturnType<typeof loadCaseSchema>> {
  const s = JSON.parse(await fsp.readFile(path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json'), 'utf8')) as J
  const n = (type: string) => ({ type: [type, 'null'] })
  const [vof, phase] = [s.$defs.JsonVof, s.$defs.JsonVofPhase]
  if (knows) {
    s.$defs.JsonGasVent = { type: 'object', additionalProperties: false, required: ['setPressure'], properties: { mode: n('string'), setPressure: { type: 'number' } } }
    s.$defs.JsonGasSpace = { type: 'object', additionalProperties: false, properties: { pressure: n('number'), vent: { anyOf: [{ $ref: '#/$defs/JsonGasVent' }, { type: 'null' }] } } }
    Object.assign(vof.properties, { buoyancy: n('boolean'), gasSpace: { anyOf: [{ $ref: '#/$defs/JsonGasSpace' }, { type: 'null' }] } })
    phase.properties.beta = n('number')
  } else for (const [o, k] of [[vof, 'buoyancy'], [vof, 'gasSpace'], [phase, 'beta']] as const) delete o.properties[k]
  const file = path.join(ws.root, `case-${knows}.json`)
  await fsp.writeFile(file, JSON.stringify(s))
  return loadCaseSchema([file])
}
const use = (which: 'old' | 'new') => setSchemaValidator((json) => schemas[which].validate(json))

const box: TankForm = { ...withTankEvaporation(newTankForm(), true), cells: [8, 8, 8], motion: null, loads: null, endTime: 0.01 }
const shut = withTankClosed(box, true)
const docOf = (f: TankForm): J => parseJsonc(newTankCase(f)).json as J
const lee = (c: J) => (c.vof.phaseChange = { model: 'Lee', TSat: 77.355, latentHeat: 199200, rEvap: 0.1, rCond: 0.1 })
const warm = (c: J) => { c.vof.buoyancy = true; c.vof.phases[0].beta = 0.005 }
beforeAll(async () => {
  ws = await makeWorkspace()
  schemas.old = await schemaOf(false)
  schemas.new = await schemaOf(true)
})
afterAll(async () => {
  setSchemaValidator(null)
  await ws.cleanup()
})

/** [name, the tank, the change, the place and the words, who runs it] */
type Row = [string, TankForm, (c: J) => void, string, string, 'both' | 'fast' | 'none']
const ROWS: Row[] = [
  ['closed', shut, () => {}, '', '', 'both'],
  ['closed, with a vent', shut, (c) => (c.vof.gasSpace.vent = { setPressure: 1.5e5, mode: 'hold' }), '', '', 'both'],
  ['closed and buoyant', shut, warm, '', '', 'both'],
  ['buoyant under an open top', box, warm, '', '', 'both'],
  ['closed, nothing said of the layer', shut, (c) => delete c.vof.phaseChange.layer, '', '', 'both'],
  ['closed, heat through the walls', { ...shut, wall: { kind: 'flux', q: 50 } }, () => {}, '', '', 'both'],
  ['two outer passes', shut, (c) => (c.numerics.algorithm.outerCorrectors = 2), '/numerics/algorithm/outerCorrectors', 'a closed tank takes one; its gas is booked once a step', 'fast'],
  ['written for the fast program alone', shut, (c) => delete c.numerics, '/numerics', 'missing field `numerics`', 'fast'],
  ['a wall with an outside', { ...shut, wall: { kind: 'outside', h: 0.1, TInf: 300 } }, () => {}, '/patches/0/T', 'externalConvection', 'fast'],
  ['its pressure held under a closed top', { ...box, top: 'closed' }, () => {}, '/vof/phaseChange', 'this case has none (a sealed domain)', 'fast'],
  ['the layer left to the cells', shut, (c) => (c.vof.phaseChange.layer = 'none'), '/vof/phaseChange/layer', '"none" beside vof.gasSpace, whose surface needs "age"', 'none'],
  ['kinetics', shut, (c) => Object.assign(c.vof.phaseChange, { kinetics: 'Tanasawa', sigma: 0.5, molarMass: 0.028 }), '/vof/phaseChange/kinetics', '"Tanasawa" beside vof.gasSpace, which holds the surface at the saturation of its pressure ("none")', 'none'],
  ['Lee', shut, lee, '/vof/gasSpace', 'the pressure of a closed tank follows from its heat; it needs vof.phaseChange, model InterfaceHeat', 'none'],
  ['Lee and buoyancy', box, (c) => (lee(c), warm(c)), '/vof/buoyancy', 'it needs vof.phaseChange, model InterfaceHeat', 'none'],
  ['a vent that says nothing', shut, (c) => (c.vof.gasSpace.vent = {}), '/vof/gasSpace/vent/setPressure', 'missing', 'none'],
  ['a vent below the start', shut, (c) => (c.vof.gasSpace.vent = { setPressure: 1e5 }), '/vof/gasSpace/vent/setPressure', '100000 Pa; the tank starts above it, at 101325 Pa', 'none'],
]
const judge = async (f: TankForm, edit: (c: J) => void) => {
  const c = docOf(f)
  edit(c)
  const text = JSON.stringify(c, null, 1)
  await fsp.writeFile(path.join(ws.root, 'cases', 'row.jsonc'), text)
  return validateCaseText(text, 'cases/row.jsonc', ws.root)
}

describe('the check of a closed or buoyant case', () => {
  it('with a schema that has the keys: both programs are suggested, and what either refuses is said in its words', async () => {
    use('new')
    const gas = VOF !== null && (await vofKnows(VOF)).gas === true
    for (const [name, f, edit, pointer, words, runs] of ROWS) {
      const r = await judge(f, edit)
      expect([name, r.ok, r.ok && r.suggestedDrivers.includes('ofgpu-vof'), r.ok && r.suggestedDrivers.includes('ofgpu-ultrafast')]).toEqual([name, runs !== 'none', runs === 'both', runs !== 'none'])
      const said = runs === 'none' ? r.errors : r.warnings
      if (words) expect([name, said.filter((w) => w.pointer === pointer).map((w) => w.message).join(' | ')]).toEqual([name, expect.stringContaining(words)])
      // One thing is wrong, and one thing is told.
      if (runs === 'none') expect([name, r.errors.map((e) => e.pointer)]).toEqual([name, [pointer]])
      expect([name, [...r.errors, ...r.warnings].filter((w) => /gasSpace|buoyancy|beta/.test(w.pointer) && /only ofgpu-ultrafast|older/.test(w.message))]).toEqual([name, []])
      const ran = (exe: string, args: string[]) => spawnSync(exe, [path.join(ws.root, 'cases', 'row.jsonc'), ...args], { encoding: 'utf8', cwd: ws.root, windowsHide: true, timeout: 60_000 })
      if (gas) {
        const p = ran(VOF!, ['-noWrite', '-endTime', '1e-4'])
        expect([name, p.status === 0]).toEqual([name, runs === 'both'])
        if (runs !== 'both' && words !== 'missing') expect([name, p.stderr]).toEqual([name, expect.stringContaining(words)])
      }
      if (FAST) expect([name, ran(FAST, ['-check']).status === 0]).toEqual([name, runs !== 'none'])
    }
  }, 180_000)

  it('with an older schema: a warning that says which ofgpu-vof reads the key, and only the fast program is suggested', async () => {
    use('old')
    const r = await judge(shut, warm)
    expect([r.errors, r.suggestedDrivers.includes('ofgpu-ultrafast'), r.suggestedDrivers.includes('ofgpu-vof')]).toEqual([[], true, false])
    for (const pointer of ['/vof/gasSpace', '/vof/buoyancy', '/vof/phases/0/beta']) expect(r.warnings.find((w) => w.pointer === pointer)?.message).toMatch(/ofgpu-ultrafast reads this key.*ofgpu-vof from SPEC-LIT 20\.21 on.*older/)
  })

  it('the layer left to the cells in a tank whose pressure is held is for ofgpu-vof alone', async () => {
    use('new')
    const r = await judge(box, (c) => (c.vof.phaseChange.layer = 'none'))
    expect([r.ok, r.suggestedDrivers.includes('ofgpu-vof'), r.suggestedDrivers.includes('ofgpu-ultrafast')]).toEqual([true, true, false])
    expect(r.warnings.find((w) => w.pointer === '/vof/phaseChange/layer')?.message).toContain('ofgpu-ultrafast\'s surface layer is "age" always')
    if (FAST) expect(spawnSync(FAST, [path.join(ws.root, 'cases', 'row.jsonc'), '-check'], { encoding: 'utf8', windowsHide: true }).stderr).toContain('ofgpu-ultrafast\'s surface layer is "age" always')
  })
})

describe('what the ofgpu-vof of this computer knows', () => {
  const GAS = 'ofgpu-vof: vof.gasSpace.?: unknown field `?`, expected `pressure` or `vent`'
  const NAMED = 'ofgpu-vof: vof.gasSpace: unknown field `gasSpace`, expected one of `phases`, `fluid`, `pressure`'
  const OLD = 'ofgpu-vof: vof.fluid: unknown field `fluid`, expected one of `phases`'
  const NO_GRAPH = 'ofgpu-vof: unknown option -graph'
  it('one question tells the name, the closed tank and the option of each of its generations', async () => {
    const of = async (name: string, answers: string[]): Promise<[VofKnows, string[]]> => {
      const exe = path.join(ws.root, `${name}.exe`)
      await fsp.writeFile(exe, name)
      const asked: string[] = []
      return [await vofKnows(exe, async (_exe, args) => answers[asked.push(args.join(' ')) - 1] ?? ''), asked]
    }
    expect(await of('closes', [GAS])).toEqual([{ names: true, graph: true, gas: true }, ['-noWrite -graph']])
    expect(await of('graph', [NAMED])).toEqual([{ names: true, graph: true, gas: false }, ['-noWrite -graph']])
    expect(await of('named', [NO_GRAPH, NAMED])).toEqual([{ names: true, graph: false, gas: false }, ['-noWrite -graph', '-noWrite']])
    expect(await of('oldest', [NO_GRAPH, OLD])).toEqual([{ names: false, graph: false, gas: false }, ['-noWrite -graph', '-noWrite']])
    expect(await of('silent', [])).toEqual([{ names: null, graph: null, gas: null }, ['-noWrite -graph']])
    expect(await vofKnows(null)).toEqual({ names: null, graph: null, gas: null })
  })

  /** A program that says nothing of the keys counts as one that has them: its own words then stand. */
  const manager = (knows: VofKnows) => createRunManager({ config: { ...ws.config, demo: false }, dispatch: () => { throw new Error('reached the program') }, vofKnows: async () => knows })
  const start = async (runs: Awaited<ReturnType<typeof manager>>, binary: string, casePath: string, args: Array<{ flag: string; value: string | boolean }> = []) => runs.start({ binary, casePath, positionals: [], args, label: null }).then(async (r) => (await runs.wait(r.id, { maxMs: 5000 }), runs.get(r.id)?.error ?? 'ran'), (e: Error) => e.message)
  it('ofgpu-vof is started on a closed or buoyant tank where it knows the keys; an older one is refused with what to do', async () => {
    await fsp.writeFile(path.join(ws.root, 'cases', 'shut.jsonc'), newTankCase(shut))
    await fsp.writeFile(path.join(ws.root, 'cases', 'warm.jsonc'), newTankCase({ ...box, buoyancy: true, beta: 0.005 }))
    await fsp.writeFile(path.join(ws.root, 'cases', 'outside.jsonc'), newTankCase({ ...shut, wall: { kind: 'outside', h: 0.1, TInf: 300 } }))
    const all = { names: true, graph: true, gas: true }
    const [knows, silent, old] = [await manager(all), await manager({ names: null, graph: null, gas: null }), await manager({ ...all, gas: false })]
    try {
      for (const runs of [knows, silent]) for (const c of ['shut', 'warm']) expect(await start(runs, 'ofgpu-vof', `cases/${c}.jsonc`)).not.toMatch(/vof\.gasSpace|vof\.buoyancy/)
      expect(await start(old, 'ofgpu-vof', 'cases/shut.jsonc')).toMatch(/closes its tank \(vof\.gasSpace\), which the ofgpu-vof on this computer is too old to run: build it anew .*or run ofgpu-ultrafast.*-fine/i)
      expect(await start(old, 'ofgpu-vof', 'cases/warm.jsonc')).toMatch(/has buoyancy \(vof\.buoyancy\), which the ofgpu-vof on this computer is too old to run/)
      // The check refuses the two whatever ofgpu-vof can do (docs/17 C609), and a wall of the fast program stays one.
      for (const runs of [knows, old]) for (const c of ['shut', 'warm']) expect(await start(runs, 'ofgpu-ultrafast-verify', `cases/${c}.jsonc`, [{ flag: '-with', value: 'ofgpu-vof' }])).toMatch(/ofgpu-ultrafast-verify does not compare with ofgpu-vof yet.*-fine.*run ofgpu-vof by itself/i)
      // What the check hands ofgpu-vof in an open tank it does not in a closed one: that way on is not named.
      const seaway = docOf(shut)
      seaway.vof.motion = { centre: [1, 0.5, 0], spectrum: { Hs: 4, Tp: 9, heading: 90, rao: 'ship.rao', seed: 1 } }
      await fsp.writeFile(path.join(ws.root, 'cases', 'seaway.jsonc'), JSON.stringify(seaway))
      const mixed = docOf(shut)
      mixed.vof.phaseChange.mixing = 'waves'
      await fsp.writeFile(path.join(ws.root, 'cases', 'mixed.jsonc'), JSON.stringify(mixed))
      for (const [c, key] of [['seaway', 'spectrum'], ['mixed', 'mixing']]) {
        const words = await start(knows, 'ofgpu-vof', `cases/${c}.jsonc`)
        expect(words).toMatch(new RegExp(`${key}.*ofgpu-ultrafast alone reads.*-fine`))
        expect(words).not.toContain('-with ofgpu-vof')
      }
      expect(await start(knows, 'ofgpu-vof', 'cases/outside.jsonc')).toMatch(/has a wall that ofgpu-ultrafast alone knows/)
    } finally {
      for (const r of [knows, silent, old]) await r.shutdown()
    }
  })

  it('the tank page and the assistant are told; by the program that is built here', async () => {
    const ctx = (binDir: string | null, demo: boolean): ToolContext => ({ config: { ...ws.config, demo, binDir }, hub: fakeHub(), runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 'gas', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', effort: 'high', notifyOnRunEnd: true, locale: 'en' }, toolUseId: 'toolu_1' })
    await fsp.writeFile(path.join(ws.root, 'cases', 'shut.jsonc'), newTankCase(shut))
    const read = async (c: ToolContext) => (await readTank('cases/shut.jsonc', c)).data as TankCaseReply
    const demo = await read(ctx(null, true))
    expect([demo.accurateGas, demo.accurateGraph, demo.summary?.onlyFastSolver]).toEqual([true, false, null])
    // A case written for the fast program has not all that the accurate one needs.
    const lacks = async (edit: (c: J) => void) => {
      const c = docOf(shut)
      edit(c)
      await fsp.writeFile(path.join(ws.root, 'cases', 'lacks.jsonc'), JSON.stringify(c))
      return ((await readTank('cases/lacks.jsonc', ctx(null, true))).data as TankCaseReply).accurateLacks
    }
    expect([demo.accurateLacks, await lacks((c) => { delete c.numerics; delete c.physics.fluid; delete c.run.deltaT; delete c.vof.sigma })]).toEqual([[], ['numerics', 'physics.fluid', 'run.deltaT', 'vof.sigma']])
    if (!VOF) return
    const here = await read(ctx(path.dirname(VOF), false))
    const gas = (await vofKnows(VOF)).gas !== false
    expect([here.accurateGas, here.summary?.onlyFastSolver, here.notes.find((n) => n.code === 'closed')?.en.includes('older one')]).toEqual([gas, gas ? null : 'closed', !gas])
  })
})
