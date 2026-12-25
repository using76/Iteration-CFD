// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-06: heat through a tank's walls in case_validate, the tank tools and the run manager. The wrong inputs are held
// against ofgpu-ultrafast itself (`-check`) where it is built.
import { spawnSync } from 'node:child_process'
import fsp from 'node:fs/promises'
import path from 'node:path'
import type { TankCaseReply, TankResultsReply, TankSaveReply } from '@cfd/shared'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { parseJsonc } from '../formats/casejsonc.js'
import { getCaseSchema } from '../registry/schema.js'
import { findBinary } from '../runs/dispatch.js'
import { createRunManager } from '../runs/manager.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { setSchemaValidator, validateCaseText } from './case.js'
import type { ToolContext } from './context.js'
import { runTool } from './index.js'
import { checkTank, tankResults, tankSet } from './tank.js'
import { setTankFluidProgram } from './tankFluid.js'

const EXE = findBinary({ binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }, 'ofgpu-ultrafast', 'single')
const SHIPPED = path.join(REPO_ROOT, 'ultrafast-mode', 'cases', 'warmHydrogenTank.jsonc')
/** The program is built and knows these walls: an older one refuses them. */
const knows = !!EXE && spawnSync(EXE, [SHIPPED, '-check'], { stdio: 'ignore' }).status === 0

type T = Record<string, unknown>
type Doc = T & { vof: T; patches: T[] }
let ws: TempWorkspace
let text: string
let ctx: ToolContext
beforeAll(async () => {
  ws = await makeWorkspace()
  text = (await fsp.readFile(SHIPPED, 'utf8')).replace(/\r\n/g, '\n')
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  setSchemaValidator((json) => schema.validate(json))
  setTankFluidProgram(() => EXE)
  ctx = { config: { ...ws.config, demo: false, binDir: EXE ? path.dirname(EXE) : null }, hub: fakeHub(), runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', overrides: {} } } as unknown as ToolContext
  await fsp.writeFile(path.join(ws.root, 'cases', 'warm.jsonc'), text)
})
afterAll(async () => {
  setTankFluidProgram(() => null)
  await ws.cleanup()
})

const out = { type: 'externalConvection', h: 0.05, TInf: 300 }
const held = { type: 'fixedValue', value: 21 }
const flux = { type: 'fixedFluxTemperature', q: 5 }
const own = { rhoCpDelta: 1200 }
const WALLS: Array<[string, unknown]> = [
  ['outside', out], ['h zero', { ...out, h: 0 }], ['h below zero', { ...out, h: -1 }], ['h in words', { ...out, h: 'x' }], ['h null', { ...out, h: null }], ['no h', { type: 'externalConvection', TInf: 300 }],
  ['TInf zero', { ...out, TInf: 0 }], ['no TInf', { type: 'externalConvection', h: 1 }], ['another key', { ...out, Tinf: 5 }], ['a value beside h', { ...out, value: 5 }],
  ['layer age', { ...out, layer: 'age' }], ['layer none', { ...out, layer: 'none' }], ['another layer', { ...out, layer: 'old' }], ['layer a number', { ...out, layer: 3 }], ['layer null', { ...out, layer: null }],
  ['own heat', { ...out, wall: own }], ['own heat and start', { ...out, wall: { ...own, TStart: 40 } }], ['start zero', { ...out, wall: { ...own, TStart: 0 } }], ['start null', { ...out, wall: { ...own, TStart: null } }],
  ['own heat zero', { ...out, wall: { rhoCpDelta: 0 } }], ['own heat below zero', { ...out, wall: { rhoCpDelta: -1 } }], ['own heat missing', { ...out, wall: {} }], ['own heat in words', { ...out, wall: { rhoCpDelta: '1' } }], ['another key of the wall', { ...out, wall: { ...own, mass: 1 } }],
  ['the wall a number', { ...out, wall: 5 }], ['the wall null', { ...out, wall: null }], ['the wall a list', { ...out, wall: [] }],
  ['held', held], ['held, by time', { ...held, layer: 'age' }], ['held, by cells', { ...held, layer: 'none' }], ['held, own heat', { ...held, wall: own }], ['held at zero', { type: 'fixedValue', value: 0, layer: 'age' }], ['held without a value', { type: 'fixedValue', layer: 'age' }],
  ['flux, own heat', { ...flux, wall: own }], ['flux, layer alone', { ...flux, layer: 'age' }], ['flux without q', { type: 'fixedFluxTemperature', wall: own }], ['a flux out', { type: 'fixedFluxTemperature', q: -5, wall: own }],
  ['insulated, own heat', { type: 'zeroGradient', wall: own, layer: 'none' }], ['insulated, layer alone', { type: 'zeroGradient', layer: 'age' }], ['insulated, both wrong', { type: 'zeroGradient', layer: 'x' }],
  ['an open side of its own', { type: 'inletOutlet', inletValue: 30, layer: 'age' }], ['another type', { type: 'robin', layer: 'age' }], ['another type, no layer', { type: 'robin' }], ['held at zero, plain', { type: 'fixedValue', value: 0 }], ['an open side, plain', { type: 'inletOutlet', inletValue: 30 }], ['no type', { layer: 'age' }], ['type a number', { type: 5, wall: own }],
]
const made = (wall: unknown, where: 'patches' | 'tank', rest?: (d: Doc) => void): string => {
  const d = structuredClone(parseJsonc(text).json) as Doc
  if (where === 'patches') d.patches[0].T = wall
  else {
    d.patches[0].T = { type: 'zeroGradient' }
    d.vof.tank = { shape: 'cylinder', axis: 'x', centre: [0.6, 0.4, 0.4], radius: 0.4, length: 1.2, T: wall }
  }
  rest?.(d)
  return JSON.stringify(d)
}

describe('case_validate', () => {
  it.skipIf(!knows)("refuses what ofgpu-ultrafast refuses of a wall, in its words, on the box's sides and round the tank, and takes what it takes", async () => {
    const missed: string[] = []
    let refused = 0
    const left = (['patches', 'tank'] as const).flatMap((where) => WALLS.map(([name, wall], i) => ({ where, name, wall, i })))
    // Four at a time: one after another they take minutes on a busy machine.
    const ask = async () => {
      for (let q = left.shift(); q; q = left.shift()) {
        const { where, name, wall, i } = q
        if (where === 'patches' && name.endsWith('plain')) continue
        const t = made(wall, where)
        const file = path.join(ws.root, 'cases', `w_${where}_${i}.jsonc`)
        await fsp.writeFile(file, t)
        const said = await checkTank(file, ctx)
        const mine = (await validateCaseText(t, 'cases/w.jsonc', ws.root)).errors
        const line = said.lines.map((l) => l.replace(/^ofgpu-ultrafast: /, '')).find((l) => /^(vof|patches)[.[]/.test(l)) ?? ''
        if ((mine.length === 0) !== said.ok) missed.push(`${where} ${name}: program ${said.ok ? 'takes it' : `says ${said.lines.join(' | ')}`}; mine ${JSON.stringify(mine)}`)
        // A plain wall of the box is the schema's.
        if (said.ok || !line || (where === 'patches' && /plain|no layer/.test(name))) continue
        refused++
        const [key, words] = [line.slice(0, line.indexOf(': ')), line.slice(line.indexOf(': ') + 2)]
        const pointer = `/${key.replace(/^patches\["[^"]*"\]/, 'patches.0').replaceAll('.', '/')}`
        if (!mine.some((e) => e.pointer === pointer && e.message === words)) missed.push(`${where} ${name}: program "${pointer}: ${words}"; mine ${JSON.stringify(mine)}`)
      }
    }
    await Promise.all(Array.from({ length: 4 }, ask))
    expect(missed).toEqual([])
    expect(refused).toBeGreaterThan(40)
  }, 240_000)

  it.skipIf(!knows)('without evaporation such a wall is refused, on the box and round the tank, in the words of the program', async () => {
    for (const where of ['patches', 'tank'] as const) {
      const t = JSON.stringify(parseJsonc(made(out, where, (d) => {
        for (const k of ['phaseChange', 'gasSpace', 'fluid', 'pressure']) delete d.vof[k]
        Object.assign(d.vof, { sigma: 0, phases: [{ name: 'l', rho: 70, mu: 1e-5 }, { name: 'g', rho: 1.3, mu: 1e-6 }] })
        const start = (d as unknown as { initial: T & { regions: T[] } }).initial
        delete start.T
        delete start.regions[0].T
        if (where === 'tank') delete d.patches[0].T
      })).json)
      const file = path.join(ws.root, 'cases', `cold_${where}.jsonc`)
      await fsp.writeFile(file, t)
      const { ok, lines } = await checkTank(file, ctx)
      const said = lines.join('\n')
      expect(ok, said).toBe(false)
      const e = (await validateCaseText(t, 'cases/w.jsonc', ws.root)).errors.find((x) => x.pointer.endsWith('/T'))
      expect(said).toContain(`.T: ${e?.message}`)
    }
  })

  it('says who reads such a wall, and does not send the case to ofgpu-vof', async () => {
    for (const where of ['patches', 'tank'] as const) {
      const r = await validateCaseText(made({ ...out, wall: own }, where), 'cases/w.jsonc', ws.root)
      expect(r.errors).toEqual([])
      expect(r.warnings.find((w) => w.pointer === (where === 'tank' ? '/vof/tank/T' : '/patches/0/T'))?.message).toMatch(/only ofgpu-ultrafast/)
      expect(r.suggestedDrivers).toContain('ofgpu-ultrafast')
      expect(r.suggestedDrivers).not.toContain('ofgpu-vof')
    }
    // With the gas pressure held nothing else keeps the case from ofgpu-vof.
    const open = await validateCaseText(made({ ...held, layer: 'age' }, 'patches', (d) => delete d.vof.gasSpace), 'cases/w.jsonc', ws.root)
    expect(open.suggestedDrivers).not.toContain('ofgpu-vof')
  })
})

describe('the tank tools', () => {
  const tool = async (over: T) => runTool('tank_set', { ...Object.fromEntries(Object.keys(tankSet.schema.shape).map((k) => [k, null])), ...over }, ctx)

  it.skipIf(!knows)('open the shipped warm tank and save it without a change', async () => {
    const r = (await runTool('tank_read', { path: 'cases/warm.jsonc' }, ctx)).data as TankCaseReply
    expect(r.form?.wall).toEqual({ kind: 'outside', h: 0.05, TInf: 300, own: { capacity: 1200, start: null } })
    const s = (await tool({ path: 'cases/warm.jsonc', create: false })).data as TankSaveReply
    expect(s.edited).toEqual([])
    expect(await fsp.readFile(path.join(ws.root, 'cases', 'warm.jsonc'), 'utf8')).toBe(text)
  })

  it.skipIf(!knows)('tank_set lets heat in from outside, gives the wall its heat and takes both back; the program takes each file', async () => {
    const p = 'cases/s.jsonc'
    const wallOf = async () => ((parseJsonc(await fsp.readFile(path.join(ws.root, p), 'utf8')).json as Doc).patches.find((r) => r.kind === 'wall')!.T)
    const first = (await tool({ path: p, create: true, fluid: 'nitrogen', wall: 'outside', wallU_W_per_m2K: 0.1, outsideT_K: 300, wallHeatCapacity_J_per_m2K: 2000, wallStartT_K: 90 })).data as TankSaveReply
    expect([first.check.ok, first.schemaErrors]).toEqual([true, []])
    expect(await wallOf()).toEqual({ type: 'externalConvection', h: 0.1, TInf: 300, wall: { rhoCpDelta: 2000, TStart: 90 } })
    expect(((await tool({ path: p, create: false, wallHeatCapacity_J_per_m2K: 0, outsideT_K: 310 })).data as TankSaveReply).check.ok).toBe(true)
    expect(await wallOf()).toEqual({ type: 'externalConvection', h: 0.1, TInf: 310 })
    expect(((await tool({ path: p, create: false, wall: 'temperature', wallValue: 78 })).data as TankSaveReply).check.ok).toBe(true)
    expect(await wallOf()).toEqual({ type: 'fixedValue', value: 78, layer: 'age' })
    expect(((await tool({ path: p, create: false, wall: 'insulated' })).data as TankSaveReply).check.ok).toBe(true)
    expect(await wallOf()).toEqual({ type: 'zeroGradient' })
  }, 60_000)

  it('tank_set refuses what would be left out without a word', async () => {
    const why = async (over: T) => (await tool({ path: 'cases/no.jsonc', create: true, fluid: 'nitrogen', evaporation: true, ...over })).error?.message
    expect(await why({ wallU_W_per_m2K: 1 })).toMatch(/belong to wall "outside"/)
    expect(await why({ wall: 'outside' })).toMatch(/needs wallU_W_per_m2K and outsideT_K/)
    expect(await why({ wall: 'temperature', wallValue: 78, wallHeatCapacity_J_per_m2K: 5 })).toMatch(/changes nothing/)
    expect(await why({ wall: 'insulated', wallStartT_K: 90 })).toMatch(/wallStartT_K needs/)
    expect(await why({ wall: 'insulated', wallLayer: 'age' })).toMatch(/wallLayer is for/)
    expect(await why({ fluid: 'water', evaporation: null, wall: 'outside', wallU_W_per_m2K: 1, outsideT_K: 300 })).toMatch(/no heat from outside/)
  })

  it.skipIf(!knows)('a run of the shipped tank: the four figures add up, and are what the program says itself', async () => {
    const file = path.join(ws.root, 'cases', 'warm.jsonc')
    const ran = spawnSync(EXE!, [file, '-endTime', '2'], { encoding: 'utf8', cwd: ws.root })
    expect(ran.status, ran.stderr).toBe(0)
    const said = /walls: (\S+) J went through them into the fluid; at the end they are at (\S+) K in the mean and hold (\S+) J/.exec(ran.stdout)!
    const w = ((await tankResults('cases/warm.jsonc', ctx)).data as TankResultsReply).results[0].walls!
    expect(Math.abs(w.intoFluid / Number(said[1]) - 1)).toBeLessThan(1e-3)
    expect(Math.abs(w.stored / Number(said[3]) - 1)).toBeLessThan(1e-3)
    expect(w.outside).toBe(w.intoFluid + w.stored)
    expect(Object.values(w.byWall).reduce((a, b) => a + b, 0)).toBeCloseTo(w.mean, 1)
    const run = ((await runTool('tank_results', { path: 'cases/warm.jsonc' }, ctx)).data as { runs: T[] }).runs[0]
    expect(run).toMatchObject({ wallHeat_W: { meanOverRun: w.mean }, wallTemperature_K: { last: expect.closeTo(Number(said[2]), 2) }, wallEnergy_J: { fromOutside: w.outside, givenUpByTheWallsThemselves: -w.stored } })
  }, 120_000)
})

it('ofgpu-vof is started on such walls neither alone nor as the second program of a check', async () => {
  for (const [name, t] of [['a', made({ ...held, layer: 'age' }, 'patches', (d) => delete d.vof.gasSpace)], ['b', made(out, 'tank', (d) => delete d.vof.gasSpace)]]) await fsp.writeFile(path.join(ws.root, 'cases', `v${name}.jsonc`), t)
  const runs = await createRunManager({ config: ws.config, dispatch: () => { throw new Error('not spawned in this test') } })
  try {
    const start = (binary: string, casePath: string, flag?: string) => runs.start({ binary, casePath, positionals: [], args: flag ? [{ flag, value: flag === '-with' ? 'ofgpu-vof' : true }] : [], label: null })
    await expect(start('ofgpu-vof', 'cases/va.jsonc')).rejects.toThrow(/has a wall that ofgpu-ultrafast alone knows.*patches.*-fine/)
    await expect(start('ofgpu-ultrafast-verify', 'cases/vb.jsonc', '-with')).rejects.toThrow(/has a wall that ofgpu-ultrafast alone knows.*tank.*not a second opinion/)
    await runs.wait((await start('ofgpu-ultrafast-verify', 'cases/va.jsonc', '-fine')).id, { maxMs: 5000 })
    expect(runs.list()).toHaveLength(1)
  } finally {
    await runs.shutdown()
  }
})
