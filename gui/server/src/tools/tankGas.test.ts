// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-05: a closed tank and buoyancy through the tank tools, the run manager and case_validate. One list of wrong
// inputs is held against the two programs themselves (`-check`) where they are built.
import { execFileSync, spawnSync } from 'node:child_process'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { newTankCase, newTankForm, type TankCaseReply, type TankResultsReply, type TankSaveReply } from '@cfd/shared'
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
import { checkTank, tankResults } from './tank.js'
import { setTankFluidProgram } from './tankFluid.js'

const at = { binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }
const EXE = findBinary(at, 'ofgpu-ultrafast', 'single')
const VOF = findBinary(at, 'ofgpu-vof')
/** The program is built and closes tanks: an older one refuses the key. */
const closes = (() => {
  try {
    execFileSync(EXE!, [path.join(REPO_ROOT, 'ultrafast-mode', 'cases', 'sealedNitrogenTank.jsonc'), '-check'], { stdio: 'ignore' })
    return true
  } catch {
    return false
  }
})()

type Vof = Record<string, unknown> & { phases?: Array<Record<string, unknown>>; phaseChange?: Record<string, unknown> }
type Doc = Record<string, unknown> & { vof: Vof; patches: unknown[]; initial: Record<string, unknown> }
let ws: TempWorkspace
let text: string
let ctx: ToolContext
beforeAll(async () => {
  ws = await makeWorkspace()
  text = (await fsp.readFile(path.join(REPO_ROOT, 'ultrafast-mode', 'cases', 'sealedNitrogenTank.jsonc'), 'utf8')).replace(/\r\n/g, '\n')
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  setSchemaValidator((json) => schema.validate(json))
  setTankFluidProgram(() => EXE)
  ctx = { config: { ...ws.config, demo: false, binDir: EXE ? path.dirname(EXE) : null }, hub: fakeHub(), runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', effort: 'high', notifyOnRunEnd: true, locale: 'en' }, toolUseId: 'toolu_1' }
  await fsp.writeFile(path.join(ws.root, 'cases', 'sealed.jsonc'), text)
})
afterAll(async () => {
  setTankFluidProgram(() => null)
  setSchemaValidator(null)
  await ws.cleanup()
})
const set = (over: Record<string, unknown>) => ({ path: 'cases/t.jsonc', create: true, example: null, fluid: null, pressure_bar: null, writeNumbers: null, shape: null, flat: null, size_m: null, cylinderAxis: null, radius_m: null, length_m: null, headDepth_m: null, baffles: null, top: null, closed: null, vent_bar: null, buoyancy: null, beta_per_K: null, fillPercent: null, level_m: null, cellSize_m: null, evaporation: null, liquidT_K: null, gasT_K: null, wall: null, wallValue: null, wallU_W_per_m2K: null, outsideT_K: null, wallHeatCapacity_J_per_m2K: null, wallStartT_K: null, wallLayer: null, boiling: null, bulkSuperheat_K: null, waveMixing: null, motion: null, sea: null, ramp_s: null, pivotHeight_m: null, endTime_s: null, loads: null, momentsAbout_m: null, pressurePoints: null, pressureSolver: null, ...over })
const vofOf = async (name: string) => (parseJsonc(await fsp.readFile(path.join(ws.root, 'cases', name), 'utf8')).json as Doc).vof
const N = { fluid: undefined, pressure: undefined, phases: [{ name: 'l', rho: 806.084424, mu: 1.6e-4, cp: 2041.5, kappa: 0.1448 }, { name: 'g', rho: 4.612, mu: 5.4e-6, cp: 1124, kappa: 0.0072 }] }

/** A change of the sealed case: of `vof`, of `vof.phaseChange`, and of the rest. */
type Row = [string, Record<string, unknown>, Record<string, unknown>?, ((d: Doc) => void)?]
const own = (over: Record<string, unknown>): Record<string, unknown> => ({ ...N, sigma: 0, ...over })
const OWN = { TSat: 77.354995, latentHeat: 199176 }
const vent = (v: unknown) => ({ gasSpace: { vent: v } })
const ROWS: Row[] = [
  ['as it is', {}], ['a vent', vent({ setPressure: 1.5e5 })], ['hold', vent({ setPressure: 1.5e5, mode: 'hold' })], ['a vent at the start', vent({ setPressure: 101325 })],
  ['null', { gasSpace: null }], ['true', { gasSpace: true }], ['a number', { gasSpace: 5 }], ['another key', { gasSpace: { a: 1 } }], ['pressure beside the name', { gasSpace: { pressure: 1e5 } }],
  ['vent null', vent(null)], ['vent empty', vent({})], ['set in words', vent({ setPressure: 'x' })], ['set zero', vent({ setPressure: 0 })], ['set below zero', vent({ setPressure: -5 })], ['set below the start', vent({ setPressure: 1e5 })], ['bar for Pa', vent({ setPressure: 1.5 })], ['set above the table', vent({ setPressure: 3e6 })],
  ['another mode', vent({ setPressure: 2e5, mode: 'x' })], ['mode a number', vent({ setPressure: 2e5, mode: 5 })], ['another vent key', vent({ setPressure: 2e5, a: 1 })],
  ['an open side', {}, {}, (d) => { d.patches = [{ match: 'top', kind: 'open', p: { type: 'fixedValue', value: 0 }, T: { type: 'inletOutlet', inletValue: 78 } }, ...d.patches] }],
  ['its own vapour density', { phases: [{}, { rho: 4 }] }], ['its own TSat', {}, { TSat: 77 }], ['its own latent heat', {}, { latentHeat: 2e5 }], ['its own liquid density', { phases: [{ rho: 800 }, {}] }],
  ['no phaseChange', { phaseChange: undefined }],
  ['buoyancy', { buoyancy: true }], ['buoyancy false', { buoyancy: false }], ['buoyancy in words', { buoyancy: 'yes' }], ['buoyancy null', { buoyancy: null }], ['buoyancy a number', { buoyancy: 1 }], ['buoyancy in a held tank', { buoyancy: true, gasSpace: undefined }],
  ['its own beta', { buoyancy: true, phases: [{ beta: 5e-3 }, {}] }], ['beta zero', { buoyancy: true, phases: [{ beta: 0 }, {}] }], ['beta without buoyancy', { phases: [{ beta: 5e-3 }, {}] }], ['beta of the gas', { buoyancy: true, phases: [{}, { beta: 5e-3 }] }], ['beta below zero', { buoyancy: true, phases: [{ beta: -1 }, {}] }], ['beta in words', { buoyancy: true, phases: [{ beta: 'x' }, {}] }],
  ['buoyancy without phaseChange', { buoyancy: true, gasSpace: undefined, phaseChange: undefined }],
  ['numbers', own({ gasSpace: { pressure: 101325 } }), OWN], ['numbers without a pressure', own({}), OWN], ['numbers, pressure in words', own({ gasSpace: { pressure: '1' } }), OWN], ['numbers, pressure zero', own({ gasSpace: { pressure: 0 } }), OWN], ['numbers, a pressure that does not belong', own({ gasSpace: { pressure: 1e6 } }), OWN],
  ['numbers, a vent above their curve', own({ gasSpace: { pressure: 101325, vent: { setPressure: 1e6 } } }), OWN], ['numbers, buoyancy without beta', own({ gasSpace: undefined, buoyancy: true }), OWN], ['numbers, buoyancy with beta', own({ gasSpace: undefined, buoyancy: true, phases: [{ ...N.phases[0], beta: 5e-3 }, N.phases[1]] }), OWN],
  ['renewal breaking', {}, { renewal: 'breaking' }], ['renewal none', {}, { renewal: 'none' }], ['another renewal', {}, { renewal: 'waves' }],
  ['strain none', {}, { strain: 'none' }], ['strain resolved', {}, { strain: 'resolved' }], ['another strain', {}, { strain: 'x' }],
]
function made([, vof, change, rest]: Row, base: Doc = parseJsonc(text).json as Doc): string {
  const d = structuredClone(base)
  d.vof = { ...d.vof, phaseChange: { ...d.vof.phaseChange, ...change }, ...vof }
  rest?.(d)
  // Without evaporation the fast solver takes no temperature anywhere: that refusal is not about the gas.
  return JSON.stringify(d, (k, v) => (k === 'T' && !d.vof.phaseChange ? undefined : v))
}

describe('case_validate', () => {
  it.skipIf(!closes)('refuses what ofgpu-ultrafast refuses of a closed tank and buoyancy, in its words, and takes what it takes', async () => {
    const missed: string[] = []
    for (const [i, row] of ROWS.entries()) {
      const t = made(row)
      const file = path.join(ws.root, 'cases', `wrong${i}.jsonc`)
      await fsp.writeFile(file, t)
      const said = await checkTank(file, ctx)
      const mine = (await validateCaseText(t, `cases/wrong${i}.jsonc`, ws.root)).errors
      const line = said.lines.map((l) => l.replace(/^ofgpu-ultrafast: /, '')).find((l) => /^vof\./.test(l)) ?? ''
      if ((mine.length === 0) !== said.ok) missed.push(`${row[0]}: program ${said.ok ? 'takes it' : `says ${line}`}; mine ${JSON.stringify(mine)}`)
      else if (!said.ok && /gasSpace|buoyancy|beta|TSat|latentHeat|phases\[1\]/.test(line)) {
        const key = `/${line.split(': ')[0].replace(/\[(\d)\]/g, '.$1').replaceAll('.', '/')}`
        const words = line.slice(line.indexOf(': ') + 2)
        if (!mine.some((e) => e.pointer === key && e.message === words)) missed.push(`${row[0]}: program "${key}: ${words}"; mine ${JSON.stringify(mine)}`)
      }
    }
    expect(missed).toEqual([])
  }, 120_000)

  it('names what only the fast program reads, by the schema, and does not send such a case to ofgpu-vof', async () => {
    const knows = (await fsp.readFile(path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json'), 'utf8')).includes('"gasSpace"')
    const r = await validateCaseText(made(ROWS.find((x) => x[0] === 'its own beta')!), 'cases/x.jsonc', ws.root)
    // Nor what the schema asks for on ofgpu-vof's behalf: the shipped case has no numerics block, and so it does not run there.
    expect(r.errors).toEqual([])
    expect(r.warnings.map((w) => w.pointer).filter((p) => /gasSpace|buoyancy|beta/.test(p)).sort()).toEqual(knows ? [] : ['/vof/buoyancy', '/vof/gasSpace', '/vof/phases/0/beta'])
    expect(r.suggestedDrivers).toContain('ofgpu-ultrafast')
    expect(r.suggestedDrivers).not.toContain('ofgpu-vof')
    if (knows) expect(r.warnings.find((w) => w.pointer === '/numerics')?.message).toMatch(/missing.*ofgpu-vof refuses the case; ofgpu-ultrafast takes it/)
  })

  const LAYERS: Array<[string, Record<string, unknown>, string | null, { vof: boolean; fast: boolean }]> = [
    ['the default', {}, null, { vof: true, fast: true }], ['breaking', { renewal: 'breaking' }, null, { vof: true, fast: true }], ['none', { renewal: 'none' }, null, { vof: true, fast: true }],
    ['strain', { strain: 'none' }, null, { vof: true, fast: true }], ['no layer, strain', { layer: undefined, initialAge: undefined, strain: 'none' }, null, { vof: false, fast: true }], ['no layer, strain resolved', { layer: undefined, initialAge: undefined, strain: 'resolved' }, null, { vof: false, fast: false }], ['layer none with strain', { layer: 'none', initialAge: undefined, strain: 'none' }, null, { vof: false, fast: false }], ['strain resolved', { strain: 'resolved' }, null, { vof: true, fast: false }], ['another strain', { strain: 'x' }, null, { vof: false, fast: false }],
    ['layer none with renewal', { layer: 'none', initialAge: undefined, renewal: 'none' }, null, { vof: false, fast: false }], ['no layer, renewal', { layer: undefined, initialAge: undefined, renewal: 'none' }, null, { vof: false, fast: true }],
    ['a closure, the default', {}, 'kOmegaSST', { vof: true, fast: false }], ['a closure, none', { renewal: 'none' }, 'kOmegaSST', { vof: true, fast: false }], ['a closure, breaking', { renewal: 'breaking' }, 'kOmegaSST', { vof: false, fast: false }],
  ]
  it.skipIf(!closes || !VOF)('the layer, its renewal and its strain: what each program takes', async () => {
    // Handed to ofgpu-vof as it is, so without the loads, which are the other program's alone (GUI-08).
    const base = parseJsonc(newTankCase({ ...newTankForm(), loads: null })).json as Doc
    const missed: string[] = []
    for (const [i, [name, change, model, want]] of LAYERS.entries()) {
      const t = made([name, {}, change, (d) => {
        if (!model) return
        d.turbulence = { kind: 'RAS', model, wallFunctions: { kappa: 0.41, E: 9.8 } }
        Object.assign(d.initial, { k: 1e-4, omega: 1, nut: 1e-4 })
        Object.assign((d.numerics as { div: object }).div, { 'div(phi,k)': 'bounded Gauss upwind', 'div(phi,omega)': 'bounded Gauss upwind' })
        const free = { type: 'zeroGradient' }
        d.patches = (d.patches as Array<{ kind: string }>).map((p) => (p.kind === 'wall' ? p : { ...p, k: free, omega: free, nut: free }))
      }], base)
      const file = path.join(ws.root, 'cases', `layer${i}.jsonc`)
      await fsp.writeFile(file, t)
      const ran = (exe: string, args: string[]) => spawnSync(exe, [file, ...args], { encoding: 'utf8', cwd: ws.root })
      // ofgpu-vof has no -check: a step too short to matter, nothing written.
      const [vof, fast] = [ran(VOF!, ['-endTime', '1e-6', '-noWrite']), ran(EXE!, ['-check'])]
      const r = await validateCaseText(t, `cases/layer${i}.jsonc`, ws.root)
      const got = { vof: r.ok && r.suggestedDrivers.includes('ofgpu-vof'), fast: r.ok && r.suggestedDrivers.includes('ofgpu-ultrafast') }
      if (name === 'a closure, breaking') expect(r.errors.some((e) => e.pointer === '/vof/phaseChange/renewal' && vof.stderr.includes(`(JSONC vof.phaseChange.renewal): ${e.message}`)), vof.stderr).toBe(true)
      const real = { vof: vof.status === 0, fast: fast.status === 0 }
      if (JSON.stringify(got) !== JSON.stringify(want) || JSON.stringify(real) !== JSON.stringify(want)) missed.push(`${name}: programs ${JSON.stringify(real)} (${vof.stderr.trim().split('\n').at(-1)} | ${fast.stderr.trim()}); mine ${JSON.stringify(got)} ${JSON.stringify(r.errors)}`)
    }
    expect(missed).toEqual([])
    const closure = async (renewal?: string) => validateCaseText(made(['', {}, { renewal }, (d) => { d.turbulence = { kind: 'RAS', model: 'kOmegaSST' } }], base), 'cases/x.jsonc', ws.root)
    expect((await closure()).warnings.find((w) => w.pointer.endsWith('renewal'))?.message).toContain('takes "none"')
    expect((await closure('breaking')).errors.find((w) => w.pointer.endsWith('renewal'))?.message).toContain('"breaking" cannot be here')
  }, 120_000)
})

describe('the tank tools', () => {
  it('open the shipped sealed tank and save it without a change', async () => {
    const r = (await runTool('tank_read', { path: 'cases/sealed.jsonc' }, ctx)).data as TankCaseReply
    if (!closes) return
    expect(r.form).toMatchObject({ closed: { pressure: null, vent: null }, buoyancy: false })
    const s = (await runTool('tank_set', set({ path: 'cases/sealed.jsonc', create: false }), ctx)).data as TankSaveReply
    expect(s.edited).toEqual([])
    expect(await fsp.readFile(path.join(ws.root, 'cases', 'sealed.jsonc'), 'utf8')).toBe(text)
  })

  it.skipIf(!closes)('tank_set closes a tank with a vent in bar and buoyancy; the program takes the file, the comment that names the fluid goes', async () => {
    const plain = (await runTool('tank_set', set({ path: 'cases/c.jsonc', fluid: 'nitrogen', pressure_bar: 1.2 }), ctx)).data as TankSaveReply
    expect(plain.check.ok).toBe(true)
    const r = await runTool('tank_set', set({ path: 'cases/c.jsonc', create: false, closed: true, vent_bar: 1.5, buoyancy: true }), ctx)
    expect(r.error).toBeUndefined()
    const s = r.data as TankSaveReply
    expect([s.check.ok, s.schemaErrors]).toEqual([true, []])
    expect(await vofOf('c.jsonc')).toMatchObject({ fluid: 'nitrogen', pressure: 120000, gasSpace: { vent: { setPressure: 150000 } }, buoyancy: true })
    expect(await fsp.readFile(path.join(ws.root, 'cases', 'c.jsonc'), 'utf8')).not.toContain('Tank fluid')
    expect((await runTool('tank_set', set({ path: 'cases/c.jsonc', create: false, writeNumbers: true }), ctx)).error?.message).toMatch(/by name/)
    expect((await runTool('tank_set', set({ path: 'cases/c.jsonc', create: false, vent_bar: 1 }), ctx)).error?.message).toMatch(/below the one the tank starts at/)
    const open = (await runTool('tank_set', set({ path: 'cases/c.jsonc', create: false, closed: false, buoyancy: false, writeNumbers: true }), ctx)).data as TankSaveReply
    expect(open.check.ok).toBe(true)
    const v = await vofOf('c.jsonc')
    expect(['fluid', 'gasSpace', 'buoyancy'].filter((k) => k in v)).toEqual([])
    expect((await runTool('tank_set', set({ path: 'cases/d.jsonc', vent_bar: 2 }), ctx)).error?.message).toMatch(/vent_bar is the vent of a closed tank/)
  })

  it.skipIf(!closes)('a fluid with numbers of its own: beta and the pressure are stated, and the program takes them', async () => {
    const f = ((await runTool('tank_set', set({ path: 'cases/e.jsonc', fluid: 'nitrogen' }), ctx)).data as TankSaveReply).form!
    const { saveTank } = await import('./tank.js')
    const mine = { ...f, name: 'e2', top: 'closed' as const, fluid: null, liquid: { ...f.liquid, rho: 800 }, closed: { pressure: 101325, vent: 150000 }, buoyancy: true, beta: 5.6e-3 }
    const s = (await saveTank({ path: 'cases/e2.jsonc', form: mine, baseHash: null, create: true }, ctx)).data as TankSaveReply
    expect([s.check.ok, s.schemaErrors, s.form?.beta]).toEqual([true, [], 5.6e-3])
  })

  it('water is not quietly turned into nitrogen by a closed tank, evaporation or buoyancy', async () => {
    for (const over of [{ closed: true }, { evaporation: true }, { buoyancy: true }]) {
      const made = await runTool('tank_set', set({ path: 'cases/wet.jsonc', fluid: 'water', ...over }), ctx)
      expect(made.ok, JSON.stringify(over)).toBe(false)
    }
    expect((await runTool('tank_set', set({ path: 'cases/wet.jsonc', fluid: 'water' }), ctx)).ok).toBe(true)
    const before = await fsp.readFile(path.join(ws.root, 'cases', 'wet.jsonc'), 'utf8')
    const r = await runTool('tank_set', set({ path: 'cases/wet.jsonc', create: false, closed: true }), ctx)
    expect(r.ok).toBe(false)
    expect(JSON.stringify(r)).toContain('name a cryogen')
    expect(await fsp.readFile(path.join(ws.root, 'cases', 'wet.jsonc'), 'utf8')).toBe(before)
  })
  it('tank_results: the pressure in bar, the vented gas, and a boil-off that cannot be read without its caveat', async () => {
    const dir = path.join(ws.root, 'cases', 'sealed_ultrafast')
    await fsp.mkdir(dir, { recursive: true })
    const head = 't,liquidVolume,cx,cy,cz,interfaceArea,evaporatedMass,breakingLoss,p0,TSat,gasTemperature,liquidTemperature,ventedMass,ventRate'
    await fsp.writeFile(path.join(dir, 'tankHistory.csv'), `${head}\n0,0.5,1,0.5,0.25,1,0,0,101325,77.355,78,77.4,0,0\n10,0.5,1,0.5,0.25,1,0.4,1e-3,150000,80.94,79,77.9,0.2,0.03\n`)
    const run = ((await runTool('tank_results', { path: 'cases/sealed.jsonc' }, ctx)).data as { runs: Array<Record<string, unknown>> }).runs[0]
    expect(run).toMatchObject({ gasPressure_bar: { first: 1.01325, last: 1.5 }, saturation_K: { last: 80.94 }, ventedMass_kg: 0.2, ventRate_kg_per_s: { max: 0.03 }, surfaceBroke: true })
    if (closes) expect(run.boilOff).toMatch(/^\d+ % of the starting liquid a day \(gas the vent let out, 0\.2 kg in 10 s\)\. A run of 10 s stretched to a day\. .*not a ship's daily boil-off rate \(BOR\)\. The surface broke/)
  })

  it('a table of ofgpu-vof with a loss from breaking is marked as the fast one is', async () => {
    const dir = path.join(ws.root, 'cases', 'sealed_jsonc')
    await fsp.mkdir(dir, { recursive: true })
    await fsp.writeFile(path.join(dir, 'tankHistory.csv'), 't,cx,breakingLoss\n0,1,0\n1,1,2e-3\n')
    const r = (await tankResults('cases/sealed.jsonc', ctx)).data as TankResultsReply
    expect(r.results.find((x) => x.kind === 'accurate')?.broke).toBe(true)
  })

  it('UF-11: near to breaking by the column breakingRatio; a table without it says nothing of it', async () => {
    const dir = path.join(ws.root, 'cases', 'sealed_ultrafast')
    await fsp.mkdir(dir, { recursive: true })
    const near = async (table: string) => {
      await fsp.writeFile(path.join(dir, 'tankHistory.csv'), table)
      return ((await tankResults('cases/sealed.jsonc', ctx)).data as TankResultsReply).results.find((x) => x.kind === 'fast')!
    }
    // The largest of the run decides, not the last.
    expect(await near('t,cx,breakingLoss,breakingRatio\n0,1,0,0\n1,1,0,0.54\n2,1,0,0.1\n')).toMatchObject({ broke: false, nearBreaking: true })
    expect(await near('t,cx,breakingLoss,breakingRatio\n0,1,0,0\n1,1,0,0.4\n2,1,0,0.123\n')).toMatchObject({ broke: false, nearBreaking: false })
    expect(await near('t,cx,breakingLoss,breakingRatio\n0,1,0,0\n1,1,2e-3,1.4\n3,1,2e-3,0\n')).toMatchObject({ broke: true, nearBreaking: false })
    expect(await near('t,cx,breakingLoss\n0,1,0\n4,1,0\n')).toMatchObject({ broke: false, nearBreaking: false })
  })
})

it('ofgpu-vof is not started on a closed or buoyant tank as the second program of a check', async () => {
  await fsp.writeFile(path.join(ws.root, 'cases', 'warm.jsonc'), made(['', { gasSpace: undefined, buoyancy: true }]))
  const runs = await createRunManager({ config: ws.config, dispatch: () => { throw new Error('not spawned in this test') } })
  try {
    const start = (binary: string, casePath: string, flag?: string) => runs.start({ binary, casePath, positionals: [], args: flag ? [{ flag, value: flag === '-with' ? 'ofgpu-vof' : true }] : [], label: null })
    await expect(start('ofgpu-ultrafast-verify', 'cases/sealed.jsonc', '-with')).rejects.toThrow(/closes its tank.*not a second opinion/)
    await expect(start('ofgpu-ultrafast-verify', 'cases/warm.jsonc', '-with')).rejects.toThrow(/has buoyancy.*-fine/)
    await runs.wait((await start('ofgpu-ultrafast-verify', 'cases/sealed.jsonc', '-fine')).id, { maxMs: 5000 })
    expect(runs.list()).toHaveLength(1)
  } finally {
    await runs.shutdown()
  }
})
