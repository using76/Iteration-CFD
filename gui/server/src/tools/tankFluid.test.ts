// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-04: the fluid table of ofgpu-ultrafast behind the tank form, the tank tools and case_validate. What the
// program says is compared with the program itself where it is built and knows `fluid`.
import { execFileSync, spawnSync } from 'node:child_process'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { newTankCase, newTankForm, withTankEvaporation, TANK_CRYOGENS, TANK_FLUID_LINE, type TankCaseReply, type TankSaturated, type TankSaveReply } from '@cfd/shared'
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { parseJsonc } from '../formats/casejsonc.js'
import { getCaseSchema } from '../registry/schema.js'
import { applyRunSetting, resetRunDrafts } from './guiRun.js'
import { findBinary } from '../runs/dispatch.js'
import { createRunManager } from '../runs/manager.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { vofKnows } from '../runs/vofNames.js'
import { setSchemaValidator, validateCaseText } from './case.js'
import type { ToolContext } from './context.js'
import { runTool } from './index.js'
import { checkTank, readTank, saveTank, tankFluidReply } from './tank.js'
import { caseFluid, setTankFluidProgram, tankFluidAt, tankFluidRanges, withFluidLine } from './tankFluid.js'

const EXE = findBinary({ binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }, 'ofgpu-ultrafast', 'single')
const knows = (() => {
  try {
    return EXE !== null && JSON.parse(execFileSync(EXE, ['fluid'], { encoding: 'utf8' })).length > 0
  } catch {
    return false
  }
})()
const CASE = path.join(REPO_ROOT, 'ultrafast-mode', 'cases', 'nitrogenTank.jsonc')

let ws: TempWorkspace
let text: string
/** With the program, and without one. */
let ctx: ToolContext
let bare: ToolContext
beforeAll(async () => {
  ws = await makeWorkspace()
  text = (await fsp.readFile(CASE, 'utf8')).replace(/\r\n/g, '\n')
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  setSchemaValidator((json) => schema.validate(json))
  bare = { config: { ...ws.config, demo: false }, hub: fakeHub(), runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', effort: 'high', notifyOnRunEnd: true, locale: 'en' }, toolUseId: 'toolu_1' }
  ctx = { ...bare, config: { ...bare.config, binDir: EXE ? path.dirname(EXE) : null } }
})
beforeEach(async () => {
  setTankFluidProgram(() => EXE)
  await fsp.writeFile(path.join(ws.root, 'cases', 'named.jsonc'), text)
  await fsp.writeFile(path.join(ws.root, 'cases', 'plain.jsonc'), newTankCase({ ...newTankForm(), loads: null }))
})
afterAll(async () => {
  setTankFluidProgram(() => null)
  setSchemaValidator(null)
  await ws.cleanup()
})

const set = (over: Record<string, unknown>) => ({ path: 'cases/t.jsonc', create: true, example: null, fluid: null, pressure_bar: null, writeNumbers: null, shape: null, flat: null, size_m: null, cylinderAxis: null, radius_m: null, length_m: null, headDepth_m: null, baffles: null, top: null, closed: null, vent_bar: null, buoyancy: null, beta_per_K: null, fillPercent: null, level_m: null, cellSize_m: null, evaporation: null, liquidT_K: null, gasT_K: null, wall: null, wallValue: null, wallU_W_per_m2K: null, outsideT_K: null, wallHeatCapacity_J_per_m2K: null, wallStartT_K: null, wallLayer: null, boiling: null, bulkSuperheat_K: null, waveMixing: null, motion: null, sea: null, ramp_s: null, pivotHeight_m: null, endTime_s: null, loads: null, momentsAbout_m: null, pressurePoints: null, pressureSolver: null, ...over })
const vofOf = (t: string) => (parseJsonc(t).json as { vof: Record<string, unknown> }).vof
const file = (name: string) => fsp.readFile(path.join(ws.root, 'cases', name), 'utf8')

describe('without the program', () => {
  it('the round numbers of the short names stay, and every other fluid and any pressure is refused with why', async () => {
    expect(await tankFluidReply('nitrogen', 101325, bare)).toEqual({ ranges: null, table: null, words: null })
    expect(((await runTool('tank_set', set({ path: 'cases/lh2.jsonc', fluid: 'LH2' }), bare)).data as TankSaveReply).summary).toMatchObject({ fluid: 'LH2' })
    for (const over of [{ fluid: 'methane' }, { fluid: 'LN2', pressure_bar: 3 }]) {
      const r = await runTool('tank_set', set({ path: 'cases/no.jsonc', ...over }), bare)
      expect(r.error?.message).toMatch(/needs ofgpu-ultrafast, which is not built/)
    }
    expect((await runTool('tank_fluid', { fluid: 'nitrogen', pressure_bar: 1 }, bare)).error?.code).toBe('NOT_BUILT')
  })

  it('a case that names its fluid says so in both languages, and its check has no false error', async () => {
    const r = (await readTank('cases/named.jsonc', bare)).data as TankCaseReply
    expect([r.form, r.reason, r.reasonKo]).toEqual([null, expect.stringMatching(/ofgpu-ultrafast, which is not built/), expect.stringMatching(/이름으로 적었습니다/)])
    setTankFluidProgram(() => null)
    const v = await validateCaseText(text, 'cases/x.jsonc', ws.root)
    expect(v.errors).toEqual([])
    expect(v.warnings.map((w) => [w.pointer, w.message.slice(0, 26)])).toEqual([['/vof/fluid', 'not checked at this pressu']])
    expect(v.suggestedDrivers).toEqual(['ofgpu-vof', 'ofgpu-ultrafast'])
  })
})

describe('the comment that names the fluid', () => {
  it('goes above the phases, changes in place, goes away, and leaves every other byte', () => {
    for (const eol of ['\n', '\r\n']) {
      const plain = ['{', '  "vof": {', '    // mine', '    "phases": [ {}, {} ]', '  }', '}', ''].join(eol)
      const one = withFluidLine(plain, { name: 'nitrogen', pressure: 101325 })
      expect(one.split(eol)[3]).toMatch(/^ {4}\/\/ Tank fluid: nitrogen at 101325 Pa/)
      const two = withFluidLine(one, { name: 'oxygen', pressure: 200000 })
      expect(TANK_FLUID_LINE.exec(two)?.slice(1)).toEqual(['oxygen', '200000'])
      expect(two.split(eol)).toHaveLength(8)
      expect(withFluidLine(two, null)).toBe(plain)
      expect(withFluidLine(plain, null)).toBe(plain)
    }
  })
})

it('ofgpu-vof is started on a case that names its fluid; an older one that does not know the name is not, and the refusal says the two ways on', async () => {
  const tried: string[] = []
  const of = (reads: boolean | null) => createRunManager({ config: { ...ws.config, demo: false }, dispatch: () => { throw new Error('not spawned in this test') }, vofKnows: async () => (tried.push(String(reads)), { names: reads, graph: reads, gas: reads }) })
  for (const reads of [true, null, false]) {
    const runs = await of(reads)
    const start = async (binary: string, casePath: string, args: Array<{ flag: string; value: string }> = []) => (await runs.wait((await runs.start({ binary, casePath, positionals: [], args, label: null })).id, { maxMs: 5000 })).binary
    try {
      if (reads === false) {
        await expect(start('ofgpu-vof', 'cases/named.jsonc')).rejects.toThrow(/names its fluid .*build it anew .*cargo build --release.*writeNumbers true/)
        await expect(runs.start({ binary: 'ofgpu-vof', casePath: 'cases/named.jsonc', positionals: [], args: [], label: null, precision: 'single' })).rejects.toThrow(/--features single/)
      } else expect(await start('ofgpu-vof', 'cases/named.jsonc')).toBe('ofgpu-vof')
      const asked = tried.length
      // Neither the fast program, nor the check, which hands ofgpu-vof the numbers, nor a case with numbers needs the question.
      expect([await start('ofgpu-ultrafast', 'cases/named.jsonc'), await start('ofgpu-ultrafast-verify', 'cases/named.jsonc', [{ flag: '-with', value: 'ofgpu-vof' }]), await start('ofgpu-vof', 'cases/plain.jsonc')]).toEqual(['ofgpu-ultrafast', 'ofgpu-ultrafast-verify', 'ofgpu-vof'])
      expect(tried.length).toBe(asked)
    } finally {
      await runs.shutdown()
    }
  }
})

it('the tank page is told of the ofgpu-vof that its run takes: the build of the session, and the default without a word', async () => {
  const exe = process.platform === 'win32' ? 'ofgpu-vof.exe' : 'ofgpu-vof'
  const of = { ...bare, sessionId: 'precise', config: { ...bare.config, demo: false, binDir: null } } as typeof bare
  const single = path.join(ws.root, 'rust', 'target', 'single', 'release')
  await fsp.mkdir(single, { recursive: true })
  await fsp.writeFile(path.join(single, exe), 'the single build alone')
  const told = async () => {
    const { accurate, accuratePrecision } = (await readTank('cases/plain.jsonc', of)).data as TankCaseReply
    return { accurate, accuratePrecision }
  }
  expect(await told()).toEqual({ accurate: false, accuratePrecision: 'double' })
  applyRunSetting({ type: 'set_run_setting', precision: 'single' } as never, of)
  expect(await told()).toEqual({ accurate: true, accuratePrecision: 'single' })
  resetRunDrafts()
  await fsp.rm(path.join(ws.root, 'rust', 'target'), { recursive: true })
})

it('a program is asked once for each build of it, and again when it gave no answer', async () => {
  const exe = path.join(ws.root, 'program.exe')
  await fsp.writeFile(exe, 'one')
  let [asked, answer] = [0, '']
  const ask = async () => (asked++, answer)
  const names = async (file: string | null) => (await vofKnows(file, ask)).names
  expect([await names(null), await names(path.join(ws.root, 'none.exe')), asked]).toEqual([null, null, 0])
  expect([await names(exe), asked]).toEqual([null, 1])
  answer = 'unknown field `fluid`, expected one of'
  expect([await names(exe), await names(exe), asked]).toEqual([false, false, 2])
  answer = 'unknown field `gasSpace`, expected one of'
  await fsp.writeFile(exe, 'two, built anew')
  expect([await names(exe), await names(exe), asked]).toEqual([true, true, 3])
})

it('an ofgpu-vof here says of itself what its case reader does', async () => {
  const exe = findBinary({ binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }, 'ofgpu-vof')
  if (!exe) return
  const r = spawnSync(exe, [path.join(ws.root, 'cases', 'named.jsonc'), '-endTime', '0.0001', '-noWrite'], { encoding: 'utf8' })
  expect([(await vofKnows(exe)).names, r.status === 0 || !/unknown field `fluid`/.test(r.stderr)]).toEqual(/unknown field `fluid`/.test(r.stderr) ? [false, false] : [true, true])
}, 60_000)

it('the schema, which is made from the reader of ofgpu-vof, has the two keys: the check calls neither a key of ofgpu-ultrafast alone', async () => {
  const schema = JSON.parse(await fsp.readFile(path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json'), 'utf8')) as { $defs: Record<string, { properties?: Record<string, unknown> }> }
  const blocks = Object.values(schema.$defs).filter((d) => d.properties && 'interfaceGravity' in d.properties)
  expect(blocks.map((b) => ['fluid' in b.properties!, 'pressure' in b.properties!])).toEqual([[true, true]])
  expect((await validateCaseText(text, 'cases/named.jsonc', ws.root)).warnings.filter((w) => /^\/vof\/(fluid|pressure)$/.test(w.pointer))).toEqual([])
})

describe.skipIf(!knows)('with the program', () => {
  it('knows the fluids the form lists, with ranges, and gives the same numbers as the program', async () => {
    const ranges = await tankFluidRanges(EXE)
    expect(ranges?.map((r) => r.name)).toEqual([...TANK_CRYOGENS])
    const asked = await Promise.all([101325, 300000, 101325].map((p) => tankFluidAt(EXE, 'nitrogen', p)))
    for (const [i, p] of [101325, 300000].entries()) expect(asked[i]).toEqual({ table: JSON.parse(execFileSync(EXE!, ['fluid', 'nitrogen', String(p)], { encoding: 'utf8' })) })
  })

  it('tank_set takes every name at a pressure, and the names used so far', async () => {
    const rows = [['nitrogen', 3, 'nitrogen', 87.907], ['parahydrogen', 2, 'parahydrogen', null], ['normalHydrogen', 1.5, 'normalHydrogen', null], ['carbonDioxide', 15, 'carbonDioxide', null], ['methane', 1.5, 'methane', null], ['oxygen', 1, 'oxygen', null], ['LN2', null, 'nitrogen', 77.355], ['LH2', null, 'parahydrogen', 20.27], ['LCO2', null, 'carbonDioxide', 223.78]] as const
    for (const [i, [fluid, pressure_bar, name, T]] of rows.entries()) {
      const at = `f${i}.jsonc`
      const r = await runTool('tank_set', set({ path: `cases/${at}`, fluid, pressure_bar }), ctx)
      expect(r.error, fluid).toBeUndefined()
      const d = r.data as TankSaveReply
      expect(d.summary, fluid).toMatchObject({ fluid: name, ...(pressure_bar ? { pressure_bar } : {}), fluidByNameInCase: false, numbersNotOfTheTable: [] })
      if (T) expect(d.form!.evaporation!.boilingT).toBeCloseTo(T, 1)
      expect([d.schemaErrors, d.check.ok], fluid).toEqual([[], true])
      expect(vofOf(await file(at)).fluid).toBeUndefined()
      // Opened again it is the same fluid at the same pressure.
      expect(((await readTank(`cases/${at}`, ctx)).data as TankCaseReply).form, fluid).toEqual(d.form)
    }
  }, 60_000)

  it('pressure alone changes the fluid in the tank; water takes the comment away; a new tank is nitrogen from the table', async () => {
    const at = 'cases/p.jsonc'
    expect(((await runTool('tank_set', set({ path: at }), ctx)).data as TankSaveReply).summary).toMatchObject({ fluid: 'nitrogen', pressure_bar: 1.01325 })
    const three = (await runTool('tank_set', set({ path: at, create: false, pressure_bar: 3 }), ctx)).data as TankSaveReply
    expect(three.summary).toMatchObject({ fluid: 'nitrogen', pressure_bar: 3, boilingT_K: 87.9072631 })
    expect(await file('p.jsonc')).toContain('// Tank fluid: nitrogen at 300000 Pa')
    await runTool('tank_set', set({ path: at, create: false, fluid: 'water', evaporation: false }), ctx)
    expect(await file('p.jsonc')).not.toContain('Tank fluid')
    expect((await runTool('tank_set', set({ path: at, create: false, pressure_bar: 3 }), ctx)).error?.message).toMatch(/water has no pressure/)
  })

  it('carbon dioxide under its triple point is refused in the words of the program, in the language of the screen', async () => {
    const at = { path: 'cases/co2.jsonc', fluid: 'carbonDioxide', pressure_bar: 4 }
    expect((await runTool('tank_set', set(at), ctx)).error?.message).toMatch(/^400000 Pa: no liquid below the triple point; the range of carbonDioxide is .* \(5\.18 to 35\.3 bar\)$/)
    const ko = { ...ctx, settings: { ...ctx.settings, locale: 'ko' as const } }
    expect((await runTool('tank_set', set(at), ko)).error?.message).toBe('이산화탄소 4 bar: 이렇게 낮으면 액체가 없습니다(삼중점 아래). 쓸 수 있는 절대압력은 5.18~35.3 bar입니다')
    expect((await runTool('tank_fluid', { fluid: 'carbonDioxide', pressure_bar: 4 }, ko)).error?.message).toMatch(/^이산화탄소 4 bar/)
    await expect(file('co2.jsonc')).rejects.toThrow()
    expect((await runTool('tank_fluid', { fluid: 'LCO2', pressure_bar: null }, ctx)).data).toMatchObject({ name: 'carbonDioxide', pressure: 700000, pressure_bar: 7 })
    expect(((await runTool('tank_fluid', { fluid: null, pressure_bar: null }, ctx)).data as { fluids: unknown[] }).fluids).toHaveLength(6)
  })

  it('the shipped case that names its fluid opens, is saved with its name and comments, runs in the check, and gets its numbers when asked', async () => {
    const at = 'cases/named.jsonc'
    const r = (await readTank(at, ctx)).data as TankCaseReply
    expect(r.form).toMatchObject({ liquid: { name: 'nitrogenLiquid', rho: 806.084424 }, fluid: { name: 'nitrogen', pressure: 101325, named: true } })
    expect([r.notes.map((n) => n.code).includes('named'), r.accurateNames]).toEqual([!r.accurateNames, (await vofKnows(findBinary(ctx.config, 'ofgpu-vof'))).names !== false])
    const kept = (await saveTank({ path: at, form: { ...r.form!, endTime: 4 }, baseHash: r.hash, create: false }, ctx)).data as TankSaveReply
    expect([kept.edited, kept.schemaErrors, kept.check.ok]).toEqual([['/run/endTime'], [], true])
    expect(await file('named.jsonc')).toBe(text.replace('"endTime": 5', '"endTime": 4'))
    const three = (await runTool('tank_set', set({ path: at, create: false, pressure_bar: 3 }), ctx)).data as TankSaveReply
    expect([vofOf(await file('named.jsonc')).pressure, three.check.ok, three.form!.fluid!.named]).toEqual([300000, true, true])
    expect(vofOf(await file('named.jsonc')).phases).toBeUndefined()
    const plain = (await runTool('tank_set', set({ path: at, create: false, writeNumbers: true }), ctx)).data as TankSaveReply
    const vof = vofOf(await file('named.jsonc'))
    expect([vof.fluid, vof.pressure, (vof.phases as Array<{ rho: number }>)[0].rho]).toEqual([undefined, undefined, 755.711696])
    expect(await file('named.jsonc')).toContain('// Tank fluid: nitrogen at 300000 Pa')
    expect([plain.schemaErrors, plain.check.ok, plain.form!.fluid!.named, plain.summary!.fluid]).toEqual([[], true, false, 'nitrogen'])
    expect((await validateCaseText(await file('named.jsonc'), at, ws.root)).suggestedDrivers).toContain('ofgpu-vof')
  })

  it('numbers that are no longer the table\'s are the user\'s own, whatever the comment says; a posted table is not believed', async () => {
    await runTool('tank_set', set({ path: 'cases/own.jsonc', fluid: 'nitrogen' }), ctx)
    const at = path.join(ws.root, 'cases', 'own.jsonc')
    await fsp.writeFile(at, (await file('own.jsonc')).replace('806.084424', '800'))
    const r = (await readTank('cases/own.jsonc', ctx)).data as TankCaseReply
    expect([r.form!.fluid, r.summary!.fluid]).toEqual([null, 'custom'])
    const saved = (await saveTank({ path: 'cases/own.jsonc', form: { ...r.form!, liquid: { ...r.form!.liquid, rho: 790 } }, baseHash: r.hash, create: false }, ctx)).data as TankSaveReply
    expect(saved.edited).toEqual(['/physics/fluid/nu', '/vof/phases/0/rho'])
    expect(await file('own.jsonc')).not.toContain('Tank fluid')
    const claim = await caseFluid(text, parseJsonc(text).json, EXE)
    const lie: TankSaturated = { ...claim.table!, liquid: { ...claim.table!.liquid, rho: 1 } }
    const made = (await saveTank({ path: 'cases/lie.jsonc', form: { ...newTankForm(), fluid: { ...lie, named: false } }, baseHash: null, create: true }, ctx)).data as TankSaveReply
    expect(made.form!.fluid).toBeNull()
  })

  it('case_validate refuses what the program refuses, in its words, and takes what it takes', async () => {
    const doc = parseJsonc(text).json as { vof: Record<string, unknown> }
    const rows: Array<[string, Record<string, unknown>]> = [
      ['pressure without a fluid', { fluid: undefined }], ['fluid is a number', { fluid: 5 }], ['fluid is null', { fluid: null }], ['fluid is a list', { fluid: ['nitrogen'] }], ['an unknown name', { fluid: 'propane' }], ['a short name', { fluid: 'LN2' }], ['another case', { fluid: 'Nitrogen' }],
      ['no pressure', { pressure: undefined }], ['pressure in words', { pressure: '101325' }], ['pressure is null', { pressure: null }], ['pressure is true', { pressure: true }], ['zero', { pressure: 0 }], ['below zero', { pressure: -5 }],
      ['under the triple point', { fluid: 'carbonDioxide', pressure: 400000 }], ['too near the critical point', { pressure: 3e6 }], ['bar for Pa', { pressure: 1.01325 }],
      ['one phase', { phases: [{}] }], ['no phases in the list', { phases: [] }], ['a negative density', { phases: [{ rho: -1 }, {}] }], ['a density in words', { phases: [{ rho: 'x' }, {}] }], ['sigma below zero', { sigma: -1 }],
      ['as it is', {}], ['its own density', { phases: [{ rho: 800 }, {}] }], ['its own names', { phases: [{ name: 'a' }, { name: 'b' }] }], ['methane', { fluid: 'methane', pressure: 150000 }], ['no evaporation', { phaseChange: undefined }],
    ]
    for (const [i, [name, over]] of rows.entries()) {
      const vof = Object.fromEntries(Object.entries({ ...doc.vof, ...over }).filter(([, v]) => v !== undefined))
      // Without evaporation the fast solver takes no temperature anywhere: that refusal is not about the fluid.
      const t = JSON.stringify({ ...doc, vof }, (k, v) => (k === 'T' && !vof.phaseChange ? undefined : v))
      const at = path.join(ws.root, 'cases', `wrong${i}.jsonc`)
      await fsp.writeFile(at, t)
      const said = await checkTank(at, ctx)
      const mine = (await validateCaseText(t, `cases/wrong${i}.jsonc`, ws.root)).errors
      expect([name, mine.length === 0], `${said.lines.at(-1)} / ${JSON.stringify(mine)}`).toEqual([name, said.ok])
      const word = said.lines.map((l) => l.replace(/^ofgpu-ultrafast: /, '')).find((l) => /^vof\.(fluid|pressure): /.test(l))
      if (!said.ok && word) {
        const m = mine.find((e) => e.pointer === `/${word.split(':')[0].replace('.', '/')}`)
        expect(m && `${m.pointer.slice(1).replace('/', '.')}: ${m.message}`, name).toContain(word)
      }
    }
  }, 60_000)

  it('C385: properties that no fluid has are refused in the program’s words, by the name of a fluid or by numbers', async () => {
    const numbers = parseJsonc(newTankCase(withTankEvaporation(newTankForm(), true))).json as { vof: Vof }
    type Vof = { phases: Array<Record<string, unknown>>; phaseChange: Record<string, unknown>; sigma: number }
    const wrong: Array<[string, (v: Vof) => void]> = [
      ['TSat', (v) => (v.phaseChange.TSat = 0)], ['TSat below', (v) => (v.phaseChange.TSat = -5)], ['latentHeat', (v) => (v.phaseChange.latentHeat = 0)], ['latentHeat below', (v) => (v.phaseChange.latentHeat = -2e6)],
      ['mu and nu', (v) => (v.phases[0].nu = 1e-6)], ['neither', (v) => delete v.phases[1].mu], ['rho', (v) => (v.phases[0].rho = -1000)], ['rho 0', (v) => (v.phases[1].rho = 0)], ['mu', (v) => (v.phases[0].mu = -1e-3)],
      ['nu', (v) => (v.phases[1] = { ...v.phases[1], mu: undefined, nu: -1e-6 })], ['sigma', (v) => (v.sigma = -0.07)], ['cp', (v) => (v.phases[0].cp = 0)], ['kappa', (v) => (v.phases[1].kappa = -0.6)],
      ['as it is', () => {}], ['no viscosity', (v) => (v.phases[0].mu = 0)], ['no surface tension', (v) => (v.sigma = 0)],
    ]
    const at = path.join(ws.root, 'cases', 'numbers.jsonc')
    for (const [name, change] of wrong) {
      const doc = structuredClone(numbers)
      change(doc.vof)
      const t = JSON.stringify(doc)
      await fsp.writeFile(at, t)
      const word = (await checkTank(at, ctx)).lines.at(-1)!.replace(/^ofgpu-ultrafast: /, '')
      const mine = (await validateCaseText(t, 'cases/numbers.jsonc', ws.root)).errors.map((e) => `${e.pointer.slice(1).replace(/\/(\d)/, '[$1]').replaceAll('/', '.')}: ${e.message}`)
      expect([name, mine], word).toEqual([name, /^vof\./.test(word) ? [word] : []])
    }
    const named = parseJsonc(text).json as { vof: Vof }
    const says = async (change: Partial<Record<keyof Vof, unknown>>) => (await validateCaseText(JSON.stringify({ ...named, vof: { ...named.vof, ...change } }), 'cases/numbers.jsonc', ws.root)).errors.map((e) => e.pointer)
    expect(await says({ phaseChange: { ...named.vof.phaseChange, TSat: 0 } })).toEqual(['/vof/phaseChange/TSat'])
    expect(await says({ phases: [{ mu: 1e-4, nu: 1e-7 }, {}] })).toEqual(['/vof/phases/0'])
    expect(await says({ phases: [{ nu: 1e-7 }, {}] })).toEqual([])
  }, 60_000)
})
