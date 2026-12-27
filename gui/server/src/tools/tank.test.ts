// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { isTankNamed, newTankCase, newTankForm, readTankForm, tankCellsFor, tankEdits, tankExtent, tankLevelAt, tankNotes, withTankEvaporation, withTankFluid, withTankPressure, withTankShape, TANK_FLUIDS, TANK_MOVES, type TankCaseReply, type TankForm, type TankResultsReply, type TankSaturated, type TankSaveReply } from '@cfd/shared'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { parseJsonc } from '../formats/casejsonc.js'
import { getCaseSchema } from '../registry/schema.js'
import { findBinary } from '../runs/dispatch.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { setSchemaValidator, validateCaseText } from './case.js'
import type { ToolContext } from './context.js'
import { runTool } from './index.js'
import { applyTankEdits, changeTank, checkTank, saveTank } from './tank.js'

const CASES = path.join(REPO_ROOT, 'cases')
/** As `ofgpu-ultrafast fluid nitrogen 101325` prints it. */
const N2: TankSaturated = { TSat: 77.354995, latentHeat: 199176.051, liquid: { cp: 2041.49296, kappa: 0.144772669, mu: 0.000160661427, rho: 806.084424 }, molarMass: 0.02801348, name: 'nitrogen', pressure: 101325, sigma: 0.00891636531, vapour: { cp: 1123.92614, kappa: 0.00718755094, mu: 5.44401239e-6, rho: 4.61213717 } }
let ws: TempWorkspace
let ctx: ToolContext
beforeAll(async () => {
  ws = await makeWorkspace()
  await fsp.copyFile(path.join(CASES, 'sloshingTank.jsonc'), path.join(ws.root, 'cases', 'sloshingTank.jsonc'))
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  setSchemaValidator((json) => schema.validate(json))
  // The programs, if they are built, are those of this repository.
  const config = { ...ws.config, demo: false }
  ctx = { config, hub: fakeHub(), runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', effort: 'high', notifyOnRunEnd: true, locale: 'en' }, toolUseId: 'toolu_1' }
})
afterAll(async () => {
  setSchemaValidator(null)
  await ws.cleanup()
})

const repo = (): ToolContext => ({ ...ctx, config: { ...ctx.config, workspaceRoot: REPO_ROOT, binDir: null } })
const json = (text: string) => parseJsonc(text).json
const form = (text: string): TankForm => {
  const r = readTankForm(json(text))
  if (!r.ok) throw new Error(r.reason)
  return r.form
}

describe('a tank read and written back', () => {
  it('every tank case in cases/ keeps every byte', async () => {
    const seen: string[] = []
    for (const name of (await fsp.readdir(CASES)).filter((n) => n.endsWith('.jsonc'))) {
      const text = await fsp.readFile(path.join(CASES, name), 'utf8')
      const doc = json(text) as { vof?: unknown } | null
      if (!doc?.vof) continue
      seen.push(name)
      // A case that names its fluid is read with the numbers of the table, which only the program has: here those of 1 atm.
      const table = isTankNamed(doc) ? N2 : null
      const read = readTankForm(doc, table)
      if (!read.ok) throw new Error(`${name}: ${read.reason}`)
      const after = applyTankEdits(text, tankEdits(doc, read.form, table))
      expect(after, name).toBe(text)
      expect(json(after), name).toEqual(doc)
    }
    expect(seen).toEqual(expect.arrayContaining(['damBreak.jsonc', 'nitrogenTankAccurate.jsonc', 'sloshingTank.jsonc']))
  })

  it('the shipped sloshing tank in the words of the form', async () => {
    const f = form(await fsp.readFile(path.join(CASES, 'sloshingTank.jsonc'), 'utf8'))
    expect(f).toMatchObject({ flat: true, shape: 'box', size: [0.02, 1, 0.8], level: 0.5, cells: [1, 50, 40], top: 'open', evaporation: null, endTime: 3 })
    expect(f.motion).toMatchObject({ pivot: [-0.01, 0, 0], ramp: 1.2, table: null })
    expect(f.motion!.moves.roll).toEqual([{ amplitude: 3, period: 1.2, phase: 0 }])
    // damBreak starts from a column, which is no level: it is shown and left alone.
    expect(form(await fsp.readFile(path.join(CASES, 'damBreak.jsonc'), 'utf8')).level).toBeNull()
  })

  it('one change is one place in the file, and its comments and unknown keys stay', async () => {
    const text = (await fsp.readFile(path.join(CASES, 'sloshingTank.jsonc'), 'utf8')).replace('"name": "sloshingTank",', '"name": "sloshingTank",\n  "myOwnNote": { "keep": [1, 2] }, // mine')
    const f = form(text)
    const roll = structuredClone(f)
    roll.motion!.moves.roll[0].amplitude = 5
    expect(applyTankEdits(text, tankEdits(json(text), roll))).toBe(text.replace('"amplitude": 3', '"amplitude": 5'))
    expect(applyTankEdits(text, tankEdits(json(text), { ...f, level: 0.4 }))).toBe(text.replace('"max": [2, 0.5, 1]', '"max": [2, 0.4, 1]'))
    const hot = withTankEvaporation(withTankFluid(f, 'LN2'), true)
    const after = applyTankEdits(text, tankEdits(json(text), hot))
    expect(after).toContain('// mine')
    expect(after).toContain('// Degrees and seconds, about +z.')
    expect(form(after)).toEqual({ ...hot, wall: { kind: 'insulated' } })
    // C388: physics.fluid names the same liquid as the phases.
    expect((json(after) as { physics: { fluid: object } }).physics.fluid).toMatchObject({ nu: Number((hot.liquid.mu / hot.liquid.rho).toPrecision(12)), TRef: 77.355 })
    // And off again: nothing of it is left behind; the viscosity is now the one of the form's water.
    const off = applyTankEdits(after, tankEdits(json(after), withTankFluid({ ...withTankEvaporation(hot, false), wall: { kind: 'unstated' } }, 'water')))
    const was = json(text) as { physics: { fluid: { nu: number } } }
    was.physics.fluid.nu = 1.00380685233e-6
    expect(json(off)).toEqual(was)
  })

  it('walls that state no T are named, and a save writes what they are', () => {
    const f: TankForm = { ...newTankForm(), top: 'closed' }
    const doc = json(newTankCase(f)) as { patches: Array<Record<string, unknown>> }
    for (const p of doc.patches) delete p.T
    const text = JSON.stringify(doc, null, 2)
    expect(form(text).wall).toEqual({ kind: 'unstated' })
    expect(tankNotes(form(text)).map((n) => n.code)).toContain('wall')
    expect(tankEdits(doc, form(text))).toEqual([])
    const saved = json(applyTankEdits(text, tankEdits(doc, { ...form(text), endTime: 7 }))) as { patches: Array<{ T?: unknown }>; run: { endTime: number } }
    expect(saved.run.endTime).toBe(7)
    expect(saved.patches.map((p) => p.T)).toEqual([{ type: 'zeroGradient' }])
  })
})

/** Park and Miller's minimal generator: the same twenty tanks every time. */
function dice(seed: number) {
  let s = seed
  const next = () => (s = (s * 48271) % 2147483647) / 2147483647
  return { in: (a: number, b: number) => Number((a + (b - a) * next()).toPrecision(3)), pick: <T,>(v: readonly T[]): T => v[Math.floor(next() * v.length)], chance: (p: number) => next() < p }
}

function randomTank(seed: number): TankForm {
  const d = dice(seed * 7919)
  let f = newTankForm()
  f = { ...f, name: `tank ${seed}`, evaporation: null }
  f = withTankFluid(f, d.pick(TANK_FLUIDS).id)
  const flat = d.chance(0.3)
  const shape = flat ? d.pick(['box', 'cylinder'] as const) : d.pick(['box', 'cylinder', 'sphere'] as const)
  const radius = d.in(0.3, 15)
  f = withTankShape(f, { flat, shape, size: [flat ? 0.05 : d.in(0.5, 40), d.in(0.5, 40), d.in(0.5, 25)], axis: flat ? 'along' : d.pick(['along', 'across', 'up'] as const), radius, length: flat ? 0.05 : d.in(0.5, 40), headDepth: flat ? 0 : d.pick([0, radius, Number((radius / 2).toPrecision(3))]) })
  f = { ...f, cells: tankCellsFor(f, Math.max(...tankExtent(f).slice(1)) / d.pick([12, 20, 31])) }
  f = { ...f, level: tankLevelAt(f, d.in(0.1, 0.95)), top: shape === 'box' ? d.pick(['open', 'closed'] as const) : 'closed' }
  const ext = tankExtent(f)
  if (d.chance(0.5)) f.baffles.push({ normal: 'across', at: Number((ext[1] * d.in(-0.3, 0.3)).toPrecision(3)), min: null, max: d.chance(0.5) ? [ext[0], ext[1], Number((ext[2] * 0.6).toPrecision(3))] : null, holes: d.chance(0.5) ? [{ centre: [0, 0, Number((ext[2] * 0.3).toPrecision(3))], radius: Number((ext[2] * 0.1).toPrecision(3)) }] : [] })
  if (!flat && d.chance(0.3)) f.baffles.push({ normal: 'along', at: 0, min: null, max: null, holes: [{ min: [-1, -ext[1] / 8, 0], max: [1, ext[1] / 8, ext[2] / 4] }] })
  if (f.liquid.name !== 'water' && d.chance(0.7)) {
    f = withTankEvaporation(f, true)
    f = { ...f, wall: d.pick([{ kind: 'insulated' }, { kind: 'temperature', T: f.evaporation!.boilingT + 2 }, { kind: 'flux', q: d.in(1, 50) }] as const), evaporation: { ...f.evaporation!, layerAge: d.pick([0, 5]), renewal: d.pick([null, 'none', 'breaking'] as const) } }
  }
  const moves = { surge: [], sway: [], heave: [], roll: [], pitch: [], yaw: [] } as NonNullable<TankForm['motion']>['moves']
  for (const m of flat ? (['sway', 'heave', 'roll'] as const) : TANK_MOVES) for (let i = d.pick([0, 0, 1, 2]); i > 0; i--) moves[m].push({ amplitude: d.in(0.05, 4), period: d.in(1, 15), phase: d.pick([0, 90]) })
  f.motion = Object.values(moves).some((m) => m.length) ? { pivot: [0, d.pick([0, 1.5]), d.in(-5, 5)], ramp: d.pick([0, 3]), table: null, sea: null, moves } : null
  return withTankPressure(null, { ...f, endTime: d.in(1, 60) })
}

const built = findBinary({ binDir: null, workspaceRoot: REPO_ROOT }, 'ofgpu-ultrafast', 'single') !== null
describe('twenty random tanks', () => {
  it('each is written, passes the schema and comes back as the same form', async () => {
    for (let i = 1; i <= 20; i++) {
      const f = randomTank(i)
      expect(tankNotes(f).filter((n) => n.level === 'error'), `tank ${i}`).toEqual([])
      const text = newTankCase(f)
      expect((await validateCaseText(text, 'cases/x.jsonc', ws.root)).errors, `tank ${i}`).toEqual([])
      const back = form(text)
      // What the shape or a case without evaporation does not state is not in the file.
      const same = (q: TankForm) => ({
        ...q, wall: q.evaporation ? q.wall : null, liquid: q.evaporation ? q.liquid : { ...q.liquid, cp: null, kappa: null }, gas: q.evaporation ? q.gas : { ...q.gas, cp: null, kappa: null },
        size: q.shape === 'box' ? q.size : null, radius: q.shape === 'box' ? null : q.radius, axis: q.shape === 'cylinder' ? q.axis : null, length: q.shape === 'cylinder' ? q.length : null, headDepth: q.shape === 'cylinder' ? q.headDepth : null, accurateStep: null,
      })
      expect(same(back), `tank ${i}`).toEqual(same(f))
      expect(tankEdits(json(text), back), `tank ${i}`).toEqual([])
    }
  }, 60_000)

  it.skipIf(!built)('ofgpu-ultrafast -check takes each of them', async () => {
    for (let i = 1; i <= 20; i++) {
      const file = path.join(ws.root, 'cases', `random${i}.jsonc`)
      await fsp.writeFile(file, newTankCase(randomTank(i)))
      const c = await checkTank(file, repo())
      expect(c.ran && c.ok, `tank ${i}: ${c.lines.join('\n')}`).toBe(true)
    }
  }, 120_000)
})

describe('the tank tools', () => {
  const set = (over: Record<string, unknown>) => ({ path: 'cases/mine.jsonc', create: true, example: null, fluid: null, pressure_bar: null, writeNumbers: null, shape: null, flat: null, size_m: null, cylinderAxis: null, radius_m: null, length_m: null, headDepth_m: null, baffles: null, top: null, closed: null, vent_bar: null, buoyancy: null, beta_per_K: null, fillPercent: null, level_m: null, cellSize_m: null, evaporation: null, liquidT_K: null, gasT_K: null, wall: null, wallValue: null, wallU_W_per_m2K: null, outsideT_K: null, wallHeatCapacity_J_per_m2K: null, wallStartT_K: null, wallLayer: null, boiling: null, bulkSuperheat_K: null, waveMixing: null, motion: null, sea: null, ramp_s: null, pivotHeight_m: null, endTime_s: null, loads: null, momentsAbout_m: null, pressurePoints: null, pressureSolver: null, ...over })

  it('tank_set makes a tank from plain words, tank_read shows it, a second tank_set changes it', async () => {
    const made = await runTool('tank_set', set({ fluid: 'LH2', shape: 'cylinder', cylinderAxis: 'along', radius_m: 2, length_m: 6, headDepth_m: 2, fillPercent: 80, cellSize_m: 0.2, motion: [{ move: 'roll', amplitude: 8, period_s: 9, phase_deg: 0 }] }), ctx)
    expect(made.error).toBeUndefined()
    const m = made.data as TankSaveReply
    expect(m.schemaErrors).toEqual([])
    expect(m.form).toMatchObject({ name: 'mine', shape: 'cylinder', radius: 2, length: 6, headDepth: 2, cells: [50, 20, 20], liquid: { rho: 70.85 } })
    expect(m.summary).toMatchObject({ fluid: 'LH2', fillPercentOfVolume: 80 })
    const again = await runTool('tank_set', set({}), ctx)
    expect(again.error?.code).toBe('EXISTS')
    const read = (await runTool('tank_read', { path: 'cases/mine.jsonc' }, ctx)).data as TankCaseReply
    expect(read.form).toEqual(m.form)
    const changed = (await runTool('tank_set', set({ create: false, endTime_s: 20 }), ctx)).data as TankSaveReply
    expect(changed.edited).toEqual(['/run/endTime'])
  })

  it('a file changed since the form was opened is not written over, nor a form with an error', async () => {
    const read = (await runTool('tank_read', { path: 'cases/sloshingTank.jsonc' }, ctx)).data as TankCaseReply
    const save = (over: Partial<TankForm>, baseHash: string) => saveTank({ path: 'cases/sloshingTank.jsonc', form: { ...read.form!, ...over }, baseHash, create: false }, ctx)
    expect((await save({ endTime: 4 }, 'something else')).error?.code).toBe('CONFLICT')
    expect((await save({ level: 9 }, read.hash)).error?.message).toMatch(/level must be between/)
    expect(((await save({}, read.hash)).data as TankSaveReply).hash).toBe(read.hash)
  })

  it('evaporation, walls and stopping the motion', () => {
    const f = changeTank(newTankForm(), set({ evaporation: true, wall: 'flux', wallValue: 12, motion: [], liquidT_K: 80 }) as never)
    expect(f).toMatchObject({ motion: null, wall: { kind: 'flux', q: 12 }, evaporation: { liquidT: 80, layer: 'age' } })
  })

  it('tank_results gives the numbers of the tables, says a stopped run, a changed case and what the program said', async () => {
    expect((await runTool('tank_results', { path: 'cases/sloshingTank.jsonc' }, ctx)).error?.code).toBe('NOT_FOUND')
    const dir = path.join(ws.root, 'cases', 'sloshingTank_ultrafast')
    await fsp.mkdir(dir)
    const csv = 't,cx,cy,interfaceArea,liquidMassRate,evaporatedMass,breakingLoss\n0,5e-1,2.5e-1,1,0,0,0\n1,5.1e-1,2.6e-1,1.2,-1e-3,7.25e-4,0\n1.5,4.9e-1,2.55e-1,1.1,-1e-3,1.25e-3,2e-4\n'
    await fsp.writeFile(path.join(dir, 'tankHistory.csv'), csv)
    const r = await runTool('tank_results', { path: 'cases/sloshingTank.jsonc' }, ctx)
    const d = r.data as { runs: Array<Record<string, unknown>>; caution: string }
    expect(d.runs[0]).toMatchObject({ program: 'ofgpu-ultrafast', source: 'cases/sloshingTank_ultrafast/tankHistory.csv', state: 'stopped', reachedTime_s: 1.5, endTime_s: 3, evaporatedMass_kg: 1.25e-3, meanEvaporation_kg_per_h: 3, surfaceBroke: true })
    expect(d.runs[0].centroid_m).toMatchObject({ cx: { first: 0.5, min: 0.49, max: 0.51, last: 0.49 } })
    expect(d.caution).toMatch(/must not be given as the boil-off rate.*surface broke/i)
    const later = new Date(Date.now() + 5000)
    await fsp.utimes(path.join(ws.root, 'cases', 'sloshingTank.jsonc'), later, later)
    expect(((await runTool('tank_results', { path: 'cases/sloshingTank.jsonc' }, ctx)).data as { runs: Array<Record<string, unknown>> }).runs[0].caseChangedSince).toBe(true)
  })

  it('the report of a comparison comes with its verdict and its own two tables', async () => {
    const v = path.join(ws.root, 'cases', 'mine_verify')
    for (const d of ['fast', 'fine', 'accurate/case_jsonc']) {
      await fsp.mkdir(path.join(v, d), { recursive: true })
      await fsp.writeFile(path.join(v, d, 'tankHistory.csv'), 't,cx\n0,1\n1,2\n')
    }
    await fsp.writeFile(path.join(v, 'verify.md'), '# 검증 보고서: mine\n\n**결론:** 0~1 s를 비교했습니다. 맞습니다.\n\n`fine/tankHistory.csv`\n')
    const { tankResults } = await import('./tank.js')
    const r = (await tankResults('cases/mine.jsonc', ctx)).data as TankResultsReply
    expect(r.verify?.verdict).toBe('**결론:** 0~1 s를 비교했습니다. 맞습니다.')
    expect(r.verify?.runs.map((x) => x.dir)).toEqual(['cases/mine_verify/fast', 'cases/mine_verify/fine'])
  })
})
