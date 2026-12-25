// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-07: boiling at a tank's walls in case_validate, the tank tools and the run manager. The wrong inputs, 100 of them at
// random, are held against ofgpu-ultrafast itself (`-check`) where it is built.
import { spawn, spawnSync } from 'node:child_process'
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
import { tankSet } from './tank.js'
import { setTankFluidProgram } from './tankFluid.js'

const EXE = findBinary({ binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }, 'ofgpu-ultrafast', 'single')
const SHIPPED = path.join(REPO_ROOT, 'ultrafast-mode', 'cases', 'warmHydrogenTank.jsonc')
/** The program is built and knows boiling: one before UF-07b refuses the shipped case. */
const knows = !!EXE && spawnSync(EXE, [SHIPPED, '-check'], { stdio: 'ignore' }).status === 0

type T = Record<string, unknown>
type Doc = T & { vof: T & { phaseChange: T }; patches: T[]; physics: T; initial: T }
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

const made = (f: (d: Doc) => void): string => {
  const d = structuredClone(parseJsonc(text).json) as Doc
  f(d)
  return JSON.stringify(d)
}
/** What the program says to a case it refuses, without its name; null: it takes it. */
const check = (file: string): Promise<string | null> =>
  new Promise((done, broke) => {
    const p = spawn(EXE!, [file, '-check'], { stdio: ['ignore', 'ignore', 'pipe'], windowsHide: true })
    let said = ''
    p.stderr.on('data', (b) => (said += String(b)))
    p.on('error', broke)
    p.on('close', (code) => done(code === 0 ? null : said.trim().replace(/^ofgpu-ultrafast: /, '')))
  })
const pointerOf = (key: string) => `/${key.replace(/^patches\["([^"]*)"\]/, 'patches.0').replaceAll('.', '/')}`

/** Hold each case against the program: refused by both or by neither, and its words among ours. Four programs at a time. */
async function against(rows: Array<[string, string]>): Promise<{ missed: string[]; refused: number }> {
  const missed: string[] = []
  let refused = 0
  const left = rows.map((r, i) => [i, ...r] as const)
  await Promise.all(Array.from({ length: 4 }, async () => {
    for (let row = left.shift(); row; row = left.shift()) {
      const [i, name, t] = row
      const file = path.join(ws.root, 'cases', `b_${i}.jsonc`)
      await fsp.writeFile(file, t)
      const said = await check(file)
      const mine = (await validateCaseText(t, 'cases/b.jsonc', ws.root)).errors
      if ((said === null) !== (mine.length === 0)) missed.push(`${name}: program ${said ?? 'takes it'}; mine ${JSON.stringify(mine)}`)
      else if (said !== null) {
        refused++
        const cut = said.indexOf(': ')
        const [key, words] = [said.slice(0, cut), said.slice(cut + 2)]
        if (!mine.some((e) => e.pointer === pointerOf(key) && e.message === words)) missed.push(`${name}: program ${said}; mine ${JSON.stringify(mine)}`)
      }
    }
  }))
  return { missed, refused }
}

const own = { rhoCpDelta: 1200 }
const plain = [{ type: 'zeroGradient' }, { type: 'fixedValue', value: 21 }, { type: 'fixedFluxTemperature', q: 5 }]
const change = (q: T) => (d: Doc) => void Object.assign(d.vof.phaseChange, q)
const wall = (w: T, q: T = {}) => (d: Doc) => {
  Object.assign(d.vof.phaseChange, q)
  d.patches[0].T = w
}
/** The numbers in place of the fluid's name. */
const numbers = (d: Doc) => {
  delete d.vof.fluid
  delete d.vof.pressure
  Object.assign(d.vof, { sigma: 0, gasSpace: { pressure: 1e5 }, phases: [{ name: 'l', rho: 70.9, mu: 1.3e-5, cp: 9700, kappa: 0.1 }, { name: 'g', rho: 1.33, mu: 1.1e-6, cp: 12000, kappa: 0.017 }] })
  Object.assign(d.vof.phaseChange, { TSat: 20.2, latentHeat: 4.46e5 })
}
const inTank = (w?: T) => (d: Doc) => {
  d.patches[0].T = { type: 'zeroGradient' }
  d.vof.tank = { shape: 'cylinder', axis: 'x', centre: [0.6, 0.4, 0.4], radius: 0.4, length: 1.2, ...(w && { T: w }) }
}
const both = (...f: Array<(d: Doc) => void>) => (d: Doc) => f.forEach((g) => g(d))
const ROWS: Array<[string, (d: Doc) => void]> = [
  ['as shipped', () => undefined], ['none', change({ boiling: 'none' })], ['another word', change({ boiling: 'film' })], ['a number', change({ boiling: 5 })], ['true', change({ boiling: true })], ['null', change({ boiling: null })],
  ['a limit', change({ bulkSuperheat: 5 })], ['a limit of zero', change({ bulkSuperheat: 0 })], ['below zero', change({ bulkSuperheat: -1.5 })], ['in words', change({ bulkSuperheat: '2' })], ['a limit, null', change({ bulkSuperheat: null })],
  ['a limit without boiling', (d) => { delete d.vof.phaseChange.boiling; d.vof.phaseChange.bulkSuperheat = 2 }], ['a limit beside none', change({ boiling: 'none', bulkSuperheat: 2 })], ['a wrong limit beside none', change({ boiling: 'none', bulkSuperheat: 'x' })],
  ['no name', numbers], ['no name, no boiling', both(numbers, (d) => delete d.vof.phaseChange.boiling)], ['no gravity', (d) => void (d.physics.gravity = [0, 0, 0])],
  ['insulated', wall(plain[0])], ['insulated, own heat', wall({ ...plain[0], wall: own })], ['held', wall(plain[1])], ['a flux', wall(plain[2])], ['no flux', wall({ type: 'fixedFluxTemperature', q: 0 })], ['no T', (d) => delete d.patches[0].T], ['held at 0 K', wall({ type: 'fixedValue', value: 0 })], ['held at 0 K, no boiling', wall({ type: 'fixedValue', value: 0 }, { boiling: 'none' })],
  ['round, held', inTank(plain[1])], ['round, insulated', inTank(plain[0])], ['round, no T', inTank()], ['round, own heat', inTank({ ...plain[0], wall: own })],
]

/** mulberry32: the same hundred cases every time. */
function random(seed: number): () => number {
  let a = seed
  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

describe('case_validate', () => {
  it.skipIf(!knows)('takes and refuses what ofgpu-ultrafast does of boiling, in its words', async () => {
    const { missed, refused } = await against(ROWS.map(([name, f]) => [name, made(f)]))
    expect(missed).toEqual([])
    expect(refused).toBeGreaterThan(14)
  }, 60_000)

  it.skipIf(!knows)('and of 100 cases at random (seed 7)', async () => {
    const rnd = random(7)
    const pick = <V,>(v: readonly V[]): V => v[Math.floor(rnd() * v.length)]
    const rows = Array.from({ length: 100 }, (_, i): [string, string] => {
      const f: Array<(d: Doc) => void> = []
      const b = pick(['poolBoiling', 'poolBoiling', 'poolBoiling', 'none', undefined, 'nucleate', 1, null])
      const bulk = pick([undefined, undefined, undefined, 0.5, 7, 0, -2, 'x', null])
      f.push((d) => { if (b === undefined) delete d.vof.phaseChange.boiling; else d.vof.phaseChange.boiling = b })
      if (bulk !== undefined) f.push(change({ bulkSuperheat: bulk }))
      if (rnd() < 0.15) f.push(numbers)
      if (rnd() < 0.1) f.push((d) => void (d.physics.gravity = [0, 0, 0]))
      const w = pick([{ type: 'externalConvection', h: 0.05, TInf: 300 }, { type: 'externalConvection', h: 0.05, TInf: 300, wall: own, layer: 'none' }, { ...plain[0], wall: own }, ...plain, { type: 'fixedValue', value: 0 }, { type: 'fixedValue', value: 25, layer: 'age' }])
      f.push(rnd() < 0.4 ? inTank(w) : wall(w))
      return [`${i} ${JSON.stringify({ b, bulk, w })}`, made(both(...f))]
    })
    const { missed, refused } = await against(rows)
    expect(missed).toEqual([])
    expect(refused).toBeGreaterThan(30)
    expect(refused).toBeLessThan(90)
  }, 60_000)

  it('says who reads the key, whatever it holds, and does not send the case to ofgpu-vof', async () => {
    for (const boiling of ['poolBoiling', 'none']) {
      const r = await validateCaseText(made(both(wall(plain[1], { boiling, layer: 'age' }), (d) => delete d.vof.gasSpace)), 'cases/b.jsonc', ws.root)
      if (EXE) expect(r.errors).toEqual([])
      expect(r.warnings.find((w) => w.pointer === '/vof/phaseChange/boiling')?.message).toMatch(/only ofgpu-ultrafast/)
      expect(r.suggestedDrivers).toContain('ofgpu-ultrafast')
      expect(r.suggestedDrivers).not.toContain('ofgpu-vof')
    }
  })

  it.skipIf(!knows)('three refusals need the mesh, and the program says them with `-check` or, before UF-09, as the run starts; two of them are told here', async () => {
    const rows: Array<[string, (d: Doc) => void, RegExp, string | null]> = [
      ['warm liquid', (d) => void ((d.initial.regions as T[])[0].T = 24), /^initial\.T: 0\.000 m below the surface there is liquid 3\.77\d K above saturation/, '/initial/T'],
      ['full', both((d) => delete d.vof.gasSpace, (d) => void ((d.initial.regions as T[])[0].box = { min: [-9, -9, -9], max: [9, 9, 9] })), /^vof\.phaseChange\.boiling: the tank is full/, null],
      ['rooms', both(inTank(plain[1]), (d) => void ((d.vof.tank as T).baffles = [{ normal: 'x', at: 0.6 }])), /^vof\.tank\.baffles: part the closed tank into 2 rooms/, '/vof/tank/baffles'],
    ]
    for (const [name, f, words, pointer] of rows) {
      const file = path.join(ws.root, 'cases', 'mesh.jsonc')
      await fsp.writeFile(file, made(f))
      const said = (await check(file)) ?? spawnSync(EXE!, [file, '-endTime', '0.01', '-noWrite'], { encoding: 'utf8' }).stderr.trim().split('\n').at(-1)!.replace(/^ofgpu-ultrafast: /, '')
      expect([name, said]).toEqual([name, expect.stringMatching(words)])
      const { errors } = await validateCaseText(await fsp.readFile(file, 'utf8'), 'cases/mesh.jsonc', ws.root)
      expect([name, errors.map((e) => e.pointer)]).toEqual([name, pointer ? [pointer] : []])
      if (name === 'warm liquid') expect(said).toBe(`initial.T: ${errors[0].message}`)
    }
  }, 60_000)
})

describe('the tank tools', () => {
  const tool = async (over: T) => runTool('tank_set', { ...Object.fromEntries(Object.keys(tankSet.schema.shape).map((k) => [k, null])), ...over }, ctx)
  const changeOf = async (p: string) => (parseJsonc(await fsp.readFile(path.join(ws.root, p), 'utf8')).json as Doc).vof.phaseChange

  it.skipIf(!knows)('open the shipped tank with boiling on and save it without a change', async () => {
    const r = (await runTool('tank_read', { path: 'cases/warm.jsonc' }, ctx)).data as TankCaseReply
    expect(r.form?.evaporation).toMatchObject({ boiling: true, bulkSuperheat: null })
    expect(r.notes.map((n) => n.code)).toEqual(expect.arrayContaining(['boilingCurve', 'boilingCells']))
    const s = (await tool({ path: 'cases/warm.jsonc', create: false })).data as TankSaveReply & T
    expect([s.edited, s.boilingSwitchedOn]).toEqual([[], undefined])
    await fsp.writeFile(path.join(ws.root, 'cases', 'plain.jsonc'), text.replace(', "boiling": "poolBoiling"', ''))
    const plainly = (await runTool('tank_read', { path: 'cases/plain.jsonc' }, ctx)).data as TankCaseReply
    expect([plainly.form?.evaporation?.boiling, plainly.notes.map((n) => n.code).includes('wallBoils')]).toEqual([false, true])
    expect(await fsp.readFile(path.join(ws.root, 'cases', 'warm.jsonc'), 'utf8')).toBe(text)
  })

  it.skipIf(!knows)('tank_set switches it on by itself where the wall gets hot enough and says so, and leaves it out when told; the program takes each file', async () => {
    const p = 'cases/s.jsonc'
    const first = (await tool({ path: p, create: true, fluid: 'nitrogen', wall: 'temperature', wallValue: 85 })).data as TankSaveReply & T
    expect([first.check.ok, first.schemaErrors, first.boilingSwitchedOn]).toEqual([true, [], expect.stringMatching(/Tell the user/)])
    expect(await changeOf(p)).toMatchObject({ boiling: 'poolBoiling' })
    const more = (await tool({ path: p, create: false, bulkSuperheat_K: 3 })).data as TankSaveReply & T
    expect([more.check.ok, more.boilingSwitchedOn, (await changeOf(p)).bulkSuperheat]).toEqual([true, undefined, 3])
    const off = (await tool({ path: p, create: false, boiling: false })).data as TankSaveReply
    expect([off.check.ok, off.notes.map((n) => n.code).includes('wallBoils')]).toEqual([true, true])
    for (const k of ['boiling', 'bulkSuperheat']) expect(await changeOf(p)).not.toHaveProperty(k)
  }, 60_000)

  it.skipIf(!knows)('tank_set refuses what the program would not take, by its reason', async () => {
    const why = async (over: T) => (await tool({ path: 'cases/no.jsonc', create: true, fluid: 'nitrogen', evaporation: true, ...over })).error?.message
    expect(await why({ boiling: true })).toMatch(/no wall passes heat/)
    expect(await why({ boiling: true, fluid: null, writeNumbers: null, wall: 'temperature', wallValue: 85, evaporation: false })).toMatch(/no evaporation/)
    expect(await why({ bulkSuperheat_K: 3 })).toMatch(/belongs to boiling/)
  })

  it.skipIf(!knows)('a run of the shipped tank: what boiled is what the program says, a part of what evaporated, and the heat still adds up', async () => {
    const file = path.join(ws.root, 'cases', 'warm.jsonc')
    const ran = spawnSync(EXE!, [file, '-endTime', '2'], { encoding: 'utf8', cwd: ws.root })
    expect(ran.status, ran.stderr).toBe(0)
    const boiled = Number(/(\S+) kg of what evaporated boiled at the walls/.exec(ran.stdout)![1])
    const walls = /walls: (\S+) J went through them into the fluid; .* hold (\S+) J/.exec(ran.stdout)!
    const run = ((await runTool('tank_results', { path: 'cases/warm.jsonc' }, ctx)).data as { runs: T[] }).runs[0]
    expect(boiled).toBeGreaterThan(0)
    expect(Math.abs((run.boiledAtWalls_kg as number) / boiled - 1)).toBeLessThan(1e-3)
    expect(run.boilingCaution).toMatch(/two or three.*cells/)
    const heat = run.wallEnergy_J as Record<string, number>
    expect(Math.abs(heat.fromWallsIntoFluid / Number(walls[1]) - 1)).toBeLessThan(1e-3)
    expect(heat.fromOutside + heat.givenUpByTheWallsThemselves).toBeCloseTo(heat.fromWallsIntoFluid, 6)
    // From outside: h (TInf - T) over the box's 5.12 m2 for 2 s, at most.
    expect(heat.fromOutside).toBeGreaterThan(0)
    expect(heat.fromOutside).toBeLessThan(0.05 * 280 * 5.12 * 2 * 1.05)
  }, 120_000)
})

it('ofgpu-vof is started on boiling neither alone nor as the second program of a check', async () => {
  await fsp.writeFile(path.join(ws.root, 'cases', 'v.jsonc'), made(both(wall(plain[1]), (d) => delete d.vof.gasSpace)))
  const runs = await createRunManager({ config: ws.config, dispatch: () => { throw new Error('not spawned in this test') } })
  try {
    const start = (binary: string, flag?: string) => runs.start({ binary, casePath: 'cases/v.jsonc', positionals: [], args: flag ? [{ flag, value: flag === '-with' ? 'ofgpu-vof' : true }] : [], label: null })
    await expect(start('ofgpu-vof')).rejects.toThrow(/states boiling at the walls.*-fine/)
    await expect(start('ofgpu-ultrafast-verify', '-with')).rejects.toThrow(/states boiling at the walls.*not a second opinion/)
    await runs.wait((await start('ofgpu-ultrafast-verify', '-fine')).id, { maxMs: 5000 })
    expect(runs.list()).toHaveLength(1)
  } finally {
    await runs.shutdown()
  }
})
