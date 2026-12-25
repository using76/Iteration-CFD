// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-08: the loads on the tank and the pressure points in case_validate, the tank tools and the run manager. Wrong inputs
// and points off the walls, 60 of them at random, are held against ofgpu-ultrafast itself where it is built.
import { spawn, spawnSync } from 'node:child_process'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { newTankCase, newTankForm, readTankForm, tankPointNear, type TankCaseReply, type TankForm, type TankResultsReply, type TankSaveReply } from '@cfd/shared'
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
const SHIPPED = path.join(REPO_ROOT, 'ultrafast-mode', 'cases', 'nitrogenTank.jsonc')
type T = Record<string, unknown>
type Doc = T & { vof: T; mesh: { boundaries: Record<string, string> }; patches: T[]; run: T }

let ws: TempWorkspace
let ctx: ToolContext
/** The program is built and knows the two keys: one before UF-08 refuses them. */
let knows = false
beforeAll(async () => {
  ws = await makeWorkspace()
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  setSchemaValidator((json) => schema.validate(json))
  setTankFluidProgram(() => EXE)
  ctx = { config: { ...ws.config, demo: false, binDir: EXE ? path.dirname(EXE) : null }, hub: fakeHub(), runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', overrides: {} } } as unknown as ToolContext
  if (EXE) {
    const f = path.join(ws.root, 'cases', 'probe.jsonc')
    await fsp.writeFile(f, box((d) => void (d.vof.loads = {})))
    knows = spawnSync(EXE, [f, '-check'], { stdio: 'ignore' }).status === 0
  }
})
afterAll(async () => {
  setTankFluidProgram(() => null)
  await ws.cleanup()
})

const small = (): TankForm => ({ ...newTankForm(), evaporation: null, loads: null, cells: [20, 10, 10], endTime: 1, motion: null })
const box = (f: (d: Doc) => void, form: TankForm = small()): string => {
  const d = parseJsonc(newTankCase(form)).json as Doc
  f(d)
  return JSON.stringify(d)
}
const run = (args: string[]): Promise<string | null> =>
  new Promise((done, broke) => {
    const p = spawn(EXE!, args, { stdio: ['ignore', 'ignore', 'pipe'], windowsHide: true })
    let said = ''
    p.stderr.on('data', (b) => (said += String(b)))
    p.on('error', broke)
    p.on('close', (code) => done(code === 0 ? null : said.trim().split('\n').at(-1)!.replace(/^ofgpu-ultrafast: /, '')))
  })
const pointerOf = (key: string) => `/${key.replace(/\[(\d+)\]/g, '.$1').replaceAll('.', '/')}`

/** What the program refuses a case for, or null: it is one refusal, whether `-check` says it or, before UF-09, the run as it starts. */
const refusal = async (file: string): Promise<string | null> => (await run([file, '-check'])) ?? run([file, '-endTime', '1e-6', '-noWrite'])

/** Four at a time; what a case is refused for by the program and here, or not. `far`: for a point off the walls. */
async function against(rows: Array<[string, string]>): Promise<{ missed: string[]; refused: number; far: number }> {
  const missed: string[] = []
  let [refused, far] = [0, 0]
  const left = rows.map((r, i) => [i, ...r] as const)
  await Promise.all(Array.from({ length: 4 }, async () => {
    for (let row = left.shift(); row; row = left.shift()) {
      const [i, name, t] = row
      const file = path.join(ws.root, 'cases', `l_${i}.jsonc`)
      await fsp.writeFile(file, t)
      const said = await refusal(file)
      const { errors: mine, warnings } = await validateCaseText(t, 'cases/l.jsonc', ws.root)
      // On the round wall the cells may decide, and that is told as a warning, whatever comes of it.
      const cells = !mine.length && warnings.some((w) => /may be more than a cell off/.test(w.message))
      if (cells) {
        if (said !== null && !/from the nearest wall/.test(said)) missed.push(`${name}: program ${said}; mine a warning`)
      } else if ((said === null) !== (mine.length === 0)) missed.push(`${name}: program ${said ?? 'takes it'}; mine ${JSON.stringify(mine)}`)
      else if (said !== null) {
        const cut = said.indexOf(': ')
        const [key, words] = [said.slice(0, cut), said.slice(cut + 2)]
        const off = / is ([\d.]+) m from the nearest wall/.exec(words)
        if (off) far++
        else refused++
        const form = off ? readTankForm(JSON.parse(t)) : null
        // The distance is to the drawn wall here and to the cells' there: the same number in a box.
        const loose = form?.ok && (form.form.shape !== 'box' || form.form.baffles.length > 0)
        const plain = (s: string) => (loose ? s.replace(/ is [\d.]+ m from/, ' is far from') : s)
        // Of two points the first may be one the cells decide: a warning here, and the second an error.
        const unsure = off && warnings.some((w) => w.pointer === pointerOf(key) && /may be more than a cell off/.test(w.message))
        if (!unsure && !mine.some((e) => e.pointer === pointerOf(key) && plain(e.message) === plain(words))) missed.push(`${name}: program ${said}; mine ${JSON.stringify(mine)}`)
      }
    }
  }))
  return { missed, refused, far }
}

/** mulberry32: the same cases every time. */
function random(seed: number): () => number {
  let a = seed
  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const L = (loads: unknown) => (d: Doc) => void (d.vof.loads = loads)
const P = (points: unknown) => (d: Doc) => void (d.vof.pressurePoints = points)
const at = [0, 0.5, 0.5]
const ROWS: Array<[string, (d: Doc) => void]> = [
  ['nothing', () => undefined], ['loads', L({})], ['null', L(null)], ['a number', L(5)], ['a list', L([])], ['two numbers', L({ about: [1, 2] })], ['four', L({ about: [1, 2, 3, 4] })], ['a word', L({ about: 'x' })], ['a word in it', L({ about: [1, 'a', 2] })], ['null in it', L({ about: [1, null, true] })],
  ['about null', L({ about: null })], ['about a map', L({ about: {} })], ['another key', L({ abot: 1 })], ['a word for all', L({ patches: 'some' })], ['all', L({ patches: 'all' })], ['no such wall', L({ patches: ['nope'] })], ['the open top', L({ patches: ['top'] })], ['a side', L({ patches: ['floor'] })], ['a plate it has not', L({ patches: ['baffle0'] })], ['none', L({ patches: [] })], ['a number for a wall', L({ patches: [3] })], ['walls null', L({ patches: null })], ['walls a map', L({ patches: {} })],
  ['points a map', P({})], ['points null', P(null)], ['no points', P([])], ['65 points', P(Array.from({ length: 65 }, (_, i) => ({ name: `p${i}`, position: at })))], ['64 points', P(Array.from({ length: 64 }, (_, i) => ({ name: `p${i}`, position: at })))], ['a number for a point', P([3])], ['an empty point', P([{}])], ['no place', P([{ name: 'a' }])], ['a space', P([{ name: 'a b', position: at }])], ['a dash', P([{ name: 'a-b', position: at }])], ['no letters', P([{ name: '', position: at }])],
  ['twice', P([{ name: 'a', position: at }, { name: 'a', position: at }])], ['a number for a name', P([{ name: 3, position: at }])], ['more in it', P([{ name: 'a', position: at, x: 1 }])], ['Korean', P([{ name: '센서_1', position: at }])], ['a word for a place', P([{ name: 'a', position: 'x' }])],
]

describe('case_validate', () => {
  it('takes and refuses what ofgpu-ultrafast does of the loads and the points, in its words', async () => {
    if (!knows) return
    const { missed, refused } = await against(ROWS.map(([name, f]) => [name, box(f)]))
    expect(missed).toEqual([])
    expect(refused).toBeGreaterThan(24)
  }, 60_000)

  it('and of 60 cases at random (seed 8), with the points off the walls', async () => {
    if (!knows) return
    const rnd = random(8)
    const pick = <V,>(v: readonly V[]): V => v[Math.floor(rnd() * v.length)]
    const rows = Array.from({ length: 60 }, (_, i): [string, string] => {
      const base = small()
      const plate = { normal: pick(['along', 'across'] as const), at: 0.1, min: null, max: [9, 9, pick([0.4, 0.8])] as [number, number, number], holes: [] }
      const form: TankForm = { ...base, ...pick([{}, {}, { top: 'closed' as const }, { shape: 'cylinder' as const, axis: 'along' as const, radius: 0.5, length: 1, headDepth: pick([0, 0.25, 0.5]) }, { shape: 'sphere' as const, radius: 0.5, cells: [16, 16, 16] as [number, number, number] }]), ...(rnd() < 0.3 ? { baffles: [plate] } : {}) }
      const place = () => [0, 1, 2].map((d) => Number(((rnd() < 0.5 ? pick([0, 1]) : rnd()) * [2, 1, 1][d] + (rnd() < 0.3 ? 0.25 * (rnd() - 0.5) : 0)).toFixed(3)))
      const f: Array<(d: Doc) => void> = []
      const loads = pick([undefined, {}, { patches: ['floor'] }, { patches: ['tank'] }, { about: [0, 0, pick([1, 'a'])] }])
      if (loads) f.push(L(loads))
      f.push(P(Array.from({ length: pick([1, 1, 2]) }, (_, k) => ({ name: pick([`p${k}`, `p${k}`, `p${k}`, `p${k}`, 'p0', 'a.b']), position: place() }))))
      const text = box((d) => f.forEach((g) => g(d)), form)
      const { loads: q, pressurePoints: p } = (JSON.parse(text) as Doc).vof
      return [`${i} ${form.shape} ${form.top} ${form.baffles.length} ${JSON.stringify({ q, p })}`, text]
    })
    const before = Date.now()
    const { missed, refused, far } = await against(rows)
    expect(missed).toEqual([])
    expect(refused).toBeGreaterThan(8)
    expect(far).toBeGreaterThan(8)
    expect(refused + far).toBeLessThan(50)
    expect(Date.now() - before).toBeLessThan(30_000)
  }, 90_000)

  it('a held tank that plates part is refused here and by the program; under an open top upright plates do no harm', async () => {
    if (!knows) return
    const plate = (normal: 'along' | 'across' | 'up') => ({ normal, at: normal === 'up' ? 0.5 : 0, min: null, max: null, holes: [] })
    for (const [name, form, shut] of [
      ['upright, open', { baffles: [plate('along'), plate('across')] }, false],
      ['upright, closed top', { top: 'closed', baffles: [plate('along')] }, true],
      ['lying, open', { baffles: [plate('up')] }, true],
      ['round, closed', { shape: 'cylinder', radius: 0.5, length: 1, headDepth: 0, top: 'closed', baffles: [plate('along')] }, true],
      ['round, lying plate', { shape: 'cylinder', radius: 0.5, length: 1, headDepth: 0, baffles: [plate('up')] }, true],
    ] as Array<[string, Partial<TankForm>, boolean]>) {
      const t = box(() => undefined, { ...small(), ...form })
      const file = path.join(ws.root, 'cases', 'rooms.jsonc')
      await fsp.writeFile(file, t)
      const said = await refusal(file)
      expect([name, said === null ? null : said.slice(0, 41)]).toEqual([name, shut ? 'vof.tank.baffles: part the tank into 2 ro' : null])
      const told = (await validateCaseText(t, 'cases/rooms.jsonc', ws.root)).errors.filter((e) => e.pointer === '/vof/tank/baffles')
      expect([name, told.length]).toEqual([name, shut ? 1 : 0])
    }
  }, 60_000)

  it('says who reads the keys, and still sends the case to ofgpu-vof', async () => {
    const r = await validateCaseText(box((d) => { L({})(d); P([{ name: 'a', position: at }])(d) }), 'cases/l.jsonc', ws.root)
    expect(r.errors).toEqual([])
    expect(r.warnings.filter((w) => /only ofgpu-ultrafast reads this key.*copy without it/.test(w.message)).map((w) => w.pointer)).toEqual(['/vof/loads', '/vof/pressurePoints'])
    expect(r.suggestedDrivers).toEqual(expect.arrayContaining(['ofgpu-ultrafast', 'ofgpu-vof']))
  })
})

describe('the tank tools', () => {
  const tool = async (over: T) => runTool('tank_set', { ...Object.fromEntries(Object.keys(tankSet.schema.shape).map((k) => [k, null])), ...over }, ctx)
  const vofOf = async (p: string) => (parseJsonc(await fsp.readFile(path.join(ws.root, p), 'utf8')).json as Doc).vof

  it('a new tank asks for the loads; points go on by wall and height, and are taken away; the program takes each file', async () => {
    const p = 'cases/s.jsonc'
    const first = (await tool({ path: p, create: true, cellSize_m: 0.1, pressurePoints: [{ name: 'P1', wall: 'starboard', plate: null, height_m: 0.4, at_m: null }, { name: 'floor', wall: 'floor', plate: null, height_m: null, at_m: null }] })).data as TankSaveReply
    expect([first.schemaErrors, knows ? first.check.ok : true]).toEqual([[], true])
    const vof = await vofOf(p)
    expect([vof.loads, vof.pressurePoints]).toEqual([{}, [{ name: 'P1', position: [1, 1, 0.4] }, { name: 'floor', position: [1, 0.5, 0] }]])
    const more = (await tool({ path: p, create: false, momentsAbout_m: [0, 0, 0.5], pressurePoints: [] })).data as TankSaveReply
    expect(more.edited.sort()).toEqual(['/vof/loads/about', '/vof/pressurePoints'])
    const off = (await tool({ path: p, create: false, loads: false })).data as TankSaveReply
    expect(off.edited).toEqual(['/vof/loads'])
    const why = async (over: T) => (await tool({ path: p, create: false, ...over })).error?.message
    expect(await why({ momentsAbout_m: [0, 0, 0] })).toMatch(/belongs to loads/)
    expect(await why({ pressurePoints: [{ name: 'a', wall: 'top', plate: null, height_m: null, at_m: null }] })).toMatch(/"a" has no place.*starboard, floor\)/)
    expect(await why({ pressurePoints: [{ name: 'a', wall: null, plate: null, height_m: null, at_m: [0, 0, 0.5] }] })).toMatch(/from the nearest wall, more than a cell/)
  })

  it('the shipped tank with the loads asked for: opens, saves without a change, runs, and the figures are those of the tables and of the program', async () => {
    if (!knows) return
    const text = (await fsp.readFile(SHIPPED, 'utf8')).replace(/\r\n/g, '\n').replace('"vof": {', '"vof": {\n    "loads": { "about": [0.6, 0, 0.4], "patches": ["floor", "x0", "z1"] }, // forces\n    "pressurePoints": [ { "name": "low", "position": [0, 0.1, 0.4] }, { "name": "물결", "position": [0, 0.42, 0.4] } ],')
    const file = path.join(ws.root, 'cases', 'ship.jsonc')
    await fsp.writeFile(file, text)
    const had = (await runTool('tank_read', { path: 'cases/ship.jsonc' }, ctx)).data as TankCaseReply
    expect(had.form).toMatchObject({ loads: { about: [0, 0, 0], patches: ['floor', 'x0', 'z1'] }, points: [{ name: 'low' }, { name: '물결' }] })
    expect(((await tool({ path: 'cases/ship.jsonc', create: false })).data as TankSaveReply).edited).toEqual([])
    expect(await fsp.readFile(file, 'utf8')).toBe(text)
    const ran = spawnSync(EXE!, [file], { encoding: 'utf8', cwd: ws.root })
    expect(ran.status, ran.stderr).toBe(0)
    const r = ((await runTool('tank_results', { path: 'cases/ship.jsonc' }, ctx)).data as { runs: Array<Record<string, any>> }).runs[0]
    const line = (re: RegExp) => re.exec(ran.stdout)!.slice(1).map(Number)
    const near = (a: number, b: number, e = 1e-3) => expect(Math.abs(a / b - 1)).toBeLessThan(e)
    const [F, tF, M] = line(/loads: largest force (\S+) N at (\S+) s; largest moment (\S+) N m/)
    near(r.loads.largestForce_N, F)
    expect(Math.abs(r.loads.atTime_s - tF)).toBeLessThan(1e-3)
    near(r.loads.largestMoment_Nm, M)
    // From the file itself.
    const rows = (await fsp.readFile(path.join(ws.root, 'cases', 'ship_ultrafast', 'tankLoads.csv'), 'utf8')).trim().split('\n').slice(1).map((l) => l.split(',').map(Number))
    near(r.loads.largestForce_N, Math.max(...rows.map((v) => Math.hypot(v[1], v[2], v[3]))), 1e-14)
    expect(Object.fromEntries(Object.entries(r.loads.largestByWall_N as Record<string, { wall: string }>).map(([k, v]) => [k, v.wall]))).toEqual({ floor: 'floor', x0: 'fore', z1: 'starboard' })
    // Without the run's log the balance is worked out from the table; the program has it to three digits.
    const [worst, , , whole] = line(/forceBalance: (\S+) at most over a natural period of (\S+) s, the one that ends at (\S+) s; (\S+) over the run/)
    const full = (await (await import('./tank.js')).tankResults('cases/ship.jsonc', ctx)).data as TankResultsReply
    const b = full.results[0].loads!.balance!
    expect(b.by).toBe('table')
    expect(Math.abs(b.worst! - worst)).toBeLessThan(0.002)
    expect(Math.abs(b.run - whole)).toBeLessThan(0.002)
    expect(r.loads.forcesAddUp).toMatch(/^yes/)
    for (const [i, name] of ['low', '물결'].entries()) {
      const [p, t, steps, lasts, peaks, tenth] = line(new RegExp(`pressure ${name}: largest (\\S+) Pa at (\\S+) s, above half of it for (\\d+) step\\(s\\), (\\S+) s; (\\d+) peak\\(s\\), the highest tenth (\\S+) Pa`))
      const q = r.pressurePoints.points[i]
      near(q.largest_Pa, p)
      expect(Math.abs(q.atTime_s - t)).toBeLessThan(1e-3)
      expect([q.stepsAboveHalfOfIt, q.peaks]).toEqual([steps, peaks])
      near(q.meanOfHighestTenth_Pa, tenth)
      near(full.results[0].pressures!.points[i].lasts, lasts, 0.01)
    }
  }, 120_000)
})

it('ofgpu-vof is started on a copy without the two keys, and its results are found; the case keeps every byte', async () => {
  const p = path.join(ws.root, 'cases', 'v.jsonc')
  const text = box((d) => { L({})(d); P([{ name: 'a', position: at }])(d); d.vof.motion = { table: 'roll.csv' } }).replace('"vof":', '// the liquid\n"vof":')
  await fsp.writeFile(p, text)
  const argv: string[][] = []
  const runs = await createRunManager({ config: { ...ws.config, demo: false }, dispatch: (o) => { argv.push(o.argv); throw new Error('not spawned in this test') } })
  try {
    const one = await runs.start({ binary: 'ofgpu-vof', casePath: 'cases/v.jsonc', positionals: [], args: [{ flag: '-tankHistory', value: true }], label: null })
    await runs.wait(one.id, { maxMs: 5000 })
    expect(argv).toEqual([['cases/v_jsonc/accurate/case.jsonc', '-tankHistory']])
    expect([one.casePath, one.outputRoot]).toEqual(['cases/v.jsonc', 'cases/v_jsonc/accurate/case_jsonc'])
    const copy = await fsp.readFile(path.join(ws.root, 'cases/v_jsonc/accurate/case.jsonc'), 'utf8')
    const { vof, ...rest } = parseJsonc(copy).json as Doc
    const was = parseJsonc(text).json as Doc
    expect([Object.keys(vof), rest]).toEqual([Object.keys(was.vof).filter((k) => k !== 'loads' && k !== 'pressurePoints'), (({ vof: _, ...r }) => r)(was)])
    expect(copy).toContain('// the liquid')
    expect((vof.motion as T).table).toBe(path.join(ws.root, 'cases', 'roll.csv'))
    expect(await fsp.readFile(p, 'utf8')).toBe(text)
    const dir = path.join(ws.root, 'cases/v_jsonc/accurate/case_jsonc')
    await fsp.mkdir(dir, { recursive: true })
    await fsp.writeFile(path.join(dir, 'tankHistory.csv'), 't,cx,cy,cz\n0,1,1,1\n1,1,1,1\n')
    const found = ((await runTool('tank_results', { path: 'cases/v.jsonc' }, ctx)).data as { runs: T[] }).runs
    expect(found.map((r) => [r.program, r.source])).toEqual([['ofgpu-vof', 'cases/v_jsonc/accurate/case_jsonc/tankHistory.csv']])
    // Without the keys nothing is copied.
    await fsp.writeFile(p, box(() => undefined))
    expect((await runs.start({ binary: 'ofgpu-vof', casePath: 'cases/v.jsonc', positionals: [], args: [], label: null })).outputRoot).toBe('cases/v_jsonc')
  } finally {
    await runs.shutdown()
  }
})

const LOADS = ['F', 'M', 'frictionF', 'frictionM'].flatMap((k) => ['x', 'y', 'z'].map((c) => k + c)).concat(['groundFx', 'groundFy', 'groundFz', 'balanceFx', 'balanceFy', 'balanceFz'])
/** Tables as of a run of 2,400 steps of 1 ms: a swell of the tank's own 1.2 s, and what `hit` puts on a time; the last of `history` is written only where the case evaporates. */
async function tables(name: string, d: string, hit: (i: number) => number, breaking: ((i: number) => number) | null): Promise<Record<string, any>> {
  await fsp.writeFile(path.join(ws.root, 'cases', `${name}.jsonc`), d)
  const dir = path.join(ws.root, 'cases', `${name}_ultrafast`)
  await fsp.mkdir(dir, { recursive: true })
  const n = Array.from({ length: 2400 }, (_, i) => i)
  const swell = (i: number) => Math.sin((2 * Math.PI * i) / 1200)
  const write = (file: string, head: string, row: (i: number) => Array<number | string>) => fsp.writeFile(path.join(dir, file), `${head}\n${n.map((i) => row(i).join(',')).join('\n')}\n`)
  await write('tankPressures.csv', 't,dt,pGauge_a', (i) => [i / 1000, 0.001, 1000 + 400 * swell(i) + 40 * hit(i)])
  await write('tankLoads.csv', `t,${LOADS.join(',')},Fx_floor,Fy_floor,Fz_floor`, (i) => [i / 1000, 0, 0, -8000 - 100 * swell(i) - 20 * hit(i), 200 * swell(i), 0, 0, ...Array.from({ length: LOADS.length - 6 }, () => 0), 0, 0, -8000 - 100 * swell(i)])
  await write('tankHistory.csv', `t,cx,cy,cz,interfaceArea,wettedWallArea${breaking ? ',breakingLoss' : ''}`, (i) => [i / 1000, 1, 1, 1, 1, 1, ...(breaking ? [breaking(i)] : [])])
  return ((await runTool('tank_results', { path: `cases/${name}.jsonc` }, ctx)).data as { runs: Array<Record<string, any>> }).runs[0]
}
const withPoint = (f = small()) => box((d) => void Object.assign(d.vof, { loads: {}, pressurePoints: [{ name: 'a', position: [1, 0, 0.3] }] }), f)
const told = (r: Record<string, any>) => [r.pressurePoints.points[0].waveHit, r.loads.waveHit, r.loads.momentWaveHit, r.loads.largestByWall_N.floor.waveHit, 'peakCaution' in r.pressurePoints, 'hitCaution' in r.loads]

it('GUI-08b: a hit of 12 steps and 0.012 s in a run without evaporation has its warning; the swell alone has none', async () => {
  const hit = (i: number) => (i >= 1700 && i < 1712 ? 100 : 0)
  const r = await tables('h', withPoint(), hit, null)
  expect([r.pressurePoints.points[0].stepsAboveHalfOfIt, r.pressurePoints.points[0].largest_Pa > 4000]).toEqual([12, true])
  expect(told(r)).toEqual([true, true, false, false, true, true])
  expect([r.loads.hitCaution, r.pressurePoints.peakCaution]).toEqual([expect.stringMatching(/Do not quote/), expect.stringMatching(/Do not quote/)])
  expect(told(await tables('h', withPoint(), () => 0, null))).toEqual([false, false, false, false, false, false])
  expect(told(await tables('h', withPoint(), () => 0, () => 0))).toEqual([false, false, false, false, false, false])
})

it('a largest value of a moment in which the surface broke has its warning too, and one without a period is warned of', async () => {
  // The crest of the swell is at 0.3 and 1.5 s.
  expect(told(await tables('h', withPoint(), () => 0, (i) => (i >= 290 && i < 310 ? 1e-3 : 0)))).toEqual([true, true, true, true, true, true])
  expect(told(await tables('h', withPoint(), () => 0, (i) => (i >= 890 && i < 910 ? 1e-3 : 0)))).toEqual([false, false, false, false, false, false])
  const full = box((d) => {
    Object.assign(d.vof, { loads: {}, pressurePoints: [{ name: 'a', position: [1, 0, 0.3] }] })
    d.physics = {}
  })
  const r = await tables('h', full, () => 0, null)
  expect(told(r)).toEqual(['unknown', 'unknown', 'unknown', 'unknown', true, true])
  expect(r.loads.hitCaution).toMatch(/no period/)
})
