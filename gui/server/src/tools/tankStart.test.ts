// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-17: the temperatures a tank starts from, in many regions: what case_validate says of them is what ofgpu-ultrafast's own
// -check says, and the tank form leaves them as they are.
import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { readTankForm, tankNotes, type TankCaseReply, type TankForm, type TankSaveReply } from '@cfd/shared'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { parseJsonc } from '../formats/casejsonc.js'
import { getCaseSchema } from '../registry/schema.js'
import { findBinary } from '../runs/dispatch.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { setSchemaValidator, validateCaseText } from './case.js'
import type { ToolContext } from './context.js'
import { runTool } from './index.js'
import { readTank, saveTank, tankSet } from './tank.js'
import { setTankFluidProgram, tankFluidAt } from './tankFluid.js'

const EXE = findBinary({ binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }, 'ofgpu-ultrafast', 'single')
const DIR = path.join(REPO_ROOT, 'ultrafast-mode', 'experiments')
const KSITE = fs.readdirSync(DIR).filter((n) => /^ksite_\d+\.jsonc$/.test(n))
type T = Record<string, unknown>
type Region = { box: { min: number[]; max: number[] }; alpha?: number; T?: number }
type Doc = T & { mesh: { bounds: { min: number[]; max: number[] }; cells: number[] }; vof: T & { phaseChange: T; tank?: T }; initial: T & { T: number; alpha: number; regions: Region[] } }
const text869 = fs.readFileSync(path.join(DIR, 'ksite_869.jsonc'), 'utf8')
const TANK = fs.readFileSync(path.join(REPO_ROOT, 'ultrafast-mode', 'cases', 'warmHydrogenTank.jsonc'), 'utf8')

let ws: TempWorkspace
let ctx: ToolContext
let knows = false
const file = (n: string) => path.join(ws.root, 'cases', n)
const checks = (text: string) => {
  fs.writeFileSync(file('said.jsonc'), text)
  const r = spawnSync(EXE!, [file('said.jsonc'), '-check'], { encoding: 'utf8' })
  return r.status === 0 ? null : r.stderr.trim().replace(/^ofgpu-ultrafast: /, '')
}
beforeAll(async () => {
  ws = await makeWorkspace()
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  setSchemaValidator((json) => schema.validate(json))
  setTankFluidProgram(() => EXE)
  ctx = { config: { ...ws.config, demo: false, binDir: EXE ? path.dirname(EXE) : null }, hub: fakeHub(), runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', overrides: {}, locale: 'en' } } as unknown as ToolContext
  knows = (await tankFluidAt(EXE, 'nitrogen', 101325)) !== null
})
afterAll(async () => {
  setTankFluidProgram(() => null)
  setSchemaValidator(null)
  await ws.cleanup()
})

const made = (from: string, f: (d: Doc) => void): string => {
  const d = parseJsonc(from).json as Doc
  f(d)
  return JSON.stringify(d)
}
const box = (lo: number, hi: number, more: Partial<Region>, x: [number, number] = [-9, 9]): Region => ({ box: { min: [x[0], lo, -9], max: [x[1], hi, 9] }, ...more })
/** The liquid of 869 stands to 0.89238 m, 23.642 K is saturation there. */
const ksite = (...more: Region[]) => made(text869, (d) => void d.initial.regions.push(...more))
/** A plain box of the shipped hydrogen's fluid, 30 m deep: 20 m of liquid have the pressure of half a bar more under them. */
const deep = (regions: Region[], T: number, more: (d: Doc) => void = () => {}) => made(text869, (d) => {
  d.mesh.bounds = { min: [0, 0, 0], max: [4, 30, 4] }
  d.mesh.cells = [4, 60, 4]
  delete d.vof.tank
  delete (d.vof as T).motion
  ;(d as T).patches = [{ match: '.*', kind: 'wall', T: { type: 'fixedFluxTemperature', q: 5 } }]
  Object.assign(d.initial, { T, regions })
  more(d)
})
const LIQUID = (T?: number) => box(-1, 20, { alpha: 1, ...(T !== undefined && { T }) })
const ROWS: Array<[string, () => string, 'taken' | 'refused']> = [
  ...KSITE.map((n): [string, () => string, 'taken'] => [n, () => fs.readFileSync(path.join(DIR, n), 'utf8'), 'taken']),
  ['a region makes the uppermost liquid 3 K too warm', () => ksite(box(0.6, 0.89238, { T: 26.6 })), 'refused'],
  ['a small region deep in the liquid does', () => ksite(box(0.2, 0.3, { T: 27 }, [-0.1, 0.1])), 'refused'],
  ['a region of gas over the surface, partly in a cell of liquid', () => ksite(box(0.89, 0.92, { T: 60 })), 'taken'],
  ['the liquid states no temperature and the default is that of warm gas', () => made(text869, (d) => void delete d.initial.regions.at(-1)!.T), 'refused'],
  ['one region without a temperature, the default 4 K above', () => deep([LIQUID()], 27.7), 'refused'],
  ['one region without a temperature, the default 1 K above', () => deep([LIQUID()], 24.6), 'taken'],
  ['2.1 K above the surface\'s boiling, but only where 15 m of liquid stand over it', () => deep([LIQUID(23.6), box(-1, 5, { T: 25.75 })], 23.7), 'taken'],
  ['the same at the surface', () => deep([LIQUID(23.6), box(18, 20, { T: 25.75 })], 23.7), 'refused'],
  ['5 K above there', () => deep([LIQUID(23.6), box(-1, 5, { T: 28.7 })], 23.7), 'refused'],
  ['warm twice, the lesser one nearer to saturation at its depth', () => deep([LIQUID(23.6), box(-1, 5, { T: 27.9 }), box(18, 19, { T: 27.8 })], 23.7), 'refused'],
  ['as warm, with a bulkSuperheat of 6 K', () => deep([LIQUID(23.6), box(-1, 5, { T: 28.7 })], 23.7, (d) => (d.vof.phaseChange.bulkSuperheat = 6)), 'taken'],
  ['its own TSat, 3 K higher', () => deep([LIQUID(27)], 23.7, (d) => {
    delete d.vof.gasSpace
    d.vof.phaseChange.TSat = 26.64
  }), 'taken'],
  ['without boiling nothing is too warm', () => deep([LIQUID(33)], 23.7, (d) => void delete d.vof.phaseChange.boiling), 'taken'],
  ['full of liquid but for a region of gas', () => deep([box(20, 31, { alpha: 0, T: 40 })], 27.7, (d) => (d.initial.alpha = 1)), 'refused'],
]

describe('C550: liquid that starts too warm', () => {
  it.each(ROWS)('%s', async (_, text, is) => {
    if (!knows) return
    const t = text()
    const said = checks(t)
    expect(said === null ? 'taken' : 'refused', said ?? '').toBe(is)
    const own = await validateCaseText(t, 'cases/said.jsonc', ws.root)
    expect(own.errors.map((e) => `${e.pointer.slice(1).replaceAll('/', '.')}: ${e.message}`)).toEqual(said === null ? [] : [expect.stringMatching(/^initial\.T: /)])
    if (said === null) return
    // The words are the same, the numbers to the cells: how much of the round wall's cells is open is counted another way.
    const numbers = (s: string) => /([\d.]+) m below .* liquid ([\d.]+) K/.exec(s)!.slice(1).map(Number)
    const [a, b] = [numbers(own.errors[0].message), numbers(said)]
    expect(own.errors[0].message.replace(/[\d.]+/g, '#')).toBe(said.replace(/^initial\.T: /, '').replace(/[\d.]+/g, '#'))
    expect(Math.abs(a[0] - b[0]), `${a} ${b}`).toBeLessThan(0.002)
    expect(Math.abs(a[1] - b[1]), `${a} ${b}`).toBeLessThan(0.01)
  })
})

describe('the form', () => {
  const put = async (name: string, text: string) => {
    await fsp.writeFile(file(name), text)
    return (await readTank(`cases/${name}`, ctx)).data as TankCaseReply
  }
  it('says that the file sets the start, tells its temperatures, and writes none of it away', async () => {
    if (!knows) return
    const had = await put('a.jsonc', text869)
    const f = had.form!
    expect(f).toMatchObject({ startAsWritten: true, level: null, evaporation: { liquidT: 20.43 } })
    expect(f.evaporation!.gasT).toBeGreaterThan(30)
    expect(had.notes.map((n) => n.code)).toEqual(expect.arrayContaining(['startAsWritten', 'cold']))
    expect(had.notes.map((n) => n.code)).not.toContain('tooWarm')
    const start = (t: string) => (parseJsonc(t).json as Doc).initial
    const save = async (form: TankForm, baseHash: string | null) => (await saveTank({ path: 'cases/a.jsonc', form, baseHash, create: false }, ctx)).data as TankSaveReply
    // Unchanged: not a byte. With a level and temperatures all the same, or evaporation off and on again: the start stays.
    expect((await save(f, had.hash)).edited).toEqual([])
    expect(fs.readFileSync(file('a.jsonc'), 'utf8')).toBe(text869)
    const one = await save({ ...f, startAsWritten: false, level: 0.5, endTime: 77, evaporation: { ...f.evaporation!, liquidT: 21, gasT: 22 } }, had.hash)
    expect(one.edited).toEqual(['/run/endTime'])
    const off = await save({ ...one.form!, evaporation: null, closed: null, buoyancy: false }, one.hash)
    expect(off.form).toMatchObject({ startAsWritten: true, evaporation: null })
    expect(start(fs.readFileSync(file('a.jsonc'), 'utf8'))).toEqual(start(text869))
  })
  it('tank_set refuses a fill or a temperature there and changes the rest', async () => {
    if (!knows) return
    await put('b.jsonc', text869)
    const set = (over: T) => runTool('tank_set', { ...Object.fromEntries(Object.keys(tankSet.schema.shape).map((k) => [k, null])), path: 'cases/b.jsonc', create: false, ...over }, ctx)
    for (const over of [{ fillPercent: 40 }, { liquidT_K: 21 }, { gasT_K: 30 }, { level_m: 0.4 }]) {
      const r = await set(over)
      expect([r.ok, JSON.stringify(r)]).toEqual([false, expect.stringMatching(/initial\.regions.*case_edit/)])
    }
    expect(fs.readFileSync(file('b.jsonc'), 'utf8')).toBe(text869)
    expect((await set({ endTime_s: 30 })).ok).toBe(true)
    expect((parseJsonc(fs.readFileSync(file('b.jsonc'), 'utf8')).json as Doc).initial.regions).toHaveLength(25)
  })
  it('a level start is what it was', async () => {
    if (!knows) return
    const q = (await put('c.jsonc', TANK)).form!
    expect(q.startAsWritten).toBe(false)
    expect(q.level).not.toBeNull()
    const water = parseJsonc(fs.readFileSync(path.join(REPO_ROOT, 'cases', 'damBreak.jsonc'), 'utf8')).json
    const r = readTankForm(water)
    if (r.ok) expect([r.form.startAsWritten, tankNotes(r.form).some((n) => n.code === 'startAsWritten')]).toEqual([false, false])
  })
})
