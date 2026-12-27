// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-21: a case that names its fluid (SPEC-LIT 20.20) and is no tank of the form, as case_validate judges it and as ofgpu-vof
// does: the same cases taken, and the same refused at the same key.
import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { parseJsonc } from '../formats/casejsonc.js'
import { getCaseSchema } from '../registry/schema.js'
import { findBinary } from '../runs/dispatch.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { vofReadsNames } from '../runs/vofNames.js'
import { setSchemaValidator, validateCaseText } from './case.js'
import { setTankFluidProgram, tankFluidRanges } from './tankFluid.js'

const at = { binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }
const VOF = findBinary(at, 'ofgpu-vof')
const FAST = findBinary(at, 'ofgpu-ultrafast', 'single')
const knows = (await vofReadsNames(VOF)) === true && (await tankFluidRanges(FAST)) !== null

type Case = {
  vof: Record<string, unknown> & { phaseChange?: Record<string, unknown> }
  initial: Record<string, unknown> & { regions: Array<Record<string, unknown>> }
  patches: Array<Record<string, unknown>>
  numerics: Record<string, unknown>
}
const cold = (c: Case) => {
  for (const o of [c.initial, ...c.initial.regions, ...c.patches]) delete o.T
}
const change = (c: Case, over: Record<string, unknown>) => (c.vof.phaseChange = { model: 'InterfaceHeat', ...over })
const LEE = { model: 'Lee', rEvap: 0.1, rCond: 0.1 }
const KUNZ = { model: 'Kunz', pSat: 2000, UInf: 1, tInf: 1, Cc: 1, Cv: 1 }

/** Taken by ofgpu-vof. */
const TAKEN: Array<[string, (c: Case) => void]> = [
  ['as it is shipped', () => {}],
  ['a phase with some numbers of its own', (c) => (c.vof.phases = [{ name: 'LN2', rho: 800, nu: 2e-7 }, { cp: 1111 }])],
  ['sigma of its own', (c) => (c.vof.sigma = 0)],
  ['Lee', (c) => (c.vof.phaseChange = { ...LEE })],
  ['Lee with a latent heat of its own', (c) => (c.vof.phaseChange = { ...LEE, latentHeat: 2e5 })],
  ['Schrage with pRef', (c) => change(c, { kinetics: 'Schrage', sigma: 0.5, pRef: 101325 })],
  ['Tanasawa, its molar mass from the table', (c) => change(c, { kinetics: 'Tanasawa', sigma: 0.5 })],
  ['a temperature and no evaporation', (c) => delete c.vof.phaseChange],
  ['a temperature, no evaporation and a cp of its own', (c) => {
    delete c.vof.phaseChange
    c.vof.phases = [{ cp: 2000 }, {}]
  }],
  ['neither a temperature nor evaporation', (c) => {
    cold(c)
    delete c.vof.phaseChange
  }],
  ['cavitation, with its own pSat', (c) => {
    cold(c)
    c.vof.phaseChange = { ...KUNZ }
  }],
]

/** Refused by ofgpu-vof: SPEC-LIT 20.20's own first, then what a case states wrongly itself, as without a name. */
const REFUSED: Array<[string, (c: Case) => void]> = [
  ['a name not in the list', (c) => (c.vof.fluid = 'helium')],
  ['under the triple point', (c) => (c.vof.fluid = 'carbonDioxide')],
  ['above 0.9 of the critical temperature', (c) => (c.vof.pressure = 3e6)],
  ['pressure without fluid', (c) => delete c.vof.fluid],
  ['fluid without pressure', (c) => delete c.vof.pressure],
  ['fluid is a number', (c) => (c.vof.fluid = 7)],
  ['fluid is null', (c) => (c.vof.fluid = null)],
  ['pressure in words', (c) => (c.vof.pressure = '1 atm')],
  ['pressure is null', (c) => (c.vof.pressure = null)],
  ['Schrage without pRef', (c) => change(c, { kinetics: 'Schrage', sigma: 0.5 })],
  ['Tanasawa without its accommodation coefficient', (c) => change(c, { kinetics: 'Tanasawa' })],
  ['pRef that no kinetics reads', (c) => change(c, { pRef: 101325 })],
  ['kinetics nobody knows', (c) => change(c, { kinetics: 'Hertz' })],
  ['Lee without rEvap', (c) => (c.vof.phaseChange = { model: 'Lee', rCond: 0.1 })],
  ['Lee and no temperature', (c) => {
    cold(c)
    c.vof.phaseChange = { ...LEE }
  }],
  ['evaporation and no temperature', cold],
  ['cavitation and a temperature', (c) => (c.vof.phaseChange = { ...KUNZ })],
  ['a cp and no temperature', (c) => {
    cold(c)
    delete c.vof.phaseChange
    c.vof.phases = [{ cp: 2000 }, {}]
  }],
  ['one phase', (c) => (c.vof.phases = [{}])],
  ['a density in words', (c) => (c.vof.phases = [{ rho: 'x' }, {}])],
  ['a density below zero', (c) => (c.vof.phases = [{ rho: -1 }, {}])],
  ['mu and nu', (c) => (c.vof.phases = [{ mu: 1e-4, nu: 1e-7 }, {}])],
  ['cp of nothing', (c) => (c.vof.phases = [{ cp: 0 }, {}])],
  ['cp of nothing and no evaporation', (c) => {
    delete c.vof.phaseChange
    c.vof.phases = [{}, { cp: 0 }]
  }],
  ['the liquid lighter than its vapour', (c) => (c.vof.phases = [{ rho: 1 }, {}])],
  ['two phases of one name', (c) => (c.vof.phases = [{ name: 'a' }, { name: 'a' }])],
  ['a name of two words', (c) => (c.vof.phases = [{ name: 'liquid nitrogen' }, {}])],
  ['sigma below zero', (c) => (c.vof.sigma = -1)],
  ['TSat of nothing', (c) => change(c, { TSat: 0 })],
  ['a latent heat below zero', (c) => change(c, { latentHeat: -1 })],
]

let ws: TempWorkspace
let doc: Case
beforeAll(async () => {
  ws = await makeWorkspace()
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  setSchemaValidator((json) => schema.validate(json))
  setTankFluidProgram(() => FAST)
  doc = parseJsonc(await fsp.readFile(path.join(REPO_ROOT, 'cases', 'nitrogenTankAccurate.jsonc'), 'utf8')).json as Case
})
afterAll(async () => {
  setTankFluidProgram(() => null)
  setSchemaValidator(null)
  await ws.cleanup()
})

/** The line in which the program refuses a case after one step of it; null where it ran. */
function said(text: string, i: number): string | null {
  const file = path.join(ws.root, 'cases', `named${i}.jsonc`)
  fs.writeFileSync(file, text)
  const r = spawnSync(VOF!, [file, '-endTime', '0.0005', '-noWrite'], { cwd: ws.root, encoding: 'utf8', windowsHide: true })
  if (r.status === 0) return null
  const lines = `${r.stdout}\n${r.stderr}`.split(/\r?\n/)
  return lines.find((l) => l.startsWith('ofgpu-vof: ')) ?? lines.join(' ')
}
const fastTakes = (i: number) => spawnSync(FAST!, [path.join(ws.root, 'cases', `named${i}.jsonc`), '-check'], { cwd: ws.root, windowsHide: true }).status === 0
/** `vof.phases[0].rho: ...` as a pointer; the model in brackets is no part of it. */
const pointerOf = (line: string) => `/${(/\bvof(\.[A-Za-z]\w*|\[\d+\])*(?=[: ])/.exec(line.replace(/^ofgpu-vof: /, ''))?.[0] ?? line).replace(/\[(\d+)\]/g, '.$1').replaceAll('.', '/')}`

describe.skipIf(!knows)('a named case that is no tank of the form, as ofgpu-vof judges it', () => {
  const judge = async (edit: (c: Case) => void, i: number) => {
    const c = structuredClone(doc)
    edit(c)
    const text = JSON.stringify(c, null, 1)
    const line = said(text, i)
    return { line, report: await validateCaseText(text, `cases/named${i}.jsonc`, ws.root) }
  }

  it('takes what the program takes, and says which of the two programs run it', async () => {
    const [out, want]: unknown[][] = [[], []]
    for (const [i, [name, edit]] of TAKEN.entries()) {
      const { line, report } = await judge(edit, i)
      out.push([name, line, report.errors, report.suggestedDrivers])
      want.push([name, null, [], ['ofgpu-vof', ...(fastTakes(i) ? ['ofgpu-ultrafast'] : [])]])
    }
    expect(out).toEqual(want)
  }, 180_000)

  it('refuses what the program refuses, at the same key; what the fast program takes all the same is left to it', async () => {
    const [out, want]: unknown[][] = [[], []]
    for (const [i, [name, edit]] of REFUSED.entries()) {
      const { line, report } = await judge(edit, 100 + i)
      expect(line, name).not.toBeNull()
      const key = pointerOf(line!)
      const fast = fastTakes(100 + i)
      const told = (fast ? report.warnings : report.errors).some((e) => e.pointer === key || key.startsWith(`${e.pointer}/`) || e.pointer.startsWith(`${key}/`))
      out.push([name, line, report.ok, report.suggestedDrivers.includes('ofgpu-vof') && report.ok, told])
      want.push([name, line, fast, false, true])
      // The range is said in bar too.
      const word = report.errors.find((e) => e.pointer === key)?.message.replace(/ \([\d.]+ to [\d.]+ bar\)$/, '')
      if (/^\/vof\/(fluid|pressure)$/.test(key)) expect([report.errors.length, `ofgpu-vof: ${key.slice(1).replace('/', '.')}: ${word}`], name).toEqual([1, line!.replace(/ \(SPEC-LIT 20\.20\)$/, '')])
      if (/^\/vof\/phaseChange/.test(key) && word && !/schema|required|above zero/.test(word)) expect(line, name).toContain(word)
    }
    expect(out).toEqual(want)
  }, 180_000)
})
