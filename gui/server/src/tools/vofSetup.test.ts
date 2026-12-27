// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-22 (docs/17 C602): what ofgpu-vof refuses of a .jsonc as it sets up its run, said by case_validate at the same place and in
// its words. Held against the two programs where they are built; without them the words written here stand for them.
import { spawnSync } from 'node:child_process'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { parseJsonc } from '../formats/casejsonc.js'
import { getCaseSchema } from '../registry/schema.js'
import { findBinary } from '../runs/dispatch.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { setSchemaValidator, validateCaseText } from './case.js'
import { setTankFluidProgram } from './tankFluid.js'

const at = { binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }
const VOF = findBinary(at, 'ofgpu-vof')
const FAST = findBinary(at, 'ofgpu-ultrafast', 'single')

type J = Record<string, any>
type Row = [name: string, edit: (c: J) => void, pointer: string, words: string]
const KUNZ = { model: 'Kunz', pSat: 2000, UInf: 1, tInf: 1, Cc: 1, Cv: 1 }

/** On the tank: ofgpu-vof refuses, and ofgpu-ultrafast, which does not read the key, runs it. */
const ALONE: Row[] = [
  ['backward beside a phase change', (c) => (c.numerics.ddt = 'backward'), '/vof/phaseChange', 'the BDF2 mass flux of SPEC-LIT 20.11 carries no source term; use Euler'],
  ['cAlpha below zero', (c) => (c.vof.alpha = { cAlpha: -1 }), '/vof/alpha/cAlpha', 'it is defined on [0, inf)'],
  ['CrankNicolson', (c) => (c.numerics.ddt = 'CrankNicolson'), '/numerics/ddt', '"CrankNicolson" is not supported by ofgpu; available: Euler, backward'],
  ['SIMPLE', (c) => (c.numerics.algorithm.kind = 'SIMPLE'), '/numerics/algorithm/kind', 'SIMPLE is a steady algorithm'],
  ['no corrector', (c) => (c.numerics.algorithm.correctors = 0), '/numerics/algorithm/correctors', 'the step needs at least one pressure corrector'],
  ['no outer pass', (c) => (c.numerics.algorithm.outerCorrectors = 0), '/numerics/algorithm/outerCorrectors', 'the outer loop takes 1 to 1024 passes per step'],
  ['a step of nothing', (c) => (c.run.deltaT = 0), '/run/deltaT', 'a two-phase run is transient and needs it above zero'],
  ['maxAlphaCo above one', (c) => (c.vof.alpha = { maxAlphaCo: 1.5 }), '/vof/alpha/maxAlphaCo', 'the explicit alpha update is bounded only up to a Courant number of 1'],
  ['no sub-cycle', (c) => (c.vof.alpha = { maxAlphaSubCycles: 0 }), '/vof/alpha/maxAlphaSubCycles', 'at least one sub-cycle has to be taken'],
  ['too many sub-cycles', (c) => (c.vof.alpha = { nAlphaSubCycles: 200 }), '/vof/alpha/nAlphaSubCycles', 'a prescribed count runs from 1 to maxAlphaSubCycles (100)'],
  ['an unknown gravity at the surface', (c) => (c.vof.interfaceGravity = 'foo'), '/vof/interfaceGravity', '"foo" is not supported by ofgpu; available: mixture, sharp'],
  ['Prt of nothing', (c) => (c.physics.fluid.Prt = 0), '/physics/fluid/Prt', 'the energy equation needs it finite and positive (SPEC-LIT 20.7)'],
]
/** On the dam: no program runs it. */
const NONE: Row[] = [
  ['cavitation and backward', (c) => {
    c.numerics.ddt = 'backward'
    c.vof.phaseChange = { ...KUNZ }
  }, '/vof/phaseChange', 'the BDF2 mass flux of SPEC-LIT 20.11 carries no source term; use Euler'],
  ['no end', (c) => (c.run.endTime = 0), '/run/endTime', 'a two-phase run is transient and needs it above zero'],
  ['pictures through the case', (c) => (c.output = { exact: { format: 'vtu' } }), '/output', 'ofgpu-vof writes through its command line'],
  ['radiation', (c) => (c.radiation = { model: 'P1' }), '/radiation', 'ofgpu-vof does not read this block and would ignore it'],
  ['boussinesq', (c) => (c.physics.buoyancy = 'boussinesq'), '/physics/buoyancy', 'boussinesq is not the two-phase body force'],
  ['a thermal expansion', (c) => (c.physics.fluid.beta = 0.003), '/physics/fluid/beta', 'no thermal expansion is read'],
  ['no fraction to start from', (c) => delete c.initial.alpha, '/initial/alpha', 'missing; a case with a vof block starts from a stated phase fraction'],
  ['a fraction of two', (c) => (c.initial.regions[0].alpha = 2), '/initial/regions/0/alpha', '2 is not a phase fraction in [0, 1]'],
  ['a region with a temperature and a case without', (c) => (c.initial.regions[0].T = 300), '/initial/regions/0/T', 'there is no temperature to override (SPEC-LIT 125.8.1)'],
  ['a wall with a temperature and a case without', (c) => (c.patches[2].T = { type: 'zeroGradient' }), '/patches/2/T', 'the case states no initial.T, so no energy equation reads it'],
  ['cavitation at no speed', (c) => (c.vof.phaseChange = { ...KUNZ, UInf: 0 }), '/vof/phaseChange/UInf', '0; it must be finite and above zero (SPEC-LIT 20.8)'],
  ['a coefficient below zero', (c) => (c.vof.phaseChange = { ...KUNZ, Cc: -1 }), '/vof/phaseChange/Cc', '-1; it must be finite and at least zero (SPEC-LIT 20.8)'],
]
/** Taken by ofgpu-vof, near what it refuses. */
const TAKEN: Array<[string, 'tank' | 'dam', (c: J) => void]> = [
  ['the tank as it is shipped', 'tank', () => {}],
  ['the dam as it is shipped', 'dam', () => {}],
  ['backward and no phase change', 'dam', (c) => (c.numerics.ddt = 'backward')],
  ['cAlpha of nothing', 'dam', (c) => (c.vof.alpha.cAlpha = 0)],
  ['an empty list of sources', 'dam', (c) => (c.sources = [])],
]

let ws: TempWorkspace
const docs: Record<string, J> = {}
beforeAll(async () => {
  ws = await makeWorkspace()
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  setSchemaValidator((json) => schema.validate(json))
  setTankFluidProgram(() => FAST)
  for (const [key, file] of [['tank', 'nitrogenTankAccurate'], ['dam', 'damBreak']]) docs[key] = parseJsonc(await fsp.readFile(path.join(REPO_ROOT, 'cases', `${file}.jsonc`), 'utf8')).json as J
})
afterAll(async () => {
  setTankFluidProgram(() => null)
  setSchemaValidator(null)
  await ws.cleanup()
})

const file = () => path.join(ws.root, 'cases', 'setup.jsonc')
const judge = async (of: 'tank' | 'dam', edit: (c: J) => void) => {
  const c = structuredClone(docs[of])
  edit(c)
  const text = JSON.stringify(c, null, 1)
  await fsp.writeFile(file(), text)
  return validateCaseText(text, 'cases/setup.jsonc', ws.root)
}
/** What ofgpu-vof says of the file; null where it ran it. `-endTime` would hide a wrong run.endTime. */
const vofSays = (more: string[]): string | null => {
  const r = spawnSync(VOF!, [file(), '-noWrite', ...more], { cwd: ws.root, encoding: 'utf8', windowsHide: true, timeout: 60_000 })
  return r.status === 0 ? null : `${r.stdout}\n${r.stderr}`
}
const fastTakes = () => spawnSync(FAST!, [file(), '-check'], { cwd: ws.root, windowsHide: true }).status === 0

describe('what ofgpu-vof refuses as it sets up its run (C602)', () => {
  it('ofgpu-ultrafast runs the case: a warning in the words of ofgpu-vof, which is not suggested', async () => {
    for (const [name, edit, pointer, words] of ALONE) {
      const r = await judge('tank', edit)
      const said = r.warnings.filter((w) => w.pointer === pointer).map((w) => w.message).join('\n')
      expect([name, r.errors, said, r.suggestedDrivers]).toEqual([name, [], expect.stringContaining(words), ['ofgpu-ultrafast']])
      expect([name, said]).toEqual([name, expect.stringContaining('ofgpu-vof refuses the case; ofgpu-ultrafast takes it')])
      if (VOF) expect([name, vofSays(['-endTime', '0.0005'])]).toEqual([name, expect.stringContaining(words)])
      if (FAST) expect([name, fastTakes()]).toEqual([name, true])
    }
  }, 120_000)

  it('no program runs the case: an error', async () => {
    for (const [name, edit, pointer, words] of NONE) {
      const r = await judge('dam', edit)
      expect([name, r.ok, r.errors.map((e) => e.pointer), r.errors[0]?.message]).toEqual([name, false, [pointer], expect.stringContaining(words)])
      // The model's numbers are `Coeffs/UInf = 0; it must ...` in the program.
      if (VOF) expect([name, vofSays(pointer === '/run/endTime' ? [] : ['-endTime', '0.0005'])]).toEqual([name, expect.stringContaining(words)])
    }
  }, 120_000)

  it('what ofgpu-vof takes is left alone', async () => {
    for (const [name, of, edit] of TAKEN) {
      const r = await judge(of, edit)
      expect([name, r.errors, r.suggestedDrivers.includes('ofgpu-vof')]).toEqual([name, [], true])
      if (VOF) expect([name, vofSays(['-endTime', '0.0002'])]).toEqual([name, null])
    }
  }, 120_000)
})
