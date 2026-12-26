// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-02: every .jsonc case the repository ships passes the studio's own check, and the studio suggests a
// driver that reads it. A case the solver runs must not be called wrong here.
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { parse } from 'jsonc-parser'
import { describe, expect, it } from 'vitest'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { setCaseSchema, setChtSchema, setDcSchema, loadCaseSchema, loadOptionalCaseSchema } from '../registry/schema.js'
import { setSchemaValidator, validateCaseText } from './case.js'

const CASES = path.join(REPO_ROOT, 'cases')
/** Files no program reads yet, by their own first lines; the test holds each to that, so one that gets its driver comes back in. */
const SKELETONS: Record<string, RegExp> = {
  'turekHron/cfd1.jsonc': /SKELETON - no driver reads this file yet/i,
  'turekHron/fsi1.jsonc': /SKELETON - no driver reads this file yet/i,
}
/** The driver each kind of case belongs to, from what the file holds. Everything else is a single-phase flow case. */
const expected = (json: Record<string, unknown>, model: string | null): string[] => {
  if (json.vof) return model && model !== 'laminar' ? ['ofgpu-vof'] : ['ofgpu-vof', 'ofgpu-ultrafast']
  if (json.regions) return ['ofgpu-cht']
  if (json.room) return ['ofgpu-datacentre']
  if ((json.physics as { compressible?: unknown }).compressible) return ['ofgpu-compressible']
  return ['ofgpu-lowmach']
}

/** What git tracks: a working copy's cases/ also holds the output of runs and copies other tests made. */
const shipped = (): string[] => execFileSync('git', ['ls-files', '--', '*.jsonc'], { cwd: CASES, encoding: 'utf8' }).split('\n').filter(Boolean)

describe('the shipped cases and the studio\'s check', () => {
  const schema = (f: string) => [path.join(REPO_ROOT, 'docs', 'schema', f)]
  setSchemaValidator(null)
  setCaseSchema(loadCaseSchema(schema('case-1.json')))
  setChtSchema(loadOptionalCaseSchema(schema('cht-1.json')))
  setDcSchema(loadOptionalCaseSchema(schema('dc-1.json')))
  const files = shipped()

  it('finds them', () => {
    expect(files.length).toBeGreaterThan(35)
    for (const f of Object.keys(SKELETONS)) expect(files).toContain(f)
  })

  for (const f of files) {
    const text = fs.readFileSync(path.join(CASES, f), 'utf8')
    if (SKELETONS[f]) {
      it(`${f} is left out: its header says no driver reads it`, () => {
        expect(text.slice(0, 4000).replace(/\s*\n\s*\/\/\s*/g, ' ')).toMatch(SKELETONS[f])
      })
      continue
    }
    it(f, async () => {
      const report = await validateCaseText(text, `cases/${f}`, REPO_ROOT)
      const json = parse(text, [], { allowTrailingComma: true }) as Record<string, unknown>
      // A case on a polyMesh is shipped without its mesh, and is refused for that alone until the mesh is made.
      const mesh = json.mesh as { kind?: string; path?: string } | undefined
      const noMesh = mesh?.kind === 'polymesh' && !fs.existsSync(path.join(CASES, path.dirname(f), mesh.path!))
      expect(report.errors).toEqual(noMesh ? [{ pointer: '/mesh/path', message: expect.stringContaining('cannot find a polyMesh under') }] : [])
      const want = expected(json, report.model)
      expect(report.suggestedDrivers).toEqual(expect.arrayContaining(want))
      if (want[0] !== 'ofgpu-lowmach') expect(report.suggestedDrivers).toEqual(want)
    })
  }
})
