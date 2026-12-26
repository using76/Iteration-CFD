import fsp from 'node:fs/promises'
import path from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type FakeHub, type TempWorkspace } from '../agent/test-fakes.js'
import { applyCaseEdits, meshKindChecks, pointerToJsonPath, previewCaseEdit, semanticChecks, setSchemaValidator, structuralValidate, structuralValidateDc, validateCaseText } from './case.js'
import type { ToolContext } from './context.js'
import { unifiedDiff } from './diff.js'
import { getCaseSchema, loadOptionalCaseSchema, setDcSchema } from '../registry/schema.js'
import { runTool } from './index.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { parse as parseJsoncText, parseTree } from 'jsonc-parser'

let ws: TempWorkspace
let hub: FakeHub
beforeAll(async () => {
  ws = await makeWorkspace()
  hub = fakeHub()
  setSchemaValidator(structuralValidate)
})
afterAll(async () => {
  setSchemaValidator(null)
  await ws.cleanup()
})

function ctx(): ToolContext {
  return { config: ws.config, hub, runs: fakeRuns(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', effort: 'high', notifyOnRunEnd: true, locale: 'en' }, toolUseId: 'toolu_1' }
}

describe('unified diff', () => {
  it('produces hunks with line numbers', () => {
    const d = unifiedDiff('a\nb\nc\nd\ne\n', 'a\nb\nX\nd\ne\n', 'f.txt')
    expect(d).toContain('--- a/f.txt')
    expect(d).toContain('+++ b/f.txt')
    expect(d).toContain('@@ -1,5 +1,5 @@')
    expect(d).toContain('-c')
    expect(d).toContain('+X')
    expect(unifiedDiff('same', 'same', 'f')).toBe('')
  })
})

describe('case_edit', () => {
  it('keeps comments, changes only the pointed value and returns a unified diff', async () => {
    const before = await fsp.readFile(path.join(ws.root, 'cases/plume.jsonc'), 'utf8')
    const r = await runTool('case_edit', { path: 'cases/plume.jsonc', edits: [{ pointer: '/run/endTime', op: 'set', valueJson: '2.5' }], dryRun: false }, ctx())
    expect(r.ok).toBe(true)
    const data = r.data as { diff: string; applied: boolean; valid: boolean }
    expect(data.applied).toBe(true)
    expect(data.valid).toBe(true)
    expect(data.diff).toContain('-    "endTime": 1.0,')
    expect(data.diff).toContain('+    "endTime": 2.5,')
    const after = await fsp.readFile(path.join(ws.root, 'cases/plume.jsonc'), 'utf8')
    expect(after).toContain('// meteor-cfd case — the B3 phase-1 gate')
    expect(after.split('\n').filter((l) => l.trim().startsWith('//')).length).toBe(before.split('\n').filter((l) => l.trim().startsWith('//')).length)
    expect(after).toContain('"endTime": 2.5')
    expect(r.diff?.applied).toBe(true)
    expect(hub.of('fs.changed').some((m) => m.paths.includes('cases/plume.jsonc'))).toBe(true)
  })

  it('dryRun returns the diff without writing', async () => {
    const before = await fsp.readFile(path.join(ws.root, 'cases/plume.jsonc'), 'utf8')
    const r = await runTool('case_edit', { path: 'cases/plume.jsonc', edits: [{ pointer: '/numerics/relaxation/p', op: 'set', valueJson: '0.2' }], dryRun: true }, ctx())
    expect(r.ok).toBe(true)
    expect((r.data as { applied: boolean }).applied).toBe(false)
    expect((r.data as { diff: string }).diff).toContain('+    "relaxation": { "U": 0.7, "p": 0.2')
    expect(await fsp.readFile(path.join(ws.root, 'cases/plume.jsonc'), 'utf8')).toBe(before)
    expect(r.diff?.applied).toBe(false)
  })

  it('removes and appends, handles array pointers, and reports bad JSON', () => {
    const src = '{\n  // c\n  "a": [1, 2],\n  "b": { "x": 1 }\n}\n'
    const root = parseTree(src)
    expect(pointerToJsonPath(root, '/a/1')).toEqual(['a', 1])
    expect(pointerToJsonPath(root, '/a/-')).toEqual(['a', 2])
    const out = applyCaseEdits(src, [
      { pointer: '/a/-', op: 'set', valueJson: '3' },
      { pointer: '/b/x', op: 'remove', valueJson: null },
      { pointer: '/b/y', op: 'set', valueJson: 'nope' },
    ])
    expect(out.errors).toHaveLength(1)
    expect(out.errors[0]).toMatch(/not JSON/)
    expect(out.text).toContain('// c')
    expect(out.text).toContain('[1, 2, 3]')
    expect(out.text).not.toContain('"x": 1')
  })

  it('reports semantic errors after an edit', async () => {
    const p = await previewCaseEdit(ws.root, { path: 'cases/plume.jsonc', edits: [{ pointer: '/turbulence/model', op: 'set', valueJson: '"LaunderSharmaKE"' }], dryRun: true })
    expect('report' in p).toBe(true)
    if (!('report' in p)) throw new Error('unexpected')
    expect(p.report.ok).toBe(false)
    expect(p.report.errors.some((e) => e.pointer === '/turbulence/wallTreatment')).toBe(true)
    expect(p.report.suggestedDrivers).toEqual(['ofgpu-lowmach'])
  })
})

describe('case_validate', () => {
  it('passes plume.jsonc and lists drivers', async () => {
    const r = await runTool('case_validate', { path: 'cases/plume.jsonc' }, ctx())
    expect(r.ok).toBe(true)
    const data = r.data as { ok: boolean; suggestedDrivers: string[]; warnings: unknown[]; errors: unknown[] }
    expect(data.ok).toBe(true)
    // ofgpu-datacentre reads room cases alone; this one has a mesh.
    expect(data.suggestedDrivers).toEqual(['ofgpu-k-epsilon', 'ofgpu-lowmach'])
    expect(hub.of('problems').length).toBeGreaterThan(0)
  })

  it('flags unknown models, kind mismatches and missing initial fields', async () => {
    const text = (await fsp.readFile(path.join(ws.root, 'cases/plume.jsonc'), 'utf8')).replace('"model": "kEpsilon"', '"model": "kOmegaSST"').replace('"omega": 2.68022,\n    "nut": 0,', '"nut": 0,')
    const report = await validateCaseText(text, 'cases/x.jsonc', ws.root)
    expect(report.ok).toBe(false)
    expect(report.errors.map((e) => e.pointer)).toContain('/initial/omega')
    expect(report.suggestedDrivers).toEqual(['ofgpu-lowmach'])
    const sem = semanticChecks({ turbulence: { kind: 'RAS', model: 'Smagorinsky' }, initial: {}, output: { exact: { format: 'vtu' } }, numerics: { ddt: 'Euler', algorithm: { kind: 'SIMPLE' } } })
    expect(sem.errors.map((e) => e.pointer)).toEqual(['/turbulence/kind'])
    expect(sem.warnings.map((w) => w.pointer)).toEqual(['/output', '/numerics/algorithm/kind'])
    expect(semanticChecks({ turbulence: { model: 'bogus' } }).errors[0].message).toMatch(/unknown turbulence model/)
  })

  it('reports parse errors with line numbers', async () => {
    const report = await validateCaseText('{ "name": "x", ', 'cases/bad.jsonc', ws.root)
    expect(report.ok).toBe(false)
    expect(report.errors[0].message).toMatch(/parse error at line 1/)
  })
})

describe('a two-phase case (GUI-02)', () => {
  const sloshing = () => fsp.readFile(path.join(REPO_ROOT, 'cases', 'sloshingTank.jsonc'), 'utf8')

  it('is offered the two programs that read a vof block; with a turbulence model only ofgpu-vof', async () => {
    const text = await sloshing()
    const plain = await validateCaseText(text, 'cases/x.jsonc', REPO_ROOT)
    expect([plain.ok, plain.suggestedDrivers]).toEqual([true, ['ofgpu-vof', 'ofgpu-ultrafast']])
    const ras = await validateCaseText(JSON.stringify({ ...(parseJsoncText(text) as object), turbulence: { kind: 'RAS', model: 'KOmegaSST' } }), 'cases/x.jsonc', REPO_ROOT)
    expect(ras.model).toBe('KOmegaSST')
    expect(ras.suggestedDrivers).toEqual(['ofgpu-vof'])
  })

  it('a condition on T that ofgpu-compressible refuses is an error, stated or not (C382)', async () => {
    const text = await fsp.readFile(path.join(REPO_ROOT, 'cases', 'compressibleTube.jsonc'), 'utf8')
    const at = async (edit: (rules: Array<Record<string, unknown>>, json: Record<string, unknown>) => void) => {
      const json = parseJsoncText(text) as unknown as Record<string, unknown> & { patches: Array<Record<string, unknown>> }
      edit(json.patches, json)
      return (await validateCaseText(JSON.stringify(json), 'cases/x.jsonc', REPO_ROOT)).errors.map((e) => e.pointer)
    }
    expect(await at(() => {})).toEqual([])
    const wall = (T?: unknown) => at((r) => { r[2] = { match: r[2].match, kind: 'wall', ...(T ? { T } : {}) } })
    expect(await wall()).toEqual(['/patches/2'])
    expect(await wall({ type: 'zeroGradient' })).toEqual([])
    expect(await wall({ type: 'fixedValue', value: 300 })).toEqual([])
    expect(await wall({ type: 'thermalWallFunction', value: 300 })).toEqual(['/patches/2/T'])
    expect(await at((r) => { delete r[1].T })).toEqual(['/patches/1'])
    expect(await at((r) => { r[1].T = { type: 'inletOutlet', inletValue: 300 } })).toEqual(['/patches/1/T'])
    // The laminar ones above were refused or run by the program; the wall treatments are read from its lowering.
    const resolved = (treatment: unknown, own: object) => at((r, json) => { r[2] = { match: r[2].match, kind: 'wall', ...own }; json.turbulence = { kind: 'RAS', model: 'kOmegaSST', wallFunctions: { kappa: 0.41, E: 9.8 }, wallTreatment: treatment }; Object.assign(json.initial as object, { k: 1, omega: 100 }) })
    expect(await resolved('lowRe', {})).toEqual([])
    expect(await resolved('standard', { treatment: 'lowRe' })).toEqual([])
    expect(await resolved('lowRe', { treatment: 'standard' })).toEqual(['/patches/2'])
    // A wall rule that governs no patch does no harm, and only a case with physics.compressible goes to that program.
    expect(await at((r) => { r.push({ match: '.*', kind: 'wall' }) })).toEqual([])
    expect(await at((r, json) => { r[2] = { match: r[2].match, kind: 'wall' }; delete (json.physics as Record<string, unknown>).compressible })).toEqual([])
  })

  it('a key only the fast solver reads is a warning and leaves the fast solver alone', async () => {
    const json = parseJsoncText(await sloshing()) as unknown as { vof: Record<string, unknown> }
    json.vof.tank = { shape: 'sphere', radius: 0.2 }
    // A validator that answers as case-1.json does today, so the test does not depend on the solver learning the key.
    setSchemaValidator((j) => ('tank' in (j as { vof: object }).vof ? [{ pointer: '/vof/tank', message: 'must NOT have additional properties' }] : []))
    try {
      const r = await validateCaseText(JSON.stringify(json), 'cases/x.jsonc', REPO_ROOT)
      expect([r.ok, r.errors, r.suggestedDrivers]).toEqual([true, [], ['ofgpu-ultrafast']])
      expect(r.warnings.find((w) => w.pointer === '/vof/tank')?.message).toMatch(/only ofgpu-ultrafast reads this key/)
    } finally {
      setSchemaValidator(null)
    }
  })
})

describe('a data-centre case (GUI-02)', () => {
  it('is checked against dc-1.json, not case-1.json, and goes to ofgpu-datacentre', async () => {
    const text = await fsp.readFile(path.join(REPO_ROOT, 'cases', 'coldAisle.dc.jsonc'), 'utf8')
    setDcSchema(loadOptionalCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'dc-1.json')]))
    setSchemaValidator(null)
    const r = await validateCaseText(text, 'cases/coldAisle.dc.jsonc', REPO_ROOT)
    expect([r.errors, r.suggestedDrivers]).toEqual([[], ['ofgpu-datacentre']])
    const bad = await validateCaseText('{ "name": "x", "room": {} }', 'cases/bad.dc.jsonc', REPO_ROOT)
    expect(bad.errors.map((e) => e.pointer)).toEqual(expect.arrayContaining(['/metrics', '/run']))
    expect(structuralValidateDc({ name: 'x' }).map((e) => e.pointer)).toEqual(['/room', '/metrics', '/run'])
  })
})

describe('a case that states a gas (CMP-29)', () => {
  it('suggests ofgpu-compressible alone, and the tube template passes', async () => {
    const text = await fsp.readFile(path.join(REPO_ROOT, 'cases', 'compressibleTube.jsonc'), 'utf8')
    const report = await validateCaseText(text, 'cases/compressibleTube.jsonc', ws.root)
    expect(report.errors).toEqual([])
    expect(report.suggestedDrivers).toEqual(['ofgpu-compressible'])
    // the same file without its gas is an ordinary laminar case, and the gas driver is not offered
    const plain = applyCaseEdits(text, [{ pointer: '/physics/compressible', op: 'remove', valueJson: null }])
    expect(plain.errors).toEqual([])
    const r2 = await validateCaseText(plain.text, 'cases/x.jsonc', ws.root)
    expect(r2.suggestedDrivers).not.toContain('ofgpu-compressible')
    expect(r2.suggestedDrivers).toContain('ofgpu-lowmach')
  })
})

describe('case_read and case_create', () => {
  it('summarises a JSONC case', async () => {
    const r = await runTool('case_read', { path: 'cases/plume.jsonc' }, ctx())
    expect(r.ok).toBe(true)
    const data = r.data as { format: string; summary: { name: string; cells: number; model: string; patches: Array<{ match: string; kind: string }> }; outputDir: string; text: string }
    expect(data.format).toBe('jsonc')
    expect(data.summary.name).toBe('plumeB')
    expect(data.summary.cells).toBe(98 * 42 * 20)
    expect(data.summary.model).toBe('kEpsilon')
    expect(data.summary.patches.map((p) => p.match)).toEqual(['inlet', 'outlet', '.*'])
    expect(data.outputDir).toBe('cases/plume_jsonc')
    expect(data.text).toContain('"$schema"')
  })

  it('creates a case from a template with overrides and refuses to overwrite', async () => {
    const r = await runTool('case_create', { path: 'cases/new.jsonc', template: 'plume', overrides: [{ pointer: '/name', valueJson: '"fresh"' }, { pointer: '/mesh/cells', valueJson: '[10, 10, 10]' }] }, ctx())
    expect(r.ok).toBe(true)
    expect((r.data as { valid: boolean; outputDir: string }).outputDir).toBe('cases/new_jsonc')
    const text = await fsp.readFile(path.join(ws.root, 'cases/new.jsonc'), 'utf8')
    expect(text).toContain('"name": "fresh"')
    expect(text).toContain('[10, 10, 10]')
    const again = await runTool('case_create', { path: 'cases/new.jsonc', template: 'plume', overrides: [] }, ctx())
    expect(again.error?.code).toBe('EXISTS')
    const preset = await runTool('case_create', { path: 'cases/cav.jsonc', template: 'cavity', overrides: [] }, ctx())
    expect(preset.ok).toBe(true)
    expect(await fsp.readFile(path.join(ws.root, 'cases/cav.jsonc'), 'utf8')).toContain('[128, 128, 1]')
    const bad = await runTool('case_create', { path: 'cases/z.jsonc', template: 'nothing', overrides: [] }, ctx())
    expect(bad.error?.code).toBe('NO_TEMPLATE')
  })

  it('reads an OpenFOAM directory', async () => {
    const dir = path.join(ws.root, 'cases/foam')
    await fsp.mkdir(path.join(dir, 'constant/polyMesh'), { recursive: true })
    await fsp.mkdir(path.join(dir, '0'), { recursive: true })
    await fsp.mkdir(path.join(dir, 'system'), { recursive: true })
    await fsp.writeFile(path.join(dir, 'constant/polyMesh/boundary'), '3\n(\n  inlet\n  {\n    type patch;\n    nFaces 10;\n  }\n  walls\n  {\n    type wall;\n  }\n  frontAndBack\n  {\n    type empty;\n  }\n)\n')
    await fsp.writeFile(path.join(dir, 'constant/polyMesh/owner'), 'FoamFile\n{\n  note "nPoints: 100 nCells: 24000 nFaces: 200";\n}\n')
    await fsp.writeFile(path.join(dir, 'constant/momentumTransport'), 'simulationType RAS;\nRAS\n{\n  model kOmegaSST;\n}\n')
    await fsp.writeFile(path.join(dir, 'system/controlDict'), 'endTime 500;\ndeltaT 1;\n')
    await fsp.writeFile(path.join(dir, '0/U'), 'x')
    const r = await runTool('case_read', { path: 'cases/foam' }, ctx())
    expect(r.ok).toBe(true)
    const data = r.data as { format: string; summary: { cells: number; model: string; kind: string; patches: Array<{ match: string; kind: string }>; run: { endTime: number } }; suggestedDrivers: string[] }
    expect(data.format).toBe('foamDir')
    expect(data.summary.cells).toBe(24000)
    expect(data.summary.model).toBe('kOmegaSST')
    expect(data.summary.patches).toEqual([
      { match: 'inlet', kind: 'patch' },
      { match: 'walls', kind: 'wall' },
      { match: 'frontAndBack', kind: 'empty' },
    ])
    expect(data.summary.run.endTime).toBe(500)
    // Not ofgpu-k-omega: it computes no wall distance (driver_for, SPEC-LIT 6.6).
    // Nor ofgpu-vof: the directory holds one fluid.
    expect(data.suggestedDrivers).toEqual(['ofgpu-buoyant', 'ofgpu-lowmach'])
    // Two fluids, by the properties file or by the liquid's fraction in 0/: ofgpu-vof alone.
    const drivers = async () => ((await runTool('case_read', { path: 'cases/foam' }, ctx())).data as typeof data).suggestedDrivers
    await fsp.writeFile(path.join(dir, 'constant/transportProperties'), '// phases (none);\nnu 1e-5;\n')
    expect(await drivers()).toEqual(['ofgpu-buoyant', 'ofgpu-lowmach'])
    await fsp.writeFile(path.join(dir, 'constant/transportProperties'), 'phases (water air);\n')
    expect(await drivers()).toEqual(['ofgpu-vof'])
    await fsp.rm(path.join(dir, 'constant/transportProperties'))
    await fsp.writeFile(path.join(dir, '0/alpha.water'), 'x')
    expect(await drivers()).toEqual(['ofgpu-vof'])
  })
})

describe('cht cases', () => {
  it('a flow that bends a solid is offered to no program, and the check says why', async () => {
    const report = await validateCaseText(await fsp.readFile(path.join(REPO_ROOT, 'cases', 'turekHron', 'fsi1.jsonc'), 'utf8'), 'cases/fsi1.cht.jsonc', ws.root)
    expect(report.suggestedDrivers).toEqual([])
    expect(report.warnings.filter((w) => /ofgpu-cht refuses/.test(w.message)).length).toBe(1)
  })

  it('a .cht.jsonc is validated by region rules and read with its regions', async () => {
    const text = await fsp.readFile(path.join(REPO_ROOT, 'cases', 'dieStack.cht.jsonc'), 'utf8')
    await fsp.writeFile(path.join(ws.root, 'cases', 'dieStack.cht.jsonc'), text)
    const v = await runTool('case_validate', { path: 'cases/dieStack.cht.jsonc' }, ctx())
    const vd = v.data as { ok: boolean; suggestedDrivers: string[]; warnings: Array<{ message: string }>; errors: Array<{ pointer: string; message: string }> }
    expect(v.ok).toBe(true)
    expect(vd.ok, JSON.stringify(vd.errors)).toBe(true)
    expect(vd.warnings.some((w) => /cht-1\.json/.test(w.message))).toBe(true)
    expect(vd.suggestedDrivers).toEqual(['ofgpu-cht'])

    // a fluid region carrying mechanics is refused at the region pointer
    const bad = parseJsoncText(text) as unknown as Record<string, unknown>
    const badRegions = bad.regions as Array<Record<string, unknown>>
    badRegions[0].kind = 'fluid'
    badRegions[0].mechanics = { patches: [] }
    await fsp.writeFile(path.join(ws.root, 'cases', 'bad.cht.jsonc'), JSON.stringify(bad))
    const b = await runTool('case_validate', { path: 'cases/bad.cht.jsonc' }, ctx())
    const bd = b.data as { ok: boolean; errors: Array<{ pointer: string }> }
    expect(bd.errors.map((e) => e.pointer)).toContain('/regions/0/mechanics')

    // stress mode with no mechanics anywhere (the shipped case carries mechanics on every
    // solid region since the solver's stress unit, so this variant strips them first)
    const stress = parseJsoncText(text) as unknown as Record<string, unknown>
    for (const r of stress.regions as Array<Record<string, unknown>>) delete r.mechanics
    ;(stress.run as Record<string, unknown>).mode = 'stress'
    await fsp.writeFile(path.join(ws.root, 'cases', 'stress.cht.jsonc'), JSON.stringify(stress))
    const s = await runTool('case_validate', { path: 'cases/stress.cht.jsonc' }, ctx())
    const sd = s.data as { ok: boolean; errors: Array<{ pointer: string }> }
    expect(sd.errors.map((e) => e.pointer)).toContain('/run/mode')

    // mechanics without mode: stress is refused the other way, too
    const mech = parseJsoncText(text) as unknown as Record<string, unknown>
    ;(mech.regions as Array<Record<string, unknown>>)[0].mechanics = { patches: [] }
    delete (mech.run as Record<string, unknown>).mode
    await fsp.writeFile(path.join(ws.root, 'cases', 'mech.cht.jsonc'), JSON.stringify(mech))
    const m = await runTool('case_validate', { path: 'cases/mech.cht.jsonc' }, ctx())
    const md = m.data as { ok: boolean; errors: Array<{ pointer: string }> }
    expect(md.errors.map((e) => e.pointer)).toContain('/run/mode')

    // case_read summarises the regions
    const r = await runTool('case_read', { path: 'cases/dieStack.cht.jsonc' }, ctx())
    const rd = r.data as { summary: { regions: Array<{ name: string; cells: number | null; mechanics: boolean }>; interfaces: number; mode: string | null }; suggestedDrivers: string[] }
    expect(rd.summary.regions.map((x) => x.name)).toEqual(['die', 'solder', 'spreader', 'grease'])
    expect(rd.summary.regions[0].cells).toBe(400)
    expect(rd.summary.interfaces).toBe(3)
    expect(rd.summary.mode === null || rd.summary.mode === 'stress').toBe(true)
    expect(rd.suggestedDrivers).toEqual(['ofgpu-cht'])
  })
})

describe('a polymesh case (SPEC-LIT §158.10)', () => {
  const STATED = 'stated beside mesh.kind "polymesh" - the mesh is the polyMesh mesh.path names, with its own geometry, cells and patches (SPEC-LIT §158.10)'

  async function plumeJson(): Promise<Record<string, unknown>> {
    return parseJsoncText(await fsp.readFile(path.join(ws.root, 'cases/plume.jsonc'), 'utf8'), [], { allowTrailingComma: true }) as Record<string, unknown>
  }

  it('accepts plume with mesh.kind "polymesh" and only a path', async () => {
    const json = await plumeJson()
    json.mesh = { kind: 'polymesh', path: 'plume.mesh' }
    expect(structuralValidate(json)).toEqual([])
    expect(semanticChecks(json).errors).toEqual([])
  })

  it('accepts the shipped rembeVented.jsonc under the real schema', async () => {
    const text = await fsp.readFile(path.join(REPO_ROOT, 'cases', 'dust', 'rembeVented.jsonc'), 'utf8')
    const json = parseJsoncText(text, [], { allowTrailingComma: true })
    expect(getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')]).validate(json)).toEqual([])
    expect(meshKindChecks(json)).toEqual([])
  })

  it('the defaults are not "stated"', () => {
    const json = {
      mesh: { kind: 'polymesh', path: 'm', bounds: { min: [0, 0, 0], max: [0, 0, 0] }, cells: [0, 0, 0], boundaries: { xmin: '', xmax: '', ymin: '', ymax: '', zmin: '', zmax: '' }, regions: [], cyclic: [], grading: null, wedge: null, sector: null },
      motion: null,
    }
    expect(meshKindChecks(json)).toEqual([])
  })

  it('every stated key beside polymesh is refused at its pointer', () => {
    // the stated values of rust/tests/case_polymesh.rs's own refusal list
    const stated: Array<[string, unknown]> = [
      ['bounds', { min: [0, 0, 0], max: [4, 3, 2] }],
      ['cells', [4, 3, 2]],
      ['boundaries', { xmin: 'a', xmax: 'b', ymin: 'c', ymax: 'd', zmin: 'e', zmax: 'f' }],
      ['regions', [{ name: 'w', on: 'xmin', shape: { kind: 'box', min: [0, 0, 0], max: [0, 1, 1] } }]],
      ['grading', { x: { expansion: 2.0 } }],
      ['cyclic', [{ a: 'inlet', b: 'outlet', transform: 'translate' }]],
      ['wedge', { angle: 5 }],
      ['sector', { angle: 60, fineRadius: 0.05, growth: 1.05 }],
    ]
    for (const [key, value] of stated) {
      expect(meshKindChecks({ mesh: { kind: 'polymesh', path: 'm', [key]: value } }), key).toEqual([{ pointer: `/mesh/${key}`, message: STATED }])
    }
    expect(meshKindChecks({ motion: { patches: [] }, mesh: { kind: 'polymesh', path: 'm' } }), 'motion').toEqual([
      { pointer: '/motion', message: 'a moving mesh beside mesh.kind "polymesh" is refused - the motion path moves a block mesh\'s points (SPEC-LIT §158.10)' },
    ])
    expect(meshKindChecks({ mesh: { kind: 'polymesh' } }), 'no path').toEqual([{ pointer: '/mesh/path', message: 'required with mesh.kind "polymesh" (SPEC-LIT §158.10)' }])
  })

  it('reports all ten refusals once, in the solver\'s order', () => {
    const json = {
      motion: { patches: [] },
      mesh: {
        kind: 'polymesh',
        bounds: { min: [0, 0, 0], max: [4, 3, 2] },
        cells: [4, 3, 2],
        boundaries: { xmin: 'a', xmax: 'b', ymin: 'c', ymax: 'd', zmin: 'e', zmax: 'f' },
        regions: [{ name: 'w', on: 'xmin', shape: { kind: 'box', min: [0, 0, 0], max: [0, 1, 1] } }],
        grading: { x: { expansion: 2.0 } },
        cyclic: [{ a: 'inlet', b: 'outlet', transform: 'translate' }],
        wedge: { angle: 5 },
        sector: { angle: 60, fineRadius: 0.05, growth: 1.05 },
      },
    }
    expect(meshKindChecks(json).map((e) => e.pointer)).toEqual(['/mesh/bounds', '/mesh/cells', '/mesh/boundaries', '/mesh/regions', '/mesh/grading', '/mesh/cyclic', '/mesh/wedge', '/mesh/sector', '/motion', '/mesh/path'])
  })

  it('a cartesian case states its own geometry and refuses a path', async () => {
    const plume = await plumeJson()
    expect(meshKindChecks(plume)).toEqual([])
    const mesh = plume.mesh as Record<string, unknown>
    expect(meshKindChecks({ ...plume, mesh: { ...mesh, path: 'somewhere' } })).toEqual([
      { pointer: '/mesh/path', message: '"somewhere" names a polyMesh, which is read only with mesh.kind "polymesh" - a cartesian case builds its own mesh (SPEC-LIT §158.10)' },
    ])
    for (const key of ['bounds', 'cells', 'boundaries'] as const) {
      const without = { ...mesh }
      delete without[key]
      expect(meshKindChecks({ ...plume, mesh: without }), key).toEqual([{ pointer: `/mesh/${key}`, message: 'required with mesh.kind "cartesian" (SPEC-LIT §158.10)' }])
    }
  })

  it('a kind the gui does not take is refused at /mesh/kind', async () => {
    const json = await plumeJson()
    ;(json.mesh as Record<string, unknown>).kind = 'polar'
    expect(structuralValidate(json)).toEqual([{ pointer: '/mesh/kind', message: 'must be one of cartesian, polymesh' }])
  })

  it("a .cht.jsonc's mesh manifest gets no mesh-kind errors", () => {
    expect(meshKindChecks({ mesh: { regions: 'regions.json' } })).toEqual([])
  })

  it('case_read reports meshKind and meshPath in the summary', async () => {
    const json = await plumeJson()
    json.mesh = { kind: 'polymesh', path: 'plume.mesh' }
    await fsp.writeFile(path.join(ws.root, 'cases', 'polymeshPlume.jsonc'), JSON.stringify(json), 'utf8')
    const r = await runTool('case_read', { path: 'cases/polymeshPlume.jsonc' }, ctx())
    expect(r.ok).toBe(true)
    expect((r.data as { summary: Record<string, unknown> }).summary).toMatchObject({ meshKind: 'polymesh', meshPath: 'plume.mesh', cells: null })
    const own = await runTool('case_read', { path: 'cases/plume.jsonc' }, ctx())
    expect((own.data as { summary: Record<string, unknown> }).summary).toMatchObject({ meshKind: 'cartesian', meshPath: null })
  })
})

describe('the mesh of a polymesh case is read (T18-GUI-05)', () => {
  const RULES = [{ match: '^in$', kind: 'inlet', U: { type: 'fixedValue', value: [1, 0, 0] } }, { match: '^out$', kind: 'open' }]
  let n = 0
  /** The errors case_validate gives for a case with these patch rules on a mesh with these patches, but for the schema's. */
  async function check(rules: unknown[], patches: string | null): Promise<{ dir: string; rel: string; errors: Array<{ pointer: string; message: string }> }> {
    const id = `polymesh${n++}`
    const rel = `cases/${id}.jsonc`
    const json = parseJsoncText(await fsp.readFile(path.join(ws.root, 'cases/plume.jsonc'), 'utf8'), [], { allowTrailingComma: true }) as Record<string, unknown>
    const text = JSON.stringify({ ...json, mesh: { kind: 'polymesh', path: `${id}.mesh` }, patches: rules })
    await fsp.writeFile(path.join(ws.root, rel), text)
    if (patches !== null) {
      const dir = path.join(ws.root, 'cases', `${id}.mesh`, 'constant', 'polyMesh')
      await fsp.mkdir(dir, { recursive: true })
      await fsp.writeFile(path.join(dir, 'points'), '0()')
      await fsp.writeFile(path.join(dir, 'boundary'), patches)
    }
    return { dir: `cases/${id}.mesh`, rel, errors: (await validateCaseText(text, rel, ws.root)).errors }
  }
  const boundary = (...list: Array<[string, string]>) => `FoamFile { version 2.0; format ascii; class polyBoundaryMesh; object boundary; }\n${list.length}\n(\n${list.map(([name, body], i) => `${name} { ${body} nFaces ${i + 4}; startFace ${10 + i}; }`).join('\n')}\n)\n`

  it('a case whose rules govern every patch passes, and case_read lists the patches', async () => {
    const r = await check(RULES, boundary(['in', 'type patch;'], ['out', 'type patch;']))
    expect(r.errors).toEqual([])
    const read = await runTool('case_read', { path: r.rel }, ctx())
    expect((read.data as { summary: unknown }).summary).toMatchObject({ meshKind: 'polymesh', meshPatches: [{ name: 'in', type: 'patch', nFaces: 4 }, { name: 'out', type: 'patch', nFaces: 5 }] })
  })

  it('no polyMesh where mesh.path leads', async () => {
    const { dir, rel, errors } = await check(RULES, null)
    expect(errors).toEqual([{ pointer: '/mesh/path', message: `cannot find a polyMesh under '${dir}'. Tried: ${dir}/constant/polyMesh/points, ${dir}/polyMesh/points, ${dir}/points (SPEC-LIT §158.10)` }])
    const read = await runTool('case_read', { path: rel }, ctx())
    expect((read.data as { summary: { meshPatches: unknown; meshError: string } }).summary).toMatchObject({ meshPatches: null, meshError: expect.stringContaining('cannot find a polyMesh') })
  })

  it('a cyclic patch in the file', async () => {
    const { dir, errors } = await check(RULES, boundary(['in', 'type patch;'], ['out', 'type cyclic; neighbourPatch in;']))
    expect(errors).toEqual([{ pointer: '/mesh/path', message: `${dir}: patch "out" is cyclic in the file - no \`patches\` rule can say cyclic, so a cyclic polyMesh is not read (SPEC-LIT §158.10)` }])
  })

  it('a patch that a wedge rule governs', async () => {
    const { errors } = await check([...RULES, { match: 'side.*', kind: 'wedge' }], boundary(['in', 'type patch;'], ['side1', 'type wedge;']))
    expect(errors).toEqual([{ pointer: '/patches/2', message: 'rule "side.*" has kind "wedge" and governs polyMesh patch "side1" - a wedge rule is for mesh.wedge\'s mesh, and a polyMesh has no wedge sides to state (SPEC-LIT §158.10)' }])
  })

  it('a patch that no rule governs, unless a rule\'s pattern cannot be read here', async () => {
    const mesh = boundary(['in', 'type patch;'], ['floor', 'type wall;'])
    expect((await check(RULES, mesh)).errors).toEqual([{ pointer: '/patches', message: 'no rule matches boundary patch "floor" - every case should end with a catch-all, e.g. { "match": ".*", "kind": "wall" }' }])
    expect((await check([...RULES, { match: 'floor(', kind: 'wall' }], mesh)).errors).toEqual([])
  })

  it('the words are the solver\'s own', async () => {
    const rs = (await fsp.readFile(path.join(REPO_ROOT, 'rust/src/io/case_json.rs'), 'utf8') + (await fsp.readFile(path.join(REPO_ROOT, 'rust/src/io/polymesh.rs'), 'utf8'))).replace(/\\\r?\n\s*/g, '').replace(/\\"/g, '"')
    for (const words of ['is cyclic in the file - no `patches` rule can say cyclic, so a cyclic polyMesh is not read', 'has kind "wedge" and governs polyMesh patch', '- a wedge rule is for mesh.wedge\'s mesh, and a polyMesh has no wedge sides to state', 'no rule matches boundary patch "{name}" - every case should end with a catch-all, e.g. {{ "match": ".*", "kind": "wall" }}', 'cannot find a polyMesh under']) expect(rs).toContain(words)
  })
})

describe('fvDOM is offered the sweep (GUI-15; SPEC-LIT §136.10)', () => {
  const schema = getCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  beforeAll(() => setSchemaValidator((j) => schema.validate(j)))
  afterAll(() => setSchemaValidator(structuralValidate))
  const patches = `1(\n    wall\n    {\n        type wall;\n        nFaces 6;\n        startFace 0;\n    }\n)\n`
  /** The warnings of the shipped plume with this radiation, on its own mesh or on a polyMesh whose owner has this note. */
  async function said(radiation: Record<string, unknown>, note: string | null = null): Promise<string[]> {
    const json = parseJsoncText(await fsp.readFile(path.join(REPO_ROOT, 'cases', 'plumeMcCaffreyRad.jsonc'), 'utf8'), [], { allowTrailingComma: true }) as { radiation: object }
    const dir = path.join(ws.root, 'cases', 'cut.mesh', 'constant', 'polyMesh')
    if (note) {
      await fsp.mkdir(dir, { recursive: true })
      for (const [name, text] of [['points', '0()'], ['boundary', patches], ['owner', `FoamFile\n{\n    note        "${note}";\n}\n0()`]]) await fsp.writeFile(path.join(dir, name), text)
    }
    const text = JSON.stringify({ ...json, ...(note ? { mesh: { kind: 'polymesh', path: 'cut.mesh' } } : {}), radiation: { ...json.radiation, ...radiation } })
    return (await validateCaseText(text, 'cases/rad.jsonc', ws.root)).warnings.filter((w) => w.pointer.startsWith('/radiation')).map((w) => `${w.pointer} ${w.message}`)
  }

  it('says of the default solve that the sweep gives the same answer sooner, and nothing where it is on or the model has none', async () => {
    for (const r of [{ model: 'fvDOM' }, { model: 'fvDOM', solver: 'krylov' }]) expect(await said(r)).toEqual([expect.stringMatching(/^\/radiation\/solver .*"sweep".*same answer.*faster/)])
    expect(await said({ model: 'fvDOM', solver: 'sweep' })).toEqual([])
    expect(await said({ model: 'P1' })).toEqual([])
  })
  it('says of a mesh that a wall cuts that the default solve can end in NaN there', async () => {
    // ofgpu-generate-mesh -cutcell gives every face four points of its own; a mesh of whole cells shares them.
    expect(await said({ model: 'fvDOM' }, 'nPoints:22364  nCells:1684  nFaces:5591  nInternalFaces:4609')).toEqual([expect.stringMatching(/NaN.*"sweep"/)])
    expect(await said({ model: 'fvDOM', solver: 'sweep' }, 'nPoints:22364  nCells:1684  nFaces:5591  nInternalFaces:4609')).toEqual([])
    expect((await said({ model: 'fvDOM' }, 'nPoints:2176  nCells:1667  nFaces:5485  nInternalFaces:4517'))[0]).not.toContain('NaN')
  })
  it('does not offer what the schema here does not know', async () => {
    setSchemaValidator((j) => ('solver' in (j as { radiation: object }).radiation ? [{ pointer: '/radiation/solver', message: 'must NOT have additional properties' }] : []))
    expect(await said({ model: 'fvDOM' })).toEqual([])
    setSchemaValidator((j) => schema.validate(j))
  })
  it('a case folder too', async () => {
    const dir = path.join(ws.root, 'cases', 'radFolder', 'constant')
    await fsp.mkdir(path.join(dir, 'polyMesh'), { recursive: true })
    const at = async (text: string) => {
      await fsp.writeFile(path.join(dir, 'radiationProperties'), text)
      return ((await runTool('case_validate', { path: 'cases/radFolder' }, ctx())).data as { warnings: Array<{ pointer: string }> }).warnings.map((w) => w.pointer)
    }
    expect(await at('radiationModel  fvDOM;\nquadrature S4;\n')).toEqual(['/constant/radiationProperties/solver'])
    expect(await at('radiationModel  fvDOM;\nsolver  sweep;\n')).toEqual([])
    expect(await at('// radiationModel  fvDOM;\nradiationModel  P1;\n')).toEqual([])
  })
})
