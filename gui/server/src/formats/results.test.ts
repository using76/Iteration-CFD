import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { afterAll, beforeAll, beforeEach, describe, expect, test, vi } from 'vitest'
import { writeFoamField } from './foam.js'
import type { RunInfo } from '@cfd/shared'
import { scanSeries } from '../datasets/manifest.js'
import { lineSample } from '../tools/sample.js'
import { caseRootOfPolyMesh, fieldTimeFallback, findPolyMeshDir, listResultTimes, listTimeDirs, parseTimeName, resolveResultRoot, setResultRuns } from './results.js'

let root: string
let base: string

async function scalar(dir: string, name: string, cls: 'volScalarField' | 'surfaceScalarField' = 'volScalarField'): Promise<void> {
  if (cls === 'surfaceScalarField') {
    await fs.mkdir(dir, { recursive: true })
    await fs.writeFile(path.join(dir, name), `FoamFile\n{\n    class       surfaceScalarField;\n    object      ${name};\n}\ndimensions [0 3 -1 0 0 0 0];\ninternalField nonuniform List<scalar> 2(1 2);\n`)
    return
  }
  await writeFoamField(path.join(dir, name), { name, class: cls, dimensions: '[0 0 0 0 0 0 0]', time: path.basename(dir), data: Float32Array.from([1, 2, 3, 4]), components: 1, patches: [], collapseUniform: false })
}

beforeAll(async () => {
  base = await fs.mkdtemp(path.join(os.tmpdir(), 'cfd-results-'))
  root = path.join(base, 'case')
  await scalar(path.join(root, '0'), 'p')
  await writeFoamField(path.join(root, '0', 'U'), { name: 'U', class: 'volVectorField', dimensions: '[0 1 -1 0 0 0 0]', time: '0', data: new Float32Array(12), components: 3, patches: [], collapseUniform: false })
  await scalar(path.join(root, '0.5'), 'p')
  await scalar(path.join(root, '1e-05'), 'p')
  await scalar(path.join(root, '1e-05'), 'k')
  await scalar(path.join(root, 'results'), 'p')
  await scalar(path.join(root, 'results'), 'phi', 'surfaceScalarField')
  await fs.mkdir(path.join(root, 'constant', 'polyMesh'), { recursive: true })
  await fs.writeFile(path.join(root, 'constant', 'polyMesh', 'points'), 'FoamFile { class vectorField; object points; }\n0()\n')
  await fs.mkdir(path.join(root, 'system'), { recursive: true })
  await fs.writeFile(path.join(root, 'system', 'controlDict'), 'application x;\n')
  await fs.mkdir(path.join(root, 'VTK'), { recursive: true })
  await fs.writeFile(path.join(root, 'VTK', 'case.pvd'), '<VTKFile type="Collection"><Collection/></VTKFile>')
  await fs.writeFile(path.join(root, 'VTK', 'case_000001.vtu'), 'x')
  await fs.writeFile(path.join(root, 'VTK', 'parcels.vtp'), 'x')
  await fs.writeFile(path.join(root, 'notes.txt'), 'hello')
  await fs.mkdir(path.join(root, 'empty'), { recursive: true })
  // JSONC output tree
  await fs.writeFile(path.join(base, 'plume.jsonc'), '{ "name": "plume" }')
  await scalar(path.join(base, 'plume_jsonc', '0'), 'p')
  await scalar(path.join(base, 'plume_jsonc', '100'), 'p')
})
afterAll(async () => {
  await fs.rm(base, { recursive: true, force: true })
})

describe('parseTimeName', () => {
  test('numeric names only', () => {
    expect(parseTimeName('0')).toBe(0)
    expect(parseTimeName('0.5')).toBe(0.5)
    expect(parseTimeName('1e-05')).toBe(1e-5)
    expect(parseTimeName('4000')).toBe(4000)
    expect(parseTimeName('-2')).toBe(-2)
    expect(parseTimeName('results')).toBeNull()
    expect(parseTimeName('0.orig')).toBeNull()
    expect(parseTimeName('')).toBeNull()
    expect(parseTimeName('1e')).toBeNull()
    expect(parseTimeName('Infinity')).toBeNull()
  })
})

describe('listTimeDirs / fieldTimeFallback', () => {
  test('numeric dirs by value, then named dirs; phi and non-time dirs excluded', async () => {
    const times = await listTimeDirs(root)
    expect(times.map((t) => t.name)).toEqual(['0', '1e-05', '0.5', 'results'])
    expect(times.map((t) => t.value)).toEqual([0, 1e-5, 0.5, null])
    expect(times[0].fields).toEqual(['U', 'p'])
    expect(times[0].fieldClasses).toEqual({ U: 'volVectorField', p: 'volScalarField' })
    expect(times[1].fields).toEqual(['k', 'p'])
    expect(times[3].fields).toEqual(['p'])
    expect(fieldTimeFallback(times, 'U', 3)?.name).toBe('0')
    expect(fieldTimeFallback(times, 'k', 3)?.name).toBe('1e-05')
    expect(fieldTimeFallback(times, 'k', 0)).toBeNull()
    expect(fieldTimeFallback(times, 'p', 2)?.name).toBe('0.5')
    expect(fieldTimeFallback(times, 'p', 99)?.name).toBe('results')
    expect(fieldTimeFallback(times, 'zeta', 3)).toBeNull()
  })

  // A run that writes a time again renames its folder away and the new one in (SPEC-LIT 44.11).
  test('a folder that goes away between its listing and its stat is left out, the rest stay', async () => {
    const real = fs.stat
    const spy = vi.spyOn(fs, 'stat').mockImplementation(((p: string, ...rest: []) =>
      path.basename(p) === '0.5' ? Promise.reject(Object.assign(new Error('ENOENT'), { code: 'ENOENT' })) : real(p, ...rest)) as typeof fs.stat)
    try {
      expect((await listTimeDirs(root)).map((t) => t.name)).toEqual(['0', '1e-05', 'results'])
    } finally {
      spy.mockRestore()
    }
  })
})

describe('resolveResultRoot', () => {
  test('foam case directory', async () => {
    const r = await resolveResultRoot(root)
    expect(r.kind).toBe('foamCase')
    expect(r.rootAbs).toBe(root)
    expect(r.hasPolyMesh).toBe(true)
    expect(r.polyMeshDirAbs).toBe(path.join(root, 'constant', 'polyMesh'))
    expect(r.caseJsoncAbs).toBeNull()
    expect(r.vtk.map((v) => [path.basename(v.abs), v.kind])).toEqual([
      ['case.pvd', 'pvd'],
      ['case_000001.vtu', 'vtu'],
      ['parcels.vtp', 'vtp'],
    ])
  })

  test('a region directory holding polyMesh/ is a foam case root', async () => {
    const flap = path.join(base, 'layout', 'flap')
    await fs.mkdir(path.join(flap, 'polyMesh'), { recursive: true })
    await fs.writeFile(path.join(flap, 'polyMesh', 'points'), 'FoamFile { class vectorField; object points; }\n0()\n')
    const r = await resolveResultRoot(flap)
    expect(r.kind).toBe('foamCase')
    expect(r.hasPolyMesh).toBe(true)
    expect(r.polyMeshDirAbs).toBe(path.join(flap, 'polyMesh'))
    expect(caseRootOfPolyMesh(path.join('x', 'constant', 'polyMesh'))).toBe('x')
    expect(caseRootOfPolyMesh(path.join('x', 'polyMesh'))).toBe('x')
    expect(caseRootOfPolyMesh('x')).toBe('x')
    expect(await findPolyMeshDir(path.join(flap, 'polyMesh', 'points'))).toBeNull()
  })

  test('time directory resolves to its parent', async () => {
    const r = await resolveResultRoot(path.join(root, '0.5'))
    expect(r.kind).toBe('timeDir')
    expect(r.timeDir).toBe('0.5')
    expect(r.rootAbs).toBe(root)
    expect(r.hasPolyMesh).toBe(true)
  })

  test('jsonc case and its output directory', async () => {
    const jsonc = path.join(base, 'plume.jsonc')
    const r = await resolveResultRoot(jsonc)
    expect(r.kind).toBe('jsoncCase')
    expect(r.rootAbs).toBe(path.join(base, 'plume_jsonc'))
    expect(r.caseJsoncAbs).toBe(jsonc)
    expect(r.hasPolyMesh).toBe(false)
    const out = await resolveResultRoot(path.join(base, 'plume_jsonc'))
    expect(out.kind).toBe('outputDir')
    expect(out.caseJsoncAbs).toBe(jsonc)
    const t = await resolveResultRoot(path.join(base, 'plume_jsonc', '100'))
    expect(t.kind).toBe('timeDir')
    expect(t.caseJsoncAbs).toBe(jsonc)
    expect(t.rootAbs).toBe(path.join(base, 'plume_jsonc'))
    const missing = await resolveResultRoot(path.join(base, 'plume.jsonc'))
    expect(missing.rootAbs).toBe(path.join(base, 'plume_jsonc'))
  })

  test('vtk files', async () => {
    const r = await resolveResultRoot(path.join(root, 'VTK', 'case_000001.vtu'))
    expect(r.kind).toBe('vtu')
    expect(r.rootAbs).toBe(root)
    expect(r.vtkFile).toBe(path.join(root, 'VTK', 'case_000001.vtu'))
    expect(r.vtk.map((v) => v.kind)).toEqual(['pvd', 'vtu', 'vtp'])
    const p = await resolveResultRoot(path.join(root, 'VTK', 'case.pvd'))
    expect(p.kind).toBe('pvd')
    expect(p.vtkFile).toBe(path.join(root, 'VTK', 'case.pvd'))
    expect(p.hasPolyMesh).toBe(true)
    const loose = await resolveResultRoot(path.join(base, 'plume_jsonc', '100', 'p'))
      .then(() => 'ok')
      .catch(() => 'rejected')
    expect(loose).toBe('rejected')
  })

  test('plain directories and unknown files', async () => {
    const r = await resolveResultRoot(path.join(root, 'empty'))
    expect(r.kind).toBe('outputDir')
    await expect(resolveResultRoot(path.join(root, 'notes.txt'))).rejects.toThrow(/not a case/)
  })
})

describe('the folders that an earlier run left (GUI-09c, docs/17 C424)', () => {
  const T0 = Date.parse('2026-12-26T00:00:00Z')
  const min = (n: number) => new Date(T0 + 6e4 * n)
  let ws: string
  let runs: RunInfo[]
  const put = async (name: string, minutes: number) => {
    const dir = path.join(ws, 'cases', 'a_jsonc', name)
    await scalar(dir, 'T')
    await fs.utimes(path.join(dir, 'T'), min(minutes), min(minutes))
  }
  const run = (began: number, ended: number | null, over: Partial<RunInfo> = {}) => {
    runs.push({ id: `r${runs.length}`, binary: 'ofgpu-vof', casePath: 'cases/a.jsonc', outputRoot: 'cases/a_jsonc', argv: ['x', 'cases/a.jsonc'], status: ended === null ? 'running' : 'done', startedAt: min(began).toISOString(), beganAt: min(began).toISOString(), endedAt: ended === null ? null : min(ended).toISOString(), ...over } as RunInfo)
  }
  const at = () => path.join(ws, 'cases', 'a_jsonc')
  const names = async (keep: string | null = null) => {
    const r = await listResultTimes(at(), keep)
    return [r.times.map((t) => t.name), r.leftOut.map((t) => t.name)]
  }
  beforeAll(async () => {
    ws = await fs.mkdtemp(path.join(os.tmpdir(), 'cfd-left-'))
    await fs.mkdir(path.join(ws, 'cases'))
    await fs.writeFile(path.join(ws, 'cases', 'a.jsonc'), '{}')
    await put('0.5', 1)
    await put('1.80098', 2)
  })
  beforeEach(() => {
    runs = []
    setResultRuns(() => ({ root: ws, runs }))
  })
  afterAll(async () => {
    setResultRuns(() => ({ root: '', runs: [] }))
    await fs.rm(ws, { recursive: true, force: true })
  })

  test('a finished run shows its own; one that is under way says so before it has written anything', async () => {
    run(0, 3)
    expect(await names()).toEqual([['0.5', '1.80098'], []])
    run(10, null)
    expect(await names()).toEqual([[], ['0.5', '1.80098']])
    const empty = await scanSeries(await resolveResultRoot(at()))
    expect(empty.kind).toBe('none')
    expect(empty.warnings).toEqual([{ ko: expect.stringMatching(/전에 돌린 결과 폴더 2개는 뺐습니다.*아직 결과를 쓰지 않았습니다/), en: expect.stringMatching(/^2 result folders of an earlier run .*has written none yet/) }])
    await put('0.50001', 11)
    expect(await names()).toEqual([['0.50001'], ['0.5', '1.80098']])
    runs[1] = { ...runs[1], status: 'done', endedAt: min(12).toISOString() }
    expect(await names()).toEqual([['0.50001'], ['0.5', '1.80098']])
    const s = await scanSeries(await resolveResultRoot(at()))
    expect([s.times.map((t) => t.label), s.warnings.length]).toEqual([['0.50001'], 1])
    await expect(lineSample({ rootAbs: at(), rootRel: 'cases/a_jsonc', field: 'T', component: 'magnitude', time: '0.5', p0: [0, 0, 0], p1: [1, 0, 0], n: 3 } as never)).rejects.toThrow(/available: 0\.50001; 2 of an earlier run are left out/)
    // Asked for by its name, an old one is shown.
    expect(await names('0.5')).toEqual([['0.5', '0.50001'], ['1.80098']])
  })

  test('a file that the present run did not write in a folder of the same name is left out too, and counted in the same line (C429)', async () => {
    const dir = path.join(ws, 'cases', 'a_jsonc')
    const file = async (name: string, minutes: number) => {
      await scalar(path.join(dir, '0.5'), name)
      await fs.utimes(path.join(dir, '0.5', name), min(minutes), min(minutes))
    }
    try {
      await file('kOld', 1)
      run(0, 3)
      run(10, 12)
      await file('T', 11)
      const r = await listResultTimes(at())
      expect([r.times.map((t) => [t.name, t.fields]), r.leftOut.map((t) => t.name), r.oldFiles]).toEqual([[['0.5', ['T']], ['0.50001', ['T']]], ['1.80098'], ['0.5/kOld']])
      const s = await scanSeries(await resolveResultRoot(at()))
      expect(s.fields.map((f) => f.name)).toEqual(['T'])
      expect(s.warnings).toEqual([{ ko: '이 케이스를 전에 돌린 결과 폴더 1개와 파일 1개는 뺐습니다(파일은 그대로 있습니다).', en: '1 result folder and 1 file of an earlier run of this case are left out (the files are still there)' }])
      await expect(lineSample({ rootAbs: at(), rootRel: 'cases/a_jsonc', field: 'kOld', component: 'magnitude', time: '0.5', p0: [0, 0, 0], p1: [1, 0, 0], n: 3 } as never)).rejects.toThrow(/no field "kOld" at 0\.5 \(available: T; the file there is of an earlier run/)
      // A folder asked for by its name is shown whole.
      expect((await listResultTimes(at(), '0.5')).times[0].fields).toEqual(['T', 'kOld'])
    } finally {
      await fs.rm(path.join(dir, '0.5', 'kOld'), { force: true })
      await put('0.5', 1)
    }
  })

  test('nothing is hidden by a run that went on, waits, wrote nothing, only checked, or is not known', async () => {
    const all = [['0.5', '0.50001', '1.80098'], []]
    expect(await names()).toEqual(all)
    run(0, 3)
    run(10, 12, { argv: ['x', 'cases/a.jsonc', '-restartFrom', 'cases/a_jsonc/restart/s'] })
    run(20, null, { argv: [], status: 'queued' })
    run(21, 22)
    run(23, null, { binary: 'ofgpu-ultrafast-verify' })
    run(24, null, { outputRoot: 'cases/b_jsonc' })
    expect(await names()).toEqual(all)
    runs = []
    // A case folder holds its own `0`, which is older than any run of it.
    run(20, null, { casePath: 'cases/a_jsonc' })
    expect(await names()).toEqual(all)
  })

  test('what counts is when the run began, not when it was put into the queue behind the first', async () => {
    run(0, 5)
    run(1, 12, { beganAt: min(10).toISOString() })
    expect((await names())[0]).toEqual(['0.50001'])
  })
})
