import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { classifyLine } from '@cfd/shared'
import { parseMockArgs, UsageError } from './args.js'
import { g, sci } from './format.js'
import { presetSpec, faceCount, foamPatchesFor, bcContext } from './mesh.js'
import { analyticFields, uniformGrid } from './fields.js'
import { buildMesh, type V3 } from '../formats/fixtures/mixedCube.js'
import { readPolyMesh, writePolyMesh } from '../formats/polymesh.js'
import { readVtuArray, readVtuInfo } from '../formats/vtu.js'
import { makeRegionCase } from '../datasets/fixtures/makeCase.js'
import { runMockSolver, type SolverIo } from './solver.js'

describe('number formatting ports', () => {
  it('g() matches rust g_prec(x, 6)', () => {
    expect(g(0)).toBe('0')
    expect(g(0.5)).toBe('0.5')
    expect(g(1.5e-5)).toBe('1.5e-05')
    expect(g(293.15)).toBe('293.15')
    expect(g(101325)).toBe('101325')
    expect(g(1234567)).toBe('1.23457e+06')
    expect(g(0.00012345678)).toBe('0.000123457')
    expect(g(999999.5)).toBe('1e+06')
    expect(g(-2.5)).toBe('-2.5')
    expect(g(NaN)).toBe('nan')
    expect(g(Infinity)).toBe('inf')
  })
  it('sci() matches rust sci(x, 3)', () => {
    expect(sci(0.0003612)).toBe('3.612e-04')
    expect(sci(23)).toBe('2.300e+01')
    expect(sci(1.734e-2)).toBe('1.734e-02')
    expect(sci(0)).toBe('0.000e+00')
    expect(sci(1e-7)).toBe('1.000e-07')
    expect(sci(3.4e-9, 2)).toBe('3.40e-09')
  })
})

describe('mock argv parsing', () => {
  it('parses flags and positionals from the registry', () => {
    const a = parseMockArgs('ofgpu-k-epsilon', ['cases/x.jsonc', '-iters', '200', '-noWrite', '-output', 'foam,vtu'])
    expect(a.positionals).toEqual(['cases/x.jsonc'])
    expect(a.num('-iters', 0)).toBe(200)
    expect(a.has('-noWrite')).toBe(true)
    expect(a.str('-output')).toBe('foam,vtu')
    expect(a.num('-check', 25)).toBe(25)
  })
  it('refuses unknown options and missing cases like the drivers', () => {
    expect(() => parseMockArgs('ofgpu-k-epsilon', ['cases/x', '-bogus'])).toThrow(UsageError)
    expect(() => parseMockArgs('ofgpu-k-epsilon', ['cases/x', '-bogus'])).toThrow('unknown option -bogus')
    expect(() => parseMockArgs('ofgpu-k-epsilon', [])).toThrow('no case directory given')
    expect(() => parseMockArgs('ofgpu-k-epsilon', ['cases/x', '-iters'])).toThrow('-iters needs a value')
    expect(() => parseMockArgs('ofgpu-nope', [])).toThrow('unknown binary')
  })
  it('accepts repeated flags and negative numbers as values', () => {
    const a = parseMockArgs('ofgpu-generate-mesh', ['channel', 'out', '-cyclic', 'x', '-cyclic', 'z', '-thetaMin', '-0.5'])
    expect(a.flags.get('-cyclic')).toEqual(['x', 'z'])
    expect(a.num('-thetaMin', 0)).toBe(-0.5)
  })
})

describe('mock mesh presets', () => {
  it('reproduces the blockgen preset geometry and patch tables', () => {
    const ch = presetSpec('channel', [40, 20, 1])
    expect(ch.spec.bounds).toEqual({ min: [0, -1, 0], max: [4, 1, 0.1] })
    expect(ch.spec.grading?.y).toEqual({ expansion: 20, twoSided: true })
    expect(ch.patches.map((p) => `${p.name}:${p.type}`)).toEqual(['inlet:patch', 'outlet:patch', 'bottomWall:wall', 'topWall:wall', 'back:empty', 'front:empty'])
    const ch3 = presetSpec('channel', [40, 20, 4])
    expect(ch3.patches[4].type).toBe('wall')
    const plume = presetSpec('plume', [98, 42, 20])
    expect(plume.spec.bounds).toEqual({ min: [-8.32, -2.62, 0], max: [6.32, 3.62, 3] })
    expect(plume.spec.regions[0]).toMatchObject({ name: 'inlet', on: 'zmin' })
    expect(plume.thermal).toBe(true)
    const cyc = presetSpec('channel', [8, 8, 1], { cyclic: ['x'] })
    expect(cyc.spec.cyclic).toEqual([{ a: 'inlet', b: 'outlet' }])
    expect(cyc.spec.patchTypes.inlet).toBe('cyclic')
    expect(faceCount([2, 2, 1])).toEqual({ internal: 4, boundary: 16 })
  })
  it('writes the wall-function boundary types on walls', () => {
    const bc = bcContext(1, 1, 1.5e-5, 293.15)
    const ch = presetSpec('channel', [4, 4, 1])
    const byName = (field: string) => Object.fromEntries(foamPatchesFor(field, ch.patches, bc).map((p) => [p.name, p.type]))
    expect(byName('k')).toMatchObject({ bottomWall: 'kqRWallFunction', inlet: 'fixedValue', outlet: 'zeroGradient', back: 'empty' })
    expect(byName('epsilon').topWall).toBe('epsilonWallFunction')
    expect(byName('omega').topWall).toBe('omegaWallFunction')
    expect(byName('nut').topWall).toBe('nutkWallFunction')
    expect(byName('U')).toMatchObject({ inlet: 'fixedValue', topWall: 'fixedValue', outlet: 'inletOutlet' })
    expect(byName('p')).toMatchObject({ inlet: 'zeroGradient', outlet: 'fixedValue' })
  })
})

describe('analytic fields', () => {
  it('produces consistent turbulence quantities on the i-fastest grid', () => {
    const grid = uniformGrid([0, 0, 0], [4, 2, 1], [8, 4, 2])
    const f = analyticFields(grid, { uRef: 1, thermal: false, vof: false, time: 0, nu: 1.5e-5 })
    expect(f.U).toHaveLength(3 * 64)
    expect(f.k).toHaveLength(64)
    for (let c = 0; c < 64; c++) {
      expect(f.k[c]).toBeGreaterThan(0)
      expect(f.epsilon[c]).toBeGreaterThan(0)
      expect(f.omega[c]).toBeCloseTo(f.epsilon[c] / (0.09 * f.k[c]), 3)
      expect(f.nut[c]).toBeCloseTo((0.09 * f.k[c] * f.k[c]) / f.epsilon[c], 3)
    }
    // pressure drops linearly along x: cell 0 (x small) > cell 7 (x large) in the first row
    expect(f.p[0]).toBeGreaterThan(f.p[7])
    // the wall-normal profile peaks at mid-height (j = 1,2 of 4)
    const uAt = (i: number, j: number) => f.U[3 * (i + 8 * j)]
    expect(uAt(0, 1)).toBeGreaterThan(uAt(0, 0))
    const t = analyticFields(grid, { uRef: 2, thermal: true, vof: false, time: 0, nu: 1.5e-5 })
    expect(Math.max(...t.T)).toBeGreaterThan(293.15)
    const tank = uniformGrid([0, 0, 0], [0.25, 0.15, 0.0025], [50, 30, 1])
    const v = analyticFields(tank, { uRef: 1, thermal: false, vof: true, time: 0, nu: 1e-6 })
    expect(v.alpha[0]).toBe(1)
    expect(v.alpha[49]).toBe(0)
    expect(v.p_rgh[0]).toBeGreaterThan(0)
  })
})

describe('mock ofgpu-cht', () => {
  it('ofgpu-cht writes one real-point VTU per region in demo mode', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'cht-demo-'))
    try {
      await makeRegionCase(path.join(dir, 'cases'))
      // The fixture already wrote the VTUs; remove them so this run is the writer.
      await fs.rm(path.join(dir, 'cases', 'stack.cht_jsonc'), { recursive: true, force: true })
      const args = parseMockArgs('ofgpu-cht', [path.join(dir, 'cases', 'stack.cht.jsonc')])
      const lines: string[] = []
      const io: SolverIo = { out: (l) => lines.push(l), err: (l) => lines.push(l) }
      const code = await runMockSolver(args, io, { speed: 1000, fail: false, workspace: null })
      expect(code).toBe(0)
      const vtk = path.join(dir, 'cases', 'stack.cht_jsonc', 'VTK')
      expect(lines.filter((l) => l.startsWith('vtu: '))).toHaveLength(2)
      const flap = await readVtuInfo(path.join(vtk, 'flap.vtu'))
      expect(flap.arrays.filter((a) => a.section === 'CellData').map((a) => a.name)).toEqual(['T', 'u', 'sigma', 'vonMises', 'sigmaPrincipal', 'magU'])
      expect(flap.arrays.filter((a) => a.section === 'PointData').map((a) => a.name)).toEqual(['T', 'u'])
      const base = await readVtuInfo(path.join(vtk, 'base.vtu'))
      expect(base.arrays.filter((a) => a.section === 'CellData').map((a) => a.name)).toEqual(['T'])
      expect(base.arrays.filter((a) => a.section === 'PointData').map((a) => a.name)).toEqual(['T'])
      expect(lines.some((l) => l.includes('region flap: 2 x 2 x 2 cells, mechanics'))).toBe(true)
      expect(lines.some((l) => l.includes('region base: 2 x 2 x 1 cells'))).toBe(true)
      expect(lines.some((l) => l.startsWith('demo: writing'))).toBe(false)
    } finally {
      await fs.rm(dir, { recursive: true, force: true })
    }
  })

  it('the demo cht run prints per-region residual lines the cht style parses', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'cht-demo-'))
    try {
      await makeRegionCase(path.join(dir, 'cases'))
      const args = parseMockArgs('ofgpu-cht', [path.join(dir, 'cases', 'stack.cht.jsonc')])
      const lines: string[] = []
      const io: SolverIo = { out: (l) => lines.push(l), err: (l) => lines.push(l) }
      const code = await runMockSolver(args, io, { speed: 1000, fail: false, workspace: null })
      expect(code).toBe(0)
      // Grammar A: an iteration line carries a T[<region>] pair per region.
      const tagged = lines.filter((l) => classifyLine(l, 'cht').some((e) => e.kind === 'residual' && Object.keys(e.rec.fields).some((f) => f.startsWith('T['))))
      expect(tagged.length).toBeGreaterThan(0)
      const first = classifyLine(tagged[0], 'cht').find((e) => e.kind === 'residual')
      if (first?.kind !== 'residual') throw new Error('unreachable')
      expect(Object.keys(first.rec.fields)).toContain('T[base]')
      // Grammar B: S1's end-of-run report, one line per region, then the verdict.
      expect(lines.some((l) => /^\s+region '.*' +row scale .* \| residual initial .* -> final .* \| (met|NOT met)$/.test(l))).toBe(true)
      expect(lines.some((l) => l === '  converged: yes' || l.startsWith('  converged: no - region '))).toBe(true)
    } finally {
      await fs.rm(dir, { recursive: true, force: true })
    }
  })
})

describe('mock ofgpu-par (PAR-17)', () => {
  it('prints par.rs line shapes that the studio report reads as a PASS', async () => {
    const { mockParLines, mockParRefusal } = await import('./par.js')
    const { parRotationOk, parseParReport } = await import('@cfd/shared')
    const r = parseParReport(mockParLines(parseMockArgs('ofgpu-par', ['cases/plume.jsonc', '-np', '2,3', '-comm', 'threads', '-method', 'hilbert'])))
    expect(r.transport).toBe('threads')
    expect(r.ranks).toEqual([2, 3])
    expect(r.rotations.map((x) => `${x.np}/${x.method}/${x.rot}`)).toEqual(['2/hilbert/0', '2/hilbert/1', '3/hilbert/0', '3/hilbert/1', '3/hilbert/2'])
    expect(r.rotations[0].ghosts).toBe(1680)
    expect(r.rotations[2].krylov.map((k) => k.iterations)).toEqual([[125, 125, 125], [79, 79, 79]])
    expect(r.rotations.every(parRotationOk)).toBe(true)
    expect(r.verdict?.ok).toBe(true)
    expect(r.references.map((x) => x.label)).toEqual(['PCG', 'PBiCGStab'])
    const quiet = parseParReport(mockParLines(parseMockArgs('ofgpu-par', ['cases/plume.jsonc', '-np', '2', '-quiet'])))
    expect(quiet.rotations).toHaveLength(6)
    expect(quiet.mesh).toBeNull()
    expect(mockParRefusal(parseMockArgs('ofgpu-par', ['cases/plume.jsonc', '-comm', 'threads']))).toBeNull()
    expect(mockParRefusal(parseMockArgs('ofgpu-par', ['cases/plume.jsonc', '-comm', 'mpi']))).toBe('-comm mpi: the MPI transport is deferred (PAR-06) and is not built. Use -comm threads')
  })
})

describe('demo ofgpu-datacentre (GUI-23)', () => {
  it('leaves the mesh and the last state under the names of the real program, and says where', async () => {
    const root = await fs.mkdtemp(path.join(os.tmpdir(), 'mock-room-'))
    try {
      const json = (await fs.readFile(new URL('../../../../cases/coldAisle.dc.jsonc', import.meta.url), 'utf8')).replace('"iterations": 600', '"iterations": 40')
      await fs.writeFile(path.join(root, 'room.dc.jsonc'), json)
      await fs.writeFile(path.join(root, 'dry.dc.jsonc'), json.replace(/"humidity": \{[^}]*\},/, '').replace(/,\s*"plenumRelativeHumidity": [\d.]+/g, ''))
      const run = async (file: string, ...flags: string[]) => {
        const lines: string[] = []
        const code = await runMockSolver(parseMockArgs('ofgpu-datacentre', [path.join(root, file), ...flags]), { out: (l) => void lines.push(l), err: (l) => void lines.push(l) }, { speed: 1000, fail: false, workspace: null })
        expect(code, lines.join('\n')).toBe(0)
        return lines.flatMap((l) => classifyLine(l, 'datacentre')).flatMap((e) => (e.kind === 'written' ? [e.dir] : []))
      }
      const out = path.join(root, 'room.dc_jsonc')
      expect(await run('room.dc.jsonc', '-noWrite')).toEqual([])
      await expect(fs.access(out)).rejects.toThrow()
      expect(await run('room.dc.jsonc')).toEqual([path.join(out, '40')])
      expect((await fs.readdir(path.join(out, '40'))).sort()).toEqual(['T', 'U', 'Yv', 'epsilon', 'k', 'nut', 'p', 'phi'])
      const mesh = await readPolyMesh(path.join(out, 'constant', 'polyMesh'))
      expect([mesh.nCells, mesh.boundary.map((b) => `${b.name} ${b.type}`)]).toEqual([4320, ['westWall', 'corridorGrille', 'southWall', 'northWall', 'floorSupply', 'ceilingReturn'].map((n) => `${n} patch`)])
      expect(await run('dry.dc.jsonc', '-write', 'last')).toEqual([path.join(root, 'dry.dc_jsonc', 'last')])
      expect(await fs.readdir(path.join(root, 'dry.dc_jsonc', 'last'))).not.toContain('Yv')
    } finally {
      await fs.rm(root, { recursive: true, force: true })
    }
  })
})

describe('demo ofgpu-ultrafast (GUI-02)', () => {
  it('prints lines the ultrafast style reads, leaves its files beside the case, and gives no verdict for a run nobody made', async () => {
    const root = await fs.mkdtemp(path.join(os.tmpdir(), 'mock-uf-'))
    try {
      await fs.writeFile(path.join(root, 'tank.jsonc'), JSON.stringify({ name: 'tank', mesh: { kind: 'cartesian', bounds: { min: [0, 0, 0], max: [1, 1, 1] }, cells: [8, 8, 1], boundaries: { xmin: 'a', xmax: 'b', ymin: 'c', ymax: 'd', zmin: 'e', zmax: 'f' } }, run: { endTime: 2, deltaT: 0.01 }, vof: {} }))
      const run = async (binary: string, flags: string[]) => {
        const lines: string[] = []
        const io: SolverIo = { out: (l) => lines.push(l), err: (l) => lines.push(l) }
        const code = await runMockSolver(parseMockArgs(binary, [path.join(root, 'tank.jsonc'), ...flags]), io, { speed: 1000, fail: false, workspace: null })
        return { code, events: lines.flatMap((l) => classifyLine(l, 'ultrafast')) }
      }
      const plain = await run('ofgpu-ultrafast', ['-cells', '16', '16', '1'])
      expect(plain.code).toBe(0)
      expect(plain.events.filter((e) => e.kind === 'residual').length).toBe(5)
      expect(plain.events.at(-1)).toEqual({ kind: 'written', dir: path.join(root, 'tank_ultrafast') })
      expect((await fs.readFile(path.join(root, 'tank_ultrafast', 'tankHistory.csv'), 'utf8')).split('\n')[0]).toMatch(/^t,tx,.*,liquidVolume,cx,cy,cz,interfaceArea$/)
      const verify = await run('ofgpu-ultrafast-verify', ['-fine'])
      expect(verify.events.at(-1)).toEqual({ kind: 'written', dir: path.join(root, 'tank_verify') })
      expect(await fs.readFile(path.join(root, 'tank_verify', 'verify.md'), 'utf8')).toMatch(/no verdict/)
      expect((await run('ofgpu-ultrafast-verify', [])).code).toBe(1)
    } finally {
      await fs.rm(root, { recursive: true, force: true })
    }
  })
})

describe('demo runs on a polyMesh and with a gas (T18-GUI-05, 08)', () => {
  it('a mesh.kind "polymesh" case runs in the box of its mesh, and the gas solver prints the lines its style reads', async () => {
    const root = await fs.mkdtemp(path.join(os.tmpdir(), 'mock-pm-'))
    try {
      const pts: V3[] = [[3, 0, 0], [5, 0, 0], [5, 0.5, 0], [3, 0.5, 0], [3, 0, 7], [5, 0, 7], [5, 0.5, 8], [3, 0.5, 7]]
      await writePolyMesh(path.join(root, 'a.mesh', 'constant', 'polyMesh'), buildMesh(pts, [[[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]]))
      await fs.writeFile(path.join(root, 'a.jsonc'), JSON.stringify({ name: 'a', mesh: { kind: 'polymesh', path: 'a.mesh' }, run: { endTime: 40, deltaT: 1 }, patches: [{ match: '.*', kind: 'wall' }] }))
      const lines: string[] = []
      const io: SolverIo = { out: (l) => lines.push(l), err: (l) => lines.push(l) }
      expect(await runMockSolver(parseMockArgs('ofgpu-compressible', [path.join(root, 'a.jsonc'), '-output', 'foam,vtu']), io, { speed: 1000, fail: false, workspace: null })).toBe(0)
      const vtk = path.join(root, 'a_jsonc', 'VTK')
      const info = await readVtuInfo(path.join(vtk, (await fs.readdir(vtk)).find((f) => f.endsWith('.vtu'))!))
      const xyz = Array.from((await readVtuArray(info, 'Points', 'Points')) as Float64Array)
      const axis = (a: number) => xyz.filter((_, i) => i % 3 === a)
      // The file's faces are proxies that stick out a little past the box.
      const box = [0, 1, 2].map((a) => axis(a).reduce(([lo, hi], v) => [Math.min(lo, v), Math.max(hi, v)], [Infinity, -Infinity]))
      ;[[3, 5], [0, 0.5], [0, 8]].forEach((want, a) => want.forEach((v, k) => expect(Math.abs(box[a][k] - v), `axis ${a}`).toBeLessThan(0.1)))
      const parsed = lines.flatMap((l) => classifyLine(l, 'compressible'))
      expect(parsed.filter((p) => p.kind === 'metric').length).toBeGreaterThan(1)
      expect(parsed.filter((p) => p.kind === 'residual').length).toBeGreaterThan(1)
      expect(await fs.readdir(path.join(root, 'a_jsonc', '40'))).toContain('Mach')
    } finally {
      await fs.rm(root, { recursive: true, force: true })
    }
  })
})
