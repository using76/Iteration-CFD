import { describe, expect, it } from 'vitest'
import { argWords, BINARIES, checkArgValue, driversFor, getBinary, getModel, jsonCaseOutputDir, runResultPath, statedBlocks, statesCompressible, type FlagSpec } from './registry.js'

const spec = (type: FlagSpec['type'], name = '-x'): FlagSpec => ({ name, type, description: 'test' }) as FlagSpec

describe('checkArgValue', () => {
  it('takes numbers and numeric strings for int', () => {
    for (const v of [200, -3, 0, '200', ' 40 ']) expect(checkArgValue(spec('int'), v)).toBeNull()
  })

  it('refuses the values Number() quietly turns into a number', () => {
    // Number(null) === 0, Number(true) === 1, Number('') === 0, Number([]) === 0
    // and Number(['7']) === 7: every one of these used to pass, and the driver
    // was handed the literal string "null", "true" or "".
    for (const v of [null, true, false, '', '   ', [], ['7'], 'abc', 1.5, {}]) expect(checkArgValue(spec('int'), v)).toMatch(/expects an integer/)
  })

  it('applies the same rule to float and time', () => {
    for (const t of ['float', 'time'] as const) {
      expect(checkArgValue(spec(t), 0.5)).toBeNull()
      expect(checkArgValue(spec(t), '1e-3')).toBeNull()
      for (const v of [null, true, '', []]) expect(checkArgValue(spec(t), v)).toMatch(/expects a number/)
    }
  })

  it('leaves the other types alone', () => {
    expect(checkArgValue(spec('flag'), true)).toBeNull()
    expect(checkArgValue(spec('flag'), null)).toBeNull()
    expect(checkArgValue(spec('flag'), 3)).toMatch(/takes no value/)
    expect(checkArgValue(spec('string'), 'cases/plume.jsonc')).toBeNull()
    expect(checkArgValue(spec('string'), '')).toMatch(/expects a string/)
  })
})

describe('arrived binaries', () => {
  it('ofgpu-regions and ofgpu-sample are offered, not pending', () => {
    const regions = getBinary('ofgpu-regions')
    expect(regions?.pending).not.toBe(true)
    expect(regions?.flags.map((f) => f.name)).toEqual(['-fluid'])
    expect(getBinary('ofgpu-cht')?.writes.formats).toEqual(['vtu'])
    const sample = getBinary('ofgpu-sample')
    // column/wall's two flags, then `volume`'s (VIO-06, SPEC-LIT §117.11)
    expect(sample?.flags.map((f) => f.name)).toEqual(['-at', '-mean', '-vdb', '-nvdb', '-usda', '-lattice', '-fields', '-precision', '-freestream', '-out', '-stem', '-isaac'])
    expect(sample?.gpu).toBe(false)
    expect(sample?.positionals.map((p) => p.name)).toEqual(['command', 'case', 'time', 'axisOrPatch', 'c1OrAxis', 'c2'])
  })
})

describe('ofgpu-datacentre writes what the driver writes', () => {
  it('claims the fields of its last state, a CSV and one JSON document', () => {
    const dc = getBinary('ofgpu-datacentre')!
    // Since DC-01 it leaves its mesh and last state (SPEC-LIT §55.9).
    expect(dc.writes).toEqual({ formats: ['foam'], restart: false, csv: true, json: true })
    expect(dc.flags.map((f) => f.name)).toEqual(['-json', '-run-id', '-csv', '-write', '-noWrite', '-schema', '-permissive'])
  })
})

describe('run options (PAR-17)', () => {
  it('every run option group names flags its own binary has, and ofgpu-par groups ranks / transport', () => {
    for (const b of BINARIES) for (const g of b.runOptions ?? []) for (const f of g.flags) expect(b.flags.some((x) => x.name === f), `${b.name} ${g.key} ${f}`).toBe(true)
    const par = getBinary('ofgpu-par')!
    expect(par.pending).toBeUndefined()
    expect(par.runOptions).toEqual([{ key: 'ranksTransport', flags: ['-np', '-comm'] }])
    // threads only: PAR-06 (MPI) is deferred, so mpi is never offered
    expect(par.flags.find((f) => f.name === '-comm')?.values).toEqual(['threads'])
    expect(checkArgValue(par.flags.find((f) => f.name === '-comm')!, 'mpi')).toMatch(/must be one of threads/)
  })
})

describe('ofgpu-compressible (CMP-29)', () => {
  it('is offered with the flags of its usage(), reads both case formats and builds laminar and Spalart-Allmaras', () => {
    const c = getBinary('ofgpu-compressible')!
    expect(c.pending).toBeUndefined()
    expect([c.source, c.kind, c.usageKind, c.residualStyle, c.gpu, c.compressible]).toEqual(['src/bin/compressible.rs', 'solver', 'usageFn', 'compressible', true, true])
    expect(c.flags.map((f) => f.name)).toEqual(['-iters', '-reportEvery', '-output', '-writeInterval', '-writeEvery', '-noWrite', '-permissive', '-monitor'])
    expect(c.accepts).toEqual(['jsonc', 'foamDir'])
    expect(c.builds).toEqual(['laminar', 'SpalartAllmaras'])
    expect(c.writes).toEqual({ formats: ['foam', 'vtu', 'nvdb', 'vdb', 'usda'], restart: false, csv: false })
  })

  it('driversFor routes a case that states a gas to it alone, and no other case to it', () => {
    expect(driversFor(null, 'jsonc', true)).toEqual(['ofgpu-compressible'])
    expect(driversFor('laminar', 'jsonc', true)).toEqual(['ofgpu-compressible'])
    expect(driversFor('kEpsilon', 'jsonc', true)).toEqual([])
    expect(driversFor('laminar', 'jsonc', false)).not.toContain('ofgpu-compressible')
    expect(driversFor('laminar', 'jsonc', false)).toContain('ofgpu-lowmach')
    expect(driversFor('kEpsilon', 'jsonc')).toEqual(driversFor('kEpsilon', 'jsonc', false))
    expect(driversFor(null, 'jsonc')).toContain('ofgpu-compressible')
  })

  it('statesCompressible reads physics.compressible as an object', () => {
    expect(statesCompressible({ physics: { compressible: { gamma: 1.4 } } })).toBe(true)
    for (const v of [{ physics: {} }, { physics: { compressible: null } }, { physics: { compressible: [] } }, { physics: null }, null, 'x', {}]) expect(statesCompressible(v)).toBe(false)
  })
})

describe('ofgpu-ultrafast and its verify run (GUI-02)', () => {
  it('two entries of one program, single precision only, each with a folder of its own', () => {
    const [run, verify] = [getBinary('ofgpu-ultrafast')!, getBinary('ofgpu-ultrafast-verify')!]
    expect([run.kind, run.accepts, run.onlyPrecision, run.outputSuffix, run.root]).toEqual(['solver', ['jsonc'], 'single', '_ultrafast', 'ultrafast-mode'])
    expect([verify.kind, verify.program, verify.subcommand, verify.outputSuffix, verify.root]).toEqual(['analysis', 'ofgpu-ultrafast', 'verify', '_verify', 'ultrafast-mode'])
    expect(jsonCaseOutputDir('cases/a.jsonc', run.outputSuffix)).toBe('cases/a_ultrafast')
    expect(jsonCaseOutputDir('cases/a.jsonc')).toBe('cases/a_jsonc')
  })

  it('-cells is one string of three whole numbers, handed on as three words', () => {
    const cells = getBinary('ofgpu-ultrafast')!.flags.find((f) => f.name === '-cells')!
    expect(checkArgValue(cells, '50 40 1')).toBeNull()
    expect(argWords(cells, ' 50  40 1 ')).toEqual(['50', '40', '1'])
    for (const v of ['50 40', '50 40 1 1', '50x40x1', '50 40 1.5', '', 50, null, true]) expect(checkArgValue(cells, v), String(v)).toMatch(/-cells expects 3 numbers/)
    expect(argWords(undefined, 'a b')).toEqual(['a b'])
  })

  it('-with names the program, never a path', () => {
    const w = getBinary('ofgpu-ultrafast-verify')!.flags.find((f) => f.name === '-with')!
    expect(w.program).toBe(true)
    expect(checkArgValue(w, 'ofgpu-vof')).toBeNull()
    expect(checkArgValue(w, 'C:/tools/other.exe')).toMatch(/must be one of ofgpu-vof/)
  })
})

describe('driversFor and the blocks a case holds (GUI-02)', () => {
  it('a vof, regions or room block picks its own drivers, and a case without one is offered none of them', () => {
    expect(driversFor('laminar', 'jsonc', false, ['mesh', 'vof'])).toEqual(['ofgpu-vof', 'ofgpu-ultrafast'])
    expect(driversFor(null, 'jsonc', false, ['vof'])).toEqual(['ofgpu-vof', 'ofgpu-ultrafast'])
    expect(driversFor('kOmegaSST', 'jsonc', false, ['vof'])).toEqual(['ofgpu-vof'])
    expect(driversFor(null, 'jsonc', false, ['regions'])).toEqual(['ofgpu-cht'])
    expect(driversFor(null, 'jsonc', false, ['room'])).toEqual(['ofgpu-datacentre'])
    expect(driversFor('laminar', 'jsonc', false, ['mesh', 'physics'])).toEqual(['ofgpu-k-epsilon', 'ofgpu-lowmach'])
    expect(driversFor('kEpsilon', 'jsonc', false, [])).toEqual(['ofgpu-k-epsilon', 'ofgpu-lowmach'])
  })

  it('kOmegaSST runs in ofgpu-compressible beside a dust block alone', () => {
    expect(driversFor('kOmegaSST', 'jsonc', true, ['physics'])).toEqual([])
    expect(driversFor('kOmegaSST', 'jsonc', true, ['physics', 'dust'])).toEqual(['ofgpu-compressible'])
  })

  it('takes every spelling the solver takes', () => {
    expect(getModel('KOmegaSST')?.name).toBe('kOmegaSST')
    expect(getModel('SpalartAllmarras')?.name).toBe('SpalartAllmaras')
    expect(driversFor('KOmegaSST', 'foamDir', false)).toEqual(driversFor('kOmegaSST', 'foamDir', false))
    expect(getModel('SSTDES')).toBeUndefined()
  })

  it('statedBlocks lists the keys that hold something', () => {
    expect(statedBlocks({ name: 'a', vof: {}, dust: null })).toEqual(['name', 'vof'])
    for (const v of [null, 'x', 3, []]) expect(statedBlocks(v)).toEqual([])
  })
})

describe('where the 3-D view opens a run (GUI-24)', () => {
  const run = (over: Partial<Parameters<typeof runResultPath>[0]>) => runResultPath({ written: [], outputRoot: 'cases/tank_jsonc', casePath: 'cases/tank.jsonc', ...over })
  it('is the folder of its times and not the first of them, for a time folder opened by name shows its own time', () => {
    expect(run({ written: ['cases/tank_jsonc/0.5', 'cases/tank_jsonc/1'] })).toBe('cases/tank_jsonc')
    expect(run({ written: ['cases\\tank_jsonc\\1e-05'] })).toBe('cases/tank_jsonc')
  })
  it('is what the run wrote where that is no time of its folder, and its folder or case where it wrote nothing', () => {
    expect(run({ written: ['cases/tank_ultrafast/tank.pvd'] })).toBe('cases/tank_ultrafast/tank.pvd')
    // A case folder called by a number is no time of the folder it lies in.
    expect(run({ written: ['cases/100'], outputRoot: 'cases/100', casePath: 'cases/100' })).toBe('cases/100')
    expect(run({ written: ['elsewhere/5'] })).toBe('elsewhere/5')
    expect([run({}), run({ outputRoot: null }), run({ outputRoot: null, casePath: null })]).toEqual(['cases/tank_jsonc', 'cases/tank.jsonc', null])
  })
})
