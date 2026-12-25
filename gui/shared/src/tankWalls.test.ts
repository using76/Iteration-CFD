// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-06: walls with an outside, a heat and a layer of their own, from the case to the form and back.
import { describe, expect, it } from 'vitest'
import { newTankCase, newTankForm, readTankForm, tankAccurateBar, tankEdits, tankNotes, tankSummary, withTankClosed, withTankEvaporation, type TankForm, type TankWall } from './tank'
import { tankWallFaults, tankWallHeat, tankWallKeys, tankWallLimits, wallCapacityOf, wallUOf, withPlainWalls, withTankWall, withWallOwn } from './tankWalls'

type Doc = { patches: Array<{ kind: string; T?: Record<string, unknown> }>; physics: { fluid: Record<string, unknown> }; vof: Record<string, unknown> & { tank?: { T?: unknown } } }
/** newTankCase writes comments of its own; none stands within a string. */
const parse = (text: string): Doc => JSON.parse(text.replace(/^\s*\/\/.*$/gm, ''))
const hot = (over: Partial<TankForm> = {}): TankForm => ({ ...withTankEvaporation(newTankForm(), true), ...over })
const read = (json: unknown): TankForm => {
  const r = readTankForm(json)
  if (!r.ok) throw new Error(JSON.stringify(r))
  return r.form
}
const codes = (f: TankForm) => tankNotes(f).map((n) => n.code).filter((c) => /^wall/.test(c))

const WALLS: Array<[TankWall, Record<string, unknown>]> = [
  [{ kind: 'outside', h: 0.05, TInf: 300 }, { type: 'externalConvection', h: 0.05, TInf: 300 }],
  [{ kind: 'outside', h: 0, TInf: 300, layer: 'none', own: { capacity: 2000, start: 90 } }, { type: 'externalConvection', h: 0, TInf: 300, wall: { rhoCpDelta: 2000, TStart: 90 }, layer: 'none' }],
  [{ kind: 'insulated', own: { capacity: 500, start: null } }, { type: 'zeroGradient', wall: { rhoCpDelta: 500 } }],
  [{ kind: 'flux', q: 12, own: { capacity: 500, start: null }, layer: 'age' }, { type: 'fixedFluxTemperature', q: 12, wall: { rhoCpDelta: 500 }, layer: 'age' }],
  [{ kind: 'temperature', T: 80, layer: 'age' }, { type: 'fixedValue', value: 80, layer: 'age' }],
  [{ kind: 'temperature', T: 80 }, { type: 'fixedValue', value: 80 }],
]

describe('the wall of the form', () => {
  it('writes the keys of the program and reads them back, and an untouched case is not edited', () => {
    for (const [wall, T] of WALLS) {
      const doc = parse(newTankCase(hot({ wall })))
      expect(doc.patches.filter((p) => p.kind === 'wall').map((p) => p.T)).toEqual(expect.arrayContaining([T]))
      expect(read(doc).wall).toEqual(wall)
      expect(tankEdits(doc, read(doc))).toEqual([])
    }
  })

  it('leaves what it cannot hold as it is written, and still knows that ofgpu-vof cannot run it', () => {
    for (const T of [{ type: 'externalConvection', h: 1 }, { type: 'zeroGradient', layer: null }, { type: 'zeroGradient', wall: { rhoCpDelta: 5, more: 1 } }, { type: 'fixedValue', value: 80, wall: { rhoCpDelta: 5 } }]) {
      const doc = parse(newTankCase(hot()))
      for (const p of doc.patches) if (p.kind === 'wall') p.T = T
      const f = read(doc)
      expect(f.wall, JSON.stringify(T)).toEqual({ kind: 'asWritten', fastOnly: true })
      expect(tankAccurateBar(f)).toBe('walls')
      expect(tankEdits(doc, f)).toEqual([])
    }
  })

  it('a wall newly held at a temperature takes the layer by its history; a case without it keeps the cells', () => {
    expect(withTankWall(hot(), 'temperature').wall).toMatchObject({ kind: 'temperature', layer: 'age' })
    const old = hot({ wall: { kind: 'temperature', T: 78 } })
    expect(withTankWall(old, 'temperature')).toBe(old)
    expect(tankAccurateBar(old)).toBeNull()
  })

  it("keeps the wall's own heat over a change of kind, and drops a layer that would have no use", () => {
    const w = withWallOwn({ kind: 'flux', q: 5 }, { capacity: 10, start: null })
    expect(withTankWall(hot({ wall: w }), 'outside').wall).toMatchObject({ kind: 'outside', own: { capacity: 10 } })
    expect(withTankWall(hot({ wall: w }), 'temperature').wall).not.toHaveProperty('own')
    expect(withWallOwn({ ...w, layer: 'age' } as TankWall, null)).toEqual({ kind: 'flux', q: 5 })
  })

  it('works out the coefficient and the heat of the wall from what a data sheet gives', () => {
    expect(wallUOf(0.03, 300)).toBe(0.1)
    expect(wallCapacityOf(7900, 500, 10)).toBe(39500)
    expect([wallUOf(0.03, null), wallUOf(0.03, 0), wallCapacityOf(1, 2, null)]).toEqual([null, null, null])
  })

  it('such walls are for the fast program alone, in the summary and at the head of a new case; without evaporation they are nothing', () => {
    const f = hot({ wall: WALLS[0][0] })
    expect([tankAccurateBar(f), tankSummary(f).onlyFastSolver]).toEqual(['walls', 'walls'])
    expect(newTankCase(f)).toContain('-fine')
    expect(tankAccurateBar({ ...f, evaporation: null })).toBeNull()
  })
})

describe('the warnings of the walls', () => {
  const T = hot().evaporation!.boilingT
  // The liquid at boiling: what boils is then the wall's doing alone.
  const at = (wall: TankWall, over: Partial<TankForm> = {}) => hot({ wall, motion: null, endTime: 10, evaporation: { ...hot().evaporation!, liquidT: T }, ...over })
  it('boiling: from a wall whose curve passes more than the layer, not below, and never with an insulated wall', () => {
    expect(codes(at({ kind: 'temperature', T: T + 5, layer: 'age' }))).toContain('wallBoils')
    expect(codes(at({ kind: 'temperature', T: T + 0.2, layer: 'age' }))).not.toContain('wallBoils')
    expect(codes(at({ kind: 'insulated' }))).toEqual([])
    expect(codes(at({ kind: 'outside', h: 0.05, TInf: 300 }))).not.toContain('wallBoils')
    expect(codes(at({ kind: 'outside', h: 500, TInf: 300 }))).toContain('wallBoils')
    expect(codes(at({ kind: 'insulated', own: { capacity: 2000, start: 200 } }))).toContain('wallBoils')
  })
  it('liquid that rises along the wall: 17 s for 1 m and 1 K as THEORY 16.5 has it, and only for a run that long', () => {
    const f = at({ kind: 'temperature', T: T + 1, layer: 'age' }, { size: [2, 2, 2], level: 1, endTime: 60 })
    expect(tankWallLimits(f).thins).toBeCloseTo(16.6, 0)
    expect(codes(f)).toContain('wallThins')
    expect(codes({ ...f, endTime: 10 })).not.toContain('wallThins')
  })
  it('the dry wall: where the resting gas cannot carry what comes from outside', () => {
    expect(codes(at({ kind: 'outside', h: 5, TInf: 300 }))).toContain('wallDry')
    expect(codes(at({ kind: 'outside', h: 1e-4, TInf: 300 }))).not.toContain('wallDry')
  })
})

describe('a plate in a closed tank', () => {
  it('is told of where it divides the tank in two, and not with a hole', () => {
    const plate = { normal: 'across' as const, at: 0, min: null, max: null, holes: [] }
    const f = { ...withTankClosed(newTankForm(), true), baffles: [plate] }
    const said = (g: TankForm) => tankNotes(g).some((n) => n.code === 'plateDivides')
    expect([said(f), said({ ...f, closed: null }), said({ ...f, baffles: [] }), said({ ...f, baffles: [{ ...plate, holes: [{ round: { centre: [0, 0, 0.2], radius: 0.1 } }] as never }] })]).toEqual([true, true, false, false])
  })
})

describe('a case with such walls', () => {
  it('names their places, and gives the schema a case without them', () => {
    const doc = parse(newTankCase(hot({ wall: WALLS[1][0] })))
    doc.vof.tank = { T: { type: 'fixedValue', value: 3, layer: 'age' } }
    const keys = tankWallKeys(doc)
    expect(keys.at(-1)).toBe('/vof/tank/T')
    expect(tankWallFaults(doc)).toEqual([])
    expect(tankWallKeys(withPlainWalls(doc))).toEqual([])
    expect(doc.patches.some((p) => p.T?.type === 'externalConvection')).toBe(true)
  })
})

describe('the heat of the walls', () => {
  it('adds up: into the fluid = from outside + given up by the walls', () => {
    const h = { columns: ['t', 'wallHeat', 'wallHeat_x0', 'wallStored'], rows: [[0, 0, 0, 0], [1, 10, 4, -6], [3, 20, 8, -30]] }
    expect(tankWallHeat(h)).toEqual({ intoFluid: 50, stored: -30, outside: 20, mean: 50 / 3, byWall: { x0: 20 / 3 } })
    expect(tankWallHeat({ columns: ['t'], rows: [[0], [1]] })).toBeNull()
  })
})

describe('a case that says nothing of the layer under the surface', () => {
  it('has it by its age where the fast program alone runs the tank, and says so in the file once both can', () => {
    const doc = parse(newTankCase(hot({ wall: { kind: 'outside', h: 0.05, TInf: 300 } })))
    delete (doc.vof.phaseChange as Record<string, unknown>).layer
    const f = read(doc)
    expect(f.evaporation!.layer).toBe('age')
    expect(tankNotes(f).map((n) => n.code)).not.toContain('layer')
    expect(tankEdits(doc, f)).toEqual([])
    expect(tankEdits(doc, { ...f, wall: { kind: 'insulated' } }).find((e) => e.path.join('.') === 'vof.phaseChange.layer')?.value).toBe('age')
    const both = structuredClone(doc)
    for (const p of both.patches) if (p.kind === 'wall') p.T = { type: 'zeroGradient' }
    expect(read(both).evaporation!.layer).toBe('none')
  })
})

describe('the viscosity of physics.fluid', () => {
  const withNu = (nu: number) => {
    const doc = parse(newTankCase(hot()))
    doc.physics.fluid.nu = nu
    return doc
  }
  it('stays as the user rounded it while the liquid still agrees with it, and follows a liquid that does not', () => {
    const f = hot()
    const v = f.liquid.mu / f.liquid.rho
    const changed = (doc: Doc, by: number) => {
      const g = read(doc)
      return tankEdits(doc, { ...g, liquid: { ...g.liquid, mu: g.liquid.mu * by } }).map((e) => e.path.join('.'))
    }
    const rounded = withNu(Number(v.toPrecision(2)))
    expect(changed(rounded, 1 + 1e-6)).toEqual(['vof.phases.0.mu'])
    expect(changed(rounded, 1.3)).toEqual(['physics.fluid.nu', 'vof.phases.0.mu'])
    for (const digits of [2, 3, 4]) {
      const doc = withNu(Number(v.toPrecision(digits)))
      expect(tankEdits(doc, read(doc)), `${digits} digits`).toEqual([])
    }
  })
})
