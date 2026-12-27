// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-08: the loads on the tank and the pressure points in the form, in a case and in what a run gave.
import { describe, expect, it } from 'vitest'
import { newTankCase, newTankForm, readTankForm, tankEdits, tankNotes, tankPeriods, tankSummary, withTankShape, type TankForm } from './tank'
import { tankOwnKey } from './tankOwn'
import { newTankPoint, tankColumnNames, tankColumnPlaces, tankForceBalance, tankHit, tankHitTime, tankSureTime, tankPeaks, tankPointNear, tankPointOn, tankPointPlace, tankWallNames, tankWallPlaces, type TankHitRule, withoutLoads, withTankHoles } from './tankLoads'

const parse = (text: string) => JSON.parse(text.split('\n').filter((l) => !/^\s*\/\//.test(l)).join('\n')) as Record<string, any>
const read = (json: unknown): TankForm => {
  const r = readTankForm(json)
  if (!r.ok) throw new Error(r.reason)
  return r.form
}
const codes = (f: TankForm) => tankNotes(f).map((n) => `${n.level} ${n.code}`)
const sphere = (): TankForm => withTankShape({ ...newTankForm(), top: 'closed' }, { shape: 'sphere', radius: 0.5 })
const plate = (c: Partial<TankForm['baffles'][number]> = {}): TankForm['baffles'][number] => ({ normal: 'along', at: 0, min: null, max: null, holes: [], ...c })

describe('the form and the case', () => {
  it('a new tank asks for the loads; a case without them is not given any', () => {
    expect(newTankForm().loads).toEqual({ about: null, patches: null })
    const json = parse(newTankCase(newTankForm()))
    expect(json.vof.loads).toEqual({})
    expect(read(json)).toMatchObject({ loads: { about: null, patches: null }, points: [] })
    const old = withoutLoads(json)
    expect(read(old)).toMatchObject({ loads: null, points: [] })
    expect(tankEdits(old, read(old))).toEqual([])
    expect(tankEdits(old, { ...read(old), endTime: 3 }).map((e) => e.path.join('.'))).toEqual(['run.endTime'])
  })

  it('places go by the ship in the form and by the block in the file, and back, whichever axis is up', () => {
    for (const flat of [false, true]) {
      const f: TankForm = { ...withTankShape(newTankForm(), { flat, ...(flat ? { size: [0.02, 1, 1] as [number, number, number] } : {}) }), motion: null }
      const g = { ...f, loads: { about: [0, 0.1, 0.2] as [number, number, number], patches: ['floor'] }, points: [{ name: 'a', at: [0, -0.5, 0.3] as [number, number, number] }] }
      const json = parse(newTankCase(g))
      expect(json.vof.pressurePoints[0].position).toEqual(flat ? [0, 0.3, 0.01] : [1, 0, 0.3])
      expect(read(json)).toMatchObject({ loads: g.loads, points: g.points })
      expect(tankEdits(json, { ...read(json), points: [{ name: 'a', at: [0, 0.5, 0.3] }] })).toEqual([{ path: ['vof', 'pressurePoints', 0, 'position'], value: flat ? [1, 0.3, 0.01] : [1, 1, 0.3] }])
      expect(tankEdits(json, { ...read(json), loads: null, points: [] }).map((e) => [e.path.join('.'), e.value])).toEqual([['vof.loads', undefined], ['vof.pressurePoints', undefined]])
    }
  })

  it('a case with a list of walls keeps it, but for a wall that is gone', () => {
    const json = parse(newTankCase({ ...newTankForm(), baffles: [plate({ holes: [{ centre: [0, 0, 0.2], radius: 0.1 }] })] }))
    json.vof.loads = { patches: ['floor', 'baffle0'] }
    const f = read(json)
    expect(tankEdits(json, f)).toEqual([])
    expect(tankEdits(json, { ...f, baffles: [] })).toContainEqual({ path: ['vof', 'loads', 'patches'], value: ['floor'] })
    json.vof.loads = { patches: 'floor' }
    expect(readTankForm(json)).toMatchObject({ ok: false, code: 'loads' })
  })

  it('the walls and the columns have the names of the program', () => {
    const json = parse(newTankCase({ ...newTankForm(), baffles: [plate()] }))
    expect(tankWallNames(json)).toEqual(['foreWall', 'aftWall', 'portWall', 'starboardWall', 'floor', 'baffle0'])
    expect(tankWallNames(parse(newTankCase(sphere())))).toEqual(['tank'])
    expect(tankColumnNames(['a b', 'a_b', '벽-1'])).toEqual(['a_b', 'a_b_1', '벽_1'])
    expect([...tankColumnPlaces(json, [0, 1, 2])].map(([k, v]) => `${k} ${v.place} ${v.plate}`)).toEqual(['foreWall fore null', 'aftWall aft null', 'portWall port null', 'starboardWall starboard null', 'floor floor null', 'baffle0 plate 1'])
    // The same name on two sides is neither.
    json.mesh.boundaries.xmax = 'foreWall'
    expect(tankColumnPlaces(json, [0, 1, 2]).get('foreWall')).toEqual({ place: null, plate: null })
  })
})

describe('a point by its wall', () => {
  it('lies on that wall in every shape, is found on it again, and stays on it when the tank grows', () => {
    const shapes: TankForm[] = [newTankForm(), sphere(), withTankShape({ ...newTankForm(), top: 'closed' }, { shape: 'cylinder', axis: 'along', radius: 0.5, length: 1, headDepth: 0.25 }), withTankShape({ ...newTankForm(), top: 'closed' }, { shape: 'cylinder', axis: 'up', radius: 0.5, length: 1, headDepth: 0.5 })]
    for (const f of shapes) {
      for (const w of tankWallPlaces(f)) {
        const at = tankPointOn(f, w, 0.3)
        expect([f.shape, w, tankPointNear(f, at).distance < 1e-5, tankPointPlace(f, at)]).toEqual([f.shape, w, true, w])
      }
      const g = withTankShape({ ...f, points: [{ name: 'a', at: tankPointOn(f, 'port', 0.3) }] }, f.shape === 'box' ? { size: [2, 3, 1] } : { radius: 0.8 })
      expect([tankPointPlace(g, g.points[0].at), codes(g).some((c) => c.endsWith('pointFar'))]).toEqual(['port', false])
    }
    expect(tankWallPlaces(newTankForm())).not.toContain('top')
    expect(tankPointOn(newTankForm(), 'starboard', 0.3, [0.4, 0, 0])).toEqual([0.4, 0.5, 0.3])
  })

  it('a plate has two sides, a quarter of a cell off the face the program puts it on', () => {
    const f = { ...newTankForm(), baffles: [plate({ at: 0.007, max: [1, 0.5, 0.6] })] }
    expect(tankPointOn(f, 'plate0-', 0.3)[0]).toBeCloseTo(-0.00625, 12)
    expect(tankPointOn(f, 'plate0+', 0.3)[0]).toBeCloseTo(0.00625, 12)
    expect(tankPointNear(f, [0, 0, 0.3]).is).toBe('near')
    // Over its edge, and in a hole of it, there is no plate.
    expect(tankPointNear(f, [0, 0, 0.8]).is).toBe('far')
    expect(tankPointNear({ ...f, baffles: [plate({ holes: [{ centre: [0, 0, 0.3], radius: 0.2 }] })] }, [0, 0, 0.3]).is).toBe('far')
  })

  it('a point off the walls and a wrong name stop the save, in both languages', () => {
    const f = { ...newTankForm(), points: [{ name: 'a', at: [0, 0, 0.5] as [number, number, number] }] }
    const n = tankNotes(f).find((x) => x.code === 'pointFar')!
    expect([n.level, n.ko, n.en]).toEqual(['error', expect.stringMatching(/0\.5 m 떨어져.*벽을 골라/), expect.stringMatching(/0\.5 m from the nearest wall, more than a cell \(0\.025 m\)/)])
    expect(codes({ ...f, points: [{ name: 'a b', at: [0, 0.5, 0.5] }] })).toContain('error pointName')
    expect(codes({ ...f, points: [{ name: 'a', at: [0, 0.5, 0.5] }, { name: 'a', at: [0, 0.5, 0.4] }] })).toContain('error pointTwice')
    // The open top is no wall.
    expect(codes({ ...f, points: [{ name: 'a', at: [0, 0, 1] }] })).toContain('error pointFar')
    expect(codes({ ...f, top: 'closed', points: [{ name: 'a', at: [0, 0, 1] }] })).not.toContain('error pointFar')
    const two = { ...newTankForm(), points: [newTankPoint(newTankForm())] }
    expect([newTankPoint(two).name, codes(two).filter((c) => c.startsWith('error')), (tankSummary(two).loads as { momentsAbout_m: number[] }).momentsAbout_m]).toEqual(['P2', [], [0, 0, 0]])
  })
})

describe('rooms', () => {
  it('a plate that shuts a room is an error with the pressure held too; an open top above it, or the hole that is offered, is none', () => {
    const open = newTankForm()
    const shut = { ...open, top: 'closed' as const }
    const has = (f: TankForm) => codes(f).filter((c) => c.endsWith('plateDivides'))
    expect(has({ ...shut, baffles: [plate()] })).toEqual(['error plateDivides'])
    expect(has({ ...open, baffles: [plate(), plate({ normal: 'across' })] })).toEqual([])
    expect(has({ ...open, baffles: [plate({ normal: 'up', at: 0.5 })] })).toEqual(['error plateDivides'])
    expect(has({ ...sphere(), baffles: [plate()] })).toEqual(['error plateDivides'])
    expect(has({ ...sphere(), top: 'open', baffles: [plate()] })).toEqual(['warning plateDivides'])
    const holed = withTankHoles({ ...shut, baffles: [plate(), plate({ normal: 'up', at: 0.6 }), plate({ max: [1, 1, 0.4] })] })
    expect([has(holed), holed.baffles.map((b) => b.holes.length)]).toEqual([[], [1, 1, 0]])
  })
})

describe('what a run gave', () => {
  const one = Array.from({ length: 3000 }, (_, i) => i)
  const t = one.map((i) => i / 100)
  const dt = one.map(() => 0.01)
  const calm = { short: 0.05, broke: () => false }

  it('peaks, their highest tenth and the impulse are those of the program; a short one is a hit, a long one is none', () => {
    const p = one.map((i) => 100 + 50 * Math.sin((2 * Math.PI * i) / 100))
    const smooth = tankPeaks(t, dt, p, calm)!
    expect([smooth.peaks, smooth.steps, smooth.impact]).toEqual([30, 59, null])
    expect(smooth.tenth).toBeCloseTo(150, 6)
    p[1000] = 900
    p[1001] = 700
    const hit = tankPeaks(t, dt, p, calm)!
    expect(hit).toMatchObject({ largest: { value: 900, t: 10 }, steps: 2, impact: 'steps' })
    expect([hit.lasts, hit.tenth]).toEqual([expect.closeTo(0.02, 9), expect.closeTo((900 + 150 + 150) / 3, 6)])
    // Above the mean from the hit to the end of that swell.
    expect(hit.impulse).toBeGreaterThan(0.01 * (900 + 700 + 40 * 100))
    expect(hit.impulseLasts).toBeLessThan(0.6)
    const seen: number[][] = []
    expect(tankPeaks(t, dt, one.map((i) => 100 + i / 100), { short: 0.05, broke: (a, b) => { seen.push([a, b]); return true } })!.impact).toBe('broke')
    expect(seen).toEqual([[0, expect.closeTo(29.99, 6)]])
    expect([tankPeaks([], [], [], calm), tankPeaks([0, 1], [1, 1], [0, 0], calm)!.impact]).toEqual([null, null])
  })

  it('GUI-08b: a hit is told by its time beside the sway, whatever the step, the weight under it and the end of the run', () => {
    const swell = (k: number, under: number) => Array.from({ length: 6000 }, (_, i) => under + 50 * Math.sin((2 * Math.PI * i * k) / 1.2))
    const at = Array.from({ length: 6000 }, (_, i) => i * 1e-3)
    const rule: TankHitRule = { short: 0.12, broke: () => false }
    const of = (p: number[], r = rule, n = p.length) => [tankHit(at, null, p, n, r), tankHit(at, at.map(() => 1e-3), p, n, r)]
    // 12 steps of 1 ms: too many for the step rule, and no breakingLoss.
    for (const under of [100, 8000]) {
      const hit = swell(1e-3, under)
      expect(of(hit)).toEqual([null, null])
      for (let i = 0; i < 12; i++) hit[3300 + i] = 1.5 * under + 100
      expect([under, ...of(hit)]).toEqual([under, 'short', 'short'])
      expect(of(hit, { ...rule, short: null })).toEqual(['noPeriod', 'noPeriod'])
      // Shorter than a tenth of the shaking's period it may be the swell of a faster liquid (C415).
      expect(of(hit, { ...rule, short: null, sure: 0.12 })).toEqual(['noPeriod', 'noPeriod'])
    }
    // A hit in the last rows of a young table is one still.
    const young = swell(1e-3, 100)
    for (let i = 180; i < 200; i++) young[i] = 400
    expect(of(young, rule, 200)).toEqual(['short', 'short'])
    // Wherever a gentle run stands, its last rows are no hit; nor are the last digits of a still tank, without a period too.
    for (let n = 30; n <= 6000; n += 7) expect([n, ...of(swell(1e-3, 100), rule, n)]).toEqual([n, null, null])
    expect(of(at.map((_, i) => 8000 + (i % 7) * 1e-4), { ...rule, short: null })).toEqual([null, null])
  })

  it('GUI-10: without the liquid’s own period a peak longer than a tenth of the shaking’s is no hit, and a shorter one stays unknown (C415)', () => {
    const at = Array.from({ length: 6000 }, (_, i) => i * 1e-3)
    const swell = at.map((t) => 100 + 50 * Math.sin((2 * Math.PI * t) / 1.2))
    const rule: TankHitRule = { short: null, broke: () => false }
    expect(tankHit(at, null, swell, 6000, rule)).toBe('noPeriod')
    expect(tankHit(at, null, swell, 6000, { ...rule, sure: 0.12 })).toBeNull()
    expect(tankHit(at, null, swell, 6000, { ...rule, sure: 1 })).toBe('noPeriod')
    const motion = (m: unknown) => tankSureTime({ vof: { motion: m } })
    expect(motion({ rotation: { x: [{ amplitude: 3, period: 2 }, { amplitude: 0, period: 0.1 }] }, translation: { z: [{ amplitude: 0.1, period: 5 }] } })).toBeCloseTo(0.2, 12)
    expect([motion({ table: 'a.csv' }), motion({ spectrum: { Tp: 9 } }), motion(undefined), tankSureTime(null)]).toEqual([null, null, null, null])
  })

  it('GUI-08b: the time is a tenth of the shortest period at work, of the liquid the way it is driven and of the shaking', () => {
    const f = newTankForm()
    const own = tankPeriods(f)
    const moves = f.motion!.moves
    expect(tankHitTime(f)).toBeCloseTo(0.1 * own.across!, 12)
    expect(tankHitTime({ ...f, motion: { ...f.motion!, moves: { ...moves, roll: [{ amplitude: 3, period: 0.5, phase: 0 }] } } })).toBeCloseTo(0.05, 12)
    expect(tankHitTime({ ...f, motion: { ...f.motion!, moves: { ...moves, roll: [], pitch: [{ amplitude: 3, period: 9, phase: 0 }] } } })).toBeCloseTo(0.1 * own.along!, 12)
    // From a file, or still: either way of the liquid's own.
    expect(tankHitTime({ ...f, motion: { ...f.motion!, table: 'a.csv', moves: { ...moves, roll: [] } } })).toBeCloseTo(0.1 * own.across!, 12)
    expect(tankHitTime({ ...f, motion: null })).toBeCloseTo(0.1 * own.across!, 12)
    expect([tankHitTime({ ...f, level: null }), tankHitTime({ ...f, level: null, motion: null })]).toEqual([0.2, null])
  })

  it('GUI-20 C587: with plates the time follows the period that the program gave with them, and the bare one until it has', () => {
    const f = { ...newTankForm(), baffles: [{ normal: 'across' as const, at: 0, min: null, max: null, holes: [{ centre: [0, 0, 0.3] as [number, number, number], radius: 0.1 }] }] }
    const bare = tankPeriods(f)
    const own = { key: tankOwnKey(f), along: bare.along, across: 3 * bare.across!, longest: 3 * bare.across!, plain: [] }
    // Rolled at 1 s or more, so that the own period or the roll decides, whichever is shorter.
    const slow = { ...f, motion: { ...f.motion!, moves: { ...f.motion!.moves, roll: [{ amplitude: 3, period: 90, phase: 0 }] } } }
    expect(tankHitTime(slow, own)).toBeCloseTo(0.3 * bare.across!, 12)
    expect(tankHitTime(slow)).toBeCloseTo(0.1 * bare.across!, 12)
    expect(tankHitTime({ ...slow, level: 0.3 }, own)).toBeCloseTo(0.1 * tankPeriods({ ...slow, level: 0.3 }).across!, 12)
  })

  it('the line on how the forces add up is read with a period and without', () => {
    const tail = "over the run; the walls' force against the fluid's weight, the frame's forces and the change of its momentum"
    expect(tankForceBalance(['x', `forceBalance: 6.55e-3 at most over a natural period of 1.4021 s, the one that ends at 2.8043 s; 1.20e-3 ${tail}`])).toEqual({ worst: 6.55e-3, window: 1.4021, at: 2.8043, run: 1.2e-3, by: 'program' })
    expect(tankForceBalance([`forceBalance: 1.20e-3 ${tail}`])).toEqual({ worst: null, window: null, at: null, run: 1.2e-3, by: 'program' })
    expect(tankForceBalance(['loads: largest'])).toBeNull()
  })
})
