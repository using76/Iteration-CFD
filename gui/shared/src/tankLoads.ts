// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// What the liquid does to the tank (GUI-08): vof.loads and vof.pressurePoints, which ofgpu-ultrafast alone reads. Its
// refusals are those of `read_loads` (ultrafast-mode/src/case.rs), and the distance of a point from the walls is that of
// `point` (ultrafast-mode/src/loads.rs). What a run gives is in tankLoads.csv and tankPressures.csv; the words that go
// with a peak are those of ultrafast-mode/THEORY.md 18.3.
import { caseSides, TANK_MOVE_DRIVES, TANK_MOVES, tankCellSize, tankExtent, tankHalfAlong, tidy, type TankForm } from './tank'
import type { TankGasFault } from './tankGas'
import { tankOwnPeriods, type TankOwn } from './tankOwn'
import { isNum, isObj, kindWords, obj, UNKNOWN_KEY, type Json } from './tankJson'

type Vec3 = [number, number, number]
const KEYS = ['loads', 'pressurePoints'] as const
/** ofgpu-ultrafast takes this many points. */
export const TANK_MAX_POINTS = 64
/** `char::is_alphanumeric` and the underscore: what the name of a column may hold. */
const POINT_NAME = /^[\p{Alphabetic}\p{N}_]+$/u
export const isPointName = (name: string): boolean => POINT_NAME.test(name)

/** The places of the two keys in a case. They ask for output alone: without them ofgpu-vof runs the same tank. */
export const tankLoadKeys = (json: unknown): string[] => {
  const vof = obj(obj(json).vof)
  return KEYS.filter((k) => vof[k] !== undefined).map((k) => `/vof/${k}`)
}

/** The case without them, for ofgpu-vof and for a schema that knows only what ofgpu-vof reads. */
export function withoutLoads(json: unknown): unknown {
  if (!tankLoadKeys(json).length) return json
  const doc = structuredClone(json) as Json
  for (const k of KEYS) delete obj(doc.vof)[k]
  return doc
}

/** The walls as ofgpu-ultrafast names them: the sides of a box that are walls, or "tank"; then the plates. Null: the sides cannot be read. */
export function tankWallNames(json: unknown): string[] | null {
  const doc = obj(json)
  const tank = obj(obj(doc.vof).tank)
  const plates = (Array.isArray(tank.baffles) ? tank.baffles : []).map((_, i) => `baffle${i}`)
  if (tank.shape !== undefined && tank.shape !== 'box') return ['tank', ...plates]
  const sides = caseSides(doc)
  return sides && [...new Set(sides.filter((s) => s.kind === 'wall').map((s) => s.name)), ...plates]
}

/** A name as a part of a column's, as the program writes it: letters and digits as they are; of two that come out alike the later gets its number. */
export function tankColumnNames(names: readonly string[]): string[] {
  const out: string[] = []
  for (const n of names) {
    const plain = [...n].map((c) => (/[\p{Alphabetic}\p{N}]/u.test(c) ? c : '_')).join('')
    out.push(out.includes(plain) ? `${plain}_${out.length}` : plain)
  }
  return out
}

/** Which wall of the ship's tank each column of tankLoads.csv is of; `axes`: which of x, y, z is along the ship, across it and up. */
export function tankColumnPlaces(json: unknown, axes: readonly number[]): Map<string, Pick<TankWallLoad, 'place' | 'plate'>> {
  const names = tankWallNames(json) ?? []
  const boundaries = obj(obj(obj(json).mesh).boundaries)
  const ends = [['fore', 'aft'], ['port', 'starboard'], ['floor', 'top']] as const
  const out = new Map<string, Pick<TankWallLoad, 'place' | 'plate'>>()
  tankColumnNames(names).forEach((column, i) => {
    const plate = /^baffle(\d+)$/.exec(names[i])
    const at = axes.flatMap((x, d) => (['min', 'max'] as const).flatMap((end, e) => (boundaries[`${'xyz'[x]}${end}`] === names[i] ? [ends[d][e]] : [])))
    out.set(column, plate ? { place: 'plate', plate: Number(plate[1]) + 1 } : { place: names[i] === 'tank' && !at.length ? 'tank' : at.length === 1 ? at[0] : null, plate: null })
  })
  return out
}

/** What ofgpu-ultrafast refuses of the two keys when it reads the case, without the key in front. How far a point is from the walls needs the mesh: tankPointNear tells it. */
export function tankLoadFaults(json: unknown): TankGasFault[] {
  const vof = obj(obj(json).vof)
  const out: TankGasFault[] = []
  const add = (at: string, message: string) => out.push({ pointer: `/vof/${at}`, message })
  const place = (at: string, v: unknown) => {
    if (v === undefined) return add(at, 'missing')
    if (!Array.isArray(v)) return add(at, `invalid type: ${kindWords(v)}, expected an array of length 3`)
    const bad = v.slice(0, 3).find((x) => !isNum(x))
    if (bad !== undefined) add(at, `invalid type: ${kindWords(bad)}, expected f64`)
    else if (v.length !== 3) add(at, v.length < 3 ? `invalid length ${v.length}, expected an array of length 3` : `invalid length ${v.length}, expected fewer elements in array`)
  }
  const { loads, pressurePoints: points } = vof
  if (loads !== undefined && !isObj(loads)) add('loads', 'an object is needed here')
  else if (loads !== undefined) {
    for (const k of Object.keys(loads)) if (k !== 'about' && k !== 'patches') add(`loads/${k}`, UNKNOWN_KEY)
    if (loads.about !== undefined) place('loads/about', loads.about)
    const { patches } = loads
    if (patches !== undefined && patches !== 'all') {
      const known = tankWallNames(json)
      const odd = Array.isArray(patches) ? patches.find((p) => typeof p !== 'string') : undefined
      if (!Array.isArray(patches)) add('loads/patches', `invalid type: ${kindWords(patches)}, expected a sequence`)
      else if (odd !== undefined) add('loads/patches', `invalid type: ${kindWords(odd)}, expected a string`)
      else {
        const no = known && patches.find((p) => !known.includes(p as string))
        if (no != null) add('loads/patches', `"${String(no)}" is no wall of this tank; its walls are ${known!.join(', ')}`)
      }
    }
  }
  if (points === undefined) return out
  if (!Array.isArray(points)) add('pressurePoints', 'a list of { "name", "position" }')
  else if (!points.length || points.length > TANK_MAX_POINTS) add('pressurePoints', `${points.length} points; 1 to ${TANK_MAX_POINTS}`)
  else {
    points.forEach((p: unknown, i) => {
      const at = `pressurePoints/${i}`
      if (!isObj(p)) return add(at, 'an object is needed here')
      for (const k of Object.keys(p)) if (k !== 'name' && k !== 'position') add(`${at}/${k}`, UNKNOWN_KEY)
      const { name } = p
      if (name === undefined) add(`${at}/name`, 'missing')
      else if (typeof name !== 'string') add(`${at}/name`, `invalid type: ${kindWords(name)}, expected a string`)
      else if (!isPointName(name)) add(`${at}/name`, `"${name}"; letters, digits and _, for it names a column`)
      else if (points.slice(0, i).some((o) => obj(o).name === name)) add(`${at}/name`, `"${name}" is there twice`)
      place(`${at}/position`, p.position)
    })
  }
  return out
}

// ---------------------------------------------------------------------------
// The form: a point by the wall it is on
// ---------------------------------------------------------------------------

/** A wall as the form offers it; a plate has two sides. */
export type TankWallPlace = 'fore' | 'aft' | 'port' | 'starboard' | 'floor' | 'top' | `plate${number}${'-' | '+'}`
const SIDE = { fore: [0, -1], aft: [0, 1], port: [1, -1], starboard: [1, 1] } as const
const SHIP = ['along', 'across', 'up'] as const

/** The walls a point can be put on: an open top is none. */
export function tankWallPlaces(f: TankForm): TankWallPlace[] {
  return [...(f.flat ? [] : (['fore', 'aft'] as const)), 'port', 'starboard', 'floor', ...(f.shape === 'box' && f.top === 'open' ? [] : (['top'] as const)), ...f.baffles.flatMap((_, i) => [`plate${i}-`, `plate${i}+`] as const)]
}
/** The height is the user's to give on these; a floor, a top and a lying plate have their own. */
export const tankPlaceHasHeight = (f: TankForm, w: TankWallPlace): boolean => w in SIDE || (w.startsWith('plate') && f.baffles[Number.parseInt(w.slice(5), 10)]?.normal !== 'up')

/** Where the program has a plate: on the nearest face between two cells, m on its axis. */
function plateFace(f: TankForm, i: number): { a: number; at: number; h: number } {
  const b = f.baffles[i]
  const a = SHIP.indexOf(b.normal)
  const h = tankCellSize(f)[a]
  const low = a === 2 ? 0 : -tankExtent(f)[a] / 2
  return { a, h, at: low + Math.min(Math.max(Math.round((b.at - low) / h), 1), f.cells[a] - 1) * h }
}

/** The point of wall `w` at `height` m above the tank's floor; `was`: where it was, to keep its place along the wall. */
export function tankPointOn(f: TankForm, w: TankWallPlace, height: number, was: Vec3 = [0, 0, 0]): Vec3 {
  const high = tankExtent(f)[2]
  if (w === 'floor') return [0, 0, 0]
  if (w === 'top') return [0, 0, tidy(high)]
  const z = tidy(Math.min(Math.max(height, 0), high))
  if (w.startsWith('plate')) {
    const { a, at, h } = plateFace(f, Number.parseInt(w.slice(5), 10))
    const p: Vec3 = a === 2 ? [0, 0, 0] : [0, 0, z]
    // A quarter of a cell off the plate: the program takes the face on the side the point is on.
    p[a] = tidy(at + (w.endsWith('-') ? -0.25 : 0.25) * h)
    return p
  }
  const [d, sign] = SIDE[w as keyof typeof SIDE]
  const p: Vec3 = [0, 0, z]
  p[1 - d] = was[1 - d]
  let half = tankHalfAlong(f, d, [p[0], p[1], z - high / 2])
  if (!(half >= 0)) {
    p[1 - d] = 0
    half = Math.max(tankHalfAlong(f, d, [p[0], p[1], z - high / 2]), 0)
  }
  p[d] = tidy(sign * half)
  return p
}

/** The wall whose point this is, or null for a place typed by hand. */
export function tankPointPlace(f: TankForm, at: Vec3): TankWallPlace | null {
  const near = 1e-6 * Math.max(...tankExtent(f))
  const places = tankWallPlaces(f)
  // The lowest and the highest point of a round tank lie on its two halves alike: they are the floor and the ceiling.
  if (f.shape !== 'box') places.sort((a, b) => Number(b === 'floor' || b === 'top') - Number(a === 'floor' || a === 'top'))
  return places.find((w) => tankPointOn(f, w, at[2], at).every((v, i) => (f.flat && i === 0) || Math.abs(v - at[i]) <= near)) ?? null
}

const segment = (x: number, y: number, [ax, ay]: number[], [bx, by]: number[]): number => {
  const [ux, uy] = [bx - ax, by - ay]
  const s = ux || uy ? Math.min(Math.max(((x - ax) * ux + (y - ay) * uy) / (ux * ux + uy * uy), 0), 1) : 0
  return Math.hypot(x - ax - s * ux, y - ay - s * uy)
}

/** Distance from the wall of a round tank, m: in the plane of its axis the wall is a line, then a quarter of an ellipse. */
function fromRound(f: TankForm, x: Vec3): number {
  const axis = f.shape === 'sphere' ? 2 : SHIP.indexOf(f.axis)
  const half = f.shape === 'sphere' ? 0 : f.length / 2
  const depth = f.shape === 'sphere' ? f.radius : f.flat ? 0 : f.headDepth
  const across = Math.hypot(...x.filter((_, i) => i !== axis))
  if (f.flat) return Math.abs(across - f.radius)
  const N = depth > 0 ? 400 : 1
  const wall = [[0, f.radius], ...Array.from({ length: N + 1 }, (_, i) => [half + depth * Math.sin((Math.PI * i) / (2 * N)), f.radius * (depth > 0 ? Math.cos((Math.PI * i) / (2 * N)) : 1 - i)])]
  return Math.min(...wall.slice(1).map((q, i) => segment(Math.abs(x[axis]), across, wall[i], q)))
}

export interface TankPointNear {
  /** Distance to the nearest wall, m. */
  distance: number
  /** The program refuses more than this, m: the largest side of a cell. */
  limit: number
  /** 'far': the program refuses the point; 'maybe': it does or not, by how its cells meet a plate or a round wall. */
  is: 'near' | 'maybe' | 'far'
}

/** How far a point is from the walls, as the program measures it: to the wall itself in a box, to the nearest cell with a piece of the wall in a round tank. */
export function tankPointNear(f: TankForm, at: Vec3): TankPointNear {
  const ext = tankExtent(f)
  const h = tankCellSize(f)
  const dims = f.flat ? [1, 2] : [0, 1, 2]
  const limit = Math.max(...dims.map((d) => h[d]))
  const cell = Math.hypot(...dims.map((d) => h[d]))
  const x: Vec3 = [f.flat ? 0 : at[0], at[1], at[2] - ext[2] / 2]
  const over = (d: number) => Math.max(Math.abs(x[d]) - ext[d] / 2, 0)
  let sure = Infinity
  let least = Infinity
  const take = (d: number, slack: number) => {
    sure = Math.min(sure, d)
    least = Math.min(least, d - slack)
  }
  if (f.shape === 'box') {
    for (const d of dims) for (const sign of [-1, 1]) if (!(d === 2 && sign === 1 && f.top === 'open')) take(Math.hypot(x[d] - (sign * ext[d]) / 2, ...dims.filter((e) => e !== d).map(over)), 0)
  } else take(fromRound(f, x), cell + limit)
  f.baffles.forEach((b, i) => {
    const { a, at: plane } = plateFace(f, i)
    const off = at[a] - plane
    const rest = dims.filter((d) => d !== a)
    const lo = b.min ?? [-ext[0] / 2, -ext[1] / 2, 0]
    const hi = b.max ?? [ext[0] / 2, ext[1] / 2, ext[2]]
    let side = Math.hypot(...rest.map((d) => Math.max(lo[d] - at[d], at[d] - hi[d], 0)))
    for (const q of b.holes) {
      const into = 'radius' in q ? q.radius - Math.hypot(...rest.map((d) => at[d] - q.centre[d])) : Math.min(...rest.flatMap((d) => [at[d] - q.min[d], q.max[d] - at[d]]))
      side = Math.max(side, into)
    }
    take(Math.hypot(off, side), cell)
  })
  const most = limit * (1 + 1e-6)
  return { distance: sure, limit, is: sure <= most ? 'near' : least > most ? 'far' : 'maybe' }
}

/** A point for the form's list: on the port wall at the liquid's level, under a name that is free. */
export function newTankPoint(f: TankForm): TankForm['points'][number] {
  let n = f.points.length + 1
  while (f.points.some((p) => p.name === `P${n}`)) n++
  return { name: `P${n}`, at: tankPointOn(f, 'port', tidy(Number((f.level ?? tankExtent(f)[2] / 2).toPrecision(4)))) }
}

/** The plates that close a part of the tank all round, as the form can tell: whole, without a hole, and the part under a lying plate or a closed top has no open side. */
export function tankShutPlates(f: TankForm): number[] {
  const open = f.top === 'open' && !f.closed
  return f.baffles.flatMap((b, i) => (!b.holes.length && b.min === null && b.max === null && !(open && b.normal !== 'up') ? [i] : []))
}

/** A round tank that touches the open top of its block: whether each room has a way out there is for the cells to say. */
export const tankMayShut = (f: TankForm): boolean => f.shape !== 'box' && f.top === 'open' && !f.closed && f.baffles.some((b) => !b.holes.length && b.min === null && b.max === null && b.normal !== 'up')

/** Those plates with a hole a quarter up the tank (a lying one: in its middle), of three cells or a tenth of the tank. */
export function withTankHoles(f: TankForm): TankForm {
  const all = tankMayShut(f)
  const shut = f.baffles.flatMap((b, i) => (all && !b.holes.length && b.min === null && b.max === null ? [i] : [])).concat(tankShutPlates(f))
  const ext = tankExtent(f)
  const dims = f.flat ? [1, 2] : [0, 1, 2]
  const radius = Number(Math.max(1.5 * Math.max(...dims.map((d) => tankCellSize(f)[d])), Math.min(...dims.map((d) => ext[d])) / 20).toPrecision(2))
  return {
    ...f,
    baffles: f.baffles.map((b, i) => {
      if (!shut.includes(i)) return b
      const centre: Vec3 = [0, 0, Number((ext[2] / 4).toPrecision(3))]
      centre[SHIP.indexOf(b.normal)] = b.at
      return { ...b, holes: [{ centre, radius }] }
    }),
  }
}

// ---------------------------------------------------------------------------
// What a run gave
// ---------------------------------------------------------------------------

export interface TankPeak {
  value: number
  /** s */
  t: number
}
/** A column over time, thinned so that every stretch keeps its least and its largest value. */
export interface TankCurve {
  t: number[]
  v: number[]
}
export interface TankWallLoad {
  /** As in the file's columns. */
  name: string
  /** Which wall of the ship's tank it is, where that can be said. */
  place: 'fore' | 'aft' | 'port' | 'starboard' | 'floor' | 'top' | 'tank' | 'plate' | null
  /** The plate's number, from 1. */
  plate: number | null
  /** N, on x, y and z of the case. */
  force: [TankCurve, TankCurve, TankCurve]
  /** Of the largest force on this wall alone: a wave can hit one wall and hardly show in the whole. */
  impact: TankImpact
}
export interface TankForceBalance {
  /** 0.01 = 1 %: the force of the walls against that of the liquid's weight and momentum; over the worst stretch of one own period (null: the run is shorter), and over the run. */
  worst: number | null
  window: number | null
  at: number | null
  run: number
  /** The program's own line, or worked out from the table where there is no log. */
  by: 'program' | 'table'
}
export interface TankLoads {
  source: string
  rows: number
  /** N, by its size; `along` its parts on x, y, z then. */
  force: TankPeak & { parts: Vec3; impact: TankImpact }
  /** N m */
  moment: TankPeak & { impact: TankImpact }
  /** The mean of the friction over that of the force. */
  frictionShare: number
  /** Pa, absolute; in a closed tank alone. */
  gasLeftOut: { first: number; last: number; least: number; most: number } | null
  balance: TankForceBalance | null
  whole: [TankCurve, TankCurve, TankCurve]
  walls: TankWallLoad[]
}

/**
 * Why the largest value is taken for a wave's hit, whose height follows the cells. Any one is enough: it stood above half of
 * itself for a few steps alone; the surface broke just then; it was short beside the sway of the tank; or no period of the
 * tank is known to hold it against, and then it is warned of rather than not.
 */
export type TankImpact = 'steps' | 'broke' | 'short' | 'noPeriod' | null
/** Fewer steps above half of the largest value than this make it the step's figure and not the wave's. */
export const TANK_IMPACT_STEPS = 10
/**
 * A largest value that is over within this share of the shortest period at work is a hit: a sine stands above half its height
 * for 1/3 of its period and one twice as fast, as the force of a sway is, for 1/6. Measured with periods of 1.2 to 1.3 s, for
 * which it is 0.12 s: hits in a breaking tank lasted 0.0007 to 0.087 s, the gentle box's swells 0.2 s and more.
 */
export const TANK_HIT_SHARE = 0.1
/** One that stands less than this share of itself above the mean is no peak to speak of: a still tank's last digits. */
const LEVEL = 0.01

/** How short a largest value must be to be a hit, s; null where neither the liquid's own period nor the shaking's is known. */
export function tankHitTime(f: TankForm, counted?: TankOwn | null): number | null {
  const own = tankOwnPeriods(f, counted)
  const shaken = f.motion ? TANK_MOVES.flatMap((m) => f.motion!.moves[m].filter((h) => h.amplitude !== 0 && h.period > 0).map((h) => ({ T: h.period, way: TANK_MOVE_DRIVES[m] }))) : []
  const ways = new Set(shaken.map((h) => h.way).filter((w) => w !== null))
  // A motion that drives neither way, one from a file, or none: either way may sway.
  const at = [...shaken.map((h) => h.T), ...(ways.size ? [...ways] : (['along', 'across'] as const)).map((w) => own[w])].filter((T) => T !== null)
  return at.length ? TANK_HIT_SHARE * Math.min(...at) : null
}

/**
 * With `tankHitTime` unknown, as in a case that the form cannot read: a largest value that lasts this long is no hit, s,
 * whatever the liquid's own period is, for the rule takes the shorter of the two. One that lasts less may be the swell of a
 * liquid that sways faster than it is shaken, and stays unknown (docs/17 C415). Null: no period in the case's `motion`.
 */
export function tankSureTime(json: unknown): number | null {
  const o = (v: unknown): Record<string, unknown> => (typeof v === 'object' && v !== null ? (v as Record<string, unknown>) : {})
  const motion = o(o(o(json).vof).motion)
  const T = [motion.translation, motion.rotation].flatMap((m) => Object.values(o(m)).flat().map(o)).filter((h) => h.amplitude !== 0 && typeof h.period === 'number' && h.period > 0).map((h) => h.period as number)
  return T.length ? TANK_HIT_SHARE * Math.min(...T) : null
}

export interface TankHitRule {
  /** `tankHitTime`, s. */
  short: number | null
  /** `tankSureTime`, s, for when `short` is null. */
  sure?: number | null
  /** Whether the surface broke between two times. */
  broke: (from: number, to: number) => boolean
}

/** The rows round `top` that stay above `above`: from a up to b, and the time they take. */
function stretch(t: ArrayLike<number>, dt: ArrayLike<number> | null, p: ArrayLike<number>, n: number, top: number, above: number): { a: number; b: number; lasts: number } {
  let [a, b, lasts] = [top, top + 1, 0]
  while (a > 0 && p[a - 1] > above) a--
  while (b < n && p[b] > above) b++
  for (let i = a; i < b; i++) lasts += dt ? dt[i] : i + 1 < n ? t[i + 1] - t[i] : i ? t[i] - t[i - 1] : 0
  return { a, b, lasts }
}

/** Whether the largest of a series is a wave's hit. `dt` is null for a force: its table has none, a step is the time to the next row. */
export function tankHit(t: ArrayLike<number>, dt: ArrayLike<number> | null, p: ArrayLike<number>, n: number, rule: TankHitRule): TankImpact {
  let [top, all, sum] = [0, 0, 0]
  for (let i = 0; i < n; i++) {
    if (p[i] > p[top]) top = i
    const d = dt ? dt[i] : i + 1 < n ? t[i + 1] - t[i] : 0
    all += d
    sum += d * p[i]
  }
  if (!n || !(p[top] > 0)) return null
  const mean = all > 0 ? sum / all : p[top]
  const half = stretch(t, dt, p, n, top, 0.5 * p[top])
  // The weight of the liquid stands under a force, and under the pressure at a deep point: the peak is what is above the mean.
  const peak = stretch(t, dt, p, n, top, mean + 0.5 * (p[top] - mean))
  const seen = dt ? half : peak
  if (rule.broke(t[seen.a], t[seen.b - 1])) return 'broke'
  if (p[top] - mean < LEVEL * p[top]) return null
  if (half.b - half.a < TANK_IMPACT_STEPS) return 'steps'
  if (rule.short === null) return rule.sure && peak.lasts >= rule.sure ? null : 'noPeriod'
  // Of a peak at an end of the table one side alone is seen. A swell still rising there takes half of a young table by this
  // measure, and that may be shorter than any swell: such a peak is a hit when it takes less than a quarter.
  const cut = peak.a === 0 || peak.b === n
  return (cut ? 2 * peak.lasts < Math.min(rule.short, all / 4) : peak.lasts < rule.short) ? 'short' : null
}

export interface TankPressure {
  name: string
  largest: TankPeak
  /** Steps in a row above half of it, and how long they took, s. */
  steps: number
  lasts: number
  /** Peaks in the run, and the mean of the highest tenth of them, Pa. */
  peaks: number
  tenth: number
  /** Pressure times time over the stretch round the largest value where it stayed above the run's mean, Pa s, and how long that was, s. */
  impulse: number
  impulseLasts: number
  impact: TankImpact
  /** Pa, gauge. */
  curve: TankCurve
}
export interface TankPressures {
  source: string
  rows: number
  points: TankPressure[]
}

/** The sums of ultrafast-mode/src/loads.rs `peaks`, over a whole series, and whether the largest value is a hit. */
export function tankPeaks(t: ArrayLike<number>, dt: ArrayLike<number>, p: ArrayLike<number>, rule: TankHitRule, n = p.length): Omit<TankPressure, 'name' | 'curve'> | null {
  if (!n) return null
  let [top, all, sum] = [0, 0, 0]
  for (let i = 0; i < n; i++) {
    if (p[i] > p[top]) top = i
    all += dt[i]
    sum += dt[i] * p[i]
  }
  const mean = sum / all
  const found: number[] = []
  let under = true
  for (let i = 0; i < n; i++) {
    if (p[i] > mean) {
      if (under) found.push(p[i])
      else if (p[i] > found[found.length - 1]) found[found.length - 1] = p[i]
    }
    under = p[i] <= mean
  }
  const best = [...found].sort((a, b) => b - a).slice(0, Math.ceil(found.length / 10))
  const half = stretch(t, dt, p, n, top, 0.5 * p[top])
  const over = stretch(t, dt, p, n, top, mean)
  let impulse = 0
  for (let i = over.a; i < over.b; i++) impulse += dt[i] * p[i]
  return {
    largest: { value: p[top], t: t[top] }, steps: half.b - half.a, lasts: half.lasts, peaks: found.length, tenth: best.length ? best.reduce((s, v) => s + v, 0) / best.length : p[top], impulse, impulseLasts: over.lasts,
    impact: tankHit(t, dt, p, n, rule),
  }
}

/** The run's own line on how the forces add up. */
export function tankForceBalance(log: readonly string[]): TankForceBalance | null {
  const m = log.map((l) => /^\s*forceBalance: (?:(\S+) at most over a natural period of (\S+) s, the one that ends at (\S+) s; )?(\S+) over the run/.exec(l)).filter((x) => x !== null).at(-1)
  if (!m) return null
  const [worst, window, at] = [m[1], m[2], m[3]].map((v) => (v === undefined ? null : Number(v)))
  return { worst, window, at, run: Number(m[4]), by: 'program' }
}
