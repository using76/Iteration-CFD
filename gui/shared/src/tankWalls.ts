// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Heat through a tank's walls (GUI-06): walls with an outside behind them, with a heat of their own, or with the layer
// beside them by its history. ofgpu-ultrafast alone reads these keys; its refusals are those of `read_thermal` and
// `read_skin` (ultrafast-mode/src/case.rs), and what the layer leaves out is in ultrafast-mode/THEORY.md 16.5.
import { caseSides, type TankForm, type TankWall } from './tank'
import { boilsMore, tankBoilingBar, tankBoilingCurve, tankTooWarm, withTankBoiling } from './tankBoiling'
import type { TankGasFault } from './tankGas'
import { isNum, isObj, kindWords, obj, UNKNOWN_KEY, type Json } from './tankJson'

/** A wall's `T` that ofgpu-ultrafast alone reads. A key that is there counts whatever it holds, as in the program. */
export const isWallHistory = (T: unknown): boolean => isObj(T) && (T.type === 'externalConvection' || T.layer !== undefined || T.wall !== undefined)

interface WallPlace {
  pointer: string
  T: Json
  /** The place is a wall: an open side or an empty one knows none of these keys. */
  wall: boolean
}

function places(json: unknown, all = false): WallPlace[] {
  const doc = obj(json)
  const rules = Array.isArray(doc.patches) ? doc.patches.map(obj) : []
  const own = obj(obj(doc.vof).tank).T
  return [...rules.map((r, i) => ({ pointer: `/patches/${i}/T`, T: r.T, wall: r.kind === 'wall' })), { pointer: '/vof/tank/T', T: own, wall: true }].filter((p): p is WallPlace => isWallHistory(p.T) || (all && isObj(p.T) && (p.pointer === '/vof/tank/T' || (p.wall && obj(obj(doc.vof).phaseChange).model === 'InterfaceHeat'))))
}

/** The places of a case with such a wall, as JSON pointers; none: ofgpu-vof can read its walls. */
export const tankWallKeys = (json: unknown): string[] => (isObj(obj(json).vof) ? places(json).map((p) => p.pointer) : [])

/** The case with those walls insulated, for a schema that knows only what ofgpu-vof reads. */
export function withPlainWalls(json: unknown): unknown {
  if (!tankWallKeys(json).length) return json
  const doc = structuredClone(json) as Json
  for (const p of places(doc)) {
    for (const k of Object.keys(p.T)) delete p.T[k]
    p.T.type = p.wall ? 'zeroGradient' : 'inletOutlet'
    if (!p.wall) p.T.inletValue = 1
  }
  return doc
}

const KINDS = 'zeroGradient, fixedValue, fixedFluxTemperature'
const NO_HEAT = 'a wall that passes heat needs vof.phaseChange, model InterfaceHeat, and this case has none; ofgpu-vof does not know externalConvection, "wall", "layer" or vof.tank either'

/**
 * What ofgpu-ultrafast refuses of these walls, without the key in front, and of any `T` of `vof.tank`, which the schema
 * does not know. A rule that governs no side is not read.
 */
export function tankWallFaults(json: unknown): TankGasFault[] {
  const out: TankGasFault[] = []
  const add = (pointer: string, message: string) => out.push({ pointer, message })
  const read = caseSides(obj(json))?.map((s) => `/patches/${s.rule}/T`)
  for (const { pointer: at, T, wall } of places(json, true)) {
    if (read && at.startsWith('/patches') && !read.includes(at)) continue
    if (at === '/vof/tank/T' && obj(obj(json).vof).phaseChange === undefined) {
      add(at, NO_HEAT)
      continue
    }
    if (!isWallHistory(T) && at.startsWith('/patches')) {
      if (T.type === 'fixedValue' && isNum(T.value) && !(T.value > 0)) add(`${at}/value`, `${T.value}; it is above zero`)
      continue
    }
    if (at.startsWith('/patches') && obj(obj(json).vof).phaseChange === undefined) {
      add(at, NO_HEAT)
      continue
    }
    const number = (o: Json, key: string, where: string, wrong: (v: number) => string | null) => {
      const v = o[key]
      if (v === undefined) add(`${where}/${key}`, 'missing')
      else if (!isNum(v)) add(`${where}/${key}`, `invalid type: ${kindWords(v)}, expected f64`)
      else if (wrong(v)) add(`${where}/${key}`, wrong(v)!)
    }
    const above = (v: number) => (v > 0 ? null : `${v}; it is above zero`)
    const only = (o: Json, where: string, keys: readonly string[]) => {
      for (const k of Object.keys(o)) if (!keys.includes(k)) add(`${where}/${k}`, UNKNOWN_KEY)
    }
    const t = T.type
    if (typeof t !== 'string') {
      add(`${at}/type`, t === undefined ? 'missing' : `invalid type: ${kindWords(t)}, expected a string`)
      continue
    }
    const keys = { zeroGradient: [], fixedValue: ['value'], fixedFluxTemperature: ['q'], externalConvection: ['h', 'TInf'], inletOutlet: ['inletValue'] }[t]
    if (!wall || t === 'inletOutlet' || !isWallHistory(T)) {
      if (!keys || t === 'externalConvection') add(`${at}/type`, `"${t}"; ofgpu-ultrafast knows ${KINDS}, externalConvection and inletOutlet`)
      else {
        only(T, at, ['type', ...keys])
        if (at === '/vof/tank/T' && t === 'inletOutlet') add(`${at}/type`, '"inletOutlet" is for an open side; this is a wall')
        else if (keys.length) number(T, keys[0], at, t === 'fixedFluxTemperature' ? () => null : above)
      }
      continue
    }
    if (!keys) {
      add(`${at}/type`, `"${t}"; a wall with "layer" or "wall" is ${KINDS} or externalConvection`)
      continue
    }
    const before = out.length
    only(T, at, ['type', 'layer', 'wall', ...keys])
    if (t === 'fixedValue') number(T, 'value', at, above)
    if (t === 'fixedFluxTemperature') number(T, 'q', at, () => null)
    if (t === 'externalConvection') {
      number(T, 'h', at, (v) => (v >= 0 ? null : `${v}; a heat transfer coefficient is not below 0, W/(m2 K)`))
      number(T, 'TInf', at, above)
    }
    if (T.wall !== undefined && !isObj(T.wall)) add(`${at}/wall`, 'an object is needed here')
    else if (isObj(T.wall)) {
      only(T.wall, `${at}/wall`, ['rhoCpDelta', 'TStart'])
      number(T.wall, 'rhoCpDelta', `${at}/wall`, above)
      if (T.wall.TStart !== undefined) number(T.wall, 'TStart', `${at}/wall`, above)
    }
    // What does not go together is said once each part reads.
    if (out.length > before) continue
    if (t === 'fixedValue' && T.wall !== undefined) add(`${at}/wall`, 'a wall held at a temperature gives any heat; its own capacity changes nothing. Leave it out, or state externalConvection')
    if ((t === 'zeroGradient' || t === 'fixedFluxTemperature') && T.wall === undefined) add(`${at}/layer`, 'a stated flux goes into the fluid whatever its layer; it matters with "wall", the wall\'s own heat capacity')
    if (T.layer !== undefined && typeof T.layer !== 'string') add(`${at}/layer`, `invalid type: ${kindWords(T.layer)}, expected a string`)
    else if (T.layer !== undefined && T.layer !== 'age' && T.layer !== 'none') add(`${at}/layer`, `"${T.layer}"; it is "age", the layer by the time the fluid has been at the wall, or "none", by the cells`)
  }
  return out
}

// ---------------------------------------------------------------------------
// The form's wall
// ---------------------------------------------------------------------------

/** ofgpu-ultrafast alone runs this wall. */
export const isWallFastOnly = (w: TankWall): boolean => w.kind === 'outside' || (w.kind === 'asWritten' ? w.fastOnly === true : w.kind !== 'unstated' && (('own' in w && w.own !== undefined) || ('layer' in w && w.layer !== undefined)))

/**
 * Another kind of wall. A wall held at a temperature starts with the layer by its history: from README's limits, that is
 * right to 1 % until the liquid begins to rise along the wall, where the cells, far thicker than the layer, give too
 * little from the first second; later both give too little. A case that holds its wall without the layer keeps it so.
 */
export function withTankWall(f: TankForm, kind: Exclude<TankWall['kind'], 'unstated' | 'asWritten'>): TankForm {
  if (f.wall.kind === kind) return f
  const own = 'own' in f.wall ? f.wall.own : undefined
  const T = f.evaporation?.boilingT ?? 293.15
  const keep = own && { own }
  const wall: TankWall = kind === 'temperature' ? { kind, T, layer: 'age' } : kind === 'flux' ? { kind, q: 10, ...keep } : kind === 'insulated' ? { kind, ...keep } : { kind, h: WALL_U_START, TInf: 300, ...keep }
  return { ...f, wall }
}
/** The round value of cases/warmHydrogenTank.jsonc, W/(m2 K). */
export const WALL_U_START = 0.05

/** The wall with a heat of its own, or without (null). Without one a stated flux and an insulated wall have no use for a layer. */
export function withWallOwn(w: TankWall, own: { capacity: number; start: number | null } | null): TankWall {
  if (w.kind !== 'insulated' && w.kind !== 'flux' && w.kind !== 'outside') return w
  if (own) return { ...w, own }
  const { own: _, ...rest } = w
  if (rest.kind !== 'outside') delete rest.layer
  return rest
}

const tidy = (v: number) => Number(v.toPrecision(3))
/** Conductivity W/(m K) over thickness mm, W/(m2 K); null until both are there. */
export const wallUOf = (kappa: number | null, mm: number | null): number | null => (kappa !== null && mm !== null && kappa > 0 && mm > 0 ? tidy((1000 * kappa) / mm) : null)
/** Density kg/m3 times specific heat J/(kg K) times thickness mm, J/(m2 K). */
export const wallCapacityOf = (rho: number | null, cp: number | null, mm: number | null): number | null => (rho !== null && cp !== null && mm !== null && rho > 0 && cp > 0 && mm > 0 ? tidy((rho * cp * mm) / 1000) : null)

/** exp(x^2) erfc(x), x >= 0: Abramowitz and Stegun 7.1.26, to 1.5e-7 of its value at 0. */
function expErfc(x: number): number {
  const t = 1 / (1 + 0.3275911 * x)
  return t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
}

/** THEORY.md 16.5: the layer stops growing after sqrt(2 H/(c g beta dT)); beta is nitrogen's at 1 atm, for a liquid whose own is not known. */
const CONVECTION = { c: 0.13, beta: 5.67e-3, g: 9.81 }
/**
 * How far above the liquid a wall stays that lets in `q` W/m2, once liquid rises along it: turbulent free convection on a
 * tall wall, Nu = 0.13 Ra^(1/3). The resting layer lets such a wall warm without end, up to where any curve would boil.
 */
function risingLiquid(f: TankForm, q: number): number {
  const { rho, mu, cp, kappa } = f.liquid
  const beta = f.beta || f.fluid?.beta || CONVECTION.beta
  const h = 0.13 * kappa! * Math.cbrt((CONVECTION.g * beta * rho * rho * cp!) / (mu * kappa!))
  return (Math.max(q, 0) / h) ** 0.75
}
/** Measurements of boiling scatter round the curve by this much (THEORY.md 17.1): where the heat of a wall is fixed by what is outside, boiling is only spoken of beyond it. */
const CURVE_SCATTER = 3

export interface TankWallLimits {
  /** Where boiling matters (THEORY.md 17.2): at some moment of the run its curve passes more than the layer conducts, or the wall is too hot to be wetted. Then the warmest the wall is where liquid touches it, K above boiling; else null. */
  boils: number | null
  /** From when a real layer is thinner than the one computed, s, where that takes heat off this wall; null: not in this run. */
  thins: number | null
  /** The gas at the dry wall, resting, passes too little for what comes from outside. */
  dry: boolean
}

/** What THEORY.md 16.5 and 17 say the walls' heat leaves out, held against this tank. The wall's temperature is that beside resting liquid, boiling not counted. */
export function tankWallLimits(f: TankForm): TankWallLimits {
  const out: TankWallLimits = { boils: null, thins: null, dry: false }
  const [q, w] = [f.evaporation, f.wall]
  if (!q || w.kind === 'unstated' || w.kind === 'asWritten') return out
  const t = f.endTime
  const effusivity = (p: TankForm['liquid']) => Math.sqrt((p.kappa ?? 0) * p.rho * (p.cp ?? 0))
  const [e, eGas] = [effusivity(f.liquid), effusivity(f.gas)]
  if (!(e > 0) || !(eGas > 0)) return out
  const h = w.kind === 'outside' ? w.h : 0
  const rise = w.kind === 'outside' ? (w.TInf - q.liquidT) * (1 - expErfc((h * Math.sqrt(t)) / e)) : w.kind === 'flux' ? (2 * w.q * Math.sqrt(t / Math.PI)) / e : 0
  // A wall with a heat of its own that starts as warm as the gas brings that to the first wave that wets it.
  const start = 'own' in w && w.own ? (w.own.start ?? (f.motion ? Math.max(q.liquidT, q.gasT) : q.liquidT)) : q.liquidT
  const hot = w.kind === 'temperature' ? w.T : Math.max(start, q.liquidT + rise)
  const curve = tankBoilingCurve(f.fluid)
  const own = 'own' in w && w.own ? w.own.capacity : 0
  // The wall's temperature and what the layer takes from it, for its own heat alone and for what comes from outside or is held.
  const sides: Array<(s: number) => [number, number]> = [
    (s) => {
      const f0 = own ? expErfc((e * Math.sqrt(s)) / own) : 0
      return [q.liquidT + (start - q.liquidT) * f0, own ? (start - q.liquidT) * (e / Math.sqrt(Math.PI * s) - (e * e * f0) / own) : 0]
    },
    (s) => {
      if (w.kind === 'temperature') return [w.T, (e * (w.T - q.liquidT)) / Math.sqrt(Math.PI * s)]
      if (w.kind === 'flux') return [q.liquidT + Math.min((2 * w.q * Math.sqrt(s / Math.PI)) / e, risingLiquid(f, w.q)), CURVE_SCATTER * w.q]
      if (w.kind !== 'outside') return [q.liquidT, 0]
      const T = q.liquidT + Math.min((w.TInf - q.liquidT) * (1 - expErfc((h * Math.sqrt(s)) / e)), risingLiquid(f, h * (w.TInf - q.liquidT)))
      return [T, CURVE_SCATTER * h * (w.TInf - T)]
    },
  ]
  const passes = w.kind !== 'insulated' || own > 0
  // Above the liquid too: warm liquid alone does not make a wall boil.
  const moments = Array.from({ length: 41 }, (_, i) => t * 10 ** (i / 10 - 4))
  if (passes && moments.some((s) => sides.some((side, i) => (i > 0 || own > 0) && (([T, flux]) => boilsMore(curve, T - Math.max(q.liquidT, q.boilingT), flux))(side(s))))) out.boils = hot - q.boilingT
  const height = f.level ?? 0
  const dT = w.kind === 'temperature' ? w.T - q.liquidT : rise
  const from = height > 0 && dT > 0 ? Math.sqrt((2 * height) / (CONVECTION.c * CONVECTION.g * (f.beta || f.fluid?.beta || CONVECTION.beta) * dT)) : Infinity
  // Beside a wall with an outside this matters once the resting layer passes less than what is outside does.
  if (t > from && (w.kind === 'temperature' || h > e / Math.sqrt(Math.PI * t))) out.thins = from
  // The gas in the same way; from a tenth of the way there it shows.
  out.dry = w.kind === 'outside' && h > (0.1 * eGas) / Math.sqrt(Math.PI * t)
  return out
}

/**
 * Boiling switched on where a change made the wall hot enough for it, and off where the program would no longer take it.
 * Only the change that brings the wall there switches it on: whoever then switches it off is not asked again. `fresh`: a
 * tank not in a file yet, whose every change counts; in a case that is there it is the walls' alone.
 */
export function withBoilingDefault(was: TankForm, now: TankForm, fresh: boolean): TankForm {
  if (now.evaporation?.boiling) return tankBoilingBar(now) ? withTankBoiling(now, false) : now
  if (!now.evaporation || was.evaporation?.boiling || tankBoilingBar(now) || !(fresh || JSON.stringify(was.wall) !== JSON.stringify(now.wall))) return now
  const on = withTankBoiling(now, true)
  return tankWallLimits(now).boils !== null && tankWallLimits(was).boils === null && !tankTooWarm(on) ? on : now
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

export interface TankWallHeat {
  /** From the walls into liquid and gas over the run, J: `wallHeat` of each step times the step. */
  intoFluid: number
  /** What the walls hold more than at the start, J (`wallStored`); below zero: they gave it. */
  stored: number
  /** The two together: what came from outside, J. */
  outside: number
  /** `intoFluid` over the time of the run, W. */
  mean: number
  /** The same for each wall by the name in the case, W. */
  byWall: Record<string, number>
  /** Liquid that boiled at the walls, kg, a part of what evaporated (`wallBoiled`); absent where the case does not compute boiling. */
  boiled?: number
}

/** The heat of the walls from the whole table; null when it has none. */
export function tankWallHeat(h: { columns: string[]; rows: Array<Array<number | null>> }): TankWallHeat | null {
  const at = h.columns.indexOf('wallHeat')
  const end = h.rows.at(-1)?.[0] ?? 0
  if (at < 0 || !(end > 0)) return null
  const sum = (i: number) => h.rows.reduce((s, r, k) => (k ? s + (r[i] ?? 0) * ((r[0] ?? 0) - (h.rows[k - 1][0] ?? 0)) : 0), 0)
  const intoFluid = sum(at)
  const stored = h.rows.at(-1)![h.columns.indexOf('wallStored')] ?? 0
  const boiled = h.rows.at(-1)![h.columns.indexOf('wallBoiled')]
  return { ...(typeof boiled === 'number' && { boiled }), intoFluid, stored, outside: intoFluid + stored, mean: intoFluid / end, byWall: Object.fromEntries(h.columns.flatMap((c, i) => (c.startsWith('wallHeat_') ? [[c.slice(9), sum(i) / end]] : []))) }
}
