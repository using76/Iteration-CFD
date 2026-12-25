// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Boiling at a tank's walls (GUI-07): vof.phaseChange.boiling and bulkSuperheat, which ofgpu-ultrafast alone reads. Its
// refusals are those of `read_change` and `Case::read` (ultrafast-mode/src/case.rs); the curve is its own
// (ultrafast-mode/src/boiling.rs), from E. G. Brentari, P. J. Giarratano and R. V. Smith, NBS Technical Note 317 (1965),
// equations 2.1 and 2.2, as ultrafast-mode/THEORY.md 17.1 gives it.
import { caseSides, tankOwnNumbers, type TankForm } from './tank'
import type { TankSaturated } from './tankFluid'
import type { TankGasFault } from './tankGas'
import { isNum, isObj, kindWords, obj, type Json } from './tankJson'

const AT = '/vof/phaseChange'
const KEYS = ['boiling', 'bulkSuperheat'] as const
/** `vof.phaseChange.bulkSuperheat` where the case does not state it, K (ultrafast-mode/src/case.rs BULK). */
export const BULK_SUPERHEAT = 2

/** phaseChange of the one model the two keys belong to; with another the schema's complaint about them stands. */
const change = (json: unknown): Json | null => {
  const q = obj(obj(json).vof).phaseChange
  return isObj(q) && q.model === 'InterfaceHeat' ? q : null
}

/** The places of the two keys in a case; ofgpu-vof refuses a case with either, whatever it holds. */
export const tankBoilingKeys = (json: unknown): string[] => {
  const q = change(json)
  return q ? KEYS.filter((k) => q[k] !== undefined).map((k) => `${AT}/${k}`) : []
}

/** The case without them, for a schema that knows only what ofgpu-vof reads. */
export function withoutBoiling(json: unknown): unknown {
  if (!tankBoilingKeys(json).length) return json
  const doc = structuredClone(json) as Json
  for (const k of KEYS) delete change(doc)![k]
  return doc
}

/**
 * What ofgpu-ultrafast refuses of boiling when it reads the case, without the key in front. What needs the mesh, a full
 * tank, liquid too warm at its depth and a closed tank in rooms, neither this nor `-check` says: the run does as it starts.
 */
export function tankBoilingFaults(json: unknown): TankGasFault[] {
  const q = change(json)
  const out: TankGasFault[] = []
  if (!q) return out
  const add = (key: string, message: string) => out.push({ pointer: `${AT}/${key}`, message })
  const { boiling, bulkSuperheat: bulk } = q
  if (boiling !== undefined && typeof boiling !== 'string') add('boiling', `invalid type: ${kindWords(boiling)}, expected a string`)
  else if (boiling !== undefined && boiling !== 'none' && boiling !== 'poolBoiling') add('boiling', `"${boiling}"; ofgpu-ultrafast knows "poolBoiling" and "none"`)
  else if (bulk !== undefined && boiling !== 'poolBoiling') add('bulkSuperheat', 'belongs to "boiling": "poolBoiling", which the case does not state')
  if (boiling !== 'poolBoiling') return out
  if (bulk !== undefined && !isNum(bulk)) add('bulkSuperheat', `invalid type: ${kindWords(bulk)}, expected f64`)
  else if (isNum(bulk) && !(bulk > 0)) add('bulkSuperheat', `${bulk}; it is above zero`)
  const doc = obj(json)
  const vof = obj(doc.vof)
  if (vof.fluid === undefined) add('boiling', '"poolBoiling" needs the fluid\'s name, vof.fluid and vof.pressure: its curve takes the surface tension, the saturation at every pressure and the vapour at the film\'s temperature')
  const g = obj(doc.physics).gravity
  if (Array.isArray(g) && g.length === 3 && g.every((v) => v === 0)) add('boiling', '"poolBoiling" is the boiling of a pool, which gravity keeps on its wall; physics.gravity is 0')
  const passes = (T: unknown) => isObj(T) && (T.type !== 'zeroGradient' || T.wall !== undefined)
  const sides = caseSides(doc)
  if (!(vof.tank !== undefined ? passes(obj(vof.tank).T) : !sides || sides.some((s) => s.kind === 'wall' && passes(s.T)))) add('boiling', '"poolBoiling" is at walls that pass heat, and the case has none; state their T')
  return out
}

// ---------------------------------------------------------------------------
// The curve
// ---------------------------------------------------------------------------

/** The gravity the source's formulas are for, m/s2. */
const G0 = 9.8
/** Nitrogen at 1.01325 bar (`ofgpu-ultrafast fluid nitrogen 101325`), for numbers of the user's own, which do not tell the surface tension at a pressure. */
const NITROGEN: Pick<TankSaturated, 'pressure' | 'sigma' | 'latentHeat' | 'liquid' | 'vapour'> = {
  pressure: 101325, sigma: 0.00891636531, latentHeat: 199176.051,
  liquid: { rho: 806.084424, mu: 0.000160661427, cp: 2041.49296, kappa: 0.144772669 }, vapour: { rho: 4.61213717, mu: 5.44401239e-6, cp: 1123.92614, kappa: 0.00718755094 },
}

export interface TankBoilingCurve {
  /** Nucleate boiling at `x` K above boiling: `nucleate` x^2.5, W/m2. */
  nucleate: number
  /** The most a wetted wall can give, W/m2, and from how far above boiling the wall is too hot to be wetted, K. */
  critical: number
  criticalAt: number
}

/** The program's curve as far as the liquid touches the wall. */
export function tankBoilingCurve(t: Pick<TankSaturated, 'pressure' | 'sigma' | 'latentHeat' | 'liquid' | 'vapour'> | null): TankBoilingCurve {
  const { pressure, sigma, latentHeat, liquid: l, vapour: v } = t && t.sigma > 0 ? t : NITROGEN
  const a = Math.sqrt(sigma / (G0 * l.rho))
  const heat = ((l.cp * l.rho) / (latentHeat * v.rho * l.kappa)) * a
  const buoyant = G0 * (l.rho / l.mu) ** 2 * a ** 3
  const nucleate = (((3.25e-4 * l.kappa) / a) * heat ** 0.6 * buoyant ** 0.125 * (pressure / Math.sqrt(sigma * G0 * l.rho)) ** 0.7) ** 2.5
  const critical = 0.16 * latentHeat * Math.sqrt(v.rho) * (sigma * G0 * (l.rho - v.rho)) ** 0.25
  return { nucleate, critical, criticalAt: (critical / nucleate) ** 0.4 }
}

/** Would a wall `x` K above boiling boil more heat into the liquid than the layer beside it conducts, `q` W/m2? A wall too hot to be wetted lies under vapour: another heat altogether. */
export const boilsMore = (c: TankBoilingCurve, x: number, q: number): boolean => x > 0 && (x > c.criticalAt || c.nucleate * x ** 2.5 > q)

// ---------------------------------------------------------------------------
// The form
// ---------------------------------------------------------------------------

/** Why the program would not take boiling in this tank; null: it does. */
export function tankBoilingBar(f: TankForm): 'evaporation' | 'fluid' | 'wall' | null {
  if (!f.evaporation) return 'evaporation'
  const w = f.wall
  if (w.kind === 'unstated' || (w.kind === 'insulated' && !w.own)) return 'wall'
  // The case gets the name with boiling, which holds for the numbers of the table and its pressure alone.
  if (!f.fluid || (!f.fluid.named && (tankOwnNumbers(f).length > 0 || (f.closed?.pressure ?? f.fluid.pressure) !== f.fluid.pressure))) return 'fluid'
  return null
}

/** The liquid at the start is further above boiling than the run takes. Its uppermost cells lie at the gas's pressure, so this needs no mesh. */
export const tankTooWarm = (f: TankForm): boolean => f.evaporation !== null && f.evaporation.boiling && f.evaporation.liquidT - f.evaporation.boilingT > (f.evaporation.bulkSuperheat ?? BULK_SUPERHEAT) + 1e-3

export const withTankBoiling = (f: TankForm, on: boolean): TankForm => (!f.evaporation || f.evaporation.boiling === on ? f : { ...f, evaporation: { ...f.evaporation, boiling: on, bulkSuperheat: null } })
