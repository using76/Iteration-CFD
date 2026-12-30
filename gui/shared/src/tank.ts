// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The tank form (GUI-02): a liquid in a moving ship's tank in the words of the
// person who carries it, and the way from and to the .jsonc case that
// ofgpu-ultrafast and ofgpu-vof read (ultrafast-mode/src/case.rs, tank.rs and
// motion.rs; rust/src/io/case_vof.rs). Pure: no files and no clock.
//
// The form's axes are the ship's: along (bow to stern), across (side to side)
// and up, measured from the middle of the tank's floor. A case file has up on z,
// or on y as in cases/sloshingTank.jsonc; tankFrame() says which axis is which.
//
// An edit is the difference of two overlays: the case as the form as read would
// state it, and as the form as changed does. What was not changed in the form is
// in no edit, so a file read and written back keeps every byte.
import { z } from 'zod'
import type { Locale } from './i18n'
import { barOf, tankPhaseNames, TankSaturatedSchema, withTankNumbers, type TankCryogen, type TankSaturated } from './tankFluid'
import { isNum, isObj, obj, type Json } from './tankJson'
import { newTankPressure, readTankPressure, TANK_PRESSURE, tankPressureOffer, tankPressureRule, tankTakesMg, withTankPreconditioner } from './tankPressure'
import { TANK_BREAKING, TANK_BUSY, TANK_FAST_SPEED, TANK_SPEED, tankFastTime, tankStepTime } from './tankSpeed'
import { BULK_SUPERHEAT, tankBoilingBar, tankTooWarm } from './tankBoiling'
import { tankMixingBar } from './tankMixing'
import { tankStart, tankWarmRegions } from './tankStart'
import { tankOwnPeriods, type TankOwn } from './tankOwn'
import { isPointName, TANK_MAX_POINTS, tankMayShut, tankPointNear, tankPointOn, tankPointPlace, tankShutPlates } from './tankLoads'
import { TANK_SEA_PEAKS, tankSeaFrom } from './tankSea'
import { speedsLike, type RunSpeed } from './runSpeeds'
import { isWallFastOnly, isWallHistory, tankWallLimits } from './tankWalls'

type Vec3 = [number, number, number]
const vec3 = z.tuple([z.number(), z.number(), z.number()])

// ---------------------------------------------------------------------------
// The form
// ---------------------------------------------------------------------------

export const TANK_MOVES = ['surge', 'sway', 'heave', 'roll', 'pitch', 'yaw'] as const
export type TankMove = (typeof TANK_MOVES)[number]
/** This many harmonics for one coordinate: ultrafast-mode/src/abi.rs MAX_HARMONICS. */
export const TANK_MAX_HARMONICS = 8

const PhaseSchema = z.object({
  name: z.string().min(1),
  rho: z.number().positive().describe('Density, kg/m3'),
  mu: z.number().nonnegative().describe('Dynamic viscosity, Pa s'),
  cp: z.number().positive().nullable().describe('Specific heat, J/(kg K); needed with evaporation'),
  kappa: z.number().positive().nullable().describe('Heat conductivity, W/(m K); needed with evaporation'),
})
const HarmonicSchema = z.object({
  amplitude: z.number().describe('To either side: m for surge, sway and heave, degrees for roll, pitch and yaw'),
  period: z.number().positive().describe('s'),
  phase: z.number().default(0).describe('Degrees'),
})
const HoleSchema = z.union([z.object({ centre: vec3, radius: z.number().positive() }), z.object({ min: vec3, max: vec3 })])
const BaffleSchema = z.object({
  normal: z.enum(['along', 'across', 'up']).describe('The direction the plate stands across: along = a swash bulkhead from side to side'),
  at: z.number().describe('Its place on that axis, m; along and across from the middle of the tank, up from its floor'),
  min: vec3.nullable().default(null).describe('The low corner of the plate [along, across, up], m; null = to the walls'),
  max: vec3.nullable().default(null).describe('The high corner; null = to the walls'),
  holes: z.array(HoleSchema).default([]),
})
// Absent = the file does not state it. With either of the two ofgpu-ultrafast alone runs the wall.
const wallOwn = z
  .object({ capacity: z.number().positive().describe('Density x specific heat x thickness, J/(m2 K)'), start: z.number().positive().nullable().describe('K at the start; null = that of the fluid beside it') })
  .optional()
  .describe("The wall's own heat")
const wallLayer = z.enum(['age', 'none']).optional().describe("The thin layer of fluid beside the wall: age = by the time the fluid has been there, none = by the cells")
const WallSchema = z.union([
  z.object({ kind: z.literal('insulated'), own: wallOwn, layer: wallLayer }),
  z.object({ kind: z.literal('temperature'), T: z.number().positive(), layer: wallLayer.describe('As for the others; absent = by the cells, which ofgpu-vof runs too') }),
  z.object({ kind: z.literal('flux'), q: z.number().describe('W/m2 into the tank'), own: wallOwn, layer: wallLayer }),
  z.object({ kind: z.literal('outside'), h: z.number().nonnegative().describe('From outside to the inner face, W/(m2 K)'), TInf: z.number().positive().describe('Temperature outside, K'), own: wallOwn, layer: wallLayer }),
  z.object({ kind: z.literal('unstated') }).describe('The file states nothing: the two programs then differ'),
  z.object({ kind: z.literal('asWritten'), fastOnly: z.boolean().optional().describe('One of them is a wall that ofgpu-ultrafast alone runs') }).describe('Walls of several kinds: left as the file has them'),
])

export const TankFormSchema = z.object({
  name: z.string().min(1),
  flat: z.boolean().describe('A 2-D slice across the ship, one cell thick'),
  shape: z.enum(['box', 'cylinder', 'sphere']),
  size: vec3.describe('Box: [length, width, height] inside, m'),
  axis: z.enum(['along', 'across', 'up']).describe('Cylinder: along or across = lying, up = standing'),
  radius: z.number().positive().describe('Cylinder and sphere, m'),
  length: z.number().positive().describe('Cylinder: the straight part without the heads, m'),
  headDepth: z.number().nonnegative().describe('Cylinder: how far each domed end bulges, m; 0 = flat, the radius = half a sphere'),
  baffles: z.array(BaffleSchema),
  top: z.enum(['closed', 'open']),
  level: z.number().nullable().describe('Height of the liquid above the lowest point of the tank, m; null = the file sets the start otherwise'),
  startAsWritten: z.boolean().default(false).describe("The file states the temperatures of the start in boxes of its own, which the form cannot hold and leaves as they are: `level` is then null, and liquidT and gasT below are what those boxes come to, the liquid's at its surface and the gas's mean"),
  cells: z.tuple([z.number().int(), z.number().int(), z.number().int()]).describe('[along, across, up]'),
  liquid: PhaseSchema,
  gas: PhaseSchema,
  sigma: z.number().nonnegative().describe('Surface tension, N/m; ofgpu-vof alone applies it'),
  fluid: TankSaturatedSchema.extend({ named: z.boolean().describe('The case states vof.fluid and vof.pressure in place of the numbers; false = the numbers. Both programs read both') })
    .nullable()
    .default(null)
    .describe('The table the numbers above are from; null = none'),
  evaporation: z
    .object({
      boilingT: z.number().positive().describe('Temperature the surface is held at, K'),
      latentHeat: z.number().positive().describe('J/kg'),
      liquidT: z.number().positive().describe('K at the start'),
      gasT: z.number().positive().describe('K at the start'),
      layer: z.enum(['age', 'none']).describe('age: the thin warm layer under the surface by its law; none: by the cells (ofgpu-vof alone)'),
      layerAge: z.number().nonnegative().describe('How old that layer is at the start, s'),
      renewal: z.enum(['breaking', 'none']).nullable().describe('With layer age. null = not stated, and then "breaking" in both programs'),
      boiling: z.boolean().default(false).describe('Liquid boils at walls that are hot enough (vof.phaseChange.boiling "poolBoiling"; ofgpu-ultrafast alone). Needs the fluid by name and a wall that passes heat'),
      bulkSuperheat: z.number().positive().nullable().default(null).describe('With boiling: how far above boiling the liquid itself may be, K; null = the 2 of the program'),
      mixing: z.boolean().default(false).describe('What waves that do not break mix into the thin warm layer is counted (vof.phaseChange.mixing "waves"; ofgpu-ultrafast alone). A law from small tanks; needs layer age and renewal not none'),
    })
    .nullable(),
  closed: z
    .object({
      pressure: z.number().positive().nullable().describe('Absolute at the start, Pa; null = that of `fluid`'),
      vent: z.number().positive().nullable().describe('The vent keeps the absolute pressure at or below this, Pa; null = no vent'),
    })
    .nullable()
    .default(null)
    .describe('The tank is closed and its gas has a pressure of its own (vof.gasSpace; both programs); null = the pressure is held. Needs evaporation'),
  buoyancy: z.boolean().default(false).describe('Warm liquid and gas rise (vof.buoyancy; both programs). Needs evaporation'),
  beta: z.number().nonnegative().nullable().default(null).describe("How much the liquid expands with heat, 1/K, for buoyancy; null = the table's, for a fluid of the table"),
  wall: WallSchema.describe('Heat through the walls; read with evaporation alone'),
  motion: z
    .object({
      pivot: vec3.describe('The point the tank turns about [along, across, up] from the middle of the floor, m'),
      ramp: z.number().nonnegative().describe('The motion grows from rest over this time, s'),
      table: z.string().nullable().describe('A file beside the case with rows t tx ty tz rx ry rz; the moves below are then empty'),
      sea: z
        .object({
          Hs: z.number().describe('Significant wave height, m'),
          Tp: z.number().describe('Peak period, s'),
          heading: z.number().describe('Where the waves go to, degrees from the bow towards port: 180 = from ahead, 90 = from starboard'),
          rao: z.string().nullable().describe("The file with the ship's response, from the case's folder; null = none yet, and then nothing runs"),
          seed: z.number().nullable().default(null).describe('A whole number that draws the phases; null = 1'),
          gamma: z.number().nullable().default(null).describe('Peakedness, 1 to 10; null = 3.3'),
          duration: z.number().nullable().default(null).describe('Length of the sea, s; null = that of the run'),
          ramp: z.number().nullable().default(null).describe('The motion grows from rest over this time, s; null = one peak period'),
        })
        .nullable()
        .default(null)
        .describe('A sea that moves the ship (vof.motion.spectrum; ofgpu-ultrafast alone); `pivot` is then the point the response speaks of, and table, ramp and moves are empty'),
      moves: z.object({ surge: z.array(HarmonicSchema), sway: z.array(HarmonicSchema), heave: z.array(HarmonicSchema), roll: z.array(HarmonicSchema), pitch: z.array(HarmonicSchema), yaw: z.array(HarmonicSchema) }),
    })
    .nullable(),
  loads: z
    .object({
      about: vec3.nullable().describe('The point the moments are about [along, across, up] from the middle of the floor, m; null = where the tank turns, or its middle'),
      patches: z.array(z.string()).nullable().describe("Walls with columns of their own, by the program's names; null = all"),
    })
    .nullable()
    .default(null)
    .describe('The force and the moment on the tank at every step (vof.loads; ofgpu-ultrafast alone); null = not asked for'),
  points: z
    .array(z.object({ name: z.string().describe('Letters, digits and _'), at: vec3.describe('On a wall [along, across, up] from the middle of the floor, m') }))
    .default([])
    .describe('Points of the walls whose pressure is written at every step (vof.pressurePoints; ofgpu-ultrafast alone)'),
  endTime: z.number().positive().describe('s'),
  accurateStep: z.number().positive().nullable().describe('Longest time step of ofgpu-vof, s; null = the file states none'),
  pressureSolver: z
    .object({
      preconditioner: z.string().describe('cartesianMG on a box without plates, the same answer in a fraction of the time; DIC on any tank'),
      own: z.boolean().describe('The entry is as the form writes it, so the form changes it with the shape'),
    })
    .nullable()
    .default(null)
    .describe('How ofgpu-vof solves the pressure (numerics.solvers, p_rgh); null = the file has no entry of its own for it'),
})
export type TankForm = z.infer<typeof TankFormSchema>
export type TankSea = NonNullable<NonNullable<TankForm['motion']>['sea']>
export type TankPhase = TankForm['liquid']
export type TankHarmonic = z.infer<typeof HarmonicSchema>
export type TankBaffle = z.infer<typeof BaffleSchema>
export type TankHole = z.infer<typeof HoleSchema>
export type TankWall = TankForm['wall']

const SHIP = ['along', 'across', 'up'] as const
type ShipAxis = (typeof SHIP)[number]
const XYZ = ['x', 'y', 'z'] as const

const noMoves = (): Record<TankMove, TankHarmonic[]> => ({ surge: [], sway: [], heave: [], roll: [], pitch: [], yaw: [] })

// ---------------------------------------------------------------------------
// Liquids
// ---------------------------------------------------------------------------

export interface TankFluid {
  id: 'LN2' | 'LH2' | 'LCO2' | 'water'
  liquid: TankPhase
  gas: TankPhase
  sigma: number
  /** Boiling point K and latent heat J/kg; null = water at rest, no evaporation here. */
  boiling: { T: number; latentHeat: number } | null
  /** Where the numbers are from, for whoever quotes them. */
  source: string
}

/** What may be told apart in the form: a fluid of the table, one of the round ones below, or neither. */
export type TankFluidId = TankCryogen | TankFluid['id']

const CRYO_SOURCE = 'ultrafast-mode/tests/common/mod.rs, FLUIDS: round values near 1 atm (carbon dioxide near 0.7 MPa)'
/** Water, and the round numbers of the repository's own cases and tests: cryogens on a machine without ofgpu-ultrafast, which has the table (tankFluid.ts), and in cases written before it. */
export const TANK_FLUIDS: readonly TankFluid[] = [
  { id: 'LN2', liquid: { name: 'liquidNitrogen', rho: 806.1, mu: 1.6e-4, cp: 2041, kappa: 0.146 }, gas: { name: 'nitrogenGas', rho: 4.612, mu: 5.4e-6, cp: 1124, kappa: 0.0075 }, sigma: 8.9e-3, boiling: { T: 77.355, latentHeat: 1.992e5 }, source: `${CRYO_SOURCE}; surface tension from rust/tests/shared/vof_heat_cases.rs` },
  { id: 'LH2', liquid: { name: 'liquidHydrogen', rho: 70.85, mu: 1.32e-5, cp: 9700, kappa: 0.1035 }, gas: { name: 'hydrogenGas', rho: 1.338, mu: 1.1e-6, cp: 12000, kappa: 0.0169 }, sigma: 0, boiling: { T: 20.3, latentHeat: 4.46e5 }, source: `${CRYO_SOURCE}; no surface tension there, so none is set` },
  { id: 'LCO2', liquid: { name: 'liquidCarbonDioxide', rho: 1155, mu: 2.2e-4, cp: 1970, kappa: 0.172 }, gas: { name: 'carbonDioxideGas', rho: 18, mu: 1.13e-5, cp: 950, kappa: 0.0122 }, sigma: 0, boiling: { T: 223, latentHeat: 3.39e5 }, source: `${CRYO_SOURCE}; no surface tension there, so none is set` },
  { id: 'water', liquid: { name: 'water', rho: 998.2, mu: 1.002e-3, cp: null, kappa: null }, gas: { name: 'air', rho: 1.2, mu: 1.8e-5, cp: null, kappa: null }, sigma: 0.0728, boiling: null, source: 'cases/sloshingTank.jsonc: water and air at 20 degrees C' },
]

type Side = 'liquid' | 'gas'
const TABLE_SIDE = { liquid: 'liquid', gas: 'vapour' } as const
/** The numbers of the form that are not the table's: `liquid.rho`, `sigma`, `evaporation.boilingT`, ... */
export function tankOwnNumbers(f: TankForm): string[] {
  const t = f.fluid
  if (!t) return []
  const keys = f.evaporation ? (['rho', 'mu', 'cp', 'kappa'] as const) : (['rho', 'mu'] as const)
  const own = (['liquid', 'gas'] as Side[]).flatMap((s) => keys.filter((k) => f[s][k] !== t[TABLE_SIDE[s]][k]).map((k) => `${s}.${k}`))
  if (f.sigma !== t.sigma) own.push('sigma')
  if (f.evaporation && f.evaporation.boilingT !== t.TSat) own.push('evaporation.boilingT')
  if (f.evaporation && f.evaporation.latentHeat !== t.latentHeat) own.push('evaporation.latentHeat')
  if (t.named && f.buoyancy && f.beta !== null) own.push('liquid.beta')
  return own
}

/** The fluid whose numbers the form has, or null: numbers of the user's own. A case that names its fluid holds that one, whatever numbers it states beside the name. */
export function tankFluidOf(f: TankForm): TankFluidId | null {
  if (f.fluid && (f.fluid.named || !tankOwnNumbers(f).length)) return f.fluid.name
  const same = (a: TankPhase, b: TankPhase) => a.rho === b.rho && a.mu === b.mu && (!f.evaporation || (a.cp === b.cp && a.kappa === b.kappa))
  return TANK_FLUIDS.find((q) => same(f.liquid, q.liquid) && same(f.gas, q.gas) && (!f.evaporation || (q.boiling?.T === f.evaporation.boilingT && q.boiling.latentHeat === f.evaporation.latentHeat)))?.id ?? null
}

/** The absolute pressure a closed tank starts at, Pa; null = nobody has said. */
export const tankGasStart = (f: TankForm): number | null => (f.closed ? (f.closed.pressure ?? f.fluid?.pressure ?? null) : null)

/**
 * The case states its fluid by name: because the file does, or because a closed tank, buoyancy or boiling needs what the name alone
 * gives (saturation and the gas at every pressure, and how the liquid expands, which the `fluid` command does not print).
 * An ofgpu-vof that runs a closed tank or buoyancy (SPEC-LIT 20.21) knows names too, so the name costs nothing.
 */
export const tankStatesName = (f: TankForm): boolean => f.fluid !== null && (f.fluid.named || ((f.closed !== null || f.buoyancy || f.evaporation?.boiling === true) && !tankOwnNumbers(f).length))

/** The pressure the round numbers of a fluid are of, Pa. */
const ROUND_PRESSURE: Partial<Record<TankFluid['id'], number>> = { LN2: 101325, LH2: 101325, LCO2: 700000 }

/** The tank closed, or its pressure held again. Closing shuts the top and switches evaporation on, without which there is nothing to raise the pressure. */
export function withTankClosed(f: TankForm, on: boolean): TankForm {
  if (!on) return { ...f, closed: null }
  if (f.closed) return f
  const g = f.evaporation ? f : withTankEvaporation(f, true)
  const id = tankFluidOf(g)
  return { ...g, top: 'closed', closed: { pressure: g.fluid && id === g.fluid.name ? null : ((id && ROUND_PRESSURE[id as TankFluid['id']]) ?? null), vent: null } }
}

/** The form with water or another fluid's round numbers. The start: the liquid 1 K above boiling, the gas at boiling. */
export function withTankFluid(f: TankForm, id: TankFluid['id']): TankForm {
  const q = TANK_FLUIDS.find((x) => x.id === id)!
  const heat = f.evaporation && q.boiling ? { ...f.evaporation, boilingT: q.boiling.T, latentHeat: q.boiling.latentHeat, ...(f.startAsWritten ? {} : { liquidT: tidy(q.boiling.T + 1), gasT: q.boiling.T }) } : null
  const closed = f.closed && heat ? { ...f.closed, pressure: ROUND_PRESSURE[id] ?? null } : null
  return { ...f, liquid: { ...q.liquid }, gas: { ...q.gas }, sigma: q.sigma, evaporation: heat, fluid: null, closed, buoyancy: f.buoyancy && heat !== null, beta: null }
}

const kelvin = (v: number): number => Number(v.toFixed(6))

/**
 * The form with a fluid of the table. Another pressure of the same fluid keeps how far liquid and gas were from boiling,
 * and in a case that names its fluid the numbers it states itself; another fluid starts 1 K above boiling with the gas at it.
 */
export function withTankSaturated(f: TankForm, t: TankSaturated): TankForm {
  const [liquidName, gasName] = tankPhaseNames(t.name)
  const old = tankFluidOf(f) === t.name ? f.fluid : null
  const own = new Set(old?.named ? tankOwnNumbers(f) : [])
  const phase = (s: Side, name: string): TankPhase => {
    const [p, q] = [f[s], t[TABLE_SIDE[s]]]
    const pick = (k: keyof typeof q) => (own.has(`${s}.${k}`) ? p[k] : q[k])
    return { name: old ? p.name : name, rho: pick('rho')!, mu: pick('mu')!, cp: pick('cp'), kappa: pick('kappa') }
  }
  const heat = f.evaporation
  const boilingT = heat && own.has('evaporation.boilingT') ? heat.boilingT : t.TSat
  return {
    ...f, liquid: phase('liquid', liquidName), gas: phase('gas', gasName), sigma: own.has('sigma') ? f.sigma : t.sigma,
    evaporation: heat && {
      ...heat, boilingT, latentHeat: own.has('evaporation.latentHeat') ? heat.latentHeat : t.latentHeat,
      ...(f.startAsWritten ? {} : { liquidT: kelvin(boilingT + (old ? heat.liquidT - heat.boilingT : 1)), gasT: kelvin(boilingT + (old ? heat.gasT - heat.boilingT : 0)) }),
    },
    fluid: { ...t, named: f.fluid?.named ?? false },
    closed: f.closed && { ...f.closed, pressure: null }, beta: old ? f.beta : null,
  }
}

/** Evaporation switched on or off with the fluid's own numbers; numbers of the user's that name no boiling point give way to liquid nitrogen's. */
export function withTankEvaporation(f: TankForm, on: boolean): TankForm {
  if (!on) return { ...f, evaporation: null, closed: null, buoyancy: false, beta: null }
  const wall: TankWall = f.wall.kind === 'unstated' ? { kind: 'insulated' } : f.wall
  const start = (T: number, latentHeat: number): TankForm['evaporation'] => ({ boilingT: T, latentHeat, liquidT: kelvin(T + 1), gasT: kelvin(T), layer: 'age', layerAge: 0, renewal: null, boiling: false, bulkSuperheat: null, mixing: false })
  const t = f.fluid
  if (t) return { ...f, wall, liquid: { ...f.liquid, cp: f.liquid.cp ?? t.liquid.cp, kappa: f.liquid.kappa ?? t.liquid.kappa }, gas: { ...f.gas, cp: f.gas.cp ?? t.vapour.cp, kappa: f.gas.kappa ?? t.vapour.kappa }, evaporation: start(t.TSat, t.latentHeat) }
  const q = TANK_FLUIDS.find((x) => x.id === tankFluidOf({ ...f, evaporation: null }))
  if (!q?.boiling) return withTankEvaporation(withTankFluid({ ...f, evaporation: null }, 'LN2'), true)
  return { ...f, wall, liquid: { ...q.liquid, name: f.liquid.name }, gas: { ...q.gas, name: f.gas.name }, evaporation: start(q.boiling.T, q.boiling.latentHeat) }
}

// ---------------------------------------------------------------------------
// Shape, level and volume
// ---------------------------------------------------------------------------

/** Off with the digits that a sum of decimals leaves behind. */
export const tidy = (v: number): number => Number(v.toPrecision(12))

/** Outer size of the tank [along, across, up], m. */
export function tankExtent(f: TankForm): Vec3 {
  if (f.shape === 'box') return [...f.size]
  const d = 2 * f.radius
  if (f.shape === 'sphere') return [d, d, d]
  const l = f.length + (f.flat ? 0 : 2 * f.headDepth)
  return [0, 1, 2].map((i) => tidy(SHIP[i] === f.axis ? l : d)) as Vec3
}

/** A cylinder with domed ends; a sphere is one without a straight part. Null for a box. */
function round(f: TankForm): { axis: ShipAxis; r: number; half: number; depth: number } | null {
  if (f.shape === 'box') return null
  if (f.shape === 'sphere') return { axis: 'up', r: f.radius, half: 0, depth: f.radius }
  return { axis: f.axis, r: f.radius, half: f.length / 2, depth: f.flat ? 0 : f.headDepth }
}

/** Volume of the tank below `level` m above its lowest point, m3. Plates have no thickness and take none. */
export function tankVolume(f: TankForm, level: number): number {
  const [l, w, h] = tankExtent(f)
  const y = Math.min(Math.max(level, 0), h)
  const c = round(f)
  if (!c) return l * w * y
  const { r, depth } = c
  if (c.axis === 'up') {
    const cap = (u: number) => (depth > 0 ? (Math.PI * r * r * u * u * (3 * depth - u)) / (3 * depth * depth) : 0)
    const head = cap(depth)
    if (y < depth) return cap(y)
    const body = Math.PI * r * r * Math.min(y - depth, 2 * c.half)
    return head + body + (y > depth + 2 * c.half ? head - cap(h - y) : 0)
  }
  const segment = r * r * Math.acos(Math.min(Math.max((r - y) / r, -1), 1)) - (r - y) * Math.sqrt(Math.max(2 * r * y - y * y, 0))
  return 2 * c.half * segment + (Math.PI * depth * y * y * (3 * r - y)) / (3 * r)
}

/** The level that holds this share (0..1) of the tank, m. */
export function tankLevelAt(f: TankForm, share: number): number {
  const h = tankExtent(f)[2]
  const want = Math.min(Math.max(share, 0), 1) * tankVolume(f, h)
  let [lo, hi] = [0, h]
  for (let i = 0; i < 60; i++) {
    const mid = (lo + hi) / 2
    if (tankVolume(f, mid) < want) lo = mid
    else hi = mid
  }
  return Number(((lo + hi) / 2).toPrecision(6))
}

export function tankCellSize(f: TankForm): Vec3 {
  return tankExtent(f).map((e, i) => e / f.cells[i]) as Vec3
}

/** Cells of about `size` m a side for this tank; a slice has one along the ship. */
export function tankCellsFor(f: TankForm, size: number): Vec3 {
  return tankExtent(f).map((e, i) => (f.flat && i === 0 ? 1 : Math.min(Math.max(Math.round(e / size), 2), 2048))) as Vec3
}

/** Another shape or size with the cells about as large, the tank as full, the plates and the turning point where they were, and the pressure points on the walls they were on. */
export function withTankShape(f: TankForm, change: Partial<Pick<TankForm, 'shape' | 'size' | 'axis' | 'radius' | 'length' | 'headDepth' | 'flat'>>): TankForm {
  const cell = tankCellSize(f)
  const size = Math.min(...cell.filter((v, i) => v > 0 && !(f.flat && i === 0)))
  const share = f.level === null ? null : tankVolume(f, f.level) / tankVolume(f, tankExtent(f)[2])
  const g = { ...f, ...change }
  const cells = tankCellsFor(g, size)
  // Along an axis whose length did not change the cells stay as they were.
  const [was, now] = [tankExtent(f), tankExtent(g)]
  now.forEach((v, i) => {
    if (v === was[i] && f.flat === g.flat) cells[i] = f.cells[i]
  })
  const moved = { ...g, cells }
  const points = f.points.map((p) => {
    const w = tankPointPlace(f, p.at)
    return w ? { ...p, at: tankPointOn(moved, w, p.at[2], p.at) } : p
  })
  return { ...moved, points, level: share === null ? null : f.shape === 'box' && g.shape === 'box' && was[2] === now[2] ? f.level : tankLevelAt(g, share) }
}

// ---------------------------------------------------------------------------
// The liquid's own period
// ---------------------------------------------------------------------------

const G = 9.81

/** Inside half-length of the tank along axis `d` (0..2) on the line through x (from the tank's centre), or below 0. */
export function tankHalfAlong(f: TankForm, d: number, x: readonly number[]): number {
  const c = round(f)
  const e = tankExtent(f)
  if (!c) return x.every((v, i) => i === d || Math.abs(v) <= e[i] / 2) ? e[d] / 2 : -1
  const a = SHIP.indexOf(c.axis)
  const across = [0, 1, 2].reduce((s, i) => (i === a || i === d ? s : s + x[i] * x[i]), 0)
  if (d === a) {
    const s = 1 - across / (c.r * c.r)
    return s < 0 ? -1 : c.half + c.depth * Math.sqrt(s)
  }
  const over = Math.abs(x[a]) - c.half
  const s = over <= 0 ? 1 : over < c.depth ? 1 - (over / c.depth) ** 2 : -1
  const q = c.r * c.r * s - across
  return s < 0 || q < 0 ? -1 : Math.sqrt(q)
}

/** Half the tank's width along `d` (0 along the ship, 1 across) at `level` m above its lowest point, in its middle; 0 outside. */
export function tankHalfWidth(f: TankForm, d: 0 | 1, level: number): number {
  return Math.max(tankHalfAlong(f, d, [0, 0, level - tankExtent(f)[2] / 2]), 0)
}

/**
 * omega^2/g of the lowest wave that goes to and fro along `d` (0 along, 1 across), 1/m: potential flow under a
 * level surface, K the smallest number with -div grad phi = 0 inside, no flow through the walls and dphi/dn = K phi
 * on the surface. Every tank here is symmetric, so a quarter is enough: phi is odd in `d` and even across it.
 * Finite volumes with open shares of cells cut by the wall, inverse iteration with conjugate gradients.
 */
function firstWave(f: TankForm, d: 0 | 1, level: number): number {
  const ext = tankExtent(f)
  const o = 1 - d
  const n = [0, 0, 20]
  n[d] = 20
  const c = round(f)
  const uniform = !c || (SHIP[o] === c.axis && c.depth === 0)
  n[o] = uniform ? 1 : 12
  const h = [ext[0] / 2 / n[0], ext[1] / 2 / n[1], level / n[2]]
  const s = [1, n[0], n[0] * n[1]]
  const size = s[2] * n[2]
  const at = (i: number, e: number) => (e === 2 ? i * h[2] - ext[2] / 2 : i * h[e])
  // Share of a cell (or of its low face across `face`) inside the tank: exact along one line, points on the others.
  const open = (i: number, j: number, k: number, face: number | null): number => {
    const line = face === 2 ? d : 2
    const ijk = [i, j, k]
    const [p, q] = [0, 1, 2].filter((e) => e !== line)
    const m = 5
    const x = [0, 0, 0]
    const lo = at(ijk[line], line)
    let sum = 0
    for (let a = 0; a < (p === face ? 1 : m); a++)
      for (let b = 0; b < (q === face ? 1 : m); b++) {
        x[p] = at(ijk[p] + (p === face ? 0 : (a + 0.5) / m), p)
        x[q] = at(ijk[q] + (q === face ? 0 : (b + 0.5) / m), q)
        const half = tankHalfAlong(f, line, x)
        if (half > 0) sum += Math.max(Math.min(lo + h[line], half) - Math.max(lo, -half), 0) / h[line]
      }
    return sum / (face === null || face === line ? m * m : m)
  }
  const share = new Float64Array(size)
  const diag = new Float64Array(size)
  const top = new Float64Array(size)
  const link = [0, 1, 2].map(() => new Float64Array(size)) // to the cell before along each axis
  const area = [h[1] * h[2], h[0] * h[2], h[0] * h[1]]
  for (let c = 0; c < size; c++) {
    const [i, j, k] = [c % s[1], Math.floor(c / s[1]) % n[1], Math.floor(c / s[2])]
    share[c] = open(i, j, k, null)
    if (share[c] < 0.02) continue
    for (let e = 0; e < 3; e++) {
      const first = [i, j, k][e] === 0
      if (!first && share[c - s[e]] >= 0.02) {
        const g = (open(i, j, k, e) * area[e]) / h[e]
        link[e][c] = g
        diag[c] += g
        diag[c - s[e]] += g
      } else if (first && e === d) diag[c] += (2 * open(i, j, k, e) * area[e]) / h[e] // phi = 0 on the middle plane
    }
    if (k === n[2] - 1) top[c] = open(i, j, n[2], 2) * area[2]
  }
  const q = new Float64Array(size)
  const apply = (v: Float64Array): void => {
    for (let c = 0; c < size; c++) q[c] = diag[c] * v[c]
    for (let e = 0; e < 3; e++) {
      const [g, o] = [link[e], s[e]]
      for (let c = o; c < size; c++)
        if (g[c] > 0) {
          q[c] -= g[c] * v[c - o]
          q[c - o] -= g[c] * v[c]
        }
    }
  }
  const dot = (a: Float64Array, b: Float64Array): number => {
    let t = 0
    for (let c = 0; c < size; c++) t += a[c] * b[c]
    return t
  }
  const x = new Float64Array(size)
  const [r, p, y] = [new Float64Array(size), new Float64Array(size), new Float64Array(size)]
  for (let c = 0; c < size; c++) x[c] = diag[c] > 0 ? (d === 0 ? c % s[1] : Math.floor(c / s[1]) % n[1]) + 0.5 : 0
  let K = Math.PI / ext[d]
  for (let turn = 0; turn < 30; turn++) {
    // The surface lies half a cell above the centres of the top cells.
    const lift = 1 / (1 - Math.min(0.5 * h[2] * K, 0.5))
    // A y = B x from y = x/K.
    for (let c = 0; c < size; c++) y[c] = x[c] / K
    apply(y)
    let [rz, stop, bx] = [0, 0, 0]
    for (let c = 0; c < size; c++) {
      const b = x[c] * top[c] * lift
      const w = diag[c] > 0 ? 1 / diag[c] : 0
      r[c] = b - q[c]
      p[c] = r[c] * w
      rz += r[c] * p[c]
      stop += 1e-9 * b * b * w
      bx += b * x[c]
    }
    for (let it = 0; it < 300 && rz > stop; it++) {
      apply(p)
      const a = rz / dot(p, q)
      let next = 0
      for (let c = 0; c < size; c++) {
        y[c] += a * p[c]
        r[c] -= a * q[c]
        if (diag[c] > 0) next += (r[c] * r[c]) / diag[c]
      }
      for (let c = 0; c < size; c++) p[c] = (diag[c] > 0 ? r[c] / diag[c] : 0) + (next / rz) * p[c]
      rz = next
    }
    let [by, yy] = [0, 0]
    for (let c = 0; c < size; c++) {
      by += x[c] * top[c] * lift * y[c]
      yy += y[c] * top[c] * lift * y[c]
    }
    const now = by / yy
    if (!(now > 0) || !(bx > 0)) return 0
    for (let c = 0; c < size; c++) x[c] = y[c] / Math.sqrt(yy)
    const done = Math.abs(now / K - 1) < 1e-5
    K = now
    if (done) break
  }
  return K
}

const waves = new Map<string, number>()

/** The liquid's first own period along and across the ship, s, without the plates; null without a free surface (or, along, in a slice). */
export function tankPeriods(f: TankForm): { along: number | null; across: number | null } {
  const [l, w, h] = tankExtent(f)
  const level = f.level
  if (level === null || !(level > 0) || !(level < h * 0.9999) || !(l > 0 && w > 0)) return { along: null, across: null }
  const period = (d: 0 | 1): number | null => {
    if (d === 0 && f.flat) return null
    let K: number
    if (f.shape === 'box') {
      const k = Math.PI / (d === 0 ? l : w)
      K = k * Math.tanh(k * level)
    } else {
      const key = JSON.stringify([d, level, f.shape, f.flat, f.axis, f.radius, f.length, f.headDepth])
      K = waves.get(key) ?? firstWave(f, d, level)
      if (waves.size > 200) waves.clear()
      waves.set(key, K)
    }
    return K > 0 ? (2 * Math.PI) / Math.sqrt(G * K) : null
  }
  return { along: period(0), across: period(1) }
}

/** Which own period a move drives: rolling and swaying throw the liquid from side to side, pitching and surging fore and aft. */
export const TANK_MOVE_DRIVES: Record<TankMove, 'along' | 'across' | null> = { surge: 'along', pitch: 'along', sway: 'across', roll: 'across', heave: null, yaw: null }
/** A motion within this share of an own period is warned of. */
export const TANK_RESONANCE = 0.2

export interface TankResonance {
  move: TankMove
  period: number
  own: number
  direction: 'along' | 'across'
  near: boolean
}

/** The own period that a move drives, s; with the plates where `own` has the program's. `null` with the reason: the move throws the liquid no way, a slice has none fore and aft, there is no free surface, or the file sets the start and the form does not know the level. */
export function tankMoveOwn(f: TankForm, move: TankMove, counted?: TankOwn | null): { own: number; direction: 'along' | 'across' } | { own: null; why: 'drive' | 'slice' | 'start' | 'surface' } {
  const direction = TANK_MOVE_DRIVES[move]
  if (!direction) return { own: null, why: 'drive' }
  if (direction === 'along' && f.flat) return { own: null, why: 'slice' }
  const own = tankOwnPeriods(f, counted)[direction]
  return own === null ? { own, why: f.startAsWritten ? 'start' : 'surface' } : { own, direction }
}
/** An own period as it is shown and written into a motion. */
export const tankOwnRounded = (own: number): number => Number(own.toPrecision(3))
/** One motion set to the liquid's own period; its size and all else stay. The same form where there is no such period. */
export function withTankOwnPeriod(f: TankForm, move: TankMove, i: number, counted?: TankOwn | null): TankForm {
  const { own } = tankMoveOwn(f, move, counted)
  if (own === null || !f.motion?.moves[move][i]) return f
  return { ...f, motion: { ...f.motion, moves: { ...f.motion.moves, [move]: f.motion.moves[move].map((h, k) => (k === i ? { ...h, period: tankOwnRounded(own) } : h)) } } }
}

/** With fewer of the liquid's own swings a run says little (ultrafast-mode/src/map.rs PERIODS). */
export const TANK_OWN_PERIODS = 5
/** Upwards to two digits: 13.1 -> 14. */
export const roundUp = (v: number): number => {
  const step = 10 ** (Math.floor(Math.log10(v)) - 1)
  return Number((Math.ceil(v / step - 1e-9) * step).toPrecision(2))
}
/** A round tank's own period is good to 1.5 % (tank.test.ts): an end time that is offered keeps clear of that. */
export const tankPeriodClear = (f: TankForm): number => (f.shape === 'box' ? 1 : 1.02)
/** A moving tank whose run ends before five of the longest own period, as a map marks it, and an end time that would do. A sea is held against its own hundred waves. */
export function tankShortRun(f: TankForm, counted?: TankOwn | null): { own: number; end: number } | null {
  const m = f.motion
  if (!m || m.sea || !(m.table || TANK_MOVES.some((k) => m.moves[k].some((h) => h.amplitude !== 0)))) return null
  const own = tankOwnPeriods(f, counted).longest
  return own !== null && f.endTime < TANK_OWN_PERIODS * own * (1 - 1e-9) ? { own, end: roundUp(tankPeriodClear(f) * TANK_OWN_PERIODS * own) } : null
}

/** Every stated motion beside the own period it drives. */
export function tankResonances(f: TankForm, counted?: TankOwn | null): TankResonance[] {
  if (!f.motion) return []
  return TANK_MOVES.flatMap((move) => {
    const q = tankMoveOwn(f, move, counted)
    if (q.own === null) return []
    const { own: T, direction } = q
    return f.motion!.moves[move].filter((h) => h.amplitude !== 0).map((h) => ({ move, period: h.period, own: T, direction, near: Math.abs(h.period / T - 1) <= TANK_RESONANCE }))
  })
}

// ---------------------------------------------------------------------------
// How long a run takes
// ---------------------------------------------------------------------------

export interface TankCost {
  cells: number
  /** From the click to the result, s, as long as the surface does not break: an estimate from the speeds in tankSpeed.ts, not a promise. On a card that has nothing else to do, on one that other programs keep full, and at the `load` that was given. */
  fast: TankCostRange
  /** The same three. */
  accurate: TankCostRange
}
export interface TankCostRange {
  quiet: number
  busy: number
  now: number
  /** From finished runs of this computer, at the load the card had then: `quiet` and `busy` are the quickest and the slowest of them, `now` the newest. */
  measured?: true
}

/**
 * Measured on one RTX 5070 Ti; the speeds of both programs are in tankSpeed.ts. The step of a run is guessed: the liquid is taken to move at half of
 * sqrt(g x level), and the steps are held as each program holds them (Courant number 2 and a fortieth of the shortest
 * period; 0.4 and the longest step the case allows). Boiling made a step 31 % longer in the one tank measured
 * (THEORY.md 17.6: hydrogen, 393 thousand cells, walls 2.8 K above boiling); near boiling it costs nothing that shows.
 * With `speeds` a program that ran such a tank here before is told from that (GUI-14): its own time a step, brought to these
 * cells as the table's step goes with the cells.
 */
export function tankCost(f: TankForm, load = 0, speeds: readonly RunSpeed[] = []): TankCost {
  const cells = f.cells[0] * f.cells[1] * f.cells[2]
  const h = Math.min(...tankCellSize(f).filter((_, i) => !(f.flat && i === 0)))
  const u = 0.5 * Math.sqrt(G * Math.max(f.level ?? tankExtent(f)[2] / 2, 1e-3))
  // Of a sea the shortest wave that a usual ship's table still answers.
  const shortest = f.motion ? Math.min(f.motion.sea ? f.motion.sea.Tp / 4 : Infinity, ...TANK_MOVES.flatMap((m) => f.motion!.moves[m].map((q) => q.period))) : Infinity
  const fastSteps = f.endTime / Math.min((2 * h) / u, shortest / 40)
  const stepped = fastSteps * TANK_FAST_SPEED.moreSteps * (f.evaporation?.boiling ? 1.31 : 1)
  const fast = (share: number) => tankFastTime(cells, stepped, f.shape !== 'box' || f.baffles.length > 0, share)
  const accurate = (share: number) => TANK_SPEED.round + slowSteps * tankStepTime(cells, f.evaporation !== null, f.pressureSolver?.preconditioner ?? 'DIC', share)
  const slowSteps = f.endTime / Math.min((0.4 * h) / u, f.accurateStep ?? Infinity)
  const heat = f.evaporation !== null
  const round = f.shape !== 'box' || f.baffles.length > 0
  const own = (program: string, steps: number, as: (s: RunSpeed) => number): TankCostRange | null => {
    const all = speedsLike(speeds, program, { round, heat }, cells).map((s) => s.rest + steps * s.step * as(s))
    return all.length ? { quiet: Math.min(...all), busy: Math.max(...all), now: all[0], measured: true } : null
  }
  const [a, b] = TANK_FAST_SPEED[round ? 'round' : 'box']
  const pressure = f.pressureSolver?.preconditioner ?? 'DIC'
  return {
    cells,
    fast: own('ofgpu-ultrafast', stepped, (s) => (a + b * cells) / (a + b * s.cells)) ?? { quiet: fast(0), busy: fast(1), now: fast(load) },
    accurate: own('ofgpu-vof', slowSteps, (s) => tankStepTime(cells, heat, pressure) / tankStepTime(s.cells, heat, s.tank!.pressure)) ?? { quiet: accurate(0), busy: accurate(TANK_BUSY), now: accurate(load) },
  }
}

/** Seconds in the unit a person would take: "28초", "12분". */
export function tankTime(seconds: number, locale: Locale): string {
  const [v, unit] = tankTimeUnit(seconds, locale)
  return `${v}${locale === 'ko' ? '' : ' '}${unit}`
}
function tankTimeUnit(seconds: number, locale: Locale): [string, string] {
  const [v, ko, en] = seconds < 90 ? [seconds, '초', 's'] : seconds < 5400 ? [seconds / 60, '분', 'min'] : seconds < 172800 ? [seconds / 3600, '시간', 'h'] : [seconds / 86400, '일', 'days']
  return [v < 1 ? '<1' : v < 10 ? String(Number(v.toPrecision(2))) : String(Math.round(v)), locale === 'ko' ? ko : en]
}
/** "12~40분", "50초~3분". */
export function tankTimeRange(c: { quiet: number; busy: number }, locale: Locale): string {
  const [a, b] = [tankTimeUnit(c.quiet, locale), tankTimeUnit(c.busy, locale)]
  if (a[1] !== b[1]) return `${tankTime(c.quiet, locale)}~${tankTime(c.busy, locale)}`
  return a[0] === b[0] ? tankTime(c.busy, locale) : `${a[0]}~${b[0]}${locale === 'ko' ? '' : ' '}${b[1]}`
}

/** The longest step to allow ofgpu-vof on this mesh: half of what a long wave needs to cross a cell. */
export function tankAccurateStep(f: TankForm): number {
  const h = Math.min(...tankCellSize(f).filter((_, i) => !(f.flat && i === 0)))
  return Number(((0.5 * h) / Math.sqrt(G * tankExtent(f)[2])).toPrecision(2))
}

// ---------------------------------------------------------------------------
// From a case to the form
// ---------------------------------------------------------------------------

const isVec = (v: unknown): v is Vec3 => Array.isArray(v) && v.length === 3 && v.every(isNum)
const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : [])

/** Which axis (0 x, 1 y, 2 z) of the case is the ship's along, across and up. */
export interface TankFrame {
  axes: Vec3
  flat: boolean
}

const SIDES = ['xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax'] as const

interface CaseSide {
  name: string
  /** Index of the first rule whose pattern matches, as both programs take it. */
  rule: number
  kind: string
  T: unknown
}

export function caseSides(json: Json): CaseSide[] | null {
  const names = obj(obj(json.mesh).boundaries)
  const rules = list(json.patches).map(obj)
  const out: CaseSide[] = []
  for (const s of SIDES) {
    const name = names[s]
    if (typeof name !== 'string') return null
    let rule = -1
    try {
      rule = rules.findIndex((r) => typeof r.match === 'string' && new RegExp(`^(?:${r.match})$`).test(name))
    } catch {
      return null
    }
    if (rule < 0) return null
    out.push({ name, rule, kind: String(rules[rule].kind), T: rules[rule].T })
  }
  return out
}

export type TankRead = { ok: true; form: TankForm; frame: TankFrame } | { ok: false; code: 'noVof' | 'mesh' | 'gravity' | 'phases' | 'sides' | 'evaporation' | 'tank' | 'motion' | 'run' | 'fluid' | 'gas' | 'loads'; reason: string }

const no = (code: Extract<TankRead, { ok: false }>['code'], reason: string): TankRead => ({ ok: false, code, reason })

/** The case states its fluid by name (`vof.fluid`), or tries to. */
export const isTankNamed = (json: unknown): boolean => isObj(json) && isObj(json.vof) && (json.vof.fluid !== undefined || json.vof.pressure !== undefined)

/** Read a case into the form, `table` being that of the fluid it says it holds (tankFluidClaim), or say in a sentence why the form cannot show it (the file itself is then the way to edit it). */
export function readTankForm(source: unknown, table: TankSaturated | null = null): TankRead {
  // A case that names its fluid is read with the table's numbers in it; one with numbers is that fluid's when they are the same.
  const named = isTankNamed(source)
  if (named && !table) return no('fluid', 'the case names its fluid (vof.fluid), and its numbers are not known here')
  const json = named ? withTankNumbers(source, table!) : source
  if (!isObj(json) || !isObj(json.vof)) return no('noVof', 'the case has no vof block: it is not a tank with a liquid and a gas')
  const mesh = obj(json.mesh)
  const bounds = obj(mesh.bounds)
  if (mesh.kind !== 'cartesian' || !isVec(bounds.min) || !isVec(bounds.max) || !isVec(mesh.cells)) return no('mesh', 'the mesh is not one plain block (mesh.kind "cartesian" with bounds and cells)')
  if (mesh.grading !== undefined || mesh.regions !== undefined || mesh.sector !== undefined || mesh.wedge !== undefined || mesh.cyclic !== undefined) return no('mesh', 'the mesh is graded or made of several parts')
  const [min, max, cells] = [bounds.min, bounds.max, mesh.cells]
  const sides = caseSides(json)
  if (!sides) return no('sides', 'a side of the block has no name or no rule in patches')
  const gravity = obj(json.physics).gravity
  if (!isVec(gravity)) return no('gravity', 'physics.gravity is not stated')
  const flat = sides[4].kind === 'empty' && sides[5].kind === 'empty'
  const up = gravity[2] < 0 ? 2 : 1
  if (!(gravity[up] < 0) || gravity.some((g, i) => i !== up && g !== 0) || (flat && up === 2)) return no('gravity', 'gravity does not point straight down along -y or -z')
  const axes: Vec3 = up === 2 ? [0, 1, 2] : flat ? [2, 0, 1] : [0, 2, 1]
  const ship = <T,>(v: ArrayLike<T>): [T, T, T] => [v[axes[0]], v[axes[1]], v[axes[2]]]

  const vof = json.vof
  const phases = list(vof.phases).map(obj)
  const phase = (p: Json): TankPhase | null => {
    if (typeof p.name !== 'string' || !isNum(p.rho) || !(p.rho > 0)) return null
    const mu = isNum(p.mu) ? p.mu : isNum(p.nu) ? tidy(p.nu * p.rho) : null
    return mu === null ? null : { name: p.name, rho: p.rho, mu, cp: isNum(p.cp) ? p.cp : null, kappa: isNum(p.kappa) ? p.kappa : null }
  }
  const [liquid, gas] = [phase(obj(phases[0])), phase(obj(phases[1]))]
  if (phases.length !== 2 || !liquid || !gas) return no('phases', 'vof.phases does not state two fluids with a density and a viscosity')
  if (liquid.rho < gas.rho) return no('phases', 'the first of vof.phases is lighter than the second: the liquid comes first')

  // The tank's shape.
  const t = isObj(vof.tank) ? vof.tank : null
  const shape = t ? t.shape : 'box'
  if (shape !== 'box' && shape !== 'cylinder' && shape !== 'sphere') return no('tank', `vof.tank.shape "${String(shape)}" is not one the form knows`)
  const box = ship([0, 1, 2].map((i) => tidy(max[i] - min[i])))
  const form: TankForm = {
    name: typeof json.name === 'string' && json.name ? json.name : 'tank',
    flat, shape, size: box, axis: 'along', radius: Math.min(box[1], box[2]) / 2, length: box[0], headDepth: 0,
    baffles: [], top: 'closed', level: null, startAsWritten: false, cells: ship(cells), liquid, gas,
    sigma: isNum(vof.sigma) ? vof.sigma : 0,
    fluid: null, evaporation: null, closed: null, buoyancy: false, beta: null, wall: { kind: 'unstated' }, motion: null, loads: null, points: [], endTime: 1, pressureSolver: readTankPressure(json),
    accurateStep: isNum(obj(json.run).maxDeltaT) ? (obj(json.run).maxDeltaT as number) : null,
  }
  if (t && shape !== 'box') {
    if (!isNum(t.radius) || !(t.radius > 0)) return no('tank', 'vof.tank.radius is not stated')
    form.radius = t.radius
    if (shape === 'cylinder') {
      const a = axes.findIndex((x) => XYZ[x] === t.axis)
      if (a < 0) return no('tank', 'vof.tank.axis is not x, y or z')
      form.axis = SHIP[a]
      if (flat ? a !== 0 : !isNum(t.length)) return no('tank', 'vof.tank.length is not stated')
      if (!flat) form.length = t.length as number
      const heads = t.heads
      if (heads === 'hemisphere') form.headDepth = t.radius
      else if (isObj(heads) && isNum(heads.ellipsoid)) form.headDepth = heads.ellipsoid
      else if (heads !== undefined && heads !== 'flat') return no('tank', 'vof.tank.heads is not one the form knows')
    }
  }
  const place = tankPlace(form, json, { axes, flat })
  const rel = (v: Vec3): Vec3 => ship(v).map((x, i) => tidy(x - place.origin[i])) as Vec3
  for (const [i, raw] of (t ? list(t.baffles) : []).entries()) {
    const p = obj(raw)
    const a = axes.findIndex((x) => XYZ[x] === p.normal)
    if (a < 0 || !isNum(p.at) || (p.min !== undefined && !isVec(p.min)) || (p.max !== undefined && !isVec(p.max))) return no('tank', `vof.tank.baffles[${i}] is not one the form knows`)
    const holes: TankHole[] = []
    for (const q of list(p.holes).map(obj)) {
      if (isVec(q.centre) && isNum(q.radius)) holes.push({ centre: rel(q.centre), radius: q.radius })
      else if (isVec(q.min) && isVec(q.max)) holes.push({ min: rel(q.min), max: rel(q.max) })
      else return no('tank', `vof.tank.baffles[${i}].holes is not one the form knows`)
    }
    form.baffles.push({ normal: SHIP[a], at: tidy(p.at - place.origin[a]), min: isVec(p.min) ? rel(p.min) : null, max: isVec(p.max) ? rel(p.max) : null, holes })
  }

  // Sides: walls all round, the top may be open.
  const topSide = sides[2 * up + 1]
  for (const [i, s] of sides.entries()) {
    if (flat && i >= 4) continue
    if (s.kind !== 'wall' && !(s === topSide && s.kind === 'open')) return no('sides', `the side ${s.name} is "${s.kind}": the form knows walls all round and an open top`)
  }
  form.top = topSide.kind === 'open' ? 'open' : 'closed'

  // Evaporation and heat.
  const initial = obj(json.initial)
  const regions = list(initial.regions).map(obj)
  const start = regions.length === 1 && initial.alpha === 0 && regions[0].alpha === 1 ? obj(regions[0].box) : null
  form.startAsWritten = !start && tankWarmRegions(json) > 0
  if (isObj(vof.phaseChange)) {
    const q = vof.phaseChange
    if (q.model !== 'InterfaceHeat' || (q.kinetics !== undefined && q.kinetics !== null && q.kinetics !== 'none') || !isNum(q.TSat) || !isNum(q.latentHeat)) return no('evaporation', `the evaporation model ${String(q.model)}${q.kinetics ? ` with kinetics ${String(q.kinetics)}` : ''} is not the one the form sets (InterfaceHeat, the surface held at boiling)`)
    if (q.boiling !== undefined && q.boiling !== 'none' && q.boiling !== 'poolBoiling') return no('evaporation', `vof.phaseChange.boiling is ${JSON.stringify(q.boiling)}: the form knows "poolBoiling" and "none"`)
    if (q.mixing !== undefined && q.mixing !== 'none' && q.mixing !== 'waves') return no('evaporation', `vof.phaseChange.mixing is ${JSON.stringify(q.mixing)}: the form knows "waves" and "none"`)
    if (!isNum(initial.T)) return no('evaporation', 'evaporation is on and initial.T is not stated')
    const held = form.startAsWritten ? tankStart(json) : null
    form.evaporation = {
      boilingT: q.TSat, latentHeat: q.latentHeat, gasT: held?.gasT ? kelvin(held.gasT) : initial.T, liquidT: held?.liquid.length ? kelvin(held.liquid[0].T) : start && isNum(regions[0].T) ? regions[0].T : initial.T,
      layer: q.layer === 'age' ? 'age' : 'none', layerAge: isNum(q.initialAge) ? q.initialAge : 0,
      renewal: q.renewal === 'breaking' || q.renewal === 'none' ? q.renewal : null,
      boiling: q.boiling === 'poolBoiling', bulkSuperheat: q.boiling === 'poolBoiling' && isNum(q.bulkSuperheat) && q.bulkSuperheat > 0 ? q.bulkSuperheat : null,
      mixing: q.mixing === 'waves',
    }
    const walls = t ? [t.T] : sides.filter((s, i) => s.kind === 'wall' && !(flat && i >= 4)).map((s) => s.T)
    const kinds = walls.map(readWall)
    form.wall = kinds.every((w) => JSON.stringify(w) === JSON.stringify(kinds[0])) ? kinds[0] : { kind: 'asWritten', ...(walls.some(isWallHistory) && { fastOnly: true }) }
    // One of its kind that the form cannot hold is as good as several.
    if (form.wall.kind === 'asWritten' && walls.some(isWallHistory)) form.wall = { kind: 'asWritten', fastOnly: true }
  }

  // The gas: closed, and what is warm rises.
  const g = vof.gasSpace
  if (g !== undefined) {
    const vent = obj(g).vent
    if (!isObj(g) || (g.pressure !== undefined && !(isNum(g.pressure) && g.pressure > 0)) || (vent !== undefined && !(isObj(vent) && isNum(vent.setPressure) && vent.setPressure > 0))) return no('gas', 'vof.gasSpace is not a pressure and a vent with its setPressure, Pa')
    form.closed = { pressure: isNum(g.pressure) ? g.pressure : null, vent: isObj(vent) ? (vent.setPressure as number) : null }
  }
  if (vof.buoyancy !== undefined && typeof vof.buoyancy !== 'boolean') return no('gas', 'vof.buoyancy is not true or false')
  form.buoyancy = vof.buoyancy === true
  const beta = obj(phases[0]).beta
  form.beta = isNum(beta) && beta >= 0 ? beta : null

  // The level: one box of liquid that covers the tank from its floor.
  if (start && isVec(start.min) && isVec(start.max)) {
    const [lo, hi] = [start.min, start.max]
    const covers = [0, 1, 2].every((i) => lo[i] <= min[i] + 1e-9 && (i === up || hi[i] >= max[i] - 1e-9))
    const level = tidy(hi[up] - place.origin[2])
    if (covers && level > 0 && level <= tankExtent(form)[2] + 1e-9) form.level = level
  }

  if (isObj(vof.motion)) {
    const m = vof.motion
    const centre = isVec(m.centre) ? rel(m.centre) : ([0, 0, 0] as Vec3)
    const moves = noMoves()
    for (const [key, names] of [['translation', ['surge', 'sway', 'heave']], ['rotation', ['roll', 'pitch', 'yaw']]] as const) {
      for (let a = 0; a < 3; a++) {
        for (const h of list(obj(m[key])[XYZ[axes[a]]]).map(obj)) {
          if (!isNum(h.amplitude) || !isNum(h.period) || !(h.period > 0)) return no('motion', `vof.motion.${key} is not amplitudes and periods`)
          moves[names[a]].push({ amplitude: h.amplitude, period: h.period, phase: isNum(h.phase) ? h.phase : 0 })
        }
      }
    }
    const own = isObj(m.spectrum) ? m.spectrum : null
    if (own && !(isNum(own.Hs) && isNum(own.Tp) && isNum(own.heading))) return no('motion', 'vof.motion.spectrum does not state Hs, Tp and heading')
    const stated = (v: unknown) => (isNum(v) ? v : null)
    const sea = own && { Hs: own.Hs as number, Tp: own.Tp as number, heading: own.heading as number, rao: typeof own.rao === 'string' ? own.rao : null, seed: stated(own.seed), gamma: stated(own.gamma), duration: stated(own.duration), ramp: stated(m.rampTime) }
    form.motion = { pivot: centre, ramp: !sea && isNum(m.rampTime) ? m.rampTime : 0, table: typeof m.table === 'string' ? m.table : null, sea, moves }
  }
  if (vof.loads !== undefined) {
    const q = vof.loads
    const patches = isObj(q) && q.patches !== 'all' ? q.patches : undefined
    if (!isObj(q) || (q.about !== undefined && !isVec(q.about)) || (patches !== undefined && !(Array.isArray(patches) && patches.every((p) => typeof p === 'string')))) return no('loads', 'vof.loads is not a point "about" and a list of walls "patches"')
    form.loads = { about: isVec(q.about) ? rel(q.about) : null, patches: (patches as string[] | undefined) ?? null }
  }
  if (vof.pressurePoints !== undefined) {
    const points = list(vof.pressurePoints).map(obj)
    if (!points.length || points.some((p) => typeof p.name !== 'string' || !isVec(p.position))) return no('loads', 'vof.pressurePoints is not a list of points with a name and a position')
    form.points = points.map((p) => ({ name: p.name as string, at: rel(p.position as Vec3) }))
  }
  const end = obj(json.run).endTime
  if (!isNum(end) || !(end > 0)) return no('run', 'run.endTime is not stated')
  form.endTime = end
  if (table && (named || !tankOwnNumbers({ ...form, fluid: { ...table, named } }).length)) form.fluid = { ...table, named }
  if (form.closed && form.fluid?.pressure === form.closed.pressure) form.closed.pressure = null
  // Without the key ofgpu-vof goes by the cells and ofgpu-ultrafast by the layer's age: the one that runs this tank counts. In a closed tank both go by the age.
  if (form.evaporation && obj(vof.phaseChange).layer === undefined && (tankAccurateBar(form) || form.closed || form.evaporation.mixing)) form.evaporation.layer = 'age'
  return { ok: true, form, frame: { axes, flat } }
}

function readWall(v: unknown): TankWall {
  if (v === undefined || v === null) return { kind: 'unstated' }
  const t = obj(v)
  const { rhoCpDelta: capacity, TStart, ...more } = obj(t.wall)
  const layer = t.layer === 'age' || t.layer === 'none' ? { layer: t.layer as 'age' | 'none' } : {}
  const own = isNum(capacity) && capacity > 0 && (TStart === undefined || (isNum(TStart) && TStart > 0)) ? { own: { capacity, start: isNum(TStart) ? TStart : null } } : {}
  // What the form would lose is left as it is written.
  if ((t.wall !== undefined && (!('own' in own) || Object.keys(more).length > 0)) || (t.layer !== undefined && !('layer' in layer))) return { kind: 'asWritten' }
  if (t.type === 'zeroGradient') return { kind: 'insulated', ...own, ...layer }
  if (t.type === 'fixedValue' && isNum(t.value) && t.wall === undefined) return { kind: 'temperature', T: t.value, ...layer }
  if (t.type === 'fixedFluxTemperature' && isNum(t.q)) return { kind: 'flux', q: t.q, ...own, ...layer }
  if (t.type === 'externalConvection' && isNum(t.h) && t.h >= 0 && isNum(t.TInf) && t.TInf > 0) return { kind: 'outside', h: t.h, TInf: t.TInf, ...own, ...layer }
  return { kind: 'asWritten' }
}

/** Where the tank stands in the case, in ship order: its low corner, and the middle of its floor. A new size grows from the corner the file has. */
function tankPlace(f: TankForm, json: Json | null, frame: TankFrame): { corner: Vec3; origin: Vec3 } {
  const ext = tankExtent(f)
  const corner: Vec3 = [0, 0, 0]
  if (json) {
    const b = obj(obj(json.mesh).bounds)
    const [min, max] = [b.min as Vec3, b.max as Vec3]
    const t = obj(obj(json.vof).tank)
    const old = isVec(t.centre) && t.shape !== 'box' ? t.centre : null
    for (let i = 0; i < 3; i++) {
      const a = frame.axes[i]
      corner[i] = min[a]
      // A block that is larger than the tank in it: the corner of the tank itself.
      if (old && !(frame.flat && i === 0)) corner[i] = tidy(old[a] - oldHalf(json, frame, i))
      else if (t.shape !== undefined && t.shape !== 'box' && !(frame.flat && i === 0)) corner[i] = tidy((min[a] + max[a]) / 2 - oldHalf(json, frame, i))
    }
  }
  return { corner, origin: [tidy(corner[0] + ext[0] / 2), tidy(corner[1] + ext[1] / 2), corner[2]] }
}

/** Half the extent of the case's own round tank on ship axis `i`. */
function oldHalf(json: Json, frame: TankFrame, i: number): number {
  const t = obj(obj(json.vof).tank)
  const r = isNum(t.radius) ? t.radius : 0
  if (t.shape === 'sphere' || XYZ[frame.axes[i]] !== t.axis) return r
  const depth = t.heads === 'hemisphere' ? r : isObj(t.heads) && isNum(t.heads.ellipsoid) ? t.heads.ellipsoid : 0
  return (isNum(t.length) ? t.length : 0) / 2 + depth
}

// ---------------------------------------------------------------------------
// From the form to a case
// ---------------------------------------------------------------------------

function wallT(w: TankWall): Json | undefined {
  if (w.kind === 'unstated' || w.kind === 'asWritten') return undefined
  const more = { wall: 'own' in w && w.own ? { rhoCpDelta: w.own.capacity, TStart: w.own.start ?? undefined } : undefined, layer: w.layer }
  return w.kind === 'temperature' ? { type: 'fixedValue', value: w.T, ...more } : w.kind === 'flux' ? { type: 'fixedFluxTemperature', q: w.q, ...more } : w.kind === 'outside' ? { type: 'externalConvection', h: w.h, TInf: w.TInf, ...more } : { type: 'zeroGradient', ...more }
}

/** A viscosity over density as the file has it, where that is `v` rounded to the digits written there. */
const asRounded = (old: unknown, v: number): number => (isNum(old) && old > 0 && Number(v.toPrecision(Math.min(old.toExponential().replace(/e.*$/, '').replace('.', '').length, 21))) === old ? old : tidy(v))

/** Everything of a case that the form states, with `undefined` for what must not be there; `json` is the case it goes into, `named` whether it states its fluid by name. */
function overlay(f: TankForm, json: Json | null, frame: TankFrame, topAsRead: TankForm['top'] | null, named: boolean): Json {
  const { axes, flat } = frame
  const back = (v: readonly number[]): Vec3 => {
    const out: Vec3 = [0, 0, 0]
    v.forEach((x, i) => (out[axes[i]] = tidy(x)))
    return out
  }
  const ext = tankExtent(f)
  const { corner, origin } = tankPlace(f, json, frame)
  const abs = (v: readonly number[]): Vec3 => back(v.map((x, i) => x + origin[i]))
  const heat = f.evaporation
  // A case may have a temperature and no evaporation: ofgpu-vof then needs both numbers of both phases.
  const warm = heat !== null || (isNum(obj(json?.initial).T) && !isObj(obj(json?.vof).phaseChange))
  const phase = (p: TankPhase, i: number): Json => {
    const old = obj(list(obj(json?.vof).phases)[i])
    const byNu = old.nu !== undefined && old.mu === undefined
    const [cp, kappa] = [p.cp ?? (heat ? undefined : old.cp), p.kappa ?? (heat ? undefined : old.kappa)]
    return { name: p.name, rho: p.rho, ...(byNu ? { nu: tidy(p.mu / p.rho) } : { mu: p.mu }), cp: warm ? cp : undefined, kappa: warm ? kappa : undefined, beta: i === 0 && f.buoyancy ? (f.beta ?? undefined) : undefined }
  }
  const plates = f.baffles.map((b) => ({
    normal: XYZ[axes[SHIP.indexOf(b.normal)]],
    at: tidy(b.at + origin[SHIP.indexOf(b.normal)]),
    min: b.min ? abs(b.min) : undefined,
    max: b.max ? abs(b.max) : undefined,
    holes: b.holes.length ? b.holes.map((h) => ('radius' in h ? { centre: abs(h.centre), radius: h.radius } : { min: abs(h.min), max: abs(h.max) })) : undefined,
  }))
  const oldTank = obj(obj(json?.vof).tank)
  const T = heat ? (f.wall.kind === 'asWritten' ? oldTank.T : wallT(f.wall)) : undefined
  const middle = back([origin[0], origin[1], corner[2] + ext[2] / 2])
  if (flat) middle[axes[0]] = isVec(oldTank.centre) ? oldTank.centre[axes[0]] : middle[axes[0]]
  const tank: Json | undefined =
    f.shape === 'box'
      ? // A plain box needs no vof.tank, and without it both programs run the case.
        plates.length || oldTank.shape === 'box'
        ? { shape: 'box', axis: undefined, centre: undefined, radius: undefined, length: undefined, heads: undefined, baffles: plates.length ? plates : undefined, T }
        : undefined
      : {
          shape: f.shape,
          axis: f.shape === 'cylinder' ? XYZ[axes[SHIP.indexOf(f.axis)]] : undefined,
          centre: middle,
          radius: f.radius,
          length: f.shape === 'cylinder' && !flat ? f.length : undefined,
          heads: f.shape !== 'cylinder' || flat ? undefined : f.headDepth === 0 ? 'flat' : f.headDepth === f.radius ? 'hemisphere' : { ellipsoid: f.headDepth },
          baffles: plates.length ? plates : undefined,
          T,
        }

  const moves = f.motion?.moves ?? noMoves()
  const set = (names: readonly TankMove[]): Json | undefined => {
    const out: Json = {}
    names.forEach((n, a) => (out[XYZ[axes[a]]] = moves[n].length ? moves[n].map((h) => ({ amplitude: h.amplitude, period: h.period, phase: h.phase || undefined })) : undefined))
    return names.some((n) => moves[n].length) ? out : undefined
  }
  const sea = f.motion?.sea ?? null
  const given = sea !== null || (f.motion?.table ?? null) !== null
  const motion = f.motion && {
    centre: abs(f.motion.pivot), rampTime: sea ? (sea.ramp ?? undefined) : given ? undefined : f.motion.ramp || undefined, translation: given ? undefined : set(['surge', 'sway', 'heave']), rotation: given ? undefined : set(['roll', 'pitch', 'yaw']), table: sea ? undefined : (f.motion.table ?? undefined),
    spectrum: sea ? { Hs: sea.Hs, Tp: sea.Tp, gamma: sea.gamma ?? undefined, heading: sea.heading, rao: sea.rao ?? undefined, seed: sea.seed ?? undefined, duration: sea.duration ?? undefined } : undefined,
  }

  // Patches: the file's own rules with another T, unless the top opens or closes.
  const openT = heat ? { type: 'inletOutlet', inletValue: heat.gasT } : undefined
  const names = (json ? obj(obj(json.mesh).boundaries) : TANK_SIDES[flat ? 'flat' : 'full']) as Record<string, string>
  const topName = names[SIDES[2 * axes[2] + 1]]
  let patches: Json[]
  if (json && topAsRead === f.top) {
    const wallRules = new Set((caseSides(json) ?? []).filter((s, i) => s.kind === 'wall' && !(flat && i >= 4)).map((s) => s.rule))
    patches = list(json.patches).map((p, i) => ({ match: obj(p).match, T: f.wall.kind === 'asWritten' && heat ? obj(p).T : wallRules.has(i) ? T : obj(p).kind === 'open' ? openT : undefined }))
  } else {
    const literal = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    patches = [
      ...(flat ? [{ match: `(${literal(names.zmin)}|${literal(names.zmax)})`, kind: 'empty' }] : []),
      ...(f.top === 'open' ? [{ match: literal(topName), kind: 'open', p: { type: 'fixedValue', value: 0 }, T: openT }] : []),
      { match: '.*', kind: 'wall', T },
    ]
  }

  // A wall that a change of the tank took away cannot have columns any more.
  const wallNames = [...(f.shape === 'box' ? SIDES.filter((_, i) => !(flat && i >= 4) && !(f.top === 'open' && i === 2 * axes[2] + 1)).map((s) => names[s]) : ['tank']), ...f.baffles.map((_, i) => `baffle${i}`)]
  const loadPatches = f.loads?.patches?.length ? ((q) => (q.length ? q : null))(f.loads.patches.filter((p) => wallNames.includes(p))) : f.loads?.patches

  // Boxes with temperatures of their own stay with the temperature they lie over.
  const initial: Json = { T: heat && !(f.startAsWritten && isNum(obj(json?.initial).T)) ? heat.gasT : undefined }
  if (f.level !== null) {
    const old = obj(obj(list(obj(json?.initial).regions)[0]).box)
    const top = origin[2] + f.level
    const lo = back(corner.map((v) => v - 1))
    const hi = back(corner.map((v, i) => (i === 2 ? top : v + ext[i] + 1)))
    if (isVec(old.min) && isVec(old.max)) {
      // The file's own box, where it still covers the tank.
      for (let i = 0; i < 3; i++) {
        const a = axes[i]
        if (old.min[a] <= corner[i]) lo[a] = old.min[a]
        if (i < 2 && old.max[a] >= corner[i] + ext[i]) hi[a] = old.max[a]
      }
    }
    initial.alpha = 0
    initial.regions = [{ box: { min: lo, max: hi }, alpha: 1, T: heat ? heat.liquidT : undefined }]
  }
  // Neither program reads these two where vof.phases states the fluid, but a file that has them should not name another one.
  const material = obj(obj(json?.physics).fluid)
  return {
    name: f.name,
    physics: { fluid: { nu: material.nu === undefined ? undefined : asRounded(material.nu, f.liquid.mu / f.liquid.rho), TRef: material.TRef === undefined ? undefined : (heat?.boilingT ?? f.fluid?.TSat ?? 293.15) } },
    mesh: { bounds: { min: back(corner), max: back(corner.map((v, i) => v + ext[i])) }, cells: back(f.cells) },
    vof: {
      fluid: named ? f.fluid!.name : undefined,
      pressure: named ? f.fluid!.pressure : undefined,
      phases: [phase(f.liquid, 0), phase(f.gas, 1)],
      sigma: f.sigma,
      motion: motion ?? undefined,
      phaseChange: heat ? { model: 'InterfaceHeat', TSat: heat.boilingT, latentHeat: heat.latentHeat, layer: heat.layer, initialAge: heat.layer === 'age' && heat.layerAge ? heat.layerAge : undefined, renewal: heat.layer === 'age' ? (heat.renewal ?? undefined) : undefined, boiling: heat.boiling ? 'poolBoiling' : undefined, bulkSuperheat: heat.boiling ? (heat.bulkSuperheat ?? undefined) : undefined, mixing: heat.mixing ? 'waves' : undefined } : undefined,
      gasSpace: f.closed ? { pressure: named ? undefined : (tankGasStart(f) ?? undefined), vent: f.closed.vent === null ? undefined : { setPressure: f.closed.vent } } : undefined,
      buoyancy: f.buoyancy || undefined,
      tank,
      loads: f.loads ? { about: f.loads.about ? abs(f.loads.about) : undefined, patches: loadPatches ?? undefined } : undefined,
      pressurePoints: f.points.length ? f.points.map((p) => ({ name: p.name, position: abs(p.at) })) : undefined,
    },
    patches,
    initial,
    run: { endTime: f.endTime, maxDeltaT: f.accurateStep ?? undefined },
  }
}

const TANK_SIDES = {
  flat: { xmin: 'leftWall', xmax: 'rightWall', ymin: 'floor', ymax: 'top', zmin: 'back', zmax: 'front' },
  full: { xmin: 'foreWall', xmax: 'aftWall', ymin: 'portWall', ymax: 'starboardWall', zmin: 'floor', zmax: 'top' },
} as const

export interface TankEdit {
  path: Array<string | number>
  /** undefined takes the key away. */
  value: unknown
}

/** An object without its undefined members, or undefined when it is itself. */
function clean(v: unknown): unknown {
  if (Array.isArray(v)) return v.map(clean)
  if (!isObj(v)) return v
  return Object.fromEntries(Object.entries(v).filter(([, x]) => x !== undefined).map(([k, x]) => [k, clean(x)]))
}

function difference(a: unknown, b: unknown, path: Array<string | number>, out: TankEdit[]): void {
  if (isObj(a) && isObj(b)) {
    for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) difference(a[k], b[k], [...path, k], out)
  } else if (Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every(isObj) && b.every(isObj)) {
    a.forEach((v, i) => difference(v, b[i], [...path, i], out))
  } else if (JSON.stringify(clean(a)) !== JSON.stringify(clean(b))) out.push({ path, value: clean(b) })
}

/**
 * What a case that names its fluid states itself: without the numbers that come from the table. `before` is the file as it
 * is, by what it states; after a change a number equal to the table's is left to the name, unless the file states it already;
 * in a file that gets the name `anew` it goes in any case.
 */
function withoutTable(o: Json, source: Json, fluid: TankForm['fluid'], mode: 'before' | 'after' | 'anew'): Json {
  if (!fluid) return o
  const vof = obj(o.vof)
  const own = obj(source.vof)
  const drop = (to: Json, from: Json, key: string, value: unknown) => {
    if (mode === 'before' ? from[key] === undefined : to[key] === value && (mode === 'anew' || from[key] !== value)) delete to[key]
  }
  tankPhaseNames(fluid.name).forEach((name, i) => {
    const [to, from] = [obj(list(vof.phases)[i]), obj(list(own.phases)[i])]
    for (const [key, value] of Object.entries({ name, ...[fluid.liquid, fluid.vapour][i] })) drop(to, from, key, value)
  })
  drop(vof, own, 'sigma', fluid.sigma)
  if (isObj(vof.phaseChange)) {
    drop(vof.phaseChange, obj(own.phaseChange), 'TSat', fluid.TSat)
    drop(vof.phaseChange, obj(own.phaseChange), 'latentHeat', fluid.latentHeat)
  }
  if (mode === 'anew' && list(vof.phases).every((p) => Object.values(obj(p)).every((v) => v === undefined))) vof.phases = undefined
  return o
}

/** The edits that bring a case to the form; none when nothing was changed. Throws when the form cannot show the case. */
export function tankEdits(json: unknown, form: TankForm, table: TankSaturated | null = null): TankEdit[] {
  const read = readTankForm(json, table)
  if (!read.ok) throw new Error(read.reason)
  let out: TankEdit[] = []
  const source = json as Json
  const full = read.form.fluid?.named ? withTankNumbers(source, read.form.fluid) : source
  const f = { ...form, flat: read.form.flat, ...(read.form.startAsWritten ? { startAsWritten: true, level: null } : {}) }
  const [was, r] = [read.form.fluid?.named ?? false, read.form]
  // A closed or buoyant tank whose file has numbers keeps them, unless buoyancy or boiling now needs what the name alone gives.
  const names = tankStatesName(f) && (f.fluid!.named || !(r.closed || r.buoyancy) || (f.buoyancy && f.beta === null) || f.evaporation?.boiling === true)
  const written = (g: TankForm, named: boolean, mode: 'before' | 'after' | 'anew') => {
    const o = overlay(g, full, read.frame, r.top, named)
    return named ? withoutTable(o, source, g.fluid, mode) : o
  }
  const before = written(r, was, 'before')
  const after = written(f, names, was ? 'after' : 'anew')
  difference(before, after, [], out)
  const solver = tankPressureRule(json)
  if (solver !== null && r.pressureSolver && f.pressureSolver && f.pressureSolver.preconditioner !== r.pressureSolver.preconditioner) out.push({ path: ['numerics', 'solvers', solver, 'preconditioner'], value: f.pressureSolver.preconditioner })
  // An array the file does not have is written whole: there is no second phase to set before there is a first.
  const inPhases = (e: TankEdit) => e.path[0] === 'vof' && e.path[1] === 'phases'
  if (obj(source.vof).phases === undefined && out.some(inPhases)) out = [...out.filter((e) => !inPhases(e)), { path: ['vof', 'phases'], value: clean(obj(after.vof).phases) }]
  // An open side of the file with no temperature gets all of it, not the vapour's number alone; one with a condition of its own keeps it.
  out = out.flatMap((e) => {
    if (e.path[0] !== 'patches' || e.path[3] !== 'inletValue') return [e]
    const [T, next] = [source, after].map((o) => obj(list(o.patches)[e.path[1] as number]).T)
    if (T === undefined) return [{ path: e.path.slice(0, 3), value: clean(next) }]
    return obj(T).type === 'inletOutlet' ? [e] : []
  })
  // Read as "age" for a tank that the fast program alone runs; once both can run it the key has to say so.
  if (out.length && f.evaporation?.layer === 'age' && read.form.evaporation?.layer === 'age' && obj(obj(source.vof).phaseChange).layer === undefined && !tankAccurateBar(f) && !f.closed && !f.evaporation.mixing) out.push({ path: ['vof', 'phaseChange', 'layer'], value: 'age' })
  // A form that is saved with evaporation states the walls: without T one program insulates them and the other holds them.
  if (out.length && f.evaporation && f.wall.kind === 'unstated') return tankEdits(json, { ...form, wall: { kind: 'insulated' } }, table)
  return out
}

/** A tank all three buttons run: open at the top, or the accurate program could not evaporate in it. */
export function newTankForm(): TankForm {
  const q = TANK_FLUIDS[0]
  const f: TankForm = {
    name: 'tank', flat: false, shape: 'box', size: [2, 1, 1], axis: 'along', radius: 0.5, length: 1, headDepth: 0.25, baffles: [], top: 'open', level: 0.5, startAsWritten: false, cells: [80, 40, 40],
    liquid: { ...q.liquid }, gas: { ...q.gas }, sigma: q.sigma, fluid: null, evaporation: null, closed: null, buoyancy: false, beta: null, wall: { kind: 'insulated' },
    motion: { pivot: [0, 0, 0], ramp: 2, table: null, sea: null, moves: { ...noMoves(), roll: [{ amplitude: 3, period: 2, phase: 0 }] } },
    loads: { about: null, patches: null }, points: [], endTime: 10, accurateStep: null, pressureSolver: newTankPressure(),
  }
  return { ...withTankEvaporation(f, true), accurateStep: tankAccurateStep(f) }
}

/** The new case's text: what the form states, and settings as in cases/sloshingTank.jsonc. */
export function newTankCase(form: TankForm, schemaPath = '../docs/schema/case-1.json'): string {
  const f: TankForm = { ...form, startAsWritten: false, level: form.level ?? tankExtent(form)[2] / 2, wall: form.wall.kind === 'unstated' || form.wall.kind === 'asWritten' ? { kind: 'insulated' } : form.wall }
  const frame: TankFrame = { axes: f.flat ? [2, 0, 1] : [0, 1, 2], flat: f.flat }
  const named = tankStatesName(f)
  const states = overlay(f, null, frame, null, named)
  const o = clean(named ? withoutTable(states, {}, f.fluid, 'anew') : states) as Record<string, Json>
  const step = f.accurateStep ?? tankAccurateStep(f)
  const id = tankFluidOf(f)
  const source = id && id === f.fluid?.name ? `${id} at ${f.fluid.pressure} Pa, absolute, at saturation (ofgpu-ultrafast fluid)` : (TANK_FLUIDS.find((q) => q.id === id)?.source ?? "the user's own")
  const json: Json = {
    $schema: schemaPath,
    name: f.name,
    mesh: { kind: 'cartesian', ...o.mesh, boundaries: TANK_SIDES[f.flat ? 'flat' : 'full'] },
    physics: { gravity: f.flat ? [0, -G, 0] : [0, 0, -G], fluid: { nu: tidy(f.liquid.mu / f.liquid.rho), Pr: 0.71, Prt: 0.85, TRef: f.evaporation?.boilingT ?? 293.15 }, buoyancy: 'densityRatio' },
    vof: { ...o.vof, alpha: { cAlpha: 1, maxAlphaCo: 0.5, maxAlphaSubCycles: 100, nAlphaLimiterIters: 3 } },
    patches: o.patches,
    initial: { U: [0, 0, 0], p: 0, ...o.initial },
    numerics: {
      algorithm: { kind: 'PIMPLE', correctors: 3 },
      ddt: 'Euler',
      div: { default: 'Gauss upwind', 'div(rhoPhi,U)': 'Gauss linearUpwind grad(U)' },
      grad: 'Gauss linear',
      laplacian: { snGrad: 'uncorrected', nonOrthogonalCorrectors: 0 },
      relaxation: { U: 1 },
      solvers: [
        { match: 'p_rgh', solver: 'PCG', preconditioner: tankTakesMg(f) ? (f.pressureSolver ?? newTankPressure()).preconditioner : 'DIC', ...TANK_PRESSURE },
        { match: 'U', solver: 'PBiCGStab', preconditioner: 'diagonal', tolerance: 1e-8, relTol: 0, maxIter: 200 },
        ...(f.evaporation ? [{ match: 'T', solver: 'PBiCGStab', preconditioner: 'diagonal', tolerance: 1e-10, relTol: 0, maxIter: 500 }] : []),
      ],
    },
    run: { endTime: f.endTime, deltaT: Number((step / 4).toPrecision(2)), maxDeltaT: step, adjustTimeStep: true, maxCo: 0.4 },
  }
  const head = [
    `// ${f.name}: a tank made with the studio's tank form.`,
    f.evaporation && isWallFastOnly(f.wall)
      ? '// Fast: ofgpu-ultrafast alone, checked with "ofgpu-ultrafast verify <this file> -fine": ofgpu-vof knows no wall with an outside, a heat or a layer of its own.'
      : f.closed || f.buoyancy
        ? '// Fast: ofgpu-ultrafast, checked with "ofgpu-ultrafast verify <this file> -fine". Accurate: ofgpu-vof (SPEC-LIT 20.21; not with vof.tank, which it does not know).'
        : '// Fast: ofgpu-ultrafast. Accurate: ofgpu-vof (not with vof.tank, which it does not know).',
    `// ${f.flat ? 'A slice across the ship: x is across, y is up, z is the thickness of the slice.' : 'x is along the ship, y across it, z up.'}`,
    `// The fluids' numbers: ${source}.`,
  ]
  return `${head.join('\n')}\n${pretty(json, '')}\n`
}

/** JSON with short values on one line, as the case files are written. */
function pretty(v: unknown, pad: string): string {
  const flat = JSON.stringify(v, null, 1).replace(/\n\s*/g, ' ')
  if (typeof v !== 'object' || v === null || (pad !== '' && flat.length + pad.length < 110)) return Array.isArray(v) ? flat.replace(/^\[ /, '[').replace(/ \]$/, ']').replace(/\[ (-?[\d.])/g, '[$1').replace(/([\d]) \]/g, '$1]') : flat.replace(/\[ (-?[\d.])/g, '[$1').replace(/([\d]) \]/g, '$1]')
  const more = pad + '  '
  if (Array.isArray(v)) return `[\n${v.map((x) => more + pretty(x, more)).join(',\n')}\n${pad}]`
  return `{\n${Object.entries(v).map(([k, x]) => `${more}${JSON.stringify(k)}: ${pretty(x, more)}`).join(',\n')}\n${pad}}`
}

// ---------------------------------------------------------------------------
// What is wrong with a form, and what is worth knowing
// ---------------------------------------------------------------------------

export type TankNoteLevel = 'error' | 'warning' | 'info'
export interface TankNote {
  level: TankNoteLevel
  code: string
  ko: string
  en: string
}

export const tankNoteText = (n: TankNote, locale: Locale): string => (locale === 'ko' ? n.ko : n.en)

const MOVE_WORDS: Record<TankMove, [string, string]> = { surge: ['앞뒤 이동', 'surge'], sway: ['좌우 이동', 'sway'], heave: ['위아래 이동', 'heave'], roll: ['좌우로 기욺(롤)', 'roll'], pitch: ['앞뒤로 기욺(피치)', 'pitch'], yaw: ['방향 돌기(요)', 'yaw'] }
const short = (v: number, n = 3): string => String(Number(v.toPrecision(n)))

/** The ofgpu-vof of this computer reads a fluid's name (SPEC-LIT 20.20), and a closed tank and buoyancy (20.21); `single`: it is the single build. */
export interface TankAccurateKnows { names: boolean; gas: boolean; single?: boolean }

/** Errors stop a save; warnings and the rest are shown beside the form. */
/** `counted`: the own periods with the plates, by the program (tankOwn.ts). `knows`: what the ofgpu-vof here can do. */
export function tankNotes(f: TankForm, speeds: readonly RunSpeed[] = [], counted?: TankOwn | null, knows: TankAccurateKnows = { names: true, gas: true }): TankNote[] {
  const out: TankNote[] = []
  const add = (level: TankNoteLevel, code: string, ko: string, en: string) => out.push({ level, code, ko, en })
  const ext = tankExtent(f)
  if (!ext.every((v) => v > 0)) add('error', 'size', '탱크 크기는 모두 0보다 커야 합니다.', 'Every size of the tank must be above zero.')
  if (f.level !== null && !(f.level > 0 && f.level < ext[2])) add('error', 'level', `액체 높이는 0과 탱크 높이 ${short(ext[2])} m 사이여야 합니다.`, `The liquid's level must be between 0 and the tank's height, ${short(ext[2])} m.`)
  const total = f.cells[0] * f.cells[1] * f.cells[2]
  if (f.cells.some((n, i) => !Number.isInteger(n) || n > 2048 || n < (f.flat && i === 0 ? 1 : 2)) || total > 4e8) add('error', 'cells', '칸 수는 방향마다 2~2048개, 모두 4억 개까지입니다.', 'Each direction takes 2 to 2048 cells, and all together 400 million.')
  if (!(f.liquid.rho > f.gas.rho)) add('error', 'density', '액체가 기체보다 무거워야 합니다.', 'The liquid must be denser than the gas.')
  if (f.flat && f.shape === 'sphere') add('error', 'flatSphere', '구형 탱크는 단면으로 풀 수 없습니다. 누운 원통을 고르세요.', 'A sphere cannot be run as a slice; take a lying cylinder.')
  if (f.flat && f.shape === 'cylinder' && f.axis !== 'along') add('error', 'flatAxis', '단면으로 풀 때 원통은 배의 길이 방향으로 누워 있어야 합니다.', 'In a slice the cylinder lies along the ship.')
  if (f.shape !== 'box' && f.top === 'open') add('info', 'openRound', '둥근 탱크를 위가 열린 것으로 두면 계산 상자의 윗면만 열립니다. 탱크 벽은 그대로 막혀 있습니다.', "With a round tank an open top opens the box round it only; the tank's own wall stays closed.")
  f.baffles.forEach((b, i) => {
    const a = SHIP.indexOf(b.normal)
    const [lo, hi] = a === 2 ? [0, ext[2]] : [-ext[a] / 2, ext[a] / 2]
    const h = ext[a] / f.cells[a]
    if (f.flat && a === 0) add('error', 'baffleFlat', `칸막이 ${i + 1}: 단면에는 길이 방향을 막는 칸막이를 넣을 수 없습니다.`, `Baffle ${i + 1}: a slice cannot hold a plate across the ship's length.`)
    else if (!(b.at > lo + h / 2 && b.at < hi - h / 2)) add('error', 'baffle', `칸막이 ${i + 1}: 위치 ${short(b.at)} m가 탱크 벽에 닿거나 밖에 있습니다.`, `Baffle ${i + 1}: its place, ${short(b.at)} m, is on a wall of the tank or outside.`)
  })
  const heat = f.evaporation
  if (f.startAsWritten) add('info', 'startAsWritten', '처음 온도를 파일이 여러 영역으로 나누어 정한 케이스입니다. 설정 화면은 이것을 담지 못해 파일에 적힌 그대로 둡니다. 채운 양과 처음 온도는 파일에서 고치세요.', 'The file sets the temperatures of the start in regions of its own. The form cannot hold them and leaves them as they are in the file: change the fill and the temperatures at the start there.')
  if (heat) {
    if ([f.liquid, f.gas].some((p) => !p.cp || !p.kappa)) add('error', 'heatNumbers', '증발을 계산하려면 액체와 기체의 비열과 열전도도가 필요합니다.', 'Evaporation needs the specific heat and the conductivity of both fluids.')
    if (heat.layer === 'none') add('warning', 'layer', '표면 바로 아래의 얇은 온도층을 계산하지 않습니다. 칸이 그 층보다 크면 증발량이 크게 어긋납니다. 빠른 계산은 이 설정을 받지 않습니다.', "The thin warm layer under the surface is left to the cells; on cells wider than the layer the evaporation is far off. The fast program refuses this setting.")
    if (heat.liquidT <= heat.boilingT) add('info', 'cold', '액체가 끓는점보다 따뜻하지 않아 액체의 열로는 증발하지 않습니다.', "The liquid is not above its boiling point, so its own heat evaporates nothing.")
    const mixes = heat.mixing ? tankMixingBar(f) : null
    if (mixes === 'renewal') add('error', 'mixingRenewal', '"파도가 수면 아래를 섞음"은 부서지지 않는 수면의 식이라, 수면이 부서질 때 새 액체로 바뀌는 몫도 함께 넣어야 합니다. 둘 중 하나를 바꾸세요.', '"Waves mix the warm layer" is the law of a surface that does not break; new liquid where the surface breaks has to be counted beside it. Change one of the two.')
    else if (mixes === 'layer') add('error', 'mixingLayer', '"파도가 수면 아래를 섞음"은 수면 아래 얇은 온도층을 지난 시간으로 셈할 때만 됩니다.', '"Waves mix the warm layer" needs the thin warm layer under the surface counted by its age.')
    else if (heat.mixing) add('info', 'mixing', '부서지지 않는 파도가 수면 아래 온도층을 섞는 몫을 넣습니다. 작은 탱크에서 잰 아홉 개의 값으로 만든 식이라 배의 탱크에서는 확인되지 않았고, 식을 만들 때 쓰지 않은 실험에서는 훨씬 모자랐습니다. 결과 화면에서 이 몫을 뺀 계산도 함께 돌려 두 값을 보세요. 두 값은 한계가 아니며, 실제 값은 둘보다 클 수 있습니다. 정확한 계산에는 이 식이 없어, 파도가 층을 섞은 계산의 검증은 액체의 움직임만 견주고 증발량은 견주지 않습니다.', 'What waves that do not break mix into the warm layer under the surface is counted. The law is from nine measurements in small tanks and has not been tested in a ship\'s; in an experiment it was not made from it fell far short. Compute it without that too, on the results page, and look at both values. The two are no bounds: the true value can be larger than both. The accurate solver has no such law: where waves did mix the layer, the check compares the motion of the liquid and leaves the evaporated mass out.')
    if (tankTooWarm(f)) add('error', 'tooWarm', `액체가 끓는점보다 ${short(heat.liquidT - heat.boilingT)} K 뜨거워 저절로 끓습니다. 이 계산은 벽에서 끓는 것만 풀고, 액체가 끓는점보다 ${short(heat.bulkSuperheat ?? BULK_SUPERHEAT)} K 넘게 뜨거우면 시작하지 않습니다. 처음 액체 온도를 낮추세요.`, `The liquid is ${short(heat.liquidT - heat.boilingT)} K above boiling and would boil by itself. Boiling is solved at the walls alone, and with liquid more than ${short(heat.bulkSuperheat ?? BULK_SUPERHEAT)} K above boiling the run does not start. Lower the temperature of the liquid at the start.`)
    if (f.wall.kind === 'unstated') add('warning', 'wall', '벽의 온도 조건이 파일에 없습니다. 빠른 계산은 단열로, 정확한 계산은 처음 온도로 고정한 벽으로 풀어 서로 다른 문제가 됩니다. 고쳐서 저장하면 단열로 적습니다.', 'The file states nothing for the walls. The fast program insulates them and the accurate one holds them at their first temperature: two different problems. Saving a change writes them as insulated.')
  }
  const gas = f.closed
  if ((gas || f.buoyancy) && !heat) add('error', 'gasHeat', '밀폐 탱크의 압력과 부력은 온도가 있어야 계산됩니다. 증발을 "계산함"으로 두세요.', 'The pressure of a closed tank and buoyancy come from temperature: switch evaporation on.')
  if (gas) {
    const start = tankGasStart(f)
    if (f.top === 'open') add('error', 'closedOpen', '밀폐 탱크는 위가 막혀 있어야 합니다. "탱크 위"를 막힘으로 바꾸거나 기체 압력을 "일정하게 유지"로 두세요.', 'A closed tank has a closed top: close it, or hold the gas pressure.')
    if (start === null) add('error', 'gasPressure', '직접 정한 유체는 밀폐 탱크의 처음 압력도 적어야 합니다.', "With numbers of your own a closed tank needs the pressure it starts at.")
    else if (gas.vent !== null && gas.vent < start) add('error', 'ventLow', `배기 압력 ${barOf(gas.vent, 4)} bar가 처음 압력 ${barOf(start, 4)} bar보다 낮습니다.`, `The vent's pressure, ${barOf(gas.vent, 4)} bar, is below the one the tank starts at, ${barOf(start, 4)} bar.`)
    const own = tankStatesName(f) ? tankOwnNumbers(f).filter((k) => k === 'gas.rho' || k === 'evaporation.boilingT' || k === 'evaporation.latentHeat') : []
    if (own.length) add('error', 'closedOwn', '밀폐 탱크에서는 증기의 밀도, 끓는점, 증발열이 압력을 따라 바뀌므로 물성표의 값만 씁니다. "자세히"에서 바꾼 값을 되돌리거나 유체를 목록에서 다시 고르세요.', "In a closed tank the vapour's density, the boiling point and the latent heat follow the pressure, by the table alone: undo your own values under Details, or choose the fluid again.")
  }
  if (gas && heat?.layer === 'none') add('error', 'closedLayer', '밀폐 탱크에서는 수면 아래 얇은 온도층을 지난 시간으로 셈해야 합니다. 온도층을 칸에 맡기는 설정은 두 프로그램 모두 받지 않습니다.', 'A closed tank needs the thin warm layer under the surface counted by its age: neither program takes one whose layer is left to the cells.')
  if (f.buoyancy && f.beta === null && !tankStatesName(f)) add('error', 'beta', '직접 정한 유체에 부력을 쓰려면 액체가 열로 불어나는 정도(1/K)를 적어야 합니다.', 'With numbers of your own buoyancy needs how much the liquid expands with heat, 1/K.')
  const sea = f.motion?.sea
  if (sea) {
    if (!sea.rao) add('error', 'noShip', '배의 응답 파일(RAO)을 고르세요. 바다는 배를 거쳐서만 탱크를 흔들고, 이 프로그램은 배를 지어내지 않습니다. 파일이 없으면 계산하지 않습니다.', "Choose the file with the ship's response (RAO). A sea moves a tank through its ship, and no ship is made up here: without the file nothing is run.")
    if (!(sea.Hs > 0) || !(sea.Tp > 0)) add('error', 'sea', '유의 파고와 파도의 주기는 0보다 커야 합니다.', 'The wave height and the peak period must be above zero.')
    if (sea.seed !== null && !(Number.isInteger(sea.seed) && sea.seed >= 0)) add('error', 'seaSeed', '씨앗은 0 이상의 정수입니다.', 'A seed is a whole number, 0 or more.')
    if (sea.gamma !== null && !(sea.gamma >= 1 && sea.gamma <= 10)) add('error', 'seaGamma', '피크의 뾰족한 정도(gamma)는 1에서 10까지입니다.', 'The peakedness (gamma) is 1 to 10.')
    if (sea.duration !== null && !(sea.duration >= f.endTime)) add('error', 'seaShort', '바다를 만드는 시간이 계산하는 시간보다 짧습니다.', 'The sea is made for less time than the run takes.')
  }
  if (f.motion && !f.motion.table && !sea) {
    const all = TANK_MOVES.flatMap((m) => f.motion!.moves[m])
    if (!all.length) add('error', 'still', '움직임을 켰지만 진폭과 주기가 하나도 없습니다.', 'The motion is on and has no amplitude and period.')
    if (all.some((h) => !(h.period > 0))) add('error', 'period', '움직임의 주기는 0보다 커야 합니다.', 'A period must be above zero.')
    if (TANK_MOVES.some((m) => f.motion!.moves[m].length > TANK_MAX_HARMONICS)) add('error', 'harmonics', `한 방향에 겹칠 수 있는 움직임은 ${TANK_MAX_HARMONICS}개까지입니다.`, `One direction takes ${TANK_MAX_HARMONICS} harmonics.`)
    if (f.flat && (['surge', 'pitch', 'yaw'] as const).some((m) => f.motion!.moves[m].length)) add('error', 'flatMotion', '단면으로 풀 때는 좌우 이동, 위아래 이동, 롤만 줄 수 있습니다.', 'A slice takes sway, heave and roll only.')
  }
  // The pressure is solved as that of one room: the program refuses rooms unless each has an open side (THEORY.md 12.6).
  if (tankShutPlates(f).length) {
    if (gas) add('error', 'plateDivides', '구멍 없는 칸막이가 밀폐 탱크를 두 방으로 나눕니다. 프로그램은 기체 압력을 하나로 보기 때문에 이런 탱크를 계산하지 않습니다. 칸막이에 칸 하나보다 큰 구멍을 내거나 크기를 줄이세요.', 'A plate without a hole parts the closed tank into rooms. The program knows one gas at one pressure and does not run such a tank. Give the plate a hole larger than a cell, or make it smaller.')
    else add('error', 'plateDivides', '구멍 없는 칸막이가 탱크를 서로 통하지 않는 방으로 나누고, 그 가운데 사방이 막힌 방이 있습니다. 프로그램은 압력을 한 방처럼 풀기 때문에 이런 탱크를 계산하지 않습니다. 칸막이에 칸 하나보다 큰 구멍을 내면 방이 이어집니다. 세운 칸막이라면 탱크 위를 열어도 됩니다.', 'A plate parts the tank into rooms that share no opening, one or more of them closed all round. The pressure is solved as that of one room, so the program does not run it. A hole in the plate, of a cell or more, joins them; with upright plates an open top does too.')
  }
  else if (tankMayShut(f)) add('warning', 'plateDivides', '구멍 없는 칸막이가 둥근 탱크를 서로 통하지 않는 방으로 나눕니다. 방마다 열린 위쪽에 닿는지는 칸에 달려 있고, 닿지 않는 방이 있으면 프로그램이 계산을 시작하지 않습니다. 칸막이에 칸 하나보다 큰 구멍을 내면 방이 이어집니다.', 'A plate without a hole parts the round tank into rooms that share no opening. Whether each of them reaches the open top depends on the cells; where one does not, the program refuses the tank as it starts. A hole in the plate, of a cell or more, joins them.')
  if (f.points.length > TANK_MAX_POINTS) add('error', 'pointMany', `압력을 재는 점은 ${TANK_MAX_POINTS}개까지입니다.`, `The program takes ${TANK_MAX_POINTS} pressure points.`)
  f.points.forEach((p, i) => {
    if (!isPointName(p.name)) add('error', 'pointName', `압력을 재는 점 ${i + 1}: 이름은 띄어쓰기 없이 글자, 숫자, 밑줄(_)로 적으세요.`, `Pressure point ${i + 1}: its name takes letters, digits and _, without spaces.`)
    else if (f.points.findIndex((o) => o.name === p.name) < i) add('error', 'pointTwice', `압력을 재는 점 두 개의 이름이 같습니다: "${p.name}". 이름은 서로 달라야 합니다.`, `The name "${p.name}" is given to two pressure points.`)
    if (!ext.every((v) => v > 0) || f.cells.some((n) => !(n > 0))) return
    const q = tankPointNear(f, p.at)
    if (q.is === 'far') add('error', 'pointFar', `압력을 재는 점 "${p.name}"의 자리가 가장 가까운 벽에서 ${short(q.distance)} m 떨어져 있습니다. 한 칸(${short(q.limit)} m)보다 멀면 계산하지 않습니다. 압력은 벽에서만 나오니 벽을 골라 놓으세요.`, `The pressure point "${p.name}" is ${short(q.distance)} m from the nearest wall, more than a cell (${short(q.limit)} m), and the program refuses it: the pressure is given at the walls. Choose a wall for it.`)
    else if (q.is === 'maybe') add('warning', 'pointFar', `압력을 재는 점 "${p.name}"의 자리가 벽에서 ${short(q.distance)} m 떨어져 있어 한 칸(${short(q.limit)} m)보다 멉니다. 프로그램이 받지 않을 수 있습니다. 벽을 골라 놓으세요.`, `The pressure point "${p.name}" is ${short(q.distance)} m from the wall, more than a cell (${short(q.limit)} m): the program may refuse it. Choose a wall for it.`)
  })
  if (out.some((n) => n.level === 'error')) return out

  const own = tankOwnPeriods(f, counted)
  for (const r of tankResonances(f, counted).filter((r) => r.near)) {
    const [ko, en] = MOVE_WORDS[r.move]
    add('warning', 'resonance', `${ko} 주기 ${short(r.period)} s가 액체의 고유 주기 ${short(r.own)} s와 20 % 안으로 가깝습니다. 출렁임이 크게 자랄 수 있습니다.`, `The ${en} period, ${short(r.period)} s, is within 20 % of the liquid's own, ${short(r.own)} s: the sloshing can grow large.`)
  }
  const brief = tankShortRun(f, counted)
  if (brief) add('warning', 'shortRun', `계산하는 시간 ${short(f.endTime)} s가 액체의 고유 주기 ${short(brief.own)} s의 다섯 배보다 짧습니다. 출렁임이 다 자라기 전에 끝나므로 결과로 말할 수 있는 것이 적습니다. ${brief.end} s 이상이면 됩니다.`, `The run, ${short(f.endTime)} s, is shorter than five of the liquid's own periods of ${short(brief.own)} s: it ends before the sloshing has grown and says little. ${brief.end} s or more would do.`)
  if (sea) {
    for (const [T, ko, en] of [[own.along, '앞뒤', 'fore and aft'], [own.across, '좌우', 'from side to side']] as const) {
      if (T !== null && Math.abs(sea.Tp / T - 1) <= TANK_RESONANCE) add('warning', 'seaNear', `파도의 피크 주기 ${short(sea.Tp)} s가 액체가 ${ko}로 출렁이는 주기 ${short(T)} s와 20 % 안으로 가깝습니다. 출렁임이 크게 자랄 수 있습니다.`, `The sea's peak period, ${short(sea.Tp)} s, is within 20 % of the liquid's own ${en}, ${short(T)} s: the sloshing can grow large.`)
    }
    if (f.endTime < TANK_SEA_PEAKS * sea.Tp * (1 - 1e-9)) add('warning', 'seaPeaks', `계산하는 시간이 파도의 피크 주기 ${short(f.endTime / sea.Tp)}개입니다. ${TANK_SEA_PEAKS}개(${short(TANK_SEA_PEAKS * sea.Tp)} s)보다 짧으면 가장 큰 값이 이 바다의 가장 큰 값이 아니니 믿지 마세요.`, `The run is ${short(f.endTime / sea.Tp)} peak periods long. Under ${TANK_SEA_PEAKS} (${short(TANK_SEA_PEAKS * sea.Tp)} s) its largest values are not those of this sea: do not trust them.`)
    if (!tankChecksFine(f)) add('info', 'seaFast', '바다는 빠른 계산만 직접 풉니다. "검증"은 만든 움직임을 표로 적어 정확한 계산에도 주므로 두 계산을 견줄 수 있습니다.', 'The fast program alone solves a sea. "Check" writes the motion as a table for the accurate one, so the two can be compared.')
  }
  if (f.motion?.table) add('info', 'table', '표로 준 움직임은 고유 주기와 견주지 않습니다.', "A motion from a table is not compared with the liquid's own period.")
  const offer = tankPressureOffer(f)
  if (offer === 'cartesianMG' && knows.single && f.top === 'closed' && !tankNeedsFast(f, knows.gas)) add('warning', 'singleShut', '이 컴퓨터의 정확한 계산은 단정밀도 판입니다. 사방이 막힌 탱크를 파일에 적힌 압력 풀이 방법(DIC)으로 풀면 가만히 있는 액체가 저절로 움직이고 온도가 틀립니다. cartesianMG로 바꾸세요. 파일에서 한 단어만 바뀝니다.', 'The accurate solver of this computer is the single-precision build. With the way the file solves the pressure (DIC) liquid at rest in a tank closed all round starts to move by itself there, and the temperatures are wrong. Change it to cartesianMG: one word of the file.')
  else if (offer === 'cartesianMG' && !tankNeedsFast(f, knows.gas)) {
    const [now, then] = [tankCost(f, 0, speeds).accurate, tankCost(withTankPreconditioner(f, offer), 0, speeds).accurate]
    const [ko, en] = (['ko', 'en'] as const).map((l) => [now, then].map((c) => tankTimeRange(c, l)))
    add('info', 'pressureFaster', `이 탱크는 칸막이 없는 상자라 압력을 더 빨리 푸는 방법(cartesianMG)을 쓸 수 있습니다. "정확하게"의 예상 시간: ${ko[0]} → ${ko[1]}. 답은 파일에 적힌 허용 오차 안에서 같고, 파일에서 한 단어만 바뀝니다.`, `This tank is a box without plates, so its pressure can be solved in a faster way (cartesianMG). The time told for "Accurate" goes from ${en[0]} to ${en[1]}, and the answer is the same to the tolerance in the file. One word of the file changes.`)
  }
  if (offer === 'DIC') add('warning', 'pressureUnfit', '파일에 적힌 압력 풀이 방법(cartesianMG)은 칸막이 없는 상자 탱크에만 맞습니다. 이 모양에서는 ofgpu-vof가 받지 않으니 DIC로 바꾸세요. "빠르게"는 이 값을 읽지 않습니다.', 'The way the file solves the pressure (cartesianMG) fits a box without plates alone. In this shape ofgpu-vof refuses it: change it to DIC. "Fast" does not read it.')
  if (!knows.names && tankNamedBar(f)) add('info', 'named', '이 파일은 유체를 이름과 압력으로 적었는데(vof.fluid), 이 컴퓨터의 ofgpu-vof는 이름을 모르는 옛 판입니다. "빠르게"와 "검증"은 그대로 됩니다. "정확하게"는 ofgpu-vof를 새로 빌드하거나 유체를 숫자로 바꿔 써야 됩니다.', 'This file states its fluid by name and pressure (vof.fluid), and the ofgpu-vof on this computer is an older one that does not know the name. "Fast" and "Check" work as they are. For "Accurate", build ofgpu-vof anew or write the numbers.')
  if (own.counted ? own.plain.length > 1 : f.baffles.length) {
    const [ko, en] = own.counted ? [` 칸막이가 있으면 더 길고, 가장 긴 고유 주기는 ${short(own.longest!)} s입니다.`, ` With them it is longer: the longest is ${short(own.longest!)} s.`] : ['', '']
    add('info', 'platesPeriod', `고유 주기는 칸막이가 없는 탱크의 값입니다.${ko}`, `The liquid's own period is that of the tank without its baffles.${en}`)
  }
  else if (own.plain.length) {
    const [ko, en] = own.plain[0] === 'along' ? ['앞뒤', 'fore and aft'] : ['좌우', 'from side to side']
    add('info', 'platesPeriod', `액체가 ${ko}로 출렁이는 고유 주기는 칸막이가 없는 탱크의 값입니다. 칸막이가 있으면 더 길고, 가장 긴 고유 주기는 ${short(own.longest!)} s입니다.`, `The liquid's own period ${en} is that of the tank without its baffles; with them it is longer. The longest of all is ${short(own.longest!)} s.`)
  } else if (own.counted) add('info', 'platesCounted', '고유 주기는 칸막이까지 넣고 프로그램이 셈한 값입니다.', "The liquid's own period is the program's, with the baffles counted.")
  const bar = tankAccurateBar(f, knows.gas)
  if (bar === 'closed') add('info', 'closed', '밀폐 탱크는 여기서 빠른 계산만 풉니다. 이 컴퓨터의 ofgpu-vof는 기체 압력이 일정하다고 보는 옛 판입니다. 새로 빌드하면 "정확하게"로도 풉니다. 검증은 칸을 더 잘게 나눈 빠른 계산과 견줍니다. 이것은 칸 크기를 보는 검사이지 다른 프로그램의 확인이 아닙니다.', 'Only the fast program runs a closed tank here: the ofgpu-vof on this computer is an older one that holds the pressure of the gas. Build it anew and "Accurate" runs the tank too. The check compares the fast program with itself on finer cells: a test of the cells, not a second opinion.')
  else if (bar === 'buoyancy') add('info', 'buoyancy', '부력은 여기서 빠른 계산에만 있습니다. 이 컴퓨터의 ofgpu-vof는 부력을 모르는 옛 판입니다. 새로 빌드하면 "정확하게"로도 풉니다. 검증은 칸을 더 잘게 나눈 빠른 계산과 견줍니다. 이것은 칸 크기를 보는 검사이지 다른 프로그램의 확인이 아닙니다.', 'Only the fast program has buoyancy here: the ofgpu-vof on this computer is an older one without it. Build it anew and "Accurate" runs the tank too. The check compares the fast program with itself on finer cells: a test of the cells, not a second opinion.')
  else if (!bar && (gas || f.buoyancy)) {
    const [ko, en] = gas ? ['밀폐 탱크', 'a closed tank'] : ['부력', 'buoyancy']
    add('info', gas ? 'closed' : 'buoyancy', `${ko}${gas ? '는' : '은'} "빠르게"와 "정확하게"가 모두 풉니다. 다만 "검증"은 아직 칸을 더 잘게 나눈 빠른 계산과 견줍니다. 이것은 칸 크기를 보는 검사이지 다른 프로그램의 확인이 아닙니다. 두 프로그램을 견주려면 둘 다 돌리고 결과 화면에서 직접 나란히 보세요.${gas ? ' 살살 흔든 탱크에서는 압력이 오른 폭이 0.3 % 안에서 같았지만, 수면이 부서지면 절반 넘게 달랐습니다.' : ''}`, `Both "Fast" and "Accurate" run ${en}. "Check" still compares the fast program with itself on finer cells: a test of the cells, not a second opinion. To compare the two programs run both and look at the results side by side yourself.${gas ? ' In a tank rolled gently the pressure rose by the same to 0.3 %; where the surface broke the rise differed by half and more.' : ''}`)
  }
  if (bar === 'walls') add('info', 'walls', '이런 벽은 빠른 계산만 풉니다. 검증은 칸을 더 잘게 나눈 빠른 계산과 견줍니다. 이것은 칸 크기를 보는 검사이지 다른 프로그램의 확인이 아닙니다.', 'Only the fast program knows such walls. The check compares it with itself on finer cells: a test of the cells, not a second opinion.')
  if (heat && !gas && f.wall.kind === 'flux' && f.wall.q !== 0 && !bar) add('warning', 'fluxNotAccurate', '기체 압력을 일정하게 둔 탱크에서는 정확한 계산이 벽으로 들어오는 열(W/m2)을 넣지 않고 단열로 풉니다. 이 열은 "빠르게"만 넣으므로 두 계산은 서로 다른 문제입니다. 밀폐 탱크에서는 둘 다 넣습니다.', 'In a tank whose pressure is held the accurate program leaves out the heat stated through the walls (W/m2) and insulates them. "Fast" alone counts it, so the two solve different problems. In a closed tank both count it.')
  const byTime = isWallFastOnly(f.wall) && !('layer' in f.wall && f.wall.layer === 'none')
  if (f.buoyancy && !byTime) add('info', 'buoyancyWall', '벽 옆의 흐름은 칸보다 훨씬 얇습니다. 흐름의 방향과 온도층은 나오지만 벽이 전하는 열의 크기는 믿지 마세요.', 'The flow along a wall is far thinner than a cell: the direction of the flow and the layers of temperature come out, the heat a wall passes does not.')
  const limits = tankWallLimits(f)
  const boiling = heat?.boiling === true
  const above = limits.boils === null ? '' : short(limits.boils, 2)
  if (limits.boils !== null && !boiling) {
    const cannot = tankBoilingBar(f) === 'fluid'
    add('warning', 'wallBoils', `액체에 닿는 벽이 끓는점보다 최대 ${above} K 뜨거워, 벽에서 액체가 끓으며 가져가는 열이 얇은 온도층이 전하는 열보다 많습니다. 이 계산은 끓음을 넣지 않아 벽에서 들어오는 열이나 증발량이 실제보다 적게 나옵니다. ${cannot ? '끓음을 넣으려면 유체를 목록에서 고르세요. 직접 정한 값으로는 계산하지 못합니다.' : '"벽에서 끓기"를 "계산함"으로 두세요.'}`, `Where liquid touches it the wall is up to ${above} K above boiling, and liquid boiling at it takes more heat than the thin layer conducts. Boiling is left out here: the heat from the walls or the evaporated mass comes out too small. ${cannot ? 'To include it take the fluid from the list; numbers of your own do not do.' : 'Set "Boiling at the walls" to "Computed".'}`)
  }
  if (boiling) {
    const untried = f.fluid && (f.fluid.name === 'methane' || f.fluid.name === 'carbonDioxide')
    add('warning', 'boilingCurve', `벽에서 끓는 열은 두세 배까지 틀릴 수 있습니다. 문헌에서 잰 값들이 그만큼 흩어져 있고, 벽의 거칠기와 방향은 계산에 없습니다.${untried ? ' 이 유체는 잰 값과 견주어 본 적도 없습니다.' : ''}`, `The heat of boiling at the walls may be wrong by a factor of two or three: measurements scatter that much, and the roughness and the direction of the wall are not in the calculation.${untried ? ' For this fluid there is no comparison with measurements at all.' : ''}`)
    if (gas && gas.vent !== tankGasStart(f)) add('warning', 'boilingCells', '압력이 오르는 밀폐 탱크에서는 벽에서 끓은 양과 압력이 칸 크기에 따라 달라집니다. 1.2 m 질소 탱크를 길이 방향 24, 48, 96칸으로 풀면 끓은 양이 403, 511, 592 g, 압력 상승이 0.33, 0.41, 0.46 bar였습니다. 값을 쓰기 전에 "검증"(칸을 더 잘게 나눈 계산)으로 확인하세요. 벽에서 나온 열은 2 % 안에서 같았습니다.', 'In a closed tank whose pressure rises, the mass that boils at the walls and the pressure depend on the cells. A nitrogen tank of 1.2 m on 24, 48 and 96 cells along its length boiled 403, 511 and 592 g, and the pressure rose by 0.33, 0.41 and 0.46 bar. Run the check, which takes finer cells, before you use a figure. The heat from the walls was the same to 2 %.')
  }
  // Where a held wall boils, the curve and not the layer sets its heat.
  if (limits.thins !== null && !(boiling && limits.boils !== null && f.wall.kind === 'temperature')) add('warning', 'wallThins', `벽을 따라 데워진 액체가 오르는 흐름은 계산에 없습니다. 이 탱크에서는 약 ${short(limits.thins, 2)}초부터(어림) 벽에서 들어오는 열이 실제보다 적고, 길게 계산할수록 더 적습니다.`, `Liquid that rises along the warm wall is not in the calculation. In this tank the heat from the wall is too small from about ${short(limits.thins, 2)} s on (an estimate), the more the longer the run.`)
  if (limits.dry) add('warning', 'wallDry', '기체에 닿은 마른 벽에서는 들어오는 열이 실제보다 적을 수 있습니다. 벽 옆에서 기체가 도는 흐름이 계산에 없기 때문입니다.', 'Where the wall is dry its heat may be too small: the gas that stirs beside it is not in the calculation.')
  if (bar === 'sealed') add('info', 'sealed', '위가 막힌 탱크의 증발은 빠른 계산만 풉니다. 이때 압력은 일정하다고 봅니다. 압력이 오르는 것을 보려면 기체 압력을 "밀폐"로 바꾸세요. 정확한 계산은 증기가 빠져나갈 곳이 있어야 하므로, 견주려면 "탱크 위"를 열림으로 바꾸세요.', 'Only the fast program evaporates under a closed top, and it holds the pressure. To see the pressure rise, set the gas pressure to "Closed tank". The accurate program needs a way out for the vapour: to compare with it, open the top.')
  if (bar === 'shape') add('info', 'shape', '정확한 계산 프로그램은 이 탱크 모양이나 칸막이를 모릅니다. 빠른 계산만 됩니다. 검증은 칸을 더 잘게 나눈 빠른 계산과 견줍니다.', 'The accurate program does not know this shape or these baffles: only the fast one runs it, and is checked against itself on finer cells.')
  if (f.flat) add('info', 'slice', `두께 ${short(ext[0])} m인 단면의 값입니다. 질량(kg)도 이 두께만큼의 양입니다.`, `A slice ${short(ext[0])} m thick: masses (kg) are those of the slice.`)
  if (f.level !== null) {
    const h = ext[2] / f.cells[2]
    const off = Math.abs(f.level / h - Math.round(f.level / h))
    const face = short(Math.min(Math.max(Math.round(f.level / h), 1), f.cells[2] - 1) * h, 6)
    // A cell is filled when its centre lies in the liquid: with the level on the centres, rounding decides cell by cell.
    if (off > 0.49 && !tankNeedsFast(f, knows.gas)) add('warning', 'levelMiddle', `액체 높이 ${short(f.level)} m가 칸의 한가운데(칸 ${short(h * 1000)} mm)입니다. 정확한 계산은 칸을 통째로 채우므로 이때 수면이 고르지 않게 시작합니다. 높이를 ${face} m로 두면 칸의 면에서 끝나고 두 계산의 액체 양이 같습니다.`, `The level, ${short(f.level)} m, runs through the middle of the cells (${short(h * 1000)} mm): the accurate program fills whole cells and then starts with an uneven surface. A level of ${face} m ends on a cell face and gives both programs the same amount of liquid.`)
    else if (off > 0.01 && !tankNeedsFast(f, knows.gas)) add('info', 'levelCells', `액체 높이가 칸(${short(h * 1000)} mm) 안에 있습니다. 정확한 계산은 칸을 통째로 채우고 빠른 계산은 일부만 채워서 두 계산의 액체 양이 조금 다릅니다. 높이를 ${face} m로 두면 칸의 면에서 끝나 같아집니다.`, `The level lies inside a cell (${short(h * 1000)} mm): the accurate program fills whole cells and the fast one a part of them, so they start with slightly different amounts of liquid. A level of ${face} m ends on a cell face and makes them equal.`)
  }
  if (total > 5e7) add('warning', 'many', '칸이 5천만 개를 넘습니다. 그래픽카드 메모리가 모자랄 수 있습니다.', 'More than 50 million cells: the card may run out of memory.')
  return out
}

/** The fast program alone runs this tank. `gas` as below. */
export const tankNeedsFast = (f: TankForm, gas = true): boolean => tankAccurateBar(f, gas) !== null

/** `ofgpu-ultrafast verify -with ofgpu-vof` refuses this tank, and the check is one of the cells (-fine): what ofgpu-vof does not run, and a closed or buoyant tank, which it does run (docs/17 C609). */
export const tankChecksFine = (f: TankForm): boolean => tankAccurateBar(f, false) !== null

/** An ofgpu-vof from before SPEC-LIT 20.20 does not know a fluid's name: it runs this tank anew built, or with the numbers written out. */
export const tankNamedBar = (f: TankForm): boolean => f.fluid?.named === true && !tankAccurateBar(f, false)

/** ofgpu-vof does not read vof.phaseChange.mixing; `verify` takes it out and leaves the evaporated mass unjudged. */
export const tankMixesBar = (f: TankForm): boolean => f.evaporation?.mixing === true && !tankAccurateBar(f)

/** Why ofgpu-vof refuses this tank: it knows no wall with a history or boiling, reads no vof.tank, and evaporates only where a side lets the vapour out or the gas has a pressure of its own. `gas` false: one from before SPEC-LIT 20.21, which knows neither a closed tank nor buoyancy. */
export function tankAccurateBar(f: TankForm, gas = true): 'closed' | 'buoyancy' | 'walls' | 'shape' | 'sealed' | null {
  if (!gas && f.closed) return 'closed'
  if (!gas && f.buoyancy) return 'buoyancy'
  if (f.evaporation && (f.evaporation.boiling || isWallFastOnly(f.wall))) return 'walls'
  if (f.shape !== 'box' || f.baffles.length > 0) return 'shape'
  return f.evaporation && f.top === 'closed' && !f.closed ? 'sealed' : null
}

/** The runs that tell of the next "Accurate" of this tank, which goes with -graph or without: those of its own kind, and for one with it, where there is none, those without. */
export function tankSpeeds(f: TankForm, speeds: readonly RunSpeed[], graph: boolean): RunSpeed[] {
  const of = (g: boolean) => speeds.filter((s) => s.program === 'ofgpu-vof' && (s.tank?.graph ?? false) === g)
  const kind = { round: f.shape !== 'box' || f.baffles.length > 0, heat: f.evaporation !== null }
  const measured = graph && speedsLike(of(true), 'ofgpu-vof', kind, f.cells[0] * f.cells[1] * f.cells[2]).length > 0
  return [...speeds.filter((s) => s.program !== 'ofgpu-vof'), ...of(measured)]
}

/** The form in a few lines for the agent: sizes, amounts and periods, computed. `gas`: the ofgpu-vof here runs a closed tank and buoyancy. */
export function tankSummary(f: TankForm, speeds: readonly RunSpeed[] = [], counted?: TankOwn | null, gas = true): Record<string, unknown> {
  const whole = tankVolume(f, tankExtent(f)[2])
  const filled = f.level === null ? null : tankVolume(f, f.level)
  const own = tankOwnPeriods(f, counted)
  const cost = tankCost(f, 0, speeds)
  const told = (c: TankCostRange) => (c.measured ? { quickest: Number(c.quiet.toPrecision(2)), slowest: Number(c.busy.toPrecision(2)), from: 'earlier runs of this program on this kind of tank, measured on this computer' } : { onAQuietCard: Number(c.quiet.toPrecision(2)), onABusyCard: Number(c.busy.toPrecision(2)) })
  return {
    extentAlongAcrossUp_m: tankExtent(f), tankVolume_m3: Number(whole.toPrecision(5)), liquidVolume_m3: filled === null ? null : Number(filled.toPrecision(5)),
    fillPercentOfVolume: filled === null ? null : Number(((100 * filled) / whole).toPrecision(4)), liquidMass_kg: filled === null ? null : Number((filled * f.liquid.rho).toPrecision(5)),
    cells: cost.cells, cellSize_m: tankCellSize(f).map((v) => Number(v.toPrecision(4))),
    ownPeriod_s: { along: own.along && Number(own.along.toPrecision(4)), across: own.across && Number(own.across.toPrecision(4)), ...(f.baffles.length ? { longest: own.longest && Number(own.longest.toPrecision(4)), plates: own.counted ? (own.plain.length ? `counted by ofgpu-ultrafast in the longest; left out ${own.plain.join(' and ')}, where it is longer than this` : 'counted, by ofgpu-ultrafast') : 'left out: with them it is longer' } : {}) },
    estimatedWallTime_s: { fast: { ...told(cost.fast), ifTheSurfaceBreaks: `up to ${TANK_BREAKING} times as long; it cannot be known before the run` }, accurate: tankNeedsFast(f, gas) ? null : told(cost.accurate), pressureSolver: f.pressureSolver?.preconditioner ?? null, note: 'rough estimates; where they are not said to be of this computer, from speeds measured on an RTX 5070 Ti; accurate: the two ends of a range, say both' },
    fluid: tankFluidOf(f) ?? 'custom', ...(f.fluid && tankFluidOf(f) === f.fluid.name ? { pressure_bar: barOf(f.fluid.pressure), boilingT_K: f.fluid.TSat, fluidByNameInCase: f.fluid.named, numbersNotOfTheTable: tankOwnNumbers(f) } : {}),
    gasPressure: f.closed ? { closed: true, start_bar: tankGasStart(f) && barOf(tankGasStart(f)!), vent_bar: f.closed.vent && barOf(f.closed.vent) } : 'held', buoyancy: f.buoyancy, wallBoiling: f.evaporation?.boiling ? { computed: true, liquidMayBeAboveBoiling_K: f.evaporation.bulkSuperheat ?? BULK_SUPERHEAT } : { computed: false, cannotBecause: tankBoilingBar(f) }, waveMixing: f.evaporation?.mixing ? { computed: true, onlyFastSolver: true } : { computed: false, cannotBecause: tankMixingBar(f) }, onlyFastSolver: tankAccurateBar(f, gas), checkedAgainst: tankChecksFine(f) ? 'the fast solver on finer cells' : 'ofgpu-vof', ...(f.motion?.sea ? { sea: { lengthInPeakPeriods: Number((f.endTime / f.motion.sea.Tp).toPrecision(3)), wavesCome: tankSeaFrom(f.motion.sea.heading, 'en'), accurateAlone: 'no: only ofgpu-ultrafast-verify hands ofgpu-vof this motion, as a table' } } : {}),
    loads: f.loads ? { computed: true, momentsAbout_m: f.loads.about ?? f.motion?.pivot ?? [0, 0, tidy(tankExtent(f)[2] / 2)] } : { computed: false }, pressurePoints: f.points,
  }
}

/** The motion of a tank whose ship is in this sea; what the sea had besides stays. */
export function withTankSea(f: TankForm, sea: Partial<TankSea>): NonNullable<TankForm['motion']> {
  const had = f.motion?.sea ?? { Hs: 3, Tp: 9, heading: 90, rao: null, seed: 1, gamma: null, duration: null, ramp: null }
  return { pivot: f.motion?.pivot ?? [0, 0, 0], ramp: 0, table: null, sea: { ...had, ...sea }, moves: noMoves() }
}

/** A plain box of the tank's size with the same motion and end time: all that the program's words about a sea depend on. */
export const tankSeaProbe = (f: TankForm, rao: string): string => {
  const plain = newTankForm()
  const [l, w, h] = tankExtent(f)
  return newTankCase({ ...plain, name: 'sea', flat: f.flat, size: [l, w, h], level: h / 2, cells: [f.flat ? 1 : 16, 16, 16], evaporation: null, loads: null, endTime: f.endTime, motion: { ...f.motion!, sea: { ...f.motion!.sea!, rao } } })
}

// ---------------------------------------------------------------------------
// tankHistory.csv
// ---------------------------------------------------------------------------

export interface TankHistory {
  columns: string[]
  /** One value per column; null where the program left it empty. */
  rows: Array<Array<number | null>>
  /** Rows in the file, which `rows` may be thinned from. */
  total: number
}

/** The table as the program wrote it. A last line without its end (a run still writing) is left out. */
export function parseTankHistory(text: string): TankHistory {
  const lines = text.split('\n')
  if (lines.length < 2) return { columns: [], rows: [], total: 0 }
  lines.pop()
  const columns = lines[0].trim().split(',')
  const rows = lines.slice(1).map((l) => l.trim().split(',').map((v) => (v === '' || !Number.isFinite(Number(v)) ? null : Number(v)))).filter((r) => r.length === columns.length)
  return { columns, rows, total: rows.length }
}

/** At most about `max` of the rows, each as it is in the file: from every stretch the first, and the lowest and highest of the columns named. */
export function thinTankHistory(h: TankHistory, max: number, keep: readonly string[] = ['cx', 'cy', 'cz', 'interfaceArea', 'liquidMassRate', 'p0', 'gasTemperature', 'ventRate', 'wallHeat', 'wallTemperature']): TankHistory {
  const cols = keep.map((k) => h.columns.indexOf(k)).filter((i) => i >= 0)
  if (h.rows.length <= max) return h
  const parts = Math.max(1, Math.floor(max / (1 + 2 * cols.length)))
  const pick = new Set<number>([h.rows.length - 1])
  for (let p = 0; p < parts; p++) {
    const [a, b] = [Math.floor((p * h.rows.length) / parts), Math.floor(((p + 1) * h.rows.length) / parts)]
    pick.add(a)
    for (const c of cols) {
      let [lo, hi] = [a, a]
      for (let i = a; i < b; i++) {
        if ((h.rows[i][c] ?? 0) < (h.rows[lo][c] ?? 0)) lo = i
        if ((h.rows[i][c] ?? 0) > (h.rows[hi][c] ?? 0)) hi = i
      }
      pick.add(lo)
      pick.add(hi)
    }
  }
  return { ...h, rows: [...pick].sort((a, b) => a - b).map((i) => h.rows[i]) }
}

/** The lines of a run's log that a reader of its numbers must see, as the program wrote them. */
export function tankRunWords(log: readonly string[]): { said: string[]; broke: boolean | null } {
  const said = log.map((l) => l.trim()).filter((l) => /^(evaporated:? |liquid volume: |the surface (broke|did not break|passes)|liquid left through|boil-off: |vent: |note: |loads: |forceBalance: )/.test(l) || /\bNOT applied\b/.test(l) || /^warning/i.test(l))
  const broke = said.some((l) => l.startsWith('the surface broke')) ? true : said.some((l) => l.startsWith('the surface did not break')) ? false : null
  return { said: [...new Set(said)].slice(0, 40), broke }
}
