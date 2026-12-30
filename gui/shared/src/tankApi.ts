// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// What the server answers about a tank (GUI-02): its form, and the results of its runs on disk.
import type { RunPrecision } from './protocol'
import type { Vec3 } from './viewerCommands'
import type { TankForm, TankHistory, TankNote } from './tank'
import type { TankOwn } from './tankOwn'
import type { TankBoilOff } from './tankGas'
import type { TankWallHeat } from './tankWalls'
import type { TankLoads, TankPressures } from './tankLoads'
import type { TankMade } from './tankProgram'
import type { TankBegun } from './tankExamples'
import type { TankStill } from './tankStill'
import type { TankMixed, TankWays } from './tankMixing'
import type { TankFluidRange, TankSaturated, TankWords } from './tankFluid'

/** The program's own `-check` of the saved file; `ran` false says why there was none. */
export interface TankCheck {
  ran: boolean
  ok: boolean
  lines: string[]
}

/** The liquid's own periods with the plates; null: no plates, no program, or it gives none. */
export interface TankOwnReply {
  own: TankOwn | null
}

export interface TankCaseReply {
  path: string
  hash: string
  form: TankForm | null
  /** Why the form cannot show this case; the file itself is then the way to edit it. */
  reason: string | null
  /** The same in Korean, where the reason is the fluid the case names. */
  reasonKo: string | null
  notes: TankNote[]
  summary: Record<string, unknown> | null
  /** The example that the comment on top of the case names; null for one that began as anything else. */
  begunFrom: TankBegun | null
  /** Programs built on this machine. */
  fast: boolean
  accurate: boolean
  /** The build of ofgpu-vof that `accurate`, `accurateNames` and `accurateGas` speak of; a run that is to be that one says so. */
  accuratePrecision: RunPrecision
  /** That ofgpu-vof reads a fluid's name (SPEC-LIT 20.20); false only of an older one that says it does not. */
  accurateNames: boolean
  /** It runs a closed tank and buoyancy (SPEC-LIT 20.21); false only of an older one that does not know the keys. */
  accurateGas: boolean
  /** What this file is without and ofgpu-vof needs, by key; none for a case made here. */
  accurateLacks: string[]
  /** "Accurate" goes with -graph: that build has the option and takes this case with it. */
  accurateGraph: boolean
}

export interface TankSaveReply extends TankCaseReply {
  created: boolean
  /** Changed places, as JSON pointers; none = the file was left as it is. */
  edited: string[]
  schemaErrors: Array<{ pointer: string; message: string }>
  check: TankCheck
}

/** The fluid table (GUI-04): the fluids, and one of them at the pressure asked for or the program's refusal. All null: no program here that knows them. */
export interface TankFluidReply {
  ranges: TankFluidRange[] | null
  table: TankSaturated | null
  words: TankWords | null
}

export type TankResultKind = 'fast' | 'accurate'

export interface TankResult {
  kind: TankResultKind
  /** The folder and the table the numbers are read from. */
  dir: string
  source: string
  history: TankHistory
  /** Last time in the table and the time the run was to reach, s. */
  reached: number
  endTime: number | null
  /** The run is still going, ended early, or came to its end. */
  state: 'running' | 'stopped' | 'whole'
  runId: string | null
  /** The case was saved after this run began. */
  stale: boolean
  /** The version of ofgpu-ultrafast that made it; null for ofgpu-vof. */
  made: TankMade | null
  /** Lines of the run's own log that go with its numbers. */
  said: string[]
  /** Whether the surface broke; null when the program does not say. */
  broke: boolean | null
  /** It did not, but lost more than half of what a wave that holds may lose (`breakingRatio`); of files without that column false. */
  nearBreaking: boolean
  /** A shut tank whose surface was whole for most of the time: its pressure needs TANK_GENTLE_PRESSURE beside it. */
  gentle: boolean
  /** What waves that do not break mixed into the layer; null for a run without that law, or by a program too old to know it. */
  mixing: TankMixed | null
  /** Liquid at the start by the table's volume and the case's density, kg; null when the case states none. */
  liquidMass: number | null
  /** The liquid lost as a rate a day, with the words that must stand beside it; null when none was, or it cannot be said. */
  boilOff: TankBoilOff | null
  /** The heat of walls that have a history, over the run; null when the case has none. */
  walls: TankWallHeat | null
  /** The force on the tank and its walls, and the pressure at the points of the case; null when the run was not asked for them. */
  loads: TankLoads | null
  pressures: TankPressures | null
  /** Something the 3-D viewer opens, or null. */
  viewer: string | null
}

export interface TankVerify {
  dir: string
  source: string
  markdown: string
  /** The report's own line with the verdict. */
  verdict: string
  stale: boolean
  /** The version of ofgpu-ultrafast that was checked. */
  made: TankMade
  /** The two runs that were compared. */
  runs: TankResult[]
  /** The evaporated mass was left out because the fast run had vof.phaseChange.mixing: TANK_MIXING_WITHHELD says so. */
  mixingWithheld: boolean
}

/** A baffle in the case's own coordinates. */
export interface TankPlate {
  axis: 'x' | 'y' | 'z'
  position: number
  min: Vec3 | null
  max: Vec3 | null
  holes: Array<{ centre: Vec3; radius: number } | { min: Vec3; max: Vec3 }>
}

export interface TankResultsReply {
  path: string
  /** Which of x, y, z (0..2) is along the ship, across it and up. */
  axes: [number, number, number]
  /** A slice has no way along the ship. */
  flat: boolean
  /** The liquid's name in the case: its fraction is the field `alpha.<name>`. */
  liquid: string | null
  /** The case states a tank of its own inside the block (vof.tank): ofgpu-ultrafast then writes the field `open`. */
  shaped: boolean
  plates: TankPlate[]
  /** In a tank with plates: whether the own period that the hits and the balance of the forces go by has them in it; null without plates. */
  ownPeriod: 'counted' | 'plain' | null
  results: TankResult[]
  verify: TankVerify | null
  /** The fast run beside the same tank standing still; null where that is no question: no motion, no evaporation, no fast run. */
  still: TankStill | null
  /** Its evaporation with vof.phaseChange.mixing and without; null as `still`, and where the program would not take the key. */
  ways: TankWays | null
}
