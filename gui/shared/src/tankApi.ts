// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// What the server answers about a tank (GUI-02): its form, and the results of its runs on disk.
import type { TankForm, TankHistory, TankNote } from './tank'

/** The program's own `-check` of the saved file; `ran` false says why there was none. */
export interface TankCheck {
  ran: boolean
  ok: boolean
  lines: string[]
}

export interface TankCaseReply {
  path: string
  hash: string
  form: TankForm | null
  /** Why the form cannot show this case; the file itself is then the way to edit it. */
  reason: string | null
  notes: TankNote[]
  summary: Record<string, unknown> | null
  /** Programs built on this machine. */
  fast: boolean
  accurate: boolean
}

export interface TankSaveReply extends TankCaseReply {
  created: boolean
  /** Changed places, as JSON pointers; none = the file was left as it is. */
  edited: string[]
  schemaErrors: Array<{ pointer: string; message: string }>
  check: TankCheck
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
  /** Lines of the run's own log that go with its numbers. */
  said: string[]
  /** Whether the surface broke; null when the program does not say. */
  broke: boolean | null
  /** Liquid at the start by the table's volume and the case's density, kg; null when the case states none. */
  liquidMass: number | null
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
  /** The two runs that were compared. */
  runs: TankResult[]
}

export interface TankResultsReply {
  path: string
  /** Which of x, y, z (0..2) is along the ship, across it and up. */
  axes: [number, number, number]
  /** A slice has no way along the ship. */
  flat: boolean
  /** The liquid's name in the case: its fraction is the field `alpha.<name>`. */
  liquid: string | null
  results: TankResult[]
  verify: TankVerify | null
}
