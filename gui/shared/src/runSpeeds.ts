// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// What finished runs took on this computer (GUI-14): kept by the server without a path or the name of a case, and used for the
// time told before the next run of the same program on the same kind of tank.
import { readTankPressure } from './tankPressure'

/** The kind of a tank as far as its speed goes. */
export interface RunSpeedTank {
  /** No box, or a box with baffles. */
  round: boolean
  /** With evaporation. */
  heat: boolean
  /** The pressure solver ofgpu-vof is given. */
  pressure: string
}
export interface RunSpeed {
  program: string
  /** The graphics card, by its model. */
  card: string | null
  cells: number
  /** Steps or iterations; the combinations of a map. */
  steps: number
  /** One of them, s of the clock at whatever load the card had. */
  step: number
  /** All that is no step, s. */
  rest: number
  tank: RunSpeedTank | null
  /** Of a map: the time its runs were asked for, s. */
  endTime: number | null
}

/** The newest so many are kept. */
export const RUN_SPEEDS_KEPT = 48
/** A run is told from those within this factor in cells, and from the newest of them. */
export const RUN_SPEED_CELLS = 4
export const RUN_SPEED_NEWEST = 3
/** A map of fewer rows does not go side by side for long enough to say how fast a large one goes. */
export const RUN_SPEED_ROWS = 10

const obj = (v: unknown): Record<string, unknown> => (typeof v === 'object' && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : {})

/** The kind of tank a case holds; null when it has no vof block. */
export function tankKindOf(json: unknown): RunSpeedTank | null {
  const vof = obj(json).vof
  if (typeof vof !== 'object' || vof === null) return null
  const tank = obj(obj(vof).tank)
  return {
    round: (tank.shape !== undefined && tank.shape !== 'box') || (Array.isArray(tank.baffles) && tank.baffles.length > 0),
    heat: typeof obj(vof).phaseChange === 'object', pressure: readTankPressure(json)?.preconditioner ?? 'DIC',
  }
}

/** The newest runs of this program on this kind of tank within a factor of four in cells; the newest first. */
export function speedsLike(speeds: readonly RunSpeed[], program: string, kind: Pick<RunSpeedTank, 'round' | 'heat'>, cells: number): RunSpeed[] {
  return speeds.filter((s) => s.program === program && s.tank !== null && s.tank.round === kind.round && s.tank.heat === kind.heat && Math.max(cells / s.cells, s.cells / cells) <= RUN_SPEED_CELLS).slice(0, RUN_SPEED_NEWEST)
}

const CELLS = [/^mesh: (\d+) cells/, /^case .*?: (\d+) x (\d+) x (\d+) cells of/, /^map of .*?: (\d+) runs of (\d+) x (\d+) x (\d+) cells to (\S+) s/]
const STEPS = /^(\d+) steps to t = .* in ([\d.]+) s/
const MAP_DONE = /^(\d+) runs in ([\d.]+) s/

/**
 * What a finished run says of its speed: from its own closing line where it has one, else from the clock between its first and
 * its last step. `took`: its process, s. Null when it says too little.
 */
export function runSpeedOf(run: { program: string; card: string | null; took: number; lines: readonly string[]; tank: RunSpeedTank | null; seen: { steps: number; seconds: number } | null }): RunSpeed | null {
  let [cells, runs, endTime] = [0, 0, null as number | null]
  let own: { steps: number; seconds: number } | null = null
  for (const l of run.lines) {
    const map = CELLS[2].exec(l)
    if (map) [runs, cells, endTime] = [Number(map[1]), Number(map[2]) * Number(map[3]) * Number(map[4]), Number(map[5])]
    const [a, b] = [CELLS[0].exec(l), CELLS[1].exec(l)]
    if (a) cells = Number(a[1])
    if (b) cells = Number(b[1]) * Number(b[2]) * Number(b[3])
    const m = runs ? MAP_DONE.exec(l) : STEPS.exec(l)
    if (m) own = { steps: Number(m[1]), seconds: Number(m[2]) }
  }
  const of = own ?? run.seen
  if (runs && (own?.steps ?? 0) < RUN_SPEED_ROWS) return null
  if (!of || !(of.steps > 0) || !(of.seconds > 0) || !(cells > 0) || !(run.took > 0)) return null
  return { program: run.program, card: run.card, cells, steps: of.steps, step: of.seconds / of.steps, rest: Math.max(0, run.took - of.seconds), tank: run.tank, endTime }
}
