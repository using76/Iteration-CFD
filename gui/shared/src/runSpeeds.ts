// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// What finished runs took on this computer (GUI-14): kept by the server without a path or the name of a case, and used for the
// time told before the next run of the same program on the same kind of tank.
import type { Locale } from './i18n'
import { tankTime, tankTimeRange } from './tank'
import { readTankPressure } from './tankPressure'

/** The kind of a tank as far as its speed goes. */
export interface RunSpeedTank {
  /** No box, or a box with baffles. */
  round: boolean
  /** With evaporation. */
  heat: boolean
  /** The pressure solver ofgpu-vof is given. */
  pressure: string
  /** ofgpu-vof with -graph. */
  graph?: boolean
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
  /** Of a program that is no tank's: what else a step goes by, its build, steady or not, the physics and the options (the server's runs/plan.ts). */
  kind?: string
  /** The iteration at which it converged and stopped. */
  converged?: number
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
const STEPS = /^(?:ofgpu-\w+: )?(\d+) (?:steps to t = .*|steps|iterations) in ([\d.e+-]+) s/
/** The closing table of ofgpu-plume and ofgpu-buoyant. */
const UNITS = /^\s*(?:units of work|time steps)\s+(\d+)$/
const LOOP = /TIME LOOP ALONE\s+([\d.]+) s/
const MAP_DONE = /^(\d+) runs in ([\d.]+) s/

/**
 * What a finished run says of its speed: from its own closing line where it has one, else from the clock between its first and
 * its last step. `took`: its process, s. Null when it says too little.
 */
export function runSpeedOf(run: { program: string; card: string | null; took: number; lines: readonly string[]; tank: RunSpeedTank | null; seen: { steps: number; seconds: number } | null; kind?: string; cells?: number | null; converged?: number }): RunSpeed | null {
  let [cells, runs, endTime] = [run.cells ?? 0, 0, null as number | null]
  let [own, units] = [null as { steps: number; seconds: number } | null, 0]
  for (const l of run.lines) {
    const map = CELLS[2].exec(l)
    if (map) [runs, cells, endTime] = [Number(map[1]), Number(map[2]) * Number(map[3]) * Number(map[4]), Number(map[5])]
    const [a, b] = [CELLS[0].exec(l), CELLS[1].exec(l)]
    if (a) cells = Number(a[1])
    if (b) cells = Number(b[1]) * Number(b[2]) * Number(b[3])
    const m = runs ? MAP_DONE.exec(l) : STEPS.exec(l)
    if (m) own = { steps: Number(m[1]), seconds: Number(m[2]) }
    units = Number(UNITS.exec(l)?.[1] ?? units)
    const loop = LOOP.exec(l)
    if (loop && units) own = { steps: units, seconds: Number(loop[1]) }
  }
  const of = own ?? run.seen
  if (runs && (own?.steps ?? 0) < RUN_SPEED_ROWS) return null
  if (!of || !(of.steps > 0) || !(of.seconds > 0) || !(cells > 0) || !(run.took > 0)) return null
  return { program: run.program, card: run.card, cells, steps: of.steps, step: of.seconds / of.steps, rest: Math.max(0, run.took - of.seconds), tank: run.tank, endTime, ...(run.kind === undefined ? {} : { kind: run.kind }), ...(run.converged ? { converged: run.converged } : {}) }
}

/** What a run will take, s, from runs like it on this computer: the quickest and the slowest that they give. */
export interface RunExpected {
  quiet: number
  busy: number
  /** The steps or iterations it is told from; null for a tank, whose step is the program's own. */
  steps: number | null
  steady: boolean
  /** It ends sooner once it converges. */
  atMost: boolean
  /** What it takes if it converges where the newest run like it did. */
  early?: { steps: number; seconds: number }
}

/**
 * Told from the newest runs of this program and kind within a factor of four in cells, and from nothing else: null without one.
 * A step of a mesh with r times the cells takes between as long and r times as long, for on a small one the cost is that of the launch.
 */
export function runCost(speeds: readonly RunSpeed[], q: { program: string; kind: string; cells: number | null; steps: number | null; steady: boolean; atMost: boolean }): RunExpected | null {
  const { program, kind, cells, steps, steady, atMost } = q
  if (!cells || !steps) return null
  const like = speeds.filter((s) => s.program === program && s.kind === kind && s.tank === null && Math.max(cells / s.cells, s.cells / cells) <= RUN_SPEED_CELLS).slice(0, RUN_SPEED_NEWEST)
  const all = like.flatMap((s) => [1, cells / s.cells].map((more) => s.rest + steps * s.step * more))
  const conv = atMost ? like.find((s) => s.converged !== undefined && s.converged < steps) : undefined
  return all.length ? { quiet: Math.min(...all), busy: Math.max(...all), steps, steady, atMost, ...(conv ? { early: { steps: conv.converged!, seconds: conv.rest + conv.converged! * conv.step * Math.max(1, cells / conv.cells) } } : {}) } : null
}

/** The time with where it is from, and what it leaves open. */
export function runExpectedWords(e: RunExpected, locale: Locale): { time: string; note: string } {
  const ko = locale === 'ko'
  const early = e.early && { n: e.early.steps, time: tankTime(e.early.seconds, locale) }
  const n = e.steps === null ? '' : ko ? (e.steady ? `반복 ${e.steps}번${e.atMost ? '까지' : ''}, ` : `${e.steps}스텝, `) : `${e.atMost ? 'up to ' : ''}${e.steps} ${e.steady ? 'iterations' : 'steps'}, `
  return {
    time: `${e.atMost ? (ko ? '최대 ' : 'at most ') : ''}${tankTimeRange(e, locale)} (${n}${ko ? '이 컴퓨터에서 전에 잰 값' : 'measured on this computer'})`,
    note: ko
      ? `이 컴퓨터에서 같은 프로그램으로 비슷한 케이스를 풀 때 잰 속도로 어림했습니다. 그래픽카드가 그때보다 바쁘거나 한가하면 달라집니다.${e.atMost ? ` 먼저 수렴하면 더 일찍 끝납니다${early ? `: 전에 비슷한 계산은 ${early.n}번째에 수렴했고, 이번에도 그렇다면 약 ${early.time}입니다` : ''}.` : ''}`
      : `From the speed of earlier runs of the same program on cases like this one here. It differs when the graphics card is busier or freer than then.${e.atMost ? ` It ends sooner if it converges${early ? `: an earlier run like it did at iteration ${early.n}, which would be about ${early.time}` : ''}.` : ''}`,
  }
}
