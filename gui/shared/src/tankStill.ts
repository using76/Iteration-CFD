// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// How many times more a moving tank evaporates than the same tank standing still (GUI-11): which two runs may be held
// against each other, and what the two masses say. Pure: no files and no clock.
import type { TankWords } from './tankFluid'
import type { TankMapTable } from './tankMap'
import { TANK_STILL_SURE } from './tankProgram'

type Json = Record<string, unknown>
const isObj = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v)
const num = (v: number, digits: number): string => String(Number(v.toPrecision(digits)))

/** Beside `cases/a.jsonc`: a folder that holds the still twin and its results, and nothing of the case's own. */
export const tankStillPath = (casePath: string): string => `${casePath.replace(/\.jsonc?$/i, '')}_still/standingStill.jsonc`

/** What the case says of motion: none at all, or none that moves. */
export function tankStandsStill(json: unknown): boolean {
  const m = isObj(json) && isObj(json.vof) ? json.vof.motion : undefined
  if (m === undefined || m === null) return true
  if (!isObj(m) || m.table !== undefined || m.spectrum !== undefined) return false
  const all = [m.translation, m.rotation].flatMap((set) => (isObj(set) ? Object.values(set) : [])).flat()
  return all.every((h) => isObj(h) && h.amplitude === 0)
}

const sorted = (v: unknown): unknown => (Array.isArray(v) ? v.map(sorted) : isObj(v) ? Object.fromEntries(Object.keys(v).sort().map((k) => [k, sorted(v[k])])) : v)
/**
 * The same text for the same run however the file is laid out: two runs are held against each other only where this is
 * equal but for what tells them apart. The loads and pressure points are written down beside the flow and change nothing
 * of it; `$schema` is for editors, and `name` names the pictures.
 */
export function tankRunKey(json: unknown): string {
  if (!isObj(json) || !isObj(json.vof)) return ''
  const { $schema: _s, name: _n, vof, ...rest } = json
  const { loads: _l, pressurePoints: _p, ...flow } = vof as Json
  return JSON.stringify(sorted({ ...rest, vof: flow }))
}
/** The case without its motion. */
export function tankStillKey(json: unknown): string {
  if (!isObj(json) || !isObj(json.vof)) return ''
  const { motion: _m, ...vof } = json.vof
  return tankRunKey({ ...json, vof })
}

/** Options of ofgpu-ultrafast that make another run of the same case, as the command line has them. */
const OWN = ['-cells', '-coarsen', '-maxCo', '-endTime']
export function tankOwnFlags(argv: readonly string[]): Array<{ flag: string; value: string }> {
  return OWN.flatMap((flag) => {
    const at = argv.indexOf(flag)
    return at < 0 ? [] : [{ flag, value: argv.slice(at + 1, at + (flag === '-cells' ? 4 : 2)).join(' ') }]
  })
}

/** The two masses at the same time of the two runs. */
export interface TankStillPair {
  /** Evaporated by the moving tank and by the still one, kg. */
  moved: number
  still: number
  /** The surface of the moving one broke; null when the program did not say. */
  broke: boolean | null
  /** Seconds computed. */
  time: number
  /** Liquid at the start, kg; null when unknown. */
  liquidMass: number | null
  /** The numerics of the program that made them, the lesser of the two; null when they do not say. */
  numerics: number | null
}
export interface TankStillSaid {
  /** `none`: no ratio, with the reason in `line`. */
  kind: 'more' | 'same' | 'less' | 'none'
  /** To the digits the cells carry; null with `none`. */
  ratio: number | null
  /** moved - still, kg. */
  difference: number
  line: TankWords
  /** What has to stand beside it. */
  cautions: TankWords[]
}

/**
 * Within these the motion's share is told as "about the same". On cells 1.5 to 2 times finer, and with pictures at any interval, a
 * ratio of a surface that held moved by less than 0.01, in boxes and in round tanks (tankStill.test.ts); a broken one is another matter.
 */
export const TANK_SAME = { held: [0.98, 1.02], broke: [0.9, 1.15] } as const

const BROKE: TankWords = { ko: '수면이 부서졌습니다. 흔들린 탱크의 증발량은 잘해야 두 배 안팎으로 맞고, 약하게 부서지면 열 배 넘게 적을 수 있습니다. 위의 비교도 그만큼만 믿으세요.', en: 'The surface broke: the evaporation of the moving tank is good to a factor of two at best, and may be more than ten times too low where it breaks weakly. The comparison is no better.' }
const seconds = (t: number): TankWords => ({ ko: `${num(t, 3)}초 동안을 비교한 값입니다. 가만히 있는 탱크는 갈수록 느리게 증발하므로 더 오래 계산하면 달라집니다. 실제 항해의 값이 아닙니다.`, en: `This compares ${num(t, 3)} s. A still tank evaporates ever more slowly, so a longer run says something else. It is not what a voyage gives.` })
/** A ratio in the digits it can carry: one where the surface broke, else two after the point, and two in all from 2 on. */
export function tankRatio(ratio: number, broke: boolean): number {
  if (broke && !(ratio > TANK_SAME.broke[0] && ratio < TANK_SAME.broke[1])) return Number(ratio.toPrecision(1))
  return ratio < 2 ? Number(ratio.toFixed(2)) : Number(ratio.toPrecision(2))
}

export function tankTimesStill(q: TankStillPair): TankStillSaid {
  const { moved, still, time } = q
  const broke = q.broke === true
  const difference = moved - still
  const kg = (v: number) => `${num(v, 3)} kg`
  const apart: TankWords = difference >= 0 ? { ko: `흔들린 탱크가 ${kg(difference)} 더 증발했습니다`, en: `the moving tank evaporated ${kg(difference)} more` } : { ko: `흔들린 탱크가 ${kg(-difference)} 덜 증발했습니다`, en: `the moving tank evaporated ${kg(-difference)} less` }
  const cautions = [...(broke ? [BROKE] : []), seconds(time)]
  const none = (ko: string, en: string): TankStillSaid => ({ kind: 'none', ratio: null, difference, line: { ko: `${ko} 그래서 배수는 없습니다. ${apart.ko}.`, en: `${en} So there is no ratio: ${apart.en}.` }, cautions })
  // The mass is summed in single precision from a liquid many times as heavy.
  const zero = q.liquidMass === null ? 0 : 1e-7 * q.liquidMass
  if (still < -zero) return none(`가만히 있는 탱크에서는 증발하지 않고 기체 ${kg(-still)}이 액체로 돌아갔습니다.`, `Standing still, nothing evaporates on balance: ${kg(-still)} of gas turned back into liquid.`)
  if (still <= zero) return none('가만히 있는 탱크에서는 증발량이 0과 구별되지 않습니다.', 'Standing still, what evaporates cannot be told from nothing.')
  if (moved <= 0) return none(`가만히 있으면 ${kg(still)}이 증발하는데, 흔들면 기체가 액체로 돌아갑니다.`, `Standing still ${kg(still)} evaporates, while the moving tank turns gas back into liquid.`)
  if ((q.numerics ?? 0) < TANK_STILL_SURE) return none('이전 판의 계산식으로 낸 결과는 가만히 있을 때와 견줄 만큼 맞지 않습니다.', 'What an earlier version of the program computed is not good enough to be held against standing still.')
  const exact = moved / still
  const ratio = tankRatio(exact, broke)
  const [lo, hi] = TANK_SAME[broke ? 'broke' : 'held']
  if (exact > lo && exact < hi) return { kind: 'same', ratio, difference, line: { ko: `가만히 있을 때와 거의 같습니다 (${ratio.toFixed(2)}배)`, en: `About the same as standing still (${ratio.toFixed(2)} times)` }, cautions }
  return { kind: exact >= 1 ? 'more' : 'less', ratio, difference, line: { ko: `가만히 있을 때의 약 ${ratio}배`, en: `About ${ratio} times as much as standing still` }, cautions }
}

/** The runs behind it, or what is missing. */
export interface TankStill {
  /**
   * `missing`: no run of the same tank standing still; `old`: one of another state of the case or by another build of the program;
   * `running`: it is being computed; `changed`: the case was saved after the moving run began, which has to be run again first;
   * `wait`: the moving run is not at its end; `there`: `said` holds the comparison.
   */
  state: 'missing' | 'old' | 'running' | 'changed' | 'wait' | 'there'
  /** The run of the still twin that is going. */
  runId: string | null
  /** The table the still mass is from; null without one. */
  source: string | null
  still: number | null
  moved: number | null
  said: TankStillSaid | null
}

/** The figure `timesStill` of a map: each condition over the one with the same other values that does not move. Needs an amplitude 0 for every move of the tank. */
export function withTimesStill(t: TankMapTable, moves: readonly string[]): TankMapTable {
  const at = moves.map((m) => t.axes.indexOf(`${m}.amplitude`))
  if (!moves.length || at.some((i) => i < 0) || t.axes.some((a) => a.startsWith('vof.'))) return t
  // A tank that does not move has no period either.
  const others = t.axes.flatMap((a, i) => (/\.(amplitude|period)$/.test(a) ? [] : [i]))
  const same = (v: readonly number[]) => others.map((i) => v[i]).join()
  const still = new Map<string, number>()
  for (const r of t.rows) if (at.every((i) => r.values[i] === 0) && r.figures.evaporatedMass !== undefined && !still.has(same(r.values))) still.set(same(r.values), r.figures.evaporatedMass)
  if (!still.size) return t
  return {
    ...t,
    rows: t.rows.map((r) => {
      const [moved, rest] = [r.figures.evaporatedMass, still.get(same(r.values))]
      if (moved === undefined || rest === undefined || at.every((i) => r.values[i] === 0)) return r
      const said = tankTimesStill({ moved, still: rest, broke: r.warnings.includes('surfaceBroke') || (r.figures.brokenShare ?? 0) > 0, time: r.figures.time ?? 0, liquidMass: null, numerics: t.numerics })
      return said.ratio === null ? r : { ...r, figures: { ...r.figures, timesStill: said.ratio } }
    }),
  }
}
