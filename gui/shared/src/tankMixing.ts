// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// What waves that do not break mix into the warm layer under the surface (GUI-16): vof.phaseChange.mixing, which
// ofgpu-ultrafast alone reads. Its refusals are those of `read_change` and `Case::read` (ultrafast-mode/src/case.rs).
// Nobody has measured in a ship's tank whether it belongs in, so its evaporation is given with it and without; the truth may lie
// above both (docs/17 A321).
import type { TankForm, TankHistory } from './tank'
import type { TankWords } from './tankFluid'
import { tankBoilOff, type TankBoilOff, type TankGasFault } from './tankGas'
import { isNum, isObj, kindWords, obj, type Json } from './tankJson'
import { tankRunKey } from './tankStill'

const AT = '/vof/phaseChange'
const change = (json: unknown): Json | null => {
  const q = obj(obj(json).vof).phaseChange
  return isObj(q) && q.model === 'InterfaceHeat' ? q : null
}

/** The place of the key in a case; ofgpu-vof refuses a case with it, whatever it holds. */
export const tankMixingKeys = (json: unknown): string[] => (change(json)?.mixing === undefined ? [] : [`${AT}/mixing`])

/** The case without it, for a schema that knows only what ofgpu-vof reads. */
export function withoutMixing(json: unknown): unknown {
  if (!tankMixingKeys(json).length) return json
  const doc = structuredClone(json) as Json
  delete change(doc)!.mixing
  return doc
}

const NEEDS = '"waves" is the law of a surface that does not break and needs "renewal": "breaking" for the one that does, which needs gravity and a viscosity of the liquid'

/** What ofgpu-ultrafast refuses of the key when it reads the case, without the key in front. */
export function tankMixingFaults(json: unknown): TankGasFault[] {
  const q = change(json)
  if (q?.mixing === undefined) return []
  const at = (message: string) => [{ pointer: `${AT}/mixing`, message }]
  if (typeof q.mixing !== 'string') return at(`invalid type: ${kindWords(q.mixing)}, expected a string`)
  if (q.mixing !== 'waves' && q.mixing !== 'none') return at(`"${q.mixing}"; ofgpu-ultrafast knows "waves" and "none"`)
  // No program is left for these two.
  if (typeof q.layer === 'string' && q.layer !== 'age') return [{ pointer: `${AT}/layer`, message: `"${q.layer}"; ofgpu-ultrafast's surface layer is "age" always, and it alone reads vof.phaseChange.mixing` }]
  if (typeof q.kinetics === 'string' && q.kinetics !== 'none') return [{ pointer: `${AT}/kinetics`, message: `"${q.kinetics}"; ofgpu-ultrafast holds the surface at TSat ("none"), and it alone reads vof.phaseChange.mixing` }]
  const vof = obj(obj(json).vof)
  const g = obj(obj(json).physics).gravity
  const liquid = obj(Array.isArray(vof.phases) ? vof.phases[0] : null)
  const mu = liquid.mu ?? liquid.nu
  const able = !(Array.isArray(g) && g.every((v) => v === 0)) && (isNum(mu) ? mu > 0 : true)
  return q.mixing === 'waves' && (q.renewal === 'none' || !able) ? at(NEEDS) : []
}

/** Why the program would not take it in this tank; null: it does. */
export function tankMixingBar(f: TankForm): 'evaporation' | 'layer' | 'renewal' | null {
  if (!f.evaporation) return 'evaporation'
  if (f.evaporation.layer !== 'age') return 'layer'
  return f.evaporation.renewal === 'none' ? 'renewal' : null
}
export const withTankMixing = (f: TankForm, on: boolean): TankForm => (!f.evaporation || f.evaporation.mixing === on ? f : { ...f, evaporation: { ...f.evaporation, mixing: on } })

// ---------------------------------------------------------------------------
// What a run says of it
// ---------------------------------------------------------------------------

/** How many times the liquid's own the layer's diffusivity was. The heat through a layer that is still thin goes as its square root. */
export interface TankMixed {
  /** Over the time of the run, and at its most. */
  mean: number
  most: number
}
/** Null for a run without it, or by a program too old to know it: the table then has no such column. */
export function tankMixed(h: Pick<TankHistory, 'columns' | 'rows'>): TankMixed | null {
  const [t, at] = [h.columns.indexOf('t'), h.columns.indexOf('layerMixing')]
  if (at < 0) return null
  let [sum, time, most] = [0, 0, 1]
  h.rows.forEach((r, i) => {
    const dt = i ? (r[t] ?? 0) - (h.rows[i - 1][t] ?? 0) : 0
    const v = r[at] ?? 1
    ;[sum, time, most] = [sum + v * dt, time + dt, Math.max(most, v)]
  })
  return { mean: time > 0 ? sum / time : 1, most }
}
const two = (v: number): string => String(Number(v.toFixed(2)))
export const tankMixingWords = ({ mean, most }: TankMixed): TankWords =>
  most <= 1
    ? { ko: '부서지지 않는 파도가 온도층을 섞는 몫을 켰지만 파도가 약해 섞은 것이 없었습니다.', en: 'What waves that do not break mix into the warm layer was counted, but they were too weak: they mixed nothing.' }
    : { ko: `부서지지 않는 파도가 수면 아래 온도층을 섞어, 그 층의 액체가 열을 평균 ${two(mean)}배, 가장 클 때 ${two(most)}배 잘 전하는 것과 같았습니다. 얇은 층을 지나는 열은 그 제곱근만큼 늘어, 증발량이 이만큼 늘지는 않습니다.`, en: `Waves that do not break mixed the warm layer under the surface: it was as if the liquid there conducted heat ${two(mean)} times as well in the mean of time, and ${two(most)} times at most. The heat through a thin layer grows as the square root of that, so the evaporation grew by less.` }

/** The report leaves the evaporated mass out because the fast run had this law and ofgpu-vof has none (ultrafast-mode/src/report.rs). */
export const tankMixingWithheld = (markdown: string): boolean => markdown.split('\n').some((l) => /^(?:- )?\*\*(증발량은 판정하지 않습니다|The evaporated mass is not judged)/.test(l) && l.includes('`mixing`'))
export const TANK_MIXING_WITHHELD: TankWords = {
  ko: '증발량은 견주지 않았습니다. 이 케이스에는 부서지지 않는 파도가 온도층을 섞는 몫이 켜져 있는데, 정확한 계산에는 그 식이 없어 두 증발량이 다른 것이 당연하기 때문입니다. 증발량까지 견주려면 그 몫을 끄고 다시 검증하세요.',
  en: 'The evaporated mass was not compared. This case counts what waves that do not break mix into the warm layer, and the accurate solver has no such law, so the two masses are bound to differ. To compare them too, switch it off and check again.',
}

// ---------------------------------------------------------------------------
// With it and without
// ---------------------------------------------------------------------------

/** Beside `cases/a.jsonc`: a folder that holds the same case with the switch the other way round, and its results. */
export const tankOtherWayPath = (casePath: string): string => `${casePath.replace(/\.jsonc?$/i, '')}_mixing/otherWay.jsonc`

/** What the switch is in the other one; null where the program would not take it. */
export function tankOtherWay(json: unknown): 'waves' | 'none' | null {
  const q = change(json)
  if (!q || tankMixingFaults(json).length) return null
  if (q.mixing === 'waves') return 'none'
  const doc = structuredClone(json) as Json
  change(doc)!.mixing = 'waves'
  return tankMixingFaults(doc).length ? null : 'waves'
}
/** The same text for the same case with the switch either way. */
export const tankOtherWayKey = (json: unknown): string => tankRunKey(withoutMixing(json))

/** One of the two runs, as far as the range goes. */
export interface TankWay {
  mass: number
  perHour: number
  perDay: number | null
  of: TankBoilOff['of']
}
export function tankWay(r: { history: Pick<TankHistory, 'columns' | 'rows'>; reached: number; liquidMass: number | null; broke: boolean | null }): TankWay | null {
  const mass = r.history.rows.at(-1)?.[r.history.columns.indexOf('evaporatedMass')]
  if (mass == null || !(r.reached > 0)) return null
  const off = tankBoilOff(r)
  return { mass, perHour: (mass / r.reached) * 3600, perDay: off?.perDay ?? null, of: r.history.columns.includes('p0') ? 'vented' : 'evaporated' }
}

export interface TankRange {
  /** The two are within TANK_WAYS_SAME of each other in all that is given. */
  same: boolean
  /** The lesser and the larger, whichever run had it: kg, kg/h, and percent of the starting liquid a day. */
  mass: [number, number]
  perHour: [number, number]
  /** Null where neither lost any, or it cannot be said. */
  perDay: [number, number] | null
  of: TankBoilOff['of']
  line: TankWords
  /** Must stand beside the two wherever they are shown or told. */
  noBounds: TankWords
  why: TankWords
}
export const TANK_WAYS_SAME = 0.05
/** docs/17 A321: in the one gentle experiment that the law was not made from, the truth lay far above both. */
export const TANK_WAYS_NO_BOUNDS: TankWords = {
  ko: '이 두 값은 한계가 아닙니다. 실제 값은 둘보다 클 수 있습니다.',
  en: 'The two are no bounds: the true value can be larger than both.',
}
const span = (a: number, b: number): [number, number] => [Math.min(a, b), Math.max(a, b)]
const close = ([a, b]: [number, number]): boolean => b - a <= TANK_WAYS_SAME * Math.max(Math.abs(a), Math.abs(b))
const three = (v: number): string => String(Number(v.toPrecision(3)))

export function tankRange(a: TankWay, b: TankWay): TankRange {
  const mass = span(a.mass, b.mass)
  // A vent that opened in one of them alone let nothing out in the other.
  const perDay = a.perDay === null && b.perDay === null ? null : span(a.perDay ?? 0, b.perDay ?? 0)
  const same = close(mass) && (perDay === null || close(perDay))
  const [lo, hi] = mass.map(three)
  return {
    same, mass, perHour: span(a.perHour, b.perHour), perDay, of: a.of,
    line: same
      ? { ko: `부서지지 않는 파도가 온도층을 섞는 몫을 넣으나 빼나 5 % 안에서 같습니다(${lo}, ${hi} kg). 이 탱크에서 이 식은 넣으나 빼나 상관없습니다. 그렇다고 이 값이 맞다는 뜻은 아닙니다.`, en: `With and without what waves that do not break mix into the warm layer the two agree within 5 % (${lo} and ${hi} kg): this law does not matter here. That does not say that the figure is right.` }
      : { ko: `두 계산의 증발량은 ${lo}에서 ${hi} kg입니다.`, en: `The two runs give an evaporated mass from ${lo} to ${hi} kg.` },
    noBounds: TANK_WAYS_NO_BOUNDS,
    why: {
      ko: '하나는 부서지지 않는 파도가 수면 아래 온도층을 섞는 몫을 넣은 계산이고, 다른 하나는 뺀 계산입니다. 그 식은 작은 탱크에서 잰 값으로 만들었고, 배의 탱크에서 잰 것은 없습니다. 식을 만들 때 쓰지 않은 실험에서 살살 흔들었더니 압력이 10.1 % 떨어졌는데, 계산은 빼면 1.4~2.9 %, 넣으면 2.1~4.3 %였습니다.',
      en: 'One is the run with what waves that do not break mix into the warm layer, the other the run without. That law was made from what was measured in small tanks, and nothing was measured in a ship\'s. In an experiment that it was not made from, shaken gently, the pressure fell by 10.1 %, where the runs gave 1.4 to 2.9 % without the law and 2.1 to 4.3 % with it.',
    },
  }
}

/** The two runs, or what is missing; the states are those of the still twin. */
export interface TankWays {
  state: 'missing' | 'old' | 'running' | 'changed' | 'wait' | 'there'
  /** The run of the twin that is going. */
  runId: string | null
  /** The table of the other run. */
  source: string | null
  /** Whether the case's own run has the switch on. */
  on: boolean
  own: TankWay | null
  other: TankWay | null
  range: TankRange | null
}
