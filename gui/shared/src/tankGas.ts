// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The gas of a tank (GUI-05): a tank closed at a pressure of its own with a vent, warm liquid and gas that rise, and
// the boil-off a day with the words that must stand beside it. The refusals are ofgpu-ultrafast's (`read_gas`,
// ultrafast-mode/src/case.rs); it alone reads these keys.
import type { TankHistory } from './tank'
import type { TankWords } from './tankFluid'
import { isNum, isObj, kindWords as kind, obj, UNKNOWN_KEY as UNKNOWN, type Json } from './tankJson'

/** Why ofgpu-vof cannot run this case at all, not even through `verify`: it holds the gas's pressure and knows no buoyancy inside a phase. */
export function tankGasOf(json: unknown): 'closed' | 'buoyancy' | null {
  const vof = obj(obj(json).vof)
  return vof.gasSpace !== undefined ? 'closed' : vof.buoyancy === true ? 'buoyancy' : null
}

export interface TankGasFault {
  pointer: string
  /** As ofgpu-ultrafast says it, without the key in front. */
  message: string
}

/**
 * What ofgpu-ultrafast refuses of `vof.gasSpace`, `vof.buoyancy` and `beta`. `fluid`: the fluid the case names, with its
 * pressure and the highest of its table; null = the case has numbers. `open`: a side of the tank is open.
 */
export function tankGasFaults(json: unknown, fluid: { name: string; pressure: number; highest: number | null } | null, open: boolean): TankGasFault[] {
  const vof = obj(obj(json).vof)
  const out: TankGasFault[] = []
  const add = (pointer: string, message: string) => out.push({ pointer, message })
  const hot = vof.phaseChange !== undefined
  if (vof.buoyancy !== undefined && typeof vof.buoyancy !== 'boolean') add('/vof/buoyancy', `invalid type: ${kind(vof.buoyancy)}, expected a boolean`)
  const rises = vof.buoyancy === true
  if (rises && !hot) add('/vof/buoyancy', 'what is warm rises, and the case has no temperature; it needs vof.phaseChange, model InterfaceHeat')
  const phases = Array.isArray(vof.phases) ? vof.phases.map(obj) : []
  const beta = phases[0]?.beta
  if (rises && hot) {
    if (beta === undefined) {
      if (!fluid) add('/vof/phases/0/beta', 'missing')
    } else if (!isNum(beta)) add('/vof/phases/0/beta', `invalid type: ${kind(beta)}, expected f64`)
    else if (beta < 0) add('/vof/phases/0/beta', `${beta}; a thermal expansion, 1/K, not below 0`)
  } else if (beta !== undefined) add('/vof/phases/0/beta', 'read with vof.buoyancy: true alone')
  if (phases[1]?.beta !== undefined) add('/vof/phases/1/beta', 'the gas expands by 1/T; leave it out')

  if (vof.gasSpace === undefined) return out
  const gas = vof.gasSpace
  if (!isObj(gas)) return [...out, { pointer: '/vof/gasSpace', message: 'an object is needed here' }]
  for (const k of Object.keys(gas)) if (k !== 'pressure' && k !== 'vent') add(`/vof/gasSpace/${k}`, UNKNOWN)
  if (!hot) add('/vof/gasSpace', 'the pressure of a closed tank follows from its heat; it needs vof.phaseChange, model InterfaceHeat')
  if (open) add('/vof/gasSpace', 'the tank is closed, and patches opens a side of it; make every side a wall')
  const above = (o: Json, key: string, at: string): number | null => {
    const v = o[key]
    if (v === undefined) add(`${at}/${key}`, 'missing')
    else if (!isNum(v)) add(`${at}/${key}`, `invalid type: ${kind(v)}, expected f64`)
    else if (!(v > 0)) add(`${at}/${key}`, `${v}; it is above zero`)
    else return v
    return null
  }
  let start: number | null
  let end: { pa: number; why: string } | null = null
  const change = obj(vof.phaseChange)
  if (fluid) {
    if (gas.pressure !== undefined) add('/vof/gasSpace/pressure', 'vof.pressure states it, for the fluid named beside it')
    for (const [pointer, v] of [['/vof/phases/1/rho', phases[1]?.rho], ['/vof/phaseChange/TSat', change.TSat], ['/vof/phaseChange/latentHeat', change.latentHeat]] as const) {
      if (v !== undefined) add(pointer, `vof.gasSpace takes it from the table of ${fluid.name}, at every pressure; leave it out`)
    }
    start = fluid.pressure
    if (fluid.highest !== null) end = { pa: fluid.highest, why: `0.9 of the critical temperature of ${fluid.name}` }
  } else {
    start = above(gas, 'pressure', '/vof/gasSpace')
    const [rho, T, latent, cp] = [phases[1]?.rho, change.TSat, change.latentHeat, phases[1]?.cp]
    if (start !== null && isNum(rho) && rho > 0 && isNum(T) && T > 0 && isNum(latent) && latent > 0 && isNum(cp)) {
      const r = start / (rho * T)
      if (cp <= r) add('/vof/gasSpace', `the vapour's cp ${cp} J/(kg K) is not above p/(rho T) = ${r.toFixed(1)}: its rho, vof.phaseChange.TSat and the pressure do not belong together`)
      else end = { pa: start * Math.exp((latent / r) * (1 / T - 1 / (1.2 * T))), why: '1.2 of vof.phaseChange.TSat; beyond it one latent heat says too little (name the fluid: vof.fluid)' }
    }
  }
  if (gas.vent === undefined) return out
  if (!isObj(gas.vent)) return [...out, { pointer: '/vof/gasSpace/vent', message: 'an object is needed here' }]
  const vent = gas.vent
  for (const k of Object.keys(vent)) if (k !== 'setPressure' && k !== 'mode') add(`/vof/gasSpace/vent/${k}`, UNKNOWN)
  if (vent.mode !== undefined && typeof vent.mode !== 'string') add('/vof/gasSpace/vent/mode', `invalid type: ${kind(vent.mode)}, expected a string`)
  else if (vent.mode !== undefined && vent.mode !== 'hold') add('/vof/gasSpace/vent/mode', `"${vent.mode}"; ofgpu-ultrafast knows "hold" alone`)
  const set = above(vent, 'setPressure', '/vof/gasSpace/vent')
  if (set !== null && start !== null && set < start) add('/vof/gasSpace/vent/setPressure', `${set} Pa; the tank starts above it, at ${start} Pa`)
  else if (set !== null && end && set > end.pa) add('/vof/gasSpace/vent/setPressure', `${set} Pa; the tables of the gas end at ${end.pa.toFixed(0)} Pa, ${end.why}`)
  return out
}

// ---------------------------------------------------------------------------
// The pressure of a shut tank that is shaken
// ---------------------------------------------------------------------------

/** What two kinds of NASA's tests of a hydrogen tank say of the pressure (ultrafast-mode/THEORY.md 9.9; docs/17 C455). This is the one place of it. Of a run without vof.phaseChange.mixing, or by a program too old to know it. */
export const TANK_GENTLE_PRESSURE: TankWords = {
  ko: '밀폐 탱크를 살살 흔들어 수면이 부서지지 않을 때는 압력이 실제보다 적게 떨어지게 계산되므로 예측으로 쓰지 마세요. NASA의 액체수소 시험(869번)에서 올린 압력의 29 %가 도로 빠졌는데 이 프로그램은 8 %만 빠졌고, 세게 흔든 시험에서는 거꾸로 대부분 8~15 %포인트 더 빠졌습니다. 부서지지 않는 파도가 섞는 몫(열과 증발의 "파도가 수면 아래를 섞음")을 켜고 계산하면 이보다 가까워지지만, 그래도 실제보다 훨씬 적게 떨어질 수 있습니다.',
  en: 'In a shut tank that is shaken too gently to break its surface the computed pressure falls too little, so do not use it as a prediction: in NASA test 869 with liquid hydrogen 29 % of the pressure put in was lost again and this program lost 8 %, while in the tests shaken hard it mostly lost 8 to 15 points too much. It comes nearer when what waves that do not break mix into the layer is counted ("Waves mix the warm layer" under heat and evaporation), but may still fall far too little.',
}
/** The same with vof.phaseChange.mixing "waves" (ultrafast-mode/THEORY.md, UF-14; docs/17 A319, A321). */
export const TANK_GENTLE_PRESSURE_MIXED: TankWords = {
  ko: '밀폐 탱크를 살살 흔들었습니다. 부서지지 않는 파도가 섞는 몫을 넣었으므로 뺀 계산보다는 압력이 실제에 가깝지만, 아직 예측으로 쓰지는 마세요. NASA의 액체수소 시험 셋(877, 869, 886번)에서 올린 압력의 70, 23, 11 %가 도로 빠지는 것으로 계산되었는데 실제로는 65, 29, 21 %가 빠졌습니다. 가운데 시험(869번)은 이 식을 만들 때 쓴 자료이기도 합니다. 식을 만들 때 쓰지 않은 실험(물과 수증기)에서는 훨씬 모자랐습니다. 압력이 10.1 % 떨어졌는데 계산은 이 몫을 빼면 1.4~2.8 %, 넣으면 2.1~4.2 %였습니다. 두 값은 한계가 아니며, 압력은 둘보다 더 떨어질 수 있습니다.',
  en: 'This shut tank is shaken gently. With what waves that do not break mix into the layer the pressure is nearer to the truth than without, but do not use it as a prediction yet: in three NASA tests with liquid hydrogen (877, 869 and 886) it computes that 70, 23 and 11 % of the pressure put in was lost again, where 65, 29 and 21 % were measured. The middle one, 869, is also among the data the law was made from. In an experiment that it was not made from (water and its steam) it fell far short: the pressure fell by 10.1 %, and the runs gave 1.4 to 2.8 % without this and 2.1 to 4.2 % with it. The two are no bounds: the pressure can fall by more than both.',
}
/** Of ofgpu-vof, which has the same law of the surface and none for such waves: no test of NASA's was run with it, so it has no number of its own (GUI-24; SPEC-LIT 20.21). */
export const TANK_GENTLE_PRESSURE_ACCURATE: TankWords = {
  ko: '정확한 계산도 밀폐 탱크를 살살 흔들 때의 압력은 예측으로 쓰지 마세요. 부서지지 않는 파도가 수면 아래를 섞는 몫이 빠른 계산과 마찬가지로 들어 있지 않아, 압력이 실제보다 적게 떨어집니다. 살살 흔든 탱크에서 두 계산의 압력은 0.3 % 안에서 같았지만, 둘이 맞는다고 실제와 맞는 것은 아닙니다. 실험과 직접 견준 것은 빠른 계산뿐입니다.',
  en: 'Do not use the pressure of a shut tank that is shaken gently as a prediction here either: like the fast program the accurate one leaves out what waves that do not break mix under the surface, so the pressure falls too little. In a tank rolled gently the two agreed to 0.3 %, but that they agree does not make them right. Only the fast one was held against experiments.',
}
/** `mixed`: the run had that law (its table then has the column `layerMixing`), which the accurate program does not know. */
export const tankGentleWords = (mixed: boolean, kind: 'fast' | 'accurate' = 'fast'): TankWords => (kind === 'accurate' ? TANK_GENTLE_PRESSURE_ACCURATE : mixed ? TANK_GENTLE_PRESSURE_MIXED : TANK_GENTLE_PRESSURE)
/** Below this share of the time with a broken surface the words above stand beside the pressure. */
export const TANK_MOSTLY_BROKEN = 0.5

/** Whether a run is of such a tank: shut, moved, and its surface whole for most of the time. */
export function tankGentlyShaken(h: TankHistory): boolean {
  const at = (name: string) => h.columns.indexOf(name)
  const [t, loss] = [at('t'), at('breakingLoss')]
  const end = h.rows.at(-1)?.[t] ?? 0
  const moves = ['tx', 'ty', 'tz', 'rx', 'ry', 'rz'].map(at).filter((i) => i >= 0)
  if (at('p0') < 0 || !(end > 0) || !h.rows.some((r) => moves.some((i) => r[i]))) return false
  const broken = h.rows.reduce((s, r, i) => s + (i > 0 && (r[loss] ?? 0) > 0 ? (r[t] ?? 0) - (h.rows[i - 1][t] ?? 0) : 0), 0)
  return broken < TANK_MOSTLY_BROKEN * end
}

// ---------------------------------------------------------------------------
// Boil-off
// ---------------------------------------------------------------------------

export interface TankBoilOff {
  /** What is counted: the gas the vent let out, or, in a tank whose pressure is held, what evaporated. */
  of: 'vented' | 'evaporated'
  kg: number
  /** Percent of the starting liquid a day, the run's mean stretched to a day. */
  perDay: number
  /** The run it is from, s. */
  seconds: number
  /** Must stand beside `perDay` wherever it is shown or told. */
  caveat: TankWords
}

const say = (v: number): string => String(Number(v.toPrecision(3)))

/** Never a ship's daily rate: how long the run was, what it holds for, and that a broken surface makes it a matter of cells and step. */
export function tankBoilOffCaveat(seconds: number, broke: boolean | null): TankWords {
  const s = say(seconds)
  return {
    ko: `${s}초 계산을 하루로 늘린 값입니다. 이 움직임과 이만큼 지난 온도층에만 맞습니다. 실제 배의 하루 증발률(BOR)이 아닙니다.${broke ? ' 수면이 부서졌으므로 칸 크기와 시간 간격에 따라서도 크게 달라집니다.' : ''}`,
    en: `A run of ${s} s stretched to a day. It holds for this motion and this age of the warm layer alone. It is not a ship's daily boil-off rate (BOR).${broke ? ' The surface broke, so it depends strongly on the cells and the time step too.' : ''}`,
  }
}

/** The boil-off of a run from the last row of its table; null when the tank kept all its gas, or the table says too little. */
export function tankBoilOff(r: { history: { columns: string[]; rows: Array<Array<number | null>> }; reached: number; liquidMass: number | null; broke: boolean | null }): TankBoilOff | null {
  const last = (name: string) => r.history.rows.at(-1)?.[r.history.columns.indexOf(name)] ?? null
  // A closed tank loses what its vent lets out and nothing else.
  const of = r.history.columns.includes('p0') ? 'vented' : 'evaporated'
  const kg = last(of === 'vented' ? 'ventedMass' : 'evaporatedMass')
  if (kg === null || !(r.reached > 0) || !r.liquidMass || (of === 'vented' && !(kg > 0))) return null
  return { of, kg, perDay: ((100 * kg) / r.liquidMass / r.reached) * 86400, seconds: r.reached, caveat: tankBoilOffCaveat(r.reached, r.broke) }
}
