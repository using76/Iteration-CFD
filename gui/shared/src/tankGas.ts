// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The gas of a tank (GUI-05): a tank closed at a pressure of its own with a vent, warm liquid and gas that rise, and
// the boil-off a day with the words that must stand beside it. The refusals are ofgpu-ultrafast's (`read_gas`,
// ultrafast-mode/src/case.rs); it alone reads these keys.
import type { TankWords } from './tankFluid'

type Json = Record<string, unknown>
const isObj = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v)
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
const obj = (v: unknown): Json => (isObj(v) ? v : {})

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

/** What a type is to the program's reader. */
const kind = (v: unknown): string => (v === null ? 'null' : typeof v === 'string' ? `string ${JSON.stringify(v)}` : typeof v === 'boolean' ? `boolean \`${v}\`` : Array.isArray(v) ? 'sequence' : typeof v === 'object' ? 'map' : `${Number.isInteger(v) ? 'integer' : 'floating point'} \`${String(v)}\``)
const UNKNOWN = 'not a key this solver knows; ofgpu-ultrafast solves two phases in a tank'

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
