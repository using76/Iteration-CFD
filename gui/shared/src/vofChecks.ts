// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-21: what ofgpu-vof asks of the two phases, the temperature and vof.phaseChange beyond the schema (SPEC-LIT 20.7 to 20.9,
// 20.16, 20.20; rust/src/io/case_vof.rs), in its words; and what of them ofgpu-ultrafast does not take. For a case that
// either program may be meant for: one with a key of ofgpu-ultrafast's own is judged by that program's rules elsewhere.
import { isTankNamed } from './tank'
import { tankPhaseNames, withTankNumbers, type TankSaturated } from './tankFluid'
import type { TankGasFault } from './tankGas'

type Json = Record<string, unknown>
const isObj = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v)
const stated = (v: unknown): boolean => v !== undefined && v !== null
const AT = '/vof/phaseChange'
const FAST = ['ofgpu-ultrafast', 'ofgpu-ultrafast-verify']
const KINETICS = ['none', 'Tanasawa', 'Schrage']

export interface VofJudged { errors: TankGasFault[]; warnings: TankGasFault[]; not: string[] }

/** `table`: the numbers of the fluid the case names; null where it names none, or they are not known here. */
export function vofChecks(json: unknown, table: TankSaturated | null): VofJudged {
  const out: VofJudged = { errors: [], warnings: [], not: [] }
  if (!isObj(json) || !isObj(json.vof)) return out
  const named = isTankNamed(json)
  const full = named && table ? withTankNumbers(json, table) : json
  const vof = full.vof as Json
  const phases = Array.isArray(vof.phases) ? vof.phases.map((p) => (isObj(p) ? p : {})) : []
  const change = isObj(vof.phaseChange) ? vof.phaseChange : null
  const hot = isObj(json.initial) && stated(json.initial.T)
  const refuse = (pointer: string, message: string) => out.errors.push({ pointer, message })

  phases.forEach((p, i) => {
    for (const key of ['cp', 'kappa']) {
      const at = `/vof/phases/${i}/${key}`
      if (!hot && stated(p[key])) refuse(at, `${key} is read only by the two-phase energy equation of SPEC-LIT 20.7, which runs when the case states initial.T; this case states none`)
      // A name whose table is not known here still gives them.
      if (hot && !stated(p[key]) && !(named && !table && p[key] === undefined)) refuse(at, "missing; initial.T is given, so the energy equation of SPEC-LIT 20.7 is on, and it needs each phase's cp (J/(kg K)) and kappa (W/(m K))")
    }
  })
  if (change) changeFaults(change, phases, hot, named, refuse)
  phaseNames(phases, named && typeof (json.vof as Json).fluid === 'string' ? tankPhaseNames((json.vof as Json).fluid as string) : null, out)

  const fast = (pointer: string, message: string) => {
    out.warnings.push({ pointer, message })
    if (!out.not.includes(FAST[0])) out.not.push(...FAST)
  }
  if (change && typeof change.model === 'string' && change.model !== 'InterfaceHeat') fast(`${AT}/model`, `"${change.model}"; ofgpu-ultrafast knows "InterfaceHeat" alone, ofgpu-vof the others`)
  else if (change && typeof change.kinetics === 'string' && change.kinetics !== 'none') fast(`${AT}/kinetics`, `"${change.kinetics}"; ofgpu-ultrafast holds the surface at TSat ("none"); ofgpu-vof has the others`)
  else if (!change && hot) fast('/initial/T', "ofgpu-ultrafast solves a temperature with vof.phaseChange's model InterfaceHeat alone, and this case has none; ofgpu-vof runs it")
  if (stated(vof.marangoni)) fast('/vof/marangoni', 'ofgpu-ultrafast has no surface tension; ofgpu-vof runs it')
  return out
}

/** ofgpu-vof names a file by the first phase, and tells the two apart by their names; ofgpu-ultrafast does neither. */
function phaseNames(phases: Json[], own: [string, string] | null, out: VofJudged): void {
  const names = phases.map((p, i) => p.name ?? own?.[i])
  const bad = names.findIndex((n) => typeof n === 'string' && (n === '' || /[\s/\\]/.test(n)))
  if (bad >= 0) out.warnings.push({ pointer: `/vof/phases/${bad}/name`, message: `"${String(names[bad])}" must be one word without a slash; phase 1's name is part of the file name alpha.<name>. ofgpu-vof refuses the case; ofgpu-ultrafast takes it` })
  else if (names.length === 2 && typeof names[0] === 'string' && names[0] === names[1]) out.warnings.push({ pointer: '/vof/phases/1/name', message: `"${names[1]}" is phase 1's name too. ofgpu-vof refuses the case; ofgpu-ultrafast takes it` })
  else return
  out.not.push('ofgpu-vof')
}

function changeFaults(q: Json, phases: Json[], hot: boolean, named: boolean, refuse: (pointer: string, message: string) => void): void {
  const thermal = q.model === 'Lee' || q.model === 'InterfaceHeat'
  if (thermal && !hot) refuse(AT, `needs the energy equation, and the case states no initial.T (SPEC-LIT ${q.model === 'Lee' ? '20.9' : '20.16'})`)
  if (!thermal && hot && ['Kunz', 'Merkle', 'SchnerrSauer'].includes(String(q.model))) refuse(AT, 'with initial.T: the cavitation models of SPEC-LIT 20.8 carry no latent heat, and the energy equation of SPEC-LIT 20.7 would read the mass exchange as sensible heat; run without initial.T')
  const [a, b] = phases.map((p) => p.rho)
  if (typeof a === 'number' && typeof b === 'number' && a > 0 && a < b) refuse(AT, `phase 1 (rho ${a}) is the liquid and phase 2 (rho ${b}) its vapour, so rho1 >= rho2 is required; list the liquid first in vof.phases`)
  if (q.model === 'Lee') for (const key of ['rEvap', 'rCond']) if (typeof q[key] === 'number' && q[key] < 0) refuse(`${AT}/${key}`, `${q[key]}; it must be finite and at least zero (SPEC-LIT 20.9)`)
  if (q.model !== 'InterfaceHeat') return

  if (typeof q.layer === 'string' && !['none', 'age'].includes(q.layer.trim())) refuse(`${AT}/layer`, `"${q.layer}" is not supported by ofgpu; available: none, age`)
  const kinetics = typeof q.kinetics === 'string' ? q.kinetics.trim() : 'none'
  if (!KINETICS.includes(kinetics)) return refuse(`${AT}/kinetics`, `"${kinetics}" is not supported by ofgpu; available: ${KINETICS.join(', ')}`)
  const reads = kinetics === 'none' ? [] : kinetics === 'Tanasawa' ? ['sigma', 'molarMass'] : ['sigma', 'molarMass', 'pRef']
  for (const key of ['sigma', 'molarMass', 'pRef']) {
    const v = q[key]
    if (!reads.includes(key)) {
      if (stated(v)) refuse(`${AT}/${key}`, `kinetics ${kinetics} does not read it (SPEC-LIT 20.16)`)
      // A name gives the molar mass, where its table is not known here too.
    } else if (!stated(v) && !(named && key === 'molarMass' && v === undefined)) refuse(`${AT}/${key}`, `missing; kinetics ${kinetics} needs it (SPEC-LIT 20.16)`)
    else if (typeof v === 'number' && !(v > 0)) refuse(`${AT}/${key}`, `${v}; it must be finite and above zero (SPEC-LIT 20.16)`)
    else if (key === 'sigma' && typeof v === 'number' && v > 1) refuse(`${AT}/${key}`, `${v}; it must be above zero and at most 1 (SPEC-LIT 20.16)`)
  }
}
