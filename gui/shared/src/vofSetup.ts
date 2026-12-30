// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-22: what ofgpu-vof refuses of a .jsonc as it sets up its run, and the schema lets through: the step, the alpha settings,
// the blocks of other programs, the numbers of its models and a closed tank (SPEC-LIT 20.2, 20.8 to 20.12, 20.16, 20.21; rust/src/io/case_vof.rs,
// VofControls::validate of rust/src/vof.rs), in its words. `alone`: ofgpu-ultrafast does not read the key and takes the case.
import { governing, jsoncSolves } from './pressureSolve'
import type { TankGasFault } from './tankGas'

type Json = Record<string, unknown>
const isObj = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v)
const obj = (v: unknown): Json => (isObj(v) ? v : {})
const stated = (v: unknown): boolean => v !== undefined && v !== null
const num = (v: unknown): v is number => typeof v === 'number'

const MAX_SUB_CYCLES = 100
/** Blocks that other programs run. */
const ELSEWHERE: Array<[string, string]> = [
  ['sources', 'ofgpu-lowmach'], ['parcels', 'ofgpu-lowmach'], ['species', 'ofgpu-lowmach'], ['chemistry', 'ofgpu-lowmach'], ['combustion', 'ofgpu-lowmach'],
  ['radiation', 'ofgpu-lowmach'], ['dust', 'ofgpu-lowmach'], ['vent', 'ofgpu-compressible'],
]
const FLUID: Array<[string, string]> = [
  ['PrtModel', 'the two-phase energy equation takes the constant turbulent Prandtl number Prt (SPEC-LIT 20.7)'],
  ['rheology', 'each phase of vof.phases is Newtonian, with its own mu or nu; there is no per-phase rheology (SPEC-LIT 20.3)'],
  ['beta', 'the body force is rho(alpha) g, and no thermal expansion is read (SPEC-LIT 20.5)'],
]
const POSITIVE = 'it must be finite and above zero'
const NOT_NEGATIVE = 'it must be finite and at least zero'

/** A closed tank (`gas`) and buoyancy (SPEC-LIT 20.21): what is refused beside what vof.gasSpace itself holds, which is in tankGas.ts. */
function gasFaults(gas: boolean, change: Json | null, outer: unknown, alone: (pointer: string, message: string) => void): void {
  if (change && typeof change.model === 'string' && change.model !== 'InterfaceHeat') {
    return gas
      ? alone('/vof/gasSpace', 'the pressure of a closed tank follows from its heat; it needs vof.phaseChange, model InterfaceHeat')
      : alone('/vof/buoyancy', 'what is warm rises, and the case has no temperature; it needs vof.phaseChange, model InterfaceHeat')
  }
  if (!gas) return
  if (change?.layer === 'none') alone('/vof/phaseChange/layer', '"none" beside vof.gasSpace, whose surface needs "age"')
  if (typeof change?.kinetics === 'string' && change.kinetics.trim() !== 'none') alone('/vof/phaseChange/kinetics', `"${change.kinetics.trim()}" beside vof.gasSpace, which holds the surface at the saturation of its pressure ("none")`)
  if (num(outer) && outer > 1) alone('/numerics/algorithm/outerCorrectors', `${outer}: a closed tank takes one; its gas is booked once a step`)
}

/** What ofgpu-vof needs and ofgpu-ultrafast does not read: a case that was written for the fast program may be without. */
export function vofLacks(json: unknown): string[] {
  const doc = obj(json)
  const vof = obj(doc.vof)
  // The table gives a fluid's name its surface tension.
  return ([['numerics', doc.numerics], ['physics.fluid', obj(doc.physics).fluid], ['run.deltaT', obj(doc.run).deltaT], ['vof.sigma', vof.fluid === undefined ? vof.sigma : 0]] as const).filter(([, v]) => !stated(v)).map(([k]) => k)
}

export function vofSetupFaults(json: unknown): { alone: TankGasFault[]; both: TankGasFault[] } {
  const out = { alone: [] as TankGasFault[], both: [] as TankGasFault[] }
  const alone = (pointer: string, message: string) => out.alone.push({ pointer, message })
  const both = (pointer: string, message: string) => out.both.push({ pointer, message })
  const doc = obj(json)
  const [vof, numerics, run, initial, physics] = [obj(doc.vof), obj(doc.numerics), obj(doc.run), obj(doc.initial), obj(doc.physics)]
  const change = isObj(vof.phaseChange) ? vof.phaseChange : null
  const hot = stated(initial.T)

  const algorithm = obj(numerics.algorithm)
  if (algorithm.kind === 'SIMPLE') alone('/numerics/algorithm/kind', 'SIMPLE is a steady algorithm and ofgpu-vof marches in time; write "PISO" or "PIMPLE", which mean the same step here')
  if (algorithm.correctors === 0) alone('/numerics/algorithm/correctors', '0; the step needs at least one pressure corrector')
  const outer = algorithm.outerCorrectors
  const gas = isObj(vof.gasSpace)
  if (gas || vof.buoyancy === true) gasFaults(gas, change, outer, alone)
  if (num(outer) && !(outer >= 1 && outer <= 1024)) alone('/numerics/algorithm/outerCorrectors', `${outer}; the outer loop takes 1 to 1024 passes per step (SPEC-LIT 20.11)`)
  if (typeof numerics.ddt === 'string') {
    const word = numerics.ddt.split(/[\s;]+/).find((t) => t !== '' && t !== 'bounded')
    if (word === 'backward') {
      if (change) alone('/vof/phaseChange', 'with numerics.ddt backward: the BDF2 mass flux of SPEC-LIT 20.11 carries no source term; use Euler')
    } else if (word !== 'Euler' && word !== 'euler') alone('/numerics/ddt', `"${numerics.ddt.trim()}" is not supported by ofgpu; available: Euler, backward`)
  }
  if (num(run.deltaT) && !(run.deltaT > 0)) alone('/run/deltaT', `${run.deltaT}; a two-phase run is transient and needs it above zero`)
  if (num(run.endTime) && !(run.endTime > 0)) both('/run/endTime', `${run.endTime}; a two-phase run is transient and needs it above zero`)

  const alpha = obj(vof.alpha)
  const most = num(alpha.maxAlphaSubCycles) ? alpha.maxAlphaSubCycles : MAX_SUB_CYCLES
  if (num(alpha.cAlpha) && !(alpha.cAlpha >= 0)) alone('/vof/alpha/cAlpha', `${alpha.cAlpha}; it is defined on [0, inf)`)
  if (num(alpha.maxAlphaCo) && !(alpha.maxAlphaCo > 0 && alpha.maxAlphaCo <= 1)) alone('/vof/alpha/maxAlphaCo', `${alpha.maxAlphaCo}; the explicit alpha update is bounded only up to a Courant number of 1 (SPEC-LIT 20.2)`)
  if (most < 1) alone('/vof/alpha/maxAlphaSubCycles', `${most}; at least one sub-cycle has to be taken`)
  else if (num(alpha.nAlphaSubCycles) && !(alpha.nAlphaSubCycles >= 1 && alpha.nAlphaSubCycles <= most)) alone('/vof/alpha/nAlphaSubCycles', `${alpha.nAlphaSubCycles}; a prescribed count runs from 1 to maxAlphaSubCycles (${most}). Omit it to derive the count from maxAlphaCo (SPEC-LIT 20.2)`)
  if (num(alpha.nAlphaLimiterIters) && alpha.nAlphaLimiterIters < 0) alone('/vof/alpha/nAlphaLimiterIters', `${alpha.nAlphaLimiterIters}; negative is not a count`)
  if (typeof vof.interfaceGravity === 'string' && !['mixture', 'sharp'].includes(vof.interfaceGravity.trim())) alone('/vof/interfaceGravity', `"${vof.interfaceGravity.trim()}" is not supported by ofgpu; available: mixture, sharp`)

  // Probes, forces and averages are read; what writes whole fields is the command line's (SPEC-LIT 166.1).
  if (isObj(doc.output)) {
    const { visualisation, exact, restart, probes, forces, average } = doc.output
    if ([visualisation, exact, restart].some(stated) || ![probes, forces, average].some(stated)) both('/output', 'ofgpu-vof writes through its command line; use -output, -writeInterval and -restartWrite')
  }
  for (const [key, runs] of ELSEWHERE) if (stated(doc[key]) && !(Array.isArray(doc[key]) && !(doc[key] as unknown[]).length)) both(`/${key}`, `ofgpu-vof does not read this block and would ignore it; ${runs} runs it`)
  if (stated(physics.compressible)) both('/physics/compressible', 'ofgpu-vof does not read this block and would ignore it; ofgpu-compressible runs it')
  if (stated(doc.motion)) both('/motion', "ofgpu-vof cannot move a mesh - the case's `motion` block is run by ofgpu-lowmach only (SPEC-LIT 105.12)")
  if (physics.buoyancy === 'boussinesq') both('/physics/buoyancy', 'boussinesq is not the two-phase body force - p_rgh carries rho(alpha) g.x in full (SPEC-LIT 20.5, 20.12). Write "densityRatio"')
  const fluid = obj(physics.fluid)
  for (const [key, why] of FLUID) if (stated(fluid[key])) both(`/physics/fluid/${key}`, why)
  if (hot && num(fluid.Prt) && !(fluid.Prt > 0)) alone('/physics/fluid/Prt', `${fluid.Prt}; the energy equation needs it finite and positive (SPEC-LIT 20.7)`)

  if (isObj(doc.initial)) {
    if (!stated(initial.alpha)) both('/initial/alpha', 'missing; a case with a vof block starts from a stated phase fraction')
    const regions = Array.isArray(initial.regions) ? initial.regions.map(obj) : []
    for (const [at, r] of [['/initial', initial] as const, ...regions.map((r, i) => [`/initial/regions/${i}`, r] as const)]) {
      if (num(r.alpha) && !(r.alpha >= 0 && r.alpha <= 1)) both(`${at}/alpha`, `${r.alpha} is not a phase fraction in [0, 1]`)
    }
    if (!hot) {
      regions.forEach((r, i) => stated(r.T) && both(`/initial/regions/${i}/T`, 'the case states no initial.T - there is no temperature to override (SPEC-LIT 125.8.1)'))
      const patches = Array.isArray(doc.patches) ? doc.patches.map(obj) : []
      patches.forEach((p, i) => stated(p.T) && both(`/patches/${i}/T`, 'the case states no initial.T, so no energy equation reads it'))
    }
  }

  const marangoni = isObj(vof.marangoni) ? vof.marangoni : null
  if (marangoni && !hot) both('/vof/marangoni/dSigmaDT', "a surface tension linear in T needs the energy equation of SPEC-LIT 20.7: state initial.T and each phase's cp and kappa")
  else if (marangoni && marangoni.dSigmaDT !== 0 && num(marangoni.sigmaMin) && !(marangoni.sigmaMin >= 0)) both('/vof/marangoni/sigmaMin', `${marangoni.sigmaMin}; the floor under sigma is finite and not negative (SPEC-LIT §87.2)`)
  if (change) {
    const cavitation = ['Kunz', 'Merkle', 'SchnerrSauer'].includes(String(change.model))
    const range = (keys: string[], ok: (v: number) => boolean, want: string) => {
      for (const key of keys) {
        const v = change[key]
        if (num(v) && !ok(v)) both(`/vof/phaseChange/${key}`, `${v}; ${want} (SPEC-LIT ${cavitation ? '20.8' : '20.16'})`)
      }
    }
    if (cavitation) {
      range(change.model === 'SchnerrSauer' ? ['n'] : ['UInf', 'tInf'], (v) => v > 0, POSITIVE)
      range(['Cc', 'Cv'], (v) => v >= 0, NOT_NEGATIVE)
    }
    if (change.model === 'InterfaceHeat') {
      // Without a layer named ofgpu-vof refuses the key, and ofgpu-ultrafast the number.
      if (change.layer !== 'none') range(['initialAge'], (v) => v >= 0, NOT_NEGATIVE)
      if (['Tanasawa', 'Schrage'].includes(String(change.kinetics))) range(['molarMass'], (v) => v <= 1, 'it must be above zero and at most 1 kg/mol (it is stated in kg/mol, not g/mol)')
    }
  }
  return out
}

/**
 * Whether ofgpu-vof takes the case with -graph, each step sent to the card as one graph (GUI-23; Vof::enable_step_graph of
 * rust/src/vof_step_graph.rs). What else it refuses no .jsonc can state: the single build, a fixed number of iterations, and the
 * boundary conditions weighted by the phase fraction. A closed tank (vof.gasSpace) and buoyancy run without it.
 */
export function vofTakesGraph(json: unknown): boolean {
  const doc = obj(json)
  if (!isObj(doc.vof)) return false
  const numerics = obj(doc.numerics)
  const outer = obj(numerics.algorithm).outerCorrectors
  const { entries } = jsoncSolves(json, null)
  const gamg = ['p_rgh', 'U', 'T'].map((name) => entries[governing(entries, name)]).some((e) => e?.solver === 'GAMG' || e?.preconditioner === 'GAMG')
  return !(gamg || stated(doc.turbulence) || stated(doc.vof.marangoni) || stated(doc.vof.gasSpace) || doc.vof.buoyancy === true || (num(outer) && outer > 1) || (typeof numerics.ddt === 'string' && /\bbackward\b/.test(numerics.ddt)))
}
