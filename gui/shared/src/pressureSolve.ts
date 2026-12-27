// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-20: preconditioner cartesianMG (SPEC-LIT 20.18, 141.13) of every program that has it: where a case names it and is
// refused, in the program's words, and where a case could have it and has not. The same of a .jsonc and of a folder.
import { getModel } from './registry'

type Json = Record<string, unknown>
const isObj = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v)
const obj = (v: unknown): Json => (isObj(v) ? v : {})

export const CARTESIAN_MG = 'cartesianMG'
/** Below so many cells nothing is said of how much faster it is. */
export const MG_MANY_CELLS = 50_000

/** One entry of the case's linear solvers. */
export interface SolveEntry {
  match: string
  /** The key of a folder's entry without quotes: it goes before every pattern. */
  exact: boolean
  solver: string | null
  preconditioner: string | null
  /** It holds settings of another method, or a form that one word does not change. */
  settings: boolean
  /** Where the entry is, for what is said of it. */
  at: string
}
export interface SolveCase {
  entries: SolveEntry[]
  /** The fields whose entry the program asks for. */
  reads: string[]
  program: 'vof' | 'lowmach' | 'compressible'
  /** Why the mesh is no box, in the program's words; undefined where only the mesh of a file tells. */
  mesh: string | null | undefined
}

const takes = (e: SolveEntry, name: string): boolean => {
  if (e.exact) return e.match === name
  try {
    return new RegExp(`^(?:${e.match})$`).test(name)
  } catch {
    return false
  }
}
/** The entry that governs a field, or -1: a plain key before a pattern, then the first there is. */
export function governing(entries: readonly SolveEntry[], name: string): number {
  const i = entries.findIndex((e) => e.exact && e.match === name)
  return i >= 0 ? i : entries.findIndex((e) => takes(e, name))
}

const PCG = ['PCG', 'CG', 'PPCG']
const BICG = ['PBiCGStab', 'BiCGStab', 'PBiCCCG']
/** What takes the word: the pressures, and G of radiation P1. */
const OWN = ['p', 'p_rgh', 'G']

/** The fields whose entry a program asks for, by the model and the physics of the case. */
export function solveFields(model: string | null, has: { p1?: boolean; directions?: boolean; species?: boolean; dust?: boolean; vof?: boolean }): string[] {
  const m = (model && getModel(model)?.name) ?? model ?? ''
  const one = /^kOmega/.test(m) ? 'omega' : /^SpalartAllmaras/.test(m) ? 'nuTilda' : 'epsilon'
  return ['p', ...(has.vof ? ['p_rgh'] : []), 'U', 'T', 'k', one, ...(/^kOmegaSST(LM|Gamma)$/.test(m) ? ['gamma'] : []), ...(m === 'kOmegaSSTLM' ? ['ReThetat'] : []),
    ...(has.p1 ? ['G'] : []), ...(has.directions ? ['Ii'] : []), ...(has.species ? ['Yi'] : []), ...(has.dust ? ['c'] : [])]
}

/** The parts of mesh that make something else of the block than a box of cells, with what the program says of it. */
const NO_BOX: Array<[string, string]> = [
  ['cyclic', 'it has a cyclic pair of patches, which cartesianMG does not take'],
  ['wedge', 'a wedge has faces that are not normal to an axis'],
  ['sector', 'a sector has faces that are not normal to an axis'],
]
/** A .jsonc case as far as this file goes. */
export function jsoncSolves(json: unknown, model: string | null): SolveCase {
  const doc = obj(json)
  const rules = obj(doc.numerics).solvers
  const word = (v: unknown) => (typeof v === 'string' ? v : null)
  const entries = (Array.isArray(rules) ? rules.map(obj) : []).map((r, i) => ({ match: word(r.match) ?? '(?!)', exact: false, solver: word(r.solver), preconditioner: word(r.preconditioner), settings: isObj(r.gamg), at: `/numerics/solvers/${i}` }))
  const rad = obj(doc.radiation)
  const mesh = obj(doc.mesh)
  const part = NO_BOX.find(([k]) => (Array.isArray(mesh[k]) ? (mesh[k] as unknown[]).length > 0 : isObj(mesh[k])))
  return {
    entries, mesh: part ? part[1] : mesh.kind === 'polymesh' ? undefined : null,
    program: isObj(doc.vof) ? 'vof' : isObj(obj(doc.physics).compressible) ? 'compressible' : 'lowmach',
    reads: solveFields(model, { vof: isObj(doc.vof), p1: rad.model === 'P1', directions: rad.model === 'fvDOM' && rad.solver !== 'sweep', species: isObj(doc.species) || Array.isArray(doc.species), dust: isObj(doc.dust) }),
  }
}

export interface MgFault { pointer: string; message: string }
const ONLY = "cartesianMG preconditions the pressure (p, p_rgh) and P1's G only (SPEC-LIT 20.18)"
const NONE = "this solver workspace has no Cartesian levels attached; they are built for p_rgh, for the p of the pressure backends and for P1's G (SPEC-LIT 20.18)"
/** What ofgpu-compressible says of a solver and a preconditioner of its two scalar equations, T first as it builds them (rust/src/compressible/energy.rs, pressure.rs). */
const GAS: Record<'T' | 'p', { pcg: string; dic: string; gamg: string }> = {
  T: {
    pcg: 'solvers/T/solver named PCG, and the energy matrix is ASYMMETRIC: its convection term div(mdot T) has no transpose, so conjugate gradients - defined only for symmetric systems (SPEC-LIT §8.2) - are not guaranteed to converge on it. Alternative: `PBiCGStab` with `DILU`',
    dic: 'solvers/T/preconditioner named DIC, and the energy matrix is asymmetric: DIC is the incomplete CHOLESKY factorisation (SPEC-LIT §21) and an asymmetric matrix has no Cholesky factor to approximate. Alternative: `PBiCGStab` with `DILU`',
    gamg: 'solvers/T/solver named GAMG, and the energy matrix is asymmetric; the compressible equations are PBiCGStab systems (SPEC-LIT §124.4, §125.5). Alternative: `PBiCGStab` with `DILU`',
  },
  p: {
    pcg: "solvers/p/solver named PCG, and the all-speed pressure matrix is ASYMMETRIC: (124.7)'s retarded convection term has no transpose, so conjugate gradients - defined only for symmetric systems (SPEC-LIT §8.2) - are not guaranteed to converge on it. Alternative: `PBiCGStab` with `DILU`",
    dic: 'solvers/p/preconditioner named DIC, and the all-speed pressure matrix is asymmetric: DIC is the incomplete CHOLESKY factorisation (SPEC-LIT §21) and an asymmetric matrix has no Cholesky factor to approximate. Alternative: `PBiCGStab` with `DILU`, the asymmetric case of the same algorithm',
    gamg: 'solvers/p/solver named GAMG, and only the incompressible pressure equation has the AMGX backend (SPEC-LIT §8.3); the all-speed equation is not served by it. Alternative: `PBiCGStab` with `DILU`',
  },
}
const NEEDS = 'cartesianMG needs a mesh that is a full box of cells with faces along the axes'
const INSTEAD = 'Use preconditioner GAMG or DIC on this mesh (SPEC-LIT 141.13)'

/** A solver or a preconditioner that the equation of T or of p of ofgpu-compressible does not take, whatever stands beside it. */
function gasFaults(c: SolveCase, i: number): MgFault[] {
  const e = c.entries[i]
  const of = (['T', 'p'] as const).find((v) => governing(c.entries, v) === i)
  if (c.program !== 'compressible' || !of) return []
  const solver = PCG.includes(e.solver ?? '') ? GAS[of].pcg : e.solver === 'GAMG' ? GAS[of].gamg : null
  return [
    ...(solver ? [{ pointer: `${e.at}/solver`, message: solver }] : []),
    ...(['DIC', 'FDIC'].includes(e.preconditioner ?? '') ? [{ pointer: `${e.at}/preconditioner`, message: GAS[of].dic }] : []),
  ]
}

/** Where a case names cartesianMG and its program refuses it, in its words, and what ofgpu-compressible refuses of any solver; `unsure`: what the mesh of a file decides. */
export function mgFaults(c: SolveCase): { faults: MgFault[]; unsure: MgFault[] } {
  const out = { faults: [] as MgFault[], unsure: [] as MgFault[] }
  c.entries.forEach((e, i) => {
    // The program names the solver before it comes to the preconditioner.
    out.faults.push(...gasFaults(c, i))
    if (e.preconditioner !== CARTESIAN_MG) return
    const of = c.reads.filter((v) => governing(c.entries, v) === i)
    const own = of.find((v) => (c.program === 'vof' ? v === 'p_rgh' : OWN.includes(v)))
    const at = `${e.at}/preconditioner`
    if (of.some((v) => !OWN.includes(v))) out.faults.push({ pointer: at, message: ONLY })
    else if (own === undefined) return
    else if (c.program === 'compressible' && own === 'p') out.faults.push({ pointer: at, message: NONE })
    else if (c.program === 'vof' ? !PCG.includes(e.solver ?? '') : e.solver === 'GAMG') {
      out.faults.push({ pointer: `${e.at}/solver`, message: c.program === 'vof' ? 'preconditioner cartesianMG goes with solver PCG alone (SPEC-LIT 20.18); GAMG, DIC and DILU precondition the others' : `solvers/${own}: preconditioner cartesianMG goes with solver PCG or PBiCGStab, and solver GAMG would leave it unread; use solver PCG (SPEC-LIT 20.18, 141.13)` })
    } else {
      const field = c.program === 'vof' ? '' : `solvers/${own}/preconditioner `
      if (c.mesh) out.faults.push({ pointer: at, message: `${field}${NEEDS}: ${c.mesh}. ${INSTEAD}` })
      else if (c.mesh === undefined) out.unsure.push({ pointer: at, message: `${NEEDS}; the program refuses it as it starts where the mesh of the file is none. ${INSTEAD}` })
    }
  })
  return out
}

/** The fields a program or a start of it solves that this case may not use now: an entry that has them too is not turned to cartesianMG. */
const OTHERS = ['U', 'T', 'k', 'epsilon', 'omega', 'nuTilda', 'gamma', 'ReThetat', 'Yi', 'c', 'Ii', 'Phi', 'h']
export interface PressureChange {
  field: 'p' | 'G'
  entry: number
  /** The entry governs other fields too: one of its own goes before it, with its tolerances. */
  own: boolean
}
/** The entries to change for `PCG` with `cartesianMG` on p, and on G where the case has P1; [] where p is not to be offered it. The mesh is not asked. */
export function pressureChanges(c: SolveCase): PressureChange[] {
  if (c.program !== 'lowmach') return []
  const of = (field: 'p' | 'G'): PressureChange | null => {
    const entry = governing(c.entries, field)
    const e = c.entries[entry]
    if (!e || e.settings || ![...PCG, ...BICG].includes(e.solver ?? '') || !['none', 'diagonal', 'DIC', 'DILU'].includes(e.preconditioner ?? '')) return null
    return { field, entry, own: OTHERS.some((v) => takes(e, v)) }
  }
  const p = of('p')
  const g = c.reads.includes('G') ? of('G') : null
  if (!p) return []
  // One entry for the two of them is changed once.
  return g && (g.own || g.entry !== p.entry) ? [p, g] : [p]
}

/** What is offered of a case, for its page. */
export interface PressureOffer {
  /** The file with the entry, and its hash. */
  file: string
  hash: string
  fields: Array<'p' | 'G'>
  cells: number
  /** The programs that take it, and run this case. */
  drivers: string[]
}
/** The change once made: the text as it was, to go back to while the file is still `hash`. */
export interface PressurePressed { file: string; hash: string; before: string }
