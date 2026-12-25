// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-09: how ofgpu-vof solves the pressure of a tank. "cartesianMG" (SPEC-LIT 20.18) gives DIC's answer to the case's
// tolerance in a fraction of the time, on a mesh that is a full box of cells.
import type { TankForm } from './tank'
import type { TankGasFault } from './tankGas'

type Json = Record<string, unknown>
const isObj = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v)
const obj = (v: unknown): Json => (isObj(v) ? v : {})

export const TANK_MG = 'cartesianMG'
/** The rest of the entry of p_rgh in a case the form writes. */
export const TANK_PRESSURE = { tolerance: 1e-8, relTol: 0.001, maxIter: 2000 } as const
/** A tank that is a box of cells and nothing else: a round one, or one with a plate, has cells missing. */
export const tankTakesMg = (f: Pick<TankForm, 'shape' | 'baffles'>): boolean => f.shape === 'box' && !f.baffles.length
export const newTankPressure = (): NonNullable<TankForm['pressureSolver']> => ({ preconditioner: TANK_MG, own: true })

const rulesOf = (json: unknown): Json[] => {
  const v = obj(obj(json).numerics).solvers
  return Array.isArray(v) ? v.map(obj) : []
}
const takes = (rule: Json, name: string): boolean => {
  try {
    return typeof rule.match === 'string' && new RegExp(`^(?:${rule.match})$`).test(name)
  } catch {
    return false
  }
}

/** The entry of numerics.solvers that governs p_rgh and no other field, or null. */
export function tankPressureRule(json: unknown): number | null {
  const rules = rulesOf(json)
  const i = rules.findIndex((r) => takes(r, 'p_rgh'))
  return i < 0 || ['U', 'T', 'k', 'epsilon', 'omega'].some((v) => takes(rules[i], v)) ? null : i
}

export function readTankPressure(json: unknown): TankForm['pressureSolver'] {
  const i = tankPressureRule(json)
  if (i === null) return null
  const { match, solver, preconditioner, ...rest } = rulesOf(json)[i]
  // cartesianMG goes with PCG alone: an entry with another solver is a person's.
  if (typeof preconditioner !== 'string' || solver !== 'PCG') return null
  const as = Object.entries(TANK_PRESSURE)
  return { preconditioner, own: match === 'p_rgh' && (preconditioner === TANK_MG || preconditioner === 'DIC') && Object.keys(rest).length === as.length && as.every(([k, v]) => rest[k] === v) }
}

/**
 * The form after a change, with the preconditioner its shape asks for; `file` is the tank as its file has it, null for a new
 * one. An entry that is not the form's own is left alone, and so is DIC in a file whose tank is a box already.
 */
export function withTankPressure(file: TankForm | null, now: TankForm): TankForm {
  const p = now.pressureSolver
  if (!p?.own) return now
  const preconditioner = !tankTakesMg(now) ? 'DIC' : p.preconditioner === TANK_MG || !file || !tankTakesMg(file) ? TANK_MG : (file.pressureSolver?.preconditioner ?? p.preconditioner)
  return preconditioner === p.preconditioner ? now : { ...now, pressureSolver: { ...p, preconditioner } }
}

/** What to offer: the faster solve on a box that has DIC, or DIC where a person's cartesianMG does not fit any more. */
export function tankPressureOffer(f: TankForm): 'cartesianMG' | 'DIC' | null {
  const p = f.pressureSolver
  if (!p) return null
  if (!tankTakesMg(f)) return p.preconditioner === TANK_MG ? 'DIC' : null
  return p.preconditioner === 'DIC' ? TANK_MG : null
}
export const withTankPreconditioner = (f: TankForm, preconditioner: string): TankForm => (f.pressureSolver ? { ...f, pressureSolver: { ...f.pressureSolver, preconditioner } } : f)

const ONLY = 'cartesianMG preconditions PCG on p_rgh of ofgpu-vof only (SPEC-LIT 20.18)'
/** The parts of mesh that make something else of the block than a box of cells, with what the program says of it. */
const NO_BOX: Array<[string, string]> = [
  ['cyclic', 'it has a cyclic pair of patches, which cartesianMG does not take'],
  ['wedge', 'a wedge has faces that are not normal to an axis'],
  ['sector', 'a sector has faces that are not normal to an axis'],
]

/** Where a case names cartesianMG and ofgpu-vof refuses it, in its words; `unsure`: what the mesh of a file decides. */
export function cartesianMgFaults(json: unknown): { faults: TankGasFault[]; unsure: TankGasFault[] } {
  const out = { faults: [] as TankGasFault[], unsure: [] as TankGasFault[] }
  const doc = obj(json)
  const rules = rulesOf(json)
  const [mesh, governs] = [obj(doc.mesh), (i: number, v: string) => rules.findIndex((r) => takes(r, v)) === i]
  rules.forEach((r, i) => {
    if (r.preconditioner !== TANK_MG) return
    const at = `/numerics/solvers/${i}`
    if (!isObj(doc.vof) || !governs(i, 'p_rgh') || ['U', 'T', 'k', 'epsilon', 'omega'].some((v) => governs(i, v))) out.faults.push({ pointer: `${at}/preconditioner`, message: ONLY })
    else if (r.solver !== 'PCG') out.faults.push({ pointer: `${at}/solver`, message: 'preconditioner cartesianMG goes with solver PCG alone (SPEC-LIT 20.18); GAMG, DIC and DILU precondition the others' })
    else {
      const needs = 'cartesianMG needs a mesh that is a full box of cells with faces along the axes'
      const instead = 'Use preconditioner GAMG or DIC on this mesh (SPEC-LIT 141.13)'
      const part = NO_BOX.find(([k]) => (Array.isArray(mesh[k]) ? (mesh[k] as unknown[]).length > 0 : isObj(mesh[k])))
      if (part) out.faults.push({ pointer: `${at}/preconditioner`, message: `${needs}: ${part[1]}. ${instead}` })
      else if (mesh.kind === 'polymesh') out.unsure.push({ pointer: `${at}/preconditioner`, message: `${needs}; ofgpu-vof refuses it as it starts where the mesh of the file is none. ${instead}` })
      else if (isObj(obj(doc.vof).tank)) out.unsure.push({ pointer: `${at}/preconditioner`, message: `${needs}, and vof.tank takes cells out of it. ofgpu-vof does not run this tank and ofgpu-ultrafast does not read the entry; DIC is the word that fits` })
    }
  })
  return out
}
