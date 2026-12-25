// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The polyMesh of a .jsonc case with mesh.kind "polymesh" (SPEC-LIT §158.10): where mesh.path leads,
// which patches its boundary file holds, and the refusals the solver gives once it has read them
// (rust/src/io/case_json.rs polymesh_of), in the solver's words.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { parseBoundaryText, type PolyMeshPatch } from '../formats/polymesh.js'
import { resolveInWorkspace } from '../workspace/paths.js'
import { errorMessage } from './context.js'

type Json = Record<string, unknown>
const isObj = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v)

/** The solver's test (rust/src/io/regex.rs is_match): the pattern matches the whole name. One JS refuses matches nothing here. */
export function ruleMatches(rule: unknown, name: string): boolean {
  if (!isObj(rule) || typeof rule.match !== 'string') return false
  try {
    return new RegExp(`^(?:${rule.match})$`).test(name)
  } catch {
    return false
  }
}

/** mesh.path of a polymesh case; null for every other case, and where the path is not stated. */
export function polymeshPathOf(json: unknown): string | null {
  const mesh = isObj(json) && isObj(json.mesh) ? json.mesh : null
  return mesh?.kind === 'polymesh' && typeof mesh.path === 'string' ? mesh.path : null
}

/** Under the directory mesh.path names, in the solver's order. */
const PLACES = ['constant/polyMesh', 'polyMesh', '.']

export interface CaseBoundary {
  /** The directory mesh.path names, relative to the workspace. */
  dir: string
  patches: PolyMeshPatch[]
}

/** Where the polyMesh that `meshPath` names lies, from the case file's own folder: the three places the solver tries. `abs` null: in none of them. Rejects for a path outside the workspace. */
export async function findCasePolyMesh(meshPath: string, caseRel: string, workspaceRoot: string): Promise<{ dir: string; abs: string | null }> {
  const given = path.isAbsolute(meshPath) ? meshPath : path.join(path.resolve(workspaceRoot, path.dirname(caseRel)), meshPath)
  const { rel, abs } = resolveInWorkspace(workspaceRoot, given)
  const dir = rel === '' ? '.' : rel
  for (const sub of PLACES) {
    const at = path.join(abs, sub)
    const there = await Promise.all(['points', 'points.gz'].map((f) => fsp.stat(path.join(at, f)).then((s) => s.isFile(), () => false)))
    if (there.includes(true)) return { dir, abs: at }
  }
  return { dir, abs: null }
}

/** The boundary file of that polyMesh. Rejects with why it cannot be read. */
export async function readCaseBoundary(meshPath: string, caseRel: string, workspaceRoot: string): Promise<CaseBoundary> {
  const { dir, abs } = await findCasePolyMesh(meshPath, caseRel, workspaceRoot)
  if (abs === null) throw new Error(`cannot find a polyMesh under '${dir}'. Tried: ${PLACES.map((s) => path.posix.join(dir, s, 'points')).join(', ')}`)
  try {
    return { dir, patches: parseBoundaryText(await fsp.readFile(path.join(abs, 'boundary'), 'utf8')) }
  } catch (err) {
    throw new Error(`the boundary file of '${dir}': ${errorMessage(err)}`)
  }
}

/** What the solver refuses in a polymesh case once it has looked at the mesh: no polyMesh there, a cyclic patch, a patch a wedge rule governs, a patch no rule governs. [] for every other case. */
export async function polymeshFileChecks(json: unknown, caseRel: string, workspaceRoot: string): Promise<Array<{ pointer: string; message: string }>> {
  const meshPath = polymeshPathOf(json)
  if (meshPath === null) return []
  let boundary: CaseBoundary
  try {
    boundary = await readCaseBoundary(meshPath, caseRel, workspaceRoot)
  } catch (err) {
    return [{ pointer: '/mesh/path', message: `${errorMessage(err)} (SPEC-LIT §158.10)` }]
  }
  const rules: unknown[] = isObj(json) && Array.isArray(json.patches) ? json.patches : []
  // A pattern that cannot be read here may govern the patch: then nothing is said about a missing rule.
  const readable = rules.every((r) => {
    try {
      return isObj(r) && typeof r.match === 'string' && new RegExp(r.match) !== null
    } catch {
      return false
    }
  })
  const errors: Array<{ pointer: string; message: string }> = []
  for (const p of boundary.patches) {
    if (p.type.startsWith('cyclic') || 'neighbourPatch' in p.extra) {
      errors.push({ pointer: '/mesh/path', message: `${boundary.dir}: patch "${p.name}" is cyclic in the file - no \`patches\` rule can say cyclic, so a cyclic polyMesh is not read (SPEC-LIT §158.10)` })
      continue
    }
    const i = rules.findIndex((r) => ruleMatches(r, p.name))
    const rule = rules[i]
    if (!isObj(rule)) {
      if (readable) errors.push({ pointer: '/patches', message: `no rule matches boundary patch "${p.name}" - every case should end with a catch-all, e.g. { "match": ".*", "kind": "wall" }` })
    } else if (rule.kind === 'wedge') {
      errors.push({ pointer: `/patches/${i}`, message: `rule "${String(rule.match)}" has kind "wedge" and governs polyMesh patch "${p.name}" - a wedge rule is for mesh.wedge's mesh, and a polyMesh has no wedge sides to state (SPEC-LIT §158.10)` })
    }
  }
  return errors
}

/** Conditions on T that ofgpu-compressible rewrites at no iteration, and so refuses (rust/src/bin/compressible.rs, SPEC-LIT §126.7). */
const MOVING_T: ReadonlySet<unknown> = new Set(['thermalWallFunction', 'fixedFluxTemperature', 'inletOutlet', 'fixedProfile'])

/**
 * A case with physics.compressible goes to ofgpu-compressible alone, which takes no condition on T that moves with the
 * flow. A wall without a T gets one (thermalWallFunction, unless the wall treatment is lowRe), and so does an open side
 * (inletOutlet): the solver's lowering, `t_spec_for` in rust/src/io/case_json.rs. One error for each such rule.
 */
export async function compressibleTemperatureChecks(json: unknown, caseRel: string, workspaceRoot: string): Promise<Array<{ pointer: string; message: string }>> {
  if (!isObj(json) || !isObj(json.physics) || !isObj(json.physics.compressible) || !Array.isArray(json.patches)) return []
  const meshPath = polymeshPathOf(json)
  const mesh = isObj(json.mesh) ? json.mesh : {}
  // A mesh that cannot be read is polymeshFileChecks' to report.
  const names =
    meshPath !== null
      ? await readCaseBoundary(meshPath, caseRel, workspaceRoot).then((b) => b.patches.map((p) => p.name), () => [])
      : [...Object.values(isObj(mesh.boundaries) ? mesh.boundaries : {}), ...(Array.isArray(mesh.regions) ? mesh.regions.map((r) => (isObj(r) ? r.name : null)) : [])].filter((n): n is string => typeof n === 'string')
  const rules: unknown[] = json.patches
  const treatment = isObj(json.turbulence) ? json.turbulence.wallTreatment : undefined
  const errors = new Map<number, { pointer: string; message: string }>()
  for (const name of names) {
    const i = rules.findIndex((r) => ruleMatches(r, name))
    const rule = rules[i]
    if (!isObj(rule) || errors.has(i)) continue
    const stated = isObj(rule.T) ? rule.T.type : undefined
    const type = stated ?? (rule.kind === 'wall' && (rule.treatment ?? treatment) !== 'lowRe' ? 'thermalWallFunction' : rule.kind === 'open' ? 'inletOutlet' : undefined)
    if (!MOVING_T.has(type)) continue
    const how = stated === undefined ? `kind "${String(rule.kind)}" states no T and gets ${String(type)}` : `T is ${String(type)}`
    errors.set(i, { pointer: stated === undefined ? `/patches/${i}` : `/patches/${i}/T`, message: `patch "${name}": ${how}, which ofgpu-compressible refuses (SPEC-LIT §126.7); state T as zeroGradient (insulated) or fixedValue` })
  }
  return [...errors.values()]
}
