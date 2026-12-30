// Case tools: read a JSONC or OpenFOAM case, validate it (schema + semantic
// rules from the registry), create one from a template, and edit one with
// JSON-pointer edits that keep the comments (jsonc-parser modify/applyEdits).
import fsp from 'node:fs/promises'
import path from 'node:path'
import { applyEdits, findNodeAtLocation, modify, parseTree, type JSONPath, type Node } from 'jsonc-parser'
import { caseSides, driversFor, getModel, isJsonCase, isTankNamed, MESH_PRESETS, MODELS, PICK_LISTS, statedBlocks, statesCompressible, readTankForm, tankBoilingFaults, tankBoilingKeys, tankGasFaults, tankLoadFaults, tankLoadKeys, tankSeaFaults, tankSeaKeys, tankPointNear, cartesianMgFaults, tankMayShut, tankMixingFaults, tankMixingKeys, tankShutPlates, tankStart, BULK_SUPERHEAT, tankWallFaults, tankWallKeys, withoutBoiling, withoutLoads, withoutMixing, withPlainWalls, withTankNumbers, vofChecks, vofLacks, vofSetupFaults, type CaseFormat, type Problem, type TankSaturated } from '@cfd/shared'
import { z } from 'zod'
import { replaceFile } from '../replaceFile.js'
import { caseInfoFromText, type CaseJsoncInfo } from '../formats/casejsonc.js'
import { getOptionalSchema, schemaFileFor, type CaseSchemaFile } from '../registry/schema.js'
import { errorMessage, fail, okResult, type ToolContext, type ToolDef, type ToolResult } from './context.js'
import { monitorChecks } from './monitorFacts.js'
import { unifiedDiff } from './diff.js'
import { resolveTool } from './paths.js'
import { compressibleTemperatureChecks, polymeshFileChecks, polymeshPathOf, readCaseBoundary } from './polymeshCase.js'
import { folderPressure, jsoncMgFaults, jsoncPressureWarning, withFastPressure } from './pressure.js'
import { sweepOffer, sweepOfferFolder } from './radiationSweep.js'
import { folderFluid, folderFluidFaults } from './folderFluid.js'
import { caseFluid, tankFluidAt, tankFluidProgram, tankFluidRanges } from './tankFluid.js'
import { chosenShip, seaRefusal } from './tankSea.js'
import { refuseCaseEdit } from './writeGuards.js'

export const CASE_TEXT_CAP = 32 * 1024
const FORMATTING = { insertSpaces: true, tabSize: 2, eol: '\n' }
const PRIMITIVE = String.raw`(?:-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|"(?:[^"\\]|\\.)*"|true|false|null)`
const FLAT_ARRAY = new RegExp(String.raw`\[\s*(${PRIMITIVE}(?:\s*,\s*${PRIMITIVE})*)\s*,?\s*\]`, 'g')

/** The jsonc-parser formatter puts every array element on its own line; case files write `[98, 42, 20]`, so arrays of primitives are collapsed back. */
export function compactArrays(text: string): string {
  return text.replace(FLAT_ARRAY, (_m, items: string) => `[${items.split(/\s*,\s*/).join(', ')}]`)
}

// ---------------------------------------------------------------------------
// Schema validation: the server registry when it is wired, else a structural check
// ---------------------------------------------------------------------------

export interface PointerError {
  pointer: string
  message: string
}

type SchemaValidator = (json: unknown) => PointerError[]

interface RegistryLike {
  validateCase(json: unknown): { ok: boolean; errors: PointerError[] }
}

interface SchemaModuleLike {
  getCaseSchema(candidates?: string[]): { validate(json: unknown): PointerError[] }
  getOptionalSchema?(file: 'cht-1.json' | 'dc-1.json', candidates?: string[]): { validate(json: unknown): PointerError[] } | null
}

const REQUIRED_TOP = ['name', 'mesh', 'physics', 'patches', 'initial', 'numerics', 'run']

export function structuralValidate(json: unknown): PointerError[] {
  const errors: PointerError[] = []
  if (typeof json !== 'object' || json === null || Array.isArray(json)) return [{ pointer: '/', message: 'case must be a JSON object' }]
  const obj = json as Record<string, unknown>
  for (const key of REQUIRED_TOP) if (!(key in obj)) errors.push({ pointer: `/${key}`, message: `must have required property '${key}'` })
  const mesh = obj.mesh as Record<string, unknown> | undefined
  if (mesh && typeof mesh === 'object') {
    if (typeof mesh.kind !== 'string' || !PICK_LISTS.meshKinds.includes(mesh.kind)) errors.push({ pointer: '/mesh/kind', message: `must be one of ${PICK_LISTS.meshKinds.join(', ')}` })
    // A missing cells/bounds is meshKindChecks' `required` error (SPEC-LIT §158.10), so only the
    // shape of a stated key is checked here, and only for the cartesian kind that states one.
    const cells = mesh.cells
    if (mesh.kind === 'cartesian' && cells !== undefined && (!Array.isArray(cells) || cells.length !== 3 || !cells.every((n) => Number.isInteger(n) && n >= 1))) errors.push({ pointer: '/mesh/cells', message: 'must be three positive integers' })
    const bounds = mesh.bounds as Record<string, unknown> | undefined
    if (mesh.kind === 'cartesian' && bounds !== undefined && (!bounds || !Array.isArray(bounds.min) || !Array.isArray(bounds.max))) errors.push({ pointer: '/mesh/bounds', message: 'must have min and max' })
  }
  return errors
}

/** Structural rules for a .cht.jsonc, used while docs/schema/cht-1.json is absent (the solver generates it). */
export function structuralValidateCht(json: unknown): PointerError[] {
  const errors: PointerError[] = []
  if (typeof json !== 'object' || json === null || Array.isArray(json)) return [{ pointer: '/', message: 'case must be a JSON object' }]
  const obj = json as Record<string, unknown>
  for (const key of ['name', 'regions', 'initial', 'run']) if (!(key in obj)) errors.push({ pointer: `/${key}`, message: `must have required property '${key}'` })
  const regions = obj.regions
  if (!Array.isArray(regions) || regions.length === 0) {
    errors.push({ pointer: '/regions', message: 'must be a non-empty array of regions' })
    return errors
  }
  const manifest = typeof obj.mesh === 'object' && obj.mesh !== null && !Array.isArray(obj.mesh) ? (obj.mesh as Record<string, unknown>) : null
  const hasManifest = manifest !== null && typeof manifest.regions === 'string'
  let fluidSeen = false
  for (let i = 0; i < regions.length; i++) {
    const r = regions[i]
    if (typeof r !== 'object' || r === null || Array.isArray(r)) {
      errors.push({ pointer: `/regions/${i}`, message: 'must be an object' })
      continue
    }
    const reg = r as Record<string, unknown>
    if (typeof reg.name !== 'string' || reg.name === '') errors.push({ pointer: `/regions/${i}/name`, message: 'must be a non-empty string' })
    const hasMesh = typeof reg.mesh === 'object' && reg.mesh !== null && !Array.isArray(reg.mesh)
    if (!hasMesh && !hasManifest) errors.push({ pointer: `/regions/${i}/mesh`, message: 'a region needs a mesh, or the case needs mesh.regions naming a regions.json' })
    if (reg.kind !== undefined && reg.kind !== 'solid' && reg.kind !== 'fluid') errors.push({ pointer: `/regions/${i}/kind`, message: 'must be one of solid, fluid' })
    if (reg.kind === 'fluid') {
      if (i !== 0 || fluidSeen) errors.push({ pointer: `/regions/${i}/kind`, message: 'a fluid region must be region 0, and there may be at most one (SPEC-LIT 47.14)' })
      fluidSeen = true
    }
  }
  return errors
}

/** Structural rules for a .dc.jsonc, used while docs/schema/dc-1.json is absent (the solver generates it). */
export function structuralValidateDc(json: unknown): PointerError[] {
  if (typeof json !== 'object' || json === null || Array.isArray(json)) return [{ pointer: '/', message: 'case must be a JSON object' }]
  return ['name', 'room', 'metrics', 'run'].filter((key) => !(key in json)).map((key) => ({ pointer: `/${key}`, message: `must have required property '${key}'` }))
}

const schemaValidatorPromises = new Map<CaseSchemaFile, Promise<SchemaValidator>>()

async function importOptional<T>(specifier: string): Promise<T | null> {
  try {
    return (await import(specifier)) as T
  } catch {
    return null
  }
}

function loadSchemaValidator(workspaceRoot: string, file: CaseSchemaFile): Promise<SchemaValidator> {
  const cached = schemaValidatorPromises.get(file)
  if (cached) return cached
  const task = (async (): Promise<SchemaValidator> => {
    if (file !== 'case-1.json') {
      // A cht or data-centre case validates against its own schema (NOT the registry,
      // which only knows case-1); without the file its structural rules apply.
      const schemaMod = await importOptional<SchemaModuleLike>('../registry/schema.js')
      if (schemaMod?.getOptionalSchema) {
        try {
          const schema = schemaMod.getOptionalSchema(file, [path.join(workspaceRoot, 'docs', 'schema', file)])
          if (schema) return (json: unknown) => schema.validate(json).map((e) => ({ pointer: e.pointer, message: e.message }))
        } catch {
          // a present-but-invalid schema file falls back to the structural rules
        }
      }
      return file === 'cht-1.json' ? structuralValidateCht : structuralValidateDc
    }
    const registry = await importOptional<{ getRegistry?: () => RegistryLike }>('../registry/index.js')
    if (registry?.getRegistry) {
      try {
        const reg = registry.getRegistry()
        return (json: unknown) => reg.validateCase(json).errors
      } catch {
        // fall through to the schema module
      }
    }
    const schemaMod = await importOptional<SchemaModuleLike>('../registry/schema.js')
    if (schemaMod?.getCaseSchema) {
      try {
        const schema = schemaMod.getCaseSchema([path.join(workspaceRoot, 'docs', 'schema', 'case-1.json')])
        return (json: unknown) => schema.validate(json).map((e) => ({ pointer: e.pointer, message: e.message }))
      } catch {
        // schema file missing in this workspace
      }
    }
    return structuralValidate
  })()
  schemaValidatorPromises.set(file, task)
  return task
}

/** Tests inject a validator for ONE file (case-1 by default); null restores every lazy lookup. */
export function setSchemaValidator(v: SchemaValidator | null, file: CaseSchemaFile = 'case-1.json'): void {
  if (v === null) {
    schemaValidatorPromises.clear()
    return
  }
  schemaValidatorPromises.set(file, Promise.resolve(v))
}

// ---------------------------------------------------------------------------
// Semantic checks
// ---------------------------------------------------------------------------

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

// --- mesh.kind (SPEC-LIT §158.10) -------------------------------------------
// The solver's text-level refusals (rust/src/io/case_json.rs polymesh_of),
// answered beside the schema: a polymesh case carries only mesh.path, a
// cartesian case states its own geometry, and anything without a mesh.kind is
// the schema's business. Every offence is reported, not just the first one the
// solver would stop at.

const UNSET_BOUNDS = { min: [0, 0, 0], max: [0, 0, 0] }
const STATED_BESIDE_POLYMESH =
  'stated beside mesh.kind "polymesh" - the mesh is the polyMesh mesh.path names, with its own geometry, cells and patches (SPEC-LIT §158.10)'

function deepEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true
  if (typeof a !== 'object' || a === null || typeof b !== 'object' || b === null) return false
  if (Array.isArray(a) || Array.isArray(b)) return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((x, i) => deepEqual(x, (b as unknown[])[i]))
  const ka = Object.keys(a)
  const kb = Object.keys(b)
  return ka.length === kb.length && ka.every((k) => deepEqual((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k]))
}

/** "Unset" (SPEC-LIT §158.10): absent, null, or exactly the solver's default. */
function isUnset(v: unknown, def: unknown): boolean {
  return v === undefined || v === null || deepEqual(v, def)
}

function isUnsetList(v: unknown): boolean {
  return v === undefined || v === null || (Array.isArray(v) && v.length === 0)
}

function isUnsetBoundaries(v: unknown): boolean {
  if (v === undefined || v === null) return true
  return isObject(v) && ['xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax'].every((f) => v[f] === '')
}

/** The mesh.kind refusals the solver gives before any mesh is read; [] for a case the schema answers. */
export function meshKindChecks(json: unknown): PointerError[] {
  const errors: PointerError[] = []
  if (!isObject(json) || !isObject(json.mesh)) return errors
  const mesh = json.mesh
  if (mesh.kind === 'polymesh') {
    for (const key of ['bounds', 'cells', 'boundaries', 'regions', 'grading', 'cyclic', 'wedge', 'sector'] as const) {
      const v = mesh[key]
      const unset = key === 'bounds' ? isUnset(v, UNSET_BOUNDS) : key === 'cells' ? isUnset(v, [0, 0, 0]) : key === 'boundaries' ? isUnsetBoundaries(v) : key === 'regions' || key === 'cyclic' ? isUnsetList(v) : v === undefined || v === null
      if (!unset) errors.push({ pointer: `/mesh/${key}`, message: STATED_BESIDE_POLYMESH })
    }
    if (json.motion !== undefined && json.motion !== null) errors.push({ pointer: '/motion', message: 'a moving mesh beside mesh.kind "polymesh" is refused - the motion path moves a block mesh\'s points (SPEC-LIT §158.10)' })
    if (mesh.path === undefined || mesh.path === null) errors.push({ pointer: '/mesh/path', message: 'required with mesh.kind "polymesh" (SPEC-LIT §158.10)' })
  } else if (mesh.kind === 'cartesian') {
    if (isUnset(mesh.bounds, UNSET_BOUNDS)) errors.push({ pointer: '/mesh/bounds', message: 'required with mesh.kind "cartesian" (SPEC-LIT §158.10)' })
    if (isUnset(mesh.cells, [0, 0, 0])) errors.push({ pointer: '/mesh/cells', message: 'required with mesh.kind "cartesian" (SPEC-LIT §158.10)' })
    if (isUnsetBoundaries(mesh.boundaries)) errors.push({ pointer: '/mesh/boundaries', message: 'required with mesh.kind "cartesian" (SPEC-LIT §158.10)' })
    if (mesh.path !== undefined && mesh.path !== null) {
      const p = typeof mesh.path === 'string' ? mesh.path : JSON.stringify(mesh.path)
      errors.push({ pointer: '/mesh/path', message: `"${p}" names a polyMesh, which is read only with mesh.kind "polymesh" - a cartesian case builds its own mesh (SPEC-LIT §158.10)` })
    }
  }
  return errors
}

export function semanticChecks(json: unknown): { errors: PointerError[]; warnings: PointerError[] } {
  const errors: PointerError[] = []
  const warnings: PointerError[] = []
  if (!isObject(json)) return { errors, warnings }
  errors.push(...meshKindChecks(json))
  const turbulence = isObject(json.turbulence) ? json.turbulence : null
  const initial = isObject(json.initial) ? json.initial : {}
  if (turbulence && typeof turbulence.model === 'string') {
    const spec = getModel(turbulence.model)
    if (!spec) {
      errors.push({ pointer: '/turbulence/model', message: `unknown turbulence model "${turbulence.model}"; available: ${MODELS.map((m) => m.name).join(', ')}` })
    } else {
      if (typeof turbulence.kind === 'string' && turbulence.kind !== spec.kind) errors.push({ pointer: '/turbulence/kind', message: `${spec.name} needs turbulence.kind "${spec.kind}", not "${turbulence.kind}"` })
      if (spec.requires.wallTreatment && turbulence.wallTreatment !== spec.requires.wallTreatment) {
        errors.push({ pointer: '/turbulence/wallTreatment', message: `${spec.name} needs wallTreatment "${spec.requires.wallTreatment}" (and a wall-resolving mesh)` })
      }
      for (const f of spec.requires.initial ?? []) {
        if (!(f in initial)) errors.push({ pointer: `/initial/${f}`, message: `${spec.name} needs an initial value for ${f}` })
      }
    }
  }
  if (turbulence && typeof turbulence.wallTreatment === 'string' && !PICK_LISTS.wallTreatments.includes(turbulence.wallTreatment)) {
    errors.push({ pointer: '/turbulence/wallTreatment', message: `unknown wall treatment; available: ${PICK_LISTS.wallTreatments.join(', ')}` })
  }
  if (json.output !== undefined && json.output !== null) {
    warnings.push({ pointer: '/output', message: 'the case has an output block: do not also pass -output on the command line (the driver refuses both)' })
  }
  const numerics = isObject(json.numerics) ? json.numerics : null
  const algorithm = numerics && isObject(numerics.algorithm) ? numerics.algorithm : null
  if (numerics && typeof numerics.ddt === 'string' && numerics.ddt !== 'steadyState' && algorithm?.kind === 'SIMPLE') {
    warnings.push({ pointer: '/numerics/algorithm/kind', message: `ddt "${numerics.ddt}" is transient but the algorithm is SIMPLE (SPEC-LIT §31.3: use PISO/PIMPLE or steadyState)` })
  }
  if (Array.isArray(json.patches) && json.patches.length === 0) warnings.push({ pointer: '/patches', message: 'no patch rules: every boundary falls back to the driver defaults' })
  // --- multi-region (.cht.jsonc) documents ---
  if (Array.isArray(json.regions)) {
    const names = new Map<string, number>()
    const known = new Set<string>()
    let fluidSeen = false
    let mechanicsSeen = false
    for (let i = 0; i < json.regions.length; i++) {
      const r = json.regions[i]
      if (!isObject(r)) continue
      if (typeof r.name === 'string') {
        if (names.has(r.name)) errors.push({ pointer: `/regions/${i}/name`, message: `duplicate region name "${r.name}" (first used by region ${names.get(r.name)})` })
        else names.set(r.name, i)
        known.add(r.name)
      }
      if (r.kind === 'fluid') {
        if (i !== 0 || fluidSeen) errors.push({ pointer: `/regions/${i}/kind`, message: 'a fluid region must be region 0, and there may be at most one (SPEC-LIT 47.14)' })
        fluidSeen = true
      }
      if (r.mechanics !== undefined) {
        if (r.kind === 'fluid') errors.push({ pointer: `/regions/${i}/mechanics`, message: 'mechanics on a fluid region: the solver refuses it (S9)' })
        else mechanicsSeen = true
      }
    }
    if (Array.isArray(json.interfaces)) {
      for (let i = 0; i < json.interfaces.length; i++) {
        const iface = json.interfaces[i]
        if (!isObject(iface)) continue
        for (const key of ['regionA', 'regionB']) {
          const name = iface[key]
          if (typeof name === 'string' && !known.has(name)) errors.push({ pointer: `/interfaces/${i}/${key}`, message: `interface names unknown region "${name}"; known: ${[...known].join(', ') || 'none'}` })
        }
      }
    }
    const mode = isObject(json.run) ? json.run.mode : undefined
    if (typeof mode === 'string' && mode === 'stress' && !mechanicsSeen) {
      errors.push({ pointer: '/run/mode', message: 'run.mode "stress" needs at least one region with a mechanics block; nothing would be solved' })
    }
    if (mechanicsSeen && (mode === undefined || mode === 'thermal')) {
      errors.push({ pointer: '/run/mode', message: `mechanics is written but mode is ${mode === 'thermal' ? 'thermal' : 'absent'}; the solver refuses this pair in both directions (SPEC-LIT 13.4.1)` })
    }
  }
  return { errors, warnings }
}

// ---------------------------------------------------------------------------
// Validation report + problems feed
// ---------------------------------------------------------------------------

export interface ValidationReport {
  ok: boolean
  format: CaseFormat
  errors: PointerError[]
  warnings: PointerError[]
  suggestedDrivers: string[]
  problems: Problem[]
  model: string | null
}

function offsetToLineCol(text: string, offset: number): { line: number; col: number } {
  let line = 1
  let last = 0
  for (let i = 0; i < offset && i < text.length; i++) {
    if (text.charCodeAt(i) === 10) {
      line++
      last = i + 1
    }
  }
  return { line, col: offset - last + 1 }
}

export function pointerToPath(pointer: string): string[] {
  if (pointer === '' || pointer === '/') return []
  return pointer
    .replace(/^\//, '')
    .split('/')
    .map((s) => s.replace(/~1/g, '/').replace(/~0/g, '~'))
}

/** JSONPath (numbers for array indices) for a pointer, resolved against the parsed tree; `-` appends. */
export function pointerToJsonPath(root: Node | undefined, pointer: string): JSONPath {
  const out: JSONPath = []
  let node = root
  for (const seg of pointerToPath(pointer)) {
    if (node?.type === 'array') {
      const idx = seg === '-' ? (node.children?.length ?? 0) : Number(seg)
      out.push(Number.isInteger(idx) ? idx : seg)
    } else out.push(seg)
    node = node ? findNodeAtLocation(node, [out[out.length - 1]]) : undefined
  }
  return out
}

function pointerLocation(text: string, root: Node | undefined, pointer: string): { line: number | null; col: number | null } {
  if (!root) return { line: null, col: null }
  const jsonPath = pointerToJsonPath(root, pointer)
  let node: Node | undefined = jsonPath.length ? findNodeAtLocation(root, jsonPath) : root
  for (let n = jsonPath.length - 1; !node && n >= 0; n--) node = findNodeAtLocation(root, jsonPath.slice(0, n))
  if (!node) return { line: null, col: null }
  const { line, col } = offsetToLineCol(text, node.offset)
  return { line, col }
}

function toProblems(relPath: string, text: string, source: 'schema' | 'semantic', severity: 'error' | 'warning', items: PointerError[]): Problem[] {
  const root = parseTree(text)
  return items.map((e) => ({
    id: `${relPath}:${source}:${e.pointer}:${e.message}`.slice(0, 200),
    severity,
    message: e.pointer && e.pointer !== '/' ? `${e.pointer}: ${e.message}` : e.message,
    source,
    path: relPath,
    ...pointerLocation(text, root, e.pointer),
    runId: null,
    logSeq: null,
    hint: null,
  }))
}

/** A case in which a fluid loads an elastic solid (cases/turekHron/fsi1.jsonc). ofgpu-cht refuses the pair, and no other program reads regions. */
function fluidMovesSolid(info: CaseJsoncInfo): boolean {
  return info.regions.some((r) => r.kind === 'fluid') && (info.mode === 'stress' || info.regions.some((r) => r.mechanics !== null))
}

/** And for the layer that is left to the cells. */
const NO_LAYER = '"none"; ofgpu-ultrafast\'s surface layer is "age" always'

/** The drivers that can run a JSONC case: by its model (any spelling the solver takes), its gas and its top-level blocks. */
function jsoncDrivers(info: CaseJsoncInfo): string[] {
  if (fluidMovesSolid(info)) return []
  return driversFor(info.model && getModel(info.model) ? info.model : null, 'jsonc', statesCompressible(info.json), statedBlocks(info.json))
}

/**
 * Keys of the `vof` block ofgpu-ultrafast reads and docs/schema/case-1.json, generated from ofgpu-vof's reader, does
 * not have (ultrafast-mode/README.md). Such a case is right for the fast solver and refused by ofgpu-vof, so the
 * schema's complaint becomes a warning. A key the schema learns is no complaint any more and needs nothing here.
 */
const ULTRAFAST_KEYS: ReadonlySet<string> = new Set(['/vof/tank', '/vof/gasSpace', '/vof/buoyancy', '/vof/phases/0/beta', '/vof/phases/1/beta', '/vof/motion/spectrum'])
/** Of those, what an ofgpu-vof reads from SPEC-LIT 20.21 on, and an older one, and its schema, do not. */
const GAS_KEYS: ReadonlySet<string> = new Set(['/vof/gasSpace', '/vof/buoyancy', '/vof/phases/0/beta', '/vof/phases/1/beta'])

/** What the schema asks for and ofgpu-ultrafast has no use for: a case only it runs may leave them out. */
const FAST_UNREAD: ReadonlySet<string> = new Set(['/numerics', '/physics/fluid', '/run/deltaT'])
/** Nor of vof.sigma, 0 when it is absent; written in, since what is missing inside the optional block fails the whole block (`anyOf`). */
function withSigma(json: unknown): unknown {
  return isObject(json) && isObject(json.vof) && json.vof.sigma === undefined ? { ...json, vof: { ...json.vof, sigma: 0 } } : json
}

/** The ship's response a sea names: there, whole, and with the sea's heading. */
async function shipFaults(vof: Record<string, unknown>, dir: string): Promise<PointerError[]> {
  const { rao, heading } = (vof.motion as { spectrum: { rao: string; heading: number } }).spectrum
  const ship = await chosenShip(dir, rao)
  if (!ship?.rao) return [{ pointer: '/vof/motion/spectrum/rao', message: `${rao}: ${ship?.fault?.en ?? 'names no file'}` }]
  const [from, to] = [ship.rao.headings[0], ship.rao.headings.at(-1)!]
  return heading >= from && heading <= to ? [] : [{ pointer: '/vof/motion/spectrum/heading', message: `${heading} degrees; ${rao} has ${from} to ${to}, and is not extrapolated` }]
}

/** ofgpu-ultrafast's words for the one strain that ofgpu-vof has and it has not (ultrafast-mode/src/case.rs). */
const NO_STRAIN = `"resolved"; ofgpu-ultrafast knows "none" alone: its layer is not thinned by the strain of the cells' velocity. ofgpu-vof has "resolved"`
/**
 * What the thin layer's keys say to each program (SPEC-LIT 20.12, 20.17; ultrafast-mode/src/case.rs `read_change`):
 * ofgpu-ultrafast's layer is "age" always and its strain "none"; ofgpu-vof's is "none" unless stated, and "none" reads
 * none of the three. `not`: the programs that refuse the case for it.
 */
function layerChecks(json: unknown): { errors: PointerError[]; warnings: PointerError[]; not: string[] } {
  const out = { errors: [] as PointerError[], warnings: [] as PointerError[], not: [] as string[] }
  const at = '/vof/phaseChange'
  const doc = isObject(json) ? json : {}
  const change = isObject(doc.vof) && isObject(doc.vof.phaseChange) ? doc.vof.phaseChange : null
  if (change?.model !== 'InterfaceHeat') return out
  if (change.layer === 'none') {
    out.not.push('ofgpu-ultrafast', 'ofgpu-ultrafast-verify')
    out.warnings.push({ pointer: `${at}/layer`, message: NO_LAYER })
  }
  const stated = ['initialAge', 'strain', 'renewal'].filter((k) => change[k] !== undefined && change[k] !== null)
  const known = (key: string, program: string, names: string[]) => {
    const v = change[key]
    if (typeof v === 'string' && !names.includes(v)) out.errors.push({ pointer: `${at}/${key}`, message: `"${v}"; ${program} knows ${names.map((n) => `"${n}"`).join(' and ')}` })
  }
  known('renewal', 'ofgpu-ultrafast', ['breaking', 'none'])
  known('strain', 'ofgpu-vof', ['none', 'resolved'])
  if (change.layer === 'none') out.errors.push(...stated.map((k) => ({ pointer: `${at}/${k}`, message: 'layer none does not read it (SPEC-LIT 20.17)' })))
  else if (change.layer === undefined && stated.length) {
    out.not.push('ofgpu-vof')
    out.warnings.push(...stated.filter((k) => !(k === 'strain' && change.strain === 'resolved')).map((k) => ({ pointer: `${at}/${k}`, message: 'ofgpu-vof refuses it unless vof.phaseChange.layer is "age"; ofgpu-ultrafast, whose layer is "age" always, reads it' })))
  }
  if (change.strain === 'resolved') {
    out.not.push('ofgpu-ultrafast', 'ofgpu-ultrafast-verify')
    // Without "layer": "age" ofgpu-vof refuses the key as well: no program is left.
    if (change.layer !== 'none') out[change.layer === undefined ? 'errors' : 'warnings'].push({ pointer: `${at}/strain`, message: NO_STRAIN + (change.layer === undefined ? ' beside "layer": "age"' : '') })
  }
  const turbulence = isObject(doc.turbulence) ? doc.turbulence : {}
  const closure = typeof turbulence.model === 'string' && turbulence.model !== 'laminar'
  if (closure && change.layer === 'age') {
    if (change.renewal === 'breaking') out.errors.push({ pointer: `${at}/renewal`, message: '"breaking" cannot be here: with a turbulence closure the surface is renewed by the closure\'s own dissipation; state "none" or leave it out' })
    else if (change.renewal === undefined) out.warnings.push({ pointer: `${at}/renewal`, message: 'with a turbulence closure ofgpu-vof takes "none" for it: a breaking surface is not renewed by this law' })
  }
  return out
}

/** Properties of the two fluids that both tank programs refuse and the schema lets through, in ofgpu-ultrafast's words (its case.rs; SPEC-LIT 20.12). */
function propertyFaults(json: unknown, named: boolean): PointerError[] {
  const vof = isObject(json) && isObject(json.vof) ? json.vof : {}
  const change = isObject(vof.phaseChange) ? vof.phaseChange : null
  const hot = isObject(json) && isObject(json.initial) && json.initial.T !== undefined && json.initial.T !== null
  const out: PointerError[] = []
  const above = (of: Record<string, unknown>, at: string, keys: string[]) => {
    for (const k of keys) if (typeof of[k] === 'number' && !(of[k] > 0)) out.push({ pointer: `${at}/${k}`, message: `${of[k]}; it is above zero` })
  }
  if (change) above(change, '/vof/phaseChange', ['TSat', 'latentHeat'])
  for (const [i, p] of (Array.isArray(vof.phases) ? vof.phases : []).entries()) {
    if (!isObject(p)) continue
    const at = `/vof/phases/${i}`
    if (change || hot) above(p, at, ['cp', 'kappa'])
    const thick = [p.mu, p.nu].filter((v) => v !== undefined && v !== null)
    if (thick.length === 2 || (!thick.length && !named)) out.push({ pointer: at, message: 'state one of mu (dynamic) and nu (kinematic)' })
    else if ((typeof p.rho === 'number' && !(p.rho > 0)) || (typeof thick[0] === 'number' && !(thick[0] >= 0))) out.push({ pointer: at, message: 'a density is above zero and a viscosity not below it' })
  }
  if (typeof vof.sigma === 'number' && !(vof.sigma >= 0)) out.push({ pointer: '/vof/sigma', message: `${vof.sigma}; a surface tension is not negative` })
  return out
}

function withoutKeys(json: unknown, pointers: string[]): unknown {
  const copy = structuredClone(json)
  for (const p of pointers) {
    const keys = pointerToPath(p)
    const last = keys.pop()!
    const parent = keys.reduce<unknown>((v, k) => (v !== null && typeof v === 'object' ? (v as Record<string, unknown>)[k] : undefined), copy)
    if (parent !== null && typeof parent === 'object') delete (parent as Record<string, unknown>)[last]
  }
  return copy
}

/** Numbers for a case whose fluid the program could not give: they fill the places the schema wants filled, and are shown to nobody. */
const ANY_SIDE = { rho: 1, mu: 1, cp: 1, kappa: 1 }
const ANY_FLUID: TankSaturated = { name: 'nitrogen', pressure: 1, TSat: 1, latentHeat: 1, sigma: 0, molarMass: 1, liquid: ANY_SIDE, vapour: ANY_SIDE }

/**
 * With boiling at the walls ofgpu-ultrafast refuses liquid that starts further above saturation than `bulkSuperheat` at its
 * own depth, in whichever region or cell it is; `json` has the numbers of the fluid in it. In its words.
 */
async function warmLiquid(json: unknown, table: TankSaturated): Promise<{ errors: PointerError[]; warnings: PointerError[] }> {
  const { vof, physics } = json as { vof: Record<string, unknown>; physics: { gravity: number[] } }
  const change = vof.phaseChange as Record<string, unknown> | undefined
  if (change?.model !== 'InterfaceHeat' || change.boiling !== 'poolBoiling') return { errors: [], warnings: [] }
  const start = tankStart(json)
  if (!start) return { errors: [], warnings: [{ pointer: '/initial/T', message: 'not checked whether liquid starts too warm for vof.phaseChange.boiling: the mesh, the gravity or the start is not plain; ofgpu-ultrafast <case> -check tells it' }] }
  const bulk = typeof change.bulkSuperheat === 'number' ? change.bulkSuperheat : BULK_SUPERHEAT
  const [rho, TSat] = [(vof.phases as Array<{ rho: number }>)[0].rho, change.TSat as number]
  const g = Math.hypot(...physics.gravity)
  let [most, depth] = [0, 0]
  // At a depth liquid boils later than at the surface: what is not above there needs no question.
  for (const q of [...start.liquid].sort((a, b) => b.T - a.T || a.depth - b.depth)) {
    if (q.T - TSat <= Math.max(most, bulk + 1e-3)) break
    const at = q.depth > 0 ? await tankFluidAt(tankFluidProgram(), table.name, table.pressure + rho * g * q.depth) : null
    const above = q.T - TSat - (at && 'table' in at ? at.table.TSat - table.TSat : 0)
    if (above > most) [most, depth] = [above, q.depth]
  }
  if (!(most > bulk + 1e-3)) return { errors: [], warnings: [] }
  return { errors: [{ pointer: '/initial/T', message: `${depth.toFixed(3)} m below the surface there is liquid ${most.toFixed(3)} K above saturation at its depth, more than vof.phaseChange.bulkSuperheat (${bulk} K): it would boil by itself, which is not solved` }], warnings: [] }
}

/** What ofgpu-ultrafast refuses once it has the mesh, as far as the tank form can tell it: what is sure, and what the cells decide. */
function meshRefusals(json: unknown, table: TankSaturated | null): { errors: PointerError[]; warnings: PointerError[] } {
  const read = readTankForm(json, table)
  const out = { errors: [] as PointerError[], warnings: [] as PointerError[] }
  if (!read.ok) return out
  const at = (json as { vof: { pressurePoints?: Array<{ position: number[] }> } }).vof.pressurePoints
  const rooms = 'the tank into rooms that share no opening, one or more of them closed all round, and the pressure is solved as that of one room; a hole in the plate, of a cell or more, joins them'
  if (tankShutPlates(read.form).length) out.errors.push({ pointer: '/vof/tank/baffles', message: `part ${rooms}` })
  else if (tankMayShut(read.form)) out.warnings.push({ pointer: '/vof/tank/baffles', message: `may part ${rooms}. Whether each room of this round tank reaches the open top depends on the cells; ofgpu-ultrafast refuses it where one does not` })
  read.form.points.forEach((p, i) => {
    const q = tankPointNear(read.form, p.at)
    const [pointer, where] = [`/vof/pressurePoints/${i}/position`, `[${at![i].position.map((v) => (Number.isInteger(v) ? v.toFixed(1) : v)).join(', ')}] is`]
    if (q.is === 'far') out.errors.push({ pointer, message: `${where} ${q.distance.toFixed(4)} m from the nearest wall, more than a cell; the pressure is given at the walls` })
    else if (q.is === 'maybe') out.warnings.push({ pointer, message: `${where} about ${q.distance.toFixed(4)} m from the nearest wall, by which it may be more than a cell off; ofgpu-ultrafast then refuses it, for the pressure is given at the walls` })
  })
  return out
}

export async function validateCaseText(text: string, relPath: string, workspaceRoot: string): Promise<ValidationReport> {
  const info = caseInfoFromText(text, relPath)
  const file = schemaFileFor(relPath)
  const parseErrors: PointerError[] = info.errors.map((e) => ({ pointer: '/', message: `parse error at line ${e.line}:${e.col}: ${e.message}` }))
  const validate = await loadSchemaValidator(workspaceRoot, file)
  // A fluid by its name gives the numbers of both phases: the schema sees them in place of the name, which is judged in the programs' words below.
  const named = info.json !== null && !parseErrors.length && isTankNamed(info.json)
  const fluid = named ? await caseFluid(text, info.json, tankFluidProgram()) : null
  // Walls that ofgpu-ultrafast alone reads are judged by its own words below, and the schema sees plain ones.
  const walls = info.json !== null && !parseErrors.length ? tankWallKeys(info.json) : []
  const boiling = info.json !== null && !parseErrors.length ? tankBoilingKeys(info.json) : []
  // What asks for output alone does not make a case one program's: the run manager takes it out for ofgpu-vof.
  const loads = info.json !== null && !parseErrors.length ? tankLoadKeys(info.json) : []
  const mixing = info.json !== null && !parseErrors.length ? tankMixingKeys(info.json) : []
  const judged = withoutLoads(withoutMixing(withoutBoiling(withPlainWalls(fluid ? withTankNumbers(info.json, fluid.table ?? ANY_FLUID) : info.json))))
  const complaints = info.json === null || parseErrors.length ? [] : validate(judged)
  const odd = [...new Set(complaints.filter((e) => ULTRAFAST_KEYS.has(e.pointer)).map((e) => e.pointer))]
  // A schema that knows a key can still find fault with what it holds: that is told below in the programs' words, and the case is no less ofgpu-vof's.
  const keys = odd.filter((p) => !GAS_KEYS.has(p) || complaints.some((e) => e.pointer === p && e.message.startsWith('must NOT have additional properties')))
  const fastOnly = [...keys, ...walls, ...boiling, ...mixing]
  // One such key makes the whole optional block fail its `anyOf`, with complaints of their own: the rest is judged without the keys.
  // A closed or buoyant case may have been written for the fast program alone, without what the other needs: that is told as such.
  const gasCase = !fastOnly.length && !parseErrors.length && isObject(info.json) && isObject(info.json.vof) && (isObject(info.json.vof.gasSpace) || info.json.vof.buoyancy === true)
  const schemaErrors: PointerError[] = fastOnly.length || gasCase ? validate(withSigma(withoutKeys(judged, odd))).filter((e) => !(FAST_UNREAD.has(e.pointer) && e.message.startsWith('must have required property'))) : odd.length ? validate(withoutKeys(judged, odd)) : complaints
  const sem = info.json === null ? { errors: [], warnings: [] } : semanticChecks(info.json)
  if (fluid?.fault) sem.errors.push({ pointer: fluid.fault.pointer, message: fluid.fault.words.en })
  const phases = named ? (info.json as { vof: { phases?: unknown } }).vof.phases : undefined
  if (Array.isArray(phases) && phases.length !== 2) sem.errors.push({ pointer: '/vof/phases', message: `names ${phases.length} phase(s); this is a two-phase solver` })
  // The table fills in what a phase does not state; what it does state is used as it is.
  if (!fluid?.fault) sem.errors.push(...propertyFaults(info.json, named))
  let noWayOut = false
  // The gas of the tank, buoyancy and the layer. A fluid that is wrong itself is told alone, as the program does.
  if (!parseErrors.length && isObject(info.json) && isObject(info.json.vof) && !fluid?.fault) {
    const vof = info.json.vof
    const highest = named ? ((await tankFluidRanges(tankFluidProgram()))?.find((r) => r.name === vof.fluid)?.pressure[1] ?? null) : null
    const sides = caseSides(info.json)
    const open = (sides ?? []).some((s) => s.kind !== 'wall' && s.kind !== 'empty')
    noWayOut = sides !== null && !open && isObject(vof.phaseChange) && !isObject(vof.gasSpace)
    sem.errors.push(...tankGasFaults(info.json, named ? { name: String(vof.fluid), pressure: Number(vof.pressure), highest } : null, open), ...tankWallFaults(info.json), ...tankBoilingFaults(info.json), ...tankMixingFaults(info.json), ...tankLoadFaults(info.json), ...tankSeaFaults(info.json))
    if (tankSeaKeys(info.json).length && !sem.errors.some((e) => e.pointer.startsWith('/vof/motion'))) {
      const dir = path.dirname(path.resolve(workspaceRoot, relPath))
      const ship = await shipFaults(vof, dir)
      const said = ship.length ? null : await seaRefusal(info.json, dir, tankFluidProgram())
      sem.errors.push(...ship, ...(said && said !== 'unasked' ? [{ pointer: '/vof/motion/spectrum', message: said }] : []))
      if (said === 'unasked') sem.warnings.push({ pointer: '/vof/motion/spectrum', message: 'not checked in this sea: ofgpu-ultrafast, which is not built on this machine, alone knows whether the ship\'s file covers its waves' })
    }
    if (!sem.errors.length) {
      const more = meshRefusals(info.json, fluid?.table ?? null)
      const warm = fluid?.table ? await warmLiquid(withTankNumbers(info.json, fluid.table), fluid.table) : { errors: [], warnings: [] }
      sem.errors.push(...warm.errors, ...more.errors)
      sem.warnings.push(...warm.warnings, ...more.warnings)
    }
  }
  // ofgpu-ultrafast does not read numerics.solvers: in a case that it alone runs, the entry is only odd.
  const mg = isObject(info.json) && isObject(info.json.vof) ? cartesianMgFaults(info.json, info.model) : await jsoncMgFaults(info.json, info.model, relPath, workspaceRoot)
  sem.errors.push(...(fastOnly.length ? [] : mg.faults))
  sem.warnings.push(...(fastOnly.length ? mg.faults : []), ...mg.unsure)
  // A fluid that is wrong itself is told alone.
  const phasesAs = fastOnly.length || fluid?.fault || parseErrors.length ? { errors: [], warnings: [], not: [] } : vofChecks(info.json, fluid?.table ?? null)
  sem.errors.push(...phasesAs.errors)
  sem.warnings.push(...phasesAs.warnings)
  const layer = layerChecks(info.json)
  sem.errors.push(...layer.errors)
  sem.warnings.push(...layer.warnings)
  // What ofgpu-vof alone refuses is an error where ofgpu-ultrafast does not run the case either.
  const setup = fastOnly.length || fluid?.fault || parseErrors.length || !isObject(info.json) || !isObject(info.json.vof) ? { alone: [], both: [] } : vofSetupFaults(info.json)
  if (gasCase) setup.alone.push(...vofLacks(info.json).map((k) => ({ pointer: `/${k.replace('.', '/')}`, message: `missing field \`${k.split('.').at(-1)}\`` })))
  if (noWayOut && !fastOnly.length && !setup.both.length && !setup.alone.length) setup.alone.push({ pointer: '/vof/phaseChange', message: 'phase change (SPEC-LIT 20.8) changes the volume of the two incompressible phases, so p_rgh needs a fixed level for the dilatation to leave through; this case has none (a sealed domain). Open a side, or give the gas a pressure of its own (vof.gasSpace)' })
  sem.errors.push(...setup.both)
  const left = setup.both.length ? [] : jsoncDrivers(info).filter((d) => ![...layer.not, ...phasesAs.not].includes(d))
  if (left.includes('ofgpu-ultrafast')) sem.warnings.push(...setup.alone.map((e) => ({ ...e, message: `${e.message}. ofgpu-vof refuses the case; ofgpu-ultrafast takes it` })))
  else sem.errors.push(...setup.alone)
  if (fastOnly.length) for (const w of layer.warnings.filter((w) => w.message === NO_STRAIN || w.message === NO_LAYER)) sem.errors.push({ pointer: w.pointer, message: `${w.message}, and ${fastOnly[0].slice(1).replaceAll('/', '.')} is read by ofgpu-ultrafast alone: no program runs the two together` })
  if (fluid?.unasked) sem.warnings.push({ pointer: '/vof/fluid', message: 'not checked at this pressure: the table is in ofgpu-ultrafast, which is not built on this machine or is older than its command "fluid"' })
  if (!parseErrors.length) sem.errors.push(...(await polymeshFileChecks(info.json, relPath, workspaceRoot)), ...(await compressibleTemperatureChecks(info.json, relPath, workspaceRoot)))
  // SPEC-LIT §166: probes, forces and averages, refused as the programs do; and ofgpu-ultrafast takes no `output` at all.
  const runs = jsoncDrivers(info).filter((d) => ((fastOnly.length === 0 && setup.alone.length === 0) || d !== 'ofgpu-vof') && ![...layer.not, ...phasesAs.not].includes(d))
  const monitor = parseErrors.length || file !== 'case-1.json' ? { errors: [], warnings: [], not: [] } : await monitorChecks(info.json, relPath, workspaceRoot, runs)
  sem.errors.push(...monitor.errors)
  sem.warnings.push(...monitor.warnings)
  if (!parseErrors.length) sem.warnings.push(...sweepOffer(info.json, (j) => !validate(j).some((e) => e.pointer === '/radiation/solver')))
  const warnings = [...sem.warnings, ...loads.filter((p) => !sem.errors.some((o) => o.pointer.startsWith(p))).map((pointer) => ({ pointer, message: 'only ofgpu-ultrafast reads this key; ofgpu-vof refuses a case that states it, so the studio starts ofgpu-vof on a copy without it, and ofgpu-ultrafast-verify does the same' })),
    ...[...keys, ...boiling].filter((p) => !sem.errors.some((o) => o.pointer === p)).map((pointer) => ({ pointer, message: GAS_KEYS.has(pointer) ? "ofgpu-ultrafast reads this key, and an ofgpu-vof from SPEC-LIT 20.21 on. docs/schema/case-1.json of this workspace is that of an older one, which refuses the case" : `only ofgpu-ultrafast reads this key; ofgpu-vof refuses a case that states it${pointer === '/vof/motion/spectrum' ? ', and gets the motion as a table from ofgpu-ultrafast-verify' : ''}` })),
    ...mixing.filter((p) => !sem.errors.some((o) => o.pointer === p)).map((pointer) => ({ pointer, message: 'only ofgpu-ultrafast reads this key; ofgpu-vof refuses a case that states it, so ofgpu-ultrafast-verify takes it out for ofgpu-vof and, where waves did mix the layer, leaves the evaporated mass out of its judgement' })),
    ...walls.filter((p) => !sem.errors.some((o) => o.pointer.startsWith(p))).map((pointer) => ({ pointer, message: 'only ofgpu-ultrafast knows a wall with externalConvection, "wall" or "layer"; ofgpu-vof refuses the case' }))]
  // The cht and data-centre schemas are generated by the solver; while the workspace has
  // none, say so once so a green structural report is not mistaken for full coverage.
  if (file !== 'case-1.json' && info.json !== null && getOptionalSchema(file) === null) {
    warnings.push({ pointer: '/', message: `docs/schema/${file} is not in this workspace (the solver generates it); structural checks only` })
  }
  if (fluidMovesSolid(info)) warnings.push({ pointer: '/regions', message: 'a fluid region beside a solid with a mechanics block: no program here couples a flow to a bending solid yet, and ofgpu-cht refuses the case' })
  const errors = [...parseErrors, ...schemaErrors, ...sem.errors]
  const format: CaseFormat = 'jsonc'
  const suggestedDrivers = runs.filter((d) => !monitor.not.includes(d))
  if (!errors.length) warnings.push(...(await jsoncPressureWarning(text, info.model, relPath, workspaceRoot, suggestedDrivers)))
  const problems = [...toProblems(relPath, text, 'schema', 'error', [...parseErrors, ...schemaErrors]), ...toProblems(relPath, text, 'semantic', 'error', sem.errors), ...toProblems(relPath, text, 'semantic', 'warning', warnings)]
  return { ok: errors.length === 0, format, errors, warnings, suggestedDrivers, problems, model: info.model }
}

/** Whether a case is right as it is, and the programs that run it: of a .jsonc or a folder. */
export async function judgeCase(rel: string, root: string): Promise<{ ok: boolean; drivers: string[]; model: string | null }> {
  const abs = path.resolve(root, rel)
  if (isJsonCase(rel)) {
    const r = await validateCaseText(await fsp.readFile(abs, 'utf8'), rel, root)
    return { ok: r.ok, drivers: r.suggestedDrivers, model: r.model }
  }
  const { suggestedDrivers, summary } = await readFoamDir(abs, rel)
  const errors = [...(await folderPressure(abs, suggestedDrivers, summary.model)).errors, ...(suggestedDrivers.includes('ofgpu-vof') ? (await folderFluidFaults(abs, tankFluidProgram())).errors : [])]
  return { ok: !errors.length && summary.patches.length > 0 && summary.initialFields.length > 0, drivers: suggestedDrivers, model: summary.model }
}

export function broadcastProblems(ctx: ToolContext, relPath: string, problems: Problem[]): void {
  ctx.hub.broadcast({ t: 'problems', source: 'schema', path: relPath, runId: null, items: problems.filter((p) => p.source === 'schema') })
  ctx.hub.broadcast({ t: 'problems', source: 'semantic', path: relPath, runId: null, items: problems.filter((p) => p.source === 'semantic') })
}

// ---------------------------------------------------------------------------
// case_read
// ---------------------------------------------------------------------------

function jsoncSummary(info: CaseJsoncInfo) {
  const json = isObject(info.json) ? info.json : {}
  const patches = Array.isArray(json.patches) ? json.patches.filter(isObject).map((p) => ({ match: String(p.match ?? p.patch ?? ''), kind: p.kind === undefined ? null : String(p.kind) })) : []
  const cellsOf = (spec: { cells: [number, number, number] }): number => spec.cells[0] * spec.cells[1] * spec.cells[2]
  const mesh = isObject(json.mesh) ? json.mesh : null
  return {
    name: info.name,
    cells: info.mesh ? info.mesh.cells[0] * info.mesh.cells[1] * info.mesh.cells[2] : null,
    cellsPerAxis: info.mesh?.cells ?? null,
    bounds: info.mesh?.bounds ?? null,
    meshKind: mesh && typeof mesh.kind === 'string' ? mesh.kind : null,
    meshPath: mesh && typeof mesh.path === 'string' ? mesh.path : null,
    model: info.model,
    kind: info.turbulenceKind,
    patches,
    run: info.run,
    output: info.output,
    initialFields: info.initialFields,
    gravity: info.gravity,
    regions: info.regions.map((r) => ({
      name: r.name,
      kind: r.kind,
      cells: r.mesh?.kind === 'block' ? cellsOf(r.mesh.spec) : null,
      mesh: r.mesh?.kind ?? null,
      material: r.hasMaterial,
      mechanics: r.mechanics !== null,
    })),
    interfaces: info.interfaces.length,
    mode: info.mode,
  }
}

async function readIfExists(abs: string): Promise<string | null> {
  try {
    return await fsp.readFile(abs, 'utf8')
  } catch {
    return null
  }
}

async function listIfDir(abs: string): Promise<string[]> {
  try {
    return (await fsp.readdir(abs)).sort()
  } catch {
    return []
  }
}

async function readFoamDir(abs: string, rel: string) {
  const boundary = await readIfExists(path.join(abs, 'constant', 'polyMesh', 'boundary'))
  const owner = await readIfExists(path.join(abs, 'constant', 'polyMesh', 'owner'))
  const transport = (await readIfExists(path.join(abs, 'constant', 'momentumTransport'))) ?? (await readIfExists(path.join(abs, 'constant', 'turbulenceProperties')))
  const controlDict = await readIfExists(path.join(abs, 'system', 'controlDict'))
  const patches: Array<{ match: string; kind: string | null }> = []
  if (boundary) for (const m of boundary.matchAll(/^\s*([\w."-]+)\s*\{\s*type\s+(\w+);/gm)) patches.push({ match: m[1].replace(/"/g, ''), kind: m[2] })
  const nCells = owner?.match(/nCells:\s*(\d+)/)
  const model = transport?.match(/\b(?:model|RASModel|LESModel)\s+(\w+);/)
  const kind = transport?.match(/simulationType\s+(\w+);/)
  const endTime = controlDict?.match(/^\s*endTime\s+([-+\d.eE]+);/m)
  const deltaT = controlDict?.match(/^\s*deltaT\s+([-+\d.eE]+);/m)
  const zeroFields = await listIfDir(path.join(abs, '0'))
  const constantFiles = await listIfDir(path.join(abs, 'constant'))
  const summary = {
    name: path.basename(rel),
    cells: nCells ? Number(nCells[1]) : null,
    bounds: null,
    model: model ? model[1] : null,
    kind: kind ? kind[1] : null,
    patches,
    run: endTime && deltaT ? { endTime: Number(endTime[1]), deltaT: Number(deltaT[1]) } : null,
    output: null,
    initialFields: zeroFields,
  }
  const text = [`OpenFOAM case directory ${rel}`, `0/: ${zeroFields.join(', ') || '(none)'}`, `constant/: ${constantFiles.join(', ') || '(none)'}`, `system/: ${(await listIfDir(path.join(abs, 'system'))).join(', ') || '(none)'}`, `polyMesh: ${boundary ? 'present' : 'missing'}`].join('\n')
  // Without constant/thermophysicalProperties the gas drivers refuse the case; with it, the
  // file alone cannot say which family it is for, so nothing is filtered.
  const gas = constantFiles.includes('thermophysicalProperties') ? undefined : false
  // What ofgpu-vof starts from: the liquid's fraction in 0/, or the two names in the properties file
  // (`phase_names`, rust/src/vof.rs). The other programs would run such a case as one fluid.
  // A fluid that is named there brings the names of its phases with it.
  const properties = (await readIfExists(path.join(abs, 'constant', 'transportProperties'))) ?? (await readIfExists(path.join(abs, 'constant', 'physicalProperties')))
  const twoPhase = (await folderFluid(abs))?.name != null || zeroFields.some((f) => f.startsWith('alpha.')) || /^\s*phases\s*\(/m.test(properties ?? '')
  return { format: 'foamDir' as const, text, summary, outputDir: rel, suggestedDrivers: driversFor(summary.model && getModel(summary.model) ? summary.model : null, 'foamDir', gas, twoPhase ? ['vof'] : []) }
}

/** The programs that would run a folder of dictionaries, and its model. */
export const foamCase = async (abs: string, rel: string): Promise<{ drivers: string[]; model: string | null }> => {
  const { suggestedDrivers, summary } = await readFoamDir(abs, rel)
  return { drivers: suggestedDrivers, model: summary.model }
}

const ReadSchema = z.object({ path: z.string().describe('Workspace-relative case: a .jsonc file or an OpenFOAM case directory') })

export const caseRead: ToolDef<typeof ReadSchema> = {
  name: 'case_read',
  description: 'Read a case and summarise it: name, mesh cells and bounds, turbulence model, patch rules, run block, output block and where results go; for a mesh.kind "polymesh" case also the patches of its polyMesh (meshPatches). For JSONC cases the (comment-preserving) text is returned too, up to 32 KB.',
  schema: ReadSchema,
  async run(input, ctx) {
    const r = resolveTool(ctx.workspaceRoot, input.path, { mustExist: true })
    if (!r.ok) return r.result
    const st = await fsp.stat(r.path.abs)
    if (st.isDirectory()) return okResult(await readFoamDir(r.path.abs, r.path.rel))
    if (!isJsonCase(r.path.rel)) return fail('NOT_A_CASE', `${r.path.rel} is neither a .jsonc case nor a case directory; use file_read`)
    const text = await fsp.readFile(r.path.abs, 'utf8')
    const info = caseInfoFromText(text, r.path.rel)
    const meshPath = polymeshPathOf(info.json)
    const boundary = meshPath === null ? null : await readCaseBoundary(meshPath, r.path.rel, ctx.workspaceRoot).then((b) => ({ meshPatches: b.patches.map((p) => ({ name: p.name, type: p.type, nFaces: p.nFaces })) }), (e) => ({ meshPatches: null, meshError: errorMessage(e) }))
    return okResult({
      format: 'jsonc',
      path: r.path.rel,
      text: text.length > CASE_TEXT_CAP ? text.slice(0, CASE_TEXT_CAP) : text,
      truncated: text.length > CASE_TEXT_CAP,
      summary: { ...jsoncSummary(info), ...boundary },
      outputDir: info.outputDir,
      parseErrors: info.errors.map((e) => `${e.line}:${e.col} ${e.message}`),
      suggestedDrivers: jsoncDrivers(info),
    })
  },
}

// ---------------------------------------------------------------------------
// case_validate
// ---------------------------------------------------------------------------

const ValidateSchema = z.object({ path: z.string().describe('Workspace-relative .jsonc case file') })

export const caseValidate: ToolDef<typeof ValidateSchema> = {
  name: 'case_validate',
  description: 'Validate a JSONC case against its schema (docs/schema/case-1.json, cht-1.json for .cht.jsonc, dc-1.json for .dc.jsonc) and the registry rules (model exists, model vs driver, lowRe wall treatment, required initial fields, output block vs -output). Returns errors with JSON pointers, warnings and the drivers that can run the case.',
  schema: ValidateSchema,
  async run(input, ctx) {
    const r = resolveTool(ctx.workspaceRoot, input.path, { mustExist: true })
    if (!r.ok) return r.result
    if ((await fsp.stat(r.path.abs)).isDirectory()) {
      const foam = await readFoamDir(r.path.abs, r.path.rel)
      const errors: PointerError[] = []
      if (!foam.summary.patches.length) errors.push({ pointer: '/constant/polyMesh/boundary', message: 'no polyMesh boundary file: generate the mesh first (mesh_generate)' })
      if (!foam.summary.initialFields.length) errors.push({ pointer: '/0', message: 'no 0/ directory with initial fields' })
      const pressure = await folderPressure(r.path.abs, foam.suggestedDrivers, foam.summary.model)
      const fluid = foam.suggestedDrivers.includes('ofgpu-vof') ? await folderFluidFaults(r.path.abs, tankFluidProgram()) : { errors: [], warnings: [] }
      errors.push(...pressure.errors, ...fluid.errors)
      return okResult({ ok: errors.length === 0, format: 'foamDir', errors, warnings: [...(await sweepOfferFolder(r.path.abs)), ...pressure.warnings, ...fluid.warnings], suggestedDrivers: foam.suggestedDrivers, problems: [], model: foam.summary.model })
    }
    if (!isJsonCase(r.path.rel)) return fail('NOT_A_CASE', `${r.path.rel} is not a .jsonc case`)
    const text = await fsp.readFile(r.path.abs, 'utf8')
    const report = await validateCaseText(text, r.path.rel, ctx.workspaceRoot)
    broadcastProblems(ctx, r.path.rel, report.problems)
    return okResult({ path: r.path.rel, ...report })
  },
}

// ---------------------------------------------------------------------------
// Edits
// ---------------------------------------------------------------------------

export interface CaseEdit {
  pointer: string
  /** insert: the value goes in before the array element the pointer names (or at the end for "/-"). */
  op: 'set' | 'remove' | 'insert'
  valueJson: string | null
}

export function applyCaseEdits(text: string, edits: CaseEdit[]): { text: string; errors: string[] } {
  const errors: string[] = []
  let cur = text
  for (const e of edits) {
    if (!e.pointer.startsWith('/')) {
      errors.push(`${e.pointer}: JSON pointers start with "/"`)
      continue
    }
    let value: unknown
    if (e.op === 'set' || e.op === 'insert') {
      if (e.valueJson === null) {
        errors.push(`${e.pointer}: ${e.op} needs valueJson`)
        continue
      }
      try {
        value = JSON.parse(e.valueJson)
      } catch (err) {
        errors.push(`${e.pointer}: valueJson is not JSON (${(err as Error).message})`)
        continue
      }
    }
    const root = parseTree(cur)
    const jsonPath = pointerToJsonPath(root, e.pointer)
    if (e.op === 'remove' && root && !findNodeAtLocation(root, jsonPath)) {
      errors.push(`${e.pointer}: nothing to remove`)
      continue
    }
    if (e.op === 'insert') {
      const parent = root ? findNodeAtLocation(root, jsonPath.slice(0, -1)) : undefined
      const at = jsonPath[jsonPath.length - 1]
      if (parent?.type !== 'array' || typeof at !== 'number' || at < 0 || at > (parent.children?.length ?? 0)) {
        errors.push(`${e.pointer}: insert needs an index of an existing array`)
        continue
      }
    }
    try {
      const appending = e.pointer.endsWith('/-') || e.op === 'insert'
      const edits = modify(cur, jsonPath, value, { formattingOptions: FORMATTING, isArrayInsertion: appending }).map((ed) => ({ ...ed, content: compactArrays(ed.content) }))
      cur = applyEdits(cur, edits)
    } catch (err) {
      errors.push(`${e.pointer}: ${(err as Error).message}`)
    }
  }
  return { text: cur, errors }
}

const EditSchema = z.object({
  path: z.string().describe('Workspace-relative .jsonc case file'),
  edits: z
    .array(
      z.object({
        pointer: z.string().describe('JSON pointer, e.g. /run/endTime, /numerics/relaxation/p, /patches/0/U, /mesh/cells/2'),
        op: z.enum(['set', 'remove', 'insert']).describe('insert puts the value before the array element the pointer names (/patches/0 = first)'),
        valueJson: z.string().nullable().describe('New value as a JSON string ("0.3", "\\"kOmegaSST\\"", "[0,0,-9.81]"); null for remove'),
      }),
    )
    .min(1),
  dryRun: z.boolean().describe('true: only return the diff and validation result without writing'),
})

export type CaseEditInput = z.infer<typeof EditSchema>

export interface EditPreview {
  relPath: string
  abs: string
  before: string
  after: string
  diff: string
  errors: string[]
  report: ValidationReport
}

export async function previewCaseEdit(root: string, input: CaseEditInput): Promise<EditPreview | ToolResult> {
  const r = resolveTool(root, input.path, { mustExist: true })
  if (!r.ok) return r.result
  if (!isJsonCase(r.path.rel)) return fail('NOT_A_CASE', `${r.path.rel} is not a .jsonc case; use file_write for other files`)
  const before = await fsp.readFile(r.path.abs, 'utf8')
  const applied = applyCaseEdits(before, input.edits)
  const report = await validateCaseText(applied.text, r.path.rel, root)
  return { relPath: r.path.rel, abs: r.path.abs, before, after: applied.text, diff: unifiedDiff(before, applied.text, r.path.rel), errors: applied.errors, report }
}

export function isToolResult(v: EditPreview | ToolResult): v is ToolResult {
  return 'ok' in v && 'data' in v
}

export const caseEdit: ToolDef<typeof EditSchema> = {
  name: 'case_edit',
  description:
    'Edit a JSONC case in place with JSON-pointer edits (set or remove); comments and formatting are preserved and the result is validated. Use dryRun:true to preview the unified diff first. Never rewrite a whole case file.',
  schema: EditSchema,
  refuse: refuseCaseEdit,
  async run(input, ctx) {
    const preview = await previewCaseEdit(ctx.workspaceRoot, input)
    if (isToolResult(preview)) return preview
    if (preview.errors.length) return { ...fail('EDIT_FAILED', preview.errors.join('; ')), data: { errors: preview.errors, diff: preview.diff } }
    const base = { path: preview.relPath, diff: preview.diff, valid: preview.report.ok, errors: preview.report.errors, warnings: preview.report.warnings, suggestedDrivers: preview.report.suggestedDrivers }
    if (input.dryRun) return okResult({ ...base, applied: false }, { diff: { path: preview.relPath, before: preview.before, after: preview.after, applied: false } })
    if (preview.before === preview.after) return okResult({ ...base, applied: false, unchanged: true })
    const tmp = `${preview.abs}.${process.pid}.tmp`
    await fsp.writeFile(tmp, preview.after, 'utf8')
    await replaceFile(tmp, preview.abs)
    ctx.hub.broadcast({ t: 'fs.changed', paths: [preview.relPath] })
    broadcastProblems(ctx, preview.relPath, preview.report.problems)
    return okResult({ ...base, applied: true }, { diff: { path: preview.relPath, before: preview.before, after: preview.after, applied: true } })
  },
}

// ---------------------------------------------------------------------------
// case_create
// ---------------------------------------------------------------------------

const CreateSchema = z.object({
  path: z.string().describe('Workspace-relative .jsonc file to create (must not exist)'),
  template: z.string().describe('A cases/*.jsonc basename (e.g. "plume", "channelPeriodicWF.jsonc") or a mesh preset (channel, cavity, step, big, plume, room, damBreak)'),
  overrides: z.array(z.object({ pointer: z.string(), valueJson: z.string() })).describe('JSON-pointer values to set after copying, e.g. /name, /mesh/cells, /turbulence/model'),
})

async function findTemplate(root: string, template: string): Promise<{ abs: string; rel: string } | null> {
  const casesDir = path.join(root, 'cases')
  const names = await listIfDir(casesDir)
  const wanted = template.replace(/\.jsonc$/i, '')
  const hit = names.find((n) => n.replace(/\.jsonc$/i, '') === wanted && /\.jsonc$/i.test(n))
  return hit ? { abs: path.join(casesDir, hit), rel: `cases/${hit}` } : null
}

export const caseCreate: ToolDef<typeof CreateSchema> = {
  name: 'case_create',
  description: 'Create a new JSONC case from a template (an existing cases/*.jsonc or a mesh preset name, which starts from plume.jsonc with the preset\'s cell counts), apply pointer overrides, validate, and report.',
  schema: CreateSchema,
  async run(input, ctx) {
    if (!isJsonCase(input.path)) return fail('INVALID', 'path must end with .jsonc')
    const target = resolveTool(ctx.workspaceRoot, input.path)
    if (!target.ok) return target.result
    if (target.path.exists) return fail('EXISTS', `${target.path.rel} already exists; edit it with case_edit`)
    let source = await findTemplate(ctx.workspaceRoot, input.template)
    const edits: CaseEdit[] = []
    const preset = MESH_PRESETS.find((p) => p.kind === input.template)
    if (!source && preset) {
      source = await findTemplate(ctx.workspaceRoot, 'plume')
      edits.push({ pointer: '/name', op: 'set', valueJson: JSON.stringify(preset.kind) }, { pointer: '/mesh/cells', op: 'set', valueJson: JSON.stringify(preset.defaultCells) })
    }
    if (!source) {
      const available = (await listIfDir(path.join(ctx.workspaceRoot, 'cases'))).filter((n) => /\.jsonc$/i.test(n)).map((n) => n.replace(/\.jsonc$/i, ''))
      return fail('NO_TEMPLATE', `unknown template ${input.template}; available: ${[...available, ...MESH_PRESETS.map((p) => p.kind)].join(', ')}`)
    }
    for (const o of input.overrides) edits.push({ pointer: o.pointer, op: 'set', valueJson: o.valueJson })
    const before = await fsp.readFile(source.abs, 'utf8')
    const applied = applyCaseEdits(before, edits)
    if (applied.errors.length) return fail('EDIT_FAILED', applied.errors.join('; '))
    // A new case on a box solves its pressure the fast way, unless its solvers are stated here.
    if (!edits.some((e) => e.pointer === '/numerics' || e.pointer.startsWith('/numerics/solvers'))) {
      const first = await validateCaseText(applied.text, target.path.rel, ctx.workspaceRoot)
      if (first.ok) applied.text = await withFastPressure(applied.text, first.model, target.path.rel, ctx.workspaceRoot, first.suggestedDrivers)
    }
    try {
      await fsp.mkdir(path.dirname(target.path.abs), { recursive: true })
      await fsp.writeFile(target.path.abs, applied.text, { encoding: 'utf8', flag: 'wx' })
    } catch (err) {
      return fail('WRITE_FAILED', errorMessage(err))
    }
    const report = await validateCaseText(applied.text, target.path.rel, ctx.workspaceRoot)
    ctx.hub.broadcast({ t: 'fs.changed', paths: [target.path.rel] })
    broadcastProblems(ctx, target.path.rel, report.problems)
    return okResult({ path: target.path.rel, template: source.rel, valid: report.ok, errors: report.errors, warnings: report.warnings, suggestedDrivers: report.suggestedDrivers, outputDir: caseInfoFromText(applied.text, target.path.rel).outputDir })
  },
}
