// Result discovery: time directories with OpenFOAM time fallback, exponent
// and named directories, VTK files.
import fs from 'node:fs/promises'
import path from 'node:path'
import { getBinary, isJsonCase, type RunInfo } from '@cfd/shared'
import { readFoamFieldHeader } from './foam.js'
import { accurateOutput } from './tankCopy.js'

export interface TimeDirInfo {
  /** Directory name as on disk ("0", "0.5", "1e-05", "4000", "results"). */
  name: string
  /** Numeric value, or null for a named directory (sorted after numeric ones, in mtime order). */
  value: number | null
  abs: string
  /** vol*Field files present (surface fields like phi excluded). */
  fields: string[]
  /** FoamFile class of each listed field (volScalarField, volVectorField, ...). */
  fieldClasses: Record<string, string>
  /**
   * `mtimeMs:size` per field FILE. A re-run writes the same time directory
   * names, so the directory's own mtime does not always move - on Windows a
   * directory mtime only changes when an entry is added or removed, and
   * rewriting `10/U` in place leaves it alone. The per-file stamps are what
   * tells a fresh result from a cached one.
   */
  fieldStamps: Record<string, string>
  mtimeMs: number
}

export type ResultRootKind = 'jsoncCase' | 'foamCase' | 'outputDir' | 'timeDir' | 'vtu' | 'pvd'

export interface ResultRoot {
  kind: ResultRootKind
  /** Absolute directory holding the time directories (or containing the vtk file). */
  rootAbs: string
  /** Absolute path of the case.jsonc that produced this output, if known. */
  caseJsoncAbs: string | null
  /** For 'timeDir': the selected time directory name. */
  timeDir: string | null
  /** VTK files under <root>/VTK, sorted by name; without that directory, the .vti files beside the root's own tables and their .pvd (ofgpu-ultrafast). */
  vtk: Array<{ abs: string; kind: 'pvd' | 'vtu' | 'vtp' | 'vti' }>
  /** For 'vtu' / 'pvd': the file that was opened explicitly (it alone defines the time series). */
  vtkFile: string | null
  /** The polyMesh directory when this root has one (constant/polyMesh, polyMesh, or the directory itself). */
  polyMeshDirAbs: string | null
  hasPolyMesh: boolean
}

const NOT_TIME_DIRS = new Set(['constant', 'system', 'VTK', 'VDB', 'postProcessing', 'logs', 'processor', 'uniform'])

/** "0" -> 0, "1e-05" -> 1e-5, "4000" -> 4000, "results" -> null. */
export function parseTimeName(name: string): number | null {
  if (!/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(name)) return null
  const v = Number(name)
  return Number.isFinite(v) ? v : null
}

async function isDir(p: string): Promise<boolean> {
  try {
    return (await fs.stat(p)).isDirectory()
  } catch {
    return false
  }
}

async function isFile(p: string): Promise<boolean> {
  try {
    return (await fs.stat(p)).isFile()
  } catch {
    return false
  }
}

/** `mtimeMs:size` for each named file in a directory; 'missing' for one that went away mid-scan. */
export async function statFields(dirAbs: string, names: string[]): Promise<Record<string, string>> {
  const out: Record<string, string> = {}
  await Promise.all(
    names.map(async (name) => {
      try {
        const st = await fs.stat(path.join(dirAbs, name))
        out[name] = `${st.mtimeMs}:${st.size}`
      } catch {
        out[name] = 'missing'
      }
    }),
  )
  return out
}

/** vol*Field files directly inside a directory, by FoamFile class; anything else (phi, binary, dictionaries) is skipped. */
export async function listVolFields(dirAbs: string): Promise<Record<string, string>> {
  const out: Record<string, string> = {}
  let entries: import('node:fs').Dirent[]
  try {
    entries = await fs.readdir(dirAbs, { withFileTypes: true })
  } catch {
    return out
  }
  const files = entries.filter((e) => e.isFile() && !e.name.startsWith('.') && !e.name.endsWith('.orig')).map((e) => e.name)
  await Promise.all(
    files.map(async (name) => {
      try {
        const h = await readFoamFieldHeader(path.join(dirAbs, name))
        if (/^vol\w*Field$/.test(h.class)) out[name] = h.class
      } catch {
        // Not a field file.
      }
    }),
  )
  return out
}

export async function listTimeDirs(rootAbs: string): Promise<TimeDirInfo[]> {
  let entries: import('node:fs').Dirent[]
  try {
    entries = await fs.readdir(rootAbs, { withFileTypes: true })
  } catch {
    return []
  }
  const candidates = entries.filter((e) => e.isDirectory() && !e.name.startsWith('.') && !NOT_TIME_DIRS.has(e.name))
  const infos = await Promise.all(
    candidates.map(async (e): Promise<TimeDirInfo | null> => {
      const abs = path.join(rootAbs, e.name)
      const fieldClasses = await listVolFields(abs)
      const fields = Object.keys(fieldClasses).sort()
      if (fields.length === 0) return null
      // Null: a run that writes this time again has the folder away for a moment; the next look finds it.
      const [st, fieldStamps] = await Promise.all([fs.stat(abs).catch(() => null), statFields(abs, fields)])
      if (st === null) return null
      return { name: e.name, value: parseTimeName(e.name), abs, fields, fieldClasses, fieldStamps, mtimeMs: st.mtimeMs }
    }),
  )
  const out = infos.filter((t): t is TimeDirInfo => t !== null)
  out.sort((a, b) => {
    if (a.value !== null && b.value !== null) return a.value - b.value || a.name.localeCompare(b.name)
    if (a.value !== null) return -1
    if (b.value !== null) return 1
    return a.mtimeMs - b.mtimeMs || a.name.localeCompare(b.name)
  })
  return out
}

/** The runs that the studio knows and the folder that their paths start from; the server hands them over as it boots. */
let studioRuns: () => { root: string; runs: readonly RunInfo[] } = () => ({ root: '', runs: [] })
export function setResultRuns(of: typeof studioRuns): void {
  studioRuns = of
}

const stampOf = (s: string) => (s === 'missing' ? 0 : Number(s.split(':')[0]))
/** When the newest of a folder's field files was written. */
const writtenAt = (d: TimeDirInfo) => Math.max(...Object.values(d.fieldStamps).map(stampOf))
/** A file written as a run starts or ends may carry a time this much off, ms. */
const CLOCK = 2000

/**
 * The start of the results that lie in a case's output folder now, ms: of the newest run that wrote there, past those that
 * went on from an earlier one (-restartFrom). A run under way counts before its first folder; one that ended without a
 * folder does not. Null: no run of the studio is known, or the folder is a case itself, whose `0` is its input.
 */
export function resultsSince(dirs: readonly TimeDirInfo[], rootAbs: string, at = studioRuns()): number | null {
  const here = path.resolve(rootAbs)
  const mine = at.runs
    .filter((r) => r.outputRoot !== null && r.casePath !== null && isJsonCase(r.casePath) && r.argv.length > 0 && getBinary(r.binary)?.kind === 'solver' && path.resolve(at.root, r.outputRoot) === here)
    .map((r) => ({ from: Date.parse(r.beganAt ?? r.startedAt), to: r.endedAt ? Date.parse(r.endedAt) : null, goesOn: r.argv.includes('-restartFrom') }))
    .sort((a, b) => b.from - a.from)
  for (const r of mine) {
    if (r.goesOn) continue
    if (r.to === null || dirs.some((d) => writtenAt(d) >= r.from - CLOCK && writtenAt(d) <= r.to! + CLOCK)) return r.from - CLOCK
  }
  return null
}

/**
 * The time folders of the results that lie there now. A run leaves the folders of the one before it on disk (docs/17 C424);
 * they are named in `leftOut` and not shown as times of this one. In a folder that both wrote, `oldFiles` names the fields that
 * this run did not (`1.5/U`; C429). `keep` is a folder that was asked for by name.
 */
export async function listResultTimes(rootAbs: string, keep: string | null = null): Promise<{ times: TimeDirInfo[]; leftOut: TimeDirInfo[]; oldFiles: string[] }> {
  const all = await listTimeDirs(rootAbs)
  const since = resultsSince(all, rootAbs)
  const old = (d: TimeDirInfo) => since !== null && d.name !== keep && writtenAt(d) < since
  const oldFiles: string[] = []
  const times = all.filter((d) => !old(d)).map((d): TimeDirInfo => {
    const fields = since === null || d.name === keep ? d.fields : d.fields.filter((f) => stampOf(d.fieldStamps[f] ?? 'missing') >= since)
    if (fields.length === d.fields.length) return d
    oldFiles.push(...d.fields.filter((f) => !fields.includes(f)).map((f) => `${d.name}/${f}`))
    const of = <T>(from: Record<string, T>) => Object.fromEntries(fields.map((f) => [f, from[f]])) as Record<string, T>
    return { ...d, fields, fieldClasses: of(d.fieldClasses), fieldStamps: of(d.fieldStamps) }
  })
  return { times, leftOut: all.filter(old), oldFiles }
}

/** Latest time directory at or before `targetIndex` (into `times`) that carries `field`; 0/ counts. Null when none. */
export function fieldTimeFallback(times: TimeDirInfo[], field: string, targetIndex: number): TimeDirInfo | null {
  for (let i = Math.min(targetIndex, times.length - 1); i >= 0; i--) if (times[i].fields.includes(field)) return times[i]
  return null
}

async function listVtk(rootAbs: string): Promise<ResultRoot['vtk']> {
  const dir = path.join(rootAbs, 'VTK')
  let entries: string[]
  try {
    entries = await fs.readdir(dir)
  } catch {
    const own = await fs.readdir(rootAbs).catch(() => [])
    if (!own.some((n) => /\.vti$/i.test(n))) return []
    return own.filter((n) => /\.(vti|pvd)$/i.test(n)).sort().map((n) => ({ abs: path.join(rootAbs, n), kind: path.extname(n).slice(1).toLowerCase() as 'vti' | 'pvd' }))
  }
  const out: ResultRoot['vtk'] = []
  for (const name of entries.sort()) {
    const ext = path.extname(name).toLowerCase()
    if (ext === '.pvd' || ext === '.vtu' || ext === '.vtp') out.push({ abs: path.join(dir, name), kind: ext.slice(1) as 'pvd' | 'vtu' | 'vtp' })
  }
  return out
}

/**
 * The polyMesh directory under `dirAbs`, probed as `<dir>/constant/polyMesh`,
 * `<dir>/polyMesh` and `<dir>` itself (holding points/ directly, what a §C
 * region directory does); null when none of them holds a points file (so a
 * file path or a .msh yields null).
 */
export async function findPolyMeshDir(dirAbs: string): Promise<string | null> {
  if (await isFile(path.join(dirAbs, 'constant', 'polyMesh', 'points'))) return path.join(dirAbs, 'constant', 'polyMesh')
  if (await isFile(path.join(dirAbs, 'polyMesh', 'points'))) return path.join(dirAbs, 'polyMesh')
  if (await isFile(path.join(dirAbs, 'points'))) return dirAbs
  return null
}

/** `<x>/constant/polyMesh` -> `<x>`, `<x>/polyMesh` -> `<x>`, anything else -> itself: the foam case root of a polyMesh directory. */
export function caseRootOfPolyMesh(polyMeshDirAbs: string): string {
  let dir = polyMeshDirAbs
  if (path.basename(dir) === 'polyMesh') dir = path.dirname(dir)
  if (path.basename(dir) === 'constant') dir = path.dirname(dir)
  return dir
}

/** `<dir>/<stem>_jsonc` or `<stem>_ultrafast` -> `<dir>/<stem>.jsonc` (or .json) when that file exists. */
async function siblingCaseJsonc(outputDirAbs: string): Promise<string | null> {
  const base = path.basename(outputDirAbs)
  const stem = /^(.+)_(?:jsonc|ultrafast)$/.exec(base)?.[1]
  if (!stem) return null
  for (const ext of ['.jsonc', '.json']) {
    const candidate = path.join(path.dirname(outputDirAbs), stem + ext)
    if (await isFile(candidate)) return candidate
  }
  return null
}

async function hasTimeDirs(rootAbs: string): Promise<boolean> {
  return (await listTimeDirs(rootAbs)).length > 0
}

async function classifyDir(absPath: string): Promise<ResultRoot> {
  const caseJsoncAbs = await siblingCaseJsonc(absPath)
  const [polyMeshDir, vtk] = await Promise.all([findPolyMeshDir(absPath), listVtk(absPath)])
  const polyMesh = polyMeshDir !== null
  if (caseJsoncAbs) return { kind: 'outputDir', rootAbs: absPath, caseJsoncAbs, timeDir: null, vtk, vtkFile: null, polyMeshDirAbs: polyMeshDir, hasPolyMesh: polyMesh }
  if (polyMesh || (await isDir(path.join(absPath, 'system'))) || (await isDir(path.join(absPath, '0')))) {
    return { kind: 'foamCase', rootAbs: absPath, caseJsoncAbs: null, timeDir: null, vtk, vtkFile: null, polyMeshDirAbs: polyMeshDir, hasPolyMesh: polyMesh }
  }
  if (await hasTimeDirs(absPath)) return { kind: 'outputDir', rootAbs: absPath, caseJsoncAbs: null, timeDir: null, vtk, vtkFile: null, polyMeshDirAbs: polyMeshDir, hasPolyMesh: polyMesh }
  if (Object.keys(await listVolFields(absPath)).length > 0) {
    const parentAbs = path.dirname(absPath)
    const parent = await classifyDir(parentAbs)
    return { ...parent, kind: 'timeDir', rootAbs: parentAbs, timeDir: path.basename(absPath) }
  }
  return { kind: 'outputDir', rootAbs: absPath, caseJsoncAbs: null, timeDir: null, vtk, vtkFile: null, polyMeshDirAbs: polyMeshDir, hasPolyMesh: polyMesh }
}

/** Classify what a path points at and where its results live (JSONC -> <stem>_jsonc/, case dir -> itself, time dir -> parent, ...). */
export async function resolveResultRoot(absPath: string): Promise<ResultRoot> {
  const st = await fs.stat(absPath)
  if (st.isDirectory()) return classifyDir(absPath)
  const ext = path.extname(absPath).toLowerCase()
  if (ext === '.jsonc' || ext === '.json') {
    const rootAbs = path.normalize(await accurateOutput('', absPath))
    const [vtk, polyMeshDir] = await Promise.all([listVtk(rootAbs), findPolyMeshDir(rootAbs)])
    return { kind: 'jsoncCase', rootAbs, caseJsoncAbs: absPath, timeDir: null, vtk, vtkFile: null, polyMeshDirAbs: polyMeshDir, hasPolyMesh: polyMeshDir !== null }
  }
  if (ext === '.vtu' || ext === '.pvd' || ext === '.vtp' || ext === '.vti') {
    const dir = path.dirname(absPath)
    const rootAbs = path.basename(dir) === 'VTK' ? path.dirname(dir) : dir
    const [caseJsoncAbs, polyMeshDir, listed] = await Promise.all([siblingCaseJsonc(rootAbs), findPolyMeshDir(rootAbs), listVtk(rootAbs)])
    const kind = ext === '.pvd' ? 'pvd' : 'vtu'
    const vtk = listed.some((v) => v.abs === absPath) ? listed : [{ abs: absPath, kind: ext.slice(1) as 'pvd' | 'vtu' | 'vtp' | 'vti' }, ...listed]
    return { kind, rootAbs, caseJsoncAbs, timeDir: null, vtk, vtkFile: absPath, polyMeshDirAbs: polyMeshDir, hasPolyMesh: polyMeshDir !== null }
  }
  throw new Error(`not a case, result directory or VTK file: ${absPath}`)
}
