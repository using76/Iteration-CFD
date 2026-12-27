// Thin fetch wrappers over the REST routes in shared/protocol.ts.
import { REST, type PressureOffer, type PressurePressed, type MonitorCaseReply, type MonitorResultsReply, type MonitorSaveReply, type MonitorSpec, type RunExpected, type RunPrecision, type TankCaseReply, TankFluidReply, type TankForm, type TankOwnReply, type TankMapCheck, type TankMapReply, type TankResultsReply, type TankExampleId, type TankSaveReply, TankSeaReply, type BoundaryTable, type FsFileResponse, type FsSearchHit, type FsTreeNode, type GeometryInfo, type GeometryOpenResponse, type GeometrySaveRequest, type LlmSettingsPatch, type LlmStateView, type RunInfo, type RunSpeed, type SessionState, type SessionSummary } from '@cfd/shared'
import type { BinarySpec, MeshPreset, ModelSpec, UiCommand } from '@cfd/shared'

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly body: Record<string, unknown> | null,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method,
    headers: body !== undefined ? { 'content-type': 'application/json' } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  })
  const text = await res.text()
  let parsed: unknown = null
  if (text) {
    try {
      parsed = JSON.parse(text)
    } catch {
      parsed = null
    }
  }
  if (!res.ok) {
    const obj = parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : null
    throw new ApiError(res.status, typeof obj?.error === 'string' ? obj.error : `${res.status} ${res.statusText}`, obj)
  }
  return parsed as T
}

function withQuery(path: string, params: Record<string, string | number | boolean | null | undefined>): string {
  const q = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) if (v !== null && v !== undefined && v !== '') q.set(k, String(v))
  const s = q.toString()
  return s ? `${path}?${s}` : path
}

export interface RegistryResponse {
  binaries: BinarySpec[]
  models: ModelSpec[]
  pickLists: Record<string, string[]>
  meshPresets: MeshPreset[]
}

export interface GitStatusResponse {
  available: boolean
  branch: string | null
  upstream: string | null
  ahead: number
  behind: number
  changes: Array<{ status: string; path: string }>
  error: string | null
}

export interface SearchResponse {
  hits: FsSearchHit[]
  truncated: boolean
  filesScanned: number
}

/** Reply of POST /api/case/validate (save_case's check): the case_validate report for an editor buffer. */
export interface CaseBufferReport {
  path: string
  ok: boolean
  errors: Array<{ pointer: string; message: string }>
  warnings: Array<{ pointer: string; message: string }>
}

/** Reply of POST /api/case/patch: case_edit's answer for the planned edit. */
export interface CasePatchReply {
  path: string
  applied: boolean
  unchanged?: boolean
  diff: string
  valid: boolean
  errors: Array<{ pointer: string; message: string }>
  patch: string
  rule: number
  inserted: boolean
  warning?: string
}

/** Reply of POST /api/geometry/edit (geom_tool edit): no id — re-import `path`. */
export interface GeometryEditResponse {
  path: string
  solids: Array<{ tag: number; name: string; volume: number; material: string | null }>
  applied: string[]
  stdout: string[]
  toolMs: number
}

/** Reply of POST /api/geometry/boolean (STU-16, Manifold): the new STL's
 *  workspace path, Manifold's volumes and the result's re-read edge counts. */
export interface GeometryStlBooleanResponse {
  path: string
  op: 'fuse' | 'cut' | 'common'
  a: string
  b: string
  volume: number
  volumeA: number
  volumeB: number
  triangles: number
  vertices: number
  openEdges: number
  nonManifoldEdges: number
}

/** GET /api/results/sample: line_sample's parallel arrays (s 0..1, x metres from p0, values). */
export interface LineSampleReply {
  s: number[]
  x: number[]
  values: number[]
  field: string
  time: string
  cells: number
}

export const api = {
  tree: (path: string, depth = 1) => request<FsTreeNode>('GET', withQuery(REST.fsTree, { path, depth })),
  readFile: (path: string) => request<FsFileResponse>('GET', withQuery(REST.fsFile, { path })),
  writeFile: (path: string, content: string, baseHash: string | null) => request<FsFileResponse>('PUT', REST.fsFile, { path, content, baseHash }),
  validateCase: (path: string, content: string) => request<CaseBufferReport>('POST', REST.caseValidate, { path, content }),
  /** The Boundary editor's table for a .jsonc case or a foam case directory (STU-07b). */
  caseBoundary: (path: string) => request<BoundaryTable>('GET', withQuery(REST.caseBoundary, { path })),
  /** One set_patch on that case, applied as gui_control's set_patch is; the reply is case_edit's (its diff). */
  casePatch: (path: string, edit: Extract<UiCommand, { type: 'set_patch' }>) => request<CasePatchReply>('POST', REST.casePatch, { path, edit }),
  /** The centreline chart's samples (STU-09): the route line_sample serves, on the line set_centerline resolved. */
  resultsSample: (q: { dir: string; field: string; component: string; time: string | null; p0: readonly number[]; p1: readonly number[] }) =>
    request<LineSampleReply>('GET', withQuery(`${REST.results}/sample`, { dir: q.dir, field: q.field, component: q.component, time: q.time, p0: q.p0.join(','), p1: q.p1.join(',') })),
  search: (q: string, opts: { glob?: string | null; regex?: boolean; caseSensitive?: boolean; max?: number } = {}) =>
    request<SearchResponse>('GET', withQuery(REST.fsSearch, { q, glob: opts.glob ?? null, regex: opts.regex ? 1 : null, case: opts.caseSensitive ? 1 : null, max: opts.max ?? 300 })),
  gitStatus: () => request<GitStatusResponse>('GET', REST.gitStatus),
  registry: () => request<RegistryResponse>('GET', REST.registry),
  caseSchema: () => request<Record<string, unknown>>('GET', REST.caseSchema),
  /** Start a run as run_start would (GUI-02: the tank tab's buttons). */
  startRun: (body: { binary: string; casePath: string; args: Array<{ flag: string; value: string | number | boolean | null }>; label: string | null; sessionId: string | null; precision?: RunPrecision }) => request<RunInfo>('POST', REST.runs, { ...body, positionals: [] }),
  runLog: (id: string, grep: string, max = 500) => request<{ lines: Array<{ text: string }> }>('GET', withQuery(`${REST.runs}/${encodeURIComponent(id)}/log`, { grep, max })),
  tank: (path: string) => request<TankCaseReply>('GET', withQuery(REST.tank, { path })),
  tankFluid: (of: { name: string; pressure: number } | null) => request<TankFluidReply>('GET', of ? withQuery(REST.tankFluid, { name: of.name, pressure: String(of.pressure) }) : REST.tankFluid),
  tankSave: (body: { path: string; form: TankForm; baseHash: string | null; create: boolean; example: TankExampleId | null }) => request<TankSaveReply>('POST', REST.tank, body),
  tankResults: (path: string) => request<TankResultsReply>('GET', withQuery(REST.tankResults, { path })),
  tankStill: (body: { twin: 'still' | 'mixing'; path: string; label: string; sessionId: string | null }) => request<{ path: string; run: RunInfo }>('POST', REST.tankStill, body),
  tankOwn: (form: TankForm) => request<TankOwnReply>('POST', REST.tankOwn, { form }),
  tankSea: (body: { path: string; form: TankForm }) => request<TankSeaReply>('POST', REST.tankSea, body),
  tankMap: (path: string) => request<TankMapReply>('GET', withQuery(REST.tankMap, { path })),
  tankMapCheck: (body: { path: string; over: string[] }) => request<TankMapCheck>('POST', REST.tankMapCheck, body),
  tankMapCase: (body: { path: string; axes: string[]; values: number[] }) => request<{ path: string; created: boolean }>('POST', REST.tankMapCase, body),
  runs: () => request<RunInfo[]>('GET', REST.runs),
  runSpeeds: () => request<{ speeds: RunSpeed[] }>('GET', REST.runSpeeds),
  runExpected: (body: { binary: string; casePath: string; args: Array<{ flag: string; value: string | number | boolean | null }> }) => request<{ expected: RunExpected | null }>('POST', REST.runExpected, body),
  stopRun: (id: string) => request<RunInfo>('POST', `${REST.runs}/${encodeURIComponent(id)}/stop`),
  sessions: () => request<SessionSummary[]>('GET', REST.sessions),
  session: (id: string) => request<SessionState>('GET', `${REST.sessions}/${encodeURIComponent(id)}`),
  casePressure: (path: string) => request<{ offer: PressureOffer | null }>('GET', withQuery(REST.casePressure, { path })),
  casePressurePress: (path: string, hash: string) => request<PressurePressed>('POST', REST.casePressure, { path, hash }),
  monitor: (path: string) => request<MonitorCaseReply>('GET', withQuery(REST.monitor, { path })),
  monitorSave: (body: { path: string; spec: MonitorSpec; baseHash: string | null }) => request<MonitorSaveReply>('POST', REST.monitor, body),
  monitorResults: (path: string, from: number | null) => request<MonitorResultsReply>('GET', withQuery(REST.monitorResults, { path, from })),
  monitorCsvUrl: (path: string, kind: 'probes' | 'forces') => withQuery(REST.monitorCsv, { path, kind }),
  residualsCsvUrl: (id: string) => `${REST.runs}/${encodeURIComponent(id)}/residuals.csv`,
  llmSettings: () => request<LlmStateView>('GET', REST.llmSettings),
  saveLlmSettings: (patch: LlmSettingsPatch) => request<LlmStateView>('POST', REST.llmSettings, patch),
  /** Open an STL/OBJ surface in the geometry service (content-addressed cache). */
  geometryOpen: (path: string) => request<{ id: string; info: GeometryInfo }>('POST', `${REST.geometry}/open`, { path }),
  /** Convert a STEP to a measurable geometry; the reply carries the merged GeometryInfo (with id). */
  geometryImportStep: (path: string, stlSize?: number | null) =>
    request<GeometryInfo & { step: { path: string; solids: number; tags: number[]; warnings: string[] } }>('POST', `${REST.geometry}/import-step`, { path, tags: null, stlSize: stlSize ?? null }),
  /** Raw binary blob (f32 positions/normals, u32 indices) for a geometry buffer. */
  geometryBlob: async (id: string, key: 'positions' | 'indices' | 'normals'): Promise<ArrayBuffer> => {
    const res = await fetch(`${REST.geometry}/${encodeURIComponent(id)}/blob/${key}`)
    if (!res.ok) throw new ApiError(res.status, `${key} blob failed`, null)
    return res.arrayBuffer()
  },
  /** Bake the local edits into a written STL; the reply re-opens the written file. */
  geometrySave: (id: string, body: GeometrySaveRequest) =>
    request<GeometryOpenResponse>('POST', `${REST.geometry}/${encodeURIComponent(id)}/save`, body),
  /** Run a geom_edit boolean on a STEP; the reply carries no id — re-import `path`. */
  geometryEdit: (body: { path: string; ops: string; out: string; overwrite: boolean | null }) =>
    request<GeometryEditResponse>('POST', `${REST.geometry}/edit`, body),
  /** Fuse, cut or common two named parts of one STL (out null: <stem>-<op>.stl beside it). */
  geometryStlBoolean: (body: { path: string; op: 'fuse' | 'cut' | 'common'; a: string; b: string; out: string | null; overwrite: boolean | null }) =>
    request<GeometryStlBooleanResponse>('POST', `${REST.geometry}/boolean`, body),
}
