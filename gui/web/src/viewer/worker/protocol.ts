// Messages between the main thread and the compute worker. Big arrays live in
// the worker's own blob cache under dataset-scoped keys; a request that names
// a key the worker does not hold is answered with `missing` and retried by the
// client after uploading the blobs.
import type { FieldComponent, FieldInfo } from '@cfd/shared'
import type { TypedArray } from '../data/BlobCache'
import type { Axis } from '../data/StructuredGrid'
import type { MapperSpec, ScalarTransform } from './sampling'
import type { StreamDirection } from './streamlines'

export interface GridKeys {
  dims: [number, number, number]
  x: string
  y: string
  z: string
  /** Site -> cell for a cut-cell mesh; absent when the two are the same. */
  index?: string | null
}

export interface FieldRef {
  key: string
  components: FieldInfo['components']
  component: FieldComponent | null
}

type Point = [number, number, number]
export type PlateHole = { centre: Point; radius: number } | { min: Point; max: Point }

export type ComputeRequest =
  | { op: 'surfaceScalars'; cellOfTri: string; indices: string; vertexCount: number; field: FieldRef; transform: ScalarTransform }
  | { op: 'slice'; grid: GridKeys; field: FieldRef; axis: Axis; position: number; interpolate: boolean; mapper: MapperSpec }
  | { op: 'plane'; grid: GridKeys; field: FieldRef; origin: [number, number, number]; normal: [number, number, number]; interpolate: boolean; mapper: MapperSpec }
  /** `closed`: the body above the value, capped at the block's sides; `within`: and inside the tank, where that share of a cell is above a half. */
  | { op: 'iso'; grid: GridKeys; field: FieldRef; values: number[]; within?: FieldRef | null; closed?: boolean }
  /** A thin plate across `axis`, to its corners or to the walls, less its holes: drawn as an 'iso' result. */
  | { op: 'plate'; grid: GridKeys; axis: Axis; position: number; min: Point | null; max: Point | null; holes: PlateHole[]; within: FieldRef | null }
  | { op: 'streamlines'; grid: GridKeys; field: FieldRef; seeds: Float32Array; direction: StreamDirection; maxLength: number; planarAxis: Axis | null }
  | { op: 'glyphs'; grid: GridKeys; field: FieldRef; stride: number; cap: number; slice: { axis: Axis; position: number } | null }
  /** Colour a stored plane cut (positions: f32 3 per vertex, 3 vertices per triangle; cells: u32 per triangle) by the cell value. */
  | { op: 'cut'; positions: string; cells: string; field: FieldRef; mapper: MapperSpec }
  /** Draw a stored server iso-surface (positions and normals: f32 3 per vertex, 3 vertices per triangle) as an 'iso' result. */
  | { op: 'isoMesh'; positions: string; normals: string }
  /** Draw stored server streamlines (points: f32 3 per point; speeds: f32 per point; offsets: u32 per line + 1) as a 'streamlines' result. */
  | { op: 'streamlineMesh'; points: string; speeds: string; offsets: string }

export type ComputeResult =
  | { op: 'surfaceScalars'; scalars: Float32Array }
  | { op: 'slice' | 'plane'; width: number; height: number; rgba: Uint8Array; corners: Float32Array; outline: Float32Array }
  | { op: 'iso'; positions: Float32Array; normals: Float32Array; triangleCount: number }
  | { op: 'streamlines'; points: Float32Array; speeds: Float32Array; offsets: Uint32Array }
  | { op: 'glyphs'; positions: Float32Array; vectors: Float32Array; count: number; stride: number }
  /** values[t] is the coloured scalar of cells[t] (untransformed); colors are RGBA8 per vertex, flat per triangle. */
  | { op: 'cut'; positions: Float32Array; cells: Uint32Array; values: Float32Array; colors: Uint8Array; triangleCount: number }

export type ResultOf<R extends ComputeRequest> = R['op'] extends 'isoMesh' | 'plate'
  ? Extract<ComputeResult, { op: 'iso' }>
  : R['op'] extends 'streamlineMesh'
    ? Extract<ComputeResult, { op: 'streamlines' }>
    : Extract<ComputeResult, { op: R['op'] }>

export type WorkerInbound = { id: number; kind: 'run'; req: ComputeRequest } | { id: number; kind: 'put'; blobs: { key: string; data: TypedArray }[] } | { id: number; kind: 'evict'; prefix: string }

export type WorkerOutbound = { id: number; kind: 'ok'; result: ComputeResult | null } | { id: number; kind: 'missing'; keys: string[] } | { id: number; kind: 'error'; message: string }

/** Every blob key a request depends on. */
export function requestKeys(req: ComputeRequest): string[] {
  switch (req.op) {
    case 'surfaceScalars':
      return [req.cellOfTri, req.indices, req.field.key]
    case 'cut':
      return [req.positions, req.cells, req.field.key]
    case 'isoMesh':
      return [req.positions, req.normals]
    case 'streamlineMesh':
      return [req.points, req.speeds, req.offsets]
    case 'plate':
    case 'iso':
      return [req.grid.x, req.grid.y, req.grid.z, ...(req.op === 'iso' ? [req.field.key] : []), ...(req.within ? [req.within.key] : [])]
    default:
      return [req.grid.x, req.grid.y, req.grid.z, req.field.key]
  }
}

export function transferablesOf(result: ComputeResult): ArrayBuffer[] {
  const bufs: ArrayBuffer[] = []
  for (const v of Object.values(result)) {
    if (ArrayBuffer.isView(v) && v.buffer instanceof ArrayBuffer && !bufs.includes(v.buffer)) bufs.push(v.buffer)
  }
  return bufs
}
