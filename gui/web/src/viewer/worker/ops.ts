// Executes one compute request against a blob resolver. Shared by the worker
// entry and the inline (headless / test) compute path.
import { StructuredGrid } from '../data/StructuredGrid'
import type { TypedArray } from '../data/BlobCache'
import { closedBody, marchingCubes } from './marchingCubes'
import { plateMesh } from './plate'
import type { ComputeRequest, ComputeResult, FieldRef, GridKeys } from './protocol'
import { cutColors, sampleGlyphs, samplePlane, sampleSlice, scalarOf, surfaceScalars, transformScalars } from './sampling'
import { integrateStreamlines } from './streamlines'

export type BlobResolver = (key: string) => TypedArray | undefined

function need<T extends TypedArray>(resolve: BlobResolver, key: string, ctor: new (b: ArrayBuffer) => T): T {
  const v = resolve(key)
  if (!v) throw new MissingBlobs([key])
  if (!(v instanceof ctor)) throw new Error(`blob ${key} has the wrong dtype`)
  return v
}

export class MissingBlobs extends Error {
  constructor(readonly keys: string[]) {
    super(`missing blobs: ${keys.join(', ')}`)
  }
}

const gridCache = new WeakMap<Float32Array, StructuredGrid>()

function gridOf(resolve: BlobResolver, keys: GridKeys): StructuredGrid {
  const x = need(resolve, keys.x, Float32Array)
  const y = need(resolve, keys.y, Float32Array)
  const z = need(resolve, keys.z, Float32Array)
  // The blob travels as u32 like every other integer blob; the map is signed
  // because -1 is how a site says the body is there.
  const raw = keys.index ? need(resolve, keys.index, Uint32Array) : null
  const index = raw ? new Int32Array(raw.buffer, raw.byteOffset, raw.length) : null
  const cached = gridCache.get(x)
  if (cached && cached.nodes[1] === y && cached.nodes[2] === z && cached.index === index) return cached
  const grid = new StructuredGrid({ dims: keys.dims, x, y, z, index })
  gridCache.set(x, grid)
  return grid
}

function scalarField(resolve: BlobResolver, ref: FieldRef): Float32Array {
  return scalarOf(need(resolve, ref.key, Float32Array), ref.components, ref.component)
}

function vectorField(resolve: BlobResolver, ref: FieldRef): Float32Array {
  if (ref.components !== 3) throw new Error(`field ${ref.key} is not a vector`)
  return need(resolve, ref.key, Float32Array)
}

export function runCompute(req: ComputeRequest, resolve: BlobResolver): ComputeResult {
  switch (req.op) {
    case 'surfaceScalars': {
      const cellOfTri = need(resolve, req.cellOfTri, Uint32Array)
      const indices = need(resolve, req.indices, Uint32Array)
      const scalars = surfaceScalars(cellOfTri, indices, req.vertexCount, scalarField(resolve, req.field))
      return { op: 'surfaceScalars', scalars: transformScalars(scalars, req.transform) }
    }
    case 'slice': {
      const grid = gridOf(resolve, req.grid)
      const img = sampleSlice(grid, scalarField(resolve, req.field), req.axis, req.position, req.interpolate, req.mapper)
      return { op: 'slice', ...img }
    }
    case 'plane': {
      const grid = gridOf(resolve, req.grid)
      const img = samplePlane(grid, scalarField(resolve, req.field), req.origin, req.normal, req.interpolate, req.mapper)
      if (!img) return { op: 'plane', width: 0, height: 0, rgba: new Uint8Array(0), corners: new Float32Array(0), outline: new Float32Array(0) }
      return { op: 'plane', ...img }
    }
    case 'iso': {
      const grid = gridOf(resolve, req.grid)
      const scalar = scalarField(resolve, req.field)
      const within = req.within ? scalarField(resolve, req.within) : null
      const parts = req.values.map((v) => (req.closed ? closedBody(grid, scalar, v, within) : marchingCubes(grid, scalar, v)))
      const n = parts.reduce((s, p) => s + p.positions.length, 0)
      const positions = new Float32Array(n)
      const normals = new Float32Array(n)
      let off = 0
      for (const p of parts) {
        positions.set(p.positions, off)
        normals.set(p.normals, off)
        off += p.positions.length
      }
      return { op: 'iso', positions, normals, triangleCount: n / 9 }
    }
    case 'plate': {
      const grid = gridOf(resolve, req.grid)
      return { op: 'iso', ...plateMesh(grid, req, req.within ? scalarField(resolve, req.within) : null) }
    }
    case 'streamlines': {
      const grid = gridOf(resolve, req.grid)
      const lines = integrateStreamlines(grid, vectorField(resolve, req.field), req.seeds, { direction: req.direction, maxLength: req.maxLength, planarAxis: req.planarAxis })
      return { op: 'streamlines', ...lines }
    }
    case 'cut': {
      // Copies: the result is transferred out of the worker, and the blobs stay in its cache.
      const positions = need(resolve, req.positions, Float32Array).slice()
      const cells = need(resolve, req.cells, Uint32Array).slice()
      const { values, colors } = cutColors(cells, scalarField(resolve, req.field), req.mapper)
      return { op: 'cut', positions, cells, values, colors, triangleCount: cells.length }
    }
    case 'isoMesh': {
      // Copies, as for a cut: the result is transferred out, and the blobs stay in the cache.
      const positions = need(resolve, req.positions, Float32Array).slice()
      const normals = need(resolve, req.normals, Float32Array).slice()
      return { op: 'iso', positions, normals, triangleCount: positions.length / 9 }
    }
    case 'streamlineMesh': {
      // Copies, as for a cut: the result is transferred out, and the blobs stay in the cache.
      const points = need(resolve, req.points, Float32Array).slice()
      const speeds = need(resolve, req.speeds, Float32Array).slice()
      const offsets = need(resolve, req.offsets, Uint32Array).slice()
      return { op: 'streamlines', points, speeds, offsets }
    }
    case 'glyphs': {
      const grid = gridOf(resolve, req.grid)
      const g = sampleGlyphs(grid, vectorField(resolve, req.field), req.stride, req.cap, req.slice)
      return { op: 'glyphs', positions: g.positions.slice(), vectors: g.vectors.slice(), count: g.count, stride: g.stride }
    }
  }
}
