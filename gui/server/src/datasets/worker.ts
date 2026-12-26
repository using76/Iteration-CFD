// Parsing of big files runs off the main thread: this module is both the
// worker entry (when loaded by `new Worker`) and the pool the service uses.
// `runTask` is the single implementation, so the pool can fall back to
// running a task inline when no worker can be started.
import fs from 'node:fs/promises'
import path from 'node:path'
import { Worker, isMainThread, parentPort } from 'node:worker_threads'
import type { CartesianGrid } from '../formats/cartesian.js'
import { readFoamField, type FoamField } from '../formats/foam.js'
import type { Bounds, SurfaceGeometry } from '../formats/geometry.js'
import { buildCellLocator, centreOf, locatePoint, type CellLocator } from '../formats/pointLocate.js'
import { cutPolyMesh } from '../formats/polycut.js'
import { buildIsoMesh, isoSurface, type IsoMesh } from '../formats/polyiso.js'
import { buildStreamMesh, polyStreamlines, type StreamDirection, type StreamEnd, type StreamMesh } from '../formats/polystream.js'
import { detectLattice, polyMeshBoundarySurface, polyMeshCellCenters, readPolyMesh, type PolyMesh, type PolyMeshPatch } from '../formats/polymesh.js'
import { readVtuCellData, readVtuPointData, readVtuInfo, vtuBoundarySurface, type VtuArrayInfo } from '../formats/vtu.js'

export type WorkerTask =
  | { op: 'foamField'; path: string; nCells: number | null }
  | { op: 'polyMesh'; dir: string }
  | { op: 'vtuGeometry'; path: string }
  | { op: 'vtuCellData'; path: string; name: string }
  | { op: 'vtuPointData'; path: string; name: string }
  | { op: 'polyCut'; dir: string; origin: [number, number, number]; normal: [number, number, number] }
  | { op: 'locate'; dir: string; point: [number, number, number] }
  | { op: 'centre'; dir: string; cell: number }
  | { op: 'polyIso'; dir: string; cellValues: Float64Array; values: number[]; closed: boolean }
  | { op: 'polyStream'; dir: string; cellU: Float64Array; seeds: number[]; direction: StreamDirection; maxLength: number | null }

export interface FoamFieldResult {
  op: 'foamField'
  name: string
  class: string
  components: FoamField['components']
  count: number
  data: Float32Array
  uniform: boolean
}

export interface PolyMeshResult {
  op: 'polyMesh'
  nCells: number
  /** Mesh points of the polyMesh. */
  nPoints: number
  surface: SurfaceGeometry
  cellCenters: Float32Array
  lattice: CartesianGrid | null
  patches: PolyMeshPatch[]
}

export interface VtuGeometryResult {
  op: 'vtuGeometry'
  nCells: number
  /** Points of the VTU mesh (real shared points, when the file carries them). */
  nPoints: number
  /** True when the drawn surface re-uses mesh points under more than one vertex (a real-point VTU). */
  sharedPoints: boolean
  surface: SurfaceGeometry
  cellCenters: Float32Array
  /** Extent of the boundary face centroids (the true box, not the proxy quads). */
  domainBounds: Bounds
  time: number | null
  arrays: VtuArrayInfo[]
}

export interface VtuCellDataResult {
  op: 'vtuCellData'
  components: number
  data: Float32Array
}

export interface VtuPointDataResult {
  op: 'vtuPointData'
  components: number
  data: Float32Array
}

/** An exact plane cut of the polyMesh in `dir` (SPEC-LIT §148.1). */
export interface PolyCutResult {
  op: 'polyCut'
  /** Three corners per triangle, each polycut coordinate rounded once to f32. */
  positions: Float32Array
  /** Cell id per triangle. */
  cells: Uint32Array
  /** Distinct cells cut. */
  cellCount: number
  area: number
  openCells: number
}

/** The cell of the polyMesh in `dir` that holds a point (docs/17 STU-13); cell null: no cell does. */
export interface LocateResult {
  op: 'locate'
  cell: number | null
  method: 'contains' | 'nearest-centre' | null
  center: [number, number, number] | null
}

/** The centre of one of its cells; null for a cell it does not have. */
export interface CentreResult {
  op: 'centre'
  center: [number, number, number] | null
}

/** The iso-surfaces of a cell field on the polyMesh in `dir` (SPEC-LIT §148.2). */
export interface PolyIsoResult {
  op: 'polyIso'
  /** Three corners per triangle, each polyiso coordinate rounded once to f32. */
  positions: Float32Array
  /** The unit normal at each corner, rounded once to f32. */
  normals: Float32Array
  /** Cell id per triangle. */
  cells: Uint32Array
  valueCounts: number[]
  area: number
  fallbackPoints: number
  invertedTets: number
}

/** The streamlines of a cell velocity on the polyMesh in `dir` (SPEC-LIT §148.3). */
export interface PolyStreamResult {
  op: 'polyStream'
  /** xyz per point, each polystream coordinate rounded once to f32. */
  points: Float32Array
  /** |U| per point, rounded once to f32. */
  speeds: Float32Array
  /** Line i spans points [offsets[i], offsets[i+1]). */
  offsets: Uint32Array
  refusedSeeds: number[]
  ends: Record<StreamEnd, number>
  fallbackPoints: number
  invertedTets: number
}

export type WorkerResult = FoamFieldResult | PolyMeshResult | VtuGeometryResult | VtuCellDataResult | VtuPointDataResult | PolyCutResult | LocateResult | CentreResult | PolyIsoResult | PolyStreamResult

// The last polyMesh a cut read, per thread: a run of slices on one mesh parses it once.
// Keyed by the directory and every file's size and mtime, so a re-meshed case is read again.
let cutMesh: { key: string; mesh: PolyMesh } | null = null

async function polyMeshStamp(dir: string): Promise<string> {
  const names = (await fs.readdir(dir)).sort()
  const parts = [dir]
  for (const name of names) {
    const st = await fs.stat(path.join(dir, name))
    parts.push(`${name}:${st.size}:${st.mtimeMs}`)
  }
  return parts.join('|')
}

async function meshForCut(dir: string): Promise<PolyMesh> {
  const key = await polyMeshStamp(dir)
  if (cutMesh && cutMesh.key === key) return cutMesh.mesh
  const mesh = await readPolyMesh(dir)
  cutMesh = { key, mesh }
  return mesh
}

// The locator of the last mesh a point was located in, per thread, under the same key as cutMesh.
let locator: { key: string; loc: CellLocator } | null = null

async function locatorFor(dir: string): Promise<CellLocator> {
  const key = await polyMeshStamp(dir)
  if (locator && locator.key === key) return locator.loc
  const loc = buildCellLocator(await meshForCut(dir))
  locator = { key, loc }
  return loc
}
// The iso topology of the last mesh contoured, per thread, under the same key as cutMesh.
let isoTopology: { key: string; iso: IsoMesh } | null = null

async function isoMeshFor(dir: string): Promise<IsoMesh> {
  const key = await polyMeshStamp(dir)
  if (isoTopology && isoTopology.key === key) return isoTopology.iso
  const iso = buildIsoMesh(await meshForCut(dir))
  isoTopology = { key, iso }
  return iso
}
// The streamline topology of the last mesh traced, per thread, under the same key; it shares the iso topology and the locator.
let streamTopology: { key: string; sm: StreamMesh } | null = null

async function streamMeshFor(dir: string): Promise<StreamMesh> {
  const key = await polyMeshStamp(dir)
  if (streamTopology && streamTopology.key === key) return streamTopology.sm
  const iso = await isoMeshFor(dir)
  const sm = buildStreamMesh(iso.mesh, iso, await locatorFor(dir))
  streamTopology = { key, sm }
  return sm
}
export type ResultOf<T extends WorkerTask> = Extract<WorkerResult, { op: T['op'] }>

export async function runTask(task: WorkerTask): Promise<WorkerResult> {
  switch (task.op) {
    case 'foamField': {
      const f = await readFoamField(task.path, { nCells: task.nCells })
      return { op: 'foamField', name: f.name, class: f.header.class, components: f.components, count: f.count, data: f.data, uniform: f.uniform }
    }
    case 'polyMesh': {
      const mesh = await readPolyMesh(task.dir)
      const cellCenters = polyMeshCellCenters(mesh)
      const surface = polyMeshBoundarySurface(mesh, cellCenters)
      const lattice = detectLattice(mesh, cellCenters)
      return { op: 'polyMesh', nCells: mesh.nCells, nPoints: mesh.nPoints, surface, cellCenters, lattice, patches: mesh.boundary }
    }
    case 'vtuGeometry': {
      const info = await readVtuInfo(task.path)
      const { surface, cellCenters, domainBounds, nPoints, sharedPoints } = await vtuBoundarySurface(info)
      return { op: 'vtuGeometry', nCells: info.nCells, nPoints, sharedPoints, surface, cellCenters, domainBounds, time: info.time, arrays: info.arrays }
    }
    case 'vtuCellData': {
      const info = await readVtuInfo(task.path)
      const { components, data } = await readVtuCellData(info, task.name)
      return { op: 'vtuCellData', components, data }
    }
    case 'vtuPointData': {
      const info = await readVtuInfo(task.path)
      const { components, data } = await readVtuPointData(info, task.name)
      return { op: 'vtuPointData', components, data }
    }
    case 'polyCut': {
      const mesh = await meshForCut(task.dir)
      const cut = cutPolyMesh(mesh, { origin: task.origin, normal: task.normal })
      const cells = new Uint32Array(cut.triCells.length)
      const seen = new Uint8Array(mesh.nCells)
      let cellCount = 0
      for (let t = 0; t < cells.length; t++) {
        const c = cut.triCells[t]
        cells[t] = c
        if (!seen[c]) {
          seen[c] = 1
          cellCount++
        }
      }
      return { op: 'polyCut', positions: Float32Array.from(cut.triPositions), cells, cellCount, area: cut.area, openCells: cut.openCells }
    }
    case 'locate': {
      const hit = locatePoint(await locatorFor(task.dir), task.point)
      return hit ? { op: 'locate', cell: hit.cell, method: hit.method, center: hit.center } : { op: 'locate', cell: null, method: null, center: null }
    }
    case 'centre': {
      const loc = await locatorFor(task.dir)
      return { op: 'centre', center: task.cell < loc.nCells ? centreOf(loc, task.cell) : null }
    }
    case 'polyIso': {
      const iso = await isoMeshFor(task.dir)
      if (task.cellValues.length !== iso.mesh.nCells) throw new Error(`polyIso: ${task.cellValues.length} cell values for ${iso.mesh.nCells} cells`)
      const r = isoSurface(iso, task.cellValues, task.values, undefined, task.closed)
      return {
        op: 'polyIso',
        positions: Float32Array.from(r.triPositions),
        normals: Float32Array.from(r.triNormals),
        cells: Uint32Array.from(r.triCells),
        valueCounts: r.valueCounts,
        area: r.area,
        fallbackPoints: r.fallbackPoints,
        invertedTets: r.invertedTets,
      }
    }
    case 'polyStream': {
      const sm = await streamMeshFor(task.dir)
      if (task.cellU.length !== 3 * sm.iso.mesh.nCells) throw new Error(`polyStream: ${task.cellU.length} velocity numbers for ${sm.iso.mesh.nCells} cells`)
      const r = polyStreamlines(sm, task.cellU, task.seeds, { direction: task.direction, maxLength: task.maxLength ?? Number.POSITIVE_INFINITY })
      return {
        op: 'polyStream',
        points: Float32Array.from(r.points),
        speeds: Float32Array.from(r.speeds),
        offsets: r.offsets,
        refusedSeeds: r.refusedSeeds,
        ends: r.ends,
        fallbackPoints: r.fallbackPoints,
        invertedTets: r.invertedTets,
      }
    }
  }
}

/** ArrayBuffers of every typed array in a result, for zero-copy transfer. */
function transferables(result: WorkerResult): ArrayBuffer[] {
  const out = new Set<ArrayBuffer>()
  const add = (a: ArrayBufferView | undefined | null): void => {
    if (a && a.buffer instanceof ArrayBuffer) out.add(a.buffer)
  }
  switch (result.op) {
    case 'foamField':
    case 'vtuCellData':
    case 'vtuPointData':
      add(result.data)
      break
    case 'polyCut':
      add(result.positions)
      add(result.cells)
      break
    case 'polyIso':
      add(result.positions)
      add(result.normals)
      add(result.cells)
      break
    case 'polyStream':
      add(result.points)
      add(result.speeds)
      add(result.offsets)
      break
    case 'polyMesh':
    case 'vtuGeometry':
      add(result.surface.positions)
      add(result.surface.normals)
      add(result.surface.indices)
      add(result.surface.cellOfTri)
      add(result.surface.pointOfVertex)
      add(result.cellCenters)
      if (result.op === 'polyMesh' && result.lattice) {
        add(result.lattice.nodes.x)
        add(result.lattice.nodes.y)
        add(result.lattice.nodes.z)
      }
      break
  }
  return [...out]
}

interface Envelope {
  id: number
  task: WorkerTask
}

interface Reply {
  id: number
  ok: boolean
  result?: WorkerResult
  error?: string
}

if (!isMainThread && parentPort) {
  const port = parentPort
  port.on('message', (msg: Envelope) => {
    runTask(msg.task).then(
      (result) => port.postMessage({ id: msg.id, ok: true, result } satisfies Reply, transferables(result)),
      (e: unknown) => port.postMessage({ id: msg.id, ok: false, error: e instanceof Error ? e.message : String(e) } satisfies Reply),
    )
  })
}

export interface WorkerPool {
  run<T extends WorkerTask>(task: T): Promise<ResultOf<T>>
  close(): Promise<void>
  /** True once the pool gave up on threads and runs every task inline. */
  readonly inline: boolean
}

interface Pending {
  id: number
  task: WorkerTask
  resolve: (r: WorkerResult) => void
  reject: (e: Error) => void
}

interface Slot {
  worker: Worker
  busy: Pending | null
  ready: boolean
}

/**
 * execArgv for a worker: the parent's flags minus debugger and tsx loader
 * entries, plus (when running from `.ts` sources) an `--import` of the
 * bootstrap that registers tsx inside the thread — tsx itself only registers
 * on the main thread, and Node's native type stripping cannot resolve the
 * `.js` -> `.ts` imports this code base uses.
 */
function workerExecArgv(): string[] {
  const out: string[] = []
  const argv = process.execArgv
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a.startsWith('--inspect')) continue
    const takesValue = (a === '--require' || a === '-r' || a === '--import' || a === '--loader' || a === '--experimental-loader') && i + 1 < argv.length
    const value = takesValue ? argv[i + 1] : a
    if (/[/\\]tsx[/\\]|^tsx(\/|$)/.test(value)) {
      if (takesValue) i++
      continue
    }
    out.push(a)
  }
  if (import.meta.url.endsWith('.ts')) out.push('--import', new URL('./worker-bootstrap.mjs', import.meta.url).href)
  return out
}

export function createWorkerPool(opts: { size?: number; inline?: boolean } = {}): WorkerPool {
  const size = Math.max(1, Math.min(2, opts.size ?? 2))
  let inline = opts.inline ?? false
  const slots: Slot[] = []
  const queue: Pending[] = []
  let nextId = 1
  let closed = false

  const pump = (): void => {
    if (closed) return
    while (queue.length) {
      if (inline) {
        const p = queue.shift()!
        runTask(p.task).then(p.resolve, p.reject)
        continue
      }
      const idle = slots.find((s) => !s.busy)
      if (idle) {
        const p = queue.shift()!
        idle.busy = p
        idle.worker.postMessage({ id: p.id, task: p.task } satisfies Envelope)
        continue
      }
      if (slots.length < size) {
        spawn()
        continue
      }
      return
    }
  }

  const spawn = (): void => {
    const worker = new Worker(new URL(import.meta.url), { execArgv: workerExecArgv() })
    const slot: Slot = { worker, busy: null, ready: false }
    slots.push(slot)
    worker.on('message', (reply: Reply) => {
      slot.ready = true
      const p = slot.busy
      slot.busy = null
      if (p && p.id === reply.id) {
        if (reply.ok && reply.result) p.resolve(reply.result)
        else p.reject(new Error(reply.error ?? 'worker task failed'))
      }
      pump()
    })
    const fail = (err: Error): void => {
      const idx = slots.indexOf(slot)
      if (idx >= 0) slots.splice(idx, 1)
      const p = slot.busy
      slot.busy = null
      if (p) {
        if (!slot.ready) {
          // The thread never came up (loader missing, resource limits): run inline from now on.
          inline = true
          queue.unshift(p)
        } else {
          p.reject(err)
        }
      }
      pump()
    }
    worker.on('error', fail)
    worker.on('exit', (code) => {
      if (slot.busy || slots.includes(slot)) fail(new Error(`worker exited with code ${code}`))
    })
    worker.unref()
  }

  return {
    get inline() {
      return inline
    },
    run<T extends WorkerTask>(task: T): Promise<ResultOf<T>> {
      if (closed) return Promise.reject(new Error('worker pool is closed'))
      return new Promise<WorkerResult>((resolve, reject) => {
        queue.push({ id: nextId++, task, resolve, reject })
        pump()
      }) as Promise<ResultOf<T>>
    },
    async close(): Promise<void> {
      closed = true
      for (const p of queue.splice(0)) p.reject(new Error('worker pool is closed'))
      await Promise.all(slots.splice(0).map((s) => s.worker.terminate()))
    },
  }
}
