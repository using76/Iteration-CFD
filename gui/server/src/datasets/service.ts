// Dataset service: turns a case / result path into a ViewerDataset manifest
// plus binary blobs, parsing on demand in a worker pool and caching blobs on
// disk under config.cacheDir.
import { createHash } from 'node:crypto'
import fs from 'node:fs/promises'
import path from 'node:path'
import type { CutPlaneSpec, DatasetOpenResponse, DatasetProgress, DatasetSource, DatasetStage, FieldComponent, FieldTimeInfo, GeometryFidelity, IsoSurfaceInfo, IsoSurfaceSpec, PlaneCutInfo, PointLocateInfo, RegionEntry, ResultsResponse, StreamlineInfo, StreamlineSpec, ViewerDataset, ViewerNote } from '@cfd/shared'
import { openingFieldOf, roomOf } from '@cfd/shared'
import type { ServerConfig } from '../config.js'
import { BOX_FACES, buildCartesianGrid, cartesianBoundarySurface, cartesianCellCenters, type CartesianGrid, type CartesianSpec } from '../formats/cartesian.js'
import { readCaseJsonc, unreadGrading, type CaseJsoncInfo } from '../formats/casejsonc.js'
import type { SurfaceGeometry } from '../formats/geometry.js'
import { readOwnerHeaderNote } from '../formats/polymesh.js'
import { discoverRegions } from '../formats/regions.js'
import { findCasePolyMesh, polymeshPathOf } from '../tools/polymeshCase.js'
import { listResultTimes, parseTimeName, resolveResultRoot, type ResultRoot } from '../formats/results.js'
import { readPvd } from '../formats/pvd.js'
import { readVtuInfo } from '../formats/vtu.js'
import { resolveInWorkspace, toWorkspaceRel } from '../workspace/paths.js'
import { BlobStore } from './blobs.js'
import {
  datasetFingerprint,
  fieldBlobKey,
  fieldInfos,
  gridInfo,
  blockLatticeFromCellCenters,
  latticeFromCellCenters,
  parseFieldBlobKey,
  parseGravityFile,
  scanSeries,
  timesOnMesh,
  surfaceInfo,
  timeSteps,
  upAxisFromGravity,
  upAxisFromGroundPatch,
  type FieldSource,
  type TimeSeries,
} from './manifest.js'
import { computeFieldStats, scalarRange, type StatComponent } from './stats.js'
import type { DatasetService, FieldStats } from './types.js'
import { createWorkerPool, type WorkerPool } from './worker.js'

export interface DatasetServiceDeps {
  config: ServerConfig
  /** Worker threads to use (default 2); 0 runs every parse inline (tests). */
  workers?: number
  /** In-memory blob budget in bytes (default 512 MB). */
  memoryBytes?: number
}

export interface DatasetServiceHandle extends DatasetService {
  /** Resolves with the manifest once a dataset opened with status 'loading' is ready; rejects on error. */
  whenReady(id: string): Promise<ViewerDataset>
  close(): Promise<void>
}

interface Geometry {
  source: DatasetSource
  fidelity: GeometryFidelity
  grid: CartesianGrid | null
  cellCount: number
  /** Mesh points, when the geometry carries them (polyMesh, real-point VTU); null otherwise. */
  pointCount: number | null
  cellCenters: Float32Array | null
  /** Present only for a lattice with holes (a cut-cell mesh). */
  lattice?: { index: Int32Array; holes: number } | null
}

interface Entry {
  id: string
  rel: string
  root: ResultRoot
  series: TimeSeries
  caseInfo: CaseJsoncInfo | null
  status: 'loading' | 'ready' | 'error'
  error: string | null
  manifest: ViewerDataset | null
  geometry: Geometry | null
  /** Plane cuts already stored, by blob key prefix (in flight or done). */
  cuts: Map<string, Promise<PlaneCutInfo>>
  /** Iso-surfaces already stored, by blob key prefix (in flight or done). */
  isos: Map<string, Promise<IsoSurfaceInfo>>
  /** Streamlines already stored, by blob key prefix (in flight or done). */
  streams: Map<string, Promise<StreamlineInfo>>
  ready: Promise<ViewerDataset>
  resolveReady: (m: ViewerDataset) => void
  rejectReady: (e: Error) => void
}

const CELL_CENTERS_KEY = 'cellCenters'

function errorMessage(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

export function createDatasetService(deps: DatasetServiceDeps): DatasetServiceHandle {
  const { config } = deps
  const blobs = new BlobStore({ dir: path.join(config.cacheDir, 'datasets'), maxMemoryBytes: deps.memoryBytes })
  const pool: WorkerPool = createWorkerPool({ size: deps.workers ?? 2, inline: deps.workers === 0 })
  const entries = new Map<string, Entry>()
  const handlers = new Set<(p: DatasetProgress) => void>()
  const inflight = new Map<string, Promise<FieldTimeInfo>>()

  const emit = (datasetId: string, stage: DatasetStage, pct: number, message: string | null): void => {
    const p: DatasetProgress = { datasetId, stage, pct, message }
    for (const h of handlers) h(p)
  }

  const newEntry = (id: string, rel: string, root: ResultRoot, series: TimeSeries, caseInfo: CaseJsoncInfo | null): Entry => {
    let resolveReady: (m: ViewerDataset) => void = () => {}
    let rejectReady: (e: Error) => void = () => {}
    const ready = new Promise<ViewerDataset>((res, rej) => {
      resolveReady = res
      rejectReady = rej
    })
    ready.catch(() => {})
    const entry: Entry = { id, rel, root, series, caseInfo, status: 'loading', error: null, manifest: null, geometry: null, cuts: new Map(), isos: new Map(), streams: new Map(), ready, resolveReady, rejectReady }
    entries.set(id, entry)
    return entry
  }

  // ---- geometry ---------------------------------------------------------

  async function storeSurface(id: string, surface: SurfaceGeometry): Promise<void> {
    await blobs.put(id, 'surface.positions', surface.positions)
    await blobs.put(id, 'surface.normals', surface.normals)
    await blobs.put(id, 'surface.indices', surface.indices)
    await blobs.put(id, 'surface.cellOfTri', surface.cellOfTri)
    if (surface.pointOfVertex) await blobs.put(id, 'surface.pointOfVertex', surface.pointOfVertex)
  }

  async function storeGrid(id: string, grid: CartesianGrid): Promise<void> {
    await blobs.put(id, 'grid.x', Float32Array.from(grid.nodes.x))
    await blobs.put(id, 'grid.y', Float32Array.from(grid.nodes.y))
    await blobs.put(id, 'grid.z', Float32Array.from(grid.nodes.z))
  }

  interface BuiltGeometry {
    geometry: Geometry
    surface: SurfaceGeometry
    warnings: ViewerNote[]
  }

  /** The block a .vti result is on, with the case's patches when the case states the same block. The file has the word: the fast solver may have run on other cells. */
  async function imageGrid(entry: Entry): Promise<CartesianSpec | null> {
    const first = entry.series.times.find((t) => t.source.kind === 'vtu')
    if (first?.source.kind !== 'vtu' || !/\.vti$/i.test(first.source.fileAbs)) return null
    const { image } = await readVtuInfo(first.source.fileAbs)
    if (!image) return null
    const max = image.origin.map((o, i) => o + image.cells[i] * image.spacing[i]) as [number, number, number]
    const stated = entry.caseInfo?.mesh
    const near = (a: readonly number[], b: readonly number[]) => a.every((v, i) => Math.abs(v - b[i]) <= 1e-5 * (max[i] - image.origin[i]))
    if (stated && stated.cells.every((n, i) => n === image.cells[i]) && near(image.origin, stated.bounds.min) && near(max, stated.bounds.max)) return stated
    const boundaries = Object.fromEntries(BOX_FACES.map((f) => [f, f])) as CartesianSpec['boundaries']
    return { bounds: { min: image.origin, max }, cells: image.cells, grading: null, boundaries, regions: [], cyclic: [], patchTypes: {} }
  }

  async function buildGeometry(entry: Entry): Promise<BuiltGeometry> {
    const { root, caseInfo, series } = entry
    const warnings: ViewerNote[] = []
    const note = (ko: string, en: string) => void warnings.push({ ko, en })
    const image = await imageGrid(entry)
    if (image) {
      const cellCount = image.cells[0] * image.cells[1] * image.cells[2]
      const grid = buildCartesianGrid(image)
      if (entry.series.fields.some((f) => f.name === 'open')) note('탱크는 네모난 계산 상자 안에 있습니다. "open" 값은 칸마다 탱크 안에 든 몫이고, 그 값이 0.5인 면이 탱크 벽입니다.', 'the tank is inside this block of cells: "open" is the part of each cell that is in it, and its iso-surface at 0.5 is the wall')
      return { geometry: { source: 'cartesian', fidelity: 'exact', grid, cellCount, pointCount: null, cellCenters: null }, surface: cartesianBoundarySurface(grid, image), warnings }
    }
    if (caseInfo?.mesh) {
      const grid = buildCartesianGrid(caseInfo.mesh)
      const surface = cartesianBoundarySurface(grid, caseInfo.mesh)
      const cellCount = grid.dims[0] * grid.dims[1] * grid.dims[2]
      const uneven = unreadGrading(caseInfo.json)
      if (uneven.length) note(`${uneven.join(', ')} 방향의 칸 간격(mesh.grading)을 읽지 못해 고른 간격으로 그렸습니다. 실제 격자와 다를 수 있습니다.`, `the cell spacing the case states along ${uneven.join(', ')} (mesh.grading) could not be read: the cells are drawn evenly spaced there, which may not be the real mesh`)
      return { geometry: { source: 'cartesian', fidelity: uneven.length ? 'proxy' : 'exact', grid, cellCount, pointCount: null, cellCenters: null }, surface, warnings }
    }
    if (caseInfo && !caseInfo.mesh && !(root.polyMeshDirAbs && (polymeshPathOf(caseInfo.json) !== null || roomOf(caseInfo.json)))) note(`${path.basename(root.caseJsoncAbs ?? '')}의 mesh는 직교 격자가 아니어서 모양을 결과 파일에서 읽었습니다.`, `${path.basename(root.caseJsoncAbs ?? '')}: mesh block is not a cartesian mesh; geometry taken from the results`)
    if (root.polyMeshDirAbs) {
      const r = await pool.run({ op: 'polyMesh', dir: root.polyMeshDirAbs })
      if (r.lattice) return { geometry: { source: 'polymesh', fidelity: 'exact', grid: r.lattice, cellCount: r.nCells, pointCount: r.nPoints, cellCenters: r.cellCenters }, surface: r.surface, warnings }
      // A cut-cell mesh is a block with the body carved out of it. The exact
      // detector cannot see that; this one can, and it is what makes slices and
      // streamlines work on an external-aerodynamics case.
      const block = r.cellCenters ? blockLatticeFromCellCenters(r.cellCenters, r.surface.bounds) : null
      if (block) {
        note(`잘린 칸이 있는 격자를 ${block.grid.dims.join(' x ')} 블록으로 읽었습니다. 물체 안에 든 자리는 ${block.holes.toLocaleString()}개입니다.`, `structured block recovered from the cut-cell mesh: ${block.grid.dims.join(' x ')}, ${block.holes.toLocaleString()} site(s) inside the body`)
        return { geometry: { source: 'polymesh', fidelity: 'exact', grid: block.grid, cellCount: r.nCells, pointCount: r.nPoints, cellCenters: r.cellCenters, lattice: { index: block.index, holes: block.holes } }, surface: r.surface, warnings }
      }
      note('칸이 바둑판처럼 놓이지 않은 격자입니다. 단면, 등가면, 유선은 이 칸들로 그대로 계산하고, 화살표는 그릴 수 없습니다.', 'polyMesh is not a structured lattice: slices and planes are exact cuts of its cells, iso-surfaces are contoured and streamlines traced on them; glyphs are unavailable')
      return { geometry: { source: 'polymesh', fidelity: 'exact', grid: null, cellCount: r.nCells, pointCount: r.nPoints, cellCenters: r.cellCenters }, surface: r.surface, warnings }
    }
    const vtuTime = series.times.find((t) => t.source.kind === 'vtu')
    const vtuFile = vtuTime && vtuTime.source.kind === 'vtu' ? vtuTime.source.fileAbs : root.vtk.find((v) => v.kind === 'vtu')?.abs
    if (vtuFile) {
      const r = await pool.run({ op: 'vtuGeometry', path: vtuFile })
      // A real-point VTU carries the solver's own mesh points under the drawn
      // surface; the face-centred quads are the writer's proxy for files that
      // do not (the demo fixtures of the old writer).
      if (!r.sharedPoints) note('칸의 면만 적힌 VTU 파일에서 모양을 되살렸습니다. 보기용이며 실제 격자와 다를 수 있습니다.', 'geometry reconstructed from a VTU written as face-centred quads (visualisation proxy, not the true mesh)')
      const grid = latticeFromCellCenters(r.cellCenters, r.domainBounds)
      if (grid) note('VTU 파일의 칸 중심에서 격자를 되살렸습니다.', 'structured grid reconstructed from VTU cell centres')
      else note('VTU 파일의 칸 중심이 바둑판처럼 놓이지 않아 단면, 등가면, 유선은 그릴 수 없습니다.', 'VTU cell centres do not form a lattice: slices, iso-surfaces and streamlines are unavailable')
      return { geometry: { source: 'vtu', fidelity: r.sharedPoints ? 'exact' : 'proxy', grid, cellCount: r.nCells, pointCount: r.sharedPoints ? r.nPoints : null, cellCenters: r.cellCenters }, surface: r.surface, warnings }
    }
    throw new Error(`${entry.rel}: no geometry found (no case.jsonc mesh, constant/polyMesh or VTU file)`)
  }

  async function upAxis(entry: Entry, surface: SurfaceGeometry): Promise<ViewerDataset['up']> {
    if (entry.caseInfo?.gravity) return upAxisFromGravity(entry.caseInfo.gravity)
    try {
      const text = await fs.readFile(path.join(entry.root.rootAbs, 'constant', 'g'), 'utf8')
      return upAxisFromGravity(parseGravityFile(text))
    } catch {
      // No gravity to read. The mesh itself still knows: a case with a patch
      // called bottomWall or floor is a tunnel, and which way that patch faces
      // is which way is up.
      return upAxisFromGroundPatch(surface) ?? 'z'
    }
  }

  // ---- loading ------------------------------------------------------------

  async function load(entry: Entry, opts: { timeIndex?: number | 'last'; preferField?: string | null }): Promise<void> {
    const { id } = entry
    try {
      emit(id, 'scanning', 5, `${entry.series.times.length} time step(s)`)
      emit(id, 'geometry', 15, null)
      const built = await buildGeometry(entry)
      entry.geometry = built.geometry
      const { geometry, surface } = built
      const room = entry.caseInfo ? roomOf(entry.caseInfo.json) : null
      // Every patch of a room's mesh is a `patch`: which of them are walls its case says.
      if (room) for (const p of surface.patches) if (p.type === 'patch' && room.patches.some((q) => q.name === p.name && q.wall)) p.type = 'wall'
      const warnings = [...entry.series.warnings, ...built.warnings]
      if (geometry.pointCount === null) {
        for (const f of entry.series.fields) if (f.location === 'point') warnings.push({ ko: `"${f.name}" 값은 격자점에 있는데 이 결과에는 격자점이 없어 보여 주지 않습니다.`, en: `"${f.name}" lives on the mesh points, which this geometry does not carry: the field is not served` })
      }
      for (const t of entry.series.times) {
        if (t.source.kind === 'vtu' && t.source.nCells !== geometry.cellCount) warnings.push({ ko: `${t.label}: 칸이 ${t.source.nCells}개인데 모양은 ${geometry.cellCount}개입니다.`, en: `${t.label}: ${t.source.nCells} cells, geometry has ${geometry.cellCount}` })
      }
      await storeSurface(id, surface)
      if (geometry.grid) await storeGrid(id, geometry.grid)
      if (geometry.lattice) await blobs.put(id, 'grid.index', geometry.lattice.index)
      if (geometry.cellCenters) await blobs.put(id, CELL_CENTERS_KEY, geometry.cellCenters)
      emit(id, 'geometry', 60, `${surface.indices.length / 3} triangles`)

      const manifest: ViewerDataset = {
        id,
        name: entry.caseInfo?.name ?? path.basename(entry.root.rootAbs),
        path: entry.rel,
        source: geometry.source,
        geometryFidelity: geometry.fidelity,
        units: { length: 'm' },
        bounds: geometry.grid ? { min: [...geometry.grid.bounds.min], max: [...geometry.grid.bounds.max] } : { min: [...surface.bounds.min], max: [...surface.bounds.max] },
        up: await upAxis(entry, surface),
        cellCount: geometry.cellCount,
        pointCount: geometry.pointCount,
        grid: geometry.grid ? gridInfo(geometry.grid, geometry.lattice ?? null) : null,
        planeCut: cuttable(entry, geometry.source, geometry.grid !== null),
        pointLocate: locatable(entry, geometry.source),
        surface: surfaceInfo(surface),
        fields: fieldInfos(entry.series, geometry.cellCount, geometry.pointCount),
        times: timeSteps(entry.series),
        meta: {
          caseName: entry.caseInfo?.name ?? path.basename(entry.root.rootAbs),
          model: entry.caseInfo?.model ?? '',
          turbulence: entry.caseInfo?.turbulenceKind ?? '',
          cellCount: geometry.cellCount,
          rootKind: entry.root.kind,
          caseJsonc: entry.root.caseJsoncAbs ? toWorkspaceRel(config.workspaceRoot, entry.root.caseJsoncAbs) : '',
          seriesKind: entry.series.kind,
        },
        warnings,
        ...(room ? { room } : {}),
        ...openTimeOf(entry),
      }
      entry.manifest = manifest
      entry.status = 'ready'
      await blobs.writeManifest(manifest)
      entry.resolveReady(manifest)

      const initial = initialField(entry, opts)
      if (initial) {
        emit(id, 'fields', 70, `${initial.field} @ ${manifest.times[initial.timeIndex]?.label ?? initial.timeIndex}`)
        try {
          await ensureField(id, initial.field, initial.timeIndex)
        } catch (e) {
          manifest.warnings.push({ ko: `${initial.field} 값을 읽지 못했습니다: ${errorMessage(e)}`, en: `${initial.field}: ${errorMessage(e)}` })
        }
      }
      emit(id, 'ready', 100, null)
    } catch (e) {
      entry.status = 'error'
      entry.error = errorMessage(e)
      entry.rejectReady(e instanceof Error ? e : new Error(entry.error))
      emit(id, 'error', 100, entry.error)
    }
  }

  /** The time of the folder that was opened by its name, where it is one that can be drawn. */
  function openTimeOf(entry: Entry): { openTime?: number } {
    const at = entry.root.timeDir === null ? -1 : timeSteps(entry.series).findIndex((t) => t.label === entry.root.timeDir)
    return at < 0 ? {} : { openTime: at }
  }

  function initialField(entry: Entry, opts: { timeIndex?: number | 'last'; preferField?: string | null }): { field: string; timeIndex: number } | null {
    const m = entry.manifest
    if (!m || m.times.length === 0 || m.fields.length === 0) return null
    let timeIndex = m.times.length - 1
    if (typeof opts.timeIndex === 'number') timeIndex = Math.max(0, Math.min(m.times.length - 1, opts.timeIndex))
    else if (m.openTime !== undefined) timeIndex = m.openTime
    const wanted = opts.preferField ?? openingFieldOf(m)
    const has = (name: string): boolean => m.fields.some((f) => f.name === name && f.perTime.some((p) => p.timeIndex === timeIndex))
    const field = has(wanted) ? wanted : (m.fields.find((f) => f.perTime.some((p) => p.timeIndex === timeIndex))?.name ?? null)
    return field ? { field, timeIndex } : null
  }

  /** Restore an entry from the on-disk manifest when every geometry blob is still there. */
  async function restore(entry: Entry): Promise<boolean> {
    const manifest = await blobs.readManifest(entry.id)
    if (!manifest) return false
    // Notes were English alone before GUI-03: read such a result again.
    if (manifest.warnings.some((w) => typeof w === 'string')) return false
    // Nor did a room say what its patches are before GUI-23.
    const room = entry.caseInfo ? roomOf(entry.caseInfo.json) : null
    if (!manifest.room && room) return false
    // It is the case's word alone, so what was not read then comes now: the boxes of the racks (GUI-24).
    if (room) manifest.room = room
    const needed = ['surface.positions', 'surface.normals', 'surface.indices', 'surface.cellOfTri', ...(manifest.surface.pointOfVertex ? ['surface.pointOfVertex'] : []), ...(manifest.grid ? ['grid.x', 'grid.y', 'grid.z'] : [])]
    for (const key of needed) if (!(await blobs.exists(entry.id, key))) return false
    let grid: CartesianGrid | null = null
    if (entry.caseInfo?.mesh && manifest.source === 'cartesian' && !(await imageGrid(entry))) grid = buildCartesianGrid(entry.caseInfo.mesh)
    else if (manifest.grid) {
      const [x, y, z] = await Promise.all([blobs.get(entry.id, 'grid.x'), blobs.get(entry.id, 'grid.y'), blobs.get(entry.id, 'grid.z')])
      if (!x || !y || !z) return false
      const nodes = { x: Float64Array.from(f32(x)), y: Float64Array.from(f32(y)), z: Float64Array.from(f32(z)) }
      grid = { dims: [...manifest.grid.dims], nodes, bounds: { min: [...manifest.bounds.min], max: [...manifest.bounds.max] }, uniform: manifest.grid.uniform, emptyAxis: manifest.grid.emptyAxis }
    }
    entry.geometry = { source: manifest.source, fidelity: manifest.geometryFidelity, grid, cellCount: manifest.cellCount, pointCount: manifest.pointCount ?? null, cellCenters: null }
    // A manifest cached before plane cuts existed says nothing; the rule decides again.
    manifest.planeCut = cuttable(entry, manifest.source, manifest.grid !== null)
    manifest.pointLocate = locatable(entry, manifest.source)
    // Ranges are recomputed lazily; the field list follows the current scan so new time steps show up.
    manifest.fields = fieldInfos(entry.series, manifest.cellCount, manifest.pointCount ?? null)
    manifest.times = timeSteps(entry.series)
    delete manifest.openTime
    Object.assign(manifest, openTimeOf(entry))
    for (const f of manifest.fields) {
      for (const pt of f.perTime) {
        if (await blobs.exists(entry.id, pt.blob.key)) {
          const buf = await blobs.get(entry.id, pt.blob.key)
          if (buf) {
            pt.range = scalarRange(f32(buf), f.components)
            f.range = union(f.range, pt.range)
          }
        }
      }
    }
    entry.manifest = manifest
    entry.status = 'ready'
    entry.resolveReady(manifest)
    return true
  }

  /** A polyMesh with no lattice is sliced by the exact cut (SPEC-LIT §148.1); a lattice keeps its image slices. */
  function cuttable(entry: Entry, source: DatasetSource, hasGrid: boolean): boolean {
    return source === 'polymesh' && !hasGrid && entry.root.polyMeshDirAbs !== null
  }

  /** A polyMesh read from its files has its cells on the server, so a point can be located in them (docs/17 STU-13). */
  function locatable(entry: Entry, source: DatasetSource): boolean {
    return source === 'polymesh' && entry.root.polyMeshDirAbs !== null
  }

  /** The directory of a dataset's cells, refused where the server has none. */
  async function cellsOf(id: string): Promise<string> {
    const entry = entries.get(id)
    if (!entry) throw new Error(`unknown dataset ${id}`)
    const manifest = await entry.ready
    const dir = entry.root.polyMeshDirAbs
    if (!manifest.pointLocate || !dir) throw new Error(`NO_POINT_LOCATE: ${manifest.name} is not a polyMesh read from its files (${manifest.source}); the server has no cells to locate a point in`)
    return dir
  }

  async function centre(id: string, cell: number): Promise<PointLocateInfo> {
    const dir = await cellsOf(id)
    const r = Number.isInteger(cell) && cell >= 0 ? await pool.run({ op: 'centre', dir, cell }) : null
    if (!r?.center) throw new Error(`INVALID: the mesh has no cell ${cell}`)
    return { point: r.center, cell, method: 'contains', center: r.center }
  }

  async function locate(id: string, point: [number, number, number]): Promise<PointLocateInfo> {
    const dir = await cellsOf(id)
    if (!point.every(Number.isFinite)) throw new Error('INVALID: the point needs three finite coordinates')
    const p: [number, number, number] = [point[0], point[1], point[2]]
    const r = await pool.run({ op: 'locate', dir, point: p })
    return { point: p, cell: r.cell, method: r.method, center: r.center }
  }

  async function cut(id: string, plane: CutPlaneSpec): Promise<PlaneCutInfo> {
    const entry = entries.get(id)
    if (!entry) throw new Error(`unknown dataset ${id}`)
    const manifest = await entry.ready
    const dir = entry.root.polyMeshDirAbs
    if (!manifest.planeCut || !dir) throw new Error(`NO_PLANE_CUT: ${manifest.name} is not a non-lattice polyMesh (${manifest.source}${manifest.grid ? ', structured grid' : ''}); its slices are lattice images`)
    const [nx, ny, nz] = plane.normal
    const len = Math.hypot(nx, ny, nz)
    if (!(len > 0) || !Number.isFinite(len) || !plane.origin.every(Number.isFinite)) throw new Error('INVALID: the cut plane needs a finite origin and a finite, non-zero normal')
    const origin: [number, number, number] = [plane.origin[0], plane.origin[1], plane.origin[2]]
    const normal: [number, number, number] = [nx / len, ny / len, nz / len]
    const key = `cut.${createHash('sha1').update(JSON.stringify([origin, normal])).digest('hex').slice(0, 16)}`
    const known = entry.cuts.get(key)
    if (known) return known
    const task = (async (): Promise<PlaneCutInfo> => {
      const r = await pool.run({ op: 'polyCut', dir, origin, normal })
      const triangleCount = r.cells.length
      await blobs.put(id, `${key}.positions`, r.positions)
      await blobs.put(id, `${key}.cells`, r.cells)
      return {
        key,
        origin,
        normal,
        triangleCount,
        positions: { key: `${key}.positions`, dtype: 'f32', count: 3 * triangleCount, components: 3, bytes: r.positions.byteLength },
        cells: { key: `${key}.cells`, dtype: 'u32', count: triangleCount, components: 1, bytes: r.cells.byteLength },
        cellCount: r.cellCount,
        area: r.area,
        openCells: r.openCells,
      }
    })()
    entry.cuts.set(key, task)
    task.catch(() => entry.cuts.delete(key))
    return task
  }

  /**
   * The iso-surfaces of a cell field on a non-lattice polyMesh (SPEC-LIT §148.2), contoured in the
   * worker pool and stored as three blobs. A vector is contoured by its magnitude, as the lattice's
   * marching cubes does; a tensor or a point field is refused.
   */
  async function iso(id: string, spec: IsoSurfaceSpec): Promise<IsoSurfaceInfo> {
    const entry = entries.get(id)
    if (!entry) throw new Error(`unknown dataset ${id}`)
    const manifest = await entry.ready
    const dir = entry.root.polyMeshDirAbs
    if (!manifest.planeCut || !dir) throw new Error(`NO_POLY_ISO: ${manifest.name} is not a non-lattice polyMesh (${manifest.source}${manifest.grid ? ', structured grid' : ''}); its iso-surfaces are the lattice's marching cubes`)
    if (spec.values.length === 0 || !spec.values.every(Number.isFinite)) throw new Error('INVALID: an iso-surface needs one or more finite values')
    const info = manifest.fields.find((f) => f.name === spec.field)
    if (!info) throw new Error(`INVALID: no field "${spec.field}" (available: ${manifest.fields.map((f) => f.name).join(', ') || 'none'})`)
    if (info.location === 'point') throw new Error(`INVALID: ${spec.field} is a point field; iso-surfaces on a polyMesh contour cell fields`)
    if (info.components !== 1 && info.components !== 3) throw new Error(`INVALID: ${spec.field} has ${info.components} components; iso-surfaces contour a scalar or a vector's magnitude`)
    const values = [...spec.values]
    const key = `iso.${createHash('sha1').update(JSON.stringify([spec.field, spec.timeIndex, values])).digest('hex').slice(0, 16)}`
    const known = entry.isos.get(key)
    if (known) return known
    const task = (async (): Promise<IsoSurfaceInfo> => {
      const pt = await ensureField(id, spec.field, spec.timeIndex)
      const buf = await blobs.get(id, pt.blob.key)
      if (!buf) throw new Error(`${entry.rel}: the blob of "${spec.field}" at time index ${spec.timeIndex} is gone`)
      const data = f32(buf)
      const n = data.length / info.components
      const cellValues = new Float64Array(n)
      if (info.components === 1) for (let c = 0; c < n; c++) cellValues[c] = data[c]
      else for (let c = 0; c < n; c++) cellValues[c] = Math.hypot(data[3 * c], data[3 * c + 1], data[3 * c + 2])
      // A liquid is a body: closed where it meets the mesh's sides, as the block's iso-surface is in the viewer.
      const r = await pool.run({ op: 'polyIso', dir, cellValues, values, closed: spec.field.startsWith('alpha.') })
      const triangleCount = r.cells.length
      await blobs.put(id, `${key}.positions`, r.positions)
      await blobs.put(id, `${key}.normals`, r.normals)
      await blobs.put(id, `${key}.cells`, r.cells)
      return {
        key,
        field: spec.field,
        timeIndex: spec.timeIndex,
        values,
        triangleCount,
        positions: { key: `${key}.positions`, dtype: 'f32', count: 3 * triangleCount, components: 3, bytes: r.positions.byteLength },
        normals: { key: `${key}.normals`, dtype: 'f32', count: 3 * triangleCount, components: 3, bytes: r.normals.byteLength },
        cells: { key: `${key}.cells`, dtype: 'u32', count: triangleCount, components: 1, bytes: r.cells.byteLength },
        valueCounts: r.valueCounts,
        area: r.area,
        fallbackPoints: r.fallbackPoints,
        invertedTets: r.invertedTets,
      }
    })()
    entry.isos.set(key, task)
    task.catch(() => entry.isos.delete(key))
    return task
  }

  /**
   * The streamlines of a cell vector field on a non-lattice polyMesh (SPEC-LIT §148.3), traced in the
   * worker pool and stored as three blobs. A seed outside the domain is refused (its line is empty);
   * when every seed is, the request is refused `OUTSIDE`.
   */
  async function streamlines(id: string, spec: StreamlineSpec): Promise<StreamlineInfo> {
    const entry = entries.get(id)
    if (!entry) throw new Error(`unknown dataset ${id}`)
    const manifest = await entry.ready
    const dir = entry.root.polyMeshDirAbs
    if (!manifest.planeCut || !dir) throw new Error(`NO_POLY_STREAM: ${manifest.name} is not a non-lattice polyMesh (${manifest.source}${manifest.grid ? ', structured grid' : ''}); its streamlines are traced on the lattice`)
    if (spec.seeds.length === 0 || spec.seeds.length % 3 !== 0 || !spec.seeds.every(Number.isFinite)) throw new Error('INVALID: streamlines need one or more finite seed points (xyz each)')
    if (spec.maxLength !== null && !(spec.maxLength > 0)) throw new Error('INVALID: maxLength must be positive')
    const info = manifest.fields.find((f) => f.name === spec.field)
    if (!info) throw new Error(`INVALID: no field "${spec.field}" (available: ${manifest.fields.map((f) => f.name).join(', ') || 'none'})`)
    if (info.location === 'point') throw new Error(`INVALID: ${spec.field} is a point field; streamlines on a polyMesh trace cell fields`)
    if (info.components !== 3) throw new Error(`INVALID: ${spec.field} has ${info.components} components; streamlines need a vector field`)
    const seeds = [...spec.seeds]
    const key = `stream.${createHash('sha1').update(JSON.stringify([spec.field, spec.timeIndex, seeds, spec.direction, spec.maxLength])).digest('hex').slice(0, 16)}`
    const known = entry.streams.get(key)
    if (known) return known
    const task = (async (): Promise<StreamlineInfo> => {
      const pt = await ensureField(id, spec.field, spec.timeIndex)
      const buf = await blobs.get(id, pt.blob.key)
      if (!buf) throw new Error(`${entry.rel}: the blob of "${spec.field}" at time index ${spec.timeIndex} is gone`)
      const cellU = Float64Array.from(f32(buf))
      const r = await pool.run({ op: 'polyStream', dir, cellU, seeds, direction: spec.direction, maxLength: spec.maxLength })
      const lineCount = r.offsets.length - 1
      if (r.refusedSeeds.length === lineCount) throw new Error(`OUTSIDE: every seed (${lineCount}) is outside the domain of ${manifest.name}`)
      const pointCount = r.speeds.length
      await blobs.put(id, `${key}.points`, r.points)
      await blobs.put(id, `${key}.speeds`, r.speeds)
      await blobs.put(id, `${key}.offsets`, r.offsets)
      return {
        key,
        field: spec.field,
        timeIndex: spec.timeIndex,
        lineCount,
        pointCount,
        points: { key: `${key}.points`, dtype: 'f32', count: pointCount, components: 3, bytes: r.points.byteLength },
        speeds: { key: `${key}.speeds`, dtype: 'f32', count: pointCount, components: 1, bytes: r.speeds.byteLength },
        offsets: { key: `${key}.offsets`, dtype: 'u32', count: lineCount + 1, components: 1, bytes: r.offsets.byteLength },
        refusedSeeds: r.refusedSeeds,
        ends: r.ends,
        fallbackPoints: r.fallbackPoints,
        invertedTets: r.invertedTets,
      }
    })()
    entry.streams.set(key, task)
    task.catch(() => entry.streams.delete(key))
    return task
  }

  function f32(buf: Buffer): Float32Array {
    const aligned = buf.byteOffset % 4 === 0 ? buf : Buffer.from(buf)
    return new Float32Array(aligned.buffer, aligned.byteOffset, aligned.byteLength / 4)
  }

  function union(a: { min: number; max: number } | null, b: { min: number; max: number } | null): { min: number; max: number } | null {
    if (!a) return b
    if (!b) return a
    return { min: Math.min(a.min, b.min), max: Math.max(a.max, b.max) }
  }

  async function cellCentersOf(entry: Entry): Promise<Float32Array | null> {
    const g = entry.geometry
    if (!g) return null
    if (g.cellCenters) return g.cellCenters
    if (g.source === 'cartesian' && g.grid) g.cellCenters = cartesianCellCenters(g.grid)
    else {
      const buf = await blobs.get(entry.id, CELL_CENTERS_KEY)
      if (buf) g.cellCenters = f32(buf)
    }
    return g.cellCenters
  }

  // ---- public API -----------------------------------------------------------

  async function open(relPath: string, opts: { timeIndex?: number | 'last'; preferField?: string | null; region?: string | null; viaRegion?: boolean } = {}): Promise<DatasetOpenResponse> {
    const resolved = resolveInWorkspace(config.workspaceRoot, relPath, { mustExist: true })
    const { root, caseInfo } = await rootOf(resolved.abs)
    // A multi-region root is never opened as one stitched series (two meshes
    // are not two time steps): `open {region}` picks that region, and a
    // region-less open of a root (case or directory, NOT an explicit VTU/PVD
    // file) takes the first region that has something to open — the SAME
    // dataset either way (same id, same cache). The redirect happens once:
    // the region's path is already a concrete dataset.
    const regions = await discoverRegions(root, caseInfo)
    if (opts.region) {
      const chosen = regions.find((r) => r.name === opts.region)
      if (!chosen) throw new Error(`no region "${opts.region}" in ${resolved.rel}; regions: ${regions.map((r) => r.name).join(', ') || 'none'}`)
      if (!chosen.path) throw new Error(`region "${opts.region}" has nothing to open yet (no VTK/${opts.region}.vtu and no polyMesh)`)
      return open(toWorkspaceRel(config.workspaceRoot, chosen.path), { timeIndex: opts.timeIndex, preferField: opts.preferField, viaRegion: true })
    }
    const first = regions.find((r) => r.path !== null)
    if (first && first.path !== null && !opts.viaRegion && root.vtkFile === null) return open(toWorkspaceRel(config.workspaceRoot, first.path), { timeIndex: opts.timeIndex, preferField: opts.preferField, viaRegion: true })
    const series = await scanSeries(root, caseInfo?.mesh || root.polyMeshDirAbs ? await cellCountOf(root, caseInfo) : null)
    const id = await datasetFingerprint(resolved.rel, root, series)
    const existing = entries.get(id)
    if (existing) {
      if (existing.status === 'ready') return { datasetId: id, status: 'ready', manifest: existing.manifest, error: null }
      if (existing.status === 'error') return { datasetId: id, status: 'error', manifest: null, error: existing.error }
      return { datasetId: id, status: 'loading', manifest: null, error: null }
    }
    const entry = newEntry(id, resolved.rel, root, series, caseInfo)
    if (await restore(entry)) {
      const initial = initialField(entry, opts)
      if (initial) void ensureField(id, initial.field, initial.timeIndex).catch(() => {})
      return { datasetId: id, status: 'ready', manifest: entry.manifest, error: null }
    }
    emit(id, 'queued', 0, null)
    void load(entry, opts)
    return { datasetId: id, status: 'loading', manifest: null, error: null }
  }

  function get(id: string): ViewerDataset | undefined {
    return entries.get(id)?.manifest ?? undefined
  }

  async function whenReady(id: string): Promise<ViewerDataset> {
    const entry = entries.get(id)
    if (!entry) throw new Error(`unknown dataset ${id}`)
    return entry.ready
  }

  async function parseField(entry: Entry, src: FieldSource, components: number, count: number): Promise<Float32Array> {
    if (src.kind === 'foam') {
      const r = await pool.run({ op: 'foamField', path: path.join(src.dirAbs, src.file), nCells: count })
      if (r.components !== components) throw new Error(`${src.dirName}/${src.file}: has ${r.components} components, expected ${components}`)
      if (r.count !== count) throw new Error(`${src.dirName}/${src.file}: ${r.count} values for ${count} cells`)
      return r.data
    }
    const r = await pool.run(src.section === 'PointData' ? { op: 'vtuPointData', path: src.fileAbs, name: src.array } : { op: 'vtuCellData', path: src.fileAbs, name: src.array })
    if (r.components !== components) throw new Error(`${path.basename(src.fileAbs)}: ${src.array} has ${r.components} components, expected ${components}`)
    if (r.data.length !== count * components) throw new Error(`${path.basename(src.fileAbs)}: ${src.array} has ${r.data.length / r.components} values for ${count} tuples`)
    return r.data
  }

  async function ensureField(id: string, field: string, timeIndex: number): Promise<FieldTimeInfo> {
    const entry = entries.get(id)
    if (!entry) throw new Error(`unknown dataset ${id}`)
    const manifest = await entry.ready
    const info = manifest.fields.find((f) => f.name === field)
    if (!info) throw new Error(`${entry.rel}: no field "${field}" (available: ${manifest.fields.map((f) => f.name).join(', ') || 'none'})`)
    const pt = info.perTime.find((p) => p.timeIndex === timeIndex)
    if (!pt) throw new Error(`${entry.rel}: field "${field}" is not available at time index ${timeIndex}`)
    if (pt.range) return pt
    const key = `${id}/${pt.blob.key}`
    const running = inflight.get(key)
    if (running) return running
    const task = (async (): Promise<FieldTimeInfo> => {
      let buf = await blobs.get(id, pt.blob.key)
      if (!buf) {
        const src = entry.series.fields.find((f) => f.name === field)?.perTime.get(timeIndex)
        if (!src) throw new Error(`${entry.rel}: no source for "${field}" at time index ${timeIndex}`)
        const data = await parseField(entry, src, info.components, info.location === 'point' ? manifest.pointCount ?? 0 : manifest.cellCount)
        buf = await blobs.put(id, pt.blob.key, data)
      }
      pt.range = scalarRange(f32(buf), info.components)
      info.range = union(info.range, pt.range)
      await blobs.writeManifest(manifest)
      return pt
    })()
    inflight.set(key, task)
    try {
      return await task
    } finally {
      inflight.delete(key)
    }
  }

  async function blob(id: string, key: string): Promise<Buffer | null> {
    const entry = entries.get(id)
    if (!entry) return null
    await entry.ready
    const field = parseFieldBlobKey(key)
    if (field) {
      const manifest = entry.manifest!
      const info = manifest.fields.find((f) => f.name === field.name)
      if (!info || !info.perTime.some((p) => p.timeIndex === field.timeIndex)) return null
      await ensureField(id, field.name, field.timeIndex)
    }
    return blobs.get(id, key)
  }

  function timeIndexFor(manifest: ViewerDataset, time: string): number {
    if (manifest.times.length === 0) throw new Error(`${manifest.path}: no time steps`)
    if (time === 'last' || time === 'latest' || time === '') return manifest.times.length - 1
    let idx = manifest.times.findIndex((t) => t.label === time)
    if (idx < 0) {
      const v = parseTimeName(time)
      if (v !== null) idx = manifest.times.findIndex((t) => t.value === v)
    }
    if (idx < 0) throw new Error(`${manifest.path}: no time "${time}" (available: ${manifest.times.map((t) => t.label).join(', ')})`)
    return idx
  }

  async function fieldStats(relRoot: string, time: string, field: string, component: FieldComponent = 'magnitude', region: { min: [number, number, number]; max: [number, number, number] } | null = null): Promise<FieldStats> {
    const opened = await open(relRoot)
    if (opened.status === 'error') throw new Error(opened.error ?? 'dataset failed to load')
    const manifest = await whenReady(opened.datasetId)
    const entry = entries.get(opened.datasetId)!
    const timeIndex = timeIndexFor(manifest, time)
    const pt = await ensureField(opened.datasetId, field, timeIndex)
    const info = manifest.fields.find((f) => f.name === field)!
    if (region && info.location === 'point') throw new Error(`${relRoot}: region statistics need a cell field ("${field}" lives on the mesh points)`)
    const buf = await blobs.get(opened.datasetId, pt.blob.key)
    if (!buf) throw new Error(`${relRoot}: blob ${pt.blob.key} vanished`)
    const cellCenters = region ? await cellCentersOf(entry) : null
    if (region && !cellCenters) throw new Error(`${relRoot}: no cell centres for a region query`)
    return computeFieldStats({ field, time: manifest.times[timeIndex].label, data: f32(buf), components: info.components, component: component as StatComponent, cellCenters, region })
  }

  /** A result root with its case. The mesh of a mesh.kind "polymesh" case is the one it names: its results carry none (SPEC-LIT §158.10). */
  async function rootOf(abs: string): Promise<{ root: ResultRoot; caseInfo: CaseJsoncInfo | null }> {
    const root = await resolveResultRoot(abs)
    if (!root.caseJsoncAbs) return { root, caseInfo: null }
    const caseRel = toWorkspaceRel(config.workspaceRoot, root.caseJsoncAbs)
    const caseInfo = await readCaseJsonc(root.caseJsoncAbs, caseRel)
    const meshPath = root.polyMeshDirAbs ? null : polymeshPathOf(caseInfo.json)
    const found = meshPath === null ? null : await findCasePolyMesh(meshPath, caseRel, config.workspaceRoot).catch(() => null)
    // ofgpu-datacentre writes the mesh of its run beside the fields; the block in the case may have been changed since.
    if (root.polyMeshDirAbs && roomOf(caseInfo.json)) return { root, caseInfo: { ...caseInfo, mesh: null } }
    return { root: found?.abs ? { ...root, polyMeshDirAbs: found.abs, hasPolyMesh: true } : root, caseInfo }
  }

  async function cellCountOf(root: ResultRoot, caseInfo: CaseJsoncInfo | null): Promise<number | null> {
    if (caseInfo?.mesh && !root.vtk.some((v) => v.kind === 'vti')) return caseInfo.mesh.cells[0] * caseInfo.mesh.cells[1] * caseInfo.mesh.cells[2]
    if (root.polyMeshDirAbs) {
      const note = await readOwnerHeaderNote(root.polyMeshDirAbs).catch(() => ({}) as Record<string, number>)
      if (Number.isFinite(note.nCells)) return note.nCells
    }
    let vtuAbs = root.vtk.find((v) => v.kind === 'vtu' || v.kind === 'vti')?.abs ?? null
    const pvd = root.vtk.find((v) => v.kind === 'pvd')
    if (!vtuAbs && pvd) {
      const first = (await readPvd(pvd.abs).catch(() => []))[0]
      if (first) vtuAbs = path.resolve(path.dirname(pvd.abs), first.file)
    }
    if (!vtuAbs) return null
    try {
      return (await readVtuInfo(vtuAbs)).nCells
    } catch {
      return null
    }
  }

  async function discover(relRoot: string): Promise<ResultsResponse> {
    const resolved = resolveInWorkspace(config.workspaceRoot, relRoot, { mustExist: true })
    const { root, caseInfo } = await rootOf(resolved.abs)
    const { times: mine, leftOut, oldFiles } = await listResultTimes(root.rootAbs, root.timeDir)
    const cellCount = await cellCountOf(root, caseInfo)
    const { times: dirs, other } = await timesOnMesh(mine, caseInfo?.mesh || root.polyMeshDirAbs ? cellCount : null)
    // Paths come back ABSOLUTE from the discovery; a response speaks
    // workspace-relative everywhere.
    const toRel = (p: string | null): string | null => (p !== null ? toWorkspaceRel(config.workspaceRoot, p) : null)
    const regions: RegionEntry[] = (await discoverRegions(root, caseInfo)).map((r) => ({ ...r, path: toRel(r.path), meshPath: toRel(r.meshPath), polyMeshDir: toRel(r.polyMeshDir), resultPath: toRel(r.resultPath) }))
    return {
      root: toWorkspaceRel(config.workspaceRoot, root.rootAbs),
      caseJsonc: root.caseJsoncAbs ? toWorkspaceRel(config.workspaceRoot, root.caseJsoncAbs) : null,
      hasPolyMesh: root.hasPolyMesh,
      hasVtu: root.vtk.some((v) => v.kind !== 'vtp'),
      times: dirs.map((d, i) => ({ label: d.name, value: d.value ?? i, fields: d.fields })),
      leftOut: [...[...leftOut, ...other].map((d) => d.name), ...oldFiles],
      vtk: root.vtk.map((v) => ({ path: toWorkspaceRel(config.workspaceRoot, v.abs), kind: v.kind })),
      cellCount,
      regions,
    }
  }

  return {
    open,
    get,
    blob,
    ensureField,
    fieldStats,
    discover,
    cut,
    iso,
    streamlines,
    locate,
    centre,
    whenReady,
    onProgress(handler) {
      handlers.add(handler)
      return () => {
        handlers.delete(handler)
      }
    },
    evict(id) {
      entries.delete(id)
      blobs.evict(id)
    },
    cacheBytes() {
      return blobs.bytes()
    },
    async close() {
      await pool.close()
    },
  }
}
