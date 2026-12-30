// The viewer's brain: executes ViewerCommands against the model, drives the
// compute service and, when a SceneView is attached, the renderer. Commands
// are validated with the shared schema, serialised, and never throw.
import {
  DEFAULT_VIEWER_STATE,
  ViewerCommandSchema,
  defaultVisiblePatches,
  hiddenPatches,
  visibleBounds,
  type CameraPreset,
  type CutPlaneSpec,
  type FieldComponent,
  type FieldInfo,
  type GeometryBounds,
  type IsoSurfaceInfo,
  type ViewerNote,
  type StreamlineInfo,
  type PlaneCutInfo,
  type PointLocateInfo,
  type ViewerCommand,
  type ViewerErrorCode,
  type ViewerResult,
  type ViewerState,
} from '@cfd/shared'
import { openingFieldOf, type CaseRoom } from '@cfd/shared'
import { DatasetLoader, LoadError, scopedKey, type LoadedDataset, type LoaderOptions } from '../data/DatasetLoader'
import type { DatasetTransport } from '../data/transport'
import { colormapTable, effectiveRange, type ColorTable } from '../gpu/colormaps'
import type { BlobProvider, Compute } from '../worker/Compute'
import type { ComputeRequest, ComputeResult, FieldRef } from '../worker/protocol'
import { minPositive, scalarOf, scalarRange, type MapperSpec, type ScalarTransform } from '../worker/sampling'
import { lineSeeds, planeSeeds } from '../worker/streamlines'
import { PRESET_IDS } from '../ui/representation'
import { AXIS_INDEX, DEFAULT_DISPLAY, summarize, type CameraPose, type ClipBox, type DisplaySettings, type FieldSelection, type LayerEntry, type LayerSpec, type SlicePosition, type ViewerTool } from './model'
import type { LegendSpec, SceneView, SurfaceColoring } from './SceneView'

export interface ControllerOptions {
  transport: DatasetTransport
  createCompute: (provider: BlobProvider) => Compute
  /** Wait for a canvas before running commands (browser). Off for headless tests. */
  requireMount?: boolean
  mountTimeoutMs?: number
  loader?: LoaderOptions
}

export class ViewerError extends Error {
  constructor(
    readonly code: ViewerErrorCode,
    message: string,
  ) {
    super(message)
  }
}

/** The 3-D canvas rect in CSS pixels, window coordinates. */
export interface ViewportRect {
  left: number
  top: number
  width: number
  height: number
}

export interface ProbeHit {
  cell: number
  /** The coloured field's value in that cell (its selected component), or null when no field is coloured / cached. */
  value: number | null
  field: string | null
  /** Cell centre when known; see centerFor(). */
  center: [number, number, number] | null
  /**
   * How a world point found the cell, when the server located it (docs/17 STU-13): 'contains' when the
   * cell holds the point, 'nearest-centre' when no cell does and the nearest centre of a warped or
   * non-convex cell whose box holds it answers. Absent for a pixel pick or a lattice lookup.
   */
  located?: 'contains' | 'nearest-centre'
}

export type ProbeOutcome =
  | { ok: true; hit: ProbeHit }
  | { ok: false; code: 'NO_VIEWER' | 'NO_DATASET' | 'NO_STRUCTURED_GRID' | 'MISS' | 'LOCATE_FAILED'; message: string }

const noteText = (notes: readonly ViewerNote[], locale: 'ko' | 'en'): string | null => (notes.length ? notes.map((n) => n[locale]).join(locale === 'ko' ? ' ' : '; ') : null)

type Listener = (state: ViewerState) => void

const DEFAULT_CAMERA: CameraPose = { position: [10, 10, 10], target: [0, 0, 0], projection: 'perspective' }

export class ViewerController {
  readonly loader: DatasetLoader
  dataset: LoadedDataset | null = null
  field: FieldSelection | null = null
  display: DisplaySettings = { ...DEFAULT_DISPLAY }
  readonly layers = new Map<string, LayerEntry>()
  timeIndex = 0
  clip: ClipBox | null = null
  tool: ViewerTool = 'rotate'
  /** Mapping of the coloured field for the current time (transformed space). */
  mapper: MapperSpec | null = null
  /** Display range of the coloured field in data units. */
  displayRange: [number, number] | null = null
  private coloring: SurfaceColoring | null = null
  private computeImpl: Compute | null = null
  private view: SceneView | null = null
  private camera: CameraPose = { ...DEFAULT_CAMERA }
  private pendingCamera: Parameters<SceneView['setCamera']>[0] | null = null
  private cameraUnsub: (() => void) | null = null
  private loading = false
  private message: string | null = null
  /** What the message says when it is notes: both languages, for the screen. */
  private notes: ViewerNote[] = []
  /** The representation there was before a room set its own for itself (openRoom); null when none did. */
  private beforeRoom: DisplaySettings['representation'] | null = null
  private queue: Promise<unknown> = Promise.resolve()
  private readonly listeners = new Set<Listener>()
  private readonly mountWaiters: ((mounted: boolean) => void)[] = []
  private readonly observedRanges = new Map<string, [number, number]>()
  private readonly speedRanges = new Map<string, [number, number]>()
  /** Plane cuts the server already made for the loaded dataset, by plane (a non-lattice polyMesh). */
  private readonly cuts = new Map<string, PlaneCutInfo>()
  /** Iso-surfaces the server already contoured for the loaded dataset, by field, time and values (a non-lattice polyMesh). */
  private readonly isos = new Map<string, IsoSurfaceInfo>()
  /** Streamlines the server already traced for the loaded dataset, by request (a non-lattice polyMesh). */
  private readonly streams = new Map<string, StreamlineInfo>()
  private layerSeq = 0
  private overlayLines: () => string[] = () => []
  private readonly requireMount: boolean
  private readonly mountTimeoutMs: number

  constructor(private readonly opts: ControllerOptions) {
    this.loader = new DatasetLoader(opts.transport, opts.loader)
    this.requireMount = opts.requireMount ?? true
    this.mountTimeoutMs = opts.mountTimeoutMs ?? 5000
  }

  // ---- public surface -----------------------------------------------------

  execute(raw: unknown): Promise<ViewerResult> {
    return this.enqueue(() => this.runCommand(raw))
  }

  /** Serialise work behind every queued command (UI edits share the queue with AI commands). */
  private enqueue<T>(task: () => Promise<T>): Promise<T> {
    const p = this.queue.then(task, task)
    this.queue = p.catch(() => undefined)
    return p
  }

  getState(): ViewerState {
    return this.snapshot()
  }

  /** The message in the screen's language; state.message is its English form, which the agent reads. */
  messageIn(locale: 'ko' | 'en'): string | null {
    return this.message !== null && this.message === noteText(this.notes, 'en') ? noteText(this.notes, locale) : this.message
  }

  subscribe(listener: Listener): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  isMounted(): boolean {
    return this.view !== null
  }

  getView(): SceneView | null {
    return this.view
  }

  setOverlayTextProvider(provider: () => string[]): void {
    this.overlayLines = provider
  }

  setTool(tool: ViewerTool): void {
    this.tool = tool
    this.view?.setTool(tool)
    this.notify()
  }

  setInterpolate(on: boolean): void {
    this.display.interpolate = on
    void this.enqueue(() => this.recomputeImageLayers()).then(() => this.notify())
  }

  /** Cell index under a canvas point and the coloured field's value there. */
  pick(clientX: number, clientY: number): { cell: number; value: number | null } | null {
    if (!this.view || !this.dataset) return null
    const cell = this.view.pick(clientX, clientY)
    if (cell < 0) return null
    return { cell, value: this.valueAt(cell) }
  }

  /** The canvas rect in CSS pixels (window coordinates), or null with no canvas mounted. */
  viewport(): ViewportRect | null {
    return this.view ? this.view.viewport() : null
  }

  /** Cell under a window pixel and the coloured field's value there. */
  probePixel(clientX: number, clientY: number): ProbeOutcome {
    if (!this.view) return { ok: false, code: 'NO_VIEWER', message: 'no viewer canvas is mounted' }
    if (!this.dataset) return { ok: false, code: 'NO_DATASET', message: 'no result is loaded in the viewer' }
    const cell = this.view.pick(clientX, clientY)
    if (cell < 0) return { ok: false, code: 'MISS', message: 'no cell under that point' }
    return { ok: true, hit: { cell, value: this.valueAt(cell), field: this.field?.name ?? null, center: this.centerFor(cell, null) } }
  }

  /** The centre of a picked cell that the viewer itself does not know: the server's, where it has the cells (GUI-14); else null. */
  async centreOfPicked(cell: number): Promise<[number, number, number] | null> {
    const ds = this.dataset
    if (!ds) return null
    const centre = await this.loader.centre(ds.manifest, cell).catch(() => null)
    return this.dataset === ds ? centre : null
  }

  /** Cell containing a world point (structured grids only) and the coloured field's value there. */
  probePoint(point: [number, number, number]): ProbeOutcome {
    if (!this.dataset) return { ok: false, code: 'NO_DATASET', message: 'no result is loaded in the viewer' }
    const g = this.dataset.grid
    if (!g) {
      return {
        ok: false,
        code: 'NO_STRUCTURED_GRID',
        message: `${this.dataset.manifest.name} has no structured grid (${this.dataset.manifest.source}); a world point cannot be located - probe by fx,fy, x,y or at:"center"`,
      }
    }
    const i = g.locateAxis(0, point[0])
    const j = g.locateAxis(1, point[1])
    const k = g.locateAxis(2, point[2])
    if (i < 0 || j < 0 || k < 0) return { ok: false, code: 'MISS', message: 'the point lies outside the domain' }
    const cell = g.cellIndex(i, j, k)
    if (cell < 0) return { ok: false, code: 'MISS', message: 'the point lies inside a body (no cell there)' }
    return { ok: true, hit: { cell, value: this.valueAt(cell), field: this.field?.name ?? null, center: this.centerFor(cell, [i, j, k]) } }
  }

  /**
   * Cell containing a world point on any dataset: the structured grid when there is one (probePoint),
   * else the server's cells when it can locate in them (a polyMesh, docs/17 STU-13). A hit there says
   * how it was found (`located`); a point in no cell is a MISS.
   */
  async locatePoint(point: [number, number, number]): Promise<ProbeOutcome> {
    const ds = this.dataset
    if (!ds || ds.grid || !this.loader.canLocate(ds.manifest)) return this.probePoint(point)
    let info: PointLocateInfo
    try {
      info = await this.loader.locate(ds.manifest, point)
    } catch (err) {
      return { ok: false, code: 'LOCATE_FAILED', message: err instanceof Error ? err.message : String(err) }
    }
    if (this.dataset !== ds) return { ok: false, code: 'NO_DATASET', message: 'the result in the viewer changed while the point was being located' }
    if (info.cell === null) return { ok: false, code: 'MISS', message: 'the point lies in no cell of the mesh (outside it, or in a hole)' }
    const located = info.method === 'nearest-centre' ? 'nearest-centre' : 'contains'
    return { ok: true, hit: { cell: info.cell, value: this.valueAt(info.cell), field: this.field?.name ?? null, center: info.center, located } }
  }

  /** Attach the renderer; rebuilds everything the model already holds. */
  attachView(view: SceneView): void {
    this.detachView()
    this.view = view
    this.cameraUnsub = view.onCameraChange((pose) => {
      this.camera = pose
      this.notify()
    })
    view.setQuality(this.display.quality)
    view.setTool(this.tool)
    view.setColorTable(colormapTable(this.display.colormap))
    if (this.dataset) {
      view.setDataset(this.dataset, this.defaultPatches())
      view.setDisplay(this.display, this.dataset.manifest)
      view.setColoredField(this.field?.name ?? null, this.displayRange)
      view.setSurfaceColoring(this.coloring)
      for (const entry of this.layers.values()) view.upsertLayer(entry, this.layerContext(entry.spec))
      view.setClipBox(this.clip)
      view.setCamera(this.pendingCamera ?? { preset: 'fit', position: null, target: null, projection: this.camera.projection, fitBounds: this.fitBounds() })
      this.pendingCamera = null
    }
    this.camera = view.getCamera()
    for (const w of this.mountWaiters.splice(0)) w(true)
    this.notify()
  }

  detachView(): void {
    if (!this.view) return
    this.cameraUnsub?.()
    this.cameraUnsub = null
    this.view.dispose()
    this.view = null
    this.notify()
  }

  dispose(): void {
    this.detachView()
    this.computeImpl?.dispose()
    this.computeImpl = null
    for (const w of this.mountWaiters.splice(0)) w(false)
  }

  // ---- command dispatch ---------------------------------------------------

  private async runCommand(raw: unknown): Promise<ViewerResult> {
    const parsed = ViewerCommandSchema.safeParse(raw)
    if (!parsed.success) return this.fail('INVALID', zodMessage(parsed.error))
    const cmd = parsed.data
    if (cmd.type === 'getState') return this.ok()
    if (this.requireMount && !this.view && !(await this.waitForMount())) return this.fail('NO_VIEWER', 'no viewer canvas is mounted')
    try {
      await this.dispatch(cmd)
      return this.ok()
    } catch (err) {
      if (err instanceof ViewerError) return this.fail(err.code, err.message)
      if (err instanceof LoadError) return this.fail('LOAD_FAILED', err.message)
      return this.fail('INTERNAL', err instanceof Error ? err.message : String(err))
    }
  }

  private waitForMount(): Promise<boolean> {
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        const i = this.mountWaiters.indexOf(done)
        if (i >= 0) this.mountWaiters.splice(i, 1)
        resolve(false)
      }, this.mountTimeoutMs)
      const done = (mounted: boolean) => {
        clearTimeout(timer)
        resolve(mounted)
      }
      this.mountWaiters.push(done)
    })
  }

  private async dispatch(cmd: ViewerCommand): Promise<void> {
    switch (cmd.type) {
      case 'load':
        return this.load(cmd)
      case 'setField':
        return this.setField(cmd)
      case 'setRepresentation':
        return this.setRepresentation(cmd)
      case 'addSlice':
        return this.addSlice(cmd)
      case 'addPlane':
        return this.addPlane(cmd)
      case 'addIsoSurface':
        return this.addIso(cmd)
      case 'addPlate':
        return this.addPlate(cmd)
      case 'addStreamlines':
        return this.addStreamlines(cmd)
      case 'addGlyphs':
        return this.addGlyphs(cmd)
      case 'remove':
        return this.removeLayer(cmd.id)
      case 'clear':
        return this.clearLayers()
      case 'setClipBox':
        return this.setClipBox(cmd)
      case 'setTime':
        return this.setTime(cmd.index)
      case 'setCamera':
        return this.setCamera(cmd)
      case 'setQuality':
        this.display.quality = cmd.level
        this.view?.setQuality(cmd.level)
        return
      case 'screenshot':
        return this.screenshot(cmd)
      case 'getState':
        return
    }
  }

  // ---- load ---------------------------------------------------------------

  private async load(cmd: Extract<ViewerCommand, { type: 'load' }>): Promise<void> {
    this.setLoading(true, 'loading')
    try {
      const ds = await this.loader.open(cmd.path, cmd.timeIndex ?? null, (m) => this.setLoading(true, m))
      const previous = this.dataset
      if (previous && previous.manifest.id !== ds.manifest.id) {
        await this.compute().evict(`${previous.manifest.id}/`)
        this.loader.forget(previous.manifest.id)
      }
      this.dataset = ds
      this.layers.clear()
      this.clip = null
      this.coloring = null
      this.mapper = null
      this.displayRange = null
      if (this.beforeRoom) this.display.representation = this.beforeRoom
      this.beforeRoom = null
      this.observedRanges.clear()
      this.speedRanges.clear()
      this.cuts.clear()
      this.isos.clear()
      this.streams.clear()
      // A time folder opened by its name shows that time; 'last' is what every opener says that has no wish of its own.
      this.timeIndex = this.resolveTime(typeof cmd.timeIndex === 'number' ? cmd.timeIndex : (ds.manifest.openTime ?? 'last'))
      this.display.patches = this.defaultPatches()
      const wanted = cmd.field ?? openingFieldOf(ds.manifest)
      const info = this.findField(wanted) ?? ds.manifest.fields[0] ?? null
      this.field = info ? selectionFor(info) : null
      const fallbackNote =
        cmd.field && !this.findField(cmd.field)
          ? { ko: `"${cmd.field}" 값이 이 결과에 없어 ${info ? `${info.name} 값` : '모양만'} 보여 줍니다. 있는 값: ${this.fieldNames()}`, en: `field "${cmd.field}" not found; showing ${info?.name ?? 'geometry only'}. Available: ${this.fieldNames()}` }
          : null
      if (this.view) {
        this.view.clearLayers()
        this.view.setDataset(ds, this.display.patches)
        this.view.setDisplay(this.display, ds.manifest)
        this.view.setClipBox(null)
      }
      await this.refreshColoring()
      if (ds.manifest.room?.boxes.length) await this.upsertLayer({ id: 'racks', type: 'racks', racks: ds.manifest.room.boxes })
      if (cmd.field == null && ds.manifest.room && info) await this.openRoom(ds.manifest.room)
      this.prefetchNeighbours()
      this.applyCamera({ preset: 'fit', position: null, target: null, projection: null })
      // With nothing to show at all the result's own words are the reason, and "not there" says no more.
      const own = ds.manifest.warnings
      this.notes = fallbackNote && !(own.length && !ds.manifest.fields.length) ? [...own, fallbackNote] : own
      this.message = noteText(this.notes, 'en')
    } finally {
      this.setLoading(false, null)
    }
  }

  /** How a data-centre room opens when no field is asked for: the toolbar's "slice", at the height of the racks' inlets. */
  private async openRoom(room: CaseRoom): Promise<void> {
    this.beforeRoom = this.display.representation
    await this.setRepresentation({ type: 'setRepresentation', mode: 'outline' })
    await this.addSlice({ type: 'addSlice', id: PRESET_IDS.slice, ...room.cut })
  }

  private resolveTime(index: number | 'last'): number {
    const n = this.dataset?.manifest.times.length ?? 0
    if (n === 0) return 0
    if (index === 'last') return n - 1
    if (index < 0 || index >= n) throw new ViewerError('INVALID', `time index ${index} out of range 0..${n - 1}`)
    return index
  }

  private defaultPatches(): string[] | 'all' {
    const ds = this.dataset
    if (!ds) return 'all'
    return defaultVisiblePatches(ds.manifest, ds.surface.positions, ds.surface.indices)
  }

  /** Bounds of the patches currently shown, for camera fits (null without a dataset). */
  fitBounds(): GeometryBounds | null {
    const ds = this.dataset
    if (!ds) return null
    return visibleBounds(ds.manifest, ds.surface.positions, ds.surface.indices, this.display.patches)
  }

  // ---- field / colouring --------------------------------------------------

  private async setField(cmd: Extract<ViewerCommand, { type: 'setField' }>): Promise<void> {
    const ds = this.requireDataset()
    const info = this.requireField(cmd.field)
    const sel = this.field && this.field.name === info.name ? this.field : selectionFor(info)
    if (info.components === 3) sel.component = cmd.component ?? sel.component ?? 'magnitude'
    else sel.component = null
    if (Array.isArray(cmd.range)) {
      if (!(cmd.range[1] > cmd.range[0])) throw new ViewerError('INVALID', 'range max must be greater than min')
      sel.rangeMode = 'locked'
      sel.lockedRange = [cmd.range[0], cmd.range[1]]
    } else if (cmd.range === 'auto' || cmd.range === 'global') {
      sel.rangeMode = cmd.range
      sel.lockedRange = null
    }
    if (cmd.log != null) sel.log = cmd.log
    this.field = sel
    if (cmd.colormap) this.setColormap(cmd.colormap)
    void ds
    await this.refreshColoring()
  }

  setColormap(name: DisplaySettings['colormap']): void {
    this.display.colormap = name
    this.view?.setColorTable(colormapTable(name))
  }

  /** Recompute the surface colouring and image layers for the current field / time. */
  async refreshColoring(): Promise<void> {
    const ds = this.dataset
    if (!ds || !this.field || !this.fieldRef(this.field.name)) {
      this.coloring = null
      this.mapper = null
      this.displayRange = null
      this.view?.setSurfaceColoring(null)
      this.view?.setColoredField(null, null)
      this.notify()
      return
    }
    const sel = this.field
    const raw = await this.fieldData(sel.name, this.timeIndex)
    const cell = scalarOf(raw, sel.components, sel.component)
    const dataRange = scalarRange(cell)
    const obsKey = `${sel.name}:${sel.component ?? ''}`
    const prev = this.observedRanges.get(obsKey)
    this.observedRanges.set(obsKey, prev ? [Math.min(prev[0], dataRange[0]), Math.max(prev[1], dataRange[1])] : dataRange)
    const range = this.rangeFor(sel, dataRange)
    const eff = effectiveRange(this.display.colormap, range)
    const transform: ScalarTransform = sel.log ? { kind: 'log10', floor: minPositive(cell) } : { kind: 'linear' }
    const [min, max] = mapperBounds(eff, transform)
    this.mapper = { lut: colormapTable(this.display.colormap), min, max, transform }
    this.displayRange = eff
    const ref = this.fieldRef(sel.name)!
    const res = await this.compute().run({
      op: 'surfaceScalars',
      cellOfTri: scopedKey(ds.manifest.id, ds.manifest.surface.cellOfTri.key),
      indices: scopedKey(ds.manifest.id, ds.manifest.surface.indices.key),
      vertexCount: ds.manifest.surface.vertexCount,
      field: ref,
      transform,
    })
    this.coloring = { scalars: res.scalars, min, max }
    this.view?.setColoredField(sel.name, eff)
    this.view?.setSurfaceColoring(this.coloring)
    await this.recomputeImageLayers()
    this.notify()
  }

  private rangeFor(sel: FieldSelection, dataRange: [number, number]): [number, number] {
    if (sel.rangeMode === 'locked' && sel.lockedRange) return sel.lockedRange
    if (sel.rangeMode === 'global') {
      const info = this.findField(sel.name)
      if (info?.range && (sel.component === null || sel.component === 'magnitude')) return [info.range.min, info.range.max]
      return this.observedRanges.get(`${sel.name}:${sel.component ?? ''}`) ?? dataRange
    }
    return dataRange
  }

  private async recomputeImageLayers(): Promise<void> {
    for (const entry of this.layers.values()) {
      if (entry.spec.type === 'slice' || entry.spec.type === 'plane') await this.computeLayer(entry)
    }
  }

  // ---- representation -----------------------------------------------------

  private async setRepresentation(cmd: Extract<ViewerCommand, { type: 'setRepresentation' }>): Promise<void> {
    const ds = this.requireDataset()
    this.display.representation = cmd.mode
    if (cmd.opacity != null) this.display.opacity = Math.min(1, Math.max(0, cmd.opacity))
    if (cmd.patches != null) {
      if (Array.isArray(cmd.patches)) {
        const known = new Set(ds.manifest.surface.patches.map((p) => p.name))
        const bad = cmd.patches.filter((p) => !known.has(p))
        if (bad.length) throw new ViewerError('INVALID', `unknown patches: ${bad.join(', ')}. Available: ${[...known].join(', ')}`)
      }
      this.display.patches = cmd.patches
    }
    if (cmd.shading != null) this.display.shading = cmd.shading
    this.view?.setDisplay(this.display, ds.manifest)
  }

  /** UI helper: same as setRepresentation but for one setting at a time (queued behind commands). */
  updateDisplay(patch: Partial<DisplaySettings>): Promise<void> {
    return this.enqueue(async () => {
      Object.assign(this.display, patch)
      if (patch.colormap) this.setColormap(patch.colormap)
      this.view?.setDisplay(this.display, this.dataset?.manifest ?? null)
      if (patch.quality) this.view?.setQuality(patch.quality)
      if (patch.colormap) await this.refreshColoring()
      this.notify()
    })
  }

  // ---- layers -------------------------------------------------------------

  private async addSlice(cmd: Extract<ViewerCommand, { type: 'addSlice' }>): Promise<void> {
    this.requireSliceable()
    const position = this.resolvePosition(cmd.axis, cmd.position)
    await this.upsertLayer({ id: this.layerId(cmd.id ?? null, 'slice'), type: 'slice', axis: cmd.axis, position })
  }

  private async addPlane(cmd: Extract<ViewerCommand, { type: 'addPlane' }>): Promise<void> {
    this.requireSliceable()
    if (Math.hypot(...cmd.normal) === 0) throw new ViewerError('INVALID', 'plane normal must be non-zero')
    await this.upsertLayer({ id: this.layerId(cmd.id ?? null, 'plane'), type: 'plane', origin: cmd.origin, normal: cmd.normal })
  }

  private async addIso(cmd: Extract<ViewerCommand, { type: 'addIsoSurface' }>): Promise<void> {
    // A polyMesh with no lattice is contoured on the server (SPEC-LIT §148.2).
    if (this.isServerIso()) {
      const info = this.requireField(cmd.field)
      await this.upsertLayer({ id: this.layerId(cmd.id ?? null, 'iso'), type: 'iso', field: info.name, values: cmd.values, opacity: cmd.opacity ?? 1, color: cmd.color ?? null, label: cmd.label ?? null })
      return
    }
    const ds = this.requireGrid()
    if (ds.manifest.grid?.emptyAxis) throw new ViewerError('NO_STRUCTURED_GRID', 'ISO_2D: iso-surfaces are disabled for 2-D cases; use a slice instead')
    // Marching cubes walks the lattice by site and reads the field by the same
    // number. On a cut-cell grid those differ, so it would contour the wrong
    // cells rather than nothing. Slices, streamlines and glyphs all go through
    // the grid's own index and are fine.
    if (ds.manifest.grid?.index) throw new ViewerError('NO_STRUCTURED_GRID', 'ISO_CUTCELL: iso-surfaces are not available on a cut-cell mesh yet; slices, streamlines and glyphs are')
    const info = this.requireField(cmd.field)
    await this.upsertLayer({ id: this.layerId(cmd.id ?? null, 'iso'), type: 'iso', field: info.name, values: cmd.values, opacity: cmd.opacity ?? 1, color: cmd.color ?? null, label: cmd.label ?? null })
  }

  /** The part of every cell that is inside the tank, of a result that states one (ofgpu-ultrafast). */
  private tankShare(): FieldRef | null {
    return this.dataset?.manifest.fields.some((f) => f.name === 'open' && f.components === 1) ? this.fieldRef('open') : null
  }

  private async addPlate(cmd: Extract<ViewerCommand, { type: 'addPlate' }>): Promise<void> {
    const nodes = this.requireGrid().grid!.nodes[AXIS_INDEX[cmd.axis]]
    const position = nodes.reduce((best, v) => (Math.abs(v - cmd.position) < Math.abs(best - cmd.position) ? v : best), nodes[0])
    await this.upsertLayer({ id: this.layerId(cmd.id ?? null, 'plate'), type: 'plate', axis: cmd.axis, position, min: cmd.min ?? null, max: cmd.max ?? null, holes: cmd.holes ?? [], label: cmd.label ?? null })
  }

  private async addStreamlines(cmd: Extract<ViewerCommand, { type: 'addStreamlines' }>): Promise<void> {
    // A polyMesh with no lattice is traced on the server (SPEC-LIT §148.3).
    if (!this.isServerStream()) this.requireGrid()
    const info = this.requireVector(cmd.field ?? 'U')
    const seed = 'line' in cmd.seed ? { line: cmd.seed.line, count: cmd.seed.count } : { plane: cmd.seed.plane, position: this.resolvePosition(cmd.seed.plane, cmd.seed.position), grid: cmd.seed.grid }
    await this.upsertLayer({
      id: this.layerId(cmd.id ?? null, 'streamlines'),
      type: 'streamlines',
      field: info.name,
      seed,
      style: cmd.style ?? 'line',
      maxLength: cmd.maxLength ?? null,
      direction: cmd.direction ?? 'both',
    })
  }

  private async addGlyphs(cmd: Extract<ViewerCommand, { type: 'addGlyphs' }>): Promise<void> {
    this.requireGrid()
    const info = this.requireVector(cmd.field ?? 'U')
    if (cmd.onSlice != null) {
      const target = this.layers.get(cmd.onSlice)
      if (!target || target.spec.type !== 'slice') throw new ViewerError('NO_SUCH_LAYER', `no slice layer "${cmd.onSlice}". Layers: ${[...this.layers.keys()].join(', ') || 'none'}`)
    }
    await this.upsertLayer({ id: this.layerId(cmd.id ?? null, 'glyphs'), type: 'glyphs', field: info.name, stride: Math.max(1, cmd.stride ?? 2), scale: cmd.scale ?? 1, onSlice: cmd.onSlice ?? null })
  }

  private layerId(requested: string | null, type: string): string {
    if (requested) return requested
    for (;;) {
      const id = `${type}-${++this.layerSeq}`
      if (!this.layers.has(id)) return id
    }
  }

  private async upsertLayer(spec: LayerSpec): Promise<void> {
    const entry: LayerEntry = { spec, result: null, visible: true, summary: summarize(spec, null) }
    await this.computeLayer(entry)
    this.layers.set(spec.id, entry)
    this.notify()
  }

  private async computeLayer(entry: LayerEntry): Promise<void> {
    const spec = entry.spec
    // Boxes of the case, the same at every time: there is nothing to compute.
    if (spec.type === 'racks') return this.view?.upsertLayer(entry, this.layerContext(spec))
    const req =
      this.isCutMesh() && (spec.type === 'slice' || spec.type === 'plane')
        ? await this.cutRequest(spec)
        : this.isServerIso() && spec.type === 'iso'
          ? await this.isoRequest(spec)
          : this.isServerStream() && spec.type === 'streamlines'
            ? await this.streamRequest(spec)
            : this.layerRequest(spec)
    if (!req) {
      entry.result = null
      return
    }
    const result = await this.compute().run(req)
    if (result.op === 'plane' && result.width === 0) throw new ViewerError('INVALID', 'the plane does not intersect the domain')
    if (spec.type === 'plate' && result.op === 'iso' && result.triangleCount === 0) throw new ViewerError('INVALID', 'no part of the plate is inside the tank')
    if (result.op === 'cut' && result.triangleCount === 0) throw new ViewerError('INVALID', 'the plane does not intersect the domain (a plane on a domain wall must face away from the domain)')
    entry.result = result
    entry.summary = summarize(entry.spec, result)
    this.view?.upsertLayer(entry, this.layerContext(entry.spec))
  }

  /** A dataset with no lattice whose slices and planes are the server's exact cuts (SPEC-LIT §148.1). */
  private isCutMesh(): boolean {
    const ds = this.dataset
    return !!ds && !ds.grid && this.loader.canCut(ds.manifest)
  }

  /** A dataset with no lattice whose iso-surfaces the server contours (SPEC-LIT §148.2). */
  private isServerIso(): boolean {
    const ds = this.dataset
    return !!ds && !ds.grid && this.loader.canIso(ds.manifest)
  }

  private async isoRequest(spec: Extract<LayerSpec, { type: 'iso' }>): Promise<ComputeRequest> {
    const ds = this.requireDataset()
    const req = { field: spec.field, timeIndex: this.timeIndex, values: [...spec.values] }
    const key = JSON.stringify(req)
    let info = this.isos.get(key)
    if (!info) {
      try {
        info = await this.loader.polyIso(ds.manifest, req)
      } catch (e) {
        throw new ViewerError('LOAD_FAILED', `the server could not contour ${ds.manifest.name}: ${e instanceof Error ? e.message : String(e)}`)
      }
      this.isos.set(key, info)
    }
    return { op: 'isoMesh', positions: scopedKey(ds.manifest.id, info.positions.key), normals: scopedKey(ds.manifest.id, info.normals.key) }
  }

  /** A dataset with no lattice whose streamlines the server traces (SPEC-LIT §148.3). */
  private isServerStream(): boolean {
    const ds = this.dataset
    return !!ds && !ds.grid && this.loader.canStream(ds.manifest)
  }

  /** The seeds of a streamline layer: a line rake, or a plane rake over the dataset's box. */
  private seedsOf(spec: Extract<LayerSpec, { type: 'streamlines' }>): Float32Array {
    const b = this.requireDataset().manifest.bounds
    if ('line' in spec.seed) return lineSeeds(spec.seed.line[0], spec.seed.line[1], spec.seed.count)
    return planeSeeds(b.min, b.max, AXIS_INDEX[spec.seed.plane], spec.seed.position, spec.seed.grid[0], spec.seed.grid[1])
  }

  private async streamRequest(spec: Extract<LayerSpec, { type: 'streamlines' }>): Promise<ComputeRequest> {
    const ds = this.requireDataset()
    const b = ds.manifest.bounds
    const diag = Math.hypot(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2])
    const req = { field: spec.field, timeIndex: this.timeIndex, seeds: [...this.seedsOf(spec)], direction: spec.direction, maxLength: spec.maxLength ?? diag * 4 }
    const key = JSON.stringify(req)
    let info = this.streams.get(key)
    if (!info) {
      try {
        info = await this.loader.polyStream(ds.manifest, req)
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e)
        if (msg.startsWith('OUTSIDE:')) throw new ViewerError('INVALID', msg)
        throw new ViewerError('LOAD_FAILED', `the server could not trace streamlines on ${ds.manifest.name}: ${msg}`)
      }
      this.streams.set(key, info)
    }
    return { op: 'streamlineMesh', points: scopedKey(ds.manifest.id, info.points.key), speeds: scopedKey(ds.manifest.id, info.speeds.key), offsets: scopedKey(ds.manifest.id, info.offsets.key) }
  }

  /**
   * The cut plane of a slice or plane layer. An axis slice faces +axis, except on the domain's min
   * wall, where it faces -axis: a face lying in the plane belongs to the cell on its - side
   * (SPEC-LIT §148.1), so a plane on a wall must face away from the domain to show the wall's cells.
   */
  private cutPlaneOf(spec: Extract<LayerSpec, { type: 'slice' | 'plane' }>): CutPlaneSpec {
    if (spec.type === 'plane') return { origin: [...spec.origin], normal: [...spec.normal] }
    const b = this.requireDataset().manifest.bounds
    const a = AXIS_INDEX[spec.axis]
    const origin: [number, number, number] = [0.5 * (b.min[0] + b.max[0]), 0.5 * (b.min[1] + b.max[1]), 0.5 * (b.min[2] + b.max[2])]
    origin[a] = spec.position
    const normal: [number, number, number] = [0, 0, 0]
    normal[a] = spec.position <= b.min[a] ? -1 : 1
    return { origin, normal }
  }

  private async cutRequest(spec: Extract<LayerSpec, { type: 'slice' | 'plane' }>): Promise<ComputeRequest | null> {
    const ds = this.requireDataset()
    if (!this.mapper || !this.field) return null
    const plane = this.cutPlaneOf(spec)
    const planeKey = JSON.stringify(plane)
    let info = this.cuts.get(planeKey)
    if (!info) {
      try {
        info = await this.loader.planeCut(ds.manifest, plane)
      } catch (e) {
        throw new ViewerError('LOAD_FAILED', `the server could not cut ${ds.manifest.name}: ${e instanceof Error ? e.message : String(e)}`)
      }
      this.cuts.set(planeKey, info)
    }
    return {
      op: 'cut',
      positions: scopedKey(ds.manifest.id, info.positions.key),
      cells: scopedKey(ds.manifest.id, info.cells.key),
      field: this.fieldRef(this.field.name)!,
      mapper: this.mapper,
    }
  }

  private layerRequest(spec: LayerSpec): ComputeRequest | null {
    const ds = this.dataset
    if (!ds || !ds.gridKeys || !ds.grid) return null
    const grid = ds.gridKeys
    switch (spec.type) {
      case 'slice': {
        if (!this.mapper || !this.field) return null
        return { op: 'slice', grid, field: this.fieldRef(this.field.name)!, axis: AXIS_INDEX[spec.axis], position: spec.position, interpolate: this.display.interpolate, mapper: this.mapper }
      }
      case 'plane': {
        if (!this.mapper || !this.field) return null
        return { op: 'plane', grid, field: this.fieldRef(this.field.name)!, origin: spec.origin, normal: spec.normal, interpolate: this.display.interpolate, mapper: this.mapper }
      }
      case 'iso': {
        const info = this.requireField(spec.field)
        // A liquid, and the tank that holds it, are bodies: closed where they end at the tank's wall or at a side of the block.
        const liquid = info.name.startsWith('alpha.')
        return { op: 'iso', grid, field: { ...this.fieldRef(info.name)!, component: 'magnitude' }, values: spec.values, closed: liquid || info.name === 'open', within: liquid || info.name === 'open' ? this.tankShare() : null }
      }
      case 'plate':
        return { op: 'plate', grid, axis: AXIS_INDEX[spec.axis], position: spec.position, min: spec.min, max: spec.max, holes: spec.holes, within: this.tankShare() }
      case 'streamlines': {
        const ref = this.fieldRef(spec.field)!
        const empty = ds.manifest.grid?.emptyAxis ?? null
        const planarAxis = empty ? AXIS_INDEX[empty] : null
        const b = ds.manifest.bounds
        const seeds = this.seedsOf(spec)
        if (planarAxis !== null) for (let i = planarAxis; i < seeds.length; i += 3) seeds[i] = 0.5 * (b.min[planarAxis] + b.max[planarAxis])
        const diag = Math.hypot(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2])
        return { op: 'streamlines', grid, field: ref, seeds, direction: spec.direction, maxLength: spec.maxLength ?? diag * 4, planarAxis }
      }
      case 'glyphs': {
        const ref = this.fieldRef(spec.field)!
        const onSlice = spec.onSlice ? this.layers.get(spec.onSlice) : null
        const slice = onSlice && onSlice.spec.type === 'slice' ? { axis: AXIS_INDEX[onSlice.spec.axis], position: onSlice.spec.position } : null
        return { op: 'glyphs', grid, field: ref, stride: spec.stride, cap: 50000, slice }
      }
      case 'racks':
        return null
    }
  }

  private layerContext(spec: LayerSpec): { table: ColorTable; speedRange: [number, number] | null } {
    const table = colormapTable(this.display.colormap)
    if (spec.type === 'streamlines' || spec.type === 'glyphs') return { table, speedRange: this.speedRanges.get(`${spec.field}:${this.timeIndex}`) ?? null }
    return { table, speedRange: null }
  }

  private removeLayer(id: string): void {
    if (!this.layers.delete(id)) throw new ViewerError('NO_SUCH_LAYER', `no layer "${id}". Layers: ${[...this.layers.keys()].join(', ') || 'none'}`)
    this.view?.removeLayer(id)
  }

  private clearLayers(): void {
    this.layers.clear()
    this.view?.clearLayers()
  }

  setLayerVisible(id: string, visible: boolean): void {
    const entry = this.layers.get(id)
    if (!entry) return
    entry.visible = visible
    this.view?.setLayerVisible(id, visible)
    this.notify()
  }

  private setClipBox(cmd: Extract<ViewerCommand, { type: 'setClipBox' }>): void {
    const ds = this.requireDataset()
    if (!cmd.enabled) {
      this.clip = null
    } else {
      const b = ds.manifest.bounds
      this.clip = { min: cmd.min ?? [...b.min], max: cmd.max ?? [...b.max] }
    }
    this.view?.setClipBox(this.clip)
  }

  // ---- time ---------------------------------------------------------------

  private async setTime(index: number | 'last'): Promise<void> {
    this.requireDataset()
    this.timeIndex = this.resolveTime(index)
    await this.refreshColoring()
    this.prefetchNeighbours()
    for (const entry of this.layers.values()) {
      if (entry.spec.type === 'slice' || entry.spec.type === 'plane' || entry.spec.type === 'racks') continue
      await this.computeLayer(entry)
    }
    this.notify()
  }

  // ---- camera / screenshot ------------------------------------------------

  private setCamera(cmd: Extract<ViewerCommand, { type: 'setCamera' }>): void {
    this.applyCamera({ preset: cmd.preset ?? null, position: cmd.position ?? null, target: cmd.target ?? null, projection: cmd.projection ?? null })
  }

  private applyCamera(opts: Parameters<SceneView['setCamera']>[0]): void {
    // A preset frames the visible patches (explicit position/target still win in the view).
    const full = opts.preset ? { ...opts, fitBounds: this.fitBounds() } : opts
    if (this.view) {
      this.view.setCamera(full)
      this.camera = this.view.getCamera()
    } else {
      this.pendingCamera = full
      if (full.projection) this.camera.projection = full.projection
      if (full.position) this.camera.position = full.position
      if (full.target) this.camera.target = full.target
    }
  }

  applyPreset(preset: CameraPreset): void {
    this.applyCamera({ preset, position: null, target: null, projection: null })
    this.notify()
  }

  private async screenshot(cmd: Extract<ViewerCommand, { type: 'screenshot' }>): Promise<void> {
    if (!this.view) throw new ViewerError('NO_VIEWER', 'no viewer canvas is mounted')
    const width = cmd.width ?? 0
    const height = cmd.height ?? 0
    const legend = cmd.includeLegend === false ? null : this.legendSpec()
    this.lastImage = await this.view.screenshot({ width, height, legend, overlayLines: this.overlayLines() })
  }

  private lastImage: { base64: string; width: number; height: number } | null = null

  legendSpec(): LegendSpec | null {
    if (!this.field || !this.displayRange) return null
    return { table: colormapTable(this.display.colormap), min: this.displayRange[0], max: this.displayRange[1], log: this.field.log, title: fieldTitle(this.field) }
  }

  // ---- helpers ------------------------------------------------------------

  private compute(): Compute {
    if (!this.computeImpl) this.computeImpl = this.opts.createCompute(this.loader.provide)
    return this.computeImpl
  }

  private requireDataset(): LoadedDataset {
    if (!this.dataset) throw new ViewerError('NO_DATASET', 'no dataset is loaded; run load first')
    return this.dataset
  }

  /** A lattice, or a non-lattice polyMesh the server cuts exactly: what slices and planes need. */
  private requireSliceable(): LoadedDataset {
    const ds = this.requireDataset()
    if (ds.grid && ds.gridKeys) return ds
    if (this.loader.canCut(ds.manifest)) return ds
    throw new ViewerError('NO_STRUCTURED_GRID', `${ds.manifest.name} has no structured grid (${ds.manifest.source}) and cannot be cut by a plane; slices and planes need one or the other`)
  }

  private requireGrid(): LoadedDataset {
    const ds = this.requireDataset()
    if (!ds.grid || !ds.gridKeys) {
      const cut = this.loader.canCut(ds.manifest)
      const iso = this.loader.canIso(ds.manifest)
      const stream = this.loader.canStream(ds.manifest)
      const list = (xs: string[]): string => (xs.length > 1 ? `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}` : xs[0] ?? '')
      const served = [...(cut ? ['slices', 'planes'] : []), ...(iso ? ['iso-surfaces'] : []), ...(stream ? ['streamlines'] : [])]
      const here = cut && !iso && !stream ? ' (slices and planes are exact cuts here)' : served.length ? ` (${list(served)} are computed on its cells here)` : ''
      const needs = [...(iso ? [] : ['iso-surfaces']), ...(stream ? [] : ['streamlines']), 'glyphs']
      throw new ViewerError('NO_STRUCTURED_GRID', `${ds.manifest.name} has no structured grid (${ds.manifest.source}); ${list(needs)} need${needs.length > 1 ? '' : 's'} one${here}`)
    }
    return ds
  }

  private findField(name: string): FieldInfo | null {
    return this.dataset?.manifest.fields.find((f) => f.name === name) ?? null
  }

  private fieldNames(): string {
    return this.dataset?.manifest.fields.map((f) => `${f.name}${f.components === 3 ? ' (vector)' : ''}`).join(', ') || 'none'
  }

  private requireField(name: string): FieldInfo {
    this.requireDataset()
    const info = this.findField(name)
    if (!info) throw new ViewerError('NO_SUCH_FIELD', `no field "${name}". Available: ${this.fieldNames()}`)
    if (!this.fieldRef(name)) throw new ViewerError('NO_SUCH_FIELD', `field "${name}" has no data at time index ${this.timeIndex}`)
    return info
  }

  private requireVector(name: string): FieldInfo {
    const info = this.requireField(name)
    if (info.components !== 3) throw new ViewerError('NOT_A_VECTOR_FIELD', `"${name}" is a scalar field; streamlines and glyphs need a vector field (${this.dataset!.manifest.fields.filter((f) => f.components === 3).map((f) => f.name).join(', ') || 'none available'})`)
    return info
  }

  private fieldRef(name: string): FieldRef | null {
    const ds = this.dataset
    if (!ds) return null
    const info = this.findField(name)
    const blob = info ? this.loader.fieldRef(ds.manifest, name, this.timeIndex) : null
    if (!info || !blob) return null
    return { key: scopedKey(ds.manifest.id, blob.key), components: info.components, component: this.field?.name === name ? this.field.component : 'magnitude' }
  }

  private async fieldData(name: string, timeIndex: number): Promise<Float32Array> {
    const ds = this.requireDataset()
    const blob = this.loader.fieldRef(ds.manifest, name, timeIndex)
    if (!blob) throw new ViewerError('NO_SUCH_FIELD', `field "${name}" has no data at time index ${timeIndex}`)
    const data = (await this.loader.blob(ds.manifest.id, blob)) as Float32Array
    const info = this.findField(name)
    if (info?.components === 3 && !this.speedRanges.has(`${name}:${timeIndex}`)) this.speedRanges.set(`${name}:${timeIndex}`, scalarRange(scalarOf(data, 3, 'magnitude')))
    return data
  }

  /** Warm the LRU with the coloured field at the adjacent time steps (scrubbing feels instant). */
  private prefetchNeighbours(): void {
    const ds = this.dataset
    const name = this.field?.name
    if (!ds || !name) return
    for (const t of [this.timeIndex + 1, this.timeIndex - 1]) {
      const blob = this.loader.fieldRef(ds.manifest, name, t)
      if (blob) void this.loader.blob(ds.manifest.id, blob).catch(() => undefined)
    }
  }

  private cachedField(name: string, timeIndex: number): Float32Array | null {
    const ds = this.dataset
    const blob = ds ? this.loader.fieldRef(ds.manifest, name, timeIndex) : null
    if (!ds || !blob) return null
    return (this.loader.cache.get(scopedKey(ds.manifest.id, blob.key)) as Float32Array | undefined) ?? null
  }

  /** The coloured field's value in one cell (its selected component), or null when no field is coloured / cached. */
  private valueAt(cell: number): number | null {
    const raw = this.cachedField(this.field?.name ?? '', this.timeIndex)
    if (!raw || !this.field) return null
    const c = this.field.components
    return c === 1 ? raw[cell] : scalarOf(raw.subarray(cell * 3, cell * 3 + 3), 3, this.field.component)[0]
  }

  /** Cell centre when it can be known: from the site for a point probe, from the cell on a hole-free grid;
   *  null on a cut-cell mesh (centerOf is wrong when index is set - StructuredGrid.ts says so). */
  private centerFor(cell: number, site: [number, number, number] | null): [number, number, number] | null {
    const g = this.dataset?.grid
    if (!g) return null
    if (site) {
      const c = g.centerOfSite(site[0], site[1], site[2])
      return [c[0], c[1], c[2]]
    }
    if (g.index === null) {
      const c = g.centerOf(cell)
      return [c[0], c[1], c[2]]
    }
    return null
  }

  private resolvePosition(axis: 'x' | 'y' | 'z', position: SlicePosition): number {
    const b = this.requireDataset().manifest.bounds
    const a = AXIS_INDEX[axis]
    if (typeof position === 'number') return Math.min(b.max[a], Math.max(b.min[a], position))
    const f = Math.min(1, Math.max(0, position.fraction))
    return b.min[a] + (b.max[a] - b.min[a]) * f
  }

  private setLoading(loading: boolean, message: string | null): void {
    this.loading = loading
    if (loading) this.message = message
    this.notify()
  }

  private ok(): ViewerResult {
    const image = this.lastImage
    this.lastImage = null
    return { ok: true, state: this.snapshot(), error: null, image: image ? { ...image, mime: 'image/png' } : null }
  }

  private fail(code: ViewerErrorCode, message: string): ViewerResult {
    this.message = `${code}: ${message}`
    this.notify()
    return { ok: false, state: this.snapshot(), error: { code, message }, image: null }
  }

  private notify(): void {
    if (this.listeners.size === 0) return
    const s = this.snapshot()
    for (const l of this.listeners) l(s)
  }

  snapshot(): ViewerState {
    const m = this.dataset?.manifest ?? null
    const times = m?.times ?? []
    return {
      ...DEFAULT_VIEWER_STATE,
      backend: this.view?.backend ?? 'none',
      datasetId: m?.id ?? null,
      datasetName: m?.name ?? null,
      source: m?.source ?? null,
      geometryFidelity: m?.geometryFidelity ?? null,
      cellCount: m?.cellCount ?? null,
      bounds: m ? { min: [...m.bounds.min], max: [...m.bounds.max] } : null,
      field: this.field?.name ?? null,
      component: this.field?.component ?? null,
      range: this.displayRange ? [this.displayRange[0], this.displayRange[1]] : null,
      colormap: this.display.colormap,
      representation: this.display.representation,
      time: times.length ? { index: this.timeIndex, value: times[this.timeIndex]?.value ?? 0, count: times.length } : null,
      layers: [...this.layers.values()].map((l) => ({ id: l.spec.id, type: l.spec.type, summary: l.summary })),
      camera: { position: [...this.camera.position], target: [...this.camera.target], projection: this.camera.projection },
      patches: m ? { visible: Array.isArray(this.display.patches) ? [...this.display.patches] : this.display.patches, hidden: hiddenPatches(m, this.display.patches) } : null,
      loading: this.loading,
      message: this.message,
    }
  }
}

function selectionFor(info: FieldInfo): FieldSelection {
  return { name: info.name, components: info.components, component: info.components === 3 ? 'magnitude' : null, unit: info.unit, rangeMode: 'auto', lockedRange: null, log: false }
}

function mapperBounds(range: [number, number], transform: ScalarTransform): [number, number] {
  if (transform.kind === 'linear') return range[1] > range[0] ? range : [range[0], range[0] + 1]
  const lo = Math.log10(Math.max(range[0], transform.floor))
  const hi = Math.log10(Math.max(range[1], transform.floor * 10))
  return hi > lo ? [lo, hi] : [lo, lo + 1]
}

export function fieldTitle(sel: { name: string; components: FieldInfo['components']; component: FieldComponent | null; unit: string | null }): string {
  const base = sel.components === 3 ? (sel.component && sel.component !== 'magnitude' ? `${sel.name}${sel.component}` : `|${sel.name}|`) : sel.name
  return sel.unit ? `${base} (${sel.unit})` : base
}

function zodMessage(error: { issues: { path: PropertyKey[]; message: string }[] }): string {
  return error.issues
    .slice(0, 4)
    .map((i) => `${i.path.map(String).join('.') || '(root)'}: ${i.message}`)
    .join('; ')
}

