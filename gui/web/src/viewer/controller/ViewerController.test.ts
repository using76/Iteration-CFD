import { describe, expect, it } from 'vitest'
import { SYNTHETIC_CHANNEL_2D_PATH, SYNTHETIC_CHANNEL_PATH, buildSyntheticChannel } from '../data/syntheticDataset'
import { SyntheticTransport } from '../data/transport'
import { applyRepresentationPreset } from '../ui/representation'
import { InlineCompute } from '../worker/Compute'
import { ViewerController } from './ViewerController'

function headless() {
  const transport = new SyntheticTransport([buildSyntheticChannel({ dims: [24, 12, 8] }), buildSyntheticChannel({ dims: [24, 12, 1] })])
  return new ViewerController({ transport, createCompute: (provider) => new InlineCompute(provider), requireMount: false, loader: { pollMs: 1, sleep: async () => {} } })
}

describe('the field a result opens with', () => {
  it('is Mach where there is one, the asked one before it, and the velocity otherwise', async () => {
    const open = async (field: string | null, mach: boolean) => {
      const ds = buildSyntheticChannel({ dims: [24, 12, 8] })
      if (mach) ds.manifest.fields.find((f) => f.name === 'k')!.name = 'Mach'
      const c = new ViewerController({ transport: new SyntheticTransport([ds]), createCompute: (provider) => new InlineCompute(provider), requireMount: false, loader: { pollMs: 1, sleep: async () => {} } })
      return (await c.execute({ type: 'load', path: SYNTHETIC_CHANNEL_PATH, timeIndex: null, field })).state?.field
    }
    expect([await open(null, true), await open('p', true), await open(null, false)]).toEqual(['Mach', 'p', 'U'])
  })
})

describe('a data-centre room (GUI-23)', () => {
  const room = { patches: [], racks: ['A1'], boxes: [{ name: 'A1', min: [0.2, 0, 0] as [number, number, number], max: [0.4, 0.5, 0.5] as [number, number, number] }], cut: { axis: 'z' as const, position: 0.4 } }
  const open = async (field: string | null) => {
    const ds = buildSyntheticChannel({ dims: [24, 12, 8] })
    ds.manifest.fields.find((f) => f.name === 'p')!.name = 'T'
    ds.manifest.room = room
    const c = new ViewerController({ transport: new SyntheticTransport([ds, buildSyntheticChannel({ dims: [24, 12, 1] })]), createCompute: (provider) => new InlineCompute(provider), requireMount: false, loader: { pollMs: 1, sleep: async () => {} } })
    return { c, state: (await c.execute({ type: 'load', path: SYNTHETIC_CHANNEL_PATH, timeIndex: null, field })).state! }
  }
  it('opens cut at the height of the inlets of its racks and coloured by T, inside the outline of its box', async () => {
    const { c, state } = await open(null)
    expect([state.field, state.representation, state.layers.map((l) => [l.id, l.type])]).toEqual(['T', 'outline', [['racks', 'racks'], ['preset-slice', 'slice']]])
    expect(c.layers.get('preset-slice')!.spec).toMatchObject({ axis: 'z', position: 0.4 })
    // What the room set for itself is not left to the next result.
    const next = (await c.execute({ type: 'load', path: SYNTHETIC_CHANNEL_2D_PATH, timeIndex: null, field: null })).state!
    expect([next.field, next.representation, next.layers]).toEqual(['U', 'surface', []])
  })
  it('a field that is asked for is shown as it was asked, with the racks', async () => {
    const { state } = await open('U')
    expect([state.field, state.representation, state.layers.map((l) => l.id)]).toEqual(['U', 'surface', ['racks']])
  })
  it('C626: the racks are drawn from the case, over the cut, until they are switched off or another result comes', async () => {
    const drawn: string[] = []
    const { c } = await open(null)
    expect(c.layers.get('racks')).toMatchObject({ visible: true, summary: 'racks A1', spec: { type: 'racks', racks: room.boxes } })
    const view = new Proxy({}, { get: (_, k) => (k === 'upsertLayer' ? (e: { spec: { id: string }; visible: boolean }) => drawn.push(`${e.spec.id} ${e.visible}`) : k === 'getCamera' ? () => c.getState().camera : k === 'onCameraChange' ? () => () => {} : () => undefined) })
    c.attachView(view as Parameters<typeof c.attachView>[0])
    expect(drawn).toEqual(['racks true', 'preset-slice true'])
    c.setLayerVisible('racks', false)
    expect((await c.execute({ type: 'setTime', index: 0 })).ok).toBe(true)
    expect([c.layers.get('racks')!.visible, drawn.includes('racks false')]).toEqual([false, false])
    // As the toolbar changes how the result is shown: its own layers go, the racks stay.
    await applyRepresentationPreset(c, 'surface', c.getState())
    expect([...c.layers.keys()]).toEqual(['racks'])
    expect((await c.execute({ type: 'remove', id: 'racks' })).state!.layers).toEqual([])
  })
})

describe('the time a result opens at (GUI-24)', () => {
  it('is that of the folder that was opened by name, and the last where none was; a stated step goes before both', async () => {
    const at = async (openTime: number | undefined, timeIndex: number | 'last' | null) => {
      const ds = buildSyntheticChannel({ dims: [8, 6, 4] })
      if (openTime !== undefined) ds.manifest.openTime = openTime
      const c = new ViewerController({ transport: new SyntheticTransport([ds]), createCompute: (provider) => new InlineCompute(provider), requireMount: false, loader: { pollMs: 1, sleep: async () => {} } })
      const state = (await c.execute({ type: 'load', path: SYNTHETIC_CHANNEL_PATH, timeIndex, field: null })).state!
      return [state.time!.index, state.time!.count, (await c.execute({ type: 'setTime', index: 'last' })).state!.time!.index]
    }
    // Every opener of the page says 'last' where it has no wish of its own.
    expect([await at(1, 'last'), await at(1, null), await at(1, 0), await at(undefined, 'last')]).toEqual([[1, 3, 2], [1, 3, 2], [0, 3, 2], [2, 3, 2]])
  })
})

describe('a tank inside its block (GUI-03)', () => {
  const tank = () => {
    const ds = buildSyntheticChannel({ dims: [24, 12, 8] })
    const blob = (field: string, i: number) => ds.manifest.fields.find((f) => f.name === field)!.perTime[i].blob.key
    for (const i of [0, 1, 2]) {
      ds.blobs.set(blob('p', i), new Float32Array(24 * 12 * 8).fill(1))
      ds.blobs.set(blob('k', i), Float32Array.from({ length: 24 * 12 * 8 }, (_, c) => (c % 24 < 12 ? 1 : 0)))
    }
    ds.manifest.fields.find((f) => f.name === 'p')!.name = 'alpha.LN2'
    ds.manifest.fields.find((f) => f.name === 'k')!.name = 'open'
    ds.manifest.warnings = [{ ko: '탱크는 상자 안에 있습니다.', en: 'the tank is inside' }]
    return new ViewerController({ transport: new SyntheticTransport([ds]), createCompute: (provider) => new InlineCompute(provider), requireMount: false, loader: { pollMs: 1, sleep: async () => {} } })
  }
  it('a field that is not there never hides what the result says of itself (GUI-09c)', async () => {
    const note = { ko: '전에 돌린 결과 폴더 2개는 뺐습니다', en: '2 folders are left out' }
    const said = async (empty: boolean) => {
      const ds = buildSyntheticChannel({ dims: [8, 6, 4] })
      ds.manifest.warnings = [note]
      if (empty) ds.manifest.fields = []
      const c = new ViewerController({ transport: new SyntheticTransport([ds]), createCompute: (provider) => new InlineCompute(provider), requireMount: false, loader: { pollMs: 1, sleep: async () => {} } })
      expect((await c.execute({ type: 'load', path: SYNTHETIC_CHANNEL_PATH, timeIndex: null, field: 'alpha.LN2' })).ok).toBe(true)
      return c.messageIn('ko')
    }
    expect(await said(true)).toBe(note.ko)
    expect(await said(false)).toMatch(/^전에 돌린 결과 폴더 2개는 뺐습니다 "alpha\.LN2" 값이 이 결과에 없어/)
  })
  it('draws the liquid closed and inside the wall, and a plate on the nearest cell faces, as far as the wall', async () => {
    const c = tank()
    expect((await c.execute({ type: 'load', path: SYNTHETIC_CHANNEL_PATH, timeIndex: null, field: 'alpha.LN2' })).ok).toBe(true)
    const b = c.dataset!.manifest.bounds
    // Every cell is full, so without the tank there would be nothing to contour.
    expect((await c.execute({ type: 'addIsoSurface', id: 'liquid', field: 'alpha.LN2', values: [0.5], label: 'liquid' })).ok).toBe(true)
    const xs = (id: string) => {
      const r = c.layers.get(id)!.result!
      return r.op === 'iso' ? [0, 1, 2].map((a) => [Math.min(...r.positions.filter((_, i) => i % 3 === a)), Math.max(...r.positions.filter((_, i) => i % 3 === a))]) : []
    }
    const box = xs('liquid')
    const wall = c.dataset!.grid!.nodes[0][12]
    expect(box[0][0]).toBeCloseTo(b.min[0], 5)
    expect(Math.abs(box[0][1] - wall)).toBeLessThan(0.02 * (b.max[0] - b.min[0]))
    expect([box[1], box[2]].flat()).toEqual([b.min[1], b.max[1], b.min[2], b.max[2]].map((v) => expect.closeTo(v, 5)))
    const y = c.dataset!.grid!.nodes[1]
    const r = await c.execute({ type: 'addPlate', id: 'plate', axis: 'y', position: y[4] + 0.2 * (y[5] - y[4]) })
    expect(r.state?.layers.map((l) => l.type)).toEqual(['iso', 'plate'])
    expect(xs('plate')[1]).toEqual([y[4], y[4]].map((v) => expect.closeTo(v, 5)))
    expect(Math.abs(xs('plate')[0][1] - wall)).toBeLessThan(0.02 * (b.max[0] - b.min[0]))
    const outside = await c.execute({ type: 'addPlate', axis: 'x', position: b.max[0] })
    expect(outside.error?.message).toContain('inside the tank')
  })
  it('shows the notes of the server in the screen language, and the agent reads English', async () => {
    const c = tank()
    const r = await c.execute({ type: 'load', path: SYNTHETIC_CHANNEL_PATH, timeIndex: null, field: 'open' })
    expect(r.state?.message).toBe('the tank is inside')
    expect([c.messageIn('ko'), c.messageIn('en')]).toEqual(['탱크는 상자 안에 있습니다.', 'the tank is inside'])
    await c.execute({ type: 'setField', field: 'nope' })
    expect(c.messageIn('ko')).toBe(c.getState().message)
  })
})

describe('ViewerController (headless)', () => {
  it('rejects malformed commands and commands without a dataset', async () => {
    const c = headless()
    const bad = await c.execute({ type: 'addSlice', axis: 'w', position: 0 })
    expect(bad.ok).toBe(false)
    expect(bad.error?.code).toBe('INVALID')
    const none = await c.execute({ type: 'setField', field: 'U', component: null, range: null, colormap: null, log: null })
    expect(none.error?.code).toBe('NO_DATASET')
    const state = await c.execute({ type: 'getState' })
    expect(state.ok).toBe(true)
    expect(state.state?.backend).toBe('none')
    const shot = await c.execute({ type: 'screenshot', width: null, height: null, includeLegend: null })
    expect(shot.error?.code).toBe('NO_VIEWER')
  })

  it('loads a dataset, shows the first field and reports errors with the available fields', async () => {
    const c = headless()
    const states: string[] = []
    c.subscribe((s) => states.push(s.loading ? 'loading' : 'idle'))
    const r = await c.execute({ type: 'load', path: SYNTHETIC_CHANNEL_PATH, timeIndex: null, field: null })
    expect(r.ok).toBe(true)
    expect(r.state?.datasetName).toBe('channel (demo)')
    expect(r.state?.field).toBe('U')
    expect(r.state?.component).toBe('magnitude')
    expect(r.state?.time).toEqual({ index: 2, value: 4000, count: 3 })
    expect(r.state?.range?.[0]).toBeGreaterThanOrEqual(0)
    expect(r.state?.range?.[1]).toBeGreaterThan(1)
    expect(r.state?.loading).toBe(false)
    expect(states).toContain('loading')

    const missing = await c.execute({ type: 'setField', field: 'nope', component: null, range: null, colormap: null, log: null })
    expect(missing.ok).toBe(false)
    expect(missing.error?.code).toBe('NO_SUCH_FIELD')
    expect(missing.error?.message).toContain('U (vector)')
    expect(missing.error?.message).toContain('p')

    const bad = await c.execute({ type: 'load', path: 'demo://missing', timeIndex: null, field: null })
    expect(bad.error?.code).toBe('LOAD_FAILED')

    const fallback = await c.execute({ type: 'load', path: SYNTHETIC_CHANNEL_PATH, timeIndex: 0, field: 'T' })
    expect(fallback.ok).toBe(true)
    expect(fallback.state?.field).toBe('U')
    expect(fallback.state?.message).toContain('"T" not found')
    expect(fallback.state?.time?.index).toBe(0)
  })

  it('applies field, range, colormap and time changes', async () => {
    const c = headless()
    await c.execute({ type: 'load', path: SYNTHETIC_CHANNEL_PATH, timeIndex: 'last', field: 'p' })
    let r = await c.execute({ type: 'setField', field: 'U', component: 'x', range: [0, 2], colormap: 'coolwarm', log: null })
    expect(r.ok).toBe(true)
    expect(r.state?.component).toBe('x')
    expect(r.state?.range).toEqual([0, 2])
    expect(r.state?.colormap).toBe('coolwarm')
    r = await c.execute({ type: 'setField', field: 'U', component: 'y', range: 'auto', colormap: null, log: null })
    // Uy straddles zero: the diverging map is centred
    expect(r.state?.range?.[0]).toBeCloseTo(-(r.state?.range?.[1] ?? 0), 6)
    r = await c.execute({ type: 'setField', field: 'p', component: 'z', range: 'global', colormap: 'viridis', log: true })
    expect(r.state?.component).toBeNull()
    expect(c.mapper?.transform.kind).toBe('log10')
    r = await c.execute({ type: 'setTime', index: 0 })
    expect(r.state?.time?.index).toBe(0)
    r = await c.execute({ type: 'setTime', index: 7 })
    expect(r.error?.code).toBe('INVALID')
  })

  it('creates every layer type and validates their inputs', async () => {
    const c = headless()
    await c.execute({ type: 'load', path: SYNTHETIC_CHANNEL_PATH, timeIndex: null, field: null })
    let r = await c.execute({ type: 'addSlice', id: null, axis: 'z', position: { fraction: 0.5 } })
    expect(r.ok).toBe(true)
    expect(r.state?.layers[0]).toEqual({ id: 'slice-1', type: 'slice', summary: 'slice z=0.5' })
    r = await c.execute({ type: 'addSlice', id: 'mid', axis: 'x', position: 99 })
    expect(r.state?.layers[1].summary).toBe('slice x=3')
    r = await c.execute({ type: 'addPlane', id: null, origin: [1.5, 0.75, 0.5], normal: [1, 1, 0] })
    expect(r.ok).toBe(true)
    expect(r.state?.layers[2].type).toBe('plane')
    r = await c.execute({ type: 'addPlane', id: null, origin: [50, 50, 50], normal: [0, 0, 1] })
    expect(r.error?.code).toBe('INVALID')
    r = await c.execute({ type: 'addIsoSurface', id: 'iso', field: 'U', values: [1.2] })
    expect(r.ok).toBe(true)
    const iso = c.layers.get('iso')!
    expect(iso.result?.op === 'iso' && iso.result.triangleCount).toBeGreaterThan(0)
    r = await c.execute({ type: 'addStreamlines', id: 'sl', field: null, seed: { plane: 'x', position: { fraction: 0.05 }, grid: [4, 3] }, style: null, maxLength: null, direction: null })
    expect(r.ok).toBe(true)
    expect(r.state?.layers.find((l) => l.id === 'sl')?.summary).toBe('streamlines U n=12')
    r = await c.execute({ type: 'addStreamlines', id: null, field: 'p', seed: { line: [[0, 0, 0], [1, 1, 1]], count: 3 }, style: null, maxLength: null, direction: null })
    expect(r.error?.code).toBe('NOT_A_VECTOR_FIELD')
    r = await c.execute({ type: 'addGlyphs', id: 'g', field: 'U', stride: 3, scale: null, onSlice: 'mid' })
    expect(r.ok).toBe(true)
    expect(r.state?.layers.find((l) => l.id === 'g')?.summary).toMatch(/^glyphs U stride=3 n=\d+ on mid$/)
    r = await c.execute({ type: 'addGlyphs', id: null, field: 'k', stride: null, scale: null, onSlice: null })
    expect(r.error?.code).toBe('NOT_A_VECTOR_FIELD')
    r = await c.execute({ type: 'addGlyphs', id: null, field: null, stride: null, scale: null, onSlice: 'nope' })
    expect(r.error?.code).toBe('NO_SUCH_LAYER')
    // time change recomputes the layers
    r = await c.execute({ type: 'setTime', index: 0 })
    expect(r.ok).toBe(true)
    expect(r.state?.layers.length).toBe(6)
    r = await c.execute({ type: 'remove', id: 'mid' })
    expect(r.ok).toBe(true)
    expect(r.state?.layers.map((l) => l.id)).not.toContain('mid')
    r = await c.execute({ type: 'remove', id: 'mid' })
    expect(r.error?.code).toBe('NO_SUCH_LAYER')
    r = await c.execute({ type: 'setClipBox', enabled: true, min: null, max: [1.5, 1.5, 1] })
    expect(r.ok).toBe(true)
    expect(c.clip).toEqual({ min: [0, 0, 0], max: [1.5, 1.5, 1] })
    r = await c.execute({ type: 'clear' })
    expect(r.state?.layers).toEqual([])
  })

  it('handles 2-D cases: empty faces by default, no iso-surfaces, planar streamlines', async () => {
    const c = headless()
    const r = await c.execute({ type: 'load', path: SYNTHETIC_CHANNEL_2D_PATH, timeIndex: null, field: null })
    expect(r.ok).toBe(true)
    expect(c.display.patches).toEqual(['front', 'back'])
    const iso = await c.execute({ type: 'addIsoSurface', id: null, field: 'U', values: [1] })
    expect(iso.error?.code).toBe('NO_STRUCTURED_GRID')
    expect(iso.error?.message).toContain('ISO_2D')
    const sl = await c.execute({ type: 'addStreamlines', id: 'sl', field: 'U', seed: { line: [[0.1, 0.1, 0], [0.1, 1.4, 0]], count: 5 }, style: null, maxLength: null, direction: 'forward' })
    expect(sl.ok).toBe(true)
    const res = c.layers.get('sl')!.result
    expect(res?.op).toBe('streamlines')
    if (res?.op === 'streamlines') {
      expect(res.offsets.length).toBe(6)
      for (let i = 2; i < res.points.length; i += 3) expect(res.points[i]).toBeCloseTo(0.5, 6)
    }
  })

  it('validates representation patches and camera commands without a renderer', async () => {
    const c = headless()
    await c.execute({ type: 'load', path: SYNTHETIC_CHANNEL_PATH, timeIndex: null, field: null })
    let r = await c.execute({ type: 'setRepresentation', mode: 'surfaceEdges', opacity: 0.5, patches: ['inlet', 'nope'], shading: 'flat' })
    expect(r.error?.code).toBe('INVALID')
    r = await c.execute({ type: 'setRepresentation', mode: 'wireframe', opacity: 2, patches: ['inlet'], shading: null })
    expect(r.ok).toBe(true)
    expect(r.state?.representation).toBe('wireframe')
    expect(c.display.opacity).toBe(1)
    r = await c.execute({ type: 'setCamera', preset: null, position: null, target: null, projection: 'orthographic' })
    expect(r.state?.camera.projection).toBe('orthographic')
    r = await c.execute({ type: 'setQuality', level: 'high' })
    expect(r.ok).toBe(true)
    expect(c.display.quality).toBe('high')
  })

  it('serialises commands in order', async () => {
    const c = headless()
    const order: string[] = []
    const p1 = c.execute({ type: 'load', path: SYNTHETIC_CHANNEL_PATH, timeIndex: null, field: null }).then(() => order.push('load'))
    const p2 = c.execute({ type: 'addSlice', id: 's', axis: 'y', position: 0.5 }).then((r) => order.push(r.ok ? 'slice' : `slice:${r.error?.code}`))
    await Promise.all([p1, p2])
    expect(order).toEqual(['load', 'slice'])
  })

  it('probes a world point on the synthetic channel and reports its cell, centre and value', async () => {
    const c = headless()
    expect(c.viewport()).toBeNull()
    expect(c.probePixel(7, 9)).toMatchObject({ ok: false, code: 'NO_VIEWER' })
    expect(c.probePoint([1.5, 0.75, 0.5])).toMatchObject({ ok: false, code: 'NO_DATASET' })
    const loaded = await c.execute({ type: 'load', path: SYNTHETIC_CHANNEL_PATH, timeIndex: null, field: 'U' })
    expect(loaded.ok).toBe(true)
    const out = c.probePoint([1.5, 0.75, 0.5])
    expect(out.ok).toBe(true)
    if (!out.ok) throw new Error(out.message)
    expect(out.hit.cell).toBeGreaterThanOrEqual(0)
    expect(out.hit.field).toBe('U')
    expect(Number.isFinite(out.hit.value as number)).toBe(true)
    const [cx, cy, cz] = out.hit.center as [number, number, number]
    expect(Math.abs(cx - 1.5)).toBeLessThanOrEqual(3 / 24 / 2 + 1e-6)
    expect(Math.abs(cz - 0.5)).toBeLessThanOrEqual(1 / 8 / 2 + 1e-6)
    expect(cy).toBeGreaterThan(0)
    expect(cy).toBeLessThan(1.5)
    expect(c.probePoint([99, 99, 99])).toMatchObject({ ok: false, code: 'MISS' })
    console.log('[probePoint] cell=%d value=%s center=%s', out.hit.cell, String(out.hit.value), JSON.stringify(out.hit.center))
  })
})
