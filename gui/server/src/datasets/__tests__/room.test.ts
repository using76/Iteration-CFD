// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The result of a data-centre room as ofgpu-datacentre leaves it (GUI-23): a polyMesh whose patches are all `patch`, and one
// folder of fields; the case beside it says what the patches are.
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { afterAll, beforeAll, describe, expect, test } from 'vitest'
import { loadConfig } from '../../config.js'
import { buildCartesianGrid, cartesianToPolyMesh, type CartesianSpec } from '../../formats/cartesian.js'
import { writeFoamField } from '../../formats/foam.js'
import { writePolyMesh } from '../../formats/polymesh.js'
import { createDatasetService, type DatasetServiceHandle } from '../service.js'

const CASE = {
  name: 'hall',
  room: { bounds: { min: [0, 0, 0], max: [4, 2, 3] }, cells: [4, 3, 5], boundaries: { xMin: 'west', xMax: 'door', yMin: 'south', yMax: 'north', zMin: 'floor', zMax: 'top' } },
  air: { gravity: [0, 0, -9.81] },
  fans: [{ patch: 'top' }],
  tiles: [{ patch: 'floor' }, { patch: 'door' }],
  racks: [{ name: 'A1', zone: { min: [1.2, 0, 0], max: [2, 2, 2] }, inletSamples: { min: [1, 0, 0.2], max: [1.2, 2, 2] } }],
  patches: ['west', 'south', 'north'].map((patch) => ({ patch, kind: 'adiabaticWall' })),
}
const N = 4 * 3 * 5

let ws: string
let service: DatasetServiceHandle
const at = (...p: string[]) => path.join(ws, 'cases', ...p)

async function write(root: string, time: string, n: number): Promise<void> {
  const scalar = (name: string, of: (i: number) => number) => writeFoamField(at(root, time, name), { name, class: 'volScalarField', time, data: Float64Array.from({ length: n }, (_, i) => of(i)), components: 1, dimensions: '[0 0 0 0 0 0 0]', patches: [] })
  await scalar('T', (i) => 290 + i)
  await scalar('p', (i) => i)
  await scalar('Yv', (i) => 0.006 + 1e-5 * i)
  await writeFoamField(at(root, time, 'U'), { name: 'U', class: 'volVectorField', time, data: Float64Array.from({ length: 3 * n }, (_, i) => i), components: 3, dimensions: '[0 1 -1 0 0 0 0]', patches: [] })
}
async function hall(name: string): Promise<void> {
  await fs.mkdir(at(), { recursive: true })
  await fs.writeFile(at(`${name}.dc.jsonc`), `// a room\n${JSON.stringify(CASE)}`)
  const b = CASE.room.boundaries
  const spec: CartesianSpec = { bounds: CASE.room.bounds as CartesianSpec['bounds'], cells: [4, 3, 5], grading: null, boundaries: { xmin: b.xMin, xmax: b.xMax, ymin: b.yMin, ymax: b.yMax, zmin: b.zMin, zmax: b.zMax }, regions: [], cyclic: [], patchTypes: {} }
  await writePolyMesh(at(`${name}.dc_jsonc`, 'constant', 'polyMesh'), cartesianToPolyMesh(buildCartesianGrid(spec), spec))
}
const opened = async (rel: string) => service.whenReady((await service.open(rel)).datasetId)

beforeAll(async () => {
  ws = await fs.mkdtemp(path.join(os.tmpdir(), 'cfd-room-'))
  service = createDatasetService({ config: loadConfig({ CFD_WORKSPACE: ws, CFD_GUI_DIR: path.join(ws, 'gui'), CFD_DEMO: '1' }), workers: 0 })
  await hall('hall')
  await write('hall.dc_jsonc', '60', N)
})
afterAll(async () => {
  await service.close()
  await fs.rm(ws, { recursive: true, force: true })
})

describe('the room of ofgpu-datacentre in the 3-D view', () => {
  test('its walls, openings, racks and the height of the cut are the case\'s, on the mesh of the run', async () => {
    const m = await opened('cases/hall.dc_jsonc/60')
    expect([m.source, m.cellCount, m.up, m.warnings]).toEqual(['polymesh', N, 'z', []])
    expect(m.surface.patches.map((p) => [p.name, p.type])).toEqual([['west', 'wall'], ['door', 'patch'], ['south', 'wall'], ['north', 'wall'], ['floor', 'patch'], ['top', 'patch']])
    expect(m.room).toMatchObject({ racks: ['A1'], boxes: [{ name: 'A1', min: [1.2, 0, 0], max: [2, 2, 2] }], cut: { axis: 'z', position: 1.1 } })
    expect(m.room!.patches.map((p) => p.kind)).toEqual(['adiabaticWall', 'tile', 'adiabaticWall', 'adiabaticWall', 'tile', 'fan'])
    expect(Object.fromEntries(m.fields.map((f) => [f.name, f.unit]))).toEqual({ T: 'K', U: 'm/s', Yv: 'kg/kg', p: 'm^2/s^2' })
  })
  test('the room of a case that has not run opens as its box', async () => {
    await fs.writeFile(at('new.dc.jsonc'), JSON.stringify(CASE))
    const m = await opened('cases/new.dc.jsonc')
    expect([m.source, m.cellCount, m.fields, m.warnings]).toEqual(['cartesian', N, [], []])
    expect(m.surface.patches.filter((p) => p.type === 'wall').map((p) => p.name)).toEqual(['west', 'south', 'north'])
  })
  test('C611: a folder of a run on another mesh is named and left out, so the last time is one that can be drawn', async () => {
    await hall('two')
    await write('two.dc_jsonc', '60', N)
    await write('two.dc_jsonc', '600', 8)
    const m = await opened('cases/two.dc_jsonc')
    expect(m.times.map((t) => t.label)).toEqual(['60'])
    expect(m.warnings).toHaveLength(1)
    expect(m.warnings[0].en).toContain('600 (8 cells)')
    expect(m.warnings[0].ko).toContain('600(8칸)')
    expect((await service.ensureField(m.id, 'T', 0)).range).toEqual({ min: 290, max: 290 + N - 1 })
  })
  test('C626: a room read before its racks were drawn is not read again: the boxes come from its case', async () => {
    const before = await opened('cases/hall.dc_jsonc/60')
    const { boxes: _, ...old } = before.room!
    const file = (await fs.readdir(path.join(ws, 'gui'), { recursive: true })).find((f) => f.includes(before.id) && f.endsWith('manifest.json'))!
    await fs.writeFile(path.join(ws, 'gui', file), JSON.stringify({ ...before, room: old }))
    const again = createDatasetService({ config: loadConfig({ CFD_WORKSPACE: ws, CFD_GUI_DIR: path.join(ws, 'gui'), CFD_DEMO: '1' }), workers: 0 })
    const m = await again.whenReady((await again.open('cases/hall.dc_jsonc/60')).datasetId)
    expect(m.room!.boxes).toEqual([{ name: 'A1', min: [1.2, 0, 0], max: [2, 2, 2] }])
    await again.close()
  })
  test('C627: a time folder opened by name says that it is its time that was asked for, also from the cache; its result does not', async () => {
    await hall('three')
    for (const t of ['60', '600']) await write('three.dc_jsonc', t, N)
    await write('three.dc_jsonc', '900', 8)
    const said = async (rel: string) => {
      const m = await opened(rel)
      return [m.times.map((t) => t.label), m.openTime ?? null]
    }
    expect(await said('cases/three.dc_jsonc/60')).toEqual([['60', '600'], 0])
    expect(await said('cases/three.dc_jsonc')).toEqual([['60', '600'], null])
    // On another mesh than the run's: left out, so there is no such time to open.
    expect(await said('cases/three.dc_jsonc/900')).toEqual([['60', '600'], null])
    await write('three.dc_jsonc', '30', N)
    expect(await said('cases/three.dc_jsonc/60')).toEqual([['30', '60', '600'], 1])
    const again = createDatasetService({ config: loadConfig({ CFD_WORKSPACE: ws, CFD_GUI_DIR: path.join(ws, 'gui'), CFD_DEMO: '1' }), workers: 0 })
    const m = await again.whenReady((await again.open('cases/three.dc_jsonc/60')).datasetId)
    expect(m.openTime).toBe(1)
    await again.close()
  })
})
