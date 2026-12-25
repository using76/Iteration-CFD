// A .vti result (ofgpu-ultrafast, GUI-02): opened from its folder, its .pvd or one file, with the grid the file
// states, the case's walls when it is the case's grid, and the numbers as written.
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { afterAll, beforeAll, describe, expect, test } from 'vitest'
import type { ViewerDataset } from '@cfd/shared'
import { loadConfig } from '../../config.js'
import { readVtuCellData, readVtuInfo } from '../../formats/vtu.js'
import { BlobStore } from '../blobs.js'
import { createDatasetService, type DatasetServiceHandle } from '../service.js'

let ws: string
let service: DatasetServiceHandle
const f32 = (b: Buffer) => [...new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength))]

/** The program's own layout: raw appended blocks behind 8-byte lengths, x fastest. */
function vti(cells: [number, number, number], origin: number[], spacing: number[], arrays: Array<{ name: string; components: number; data: number[] }>): Buffer {
  const extent = `0 ${cells[0]} 0 ${cells[1]} 0 ${cells[2]}`
  let offset = 0
  const blocks: Buffer[] = []
  const heads = arrays.map((a) => {
    const line = `<DataArray type="Float32" Name="${a.name}" NumberOfComponents="${a.components}" format="appended" offset="${offset}"/>`
    const body = Buffer.from(Float32Array.from(a.data).buffer)
    const len = Buffer.alloc(8)
    len.writeBigUInt64LE(BigInt(body.length))
    blocks.push(len, body)
    offset += 8 + body.length
    return line
  })
  const head = `<?xml version="1.0"?>\n<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n<ImageData WholeExtent="${extent}" Origin="${origin.join(' ')}" Spacing="${spacing.join(' ')}">\n<Piece Extent="${extent}">\n<CellData>\n${heads.join('\n')}\n</CellData>\n</Piece>\n</ImageData>\n<AppendedData encoding="raw">\n_`
  return Buffer.concat([Buffer.from(head, 'latin1'), ...blocks, Buffer.from('\n</AppendedData>\n</VTKFile>\n', 'latin1')])
}

const alpha = (shift: number) => Array.from({ length: 24 }, (_, i) => Math.fround(i / 24 + shift))
const U = Array.from({ length: 72 }, (_, i) => Math.fround(i * 0.1))
const mesh = (cells: number[]) => ({ kind: 'cartesian', bounds: { min: [-0.5, 0, 0], max: [0.5, 0.3, 0.4] }, cells, boundaries: { xmin: 'left', xmax: 'right', ymin: 'front', ymax: 'back', zmin: 'floor', zmax: 'roof' } })

beforeAll(async () => {
  ws = await fs.mkdtemp(path.join(os.tmpdir(), 'cfd-vti-'))
  for (const [name, cells] of [['tank', [4, 3, 2]], ['finer', [8, 6, 4]]] as const) {
    const out = path.join(ws, 'cases', `${name}_ultrafast`)
    await fs.mkdir(out, { recursive: true })
    await fs.writeFile(path.join(ws, 'cases', `${name}.jsonc`), JSON.stringify({ name, model: 'laminar', gravity: [0, 0, -9.81], mesh: mesh([...cells]), patches: [{ match: '.*', kind: 'wall' }], fluid: { nu: 1e-6 } }))
    for (const i of [0, 1]) await fs.writeFile(path.join(out, `${name}_000${i}.vti`), vti([4, 3, 2], [-0.5, 0, 0], [0.25, 0.1, 0.2], [{ name: 'alpha.LN2', components: 1, data: alpha(i / 100) }, { name: 'U', components: 3, data: U }, ...(name === 'finer' ? [{ name: 'open', components: 1, data: alpha(0) }] : [])]))
    await fs.writeFile(path.join(out, `${name}.pvd`), `<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n<Collection>\n<DataSet timestep="0" group="" part="0" file="${name}_0000.vti"/>\n<DataSet timestep="1.5" group="" part="0" file="${name}_0001.vti"/>\n</Collection>\n</VTKFile>\n`)
  }
  service = createDatasetService({ config: loadConfig({ CFD_WORKSPACE: ws, CFD_GUI_DIR: path.join(ws, 'gui'), CFD_DEMO: '1' }), workers: 0 })
})
afterAll(async () => {
  await service.close()
  await fs.rm(ws, { recursive: true, force: true })
})

describe('.vti results', () => {
  test('the folder and its .pvd: grid, walls, gravity, times and the numbers of the file', async () => {
    for (const rel of ['cases/tank_ultrafast', 'cases/tank_ultrafast/tank.pvd']) {
      const m = await service.whenReady((await service.open(rel)).datasetId)
      expect(m.source).toBe('cartesian')
      expect(m.grid!.dims).toEqual([4, 3, 2])
      expect(m.up).toBe('z')
      expect(m.surface.patches.map((p) => p.name)).toEqual(['left', 'right', 'front', 'back', 'floor', 'roof'])
      expect(m.times.map((t) => t.value)).toEqual([0, 1.5])
      expect(m.fields.map((f) => [f.name, f.components])).toEqual([['U', 3], ['alpha.LN2', 1]])
      expect(m.warnings).toEqual([])
      const at = await service.ensureField(m.id, 'alpha.LN2', 1)
      expect(f32((await service.blob(m.id, at.blob.key))!)).toEqual(alpha(0.01))
    }
  })

  test('the file has the word where the case states other cells, and a shaped tank says what "open" is', async () => {
    const m = await service.whenReady((await service.open('cases/finer_ultrafast')).datasetId)
    expect(m.grid!.dims).toEqual([4, 3, 2])
    expect(m.surface.patches.map((p) => p.name)).toEqual(['xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax'])
    expect(m.warnings.map((w) => w.en).join()).toContain('"open"')
    expect(m.warnings.map((w) => w.ko).join()).toContain('탱크 벽')
  })

  test('one file alone; a grid in pieces and a bad extent are refused by name', async () => {
    const file = path.join(ws, 'cases/tank_ultrafast/tank_0001.vti')
    const info = await readVtuInfo(file)
    expect(info).toMatchObject({ nCells: 24, image: { cells: [4, 3, 2], origin: [-0.5, 0, 0], spacing: [0.25, 0.1, 0.2] } })
    expect([...(await readVtuCellData(info, 'U')).data]).toEqual(U)
    const m = await service.whenReady((await service.open('cases/tank_ultrafast/tank_0001.vti')).datasetId)
    expect(m.times).toHaveLength(1)
    const text = (await fs.readFile(file)).toString('latin1')
    const bad = path.join(ws, 'bad.vti')
    await fs.writeFile(bad, Buffer.from(text.replace('<Piece Extent="0 4', '<Piece Extent="0 2'), 'latin1'))
    await expect(readVtuInfo(bad)).rejects.toThrow('split into pieces')
    await fs.writeFile(bad, Buffer.from(text.replace('WholeExtent="0 4', 'WholeExtent="0 0'), 'latin1'))
    await expect(readVtuInfo(bad)).rejects.toThrow('is not a grid of cells')
  })
})

test('two writes of one manifest at once both succeed (they shared a temporary name)', async () => {
  const store = new BlobStore({ dir: path.join(ws, 'store') })
  await Promise.all(Array.from({ length: 8 }, (_, i) => store.writeManifest({ id: 'a'.repeat(40), name: String(i) } as ViewerDataset)))
  expect((await store.readManifest('a'.repeat(40)))!.name).toBe('7')
})
