// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Whether a polyMesh is a full box of cells with faces along the axes (GUI-20; SPEC-LIT 141.13). The counts of a box of
// nx by ny by nz cells rule out nearly every other mesh by the first lines of `owner`; where they fit, the points are read
// for as many places on each axis. What it finds is kept while the file of the points stays the same.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { parseBoundaryText, readOwnerHeaderNote } from './polymesh.js'

export interface BoxMesh {
  box: boolean
  /** It has a cyclic pair of patches. */
  cyclic: boolean
  cells: [number, number, number] | null
}
const kept = new Map<string, { size: number; mtimeMs: number; cells: [number, number, number] | null }>()
const CHUNK = 1 << 20

/** The places of the points on each axis; null as soon as an axis has more than `most`, or the file is no list of points. */
async function placesOf(file: string, nPoints: number, most: number): Promise<[number, number, number] | null> {
  const fh = await fsp.open(file, 'r')
  const seen = [new Set<number>(), new Set<number>(), new Set<number>()]
  try {
    const buf = Buffer.allocUnsafe(CHUNK)
    let [rest, count, begun] = ['', 0, false]
    for (;;) {
      const { bytesRead } = await fh.read(buf, 0, CHUNK, null)
      let text = rest + buf.toString('latin1', 0, bytesRead)
      if (!begun) {
        if (/\bformat\s+binary\b/.test(text)) return null
        const m = /(?:^|\n)\s*\d+\s*\(/.exec(text)
        if (!m) {
          if (!bytesRead || text.length > 1 << 16) return null
          rest = text
          continue
        }
        begun = true
        text = text.slice(m.index + m[0].length)
      }
      const end = bytesRead ? text.lastIndexOf(')') + 1 : text.length
      const points = /\(\s*([^\s()]+)\s+([^\s()]+)\s+([^\s()]+)\s*\)/g
      points.lastIndex = 0
      const part = text.slice(0, end)
      for (let m = points.exec(part); m; m = points.exec(part)) {
        count++
        for (let a = 0; a < 3; a++) {
          seen[a].add(Number(m[a + 1]))
          if (seen[a].size > most) return null
        }
      }
      rest = text.slice(end)
      if (!bytesRead) break
      // Other requests go on between two pieces of a large file.
      await new Promise((go) => setImmediate(go))
    }
    return count === nPoints && !seen.some((s) => s.has(NaN)) ? [seen[0].size, seen[1].size, seen[2].size] : null
  } finally {
    await fh.close()
  }
}

/** `dir`: the folder of the polyMesh. Null where it cannot be read. */
export async function boxMesh(dir: string): Promise<BoxMesh | null> {
  try {
    const cyclic = parseBoundaryText(await fsp.readFile(path.join(dir, 'boundary'), 'utf8')).some((p) => /cyclic/i.test(p.type))
    const { nPoints, nCells, nInternalFaces } = await readOwnerHeaderNote(dir)
    // Of a box: nInternal = 3 e3 - e2 and nPoints = e3 + e2 + e1 + 1, with e1 = nx + ny + nz, e2 = nx ny + ny nz + nz nx, e3 = nCells.
    const e2 = 3 * nCells - nInternalFaces
    const e1 = nPoints - nCells - e2 - 1
    if (!(nCells > 0 && e1 >= 3 && e2 >= 3 && e1 * e1 >= 3 * e2 && e2 * e2 >= 3 * e1 * nCells)) return { box: false, cyclic, cells: null }
    const file = path.join(dir, 'points')
    const { size, mtimeMs } = await fsp.stat(file)
    let of = kept.get(file)
    if (!of || of.size !== size || of.mtimeMs !== mtimeMs) {
      const n = await placesOf(file, nPoints, e1 - 1)
      const c = n?.map((v) => v - 1) as [number, number, number] | undefined
      of = { size, mtimeMs, cells: c && c[0] * c[1] * c[2] === nCells && c[0] + c[1] + c[2] === e1 && c[0] * c[1] + c[1] * c[2] + c[2] * c[0] === e2 ? c : null }
      if (kept.size > 200) kept.clear()
      kept.set(file, of)
    }
    return { box: of.cells !== null, cyclic, cells: of.cells }
  } catch {
    return null
  }
}
