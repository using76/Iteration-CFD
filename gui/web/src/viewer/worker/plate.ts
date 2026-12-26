// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// A baffle of a tank as triangles (GUI-03): the rectangle it is given, or all of the block, less its holes and what is
// outside the tank. The outline is where the least of the distances to those edges is zero.
import type { Axis, StructuredGrid } from '../data/StructuredGrid'
import { WHOLE, type IsoSurface } from './marchingCubes'
import type { ComputeRequest } from './protocol'

const MAX_LINES = 400

export function plateMesh(grid: StructuredGrid, p: Pick<Extract<ComputeRequest, { op: 'plate' }>, 'axis' | 'position' | 'min' | 'max' | 'holes'>, within: Float32Array | null): IsoSurface {
  const [u, v] = [((p.axis + 1) % 3) as Axis, ((p.axis + 2) % 3) as Axis]
  const cell = Math.min(...([u, v] as const).map((a) => (grid.max[a] - grid.min[a]) / grid.dims[a]))
  // Lines run exactly from edge to edge, so only the wall and the holes are cut.
  const lines = ([u, v] as const).map((a) => {
    const lo = Math.max(grid.min[a], p.min ? p.min[a] : -Infinity)
    const hi = Math.min(grid.max[a], p.max ? p.max[a] : Infinity)
    const n = Math.max(2, Math.min(MAX_LINES, Math.ceil(((hi - lo) / cell) * 4)))
    return hi > lo ? Array.from({ length: n + 1 }, (_, i) => lo + ((hi - lo) * i) / n) : []
  })
  // How far past the last cell centre, 1 at the block's side: there the wall is where closedBody has it.
  const beyond = (axis: Axis, x: number): number => {
    const c = grid.centers[axis]
    return Math.max(0, (c[0] - x) / (c[0] - grid.min[axis]), (x - c[c.length - 1]) / (grid.max[axis] - c[c.length - 1]))
  }
  const positions: number[] = []
  const at = [0, 0, 0]
  const share = [0]
  at[p.axis] = p.position
  const inside = (a: number, b: number): number => {
    at[u] = a
    at[v] = b
    let s = cell
    if (within) {
      s = -cell
      if (grid.sampleTrilinear(within, 1, at[0], at[1], at[2], share)) s = (share[0] - 0.5 - (share[0] < WHOLE ? 0.5 * Math.max(beyond(u, a), beyond(v, b)) : 0)) * cell
    }
    for (const h of p.holes) s = Math.min(s, 'radius' in h ? Math.hypot(a - h.centre[u], b - h.centre[v]) - h.radius : Math.max(h.min[u] - a, a - h.max[u], h.min[v] - b, b - h.max[v]))
    return s
  }
  type Corner = [number, number, number]
  const emit = (tri: Corner[]) => {
    const kept: Corner[] = []
    for (let i = 0; i < 3; i++) {
      const [a, b] = [tri[i], tri[(i + 1) % 3]]
      if (a[2] >= 0) kept.push(a)
      if (a[2] >= 0 !== b[2] >= 0) {
        const t = a[2] / (a[2] - b[2])
        kept.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 0])
      }
    }
    for (let i = 1; i + 1 < kept.length; i++)
      for (const c of [kept[0], kept[i], kept[i + 1]]) {
        at[u] = c[0]
        at[v] = c[1]
        positions.push(at[0], at[1], at[2])
      }
  }
  const [us, vs] = lines
  let below: Corner[] = us.map((a) => [a, vs[0], vs.length ? inside(a, vs[0]) : 0])
  for (let j = 1; j < vs.length; j++) {
    const above: Corner[] = us.map((a) => [a, vs[j], inside(a, vs[j])])
    for (let i = 0; i + 1 < us.length; i++) {
      emit([below[i], below[i + 1], above[i + 1]])
      emit([below[i], above[i + 1], above[i]])
    }
    below = above
  }
  const normals = new Float32Array(positions.length)
  for (let o = p.axis; o < normals.length; o += 3) normals[o] = 1
  return { positions: Float32Array.from(positions), normals, triangleCount: positions.length / 9 }
}
