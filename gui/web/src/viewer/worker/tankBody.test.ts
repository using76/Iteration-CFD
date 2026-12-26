// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The liquid of a round tank that touches its block's sides is one closed body (GUI-03): no edge of it is open, and it
// holds the volume and stays inside the wall. A plate ends at the wall, at its own edges and at its holes.
import { describe, expect, it } from 'vitest'
import type { TypedArray } from '../data/BlobCache'
import { StructuredGrid, uniformNodes } from '../data/StructuredGrid'
import { runCompute } from './ops'
import type { ComputeRequest } from './protocol'

const [nx, ny, nz] = [36, 24, 24]
const R = 1.5
const x = uniformNodes(-3, 3, nx)
const y = uniformNodes(-R, R, ny)
const z = uniformNodes(0, 2 * R, nz)
const grid = new StructuredGrid({ dims: [nx, ny, nz], x, y, z })
/** A lying cylinder that fills the block's length and touches its two sides, roof and floor; half full. */
const open = new Float32Array(grid.cellCount)
const alpha = new Float32Array(grid.cellCount)
for (let k = 0; k < nz; k++)
  for (let j = 0; j < ny; j++) {
    let n = 0
    for (let a = 0; a < 8; a++) for (let b = 0; b < 8; b++) if (Math.hypot(y[j] + ((a + 0.5) / 8) * 0.125, z[k] + ((b + 0.5) / 8) * 0.125 - R) < R) n++
    for (let i = 0; i < nx; i++) {
      const c = i + nx * (j + ny * k)
      open[c] = n / 64
      alpha[c] = n > 0 && k < nz / 2 ? 1 : 0
    }
  }
const blobs: Record<string, TypedArray> = { x, y, z, open, alpha }
const run = (r: Record<string, unknown>) => {
  const out = runCompute({ grid: { dims: [nx, ny, nz], x: 'x', y: 'y', z: 'z' }, ...r } as unknown as ComputeRequest, (key) => blobs[key])
  if (out.op !== 'iso') throw new Error(out.op)
  return out
}
const ref = (key: string) => ({ key, components: 1, component: null })

function body(p: Float32Array): { openEdges: number; volume: number; area: number } {
  const ids = new Map<string, number>()
  const id = (o: number) => {
    const key = [0, 1, 2].map((c) => Math.round(p[o + c] * 1e4)).join()
    return ids.get(key) ?? (ids.set(key, ids.size), ids.size - 1)
  }
  const edges = new Map<string, number>()
  let volume = 0
  let area = 0
  for (let o = 0; o < p.length; o += 9) {
    const v = [id(o), id(o + 3), id(o + 6)]
    for (let e = 0; e < 3; e++) {
      const [a, b] = [v[e], v[(e + 1) % 3]]
      if (a !== b) edges.set(a < b ? `${a},${b}` : `${b},${a}`, (edges.get(a < b ? `${a},${b}` : `${b},${a}`) ?? 0) + (a < b ? 1 : -1))
    }
    const [a, b, c] = [p.subarray(o, o + 3), p.subarray(o + 3, o + 6), p.subarray(o + 6, o + 9)]
    volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6
    const [u, w] = [[0, 1, 2].map((i) => b[i] - a[i]), [0, 1, 2].map((i) => c[i] - a[i])]
    area += 0.5 * Math.hypot(u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0])
  }
  return { openEdges: [...edges.values()].filter((n) => n !== 0).length, volume: Math.abs(volume), area }
}

describe('a round tank that touches the block', () => {
  it('its liquid is closed, holds half the tank and stays inside the wall', () => {
    const iso = run({ op: 'iso', field: ref('alpha'), values: [0.5], within: ref('open'), closed: true })
    const b = body(iso.positions)
    expect(b.openEdges).toBe(0)
    const half = (Math.PI * R * R * 6) / 2
    expect(Math.abs(b.volume / half - 1)).toBeLessThan(0.01)
    for (let o = 0; o < iso.positions.length; o += 3) {
      // Also where the wall touches the block's side, floor and roof: no flat band there.
      expect(Math.hypot(iso.positions[o + 1], iso.positions[o + 2] - R)).toBeLessThan(R + 0.1 * 0.125)
      expect(iso.positions[o + 2]).toBeLessThanOrEqual(R + 1e-5)
      expect(Math.hypot(iso.normals[o], iso.normals[o + 1], iso.normals[o + 2])).toBeCloseTo(1, 4)
    }
    // The surface is level up to the wall: its normal points down into the liquid there too.
    for (let o = 0; o < iso.positions.length; o += 9) if ([2, 5, 8].every((c) => Math.abs(iso.positions[o + c] - R) < 1e-5) && Math.abs(iso.positions[o + 1]) < 1) expect(iso.normals[o + 2]).toBeLessThan(-0.99)
  })

  it('its wall is a closed shell of the tank, not of the block', () => {
    const b = body(run({ op: 'iso', field: ref('open'), values: [0.5], within: ref('open'), closed: true }).positions)
    expect(b.openEdges).toBe(0)
    expect(Math.abs(b.volume / (Math.PI * R * R * 6) - 1)).toBeLessThan(0.01)
  })

  it('a plate reaches the wall, stops at its edges and has its holes', () => {
    const plate = (c: Record<string, unknown>) => body(run({ op: 'plate', axis: 0, position: 0, min: null, max: null, holes: [], within: ref('open'), ...c }).positions).area
    const disc = Math.PI * R * R
    expect(Math.abs(plate({}) / disc - 1)).toBeLessThan(0.01)
    expect(Math.abs(plate({ holes: [{ centre: [0, 0, 1.5], radius: 0.3 }] }) / (disc - Math.PI * 0.09) - 1)).toBeLessThan(0.01)
    expect(plate({ min: [0, -0.5, 1], max: [0, 0.5, 1.7] })).toBeCloseTo(0.7, 4)
    expect(plate({ min: [0, -0.5, 1], max: [0, 0.5, 1.7], holes: [{ min: [0, -0.1, 1.2], max: [0, 0.1, 1.4] }] })).toBeCloseTo(0.66, 2)
    expect(plate({ axis: 2, within: null, position: 1 })).toBeCloseTo(18, 3)
  })
})
