// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The racks of a data-centre room (GUI-24, C626): the twelve edges of each box, and names that do not cover each other.
import { describe, expect, it } from 'vitest'
import { boxEdges, nameHeight } from './RackLayer'

type V = [number, number, number]
const box = (x: number, y = 0): { min: V; max: V } => ({ min: [x, y, 0], max: [x + 0.6, y + 1.2, 2] })

describe('a rack in the 3-D view', () => {
  it('is the twelve edges of its box: four along each axis, every corner in three of them', () => {
    const { min, max } = box(1)
    const p = boxEdges(min, max)
    expect(p).toHaveLength(12 * 2 * 3)
    const at = (i: number) => p.slice(3 * i, 3 * i + 3)
    const along = [0, 0, 0]
    const corners = new Map<string, number>()
    for (let e = 0; e < 12; e++) {
      const [a, b] = [at(2 * e), at(2 * e + 1)]
      const moved = [0, 1, 2].filter((k) => a[k] !== b[k])
      expect(moved).toHaveLength(1)
      along[moved[0]]++
      for (const c of [a, b]) corners.set(c.join(), (corners.get(c.join()) ?? 0) + 1)
    }
    expect(along).toEqual([4, 4, 4])
    expect([corners.size, ...new Set(corners.values())]).toEqual([8, 3])
  })
  it('has a name as high as the room allows, and lower where the next rack stands close', () => {
    // 4 times as wide as high, 25 m across the room: 1 m high at the most.
    expect(nameHeight([box(0)], [4], 2, 25)).toBeCloseTo(1)
    expect(nameHeight([box(0), box(10)], [4, 4], 2, 25)).toBeCloseTo(1)
    // 0.8 m from middle to middle: the two halves together are narrower than that.
    const h = nameHeight([box(0), box(0.8), box(10)], [4, 6, 4], 2, 25)
    expect(0.5 * (4 + 6) * h).toBeLessThan(0.8)
    expect(0.5 * (4 + 6) * h).toBeGreaterThan(0.7)
    // One above another: apart as seen, whatever their plan.
    const upper = { min: [0, 0, 2.2] as V, max: [0.6, 1.2, 4.2] as V }
    expect(nameHeight([box(0), upper], [4, 4], 2, 25)).toBeCloseTo(1)
  })
})
