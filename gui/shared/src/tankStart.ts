// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The temperatures a case starts from (GUI-17), as ofgpu-ultrafast lays them out on its cells: `initial` with a list of
// boxes, the last box that states a value counting, and in a cell that edges cut the mean over what it holds of a phase
// (`superheats`, ultrafast-mode/src/case.rs), and the wet cells as it looks for liquid that is too warm (`may_boil`,
// solver.rs). A tank's whole warm gas can stand in such boxes, so one number of them says nothing of the liquid.
import { isNum, isObj, obj, type Json } from './tankJson'

type V3 = [number, number, number]
const isV3 = (v: unknown): v is V3 => Array.isArray(v) && v.length === 3 && v.every(isNum)
const XYZ = ['x', 'y', 'z']

/** The boxes of `initial.regions` that state a temperature. */
export const tankWarmRegions = (json: unknown): number => {
  const all = obj(obj(json).initial).regions
  return Array.isArray(all) ? all.filter((r) => isNum(obj(r).T)).length : 0
}

export interface TankStartLayer {
  /** Mean temperature of the liquid in the cell, K. */
  T: number
  /** Below the middle of the uppermost cell that is wet, m. */
  depth: number
}
export interface TankStartHeat {
  /** The liquid of every temperature there is, where it lies highest; from the top down. */
  liquid: TankStartLayer[]
  /** Mean of the gas, K; null in a full tank. */
  gasT: number | null
}

interface Class {
  /** Of the cells with the same pieces the one nearest to the tank's middle: the tank narrows to all sides from there, so no other of them is more open. */
  cell: number
  n: number
  pieces: Array<{ share: number; in: boolean[] }>
}

/** How much of a cell the tank leaves open, 0 to 1, by a grid of points where its wall may cut it. */
function openShare(tank: Json, min: V3, max: V3, lo: V3, h: V3): number {
  if (tank.shape !== 'cylinder' && tank.shape !== 'sphere') return 1
  const r = Number(tank.radius)
  const c = isV3(tank.centre) ? tank.centre : (min.map((v, d) => (v + max[d]) / 2) as V3)
  const a = tank.shape === 'sphere' ? -1 : XYZ.indexOf(String(tank.axis))
  const half = isNum(tank.length) ? tank.length / 2 : Infinity
  const heads = tank.heads
  const depth = heads === 'hemisphere' ? r : isObj(heads) && isNum(heads.ellipsoid) ? heads.ellipsoid : 0
  const inside = (x: number[]): boolean => {
    const q = x.map((v, d) => v - c[d])
    if (a < 0) return q.reduce((s, v) => s + v * v, 0) <= r * r
    const round = q.reduce((s, v, d) => s + (d === a ? 0 : v * v), 0) / (r * r)
    const past = Math.abs(q[a]) - half
    return past <= 0 ? round <= 1 : depth > 0 && round + (past / depth) ** 2 <= 1
  }
  const corners = [0, 1, 2, 3, 4, 5, 6, 7].filter((i) => inside(lo.map((v, d) => v + ((i >> d) & 1) * h[d])))
  if (corners.length === 8) return 1
  const m = 8
  let n = 0
  for (let i = 0; i < m ** 3; i++) if (inside([i % m, Math.floor(i / m) % m, Math.floor(i / m / m)].map((v, d) => lo[d] + ((v + 0.5) / m) * h[d]))) n++
  return n / m ** 3
}

/** What the cells of the case hold at the start; null for a case whose mesh, gravity or start is not plain. */
export function tankStart(json: unknown): TankStartHeat | null {
  const doc = obj(json)
  const mesh = obj(doc.mesh)
  const { min, max } = obj(mesh.bounds) as { min?: unknown; max?: unknown }
  const cells = mesh.cells
  const g = obj(doc.physics).gravity
  const init = obj(doc.initial)
  if (mesh.kind !== 'cartesian' || !isV3(min) || !isV3(max) || !isV3(cells) || !isV3(g) || !isNum(init.alpha) || !isNum(init.T)) return null
  if (!cells.every((n) => Number.isInteger(n) && n > 0 && n <= 4096)) return null
  const up = g.findIndex((v) => v !== 0)
  if (up < 0 || g.some((v, d) => d !== up && v !== 0)) return null
  const regions = (Array.isArray(init.regions) ? init.regions : []).map(obj).filter((r) => isNum(r.alpha) || isNum(r.T))
  const boxes = regions.map((r) => obj(r.box))
  if (!boxes.every((b) => isV3(b.min) && isV3(b.max)) || regions.length > 64) return null
  const h = min.map((v, d) => (max[d] - v) / cells[d]) as V3
  const tank = obj(obj(doc.vof).tank)
  const middle = isV3(tank.centre) ? tank.centre : min.map((v, d) => (v + max[d]) / 2)

  // Along each axis the cells whose pieces are the same, as one.
  const classes = [0, 1, 2].map((d) => {
    const found = new Map<string, Class>()
    const to = (i: number) => Math.abs(min[d] + (i + 0.5) * h[d] - middle[d])
    for (let i = 0; i < cells[d]; i++) {
      const cut = [0, 1]
      for (const b of boxes) for (const e of [(b.min as V3)[d], (b.max as V3)[d]]) {
        const x = (e - min[d]) / h[d] - i
        if (x > 1e-9 && x < 1 - 1e-9) cut.push(x)
      }
      cut.sort((a, b) => a - b)
      const pieces = cut.slice(1).flatMap((x, k) => {
        const at = min[d] + (i + 0.5 * (cut[k] + x)) * h[d]
        return x > cut[k] ? [{ share: x - cut[k], in: boxes.map((b) => (b.min as V3)[d] <= at && at <= (b.max as V3)[d]) }] : []
      })
      // Up the tank every layer is one of its own.
      const key = d === up ? String(i) : JSON.stringify(pieces)
      const had = found.get(key)
      if (!had) found.set(key, { cell: i, n: 1, pieces })
      else {
        had.n++
        if (to(i) < to(had.cell)) had.cell = i
      }
    }
    return [...found.values()]
  })

  // Hundreds of boxes side by side are for the program alone.
  if (classes.reduce((n, c) => n * c.length, 1) * (regions.length + 1) > 4e6) return null
  const last = (key: 'alpha' | 'T', held: boolean[]): number => {
    for (let r = regions.length - 1; r >= 0; r--) if (held[r] && isNum(regions[r][key])) return regions[r][key] as number
    return init[key] as number
  }
  const layers: Array<{ T: number; at: number }> = []
  let [heat, room] = [0, 0]
  for (const x of classes[0]) for (const y of classes[1]) for (const z of classes[2]) {
    const sums = [0, 0, 0, 0]
    for (const p of x.pieces) for (const q of y.pieces) for (const s of z.pieces) {
      const held = regions.map((_, r) => p.in[r] && q.in[r] && s.in[r])
      const [share, a, T] = [p.share * q.share * s.share, last('alpha', held), last('T', held)]
      sums[0] += share * a * T
      sums[1] += share * a
      sums[2] += share * (1 - a) * T
      sums[3] += share * (1 - a)
    }
    const at: V3 = [x.cell, y.cell, z.cell]
    const open = openShare(tank, min, max, at.map((i, d) => min[d] + i * h[d]) as V3, h)
    const n = x.n * y.n * z.n * open
    ;[heat, room] = [heat + n * sums[2], room + n * sums[3]]
    if (sums[1] * open > 0.5) layers.push({ T: sums[0] / sums[1], at: -Math.sign(g[up]) * (min[up] + (at[up] + 0.5) * h[up]) })
  }
  layers.sort((a, b) => b.at - a.at || b.T - a.T)
  const seen = new Set<number>()
  const liquid = layers.flatMap(({ T, at }) => {
    const key = Number(T.toPrecision(9))
    return seen.has(key) ? [] : (seen.add(key), [{ T, depth: layers[0].at - at }])
  })
  return { liquid, gasT: room > 0 ? heat / room : null }
}
