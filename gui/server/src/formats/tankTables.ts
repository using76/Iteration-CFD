// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// tankLoads.csv and tankPressures.csv of ofgpu-ultrafast (GUI-08): a row a step, a hundred thousand rows and hundreds of
// megabytes in a long run. A table is read once and then only where it grew; of every column a page shows, stretches of
// rows are kept by their least and largest value with their times, so a peak of a single step keeps its height.
import fsp from 'node:fs/promises'
import { tankHit, tankPeaks, type TankCurve, type TankHitRule, type TankImpact, type TankLoads, type TankPeak, type TankPressure } from '@cfd/shared'

/** Stretches of a curve: twice as many points at most. */
export const TANK_STRETCHES = 500
const CHUNK = 1 << 20

/** A column in at most TANK_STRETCHES stretches of equally many rows; when they are full, two become one. */
export class Envelope {
  private readonly lo = new Float64Array(TANK_STRETCHES)
  private readonly hi = new Float64Array(TANK_STRETCHES)
  private readonly tlo = new Float64Array(TANK_STRETCHES)
  private readonly thi = new Float64Array(TANK_STRETCHES)
  private parts = 0
  private rows = 0
  private size = 1
  private first: [number, number] | null = null
  private last: [number, number] = [0, 0]

  add(t: number, v: number): void {
    if (Number.isNaN(v)) return
    this.first ??= [t, v]
    this.last[0] = t
    this.last[1] = v
    if (this.parts && this.rows < this.size) {
      const p = this.parts - 1
      this.rows++
      if (v < this.lo[p]) {
        this.lo[p] = v
        this.tlo[p] = t
      } else if (v > this.hi[p]) {
        this.hi[p] = v
        this.thi[p] = t
      }
      return
    }
    if (this.parts === TANK_STRETCHES) {
      this.parts /= 2
      this.size *= 2
      for (let p = 0; p < this.parts; p++) {
        const [a, b] = [2 * p, 2 * p + 1]
        const [l, h] = [this.lo[b] < this.lo[a] ? b : a, this.hi[b] > this.hi[a] ? b : a]
        const [lo, tlo, hi, thi] = [this.lo[l], this.tlo[l], this.hi[h], this.thi[h]]
        this.lo[p] = lo
        this.tlo[p] = tlo
        this.hi[p] = hi
        this.thi[p] = thi
      }
    }
    const p = this.parts++
    this.rows = 1
    this.lo[p] = this.hi[p] = v
    this.tlo[p] = this.thi[p] = t
  }

  curve(): TankCurve {
    const [t, v]: [number[], number[]] = [[], []]
    // The curve begins and ends where the table does.
    if (this.first && this.first[0] < Math.min(this.tlo[0], this.thi[0])) [t[0], v[0]] = this.first
    for (let p = 0; p < this.parts; p++) {
      const pts: Array<[number, number]> = this.tlo[p] === this.thi[p] ? [[this.tlo[p], this.lo[p]]] : this.tlo[p] < this.thi[p] ? [[this.tlo[p], this.lo[p]], [this.thi[p], this.hi[p]]] : [[this.thi[p], this.hi[p]], [this.tlo[p], this.lo[p]]]
      for (const [x, y] of pts) {
        t.push(x)
        v.push(y)
      }
    }
    if (this.first && this.last[0] > t[t.length - 1]) {
      t.push(this.last[0])
      v.push(this.last[1])
    }
    return { t, v }
  }
}

/** A column of numbers that grows. */
export class Series {
  data = new Float64Array(1024)
  n = 0
  push(v: number): void {
    if (this.n === this.data.length) {
      const more = new Float64Array(2 * this.n)
      more.set(this.data)
      this.data = more
    }
    this.data[this.n++] = v
  }
}

export interface Sink<T> {
  /** Every number as Number() reads it, whatever its length; it costs about four times the time. */
  exact?: boolean
  /** The columns to read, by their place in the file. */
  wants: number[]
  /** A row: the wanted values in that order; NaN where the file has none. */
  row(v: Float64Array): void
  result(): T
}

/** One table on disk, read on from where it was read before; a file written anew is read from its start. */
class Table<T> {
  private at = 0
  private tail = Buffer.alloc(0)
  private rest = Buffer.alloc(0)
  private sink: Sink<T> | null = null
  private width = 0
  /** The lines of words before the columns, each begun with `#`. */
  private head: string[] = []
  private values = new Float64Array(0)
  /** For each column of the file its place among the wanted, or -1. */
  private place = new Int32Array(0)
  private busy: Promise<T | null> = Promise.resolve(null)
  rows = 0

  constructor(private readonly file: string, private readonly open: (columns: string[], head: string[]) => Sink<T>) {}

  read(): Promise<T | null> {
    this.busy = this.busy.catch(() => null).then(() => this.more())
    return this.busy
  }

  private async more(): Promise<T | null> {
    const f = await fsp.open(this.file, 'r')
    try {
      const { size } = await f.stat()
      // Is what was read still there? The bytes before the place say so.
      const before = Buffer.alloc(this.tail.length)
      if (size < this.at || (await f.read(before, 0, before.length, this.at - before.length)).bytesRead < before.length || !before.equals(this.tail)) {
        this.at = 0
        this.tail = this.rest = Buffer.alloc(0)
        this.sink = null
        this.head = []
        this.rows = 0
      }
      const buf = Buffer.allocUnsafe(Math.min(CHUNK, Math.max(size - this.at, 1)))
      while (this.at < size) {
        const { bytesRead } = await f.read(buf, 0, Math.min(buf.length, size - this.at), this.at)
        if (!bytesRead) break
        this.at += bytesRead
        const got = buf.subarray(0, bytesRead)
        this.tail = Buffer.concat([this.tail, got.subarray(-64)]).subarray(-64)
        this.take(this.rest.length ? Buffer.concat([this.rest, got]) : got)
      }
    } finally {
      await f.close()
    }
    return this.sink && this.rows ? this.sink.result() : null
  }

  /** Whole lines of `b`; the start of one that is still being written waits for its end. */
  private take(b: Buffer): void {
    let i = 0
    while (!this.sink) {
      const end = b.indexOf(10, i)
      if (end < 0) return void (this.rest = Buffer.from(b.subarray(i)))
      if (b[i] === 35) {
        this.head.push(b.toString('utf8', i + 1, end).trim())
        i = end + 1
        continue
      }
      const columns = b.toString('utf8', i, end).trim().split(',')
      this.sink = this.open(columns, this.head)
      this.width = columns.length
      this.place = new Int32Array(columns.length).fill(-1)
      this.sink.wants.forEach((c, k) => c >= 0 && (this.place[c] = k))
      this.values = new Float64Array(this.sink.wants.length)
      i = end + 1
    }
    const last = b.lastIndexOf(10)
    this.lines(b, i, last + 1)
    this.rest = Buffer.from(b.subarray(Math.max(last + 1, i)))
  }

  /**
   * Whole lines, read digit by digit: a table of a long run has tens of millions of cells, and most of them nobody asked
   * for. A number of 16 digits comes out as Number() reads it, a longer one within a unit or two of its last place, unless the sink asks for `exact`.
   */
  private lines(b: Buffer, i: number, end: number): void {
    const { place, values, width } = this
    const exact = this.sink!.exact === true
    let c = 0
    values.fill(NaN)
    while (i < end) {
      const k = c < width ? place[c] : -1
      let x = b[i]
      if (k >= 0) {
        const begin = i
        const minus = x === 45
        if (minus) x = b[++i]
        const from = i
        let [m, exp] = [0, 0]
        while (x >= 48 && x <= 57) {
          m = m * 10 + (x - 48)
          x = b[++i]
        }
        if (x === 46) {
          x = b[++i]
          const point = i
          while (x >= 48 && x <= 57) {
            m = m * 10 + (x - 48)
            x = b[++i]
          }
          exp = point - i
        }
        if (x === 101 && i > from) {
          x = b[++i]
          const less = x === 45
          if (less || x === 43) x = b[++i]
          let e = 0
          while (x >= 48 && x <= 57) {
            e = e * 10 + (x - 48)
            x = b[++i]
          }
          exp += less ? -e : e
        }
        const read = i > from
        const stop = i
        if (x === 13) x = b[++i]
        if (read && (x === 44 || x === 10)) {
          // One rounding of an exact number by an exact power of ten is the nearest double; anything else is read again.
          if (exact && (m >= 9007199254740992 || exp < -22 || exp > 22)) values[k] = Number(b.toString('latin1', begin, stop))
          else {
            const v = exp === 0 ? m : exp < 0 ? (exp >= -22 ? m / TENS[-exp] : m * 10 ** exp) : exp <= 22 ? m * TENS[exp] : m * 10 ** exp
            values[k] = minus ? -v : v
          }
        }
      }
      while (x !== 44 && x !== 10) x = b[++i]
      i++
      c++
      if (x === 10) {
        // A line with another number of cells is not one of the table's.
        if (c === width) {
          this.rows++
          this.sink!.row(values)
        }
        values.fill(NaN)
        c = 0
      }
    }
  }
}

/** Powers of ten that a double holds exactly. */
const TENS = Float64Array.from({ length: 23 }, (_, k) => 10 ** k)

const C = ['x', 'y', 'z'] as const
/** The size of a vector and when it was largest, with its parts then. */
class Largest {
  value = 0
  t = 0
  parts: [number, number, number] = [0, 0, 0]
  sum = 0
  see(t: number, v: Float64Array, at: number): number {
    const size = Math.sqrt(v[at] * v[at] + v[at + 1] * v[at + 1] + v[at + 2] * v[at + 2])
    this.sum += size
    if (size > this.value) [this.value, this.t, this.parts] = [size, t, [v[at], v[at + 1], v[at + 2]]]
    return size
  }
}

export interface LoadsRead {
  loads: Omit<TankLoads, 'source' | 'walls' | 'balance' | 'force' | 'moment'> & { force: TankPeak & { parts: TankLoads['force']['parts'] }; moment: TankPeak; walls: Array<Pick<TankLoads['walls'][number], 'name' | 'force'>> }
  /** Which of the largest values are a wave's hit; the walls in the order of `loads.walls`. */
  hits(rule: TankHitRule): { force: TankImpact; moment: TankImpact; walls: TankImpact[] }
  /** How the forces add up, from the table: over the worst stretch of `window` s and over the run. */
  balance(window: number | null): { worst: number | null; at: number | null; run: number } | null
}

function loadsSink(columns: string[]): Sink<LoadsRead> {
  const at = (name: string) => columns.indexOf(name)
  const names = columns.filter((c) => c.startsWith('Fx_')).map((c) => c.slice(3))
  const three = (head: string, tail = '') => C.map((c) => at(`${head}${c}${tail}`))
  const wants = [at('t'), ...three('F'), ...three('M'), ...three('frictionF'), ...three('balanceF'), at('gasPressureLeftOut'), ...names.flatMap((n) => three('F', `_${n}`))]
  const WALLS = 14
  const curves = Array.from({ length: 3 + 3 * names.length }, () => new Envelope())
  const [force, moment, friction] = [new Largest(), new Largest(), new Largest()]
  const gas = { first: NaN, last: NaN, least: Infinity, most: -Infinity }
  let rows = 0
  // The table gives no length of a step: it is the time to the next row.
  const [ts, off] = [new Series(), [new Series(), new Series(), new Series()]]
  const sizes = new Series()
  const [when, forces, moments, onWalls] = [new Series(), new Series(), new Series(), names.map(() => new Series())]
  return {
    wants,
    row(v) {
      const t = v[0]
      rows++
      for (let k = 0; k < 3; k++) curves[k].add(t, v[1 + k])
      for (let k = 0; k < 3 * names.length; k++) curves[3 + k].add(t, v[WALLS + k])
      const size = force.see(t, v, 1)
      when.push(t)
      forces.push(size)
      moments.push(moment.see(t, v, 4))
      onWalls.forEach((w, i) => {
        const at = WALLS + 3 * i
        w.push(Math.sqrt(v[at] * v[at] + v[at + 1] * v[at + 1] + v[at + 2] * v[at + 2]))
      })
      friction.see(t, v, 7)
      const p = v[13]
      if (!Number.isNaN(p)) {
        if (Number.isNaN(gas.first)) gas.first = p
        gas.last = p
        gas.least = Math.min(gas.least, p)
        gas.most = Math.max(gas.most, p)
      }
      if (!Number.isNaN(v[10])) {
        ts.push(t)
        sizes.push(size)
        for (let k = 0; k < 3; k++) off[k].push(v[1 + k] - v[10 + k])
      }
    },
    result: () => {
      const curve = (k: number) => [curves[k].curve(), curves[k + 1].curve(), curves[k + 2].curve()] as [TankCurve, TankCurve, TankCurve]
      return {
        loads: {
          rows, force: { value: force.value, t: force.t, parts: force.parts }, moment: { value: moment.value, t: moment.t } satisfies TankPeak,
          frictionShare: force.sum > 0 ? friction.sum / force.sum : 0, gasLeftOut: Number.isNaN(gas.first) ? null : { ...gas },
          whole: curve(0), walls: names.map((name, i) => ({ name, force: curve(3 + 3 * i) })),
        },
        hits: (rule) => {
          const hit = (p: Series) => tankHit(when.data, null, p.data, when.n, rule)
          return { force: hit(forces), moment: hit(moments), walls: onWalls.map(hit) }
        },
        balance(window) {
          let [time, scale, held, worst, end] = [0, 0, 0, 0, null as number | null]
          const [sum, all] = [[0, 0, 0], [0, 0, 0]]
          for (let i = 0; i + 1 < ts.n; i++) {
            const dt = ts.data[i + 1] - ts.data[i]
            time += dt
            held += dt
            scale += dt * sizes.data[i]
            for (let k = 0; k < 3; k++) {
              sum[k] += dt * off[k].data[i]
              all[k] += dt * off[k].data[i]
            }
            if (window !== null && held >= window) {
              const e = Math.hypot(...sum) / held
              if (end === null || e > worst) [worst, end] = [e, ts.data[i]]
              sum.fill(0)
              held = 0
            }
          }
          if (!(time > 0) || !(scale > 0)) return null
          return { worst: end === null ? null : (worst * time) / scale, at: end, run: Math.hypot(...all) / scale }
        },
      }
    },
  }
}

export interface PressuresRead {
  rows: number
  points(rule: TankHitRule): TankPressure[]
}

function pressuresSink(columns: string[]): Sink<PressuresRead> {
  const names = columns.filter((c) => c.startsWith('pGauge_')).map((c) => c.slice(7))
  const [t, dt] = [new Series(), new Series()]
  const own = names.map(() => ({ p: new Series(), curve: new Envelope() }))
  return {
    wants: [columns.indexOf('t'), columns.indexOf('dt'), ...names.map((n) => columns.indexOf(`pGauge_${n}`))],
    row(v) {
      t.push(v[0])
      dt.push(v[1])
      own.forEach((o, k) => {
        o.p.push(v[2 + k])
        o.curve.add(v[0], v[2 + k])
      })
    },
    result: () => ({ rows: t.n, points: (rule) => names.flatMap((name, k) => {
      const q = tankPeaks(t.data, dt.data, own[k].p.data, rule, t.n)
      return q ? [{ name, ...q, curve: own[k].curve.curve() }] : []
    }) }),
  }
}

/** The tables of the tanks looked at last. */
const KEPT = 12
const kept = new Map<string, Table<unknown>>()
export function table<T>(file: string, open: (columns: string[], head: string[]) => Sink<T>): Promise<T | null> {
  const old = kept.get(file) as Table<T> | undefined
  const q = old ?? new Table<T>(file, open)
  kept.delete(file)
  kept.set(file, q as Table<unknown>)
  if (kept.size > KEPT) kept.delete(kept.keys().next().value!)
  return q.read().catch(() => null)
}

/** tankLoads.csv as far as it is written; null when there is none. */
export const readLoads = (file: string): Promise<LoadsRead | null> => table(file, loadsSink)
/** tankPressures.csv likewise. */
export const readPressures = (file: string): Promise<PressuresRead | null> => table(file, pressuresSink)
