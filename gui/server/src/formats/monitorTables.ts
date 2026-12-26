// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// probes.csv and forces.csv of the flow programs (GUI-13; SPEC-LIT §166): their lines of words read into what a page can
// say, every column as a curve that keeps its peaks (tankTables.ts), and its mean, extremes and frequency.
import { monitorUnit, type MonitorCurve, type MonitorEntry, type MonitorStats, type MonitorTable } from '@cfd/shared'
import { Envelope, Series, table, type Sink } from './tankTables.js'

type Read = (from: number | null) => Omit<MonitorTable, 'source'>

const numbers = (s: string) => s.trim().split(/\s+/).map(Number)
/** A swing whose periods differ by more than this share of their mean is none. */
const REGULAR = 0.25

/** Time between upward passages of the mean; one counts when the curve has been half a deviation below and gets as far above. */
function swingOf(t: Float64Array, v: Float64Array, i0: number, n: number, mean: number, deviation: number): MonitorStats['swing'] {
  if (!(deviation > 1e-9 * Math.max(Math.abs(mean), Number.MIN_VALUE))) return null
  const [lo, hi] = [mean - deviation / 2, mean + deviation / 2]
  const at: number[] = []
  let [below, passed, last] = [false, NaN, -1]
  for (let i = i0; i < n; i++) {
    const y = v[i]
    if (Number.isNaN(y)) continue
    if (y <= lo) [below, passed] = [true, NaN]
    if (below && last >= 0 && v[last] < mean && y >= mean) passed = t[last] + ((mean - v[last]) / (y - v[last])) * (t[i] - t[last])
    if (below && y >= hi) {
      at.push(passed)
      below = false
    }
    last = i
  }
  const periods = at.length - 1
  if (periods < 2) return null
  const whole = at[periods] - at[0]
  const one = whole / periods
  if (!(one > 0)) return null
  let off = 0
  for (let i = 0; i < periods; i++) off += (at[i + 1] - at[i] - one) ** 2
  return Math.sqrt(off / periods) > REGULAR * one ? null : { frequency: 1 / one, periods }
}

function statsOf(ts: Series, vs: Series, steady: boolean, from: number | null): MonitorStats | null {
  const [t, v, n] = [ts.data, vs.data, vs.n]
  let i0 = 0
  if (from !== null) while (i0 < n && t[i0] < from) i0++
  let [rows, sum, area, first, last] = [0, 0, 0, -1, -1]
  const [least, most] = [{ value: Infinity, t: 0 }, { value: -Infinity, t: 0 }]
  // Over time every stretch between two rows stands with the mean of its ends; over iterations every row counts once.
  for (let i = i0; i < n; i++) {
    const y = v[i]
    if (Number.isNaN(y)) continue
    if (y < least.value) [least.value, least.t] = [y, t[i]]
    if (y > most.value) [most.value, most.t] = [y, t[i]]
    if (last >= 0) area += ((v[last] + y) / 2) * (t[i] - t[last])
    else first = i
    sum += y
    rows++
    last = i
  }
  if (!rows) return null
  const span = t[last] - t[first]
  const mean = steady || !(span > 0) ? sum / rows : area / span
  let off = 0
  for (let i = i0; i < n; i++) if (!Number.isNaN(v[i])) off += (v[i] - mean) ** 2
  return { rows, mean, least, most, last: { value: v[last], t: t[last] }, swing: steady ? null : swingOf(t, v, i0, n, mean, Math.sqrt(off / rows)) }
}

interface Column extends Pick<MonitorCurve, 'column' | 'quantity' | 'part' | 'unit'> {
  at: number
  /** The place of what is taken from it: a pressure is the whole less the friction. */
  less?: number
}

const PARTS = ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz'] as const

/** A line that describes an entry, `name: words`, once its name is known to be one. */
const POINT = /^([A-Za-z0-9_]+): at \(([^)]*)\), every (\d+) step\(s\); (.*)$/
const WALLS = /^([A-Za-z0-9_]+): patches (.*); moment about \(([^)]*)\); every (\d+) step\(s\); pressure: (.*)$/
const COEFFICIENTS = /^([A-Za-z0-9_]+): Cd Cl Cm with U (\S+), area (\S+), length (\S+?),? (?:rho (\S+), |per density.*?)drag \(([^)]*)\), lift \(([^)]*)\)/

function monitorSink(columns: string[], head: string[]): Sink<Read> {
  const first = /^(probes|forces)\b.* of (ofgpu-[a-z-]+), SPEC-LIT 166 \((single|f64) build\)/.exec(head[0] ?? '')
  const kind = first?.[1] === 'forces' || columns.some((c) => c.startsWith('frictionFx_')) ? 'forces' : 'probes'
  const program = first?.[2] ?? ''
  const words = head.find((l) => l.startsWith('frame: ')) ?? ''
  const frame = /tank/.test(words) ? 'tank' : /walls move/.test(words) ? 'walls' : /fixed/.test(words) ? 'fixed' : null
  const perDensity = head.some((l) => l.startsWith('unit: force / density'))
  const steady = columns[0] === 'iteration'
  const entries: Array<{ entry: Omit<MonitorEntry, 'curves'>; columns: Column[] }> = []
  const place = (name: string) => columns.indexOf(name)
  const none = { patches: null, about: null, pressure: null, reference: null, point: null, cellOnly: [] as string[] }
  for (const line of head) {
    const p = kind === 'probes' ? POINT.exec(line) : null
    if (p) {
      const fields = p[4].split(', ').map((f) => /^(\S+) (.*)$/.exec(f)).filter((f) => f !== null).map((f) => ({ name: f[1], cell: f[2].startsWith('the cell') }))
      entries.push({
        entry: { ...none, name: p[1], point: numbers(p[2]), interval: Number(p[3]), cellOnly: fields.filter((f) => f.cell).map((f) => f.name) },
        columns: fields.flatMap((f) => (f.name === 'U' ? ['Ux', 'Uy', 'Uz'] : [f.name]).map((q): Column => ({ column: `${q}_${p[1]}`, quantity: q, part: null, unit: monitorUnit(f.name, program), at: place(`${q}_${p[1]}`) }))),
      })
    }
    const w = kind === 'forces' ? WALLS.exec(line) : null
    if (w) {
      const [name, said] = [w[1], w[5]]
      const pressure = said.startsWith('none') ? 'none' : /^the gauge pressure/.test(said) ? 'gauge' : /with the column|g_eff\.x/.test(said) ? 'whole' : 'solver'
      const cols = PARTS.flatMap((q): Column[] => {
        const unit = q.startsWith('F') ? (perDensity ? 'm⁴/s²' : 'N') : perDensity ? 'm⁵/s²' : 'N·m'
        const [all, friction] = [`${q}_${name}`, `friction${q}_${name}`]
        // Of a program without a pressure the whole is the friction.
        if (pressure === 'none') return [{ column: friction, quantity: q, part: 'friction', unit, at: place(friction) }]
        return [
          { column: all, quantity: q, part: 'all', unit, at: place(all) },
          { column: `pressure${q}_${name}`, quantity: q, part: 'pressure', unit, at: place(all), less: place(friction) },
          { column: friction, quantity: q, part: 'friction', unit, at: place(friction) },
        ]
      })
      entries.push({ entry: { ...none, name, patches: w[2].split(' ').filter(Boolean), about: numbers(w[3]), interval: Number(w[4]), pressure }, columns: cols })
    }
    const c = kind === 'forces' ? COEFFICIENTS.exec(line) : null
    const of = c && entries.find((e) => e.entry.name === c[1])
    if (c && of) {
      of.entry.reference = { U: Number(c[2]), area: Number(c[3]), length: Number(c[4]), rho: c[5] === undefined ? null : Number(c[5]), drag: numbers(c[6]), lift: numbers(c[7]) }
      of.columns.push(...(['Cd', 'Cl', 'Cm'] as const).map((q): Column => ({ column: `${q}_${c[1]}`, quantity: q, part: null, unit: '', at: place(`${q}_${c[1]}`) })))
    }
  }
  const all = entries.flatMap((e) => (e.columns = e.columns.filter((c) => c.at >= 0 && (c.less === undefined || c.less >= 0))))
  const wants = [0, ...new Set(all.flatMap((c) => [c.at, ...(c.less === undefined ? [] : [c.less])]))]
  const slot = new Map(wants.map((c, k) => [c, k]))
  const own = all.map((c) => ({ a: slot.get(c.at)!, b: c.less === undefined ? -1 : slot.get(c.less)!, v: new Series(), curve: new Envelope() }))
  const place2 = new Map(all.map((c, k) => [c, own[k]]))
  const time = new Series()
  const figures = new Map<number, { rows: number; from: number | null; stats: MonitorStats | null }>()
  return {
    exact: true,
    wants,
    row(v) {
      const t = v[0]
      time.push(t)
      for (const o of own) {
        const y = o.b < 0 ? v[o.a] : v[o.a] - v[o.b]
        o.v.push(y)
        o.curve.add(t, y)
      }
    },
    result: () => (from) => ({
      kind, program, single: first?.[3] === 'single', steady, frame, perDensity, rows: time.n, reached: time.n ? time.data[time.n - 1] : 0,
      entries: entries.map(({ entry, columns: cols }) => ({
        ...entry,
        curves: cols.map((c): MonitorCurve => {
          const o = place2.get(c)!
          const k = own.indexOf(o)
          let f = figures.get(k)
          if (!f || f.rows !== time.n || f.from !== from) figures.set(k, (f = { rows: time.n, from, stats: statsOf(time, o.v, steady, from) }))
          return { column: c.column, quantity: c.quantity, part: c.part, unit: c.unit, ...o.curve.curve(), stats: f.stats }
        }),
      })),
    }),
  }
}

/** A table as far as it is written, with the figures of its rows from `from` on; null when there is none. */
export async function readMonitorTable(file: string, from: number | null): Promise<Omit<MonitorTable, 'source'> | null> {
  const read = await table<Read>(file, monitorSink)
  return read && read(from)
}
