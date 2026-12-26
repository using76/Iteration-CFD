// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// One plot of the tank's results: lines against a common x with a crosshair that
// reads the nearest row of each table. The numbers are those of the tables; the
// only arithmetic is a factor named in the unit (kg/s to kg/h).
import { useState } from 'react'
import { shown } from './fields'

export interface PlotLine {
  name: string
  /** Colour by the program, dashes for the other tank. */
  kind: 'fast' | 'accurate'
  other: boolean
  x: readonly (number | null)[]
  y: readonly (number | null)[]
}

const W = 440
const H = 190
const PAD = { left: 56, right: 12, top: 10, bottom: 34 }

/** Steps of 1, 2 or 5 that give about `n` ticks inside lo..hi. */
export function ticks(lo: number, hi: number, n: number): number[] {
  const raw = (hi - lo) / n
  if (!(raw > 0)) return [lo]
  const p = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw * 0.999)!
  const out: number[] = []
  for (let i = Math.ceil(lo / step - 1e-9); i * step <= hi + 1e-9 * step; i++) out.push(Number((i * step).toPrecision(12)))
  // One tick alone gives no scale.
  return out.length < 2 && n < 32 ? ticks(lo, hi, 2 * n) : out
}

/** The ticks as text: as many digits as it takes that no two read the same. */
export function tickLabels(v: readonly number[]): string[] {
  for (let digits = 5; digits < 12; digits++) {
    const out = v.map((x) => shown(x, digits))
    if (new Set(out).size === out.length) return out
  }
  return v.map(String)
}

export function range(lines: readonly PlotLine[], key: 'x' | 'y', span = 0): [number, number] | null {
  let [lo, hi] = [Infinity, -Infinity]
  for (const l of lines)
    for (const v of l[key]) {
      if (v === null) continue
      if (v < lo) lo = v
      if (v > hi) hi = v
    }
  if (lo > hi) return null
  if (hi - lo < span) return [(lo + hi - span) / 2, (lo + hi + span) / 2]
  // A quantity that only the last digits of the table move is a level line, not a storm.
  if (hi - lo <= 1e-6 * Math.max(Math.abs(lo), Math.abs(hi))) {
    const d = Math.abs(lo) * 0.05 || 1
    return [lo - d, hi + d]
  }
  return key === 'x' ? [lo, hi] : [lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo)]
}

/** Polylines, one per stretch without an empty place. */
export function strokes(l: PlotLine, X: (v: number) => number, Y: (v: number) => number): string[] {
  const out: string[] = []
  let cur: string[] = []
  for (let i = 0; i < l.y.length; i++) {
    const [x, y] = [l.x[i], l.y[i]]
    if (x === null || y === null) {
      if (cur.length) out.push(cur.join(' '))
      cur = []
    } else cur.push(`${X(x).toFixed(1)},${Y(y).toFixed(1)}`)
  }
  if (cur.length) out.push(cur.join(' '))
  return out
}

const nearest = (xs: readonly (number | null)[], x: number): number => {
  let best = 0
  for (let i = 1; i < xs.length; i++) if (Math.abs((xs[i] ?? Infinity) - x) < Math.abs((xs[best] ?? Infinity) - x)) best = i
  return best
}

export function TankPlot({ id, title, unit, xLabel, xUnit = ' s', lines, note, path, span }: { id: string; title: string; unit: string; xLabel: string; /** What stands behind a place on the x axis. */ xUnit?: string; lines: PlotLine[]; note?: string; /** A path and no curve over time: the hover would not know which passage is meant. */ path?: boolean; /** The least the upright axis covers: what is small beside it looks small. */ span?: number }) {
  const [hover, setHover] = useState<number | null>(null)
  const [xr, yr] = [range(lines, 'x'), range(lines, 'y', span)]
  if (!xr || !yr) return null
  const X = (v: number) => PAD.left + ((v - xr[0]) / (xr[1] - xr[0])) * (W - PAD.left - PAD.right)
  const Y = (v: number) => H - PAD.bottom - ((v - yr[0]) / (yr[1] - yr[0])) * (H - PAD.top - PAD.bottom)
  const read = hover === null || path ? [] : lines.map((l) => ({ l, i: nearest(l.x, hover) })).filter(({ l, i }) => l.y[i] !== null && l.x[i] !== null)
  const [xt, yt] = [ticks(xr[0], xr[1], 6), ticks(yr[0], yr[1], 4)]
  const [xs, ys] = [tickLabels(xt), tickLabels(yt)]
  const cls = (l: PlotLine) => `tank-line ${l.kind}${l.other ? ' other' : ''}`
  return (
    <figure className="tank-plot" data-testid={`tank-plot-${id}`}>
      <figcaption>
        <b>{title}</b> <span>{unit}</span>
        {note ? <small>{note}</small> : null}
      </figcaption>
      <div className="tank-plot-box">
        <svg
          viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title}, ${unit}`}
          onMouseMove={(e) => {
            const r = e.currentTarget.getBoundingClientRect()
            const px = ((e.clientX - r.left) / r.width) * W
            setHover(xr[0] + (Math.min(Math.max(px - PAD.left, 0), W - PAD.left - PAD.right) / (W - PAD.left - PAD.right)) * (xr[1] - xr[0]))
          }}
          onMouseLeave={() => setHover(null)}
        >
          {yt.map((v, i) => (
            <g key={v}>
              <line className="tank-grid" x1={PAD.left} x2={W - PAD.right} y1={Y(v)} y2={Y(v)} />
              <text className="tank-tick" x={PAD.left - 6} y={Y(v) + 4} textAnchor="end">{ys[i]}</text>
            </g>
          ))}
          {xt.map((v, i) => (
            <text key={v} className="tank-tick" x={X(v)} y={H - PAD.bottom + 15} textAnchor="middle">{xs[i]}</text>
          ))}
          <text className="tank-tick" x={(PAD.left + W - PAD.right) / 2} y={H - 3} textAnchor="middle">{xLabel}</text>
          {lines.map((l) => strokes(l, X, Y).map((points, i) => <polyline key={`${l.name}${i}`} className={cls(l)} points={points} />))}
          {read.length ? <line className="tank-cross" x1={X(hover!)} x2={X(hover!)} y1={PAD.top} y2={H - PAD.bottom} /> : null}
          {read.map(({ l, i }) => (
            <circle key={l.name} className={cls(l)} cx={X(l.x[i]!)} cy={Y(l.y[i]!)} r={4} />
          ))}
        </svg>
        {read.length ? (
          <div className="tank-tip" style={X(hover!) > W / 2 ? { left: 66 } : { right: 14 }}>
            {read.map(({ l, i }) => (
              <div key={l.name}>
                <i className={cls(l)} /> {l.name}: <b>{shown(l.y[i]!, 5)}</b> {unit} <span>({shown(l.x[i]!, 4)}{xUnit})</span>
              </div>
            ))}
          </div>
        ) : null}
      </div>
    </figure>
  )
}

export function PlotLegend({ lines }: { lines: Array<Pick<PlotLine, 'name' | 'kind' | 'other'>> }) {
  return (
    <div className="tank-legend" data-testid="tank-legend">
      {lines.map((l) => (
        <span key={l.name}>
          <svg width="26" height="8" aria-hidden="true">
            <line className={`tank-line ${l.kind}${l.other ? ' other' : ''}`} x1="1" x2="25" y1="4" y2="4" />
          </svg>
          {l.name}
        </span>
      ))}
    </div>
  )
}
