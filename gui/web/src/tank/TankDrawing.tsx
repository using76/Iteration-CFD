// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The tank and its liquid at rest, cut through the middle: seen from the bow and from the side, to scale.
import { tankExtent, tankHalfWidth, type TankForm } from '@cfd/shared'
import type { Translate } from '../app/hooks'
import { shown } from './fields'

const N = 60

/** The cut's outline up to `level`, m: half widths at N + 1 heights. */
function outline(f: TankForm, d: 0 | 1, level: number): Array<[number, number]> {
  const pts: Array<[number, number]> = []
  for (let i = 0; i <= N; i++) {
    // Closer together at both ends, where a round wall turns.
    const z = (level * (1 - Math.cos((Math.PI * i) / N))) / 2
    pts.push([tankHalfWidth(f, d, Math.min(Math.max(z, 1e-9), level - 1e-9)), z])
  }
  return [...pts, ...pts.map(([x, z]): [number, number] => [-x, z]).reverse()]
}

function View({ f, d, title }: { f: TankForm; d: 0 | 1; title: string }) {
  const ext = tankExtent(f)
  const [w, h] = [ext[d], ext[2]]
  if (!(w > 0 && h > 0)) return null
  const scale = Math.min(142 / w, 130 / h)
  const at = (x: number, z: number) => `${(112 + x * scale).toFixed(2)},${(145 - z * scale).toFixed(2)}`
  const poly = (level: number) => outline(f, d, level).map(([x, z]) => at(x, z)).join(' ')
  const line = (a: string, b: string, key: string) => {
    const [x1, y1] = a.split(',')
    const [x2, y2] = b.split(',')
    return <line key={key} className="tank-plate" x1={x1} y1={y1} x2={x2} y2={y2} />
  }
  return (
    <figure className="tank-view">
      <svg viewBox="0 0 200 172" role="img" aria-label={title}>
        {f.level !== null && f.level > 0 && f.level < h ? <polygon className="tank-liquid" points={poly(f.level)} /> : null}
        <polygon className="tank-wall" points={poly(h)} />
        {f.top === 'open' && f.shape === 'box' ? <line className="tank-open" x1={112 - (w / 2) * scale} x2={112 + (w / 2) * scale} y1={145 - h * scale} y2={145 - h * scale} /> : null}
        {f.baffles.map((b, i) => {
          if (b.normal === 'up') {
            const half = tankHalfWidth(f, d, b.at)
            return line(at(-half, b.at), at(half, b.at), String(i))
          }
          if ((b.normal === 'along' ? 0 : 1) !== d) return null
          // The plate is cut to the tank: where the wall is at this place, top and bottom.
          let [lo, hi] = [h, 0]
          for (let k = 0; k <= N; k++) {
            const z = (h * (k + 0.5)) / (N + 1)
            if (tankHalfWidth(f, d, z) >= Math.abs(b.at)) [lo, hi] = [Math.min(lo, z), Math.max(hi, z)]
          }
          if (f.shape === 'box') [lo, hi] = [0, h]
          lo = Math.max(lo, b.min?.[2] ?? lo)
          hi = Math.min(hi, b.max?.[2] ?? hi)
          return hi > lo ? line(at(b.at, lo), at(b.at, hi), String(i)) : null
        })}
        {f.points.map((p, i) => {
          const [x, y] = at(p.at[d], p.at[2]).split(',').map(Number)
          const right = p.at[d] > 0
          // Points that this view shows at one place are named together, by the first of them.
          const here = f.points.filter((o) => at(o.at[d], o.at[2]) === at(p.at[d], p.at[2]))
          return (
            <g key={`p${i}`} data-testid={`tank-dot-${d}-${i}`}>
              <circle className="tank-dot" cx={x} cy={y} r={3.5} />
              {f.points.length <= 6 && here[0] === p ? <text className="tank-dot-name" x={x + (right ? -7 : 7)} y={y - 5} textAnchor={right ? 'end' : 'start'}>{here.map((o) => o.name).join(', ')}</text> : null}
            </g>
          )
        })}
        <text x="112" y="162" textAnchor="middle">{`${shown(w)} m`}</text>
        <text x={112 - (w / 2) * scale - 4} y={145 - (h * scale) / 2} textAnchor="end" className="tank-side">{`${shown(h)} m`}</text>
      </svg>
      <figcaption>{title}</figcaption>
    </figure>
  )
}

export function TankDrawing({ form, t }: { form: TankForm; t: Translate }) {
  return (
    <div className="tank-drawing" data-testid="tank-drawing">
      <View f={form} d={1} title={t('tank.front')} />
      {form.flat ? null : <View f={form} d={0} title={t('tank.side')} />}
    </div>
  )
}
