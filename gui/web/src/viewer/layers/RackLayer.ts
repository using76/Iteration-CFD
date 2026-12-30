// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The racks of a data-centre room (GUI-24, C626): the edges of each box, faint where the cut hides them, and its name above it.
// They come from the case: in the files of a run a rack is a zone of cells without a surface of its own.
import type { RackBox, UpAxis } from '@cfd/shared'
import { CanvasTexture, Group, Line2NodeMaterial, LinearFilter, Sprite, SpriteNodeMaterial, SRGBColorSpace, type Plane } from 'three/webgpu'
import { LineSegments2 } from 'three/addons/lines/webgpu/LineSegments2.js'
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js'

type Vec3 = [number, number, number]
const DARK = 0x1f2733
const LIGHT = 0xffffff
/** Of the room's diagonal: as high as a name gets. */
const NAME_HEIGHT = 0.04

/** The twelve edges of a box, two points each. */
export function boxEdges(min: Vec3, max: Vec3): number[] {
  const out: number[] = []
  for (let a = 0; a < 3; a++) {
    const [b, c] = [(a + 1) % 3, (a + 2) % 3]
    for (const [bs, cs] of [[min, min], [min, max], [max, min], [max, max]]) {
      const p: Vec3 = [0, 0, 0]
      p[b] = bs[b]
      p[c] = cs[c]
      for (const end of [min, max]) {
        p[a] = end[a]
        out.push(...p)
      }
    }
  }
  return out
}

/** The one height of all names: `wide[i]` times it is the width of name i, and no name is to lie on that of the rack beside it. */
export function nameHeight(racks: ReadonlyArray<{ min: Vec3; max: Vec3 }>, wide: readonly number[], up: number, diagonal: number): number {
  const mid = racks.map((r) => [0, 1, 2].map((a) => 0.5 * (r.min[a] + r.max[a])))
  let h = NAME_HEIGHT * diagonal
  for (let i = 0; i < racks.length; i++) {
    for (let j = 0; j < i; j++) {
      const beside = Math.hypot(...[0, 1, 2].filter((a) => a !== up).map((a) => mid[i][a] - mid[j][a]))
      h = Math.min(h, Math.max((1.9 * beside) / (wide[i] + wide[j]), Math.abs(racks[i].max[up] - racks[j].max[up])))
    }
  }
  return h
}

/** A name on a dark plate, readable over any colour of the cut, and how many times wider than high it is. */
function nameTexture(name: string): { map: CanvasTexture; wide: number } {
  const canvas = document.createElement('canvas')
  const font = '600 44px system-ui, sans-serif'
  const measure = canvas.getContext('2d')!
  measure.font = font
  canvas.width = Math.ceil(measure.measureText(name).width) + 36
  canvas.height = 64
  // A canvas that has changed its size has forgotten its font.
  const ctx = canvas.getContext('2d')!
  ctx.font = font
  ctx.fillStyle = '#1f2733'
  ctx.beginPath()
  ctx.roundRect(0, 0, canvas.width, canvas.height, 14)
  ctx.fill()
  ctx.fillStyle = '#ffffff'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(name, canvas.width / 2, 34)
  const map = new CanvasTexture(canvas)
  map.colorSpace = SRGBColorSpace
  map.minFilter = LinearFilter
  map.generateMipmaps = false
  return { map, wide: canvas.width / canvas.height }
}

export class RackLayer {
  readonly group = new Group()
  // A dark line in a light one: it stands out from the dark page, the light one and every colour of the cut. All of them
  // are drawn after the clear walls of the room, which would tint them: hence `transparent`, and an order of their own.
  private readonly lines = [
    new Line2NodeMaterial({ color: LIGHT, linewidth: 1.5, worldUnits: false, transparent: true, opacity: 0.4, depthTest: false, depthWrite: false }),
    new Line2NodeMaterial({ color: LIGHT, linewidth: 4.5, worldUnits: false, transparent: true, opacity: 0.8, depthWrite: false }),
    new Line2NodeMaterial({ color: DARK, linewidth: 2, worldUnits: false, transparent: true, depthWrite: false }),
  ]
  private edges: LineSegmentsGeometry | null = null
  private names: Array<{ map: CanvasTexture; material: SpriteNodeMaterial }> = []

  update(racks: readonly RackBox[], upAxis: UpAxis, diagonal: number): void {
    this.clear()
    const up = upAxis === 'y' ? 1 : 2
    this.edges = new LineSegmentsGeometry()
    this.edges.setPositions(new Float32Array(racks.flatMap((r) => boxEdges(r.min, r.max))))
    // The first of them is seen through the cut as well.
    this.lines.forEach((material, i) => {
      const edges = new LineSegments2(this.edges!, material)
      edges.renderOrder = 1 + i
      this.group.add(edges)
    })
    const made = racks.map((r) => nameTexture(r.name))
    const h = nameHeight(racks, made.map((m) => m.wide), up, diagonal)
    racks.forEach((r, i) => {
      const material = new SpriteNodeMaterial({ map: made[i].map, transparent: true, depthTest: false, depthWrite: false })
      const sprite = new Sprite(material)
      sprite.scale.set(h * made[i].wide, h, 1)
      // It stands on the rack, whichever way one looks at it.
      sprite.center.set(0.5, -0.2)
      const top = [0, 1, 2].map((a) => (a === up ? r.max[a] : 0.5 * (r.min[a] + r.max[a])))
      sprite.position.set(top[0], top[1], top[2])
      sprite.renderOrder = 1 + this.lines.length
      this.group.add(sprite)
      this.names.push({ map: made[i].map, material })
    })
  }

  setClipPlanes(planes: Plane[] | null): void {
    for (const m of this.lines) {
      m.clippingPlanes = planes
      m.needsUpdate = true
    }
  }

  private clear(): void {
    this.group.clear()
    this.edges?.dispose()
    this.edges = null
    for (const n of this.names.splice(0)) {
      n.map.dispose()
      n.material.dispose()
    }
  }

  dispose(): void {
    this.clear()
    for (const m of this.lines) m.dispose()
  }
}
