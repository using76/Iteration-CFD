// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// What a data-centre case (.dc.jsonc) says of its patches and racks (GUI-23). The files of a run do not: in its mesh every
// patch is a `patch`, and a rack is a zone of cells without one (SPEC-LIT §55.9).
import { defaultFieldOf } from './registry'

export const ROOM_FACES = ['xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax'] as const
export type RoomFace = (typeof ROOM_FACES)[number]

export interface RackBox {
  name: string
  min: [number, number, number]
  max: [number, number, number]
}

export interface CaseRoom {
  /** The sides of the room. `kind`: fan, tile, or that of its rule in `patches`; '' where the case says none. */
  patches: Array<{ name: string; face: RoomFace; kind: string; wall: boolean }>
  racks: string[]
  /** Of the racks whose box the case states: what the 3-D view draws (GUI-24). */
  boxes: RackBox[]
  /** Where the room opens cut: across gravity, at the middle of the racks' inlets. */
  cut: { axis: 'x' | 'y' | 'z'; position: number }
}

type Json = Record<string, unknown>
const isObj = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v)
const list = (v: unknown): Json[] => (Array.isArray(v) ? v.filter(isObj) : [])
/** The two ends of a box along one axis. */
const span = (box: unknown, a: number): [number, number] | null => {
  const at = (v: unknown) => (Array.isArray(v) ? Number(v[a]) : NaN)
  const ends: [number, number] = isObj(box) ? [at(box.min), at(box.max)] : [NaN, NaN]
  return ends.every(Number.isFinite) ? ends : null
}

/** The box of a rack with a name: its zone of cells. */
function boxOf(rack: Json): RackBox[] {
  const ends = [0, 1, 2].map((a) => span(rack.zone, a))
  const name = typeof rack.name === 'string' ? rack.name : ''
  if (!name || !ends.every((e) => e !== null && e[1] > e[0])) return []
  const [x, y, z] = ends as Array<[number, number]>
  return [{ name, min: [x[0], y[0], z[0]], max: [x[1], y[1], z[1]] }]
}

/** The room of a parsed .dc.jsonc; null for any other case and for one without its box or the names of its sides. */
export function roomOf(json: unknown): CaseRoom | null {
  const room = isObj(json) && isObj(json.room) ? json.room : null
  if (!room || !isObj(json) || !isObj(room.boundaries)) return null
  const g = isObj(json.air) && Array.isArray(json.air.gravity) ? json.air.gravity.map((v) => Math.abs(Number(v))) : [0, 0, 1]
  const a = g[0] > Math.max(g[1], g[2]) ? 0 : g[1] > g[2] ? 1 : 2
  const box = span(room.bounds, a)
  if (!box) return null
  const names = room.boundaries
  const kindOf = (name: string) =>
    list(json.fans).some((f) => f.patch === name) ? 'fan' : list(json.tiles).some((t) => t.patch === name) ? 'tile' : String(list(json.patches).find((p) => p.patch === name)?.kind ?? '')
  const patches = ROOM_FACES.flatMap((face) => {
    const name = names[face.replace('m', 'M')]
    const kind = typeof name === 'string' ? kindOf(name) : ''
    return typeof name === 'string' ? [{ name, face, kind, wall: kind === 'wall' || kind === 'adiabaticWall' }] : []
  })
  const racks = list(json.racks)
  const inlets = racks.flatMap((r) => span(r.inletSamples, a) ?? [])
  const at = inlets.length ? inlets : box
  // 1e-6 m: what the sums of round numbers leave behind is no height.
  const position = Math.round((at.reduce((s, v) => s + v, 0) / at.length) * 1e6) / 1e6
  return { patches, racks: racks.map((r) => String(r.name ?? '')).filter(Boolean), boxes: racks.flatMap(boxOf), cut: { axis: (['x', 'y', 'z'] as const)[a], position } }
}

/** The field a result opens coloured by when none is asked for: a room's air temperature, else that of its driver. */
export function openingFieldOf(m: { room?: CaseRoom; fields: readonly { name: string }[] }): string {
  const names = m.fields.map((f) => f.name)
  return m.room && names.includes('T') ? 'T' : defaultFieldOf(names)
}
