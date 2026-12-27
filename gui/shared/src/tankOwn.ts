// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The liquid's own period in a tank with plates (GUI-17, GUI-19). `tankPeriods` leaves the plates out; ofgpu-ultrafast counts
// them and prints with `map -check` the longest of all directions, and beside it the one along and the one across the ship.
import { newTankCase, tankPeriods, type TankForm } from './tank'

type Way = 'along' | 'across'
const WAYS: readonly Way[] = ['along', 'across']
export interface TankOwn {
  /** The tank it is of: with any other form it says nothing. */
  key: string
  along: number | null
  across: number | null
  /** The longest of all directions with every plate, as the program prints it. */
  longest: number
  /** The directions whose number above leaves plates out that change it: an older program gives the longest alone. */
  plain: Way[]
}

/** All that the own period depends on. */
export const tankOwnKey = (f: TankForm): string => JSON.stringify([f.shape, f.flat, f.axis, f.size, f.radius, f.length, f.headDepth, f.level, f.baffles])

export interface TankOwnPeriods {
  along: number | null
  across: number | null
  longest: number | null
  /** Directions told without plates that are there. */
  plain: Way[]
  /** The program's. */
  counted: boolean
}
/** With the plates where the program's answer for this very tank is there, else without them. */
export function tankOwnPeriods(f: TankForm, own?: TankOwn | null): TankOwnPeriods {
  if (own && f.baffles.length && own.key === tankOwnKey(f)) return { ...own, counted: true }
  const { along, across } = tankPeriods(f)
  return { along, across, longest: Math.max(along ?? 0, across ?? 0) || null, plain: f.baffles.length ? WAYS.filter((d) => (d === 'along' ? along : across) !== null) : [], counted: false }
}

const MOST_CELLS = 48
/** A case for `map -check` alone, of this tank; its cells do not matter to the period, but a plate has to lie among them. */
export function tankOwnProbe(f: TankForm, fine: boolean): string {
  return newTankCase({
    ...f, name: 'own', cells: f.cells.map((n) => (fine ? n : Math.min(n, MOST_CELLS))) as TankForm['cells'],
    fluid: null, evaporation: null, closed: null, buoyancy: false, beta: null, wall: { kind: 'insulated' }, motion: null, loads: null, points: [], endTime: 1000,
  })
}
export const TANK_OWN_ARGS = ['-over', 'run.endTime=1000', '-check']
export interface TankOwnSaid {
  longest: number
  /** By direction; null from a program that prints the longest alone. A slice has no `along`. */
  ways: { along: number | null; across: number | null } | null
}
const RE_LONGEST = /^ *natural period, .*: ([\d.eE+-]+) s;/
const RE_WAY = /^ *natural period (along|across) the ship \([xyz]\), .*: (?:([\d.eE+-]+) s(?:, the longest)?|none)$/
/** From "natural period, the liquid (0.5 m high): 3.3074 s; the run is ..." and the lines "natural period along the ship (x), ..." beside it. */
export function tankOwnSaid(lines: readonly string[]): TankOwnSaid | null {
  let longest = 0
  let ways: TankOwnSaid['ways'] = null
  for (const l of lines.map((l) => l.trimEnd())) {
    longest ||= Number(RE_LONGEST.exec(l)?.[1] ?? 0)
    const m = RE_WAY.exec(l)
    if (m) (ways ??= { along: null, across: null })[m[1] as Way] ??= Number(m[2] ?? 0) || null
  }
  return longest > 0 ? { longest, ways } : null
}

/** What the program said of this tank, by direction. Null without plates: the form has those periods itself. */
export function tankOwnOf(f: TankForm, said: TankOwnSaid | null): TankOwn | null {
  const bare = tankPeriods(f)
  const ways = WAYS.filter((d) => bare[d] !== null)
  if (!said || !f.baffles.length || !ways.length) return null
  const out: TankOwn = { key: tankOwnKey(f), along: bare.along, across: bare.across, longest: said.longest, plain: [] }
  for (const d of ways) {
    const other: Way = d === 'along' ? 'across' : 'along'
    const meets = (w: Way) => f.baffles.some((b) => b.normal === w || b.normal === 'up')
    const own = said.ways?.[d] ?? null
    if (own !== null) out[d] = own
    // An older program: a plate makes no period shorter and leaves alone the swing it does not stand across, so the longest is
    // surely that of the only direction there is, or of the longer one where no plate is in the way of the other.
    else if (meets(d)) {
      if (!said.ways && (ways.length === 1 || (!meets(other) && bare[d]! >= bare[other]!))) out[d] = said.longest
      else out.plain.push(d)
    }
  }
  return out
}
