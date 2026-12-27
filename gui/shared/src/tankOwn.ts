// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The liquid's own period in a tank with plates (GUI-17). `tankPeriods` leaves the plates out; ofgpu-ultrafast counts them
// and prints with `map -check` one period, the longest of all directions. A plate that stands across one direction leaves the
// swing in the other as it is, and no plate makes a period shorter: so with some of the plates left out, that one number
// belongs to one direction wherever it can be told from the other's.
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
  /** The directions whose number above leaves plates out that change it: the program's could not be told apart. */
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

type Plates = TankForm['baffles']
const MOST_CELLS = 48
/** A case for `map -check` alone, of this tank with these plates; its cells do not matter to the period, but a plate has to lie among them. */
export function tankOwnProbe(f: TankForm, baffles: Plates, fine: boolean): string {
  return newTankCase({
    ...f, name: 'own', baffles, cells: f.cells.map((n) => (fine ? n : Math.min(n, MOST_CELLS))) as TankForm['cells'],
    fluid: null, evaporation: null, closed: null, buoyancy: false, beta: null, wall: { kind: 'insulated' }, motion: null, loads: null, points: [], endTime: 1000,
  })
}
export const TANK_OWN_ARGS = ['-over', 'run.endTime=1000', '-check']
/** From "natural period, the liquid (0.5 m high): 3.3074 s; the run is ...". */
export function tankOwnSaid(lines: readonly string[]): number | null {
  for (const l of lines) {
    const v = Number(/^ *natural period, .*: ([\d.eE+-]+) s;/.exec(l)?.[1])
    if (v > 0) return v
  }
  return null
}

/** Two periods this near each other are not told apart: a round tank's here is good to 1.5 %. */
const APART = 1.02
/** Asks for the period of the tank with some of its plates and says which direction has it. Null: the program gives none for the tank as it is. */
export async function tankOwnWith(f: TankForm, ask: (plates: Plates) => Promise<number | null>): Promise<TankOwn | null> {
  if (!f.baffles.length) return null
  const bare = tankPeriods(f)
  const ways = WAYS.filter((d) => bare[d] !== null)
  if (!ways.length) return null
  const asked = new Map<string, Promise<number | null>>()
  const of = (plates: Plates) => {
    const key = JSON.stringify(plates)
    if (!asked.has(key)) asked.set(key, ask(plates))
    return asked.get(key)!
  }
  const longest = await of(f.baffles)
  if (longest === null) return null
  const lying = f.baffles.filter((b) => b.normal === 'up')
  const out: TankOwn = { key: tankOwnKey(f), along: bare.along, across: bare.across, longest, plain: [] }
  for (const d of ways) {
    const mine = f.baffles.filter((b) => b.normal === d || b.normal === 'up')
    if (!mine.length) continue
    const T = await of(mine)
    // The most that the swing in the other direction can have with these plates: a lying one is in its way too. A slice has none.
    const other = d === 'along' ? bare.across : bare.along
    const rival = other === null ? 0 : lying.length ? await of(lying) : other
    if (T !== null && (bare[d]! >= T / APART || (rival !== null && T > APART * rival))) out[d] = Math.max(T, bare[d]!)
    else out.plain.push(d)
  }
  return out
}
