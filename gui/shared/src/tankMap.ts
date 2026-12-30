// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The map of many conditions (GUI-09): `ofgpu-ultrafast map` solves a tank at every combination of ranges of its values
// (ultrafast-mode/README.md, THEORY.md 19). Here: the ranges as a person states them, the command they make, the table
// that comes back, and two of its values as a grid. Pure: no files and no clock.
import type { Locale } from './i18n'
import type { TankCheck } from './tankApi'
import { tankNumerics, type TankMade } from './tankProgram'
import { TANK_MAX_LOAD, tankMapRowTime } from './tankSpeed'
import { getBinary } from './registry'
import { speedsLike, type RunSpeed } from './runSpeeds'
import { TANK_SEA_PEAKS, tankSeaSaid, type TankSeaSaid } from './tankSea'
import { tankOwnPeriods, type TankOwn } from './tankOwn'
import { roundUp, TANK_MOVES, TANK_OWN_PERIODS, tankCost, tankExtent, tankLevelAt, tankMoveOwn, tankChecksFine, tankOwnRounded, tankPeriodClear, tankPeriods, tankSpeeds, type TankForm, type TankHarmonic, type TankMove } from './tank'

export const TANK_MAP_BINARY = 'ofgpu-ultrafast-map'
/** Its most combinations: ultrafast-mode/src/map.rs MOST_ROWS. */
export const TANK_MAP_MOST = 10_000

type Args = Array<{ flag: string; value: string | number | boolean | null }>

/** One value that is varied: as the person says it, a fill in percent of the tank's volume. */
export interface TankMapRange {
  name: string
  from: number
  to: number
  count: number
  /** The values of an earlier map, not evenly spread; they hold until the range is changed. */
  exact?: number[]
}

/** The values of a sea that the program varies, as it names them. */
const SEA = 'vof.motion.spectrum.'
export const TANK_MAP_SEED = `${SEA}seed`
type SeaWay = 'Hs' | 'Tp' | 'heading' | 'seed'
const seaWay = (name: string): SeaWay | null => (['Hs', 'Tp', 'heading', 'seed'] as const).find((k) => name === SEA + k) ?? null
const known = (name: string): boolean => name === 'fill' || seaWay(name) !== null || /^(surge|sway|heave|roll|pitch|yaw)\.(period|amplitude)$/.test(name)

export const tankMapUnit = (name: string): '%' | 's' | 'deg' | 'm' | '' =>
  seaWay(name) !== null ? ({ Hs: 'm', Tp: 's', heading: 'deg', seed: '' } as const)[seaWay(name)!] : name === 'fill' ? '%' : name.endsWith('.period') ? 's' : /^(roll|pitch|yaw)\.amplitude$/.test(name) ? 'deg' : name.endsWith('.amplitude') ? 'm' : ''

/** What of this tank the page can vary, each with a range to start from. */
export function tankMapWays(f: TankForm): TankMapRange[] {
  const out: TankMapRange[] = f.level === null ? [] : [{ name: 'fill', from: 20, to: 90, count: 8 }]
  const short = (v: number) => Number(v.toPrecision(2))
  const sea = f.motion?.sea
  if (sea) {
    out.push({ name: `${SEA}Hs`, from: short(sea.Hs / 2), to: short(sea.Hs * 1.5), count: 5 }, { name: `${SEA}Tp`, from: short(sea.Tp * 0.7), to: short(sea.Tp * 1.3), count: 5 })
    out.push({ name: `${SEA}heading`, from: 90, to: 180, count: 3 })
    // The program varies the numbers a case states, and a seed may be left out.
    if (sea.seed !== null) out.push({ name: TANK_MAP_SEED, from: 1, to: 5, count: 5 })
  }
  // The program varies a move that has one harmonic, and none of a table.
  if (f.motion && !f.motion.table && !sea)
    for (const m of TANK_MOVES) {
      const [h, more] = f.motion.moves[m]
      if (!h || more) continue
      out.push({ name: `${m}.period`, from: short(h.period * 0.6), to: short(h.period * 1.6), count: 6 })
      out.push({ name: `${m}.amplitude`, from: short(Math.abs(h.amplitude) / 2), to: short(Math.abs(h.amplitude) * 2), count: 4 })
    }
  return out
}

/** A map from a tank that stands still to one shaken at the liquid's own period, for one move of the tank. */
export interface TankMapToOwn {
  move: TankMove
  own: number
  ranges: TankMapRange[]
}
/**
 * One for each move that throws the liquid to and fro: its size from 0 to the stated one, and its period from 0.7 to 1.6 of the
 * own one, which is among them. Every other move is held at 0, for only then is the size 0 the tank standing still. Else why there is none.
 */
export function tankMapToOwn(f: TankForm, counted?: TankOwn | null): { maps: TankMapToOwn[]; why: null | 'still' | 'table' | 'sea' | 'several' | 'start' | 'none' } {
  const m = f.motion
  const bar = !m ? 'still' : m.table ? 'table' : m.sea ? 'sea' : TANK_MOVES.some((k) => m.moves[k].length > 1) ? 'several' : null
  if (!m || bar) return { maps: [], why: bar }
  const moved = TANK_MOVES.filter((k) => m.moves[k].length)
  const maps = moved.flatMap((move): TankMapToOwn[] => {
    const { own } = tankMoveOwn(f, move, counted)
    const size = Math.abs(m.moves[move][0].amplitude)
    if (own === null || size === 0) return []
    const T = tankOwnRounded(own)
    // 0.7, 1, 1.3 and 1.6: the second is the own period to the last digit.
    const all: TankMapRange[] = moved.flatMap((k) => k === move
      ? [{ name: `${k}.period`, from: Number((0.7 * T).toPrecision(5)), to: Number((1.6 * T).toPrecision(5)), count: 4 }, { name: `${k}.amplitude`, from: 0, to: size, count: 3 }]
      : [{ name: `${k}.amplitude`, from: 0, to: 0, count: 1 }])
    return [{ move, own: T, ranges: all }]
  })
  const start = moved.some((k) => m.moves[k][0].amplitude !== 0 && (tankMoveOwn(f, k, counted) as { why?: string }).why === 'start')
  return { maps, why: maps.length ? null : start ? 'start' : 'none' }
}

/** The liquid's height has to end on a face of the cells for ofgpu-vof to start from the same volume, where a map is checked with it. */
const fillStep = (f: TankForm): number | null => (f.shape === 'box' && !tankChecksFine(f) ? 1 / f.cells[2] : null)

/** The values of a range as the program gets them (a fill as a share), each once. */
export function tankMapValues(r: TankMapRange, f: TankForm): number[] {
  const n = Math.max(1, Math.round(r.count))
  const step = r.name === 'fill' ? fillStep(f) : null
  const raw = r.exact ?? Array.from({ length: n }, (_, i) => (n === 1 ? r.from : r.from + ((r.to - r.from) * i) / (n - 1)))
  const own = raw.map((v) => {
    if (r.name === TANK_MAP_SEED) return Math.round(v)
    if (r.name !== 'fill') return Number(v.toPrecision(5))
    return Number((step ? Math.round(v / 100 / step) * step : v / 100).toPrecision(step ? 9 : 5))
  })
  return [...new Set(own)]
}
/** Fills moved to the faces of the cells by more than the eye rounds away. */
export const tankMapSnapped = (r: TankMapRange, f: TankForm): boolean =>
  r.name === 'fill' && fillStep(f) !== null && tankMapValues(r, f).some((v) => !tankMapValues(r, { ...f, cells: [f.cells[0], f.cells[1], 100_000] }).some((w) => Math.abs(v - w) < 5e-4))

export const tankMapRuns = (ranges: readonly TankMapRange[], f: TankForm): number => (ranges.length ? ranges.reduce((n, r) => n * tankMapValues(r, f).length, 1) : 0)

/** Why these ranges are no map; null when they are. */
export function tankMapFault(ranges: readonly TankMapRange[], f: TankForm): { ko: string; en: string } | null {
  if (!ranges.length) return { ko: '바꿔 볼 값을 하나 이상 고르세요.', en: 'Choose at least one value to vary.' }
  for (const r of ranges) {
    const v = tankMapValues(r, f)
    const [lo, hi] = [Math.min(...v), Math.max(...v)]
    const [ko, en] = (['ko', 'en'] as const).map((l) => tankMapName(r.name, l))
    if (r.name === 'fill' && !(lo > 0 && hi < 1)) return { ko: `${ko}: 0 %와 100 % 사이여야 합니다.`, en: `${en}: it has to be between 0 % and 100 %.` }
    if (r.name === TANK_MAP_SEED && lo < 0) return { ko: `${ko}: 0 이상의 정수여야 합니다.`, en: `${en}: a whole number, 0 or more.` }
    // An amplitude of 0 is the tank standing still, which the others are then held against.
    if (r.name.endsWith('.amplitude') && lo === 0) continue
    if (r.name !== 'fill' && r.name !== TANK_MAP_SEED && seaWay(r.name) !== 'heading' && !(lo > 0)) return { ko: `${ko}: 0보다 커야 합니다.`, en: `${en}: it has to be above zero.` }
  }
  const n = tankMapRuns(ranges, f)
  return n > TANK_MAP_MOST ? { ko: `조합이 ${n}개입니다. ${TANK_MAP_MOST}개까지 한 번에 풀 수 있습니다.`, en: `${n} combinations; one map takes ${TANK_MAP_MOST} at most.` } : null
}

/** Which rows are solved a second time: three of them, by ofgpu-vof or by the same program on finer cells. */
export type TankMapVerify = 'none' | 'vof' | 'fine'
export const TANK_MAP_CHECKED = 3

export const tankMapOver = (ranges: readonly TankMapRange[], f: TankForm): string[] => ranges.map((r) => `${r.name}=${tankMapValues(r, f).join(',')}`)

/** The command line; `as` states what an earlier map had of its own: the mesh, the end time, and options the page does not set. */
export function tankMapArgs(over: readonly string[], verify: TankMapVerify, locale: Locale, as: Pick<TankMapAsked, 'cells' | 'endTime' | 'checked' | 'more'> | null = null): Args {
  return [
    ...over.map((value) => ({ flag: '-over', value })),
    ...(as?.cells ? [{ flag: '-cells', value: as.cells.join(' ') }] : []),
    ...(as?.endTime ? [{ flag: '-endTime', value: as.endTime }] : []),
    ...(as?.more ?? []),
    ...(verify === 'none' ? [] : [{ flag: '-verify', value: as?.checked ?? TANK_MAP_CHECKED }, verify === 'vof' ? { flag: '-with', value: 'ofgpu-vof' } : { flag: '-fine', value: true }]),
    { flag: '-lang', value: locale },
  ]
}

/** What an earlier map was asked for, from its command line: the page goes on with that. */
export interface TankMapAsked {
  over: string[]
  verify: TankMapVerify
  cells: [number, number, number] | null
  endTime: number | null
  /** How many rows it had solved a second time, where not TANK_MAP_CHECKED. */
  checked?: number
  /** Options that change what it gives and are not the page's. */
  more?: Array<{ flag: string; value: string | true }>
}
const MORE = ['-maxCo', '-beside', '-histories', '-accurateCase']
export function tankMapAsked(argv: readonly string[]): TankMapAsked | null {
  const after = (flag: string) => (argv.includes(flag) ? (argv[argv.indexOf(flag) + 1] ?? null) : null)
  const over = argv.flatMap((a, i) => (a === '-over' && argv[i + 1] ? [argv[i + 1]] : []))
  if (!over.length) return null
  const at = argv.indexOf('-cells')
  const cells = at < 0 ? null : argv.slice(at + 1, at + 4).map(Number)
  const more = MORE.flatMap((flag) => (argv.includes(flag) ? [{ flag, value: flag === '-histories' ? (true as const) : String(after(flag)) }] : []))
  const checked = Number(after('-verify') ?? TANK_MAP_CHECKED)
  return { over, verify: after('-with') ? 'vof' : argv.includes('-fine') ? 'fine' : 'none', cells: cells?.length === 3 ? (cells as [number, number, number]) : null, endTime: after('-endTime') === null ? null : Number(after('-endTime')), ...(checked === TANK_MAP_CHECKED ? {} : { checked }), ...(more.length ? { more } : {}) }
}
/**
 * The same from the line `command` of map.md (docs/17 C544): as it was typed, what has a space in it between double quotes. Null where
 * there is none, for a case of another name, and with an option that is not known here or a second case file, whose path
 * is from wherever it was typed: that map could not be repeated.
 */
export function tankMapCommand(report: string, casePath: string): TankMapAsked | null {
  const line = /^`command`: `ofgpu-ultrafast map (.*)`\s*$/m.exec(report)?.[1]
  if (!line) return null
  const words = [...line.matchAll(/"([^"]*)"|(\S+)/g)].map((m) => m[1] ?? m[2])
  const flags = getBinary(TANK_MAP_BINARY)!.flags
  const given: string[] = []
  for (let i = 0; i < words.length; i++) {
    if (!words[i].startsWith('-')) {
      given.push(words[i])
      continue
    }
    const flag = flags.find((f) => f.name === words[i])
    if (!flag || flag.name === '-accurateCase') return null
    i += flag.type === 'flag' ? 0 : (flag.count ?? 1)
    if (i >= words.length) return null
  }
  const name = (p: string) => p.split(/[\\/]/).at(-1)!.toLowerCase()
  return given.length === 1 && name(given[0]) === name(casePath) ? tankMapAsked(words) : null
}
/** Whether every row of the table is one of the conditions of those words: else it is another map's. */
export function tankMapFits(t: TankMapTable, over: readonly string[]): boolean {
  const axes = over.map(tankMapAxis)
  return axes.length === t.axes.length && axes.every((a, i) => a?.name === t.axes[i] && t.rows.every((r) => a.values.some((v) => same(v, r.values[i]))))
}
/** The name and values of an `-over` word; a range is counted as the program counts it. */
export function tankMapAxis(word: string): { name: string; values: number[] } | null {
  const at = word.indexOf('=')
  if (at < 1) return null
  const [name, list] = [word.slice(0, at), word.slice(at + 1)]
  if (!list.includes(':')) return { name, values: list.split(',').map(Number) }
  const [a, b, step] = list.split(':').map(Number)
  const n = Math.floor((b - a) / step + 1e-6)
  return n >= 0 && n <= TANK_MAP_MOST ? { name, values: Array.from({ length: n + 1 }, (_, i) => Number((a + i * step).toPrecision(9))) } : null
}
/** The ranges that gave those words, where the page could have stated them. */
export function tankMapRanges(over: readonly string[], f: TankForm): TankMapRange[] | null {
  const out = over.map((word): TankMapRange | null => {
    const axis = tankMapAxis(word)
    if (!axis?.values.length || !known(axis.name)) return null
    const by = axis.name === 'fill' ? 100 : 1
    const [from, to] = [axis.values[0], axis.values.at(-1)!].map((v) => Number((v * by).toPrecision(6)))
    const even = { name: axis.name, from, to, count: axis.values.length }
    const same = tankMapOver([even], f)[0] === `${axis.name}=${axis.values.join(',')}`
    return same ? even : { ...even, exact: axis.values.map((v) => v * by) }
  })
  return out.every((r) => r !== null) && out.every((r, i) => tankMapOver([r!], f)[0] === `${r!.name}=${tankMapAxis(over[i])!.values.join(',')}`) ? (out as TankMapRange[]) : null
}

/** With fewer of the liquid's own swings a row is not to be trusted. */
export const TANK_MAP_PERIODS = TANK_OWN_PERIODS
/** The longest own period, s, as the program will find it; null where only the program can tell and has not: it counts the plates. */
const longest = (f: TankForm, counted?: TankOwn | null): number | null => {
  const own = tankOwnPeriods(f, counted)
  return f.baffles.length && !own.counted ? null : own.longest
}
export interface TankMapShort {
  /** How many of the fills (or of the waves' periods) run for too short a time, and of how many. */
  n: number
  of: number
  /** An end time that would do for all of them, s. */
  end: number
}
function tooShort(ends: Array<number | null>, end: number, clear = 1): TankMapShort | null {
  const need = ends.filter((v) => v !== null)
  const n = need.filter((v) => end < v * (1 - 1e-9)).length
  return n ? { n, of: ends.length, end: roundUp(clear * Math.max(...need)) } : null
}
/** The fills whose runs end before five of the liquid's own periods: none of those rows will be trusted. Null when there is none, or none that can be told. */
export function tankMapShort(ranges: readonly TankMapRange[], f: TankForm, counted?: TankOwn | null): TankMapShort | null {
  const fill = ranges.find((r) => r.name === 'fill')
  const tanks = fill ? tankMapValues(fill, f).map((v) => tankOfMapRow(f, ['fill'], [v])!) : [f]
  return tooShort(tanks.map((g) => { const T = longest(g, counted); return T === null ? null : TANK_MAP_PERIODS * T }), f.endTime, tankPeriodClear(f))
}
/** The same for a sea: under a hundred peak periods the largest values are not those of the sea. */
export function tankMapShortSea(ranges: readonly TankMapRange[], f: TankForm): TankMapShort | null {
  if (!f.motion?.sea) return null
  const way = ranges.find((r) => r.name === `${SEA}Tp`)
  return tooShort((way ? tankMapValues(way, f) : [f.motion.sea.Tp]).map((T) => TANK_SEA_PEAKS * T), f.endTime)
}

/** Seconds for a map and its checks: nothing else on the card, a card full of other work, and as busy as it is now. */
export function tankMapTime(f: TankForm, runs: number, verify: TankMapVerify, load: number | null = null, speeds: readonly RunSpeed[] = []): { quiet: number; busy: number; now: number | null; measured?: true } {
  const cost = tankCost(f)
  const finer = tankCost({ ...f, cells: f.cells.map((n) => (n === 1 ? 1 : Math.ceil(n * 1.5))) as TankForm['cells'] })
  const checks = Math.min(runs, TANK_MAP_CHECKED)
  const at = (share: number) => {
    const map = 1 + runs * tankMapRowTime(cost.cells, f.endTime, f.shape !== 'box' || f.baffles.length > 0, share)
    if (verify === 'none') return map
    if (verify === 'fine') return map + checks * [cost, finer].reduce((sum, c) => sum + c.fast.quiet + (c.fast.busy - c.fast.quiet) * Math.min(share, 1), 0)
    return map + checks * tankCost(f, share).accurate.now
  }
  // A map that ran here before tells its rows; its checks, which are other programs, are told as those are.
  const round = f.shape !== 'box' || f.baffles.length > 0
  const row = (cells: number, endTime: number) => tankMapRowTime(cells, endTime, round)
  const own = speedsLike(speeds, TANK_MAP_BINARY, { round, heat: f.evaporation !== null }, cost.cells).filter((s) => s.endTime !== null)
  if (own.length) {
    const again = (g: TankForm) => tankCost(g, 0, tankSpeeds(g, speeds, false))
    const checked = verify === 'none' ? [0, 0] : verify === 'vof' ? [again(f).accurate.quiet, again(f).accurate.busy] : ([[f, 'quiet'], [f, 'busy']] as const).map(([g, k]) => again(g).fast[k] + again({ ...g, cells: g.cells.map((n) => (n === 1 ? 1 : Math.ceil(n * 1.5))) as TankForm['cells'] }).fast[k])
    const all = own.map((s) => s.rest + runs * s.step * row(cost.cells, f.endTime) / row(s.cells, s.endTime!))
    return { quiet: Math.min(...all) + checks * checked[0], busy: Math.max(...all) + checks * checked[1], now: all[0] + checks * checked[1], measured: true }
  }
  return { quiet: at(0), busy: at(0.8), now: load === null ? null : at(load) }
}

// ---------------------------------------------------------------------------
// map.csv
// ---------------------------------------------------------------------------

export interface TankMapRow {
  run: number
  /** In the order of the axes; a fill is a share. */
  values: number[]
  trust: 'yes' | 'no' | 'failed'
  warnings: string[]
  /** A figure the row does not have is not there: never zero. */
  figures: Partial<Record<string, number>>
  error: string
  /** Of `-verify`. */
  checkedBy: string
  verdict: string
}
export interface TankMapTable {
  axes: string[]
  rows: TankMapRow[]
  /** The numerics of the program that solved it, the least of its rows; null where a row does not say. */
  numerics: number | null
}

function csvWords(line: string): string[] {
  const out: string[] = []
  let [word, quoted] = ['', false]
  for (let i = 0; i < line.length; i++) {
    const c = line[i]
    if (quoted) {
      if (c !== '"') word += c
      else if (line[i + 1] === '"') word += line[++i]
      else quoted = false
    } else if (c === '"') quoted = true
    else if (c === ',') [out[out.length], word] = [word, '']
    else word += c
  }
  return [...out, word]
}

/** map.csv; null when it is no map's table. A row cut short is left out. */
export function parseTankMap(text: string): TankMapTable | null {
  const [head, ...lines] = text.split(/\r?\n/).filter((l) => l !== '')
  const names = head ? csvWords(head) : []
  const first = names.indexOf('trust')
  if (names[0] !== 'run' || first < 2) return null
  const WORDS = new Set(['trust', 'warnings', 'error', 'checkedBy', 'verdict', 'sameRunAs', 'program'])
  const whole = lines.map(csvWords).filter((w) => w.length === names.length)
  const made = whole.map((w) => tankNumerics(w[names.indexOf('program')]))
  const rows = whole.map((w): TankMapRow => {
    const word = (name: string) => w[names.indexOf(name)] ?? ''
    const figures: TankMapRow['figures'] = {}
    names.forEach((n, i) => {
      if (i > first && !WORDS.has(n) && w[i] !== '' && Number.isFinite(Number(w[i]))) figures[n] = Number(w[i])
    })
    return {
      run: Number(w[0]), values: w.slice(1, first).map(Number), trust: (['yes', 'no', 'failed'] as const).find((t) => t === word('trust')) ?? 'no',
      warnings: word('warnings').split(';').filter(Boolean), figures, error: word('error'), checkedBy: word('checkedBy'), verdict: word('verdict'),
    }
  })
  return { axes: names.slice(1, first), rows, numerics: made.length && !made.includes(null) ? Math.min(...made.map(Number)) : null }
}

/** The figures a map can be coloured by, in the order map.md looks for what it is about. */
export const TANK_MAP_FIGURES = ['borPerDay', 'evaporatedMass', 'timesStill', 'largestForce', 'largestAreaRatio', 'peakRate', 'largestMoment', 'pressureEnd', 'ventedMass', 'brokenShare', 'layerMixing'] as const
export type TankMapFigure = (typeof TANK_MAP_FIGURES)[number]
export const tankMapFigures = (t: Pick<TankMapTable, 'rows'>): TankMapFigure[] => TANK_MAP_FIGURES.filter((k) => t.rows.some((r) => r.figures[k] !== undefined))

export interface TankMapCell {
  /** Its place in the table's rows; null where nothing with these values has the figure. */
  row: number | null
  value: number | null
  trust: boolean
  /** Without a figure: the runs failed, are not solved yet, or have none to give. */
  why: 'failed' | 'waiting' | 'none' | null
}
export interface TankMapGrid {
  across: number[]
  down: number[]
  cells: TankMapCell[][]
  least: number
  most: number
  /** The cell with the largest value, [down, across]. */
  worst: [number, number] | null
}

/** The values of an axis: those asked for, and else those that the table holds. */
export function tankMapAxes(t: TankMapTable | null, over: readonly string[]): Array<{ name: string; values: number[] }> {
  const asked = over.map(tankMapAxis)
  if (asked.length && asked.every((a) => a !== null) && (!t || t.axes.join() === asked.map((a) => a!.name).join())) return asked as Array<{ name: string; values: number[] }>
  return (t?.axes ?? []).map((name, i) => ({ name, values: [...new Set(t!.rows.map((r) => r.values[i]))].sort((a, b) => a - b) }))
}

const same = (a: number, b: number) => Math.abs(a - b) <= 1e-9 * Math.max(Math.abs(a), Math.abs(b))

/** Two axes as a grid of what was solved, nothing between: the others at `held`, or (null) at whichever gave the most. `down` null: one row. */
export function tankMapGrid(t: TankMapTable, axes: Array<{ name: string; values: number[] }>, at: { across: number; down: number | null; figure: TankMapFigure; held: Array<number | null> }): TankMapGrid {
  const across = axes[at.across].values
  const down = at.down === null ? [0] : axes[at.down].values
  let [least, most, worst] = [Infinity, -Infinity, null as [number, number] | null]
  const others = axes.reduce((n, a, i) => (i === at.across || i === at.down || at.held[i] !== null ? n : n * a.values.length), 1)
  const cells = down.map((d, y) =>
    across.map((a, x): TankMapCell => {
      const fits = t.rows.flatMap((r, i) => (r.values.every((v, j) => same(v, j === at.across ? a : j === at.down ? d : (at.held[j] ?? v))) ? [i] : []))
      const row = fits.reduce<number | null>((m, i) => {
        const v = t.rows[i].figures[at.figure]
        return v !== undefined && (m === null || v > t.rows[m].figures[at.figure]!) ? i : m
      }, null)
      if (row === null) {
        const failed = fits.find((i) => t.rows[i].trust === 'failed')
        return { row: failed ?? fits[0] ?? null, value: null, trust: false, why: failed !== undefined ? 'failed' : fits.length < others ? 'waiting' : 'none' }
      }
      const value = t.rows[row].figures[at.figure]!
      least = Math.min(least, value)
      if (value > most) [most, worst] = [value, [y, x]]
      return { row, value, trust: t.rows[row].trust === 'yes', why: null }
    }),
  )
  return { across, down, cells, least, most, worst }
}

// ---------------------------------------------------------------------------
// One of its conditions as a tank
// ---------------------------------------------------------------------------

/** The tank of a row, for the file it is opened as; null when a value is not one that the form shows. */
export function tankOfMapRow(f: TankForm, axes: readonly string[], values: readonly number[], asked: Pick<TankMapAsked, 'cells' | 'endTime'> = { cells: null, endTime: null }): TankForm | null {
  let g: TankForm = { ...f, cells: asked.cells ?? f.cells, endTime: asked.endTime ?? f.endTime }
  for (const [i, name] of axes.entries()) {
    const value = values[i]
    if (name === 'fill') {
      g = { ...g, level: f.shape === 'box' ? Number((value * tankExtent(f)[2]).toPrecision(9)) : tankLevelAt(f, value) }
      continue
    }
    const k = seaWay(name)
    if (k) {
      if (!g.motion?.sea) return null
      g = { ...g, motion: { ...g.motion, sea: { ...g.motion.sea, [k]: value } } }
      continue
    }
    const [m, what] = name.split('.') as [TankMove, keyof TankHarmonic]
    const h = g.motion?.moves[m]
    if (!h || h.length !== 1 || (what !== 'period' && what !== 'amplitude')) return null
    g = { ...g, motion: { ...g.motion!, moves: { ...g.motion!.moves, [m]: [{ ...h[0], [what]: value }] } } }
  }
  return g
}

/** What the new file adds to the case's name: "fill0.5_rollPeriod8". */
export const tankMapLabel = (axes: readonly string[], values: readonly number[]): string =>
  axes.map((n, i) => `${(seaWay(n) ?? n).replace(/\.(\w)/, (_, c: string) => c.toUpperCase())}${Number(values[i].toPrecision(6))}`).join('_').replace(/[^\w.-]/g, '')

// ---------------------------------------------------------------------------
// Words
// ---------------------------------------------------------------------------

const MOVES: Record<TankMove, [string, string]> = { surge: ['앞뒤 이동', 'surge'], sway: ['좌우 이동', 'sway'], heave: ['위아래 이동', 'heave'], roll: ['좌우로 기울기(롤)', 'roll'], pitch: ['앞뒤로 기울기(피치)', 'pitch'], yaw: ['뱃머리 돌리기(요)', 'yaw'] }

export const tankMapMove = (m: TankMove, locale: Locale): string => MOVES[m][locale === 'ko' ? 0 : 1]
export function tankMapName(name: string, locale: Locale): string {
  const ko = locale === 'ko'
  const sea = seaWay(name)
  if (sea) return { Hs: ['유의 파고', 'Significant wave height'], Tp: ['파도의 피크 주기', 'Peak period of the waves'], heading: ['파도가 가는 방향', 'Where the waves go to'], seed: ['씨앗(파도의 우연)', 'Seed (the chance in the waves)'] }[sea][ko ? 0 : 1]
  if (name === 'fill') return ko ? '얼마나 찼나(부피)' : 'How full (by volume)'
  const [m, what] = name.split('.')
  const words = Object.hasOwn(MOVES, m) ? MOVES[m as TankMove] : null
  if (!words || (what !== 'period' && what !== 'amplitude')) return name
  return ko ? `${words[0]}: ${what === 'period' ? '주기' : '크기'}` : `${words[1][0].toUpperCase()}${words[1].slice(1)}: ${what === 'period' ? 'period' : 'size'}`
}
/** A value of an axis with its unit. */
export function tankMapValue(name: string, v: number): string {
  const unit = tankMapUnit(name)
  const shown = String(Number((name === 'fill' ? 100 * v : v).toPrecision(4)))
  return unit === '' ? shown : unit === 'deg' ? `${shown}°` : `${shown} ${unit}`
}

/** The liquid's own period of a row each way it can swing, for a box, where the formula gives the program's own number too; null where only the program's is to be had. */
export function tankMapPeriods(f: TankForm | null, natural: number): { along: number | null; across: number | null } | null {
  if (!f || f.shape !== 'box' || f.baffles.length) return null
  const own = tankPeriods(f)
  // Another tank than the one that was run (its file was changed), or another gravity: then its number stands alone.
  return Math.abs(Math.max(own.along ?? 0, own.across ?? 0) / natural - 1) < 1e-3 ? own : null
}

/** One sea state with one seed after another. */
export interface TankMapSpread {
  /** The other axes' values, in the order of `names`. */
  values: number[]
  n: number
  mean: number
  /** Over n - 1, as map.md; null with one run. */
  deviation: number | null
  least: number
  most: number
}
/** Mean and spread over the seeds of a figure, as map.md tells it; null for a map of one seed. */
export function tankMapSpread(t: TankMapTable, figure: TankMapFigure): { names: string[]; rows: TankMapSpread[] } | null {
  const at = t.axes.indexOf(TANK_MAP_SEED)
  if (at < 0 || new Set(t.rows.map((r) => r.values[at])).size < 2) return null
  const others = (v: readonly number[]) => v.filter((_, i) => i !== at)
  const groups = new Map<string, { values: number[]; v: number[] }>()
  for (const r of t.rows) {
    const values = others(r.values)
    const g = groups.get(values.join()) ?? { values, v: [] }
    groups.set(values.join(), g)
    const v = r.figures[figure]
    if (v !== undefined) g.v.push(v)
  }
  const rows = [...groups.values()].filter((g) => g.v.length).map(({ values, v }) => {
    const mean = v.reduce((s, x) => s + x, 0) / v.length
    return { values, n: v.length, mean, deviation: v.length < 2 ? null : Math.sqrt(v.reduce((s, x) => s + (x - mean) ** 2, 0) / (v.length - 1)), least: Math.min(...v), most: Math.max(...v) }
  })
  return rows.length ? { names: t.axes.filter((_, i) => i !== at), rows } : null
}

const FIGURE_WORDS: Record<TankMapFigure, [string, string, string]> = {
  borPerDay: ['하루로 늘린 증발률', 'Evaporation drawn out to a day', '%'],
  evaporatedMass: ['증발한 양', 'Evaporated mass', 'kg'],
  timesStill: ['가만히 있을 때의 몇 배 증발했나', 'Evaporated, times standing still', ''],
  largestForce: ['탱크가 받은 가장 큰 힘', 'Largest force on the tank', 'N'],
  largestAreaRatio: ['수면이 가장 넓어진 배수', 'Largest surface over that at rest', ''],
  peakRate: ['가장 빠른 증발', 'Fastest evaporation', 'kg/s'],
  largestMoment: ['탱크가 받은 가장 큰 모멘트', 'Largest moment on the tank', 'N m'],
  pressureEnd: ['끝날 때의 압력(절대압)', 'Pressure at the end (absolute)', 'Pa'],
  ventedMass: ['밖으로 내보낸 기체', 'Gas let out', 'kg'],
  brokenShare: ['수면이 부서져 있던 시간의 비율', 'Share of the time the surface was broken', ''],
  layerMixing: ['파도가 섞은 온도층이 열을 전하는 정도(평균, 섞지 않으면 1)', 'How well the layer that waves mix conducts heat (mean; 1 = not mixed)', ''],
}
export const tankMapFigureWords = (k: TankMapFigure, locale: Locale): { name: string; unit: string } => ({ name: FIGURE_WORDS[k][locale === 'ko' ? 0 : 1], unit: FIGURE_WORDS[k][2] })

/** Said of a map's row and of a single run alike; it alone leaves a row trusted. */
export const NEAR_BREAKING = {
  ko: '수면이 부서지지는 않았지만 부서짐에 가까웠습니다. 대부분은 셀을 줄여도 부서지지 않지만, 부서지면 몇 배 더 증발합니다. 셀 크기를 반으로 줄여 다시 계산해 보세요',
  en: 'the surface did not break but came near to it: most such runs hold with finer cells too, but one that breaks evaporates several times as much; compute it again with cells of half the size',
}
/** What the program warns of in a row, by its code; `trust` says whether the evaporation still holds. */
const WARNING_WORDS: Record<string, [string, string]> = {
  nearBreaking: [NEAR_BREAKING.ko, NEAR_BREAKING.en],
  surfaceBroke: ['수면이 부서졌습니다. 증발량은 잘해야 두 배 안팎으로 맞습니다', 'the surface broke: the evaporation is good to a factor of two at best'],
  closedAndBoiling: ['밀폐 탱크의 압력이 오르는 동안 벽에서 끓었습니다. 이런 끓음은 잰 자료가 없습니다', 'a closed tank boiled at its walls while its pressure rose; nothing measured is behind that'],
  underFivePeriods: ['액체가 다섯 번 출렁이기 전에 계산이 끝났습니다. 더 길게 계산하세요', 'the run ended before the liquid had swung five times: compute for longer'],
  underHundredTp: ['파도 100개보다 짧은 계산입니다. 가장 큰 값이 그 바다의 가장 큰 값이 아닙니다', 'the run is shorter than 100 waves: its largest values are not those of that sea'],
  liquidTooWarm: ['액체 속이 끓는점보다 많이 뜨거워졌습니다. 액체 속에서 끓는 것은 계산하지 않습니다', 'the liquid became much warmer than its boiling point; boiling inside it is not computed'],
  spilled: ['액체가 열린 쪽으로 넘쳐 나갔습니다', 'liquid spilled out through the open side'],
  pressureShort: ['압력을 정한 오차까지 풀지 못한 때가 있습니다', 'at times the pressure was not solved to its tolerance'],
}
export const TANK_MAP_WARNINGS = Object.keys(WARNING_WORDS)
export const tankMapWarning = (code: string, locale: Locale): string => (Object.hasOwn(WARNING_WORDS, code) ? WARNING_WORDS[code][locale === 'ko' ? 0 : 1] : code)

// ---------------------------------------------------------------------------
// The server's answers
// ---------------------------------------------------------------------------

/** How far a running map is, from its last line. */
export interface TankMapProgress {
  done: number
  total: number
  /** Its own word of what is left, s; null before it has one. */
  left: number | null
  /** It is solving the chosen rows a second time. */
  checking: boolean
}
export function tankMapProgress(lines: readonly string[]): TankMapProgress | null {
  const checking = lines.some((l) => l.startsWith('checking ') || /^\d+ runs in /.test(l))
  for (const l of [...lines].reverse()) {
    const m = /^\[(\d+)\/(\d+)\] .*about ([\d.]+) (s|min|h) left$/.exec(l) ?? /^\s*(\d+) of (\d+) done, .*about ([\d.]+) (s|min|h) left$/.exec(l)
    if (m) return { done: Number(m[1]), total: Number(m[2]), left: checking ? null : Number(m[3]) * { s: 1, min: 60, h: 3600 }[m[4] as 's' | 'min' | 'h'], checking }
    const n = /^(\d+) to run, /.exec(l)
    if (n) return { done: 0, total: Number(n[1]), left: null, checking }
  }
  return null
}

export interface TankMapReply {
  path: string
  dir: string
  source: string
  table: TankMapTable | null
  /** map.md. */
  report: string | null
  runId: string | null
  asked: TankMapAsked | null
  /** `stopped`: some of what was asked for is not solved. */
  state: 'none' | 'running' | 'stopped' | 'whole'
  /** How many combinations were asked for. */
  wanted: number
  progress: TankMapProgress | null
  /** The case was changed after this map began. */
  stale: boolean
  /** The version of ofgpu-ultrafast that made the table; null without one. */
  made: TankMade | null
  /** Why it stopped, in the program's words. */
  error: string | null
}
export interface TankMapCheck extends TankCheck {
  runs: number
  /** Those that cannot be run. */
  bad: number
  /** What the first of them says of the ship in its sea. */
  sea: TankSeaSaid | null
  /** The fills whose runs end before five of the liquid's own periods, by the program itself, which counts the plates too; null when it said of none. */
  short: TankMapShort | null
}
/** From "natural period, fill=0.3 (0.24 m high): 1.6614 s; the run is 2.2 of them, fewer than 5". */
function saidShort(lines: readonly string[]): TankMapShort | null {
  const all = lines.map((l) => /^ *natural period, .*: (?:([\d.eE+-]+) s; the run is \S+ of them(, fewer than \d+)?|none)/.exec(l)).filter((m) => m !== null)
  const few = all.filter((m) => m[2])
  return few.length ? { n: few.length, of: all.length, end: roundUp(TANK_MAP_PERIODS * Math.max(...few.map((m) => Number(m[1])))) } : null
}
/** What `map -check` printed: how many can be run, and the lines that say why the others cannot. */
export function tankMapCheck(check: TankCheck): TankMapCheck {
  const said = check.lines.map((l) => /^(\d+) of (\d+) can be run$/.exec(l)).find((m) => m !== null)
  const [good, runs] = said ? [Number(said[1]), Number(said[2])] : [0, 0]
  const reasons = check.lines.filter((l) => /^ {2}\S+=\S+: /.test(l)).map((l) => l.trim())
  return { ...check, ok: said ? good === runs : check.ok, lines: said ? reasons : check.lines, runs, bad: runs - good, sea: tankSeaSaid(check.lines), short: saidShort(check.lines) }
}
