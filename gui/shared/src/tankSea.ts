// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// A sea as the tank's motion (GUI-09c): vof.motion.spectrum of ofgpu-ultrafast (ultrafast-mode/README.md, "바다"; THEORY.md
// 20) - the ship's response file, what -check says of the ship, and where the waves come from in words. Pure.
import type { Locale } from './i18n'

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const obj = (v: unknown): Record<string, unknown> => (isObj(v) ? v : {})

/** Peak periods in a run whose largest value stands for the sea: ultrafast-mode/src/sea.rs PEAKS. */
export const TANK_SEA_PEAKS = 100

/** ofgpu-vof does not know the key: `verify` hands it the motion as a table. */
export const tankSeaKeys = (json: unknown): string[] => ((obj(obj(obj(json).vof).motion).spectrum ?? null) === null ? [] : ['/vof/motion/spectrum'])

/** Where ofgpu-ultrafast refuses a case's sea, but for what is in the ship's file (src/sea.rs JsonSea::lower, src/motion.rs). */
export function tankSeaFaults(json: unknown): Array<{ pointer: string; message: string }> {
  if (!tankSeaKeys(json).length) return []
  const AT = '/vof/motion/spectrum'
  const out: Array<{ pointer: string; message: string }> = []
  const add = (at: string, message: string) => out.push({ pointer: at, message })
  const motion = obj(obj(obj(json).vof).motion)
  const s = motion.spectrum
  if (!isObj(s)) return [{ pointer: AT, message: 'is {Hs, Tp, heading, rao, seed, gamma, duration}' }]
  const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
  for (const k of ['translation', 'rotation', 'table']) if ((motion[k] ?? null) !== null) add(`/vof/motion/${k}`, 'stands beside spectrum: a motion is harmonics, a table or a sea, one of the three')
  if ((motion.centre ?? null) === null) add('/vof/motion', "centre is missing: the point the ship's response speaks of, m")
  if ((motion.rampTime ?? null) !== null && !(num(motion.rampTime) && motion.rampTime >= 0)) add('/vof/motion/rampTime', 'is a time in s, 0 or more')
  const KNOWN = ['Hs', 'Tp', 'gamma', 'heading', 'rao', 'seed', 'duration']
  for (const k of Object.keys(s)) if (!KNOWN.includes(k)) add(`${AT}/${k}`, `is not a key of a sea, which are ${KNOWN.join(', ')}`)
  for (const k of ['Hs', 'Tp']) if (!(num(s[k]) && (s[k] as number) > 0)) add(`${AT}/${k}`, 'is stated, and above zero')
  if (!num(s.heading)) add(`${AT}/heading`, 'is stated: where the waves go to, degrees from the bow towards port')
  if ((s.gamma ?? null) !== null && !(num(s.gamma) && s.gamma >= 1 && s.gamma <= 10)) add(`${AT}/gamma`, 'is 1 to 10')
  if ((s.seed ?? null) !== null && !(num(s.seed) && s.seed >= 0 && Number.isInteger(s.seed))) add(`${AT}/seed`, 'is a whole number, 0 or more')
  const end = obj(obj(json).run).endTime
  if ((s.duration ?? null) !== null && !(num(s.duration) && s.duration > 0 && !(num(end) && end > s.duration))) add(`${AT}/duration`, 'is above zero and not under run.endTime')
  if (typeof s.rao !== 'string') add(`${AT}/rao`, "is missing: a sea moves a tank through its ship; name a file with the ship's response")
  return out
}

/** The format of the ship's file. The numbers are made up and are no ship's. */
export const TANK_RAO_FORMAT = `# These numbers are made up. They are no ship's.
# period heading  surge sway heave  roll pitch yaw  six phases (degrees)
  4      90       0     0.1  0.1    0.2  0.1   0    0 90 0 -90 90 0
  25     90       0     0.9  1.0    1.0  0.1   0    0 90 0 -90 90 0
`

export interface TankRao {
  /** Shortest and longest, s. */
  periods: [number, number]
  headings: number[]
  /** The file says itself that its numbers are no ship's, as the example of the format does. */
  madeUp: boolean
}
/** The ship's file as the program reads it (src/sea.rs Rao::read), or what is wrong with it. `ship` false: it is no such file at all. */
export function parseTankRao(text: string): { ok: true; rao: TankRao } | { ok: false; ship: boolean; ko: string; en: string } {
  const rows: number[][] = []
  const bad = (ko: string, en: string) => ({ ok: false as const, ship: rows.length > 0, ko, en })
  for (const [i, whole] of text.split(/\n/).entries()) {
    const words = whole.split('#')[0].split(/[, \t\r]+/).filter(Boolean)
    if (!words.length) continue
    const v = words.map(Number)
    const n = i + 1
    if (v.length !== 14 || !v.every(Number.isFinite)) return bad(`${n}번째 줄: 숫자 14개가 아닙니다(주기, 방향, 응답 여섯, 위상 여섯).`, `line ${n}: not fourteen numbers (period, heading, six responses, six phases).`)
    if (!(v[0] > 0) || v.slice(2, 8).some((a) => a < 0)) return bad(`${n}번째 줄: 주기는 0보다 크고 응답은 0 이상이어야 합니다. 부호는 위상에 넣습니다.`, `line ${n}: a period is above zero and a response not below it; a sign goes into the phase.`)
    if (rows.some((r) => r[0] === v[0] && r[1] === v[1])) return bad(`${n}번째 줄: ${v[0]} s, ${v[1]}도가 두 번 있습니다.`, `line ${n}: a second row for ${v[0]} s at ${v[1]} degrees.`)
    rows.push(v)
  }
  const sorted = (k: number) => [...new Set(rows.map((r) => r[k]))].sort((a, b) => a - b)
  const [periods, headings] = [sorted(0), sorted(1)]
  if (periods.length < 2) return bad('주기가 두 가지 이상 있어야 합니다.', 'it takes two periods at least.')
  if (rows.length !== periods.length * headings.length) return bad('방향마다 주기가 모두 같아야 합니다.', 'every heading needs every period.')
  return { ok: true, rao: { periods: [periods[0], periods.at(-1)!], headings, madeUp: /made up|no ship'?s|배의 값이 아닙니다|지어낸/i.test(text) } }
}

/** A ship's file of the workspace, for the form's list. */
export interface TankRaoFile {
  /** As the case names it, from the folder the case is in. */
  name: string
  rao: TankRao | null
  /** Why the program would refuse it. */
  fault: { ko: string; en: string } | null
}

/** What the server answers about a sea in the form, saved or not (POST /api/tank/sea). */
export interface TankSeaReply {
  /** The files of the workspace that are, or nearly are, a ship's response. */
  files: TankRaoFile[]
  /** The chosen file; null with none chosen. One that is not there or not whole has its fault. */
  ship: TankRaoFile | null
  said: TankSeaSaid | null
  /** The program's own lines about the sea and the ship. */
  lines: string[]
  /** Why there are no figures, where the program refused the sea. */
  refused: string | null
}

/** What -check says of the ship in this sea. */
export interface TankSeaSaid {
  /** Twice the standard deviation: m, or degrees for the last three. */
  significant: { surge: number; sway: number; heave: number; roll: number; pitch: number; yaw: number }
  /** m/s2 at the middle of the tank, without gravity, and when. */
  acceleration: number
  at: number
  /** The run over the peak period. */
  peaks: number
}
/** The lines of -check that are about the sea. */
export const tankSeaLines = (lines: readonly string[]): string[] => lines.filter((l) => /^\s*(sea: |ship: |significant amplitudes|largest acceleration|the run is [\d.e+-]+ peak|note: .*(peak periods|slice|ship|heading|ramp|wave))/.test(l)).map((l) => l.trim())
export function tankSeaSaid(lines: readonly string[]): TankSeaSaid | null {
  const find = (re: RegExp) => lines.map((l) => re.exec(l)).find((m) => m !== null)?.slice(1).map(Number)
  const s = find(/roll ([\d.e+-]+) degrees, pitch ([\d.e+-]+), yaw ([\d.e+-]+); surge ([\d.e+-]+) m, sway ([\d.e+-]+), heave ([\d.e+-]+)/)
  const a = find(/largest acceleration at the middle of the tank, gravity apart: ([\d.e+-]+) m\/s2 at ([\d.e+-]+) s/)
  const p = find(/the run is ([\d.e+-]+) peak periods long/)
  if (!s || !a || !p) return null
  const [roll, pitch, yaw, surge, sway, heave] = s
  return { significant: { surge, sway, heave, roll, pitch, yaw }, acceleration: a[0], at: a[1], peaks: p[0] }
}

/** Where the waves come from. The heading is where they go to, from the bow towards port: 180 is a sea from ahead. */
export function tankSeaFrom(heading: number, locale: Locale): string {
  const FROM: Array<[string, string]> = [
    ['뒤에서', 'from astern'], ['오른쪽(우현) 뒤에서', 'from the starboard quarter'], ['오른쪽(우현)에서', 'from starboard'], ['오른쪽(우현) 앞에서', 'from the starboard bow'],
    ['앞에서', 'from ahead'], ['왼쪽(좌현) 앞에서', 'from the port bow'], ['왼쪽(좌현)에서', 'from port'], ['왼쪽(좌현) 뒤에서', 'from the port quarter'],
  ]
  return FROM[((Math.round(heading / 45) % 8) + 8) % 8][locale === 'ko' ? 0 : 1]
}
