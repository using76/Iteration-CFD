// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// How far a run is and what it still needs (GUI-14), from its own pace: the server times each step line, and what is left
// is told from the last stretch and not from the start, for the set-up is long and a step gets smaller when a wave breaks.
import type { RunInfo } from './protocol'
import type { Locale } from './i18n'
import { getBinary } from './registry'
import type { ParsedLine, ProgressLine } from './residuals'

/** The pace of a run at its last step line. The rates are in seconds of the flow, or iterations, for each second of the clock. */
export interface RunPace {
  /** The clock at the last step line, ms. */
  at: number
  /** The time it had reached, or the steps or iterations it had done: `unit` says which, and only an end in the same is compared with it. */
  done: number
  unit: 's' | 'steps'
  /** Over the last ten seconds, and over the last minute; null for a run that has just begun. */
  quick: number | null
  slow: number | null
  /** The longest wait between two step lines of the last minute, ms. */
  gap: number
  /** `done` is of this part of the run alone, whose number of parts nobody told. */
  part?: string
  /** Where `done` ends, if the run's own end time is not that: a check on finer cells goes through that time twice. */
  end?: number
  /** The clock at a later line that says it is at work but not how far the whole is, ms. */
  alive?: number
  /** What the program itself last said is left, s: a map knows how far the conditions it is at are, and its rows do not. */
  left?: number
}

export const PACE = {
  /** The two stretches, ms, and the step lines each has at least. */
  quick: 10_000, slow: 60_000, quickLines: 3, slowLines: 6,
  /** No number before this, ms. */
  begun: 3_000,
  /** Two stretches further apart than this: the pace is changing. */
  jump: 3,
  /** Without a step line for so many of its longest waits, and this long, ms, a run is said to be at a stand. */
  waits: 4, stand: 10_000,
} as const

/** The clock beside the step lines of one run. */
export class PaceMeter {
  private s: Array<[at: number, done: number]> = []

  private unit: RunPace['unit'] = 's'

  private part: string | undefined

  take(at: number, done: number, unit: RunPace['unit'] = 's', part?: string): RunPace {
    // A program of two halves begins again.
    if (this.s.length && (done < this.s[this.s.length - 1][1] || unit !== this.unit || part !== this.part)) this.s = []
    ;[this.unit, this.part] = [unit, part]
    const n = this.s.length
    // Many lines in a quarter of a second are one.
    if (n > 1 && at - this.s[n - 2][0] < 250) this.s[n - 1] = [at, done]
    else this.s.push([at, done])
    while (this.s.length > PACE.slowLines + 1 && this.s[1][0] <= at - PACE.slow) this.s.shift()
    const from = this.s[0]
    const rate = (span: number, lines: number): number => {
      let i = Math.max(0, this.s.length - 1 - lines)
      while (i > 0 && this.s[i][0] > at - span) i--
      return (done - this.s[i][1]) / Math.max(at - this.s[i][0], 1) * 1000
    }
    const begun = this.s.length <= PACE.quickLines || at - from[0] < PACE.begun
    return { at, done, unit, quick: begun ? null : rate(PACE.quick, PACE.quickLines), slow: begun ? null : rate(PACE.slow, PACE.slowLines), gap: this.s.reduce((m, q, i) => (i ? Math.max(m, q[0] - this.s[i - 1][0]) : m), 0), ...(part === undefined ? {} : { part }) }
  }
}

export interface RunProgress {
  /** 0..1. */
  share: number
  /** `begun`: too early to say. `changing`: the pace jumped. `stands`: no step for longer than usual. `ending`: the last step is done, the results are being written. */
  state: 'told' | 'begun' | 'changing' | 'stands' | 'ending'
  /** Seconds still to go; null unless `told`. */
  left: number | null
  /** A steady run may converge before its limit: `left` is then the most. A number of steps to an end time is walked to its end. */
  atMost: boolean
  /** Seconds since its last step; of `stands`. */
  waited: number
  done: number
  end: number
  unit: RunPace['unit']
  /** All of this is of that part of the run alone; null: of the whole. */
  part: string | null
}

type Timed = Pick<RunInfo, 'binary' | 'endTime' | 'targetIter' | 'fixedSteps' | 'pace'> & Partial<Pick<RunInfo, 'iter' | 'time' | 'part'>>

/** Their progress lines are of a part each, and only they themselves know the whole. */
export const RUN_CHECK = 'ofgpu-ultrafast-verify'
const RUN_MAP = 'ofgpu-ultrafast-map'
/** A run whose step lines are those of one of many conditions, or of one of two halves: its count and time are not theirs. */
export const runOfParts = (binary: string): boolean => binary === RUN_CHECK || binary === RUN_MAP
const FIRST_HALF = 'the fast solver'

const PART_WORDS: Record<string, [string, string]> = {
  [FIRST_HALF]: ['빠른 계산', 'the fast run'], 'the finer cells': ['더 잘게 나눈 칸', 'finer cells'], 'the accurate solver': ['정확한 계산', 'the accurate run'],
}
/**
 * The part a run is in as a screen says it; a program's own words where they are not of the tank's programs. Null for a map's
 * condition: of those solved side by side it names the one that began first, which may be the same to the end (docs/17 C591).
 */
export function runPartWords(part: string, locale: Locale): string | null {
  const k = locale === 'ko' ? 0 : 1
  if (/^run \d+ of \d+$/.test(part)) return null
  return part.split(', ').map((p) => {
    const m = /^check (\d+) of (\d+)$/.exec(p)
    if (m) return [`확인 ${m[2]}개 중 ${m[1]}번째`, `check ${m[1]} of ${m[2]}`][k]
    return Object.hasOwn(PART_WORDS, p) ? PART_WORDS[p][k] : p
  }).join(', ')
}

/** A part that says which of how many it is: `sweep 2 of 6`. */
const RE_COUNTED = /(\d+) of (\d+)$/

/**
 * What a run counts, from its lines: `info` gets the pace, and the limit where the program or its options give one. `deltaT`
 * is the step it was started with (-deltaT), for a program whose step lines do not say the time (ofgpu-lowmach).
 * `each`: a program that solves the case several times over (ofgpu-datacentre with a sweep) counts to it every time.
 */
export function runClock(deltaT: number | null = null, each: number | null = null) {
  const meter = new PaceMeter()
  let [t0, fromZero, last, before] = [0, false, 0, 0]
  let tells = false
  /** How often such a program solves the case in all: known before its first line. */
  let solves: number | null = null
  return {
    /** A line that names the limit, or the time a run goes on from. */
    said(info: Timed, ev: Extract<ParsedLine, { kind: 'iterating' | 'startsAt' }>): void {
      if (ev.kind === 'startsAt') return void (t0 = ev.time)
      info.targetIter ??= ev.total
      if (ev.fixed) info.fixedSteps = true
    },
    step(info: Timed, rec: { iter: number | null; time: number | null }, at: number): void {
      if (tells) return
      if (rec.time === null && info.endTime && deltaT && !info.fixedSteps) {
        info.targetIter = Math.max(1, Math.round((info.endTime - t0) / deltaT))
        info.fixedSteps = true
      }
      // Steps the program has counted out beat a time it prints to two or three places.
      if (rec.time !== null && info.endTime !== null && !info.fixedSteps) return void (info.pace = meter.take(at, rec.time))
      if (rec.iter === null) return
      // ofgpu-lowmach counts from 0, and says a step when it is done.
      if (rec.iter === 0) fromZero = true
      if (each && rec.iter < last) before += each
      last = rec.iter
      info.pace = meter.take(at, before + rec.iter + (fromZero ? 1 : 0), 'steps')
    },
    /** A line of a program that tells its progress itself. */
    take(info: Timed, done: number, unit: RunPace['unit'], at: number, left: number | null = null): void {
      if (!tells) info.pace = { ...meter.take(at, done, unit), ...(left === null ? {} : { left }) }
    },
    /** A map's `progress:` line: which condition it is at. How far the map is, its rows alone say (docs/17 C565). */
    ofMap(info: Timed, p: ProgressLine, at: number): void {
      if (p.part !== null) info.part = p.part
      if (info.pace) info.pace = { ...info.pace, alive: at }
    },
    /** The rows of a map are done and some are computed again. How long that takes nobody knows: no share from here on. */
    mapChecks(info: Timed): void {
      delete info.pace
      delete info.part
    },
    /**
     * A check's `progress:` line. On finer cells (`fine`) both halves go to the same time and are one run of twice that; the
     * second is up to five times as slow, so nothing is said of the time left before it. Beside ofgpu-vof the first half is a
     * hundredth of the work and has no share.
     */
    ofCheck(info: Timed, p: ProgressLine, fine: boolean, at: number): void {
      if (p.part !== null) info.part = p.part
      const first = p.part === FIRST_HALF
      if (p.time === null || p.end === null || (first && !fine)) return
      tells = true
      const { part: _, ...pace } = meter.take(at, Math.max(p.time + (fine && !first ? p.end : 0), info.pace?.done ?? 0), 's', first ? 'first' : 'second')
      info.pace = { ...pace, end: fine ? 2 * p.end : p.end, ...(first ? { quick: null, slow: null } : {}) }
    },
    /** A `progress:` line. From the first on it is the measure, and the step lines are none. */
    progress(info: Timed, p: ProgressLine, at: number): void {
      if (p.time !== null) [info.time, info.endTime] = [p.time, p.end]
      const counted = p.part === null || p.total === null ? null : RE_COUNTED.exec(p.part)
      // Parts that are counted, each as long as the others, are one run.
      let [i, n] = counted ? [Number(counted[1]), Number(counted[2])] : [1, 1]
      // The solve before a sweep is no part of the program's count, and is as long as each of the others.
      if (each && p.total === each) {
        solves ??= info.targetIter === null ? 1 : Math.round(info.targetIter / each)
        if (!counted && p.part === null) n = Math.max(solves, 1)
        else if (counted && solves === n + 1) [i, n] = [i + 1, solves]
      }
      const [done, total] = [(i - 1) * (p.total ?? 0) + p.done, p.total === null ? null : n * p.total]
      info.iter = done
      if (p.part !== null) info.part = p.part
      else delete info.part
      const part = counted ? undefined : (p.part ?? undefined)
      if (total === null && p.time === null) return this.step(info, { iter: done, time: null }, at)
      tells = true
      if (total === null) return void (info.pace = meter.take(at, p.time!, 's', part))
      info.targetIter = total
      if (p.unit === 'steps') info.fixedSteps = true
      info.pace = meter.take(at, done, 'steps', part)
    },
  }
}

/** Null where the end is not known, and for a run that is not running. `now` is the clock, ms. */
export function runProgress(run: Pick<RunInfo, 'status' | 'binary' | 'endTime' | 'targetIter' | 'fixedSteps' | 'pace'>, now: number): RunProgress | null {
  if (run.status !== 'running') return null
  const pace = run.pace ?? null
  // Before the first step line: nothing of a program that has none.
  if (!pace && (runOfParts(run.binary) || ['none', 'cht'].includes(getBinary(run.binary)?.residualStyle ?? ''))) return null
  const unit = pace?.unit ?? (run.endTime ? 's' : 'steps')
  const end = pace?.end ?? (unit === 's' ? run.endTime : run.targetIter)
  if (!end || !(end > 0)) return null
  const done = pace?.done ?? 0
  const share = Math.min(Math.max(done / end, 0), 1)
  const since = pace ? Math.max(0, now - pace.at) : 0
  const waited = pace?.alive === undefined ? since : Math.max(0, now - Math.max(pace.at, pace.alive))
  const said = (state: RunProgress['state'], left: number | null = null): RunProgress => ({ share, state, left, atMost: unit === 'steps' && !run.fixedSteps, waited: waited / 1000, done, end, unit, part: pace?.part ?? null })
  if (share >= 1 - 1e-9) return said('ending')
  if (!pace) return said('begun')
  if (waited > Math.max(PACE.stand, PACE.waits * pace.gap)) return said('stands')
  if (pace.left !== undefined) return said('told', pace.left)
  if (pace.quick === null || pace.slow === null) return said('begun')
  const slower = Math.min(pace.quick, pace.slow)
  if (!(slower > 0) || Math.max(pace.quick, pace.slow) > PACE.jump * slower) return said('changing')
  // Between two step lines the time goes on.
  const left = (end - done) / slower
  return said('told', Math.max(left - since / 1000, 0.1 * left))
}
