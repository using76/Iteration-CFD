// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-14 1: the time left against the true one, on made step lines with their clock.
import { describe, expect, it } from 'vitest'
import { LogLineParser, PaceMeter, parseProgressLine, runClock, runPartWords, runProgress, type RunInfo, type RunPace, type RunProgress } from './index'

type Line = [at: number, done: number]
const run = (pace: RunPace | null, over: Partial<RunInfo> = {}) => ({ status: 'running', time: pace?.done ?? null, endTime: 100, iter: 0, targetIter: null, pace, ...over }) as RunInfo

/** What was said at the clock `at`, s: from the lines that had come by then. */
function said(lines: Line[], at: number, over: Partial<RunInfo> = {}): RunProgress {
  const meter = new PaceMeter()
  let pace: RunPace | null = null
  for (const [t, done] of lines) if (t <= at) pace = meter.take(1000 * t, done)
  return runProgress(run(pace, over), 1000 * at)!
}
/** Step lines from a rate that may change: [until this share, percent a second], one line each `every` s. */
function made(start: number, every: number, paces: Array<[number, number]>, jitter = 0): Line[] {
  const out: Line[] = []
  let [t, done, k] = [start, 0, 0]
  while (done < 100) {
    const rate = paces.find(([until]) => done < until)![1]
    t += every * (1 + jitter * Math.sin(2.7 * k++))
    done = Math.min(100, done + every * rate)
    out.push([t, done])
  }
  return out
}
const RUNS: Record<string, { lines: Line[]; changes?: number }> = {
  steady: { lines: made(1, 1, [[100, 0.8]], 0.4) },
  'steady, a line each 12 s': { lines: made(1, 12, [[100, 0.2]], 0.3) },
  'a set-up of 20 s': { lines: made(20, 0.5, [[100, 2.5]], 0.2) },
  'steps 5 times smaller at 60 %': { lines: made(1, 1, [[60, 1], [100, 0.2]]), changes: 60 },
}

describe('the time left', () => {
  for (const [name, { lines, changes }] of Object.entries(RUNS)) {
    it(name, () => {
      const end = lines.at(-1)![0]
      const table = [25, 50, 75, 90].map((p) => {
        const at = lines.find((l) => l[1] >= p)![0]
        const s = said(lines, at)
        return { share: p, state: s.state, left: s.left && Math.round(s.left), truth: Math.round(end - at), ratio: s.left && Number((s.left / (end - at)).toFixed(2)) }
      })
      for (const row of table) {
        // Before a change nobody knows of it.
        if (changes && row.share < changes) continue
        expect([name, row.share, row.state]).toEqual([name, row.share, 'told'])
        expect(row.ratio!).toBeGreaterThan(1 / 1.5)
        expect(row.ratio!).toBeLessThan(1.5)
      }
    })
  }

  it('after a change: words or a number, and from its tenth second on never under a third of the truth', () => {
    const { lines } = RUNS['steps 5 times smaller at 60 %']
    const [change, end] = [lines.find((l) => l[1] >= 60)![0], lines.at(-1)![0]]
    const states = new Set<string>()
    for (let at = change + 10; at < end - 1; at += 0.5) {
      const s = said(lines, at)
      states.add(s.state)
      if (s.left !== null) expect(s.left / (end - at), `${at - change} s after`).toBeGreaterThan(1 / 3)
    }
    expect([...states].sort()).toEqual(['changing', 'told'])
  })

  it('a run that stands still says since when, not a number, and goes on when it does', () => {
    const lines = made(1, 1, [[100, 1]]).map(([t, d]): Line => [d > 50 ? t + 60 : t, d])
    expect(said(lines, 52).left).toBeCloseTo(49, 0)
    for (const at of [63, 80, 110]) expect(said(lines, at)).toMatchObject({ state: 'stands', left: null, share: 0.5, waited: at - 51 })
    expect(said(lines, 125).state).toBe('changing')
    expect(said(lines, 150).state).toBe('told')
  })

  it('a run that has just begun says so, and a number that is told goes down between two lines', () => {
    const { lines } = RUNS.steady
    expect([said(lines, 0), said(lines, 3)].map((s) => [s.state, s.left])).toEqual([['begun', null], ['begun', null]])
    const slow = RUNS['steady, a line each 12 s'].lines
    const at = slow[20][0]
    expect(said(slow, at + 6).left! - said(slow, at).left!).toBeCloseTo(-6, 6)
  })

  it('iterations: up to the limit, and nothing where no end is known or the run is over', () => {
    const meter = new PaceMeter()
    let pace: RunPace | null = null
    for (let i = 0; i <= 200; i++) pace = meter.take(100 * i, i, 'steps')
    expect(runProgress(run(pace, { endTime: null, targetIter: 1000, time: null }), 20_000)).toMatchObject({ state: 'told', atMost: true, unit: 'steps', share: 0.2, left: 80 })
    expect(runProgress(run(pace, { endTime: null }), 20_000)).toBeNull()
    expect(runProgress(run(pace, { status: 'done' }), 20_000)).toBeNull()
    expect(runProgress(run({ ...pace!, unit: 's', done: 100 }), 20_000)!.state).toBe('ending')
  })

  // From real logs, some lines left out: the end is in seconds, and the step lines have no time.
  const LOWMACH = (t0: number, iters: number[]) => [`output final state: cases/a_jsonc/0.4  (transient: the label is the end time; t0 = ${t0} s)`, ...iters.map((n) => `iter ${String(n).padStart(6)}  |U| res 0.0073535  |p| res 7.706e-07  contErr 2.40738e-06  T [293.17, 293.959] K  rho [1.20113, 1.2043] kg/m3  p0 101349 Pa  dp0/dt 98.3818 Pa/s  M max 1.98107e-05 (cell 287) mean 1.17941e-05`)]
  const SOD = ['run: transient PIMPLE, 56 steps, ddt Euler (1st order implicit), deltaT 3.5935e-06', ...[1, 10, 20, 30, 40, 50, 56].map((n) => `step ${n} outer 5 (final): Ux 1.302e-5 Uy 0.000e0 Uz 0.000e0 p 9.241e-6 h0 8.045e-5 mass 1.066e-15 M_max 0.9936 M_mean 0.0237`)]
  const BUOYANT = ['transient: endTime 0.05 s, deltaT 0.001 s -> 50 steps x 1 pass(es) of [2 x SIMPLE + k-epsilon + T], writing at the end time only', ...[1, 25, 50].flatMap((n) => [`t = ${(n / 1000).toFixed(3)} s   step ${n}   wall 12.0 s`, '    res Ux 1.0e-3 (2)  Uy 1.0e-3 (2)  Uz 1.0e-3 (2)  p 1.0e-3 (9)', '    k 1.0e-3 (1)  epsilon 1.0e-3 (1)  T 1.0e-3 (1)  T[min,max] 293.15 293.15 K  max |sum_f phi| 1.0e-9 m3/s'])]
  const PLUME = ['transient: endTime 0.05 s, deltaT 0.001 s -> 50 steps x 1 outer iteration(s), writing at the end time only', ...[10, 30, 50].map((n) => `t = ${(n / 1000).toFixed(2)} s   step ${n}   k 2.38e-03  eps 1.08e-04  T 3.71e-02   T[min,max] 293.15 293.15   wall 5.2 s`)]
  const VOF = [0.5, 1, 2].map((t, i) => `step ${String(i + 1).padStart(5)}  t = ${String(t).padStart(10)}  dt      0.004  alphaCo 0.17  x1 sub  p_rgh 3.38e-07 -> 8.22e-09 in 8 iters  continuity 1.20e-05  alpha [-3.31e-24, 1]`)
  /** What is said after each step line, a second apart. */
  function replay(style: ConstructorParameters<typeof LogLineParser>[0], lines: string[], over: Partial<RunInfo>, deltaT: number | null = null) {
    const [parser, clock, info] = [new LogLineParser(style), runClock(deltaT), run(null, over)]
    let at = 0
    return lines.flatMap((l) => parser.feed(l)).flatMap((ev) => {
      if (ev.kind === 'iterating' || ev.kind === 'startsAt') clock.said(info, ev)
      if (ev.kind !== 'residual') return []
      clock.step(info, ev.rec, (at += 1000))
      return [runProgress(info, at)]
    })
  }
  const shares = (p: Array<RunProgress | null>) => p.map((q) => q && Number(q.share.toFixed(3)))

  it('never iterations over seconds: the steps to the end time, or the limit the program says', () => {
    const low = replay('lowmach', LOWMACH(0, [0, 50, 79]), { endTime: 0.4 }, 0.005)
    expect(shares(low)).toEqual([0.013, 0.637, 1])
    expect(low.map((p) => p!.state)).toEqual(['begun', 'begun', 'ending'])
    expect(low[0]).toMatchObject({ unit: 'steps', end: 80, atMost: false })
    const sod = replay('compressible', SOD, { endTime: 0.1 })
    expect(shares(sod)).toEqual([0.018, 0.179, 0.357, 0.536, 0.714, 0.893, 1])
    expect(sod.map((p) => p!.state === 'ending')).toEqual([false, false, false, false, false, false, true])
    expect(sod[4]).toMatchObject({ state: 'told', unit: 'steps', atMost: false })
  })
  it('a run that goes on from 0.3 s has the steps from there; without a step no share is said', () => {
    expect(shares(replay('lowmach', LOWMACH(0.3, [0, 9, 19]), { endTime: 0.4 }, 0.005))).toEqual([0.05, 0.5, 1])
    expect(shares(replay('lowmach', LOWMACH(0, [0, 50]), { endTime: 0.4 }))).toEqual([null, null])
    // Its lines have the time: it is where it is.
    expect(shares(replay('vof', VOF, { endTime: 2 }))).toEqual([0.25, 0.5, 1])
  })
  it('a time that is printed short is no measure: the steps the program says', () => {
    expect(shares(replay('buoyant', BUOYANT, { endTime: 0.05 }))).toEqual([0.02, 0.5, 1])
    expect(shares(replay('plume', PLUME, { endTime: 0.05 }))).toEqual([0.2, 0.6, 1])
  })
  it('only a run that may converge says at most', () => {
    const steady = ['iterating 40 times, relax k 0.7 epsilon 0.7', ...[1, 10, 20, 30].map((n) => `${String(n).padStart(7)}  epsilon res 6.946e-01 (17)  k res 5.733e-01 (16)  max dk/k 8.364e-01`)]
    expect(replay('kEpsilon', steady, { endTime: null }).at(-1)).toMatchObject({ state: 'told', atMost: true, share: 0.75 })
    expect(replay('compressible', SOD, { endTime: null, targetIter: 56 }).at(-2)).toMatchObject({ atMost: false })
  })
  it('a case that is solved six times over (ofgpu-datacentre with a sweep) counts through', () => {
    const [clock, info] = [runClock(null, 20), run(null, { endTime: null, targetIter: 120, fixedSteps: true })]
    const said = [10, 20, 10, 20, 10, 20, 10, 20, 10, 20, 10, 20].map((iter, i) => {
      clock.step(info, { iter, time: null }, 1000 * i)
      return runProgress(info, 1000 * i)!.share
    })
    expect(said.map((v) => Math.round(12 * v))).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
  })
  it('a program without step lines says nothing of a share', () => {
    expect(runProgress(run(null, { binary: 'ofgpu-cht', endTime: null, targetIter: 40 }), 0)).toBeNull()
    expect(runProgress(run(null, { binary: 'ofgpu-vof', endTime: 2 }), 0)).toMatchObject({ state: 'begun', share: 0 })
  })

  it('a program of two halves begins again', () => {
    const meter = new PaceMeter()
    for (let i = 0; i <= 20; i++) meter.take(1000 * i, 5 * i)
    expect(meter.take(21_000, 1)).toMatchObject({ quick: null, slow: null, gap: 0 })
  })
})

// GUI-16 4: `progress: <k> of <n> steps, t = <t> of <end> s, <part>` on stderr (SPEC-LIT 31.5).
describe('the line every program tells its progress with', () => {
  it('is read with each of its parts left out', () => {
    const p = (l: string) => parseProgressLine(l)
    expect(p('progress: 1200 of 4000 steps, t = 0.6 of 2 s')).toEqual({ done: 1200, total: 4000, unit: 'steps', time: 0.6, end: 2, part: null })
    expect(p('progress: 37 of 200 iterations, region die')).toEqual({ done: 37, total: 200, unit: 'iterations', time: null, end: null, part: 'region die' })
    expect(p('progress: 512 steps, t = 3.1e-05 of 2 s\r')).toEqual({ done: 512, total: null, unit: 'steps', time: 3.1e-5, end: 2, part: null })
    expect(p('progress: 9 iterations')).toMatchObject({ done: 9, total: null, part: null })
    expect(p('progress: 5 of 20 iterations, sweep 2 of 6')).toMatchObject({ total: 20, part: 'sweep 2 of 6' })
    expect(p('progress: 5 of 20 steps, t = 1 of 4 s, a wall, inside')).toMatchObject({ time: 1, end: 4, part: 'a wall, inside' })
    for (const l of ['  progress: 5 of 20 steps', 'progress: half way', 'progress: 5 of 20 steps done', 'progress: 5 of steps', 'ofgpu-vof: progress: 5 steps', 'progress: 5 of 20 steps, ']) expect(p(l), l).toBeNull()
  })

  /** What is said after each line, 2 s apart. */
  const told = (lines: string[], over: Partial<RunInfo> = {}, each: number | null = null) => {
    const [clock, info] = [runClock(null, each), run(null, { binary: 'ofgpu-cht', endTime: null, ...over })]
    return lines.map((l, i) => (clock.progress(info, parseProgressLine(l)!, 2000 * i), { ...runProgress(info, 2000 * i), info: { ...info } }))
  }
  it('a program without step lines of its own has a share and a time left', () => {
    const r = told([1, 2, 3, 4, 5].map((k) => `progress: ${20 * k} of 200 iterations`))
    expect(r.map((p) => p.share)).toEqual([0.1, 0.2, 0.3, 0.4, 0.5])
    expect(r[4]).toMatchObject({ state: 'told', left: 10, atMost: true })
    const s = told([1, 2, 3, 4, 5].map((k) => `progress: ${20 * k} of 200 steps, t = ${k} of 10 s`))
    expect(s[4]).toMatchObject({ state: 'told', left: 10, atMost: false, info: { time: 5, endTime: 10, iter: 100, targetIter: 200 } })
  })
  it('steps of a length of their own are told by the time', () => {
    const r = told([1, 2, 3, 4].map((k) => `progress: ${k * k} steps, t = ${k / 2} of 4 s`), { binary: 'ofgpu-vof' })
    expect(r.map((p) => p.share)).toEqual([0.125, 0.25, 0.375, 0.5])
    expect(r[3]).toMatchObject({ left: 8, atMost: false, unit: 's' })
  })
  it('without an end there is no share', () => {
    expect(told(['progress: 9 steps'])[0]).toEqual({ info: expect.objectContaining({ iter: 9, targetIter: null }) })
  })
  it('a new part begins again at 1, and is a part of its own', () => {
    const r = told(['progress: 40 of 50 iterations', 'progress: 45 of 50 iterations', 'progress: 1 of 200 iterations, region die', 'progress: 200 of 200 iterations, region die', 'progress: 210 of 400 iterations, region solder'])
    expect(r.map((p) => p.part)).toEqual([null, null, 'region die', 'region die', 'region solder'])
    // Of the part alone, and the pace of the one before is no measure of it.
    expect(r[2]).toMatchObject({ share: 0.005, state: 'begun' })
    expect(r[3]).toMatchObject({ state: 'ending', part: 'region die' })
    expect(r[4]).toMatchObject({ share: 0.525, state: 'begun' })
  })
  it('parts that are counted are one run', () => {
    const lines = [1, 2, 3].flatMap((i) => [10, 20].map((k) => `progress: ${k} of 20 iterations, sweep ${i} of 3`))
    const r = told(lines, { binary: 'ofgpu-datacentre', targetIter: 60, fixedSteps: true }, 20)
    expect(r.map((p) => Math.round(6 * p.share!))).toEqual([1, 2, 3, 4, 5, 6])
    expect(r[4]).toMatchObject({ state: 'told', atMost: false, part: null, info: { iter: 50, targetIter: 60, part: 'sweep 3 of 3' } })
  })
  it('GUI-18: the solve before the sweep is one of them: the lines of ofgpu-datacentre are one share over the whole', () => {
    // From a real run: one solve of the case as it is, then five, 200 iterations each; the sweep's own count is of five.
    const lines = ['7 of 200 iterations', '100 of 200 iterations', '198 of 200 iterations', '4 of 200 iterations, sweep 1 of 5', '200 of 200 iterations, sweep 1 of 5', '100 of 200 iterations, sweep 3 of 5', '57 of 200 iterations, sweep 5 of 5', '200 of 200 iterations, sweep 5 of 5']
    const r = told(lines.map((l) => `progress: ${l}`), { binary: 'ofgpu-datacentre', targetIter: 1200, fixedSteps: true }, 200)
    expect(r.map((p) => p.info.iter)).toEqual([7, 100, 198, 204, 400, 700, 1057, 1200])
    expect(r.map((p) => p.info.targetIter)).toEqual(lines.map(() => 1200))
    expect(r.map((p) => p.state === 'ending')).toEqual(lines.map((_, i) => i === 7))
    expect(r[3]).toMatchObject({ state: 'told', part: null })
  })
  it('once a run tells it, its step lines are no measure any more', () => {
    const [clock, info] = [runClock(), run(null, { binary: 'ofgpu-buoyant', endTime: null, targetIter: 7 })]
    clock.step(info, { iter: 1, time: null }, 0)
    clock.progress(info, parseProgressLine('progress: 10 of 100 steps, t = 1 of 10 s')!, 2000)
    clock.step(info, { iter: 11, time: 1.1 }, 2100)
    expect(info.pace).toMatchObject({ at: 2000, done: 10, unit: 'steps' })
  })
})

describe('GUI-19: the lines of a map and of a check of the tank programs', () => {
  const line = (l: string) => parseProgressLine(l)!
  it('a map at work on a long condition does not stand, and its time left is that of its rows', () => {
    const [clock, info] = [runClock(), run(null, { binary: 'ofgpu-ultrafast-map', endTime: 40, targetIter: 12, fixedSteps: true })]
    expect(runProgress(info, 0)).toBeNull()
    for (const k of [0, 1, 2, 3, 4]) clock.take(info, k, 'steps', 5000 * k)
    const alone = { ...info }
    clock.ofMap(info, line('progress: 721 steps, t = 17.6974 of 200 s, run 5 of 12'), 50_000)
    expect(runProgress(alone, 51_000)).toMatchObject({ state: 'stands', share: 4 / 12 })
    expect(runProgress(info, 51_000)).toMatchObject({ state: 'told', share: 4 / 12, part: null, left: 40 - 31 })
    expect(info).toMatchObject({ part: 'run 5 of 12', targetIter: 12, endTime: 40 })
    // Where the map has a word of its own of the time left, that is told, as it stands beside the table.
    const own = { ...info, pace: { ...info.pace!, left: 23 } }
    expect(runProgress(own, 51_000)).toMatchObject({ state: 'told', left: 23, atMost: false })
    // Without a line of either kind it does.
    expect(runProgress(info, 75_000)).toMatchObject({ state: 'stands', waited: 25 })
    clock.mapChecks(info)
    clock.ofMap(info, line('progress: 473 steps, t = 10.9996 of 40 s, check 1 of 1, the finer cells'), 60_000)
    expect([runProgress(info, 60_000), info.part]).toEqual([null, 'check 1 of 1, the finer cells'])
  })
  it('a line of ofgpu-vof that comes late never takes a check back', () => {
    const [clock, info] = [runClock(), run(null, { binary: 'ofgpu-ultrafast-verify', endTime: 2 })]
    clock.ofCheck(info, line('progress: 657 steps, t = 1.2 of 2 s, the fast solver'), false, 0)
    expect([runProgress(info, 0), info.part]).toEqual([null, 'the fast solver'])
    // `accurate run: 53.1 %  t 1.0615` came 0.2 s before this one in a real run.
    clock.take(info, 1.0615, 's', 1000)
    clock.ofCheck(info, line('progress: 269 steps, t = 1.0575 of 2 s, the accurate solver'), false, 1200)
    expect(runProgress(info, 1200)!.share).toBe(1.0615 / 2)
    clock.take(info, 1.05, 's', 1300)
    expect(runProgress(info, 1300)!.share).toBe(1.0615 / 2)
  })
  it('the parts are said in the words of the page', () => {
    const say = (p: string) => (['ko', 'en'] as const).map((l) => runPartWords(p, l))
    expect(say('run 4 of 12')).toEqual([null, null])
    expect(say('check 1 of 2, the finer cells')).toEqual(['확인 2개 중 1번째, 더 잘게 나눈 칸', 'check 1 of 2, finer cells'])
    expect(say('the accurate solver')).toEqual(['정확한 계산', 'the accurate run'])
    expect(say('sweep 2 of 5')).toEqual(['sweep 2 of 5', 'sweep 2 of 5'])
    expect(say('region die')).toEqual(['region die', 'region die'])
  })
})
