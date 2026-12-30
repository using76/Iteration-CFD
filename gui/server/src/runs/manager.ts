// The run manager: validate a request against the registry, queue it behind
// the GPU, spawn it, parse every line it prints, and tell everyone watching.
//
// Reconstructed along with the rest of this directory - see types.ts. Two of
// the review findings this directory carried are fixed as it is written rather
// than after: S1's missing stream error listeners (store.ts) and S2's phantom
// running run when launch throws (launch() below).
import fsp from 'node:fs/promises'
import path from 'node:path'
import readline from 'node:readline'
import { runOfParts, RUN_CHECK, BINARY_NAMES, checkArgValue, DEFAULT_RUN_PRECISION, getBinary, isJsonCase, isTankNamed, tankBoilingKeys, tankGasOf, tankMixingKeys, tankLoadKeys, tankSeaKeys, tankWallKeys, TANK_MAP_BINARY, jsonCaseOutputDir, LogLineParser, parseProgressLine, runClock, runSpeedOf, tankKindOf, tankMapProgress, RUN_PRECISIONS, RESIDUAL_SERIES_ORDER, type LogLine, type MetricRecord, type ResidualRecord, type RunEndWord, type RunInfo, type RunPrecision, type RunSpeedTank, type RunStatus } from '@cfd/shared'
import type { ServerConfig } from '../config.js'
import { createGpuMonitor, type GpuMonitor } from '../gpu/index.js'
import { silentLogger, type Logger } from '../log.js'
import { readCaseJsonc } from '../formats/casejsonc.js'
import { tankCopyOf, writeTankCopy } from '../formats/tankCopy.js'
import { folderFluid } from '../tools/folderFluid.js'
import { monitorRunFault } from '../tools/monitor.js'
import { resolveInWorkspace } from '../workspace/paths.js'
import { availableBinaries as detectBinaries, buildArgv, dispatch, findBinary, killTree, readsNoCase, runHeaderLine, SINGLE_BUILD_COMMAND, type DispatchOptions, type SpawnedRun } from './dispatch.js'
import { runPlan, type RunPlan } from './plan.js'
import { collectRunProvenance } from './provenance.js'
import { createRunSpeeds } from './speeds.js'
import { loadPastRuns, nullRunFiles, openRun, readPastLog, readPastSeries, type RunFiles } from './store.js'
import { vofKnows, type VofKnows } from './vofNames.js'
import { isTerminal, RunRequestError, type LogWindow, type RunEvent, type RunManagerHandle, type StartRunOptions, type WaitOptions } from './types.js'

export type { RunManagerHandle } from './types.js'

/** Lines kept in memory per run. Everything is still on disk in log.txt. */
export const LOG_RING = 5000

interface LiveRun {
  info: RunInfo
  lines: LogLine[]
  /** seq of lines[0]; the ring drops the front, so index != seq. */
  firstSeq: number
  residuals: ResidualRecord[]
  metrics: MetricRecord[]
  files: RunFiles
  /** The request as given, kept apart from RunInfo so argv can be rebuilt on launch. */
  positionals: string[]
  args: StartRunOptions['args']
  parser: LogLineParser
  proc: ReturnType<typeof dispatch> | null
  waiters: Set<() => void>
  exited: (() => void) | null
  usesGpu: boolean
  /** The clock beside its step lines, and the first and last of them. */
  clock: ReturnType<typeof runClock>
  steps: { from: { at: number; iter: number } | null; to: { at: number; iter: number } | null }
  /** Its first lines, which the ring drops: they name the mesh. */
  head: string[]
  tank: RunSpeedTank | null
  plan: RunPlan | null
  /** The program gets a copy of the case without the keys of ofgpu-ultrafast that ask for output alone. */
  copies: boolean
}

const untimed = (deltaT: number | null = null, each: number | null = null): Pick<LiveRun, 'clock' | 'steps' | 'head' | 'tank' | 'plan'> => ({ clock: runClock(deltaT, each), steps: { from: null, to: null }, head: [], tank: null, plan: null })
const HEAD_LINES = 80
/** The check (ofgpu-ultrafast-verify) tells its long half in a line of its own; its first half is over in seconds. */
const RE_ACCURATE = /^\s*accurate run:\s*[\d.]+ %\s+t ([\d.eE+-]+) of /

export interface RunManagerDeps {
  config: ServerConfig
  log?: Logger
  /** Injected in tests so the monitor never shells out to nvidia-smi. */
  gpuMonitor?: GpuMonitor
  /** Injected in tests: spawn something other than the registry's binary. Defaults to dispatch. */
  dispatch?: (opts: DispatchOptions) => SpawnedRun
  /** Injected in tests: what the ofgpu-vof here knows (a fluid's name, a closed tank), or an older one. */
  vofKnows?: (exe: string | null) => Promise<VofKnows>
}

/**
 * The status a run gets when its process closes. The driver's own `run ended:` word decides when it
 * printed one - refused and error are both `failed`, and `endWord` is what tells them apart; diverged is
 * `diverged`. With no word (every other driver, and any run before the line existed) this is exactly
 * the rule it replaces: a signal or a stop is `killed`, exit 0 with no error is `done`, anything else is
 * `failed`, and a run already marked `diverged` by a NaN line stays `diverged`.
 */
export function closeStatus(end: { code: number | null; signal: string | null; current: RunStatus; endWord: RunEndWord | undefined; error: string | null }): RunStatus {
  if (end.signal !== null || end.current === 'killed') return 'killed'
  if (end.endWord === 'diverged') return 'diverged'
  if (end.endWord === 'refused' || end.endWord === 'error') return 'failed'
  if (end.code === 0) return end.error ? 'failed' : 'done'
  return end.current === 'diverged' ? 'diverged' : 'failed'
}

export async function createRunManager(deps: RunManagerDeps): Promise<RunManagerHandle> {
  const { config } = deps
  const log = deps.log ?? silentLogger
  const gpuMonitor = deps.gpuMonitor ?? createGpuMonitor({ demo: config.demo })
  const spawnRun = deps.dispatch ?? dispatch
  const knowsOf = deps.vofKnows ?? vofKnows

  const runs = new Map<string, LiveRun>()
  const speeds = await createRunSpeeds(path.join(config.runsDir, 'speeds.json'))
  const handlers = new Set<(ev: RunEvent) => void>()
  const queue: string[] = []
  let gpuBusy = false
  let counter = 0
  let closing = false

  const emit = (ev: RunEvent) => {
    for (const h of handlers) {
      try {
        h(ev)
      } catch (err) {
        log.warn(`run event handler failed: ${(err as Error).message}`)
      }
    }
  }

  const need = (id: string): LiveRun => {
    const r = runs.get(id)
    if (!r) throw new RunRequestError(404, `no such run: ${id}`)
    return r
  }

  const snapshot = (r: LiveRun): RunInfo => ({ ...r.info, written: [...r.info.written], lastResidual: r.info.lastResidual ? { ...r.info.lastResidual } : null })

  const wake = (r: LiveRun) => {
    for (const w of [...r.waiters]) w()
  }

  // ---- restoring what a previous server left behind -------------------------

  for (const info of await loadPastRuns(config.runsDir, log)) {
    if (runs.has(info.id)) continue
    const { residuals, metrics } = await readPastSeries(config.runsDir, info.id)
    const lines = await readPastLog(config.runsDir, info.id)
    runs.set(info.id, {
      info,
      lines: lines.slice(-LOG_RING),
      firstSeq: Math.max(1, lines.length - LOG_RING + 1),
      residuals,
      metrics,
      files: nullRunFiles(path.join(config.runsDir, info.id)),
      positionals: [],
      args: [],
      parser: new LogLineParser('none'),
      proc: null,
      waiters: new Set(),
      exited: null,
      usesGpu: false,
      ...untimed(),
      copies: false,
    })
    const n = Number(/^r_(\d+)$/.exec(info.id)?.[1] ?? 0)
    if (n > counter) counter = n
  }

  // ---- validation -----------------------------------------------------------

  function validate(opts: StartRunOptions): { spec: NonNullable<ReturnType<typeof getBinary>>; cwdAbs: string; cwdRel: string; casePath: string | null; outputRoot: string | null; precision: RunPrecision; args: StartRunOptions['args'] } {
    const spec = getBinary(opts.binary)
    if (!spec) throw new RunRequestError(400, `unknown binary ${opts.binary}; available: ${BINARY_NAMES.join(', ')}`)

    // F32-19: absent or null is the default f64 build. A pipeline is a script, not a Cargo
    // binary, so it has no single-precision build to run.
    const precision = opts.precision ?? spec.onlyPrecision ?? DEFAULT_RUN_PRECISION
    if (!(RUN_PRECISIONS as readonly string[]).includes(precision)) throw new RunRequestError(400, `precision must be one of ${RUN_PRECISIONS.join(', ')} (got ${String(precision)})`)
    if (precision === 'single' && spec.pipeline) throw new RunRequestError(400, `${spec.name} is a pipeline script, not a Cargo binary: it has no single-precision build; run it at precision double`)
    if (spec.onlyPrecision && precision !== spec.onlyPrecision) throw new RunRequestError(400, `${spec.name} is built in ${spec.onlyPrecision} precision only; leave precision out`)

    for (const a of opts.args) {
      const flag = spec.flags.find((f) => f.name === a.flag)
      if (!flag) throw new RunRequestError(400, `${spec.name} has no option ${a.flag}`)
      const bad = checkArgValue(flag, a.value)
      if (bad) throw new RunRequestError(400, bad)
    }
    for (let i = 0; i < opts.positionals.length; i++) {
      const p = spec.positionals[i]
      if (!p) throw new RunRequestError(400, `${spec.name} takes ${spec.positionals.length} positional argument(s), got ${opts.positionals.length}`)
      const bad = checkArgValue(p, opts.positionals[i])
      if (bad) throw new RunRequestError(400, bad)
    }
    const required = spec.positionals.filter((p) => !p.optional).length
    // A mode of ofgpu-par that reads no case needs none, and one sent with it is not used.
    const caseless = readsNoCase(opts.args)
    if (!caseless && opts.positionals.length + (opts.casePath ? 1 : 0) < required && !opts.casePath) {
      throw new RunRequestError(400, `${spec.name} needs ${required} positional argument(s)`)
    }

    // Every path-shaped input is confined to the workspace, here and nowhere else.
    let casePath: string | null = null
    if (opts.casePath && !caseless) {
      const r = resolveInWorkspace(config.workspaceRoot, opts.casePath, { mustExist: true })
      casePath = r.rel
    }
    const positionalPaths = spec.positionals.map((p, i) => (p.type === 'path' && opts.positionals[i] ? resolveInWorkspace(config.workspaceRoot, opts.positionals[i]).rel : null))
    for (let i = 0; i < positionalPaths.length; i++) if (positionalPaths[i] !== null) opts.positionals[i] = positionalPaths[i]!
    // So is every option that names a file or a folder (-csv, -restartFrom, -accurateCase, ...).
    const args = opts.args.map((a) => (typeof a.value === 'string' && spec.flags.some((f) => f.name === a.flag && f.type === 'path') ? { ...a, value: resolveInWorkspace(config.workspaceRoot, a.value).rel } : a))

    // A driver with an output folder of its own (`outputSuffix`) also takes -out: that folder is then where the results are.
    const out = spec.outputSuffix ? args.find((a) => a.flag === '-out')?.value : undefined
    const outputRoot =
      typeof out === 'string'
        ? out
        : casePath
          ? isJsonCase(casePath)
            ? jsonCaseOutputDir(casePath, spec.outputSuffix)
            : casePath
          : (positionalPaths.find((p) => p !== null) ?? null)
    return { spec, cwdAbs: config.workspaceRoot, cwdRel: '', casePath, outputRoot, precision, args }
  }

  // ---- the single-GPU queue -------------------------------------------------

  function pump(): void {
    if (closing) return
    while (queue.length) {
      const id = queue[0]
      const r = runs.get(id)
      if (!r || r.info.status !== 'queued') {
        queue.shift()
        continue
      }
      if (r.usesGpu && gpuBusy) return
      const running = [...runs.values()].filter((x) => x.info.status === 'running').length
      if (running >= Math.max(1, config.maxConcurrentRuns)) return
      queue.shift()
      void launch(r)
    }
  }

  // ---- launching ------------------------------------------------------------

  async function launch(r: LiveRun): Promise<void> {
    // Everything fallible happens before the run is called running. The
    // original left a phantom `running` run with no process when openRun or
    // spawn threw, which held the GPU slot for the life of the server and made
    // stop() wait forever.
    try {
      r.files = await openRun(config.runsDir, r.info.id, log)
      // stop() can cancel a queued run while openRun is awaited. Spawning it anyway
      // started a process nothing tracked, whose close then found endedAt set.
      if (r.info.status !== 'queued') {
        void r.files.close()
        return
      }
      const precision = r.info.precision ?? DEFAULT_RUN_PRECISION
      // Written now and not when the run was asked for: like any run it takes the case as it is when its turn comes.
      const given = r.copies ? await writeTankCopy(config.workspaceRoot, r.info.casePath!) : r.info.casePath
      r.info.beganAt = new Date().toISOString()
      const spawned = spawnRun({ config, binary: r.info.binary, argv: buildArgv({ casePath: given, positionals: r.positionals, args: r.args }, r.info.binary), cwd: config.workspaceRoot, precision })
      // The run header (F32-19), before the child's first line: which build this run is.
      if (!getBinary(r.info.binary)?.pipeline) appendLines(r, [{ text: runHeaderLine(r.info.binary, precision, spawned.mode === 'real' ? (spawned.argv[0] ?? null) : null), stream: 'system' }])
      if (r.copies) appendLines(r, [{ text: `studio: ${given} is ${r.info.casePath} without vof.loads and vof.pressurePoints, which ofgpu-vof does not know; the results are beside it`, stream: 'system' }])
      r.proc = spawned
      r.info.argv = spawned.argv
      r.info.mode = spawned.mode
      r.info.pid = spawned.child.pid ?? null
      r.info.status = 'running'
      if (r.usesGpu) {
        gpuBusy = true
        gpuMonitor.setActive(true)
      }
      attach(r, spawned)
      emit({ type: 'updated', run: snapshot(r) })
      r.files.saveInfo(snapshot(r))
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err)
      log.warn(`run ${r.info.id} could not start: ${message}`)
      appendLines(r, [{ text: `error: ${message}`, stream: 'stderr' }])
      finish(r, { status: 'failed', exitCode: null, signal: null, error: message })
    }
  }

  function attach(r: LiveRun, spawned: NonNullable<LiveRun['proc']>): void {
    const { child } = spawned
    for (const which of ['stdout', 'stderr'] as const) {
      const stream = child[which]
      if (!stream) continue
      const rl = readline.createInterface({ input: stream, crlfDelay: Infinity })
      rl.on('line', (text) => onLine(r, text, which))
    }
    child.on('error', (err) => {
      appendLines(r, [{ text: `error: ${err.message}`, stream: 'stderr' }])
      finish(r, { status: 'failed', exitCode: null, signal: null, error: err.message })
    })
    child.on('close', (code, signal) => {
      // endedAt, not the status: a NaN line and stop() both set a terminal status before the process closes.
      if (r.info.endedAt) return
      const status = closeStatus({ code, signal: signal ?? null, current: r.info.status, endWord: r.info.endWord, error: r.info.error })
      finish(r, { status, exitCode: code, signal: signal ?? null, error: r.info.error })
    })
  }

  // ---- the log --------------------------------------------------------------

  function appendLines(r: LiveRun, items: Array<{ text: string; stream: LogLine['stream'] }>): void {
    const now = Date.now()
    const lines: LogLine[] = items.map((i) => ({ seq: ++r.info.logLines, stream: i.stream, text: i.text, ts: now }))
    r.lines.push(...lines)
    if (r.lines.length > LOG_RING) {
      const dropped = r.lines.length - LOG_RING
      r.lines.splice(0, dropped)
      r.firstSeq += dropped
    }
    r.files.appendLog(lines)
    emit({ type: 'log', runId: r.info.id, lines })
  }

  /** The clock of a step line. A map tells its own progress, and the check its long half's. */
  function timed(r: LiveRun, rec: ResidualRecord): void {
    if (runOfParts(r.info.binary)) return
    const at = Date.now()
    r.clock.step(r.info, rec, at)
    r.steps.from ??= { at, iter: rec.iter }
    r.steps.to = { at, iter: rec.iter }
  }

  /** What a finished run says of its speed, for the time told before the next (GUI-14). */
  function keepSpeed(r: LiveRun): void {
    const { binary, status, mode, beganAt, endedAt } = r.info
    if (status !== 'done' || mode !== 'real' || !r.usesGpu || !beganAt || !endedAt || binary === 'ofgpu-ultrafast-verify' || (r.tank && binary === 'ofgpu-vof' && r.info.precision === 'single') || (binary === TANK_MAP_BINARY && r.args.some((a) => a.flag === '-with' || a.flag === '-fine'))) return
    const { from, to } = r.steps
    const speed = runSpeedOf({
      program: binary, card: gpuMonitor.state().name, took: (Date.parse(endedAt) - Date.parse(beganAt)) / 1000, tank: r.tank,
      lines: [...r.head, ...r.lines.slice(-HEAD_LINES).map((l) => l.text)], seen: from && to && to.iter > from.iter ? { steps: to.iter - from.iter, seconds: (to.at - from.at) / 1000 } : null, ...(r.plan ? { kind: r.plan.kind, cells: r.plan.cells } : {}),
      ...(r.info.converged && r.info.iter > 0 ? { converged: r.info.iter } : {}),
    })
    if (speed) void speeds.add(speed)
  }

  function onLine(r: LiveRun, text: string, stream: 'stdout' | 'stderr'): void {
    // For the bar and the time left alone: neither the log nor its problems get it.
    const told = stream === 'stderr' ? parseProgressLine(text) : null
    if (told) {
      if (r.info.binary === TANK_MAP_BINARY) r.clock.ofMap(r.info, told, Date.now())
      else if (r.info.binary === RUN_CHECK) r.clock.ofCheck(r.info, told, r.args.some((a) => a.flag === '-fine' && a.value !== false), Date.now())
      else r.clock.progress(r.info, told, Date.now())
      emit({ type: 'updated', run: snapshot(r) })
      return wake(r)
    }
    appendLines(r, [{ text, stream }])
    if (r.head.length < HEAD_LINES) r.head.push(text)
    let changed = false
    const half = r.info.binary === RUN_CHECK ? RE_ACCURATE.exec(text) : null
    if (half) {
      r.clock.take(r.info, Number(half[1]), 's', Date.now())
      changed = true
    }
    const rows = r.info.binary === TANK_MAP_BINARY ? tankMapProgress([text]) : null
    if (rows) {
      Object.assign(r.info, { iter: rows.done, targetIter: rows.total, fixedSteps: true })
      r.clock.take(r.info, rows.done, 'steps', Date.now(), rows.left)
      changed = true
    }
    if (r.info.binary === TANK_MAP_BINARY && text.startsWith('checking ')) {
      r.clock.mapChecks(r.info)
      changed = true
    }
    for (const ev of r.parser.feed(text)) {
      switch (ev.kind) {
        case 'residual': {
          const rec: ResidualRecord = { seq: r.residuals.length + 1, iter: ev.rec.iter, time: ev.rec.time, wall: ev.rec.wall, fields: ev.rec.fields, solverIters: ev.rec.solverIters, raw: ev.raw }
          r.residuals.push(rec)
          r.files.appendResidual(rec)
          if (!runOfParts(r.info.binary)) {
            if (rec.iter !== null && rec.iter > r.info.iter) r.info.iter = rec.iter
            if (rec.time !== null) r.info.time = rec.time
          }
          r.info.lastResidual = rec.fields
          timed(r, rec)
          changed = true
          emit({ type: 'residual', runId: r.info.id, rec })
          break
        }
        case 'metric': {
          const rec: MetricRecord = { seq: r.metrics.length + 1, iter: ev.rec.iter, time: ev.rec.time, metrics: ev.rec.metrics, raw: ev.raw }
          r.metrics.push(rec)
          r.files.appendMetric(rec)
          // It prints no residuals: its fans are its step lines.
          if (r.info.binary === 'ofgpu-datacentre') {
            const at = Date.now()
            r.clock.step(r.info, rec, at)
            r.info.iter = r.info.pace?.done ?? r.info.iter
            r.steps.from ??= { at, iter: r.info.iter }
            r.steps.to = { at, iter: r.info.iter }
            changed = true
          }
          emit({ type: 'metric', runId: r.info.id, rec })
          break
        }
        case 'written': {
          // Anchored in shared/residuals.ts so the transient drivers' "restart
          // checkpoint written to ..." line no longer lands here.
          const dir = toWorkspaceRelative(ev.dir)
          if (dir && !r.info.written.includes(dir)) {
            r.info.written.push(dir)
            changed = true
            emit({ type: 'written', runId: r.info.id, dir })
          }
          break
        }
        case 'converged':
          r.info.converged = true
          changed = true
          break
        case 'diverged':
          r.info.error = r.info.error ?? 'the solution diverged (NaN/Inf)'
          r.info.status = 'diverged'
          changed = true
          break
        case 'error':
          r.info.error = r.info.error ?? ev.message
          changed = true
          break
        case 'runEnded':
          r.info.endWord = ev.word
          r.info.endDetail = ev.detail
          // A driver that ended badly names why; keep the first error line if one came earlier.
          if (ev.word !== 'budget') r.info.error = r.info.error ?? (ev.detail !== '' ? ev.detail : ev.word)
          changed = true
          break
        case 'iterating':
          r.clock.said(r.info, ev)
          changed = true
          break
        case 'startsAt':
          r.clock.said(r.info, ev)
          break
        case 'banner':
          r.info.device = ev.device
          changed = true
          break
        default:
          break
      }
    }
    if (changed) {
      emit({ type: 'updated', run: snapshot(r) })
      wake(r)
    }
  }

  /** What ofgpu-vof cannot run, alone or as the second program of a check: said here, before a run is made of it, with what to do. */
  async function refuseForVof(binary: string, casePath: string | null, args: StartRunOptions['args'], precision: RunPrecision): Promise<{ copies: boolean }> {
    const alone = binary === 'ofgpu-vof'
    if (!(alone || (['ofgpu-ultrafast-verify', TANK_MAP_BINARY].includes(binary) && args.some((a) => a.flag === '-with'))) || !casePath) return { copies: false }
    // null: the program's own words then stand.
    const oldVof = async (of: 'names' | 'gas') => alone && !config.demo && (await knowsOf(findBinary(config, 'ofgpu-vof', precision)))[of] === false
    const anew = `build it anew (\`${precision === 'single' ? SINGLE_BUILD_COMMAND : 'cargo build --release'}\` in rust/)`
    if (!isJsonCase(casePath)) {
      const named = alone ? await folderFluid(path.resolve(config.workspaceRoot, casePath)) : null
      if (named?.name != null && (await oldVof('names'))) throw new RunRequestError(400, `${casePath}/${named.file} names its fluid (fluid), which the ofgpu-vof on this computer is too old to read: ${anew}, or write the numbers into that file (\`ofgpu-ultrafast fluid ${named.name} ${named.pressure ?? '<Pa>'}\` prints them) and take fluid and pressure out.`)
      return { copies: false }
    }
    const { json } = await readCaseJsonc(path.resolve(config.workspaceRoot, casePath), casePath)
    const FINE = 'ofgpu-ultrafast-verify and -fine: the same program on finer cells, a test of the cells and not a second opinion.'
    const FAST_ALONE = `Run ofgpu-ultrafast, and check it with ${FINE}`
    const gas = tankGasOf(json)
    const has = gas === 'closed' ? 'closes its tank (vof.gasSpace)' : 'has buoyancy (vof.buoyancy)'
    if (gas && !alone) throw new RunRequestError(400, `${casePath} ${has}, and in such a tank ofgpu-ultrafast-verify does not compare with ofgpu-vof yet. Check it with ${FINE} For a second opinion run ofgpu-vof by itself and look at the two results side by side.`)
    const [wall] = tankWallKeys(json)
    if (wall) throw new RunRequestError(400, `${casePath} has a wall that ofgpu-ultrafast alone knows (${wall}: externalConvection, "wall" or "layer"). ${FAST_ALONE}`)
    const [boiling] = tankBoilingKeys(json)
    if (boiling) throw new RunRequestError(400, `${casePath} states boiling at the walls (${boiling}), which ofgpu-ultrafast alone knows. ${FAST_ALONE}`)
    if (alone && tankMixingKeys(json).length) throw new RunRequestError(400, `${casePath} states what waves mix into the surface's layer (vof.phaseChange.mixing), which ofgpu-ultrafast alone reads. ${gas ? FAST_ALONE : 'Run ofgpu-ultrafast, or ofgpu-ultrafast-verify with -with ofgpu-vof, which takes the key out for ofgpu-vof and, where waves did mix the layer, compares all but the evaporated mass.'}`)
    if (alone && tankSeaKeys(json).length) throw new RunRequestError(400, `${casePath} moves its tank by a sea (vof.motion.spectrum), which ofgpu-ultrafast alone reads. ${gas ? FAST_ALONE : 'Run ofgpu-ultrafast, or ofgpu-ultrafast-verify with -with ofgpu-vof, which makes the motion once and hands it to ofgpu-vof as a table.'}`)
    if (gas && (await oldVof('gas'))) throw new RunRequestError(400, `${casePath} ${has}, which the ofgpu-vof on this computer is too old to run: ${anew}, or run ofgpu-ultrafast, and check it with ${FINE}`)
    // An older ofgpu-vof does not know the key. `verify` hands it the numbers.
    if (isTankNamed(json) && (await oldVof('names'))) {
      throw new RunRequestError(400, `${casePath} names its fluid (vof.fluid), which the ofgpu-vof on this computer is too old to read: ${anew}, or write the numbers into the case ("숫자로 바꿔 쓰기" / "Write the numbers" in its tank tab, or tank_set with writeNumbers true).`)
    }
    return { copies: alone && tankLoadKeys(json).length > 0 }
  }

  /** The physical time a transient case ends at, for the progress of its run: the option's, else the case's; null when neither says. */
  async function endTimeOf(binary: string, casePath: string | null, args: StartRunOptions['args']): Promise<number | null> {
    const stated = args.find((a) => a.flag === '-endTime' || a.flag === '-until')?.value
    if (stated !== undefined) return Number(stated) || null
    if (binary === 'ofgpu-vof' && casePath && !isJsonCase(casePath)) {
      const text = await fsp.readFile(path.resolve(config.workspaceRoot, casePath, 'system', 'controlDict'), 'utf8').catch(() => '')
      return Number(/(?:^|[;{}\n])\s*endTime\s+([^\s;]+)\s*;/.exec(text.replace(/\/\*[\s\S]*?\*\/|\/\/.*/g, ''))?.[1]) || null
    }
    if (!casePath || !isJsonCase(casePath)) return null
    try {
      const json = (await readCaseJsonc(path.resolve(config.workspaceRoot, casePath), casePath)).json as { run?: { endTime?: unknown }; vof?: unknown } | null
      // Other blocks may count iterations in run.endTime; a vof case is always in seconds.
      return json?.vof && typeof json.run?.endTime === 'number' ? json.run.endTime : null
    } catch {
      return null
    }
  }

  async function tankOf(casePath: string | null, args: StartRunOptions['args']): Promise<RunSpeedTank | null> {
    if (!casePath || !isJsonCase(casePath)) return null
    const tank = await readCaseJsonc(path.resolve(config.workspaceRoot, casePath), casePath).then((c) => tankKindOf(c.json), () => null)
    return tank && args.some((a) => a.flag === '-graph') ? { ...tank, graph: true } : tank
  }

  /** Drivers print paths relative to their own cwd, which is the workspace root. */
  function toWorkspaceRelative(p: string): string | null {
    try {
      const abs = path.isAbsolute(p) ? p : path.resolve(config.workspaceRoot, p)
      return resolveInWorkspace(config.workspaceRoot, abs).rel || null
    } catch {
      return null
    }
  }

  function finish(r: LiveRun, end: { status: RunStatus; exitCode: number | null; signal: string | null; error: string | null }): void {
    if (isTerminal(r.info.status) && r.info.endedAt) return
    r.info.status = r.info.status === 'diverged' && end.status === 'failed' ? 'diverged' : end.status
    r.info.exitCode = end.exitCode
    r.info.signal = end.signal
    r.info.error = end.error ?? r.info.error
    r.info.endedAt = new Date().toISOString()
    r.info.pid = null
    delete r.info.pace
    keepSpeed(r)
    if (r.usesGpu && gpuBusy) {
      gpuBusy = false
      gpuMonitor.setActive(false)
    }
    r.files.saveInfo(snapshot(r))
    void r.files.close()
    emit({ type: 'exit', run: snapshot(r) })
    r.exited?.()
    r.exited = null
    wake(r)
    pump()
  }

  // ---- the interface --------------------------------------------------------

  const manager: RunManagerHandle = {
    gpuMonitor,

    async start(opts) {
      if (closing) throw new RunRequestError(503, 'the server is shutting down')
      const { spec, casePath, outputRoot: usual, precision, args } = validate(opts)
      const { copies } = await refuseForVof(spec.name, casePath, args, precision)
      const fault = await monitorRunFault(config.workspaceRoot, spec.name, casePath, args)
      if (fault) throw new RunRequestError(400, fault)
      const outputRoot = copies ? tankCopyOf(casePath!).dir : usual
      const id = `r_${++counter}`
      // A mesh run a client started without saying so is still a mesh run:
      // the label is how a client tells mesh runs from solver runs.
      const label = opts.label ?? (spec.kind === 'mesh' ? 'mesh' : null)
      const iters = opts.args.find((a) => a.flag === '-iters')
      const prov = await collectRunProvenance({
        workspaceRoot: config.workspaceRoot,
        probeRel: casePath ?? outputRoot,
        isMeshRun: spec.kind === 'mesh',
        gpuName: gpuMonitor.state().name,
      })
      const [endTime, tank] = [await endTimeOf(spec.name, casePath, args), await tankOf(casePath, args)]
      const plan = await runPlan(config.workspaceRoot, { binary: spec.name, casePath, args, precision })
      const rooms = spec.name === 'ofgpu-datacentre' ? (plan?.steps ?? null) : null
      const info: RunInfo = {
        id,
        binary: spec.name,
        argv: [],
        cwd: '',
        casePath,
        outputRoot,
        status: 'queued',
        pid: null,
        startedAt: new Date().toISOString(),
        endedAt: null,
        exitCode: null,
        signal: null,
        iter: 0,
        targetIter: iters && typeof iters.value !== 'boolean' && iters.value !== null ? Number(iters.value) : rooms,
        ...(rooms ? { fixedSteps: true } : {}),
        time: null,
        endTime,
        lastResidual: null,
        written: [],
        error: null,
        converged: false,
        device: config.demo ? 'demo' : '',
        logLines: 0,
        mode: config.demo ? 'demo' : 'real',
        label,
        gitSha: prov.gitSha,
        gitDirty: prov.gitDirty,
        caseId: prov.caseId,
        meshId: prov.meshId,
        machine: prov.machine,
        precision,
      }
      const r: LiveRun = {
        info,
        lines: [],
        firstSeq: 1,
        residuals: [],
        metrics: [],
        files: nullRunFiles(),
        positionals: [...opts.positionals],
        args,
        parser: new LogLineParser(spec.residualStyle),
        proc: null,
        waiters: new Set(),
        exited: null,
        usesGpu: spec.gpu,
        ...untimed(Number(args.find((a) => a.flag === '-deltaT')?.value) || null, plan?.each ?? null),
        tank,
        plan,
        copies,
      }
      runs.set(id, r)
      emit({ type: 'started', run: snapshot(r) })
      queue.push(id)
      pump()
      return snapshot(r)
    },

    async stop(id) {
      const r = need(id)
      if (isTerminal(r.info.status)) return snapshot(r)
      if (r.info.status === 'queued') {
        finish(r, { status: 'killed', exitCode: null, signal: null, error: 'cancelled before it started' })
        return snapshot(r)
      }
      const done = new Promise<void>((resolve) => {
        r.exited = resolve
      })
      r.info.status = 'killed'
      if (r.proc) killTree(r.proc.child)
      // A driver that ignores SIGTERM still has to go.
      const hard = setTimeout(() => {
        if (r.proc && !isTerminal(r.info.status)) killTree(r.proc.child, 'SIGKILL')
      }, 4000)
      hard.unref?.()
      const guard = setTimeout(() => {
        if (!isTerminal(r.info.status) || !r.info.endedAt) finish(r, { status: 'killed', exitCode: null, signal: 'SIGKILL', error: r.info.error })
      }, 8000)
      guard.unref?.()
      await done
      clearTimeout(hard)
      clearTimeout(guard)
      return snapshot(r)
    },

    get: (id) => {
      const r = runs.get(id)
      return r ? snapshot(r) : undefined
    },

    speeds: () => speeds.of(gpuMonitor.state().name),

    list: () => [...runs.values()].map(snapshot).sort((a, b) => (a.startedAt < b.startedAt ? 1 : -1)),

    log(id, fromSeq, max, grep): LogWindow {
      const r = need(id)
      const matching = r.lines.filter((l) => l.seq >= fromSeq && (!grep || grep.test(l.text)))
      const out = matching.slice(0, Math.max(1, max))
      return { lines: out, total: r.info.logLines, nextSeq: out.length ? out[out.length - 1].seq + 1 : fromSeq }
    },

    residuals: (id, fromSeq = 0) => need(id).residuals.filter((r) => r.seq >= fromSeq),
    metrics: (id, fromSeq = 0) => need(id).metrics.filter((m) => m.seq >= fromSeq),

    residualsCsv(id) {
      const r = need(id)
      const names = RESIDUAL_SERIES_ORDER.filter((n) => r.residuals.some((rec) => rec.fields[n] !== undefined))
      const extra = [...new Set(r.residuals.flatMap((rec) => Object.keys(rec.fields)))].filter((n) => !names.includes(n as (typeof RESIDUAL_SERIES_ORDER)[number])).sort()
      const cols = [...names, ...extra]
      const head = ['iter', 'time', ...cols].join(',')
      const rows = r.residuals.map((rec) => [rec.iter ?? '', rec.time ?? '', ...cols.map((c) => (rec.fields[c] !== undefined ? rec.fields[c] : ''))].join(','))
      return `${head}\n${rows.join('\n')}${rows.length ? '\n' : ''}`
    },

    wait(id, opts: WaitOptions) {
      const r = need(id)
      const satisfied = (): boolean => {
        if (opts.untilStatus?.length) {
          if (opts.untilStatus.includes(r.info.status)) return true
        } else if (isTerminal(r.info.status)) return true
        if (opts.untilIter !== undefined && r.info.iter >= opts.untilIter) return true
        if (opts.untilWritten && r.info.written.length > 0) return true
        return false
      }
      if (satisfied()) return Promise.resolve(snapshot(r))
      return new Promise<RunInfo>((resolve) => {
        const timer = setTimeout(() => {
          r.waiters.delete(w)
          resolve(snapshot(r))
        }, Math.max(0, opts.maxMs))
        timer.unref?.()
        const w = () => {
          if (!satisfied()) return
          clearTimeout(timer)
          r.waiters.delete(w)
          resolve(snapshot(r))
        }
        r.waiters.add(w)
      })
    },

    on(handler) {
      handlers.add(handler)
      return () => handlers.delete(handler)
    },

    gpu: () => gpuMonitor.state(),

    availableBinaries: () => detectBinaries(config, BINARY_NAMES),

    async shutdown() {
      closing = true
      gpuMonitor.stop()
      const live = [...runs.values()].filter((r) => !isTerminal(r.info.status))
      await Promise.all(live.map((r) => manager.stop(r.info.id).catch(() => undefined)))
      await Promise.all([...runs.values()].map((r) => r.files.close().catch(() => undefined)))
      handlers.clear()
    },
  }

  return manager
}
