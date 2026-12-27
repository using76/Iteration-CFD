// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The same tank but for one thing, its case and its run in a folder of their own beside the tank's: standing still
// (GUI-11), whose evaporated mass is held against that of the moving one, or with vof.phaseChange.mixing the other way
// round (GUI-16), which with the tank's own run gives a range. Another case of the folder serves as well, where it is the
// same tank to the last value; for the still one a map with an amplitude 0 too.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { isJsonCase, parseTankHistory, tankMixed, tankOtherWay, tankOtherWayKey, tankOtherWayPath, tankOwnFlags, tankRange, tankStandsStill, tankStillKey, tankStillPath, tankTimesStill, TANK_MOVES, tankVolume, tankWay, tankExtent, type RunInfo, type TankEdit, type TankForm, type TankHistory, type TankMapReply, type TankResult, type TankStill, type TankWays } from '@cfd/shared'
import { parseJsonc } from '../formats/casejsonc.js'
import { findBinary } from '../runs/dispatch.js'
import { errorMessage, fail, okResult, type ToolContext, type ToolResult } from './context.js'
import { resolveTool } from './paths.js'
import { tankMap } from './tankMap.js'
import { applyTankEdits, readCase } from './tank.js'
import { numericsOf } from './tankProgram.js'

const FAST = 'ofgpu-ultrafast'
/** Cases of a folder that are looked at for one that stands still. */
const MOST_CASES = 300
const going = (r: RunInfo) => r.status === 'running' || r.status === 'queued'
const resultsOf = (rel: string) => `${rel.replace(/\.jsonc?$/i, '')}_ultrafast`
const flagsOf = (run: RunInfo | null) => JSON.stringify(run ? tankOwnFlags(run.argv) : [])
const newestRun = (dir: string, ctx: ToolContext) => ctx.runs.list().filter((r) => r.outputRoot === dir).sort((a, b) => (a.startedAt < b.startedAt ? 1 : -1))[0] ?? null

/** Files that a case names from its own folder. */
const NAMED = [['motion', 'table'], ['motion', 'spectrum', 'rao']] as const
const at = (v: unknown, keys: readonly string[]): unknown => keys.reduce<unknown>((o, k) => (typeof o === 'object' && o !== null ? (o as Record<string, unknown>)[k] : undefined), v)
/** The case with those files where they lie, so that it is the same text for a case in another folder. */
function placed(json: unknown, dir: string): unknown {
  const doc = structuredClone(json) as { vof?: unknown }
  for (const keys of NAMED) {
    const name = at(doc?.vof, keys)
    if (typeof name === 'string') (at(doc.vof, keys.slice(0, -1)) as Record<string, unknown>)[keys.at(-1)!] = path.resolve(dir, name)
  }
  return doc
}

export type TwinKind = 'still' | 'mixing'
interface Twin {
  path(rel: string): string
  /** What the case has to be asked for in another; null: there is no such question of it. */
  wants(json: unknown): string | null
  /** What a case answers to; null: to nothing. `wants` of one and `is` of its twin are the same text. */
  is(json: unknown): string | null
  edits(json: unknown): TankEdit[]
  head(name: string): string
  none(rel: string, json: unknown): string
  busy: string
}
const TWINS: Record<TwinKind, Twin> = {
  still: {
    path: tankStillPath,
    wants: (json) => (tankStandsStill(json) ? null : tankStillKey(json)),
    is: (json) => (tankStandsStill(json) ? tankStillKey(json) : null),
    edits: () => [{ path: ['vof', 'motion'], value: undefined }],
    head: (name) => `// The tank of ${name} standing still, written by the studio to tell how many times more the moving one evaporates.\n// It is written anew each time: change ${name}, not this file.\n`,
    none: (rel) => `${rel} stands still already`,
    busy: 'the still tank is being computed already',
  },
  mixing: {
    path: tankOtherWayPath,
    wants: (json) => {
      const other = tankOtherWay(json)
      return other === null || tankStandsStill(json) ? null : `${other} ${tankOtherWayKey(json)}`
    },
    is: (json) => `${at(json, ['vof', 'phaseChange', 'mixing']) === 'waves' ? 'waves' : 'none'} ${tankOtherWayKey(json)}`,
    edits: (json) => [
      { path: ['vof', 'phaseChange', 'mixing'], value: tankOtherWay(json) },
      ...NAMED.flatMap((keys) => {
        const name = at((json as { vof?: unknown }).vof, keys)
        return typeof name === 'string' && !path.isAbsolute(name) ? [{ path: ['vof', ...keys], value: `../${name}` }] : []
      }),
    ],
    head: (name) => `// The tank of ${name} with vof.phaseChange.mixing the other way round, written by the studio to give its evaporation as a range.\n// It is written anew each time: change ${name}, not this file.\n`,
    none: (rel, json) => (tankStandsStill(json) ? `${rel} stands still: there are no waves to mix its layer` : `${rel} has "renewal": "none", no gravity or no viscosity of the liquid: waves are not counted there`),
    busy: 'the other way is being computed already',
  },
}

/** What a case file is, kept until it changes: the folder is asked about every two seconds while a run goes on. */
const seen = new Map<string, { stamp: string; keys: Record<TwinKind, string | null> | null; endTime: number | null }>()
async function caseAt(abs: string): Promise<{ keys: Record<TwinKind, string | null> | null; endTime: number | null; at: number } | null> {
  const s = await fsp.stat(abs).catch(() => null)
  if (!s?.isFile() || s.size > 1_000_000) return null
  const stamp = `${s.size} ${s.mtimeMs}`
  let had = seen.get(abs)
  if (had?.stamp !== stamp) {
    const { json, errors } = parseJsonc(await fsp.readFile(abs, 'utf8'))
    const end = (json as { run?: { endTime?: unknown } } | null)?.run?.endTime
    const own = placed(json, path.dirname(abs))
    had = { stamp, keys: errors.length ? null : { still: TWINS.still.is(own), mixing: TWINS.mixing.is(own) }, endTime: typeof end === 'number' ? end : null }
    if (seen.size > 2000) seen.clear()
    seen.set(abs, had)
  }
  return { ...had, at: s.mtimeMs }
}

interface TwinRun { mass: number; source: string; when: number; flags: string; numerics: number | null; history: TankHistory }
/** The run of a case by its end; null when it is not whole or is of another state of its file. */
async function wholeRun(rel: string, at: number, endTime: number | null, ctx: ToolContext): Promise<TwinRun | null> {
  const dir = resultsOf(rel)
  const source = `${dir}/tankHistory.csv`
  const s = await fsp.stat(path.join(ctx.workspaceRoot, source)).catch(() => null)
  const run = newestRun(dir, ctx)
  if (!s || endTime === null || (run && (going(run) || run.status !== 'done'))) return null
  const when = run ? Date.parse(run.startedAt) : s.mtimeMs
  if (at > when) return null
  const h = parseTankHistory(await fsp.readFile(path.join(ctx.workspaceRoot, source), 'utf8'))
  const mass = h.rows.at(-1)?.[h.columns.indexOf('evaporatedMass')]
  const end = run?.endTime ?? endTime
  return mass == null || (h.rows.at(-1)![0] ?? 0) < end * (1 - 1e-6) ? null : { mass, source, when, flags: flagsOf(run), numerics: await numericsOf(path.join(ctx.workspaceRoot, dir), run ? when : null), history: h }
}

/** The program was built again between the two: another build may give another mass for the same case. */
async function builtBetween(a: number, b: number, ctx: ToolContext): Promise<boolean> {
  const exe = findBinary(ctx.config, FAST, 'single')
  const built = exe ? await fsp.stat(exe).then((s) => s.mtimeMs, () => null) : null
  return built !== null && a < built !== b < built
}

/** A row of the case's own map that is this very tank without its motion. */
async function ofMap(rel: string, form: TankForm, ctx: ToolContext): Promise<{ mass: number; source: string; when: number; numerics: number | null } | null> {
  const moves = form.motion && !form.motion.table && !form.motion.sea ? TANK_MOVES.filter((m) => form.motion!.moves[m].length) : []
  if (!moves.length) return null
  const r = await tankMap(rel, ctx)
  const d = r.ok ? (r.data as TankMapReply) : null
  const run = d?.runId ? ctx.runs.get(d.runId) : null
  if (!d?.table || d.stale || d.asked?.cells || d.asked?.endTime || !run) return null
  const { axes, rows } = d.table
  const fill = form.level === null ? null : tankVolume(form, form.level) / tankVolume(form, tankExtent(form)[2])
  if (!moves.every((m) => axes.includes(`${m}.amplitude`)) || axes.some((a) => a !== 'fill' && !/\.(amplitude|period)$/.test(a))) return null
  const row = rows.find((q) => q.figures.evaporatedMass !== undefined && axes.every((a, i) => a.endsWith('.period') || (a === 'fill' ? fill !== null && Math.abs(q.values[i] - fill) < 1e-6 : q.values[i] === 0)))
  return row ? { mass: row.figures.evaporatedMass!, source: d.source, when: Date.parse(run.startedAt), numerics: d.table.numerics } : null
}

export interface TwinAsk { rel: string; json: unknown; form: TankForm | null; fast: TankResult | null }
type Found<R> = { state: Exclude<TankStill['state'], 'there'>; runId: string | null; found: null } | { state: 'there'; runId: null; found: R }
type StillRun = Pick<TwinRun, 'mass' | 'source' | 'numerics'>

/** The run to hold beside a tank's fast one, or why there is none; null where it is no question. `more`: where else it may be, asked last. */
async function findTwin<R = never>(kind: TwinKind, q: TwinAsk, ctx: ToolContext, more?: (when: number, flags: string) => Promise<R | null>): Promise<Found<TwinRun | R> | null> {
  const { rel, json, form, fast } = q
  const key = TWINS[kind].wants(placed(json, path.dirname(path.join(ctx.workspaceRoot, rel))))
  if (!fast || !form?.evaporation || !fast.history.columns.includes('evaporatedMass') || key === null) return null
  const none = (state: Exclude<TankStill['state'], 'there'>, runId: string | null = null) => ({ state, runId, found: null })
  const twin = TWINS[kind].path(rel)
  const live = ctx.runs.list().find((r) => r.casePath === twin && going(r))
  if (live) return none('running', live.id)
  if (fast.stale) return none('changed')
  if (fast.state !== 'whole') return none('wait')
  const own = newestRun(fast.dir, ctx)
  const flags = flagsOf(own)
  const when = own ? Date.parse(own.startedAt) : (await fsp.stat(path.join(ctx.workspaceRoot, fast.source))).mtimeMs
  const folder = path.posix.dirname(rel)
  const beside = (await fsp.readdir(path.join(ctx.workspaceRoot, folder)).catch(() => [] as string[])).filter((n) => /\.jsonc$/i.test(n)).slice(0, MOST_CASES).map((n) => path.posix.join(folder, n)).filter((p) => p !== rel)
  let old = false
  for (const p of [twin, ...beside]) {
    const c = await caseAt(path.join(ctx.workspaceRoot, p))
    const same = c?.keys?.[kind] === key
    const found = c && (same || p === twin) ? await wholeRun(p, c.at, c.endTime, ctx) : null
    if (!found) continue
    if (same && found.flags === flags && found.numerics === fast.made!.numerics && !(await builtBetween(when, found.when, ctx))) return { state: 'there', runId: null, found }
    if (p === twin) old = true
  }
  const last = await more?.(when, flags)
  return last ? { state: 'there', runId: null, found: last } : none(old ? 'old' : 'missing')
}

/** What can be said beside a moving tank's fast run; null when there is nothing to ask: no motion, or nothing that evaporates. */
export async function tankStill(q: TwinAsk, ctx: ToolContext): Promise<TankStill | null> {
  const f = await findTwin<StillRun>('still', q, ctx, async (when, flags) => {
    const row = flags === '[]' ? await ofMap(q.rel, q.form!, ctx) : null
    return row && row.numerics === q.fast!.made!.numerics && !(await builtBetween(when, row.when, ctx)) ? row : null
  })
  if (!f) return null
  const fast = q.fast!
  const moved = fast.history.rows.at(-1)?.[fast.history.columns.indexOf('evaporatedMass')] ?? null
  if (!f.found || moved === null) return { state: f.found ? 'missing' : f.state, runId: f.runId, source: null, still: null, moved, said: null }
  return { state: 'there', runId: null, source: f.found.source, still: f.found.mass, moved, said: tankTimesStill({ moved, still: f.found.mass, broke: fast.broke, time: fast.reached, liquidMass: fast.liquidMass, numerics: f.found.numerics }) }
}

/** The evaporation with what waves mix into the layer and without: a range, or what is missing of it; null as above, and where the program would not take the switch. */
export async function tankWays(q: TwinAsk, ctx: ToolContext): Promise<TankWays | null> {
  const f = await findTwin('mixing', q, ctx)
  if (!f) return null
  const fast = q.fast!
  const [own, on] = [tankWay(fast), fast.mixing !== null]
  const h = f.found?.history
  const loss = h?.columns.indexOf('breakingLoss') ?? -1
  const other = h ? tankWay({ history: h, reached: h.rows.at(-1)![0] ?? 0, liquidMass: fast.liquidMass, broke: loss >= 0 && h.rows.some((r) => (r[loss] ?? 0) > 0) }) : null
  // The case may say one thing and a program from before the switch have done another.
  const whole = own !== null && other !== null && (tankMixed(h!) !== null) !== on
  return { state: whole ? 'there' : f.found ? 'old' : f.state, runId: f.runId, source: whole ? f.found!.source : null, on, own, other: whole ? other : null, range: whole ? tankRange(own, other) : null }
}

/** Remove what the twin's run made; anything else that somebody put there stays. */
async function forget(root: string, rel: string): Promise<void> {
  const abs = path.join(root, rel)
  await fsp.rm(path.join(root, resultsOf(rel)), { recursive: true, force: true }).catch(() => undefined)
  await fsp.rm(abs, { force: true }).catch(() => undefined)
  await fsp.rmdir(path.dirname(abs)).catch(() => undefined)
}

export const startTankStill = (input: { path: string; label?: string | null; sessionId?: string | null }, ctx: ToolContext): Promise<ToolResult> => startTankTwin('still', input, ctx)

/** Write the twin and run it. A run that is stopped or fails leaves nothing of it behind. */
export async function startTankTwin(kind: TwinKind, input: { path: string; label?: string | null; sessionId?: string | null }, ctx: ToolContext): Promise<ToolResult> {
  const what = TWINS[kind]
  const r = resolveTool(ctx.workspaceRoot, input.path, { mustExist: true })
  if (!r.ok) return r.result
  const { rel, abs } = r.path
  if (!isJsonCase(rel)) return fail('NOT_A_CASE', `${rel} is not a .jsonc case`)
  const text = await fsp.readFile(abs, 'utf8')
  const { json, read } = await readCase(text, ctx)
  if (!read.ok) return fail('INVALID', read.reason)
  if (!read.form.evaporation) return fail('INVALID', `${rel} has no evaporation: there is nothing to compare`)
  if (what.wants(json) === null) return fail('INVALID', what.none(rel, json))
  const twin = what.path(rel)
  if (ctx.runs.list().some((x) => x.casePath === twin && going(x))) return fail('BUSY', what.busy)
  let made = applyTankEdits(text, what.edits(json))
  const schema = (json as { $schema?: unknown }).$schema
  if (typeof schema === 'string' && !/^([a-z]+:|\/)/i.test(schema)) made = applyTankEdits(made, [{ path: ['$schema'], value: `../${schema}` }])
  await forget(ctx.workspaceRoot, twin)
  await fsp.mkdir(path.dirname(path.join(ctx.workspaceRoot, twin)), { recursive: true })
  await fsp.writeFile(path.join(ctx.workspaceRoot, twin), what.head(path.basename(rel)) + made, 'utf8')
  // The options that make the tank's own run what it is go with it; its pictures are of no use here.
  const own = newestRun(resultsOf(rel), ctx)
  try {
    const run = await ctx.runs.start({ binary: FAST, casePath: twin, args: own ? tankOwnFlags(own.argv) : [], positionals: [], label: input.label ?? null, sessionId: input.sessionId ?? ctx.sessionId })
    ctx.hub.broadcast({ t: 'fs.changed', paths: [twin] })
    void ended(run.id, ctx).then(async (last) => {
      if (last && last.status !== 'done') await forget(ctx.workspaceRoot, twin)
      ctx.hub.broadcast({ t: 'fs.changed', paths: [twin] })
    })
    return okResult({ path: twin, run })
  } catch (err) {
    await forget(ctx.workspaceRoot, twin)
    return fail('RUN_FAILED', errorMessage(err))
  }
}

async function ended(id: string, ctx: ToolContext): Promise<RunInfo | null> {
  for (;;) {
    const run = await ctx.runs.wait(id, { maxMs: 600_000 }).catch(() => null)
    if (!run || !going(run)) return run
  }
}
