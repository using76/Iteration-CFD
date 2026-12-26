// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The same tank standing still (GUI-11): its case and its run in a folder of their own beside the tank's, and the mass it
// evaporated held against that of the moving one. Another case of the folder, or a map with an amplitude 0, serves as well,
// where it is the same tank to the last value.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { isJsonCase, parseTankHistory, tankOwnFlags, tankStandsStill, tankStillKey, tankStillPath, tankTimesStill, TANK_MOVES, tankVolume, tankExtent, type RunInfo, type TankForm, type TankMapReply, type TankResult, type TankStill } from '@cfd/shared'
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

/** What a case file is, kept until it changes: the folder is asked about every two seconds while a run goes on. */
const seen = new Map<string, { stamp: string; key: string | null; endTime: number | null }>()
async function stillCase(abs: string): Promise<{ key: string | null; endTime: number | null; at: number } | null> {
  const s = await fsp.stat(abs).catch(() => null)
  if (!s?.isFile() || s.size > 1_000_000) return null
  const stamp = `${s.size} ${s.mtimeMs}`
  let had = seen.get(abs)
  if (had?.stamp !== stamp) {
    const { json, errors } = parseJsonc(await fsp.readFile(abs, 'utf8'))
    const end = (json as { run?: { endTime?: unknown } } | null)?.run?.endTime
    had = { stamp, key: errors.length || !tankStandsStill(json) ? null : tankStillKey(json), endTime: typeof end === 'number' ? end : null }
    if (seen.size > 2000) seen.clear()
    seen.set(abs, had)
  }
  return { ...had, at: s.mtimeMs }
}

/** The mass a still case evaporated by its end; null when its run is not whole or is of another state of its file. */
async function stillMass(rel: string, at: number, endTime: number | null, ctx: ToolContext): Promise<{ mass: number; source: string; when: number; flags: string; numerics: number | null } | null> {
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
  return mass == null || (h.rows.at(-1)![0] ?? 0) < end * (1 - 1e-6) ? null : { mass, source, when, flags: flagsOf(run), numerics: await numericsOf(path.join(ctx.workspaceRoot, dir), run ? when : null) }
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

/** What can be said beside a moving tank's fast run; null when there is nothing to ask: no motion, or nothing that evaporates. */
export async function tankStill(q: { rel: string; json: unknown; form: TankForm | null; caseTime: number; fast: TankResult | null }, ctx: ToolContext): Promise<TankStill | null> {
  const { rel, json, form, fast } = q
  const mass = fast && fast.history.columns.indexOf('evaporatedMass')
  if (!fast || !form?.evaporation || mass === null || mass < 0 || tankStandsStill(json)) return null
  const out: TankStill = { state: 'missing', runId: null, source: null, still: null, moved: fast.history.rows.at(-1)?.[mass] ?? null, said: null }
  const twin = tankStillPath(rel)
  const live = ctx.runs.list().find((r) => r.casePath === twin && going(r))
  if (live) return { ...out, state: 'running', runId: live.id }
  if (fast.stale) return { ...out, state: 'changed' }
  if (fast.state !== 'whole') return { ...out, state: 'wait' }
  const key = tankStillKey(json)
  const own = newestRun(fast.dir, ctx)
  const flags = flagsOf(own)
  const when = own ? Date.parse(own.startedAt) : (await fsp.stat(path.join(ctx.workspaceRoot, fast.source))).mtimeMs
  const folder = path.posix.dirname(rel)
  const beside = (await fsp.readdir(path.join(ctx.workspaceRoot, folder)).catch(() => [] as string[])).filter((n) => /\.jsonc$/i.test(n)).slice(0, MOST_CASES).map((n) => path.posix.join(folder, n)).filter((p) => p !== rel)
  let old = false
  for (const p of [twin, ...beside]) {
    const c = await stillCase(path.join(ctx.workspaceRoot, p))
    const found = c && (c.key === key || p === twin) ? await stillMass(p, c.at, c.endTime, ctx) : null
    if (!found) continue
    if (c!.key === key && found.flags === flags && found.numerics === fast.made!.numerics && !(await builtBetween(when, found.when, ctx))) return compared(out, found, fast, form)
    if (p === twin) old = true
  }
  const row = flags === '[]' ? await ofMap(rel, form, ctx) : null
  if (row && row.numerics === fast.made!.numerics && !(await builtBetween(when, row.when, ctx))) return compared(out, row, fast, form)
  return { ...out, state: old ? 'old' : 'missing' }
}

const compared = (out: TankStill, still: { mass: number; source: string; numerics: number | null }, fast: TankResult, form: TankForm): TankStill =>
  out.moved === null ? out : { ...out, state: 'there', source: still.source, still: still.mass, said: tankTimesStill({ moved: out.moved, still: still.mass, broke: fast.broke, time: fast.reached, liquidMass: fast.liquidMass, numerics: still.numerics }) }

const HEAD = (name: string) => `// The tank of ${name} standing still, written by the studio to tell how many times more the moving one evaporates.\n// It is written anew each time: change ${name}, not this file.\n`

/** Remove what the still run made; anything else that somebody put there stays. */
async function forget(root: string, rel: string): Promise<void> {
  const abs = path.join(root, rel)
  await fsp.rm(path.join(root, resultsOf(rel)), { recursive: true, force: true }).catch(() => undefined)
  await fsp.rm(abs, { force: true }).catch(() => undefined)
  await fsp.rmdir(path.dirname(abs)).catch(() => undefined)
}

/** Write the still twin and run it. A run that is stopped or fails leaves nothing of it behind. */
export async function startTankStill(input: { path: string; label?: string | null; sessionId?: string | null }, ctx: ToolContext): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input.path, { mustExist: true })
  if (!r.ok) return r.result
  const { rel, abs } = r.path
  if (!isJsonCase(rel)) return fail('NOT_A_CASE', `${rel} is not a .jsonc case`)
  const text = await fsp.readFile(abs, 'utf8')
  const { json, read } = await readCase(text, ctx)
  if (!read.ok) return fail('INVALID', read.reason)
  if (!read.form.evaporation) return fail('INVALID', `${rel} has no evaporation: there is nothing to compare`)
  if (tankStandsStill(json)) return fail('INVALID', `${rel} stands still already`)
  const twin = tankStillPath(rel)
  if (ctx.runs.list().some((x) => x.casePath === twin && going(x))) return fail('BUSY', 'the still tank is being computed already')
  let still = applyTankEdits(text, [{ path: ['vof', 'motion'], value: undefined }])
  const schema = (json as { $schema?: unknown }).$schema
  if (typeof schema === 'string' && !/^([a-z]+:|\/)/i.test(schema)) still = applyTankEdits(still, [{ path: ['$schema'], value: `../${schema}` }])
  await forget(ctx.workspaceRoot, twin)
  await fsp.mkdir(path.dirname(path.join(ctx.workspaceRoot, twin)), { recursive: true })
  await fsp.writeFile(path.join(ctx.workspaceRoot, twin), HEAD(path.basename(rel)) + still, 'utf8')
  // The options that make the moving run its own go with it; pictures of a tank that stands still show nothing.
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
