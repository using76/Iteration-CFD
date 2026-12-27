// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The map of many conditions beside a tank's case (GUI-09): what it holds, whether its ranges can be run, and one of its
// rows as a case of its own. The map is a run like any other: the server's, whether or not a page looks at it.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { isJsonCase, parseTankMap, tankEdits, TANK_MAP_BINARY, tankMapAsked, tankMapAxis, tankMapCommand, tankMapFits, tankMapCheck, tankMapLabel, tankMapProgress, tankMade, tankNotes, tankOfMapRow, TANK_MOVES, withTimesStill, type TankMapReply, type TankMapTable } from '@cfd/shared'
import { writeWorkspaceFile } from '../workspace/fs.js'
import { fail, okResult, type ToolContext, type ToolResult } from './context.js'
import { resolveTool } from './paths.js'
import { applyTankEdits, askFastProgram, fastProgram, readCase } from './tank.js'
import { presentNumerics } from './tankProgram.js'

/** Tables read last: a finished map is asked for again and again. */
const tables = new Map<string, { stamp: string; table: TankMapTable | null }>()
async function tableOf(file: string): Promise<{ table: TankMapTable | null; at: number } | null> {
  const s = await fsp.stat(file).catch(() => null)
  if (!s) return null
  const stamp = `${s.size} ${s.mtimeMs}`
  let had = tables.get(file)
  if (had?.stamp !== stamp) {
    had = { stamp, table: parseTankMap(await fsp.readFile(file, 'utf8')) }
    tables.delete(file)
    tables.set(file, had)
    if (tables.size > 8) tables.delete(tables.keys().next().value!)
  }
  return { table: had.table, at: s.mtimeMs }
}

const LAST_LINES = 60
/** A report this long after the end of the studio's run is another map's, ms. */
const LATER = 5000

/** What stands beside the case: the table, how far the run is, and what it was asked for. */
export async function tankMap(input: string, ctx: ToolContext): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input, { mustExist: true })
  if (!r.ok) return r.result
  if (!isJsonCase(r.path.rel)) return fail('NOT_A_CASE', `${r.path.rel} is not a .jsonc case`)
  const dir = `${r.path.rel.replace(/\.jsonc?$/i, '')}_map`
  const source = `${dir}/map.csv`
  const last = ctx.runs.list().filter((x) => x.binary === TANK_MAP_BINARY && x.outputRoot === dir && !x.argv.includes('-check')).sort((a, b) => (a.startedAt < b.startedAt ? 1 : -1))[0] ?? null
  const md = await fsp.stat(path.join(ctx.workspaceRoot, dir, 'map.md')).then((s) => s.mtimeMs, () => null)
  // A map made here without the studio, or after its last run: what it was asked for stands in its report (docs/17 C544).
  const unknown = md !== null && (!last || (last.endedAt !== null && Date.parse(last.endedAt) + LATER < md))
  const found = await tableOf(path.join(ctx.workspaceRoot, source))
  const typed = unknown && found?.table ? tankMapCommand(await fsp.readFile(path.join(ctx.workspaceRoot, dir, 'map.md'), 'utf8').catch(() => ''), r.path.rel) : null
  const said = typed && tankMapFits(found!.table!, typed.over) ? typed : null
  const run = said ? null : last
  const live = run !== null && (run.status === 'running' || run.status === 'queued')
  const asked = run ? tankMapAsked(run.argv) : said
  const axes = asked?.over.map(tankMapAxis) ?? []
  // Until it has written its first rows, the table there is an earlier map's.
  const since = run ? Date.parse(run.startedAt) : null
  const own = found !== null && !(since !== null && found.at < since)
  const read = own && found.table?.axes.some((a) => a.endsWith('.amplitude')) ? (await readCase(await fsp.readFile(r.path.abs, 'utf8'), ctx)).read : null
  const form = read?.ok && read.form.evaporation ? read.form : null
  const table = !own ? null : found.table && form ? withTimesStill(found.table, TANK_MOVES.filter((m) => form.motion?.moves[m].length)) : found.table
  const done = table?.rows.length ?? 0
  const wanted = axes.length && axes.every((a) => a !== null) ? axes.reduce((n, a) => n * a!.values.length, 1) : done
  const lines = run ? ctx.runs.log(run.id, Math.max(1, run.logLines - LAST_LINES), LAST_LINES + 1).lines.map((l) => l.text) : []
  const caseTime = (await fsp.stat(r.path.abs)).mtimeMs
  const state = live ? 'running' : !run && !table ? 'none' : done < wanted || !table ? 'stopped' : 'whole'
  const out: TankMapReply = {
    path: r.path.rel, dir, source, table, runId: run?.id ?? null, asked, state, wanted,
    // The report is written at the end; one of an earlier map says nothing of this one.
    report: own && !live && state === 'whole' ? await fsp.readFile(path.join(ctx.workspaceRoot, dir, 'map.md'), 'utf8').catch(() => null) : null,
    // The rows are told by the run itself once a check's lines have pushed the last of them out of `lines`.
    progress: live ? (tankMapProgress(lines) ?? (run.targetIter ? { done: run.iter, total: run.targetIter, left: null, checking: run.iter >= run.targetIter && asked?.verify !== 'none' } : null)) : null,
    made: table?.rows.length ? tankMade(table.numerics, await presentNumerics(fastProgram(ctx))) : null,
    stale: (table !== null || run !== null) && caseTime > (since ?? found!.at),
    error: state === 'stopped' && run?.status === 'failed' ? (run.error ?? lines.filter((l) => l.trim() !== '').at(-1) ?? null) : null,
  }
  return okResult(out)
}

/** `map -check`: reads the case at every combination, runs nothing and asks no card. */
export async function checkTankMap(input: { path: string; over: string[] }, ctx: ToolContext): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input.path, { mustExist: true })
  if (!r.ok) return r.result
  if (!isJsonCase(r.path.rel)) return fail('NOT_A_CASE', `${r.path.rel} is not a .jsonc case`)
  return okResult(tankMapCheck(await askFastProgram(['map', r.path.abs, ...input.over.flatMap((w) => ['-over', w]), '-check'], ctx)))
}

/** A row of the map as a case beside the first: its text with the row's values in it, so that all the rest is the same tank. */
export async function openMapRow(input: { path: string; axes: string[]; values: number[] }, ctx: ToolContext): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input.path, { mustExist: true })
  if (!r.ok) return r.result
  const before = await fsp.readFile(r.path.abs, 'utf8')
  const { json, table, read } = await readCase(before, ctx)
  if (!read.ok) return fail('INVALID', read.reason)
  const map = await tankMap(input.path, ctx)
  const asked = map.ok ? (map.data as TankMapReply).asked : null
  const form = input.values.length === input.axes.length ? tankOfMapRow(read.form, input.axes, input.values, asked ?? undefined) : null
  if (!form) return fail('INVALID', `the tank form does not show ${input.axes.join(', ')}: put the values into a copy of the case by hand`)
  const wrong = tankNotes(form).filter((n) => n.level === 'error')
  if (wrong.length) return fail('INVALID', wrong.map((n) => n.en).join(' '))
  const after = applyTankEdits(before, tankEdits(json, form, table))
  const stem = `${r.path.rel.replace(/\.jsonc?$/i, '')}_${tankMapLabel(input.axes, input.values)}`
  for (let i = 1; i < 100; i++) {
    const rel = `${stem}${i > 1 ? `_${i}` : ''}.jsonc`
    const old = await fsp.readFile(path.join(ctx.workspaceRoot, rel), 'utf8').catch(() => null)
    if (old === after) return okResult({ path: rel, created: false })
    if (old !== null) continue // of an earlier state of the case, or changed since: it stays
    await writeWorkspaceFile(ctx.workspaceRoot, { path: rel, content: after, baseHash: null })
    ctx.hub.broadcast({ t: 'fs.changed', paths: [rel] })
    return okResult({ path: rel, created: true })
  }
  return fail('EXISTS', `${stem}.jsonc and its copies exist already`)
}
