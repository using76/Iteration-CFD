// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Values at points, forces on walls and averages over time (GUI-13): set in a case without its JSON, refused before the
// run in the program's words, and read from what a run wrote. The page 측정 and the assistant's monitor_set and
// monitor_read share these functions; the runs go through the run manager.
import { createHash } from 'node:crypto'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { isJsonCase, MONITOR_FEW_PERIODS, MONITOR_FILE, monitorEdits, monitorEmpty, monitorFaults, readMonitor, takesMonitor, type MonitorCaseReply, type MonitorFacts, type MonitorResultsReply, type MonitorSaveReply, type MonitorSpec, type MonitorTable, type RunInfo } from '@cfd/shared'
import { z } from 'zod'
import { parseJsonc } from '../formats/casejsonc.js'
import { readMonitorTable } from '../formats/monitorTables.js'
import { accurateOutput } from '../formats/tankCopy.js'
import { writeWorkspaceFile } from '../workspace/fs.js'
import { broadcastProblems, foamCase, validateCaseText } from './case.js'
import { fail, okResult, type ToolContext, type ToolDef, type ToolResult } from './context.js'
import { caseMonitorNotes, foamFacts, jsoncFacts } from './monitorFacts.js'
import { resolveTool } from './paths.js'
import { applyTankEdits } from './tank.js'

const sha1 = (text: string) => createHash('sha1').update(text).digest('hex')
const readText = (abs: string) => fsp.readFile(abs, 'utf8').catch(() => null)
const isDir = (abs: string) => fsp.stat(abs).then((s) => s.isDirectory(), () => false)
type Json = Record<string, unknown>

interface Case {
  rel: string
  dictionaries: boolean
  /** The file with the blocks. */
  file: string
  text: string | null
  json: unknown
  spec: MonitorSpec
  unread: string | null
  facts: MonitorFacts
  endTime: number | null
}

/** Where the blocks are in their file. */
const placeOf = (c: { dictionaries: boolean }): string[] => (c.dictionaries ? [] : ['output'])

async function load(rel: string, root: string): Promise<Case | string> {
  const abs = path.resolve(root, rel)
  if (await isDir(abs)) {
    const { drivers, model } = await foamCase(abs, rel)
    const file = path.posix.join(rel, MONITOR_FILE)
    const text = await readText(path.resolve(root, file))
    const parsed = text === null ? null : parseJsonc(text)
    if (parsed?.errors.length) return `${file} does not read as JSON: line ${parsed.errors[0].line}, ${parsed.errors[0].message}`
    const { spec, wrong } = readMonitor(parsed?.json)
    return { rel, dictionaries: true, file, text, json: parsed?.json ?? {}, spec, unread: wrong, facts: await foamFacts(abs, drivers, model), endTime: null }
  }
  if (!isJsonCase(rel)) return `${rel} is neither a .jsonc case nor a case directory`
  const text = await fsp.readFile(abs, 'utf8')
  const { json, errors } = parseJsonc(text)
  if (errors.length) return `${rel} does not read as JSON: line ${errors[0].line}, ${errors[0].message}`
  const o = (json ?? {}) as Json
  const { spec, wrong } = readMonitor(o.output)
  // The blocks themselves keep no program from the list: with them wrong the page still offers what they could be.
  const { output: _, ...bare } = o
  const drivers = (await validateCaseText(JSON.stringify(bare), rel, root)).suggestedDrivers
  const facts = await jsoncFacts(json, rel, root, drivers)
  const end = (o.run as Json | undefined)?.endTime
  return { rel, dictionaries: false, file: rel, text, json, spec, unread: wrong, facts, endTime: typeof end === 'number' && facts.programs.some((p) => p.steadyBy === null) ? end : null }
}

const replyOf = (c: Case): MonitorCaseReply => ({
  path: c.rel, file: c.file, dictionaries: c.dictionaries, hash: c.text === null ? null : sha1(c.text), spec: c.spec, unread: c.unread, facts: c.facts, endTime: c.endTime,
  runArgs: Object.fromEntries(c.facts.programs.map((p) => [p.name, c.dictionaries && !monitorEmpty(c.spec) ? [{ flag: '-monitor', value: c.file }] : []])),
  notes: caseMonitorNotes(c.spec, c.facts).errors,
})

export async function readMonitorCase(input: string, ctx: ToolContext): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input, { mustExist: true })
  if (!r.ok) return r.result
  const c = await load(r.path.rel, ctx.workspaceRoot)
  return typeof c === 'string' ? fail('NOT_A_CASE', c) : okResult(replyOf(c))
}

/** Write the three blocks. What stays as it was keeps every byte, and a set that no program would take is not written. */
export async function saveMonitor(input: { path: string; spec: MonitorSpec; baseHash: string | null }, ctx: ToolContext): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input.path, { mustExist: true })
  if (!r.ok) return r.result
  const c = await load(r.path.rel, ctx.workspaceRoot)
  if (typeof c === 'string') return fail('NOT_A_CASE', c)
  if (c.unread) return fail('INVALID', `${c.file}: ${c.unread} does not read as the program's own key; correct it in the file first`)
  if (input.baseHash !== null && c.text !== null && sha1(c.text) !== input.baseHash) return fail('CONFLICT', `${c.file} was changed since it was opened: open it again`)
  if (!monitorEmpty(input.spec) && !c.facts.programs.length) return fail('INVALID', 'no program that runs this case takes probes, forces or averages')
  const wrong = caseMonitorNotes(input.spec, c.facts).errors
  if (wrong.length) return fail('INVALID', wrong.map((n) => n.en).join('\n'))
  const edits = monitorEdits(c.json, input.spec, placeOf(c))
  const before = c.text ?? ''
  const after = edits.length ? applyTankEdits(c.text ?? '{}\n', edits) : before
  if (after !== before) {
    await writeWorkspaceFile(ctx.workspaceRoot, { path: c.file, content: after, baseHash: c.text === null ? null : sha1(before) })
    ctx.hub.broadcast({ t: 'fs.changed', paths: [c.file] })
  }
  const next = await load(c.rel, ctx.workspaceRoot)
  if (typeof next === 'string') return fail('INTERNAL', next)
  let schemaErrors: MonitorSaveReply['schemaErrors'] = []
  if (!c.dictionaries) {
    const report = await validateCaseText(after, c.rel, ctx.workspaceRoot)
    broadcastProblems(ctx, c.rel, report.problems)
    schemaErrors = report.errors
  }
  const out: MonitorSaveReply = { ...replyOf(next), edited: edits.map((e) => `/${e.path.join('/')}`), schemaErrors }
  return okResult(out, { diff: { path: c.file, before, after, applied: true } })
}

/** The blocks of a case (`inside` its `output`) or of a -monitor file. */
async function blocks(root: string, rel: string, inside: boolean) {
  const text = await readText(path.resolve(root, rel))
  const json = text === null ? null : (parseJsonc(text).json as Json | null)
  return readMonitor(inside ? json?.output : json)
}

/** What the program would refuse of the blocks once it has this run's own options too; null when nothing. */
export async function monitorRunFault(root: string, binary: string, casePath: string | null, args: ReadonlyArray<{ flag: string; value?: unknown }>): Promise<string | null> {
  if (!takesMonitor(binary) || !casePath) return null
  const given = args.find((a) => a.flag === '-monitor')?.value
  const abs = path.resolve(root, casePath)
  const dictionaries = await isDir(abs)
  const own = dictionaries ? null : await blocks(root, casePath, true)
  const file = typeof given === 'string' ? await blocks(root, given, false) : null
  if (file && own && !monitorEmpty(own.spec)) return '-monitor: the case names output.probes, output.forces or output.average itself; give them in one place'
  const read = file ?? own
  // What does not read the program refuses, with the line it is in.
  if (!read || read.wrong !== null || monitorEmpty(read.spec)) return null
  const c = await load(casePath, root)
  if (typeof c === 'string') return null
  const program = c.facts.programs.find((p) => p.name === binary)
  if (!program) return null
  const steady = program.steady || (program.steadyBy === 'run' && !args.some((a) => a.flag === '-endTime'))
  return monitorFaults(read.spec, c.facts, program, { steady, rigidBody: args.some((a) => a.flag === '-rigidBody') }).map((n) => `${binary}: ${n.en}`).join('\n') || null
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

const TABLES = ['probes', 'forces'] as const
export type MonitorTableKind = (typeof TABLES)[number]

/** The folder of the newest run of the case, or the usual one, and that run. */
async function resultsAt(rel: string, ctx: ToolContext): Promise<{ dir: string; run: RunInfo | null }> {
  const run = ctx.runs.list().filter((r) => r.casePath === rel && takesMonitor(r.binary) && r.outputRoot !== null && r.status !== 'queued').sort((a, b) => (a.startedAt < b.startedAt ? 1 : -1))[0] ?? null
  if (run) return { dir: run.outputRoot!, run }
  if (!isJsonCase(rel)) return { dir: rel, run: null }
  return { dir: await accurateOutput(ctx.workspaceRoot, rel), run: null }
}

/** The table a run wrote, for its download. */
export async function monitorCsv(input: string, kind: MonitorTableKind, ctx: ToolContext): Promise<{ abs: string; name: string } | null> {
  const r = resolveTool(ctx.workspaceRoot, input, { mustExist: true })
  if (!r.ok) return null
  const { dir } = await resultsAt(r.path.rel, ctx)
  const abs = path.join(ctx.workspaceRoot, dir, `${kind}.csv`)
  return (await fsp.stat(abs).catch(() => null))?.isFile() ? { abs, name: `${path.basename(r.path.rel).replace(/\.jsonc$/i, '')}-${kind}.csv` } : null
}

export async function monitorResults(input: string, opts: { from?: number | null }, ctx: ToolContext): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input, { mustExist: true })
  if (!r.ok) return r.result
  const { rel } = r.path
  const { dir, run } = await resultsAt(rel, ctx)
  const from = opts.from ?? null
  const running = run?.status === 'running'
  const began = run ? Date.parse(run.beganAt ?? run.startedAt) : null
  const tables: MonitorTable[] = []
  let stale: MonitorResultsReply['stale'] = null
  let written: number | null = null
  for (const kind of TABLES) {
    const file = path.join(ctx.workspaceRoot, dir, `${kind}.csv`)
    const s = await fsp.stat(file).catch(() => null)
    const t = s && (await readMonitorTable(file, from))
    if (!s || !t) continue
    // A second of grace: the clock of a file and that of the server need not tick together.
    if (began !== null && s.mtimeMs < began - 1000) stale = 'run'
    written = Math.max(written ?? 0, s.mtimeMs)
    tables.push({ ...t, source: path.posix.join(dir, `${kind}.csv`) })
  }
  const dictionaries = await isDir(r.path.abs)
  const own = dictionaries ? path.posix.join(rel, MONITOR_FILE) : rel
  const changed = await fsp.stat(path.resolve(ctx.workspaceRoot, own)).then((s) => s.mtimeMs, () => 0)
  const since = began ?? written
  if (stale === null && since !== null && changed > since) stale = 'case'
  const a = (await blocks(ctx.workspaceRoot, own, !dictionaries)).spec.average
  const out: MonitorResultsReply = {
    path: rel, dir, tables, runId: run?.id ?? null, state: run ? (running ? 'running' : 'ended') : tables.length ? 'ended' : null, stale, from,
    averages: a && (tables.length || run || (await isDir(path.join(ctx.workspaceRoot, dir)))) ? { ...a, reached: run?.time ?? (tables.length ? Math.max(...tables.map((t) => t.reached)) : null) } : null,
  }
  return okResult(out)
}

// ---------------------------------------------------------------------------
// The assistant's tools
// ---------------------------------------------------------------------------

const Three = z.array(z.number()).length(3)
const Every = z.number().int().min(1).default(1).describe('Steps between rows')
export const MonitorSpecSchema = z.object({
  probes: z.array(z.object({ name: z.string(), point: z.array(z.number()), fields: z.array(z.string()), interval: z.number() })),
  forces: z.array(z.object({
    name: z.string(), patches: z.array(z.string()), about: z.array(z.number()), pressure: z.string(), interval: z.number(),
    reference: z.object({ U: z.number(), area: z.number(), length: z.number(), rho: z.number(), drag: z.array(z.number()), lift: z.array(z.number()) }).nullable(),
  })),
  average: z.object({ from: z.number(), fields: z.array(z.string()), variance: z.boolean() }).nullable(),
})
const SetSchema = z.object({
  path: z.string().describe('Workspace-relative .jsonc case, or the folder of a case that is written as dictionaries'),
  probes: z.array(z.object({ name: z.string().describe('Letters, digits and _'), point: Three.describe('x, y, z in m'), fields: z.array(z.string()).describe('Of the fields the program solves for this case'), interval: Every })).nullish().describe('The whole list as it is to be; [] takes them away, left out leaves them'),
  forces: z.array(z.object({
    name: z.string().describe('Letters, digits and _'), patches: z.array(z.string()).describe('Patches of the case, taken together as one body'), about: Three.default([0, 0, 0]).describe('The point the moment is about, m'),
    pressure: z.enum(['full', 'solved']).default('full').describe('full: the whole pressure with the column of the fluid; solved: the variable the program solves'), interval: Every,
    reference: z.object({ U: z.number().describe('m/s'), area: z.number().describe('m^2'), length: z.number().describe('m'), rho: z.number().describe('kg/m^3; not read by a program that gives forces per density'), drag: Three, lift: Three }).nullish().describe('Only when coefficients Cd, Cl, Cm are asked for'),
  })).nullish().describe('The whole list as it is to be; [] takes them away, left out leaves them'),
  average: z.object({ from: z.number().default(0).describe('The time averaging begins, s: after the start has died away'), fields: z.array(z.string()), variance: z.boolean().default(false) }).nullish().describe('null takes it away, left out leaves it'),
})

const factsWords = (f: MonitorFacts) => ({
  programs: f.programs.map((p) => ({ name: p.name, fields: p.fields, averages: p.steady ? 'refused: it iterates to a steady state' : p.steadyBy === 'run' ? 'only in a run with -endTime' : 'yes', ...(p.pressure ? {} : { forces: 'friction only: it solves no pressure' }), ...(p.perDensity ? { forcesAre: 'per density, m^4/s^2' } : {}) })),
  patches: f.patches?.map((p) => ({ name: p.name, type: p.type, forces: p.carries })) ?? 'not known before the mesh is there',
  box: f.box ?? 'not known here: the program refuses a point outside the mesh', ...(f.moving ? { moving: 'the mesh moves: forces alone' } : {}), ...(f.vent ? { vent: 'a case with a vent takes none of the three' } : {}),
})

export const monitorSetTool: ToolDef<typeof SetSchema> = {
  name: 'monitor_set',
  description:
    'Set what a run of ofgpu-lowmach, -vof, -compressible, -buoyant, -k-epsilon, -k-omega or -sa records: values at points (probes), forces and moments on walls (forces, with Cd, Cl, Cm when a reference is given) and time averages with their variance (average). Writes the blocks into the .jsonc case, whose comments stay, or into monitor.jsonc of a case that is a folder of dictionaries; then run it with the runArgs of the reply. What the program would refuse is refused here in its words, with the fields and patches there are: call monitor_read first to see them. ofgpu-ultrafast takes none of this (tank_set has its loads and pressure points), and a case with them is run by ofgpu-vof alone.',
  schema: SetSchema,
  async run(input, ctx) {
    const r = resolveTool(ctx.workspaceRoot, input.path, { mustExist: true })
    if (!r.ok) return r.result
    const c = await load(r.path.rel, ctx.workspaceRoot)
    if (typeof c === 'string') return fail('NOT_A_CASE', c)
    const spec: MonitorSpec = {
      probes: input.probes ?? c.spec.probes,
      forces: input.forces ? input.forces.map((f) => ({ ...f, reference: f.reference ?? null })) : c.spec.forces,
      average: input.average === undefined ? c.spec.average : input.average,
    }
    const s = await saveMonitor({ path: c.rel, spec, baseHash: null }, ctx)
    if (!s.ok) return s
    const d = s.data as MonitorSaveReply
    return okResult({ path: d.path, file: d.file, now: d.spec, runArgs: d.runArgs, ...(d.schemaErrors.length ? { caseErrors: d.schemaErrors } : {}), case: factsWords(d.facts) }, { diff: s.diff })
  },
}

const ReadSchema = z.object({ path: z.string().describe('Workspace-relative .jsonc case, or the folder of a case written as dictionaries'), from: z.number().nullish().describe('Take the figures from this time (or iteration) on, to leave the start out') })

const NOTES = {
  whole: 'the whole pressure, with the column of the fluid', gauge: 'the pressure above the operating pressure of the case', solver: "the program's own pressure variable", none: 'none: this program solves no pressure, so the force is friction alone',
}
/** The figures of each column under the column's own name in the file. */
const digest = (t: MonitorTable) => ({
  source: t.source, program: t.program, over: t.steady ? 'iterations: the figures are no averages over time' : 'time, s', rows: t.rows, reached: t.reached,
  axes: t.frame === 'tank' ? 'those of the tank, which move with it' : t.frame === 'walls' ? 'fixed; the walls move through them' : 'fixed',
  entries: t.entries.map((e) => ({ name: e.name, ...(e.point ? { point: e.point } : {}), ...(e.patches ? { patches: e.patches, momentAbout: e.about, pressure: e.pressure && NOTES[e.pressure] } : {}), ...(e.reference ? { reference: e.reference } : {}) })),
  columns: Object.fromEntries(t.entries.flatMap((e) => e.curves).flatMap(({ column, unit, part, stats: s }) => (part === 'pressure' || !s ? [] : [[column, {
    ...(unit ? { unit } : {}), mean: s.mean, least: s.least.value, atLeast: s.least.t, most: s.most.value, atMost: s.most.t, last: s.last.value,
    ...(s.swing ? { frequency_Hz: Number(s.swing.frequency.toPrecision(5)), wholePeriods: s.swing.periods, ...(s.swing.periods < MONITOR_FEW_PERIODS ? { caution: 'too few periods to quote the frequency or the mean' } : {}) } : {}),
  }]]))),
})

export const monitorReadTool: ToolDef<typeof ReadSchema> = {
  name: 'monitor_read',
  description:
    'Read the probes, forces and averages of a case: what is set, the fields, patches and mesh box it could be set with, and the figures of what its newest run wrote (probes.csv, forces.csv) while it runs and after: for each column the mean, least and largest with their times, and where it swings regularly its frequency with the number of whole periods. The numbers are the file\'s.',
  schema: ReadSchema,
  async run(input, ctx) {
    const c = await readMonitorCase(input.path, ctx)
    if (!c.ok) return c
    const r = await monitorResults(input.path, { from: input.from ?? null }, ctx)
    if (!r.ok) return r
    const [q, d] = [c.data as MonitorCaseReply, r.data as MonitorResultsReply]
    return okResult({
      path: q.path, file: q.file, set: q.spec, ...(q.unread ? { unread: q.unread } : {}), runArgs: q.runArgs, case: factsWords(q.facts),
      results: d.tables.length ? d.state : 'none yet: run the case', ...(d.stale ? { stale: d.stale === 'run' ? 'the tables are of an earlier run than the newest' : 'the case was changed after this run began' } : {}), tables: d.tables.map(digest),
      ...(d.averages ? { averages: { ...d.averages, note: "fields named <field>Mean and <field>Var in the results, from that time on. A turbulence model's own k is not in the variance: it is that of the motion the mesh carries" } } : {}),
    })
  },
}
