// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Tanks (GUI-02): the tank form of a .jsonc case with a `vof` block read from
// and written into the file (comments and unknown keys stay), the fast program's
// own -check of it, and the numbers its runs left on disk. The routes of the
// studio's tank tab and the agent's tank_read, tank_set and tank_results share
// these functions; the runs themselves go through the run manager.
import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import fsp from 'node:fs/promises'
import path from 'node:path'
import {
  isJsonCase, newTankCase, newTankForm, parseTankHistory, readTankForm, tankCellsFor, tankEdits, tankExtent, TankFormSchema, tankLevelAt, tankNotes, tankRunWords, tankSummary, thinTankHistory,
  Vec3Schema, withTankEvaporation, withTankFluid, withTankShape, type RunInfo, type TankCaseReply, type TankCheck, type TankEdit, type TankForm, type TankPlate, type TankResult, type TankResultKind, type TankResultsReply, type TankSaveReply, type TankVerify,
} from '@cfd/shared'
import { applyEdits, modify } from 'jsonc-parser'
import { z } from 'zod'
import { scrubbedEnv } from '../env.js'
import { parseJsonc } from '../formats/casejsonc.js'
import { findBinary } from '../runs/dispatch.js'
import { writeWorkspaceFile } from '../workspace/fs.js'
import { broadcastProblems, compactArrays, validateCaseText } from './case.js'
import { errorMessage, fail, okResult, type ToolContext, type ToolDef, type ToolResult } from './context.js'
import { resolveTool } from './paths.js'

const FORMATTING = { insertSpaces: true, tabSize: 2, eol: '\n' }
/** Rows of a table that go to a plot. */
export const TANK_PLOT_ROWS = 1500
const sha1 = (text: string) => createHash('sha1').update(text).digest('hex')
const pointer = (e: TankEdit) => `/${e.path.map((p) => String(p).replace(/~/g, '~0').replace(/\//g, '~1')).join('/')}`

/** The edits in the file's text; what they do not touch keeps every byte. */
export function applyTankEdits(text: string, edits: TankEdit[]): string {
  let cur = text
  for (const e of edits) cur = applyEdits(cur, modify(cur, e.path, e.value, { formattingOptions: FORMATTING }).map((d) => ({ ...d, content: compactArrays(d.content) })))
  return cur
}

function built(ctx: ToolContext): { fast: boolean; accurate: boolean } {
  return { fast: findBinary(ctx.config, 'ofgpu-ultrafast', 'single') !== null, accurate: findBinary(ctx.config, 'ofgpu-vof') !== null }
}

function reply(rel: string, text: string, ctx: ToolContext): TankCaseReply {
  const { json, errors } = parseJsonc(text)
  const read = errors.length ? { ok: false as const, reason: `the file is not JSON: line ${errors[0].line}, ${errors[0].message}` } : readTankForm(json)
  return { path: rel, hash: sha1(text), form: read.ok ? read.form : null, reason: read.ok ? null : read.reason, notes: read.ok ? tankNotes(read.form) : [], summary: read.ok ? tankSummary(read.form) : null, ...built(ctx) }
}

export async function readTank(input: string, ctx: ToolContext): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input, { mustExist: true })
  if (!r.ok) return r.result
  if (!isJsonCase(r.path.rel)) return fail('NOT_A_CASE', `${r.path.rel} is not a .jsonc case`)
  return okResult(reply(r.path.rel, await fsp.readFile(r.path.abs, 'utf8'), ctx))
}

/** `ofgpu-ultrafast <case> -check`: it reads the file and says what it read; no GPU is used. */
export function checkTank(abs: string, ctx: ToolContext): Promise<TankCheck> {
  const exe = findBinary(ctx.config, 'ofgpu-ultrafast', 'single')
  if (!exe) return Promise.resolve({ ran: false, ok: false, lines: ['ofgpu-ultrafast is not built on this machine, so the file was checked against the schema alone'] })
  return new Promise((resolve) => {
    execFile(exe, [abs, '-check'], { cwd: ctx.workspaceRoot, timeout: 60_000, windowsHide: true, env: scrubbedEnv(process.env), maxBuffer: 1 << 22 }, (err, stdout, stderr) => {
      const lines = `${stdout}\n${stderr}`.split(/\r?\n/).filter((l) => l.trim() !== '')
      resolve({ ran: true, ok: !err, lines: lines.length ? lines : [err ? errorMessage(err) : ''] })
    })
  })
}

export interface TankSave {
  path: string
  form: TankForm
  /** The hash the form was read at; null with `create`. */
  baseHash: string | null
  create: boolean
}

/** Write the form into its case, or into a new one, and check what was written. */
export async function saveTank(input: TankSave, ctx: ToolContext): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input.path, { mustExist: !input.create })
  if (!r.ok) return r.result
  const { rel, abs, exists } = r.path
  if (!/\.jsonc$/i.test(rel) || /\.(cht|dc)\.jsonc$/i.test(rel)) return fail('INVALID', 'a tank is saved as a .jsonc file')
  if (input.create && exists) return fail('EXISTS', `${rel} exists already`)
  const wrong = tankNotes(input.form).filter((n) => n.level === 'error')
  if (wrong.length) return fail('INVALID', wrong.map((n) => n.en).join(' '))

  let before = ''
  let after: string
  let edits: TankEdit[] = []
  if (input.create) {
    const schema = path.relative(path.dirname(abs), path.join(ctx.workspaceRoot, 'docs', 'schema', 'case-1.json')).split(path.sep).join('/')
    after = newTankCase(input.form, schema)
  } else {
    before = await fsp.readFile(abs, 'utf8')
    if (input.baseHash !== null && sha1(before) !== input.baseHash) return fail('CONFLICT', `${rel} was changed since the form was opened: open it again`)
    try {
      edits = tankEdits(parseJsonc(before).json, input.form)
    } catch (err) {
      return fail('INVALID', `the form cannot edit ${rel}: ${errorMessage(err)}`)
    }
    after = applyTankEdits(before, edits)
  }
  if (after !== before) {
    await writeWorkspaceFile(ctx.workspaceRoot, { path: rel, content: after, baseHash: input.create ? null : sha1(before) })
    ctx.hub.broadcast({ t: 'fs.changed', paths: [rel] })
  }
  const report = await validateCaseText(after, rel, ctx.workspaceRoot)
  broadcastProblems(ctx, rel, report.problems)
  const out: TankSaveReply = { ...reply(rel, after, ctx), created: input.create, edited: edits.map(pointer), schemaErrors: report.errors, check: await checkTank(abs, ctx) }
  return okResult(out, { diff: { path: rel, before, after, applied: true } })
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

const SAID = /evaporated|surface|liquid volume|liquid left|note:|NOT applied|^\s*warning/i

/** The newest run that wrote into `dir`. */
function runOf(dir: string, ctx: ToolContext): RunInfo | null {
  return ctx.runs.list().filter((r) => r.outputRoot === dir).sort((a, b) => (a.startedAt < b.startedAt ? 1 : -1))[0] ?? null
}

async function result(kind: TankResultKind, dir: string, ctx: ToolContext, opts: { endTime: number | null; rho: number | null; caseTime: number; run: RunInfo | null }): Promise<TankResult | null> {
  const file = path.join(ctx.workspaceRoot, dir, 'tankHistory.csv')
  const text = await fsp.readFile(file, 'utf8').catch(() => null)
  if (text === null) return null
  const whole = parseTankHistory(text)
  if (!whole.rows.length) return null
  const { run } = opts
  const reached = whole.rows.at(-1)![0] ?? 0
  const endTime = run?.endTime ?? opts.endTime
  const live = run !== null && (run.status === 'running' || run.status === 'queued')
  const log = run ? ctx.runs.log(run.id, 1, 5000, SAID).lines.map((l) => l.text) : []
  const words = tankRunWords(log)
  const breaking = whole.columns.indexOf('breakingLoss')
  const volume = whole.rows[0][whole.columns.indexOf('liquidVolume')]
  const names = await fsp.readdir(path.join(ctx.workspaceRoot, dir)).catch(() => [] as string[])
  return {
    kind, dir, source: `${dir}/tankHistory.csv`, history: thinTankHistory(whole, TANK_PLOT_ROWS), reached, endTime,
    state: live ? 'running' : endTime !== null && reached < endTime * (1 - 1e-6) ? 'stopped' : 'whole',
    runId: run?.id ?? null, stale: opts.caseTime > (run ? Date.parse(run.startedAt) : (await fsp.stat(file)).mtimeMs), said: words.said,
    broke: words.broke ?? (kind === 'fast' && breaking >= 0 ? whole.rows.some((v) => (v[breaking] ?? 0) > 0) : null),
    liquidMass: opts.rho !== null && volume != null ? volume * opts.rho : null,
    viewer: names.some((n) => n.endsWith('.pvd')) ? `${dir}/${names.find((n) => n.endsWith('.pvd'))}` : names.some((n) => /^\d/.test(n)) ? dir : null,
  }
}

const PlateSchema = z
  .object({
    normal: z.enum(['x', 'y', 'z']),
    at: z.number(),
    min: Vec3Schema.optional(),
    max: Vec3Schema.optional(),
    holes: z.array(z.union([z.object({ centre: Vec3Schema, radius: z.number() }), z.object({ min: Vec3Schema, max: Vec3Schema })])).default([]),
  })
  .transform((p): TankPlate => ({ axis: p.normal, position: p.at, min: p.min ?? null, max: p.max ?? null, holes: p.holes }))

/** The baffles of vof.tank; one that does not read as the solver's own is left out. */
const platesOf = (raw: unknown): TankPlate[] => (Array.isArray(raw) ? raw.flatMap((p) => PlateSchema.safeParse(p).data ?? []) : [])

/** The results beside a case: of the fast program, of the accurate one, and the report that compares the two. */
export async function tankResults(input: string, ctx: ToolContext): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input, { mustExist: true })
  if (!r.ok) return r.result
  if (!isJsonCase(r.path.rel)) return fail('NOT_A_CASE', `${r.path.rel} is not a .jsonc case`)
  const caseTime = (await fsp.stat(r.path.abs)).mtimeMs
  const json = parseJsonc(await fsp.readFile(r.path.abs, 'utf8')).json as { run?: { endTime?: unknown }; vof?: { phases?: Array<{ rho?: unknown; name?: unknown }>; tank?: { baffles?: unknown } } } | null
  const read = readTankForm(json)
  const stated = json?.vof?.phases?.[0]?.rho
  const named = json?.vof?.phases?.[0]?.name
  const liquid = typeof named === 'string' ? named : null
  const rho = typeof stated === 'number' ? stated : null
  const endTime = typeof json?.run?.endTime === 'number' ? json.run.endTime : null
  const stem = r.path.rel.replace(/\.jsonc$/i, '')
  const own = async (kind: TankResultKind, dir: string) => result(kind, dir, ctx, { endTime, rho, caseTime, run: runOf(dir, ctx) })
  const results = (await Promise.all([own('fast', `${stem}_ultrafast`), own('accurate', `${stem}_jsonc`)])).filter((x) => x !== null)

  const dir = `${stem}_verify`
  const source = `${dir}/verify.md`
  const markdown = await fsp.readFile(path.join(ctx.workspaceRoot, source), 'utf8').catch(() => null)
  let verify: TankVerify | null = null
  if (markdown !== null) {
    const run = runOf(dir, ctx)
    const at = { endTime: null, rho, caseTime, run: null }
    // An earlier comparison of the other kind may have left its folder: the report names its own two tables.
    const second = markdown.includes('fine/tankHistory.csv') ? result('fast', `${dir}/fine`, ctx, at) : result('accurate', `${dir}/accurate/case_jsonc`, ctx, at)
    const runs = (await Promise.all([result('fast', `${dir}/fast`, ctx, at), second])).filter((x) => x !== null)
    verify = { dir, source, markdown, verdict: markdown.split('\n').find((l) => /^\*\*(결론|Outcome)/.test(l)) ?? '', stale: caseTime > (run ? Date.parse(run.startedAt) : (await fsp.stat(path.join(ctx.workspaceRoot, source))).mtimeMs), runs }
  }
  return okResult({ path: r.path.rel, axes: read.ok ? read.frame.axes : [0, 1, 2], flat: read.ok && read.frame.flat, liquid, shaped: typeof json?.vof?.tank === 'object' && json.vof.tank !== null, plates: platesOf(json?.vof?.tank?.baffles), results, verify } satisfies TankResultsReply)
}

// ---------------------------------------------------------------------------
// The agent's tools
// ---------------------------------------------------------------------------

const ReadSchema = z.object({ path: z.string().describe('Workspace-relative .jsonc case with a vof block') })

export const tankRead: ToolDef<typeof ReadSchema> = {
  name: 'tank_read',
  description:
    "Read a sloshing tank (a .jsonc case with a vof block) in plain terms: shape and sizes, liquid level, fluids, motion, evaporation, walls, cells. Also computed: volume and mass of the liquid, percent full, the liquid's own first period along and across the ship, estimated run times, and notes (a motion within 20 % of the own period, walls the two programs read differently, what the accurate program cannot run). Lengths are along the ship, across it and up, from the middle of the tank's floor. A case the form cannot show comes back with form null and the reason: use case_read and case_edit there.",
  schema: ReadSchema,
  run: (input, ctx) => readTank(input.path, ctx),
}

const n = z.number().nullable()
const SetSchema = z.object({
  path: z.string().describe('Workspace-relative .jsonc file, e.g. cases/myTank.jsonc'),
  create: z.boolean().describe('true: make a new tank there; false: change the tank in the file, which keeps its comments'),
  fluid: z.enum(['LN2', 'LH2', 'LCO2', 'water']).nullable().describe("Liquid and its gas with the numbers of the repository's tests"),
  shape: z.enum(['box', 'cylinder', 'sphere']).nullable(),
  flat: z.boolean().nullable().describe('New tank only: true = a 2-D slice across the ship (seconds instead of minutes)'),
  size_m: z.tuple([z.number(), z.number(), z.number()]).nullable().describe('Box: [length along the ship, width, height] inside'),
  cylinderAxis: z.enum(['along', 'across', 'up']).nullable().describe('along or across: lying; up: standing'),
  radius_m: n, length_m: n.describe('Cylinder: straight part without the heads'), headDepth_m: n.describe('0 flat, the radius = half a sphere'),
  baffles: TankFormSchema.shape.baffles.nullable().describe('All the plates (replaces those there); [] = none'),
  top: z.enum(['closed', 'open']).nullable().describe('open lets the vapour out; ofgpu-vof refuses evaporation in a closed tank, ofgpu-ultrafast takes both'),
  fillPercent: n.describe("Liquid, percent of the tank's volume"), level_m: n.describe('or its height above the lowest point'),
  cellSize_m: n.describe('Side of a cell; 40 to 80 cells across the tank are a fair start'),
  evaporation: z.boolean().nullable(),
  liquidT_K: n, gasT_K: n,
  wall: z.enum(['insulated', 'temperature', 'flux']).nullable(), wallValue: n.describe('K, or W/m2 into the tank'),
  motion: z.array(z.object({ move: z.enum(['surge', 'sway', 'heave', 'roll', 'pitch', 'yaw']), amplitude: z.number().describe('To either side; m, or degrees for roll, pitch, yaw'), period_s: z.number(), phase_deg: z.number() })).nullable().describe('All the motion (replaces what is there); [] = the tank stands still'),
  ramp_s: n.describe('The motion grows from rest over this time; one period is usual'),
  pivotHeight_m: n.describe("Height of the turning point above the tank's floor; below it is negative"),
  endTime_s: n,
})

/** The form with what the agent stated; null leaves a thing as it is. */
export function changeTank(form: TankForm, c: Partial<z.infer<typeof SetSchema>>): TankForm {
  let f = form
  if (c.fluid) f = withTankFluid(f, c.fluid)
  const shape = { ...(c.shape && { shape: c.shape }), ...(c.size_m && { size: c.size_m }), ...(c.cylinderAxis && { axis: c.cylinderAxis }), ...(c.radius_m && { radius: c.radius_m }), ...(c.length_m && { length: c.length_m }), ...(c.headDepth_m != null && { headDepth: c.headDepth_m }), ...(c.flat != null && { flat: c.flat }) }
  if (Object.keys(shape).length) f = withTankShape(f, shape)
  if (c.cellSize_m) f = { ...f, cells: tankCellsFor(f, c.cellSize_m) }
  if (c.baffles) f = { ...f, baffles: c.baffles }
  if (c.top) f = { ...f, top: c.top }
  if (c.fillPercent != null) f = { ...f, level: tankLevelAt(f, c.fillPercent / 100) }
  if (c.level_m != null) f = { ...f, level: c.level_m }
  if (c.evaporation != null && c.evaporation !== (f.evaporation !== null)) f = withTankEvaporation(f, c.evaporation)
  if (f.evaporation && c.liquidT_K) f = { ...f, evaporation: { ...f.evaporation!, liquidT: c.liquidT_K } }
  if (f.evaporation && c.gasT_K) f = { ...f, evaporation: { ...f.evaporation!, gasT: c.gasT_K } }
  if (c.wall) f = { ...f, wall: c.wall === 'insulated' ? { kind: 'insulated' } : c.wall === 'temperature' ? { kind: 'temperature', T: c.wallValue ?? f.evaporation?.boilingT ?? 293.15 } : { kind: 'flux', q: c.wallValue ?? 0 } }
  if (c.motion) {
    const moves: NonNullable<TankForm['motion']>['moves'] = { surge: [], sway: [], heave: [], roll: [], pitch: [], yaw: [] }
    for (const m of c.motion) moves[m.move].push({ amplitude: m.amplitude, period: m.period_s, phase: m.phase_deg })
    f = { ...f, motion: c.motion.length ? { pivot: f.motion?.pivot ?? [0, 0, 0], ramp: f.motion?.table ? 0 : (f.motion?.ramp ?? 0), table: null, moves } : null }
  }
  if (f.motion && c.ramp_s != null) f = { ...f, motion: { ...f.motion!, ramp: c.ramp_s } }
  if (f.motion && c.pivotHeight_m != null) f = { ...f, motion: { ...f.motion!, pivot: [f.motion!.pivot[0], f.motion!.pivot[1], c.pivotHeight_m] } }
  if (c.endTime_s) f = { ...f, endTime: c.endTime_s }
  return f
}

export const tankSet: ToolDef<typeof SetSchema> = {
  name: 'tank_set',
  description:
    'Make a sloshing tank or change one, in plain terms instead of JSON: fluid (liquid nitrogen, hydrogen, carbon dioxide, water), shape and size, percent full, motion (roll, pitch, sway, surge, heave by amplitude and period), evaporation, walls, cell size, end time. null leaves a thing as it is (a new tank starts as 2 x 1 x 1 m, half full of liquid nitrogen, rolling 3 degrees every 2 s, evaporation on). The file keeps its comments and unknown keys, is checked by the schema and by ofgpu-ultrafast -check, and the answer has the form as written with its notes: pass the warnings on. Then run it: run_start ofgpu-ultrafast (fast, seconds), ofgpu-vof (accurate, minutes to hours; not for round tanks or baffles) or ofgpu-ultrafast-verify with -with ofgpu-vof (-fine for round tanks and baffles).',
  schema: SetSchema,
  async run(input, ctx) {
    let form = newTankForm()
    let baseHash: string | null = null
    if (!input.create) {
      const r = await readTank(input.path, ctx)
      if (!r.ok) return r
      const had = r.data as TankCaseReply
      if (!had.form) return fail('INVALID', `the tank form cannot show ${had.path}: ${had.reason}; use case_edit`)
      if (input.flat !== null && input.flat !== had.form.flat) return fail('INVALID', 'a slice and a whole tank are two files: make a new one')
      form = had.form
      baseHash = had.hash
    } else form = { ...form, name: path.basename(input.path).replace(/\.jsonc$/i, '') || 'tank' }
    return saveTank({ path: input.path, form: changeTank(form, input), baseHash, create: input.create }, ctx)
  },
}

/** What a table says, for a reader without a plot: every number is a cell of the table or one step of arithmetic from two of them. */
function digest(r: TankResult): Record<string, unknown> {
  const col = (name: string) => {
    const i = r.history.columns.indexOf(name)
    return i < 0 ? null : r.history.rows.map((v) => v[i])
  }
  const span = (name: string) => {
    const v = col(name)?.filter((x) => x !== null)
    return v?.length ? { first: v[0], min: Math.min(...v), max: Math.max(...v), last: v.at(-1) } : null
  }
  const mass = col('evaporatedMass')?.at(-1) ?? null
  return {
    program: r.kind === 'fast' ? 'ofgpu-ultrafast' : 'ofgpu-vof', source: r.source, state: r.state, reachedTime_s: r.reached, endTime_s: r.endTime, rows: r.history.total, caseChangedSince: r.stale,
    centroid_m: { cx: span('cx'), cy: span('cy'), cz: span('cz') }, interfaceArea_m2: span('interfaceArea'),
    evaporatedMass_kg: mass, meanEvaporation_kg_per_h: mass !== null && r.reached > 0 ? Number(((mass / r.reached) * 3600).toPrecision(6)) : null,
    surfaceBroke: r.broke, programSaid: r.said, runId: r.runId, viewer: r.viewer,
  }
}

const WARN_BOR = 'evaporation figures hold for this motion and this time only and must not be given as the boil-off rate of a ship'

export const tankResultsTool: ToolDef<typeof ReadSchema> = {
  name: 'tank_results',
  description:
    "What the runs of a sloshing tank gave: for the fast and the accurate program the path of the liquid's centre of mass, the surface area, the evaporated mass and its mean rate, whether the run came to its end, whether the surface broke, and the program's own remarks; and the verdict and text of verify.md when the two were compared. Each number names its file. Explain with these numbers and pass on programSaid, state, caseChangedSince and the caution.",
  schema: ReadSchema,
  async run(input, ctx) {
    const r = await tankResults(input.path, ctx)
    if (!r.ok) return r
    const d = r.data as TankResultsReply
    if (!d.results.length && !d.verify) return fail('NOT_FOUND', `no results of ${d.path} yet: run it with run_start (ofgpu-ultrafast first)`)
    const broke = [...d.results, ...(d.verify?.runs ?? [])].some((x) => x.broke)
    return okResult({
      path: d.path, runs: d.results.map(digest),
      verify: d.verify && { source: d.verify.source, verdict: d.verify.verdict, caseChangedSince: d.verify.stale, report: d.verify.markdown.slice(0, 12_000) },
      caution: `${WARN_BOR}.${broke ? ' The surface broke in the fast run: ofgpu-vof has no law for a breaking surface and its evaporated mass there depends on the cells; that of ofgpu-ultrafast is within about a factor of two.' : ''}`,
    })
  },
}
