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
  DEFAULT_RUN_PRECISION, type RunPrecision, barOf, tankHitTime, tankOwnPeriods, tankSureTime, isJsonCase, isTankNamed, newTankCase, newTankForm, parseTankHistory, readTankForm, tankCellsFor, tankEdits, tankBoilingBar, tankColumnPlaces, tankExtent, tankForceBalance, tankPlaceHasHeight, tankPointOn, tankWallPlaces, TankFormSchema, tankFluidOf, tankLevelAt, tankBoilOff, tankBoilOffCaveat, tankGasStart, tankNotes, tankRunWords, tankSummary, thinTankHistory,
  paOf, TANK_ALIAS, TANK_CRYOGENS, TANK_START_PRESSURE, tankWallHeat, tankWords, Vec3Schema, withTankSea, WALL_U_START, withBoilingDefault, withTankBoiling, withTankClosed, withTankEvaporation, withTankFluid, withTankSaturated, withTankShape, withTankWall, withWallOwn, type RunInfo, type TankStill, type TankCryogen, type TankFluidReply, type TankSaturated, type TankWords, type TankCaseReply, type TankCheck, type TankEdit, type TankForm, type TankHistory, type TankHitRule, type TankImpact, type TankWallPlace, type TankPlate, type TankResult, type TankResultKind, type TankResultsReply, type TankSaveReply, type TankVerify,
  NEAR_BREAKING, tankBegunComment, tankBegunFrom, tankGentleWords, tankGentlyShaken, tankMixed, tankMixingBar, tankMixingWithheld, tankMixingWords, TANK_MIXING_WITHHELD, TANK_WAYS_NO_BOUNDS, withTankMixing, type TankWays, tankMade, tankNumerics, tankSpeeds, TANK_OLDER, type TankExampleId, TANK_EXAMPLE_IDS, TANK_EXAMPLE_IS, tankExample, TANK_MG, tankTakesMg, vofLacks, vofTakesGraph, withTankPreconditioner, withTankPressure,
} from '@cfd/shared'
import { applyEdits, modify } from 'jsonc-parser'
import { z } from 'zod'
import { scrubbedEnv } from '../env.js'
import { parseJsonc } from '../formats/casejsonc.js'
import { accurateOutput } from '../formats/tankCopy.js'
import { readLoads, readPressures } from '../formats/tankTables.js'
import { findBinary } from '../runs/dispatch.js'
import { vofKnows } from '../runs/vofNames.js'
import { writeWorkspaceFile } from '../workspace/fs.js'
import { broadcastProblems, compactArrays, validateCaseText } from './case.js'
import { errorMessage, fail, okResult, type ToolContext, type ToolDef, type ToolResult } from './context.js'
import { getRunDraft } from './guiRun.js'
import { resolveTool } from './paths.js'
import { tankOwn } from './tankOwn.js'
import { chosenShip } from './tankSea.js'
import { startTankStill, startTankTwin, tankStill, tankWays } from './tankStill.js'
import { caseFluid, tankFluidAt, tankFluidRanges, withFluidLine } from './tankFluid.js'
import { numericsOf, presentNumerics } from './tankProgram.js'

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

/** The build of ofgpu-vof that a run from here takes: what the session's run settings say, else the default. The tank tab sends it back with its run. */
const accuratePrecision = (ctx: ToolContext): RunPrecision => getRunDraft(ctx.sessionId).precision ?? DEFAULT_RUN_PRECISION
const accurateProgram = (ctx: ToolContext) => findBinary(ctx.config, 'ofgpu-vof', accuratePrecision(ctx))

function built(ctx: ToolContext): { fast: boolean; accurate: boolean; accuratePrecision: RunPrecision } {
  return { fast: findBinary(ctx.config, 'ofgpu-ultrafast', 'single') !== null, accurate: accurateProgram(ctx) !== null, accuratePrecision: accuratePrecision(ctx) }
}

export const fastProgram = (ctx: ToolContext) => findBinary(ctx.config, 'ofgpu-ultrafast', 'single')
const NO_TABLE: TankWords = {
  en: 'the case names its fluid (vof.fluid); its numbers come from ofgpu-ultrafast, which is not built on this machine, or is older than its command "fluid"',
  ko: '이 케이스는 유체를 이름으로 적었습니다(vof.fluid). 그 값은 ofgpu-ultrafast가 알려 주는데, 이 컴퓨터에 그 프로그램이 없거나 이 기능이 없는 옛 판입니다',
}

/** The case as the form reads it, with the numbers of a fluid it names; `fluidless` words say why those are missing. */
export async function readCase(text: string, ctx: ToolContext) {
  const { json, errors } = parseJsonc(text)
  if (errors.length) return { json, table: null, read: { ok: false as const, reason: `the file is not JSON: line ${errors[0].line}, ${errors[0].message}` }, words: null }
  const { table, fault } = await caseFluid(text, json, fastProgram(ctx))
  const words = !isTankNamed(json) || table ? null : fault ? { en: `${fault.pointer.slice(1).replace('/', '.')}: ${fault.words.en}`, ko: `${fault.pointer.slice(1).replace('/', '.')}: ${fault.words.ko}` } : NO_TABLE
  return { json, table, read: words ? { ok: false as const, reason: words.en } : readTankForm(json, table), words }
}

/** `plates`: wait for the own periods with the plates, a second at most; the page asks for them by itself. */
async function reply(rel: string, text: string, ctx: ToolContext, plates: boolean): Promise<TankCaseReply> {
  const { json, read, words } = await readCase(text, ctx)
  const own = plates && read.ok ? await tankOwn(read.form, fastProgram(ctx)) : null
  const knows = ctx.config.demo ? { names: true, graph: true, gas: true } : await vofKnows(accurateProgram(ctx))
  const [accurateNames, accurateGas] = [knows.names !== false, knows.gas !== false]
  const single = accuratePrecision(ctx) === 'single'
  const accurateGraph = knows.graph === true && !single && vofTakesGraph(json)
  const speeds = read.ok ? tankSpeeds(read.form, ctx.runs.speeds(), accurateGraph) : []
  return { path: rel, hash: sha1(text), form: read.ok ? read.form : null, reason: read.ok ? null : read.reason, reasonKo: words?.ko ?? null, notes: read.ok ? tankNotes(read.form, speeds, own, { names: accurateNames, gas: accurateGas, single }) : [], summary: read.ok ? tankSummary(read.form, speeds, own, accurateGas) : null, begunFrom: tankBegunFrom(text), ...built(ctx), accurateNames, accurateGas, accurateLacks: vofLacks(json), accurateGraph }
}

export async function readTank(input: string, ctx: ToolContext, plates = false): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input, { mustExist: true })
  if (!r.ok) return r.result
  if (!isJsonCase(r.path.rel)) return fail('NOT_A_CASE', `${r.path.rel} is not a .jsonc case`)
  return okResult(await reply(r.path.rel, await fsp.readFile(r.path.abs, 'utf8'), ctx, plates))
}

/** The fluids of the table with their pressures, or one of them at a pressure. */
export async function tankFluidReply(name: string | null, pressure: number | null, ctx: ToolContext): Promise<TankFluidReply> {
  const ranges = await tankFluidRanges(fastProgram(ctx))
  const at = name === null || pressure === null ? null : await tankFluidAt(fastProgram(ctx), name, pressure)
  return { ranges, table: at && 'table' in at ? at.table : null, words: at && 'words' in at ? at.words : null }
}

/** `ofgpu-ultrafast <case> -check`: it reads the file and says what it read; no GPU is used. */
export const checkTank = (abs: string, ctx: ToolContext): Promise<TankCheck> => askFastProgram([abs, '-check'], ctx)

/** A short call of the fast program that uses no GPU, and what it printed. */
export function askFastProgram(args: string[], ctx: ToolContext): Promise<TankCheck> {
  return runFastProgram(fastProgram(ctx), args, ctx.workspaceRoot)
}

/** As askFastProgram, for the case checks, which know the program and no configuration. */
export function runFastProgram(exe: string | null, args: string[], cwd: string): Promise<TankCheck> {
  if (!exe) return Promise.resolve({ ran: false, ok: false, lines: ['ofgpu-ultrafast is not built on this machine, so the file was checked against the schema alone'] })
  return new Promise((resolve) => {
    execFile(exe, args, { cwd, timeout: 60_000, windowsHide: true, env: scrubbedEnv(process.env), maxBuffer: 1 << 22 }, (err, stdout, stderr) => {
      const lines = `${stdout}\n${stderr}`.split(/\r?\n/).filter((l) => l.trim() !== '')
      resolve({ ran: true, ok: !err, lines: lines.length ? lines : [err ? errorMessage(err) : ''] })
    })
  })
}

/** A place in the file that holds a number of the fluid. */
const TABLE_EDIT = /^\/vof(\/(phases|sigma|fluid|pressure|gasSpace|buoyancy|phaseChange\/(TSat|latentHeat)).*)?$/

export interface TankSave {
  path: string
  form: TankForm
  /** The hash the form was read at; null with `create`. */
  baseHash: string | null
  create: boolean
  /** With `create`: the example the form began as, kept in a comment. */
  example?: TankExampleId | null
  /** Answer with the own periods with the plates counted, which takes up to a second more. */
  plates?: boolean
}

/** ultrafast-mode/src/history.rs NEAR. */
const NEAR = 0.5

/** Write the form into its case, or into a new one, and check what was written. */
export async function saveTank(input: TankSave, ctx: ToolContext): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input.path, { mustExist: !input.create })
  if (!r.ok) return r.result
  const { rel, abs, exists } = r.path
  if (!/\.jsonc$/i.test(rel) || /\.(cht|dc)\.jsonc$/i.test(rel)) return fail('INVALID', 'a tank is saved as a .jsonc file')
  if (input.create && exists) return fail('EXISTS', `${rel} exists already`)
  const ship = await chosenShip(path.dirname(abs), input.form.motion?.sea?.rao ?? null)
  const wrong = tankNotes(input.form).filter((n) => n.level === 'error')
  if (wrong.length) return fail('INVALID', wrong.map((n) => n.en).join(' '))
  if (ship?.fault) return fail('INVALID', `${ctx.settings.locale === 'ko' ? '배의 응답 파일' : "The ship's response"} ${ship.name}: ${tankWords(ship.fault, ctx.settings.locale)}`)

  let before = ''
  let after: string
  let edits: TankEdit[] = []
  // The numbers beside a fluid's name are the program's, not the caller's.
  const claimed = input.form.fluid
  const at = claimed && (await tankFluidAt(fastProgram(ctx), claimed.name, claimed.pressure))
  if (at && 'words' in at) return fail('INVALID', tankWords(at.words, ctx.settings.locale))
  const form: TankForm = claimed && at ? { ...input.form, fluid: { ...at.table, named: claimed.named } } : input.form
  const line = form.fluid && !form.fluid.named && tankFluidOf(form) === form.fluid.name ? form.fluid : null
  if (input.create) {
    const schema = path.relative(path.dirname(abs), path.join(ctx.workspaceRoot, 'docs', 'schema', 'case-1.json')).split(path.sep).join('/')
    after = newTankCase(form, schema)
    if (!isTankNamed(parseJsonc(after).json)) after = withFluidLine(after, line)
    // Before the first line that is no comment.
    if (input.example) after = after.replace(/^\{/m, () => `${tankBegunComment(input.example!)}{`)
  } else {
    before = await fsp.readFile(abs, 'utf8')
    if (input.baseHash !== null && sha1(before) !== input.baseHash) return fail('CONFLICT', `${rel} was changed since the form was opened: open it again`)
    const had = await readCase(before, ctx)
    if (!had.read.ok) return fail('INVALID', `the form cannot edit ${rel}: ${had.read.reason}`)
    edits = tankEdits(had.json, form, had.table)
    after = applyTankEdits(before, edits)
    // The line goes with the numbers: written with a fluid's, taken away with one, and left alone where nothing of the fluid changed.
    if (line || had.read.form.fluid || edits.some((e) => TABLE_EDIT.test(pointer(e)))) after = withFluidLine(after, isTankNamed(parseJsonc(after).json) ? null : line)
  }
  if (after !== before) {
    await writeWorkspaceFile(ctx.workspaceRoot, { path: rel, content: after, baseHash: input.create ? null : sha1(before) })
    ctx.hub.broadcast({ t: 'fs.changed', paths: [rel] })
  }
  const report = await validateCaseText(after, rel, ctx.workspaceRoot)
  broadcastProblems(ctx, rel, report.problems)
  const out: TankSaveReply = { ...(await reply(rel, after, ctx, input.plates === true)), created: input.create, edited: edits.map(pointer), schemaErrors: report.errors, check: await checkTank(abs, ctx) }
  return okResult(out, { diff: { path: rel, before, after, applied: true } })
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

const SAID = /^\s*loads: |forceBalance:|evaporated|surface|liquid volume|liquid left|boil-off:|vent:|mixing of its layer|waves mixed|note:|NOT applied|^\s*warning/i

/** The newest run that wrote into `dir`. */
function runOf(dir: string, ctx: ToolContext): RunInfo | null {
  return ctx.runs.list().filter((r) => r.outputRoot === dir).sort((a, b) => (a.startedAt < b.startedAt ? 1 : -1))[0] ?? null
}

/** Tables read last: a finished run's is asked for again and again, and one of a hundred thousand rows takes a while to read. */
const histories = new Map<string, { stamp: string; table: TankHistory }>()
async function historyOf(file: string): Promise<TankHistory | null> {
  const s = await fsp.stat(file).catch(() => null)
  if (!s) return null
  const stamp = `${s.size} ${s.mtimeMs}`
  const old = histories.get(file)
  if (old?.stamp === stamp) return old.table
  const table = parseTankHistory(await fsp.readFile(file, 'utf8'))
  histories.delete(file)
  histories.set(file, { stamp, table })
  if (histories.size > 8) histories.delete(histories.keys().next().value!)
  return table
}

async function result(kind: TankResultKind, dir: string, ctx: ToolContext, opts: { endTime: number | null; rho: number | null; caseTime: number; run: RunInfo | null; now: number | null; period: number | null; short: number | null; sure: number | null; places: ReturnType<typeof tankColumnPlaces> }): Promise<TankResult | null> {
  const file = path.join(ctx.workspaceRoot, dir, 'tankHistory.csv')
  const whole = await historyOf(file)
  if (!whole?.rows.length) return null
  const { run } = opts
  const reached = whole.rows.at(-1)![0] ?? 0
  const endTime = run?.endTime ?? opts.endTime
  const live = run !== null && (run.status === 'running' || run.status === 'queued')
  const log = run ? ctx.runs.log(run.id, 1, 5000, SAID).lines.map((l) => l.text) : []
  const words = tankRunWords(log)
  const breaking = whole.columns.indexOf('breakingLoss')
  const ratio = whole.columns.indexOf('breakingRatio')
  const volume = whole.rows[0][whole.columns.indexOf('liquidVolume')]
  const names = await fsp.readdir(path.join(ctx.workspaceRoot, dir)).catch(() => [] as string[])
  // Both programs count the heat a breaking surface let through under this name.
  const broke = words.broke ?? (breaking >= 0 ? whole.rows.some((v) => (v[breaking] ?? 0) > 0) : null)
  const liquidMass = opts.rho !== null && volume != null ? volume * opts.rho : null
  return {
    kind, dir, source: `${dir}/tankHistory.csv`, history: thinTankHistory(whole, TANK_PLOT_ROWS), reached, endTime,
    state: live ? 'running' : endTime !== null && reached < endTime * (1 - 1e-6) ? 'stopped' : 'whole',
    runId: run?.id ?? null, stale: opts.caseTime > (run ? Date.parse(run.startedAt) : (await fsp.stat(file)).mtimeMs), said: words.said,
    made: kind === 'fast' ? tankMade(await numericsOf(path.dirname(file), run ? Date.parse(run.beganAt ?? run.startedAt) : null), opts.now) : null, broke, nearBreaking: broke === false && ratio >= 0 && whole.rows.some((v) => (v[ratio] ?? 0) > NEAR), gentle: tankGentlyShaken(whole), mixing: kind === 'fast' ? tankMixed(whole) : null, liquidMass, ...(await loadsOf(dir, ctx, { whole, breaking, live, since: run ? Date.parse(run.startedAt) : null, log, period: opts.period, short: opts.short, sure: opts.sure, places: opts.places })), walls: tankWallHeat(whole), boilOff: tankBoilOff({ history: whole, reached, liquidMass, broke }),
    viewer: names.some((n) => n.endsWith('.pvd')) ? `${dir}/${names.find((n) => n.endsWith('.pvd'))}` : names.some((n) => /^\d/.test(n)) ? dir : null,
  }
}

/** What the run wrote of the forces and pressures; a table that an earlier run left there is not this one's. */
async function loadsOf(dir: string, ctx: ToolContext, q: { whole: TankHistory; breaking: number; live: boolean; since: number | null; log: string[]; period: number | null; short: number | null; sure: number | null; places: ReturnType<typeof tankColumnPlaces> }): Promise<Pick<TankResult, 'loads' | 'pressures'>> {
  const folder = path.join(ctx.workspaceRoot, dir)
  const time = (name: string) => fsp.stat(path.join(folder, name)).then((s) => s.mtimeMs, () => null)
  const history = (await time('tankHistory.csv')) ?? 0
  const own = async (name: string) => {
    const at = await time(name)
    // The files of a run end together; while it goes on each is written as its own lines fill.
    return at !== null && (q.live ? q.since === null || at >= q.since - 2000 : history - at < 2000)
  }
  const [forces, points] = await Promise.all([own('tankLoads.csv'), own('tankPressures.csv')])
  const [a, b] = await Promise.all([forces ? readLoads(path.join(folder, 'tankLoads.csv')) : null, points ? readPressures(path.join(folder, 'tankPressures.csv')) : null])
  const said = tankForceBalance(q.log)
  const table = said || !a ? null : a.balance(q.period)
  // Rows in which the breaking of the surface took energy from the liquid.
  const times = q.breaking < 0 ? [] : q.whole.rows.filter((r) => (r[q.breaking] ?? 0) > 0).map((r) => r[0] ?? 0)
  // The row of the history that is nearest to a time.
  const near = (at: number) => q.breaking >= 0 && (q.whole.rows.reduce((m, r) => (Math.abs((r[0] ?? 0) - at) < Math.abs((m[0] ?? 0) - at) ? r : m), q.whole.rows[0])[q.breaking] ?? 0) > 0
  const rule: TankHitRule = { short: q.short, sure: q.sure, broke: (from, to) => times.some((t) => t >= from && t <= to) || near((from + to) / 2) }
  const hits = a?.hits(rule)
  return {
    loads: a && { source: `${dir}/tankLoads.csv`, ...a.loads, force: { ...a.loads.force, impact: hits!.force }, moment: { ...a.loads.moment, impact: hits!.moment }, balance: said ?? (table && { ...table, window: table.worst === null ? null : q.period, by: 'table' }), walls: a.loads.walls.map((w, i) => ({ ...w, impact: hits!.walls[i], ...(q.places.get(w.name) ?? { place: null, plate: null }) })) },
    pressures: b && { source: `${dir}/tankPressures.csv`, rows: b.rows, points: b.points(rule) },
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
  const text = await fsp.readFile(r.path.abs, 'utf8')
  const { read, json: whole } = await readCase(text, ctx)
  const json = whole as { run?: { endTime?: unknown }; vof?: { phases?: Array<{ rho?: unknown; name?: unknown }>; tank?: { baffles?: unknown } } } | null
  // A case that names its fluid states no density itself.
  const stated = read.ok ? read.form.liquid.rho : json?.vof?.phases?.[0]?.rho
  const named = read.ok ? read.form.liquid.name : json?.vof?.phases?.[0]?.name
  const liquid = typeof named === 'string' ? named : null
  const rho = typeof stated === 'number' ? stated : null
  const endTime = typeof json?.run?.endTime === 'number' ? json.run.endTime : null
  const stem = r.path.rel.replace(/\.jsonc$/i, '')
  const counted = read.ok ? await tankOwn(read.form, fastProgram(ctx)) : null
  const periods = read.ok ? tankOwnPeriods(read.form, counted) : null
  const loads = { period: periods?.longest ?? null, short: read.ok ? tankHitTime(read.form, counted) : null, sure: read.ok ? null : tankSureTime(json), places: tankColumnPlaces(json, read.ok ? read.frame.axes : [0, 1, 2]) }
  const now = await presentNumerics(fastProgram(ctx))
  const own = async (kind: TankResultKind, dir: string) => result(kind, dir, ctx, { endTime, rho, caseTime, run: runOf(dir, ctx), now, ...loads })
  const results = (await Promise.all([own('fast', `${stem}_ultrafast`), own('accurate', await accurateOutput(ctx.workspaceRoot, r.path.rel))])).filter((x) => x !== null)

  const dir = `${stem}_verify`
  const source = `${dir}/verify.md`
  const markdown = await fsp.readFile(path.join(ctx.workspaceRoot, source), 'utf8').catch(() => null)
  let verify: TankVerify | null = null
  if (markdown !== null) {
    const run = runOf(dir, ctx)
    const at = { endTime: null, rho, caseTime, run: null, now, ...loads }
    // An earlier comparison of the other kind may have left its folder: the report names its own two tables.
    const second = markdown.includes('fine/tankHistory.csv') ? result('fast', `${dir}/fine`, ctx, at) : result('accurate', `${dir}/accurate/case_jsonc`, ctx, at)
    const runs = (await Promise.all([result('fast', `${dir}/fast`, ctx, at), second])).filter((x) => x !== null)
    verify = { dir, source, markdown, verdict: markdown.split('\n').find((l) => /^\*\*(결론|Outcome)/.test(l)) ?? '', stale: caseTime > (run ? Date.parse(run.startedAt) : (await fsp.stat(path.join(ctx.workspaceRoot, source))).mtimeMs), made: tankMade(tankNumerics(markdown), now), runs, mixingWithheld: tankMixingWithheld(markdown) }
  }
  const twins = { rel: r.path.rel, json, form: read.ok ? read.form : null, fast: results.find((x) => x.kind === 'fast') ?? null }
  const [still, ways] = [await tankStill(twins, ctx), await tankWays(twins, ctx)]
  return okResult({ path: r.path.rel, axes: read.ok ? read.frame.axes : [0, 1, 2], flat: read.ok && read.frame.flat, liquid, shaped: typeof json?.vof?.tank === 'object' && json.vof.tank !== null, plates: platesOf(json?.vof?.tank?.baffles), ownPeriod: read.ok && read.form.baffles.length && periods?.longest ? (periods.plain.length ? 'plain' : 'counted') : null, results, verify, still, ways } satisfies TankResultsReply)
}

// ---------------------------------------------------------------------------
// The agent's tools
// ---------------------------------------------------------------------------

const ReadSchema = z.object({ path: z.string().describe('Workspace-relative .jsonc case with a vof block') })

export const tankRead: ToolDef<typeof ReadSchema> = {
  name: 'tank_read',
  description:
    "Read a sloshing tank (a .jsonc case with a vof block) in plain terms: shape and sizes, liquid level, fluids, motion, evaporation, walls (also heat from outside, and a heat of their own), cells. Also computed: volume and mass of the liquid, percent full, the liquid's own first period along and across the ship (plates counted by ofgpu-ultrafast where it is built, and `plates` says so; with plates also the longest), estimated run times, for a tank begun from an example what of it was published and what was our choice (begunFrom: the numbers it began with, not those changed since), whether the force on the tank is computed and the pressure points, and notes (a plate without a hole that parts the tank into closed rooms, which the program refuses, a motion within 20 % of the own period, walls the two programs read differently, what the accurate program cannot run, walls whose heat comes out too small because boiling or rising liquid is not in the program), and accurateGraph: whether ofgpu-vof here takes this case with -graph, the same numbers sooner (give run_start the flag then), accurateGas: whether that ofgpu-vof runs a closed tank and buoyancy, and accurateLacks: what the file is without and ofgpu-vof needs. Lengths are along the ship, across it and up, from the middle of the tank's floor. A case the form cannot show comes back with form null and the reason: use case_read and case_edit there.",
  schema: ReadSchema,
  run: (input, ctx) => readTank(input.path, ctx, true),
}

const n = z.number().nullable()
const SetSchema = z.object({
  path: z.string().describe('Workspace-relative .jsonc file, e.g. cases/myTank.jsonc'),
  create: z.boolean().describe('true: make a new tank there; false: change the tank in the file, which keeps its comments'),
  example: z.enum(TANK_EXAMPLE_IDS).nullable().describe("New tank only: begin from a tank like one that exists, and change with the other parameters what the user states. labNitrogen: an upright laboratory cylinder of liquid nitrogen, 0.8 m; shipHydrogen: a ship's lying tank of liquid hydrogen, 1,250 m3; shipCarbonDioxide: a ship's tank of liquid carbon dioxide, 3,750 m3. The answer names which numbers are published, by whom, and which are our choice: tell the user both, and that it is not that ship. null: the plain box"),
  fluid: z.enum([...TANK_CRYOGENS, 'LN2', 'LH2', 'LCO2', 'water']).nullable().describe("Liquid and its vapour, with the numbers of ofgpu-ultrafast's table at the tank's pressure. LN2 = nitrogen, LH2 = parahydrogen (stored liquid hydrogen), LCO2 = carbonDioxide; without pressure_bar at 1.01325 bar, carbon dioxide at 7 bar"),
  pressure_bar: n.describe('ABSOLUTE pressure of the tank, bar (gauge + 1.013): it sets the boiling point and every number of the two phases. Carbon dioxide has no liquid under 5.18 bar'),
  writeNumbers: z.boolean().nullable().describe('true: a case that names its fluid (vof.fluid) gets the numbers instead. Both programs read the name; only an older ofgpu-vof, which run_start then says, needs the numbers'),
  shape: z.enum(['box', 'cylinder', 'sphere']).nullable(),
  flat: z.boolean().nullable().describe('New tank only: true = a 2-D slice across the ship (seconds instead of minutes)'),
  size_m: z.tuple([z.number(), z.number(), z.number()]).nullable().describe('Box: [length along the ship, width, height] inside'),
  cylinderAxis: z.enum(['along', 'across', 'up']).nullable().describe('along or across: lying; up: standing'),
  radius_m: n, length_m: n.describe('Cylinder: straight part without the heads'), headDepth_m: n.describe('0 flat, the radius = half a sphere'),
  baffles: TankFormSchema.shape.baffles.nullable().describe('All the plates (replaces those there); [] = none'),
  top: z.enum(['closed', 'open']).nullable().describe('open lets the vapour out; ofgpu-vof refuses evaporation under a closed top unless closed is true; ofgpu-ultrafast takes both, and holds the pressure unless closed is true'),
  closed: z.boolean().nullable().describe('true: the tank is closed and its gas has a pressure of its own, which rises with the heat that comes in; switches evaporation on and shuts the top. false: the pressure is held (the start). Both programs run it, an ofgpu-vof built before SPEC-LIT 20.21 not (onlyFastSolver of the summary then says closed)'),
  vent_bar: n.describe('Closed tank: the vent lets gas out above this ABSOLUTE pressure, bar, and holds it there; 0 = no vent'),
  buoyancy: z.boolean().nullable().describe('Warm liquid and gas rise; needs evaporation. Both programs have it, as with closed'),
  beta_per_K: n.describe("For buoyancy in a fluid with numbers of its own: how much the liquid expands with heat, 1/K. A fluid by name has it in the table"),
  fillPercent: n.describe("Liquid, percent of the tank's volume"), level_m: n.describe('or its height above the lowest point'),
  cellSize_m: n.describe('Side of a cell; 40 to 80 cells across the tank are a fair start'),
  evaporation: z.boolean().nullable(),
  liquidT_K: n, gasT_K: n,
  wall: z.enum(['insulated', 'temperature', 'flux', 'outside']).nullable().describe('outside: heat from outside through the insulation, by wallU and outsideT_K; ofgpu-ultrafast alone. Needs evaporation, which it switches on'),
  wallValue: n.describe('temperature: K (starts with wallLayer age, right until liquid rises along the wall; tell the user what the notes say). flux: W/m2 into the tank'),
  wallU_W_per_m2K: n.describe('Wall outside: heat transfer coefficient from outside to the inner face = conductivity of the insulation, W/(m K), over its thickness, m. 0.03 W/(m K) and 300 mm give 0.1'),
  outsideT_K: n.describe('Wall outside: the temperature outside'),
  wallHeatCapacity_J_per_m2K: n.describe("The wall's own heat = its density x specific heat x thickness; 0 = none. Not for a wall held at a temperature. ofgpu-ultrafast alone"),
  wallStartT_K: n.describe("The wall's temperature at the start, for a wall with a heat of its own; 0 = that of the fluid beside it"),
  wallLayer: z.enum(['age', 'none']).nullable().describe('The thin layer beside the wall: age = by the time the fluid has been there (ofgpu-ultrafast alone), none = by the cells, too little heat on usual cells'),
  boiling: z.boolean().nullable().describe('Liquid boils at walls that are hot enough (ofgpu-ultrafast alone; needs the fluid by name and a wall that passes heat). null: switched on by itself when this call makes the wall hot enough for it, and the reply says so; else left as it is. The heat may be wrong by a factor of two or three: tell the user'),
  bulkSuperheat_K: n.describe('With boiling: the run does not start with liquid further above its boiling point than this; 0 = the usual 2'),
  waveMixing: z.boolean().nullable().describe("Counts what waves that do not break mix into the warm layer under the surface (vof.phaseChange.mixing; ofgpu-ultrafast alone). The law is from small tanks, untested in a ship's, and gave far too little in the one gentle experiment it was not made from: never switch it on unasked. To tell what it would change use tank_mixing, which computes the tank both ways and leaves the case alone"),
  motion: z.array(z.object({ move: z.enum(['surge', 'sway', 'heave', 'roll', 'pitch', 'yaw']), amplitude: z.number().describe('To either side; m, or degrees for roll, pitch, yaw'), period_s: z.number(), phase_deg: z.number() })).nullable().describe('All the motion (replaces what is there); [] = the tank stands still'),
  sea: z
    .object({
      Hs_m: z.number().describe('Significant wave height'),
      Tp_s: z.number().describe('Peak period'),
      heading_deg: z.number().describe('Where the waves go to, from the bow towards port: 180 = from ahead, 90 = from starboard, 0 = from astern'),
      rao: z.string().describe("The file with this ship's response, from the case's folder. Ask the user for it: never write one, and never take an example's numbers for a ship"),
      seed: z.number().int().nullable().describe('A whole number that draws the phases; null = 1'),
    })
    .nullable()
    .describe('A sea that moves the ship, in place of `motion` (ofgpu-ultrafast alone; ofgpu-ultrafast-verify hands ofgpu-vof the motion). pivotHeight_m is then the height of the point the response speaks of, usually the centre of gravity. State an end time of 100 peak periods or more, or the largest values are not those of the sea'),
  ramp_s: n.describe('The motion grows from rest over this time; one period is usual'),
  pivotHeight_m: n.describe("Height of the turning point above the tank's floor; below it is negative"),
  loads: z.boolean().nullable().describe('The force and the moment of the liquid and gas on the tank, each wall and each plate, at every step (tankLoads.csv; ofgpu-ultrafast alone; costs nothing that shows). A new tank has it'),
  momentsAbout_m: z.tuple([z.number(), z.number(), z.number()]).nullable().describe("With loads: the point the moments are about, [along, across, up] from the middle of the tank's floor; null = as it is, at first where the tank turns, or its middle"),
  pressurePoints: z
    .array(
      z.object({
        name: z.string().describe('Letters, digits and _, no spaces'),
        wall: z.enum(['fore', 'aft', 'port', 'starboard', 'floor', 'top', 'plate']).nullable().describe('The wall it is on; null = at_m says where'),
        plate: z.number().int().nullable().describe('With wall plate: which of baffles, from 1; below zero (-1) = its fore, port or lower side'),
        height_m: z.number().nullable().describe("Above the tank's floor; not for floor and top"),
        at_m: z.tuple([z.number(), z.number(), z.number()]).nullable().describe("Or the place itself, [along, across, up] from the middle of the tank's floor. More than a cell from a wall is refused"),
      }),
    )
    .nullable()
    .describe('Points of the walls whose pressure is written at every step (tankPressures.csv); all of them, 64 at most (replaces those there); [] = none. The largest value where a wave hits grows as the cells shrink: never give it as a design figure'),
  pressureSolver: z.enum(['cartesianMG', 'DIC']).nullable().describe("How ofgpu-vof solves the pressure. null: as it is; a box without plates made here has cartesianMG, the same answer to the case's tolerance in a fraction of the time. A round tank or one with plates takes DIC alone"),
  endTime_s: n,
})

/** The fluid the agent asked for, from the program; without it the round numbers of the three short names. */
async function askedFluid(form: TankForm, c: Pick<z.infer<typeof SetSchema>, 'fluid' | 'pressure_bar'>, ctx: ToolContext): Promise<{ table: TankSaturated | null } | { refused: string }> {
  if (c.fluid === null && c.pressure_bar === null) return { table: null }
  const say = (en: string, ko: string) => ({ refused: tankWords({ en, ko }, ctx.settings.locale) })
  const given = c.fluid ?? tankFluidOf(form)
  if (given === null) return say("pressure_bar needs the fluid's name: this tank has numbers of its own", '이 탱크는 직접 정한 값을 씁니다. 압력을 정하려면 유체 이름도 필요합니다')
  if (given === 'water') return c.pressure_bar === null ? { table: null } : say('water has no pressure to set here', '물에는 압력을 정하지 않습니다')
  const name: TankCryogen = given in TANK_ALIAS ? TANK_ALIAS[given as keyof typeof TANK_ALIAS] : (given as TankCryogen)
  const at = await tankFluidAt(fastProgram(ctx), name, c.pressure_bar === null ? TANK_START_PRESSURE[name] : paOf(c.pressure_bar))
  if (at) return 'table' in at ? at : { refused: tankWords(at.words, ctx.settings.locale) }
  if (c.pressure_bar === null && given in TANK_ALIAS) return { table: null }
  return say(`${name}${c.pressure_bar === null ? '' : ` at ${c.pressure_bar} bar`} needs ofgpu-ultrafast, which is not built on this machine or is older than its command "fluid"; without it there are LN2, LH2, LCO2 and water in round numbers, at no other pressure`, `${name}의 값은 ofgpu-ultrafast가 알려 주는데 이 컴퓨터에 없거나 이 기능이 없는 옛 판입니다. 없이는 LN2, LH2, LCO2, 물의 어림값만 쓸 수 있고 압력은 바꿀 수 없습니다`)
}

/** Where a point the agent named is, or null: it says too little, or a wall this tank has not. */
function placeOf(f: TankForm, p: NonNullable<z.infer<typeof SetSchema>['pressurePoints']>[number]): [number, number, number] | null {
  if (p.at_m) return p.at_m
  if (!p.wall || (p.wall === 'plate' && !p.plate)) return null
  const w = (p.wall === 'plate' ? `plate${Math.abs(p.plate!) - 1}${p.plate! < 0 ? '-' : '+'}` : p.wall) as TankWallPlace
  if (!tankWallPlaces(f).includes(w) || (p.height_m === null && tankPlaceHasHeight(f, w))) return null
  return tankPointOn(f, w, p.height_m ?? 0)
}

/** The form with what the agent stated; null leaves a thing as it is. `table`: the numbers of the fluid it named. */
export function changeTank(form: TankForm, c: Partial<z.infer<typeof SetSchema>>, table: TankSaturated | null = null, fresh = false): TankForm {
  let f = form
  if (table) f = withTankSaturated(f, table)
  else if (c.fluid === 'LN2' || c.fluid === 'LH2' || c.fluid === 'LCO2' || c.fluid === 'water') f = withTankFluid(f, c.fluid)
  if (c.writeNumbers && f.fluid) f = { ...f, fluid: { ...f.fluid, named: false } }
  const shape = { ...(c.shape && { shape: c.shape }), ...(c.size_m && { size: c.size_m }), ...(c.cylinderAxis && { axis: c.cylinderAxis }), ...(c.radius_m && { radius: c.radius_m }), ...(c.length_m && { length: c.length_m }), ...(c.headDepth_m != null && { headDepth: c.headDepth_m }), ...(c.flat != null && { flat: c.flat }) }
  if (Object.keys(shape).length) f = withTankShape(f, shape)
  if (c.cellSize_m) f = { ...f, cells: tankCellsFor(f, c.cellSize_m) }
  if (c.baffles) f = { ...f, baffles: c.baffles }
  if (c.top) f = { ...f, top: c.top }
  if (c.fillPercent != null) f = { ...f, level: tankLevelAt(f, c.fillPercent / 100) }
  if (c.level_m != null) f = { ...f, level: c.level_m }
  if (c.evaporation != null && c.evaporation !== (f.evaporation !== null)) f = withTankEvaporation(f, c.evaporation)
  if (c.closed != null) f = withTankClosed(f, c.closed)
  if (f.closed && c.vent_bar != null) f = { ...f, closed: { ...f.closed, vent: c.vent_bar > 0 ? paOf(c.vent_bar) : null } }
  if (c.buoyancy != null) f = { ...(c.buoyancy && !f.evaporation ? withTankEvaporation(f, true) : f), buoyancy: c.buoyancy, ...(c.buoyancy ? {} : { beta: null }) }
  if (f.buoyancy && c.beta_per_K != null) f = { ...f, beta: c.beta_per_K }
  if (f.evaporation && c.liquidT_K) f = { ...f, evaporation: { ...f.evaporation!, liquidT: c.liquidT_K } }
  if (f.evaporation && c.gasT_K) f = { ...f, evaporation: { ...f.evaporation!, gasT: c.gasT_K } }
  if (c.wall === 'outside' && !f.evaporation) f = withTankEvaporation(f, true)
  if (c.wall) f = withTankWall(f, c.wall)
  let w = f.wall
  if (w.kind === 'temperature' && c.wall && c.wallValue != null) w = { ...w, T: c.wallValue }
  if (w.kind === 'flux' && c.wall) w = { ...w, q: c.wallValue ?? 0 }
  if (w.kind === 'outside') w = { ...w, h: c.wallU_W_per_m2K ?? w.h, TInf: c.outsideT_K ?? w.TInf }
  if (c.wallHeatCapacity_J_per_m2K != null) w = withWallOwn(w, c.wallHeatCapacity_J_per_m2K > 0 ? { capacity: c.wallHeatCapacity_J_per_m2K, start: 'own' in w ? (w.own?.start ?? null) : null } : null)
  if ('own' in w && w.own && c.wallStartT_K != null) w = { ...w, own: { ...w.own, start: c.wallStartT_K > 0 ? c.wallStartT_K : null } }
  if (c.wallLayer && (w.kind === 'temperature' || w.kind === 'outside' || ('own' in w && w.own))) w = { ...w, layer: c.wallLayer }
  f = { ...f, wall: w }
  if (c.motion) {
    const moves: NonNullable<TankForm['motion']>['moves'] = { surge: [], sway: [], heave: [], roll: [], pitch: [], yaw: [] }
    for (const m of c.motion) moves[m.move].push({ amplitude: m.amplitude, period: m.period_s, phase: m.phase_deg })
    f = { ...f, motion: c.motion.length ? { pivot: f.motion?.pivot ?? [0, 0, 0], ramp: f.motion?.table ? 0 : (f.motion?.ramp ?? 0), table: null, sea: null, moves } : null }
  }
  if (c.sea) f = { ...f, motion: withTankSea(f, { Hs: c.sea.Hs_m, Tp: c.sea.Tp_s, heading: c.sea.heading_deg, rao: c.sea.rao, seed: c.sea.seed }) }
  if (f.motion && c.ramp_s != null) f = { ...f, motion: f.motion.sea ? { ...f.motion, sea: { ...f.motion.sea, ramp: c.ramp_s } } : { ...f.motion, ramp: c.ramp_s } }
  if (f.motion && c.pivotHeight_m != null) f = { ...f, motion: { ...f.motion!, pivot: [f.motion!.pivot[0], f.motion!.pivot[1], c.pivotHeight_m] } }
  if (c.loads != null && c.loads !== (f.loads !== null)) f = { ...f, loads: c.loads ? { about: null, patches: null } : null }
  if (f.loads && c.momentsAbout_m) f = { ...f, loads: { ...f.loads, about: c.momentsAbout_m } }
  if (c.pressurePoints) f = { ...f, points: c.pressurePoints.map((p) => ({ name: p.name, at: placeOf(f, p) ?? [0, 0, 0] })) }
  if (c.endTime_s) f = { ...f, endTime: c.endTime_s }
  f = c.boiling != null ? withTankBoiling(f, c.boiling && !tankBoilingBar(f)) : withBoilingDefault(form, f, fresh)
  f = withTankPressure(fresh ? null : form, f)
  if (c.pressureSolver) f = withTankPreconditioner(f, c.pressureSolver)
  if (f.evaporation?.boiling && c.bulkSuperheat_K != null) f = { ...f, evaporation: { ...f.evaporation, bulkSuperheat: c.bulkSuperheat_K > 0 ? c.bulkSuperheat_K : null } }
  if (c.waveMixing != null) f = withTankMixing(f, c.waveMixing)
  return f
}

const NO_MIXING = {
  evaporation: 'the tank has no evaporation',
  layer: 'the thin warm layer under the surface is not counted by its age (vof.phaseChange.layer "none")',
  renewal: 'its case says "renewal": "none", and the law needs new liquid counted where the surface breaks',
} as const
const NO_BOILING = {
  evaporation: 'the tank has no evaporation',
  fluid: "it needs a fluid of the table with the table's numbers (fluid and pressure_bar), whose name the case then states",
  wall: 'no wall passes heat; set wall to temperature, flux or outside, or give it a heat of its own',
} as const

export const tankSet: ToolDef<typeof SetSchema> = {
  name: 'tank_set',
  description:
    'Make a sloshing tank or change one, in plain terms instead of JSON: fluid by name and absolute pressure (nitrogen, para- or normal hydrogen, carbon dioxide, methane, oxygen; or water), shape and size, percent full, motion (roll, pitch, sway, surge, heave by amplitude and period; or a sea by wave height, period and heading with the file of what the ship answers, which the user has to give), evaporation, a closed tank whose pressure rises, with a vent, buoyancy, walls (insulated, held at a temperature, a stated flux, or heat from outside through insulation, with a heat of their own), boiling at them, the force on the tank and pressure points on its walls, cell size, end time. null leaves a thing as it is (a new tank starts as 2 x 1 x 1 m, half full of liquid nitrogen, rolling 3 degrees every 2 s, evaporation on; or begins from `example`, a laboratory cylinder of nitrogen or a tank of a ship with hydrogen or carbon dioxide). The file keeps its comments and unknown keys, is checked by the schema and by ofgpu-ultrafast -check, and the answer has the form as written with its notes: pass the warnings on. Then run it: run_start ofgpu-ultrafast (fast, seconds), ofgpu-vof (accurate, minutes to hours; not for round tanks, baffles, evaporation under a closed top whose pressure is held, boiling or walls with an outside, a heat or a layer of their own) or ofgpu-ultrafast-verify with -with ofgpu-vof (-fine for those and for a closed tank or buoyancy, where verify does not compare with ofgpu-vof yet: a check of the cells, not a second opinion).',
  schema: SetSchema,
  async run(input, ctx) {
    if (input.example && !input.create) return fail('INVALID', 'example begins a new tank: state create true and a file that is not there yet')
    const from = input.example ? tankExample(input.example) : null
    let form = from?.form ?? newTankForm()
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
    // A new tank holds liquid nitrogen, from the table where there is one; an example has its own fluid and pressure.
    const asked = await askedFluid(form, input.create && !from && input.fluid === null && input.pressure_bar === null ? { fluid: 'LN2', pressure_bar: null } : input, ctx)
    if ('refused' in asked) return fail('INVALID', asked.refused)
    // The form offers neither for water; here the switch would quietly fill the tank with liquid nitrogen.
    if ((input.evaporation || input.closed || input.buoyancy || input.wall === 'outside') && (input.fluid === 'water' || (!input.create && input.fluid === null && tankFluidOf(form) === 'water'))) {
      return fail('INVALID', tankWords({ en: 'the water of the tank form has no evaporation, and without it no closed tank, no buoyancy and no heat from outside: name a cryogen as fluid', ko: '탱크 설정의 물에는 증발이 없어 밀폐 탱크, 부력, 바깥에서 들어오는 열도 쓸 수 없습니다. 액화가스를 고르세요' }, ctx.settings.locale))
    }
    // What would be left out without a word is refused by its name.
    if (form.startAsWritten && (input.fillPercent !== null || input.level_m !== null || input.liquidT_K !== null || input.gasT_K !== null)) return fail('INVALID', 'the file sets the start of this tank by regions with temperatures of their own (initial.regions), which the tank form cannot hold and leaves as they are: change them with case_edit')
    const now = input.wall ?? form.wall.kind
    if (now !== 'outside' && (input.wallU_W_per_m2K !== null || input.outsideT_K !== null)) return fail('INVALID', 'wallU_W_per_m2K and outsideT_K belong to wall "outside"')
    if (input.wall === 'outside' && form.wall.kind !== 'outside' && (input.wallU_W_per_m2K === null || input.outsideT_K === null)) return fail('INVALID', `wall "outside" needs wallU_W_per_m2K and outsideT_K: ask the user for the insulation's conductivity and thickness, or say that you take ${WALL_U_START} W/(m2 K), and for the temperature outside`)
    const holds = now === 'insulated' || now === 'flux' || now === 'outside'
    if (!holds && (input.wallHeatCapacity_J_per_m2K || input.wallStartT_K)) return fail('INVALID', now === 'temperature' ? 'a wall held at a temperature gives any heat: a heat of its own changes nothing. Take wall "outside"' : 'state wall first: insulated, flux or outside')
    const next = changeTank(form, input, asked.table, input.create)
    if (input.boiling && !next.evaporation?.boiling) return fail('INVALID', `boiling cannot be computed here: ${NO_BOILING[tankBoilingBar(next) ?? 'wall']}`)
    if (input.waveMixing && tankMixingBar(next)) return fail('INVALID', `what waves mix cannot be counted here: ${NO_MIXING[tankMixingBar(next)!]}`)
    if (input.bulkSuperheat_K && !next.evaporation?.boiling) return fail('INVALID', 'bulkSuperheat_K belongs to boiling: state boiling true with it')
    if (input.wallStartT_K && !('own' in next.wall && next.wall.own)) return fail('INVALID', 'wallStartT_K needs wallHeatCapacity_J_per_m2K: a wall without a heat of its own has no temperature to start from')
    if (input.wallLayer && !('layer' in next.wall)) return fail('INVALID', 'wallLayer is for a wall held at a temperature, for wall "outside", or for one with wallHeatCapacity_J_per_m2K: elsewhere the stated heat goes in whatever the layer')
    if (input.writeNumbers && (next.closed || next.buoyancy) && next.fluid) return fail('INVALID', 'a closed tank or buoyancy takes its fluid by name: the table at every pressure, and how the liquid expands, come with the name, and an ofgpu-vof that runs such a tank reads the name too')
    if (input.pressureSolver && !next.pressureSolver) return fail('INVALID', "the file solves p_rgh by an entry of its own kind (another solver than PCG, or one entry for several fields): change numerics.solvers with case_edit")
    if (input.pressureSolver === TANK_MG && !tankTakesMg(next)) return fail('INVALID', 'cartesianMG needs a mesh that is a full box of cells: a round tank, or one with plates, takes DIC')
    if (input.sea && input.motion?.length) return fail('INVALID', 'state sea or motion, not both: the program takes one kind of motion')
    if (input.vent_bar && !next.closed) return fail('INVALID', 'vent_bar is the vent of a closed tank: state closed true with it')
    if (input.momentsAbout_m && !next.loads) return fail('INVALID', 'momentsAbout_m belongs to loads: state loads true with it')
    const lost = input.pressurePoints?.find((p) => !placeOf(next, p))
    if (lost) return fail('INVALID', `the pressure point "${lost.name}" has no place: state at_m, or a wall of this tank (${tankWallPlaces(next).map((w) => w.replace(/^plate(\d+)([-+])$/, (_, i, s) => `plate ${s === '-' ? '-' : ''}${Number(i) + 1}`)).join(', ')}) and height_m`)
    const saved = await saveTank({ path: input.path, form: next, baseHash, create: input.create, example: input.create ? input.example : null, plates: true }, ctx)
    if (saved.ok && from) {
      const say = (w: TankWords) => tankWords(w, ctx.settings.locale)
      const list = (published: boolean) => from.facts.filter((f) => f.by.length > 0 === published).map((f) => `${say(f.what)}: ${say(f.value)}${published ? ` (${f.by.map((i) => from.sources[i].url).join(', ')})` : ''}`)
      return { ...saved, data: { ...(saved.data as TankSaveReply), startedFrom: { example: from.id, whatItIs: say(TANK_EXAMPLE_IS), published: list(true), ourChoice: list(false), cautions: from.cautions.map(say), note: 'the numbers are of the example as it stands: what you stated in this call is in the form instead' } } }
    }
    if (!saved.ok || input.boiling !== null || !next.evaporation?.boiling || form.evaporation?.boiling) return saved
    return { ...saved, data: { ...(saved.data as TankSaveReply), boilingSwitchedOn: 'the wall is now hot enough for liquid to boil at it, so boiling at the walls was switched on; boiling false leaves it out. Tell the user' } }
  },
}

const FluidSchema = z.object({
  fluid: z.enum([...TANK_CRYOGENS, 'LN2', 'LH2', 'LCO2']).nullable().describe('null = the list of fluids with their ranges of pressure and temperature'),
  pressure_bar: n.describe("ABSOLUTE pressure, bar; null = the fluid's usual one (1.01325, carbon dioxide 7)"),
})

export const tankFluidTool: ToolDef<typeof FluidSchema> = {
  name: 'tank_fluid',
  description:
    'A liquefied gas and its vapour at saturation at an absolute pressure, from the table of ofgpu-ultrafast (its command `fluid`; no GPU): boiling temperature, latent heat, density, viscosity, specific heat and conductivity of both, surface tension. Without a name: the fluids and the pressures each has a liquid at. Use it to answer such questions; tank_set takes the same names and pressure.',
  schema: FluidSchema,
  async run(input, ctx) {
    if (input.fluid === null) {
      const { ranges } = await tankFluidReply(null, null, ctx)
      return ranges ? okResult({ fluids: ranges, units: 'Pa absolute, K' }) : fail('NOT_BUILT', NO_PROGRAM)
    }
    const name: TankCryogen = input.fluid in TANK_ALIAS ? TANK_ALIAS[input.fluid as keyof typeof TANK_ALIAS] : (input.fluid as TankCryogen)
    const at = await tankFluidReply(name, input.pressure_bar === null ? TANK_START_PRESSURE[name] : paOf(input.pressure_bar), ctx)
    if (at.words) return fail('INVALID', tankWords(at.words, ctx.settings.locale))
    if (!at.table) return fail('NOT_BUILT', NO_PROGRAM)
    return okResult({ ...at.table, pressure_bar: barOf(at.table.pressure), units: 'SI: Pa, K, J/kg, N/m, kg/mol; rho kg/m3, mu Pa s, cp J/(kg K), kappa W/(m K)', source: `ofgpu-ultrafast fluid ${name} ${at.table.pressure}` })
  },
}
const NO_PROGRAM = 'the table is in ofgpu-ultrafast, which is not built on this machine or is older than its command "fluid"'

const BOILING_CAUTION = 'boiledAtWalls_kg is a part of evaporatedMass_kg; the heat of boiling may be wrong by a factor of two or three. In a closed tank whose pressure rises, the boiled mass and the pressure depend on the cells: compare with ofgpu-ultrafast-verify and -fine before a figure is used'

const EARLIER = `${TANK_OLDER.en} Say so beside its figures and offer to run it again`

/** What a table says, for a reader without a plot: every number is a cell of the table or one step of arithmetic from two of them. */
function digest(r: TankResult, ways: TankWays | null = null): Record<string, unknown> {
  const col = (name: string) => {
    const i = r.history.columns.indexOf(name)
    return i < 0 ? null : r.history.rows.map((v) => v[i])
  }
  const span = (name: string) => {
    const v = col(name)?.filter((x) => x !== null)
    return v?.length ? { first: v[0], min: Math.min(...v), max: Math.max(...v), last: v.at(-1) } : null
  }
  const mass = col('evaporatedMass')?.at(-1) ?? null
  const bar = span('p0')
  const { boilOff, walls } = r
  const perHour = mass !== null && r.reached > 0 ? Number(((mass / r.reached) * 3600).toPrecision(6)) : null
  // With the range there the figures are the range, and one end is named as one end.
  const range = r.kind === 'fast' && ways?.state === 'there' ? ways.range : null
  const three = (v: number) => Number(v.toPrecision(3))
  const both = ([from, to]: [number, number]) => ({ from: three(from), to: three(to) })
  const lost = (of: 'vented' | 'evaporated') => (of === 'vented' ? 'gas the vent let out' : 'evaporated at a held pressure')
  const own = boilOff && `${three(boilOff.perDay)} % of the starting liquid a day (${lost(boilOff.of)}, ${Number(boilOff.kg.toPrecision(4))} kg in ${Number(boilOff.seconds.toPrecision(4))} s). ${boilOff.caveat.en}`
  return {
    program: r.kind === 'fast' ? 'ofgpu-ultrafast' : 'ofgpu-vof', source: r.source, state: r.state, reachedTime_s: r.reached, endTime_s: r.endTime, rows: r.history.total, caseChangedSince: r.stale, ...(r.made?.older ? { earlierProgram: EARLIER } : {}),
    centroid_m: { cx: span('cx'), cy: span('cy'), cz: span('cz') }, interfaceArea_m2: span('interfaceArea'),
    evaporatedMass_kg: range ? both(range.mass) : mass, meanEvaporation_kg_per_h: range ? both(range.perHour) : perHour,
    ...(range ? { thisRunAlone: { evaporatedMass_kg: mass, meanEvaporation_kg_per_h: perHour, boilOff: own, hasWaveMixing: ways!.on, note: 'one of the two runs: never give it without the other' } } : {}),
    ...(r.gentle ? { gasPressureCaution: tankGentleWords(r.mixing !== null, r.kind).en } : {}),
    ...(bar ? {
      gasPressure_bar: Object.fromEntries(Object.entries(bar).map(([k, v]) => [k, barOf(v!)])), saturation_K: span('TSat'), gasTemperature_K: span('gasTemperature'), liquidTemperature_K: span('liquidTemperature'),
      ventedMass_kg: col('ventedMass')?.at(-1) ?? null, ventRate_kg_per_s: span('ventRate'),
    } : {}),
    ...(walls ? {
      wallHeat_W: { meanOverRun: walls.mean, ...span('wallHeat'), meanByWall: walls.byWall }, wallTemperature_K: span('wallTemperature'),
      wallEnergy_J: { fromWallsIntoFluid: walls.intoFluid, givenUpByTheWallsThemselves: -walls.stored, fromOutside: walls.outside, note: 'fromWallsIntoFluid = fromOutside + givenUpByTheWallsThemselves; wallHeat of every step times the step, and wallStored' },
    } : {}),
    ...(walls?.boiled !== undefined ? { boiledAtWalls_kg: walls.boiled, boiledShareOfEvaporated: mass !== null && mass > 0 && walls.boiled <= mass ? Number((walls.boiled / mass).toPrecision(4)) : null, boilingCaution: BOILING_CAUTION } : {}),
    ...(r.mixing ? { waveMixing: { meanTimes: Number(r.mixing.mean.toPrecision(3)), mostTimes: Number(r.mixing.most.toPrecision(3)), say: tankMixingWords(r.mixing) } } : {}),
    // The number and its caveat are one value: neither can be read without the other.
    boilOff: range?.perDay ? `from ${three(range.perDay[0])} to ${three(range.perDay[1])} % of the starting liquid a day (${lost(range.of)}). ${tankBoilOffCaveat(r.reached, r.broke).en}` : own,
    ...digestLoads(r),
    surfaceBroke: r.broke, ...(r.nearBreaking ? { nearBreaking: NEAR_BREAKING.en } : {}), programSaid: r.said, runId: r.runId, viewer: r.viewer,
  }
}

const PEAK_CAUTION = 'largest_Pa of a point with waveHit is no design figure: where a wave hits a wall the value grows as the cells shrink, for the gas pressed together under the crest and the sound in the liquid that bound it in a tank are not in the program. Do not quote it; give meanOfHighestTenth_Pa and impulse_Pa_s, and say that these too are of this mesh'
const HIT_CAUTION = 'a largest force or moment with a waveHit is no design figure: a wave hit a wall then, and the value may grow as the cells shrink. Do not quote it; look at the curve and at finer cells'
const NO_PERIOD = "waveHit unknown: no period of the tank or of its motion can be had from the case, so a hit cannot be told from the swell; treat the value as a hit and say so"
/** Whether a largest value is a wave's hit, for the agent. */
const hitOf = (x: TankImpact): boolean | 'unknown' => (x === 'noPeriod' ? 'unknown' : x !== null)
const FRICTION_CAUTION = 'friction at the walls is by the cells alone and too small in a real tank: give no figure of it'

/** The forces and pressures of a run, by the file's own axes. */
function digestLoads(r: TankResult): Record<string, unknown> {
  const { loads: q, pressures: p } = r
  const forces = q ? [q.force, q.moment, ...q.walls].map((x) => x.impact) : []
  const say = (v: number) => `${Number((100 * v).toPrecision(2))} %`
  return {
    ...(q ? {
      loads: {
        source: q.source, largestForce_N: q.force.value, atTime_s: q.force.t, waveHit: hitOf(q.force.impact), itsPartsOnXYZ_N: q.force.parts, largestMoment_Nm: q.moment.value, momentAtTime_s: q.moment.t, momentWaveHit: hitOf(q.moment.impact),
        largestByWall_N: Object.fromEntries(q.walls.map((w) => [w.name, { wall: w.place === 'plate' ? `plate ${w.plate}` : w.place, waveHit: hitOf(w.impact), onXYZ: w.force.map((c) => c.v.reduce((m, v) => (Math.abs(v) > Math.abs(m) ? v : m), 0)) }])),
        ...(forces.some((x) => x) ? { hitCaution: forces.includes('noPeriod') ? `${HIT_CAUTION}. ${NO_PERIOD}` : HIT_CAUTION } : {}),
        note: 'by gauge pressure: the pressure of the gas on both sides of the wall is left out',
        ...(q.gasLeftOut ? { gasPressureLeftOut_Pa: { ...q.gasLeftOut, note: 'a closed tank: for the whole force on one wall add this absolute pressure, less that outside, times the area of the wall' } } : {}),
        forcesAddUp: q.balance && `${Math.max(q.balance.worst ?? 0, q.balance.run) < 0.01 ? 'yes' : 'NO: say so with the figures'}: the walls' force and the liquid's weight and motion differ by ${say(q.balance.worst ?? q.balance.run)}${q.balance.worst === null ? ' over the run' : ` at most over one own period, ${say(q.balance.run)} over the run`} (below 1 % is right)`,
        frictionCaution: FRICTION_CAUTION,
      },
    } : {}),
    ...(p ? { pressurePoints: { source: p.source, gauge: true, points: p.points.map((x) => ({ name: x.name, largest_Pa: x.largest.value, atTime_s: x.largest.t, waveHit: hitOf(x.impact), stepsAboveHalfOfIt: x.steps, peaks: x.peaks, meanOfHighestTenth_Pa: x.tenth, impulse_Pa_s: x.impulse, impulseOver_s: x.impulseLasts })), ...(p.points.some((x) => x.impact) ? { peakCaution: p.points.some((x) => x.impact === 'noPeriod') ? `${PEAK_CAUTION}. ${NO_PERIOD}` : PEAK_CAUTION } : {}) } } : {}),
  }
}

const WARN_BOR = 'evaporation, vented mass and boil-off hold for this motion, this length of run and this age of the warm layer only and must not be given as the boil-off rate of a ship: whenever you say one, say the length of the run and its caveat in the same sentence or the next'

const STILL_STATES: Record<Exclude<TankStill['state'], 'there'>, string> = {
  missing: 'no run of the same tank standing still is there: tank_still computes one, and then this tells how many times more the moving tank evaporated',
  old: 'the still run that is there is of another state of the case or by another build of the program: tank_still computes it again',
  running: 'the still tank is being computed: ask again when its run has ended',
  changed: 'the case was changed after the moving run began: run it again first',
  wait: 'the moving run is not at its end',
}
/** The comparison as the assistant may tell it: the ratio only in the digits it carries, and never without what stands beside it. */
const stillWords = (q: TankStill) =>
  q.state === 'there' && q.said
    ? { say: q.said.line, movingTank_kg: q.moved, stillTank_kg: q.still, difference_kg: q.said.difference, stillFrom: q.source, sayWithIt: q.said.cautions, note: 'give the ratio only as "say" has it, and the words of sayWithIt in the same answer' }
    : { state: q.state, why: STILL_STATES[q.state as Exclude<TankStill['state'], 'there'>], ...(q.runId ? { runId: q.runId } : {}) }

const WAYS_STATES: Record<Exclude<TankWays['state'], 'there'>, string> = {
  missing: 'the figures of this run are one of two that differ and no measurement tells apart: with what waves that do not break mix into the warm layer or without, the evaporated mass of a ship\'s tank differed by 1.3 to 4.3 times in the tanks tried first, and by more in others. tank_mixing computes the other way, and then this has both. The two are no bounds: the true value can be larger than both',
  old: 'the other run that is there is of another state of the case or by another build of the program: tank_mixing computes it again',
  running: 'the same tank the other way round is being computed: ask again when its run has ended',
  changed: STILL_STATES.changed,
  wait: 'the run is not at its end',
}
const waysWords = (q: TankWays) => {
  if (q.state !== 'there') return { state: q.state, why: WAYS_STATES[q.state], ...(q.runId ? { runId: q.runId } : {}) }
  const { line, noBounds, why, mass, perHour, perDay, same, of } = q.range!
  const digits = (v: [number, number] | null) => v && v.map((x) => Number(x.toPrecision(3)))
  return {
    say: line, sayWithIt: noBounds, why: why.en, withinFivePercent: same, evaporatedMass_kg: digits(mass), meanEvaporation_kg_per_h: digits(perHour), [of === 'vented' ? 'ventedPercentADay' : 'evaporatedPercentADay']: digits(perDay),
    thisRunHasWaveMixing: q.on, otherFrom: q.source, note: `${same ? 'the two agree: say that this law does not matter here, never that the figure is therefore right' : 'give every one of these as "from ... to ..." with why, and never one end alone'}; put sayWithIt into the same answer; the boil-off caveat holds for both ends`,
  }
}

export const tankMixingTool: ToolDef<typeof ReadSchema> = {
  name: 'tank_mixing',
  description:
    'For the evaporation of a moving tank with and without this: runs the same tank with vof.phaseChange.mixing (what waves that do not break mix into the warm layer) the other way round, on if the case has it off and off if on (ofgpu-ultrafast, same cells, same time), in a folder of its own beside the case, which stays as it is. First run the tank itself; then call this, run_wait on the runId, and read withAndWithoutWaveMixing of tank_results. The two are no bounds: the true value can be larger than both, so say that with them. Offer it whenever a user asks how much evaporates; not needed where tank_results has the range already.',
  schema: ReadSchema,
  async run(input, ctx) {
    const r = await startTankTwin('mixing', { path: input.path, label: ctx.settings.locale === 'ko' ? '파도 섞임을 바꾼 탱크' : 'The tank with the wave mixing the other way' }, ctx)
    if (!r.ok) return r
    const { path: file, run } = r.data as { path: string; run: RunInfo }
    return okResult({ path: file, runId: run.id, status: run.status, sayWithTheRange: TANK_WAYS_NO_BOUNDS }, { runId: run.id })
  },
}

export const tankStillTool: ToolDef<typeof ReadSchema> = {
  name: 'tank_still',
  description:
    'Answers "how much more does it evaporate because it sloshes": runs the same tank without its motion (ofgpu-ultrafast, same cells, same time) in a folder of its own beside the case. First run the moving tank itself; then call this, run_wait on the runId, and read besideStandingStill of tank_results. Not needed where tank_results has the comparison already.',
  schema: ReadSchema,
  async run(input, ctx) {
    const r = await startTankStill({ path: input.path, label: ctx.settings.locale === 'ko' ? '가만히 둔 탱크' : 'The tank standing still' }, ctx)
    if (!r.ok) return r
    const { path: file, run } = r.data as { path: string; run: RunInfo }
    return okResult({ path: file, runId: run.id, status: run.status }, { runId: run.id })
  },
}

export const tankResultsTool: ToolDef<typeof ReadSchema> = {
  name: 'tank_results',
  description:
    "What the runs of a sloshing tank gave: for the fast and the accurate program the path of the liquid's centre of mass, the surface area, the evaporated mass and its mean rate, in a closed tank the gas pressure, saturation, temperatures and the vented mass, the boil-off a day with its caveat, where walls pass heat that heat, their temperature and what of it came from outside, what boiled at them, how many times more it evaporated than the same tank standing still, its evaporation with what waves mix into the warm layer and without (withAndWithoutWaveMixing; the mass, rate and boilOff of the fast run are then {from, to} too, and thisRunAlone is one of them; the two are no bounds), the largest force and moment on the tank with their times and whether the forces add up, the pressure at the points of the case with the words that must go with a wave's hit, whether the run came to its end, whether the surface broke, whether an earlier version of the program made it (earlierProgram), and the program's own remarks; and the verdict and text of verify.md when the two were compared. Each number names its file. Explain with these numbers and pass on programSaid, state, caseChangedSince and the caution.",
  schema: ReadSchema,
  async run(input, ctx) {
    const r = await tankResults(input.path, ctx)
    if (!r.ok) return r
    const d = r.data as TankResultsReply
    if (!d.results.length && !d.verify) return fail('NOT_FOUND', `no results of ${d.path} yet: run it with run_start (ofgpu-ultrafast first)`)
    const broke = [...d.results, ...(d.verify?.runs ?? [])].some((x) => x.broke)
    return okResult({
      path: d.path, runs: d.results.map((x) => digest(x, d.ways)),
      ...(d.ownPeriod && d.results.some((x) => x.loads || x.pressures) ? { hitsAndForcesAreJudgedBy: d.ownPeriod === 'counted' ? "the liquid's own period with the plates, by ofgpu-ultrafast" : "the liquid's own period without the plates, which is shorter than the true one: say so" } : {}),
      ...(d.still ? { besideStandingStill: stillWords(d.still) } : {}),
      ...(d.ways ? { withAndWithoutWaveMixing: waysWords(d.ways) } : {}),
      verify: d.verify && { source: d.verify.source, verdict: d.verify.verdict, caseChangedSince: d.verify.stale, ...(d.verify.made.older ? { earlierProgram: EARLIER } : {}), ...(d.verify.mixingWithheld ? { evaporatedMassNotCompared: TANK_MIXING_WITHHELD } : {}), report: d.verify.markdown.slice(0, 12_000) },
      caution: `${WARN_BOR}.${broke ? ' The surface broke in a run marked surfaceBroke: its evaporation depends on the cells and the time step, is good to a factor of two at best and may be ten times too low where the surface breaks weakly, in either program.' : ''}`,
    })
  },
}
