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
  barOf, isJsonCase, isTankNamed, newTankCase, newTankForm, parseTankHistory, readTankForm, tankCellsFor, tankEdits, tankBoilingBar, tankExtent, TankFormSchema, tankFluidOf, tankLevelAt, tankBoilOff, tankGasStart, tankNotes, tankRunWords, tankSummary, thinTankHistory,
  paOf, TANK_ALIAS, TANK_CRYOGENS, TANK_START_PRESSURE, tankWallHeat, tankWords, Vec3Schema, WALL_U_START, withBoilingDefault, withTankBoiling, withTankClosed, withTankEvaporation, withTankFluid, withTankSaturated, withTankShape, withTankWall, withWallOwn, type RunInfo, type TankCryogen, type TankFluidReply, type TankSaturated, type TankWords, type TankCaseReply, type TankCheck, type TankEdit, type TankForm, type TankPlate, type TankResult, type TankResultKind, type TankResultsReply, type TankSaveReply, type TankVerify,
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
import { caseFluid, tankFluidAt, tankFluidRanges, withFluidLine } from './tankFluid.js'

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

const fastProgram = (ctx: ToolContext) => findBinary(ctx.config, 'ofgpu-ultrafast', 'single')
const NO_TABLE: TankWords = {
  en: 'the case names its fluid (vof.fluid); its numbers come from ofgpu-ultrafast, which is not built on this machine, or is older than its command "fluid"',
  ko: '이 케이스는 유체를 이름으로 적었습니다(vof.fluid). 그 값은 ofgpu-ultrafast가 알려 주는데, 이 컴퓨터에 그 프로그램이 없거나 이 기능이 없는 옛 판입니다',
}

/** The case as the form reads it, with the numbers of a fluid it names; `fluidless` words say why those are missing. */
async function readCase(text: string, ctx: ToolContext) {
  const { json, errors } = parseJsonc(text)
  if (errors.length) return { json, table: null, read: { ok: false as const, reason: `the file is not JSON: line ${errors[0].line}, ${errors[0].message}` }, words: null }
  const { table, fault } = await caseFluid(text, json, fastProgram(ctx))
  const words = !isTankNamed(json) || table ? null : fault ? { en: `${fault.pointer.slice(1).replace('/', '.')}: ${fault.words.en}`, ko: `${fault.pointer.slice(1).replace('/', '.')}: ${fault.words.ko}` } : NO_TABLE
  return { json, table, read: words ? { ok: false as const, reason: words.en } : readTankForm(json, table), words }
}

async function reply(rel: string, text: string, ctx: ToolContext): Promise<TankCaseReply> {
  const { read, words } = await readCase(text, ctx)
  return { path: rel, hash: sha1(text), form: read.ok ? read.form : null, reason: read.ok ? null : read.reason, reasonKo: words?.ko ?? null, notes: read.ok ? tankNotes(read.form) : [], summary: read.ok ? tankSummary(read.form) : null, ...built(ctx) }
}

export async function readTank(input: string, ctx: ToolContext): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input, { mustExist: true })
  if (!r.ok) return r.result
  if (!isJsonCase(r.path.rel)) return fail('NOT_A_CASE', `${r.path.rel} is not a .jsonc case`)
  return okResult(await reply(r.path.rel, await fsp.readFile(r.path.abs, 'utf8'), ctx))
}

/** The fluids of the table with their pressures, or one of them at a pressure. */
export async function tankFluidReply(name: string | null, pressure: number | null, ctx: ToolContext): Promise<TankFluidReply> {
  const ranges = await tankFluidRanges(fastProgram(ctx))
  const at = name === null || pressure === null ? null : await tankFluidAt(fastProgram(ctx), name, pressure)
  return { ranges, table: at && 'table' in at ? at.table : null, words: at && 'words' in at ? at.words : null }
}

/** `ofgpu-ultrafast <case> -check`: it reads the file and says what it read; no GPU is used. */
export function checkTank(abs: string, ctx: ToolContext): Promise<TankCheck> {
  const exe = fastProgram(ctx)
  if (!exe) return Promise.resolve({ ran: false, ok: false, lines: ['ofgpu-ultrafast is not built on this machine, so the file was checked against the schema alone'] })
  return new Promise((resolve) => {
    execFile(exe, [abs, '-check'], { cwd: ctx.workspaceRoot, timeout: 60_000, windowsHide: true, env: scrubbedEnv(process.env), maxBuffer: 1 << 22 }, (err, stdout, stderr) => {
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
  const out: TankSaveReply = { ...(await reply(rel, after, ctx)), created: input.create, edited: edits.map(pointer), schemaErrors: report.errors, check: await checkTank(abs, ctx) }
  return okResult(out, { diff: { path: rel, before, after, applied: true } })
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

const SAID = /evaporated|surface|liquid volume|liquid left|boil-off:|vent:|note:|NOT applied|^\s*warning/i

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
  // Both programs count the heat a breaking surface let through under this name.
  const broke = words.broke ?? (breaking >= 0 ? whole.rows.some((v) => (v[breaking] ?? 0) > 0) : null)
  const liquidMass = opts.rho !== null && volume != null ? volume * opts.rho : null
  return {
    kind, dir, source: `${dir}/tankHistory.csv`, history: thinTankHistory(whole, TANK_PLOT_ROWS), reached, endTime,
    state: live ? 'running' : endTime !== null && reached < endTime * (1 - 1e-6) ? 'stopped' : 'whole',
    runId: run?.id ?? null, stale: opts.caseTime > (run ? Date.parse(run.startedAt) : (await fsp.stat(file)).mtimeMs), said: words.said,
    broke, liquidMass, walls: tankWallHeat(whole), boilOff: tankBoilOff({ history: whole, reached, liquidMass, broke }),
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
    "Read a sloshing tank (a .jsonc case with a vof block) in plain terms: shape and sizes, liquid level, fluids, motion, evaporation, walls (also heat from outside, and a heat of their own), cells. Also computed: volume and mass of the liquid, percent full, the liquid's own first period along and across the ship, estimated run times, and notes (a motion within 20 % of the own period, walls the two programs read differently, what the accurate program cannot run, walls whose heat comes out too small because boiling or rising liquid is not in the program). Lengths are along the ship, across it and up, from the middle of the tank's floor. A case the form cannot show comes back with form null and the reason: use case_read and case_edit there.",
  schema: ReadSchema,
  run: (input, ctx) => readTank(input.path, ctx),
}

const n = z.number().nullable()
const SetSchema = z.object({
  path: z.string().describe('Workspace-relative .jsonc file, e.g. cases/myTank.jsonc'),
  create: z.boolean().describe('true: make a new tank there; false: change the tank in the file, which keeps its comments'),
  fluid: z.enum([...TANK_CRYOGENS, 'LN2', 'LH2', 'LCO2', 'water']).nullable().describe("Liquid and its vapour, with the numbers of ofgpu-ultrafast's table at the tank's pressure. LN2 = nitrogen, LH2 = parahydrogen (stored liquid hydrogen), LCO2 = carbonDioxide; without pressure_bar at 1.01325 bar, carbon dioxide at 7 bar"),
  pressure_bar: n.describe('ABSOLUTE pressure of the tank, bar (gauge + 1.013): it sets the boiling point and every number of the two phases. Carbon dioxide has no liquid under 5.18 bar'),
  writeNumbers: z.boolean().nullable().describe('true: a case that names its fluid (vof.fluid) gets the numbers instead, so that ofgpu-vof runs it too'),
  shape: z.enum(['box', 'cylinder', 'sphere']).nullable(),
  flat: z.boolean().nullable().describe('New tank only: true = a 2-D slice across the ship (seconds instead of minutes)'),
  size_m: z.tuple([z.number(), z.number(), z.number()]).nullable().describe('Box: [length along the ship, width, height] inside'),
  cylinderAxis: z.enum(['along', 'across', 'up']).nullable().describe('along or across: lying; up: standing'),
  radius_m: n, length_m: n.describe('Cylinder: straight part without the heads'), headDepth_m: n.describe('0 flat, the radius = half a sphere'),
  baffles: TankFormSchema.shape.baffles.nullable().describe('All the plates (replaces those there); [] = none'),
  top: z.enum(['closed', 'open']).nullable().describe('open lets the vapour out; ofgpu-vof refuses evaporation under a closed top, ofgpu-ultrafast takes both, and holds the pressure unless closed is true'),
  closed: z.boolean().nullable().describe('true: the tank is closed and its gas has a pressure of its own, which rises with the heat that comes in; switches evaporation on and shuts the top. false: the pressure is held (the start). ofgpu-ultrafast alone'),
  vent_bar: n.describe('Closed tank: the vent lets gas out above this ABSOLUTE pressure, bar, and holds it there; 0 = no vent'),
  buoyancy: z.boolean().nullable().describe('Warm liquid and gas rise; needs evaporation. ofgpu-ultrafast alone'),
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
  motion: z.array(z.object({ move: z.enum(['surge', 'sway', 'heave', 'roll', 'pitch', 'yaw']), amplitude: z.number().describe('To either side; m, or degrees for roll, pitch, yaw'), period_s: z.number(), phase_deg: z.number() })).nullable().describe('All the motion (replaces what is there); [] = the tank stands still'),
  ramp_s: n.describe('The motion grows from rest over this time; one period is usual'),
  pivotHeight_m: n.describe("Height of the turning point above the tank's floor; below it is negative"),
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
    f = { ...f, motion: c.motion.length ? { pivot: f.motion?.pivot ?? [0, 0, 0], ramp: f.motion?.table ? 0 : (f.motion?.ramp ?? 0), table: null, moves } : null }
  }
  if (f.motion && c.ramp_s != null) f = { ...f, motion: { ...f.motion!, ramp: c.ramp_s } }
  if (f.motion && c.pivotHeight_m != null) f = { ...f, motion: { ...f.motion!, pivot: [f.motion!.pivot[0], f.motion!.pivot[1], c.pivotHeight_m] } }
  if (c.endTime_s) f = { ...f, endTime: c.endTime_s }
  f = c.boiling != null ? withTankBoiling(f, c.boiling && !tankBoilingBar(f)) : withBoilingDefault(form, f, fresh)
  if (f.evaporation?.boiling && c.bulkSuperheat_K != null) f = { ...f, evaporation: { ...f.evaporation, bulkSuperheat: c.bulkSuperheat_K > 0 ? c.bulkSuperheat_K : null } }
  return f
}

const NO_BOILING = {
  evaporation: 'the tank has no evaporation',
  fluid: "it needs a fluid of the table with the table's numbers (fluid and pressure_bar), whose name the case then states",
  wall: 'no wall passes heat; set wall to temperature, flux or outside, or give it a heat of its own',
} as const

export const tankSet: ToolDef<typeof SetSchema> = {
  name: 'tank_set',
  description:
    'Make a sloshing tank or change one, in plain terms instead of JSON: fluid by name and absolute pressure (nitrogen, para- or normal hydrogen, carbon dioxide, methane, oxygen; or water), shape and size, percent full, motion (roll, pitch, sway, surge, heave by amplitude and period), evaporation, a closed tank whose pressure rises, with a vent, buoyancy, walls (insulated, held at a temperature, a stated flux, or heat from outside through insulation, with a heat of their own), boiling at them, cell size, end time. null leaves a thing as it is (a new tank starts as 2 x 1 x 1 m, half full of liquid nitrogen, rolling 3 degrees every 2 s, evaporation on). The file keeps its comments and unknown keys, is checked by the schema and by ofgpu-ultrafast -check, and the answer has the form as written with its notes: pass the warnings on. Then run it: run_start ofgpu-ultrafast (fast, seconds), ofgpu-vof (accurate, minutes to hours; not for round tanks, baffles, a closed tank, buoyancy, boiling or walls with an outside, a heat or a layer of their own) or ofgpu-ultrafast-verify with -with ofgpu-vof (-fine for those: a check of the cells, not a second opinion).',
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
    // A new tank holds liquid nitrogen, from the table where there is one.
    const asked = await askedFluid(form, input.create && input.fluid === null && input.pressure_bar === null ? { fluid: 'LN2', pressure_bar: null } : input, ctx)
    if ('refused' in asked) return fail('INVALID', asked.refused)
    // The form offers neither for water; here the switch would quietly fill the tank with liquid nitrogen.
    if ((input.evaporation || input.closed || input.buoyancy || input.wall === 'outside') && (input.fluid === 'water' || (!input.create && input.fluid === null && tankFluidOf(form) === 'water'))) {
      return fail('INVALID', tankWords({ en: 'the water of the tank form has no evaporation, and without it no closed tank, no buoyancy and no heat from outside: name a cryogen as fluid', ko: '탱크 설정의 물에는 증발이 없어 밀폐 탱크, 부력, 바깥에서 들어오는 열도 쓸 수 없습니다. 액화가스를 고르세요' }, ctx.settings.locale))
    }
    // What would be left out without a word is refused by its name.
    const now = input.wall ?? form.wall.kind
    if (now !== 'outside' && (input.wallU_W_per_m2K !== null || input.outsideT_K !== null)) return fail('INVALID', 'wallU_W_per_m2K and outsideT_K belong to wall "outside"')
    if (input.wall === 'outside' && form.wall.kind !== 'outside' && (input.wallU_W_per_m2K === null || input.outsideT_K === null)) return fail('INVALID', `wall "outside" needs wallU_W_per_m2K and outsideT_K: ask the user for the insulation's conductivity and thickness, or say that you take ${WALL_U_START} W/(m2 K), and for the temperature outside`)
    const holds = now === 'insulated' || now === 'flux' || now === 'outside'
    if (!holds && (input.wallHeatCapacity_J_per_m2K || input.wallStartT_K)) return fail('INVALID', now === 'temperature' ? 'a wall held at a temperature gives any heat: a heat of its own changes nothing. Take wall "outside"' : 'state wall first: insulated, flux or outside')
    const next = changeTank(form, input, asked.table, input.create)
    if (input.boiling && !next.evaporation?.boiling) return fail('INVALID', `boiling cannot be computed here: ${NO_BOILING[tankBoilingBar(next) ?? 'wall']}`)
    if (input.bulkSuperheat_K && !next.evaporation?.boiling) return fail('INVALID', 'bulkSuperheat_K belongs to boiling: state boiling true with it')
    if (input.wallStartT_K && !('own' in next.wall && next.wall.own)) return fail('INVALID', 'wallStartT_K needs wallHeatCapacity_J_per_m2K: a wall without a heat of its own has no temperature to start from')
    if (input.wallLayer && !('layer' in next.wall)) return fail('INVALID', 'wallLayer is for a wall held at a temperature, for wall "outside", or for one with wallHeatCapacity_J_per_m2K: elsewhere the stated heat goes in whatever the layer')
    if (input.writeNumbers && (next.closed || next.buoyancy) && next.fluid) return fail('INVALID', 'a closed tank or buoyancy takes its fluid by name: the table at every pressure, and how the liquid expands, are in ofgpu-ultrafast alone, which is also the only program that runs it')
    if (input.vent_bar && !next.closed) return fail('INVALID', 'vent_bar is the vent of a closed tank: state closed true with it')
    const saved = await saveTank({ path: input.path, form: next, baseHash, create: input.create }, ctx)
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
  const bar = span('p0')
  const { boilOff, walls } = r
  return {
    program: r.kind === 'fast' ? 'ofgpu-ultrafast' : 'ofgpu-vof', source: r.source, state: r.state, reachedTime_s: r.reached, endTime_s: r.endTime, rows: r.history.total, caseChangedSince: r.stale,
    centroid_m: { cx: span('cx'), cy: span('cy'), cz: span('cz') }, interfaceArea_m2: span('interfaceArea'),
    evaporatedMass_kg: mass, meanEvaporation_kg_per_h: mass !== null && r.reached > 0 ? Number(((mass / r.reached) * 3600).toPrecision(6)) : null,
    ...(bar ? {
      gasPressure_bar: Object.fromEntries(Object.entries(bar).map(([k, v]) => [k, barOf(v!)])), saturation_K: span('TSat'), gasTemperature_K: span('gasTemperature'), liquidTemperature_K: span('liquidTemperature'),
      ventedMass_kg: col('ventedMass')?.at(-1) ?? null, ventRate_kg_per_s: span('ventRate'),
    } : {}),
    ...(walls ? {
      wallHeat_W: { meanOverRun: walls.mean, ...span('wallHeat'), meanByWall: walls.byWall }, wallTemperature_K: span('wallTemperature'),
      wallEnergy_J: { fromWallsIntoFluid: walls.intoFluid, givenUpByTheWallsThemselves: -walls.stored, fromOutside: walls.outside, note: 'fromWallsIntoFluid = fromOutside + givenUpByTheWallsThemselves; wallHeat of every step times the step, and wallStored' },
    } : {}),
    ...(walls?.boiled !== undefined ? { boiledAtWalls_kg: walls.boiled, boiledShareOfEvaporated: mass !== null && mass > 0 && walls.boiled <= mass ? Number((walls.boiled / mass).toPrecision(4)) : null, boilingCaution: BOILING_CAUTION } : {}),
    // The number and its caveat are one value: neither can be read without the other.
    boilOff: boilOff && `${Number(boilOff.perDay.toPrecision(3))} % of the starting liquid a day (${boilOff.of === 'vented' ? 'gas the vent let out' : 'evaporated at a held pressure'}, ${Number(boilOff.kg.toPrecision(4))} kg in ${Number(boilOff.seconds.toPrecision(4))} s). ${boilOff.caveat.en}`,
    surfaceBroke: r.broke, programSaid: r.said, runId: r.runId, viewer: r.viewer,
  }
}

const WARN_BOR = 'evaporation, vented mass and boil-off hold for this motion, this length of run and this age of the warm layer only and must not be given as the boil-off rate of a ship: whenever you say one, say the length of the run and its caveat in the same sentence or the next'

export const tankResultsTool: ToolDef<typeof ReadSchema> = {
  name: 'tank_results',
  description:
    "What the runs of a sloshing tank gave: for the fast and the accurate program the path of the liquid's centre of mass, the surface area, the evaporated mass and its mean rate, in a closed tank the gas pressure, saturation, temperatures and the vented mass, the boil-off a day with its caveat, where walls pass heat that heat, their temperature and what of it came from outside, what boiled at them, whether the run came to its end, whether the surface broke, and the program's own remarks; and the verdict and text of verify.md when the two were compared. Each number names its file. Explain with these numbers and pass on programSaid, state, caseChangedSince and the caution.",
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
      caution: `${WARN_BOR}.${broke ? ' The surface broke in a run marked surfaceBroke: its evaporation depends on the cells and the time step, is good to a factor of two at best and may be ten times too low where the surface breaks weakly, in either program.' : ''}`,
    })
  },
}
