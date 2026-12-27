// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-20: cartesianMG in the cases of ofgpu-lowmach and ofgpu-buoyant. What the check of a case says of it, the offer where
// a case could have it and has not, the change of the entry in its file when a person asks for it, and new cases with it.
import { createHash } from 'node:crypto'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { CARTESIAN_MG, getBinary, isJsonCase, jsoncSolves, MESH_PRESETS, mgFaults, MG_MANY_CELLS, pressureChanges, solveFields, type MgFault, type PressureChange, type PressureOffer, type PressurePressed, type SolveCase } from '@cfd/shared'
import { parseJsonc } from '../formats/casejsonc.js'
import { boxMesh } from '../formats/fullBox.js'
import { dictEntries, jsoncEntries, withPressureChanges, type Placed } from '../formats/solveEntries.js'
import { writeWorkspaceFile } from '../workspace/fs.js'
import { errorMessage, fail, okResult, type ToolContext, type ToolResult } from './context.js'
import { resolveTool } from './paths.js'
import { findCasePolyMesh, polymeshPathOf } from './polymeshCase.js'

const sha1 = (text: string) => createHash('sha1').update(text).digest('hex')
const SOLUTION = 'system/fvSolution'
const CYCLIC = 'it has a cyclic pair of patches, which cartesianMG does not take'
type Say = { pointer: string; message: string }

/** The programs of the list that take the word on p. */
const takers = (drivers: readonly string[]) => drivers.filter((d) => getBinary(d)?.cartesianMG === 'p')

/** What the check of a .jsonc says of cartesianMG; the mesh of a polymesh case is looked at. */
export async function jsoncMgFaults(json: unknown, model: string | null, relPath: string, root: string): Promise<{ faults: MgFault[]; unsure: MgFault[] }> {
  const out = mgFaults(jsoncSolves(json, model))
  const at = out.unsure.length ? polymeshPathOf(json) : null
  const dir = at === null ? null : (await findCasePolyMesh(at, relPath, root).catch(() => null))?.abs
  return dir && (await boxMesh(dir))?.box ? { ...out, unsure: [] } : out
}

const withoutComments = (text: string) => text.replace(/\/\*[\s\S]*?\*\/|\/\/.*/g, '')
interface Folder { text: string; placed: Placed; of: SolveCase; cells: [number, number, number] | null; drivers: string[] }
async function readFolder(abs: string, drivers: readonly string[], model: string | null): Promise<Folder | null> {
  const bytes = await fsp.readFile(path.join(abs, SOLUTION)).catch(() => null)
  if (bytes === null) return null
  const text = bytes.toString('utf8')
  const radiation = withoutComments(await fsp.readFile(path.join(abs, 'constant', 'radiationProperties'), 'utf8').catch(() => ''))
  const p1 = /^\s*radiationModel\s+P1\s*;/m.test(radiation)
  const placed = dictEntries(text)
  // Written back as UTF-8, a file in another code page would lose its bytes.
  if (!Buffer.from(text, 'utf8').equals(bytes)) placed.unread = true
  const mesh = await boxMesh(path.join(abs, 'constant', 'polyMesh'))
  return {
    text, placed, cells: mesh?.cells ?? null,
    // ofgpu-buoyant refuses radiation P1, and G is ofgpu-lowmach's alone.
    drivers: takers(drivers).filter((d) => !p1 || d === 'ofgpu-lowmach'),
    of: { entries: placed.entries, program: 'lowmach', mesh: mesh?.cyclic ? CYCLIC : mesh?.box ? null : undefined, reads: solveFields(model, { p1, directions: /^\s*radiationModel\s+fvDOM\s*;/m.test(radiation) && !/^\s*solver\s+sweep\s*;/m.test(radiation) }) },
  }
}

/** What the check of a folder says: the same of its system/fvSolution. */
export async function folderPressure(abs: string, drivers: readonly string[], model: string | null): Promise<{ errors: Say[]; warnings: Say[] }> {
  const f = await readFolder(abs, drivers, model)
  if (!f?.drivers.length) return { errors: [], warnings: [] }
  const { faults, unsure } = mgFaults(f.of)
  const phi = f.placed.entries.filter((e) => e.preconditioner === CARTESIAN_MG && e.match === 'Phi' && e.exact)
  const warnings = [...unsure, ...phi.map((e) => ({ pointer: `${e.at}/preconditioner`, message: "ofgpu-buoyant refuses it for the potential flow it starts from: cartesianMG preconditions the pressure (p, p_rgh) and P1's G only (SPEC-LIT 20.18)" }))]
  const found = faults.length || !f.cells ? null : offerOf(f.of, f.placed, f.cells)
  if (found) warnings.push(told(found.changes, f.placed, found.count))
  return { errors: faults, warnings }
}

/** The change that is offered. In a row of cells DIC is exact already. */
function offerOf(of: SolveCase, placed: Placed, cells: readonly number[]): { changes: PressureChange[]; count: number } | null {
  if (of.mesh !== null || placed.unread || cells.length !== 3 || !cells.every((n) => n > 0) || cells.filter((n) => n > 1).length < 2) return null
  const changes = pressureChanges(of)
  return changes.length ? { changes, count: cells[0] * cells[1] * cells[2] } : null
}

/** One sentence for the assistant, with the entries to change. */
function told(changes: readonly PressureChange[], placed: Placed, count: number): Say {
  const e = placed.entries[changes[0].entry]
  const edits = changes.map((c) => (c.own ? `an entry of its own for ${c.field} before ${placed.entries[c.entry].at}, with the tolerances of that one` : `${placed.entries[c.entry].at}`))
  return {
    pointer: `${e.at}/preconditioner`,
    message: `the mesh is a full box of cells, so the pressure can be solved faster by preconditioner "${CARTESIAN_MG}" with solver "PCG"${count >= MG_MANY_CELLS ? ': about 3 to 7 times faster an iteration on large meshes' : ''}, and still to the tolerance in the file (a steady run that has not converged, or a flow that never settles, may still part from the run with DIC). Offer it and change it only if the user agrees: ${edits.join('; ')}. Not for a run with -graph, which refuses it in every program but ofgpu-vof, or with -rigidBody, where it is untried (SPEC-LIT 20.18)`,
  }
}

interface Jsonc { of: SolveCase; placed: Placed; cells: number[]; drivers: string[] }
async function readJsonc(text: string, model: string | null, relPath: string, root: string, drivers: readonly string[]): Promise<Jsonc | null> {
  const { json, errors } = parseJsonc(text)
  // On a mesh that moves it has not been tried.
  if (errors.length || (json as { motion?: unknown } | null)?.motion) return null
  const of = jsoncSolves(json, model)
  const mesh = (json as { mesh?: { cells?: unknown } } | null)?.mesh
  let cells = Array.isArray(mesh?.cells) ? mesh.cells.map(Number) : []
  const at = of.mesh === undefined && pressureChanges(of).length ? polymeshPathOf(json) : null
  const dir = at === null ? null : (await findCasePolyMesh(at, relPath, root).catch(() => null))?.abs
  const found = dir ? await boxMesh(dir) : null
  if (found?.box && !found.cyclic) [of.mesh, cells] = [null, found.cells!]
  return { of, placed: jsoncEntries(text), cells, drivers: takers(drivers) }
}

/** The offer in the check of a .jsonc that nothing is wrong with. */
export async function jsoncPressureWarning(text: string, model: string | null, relPath: string, root: string, drivers: readonly string[]): Promise<Say[]> {
  const c = takers(drivers).length ? await readJsonc(text, model, relPath, root, drivers) : null
  const found = c && offerOf(c.of, c.placed, c.cells)
  return found ? [told(found.changes, c.placed, found.count)] : []
}

/** The text of a new case with cartesianMG where it is offered; the text itself where not. */
export async function withFastPressure(text: string, model: string | null, relPath: string, root: string, drivers: readonly string[]): Promise<string> {
  const c = takers(drivers).length ? await readJsonc(text, model, relPath, root, drivers) : null
  const found = c && offerOf(c.of, c.placed, c.cells)
  return found ? withPressureChanges(text, c.placed, found.changes) : text
}

/** A folder that a preset has just made for these programs: true where its fvSolution has been given the word. */
export async function presetFastPressure(root: string, dirRel: string, kind: string): Promise<boolean> {
  const drivers = takers(MESH_PRESETS.find((p) => p.kind === kind)?.solvers ?? [])
  const f = drivers.length ? await readFolder(path.join(root, dirRel), drivers, null).catch(() => null) : null
  const found = f?.cells && offerOf(f.of, f.placed, f.cells)
  if (!found) return false
  await writeWorkspaceFile(root, { path: path.posix.join(dirRel, SOLUTION), content: withPressureChanges(f.text, f.placed, found.changes), baseHash: sha1(f.text) })
  return true
}

type Judge = (rel: string) => Promise<{ ok: boolean; drivers: string[]; model: string | null }>
async function find(rel: string, root: string, judge: Judge): Promise<{ offer: PressureOffer; before: string; after: string } | null> {
  const abs = path.resolve(root, rel)
  const { ok, drivers, model } = await judge(rel)
  if (!ok || !takers(drivers).length) return null
  const folder = !isJsonCase(rel)
  const text = folder ? null : await fsp.readFile(abs, 'utf8')
  const c = text === null ? await readFolder(abs, drivers, model) : await readJsonc(text, model, rel, root, drivers)
  const found = c?.cells && c.drivers.length ? offerOf(c.of, c.placed, c.cells) : null
  if (!c || !found) return null
  const before = text ?? (c as Folder).text
  return {
    before, after: withPressureChanges(before, c.placed, found.changes),
    offer: { file: folder ? path.posix.join(rel, SOLUTION) : rel, hash: sha1(before), fields: pressureChanges(c.of).map((x) => x.field), cells: found.count, drivers: c.drivers },
  }
}

/** The offer for the page of a case; null data where there is none. */
export async function readPressureOffer(input: string, ctx: ToolContext, judge: Judge): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input, { mustExist: true })
  if (!r.ok) return r.result
  try {
    return okResult({ offer: (await find(r.path.rel, ctx.workspaceRoot, judge))?.offer ?? null })
  } catch (err) {
    return fail('NOT_A_CASE', errorMessage(err))
  }
}

/** The button: the entry of p, and of G with P1, in the file as the person saw it. */
export async function pressPressure(input: { path: string; hash: string }, ctx: ToolContext, judge: Judge): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input.path, { mustExist: true })
  if (!r.ok) return r.result
  const found = await find(r.path.rel, ctx.workspaceRoot, judge)
  if (!found || found.offer.hash !== input.hash) return fail('CONFLICT', `${found?.offer.file ?? r.path.rel} was changed since it was looked at: open the case again`)
  const { file } = found.offer
  await writeWorkspaceFile(ctx.workspaceRoot, { path: file, content: found.after, baseHash: input.hash })
  ctx.hub.broadcast({ t: 'fs.changed', paths: [file] })
  const out: PressurePressed = { file, hash: sha1(found.after), before: found.before }
  return okResult(out, { diff: { path: file, before: found.before, after: found.after, applied: true } })
}
