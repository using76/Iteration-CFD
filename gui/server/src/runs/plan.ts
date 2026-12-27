// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// How large a run is before it starts (GUI-15): its cells, how many steps or iterations it will do as its program counts them
// (rust/src/bin/*.rs), and what else a step's time goes by. The time told before a run is made of this and of earlier runs.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { getBinary, governing, isJsonCase, jsoncSolves, type SolveEntry, type StartRunRequest } from '@cfd/shared'
import { readCaseJsonc } from '../formats/casejsonc.js'
import { readOwnerHeaderNote } from '../formats/polymesh.js'
import { dictEntries } from '../formats/solveEntries.js'
import { findCasePolyMesh, polymeshPathOf } from '../tools/polymeshCase.js'

export interface RunPlan {
  cells: number | null
  /** Null where the case alone does not say: a step that adapts, a run that goes on from a checkpoint. */
  steps: number | null
  /** Of a data-centre case, which begins its count anew for each supply temperature: the iterations of one solve. */
  each: number | null
  steady: boolean
  /** Its program stops once it converges. */
  atMost: boolean
  kind: string
}
type Json = Record<string, unknown>
const obj = (v: unknown): Json => (typeof v === 'object' && v !== null && !Array.isArray(v) ? (v as Json) : {})
const above = (v: unknown): number | null => (Number(v) > 0 && Number.isFinite(Number(v)) ? Number(v) : null)

/** Those that count up to the case's endTime where it is steady, and stop once they converge. */
const COUNTING = new Set(['ofgpu-k-epsilon', 'ofgpu-k-omega', 'ofgpu-sa', 'ofgpu-plume', 'ofgpu-buoyant', 'ofgpu-compressible'])
/** Those that are transient by -endTime alone, whatever the case has. */
const BY_FLAG = new Set(['ofgpu-plume', 'ofgpu-buoyant', 'ofgpu-lowmach'])
/** Blocks that cost a step something. */
const PHYSICS = ['species', 'chemistry', 'combustion', 'parcels', 'dust', 'motion', 'vent']
/** Options that change how long a run is or what it writes, not how fast a step goes. */
const NO_COST = /^-(iters|endTime|deltaT|check|reportEvery|write\w*|noWrite|output|restart\w*|permissive|csv|json|quiet|histor\w+|snapshot\w*|vdb|nvdb|usda|probe|monitor|mean)$/

interface Read { precon: string | null; cells: number | null; endTime: number | null; deltaT: number | null; steady: boolean; physics: string[]; json: Json | null }

/** What the pressure is solved with; DIC is not told, as the speeds kept before it was looked at do not. */
function preconOf(entries: readonly SolveEntry[]): string | null {
  const p = entries[governing(entries, 'p')]?.preconditioner ?? null
  return p === 'DIC' ? null : p
}

async function readJson(abs: string, rel: string, root: string): Promise<Read> {
  const json = obj((await readCaseJsonc(abs, rel)).json)
  const [mesh, run, rad, turb, alg] = [obj(json.mesh ?? json.room), obj(json.run), obj(json.radiation), obj(json.turbulence), obj(obj(json.numerics).algorithm)]
  const at = polymeshPathOf(json)
  const dir = at === null ? null : (await findCasePolyMesh(at, rel, root)).abs
  const cells = dir ? ((await readOwnerHeaderNote(dir)).nCells ?? null) : Array.isArray(mesh.cells) ? above(mesh.cells.reduce((n: number, v) => n * Number(v), 1)) : null
  const ddt = obj(json.numerics).ddt
  return {
    precon: preconOf(jsoncSolves(json, null).entries), cells, endTime: above(run.endTime), deltaT: above(run.deltaT), steady: ddt === 'steadyState' || ddt === 'localEuler', json,
    physics: [String(turb.model ?? 'laminar'), ...(['correctors', 'outerCorrectors'].flatMap((k) => (alg[k] ? [`${k} ${String(alg[k])}`] : []))), ...PHYSICS.filter((k) => json[k] !== undefined && json[k] !== null).map((k) => (Array.isArray(json[k]) ? `${k} ${(json[k] as unknown[]).length}` : k)), ...(rad.model ? [`radiation ${[rad.model, rad.quadrature, rad.solver, rad.directionsPerStep, rad.every].filter(Boolean).join(' ')}`] : [])],
  }
}

async function readFolder(abs: string): Promise<Read> {
  const read = async (...p: string[]) => (await fsp.readFile(path.join(abs, ...p), 'utf8').catch(() => '')).replace(/\/\*[\s\S]*?\*\/|\/\/.*/g, '')
  const [control, schemes, solution, rad, turb] = [await read('system', 'controlDict'), await read('system', 'fvSchemes'), await read('system', 'fvSolution'), await read('constant', 'radiationProperties'), await read('constant', 'momentumTransport')]
  const word = (text: string, key: string) => new RegExp(`(?:^|[;{}\\n])\\s*${key}\\s+([^\\s;]+)\\s*;`).exec(text)?.[1]
  const ddt = /ddtSchemes\s*\{[^}]*?default\s+(\w+)/.exec(schemes)?.[1]
  const model = word(rad, 'radiationModel')
  return {
    precon: preconOf(dictEntries(solution).entries), cells: (await readOwnerHeaderNote(path.join(abs, 'constant', 'polyMesh')).catch(() => ({}) as Record<string, number>)).nCells ?? null,
    endTime: above(word(control, 'endTime')), deltaT: above(word(control, 'deltaT')), steady: ddt === undefined || ddt === 'steadyState' || ddt === 'localEuler', json: null,
    physics: [word(turb, 'model') ?? 'laminar', ...['nCorrectors', 'nOuterCorrectors'].flatMap((k) => (word(solution, k) ? [`${k} ${word(solution, k)}`] : [])), ...(model && model !== 'none' ? [`radiation ${[model, word(rad, 'quadrature'), word(rad, 'solver')].filter(Boolean).join(' ')}`] : [])],
  }
}

/** How often a data-centre case is solved: once, and once for each supply temperature (rust/src/bin/datacentre.rs). */
function solves(json: Json): number {
  const sweep = obj(json.metrics).supplyTemperatureSweep
  const [from, to, by] = Array.isArray(sweep) ? sweep.map(Number) : []
  return 1 + (by ? Math.floor((to - from) / by + 1e-6) + 1 : 0)
}

/** Null for a program that has no pace, for a tank's (tankCost tells those), and for a case that cannot be read. */
export async function runPlan(root: string, q: { binary: string; casePath: string | null; args: StartRunRequest['args']; precision?: string | null }): Promise<RunPlan | null> {
  const { binary, casePath, args } = q
  const room = binary === 'ofgpu-datacentre'
  if (!casePath || !(room || COUNTING.has(binary) || BY_FLAG.has(binary))) return null
  const abs = path.resolve(root, casePath)
  const c = await (isJsonCase(casePath) ? readJson(abs, casePath, root) : readFolder(abs)).catch(() => null)
  if (!c) return null
  const flag = (name: string) => above(args.find((a) => a.flag === name)?.value)
  const [end, dt, iters] = [flag('-endTime'), flag('-deltaT') ?? c.deltaT, flag('-iters')]
  const timed = BY_FLAG.has(binary) && end !== null
  const steady = room || (BY_FLAG.has(binary) ? !timed : c.steady)
  const byCase = c.endTime === null ? 1000 : c.steady ? Math.floor(c.endTime) : c.deltaT && Math.floor(c.endTime / c.deltaT + 0.5)
  const each = room ? above(obj(c.json!.run).iterations) : null
  const steps = room ? each && each * solves(c.json!) : timed ? (args.some((a) => a.flag === '-restartFrom') ? null : dt && Math.max(1, Math.round(end / dt))) : (iters ?? (COUNTING.has(binary) ? byCase : 1000))
  // The kind is kept with the speed of the run, where no path belongs.
  const isPath = (name: string) => getBinary(binary)?.flags.find((f) => f.name === name)?.type === 'path'
  const options = args.filter((a) => !NO_COST.test(a.flag)).map((a) => (isPath(a.flag) ? a.flag : `${a.flag} ${String(a.value)}`)).sort()
  return {
    cells: c.cells, steps, each, steady, atMost: steady && COUNTING.has(binary),
    kind: [q.precision ?? 'double', steady ? 'steady' : 'transient', ...c.physics, ...(c.precon && getBinary(binary)?.cartesianMG === 'p' ? [`p ${c.precon}`] : []), ...options].join(' '),
  }
}
