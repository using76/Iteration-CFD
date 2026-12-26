// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// What a case says about its probes, forces and averages before a run (GUI-13): the programs that would take them and
// the fields they solve, the walls, the mesh's box, and with these what would be refused.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { getModel, monitorCarries, monitorEmpty, monitorFaults, monitorProgram, readMonitor, takesMonitor, type MonitorFacts, type MonitorNote, type MonitorPatch, type MonitorProgramName, type MonitorSpec } from '@cfd/shared'
import { parseBoundaryText } from '../formats/polymesh.js'
import { findCasePolyMesh, polymeshPathOf, readCaseBoundary, ruleMatches } from './polymeshCase.js'

type Json = Record<string, unknown>
const isObj = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v)
const obj = (v: unknown): Json => (isObj(v) ? v : {})
const text = (v: unknown): string | null => (typeof v === 'string' ? v : null)

/** A larger file of points is left to the program, which reads it anyway. */
const POINTS_MAX = 24 * 1024 * 1024
type Box = NonNullable<MonitorFacts['box']>
const boxes = new Map<string, { stamp: string; box: Box | null }>()
/** The box of a polyMesh's points, which holds that of its face centres: a point outside it is outside the mesh. */
async function pointsBox(dir: string): Promise<Box | null> {
  const file = path.join(dir, 'points')
  const s = await fsp.stat(file).catch(() => null)
  if (!s || s.size > POINTS_MAX) return null
  const stamp = `${s.size} ${s.mtimeMs}`
  const old = boxes.get(file)
  if (old?.stamp === stamp) return old.box
  const body = await fsp.readFile(file, 'latin1')
  const box: Box = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] }
  if (!/format\s+binary/.test(body.slice(0, 2000)))
    for (const m of body.matchAll(/\(\s*(\S+)\s+(\S+)\s+(\S+?)\s*\)/g))
      for (let k = 0; k < 3; k++) {
        const v = Number(m[k + 1])
        if (v < box.min[k]) box.min[k] = v
        if (v > box.max[k]) box.max[k] = v
      }
  const found = box.min.every(Number.isFinite) && box.max.every(Number.isFinite) ? box : null
  if (boxes.size > 16) boxes.clear()
  boxes.set(file, { stamp, box: found })
  return found
}

const three = (v: unknown): v is number[] => Array.isArray(v) && v.length === 3 && v.every((x) => typeof x === 'number' && Number.isFinite(x))
/** Those that solve the flow come before those that hold it still. */
const programs = (drivers: readonly string[], q: Parameters<typeof monitorProgram>[1]) => drivers.filter(takesMonitor).map((n) => monitorProgram(n as MonitorProgramName, q)).sort((a, b) => Number(a.steadyBy === 'program') - Number(b.steadyBy === 'program'))

/** Of a .jsonc case. `drivers` are the programs that would run it. */
export async function jsoncFacts(json: unknown, rel: string, root: string, drivers: readonly string[]): Promise<MonitorFacts> {
  const top = obj(json)
  const [mesh, vof, rules] = [obj(top.mesh), obj(top.vof), Array.isArray(top.patches) ? top.patches : []]
  const kindOf = (name: string) => text(obj(rules.find((r) => ruleMatches(r, name))).kind)
  let patches: MonitorPatch[] | null = null
  let box: Box | null = null
  const meshPath = polymeshPathOf(json)
  if (meshPath !== null) {
    patches = await readCaseBoundary(meshPath, rel, root).then((b) => b.patches.map((p) => {
      const kind = kindOf(p.name)
      return { name: p.name, type: p.type, carries: monitorCarries(p.type) && (kind === null || monitorCarries(kind)) }
    }), () => null)
    const at = await findCasePolyMesh(meshPath, rel, root).catch(() => null)
    box = at?.abs ? await pointsBox(at.abs) : null
  } else if (mesh.kind === 'cartesian') {
    // As the mesher lays them: side by side, an opening before the side it is cut from (rust/src/blockgen.rs build_patches).
    const regions = (Array.isArray(mesh.regions) ? mesh.regions : []).map(obj)
    const names = ['xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax'].flatMap((on) => [...regions.filter((r) => r.on === on).map((r) => text(r.name)), text(obj(mesh.boundaries)[on])]).filter((n): n is string => n !== null && n !== '')
    const pairs = new Set((Array.isArray(mesh.cyclic) ? mesh.cyclic : []).flatMap((c) => [obj(c).a, obj(c).b]))
    patches = [...new Set(names)].map((name) => {
      const type = pairs.has(name) ? 'cyclic' : (kindOf(name) ?? 'patch')
      return { name, type, carries: monitorCarries(type) }
    })
    const { min, max } = obj(mesh.bounds)
    // A wedge or a sector turns the box about an axis: only the program has those points.
    if (three(min) && three(max) && !mesh.wedge && !mesh.sector) box = { min, max }
  }
  const ddt = text(obj(top.numerics).ddt)
  const model = text(obj(top.turbulence).model)
  const [liquid] = Array.isArray(vof.phases) ? vof.phases : []
  const steady = ddt === 'steadyState' || ddt === 'localEuler'
  return {
    programs: programs(drivers, { model, steady, liquid: text(obj(liquid).name), temperature: obj(top.initial).T !== undefined, dust: isObj(top.dust) }),
    patches, box, moving: top.motion !== undefined && top.motion !== null, vent: top.vent !== undefined && top.vent !== null, twoPhase: isObj(top.vof),
  }
}

/** Of a case that is a folder of dictionaries. */
export async function foamFacts(abs: string, drivers: readonly string[], model: string | null): Promise<MonitorFacts> {
  const read = (...p: string[]) => fsp.readFile(path.join(abs, ...p), 'utf8').catch(() => '')
  const boundary = await read('constant', 'polyMesh', 'boundary')
  let patches: MonitorPatch[] | null = null
  try {
    if (boundary) patches = parseBoundaryText(boundary).map((p) => ({ name: p.name, type: p.type, carries: monitorCarries(p.type) }))
  } catch {
    // The program says what is wrong with the file.
  }
  const zero = await fsp.readdir(path.join(abs, '0')).catch(() => [] as string[])
  const ddt = /ddtSchemes\s*\{[^}]*?default\s+(\w+)/.exec(await read('system', 'fvSchemes'))?.[1]
  const liquid = zero.find((f) => f.startsWith('alpha.'))?.slice(6) ?? /^\s*phases\s*\(\s*(\S+)/m.exec((await read('constant', 'transportProperties')) + (await read('constant', 'physicalProperties')))?.[1] ?? null
  return {
    programs: programs(drivers, { model: model && getModel(model) ? model : null, steady: ddt === 'steadyState' || ddt === 'localEuler', liquid, temperature: zero.includes('T') }),
    patches, box: await pointsBox(path.join(abs, 'constant', 'polyMesh')), moving: false, vent: false, twoPhase: liquid !== null,
  }
}

/**
 * The refusals of a case as it is written, whatever starts it: none where one of its programs takes the blocks, and then
 * the others are named with their reason.
 */
export function caseMonitorNotes(spec: MonitorSpec, facts: MonitorFacts, only: string | null = null): { errors: MonitorNote[]; not: Array<{ program: string; why: MonitorNote }> } {
  if (monitorEmpty(spec)) return { errors: [], not: [] }
  const list = facts.programs.filter((p) => only === null || p.name === only)
  if (!list.length) return { errors: monitorFaults(spec, facts, null), not: [] }
  const each = list.map((p) => ({ p, faults: monitorFaults(spec, facts, p) }))
  if (each.every((e) => e.faults.length)) return { errors: each[0].faults, not: [] }
  return { errors: [], not: each.flatMap((e) => (e.faults.length ? [{ program: e.p.name, why: e.faults[0] }] : [])) }
}

const NO_PROGRAM = 'no program that runs this case takes output.probes, output.forces or output.average'
const FAST = 'ofgpu-ultrafast refuses a case that holds `output`; it has vof.loads and vof.pressurePoints of its own'

/** For the case checks: the blocks of `output` in a .jsonc case; `fast` when ofgpu-ultrafast alone runs it. */
export async function monitorChecks(json: unknown, rel: string, root: string, drivers: readonly string[]): Promise<{ errors: Array<{ pointer: string; message: string }>; warnings: Array<{ pointer: string; message: string }>; not: string[] }> {
  const output = isObj(json) ? json.output : undefined
  if (!isObj(output)) return { errors: [], warnings: [], not: [] }
  const fast = drivers.filter((d) => d.startsWith('ofgpu-ultrafast'))
  const warnings = fast.length ? [{ pointer: '/output', message: FAST }] : []
  const { spec, wrong } = readMonitor(output)
  // What does not read is the schema's to say.
  if (wrong !== null || monitorEmpty(spec)) return { errors: [], warnings, not: fast }
  const facts = await jsoncFacts(json, rel, root, drivers)
  if (drivers.length && !facts.programs.length) return { errors: [{ pointer: '/output', message: fast.length === drivers.length ? FAST : NO_PROGRAM }], warnings: [], not: fast }
  const { errors, not } = caseMonitorNotes(spec, facts)
  return {
    errors: errors.map((n) => ({ pointer: n.pointer, message: n.en })),
    warnings: [...warnings, ...not.map((n) => ({ pointer: n.why.pointer, message: `${n.program} would refuse it: ${n.why.en}` }))],
    not: [...fast, ...not.map((n) => n.program)],
  }
}
