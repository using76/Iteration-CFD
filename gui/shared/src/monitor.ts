// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Values at points, forces on walls and averages over time (GUI-13; SPEC-LIT §166): the three blocks as a person sets
// them, the few edits that write them, what the program would refuse, and what the columns of its two tables are.
import { getModel } from './registry'
import { isObj, type Json } from './tankJson'

/** The columns' names take letters, digits and `_`. */
export const MONITOR_NAME = /^[A-Za-z0-9_]+$/
/** The blocks of a case that is written as dictionaries lie in this file of its folder, given to the program with -monitor. */
export const MONITOR_FILE = 'monitor.jsonc'

export interface MonitorProbe {
  name: string
  point: number[]
  fields: string[]
  /** Steps between rows. */
  interval: number
}
export interface MonitorReference {
  U: number
  area: number
  length: number
  rho: number
  drag: number[]
  lift: number[]
}
export interface MonitorForce {
  name: string
  patches: string[]
  about: number[]
  pressure: string
  interval: number
  reference: MonitorReference | null
}
export interface MonitorAverage {
  from: number
  fields: string[]
  variance: boolean
}
export interface MonitorSpec {
  probes: MonitorProbe[]
  forces: MonitorForce[]
  average: MonitorAverage | null
}
export const NO_MONITOR: MonitorSpec = { probes: [], forces: [], average: null }
export const monitorEmpty = (s: MonitorSpec): boolean => !s.probes.length && !s.forces.length && !s.average

export interface MonitorEdit {
  path: Array<string | number>
  /** undefined takes the key away. */
  value: unknown
}
export interface MonitorNote {
  /** Of the case as a whole; in a -monitor file the leading /output is left out by who reads it. */
  pointer: string
  en: string
  ko: string
}

// ---------------------------------------------------------------------------
// Read and write
// ---------------------------------------------------------------------------

const numbers = (v: unknown): v is number[] => Array.isArray(v) && v.every((x) => typeof x === 'number')
const strings = (v: unknown): v is string[] => Array.isArray(v) && v.every((x) => typeof x === 'string')
const num = (v: unknown): v is number => typeof v === 'number'
/** Its keys are those named and no other. */
const only = (o: Json, keys: readonly string[]) => Object.keys(o).every((k) => keys.includes(k))
const steps = (v: unknown): number | null => (v === undefined || v === null ? 1 : num(v) && Number.isInteger(v) && v >= 0 ? v : null)

function probe(v: unknown): MonitorProbe | null {
  if (!isObj(v) || !only(v, ['name', 'point', 'fields', 'interval'])) return null
  const interval = steps(v.interval)
  return typeof v.name === 'string' && numbers(v.point) && strings(v.fields) && interval !== null ? { name: v.name, point: v.point, fields: v.fields, interval } : null
}
function force(v: unknown): MonitorForce | null {
  if (!isObj(v) || !only(v, ['name', 'patches', 'about', 'centre', 'pressure', 'interval', 'reference']) || (v.about !== undefined && v.centre !== undefined)) return null
  const [interval, about, r] = [steps(v.interval), v.about ?? v.centre, v.reference ?? null]
  if (typeof v.name !== 'string' || !strings(v.patches) || !numbers(about) || interval === null) return null
  if (v.pressure !== undefined && v.pressure !== null && typeof v.pressure !== 'string') return null
  let reference: MonitorReference | null = null
  if (r !== null) {
    if (!isObj(r) || !only(r, ['U', 'area', 'length', 'rho', 'drag', 'lift']) || !num(r.U) || !num(r.area) || !num(r.length) || !num(r.rho) || !numbers(r.drag) || !numbers(r.lift)) return null
    reference = { U: r.U, area: r.area, length: r.length, rho: r.rho, drag: r.drag, lift: r.lift }
  }
  return { name: v.name, patches: v.patches, about, pressure: typeof v.pressure === 'string' ? v.pressure : 'full', interval, reference }
}

/** The three blocks of `output`, or of a -monitor file's top; `wrong` names the first that does not read. */
export function readMonitor(block: unknown): { spec: MonitorSpec; wrong: string | null } {
  const o = isObj(block) ? block : {}
  const spec: MonitorSpec = { probes: [], forces: [], average: null }
  for (const [key, one] of [['probes', probe], ['forces', force]] as const) {
    const list = o[key] ?? []
    if (!Array.isArray(list)) return { spec: NO_MONITOR, wrong: key }
    for (let i = 0; i < list.length; i++) {
      const q = one(list[i])
      if (!q) return { spec: NO_MONITOR, wrong: `${key}/${i}` }
      ;(spec[key] as unknown[]).push(q)
    }
  }
  const a = o.average ?? null
  if (a !== null) {
    if (!isObj(a) || !only(a, ['from', 'fields', 'variance']) || !strings(a.fields) || (a.from !== undefined && !num(a.from)) || (a.variance !== undefined && typeof a.variance !== 'boolean')) return { spec: NO_MONITOR, wrong: 'average' }
    spec.average = { from: (a.from as number | undefined) ?? 0, fields: a.fields, variance: a.variance === true }
  }
  return { spec, wrong: null }
}

const probeJson = (p: MonitorProbe): Json => ({ name: p.name, point: p.point, fields: p.fields, ...(p.interval === 1 ? {} : { interval: p.interval }) })
const forceJson = (f: MonitorForce): Json => ({ name: f.name, patches: f.patches, about: f.about, ...(f.pressure === 'full' ? {} : { pressure: f.pressure }), ...(f.interval === 1 ? {} : { interval: f.interval }), ...(f.reference ? { reference: { ...f.reference } } : {}) })
const averageJson = (a: MonitorAverage): Json => ({ from: a.from, fields: a.fields, variance: a.variance })

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

/** The keys of one entry that changed; an entry's `centre` stays that. */
function entryEdits(at: Array<string | number>, raw: unknown, was: Json, now: Json): MonitorEdit[] {
  const file = isObj(raw) ? raw : {}
  return [...new Set([...Object.keys(was), ...Object.keys(now)])].flatMap((k): MonitorEdit[] => {
    if (same(was[k], now[k])) return []
    const key = k === 'about' && file.centre !== undefined ? 'centre' : k
    if (k === 'reference' && isObj(was[k]) && isObj(now[k])) return entryEdits([...at, key], file[key], was[k], now[k])
    return [{ path: [...at, key], value: now[k] }]
  })
}

/**
 * What to write so that the blocks at `at` become `next`: nothing where nothing changed, and of a changed entry its
 * changed keys alone, so that the comments of the rest stay. `json` is the whole file.
 */
export function monitorEdits(json: unknown, next: MonitorSpec, at: readonly string[]): MonitorEdit[] {
  const block = at.reduce<unknown>((o, k) => (isObj(o) ? o[k] : undefined), json)
  const { spec: was, wrong } = readMonitor(block)
  if (wrong !== null) throw new Error(`${[...at, wrong].join('/')} does not read as the program's own key`)
  const raw = isObj(block) ? block : {}
  const out: MonitorEdit[] = []
  const lists: Array<['probes' | 'forces', Json[], Json[]]> = [
    ['probes', was.probes.map(probeJson), next.probes.map(probeJson)],
    ['forces', was.forces.map(forceJson), next.forces.map(forceJson)],
  ]
  for (const [key, old, now] of lists) {
    if (same(old, now)) continue
    if (!now.length) {
      out.push({ path: [...at, key], value: undefined })
      continue
    }
    if (!old.length) {
      out.push({ path: [...at, key], value: now })
      continue
    }
    const list = raw[key] as unknown[]
    // Of as many entries as before each is itself, renamed or not; else those whose names are gone are taken out.
    const names = new Set(now.map((e) => e.name))
    const kept = old.length === now.length ? old.map((_, i) => i) : old.flatMap((e, i) => (names.has(e.name) ? [i] : []))
    const inOrder = old.length === now.length || kept.every((i, k) => old[i].name === now[k]?.name)
    if (!inOrder) {
      out.push({ path: [...at, key], value: now })
      continue
    }
    for (let i = old.length - 1; i >= 0; i--) if (!kept.includes(i)) out.push({ path: [...at, key, i], value: undefined })
    kept.forEach((i, k) => out.push(...entryEdits([...at, key, k], list[i], old[i], now[k])))
    for (let k = kept.length; k < now.length; k++) out.push({ path: [...at, key, k], value: now[k] })
  }
  const [a, b] = [was.average && averageJson(was.average), next.average && averageJson(next.average)]
  if (!same(a, b)) {
    if (a && b) out.push(...entryEdits([...at, 'average'], raw.average, a, b))
    else out.push({ path: [...at, 'average'], value: b ?? undefined })
  }
  // A block that held these alone goes with them: an empty `output` would ask for whole fields.
  if (at.length && out.length && monitorEmpty(next) && Object.keys(raw).every((k) => ['probes', 'forces', 'average'].includes(k)) && isObj(block)) return [{ path: [...at], value: undefined }]
  return out
}

// ---------------------------------------------------------------------------
// The programs that take the blocks, and what they solve for a case
// ---------------------------------------------------------------------------

export const MONITOR_PROGRAMS = ['ofgpu-lowmach', 'ofgpu-vof', 'ofgpu-compressible', 'ofgpu-buoyant', 'ofgpu-k-epsilon', 'ofgpu-k-omega', 'ofgpu-sa'] as const
export type MonitorProgramName = (typeof MONITOR_PROGRAMS)[number]
export const takesMonitor = (binary: string): binary is MonitorProgramName => (MONITOR_PROGRAMS as readonly string[]).includes(binary)
/** The programs that carry a turbulence model on a velocity that stands: iterations, and no pressure. */
const FROZEN: readonly string[] = ['ofgpu-k-epsilon', 'ofgpu-k-omega', 'ofgpu-sa']

/** Those that follow time only when the run is given an end time (-endTime). */
const TIMED_BY_RUN: readonly string[] = ['ofgpu-lowmach', 'ofgpu-buoyant']

export interface MonitorProgram {
  name: MonitorProgramName
  /** What it solves for this case, `U` first. */
  fields: string[]
  /** A run is a sequence of iterations: no average. */
  steady: boolean
  /** What makes it steady: the program always is, the case's `ddt` says so, or (`run`, not steady then) a run without -endTime would be. */
  steadyBy: 'program' | 'case' | 'run' | null
  /** False: friction alone. */
  pressure: boolean
  /** The force is per density, m^4/s^2. */
  perDensity: boolean
}
export interface MonitorPatch {
  name: string
  type: string
  /** False: the program takes no force on it. */
  carries: boolean
}
export interface MonitorFacts {
  programs: MonitorProgram[]
  patches: MonitorPatch[] | null
  /** The least box that holds the mesh; null where only the program can say. */
  box: { min: number[]; max: number[] } | null
  /** The mesh's points move in time. */
  moving: boolean
  /** A gas case with a membrane that opens. */
  vent: boolean
  /** The case has a liquid and a gas: the fast program, which may solve it, refuses the blocks. */
  twoPhase: boolean
}

/** Conditions of a patch that carry no force: SPEC-LIT §166.3. */
export const monitorCarries = (type: string): boolean => !/^(empty|wedge|cyclic|processor|mapped)/.test(type)

/** Of the closures: what `output_fields` gives (rust/src/models/coupled.rs). */
function modelFields(model: string | null): string[] {
  const m = model === null ? undefined : getModel(model)
  return [...(m?.equations ?? []), 'nut']
}

/** The fields a program has for a case: rust/src/bin/<program>.rs `monitor_view`. */
export function monitorFields(name: MonitorProgramName, q: { model: string | null; liquid?: string | null; temperature?: boolean; dust?: boolean }): string[] {
  const more = modelFields(q.model)
  switch (name) {
    case 'ofgpu-lowmach':
      return ['U', 'p', 'T', 'rho', ...more]
    case 'ofgpu-buoyant':
      return ['U', 'p', 'T', ...more]
    case 'ofgpu-vof':
      // A laminar run of this program has no closure at all, and so no nut.
      return ['U', `alpha.${q.liquid ?? 'liquid'}`, 'p_rgh', 'rho', ...(q.temperature ? ['T'] : []), ...(q.model === null || q.model === 'laminar' ? [] : more)]
    case 'ofgpu-compressible':
      return ['U', 'p', 'T', 'rho', ...(q.model === 'SpalartAllmaras' ? ['nuTilda', 'nut'] : []), ...(q.dust ? ['c'] : [])]
    case 'ofgpu-sa':
      return ['U', 'nuTilda', 'nut']
    case 'ofgpu-k-epsilon':
      return ['U', 'k', 'epsilon', 'nut']
    case 'ofgpu-k-omega':
      return ['U', 'k', 'omega', 'nut']
  }
}

export function monitorProgram(name: MonitorProgramName, q: Parameters<typeof monitorFields>[1] & { steady: boolean }): MonitorProgram {
  const frozen = FROZEN.includes(name)
  const steady = frozen || (name === 'ofgpu-compressible' && q.steady)
  return { name, fields: monitorFields(name, q), steady, steadyBy: frozen ? 'program' : TIMED_BY_RUN.includes(name) ? 'run' : steady ? 'case' : null, pressure: !frozen, perDensity: frozen || name === 'ofgpu-buoyant' }
}

// ---------------------------------------------------------------------------
// What the program would refuse, in its words
// ---------------------------------------------------------------------------

const CITE = '(SPEC-LIT §166.1)'
/** A number as Rust writes it: no exponent. */
const plain = (v: number): string => {
  const s = String(v)
  if (!/e/.test(s)) return s
  const [m, e] = s.split('e')
  const [sign, digits] = m.startsWith('-') ? ['-', m.slice(1)] : ['', m]
  const [a, b = ''] = digits.split('.')
  const n = Number(e)
  return n < 0 ? `${sign}0.${'0'.repeat(-n - 1)}${a}${b}` : `${sign}${a}${b}${'0'.repeat(n - b.length)}`
}
const at = (v: readonly number[]) => v.map(plain).join(' ')
const inside = (p: readonly number[], box: { min: number[]; max: number[] }) => p.every((v, k) => {
  // A hair wider than the box: the program's own is rounded.
  const hair = 1e-9 * Math.max(Math.abs(box.min[k]), Math.abs(box.max[k]), box.max[k] - box.min[k])
  return v >= box.min[k] - hair && v <= box.max[k] + hair
})
const three = (v: readonly number[]) => v.length === 3 && v.every(Number.isFinite)
const size = (v: readonly number[]) => Math.hypot(...v)

/**
 * What `program` refuses of the blocks before it takes a step. Not judged here, for only the program can: a point in a
 * body or in a hole of the mesh, a patch with no face, and the box where `facts.box` is null.
 */
export function monitorFaults(s: MonitorSpec, facts: MonitorFacts, program: MonitorProgram | null, run: { rigidBody?: boolean; steady?: boolean } = {}): MonitorNote[] {
  const out: MonitorNote[] = []
  const add = (pointer: string, key: string, en: string, ko: string) => out.push({ pointer: `/output/${pointer}`, en: `output.${key}: ${en}`, ko })
  if (monitorEmpty(s)) return out
  const who = program?.name ?? 'the program'
  if (facts.vent && program?.name === 'ofgpu-compressible') {
    out.push({ pointer: '/output', en: `${who}: output.probes, output.forces, output.average: a case with a vent changes its mesh when the membrane opens; use vent.probes, or leave the vent out ${CITE}`, ko: '벤트가 있는 케이스는 막이 열릴 때 격자가 바뀌어 이 측정을 받지 않습니다. vent.probes를 쓰거나 벤트를 빼세요.' })
    return out
  }
  const names = (key: 'probes' | 'forces', list: Array<{ name: string }>) => list.forEach((e, i) => {
    if (!MONITOR_NAME.test(e.name)) add(`${key}/${i}/name`, key, `"${e.name}" is not a name of letters, digits and _ ${CITE}`, `이름 "${e.name}"에는 영문자, 숫자, 밑줄(_)만 쓸 수 있습니다.`)
    else if (list.findIndex((o) => o.name === e.name) < i) add(`${key}/${i}/name`, key, `the name "${e.name}" is used twice ${CITE}`, `이름 "${e.name}"이 두 번 쓰였습니다.`)
  })
  const listed = (pointer: string, key: string, what: 'fields' | 'patches', list: string[]) => {
    const [none, twice] = what === 'fields' ? ['값을 하나 이상 고르세요.', '같은 값이 두 번 있습니다'] : ['벽을 하나 이상 고르세요.', '같은 벽이 두 번 있습니다']
    if (!list.length) add(pointer, key, `${what} names nothing ${CITE}`, none)
    list.forEach((f, i) => list.indexOf(f) < i && add(`${pointer}/${i}`, key, `${what} names "${f}" twice ${CITE}`, `${twice}: ${f}.`))
  }
  const often = (pointer: string, key: string, n: number) => {
    if (!(n >= 1)) add(pointer, key, `an interval of 0 steps; it is a whole number of steps, 1 or more ${CITE}`, '몇 단계마다 적을지는 1 이상의 정수여야 합니다.')
  }
  const known = (pointer: string, key: string, list: string[]) => program && list.forEach((f, i) => {
    if (!program.fields.includes(f)) add(`${pointer}/${i}`, `${key}.fields`, `"${f}" is not supported by ofgpu; available: ${program.fields.join(', ')} note: this run solves no field of that name ${CITE}`, `이 계산은 ${f}를 풀지 않습니다. 고를 수 있는 값: ${program.fields.join(', ')}.`)
  })
  const vector = (pointer: string, key: string, v: number[]) => {
    if (three(v)) return true
    add(pointer, key, `three finite numbers are needed ${CITE}`, 'x, y, z 세 숫자가 모두 있어야 합니다.')
    return false
  }

  const steady = run.steady ?? program?.steady ?? false
  if (s.average && steady) add('average', 'average', `${who} runs steady here, and an average over iterations is not a time average; leave the block out or give the case a transient ddt ${CITE}`, '이 계산은 시간에 따라 푸는 계산이 아니라 반복 계산이어서 시간 평균을 낼 수 없습니다. 평균을 빼거나 비정상(시간) 계산으로 바꾸세요.')
  const moving = facts.moving || run.rigidBody === true
  if (moving && (s.probes.length || s.average)) {
    const key = s.probes.length ? 'probes' : 'average'
    add(key, key, `the mesh of this ${who} run moves, and a fixed point changes its cell and a cell its place; output.forces is available on it ${CITE}`, '격자가 움직이는 계산이어서 점의 값과 시간 평균은 낼 수 없습니다. 벽이 받는 힘은 낼 수 있습니다.')
  }

  names('probes', s.probes)
  s.probes.forEach((p, i) => {
    const key = `probes.${p.name}`
    listed(`probes/${i}/fields`, key, 'fields', p.fields)
    known(`probes/${i}/fields`, key, p.fields)
    often(`probes/${i}/interval`, key, p.interval)
    if (vector(`probes/${i}/point`, `${key}.point`, p.point) && facts.box && !inside(p.point, facts.box)) {
      const { min, max } = facts.box
      add(`probes/${i}/point`, 'probes', `probe "${p.name}" at (${at(p.point)}) - lies outside the box of the mesh's boundary-face centres, (${at(min)}) to (${at(max)}) (SPEC-LIT §166.2)`, `점 "${p.name}"이 격자 밖에 있습니다. 격자는 (${at(min)})부터 (${at(max)}) m까지입니다.`)
    }
  })

  names('forces', s.forces)
  s.forces.forEach((f, i) => {
    const key = `forces.${f.name}`
    listed(`forces/${i}/patches`, key, 'patches', f.patches)
    vector(`forces/${i}/about`, `${key}.about`, f.about)
    often(`forces/${i}/interval`, key, f.interval)
    if (f.pressure !== 'full' && f.pressure !== 'solved') add(`forces/${i}/pressure`, `${key}.pressure`, `"${f.pressure}" is not supported by ofgpu; available: full, solved ${CITE}`, `압력은 "full"이나 "solved"여야 합니다 (지금 "${f.pressure}").`)
    else if (f.pressure === 'solved' && program && !program.pressure) add(`forces/${i}/pressure`, `${key}.pressure`, `"solved": ${who} solves no pressure; the friction is given without one ${CITE}`, '이 프로그램은 압력을 풀지 않습니다. 압력 선택을 "전체"로 두면 마찰만 나옵니다.')
    f.patches.forEach((name, k) => {
      const p = facts.patches?.find((q) => q.name === name)
      if (facts.patches && !p) add(`forces/${i}/patches/${k}`, `${key}.patches`, `"${name}" is not supported by ofgpu; available: ${facts.patches.map((q) => q.name).join(', ')} note: the mesh has no patch of that name ${CITE}`, `격자에 "${name}"이라는 면이 없습니다.`)
      else if (p && !p.carries) add(`forces/${i}/patches/${k}`, `${key}.patches`, `"${name}" is not supported by ofgpu note: a patch of type ${p.type} bounds nothing a force acts on (SPEC-LIT §166.3)`, `"${name}"은(는) ${p.type} 면이어서 힘을 받지 않습니다.`)
    })
    const r = f.reference
    if (!r) return
    const of = `${key}.reference`
    for (const [what, v, ko] of [['U', r.U, '기준 속도'], ['area', r.area, '기준 면적'], ['length', r.length, '기준 길이'], ['rho', r.rho, '기준 밀도']] as const) if (!(Number.isFinite(v) && v > 0)) add(`forces/${i}/reference/${what}`, of, `${what} ${plain(v)} is not above zero ${CITE}`, `${ko}는 0보다 커야 합니다.`)
    const ways = (['drag', 'lift'] as const).map((k) => {
      if (!vector(`forces/${i}/reference/${k}`, `${of}.${k}`, r[k])) return false
      if (size(r[k]) > 0) return true
      add(`forces/${i}/reference/${k}`, `${of}.${k}`, `the zero vector has no direction ${CITE}`, `${k === 'drag' ? '항력' : '양력'}의 방향을 고르세요.`)
      return false
    })
    if (ways.every(Boolean) && Math.abs(r.drag.reduce((m, v, k) => m + v * r.lift[k], 0)) / (size(r.drag) * size(r.lift)) > 1e-6) add(`forces/${i}/reference/lift`, of, `drag and lift are not at a right angle ${CITE}`, '항력과 양력의 방향은 서로 직각이어야 합니다.')
  })

  if (s.average) {
    listed('average/fields', 'average', 'fields', s.average.fields)
    known('average/fields', 'average', s.average.fields)
    if (!Number.isFinite(s.average.from)) add('average/from', 'average.from', `a finite time is needed ${CITE}`, '평균을 시작할 시각을 숫자로 적으세요.')
  }
  return out
}

// ---------------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------------

const FIELD_WORDS: Record<string, [string, string]> = {
  U: ['속도', 'velocity'], p: ['압력', 'pressure'], p_rgh: ['압력(정수압 뺀)', 'pressure less the column'], T: ['온도', 'temperature'], rho: ['밀도', 'density'], k: ['난류 운동 에너지', 'turbulent kinetic energy'], epsilon: ['난류 소산율', 'dissipation rate'],
  omega: ['난류 비소산율', 'specific dissipation rate'], nut: ['난류 점성', 'turbulent viscosity'], nuTilda: ['난류 점성 변수', 'turbulent viscosity variable'], gamma: ['간헐도', 'intermittency'], ReThetat: ['천이 레이놀즈 수', 'transition Reynolds number'], c: ['분진 농도', 'dust concentration'],
}
/** A field in the reader's words; null where only its name is known. */
export function monitorFieldWord(name: string, ko: boolean): string | null {
  if (name.startsWith('alpha.')) return ko ? '액체 비율' : 'share of liquid'
  return FIELD_WORDS[name]?.[ko ? 0 : 1] ?? null
}
/** The names of averages, `UMean`, `pVar`, `UVar_xy`: what they are, or null for any other field. */
export function averageFieldName(name: string, ko: boolean): string | null {
  const m = /^(.+?)(Mean|Var)(?:_(xx|yy|zz|xy|xz|yz))?$/.exec(name)
  if (!m || (m[3] && (m[2] !== 'Var' || m[1] !== 'U'))) return null
  const of = monitorFieldWord(m[1], ko)
  if (!of) return null
  if (m[2] === 'Mean') return ko ? `평균 ${of}` : `Mean ${of}`
  const part = m[3] ? ` ${m[3]}` : ''
  return ko ? `${of} 변동 분산${part}` : `Variance of the ${of}${part}`
}

/** m, s, kg, K of a field as the program writes it; '' for a pure number, null where it is not known. */
export function monitorUnit(field: string, program: string): string | null {
  const kinematic = program !== 'ofgpu-vof' && program !== 'ofgpu-compressible'
  if (field.startsWith('alpha.') || field === 'gamma' || field === 'ReThetat') return ''
  return { U: 'm/s', p: kinematic ? 'm²/s²' : 'Pa', p_rgh: 'Pa', T: 'K', rho: 'kg/m³', k: 'm²/s²', epsilon: 'm²/s³', omega: '1/s', nut: 'm²/s', nuTilda: 'm²/s', c: 'kg/m³' }[field] ?? null
}

// ---------------------------------------------------------------------------
// The tables
// ---------------------------------------------------------------------------

export interface MonitorStats {
  /** Rows the figures are of. */
  rows: number
  /** Over time, each row standing for the time around it; over iterations, plain. */
  mean: number
  least: { value: number; t: number }
  most: { value: number; t: number }
  last: { value: number; t: number }
  /** Null where the curve does not swing regularly, and in a steady run. */
  swing: { frequency: number; periods: number } | null
}
export interface MonitorCurve {
  /** The column in the file; a pressure part is the whole less the friction and has the name `pressure…`. */
  column: string
  /** Of a probe: the field, with x, y or z of a velocity. Of a force: Fx to Mz, Cd, Cl, Cm. */
  quantity: string
  part: 'all' | 'pressure' | 'friction' | null
  unit: string | null
  t: number[]
  v: number[]
  stats: MonitorStats | null
}
export interface MonitorEntry {
  name: string
  point: number[] | null
  patches: string[] | null
  about: number[] | null
  interval: number | null
  /** Of a force: what its pressure is. */
  pressure: 'whole' | 'solver' | 'gauge' | 'none' | null
  reference: { U: number; area: number; length: number; rho: number | null; drag: number[]; lift: number[] } | null
  /** Of a probe: fields read as the cell's own value, not between cells. */
  cellOnly: string[]
  curves: MonitorCurve[]
}
export interface MonitorTable {
  kind: 'probes' | 'forces'
  source: string
  program: string
  single: boolean
  /** The rows are iterations, not times. */
  steady: boolean
  frame: 'fixed' | 'tank' | 'walls' | null
  perDensity: boolean
  rows: number
  reached: number
  entries: MonitorEntry[]
}

/** Fewer whole periods than this say little of a frequency. */
export const MONITOR_FEW_PERIODS = 5

export interface MonitorCaseReply {
  path: string
  /** The file that holds the blocks: the case, or monitor.jsonc in its folder. */
  file: string
  dictionaries: boolean
  hash: string | null
  spec: MonitorSpec
  /** A block of the file that the page cannot show, by its place. */
  unread: string | null
  facts: MonitorFacts
  /** What the run's own options are to be, by program. */
  runArgs: Record<string, Array<{ flag: string; value: string | number }>>
  endTime: number | null
  notes: MonitorNote[]
}
export interface MonitorSaveReply extends MonitorCaseReply {
  edited: string[]
  schemaErrors: Array<{ pointer: string; message: string }>
}
export interface MonitorResultsReply {
  path: string
  dir: string
  tables: MonitorTable[]
  runId: string | null
  state: 'running' | 'ended' | null
  /** The files are of an earlier run than the newest of this case, or the case was changed since. */
  stale: 'run' | 'case' | null
  /** The time the averages of the results were taken from; null without averages. */
  averages: { from: number; fields: string[]; variance: boolean; reached: number | null } | null
  /** The statistics are of the rows from here on. */
  from: number | null
}
