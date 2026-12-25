// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The fluid table of the fast program (GUI-04): `ofgpu-ultrafast fluid` asked as a
// process, one call at a time, each answer kept. It starts no GPU and takes about
// 0.05 s. A program that is not built, or is older than the command, is no refusal:
// there is then no table, and the callers say so.
import { execFile } from 'node:child_process'
import fs from 'node:fs'
import { namedFluidFault, TANK_FLUID_LINE, tankFluidClaim, tankFluidLine, TankFluidRangeSchema, TankSaturatedSchema, tankFluidWords, type TankFluidRange, type TankSaturated, type TankWords } from '@cfd/shared'
import { findNodeAtLocation, parseTree } from 'jsonc-parser'
import { z } from 'zod'
import { scrubbedEnv } from '../env.js'

/** The program's words when it refuses a name or a pressure; anything else it may say is not an answer. */
const REFUSAL = /is not a fluid known here|the range of \w+ is|is not a pressure/
const KEPT = 2000

type Answer = { ok: true; json: unknown } | { ok: false; words: TankWords } | null
const kept = new Map<string, Promise<Answer>>()
let last: Promise<unknown> = Promise.resolve()

function call(exe: string, args: string[]): Promise<Answer> {
  return new Promise((resolve) => {
    execFile(exe, ['fluid', ...args], { timeout: 10_000, windowsHide: true, env: scrubbedEnv(process.env) }, (err, stdout, stderr) => {
      if (err) return resolve(REFUSAL.test(stderr) ? { ok: false, words: tankFluidWords(stderr) } : null)
      try {
        resolve({ ok: true, json: JSON.parse(stdout) })
      } catch {
        resolve(null)
      }
    })
  })
}

/** Asked once for each build of the program and each name and pressure. */
function ask(exe: string, args: string[]): Promise<Answer> {
  let built: number
  try {
    built = fs.statSync(exe).mtimeMs
  } catch {
    return Promise.resolve(null)
  }
  const key = JSON.stringify([exe, built, ...args])
  const had = kept.get(key)
  if (had) return had
  const now = last.then(() => call(exe, args))
  last = now
  if (kept.size >= KEPT) kept.clear()
  kept.set(key, now)
  void now.then((a) => a === null && kept.delete(key))
  return now
}

/** The fluids and where each has a liquid and a vapour; null without a program that knows them. */
export async function tankFluidRanges(exe: string | null): Promise<TankFluidRange[] | null> {
  const a = exe ? await ask(exe, []) : null
  return a?.ok ? (z.array(TankFluidRangeSchema).safeParse(a.json).data ?? null) : null
}

/** One fluid at one absolute pressure, Pa: its numbers, the program's refusal, or null without a program that knows. */
export async function tankFluidAt(exe: string | null, name: string, pressure: number): Promise<{ table: TankSaturated } | { words: TankWords } | null> {
  const a = exe ? await ask(exe, [name, String(pressure)]) : null
  if (!a) return null
  if (!a.ok) return { words: a.words }
  const table = TankSaturatedSchema.safeParse(a.json).data
  return table ? { table } : null
}

export interface CaseFluid {
  /** The numbers of the fluid the case says it holds. */
  table: TankSaturated | null
  /** Why there are none, with the key at fault; null when the case names no fluid, and when the program could not be asked (`unasked`). */
  fault: { pointer: '/vof/fluid' | '/vof/pressure'; words: TankWords } | null
  unasked: boolean
}

/** The fluid a case names by its keys or in the comment beside its numbers, with its numbers. */
export async function caseFluid(text: string, json: unknown, exe: string | null): Promise<CaseFluid> {
  const none: CaseFluid = { table: null, fault: null, unasked: false }
  const fault = namedFluidFault(json)
  if (fault) return { ...none, fault }
  const claim = tankFluidClaim(text, json)
  if (!claim) return none
  const at = await tankFluidAt(exe, claim.name, claim.pressure)
  if (!at) return { ...none, unasked: true }
  if ('table' in at) return { ...none, table: at.table }
  return claim.named ? { ...none, fault: { pointer: '/vof/pressure', words: at.words } } : none
}

let program: () => string | null = () => null
/** Where the case checks, which get no configuration, find the program; the server says it once at its start. */
export function setTankFluidProgram(find: () => string | null): void {
  program = find
}
export const tankFluidProgram = (): string | null => program()

/** The text with the comment line that names `fluid` above `vof.phases`, or without one for null. */
export function withFluidLine(text: string, fluid: Pick<TankSaturated, 'name' | 'pressure'> | null): string {
  const had = TANK_FLUID_LINE.exec(text)
  if (!fluid) {
    if (!had) return text
    const end = text.startsWith('\r\n', had.index + had[0].length) ? 2 : 1
    return text.slice(0, had.index) + text.slice(had.index + had[0].length + end)
  }
  const line = tankFluidLine(fluid)
  if (had) return had[0].trim() === line ? text : text.slice(0, had.index) + had[0].replace(/\/\/.*$/, line) + text.slice(had.index + had[0].length)
  const root = parseTree(text)
  const phases = root && findNodeAtLocation(root, ['vof', 'phases'])?.parent
  if (!phases) return text
  const start = text.lastIndexOf('\n', phases.offset) + 1
  const pad = /^[ \t]*/.exec(text.slice(start))![0]
  return `${text.slice(0, start)}${pad}${line}${text.includes('\r\n') ? '\r\n' : '\n'}${text.slice(start)}`
}
