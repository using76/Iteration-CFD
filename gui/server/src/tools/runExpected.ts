// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// What a run will take, before it starts (GUI-15): from runs of the same program on cases like it that finished on this
// computer, and nothing where there is none. The page 측정, the tool that starts a run and the card that asks for it say it.
import fsp from 'node:fs/promises'
import { isJsonCase, runCost, runExpectedWords, tankCost, tankSpeeds, type Locale, type RunExpected, type StartRunRequest } from '@cfd/shared'
import { runPlan } from '../runs/plan.js'
import type { ToolContext } from './context.js'
import { resolveTool } from './paths.js'
import { readCase } from './tank.js'

export interface RunAsked {
  binary: string
  casePath: string | null
  args: StartRunRequest['args']
  precision?: string | null
}

export async function expectedRun(q: RunAsked, ctx: ToolContext): Promise<RunExpected | null> {
  const speeds = ctx.runs.speeds()
  const at = q.casePath === null ? null : resolveTool(ctx.workspaceRoot, q.casePath, { mustExist: true })
  if (!speeds.length || !at?.ok) return null
  const plan = await runPlan(ctx.workspaceRoot, { ...q, casePath: at.path.rel })
  if (plan) return runCost(speeds, { program: q.binary, ...plan })
  // Told of the tank as its case has it: not of another mesh or step, and speeds are kept of the usual build alone.
  const other = q.args.some((a) => !/^-(with|lang|out|endTime|write\w*|reportEvery|tankHistory|graph)$/.test(a.flag))
  if (other || q.precision === 'single' || (q.binary === 'ofgpu-ultrafast-verify' && !q.args.some((a) => a.flag === '-with'))) return null
  const which = ({ 'ofgpu-ultrafast': ['fast'], 'ofgpu-vof': ['accurate'], 'ofgpu-ultrafast-verify': ['fast', 'accurate'] } as const)[q.binary]
  if (!which || !isJsonCase(at.path.rel)) return null
  const { read } = await readCase(await fsp.readFile(at.path.abs, 'utf8'), ctx)
  if (!read.ok) return null
  const end = Number(q.args.find((a) => a.flag === '-endTime')?.value)
  const cost = tankCost(end > 0 ? { ...read.form, endTime: end } : read.form, 0, tankSpeeds(read.form, speeds, q.args.some((a) => a.flag === '-graph')))
  // The table that the program brings along is another computer's: the tank's own page shows it as such.
  if (!which.every((w) => cost[w].measured)) return null
  const sum = (at: 'quiet' | 'busy') => which.reduce((s, w) => s + cost[w][at], 0)
  return { quiet: sum('quiet'), busy: sum('busy'), steps: null, steady: false, atMost: false }
}

/** The same in a sentence or two; null where nothing can be told. */
export async function expectedWords(q: RunAsked, ctx: ToolContext, locale: Locale): Promise<string | null> {
  const e = await expectedRun(q, ctx).catch(() => null)
  const w = e && runExpectedWords(e, locale)
  return w && `${w.time}. ${w.note}`
}
