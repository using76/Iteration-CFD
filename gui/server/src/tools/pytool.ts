// The ONE place a Python script is spawned directly: runPyTool wraps
// spawnCapture (no shell, scrubbed env, cwd = workspace root, absolute
// C:/... arguments - Python cannot open /c/... paths) and names the three
// refusals a caller wants distinguished - a missing script, a timeout, an
// abort - so the tools above it only decide what a non-zero exit means.
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import type { ServerConfig } from '../config.js'
import { createLogger, type Logger } from '../log.js'
import { fail, type ToolContext, type ToolResult } from './context.js'
import { spawnCapture, type SpawnCapture } from './shell.js'

export function pythonCommand(config: Pick<ServerConfig, 'python'>): string {
  return config.python ?? 'python'
}

export interface PyToolRun { argv: string[]; exitCode: number | null; stdout: string; stderr: string; timedOut: boolean; ms: number }

export async function runPyTool(
  ctx: Pick<ToolContext, 'config' | 'workspaceRoot' | 'signal'>,
  scriptRel: string,
  args: string[],
  opts: { timeoutMs?: number; cwd?: string; env?: NodeJS.ProcessEnv } = {},
): Promise<{ ok: true; run: PyToolRun } | { ok: false; result: ToolResult }> {
  const scriptAbs = path.isAbsolute(scriptRel) ? scriptRel : path.join(ctx.workspaceRoot, scriptRel)
  if (!fs.existsSync(scriptAbs)) {
    return { ok: false, result: fail('TOOL_MISSING', `${scriptRel} is not on this machine (looked for ${scriptAbs}); it lands with the feat/automesher branch`) }
  }
  const t0 = performance.now()
  const res = await spawnCapture([pythonCommand(ctx.config), scriptAbs, ...args], { cwd: opts.cwd ?? ctx.workspaceRoot, timeoutMs: opts.timeoutMs ?? 120_000, signal: ctx.signal, env: opts.env })
  const run: PyToolRun = { argv: [scriptAbs, ...args], exitCode: res.exitCode, stdout: res.stdout, stderr: res.stderr, timedOut: res.timedOut, ms: Math.round(performance.now() - t0) }
  if (res.timedOut) return { ok: false, result: fail('TIMEOUT', `${scriptRel} did not finish within ${Math.round((opts.timeoutMs ?? 120_000) / 1000)} s`) }
  // An abort kills the child with SIGKILL, which surfaces as exitCode null
  // too - the aborted flag, not the exit code, is the discriminator.
  if (ctx.signal.aborted) return { ok: false, result: fail('CANCELLED', `${scriptRel} was cancelled by the user`) }
  if (res.exitCode === null) {
    return { ok: false, result: fail('TOOL_FAILED', `${scriptRel} could not be started with CFD_PYTHON=${pythonCommand(ctx.config)}: ${res.stderr.trim() || 'spawn error'}`) }
  }
  return { ok: true, run }
}

/** What the CAD tools give Python, and no more: their scripts read and print utf-8. The question below is asked with the same. */
const CAD_ENV = { PYTHONIOENCODING: 'utf-8' }
/** The answer for each interpreter, asked for once. */
const cadPython = new Map<string, Promise<NodeJS.ProcessEnv | null>>()
export const forgetCadPython = (): void => cadPython.clear()

type AskPython = (argv: string[], opts: { cwd: string; timeoutMs: number; env: NodeJS.ProcessEnv }) => Promise<SpawnCapture>

/** Null: CadQuery loads neither way. */
async function findCadPython(python: string, log: Logger, ask: AskPython): Promise<NodeJS.ProcessEnv | null> {
  const load = (env: NodeJS.ProcessEnv) => ask([python, '-c', 'import cadquery'], { cwd: os.tmpdir(), timeoutMs: 120_000, env })
  const [first, alone] = [await load(CAD_ENV), { ...CAD_ENV, PYTHONNOUSERSITE: '1' }]
  if (first.exitCode === 0) return CAD_ENV
  if ((await load(alone)).exitCode !== 0) return null
  log.info(`CadQuery does not load with this user's own Python packages (${stderrTail(first.stderr, 300)}); the CAD tools run ${python} with PYTHONNOUSERSITE=1, and nothing in that folder was changed`)
  return alone
}

/**
 * The environment the CAD tools run Python in. A package in the user's own Python folder may hide the one that CadQuery needs
 * (docs/17 C433): when CadQuery loads without that folder alone, they run without it. That is found out at the first CAD tool.
 * With CadQuery loading neither way the tool runs as ever and gives its own reason, and the next one asks again.
 */
export async function cadPythonEnv(config: Pick<ServerConfig, 'python'>, log: Logger = createLogger(), ask: AskPython = spawnCapture): Promise<NodeJS.ProcessEnv> {
  const python = pythonCommand(config)
  const asked = cadPython.get(python) ?? findCadPython(python, log, ask)
  cadPython.set(python, asked)
  const env = await asked
  if (!env && cadPython.get(python) === asked) cadPython.delete(python)
  return env ?? CAD_ENV
}

/** runPyTool for a script of tools/cad. */
export async function runCadTool(ctx: Parameters<typeof runPyTool>[0], scriptRel: string, args: string[], opts: { timeoutMs?: number } = {}): ReturnType<typeof runPyTool> {
  return runPyTool(ctx, scriptRel, args, { ...opts, env: await cadPythonEnv(ctx.config) })
}

/** Last non-empty stderr lines, joined, capped (characters stand for bytes here). */
export function stderrTail(text: string, maxBytes = 2048): string {
  const lines = text.replace(/\r/g, '').split('\n').filter((l) => l.trim().length > 0)
  const tail = lines.slice(-8).join('; ')
  return tail.length > maxBytes ? tail.slice(tail.length - maxBytes) : tail
}

/** Scratch files of one import/edit call: <cacheDir>/geom-tool/<safe toolUseId>, created, never deleted by the tool. */
export function scratchDir(config: Pick<ServerConfig, 'cacheDir'>, toolUseId: string): string {
  const safe = toolUseId.replace(/[^A-Za-z0-9_-]/g, '') || 'tool'
  const dir = path.join(config.cacheDir, 'geom-tool', safe)
  fs.mkdirSync(dir, { recursive: true })
  return dir
}
