// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// A sea in the tank form (GUI-09c): the ship's response files of the workspace, and what the program says of the ship in
// the sea as the form has it now - asked on a plain tank of the same size outside the workspace, so nothing need be saved.
import fsp from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { newTankForm, parseTankRao, withTankSea, type TankCheck, type TankSea, tankSeaLines, tankSeaProbe, tankSeaSaid, type TankForm, type TankRaoFile, type TankSeaReply } from '@cfd/shared'
import { isHiddenDir } from '../workspace/paths.js'
import { okResult, type ToolContext, type ToolResult } from './context.js'
import { resolveTool } from './paths.js'
import { askFastProgram, runFastProgram } from './tank.js'

const NAMES = /\.(txt|csv|dat|rao)$/i
const MOST_BYTES = 2_000_000
const MOST_FILES = 4000
const slashed = (p: string) => p.split(path.sep).join('/')

/** One file as the form names it from `dir`; null when it is no ship's file at all. */
async function shipAt(abs: string, name: string, chosen = false): Promise<TankRaoFile | null> {
  const s = await fsp.stat(abs).catch(() => null)
  if (!s?.isFile()) return chosen ? { name, rao: null, fault: { ko: '이 자리에 파일이 없습니다.', en: 'There is no such file.' } } : null
  if (s.size > MOST_BYTES) return chosen ? { name, rao: null, fault: { ko: '파일이 너무 큽니다. 배의 응답 표가 아닌 듯합니다.', en: "The file is too large to be a ship's response." } } : null
  const r = parseTankRao(await fsp.readFile(abs, 'utf8'))
  if (r.ok) return { name, rao: r.rao, fault: null }
  return r.ship || chosen ? { name, rao: null, fault: { ko: r.ko, en: r.en } } : null
}

/** The ship's file a case in `dir` names, or null for none. It may lie outside the workspace, as the program allows. */
export const chosenShip = (dir: string, rao: string | null): Promise<TankRaoFile | null> => (rao ? shipAt(path.resolve(dir, rao), rao, true) : Promise.resolve(null))

/** Every file of the workspace that is, or nearly is, a ship's response. Folders of results are passed over. */
async function shipsOf(root: string, dir: string): Promise<TankRaoFile[]> {
  const out: TankRaoFile[] = []
  let seen = 0
  const walk = async (rel: string): Promise<void> => {
    for (const e of (await fsp.readdir(path.join(root, rel), { withFileTypes: true }).catch(() => [])).sort((a, b) => a.name.localeCompare(b.name))) {
      const child = rel ? `${rel}/${e.name}` : e.name
      if (e.isDirectory()) {
        if (!isHiddenDir(e.name, child) && !/_(jsonc|map|ultrafast|verify)$/.test(e.name)) await walk(child)
      } else if (e.isFile() && NAMES.test(e.name) && ++seen <= MOST_FILES) {
        const abs = path.join(root, child)
        const ship = await shipAt(abs, slashed(path.relative(dir, abs)))
        if (ship) out.push(ship)
      }
    }
  }
  await walk('')
  return out
}

/** `path`: the case, there or not yet; its folder is where the file's name starts from. */
export async function tankSea(input: { path: string; form: TankForm }, ctx: ToolContext): Promise<ToolResult> {
  const r = resolveTool(ctx.workspaceRoot, input.path, { mustExist: false })
  if (!r.ok) return r.result
  const dir = path.dirname(r.path.abs)
  const sea = input.form.motion?.sea ?? null
  const [files, ship] = [await shipsOf(ctx.workspaceRoot, dir), await chosenShip(dir, sea?.rao ?? null)]
  const out: TankSeaReply = { files, ship, said: null, lines: [], refused: null }
  // Without a whole ship's file there is nothing to ask.
  if (!sea?.rao || !ship?.rao || !(sea.Hs > 0 && sea.Tp > 0 && input.form.endTime > 0)) return okResult(out)
  const check = await probeSea(input.form, path.resolve(dir, sea.rao), (args) => askFastProgram(args, ctx))
  out.said = check.ran && check.ok ? tankSeaSaid(check.lines) : null
  out.lines = check.ok ? tankSeaLines(check.lines) : []
  if (!out.said) out.refused = check.ran && check.ok ? 'this ofgpu-ultrafast is older than its sea' : check.lines.join(' ')
  return okResult(out)
}

/** The program's -check of a plain tank of the form's size in the form's sea. */
async function probeSea(form: TankForm, raoAbs: string, ask: (args: string[]) => Promise<TankCheck>): Promise<TankCheck> {
  const at = await fsp.mkdtemp(path.join(os.tmpdir(), 'tank-sea-'))
  try {
    const file = path.join(at, 'sea.jsonc')
    await fsp.writeFile(file, tankSeaProbe(form, slashed(raoAbs)), 'utf8')
    return await ask([file, '-check'])
  } finally {
    await fsp.rm(at, { recursive: true, force: true })
  }
}

/**
 * Why the program does not take the sea of a case whose own keys and ship's file are in order, such as a wave whose energy
 * lies past the periods of that file (docs/17 C431): its words, null when it takes it, or `unasked` without a program.
 */
export async function seaRefusal(json: unknown, dir: string, exe: string | null): Promise<string | null | 'unasked'> {
  const { vof, run } = json as { vof: { motion: { spectrum: TankSea; rampTime?: number | null } }; run?: { endTime?: unknown } }
  const s = vof.motion.spectrum
  if (!exe || !s.rao) return 'unasked'
  const endTime = Number(run?.endTime)
  if (!(endTime > 0)) return null
  const plain = { ...newTankForm(), endTime }
  const sea: TankSea = { Hs: s.Hs, Tp: s.Tp, heading: s.heading, rao: s.rao, seed: s.seed ?? null, gamma: s.gamma ?? null, duration: s.duration ?? null, ramp: vof.motion.rampTime ?? null }
  const raoAbs = slashed(path.resolve(dir, s.rao))
  const check = await probeSea({ ...plain, motion: withTankSea(plain, sea) }, raoAbs, (args) => runFastProgram(exe, args, os.tmpdir()))
  if (check.ok) return null
  return check.lines.join(' ').replaceAll(raoAbs, s.rao).replaceAll(raoAbs.split('/').join(path.sep), s.rao).replace(/^ofgpu-ultrafast: (vof\.motion\.spectrum: )?/, '')
}
