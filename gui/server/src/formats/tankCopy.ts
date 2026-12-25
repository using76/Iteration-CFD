// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// ofgpu-vof refuses a case that asks for the loads on the tank (vof.loads, vof.pressurePoints), keys of ofgpu-ultrafast
// that change nothing of the flow. The studio starts it on a copy without them, as ofgpu-ultrafast-verify does. It writes
// beside the file it is given, so the copy and its results lie in a folder of their own inside <stem>_jsonc.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { jsonCaseOutputDir, tankLoadKeys } from '@cfd/shared'
import { applyEdits, modify } from 'jsonc-parser'
import { parseJsonc } from './casejsonc.js'

/** The copy for ofgpu-vof of the case at `rel`, and the folder that then has the results; both as `rel` is. */
export const tankCopyOf = (rel: string): { file: string; dir: string } => {
  const file = `${jsonCaseOutputDir(rel)}/accurate/case.jsonc`
  return { file, dir: jsonCaseOutputDir(file) }
}

/** Write that copy: the case as it is now, without the two keys, and with the files it names found from where it lies. */
export async function writeTankCopy(root: string, rel: string): Promise<string> {
  let text = await fsp.readFile(path.resolve(root, rel), 'utf8')
  const json = parseJsonc(text).json
  const set = (at: string[], value: unknown) => (text = applyEdits(text, modify(text, at, value, { formattingOptions: { insertSpaces: true, tabSize: 2, eol: '\n' } })))
  for (const p of tankLoadKeys(json)) set(p.slice(1).split('/'), undefined)
  const beside = path.dirname(path.resolve(root, rel))
  const { vof, mesh } = (json ?? {}) as { vof?: { motion?: { table?: unknown } }; mesh?: { path?: unknown } }
  if (typeof vof?.motion?.table === 'string') set(['vof', 'motion', 'table'], path.resolve(beside, vof.motion.table))
  if (typeof mesh?.path === 'string') set(['mesh', 'path'], path.resolve(beside, mesh.path))
  const { file } = tankCopyOf(rel)
  await fsp.mkdir(path.dirname(path.resolve(root, file)), { recursive: true })
  await fsp.writeFile(path.resolve(root, file), text, 'utf8')
  return file
}

/** When something in a folder was last written; `accurate` is another run's. */
async function newest(dir: string): Promise<number> {
  const names = (await fsp.readdir(dir).catch(() => [] as string[])).filter((n) => n !== 'accurate')
  return Math.max(0, ...(await Promise.all(names.map((n) => fsp.stat(path.join(dir, n)).then((s) => s.mtimeMs, () => 0)))))
}

/** Where ofgpu-vof last wrote the results of a .jsonc case: beside it, or in the folder of the copy. `root` + `rel` as elsewhere. */
export async function accurateOutput(root: string, rel: string): Promise<string> {
  const [plain, copy] = [jsonCaseOutputDir(rel), tankCopyOf(rel).dir]
  return (await newest(path.resolve(root, copy))) > (await newest(path.resolve(root, plain))) ? copy : plain
}
