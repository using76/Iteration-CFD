// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The fluid that a folder of dictionaries names (docs/17 C601): `fluid` and `pressure` of constant/transportProperties, or of
// physicalProperties where that is not there, judged as `read_properties` of rust/src/vof_fluid.rs does.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { namedFluidFault } from '@cfd/shared'
import { topEntries } from '../formats/solveEntries.js'
import { tankFluidAt } from './tankFluid.js'

type Say = { pointer: string; message: string }

/** The two entries as they are written; null: the file states neither, or takes some from a macro or another file. */
export async function folderFluid(abs: string): Promise<{ file: string; name: string | null; pressure: string | null } | null> {
  for (const file of ['transportProperties', 'physicalProperties']) {
    const text = await fsp.readFile(path.join(abs, 'constant', file), 'utf8').catch(() => null)
    if (text === null) continue
    const { entries, unread } = topEntries(text)
    const [name, pressure] = ['fluid', 'pressure'].map((k) => entries.get(k)?.trim() ?? null)
    return unread || (name === null && pressure === null) ? null : { file: `constant/${file}`, name: name?.replace(/^"+|"+$/g, '') ?? null, pressure }
  }
  return null
}

/** The last word that is a number, as the program takes it: a value may stand behind its name and its dimensions. */
const lastNumber = (raw: string): number | undefined => raw.split(/\s+/).filter((w) => /^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(w)).map(Number).pop()

/** What ofgpu-vof refuses of the two, in its words; a warning where no program here has the table. */
export async function folderFluidFaults(abs: string, exe: string | null): Promise<{ errors: Say[]; warnings: Say[] }> {
  const f = await folderFluid(abs)
  if (!f) return { errors: [], warnings: [] }
  const number = f.pressure === null ? undefined : (lastNumber(f.pressure) ?? f.pressure)
  const fault = namedFluidFault({ vof: { ...(f.name === null ? {} : { fluid: f.name }), ...(number === undefined ? {} : { pressure: number }) } })
  const say = (key: string, message: string): Say => ({ pointer: `/${f.file}/${key}`, message })
  // Here the entry it belongs to is `fluid`, not vof.fluid.
  if (fault) return { errors: [say(fault.pointer.slice(5), fault.words.en.replaceAll('vof.fluid', 'fluid'))], warnings: [] }
  const at = await tankFluidAt(exe, f.name!, number as number)
  if (!at) return { errors: [], warnings: [say('fluid', 'not checked at this pressure: the table is in ofgpu-ultrafast, which is not built on this machine or is older than its command "fluid"')] }
  return 'words' in at ? { errors: [say('pressure', at.words.en)], warnings: [] } : { errors: [], warnings: [] }
}
