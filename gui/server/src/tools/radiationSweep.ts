// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The case check offers an fvDOM case the solve by the sweep (GUI-15; SPEC-LIT §136.10). It is the user who switches it on.
import fsp from 'node:fs/promises'
import path from 'node:path'

const FASTER = 'solver "sweep" gives the same answer many times faster (14 to 300 times as measured, SPEC-LIT §136.10); the default iterates on every direction'

type Say = { pointer: string; message: string }
/** `known`: the schema here has the key; a program older than it would refuse the case. */
export function sweepOffer(json: unknown, known: (json: unknown) => boolean): Say[] {
  const radiation = (json as { radiation?: { model?: unknown; solver?: unknown } } | null)?.radiation
  if (radiation?.model !== 'fvDOM' || (radiation.solver ?? 'krylov') !== 'krylov' || !known({ ...(json as object), radiation: { ...radiation, solver: 'sweep' } })) return []
  return [{ pointer: '/radiation/solver', message: FASTER }]
}

/** The same of a case folder, by its constant/radiationProperties. */
export async function sweepOfferFolder(abs: string): Promise<Say[]> {
  const text = (await fsp.readFile(path.join(abs, 'constant', 'radiationProperties'), 'utf8').catch(() => '')).replace(/\/\*[\s\S]*?\*\/|\/\/.*/g, '')
  if (!/^\s*radiationModel\s+fvDOM\s*;/m.test(text) || /^\s*solver\s+sweep\s*;/m.test(text)) return []
  return [{ pointer: '/constant/radiationProperties/solver', message: FASTER }]
}
