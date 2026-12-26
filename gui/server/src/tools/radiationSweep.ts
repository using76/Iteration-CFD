// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The case check offers an fvDOM case the solve by the sweep (GUI-15; SPEC-LIT §136.10). It is the user who switches it on.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { readOwnerHeaderNote } from '../formats/polymesh.js'
import { findCasePolyMesh, polymeshPathOf } from './polymeshCase.js'

const FASTER = 'solver "sweep" gives the same answer many times faster (14 to 300 times as measured, SPEC-LIT §136.10); the default iterates on every direction'
const CUT = 'a wall cuts cells of this mesh, and there the default solve can give NaN in every cell and still say that it converged (docs/17 C512); solver "sweep" solves it, and many times faster'

/** Whether ofgpu-generate-mesh -cutcell made the polyMesh in `dir`: it alone gives every face four points of its own. */
async function isCut(dir: string | null): Promise<boolean> {
  const note = dir === null ? {} : await readOwnerHeaderNote(dir).catch(() => ({}) as Record<string, number>)
  return note.nFaces > 0 && note.nPoints === 4 * note.nFaces
}

type Say = { pointer: string; message: string }
/** `known`: the schema here has the key; a program older than it would refuse the case. */
export async function sweepOffer(json: unknown, caseRel: string, workspaceRoot: string, known: (json: unknown) => boolean): Promise<Say[]> {
  const radiation = (json as { radiation?: { model?: unknown; solver?: unknown } } | null)?.radiation
  if (radiation?.model !== 'fvDOM' || (radiation.solver ?? 'krylov') !== 'krylov' || !known({ ...(json as object), radiation: { ...radiation, solver: 'sweep' } })) return []
  const mesh = polymeshPathOf(json)
  const cut = mesh !== null && (await isCut((await findCasePolyMesh(mesh, caseRel, workspaceRoot).catch(() => null))?.abs ?? null))
  return [{ pointer: '/radiation/solver', message: cut ? CUT : FASTER }]
}

/** The same of a case folder, by its constant/radiationProperties. */
export async function sweepOfferFolder(abs: string): Promise<Say[]> {
  const text = (await fsp.readFile(path.join(abs, 'constant', 'radiationProperties'), 'utf8').catch(() => '')).replace(/\/\*[\s\S]*?\*\/|\/\/.*/g, '')
  if (!/^\s*radiationModel\s+fvDOM\s*;/m.test(text) || /^\s*solver\s+sweep\s*;/m.test(text)) return []
  return [{ pointer: '/constant/radiationProperties/solver', message: (await isCut(path.join(abs, 'constant', 'polyMesh'))) ? CUT : FASTER }]
}
