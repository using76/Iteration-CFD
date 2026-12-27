// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// How fast the finished runs of this computer went (GUI-14), kept in the studio's own data folder: numbers, the program and
// the card, and since GUI-15 which physics and options it had; never the path or the name of a case.
import fsp from 'node:fs/promises'
import path from 'node:path'
import { RUN_SPEEDS_KEPT, type RunSpeed } from '@cfd/shared'

export interface RunSpeeds {
  /** Of this card, the newest first. */
  of(card: string | null): RunSpeed[]
  add(s: RunSpeed): Promise<void>
}

const isSpeed = (v: unknown): v is RunSpeed => {
  const s = v as Partial<RunSpeed> | null
  return typeof s === 'object' && s !== null && typeof s.program === 'string' && [s.cells, s.steps, s.step].every((n) => typeof n === 'number' && n > 0) && typeof s.rest === 'number' && s.rest >= 0
}

export async function createRunSpeeds(file: string): Promise<RunSpeeds> {
  let kept: RunSpeed[] = []
  try {
    const read = JSON.parse(await fsp.readFile(file, 'utf8')) as unknown
    if (Array.isArray(read)) kept = read.filter(isSpeed).slice(0, RUN_SPEEDS_KEPT)
  } catch {
    // None kept yet, or a file cut short: it fills again.
  }
  let writing = Promise.resolve()
  return {
    of: (card) => kept.filter((s) => s.card === card),
    add(s) {
      kept = [s, ...kept].slice(0, RUN_SPEEDS_KEPT)
      const text = `${JSON.stringify(kept)}\n`
      writing = writing.then(async () => {
        await fsp.mkdir(path.dirname(file), { recursive: true })
        await fsp.writeFile(`${file}.new`, text)
        await fsp.rename(`${file}.new`, file)
      }).catch(() => undefined)
      return writing
    },
  }
}
