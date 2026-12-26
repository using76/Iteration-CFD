// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The last step of every write that must be whole or not there: the new file renamed over the old one. On Windows that is
// refused for a moment while a virus scanner, an indexer or another reader has either file open (docs/17 C444).
import fsp from 'node:fs/promises'

const HELD = new Set(['EPERM', 'EBUSY', 'EACCES'])
/** Pauses between the tries, ms: a little over a second in all. */
const PAUSES = [10, 20, 40, 80, 160, 300, 500]

/** Rename `tmp` over `file`, again for a second or so where one of the two is held open; what cannot be done takes `tmp` away and throws. */
export async function replaceFile(tmp: string, file: string, rename: (from: string, to: string) => Promise<void> = fsp.rename): Promise<void> {
  for (const pause of [...PAUSES, null]) {
    try {
      return await rename(tmp, file)
    } catch (err) {
      if (pause === null || !HELD.has((err as NodeJS.ErrnoException).code ?? '')) {
        await fsp.rm(tmp, { force: true }).catch(() => undefined)
        throw err
      }
      await new Promise((resolve) => setTimeout(resolve, pause))
    }
  }
}
