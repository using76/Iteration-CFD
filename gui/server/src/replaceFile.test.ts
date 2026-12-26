// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// docs/17 C444: a rename that Windows refuses for a moment is tried again; one that stays refused is an error and leaves the old file.
import fsp from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { replaceFile } from './replaceFile.js'

let dir: string
beforeAll(async () => { dir = await fsp.mkdtemp(path.join(os.tmpdir(), 'cfd-replace-')) })
afterAll(() => fsp.rm(dir, { recursive: true, force: true }))

const held = (code: string) => Object.assign(new Error(`${code}: operation not permitted, rename`), { code })
const files = async () => {
  const [tmp, file] = [path.join(dir, 'a.json.tmp'), path.join(dir, 'a.json')]
  await fsp.writeFile(tmp, 'new')
  await fsp.writeFile(file, 'old')
  return { tmp, file, text: () => fsp.readFile(file, 'utf8'), left: () => fsp.stat(tmp).then(() => true, () => false) }
}

describe('replaceFile', () => {
  it.each(['EPERM', 'EBUSY', 'EACCES'])('%s twice, then free: the new file is there', async (code) => {
    const { tmp, file, text } = await files()
    let n = 0
    await replaceFile(tmp, file, async (a, b) => { if (++n < 3) throw held(code); await fsp.rename(a, b) })
    expect([n, await text()]).toEqual([3, 'new'])
  })
  it('held for good: an error after about a second, the old file whole and nothing left beside it', async () => {
    const { tmp, file, text, left } = await files()
    const t = Date.now()
    await expect(replaceFile(tmp, file, async () => { throw held('EPERM') })).rejects.toThrow('EPERM')
    expect(Date.now() - t).toBeGreaterThan(1000)
    expect([await text(), await left()]).toEqual(['old', false])
  })
  it('any other error is told at once', async () => {
    const { tmp, file } = await files()
    let n = 0
    await expect(replaceFile(tmp, file, async () => { n++; throw held('ENOSPC') })).rejects.toThrow('ENOSPC')
    expect(n).toBe(1)
  })
})
