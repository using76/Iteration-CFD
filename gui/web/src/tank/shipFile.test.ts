// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
import { TANK_RAO_FORMAT } from '@cfd/shared'
import { describe, expect, it } from 'vitest'
import { shipFileName, takeShipFile, type ShipShelf } from './shipFile'

const file = (name: string, text: string | Uint8Array) => {
  const bytes = typeof text === 'string' ? new TextEncoder().encode(text) : text
  return { name, size: bytes.length, arrayBuffer: async () => bytes.slice().buffer as ArrayBuffer }
}
function shelf(had: Record<string, string> = {}) {
  const files = { ...had }
  const s: ShipShelf = {
    read: async (p) => files[p],
    write: async (p, text) => {
      if (p in files) throw Object.assign(new Error('there'), { status: 409 })
      files[p] = text
    },
  }
  return { files, s }
}

describe('a ship’s file from the computer (C432)', () => {
  it('is put beside the case, and the form holds its name', async () => {
    const { files, s } = shelf()
    expect(await takeShipFile(file('ship A.txt', TANK_RAO_FORMAT), 'cases/lh2/tank.jsonc', s)).toEqual({ rao: 'ship A.txt' })
    expect(files).toEqual({ 'cases/lh2/ship A.txt': TANK_RAO_FORMAT })
  })
  it('a different file of that name is not written over; the same one is taken as it lies', async () => {
    const { files, s } = shelf({ 'cases/a.txt': 'mine', 'cases/b.txt': TANK_RAO_FORMAT })
    expect(await takeShipFile(file('a.txt', TANK_RAO_FORMAT), 'cases/t.jsonc', s)).toEqual({ fault: { ko: expect.stringMatching(/덮어쓰지 않았습니다/), en: expect.stringMatching(/not written over/) } })
    expect(await takeShipFile(file('b.txt', TANK_RAO_FORMAT), 'cases/t.jsonc', s)).toEqual({ rao: 'b.txt' })
    expect(files['cases/a.txt']).toBe('mine')
  })
  it('one that is no ship’s response is refused in the words of the listed ones, and stays out', async () => {
    const { files, s } = shelf()
    const r = await takeShipFile(file('notes.txt', 'nothing of a ship'), 'cases/t.jsonc', s)
    expect(r).toEqual({ fault: { ko: expect.stringMatching(/^notes\.txt: .*넣지 않았습니다/), en: expect.stringMatching(/^notes\.txt: .*not put into/) } })
    expect(await takeShipFile({ name: 'big.txt', size: 3e6, arrayBuffer: () => Promise.reject(new Error('read')) }, 'cases/t.jsonc', s)).toHaveProperty('fault')
    expect(files).toEqual({})
  })
  it('a comment in the old Korean encoding stays readable, and any other failure is passed on', async () => {
    const { files, s } = shelf()
    // "배" in EUC-KR.
    const bytes = new Uint8Array([0x23, 0x20, 0xb9, 0xe8, 0x0a, ...new TextEncoder().encode(TANK_RAO_FORMAT)])
    await takeShipFile(file('k.csv', bytes), 'cases/t.jsonc', s)
    expect(files['cases/k.csv'].slice(0, 4)).toBe('# 배\n')
    await expect(takeShipFile(file('a.txt', TANK_RAO_FORMAT), 'cases/t.jsonc', { ...s, write: () => Promise.reject(new Error('offline')) })).rejects.toThrow('offline')
  })
  it('names', () => {
    expect(['C:\\x\\a.txt', 'a:b.csv', '..hidden.rao', 'table.out', '???'].map(shipFileName)).toEqual(['a.txt', 'a_b.csv', 'hidden.rao', 'table.out.txt', '___.txt'])
  })
})
