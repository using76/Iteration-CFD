// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
import { describe, expect, it } from 'vitest'
import { latest } from './tankFluids'

/** Calls that the test answers itself. */
function desk() {
  const out: Array<{ q: number; answer(a: string): void; fail(): void }> = []
  const said: Array<[number, string | null]> = []
  let most = 0
  let now = 0
  const asker = latest(
    (q: number) => new Promise<string>((resolve, reject) => {
      most = Math.max(most, ++now)
      out.push({ q, answer: (a) => { now--; resolve(a) }, fail: () => { now--; reject(new Error('no')) } })
    }),
    (q, a) => said.push([q, a]),
  )
  return { out, said, asker, most: () => most }
}
const tick = () => new Promise((r) => setTimeout(r, 0))

describe('a pressure while it is typed', () => {
  it('one call at a time, and only the last question is answered', async () => {
    const d = desk()
    for (const q of [1, 2, 3, 4]) d.asker.ask(q)
    expect(d.out.map((o) => o.q)).toEqual([1])
    d.out[0].answer('one')
    await tick()
    expect([d.out.map((o) => o.q), d.said]).toEqual([[1, 4], []])
    d.out[1].answer('four')
    await tick()
    expect([d.said, d.most()]).toEqual([[[4, 'four']], 1])
  })

  it('a dropped question gets no answer, the next one does, and a failed call answers with null', async () => {
    const d = desk()
    d.asker.ask(1)
    d.asker.drop()
    d.out[0].answer('one')
    await tick()
    expect(d.said).toEqual([])
    d.asker.ask(2)
    d.out[1].fail()
    await tick()
    expect(d.said).toEqual([[2, null]])
  })
})
