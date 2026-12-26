// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The tank form's side of the fluid table: the server is asked for one fluid at
// a time while a pressure is typed, and only the newest question is answered.

/** One call at a time: a question that comes while one is out waits, and a newer one takes its place. `done` gets the answer to the last question alone. */
export function latest<Q, A>(run: (q: Q) => Promise<A>, done: (q: Q, a: A | null) => void): { ask(q: Q): void; drop(): void } {
  let out = false
  let waiting: { q: Q } | null = null
  let wanted = 0
  const go = async (q: Q): Promise<void> => {
    out = true
    const mine = wanted
    const a = await run(q).catch(() => null)
    out = false
    if (waiting) {
      const next = waiting.q
      waiting = null
      void go(next)
    } else if (mine === wanted) done(q, a)
  }
  return {
    ask(q) {
      wanted++
      if (out) waiting = { q }
      else void go(q)
    },
    drop() {
      wanted++
      waiting = null
    },
  }
}
