// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The entries of a case's linear solvers with their places in the text (GUI-20), of numerics.solvers in a .jsonc and of
// `solvers` in a folder's system/fvSolution: so that two words of one entry change and every other byte stays.
import type { PressureChange, SolveEntry } from '@cfd/shared'
import { findNodeAtLocation, parseTree, type Node } from 'jsonc-parser'

interface Span { from: number; to: number }
export interface PlacedEntry extends SolveEntry {
  whole: Span
  key: Span
  solverAt: Span | null
  preconditionerAt: Span | null
}
export interface Placed {
  entries: PlacedEntry[]
  /** Something the entries are made with that is not read here (a macro, an include): nothing is offered. */
  unread: boolean
  json: boolean
}

const spanOf = (n: Node): Span => ({ from: n.offset, to: n.offset + n.length })

export function jsoncEntries(text: string): Placed {
  const root = parseTree(text)
  const list = root && findNodeAtLocation(root, ['numerics', 'solvers'])
  const entries = (list?.type === 'array' ? (list.children ?? []) : []).map((node, i): PlacedEntry => {
    const at = (k: string) => {
      const v = findNodeAtLocation(node, [k])
      return v?.type === 'string' ? v : null
    }
    const [match, solver, preconditioner] = [at('match'), at('solver'), at('preconditioner')]
    return {
      match: (match?.value as string | undefined) ?? '(?!)', exact: false, solver: (solver?.value as string | undefined) ?? null, preconditioner: (preconditioner?.value as string | undefined) ?? null,
      settings: findNodeAtLocation(node, ['gamg'])?.type === 'object', at: `/numerics/solvers/${i}`,
      whole: spanOf(node), key: match ? spanOf(match) : spanOf(node), solverAt: solver && spanOf(solver), preconditionerAt: preconditioner && spanOf(preconditioner),
    }
  })
  return { entries, unread: false, json: true }
}

type Tok = Span & { t: string }
/** Words, strings in quotes, and { } ; of a dictionary, without its comments. */
function tokens(text: string): Tok[] {
  const out: Tok[] = []
  for (const m of text.matchAll(/\/\*[\s\S]*?(?:\*\/|$)|\/\/[^\n]*|"(?:[^"\\]|\\.)*"|[{};]|(?:(?!\/\/|\/\*)[^\s{};"])+/g)) if (!/^\/[/*]/.test(m[0])) out.push({ t: m[0], from: m.index, to: m.index + m[0].length })
  return out
}

/** The entries `name value;` at the top of a dictionary, the last of a name; `unread`: some come from a macro or another file. */
export function topEntries(text: string): { entries: Map<string, string>; unread: boolean } {
  const toks = tokens(text)
  const entries = new Map<string, string>()
  let [deep, start] = [0, 0]
  toks.forEach((t, i) => {
    if (t.t === '{') deep++
    else if (t.t === '}') deep--
    if (deep || !/^[;}]$/.test(t.t)) return
    if (t.t === ';' && i > start) entries.set(toks[start].t.replace(/^"|"$/g, ''), toks.slice(start + 1, i).map((v) => v.t).join(' '))
    start = i + 1
  })
  return { entries, unread: toks.some((t) => /^[#$]/.test(t.t)) }
}

export function dictEntries(text: string): Placed {
  const toks = tokens(text)
  const out: Placed = { entries: [], unread: false, json: false }
  /** The index of the token after the one that closes the { at i. */
  const after = (i: number): number => {
    let deep = 0
    for (; i < toks.length; i++) {
      if (toks[i].t === '{') deep++
      else if (toks[i].t === '}' && --deep === 0) return i + 1
    }
    return i
  }
  let i = 0
  while (i < toks.length && !(toks[i].t === 'solvers' && toks[i + 1]?.t === '{')) i = toks[i].t === '{' ? after(i) : i + 1
  if (i >= toks.length) return { ...out, unread: toks.some((t) => t.t.startsWith('#include')) }
  const end = after(i + 1)
  out.unread = toks.slice(i, end).some((t) => /^[#$]/.test(t.t)) || toks.slice(0, i).some((t) => t.t.startsWith('#'))
  for (let j = i + 2; j < end - 1; ) {
    const [key, open] = [toks[j], toks[j + 1]]
    if (open?.t !== '{') {
      out.unread = true
      break
    }
    const next = after(j + 1)
    const quoted = key.t.startsWith('"')
    const match = quoted ? key.t.slice(1, -1) : key.t
    const e: PlacedEntry = { match, exact: !quoted, solver: null, preconditioner: null, settings: false, at: `/system/fvSolution/solvers/${match}`, whole: { from: key.from, to: toks[next - 1].to }, key, solverAt: null, preconditionerAt: null }
    for (let k = j + 2; k < next - 1; ) {
      const [name, value] = [toks[k].t, toks[k + 1]]
      if (value?.t === '{') {
        const close = after(k + 1)
        e.settings = true
        // preconditioner { preconditioner cartesianMG; }: the word is inside.
        const inside = name === 'preconditioner' ? toks.slice(k + 2, close - 1).findIndex((t) => t.t === 'preconditioner') : -1
        if (inside >= 0) e.preconditioner = toks[k + 3 + inside]?.t ?? null
        k = close
        continue
      }
      if (name === 'solver') [e.solver, e.solverAt] = [value.t, value]
      if (name === 'preconditioner') [e.preconditioner, e.preconditionerAt] = [value.t, value]
      while (k < next - 1 && toks[k].t !== ';') k++
      k++
    }
    out.entries.push(e)
    j = next
  }
  return out
}

const cut = (text: string, from: number, edits: Array<Span & { by: string }>): string =>
  [...edits].sort((a, b) => b.from - a.from).reduce((s, e) => s.slice(0, e.from - from) + e.by + s.slice(e.to - from), text)

/** The text after the change: PCG with cartesianMG in the entry, or in a copy of it for the field alone, put before it. */
export function withPressureChanges(text: string, placed: Placed, changes: readonly PressureChange[]): string {
  const word = (w: string) => (placed.json ? JSON.stringify(w) : w)
  const edits: Array<Span & { by: string }> = []
  for (const c of changes) {
    const e = placed.entries[c.entry]
    const words = [...(e.solver === 'PCG' ? [] : [{ ...e.solverAt!, by: word('PCG') }]), { ...e.preconditionerAt!, by: word('cartesianMG') }]
    if (!c.own) {
      edits.push(...words)
      continue
    }
    const copy = cut(text.slice(e.whole.from, e.whole.to), e.whole.from, [...words, { ...e.key, by: word(c.field) }])
    const lead = text.slice(text.lastIndexOf('\n', e.whole.from - 1) + 1, e.whole.from)
    const gap = /^\s*$/.test(lead) ? (text.includes('\r\n') ? '\r\n' : '\n') + lead : ' '
    edits.push({ from: e.whole.from, to: e.whole.from, by: `${copy}${placed.json ? ',' : ''}${gap}` })
  }
  // Two copies before one entry keep their order: both are put at its beginning.
  const joined = edits.reduce<typeof edits>((l, e) => {
    const same = l.find((o) => o.from === e.from && o.to === e.to && e.from === e.to)
    if (same) same.by += e.by
    else l.push({ ...e })
    return l
  }, [])
  return cut(text, 0, joined)
}
