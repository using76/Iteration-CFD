// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-18: an ending that the studio tells in its own words, with its cure (rust/src/radiation/dom.rs, DomSolve::solve).
import { describe, expect, it } from 'vitest'
import { classifyLine, runEndingWords, SOLVER_PROBLEM_PATTERNS } from './index'

const SAID = 'diverged at outer iteration 3: fvDOM: G is not a finite number in 1684 of 1684 cells after sweep 3, 7 of its 24 direction solve(s) unconverged; where T is finite, `solver sweep` in the radiation block solves the same rows without a Krylov iteration (SPEC-LIT §136.7, §136.10)'

describe('the radiation solve that ends in no number', () => {
  it('is told with the cells and the cure, in both languages', () => {
    const w = runEndingWords(SAID)!
    for (const l of ['ko', 'en'] as const) for (const s of ['1,684', '"solver": "sweep"', 'radiation']) expect(w[l]).toContain(s)
    expect(w.en).toMatch(/temperature/)
    expect(w.ko).toMatch(/온도/)
    expect(w.ko + w.en).not.toMatch(/Krylov|SPEC|fvDOM: G/)
  })
  it('of any other ending nothing is said', () => {
    for (const s of [null, '', 'a field went non-finite (NaN/Inf)', 'boom']) expect(runEndingWords(s)).toBeNull()
  })
  it('its line is the error of the run, and the panel names the cure and not a smaller time step', () => {
    expect(classifyLine(`error: ${SAID}`, 'lowmach')).toEqual([{ kind: 'error', message: SAID }])
    expect(SOLVER_PROBLEM_PATTERNS.find((p) => p.re.test(`error: ${SAID}`))).toMatchObject({ severity: 'error', hint: expect.stringContaining('"sweep"') })
    expect(SOLVER_PROBLEM_PATTERNS.find((p) => p.re.test('error: boom'))?.hint).toBeNull()
  })
})
