// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-15 1: the number of the program behind a result, from the files that it writes, and what is not said of an earlier one's.
import { describe, expect, it } from 'vitest'
import { argsAgain, parseTankMap, tankMade, tankMapFigures, tankNumerics, tankTimesStill, withTimesStill } from './index'

const NAME = 'ofgpu-ultrafast 0.1.0 numerics 13'
/** Rows of a map.csv of that program. */
const map = (program: string) => parseTankMap([
  `run,roll.amplitude,trust,warnings,time,evaporatedMass,error,checkedBy,verdict,sameRunAs${program ? ',program' : ''}`,
  ...['1,0,yes,,60,2,,,,', '2,5,yes,,60,2.02,,,,', '3,9,no,surfaceBroke,60,44,,,,1'].map((l) => l + (program ? `,${program}` : '')),
].join('\n'))!

describe('which program made a result', () => {
  it('its number is read from the name, as verify.md and map.csv have it', () => {
    expect([NAME, `| 버전 | ${NAME}, e1a6af887bce731f (15.1 MB) | ofgpu-vof |`, 'ofgpu-ultrafast 0.1.0', 'e1a6af88 (15.1 MB)', undefined].map(tankNumerics)).toEqual([13, 13, null, null, null])
    expect([map(NAME), map('ofgpu-ultrafast 0.1.0 numerics 9'), map('')].map((t) => t.numerics)).toEqual([13, 9, null])
  })
  it('older is against the program that is here, and nothing is said where there is none to ask', () => {
    expect([tankMade(13, 13), tankMade(9, 13), tankMade(null, 13), tankMade(14, 13), tankMade(null, null), tankMade(9, null)].map((m) => m.older)).toEqual([false, true, true, false, false, false])
  })
  it('the same run again is that run’s own command line', () => {
    const argv = ['C:/x/ofgpu-ultrafast.exe', 'cases/t.jsonc', '-write', '0.5', '-cells', '24', '16', '12', '-noWrite', '-unknown', '3']
    expect(argsAgain('ofgpu-ultrafast', argv)).toEqual([{ flag: '-write', value: '0.5' }, { flag: '-cells', value: '24 16 12' }, { flag: '-noWrite', value: true }])
    expect(argsAgain('ofgpu-ultrafast-verify', ['x.exe', 'verify', 'cases/t.jsonc', '-with', 'C:/x/ofgpu-vof.exe', '-lang', 'ko'])).toEqual([{ flag: '-with', value: 'ofgpu-vof' }, { flag: '-lang', value: 'ko' }])
    expect(argsAgain('ofgpu-ultrafast-verify', ['x.exe', 'verify', 'cases/t.jsonc', '-fine'])).toEqual([{ flag: '-fine', value: true }])
  })
  it('the row that a run was copied from is no figure', () => {
    expect(map(NAME).rows[2].figures).toEqual({ time: 60, evaporatedMass: 44 })
  })
  it('no ratio to a tank that stands still from before numerics 10', () => {
    const at = (numerics: number | null, moved: number) => tankTimesStill({ moved, still: 2, broke: false, time: 60, liquidMass: null, numerics })
    expect([13, 10, 9, null].map((n) => [at(n, 2.02).kind, at(n, 2.6).ratio])).toEqual([['same', 1.3], ['same', 1.3], ['none', null], ['none', null]])
    expect(at(9, 2.02).line.ko).toMatch(/^이전 판의 계산식.*0\.02 kg 더 증발했습니다\.$/)
    const figures = (t: ReturnType<typeof map>) => tankMapFigures(withTimesStill(t, ['roll'])).includes('timesStill')
    expect([figures(map(NAME)), figures(map('ofgpu-ultrafast 0.1.0 numerics 9')), figures(map(''))]).toEqual([true, false, false])
  })
})
