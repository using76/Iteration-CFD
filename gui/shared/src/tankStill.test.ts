// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-11: what two masses say of a moving tank beside the same one standing still, and which two cases are the same tank.
import { describe, expect, it } from 'vitest'
import { newTankCase, newTankForm, parseTankMap, tankMapFault, tankMapFigures, tankOwnFlags, tankRatio, tankStandsStill, tankStillKey, tankStillPath, tankTimesStill, withTimesStill, type TankStillPair } from './index'

const pair = (moved: number, still: number, c: Partial<TankStillPair> = {}) => tankTimesStill({ moved, still, broke: false, time: 60, liquidMass: 61_920, numerics: 13, ...c })
const read = (text: string) => JSON.parse(text.replace(/^\s*\/\/.*$/gm, ''))

describe('how many times more than standing still', () => {
  it('the hydrogen tank rolled three ways, by the last row of each run’s table', () => {
    // Pressure held, then closed: still, 5 degrees at 10 s, 5 degrees at the liquid's own 3.27 s (evaporatedMass, kg).
    for (const [still, gentle, own, broken] of [[0.27027335163204547, 0.28224647045646745, 22.5903121792319, 80], [0.26819203752419757, 0.28039554753300560, 16.175613569029405, 60]]) {
      const a = pair(gentle, still)
      expect([a.kind, a.ratio]).toEqual(['more', Number((gentle / still).toFixed(2))])
      expect(a.line.ko).toMatch(/^가만히 있을 때의 약 1\.0[45]배$/)
      expect(a.cautions).toHaveLength(1)
      const b = pair(own, still, { broke: true })
      expect([b.kind, b.ratio]).toEqual(['more', broken])
      expect(b.cautions[0].en).toMatch(/factor of two at best/)
    }
  })

  it('what is said holds for the same tank on finer cells and with pictures at other intervals', () => {
    // [moved, still], kg: ofgpu-ultrafast of UF-11, whose gentle motions in round tanks no longer evaporate too much. First the
    // cells of the example without pictures, then with, then cells 1.5 to 2 times finer.
    const HELD: Record<string, Array<[number, number]>> = {
      'LH2 ship, roll': [[0.2699, 0.26819], [0.2699, 0.26819], [0.26988, 0.26819], [0.2699, 0.26817], [0.26894, 0.26816], [0.26877, 0.26816], [0.26895, 0.26818]],
      'LH2 ship, roll and pitch': [[0.26971, 0.26819], [0.2697, 0.26819], [0.26975, 0.26819], [0.26974, 0.26817], [0.269, 0.26816], [0.26902, 0.26816], [0.2689, 0.26818]],
      'LCO2 ship, roll': [[3.6079, 3.588], [3.6089, 3.5855], [3.607, 3.5854], [3.6081, 3.5855], [3.6117, 3.5873], [3.6118, 3.5873], [3.6012, 3.5878]],
      'LCO2 ship, roll and pitch': [[3.6026, 3.588], [3.6025, 3.5855], [3.6024, 3.5854], [3.6028, 3.5855], [3.6027, 3.5873], [3.6023, 3.5873], [3.5933, 3.5878]],
      'sphere, roll': [[0.0027286, 0.0027198], [0.0027287, 0.0027197], [0.0027279, 0.0027198], [0.0027285, 0.0027198]],
      'sphere, sway': [[0.0027265, 0.0027198], [0.0027264, 0.0027197], [0.0027267, 0.0027198], [0.002727, 0.0027198]],
      'lying cylinder, roll': [[0.013714, 0.013682], [0.01371, 0.013682], [0.013715, 0.013681], [0.013716, 0.013682]],
      'box N2, roll': [[0.011771, 0.011763], [0.011761, 0.011762]],
      'box H2, pitch': [[0.0035403, 0.0035424], [0.003539, 0.0035422]],
    }
    for (const [name, runs] of Object.entries(HELD)) {
      const all = runs.map(([m, s]) => m / s)
      expect(Math.max(...all) - Math.min(...all), name).toBeLessThan(0.01)
      for (const [m, s] of runs) {
        const said = pair(m, s, { liquidMass: null })
        expect([said.kind, said.cautions.length], name).toEqual(['same', 1])
        expect(said.line.ko).toMatch(/^가만히 있을 때와 거의 같습니다 \((1\.00|1\.01)배\)$/)
      }
    }
  })

  it('no ratio where the still tank condenses or evaporates nothing, with the difference in kg', () => {
    for (const q of [pair(0.5, -0.2), pair(0.5, 0), pair(0.5, 1e-3), pair(-0.1, 0.3)]) {
      expect([q.kind, q.ratio]).toEqual(['none', null])
      expect(q.line.ko).toMatch(/kg (더|덜) 증발했습니다/)
      expect(q.line.en).not.toMatch(/[가-힣]|times/)
    }
    expect(pair(0.5, -0.2).line.ko).toMatch(/0\.2 kg이 액체로 돌아갔습니다.*0\.7 kg 더/)
  })

  it('no more digits than the cells carry', () => {
    expect([tankRatio(83.6, true), tankRatio(6.912, true), tankRatio(1.5826, false), tankRatio(12.7, false), tankRatio(1.0456, false), tankRatio(1.0456, true)]).toEqual([80, 7, 1.58, 13, 1.05, 1.05])
    expect(pair(1, 2).line.ko).toBe('가만히 있을 때의 약 0.5배')
    expect([pair(1.1, 1).kind, pair(1.1, 1, { broke: true }).kind, pair(1.01, 1).kind]).toEqual(['more', 'same', 'same'])
  })
})

describe('the same tank', () => {
  it('is the case without its motion, whatever its layout; any other value makes another one', () => {
    const f = newTankForm()
    const json = read(newTankCase(f))
    const key = tankStillKey(json)
    expect(tankStillKey(Object.fromEntries(Object.entries(json).reverse()))).toBe(key)
    expect(tankStillKey(read(newTankCase({ ...f, motion: null, loads: null, name: 'other' })))).toBe(key)
    for (const g of [{ ...f, endTime: 11 }, { ...f, level: 0.4 }, { ...f, cells: [40, 20, 20] as typeof f.cells }, { ...f, evaporation: { ...f.evaporation!, liquidT: 79 } }]) expect(tankStillKey(read(newTankCase(g)))).not.toBe(key)
    expect([tankStandsStill(json), tankStandsStill(read(newTankCase({ ...f, motion: null })))]).toEqual([false, true])
    expect([tankStandsStill({ vof: { motion: { rotation: { x: [{ amplitude: 0, period: 3 }] } } } }), tankStandsStill({ vof: { motion: { table: 'a.csv' } } })]).toEqual([true, false])
    expect(tankStillPath('cases/a.jsonc')).toBe('cases/a_still/standingStill.jsonc')
    expect(tankOwnFlags(['a.jsonc', '-write', '2', '-cells', '10', '20', '30', '-endTime', '5'])).toEqual([{ flag: '-cells', value: '10 20 30' }, { flag: '-endTime', value: '5' }])
  })
})

describe('the map’s figure', () => {
  const table = (head: string, rows: string[]) => parseTankMap([`${head},program`, ...rows.map((r) => `${r},ofgpu-ultrafast 0.1.0 numerics 13`)].join('\n'))!
  it('each condition over the one of the same fill with an amplitude of 0', () => {
    const t = table('run,fill,roll.period,roll.amplitude,trust,warnings,evaporatedMass,time,error', ['0,0.5,8,0,yes,,2,60,', '1,0.5,8,5,yes,,2.1,60,', '2,0.5,3,5,no,surfaceBroke,44,60,', '3,0.7,8,0,yes,,1,60,', '4,0.7,8,5,yes,,3,60,', '5,0.9,8,5,yes,,3,60,'])
    const r = withTimesStill(t, ['roll'])
    expect(r.rows.map((q) => q.figures.timesStill)).toEqual([undefined, 1.05, 20, undefined, 3, undefined])
    expect(tankMapFigures(r)).toContain('timesStill')
    // Another move that is not held at 0 goes on in the "still" row: no figure.
    expect(tankMapFigures(withTimesStill(t, ['roll', 'pitch']))).not.toContain('timesStill')
    expect(tankMapFault([{ name: 'roll.amplitude', from: 0, to: 6, count: 4 }], newTankForm())).toBeNull()
    expect(tankMapFault([{ name: 'roll.period', from: 0, to: 6, count: 4 }], newTankForm())).not.toBeNull()
  })
})
