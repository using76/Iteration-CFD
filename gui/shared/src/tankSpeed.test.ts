// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// docs/17 C438: the time told for "fast" against runs that were timed, on one RTX 5070 Ti.
import { describe, expect, it } from 'vitest'
import { newTankForm, TANK_BREAKING, TANK_FAST_SPEED, tankCost, tankExample, tankFastTime, tankSummary, tankTimeRange, type TankForm } from './index'

const box = newTankForm()
/** The bar: the time told lies within this factor of the one measured. */
const BAR = 2
const off = (said: number, measured: number) => Math.max(said / measured, measured / said)

/**
 * 2026-12-26, ofgpu-ultrafast of UF-10 with 30 pictures, other programs using 99 to 100 % of the card; no surface broke but the
 * nitrogen cylinder's, for 0.05 s. Steps, and the seconds of the solver's stepping and of the whole program.
 */
const RUNS: Array<{ name: string; form: TankForm; steps: number; stepping: number; program: number }> = [
  { name: 'the new box', form: box, steps: 360, stepping: 1.971, program: 2.57 },
  { name: 'the new box with water', form: { ...box, evaporation: null, size: [2, 1, 1], cells: [80, 40, 40] }, steps: 360, stepping: 1.509, program: 1.86 },
  { name: 'a box of 20 m, 60 s', form: { ...box, size: [20, 10, 10], level: 5, cells: [80, 40, 40], endTime: 60, motion: { ...box.motion!, moves: { ...box.motion!.moves, roll: [{ amplitude: 4, period: 8, phase: 0 }] } } }, steps: 690, stepping: 3.902, program: 4.32 },
  { name: 'a box of a million cells', form: { ...box, cells: [160, 80, 80] }, steps: 510, stepping: 9.557, program: 10.08 },
  { name: 'a slice', form: { ...box, flat: true, cells: [1, 80, 80] }, steps: 510, stepping: 1.278, program: 1.7 },
  { name: 'the nitrogen cylinder', form: tankExample('labNitrogen').form, steps: 1015, stepping: 18.179, program: 37.71 },
  { name: 'the hydrogen ship', form: tankExample('shipHydrogen').form, steps: 724, stepping: 14.071, program: 15.93 },
  { name: 'the carbon dioxide ship', form: tankExample('shipCarbonDioxide').form, steps: 660, stepping: 10.287, program: 12.59 },
]

describe('how long "fast" takes', () => {
  it('on a full card: steps and stepping within a factor of two of eight timed runs', () => {
    for (const { name, form, steps, stepping } of RUNS) {
      const c = tankCost(form)
      const [quiet, busy] = [c.fast.quiet - TANK_FAST_SPEED.round_s.quiet, c.fast.busy - TANK_FAST_SPEED.round_s.busy]
      expect(off(busy, stepping), `${name}: ${busy} s told, ${stepping} s measured`).toBeLessThan(BAR)
      const kind = form.shape === 'box' ? 'box' : 'round'
      const [a, b] = TANK_FAST_SPEED[kind]
      expect(off(quiet / (a + b * c.cells), steps), `${name}: steps`).toBeLessThan(BAR)
    }
  })

  it('from the click to the result on the page: between half the quicker time told and twice the slower', () => {
    // 2026-12-26, in the browser; the card was full for the first and between that and free for the others.
    for (const [name, form, seconds] of [['H2', tankExample('shipHydrogen').form, 22.3], ['H2', tankExample('shipHydrogen').form, 9.5], ['H2', tankExample('shipHydrogen').form, 15.2], ['CO2', tankExample('shipCarbonDioxide').form, 6.9], ['CO2', tankExample('shipCarbonDioxide').form, 10], ['the new box', box, 2.1], ['N2', tankExample('labNitrogen').form, 13.7], ['the new box', box, 1.1]] as const) {
      const { quiet, busy } = tankCost(form).fast
      expect([seconds > quiet / BAR, seconds < busy * BAR], `${name}: ${quiet} to ${busy} s told, ${seconds} s measured`).toEqual([true, true])
    }
  })

  it('on a free card: a step within a factor of two of ultrafast-mode/THEORY.md 17', () => {
    // cells, box, and the same box filled by a cylinder; ms, with evaporation.
    for (const [cells, inBox, round] of [[409_600, 1.95, 3.21], [3_276_800, 13.6, 17.5]]) {
      const step = (notABox: boolean) => 1000 * (tankFastTime(cells, 1001, notABox) - tankFastTime(cells, 1, notABox)) / 1000
      expect(off(step(false), inBox)).toBeLessThan(BAR)
      expect(off(step(true), round)).toBeLessThan(BAR)
    }
  })

  it('is told as a range, and a surface that breaks in words', () => {
    const c = tankCost(tankExample('shipHydrogen').form)
    expect([c.fast.quiet < c.fast.busy, tankCost(box, 1).fast.now === tankCost(box).fast.busy, tankCost(box).fast.now === tankCost(box).fast.quiet]).toEqual([true, true, true])
    expect(tankTimeRange(c.fast, 'ko')).toMatch(/^\d(\.\d)?~\d+초$/)
    expect(JSON.stringify(tankSummary(box).estimatedWallTime_s)).toMatch(new RegExp(`up to ${TANK_BREAKING} times as long`))
  })
})
