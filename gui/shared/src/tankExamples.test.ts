// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-10: three cargoes to begin from. Each runs as it stands, says which of its numbers somebody published, and what the
// figures of its run are not. That the case it writes is right, and its fluid the program's, is server/src/tools/tankExamples.test.ts.
import { createHash } from 'node:crypto'
import { describe, expect, it } from 'vitest'
import { newTankCase, newTankForm, readTankForm, TANK_EXAMPLE_IDS, TANK_EXAMPLE_IS, tankAccurateBar, tankCellsFor, tankCost, tankExample, tankExtent, TankFormSchema, tankNotes, tankPeriods, tankVolume, type TankExampleId } from './index'
import { TANK_MAP_PERIODS } from './tankMap'

const of = (id: TankExampleId) => tankExample(id)

describe('the cargoes to begin a tank from', () => {
  it('a new tank without one is, byte for byte, what it was (955a8d6)', () => {
    expect(createHash('sha256').update(newTankCase(newTankForm())).digest('hex')).toBe('e71d724c986ff13bc47a3513d46ddc6997b11966a23e198efbcb4a24534f34f8')
  })

  it.each(TANK_EXAMPLE_IDS)('%s: no error and nothing out of place, long enough for five of the liquid’s own swings, and quick', (id) => {
    const { form } = of(id)
    expect(TankFormSchema.safeParse(form).success).toBe(true)
    const notes = tankNotes(form)
    expect(notes.filter((n) => n.level === 'error')).toEqual([])
    // The one warning is a fact of the test itself: it is shaken near the liquid's own period.
    expect(notes.filter((n) => n.level === 'warning').map((n) => n.code)).toEqual(id === 'labNitrogen' ? ['resonance'] : [])
    const own = tankPeriods(form)
    expect(form.endTime).toBeGreaterThanOrEqual(1.02 * TANK_MAP_PERIODS * Math.max(own.along!, own.across!))
    expect(tankCost(form).cells).toBeLessThan(250_000)
    expect(tankCellsFor(form, tankExtent(form)[2] / form.cells[2])).toEqual(form.cells)
    // Closed, which ofgpu-vof runs (GUI-24); it is their shape and the heat from outside that it does not.
    expect(tankAccurateBar(form)).toBe(id === 'shipHydrogen' ? 'walls' : 'shape')
  })

  it.each(TANK_EXAMPLE_IDS)('%s: the case it writes is read back as the same form', (id) => {
    const { form } = of(id)
    const back = readTankForm(JSON.parse(newTankCase(form).replace(/^\s*\/\/.*$/gm, '')), form.fluid)
    expect(back.ok && { ...back.form, fluid: null }).toEqual({ ...form, fluid: null })
  })

  it('the sizes are the published ones, and what is published names who says so', () => {
    const [lab, hydrogen, carbon] = TANK_EXAMPLE_IDS.map((id) => of(id).form)
    expect([lab.axis, 2 * lab.radius, lab.length, lab.headDepth, lab.level]).toEqual(['up', 0.182, 0.8, 0, 0.45])
    const sway = lab.motion!.moves.sway[0]
    expect([sway.amplitude, Number((1 / sway.period).toFixed(3))]).toEqual([0.003, 2.1])
    const all = (f: typeof lab) => tankVolume(f, tankExtent(f)[2])
    expect(Math.abs(all(hydrogen) / 1250 - 1)).toBeLessThan(0.002)
    expect(Math.abs(all(carbon) / 3750 - 1)).toBeLessThan(0.002)
    expect(tankExtent(hydrogen)[0] / tankExtent(hydrogen)[2]).toBeCloseTo(2.5, 6)
    expect(hydrogen.evaporation!.liquidT - 273.15).toBeCloseTo(-253, 0)
    expect(carbon.evaporation!.liquidT - 273.15).toBeCloseTo(-35, 9)
    // Under the highest pressure that is published, 19 bar gauge; both ships' liquids are a little warmer than boiling, so that they evaporate.
    expect(carbon.fluid!.pressure).toBeLessThan(20e5)
    for (const [f, above] of [[hydrogen, 0.3], [carbon, 0.5]] as const) {
      expect(f.evaporation!.liquidT - f.fluid!.TSat).toBeCloseTo(above, 1)
      const own = tankPeriods(f)
      const [roll, pitch] = [f.motion!.moves.roll[0], f.motion!.moves.pitch[0]]
      // What a ship does, not what breaks best.
      expect([roll.period >= 8 && roll.period <= 15, Math.abs(roll.period / own.across! - 1) > 0.2, Math.abs(pitch.period / own.along! - 1) > 0.2]).toEqual([true, true, true])
    }
    for (const id of TANK_EXAMPLE_IDS) {
      const { facts, sources } = of(id)
      for (const f of facts) for (const i of f.by) expect(sources[i]?.url, f.what.en).toMatch(/^https:/)
      expect(sources.every((_, i) => facts.some((f) => f.by.includes(i)))).toBe(true)
      // What no opened source states is ours: the pressure, the cells, and of a ship's tank its sizes, fill and motion.
      const ours = facts.filter((f) => !f.by.length).map((f) => f.what.en)
      expect(ours).toEqual(expect.arrayContaining(id === 'labNitrogen' ? ['Gas pressure (absolute)', 'Walls', 'Cells and end time'] : ['Diameter and length', 'Fill', 'Gas pressure (absolute)', 'Motion', 'Cells and end time', ...(id === 'shipHydrogen' ? ['Temperature at the start'] : [])]))
    }
  })

  it('no example is said to be the ship or the test, and each says what its figures are not, in both languages', () => {
    expect(TANK_EXAMPLE_IS.ko).toMatch(/그 배나 그 실험이 아니며/)
    for (const id of TANK_EXAMPLE_IDS) {
      const x = of(id)
      const words = [x.title, ...x.facts.flatMap((f) => [f.what, f.value]), ...x.cautions]
      expect(words.filter((w) => !w.ko || !w.en || /[가-힣]/.test(w.en) || /undefined|NaN/.test(w.ko + w.en))).toEqual([])
      expect(x.title.ko + x.title.en).not.toMatch(/Suiso|Northern Lights|COMPERE/)
      expect(x.cautions.length).toBeGreaterThan(0)
      if (id !== 'labNitrogen') {
        expect(x.cautions[0].ko).toMatch(/하루 증발률\(BOR\)이 아닙니다/)
        expect(x.facts.find((f) => f.what.en === 'Motion')!.value.en).toMatch(/not the motion of a real ship/)
      }
    }
    expect(of('shipHydrogen').cautions.map((c) => c.ko).join(' ')).toMatch(/벽이 전하는 열의 크기는 믿지 마세요/)
  })

  it('a form taken from the table is the caller’s own', () => {
    of('labNitrogen').form.motion!.moves.sway[0].amplitude = 9
    expect(of('labNitrogen').form.motion!.moves.sway[0].amplitude).toBe(0.003)
  })
})
