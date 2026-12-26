// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
import fsp from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { readMonitorTable } from './monitorTables.js'

let dir: string
beforeAll(async () => void (dir = await fsp.mkdtemp(path.join(os.tmpdir(), 'monitor-'))))
afterAll(() => fsp.rm(dir, { recursive: true, force: true }))

const head = (clock = 't') => `# probes of ofgpu-compressible, SPEC-LIT 166 (single build)\n# frame: the case's axes, fixed\n# a: at (0 0 1e-5), every 1 step(s); p linear\n# b: at (1 0 0), every 3 step(s); p linear\n${clock},p_a,p_b\n`

describe('GUI-13 6: a table of any length', () => {
  it('200,000 rows with a spike of one step: the spike stands at its height and time, and it opens in under 2 s', async () => {
    const file = path.join(dir, 'spike.csv')
    const rows: string[] = []
    for (let i = 0; i < 200_000; i++) rows.push(`${(i * 1e-3).toExponential()},${(i === 123_457 ? 987.6543210987654 : Math.sin(i / 1000)).toExponential()},${i % 3 ? '' : i.toExponential()}`)
    await fsp.writeFile(file, `${head()}${rows.join('\n')}\n`)
    const t0 = performance.now()
    const r = (await readMonitorTable(file, null))!
    const ms = performance.now() - t0
    const c = r.entries[0].curves[0]
    const i = c.v.indexOf(987.6543210987654)
    expect(i).toBeGreaterThan(0)
    expect(c.t[i]).toBe(123_457 * 1e-3)
    expect(c.stats!.most).toEqual({ value: 987.6543210987654, t: 123_457 * 1e-3 })
    expect(c.v.length).toBeLessThanOrEqual(1002)
    expect(r.rows).toBe(200_000)
    // The entry of every third step has a third of the rows, and no gaps for the others.
    expect(r.entries[1].curves[0].stats!.rows).toBe(66_667)
    expect(ms).toBeLessThan(2000)
    // Written on: only the new rows are read, and the figures go with them.
    await fsp.appendFile(file, '2.001e2,5e3,\n')
    const more = (await readMonitorTable(file, null))!
    expect(more.entries[0].curves[0].stats!.most).toEqual({ value: 5000, t: 200.1 })
  })

  it('a frequency from whole periods, at uneven steps, with noise and from a time on; none of a ramp, a decay to rest or iterations', async () => {
    const write = async (name: string, y: (t: number) => number, end: number, clock = 't') => {
      const file = path.join(dir, name)
      let s = head(clock)
      for (let i = 0, t = 0; t < end; i++, t += 1e-3 * (1 + 0.5 * Math.sin(i))) s += `${clock === 't' ? t : i},${y(t)},\n`
      await fsp.writeFile(file, s)
      return file
    }
    const swing = async (file: string, from: number | null = null) => (await readMonitorTable(file, from))!.entries[0].curves[0].stats!.swing
    let seed = 7
    const noise = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.2
    const eight = await swing(await write('sin.csv', (t) => 3 + Math.sin(2 * Math.PI * 4 * t) + noise(), 2.1))
    expect(eight!.frequency).toBeCloseTo(4, 1)
    // Eight passages upward through the mean (at 0.25 to 2 s) are seven whole periods.
    expect(eight!.periods).toBe(7)
    const late = await write('late.csv', (t) => (t < 1 ? 40 * (1 - t) : Math.sin(2 * Math.PI * 5 * t)), 1.95)
    expect((await swing(late, 1))!.periods).toBeLessThan(5)
    expect((await swing(late, 1))!.frequency).toBeCloseTo(5, 1)
    expect(await swing(await write('ramp.csv', (t) => t, 1))).toBeNull()
    expect(await swing(await write('decay.csv', (t) => Math.exp(-5 * t), 1))).toBeNull()
    const its = (await readMonitorTable(await write('its.csv', (t) => Math.sin(40 * t), 1, 'iteration'), null))!
    expect([its.steady, its.entries[0].curves[0].stats!.swing]).toEqual([true, null])
  })

  it('a value of every length is the file\'s to the last digit', async () => {
    const file = path.join(dir, 'digits.csv')
    let seed = 11
    const u = () => (seed = (seed * 16807) % 2147483647) / 2147483647
    const v = Array.from({ length: 400 }, () => (u() - 0.5) * 10 ** Math.floor(60 * u() - 30))
    await fsp.writeFile(file, `${head()}${v.map((x, i) => `${i},${x.toExponential()},`).join('\n')}\n`)
    expect((await readMonitorTable(file, null))!.entries[0].curves[0].v).toEqual(v)
  })

  it('what the pressure in a force is, in the words the programs write', async () => {
    const words = { 'none: this program solves no pressure': 'none', 'p_rgh + rho g_eff.x, g_eff of the step\'s end and x from the origin p_rgh has, N/m^2': 'whole', 'the gauge pressure p the solver carries, with the column from the cell to a zero-gradient face, Pa': 'gauge', 'rho p, rho the face\'s density and p the solver\'s own': 'solver' }
    for (const [said, kind] of Object.entries(words)) {
      const file = path.join(dir, 'words.csv')
      await fsp.writeFile(file, `# forces of the fluid on the walls of ofgpu-vof, SPEC-LIT 166 (f64 build)\n# frame: the case's axes, fixed\n# w: patches a b; moment about (0 0 0); every 1 step(s); pressure: ${said}\nt,Fx_w,frictionFx_w\n0,1,0\n1,2,0\n`)
      expect([said, (await readMonitorTable(file, null))!.entries[0].pressure]).toEqual([said, kind])
    }
  })
})
