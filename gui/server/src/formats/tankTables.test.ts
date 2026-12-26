// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-08: long tables of the loads are read fast, without losing a peak, and only where they grew.
import fsp from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { afterAll, beforeAll, expect, it } from 'vitest'
import { readLoads, readPressures, TANK_STRETCHES } from './tankTables.js'

let dir: string
const calm = { short: 0.12, broke: () => false }
beforeAll(async () => void (dir = await fsp.mkdtemp(path.join(os.tmpdir(), 'tank-tables-'))))
afterAll(() => fsp.rm(dir, { recursive: true, force: true }))

const LAST = ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz', 'frictionFx', 'frictionFy', 'frictionFz', 'frictionMx', 'frictionMy', 'frictionMz']
const WALLS = ['x0', 'x1', 'y0', 'y1', 'z0', 'z1']

it('one step of 200,000 stands at its height in the curve, and is called a hit', async () => {
  const N = 200_000
  const f = path.join(dir, 'tankPressures.csv')
  let text = 't,dt,pGauge_a\n'
  for (let i = 0; i < N; i++) text += `${i / 1000},1e-3,${i === 123_457 ? '9.87654321e4' : (1000 + 200 * Math.sin(i / 500)).toExponential()}\n`
  await fsp.writeFile(f, text)
  const before = performance.now()
  const r = (await readPressures(f))!
  const [a] = r.points(calm)
  expect(performance.now() - before).toBeLessThan(2000)
  expect(r.rows).toBe(N)
  expect(a.curve.t.length).toBeLessThanOrEqual(2 * TANK_STRETCHES + 2)
  const top = a.curve.v.indexOf(Math.max(...a.curve.v))
  expect([a.curve.v[top], a.curve.t[top]]).toEqual([98765.4321, 123.457])
  expect(a.curve.t.every((t, i) => i === 0 || t > a.curve.t[i - 1])).toBe(true)
  expect([a.curve.t[0], a.curve.t.at(-1)! > 199.5]).toEqual([0, true])
  expect(a).toMatchObject({ largest: { value: 98765.4321, t: 123.457 }, steps: 1, impact: 'steps' })
  // A smooth largest value is none, unless the surface broke then.
  await fsp.writeFile(f, text.replace('9.87654321e4', '1e3'))
  const again = (await readPressures(f))!
  expect([again.points(calm)[0].impact, again.points({ ...calm, broke: () => true })[0].impact]).toEqual([null, 'broke'])
  expect(again.points(calm)[0].largest.value).toBeLessThan(1201)
})

it('100,000 rows of all six walls in a second or two, then only what was added', async () => {
  const f = path.join(dir, 'tankLoads.csv')
  const head = ['t', ...LAST, 'groundFx', 'groundFy', 'groundFz', 'balanceFx', 'balanceFy', 'balanceFz', 'gasPressureLeftOut', ...WALLS.flatMap((w) => LAST.map((c) => `${c}_${w}`))]
  const row = (i: number) => head.map((c, k) => (c === 't' ? String(i / 100) : c.startsWith('balance') ? (i ? `-${(1234.567891 + k).toExponential()}` : '') : `-${(1234.567891 + k + 0.001 * (i % 97)).toExponential()}`)).join(',')
  const h = await fsp.open(f, 'w')
  await h.write(`${head.join(',')}\n`)
  for (let i = 0; i < 100_000; i += 1000) await h.write(`${Array.from({ length: 1000 }, (_, k) => row(i + k)).join('\n')}\n`)
  await h.close()
  // Processor time: other programs on the machine do not count.
  const spent = (since?: NodeJS.CpuUsage) => ((q) => (q.user + q.system) / 1000)(process.cpuUsage(since))
  let cpu = process.cpuUsage()
  let start = performance.now()
  const all = (await readLoads(f))!
  const first = spent(cpu)
  const wall = performance.now() - start
  expect(all.loads.rows).toBe(100_000)
  start = performance.now()
  expect(all.hits(calm).walls).toHaveLength(WALLS.length)
  expect(performance.now() - start).toBeLessThan(1000)
  expect(all.loads.walls.map((w) => w.name)).toEqual(WALLS)
  expect(all.loads.gasLeftOut?.first).toBeLessThan(0)
  // Half a line, then its other half and one more: nothing lost, nothing twice.
  const more = `${row(200_000)}\n${row(200_001)}\n`
  await fsp.appendFile(f, more.slice(0, 300))
  expect((await readLoads(f))!.loads.rows).toBe(100_000)
  await fsp.appendFile(f, more.slice(300))
  start = performance.now()
  cpu = process.cpuUsage()
  const now = (await readLoads(f))!
  const second = spent(cpu)
  expect([now.loads.rows, now.loads.whole[0].t.at(-1)]).toEqual([100_002, 2000.01])
  console.log(`tankLoads.csv ${((await fsp.stat(f)).size / 1e6).toFixed(0)} MB: ${first.toFixed(0)} ms of processor (${wall.toFixed(0)} ms), then ${second.toFixed(0)} ms (${(performance.now() - start).toFixed(0)}); ${(JSON.stringify(now.loads).length / 1e6).toFixed(2)} MB to the page`)
  expect(first).toBeLessThan(2500)
  expect(second).toBeLessThan(200)
}, 60_000)

it('reads numbers as Number() does, to the last place or the one before, and what is none as nothing', async () => {
  const f = path.join(dir, 'odd.csv')
  const values = ['0', '1', '-0.5', '1e0', '1.25e-3', '-9.007199254740993e15', '1.2345678901234567e-19', '6.02214076e23', '1.7976931348623157e300', '4.9e-300', '12345.678', '0.02547449349697061', 'NaN', 'inf', '-inf', '', '-']
  await fsp.writeFile(f, `t,dt,pGauge_a\r\n${values.map((v, i) => `${i},1,${v}\r\n`).join('')}99,1\n100,1,2,3\n`)
  const r = (await readPressures(f))!
  expect(r.rows).toBe(values.length)
  const { t, v } = r.points(calm)[0].curve
  const right = values.slice(0, 12).map(Number)
  expect(t).toEqual(right.map((_, i) => i))
  v.forEach((x, i) => expect(Math.abs(x - right[i])).toBeLessThanOrEqual(4.5e-16 * Math.abs(right[i])))
})
