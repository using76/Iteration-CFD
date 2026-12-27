// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-14: the pace of a run as the manager times it, and what is kept of a finished one.
import { spawn } from 'node:child_process'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { runProgress, RUN_SPEEDS_KEPT, TANK_MAP_BINARY, type RunInfo } from '@cfd/shared'
import { describe, expect, it, vi } from 'vitest'
import { createRunManager, type RunManagerDeps } from './manager.js'
import { createRunSpeeds } from './speeds.js'
import { makeTempWorkspace, REPO_ROOT } from './test-helpers.js'

const CELLS = 'mesh: 500 cells, 955 internal faces, 1090 boundary faces, 1092 points'
const step = (n: number, t: number) => `step ${String(n).padStart(5)}  t = ${String(t).padStart(10)}  dt      0.004  alphaCo 0.17  x1 sub  p_rgh 3.38e-07 -> 8.22e-09 in 8 iters  continuity 1.20e-05  alpha [-3.31e-24, 1]`

/** A program that prints these lines, one each `wait` ms. */
const says = (lines: string[], wait: number): RunManagerDeps['dispatch'] => (o) => {
  const child = spawn(process.execPath, ['-e', 'const [l,w]=JSON.parse(process.argv[1]);let i=0;const f=()=>{if(i<l.length){console.log(l[i++]);setTimeout(f,w)}};f()', JSON.stringify([lines, wait])], { windowsHide: true })
  return { child, argv: ['fake', ...o.argv], mode: 'real', precision: 'double' } as unknown as ReturnType<NonNullable<RunManagerDeps['dispatch']>>
}

describe('GUI-14: a run is timed', () => {
  it('its pace while it goes; when it is done its speed, without the path or name of its case', async () => {
    const ws = await makeTempWorkspace()
    await fsp.mkdir(path.join(ws.root, 'cases'), { recursive: true })
    await fsp.copyFile(path.join(REPO_ROOT, 'cases', 'sloshingTank.jsonc'), path.join(ws.root, 'cases', 'secretName.jsonc'))
    const lines = [CELLS, ...Array.from({ length: 20 }, (_, i) => step(i + 1, 0.05 * (i + 1))), '20 steps to t = 1 in 5.00 s (4.0 steps/s)']
    const runs = await createRunManager({ config: ws.config, dispatch: says(lines, 300) })
    try {
      const seen: RunInfo[] = []
      runs.on((ev) => ev.type === 'updated' && seen.push(ev.run))
      const run = await runs.start({ binary: 'ofgpu-vof', casePath: 'cases/secretName.jsonc', positionals: [], args: [], label: null })
      expect(run.endTime).toBe(3)
      const end = await runs.wait(run.id, { maxMs: 20_000 })
      const last = seen.filter((r) => r.pace && r.status === 'running').at(-1)!
      expect(last.pace!.done).toBe(1)
      // 0.05 s a line, a line each 0.3 s and a little.
      const p = runProgress(last, last.pace!.at)!
      expect([p.state, p.share]).toEqual(['told', 1 / 3])
      expect(p.left!).toBeGreaterThan(9)
      expect(p.left!).toBeLessThan(20)
      expect([end.status, end.pace]).toEqual(['done', undefined])
      const [kept] = runs.speeds()
      expect(kept).toMatchObject({ program: 'ofgpu-vof', cells: 500, steps: 20, step: 0.25, tank: { round: false, heat: false } })
      const file = await vi.waitFor(() => fsp.readFile(path.join(ws.config.runsDir, 'speeds.json'), 'utf8'))
      expect(file).not.toMatch(/secretName|cases|sloshing/i)
      // The next server knows it still.
      const again = await createRunManager({ config: ws.config })
      expect(again.speeds()).toEqual(runs.speeds())
      await again.shutdown()
      // GUI-23: one with -graph is kept as such.
      expect(kept.tank).not.toHaveProperty('graph')
      await runs.wait((await runs.start({ binary: 'ofgpu-vof', casePath: 'cases/secretName.jsonc', positionals: [], args: [{ flag: '-graph', value: true }], label: null })).id, { maxMs: 20_000 })
      expect(runs.speeds()[0]).toMatchObject({ step: 0.25, tank: { heat: false, graph: true } })
    } finally {
      await runs.shutdown()
      await ws.cleanup()
    }
  }, 40_000)

  it('the check is timed by its long half alone', async () => {
    const ws = await makeTempWorkspace()
    await fsp.copyFile(path.join(REPO_ROOT, 'cases', 'sloshingTank.jsonc'), path.join(ws.root, 'cases', 't.jsonc'))
    const fast = 'step     24  t 3.00000  dt 1.978e-2  Co 0.28  pressure  5 iterations, dt div u 2.7e-6  max |U| 0.212  volume +5.6e-7'
    const runs = await createRunManager({ config: ws.config, dispatch: says([fast, '24 steps to t = 3 s in 0.018 s: 1308.3 steps/s, 2.617e6 cell updates/s', '  accurate run:  56.9 %  t 1.5 of 3 s, step 90, 7 s gone, about 5 s left', 'report in cases/t_verify/verify.md'], 300) })
    try {
      const paces: Array<number | undefined> = []
      runs.on((ev) => ev.type === 'updated' && paces.push(ev.run.pace?.done))
      const run = await runs.start({ binary: 'ofgpu-ultrafast-verify', casePath: 'cases/t.jsonc', positionals: [], args: [], label: null })
      await runs.wait(run.id, { maxMs: 20_000 })
      expect([...new Set(paces)].filter((d) => d !== undefined)).toEqual([1.5])
      expect(runs.speeds()).toEqual([])
    } finally {
      await runs.shutdown()
      await ws.cleanup()
    }
  }, 40_000)

  it('steps are never taken for seconds: -endTime by -deltaT, a sweep of a data centre, the rows of a map', async () => {
    const ws = await makeTempWorkspace()
    await fsp.copyFile(path.join(REPO_ROOT, 'cases', 'coldAisle.dc.jsonc'), path.join(ws.root, 'cases', 'c.dc.jsonc'))
    await fsp.copyFile(path.join(REPO_ROOT, 'cases', 'sloshingTank.jsonc'), path.join(ws.root, 'cases', 't.jsonc'))
    const seen = async (binary: string, casePath: string, args: Array<{ flag: string; value: string | number }>, lines: string[]) => {
      const runs = await createRunManager({ config: ws.config, dispatch: says(lines, 100) })
      const shares: number[] = []
      runs.on((ev) => {
        const p = ev.type === 'updated' && ev.run.pace ? runProgress(ev.run, ev.run.pace.at) : null
        if (p) shares.push(Number(p.share.toFixed(3)))
      })
      const run = await runs.start({ binary, casePath, positionals: [], args, label: null })
      await runs.wait(run.id, { maxMs: 20_000 })
      await runs.shutdown()
      return [...new Set(shares)]
    }
    const iter = (n: number) => `iter ${String(n).padStart(6)}  |U| res 0.0073535  |p| res 7.706e-07  contErr 2.40738e-06`
    const fan = (n: number) => `  iter ${String(n).padStart(5)}  ceilingReturn: Q = 1.0856 m^3/s, dp = 6.4 Pa`
    expect(await seen('ofgpu-lowmach', 'cases/plume.jsonc', [{ flag: '-endTime', value: 0.4 }, { flag: '-deltaT', value: 0.005 }], ['output final state: x/0.4  (transient: the label is the end time; t0 = 0.2 s)', iter(0), iter(19), iter(39)])).toEqual([0.025, 0.5, 1])
    // 600 iterations, and again at five temperatures.
    expect(await seen('ofgpu-datacentre', 'cases/c.dc.jsonc', [], [fan(300), fan(600), fan(300), fan(600)])).toEqual([0.083, 0.167, 0.25, 0.333])
    expect(await seen(TANK_MAP_BINARY, 'cases/t.jsonc', [{ flag: '-over', value: 'fill=0.3,0.4' }], ['2 to run, 2 side by side; Ctrl-C keeps what is done', '[1/2] fill=0.3: 1 kg evaporated; about 3 s left', '[2/2] fill=0.4: 1 kg evaporated; about 0 s left'])).toEqual([0, 0.5, 1])
    await ws.cleanup()
  }, 60_000)

  it('ofgpu-vof on a folder ends when its controlDict says', async () => {
    const ws = await makeTempWorkspace()
    await fsp.mkdir(path.join(ws.root, 'cases/dam/system'), { recursive: true })
    await fsp.writeFile(path.join(ws.root, 'cases/dam/system/controlDict'), 'application x;\nendTime 1.5; // s\ndeltaT 0.001;\n')
    const runs = await createRunManager({ config: ws.config, dispatch: says(['x'], 1) })
    try {
      expect((await runs.start({ binary: 'ofgpu-vof', casePath: 'cases/dam', positionals: [], args: [], label: null })).endTime).toBe(1.5)
      expect((await runs.start({ binary: 'ofgpu-k-epsilon', casePath: 'cases/dam', positionals: [], args: [], label: null })).endTime).toBeNull()
    } finally {
      await runs.shutdown()
      await ws.cleanup()
    }
  }, 40_000)

  it('the newest few dozen are kept, those of this card are given, and a file that is no list is no trouble', async () => {
    const ws = await makeTempWorkspace()
    const file = path.join(ws.root, 'speeds.json')
    const one = (n: number, card: string) => ({ program: 'ofgpu-vof', card, cells: 100, steps: n, step: 1, rest: 1, tank: null, endTime: null })
    const kept = await createRunSpeeds(file)
    for (let i = 1; i <= RUN_SPEEDS_KEPT + 5; i++) await kept.add(one(i, i % 2 ? 'a' : 'b'))
    expect(kept.of('a').map((s) => s.steps).slice(0, 2)).toEqual([53, 51])
    expect(kept.of('a').length + kept.of('b').length).toBe(RUN_SPEEDS_KEPT)
    expect((await createRunSpeeds(file)).of('b')).toEqual(kept.of('b'))
    await fsp.writeFile(file, '{"no": 1')
    expect((await createRunSpeeds(file)).of('a')).toEqual([])
    await ws.cleanup()
  })
})
