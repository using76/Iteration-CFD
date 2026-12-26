// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-13: the refusals of probes, forces and averages against the programs' own. Each case is a start of a program on
// the card, so it runs only when asked for: OFGPU_MONITOR_GATE=1 with OFGPU_BIN_DIR.
import { execFile } from 'node:child_process'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { monitorFaults, type MonitorFacts, type MonitorSpec } from '@cfd/shared'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { parseJsonc } from '../formats/casejsonc.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { foamFacts, jsoncFacts } from './monitorFacts.js'

const BIN = process.env.OFGPU_BIN_DIR ?? ''
const call = (name: string, args: string[], cwd: string) => new Promise<{ code: number; said: string }>((resolve) => {
  execFile(path.join(BIN, `${name}.exe`), args, { cwd, timeout: 120_000, windowsHide: true, maxBuffer: 1 << 24 }, (err, out, bad) => resolve({ code: err ? Number(err.code ?? 1) || 1 : 0, said: `${out}\n${bad}`.replace(/\s+/g, ' ') }))
})

describe.skipIf(!process.env.OFGPU_MONITOR_GATE)('the refusals are the programs\'', () => {
  let ws: TempWorkspace
  beforeAll(async () => void (ws = await makeWorkspace()))
  afterAll(() => ws.cleanup())

  it('56 cases at random, 8 of each program (seed 13)', async () => {
    let seed = 13
    const u = () => (seed = (seed * 16807) % 2147483647) / 2147483647
    const one = <T,>(list: readonly T[]): T => list[Math.floor(u() * list.length)]
    const copy = async (name: string, change: (t: string) => string) => {
      const rel = `${name}.jsonc`
      const text = change(await fsp.readFile(path.join(REPO_ROOT, 'cases', `${name}.jsonc`), 'utf8'))
      await fsp.writeFile(path.join(ws.root, rel), text)
      return { rel, json: parseJsonc(text).json }
    }
    const tank = await copy('sloshingTank', (t) => t.replace('[50, 40, 1]', '[10, 8, 1]'))
    const plume = await copy('plume', (t) => t.replace('[98, 42, 20]', '[24, 12, 8]'))
    const tube = await copy('sodShockTube', (t) => t.replace('[200, 1, 1]', '[20, 1, 1]'))
    // The generator writes the fields of every closure; a program takes the case that names its own.
    const channel = async (dir: string, model: string, drivers: string[]) => {
      await call('ofgpu-generate-mesh', ['channel', dir, '6', '6', '6'], ws.root)
      const edit = async (file: string, from: string, to: string) => fsp.writeFile(path.join(ws.root, dir, file), (await fsp.readFile(path.join(ws.root, dir, file), 'utf8')).replaceAll(from, to))
      await edit('constant/momentumTransport', 'kEpsilon', model)
      if (model === 'SpalartAllmaras') await edit('0/nut', 'nutkWallFunction', 'nutLowReWallFunction')
      return foamFacts(path.join(ws.root, dir), drivers, model)
    }
    const duct = await channel('duct', 'kEpsilon', ['ofgpu-buoyant', 'ofgpu-k-epsilon'])
    const facts = async (c: { rel: string; json: unknown }, driver: string) => jsoncFacts(c.json, c.rel, ws.root, [driver])
    const setups: Array<{ binary: string; path: string; args: string[]; facts: MonitorFacts; steady: boolean }> = [
      { binary: 'ofgpu-vof', path: tank.rel, args: ['-endTime', '1e-6'], facts: await facts(tank, 'ofgpu-vof'), steady: false },
      { binary: 'ofgpu-lowmach', path: plume.rel, args: ['-iters', '1'], facts: await facts(plume, 'ofgpu-lowmach'), steady: true },
      { binary: 'ofgpu-compressible', path: tube.rel, args: ['-iters', '1'], facts: await facts(tube, 'ofgpu-compressible'), steady: false },
      { binary: 'ofgpu-k-epsilon', path: 'duct', args: ['-iters', '1'], facts: duct, steady: true },
      { binary: 'ofgpu-buoyant', path: 'duct', args: ['-iters', '1'], facts: duct, steady: true },
      { binary: 'ofgpu-k-omega', path: 'ductOmega', args: ['-iters', '1'], facts: await channel('ductOmega', 'kOmega', ['ofgpu-k-omega']), steady: true },
      { binary: 'ofgpu-sa', path: 'ductSa', args: ['-iters', '1'], facts: await channel('ductSa', 'SpalartAllmaras', ['ofgpu-sa']), steady: true },
    ]
    const cases = Array.from({ length: 56 }, (_, k) => {
      const s = setups[k % setups.length]
      const p = s.facts.programs.find((q) => q.name === s.binary)!
      const { min, max } = s.facts.box!
      const inside = () => min.map((v, i) => Number((v + (0.05 + 0.9 * u()) * (max[i] - v)).toPrecision(6)))
      const walls = s.facts.patches!.filter((q) => q.carries).map((q) => q.name)
      const spec: MonitorSpec = {
        probes: [{ name: 'a', point: inside(), fields: ['U', one(p.fields.slice(1))], interval: 1 }, { name: 'b_2', point: inside(), fields: [one(p.fields)], interval: 3 }],
        forces: [{ name: 'w', patches: [one(walls)], about: [0, 0, 0], pressure: 'full', interval: 1, reference: { U: 1, area: 2, length: 0.5, rho: 1, drag: [1, 0, 0], lift: [0, 1, 0] } }],
        average: !s.steady && u() < 0.5 ? { from: 0, fields: [one(p.fields)], variance: u() < 0.5 } : null,
      }
      const [q, f] = [spec.probes[0], spec.forces[0]]
      const spoil: Array<() => void> = [
        () => void (q.point = q.point.map((v, i) => (i === 1 ? max[1] + 0.3 : v))), () => void (q.fields = ['U', 'nope']), () => void (q.fields = []), () => void (q.fields = ['U', 'U']), () => void (q.name = 'a b'), () => void (q.name = 'b_2'), () => void (q.interval = 0),
        () => void (q.point = [0, 0]), () => void (f.patches = []), () => void (f.patches = ['hull']), () => void (f.patches = [walls[0], walls[0]]), () => void (f.pressure = 'half'), () => void (f.pressure = 'solved'), () => void (f.reference!.U = 0), () => void (f.reference!.lift = [1, 1, 0]), () => void (f.reference!.drag = [0, 0, 0]),
        () => void (spec.average = { from: 0, fields: ['U'], variance: true }), () => void (spec.average = { from: 0, fields: ['nope'], variance: false }), () => void (f.patches = [s.facts.patches!.find((x) => !x.carries)?.name ?? 'hull']), () => void (f.interval = 0),
      ]
      if (u() < 0.8) one(spoil)()
      return { s, p, spec, k }
    })
    const [said, sum] = [[] as string[], { refused: 0, taken: 0 }]
    const judge = async ({ s, p, spec, k }: (typeof cases)[number]) => {
      const file = `m${k}.jsonc`
      await fsp.writeFile(path.join(ws.root, file), JSON.stringify({ ...spec, average: spec.average ?? undefined }))
      const ours = monitorFaults(spec, s.facts, p, { steady: s.steady })
      const r = await call(s.binary, [s.path, ...s.args, '-monitor', file], ws.root)
      const words = ours.map((n) => n.en.replace(/\s+/g, ' ').replace(/(face centres), .*/, '$1'))
      const refused = /output\.(probes|forces|average)/.test(r.said) && r.code !== 0
      if (refused) sum.refused++
      else sum.taken++
      if (refused ? !words.some((w) => r.said.includes(w)) : r.code !== 0 || ours.length > 0) said.push(`${k} ${s.binary} exit ${r.code}: ours ${JSON.stringify(words)}; the program: ${r.said.slice(-500)}`)
    }
    for (const c of cases) await judge(c)
    console.log(JSON.stringify(sum), JSON.stringify(cases.reduce<Record<string, number>>((n, c) => ({ ...n, [c.s.binary]: (n[c.s.binary] ?? 0) + 1 }), {})))
    expect(said).toEqual([])
    expect(sum.refused).toBeGreaterThan(20)
    expect(sum.taken).toBeGreaterThan(4)
  }, 900_000)
})
