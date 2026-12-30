// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-15 1: a tank's result, map and check say when an earlier program made them. The present number is asked of the program
// itself; the files are its own, with the number as it is, without it, and with an earlier one.
import { execFileSync } from 'node:child_process'
import fsp from 'node:fs/promises'
import path from 'node:path'
import { newTankCase, newTankForm, TANK_GENTLE_PRESSURE, TANK_GENTLE_PRESSURE_ACCURATE, TANK_OLDER, type TankMapReply, type TankResultsReply } from '@cfd/shared'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { fakeDatasets, fakeHub, fakeRuns, makeWorkspace, type TempWorkspace } from '../agent/test-fakes.js'
import { findBinary } from '../runs/dispatch.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import type { ToolContext } from './context.js'
import { tankResults, tankResultsTool } from './tank.js'
import { tankMap } from './tankMap.js'
import { presentNumerics } from './tankProgram.js'

const EXE = findBinary({ binDir: process.env.OFGPU_BIN_DIR ?? null, workspaceRoot: REPO_ROOT }, 'ofgpu-ultrafast', 'single')
let ws: TempWorkspace
let ctx: ToolContext
const put = async (rel: string, text: string) => {
  await fsp.mkdir(path.dirname(path.join(ws.root, rel)), { recursive: true })
  await fsp.writeFile(path.join(ws.root, rel), text)
}
beforeAll(async () => {
  ws = await makeWorkspace()
  ctx = { config: { ...ws.config, demo: false, binDir: EXE ? path.dirname(EXE) : null }, hub: fakeHub(), datasets: fakeDatasets(), sessionId: 's1', signal: new AbortController().signal, workspaceRoot: ws.root, settings: { autoApprove: 'reads', locale: 'ko' }, runs: { ...fakeRuns(), list: () => [] } } as unknown as ToolContext
  await put('cases/t.jsonc', newTankCase(newTankForm()))
})
afterAll(() => ws.cleanup())

/** The program's files as `name` would have written them; null: as before it had a name. */
async function results(name: string | null) {
  const numerics = name && Number(name.split(' ').at(-1))
  for (const dir of ['t_ultrafast', 't_verify/fast', 't_verify/fine']) {
    await put(`cases/${dir}/tankHistory.csv`, 't,liquidVolume,evaporatedMass,breakingLoss\n0,1,0,0\n1,1,0.3,0\n')
    await fsp.rm(path.join(ws.root, `cases/${dir}/program.json`), { force: true })
    if (name) await put(`cases/${dir}/program.json`, JSON.stringify({ case: 't.jsonc', cells: [48, 32, 32], endTime: 1, numerics, program: name }, null, 2))
  }
  await put('cases/t_map/map.csv', `run,fill,trust,warnings,naturalPeriod,time,steps,evaporatedMass,error,sameRunAs${name ? ',program' : ''}\n1,0.3,yes,,1.6,1,36,5.2636680990700725e-3,,${name ? `,${name}` : ''}\n`)
  await put('cases/t_verify/verify.md', `# 격자 점검 보고서: t\n\n**결론:** 5 % 이내.\n\n| | 빠른 솔버 | 더 잘게 나눈 격자 |\n|---|---|---|\n| 버전 | ${name ? `${name}, ` : ''}e1a6af887bce731f (15.1 MB, 2026-12-26 UTC) | e1a6af887bce731f |\n| 이력 | \`fast/tankHistory.csv\` | \`fine/tankHistory.csv\` |\n`)
  const r = (await tankResults('cases/t.jsonc', ctx)).data as TankResultsReply
  const told = JSON.stringify((await tankResultsTool.run({ path: 'cases/t.jsonc' }, ctx)).data)
  return { made: [r.results[0].made, r.verify!.made, ((await tankMap('cases/t.jsonc', ctx)).data as TankMapReply).made], still: r.still, told: told.split(TANK_OLDER.en).length - 1 }
}

describe.skipIf(!EXE)('which program made a result', () => {
  it('the present number is the program’s own word, asked once', async () => {
    const said = /^program: ofgpu-ultrafast \S+ numerics (\d+)$/m.exec(execFileSync(EXE!, [path.join(ws.root, 'cases/t.jsonc'), '-check'], { encoding: 'utf8' }))
    const asked = presentNumerics(EXE)
    expect(await asked).toBe(said ? Number(said[1]) : null)
    expect(presentNumerics(EXE)).toBe(asked)
    expect(await presentNumerics(null)).toBeNull()
    expect(await presentNumerics(path.join(ws.root, 'none.exe'))).toBeNull()
  })
  it('a history, a check and a map: of this program, without a number, and of numerics 9', async () => {
    const now = await presentNumerics(EXE)
    if (now === null) return // a build that has no number yet
    const all = (numerics: number | null, older: boolean) => [1, 2, 3].map(() => ({ numerics, older }))
    expect(await results(`ofgpu-ultrafast 0.1.0 numerics ${now}`)).toMatchObject({ made: all(now, false), told: 0 })
    expect(await results(null)).toMatchObject({ made: all(null, true), told: 2 })
    expect(await results('ofgpu-ultrafast 0.1.0 numerics 9')).toMatchObject({ made: all(9, true), told: 2 })
  })
  it('the assistant is told of the pressure of a shut tank shaken gently', async () => {
    const told = async (loss: number) => {
      await put('cases/t_ultrafast/tankHistory.csv', `t,ty,liquidVolume,evaporatedMass,breakingLoss,p0\n0,0,1,0,0,101325\n1,0.1,1,0.3,${loss},100000\n`)
      return JSON.stringify((await tankResultsTool.run({ path: 'cases/t.jsonc' }, ctx)).data).includes(JSON.stringify(TANK_GENTLE_PRESSURE.en).slice(1, -1))
    }
    expect([await told(0), await told(1)]).toEqual([true, false])
    // GUI-24: the accurate program runs such a tank too, by the same law, and says so in its own words.
    const accurate = async (loss: number) => {
      await put('cases/t_jsonc/tankHistory.csv', `t,ty,liquidVolume,evaporatedMass,breakingLoss,p0\n0,0,1,0,0,101325\n1,0.1,1,0.3,${loss},100000\n`)
      const d = (await tankResultsTool.run({ path: 'cases/t.jsonc' }, ctx)).data as { runs: Array<{ program: string; gasPressureCaution?: string }> }
      return d.runs.find((r) => r.program === 'ofgpu-vof')?.gasPressureCaution ?? null
    }
    expect([await accurate(0), await accurate(1)]).toEqual([TANK_GENTLE_PRESSURE_ACCURATE.en, null])
    await fsp.rm(path.join(ws.root, 'cases/t_jsonc'), { recursive: true })
  })
  it('a program.json that lay there before this run began is not of it', async () => {
    await results('ofgpu-ultrafast 0.1.0 numerics 9')
    const run = { id: 'r1', binary: 'ofgpu-ultrafast', outputRoot: 'cases/t_ultrafast', casePath: 'cases/t.jsonc', status: 'done', startedAt: new Date(Date.now() + 6e4).toISOString(), argv: [], endTime: 1 }
    const later = { ...ctx, runs: { ...ctx.runs, list: () => [run], log: () => ({ lines: [] }) } } as unknown as ToolContext
    expect(((await tankResults('cases/t.jsonc', later)).data as TankResultsReply).results[0].made!.numerics).toBeNull()
  })
})
