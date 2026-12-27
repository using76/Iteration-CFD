import { spawn } from 'node:child_process'
import fsp from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { runProgress, type RunEndWord, type RunInfo, type RunStatus } from '@cfd/shared'
import { closeStatus, createRunManager, type RunManagerDeps } from './manager.js'
import { makeTempWorkspace, REPO_ROOT, type TempWorkspace } from './test-helpers.js'
import type { RunManagerHandle } from './types.js'

describe('run manager path options', () => {
  it('an option that names a file or a folder stays inside the workspace, as the positionals do', async () => {
    const ws: TempWorkspace = await makeTempWorkspace()
    try {
      const argvs: string[][] = []
      const dispatch: RunManagerDeps['dispatch'] = (o) => {
        argvs.push(o.argv)
        throw new Error('not spawned in this test')
      }
      const runs = await createRunManager({ config: ws.config, dispatch })
      try {
        const start = (binary: string, flag: string, value: string) => runs.start({ binary, casePath: 'cases/plume.jsonc', positionals: [], args: [{ flag, value }], label: null })
        for (const [binary, flag] of [
          ['ofgpu-cht', '-csv'],
          ['ofgpu-cht', '-history'],
          ['ofgpu-cht', '-snapshots'],
          ['ofgpu-vof', '-restartFrom'],
          ['ofgpu-ultrafast-verify', '-accurateCase'],
        ] as const) {
          for (const outside of ['../elsewhere/x', path.join(ws.tmp, 'beside')]) await expect(start(binary, flag, outside), `${binary} ${flag} ${outside}`).rejects.toThrow(/outside the workspace/)
        }
        // One inside is passed as the workspace path it names.
        const run = await start('ofgpu-cht', '-csv', path.join(ws.root, 'cases', 'faces.csv'))
        await runs.wait(run.id, { maxMs: 5000 })
        expect(argvs).toEqual([['cases/plume.jsonc', '-csv', 'cases/faces.csv']])
      } finally {
        await runs.shutdown()
      }
    } finally {
      await ws.cleanup()
    }
  })
})

describe('run manager provenance', () => {
  it('start() stamps the case, the mesh and the machine into the record it returns', async () => {
    const ws: TempWorkspace = await makeTempWorkspace()
    try {
      // The mesh the plume case reads, with its summary: what mints a Mesh key.
      const poly = path.join(ws.root, 'cases', 'plume_jsonc', 'constant', 'polyMesh')
      await fsp.mkdir(poly, { recursive: true })
      await fsp.writeFile(path.join(poly, 'points'), '')
      await fsp.writeFile(path.join(poly, '.meshSummary.json'), JSON.stringify({ caseDir: 'cases/plume_jsonc' }))
      const runs = await createRunManager({ config: ws.config })
      try {
        const run = await runs.start({ binary: 'ofgpu-k-epsilon', casePath: 'cases/plume.jsonc', positionals: [], args: [], label: null })
        expect(run.caseId).toBe('cases/plume.jsonc')
        expect(run.meshId).toBe('cases/plume_jsonc/constant/polyMesh/.meshSummary.json#plume_jsonc')
        expect(run.machine?.hostname).toBe(os.hostname())
        // The monitor may or may not have polled; assert the type, never the value.
        expect(typeof run.machine?.gpu).toBe('string')
        expect('gitSha' in run && 'gitDirty' in run).toBe(true)
      } finally {
        await runs.shutdown()
      }
    } finally {
      await ws.cleanup()
    }
  })
})

type Scripted = Array<{ text: string; stream?: 'stdout' | 'stderr' }>
// The lines travel in the environment, never in the -e source, so no quoting
// survives into the script. The child prints each line, then hangs or exits.
const SCRIPT = `const L = JSON.parse(process.env.CFD_SCRIPTED_LINES); for (const l of L) (l.stream === 'stderr' ? process.stderr : process.stdout).write(l.text + '\\n'); if (process.env.CFD_SCRIPTED_HANG === '1') setInterval(() => {}, 1000); else process.exitCode = Number(process.env.CFD_SCRIPTED_CODE)`
function scripted(lines: Scripted, code: number, hang = false): NonNullable<RunManagerDeps['dispatch']> {
  return () => {
    const env = { ...process.env, CFD_SCRIPTED_LINES: JSON.stringify(lines), CFD_SCRIPTED_CODE: String(code), CFD_SCRIPTED_HANG: hang ? '1' : '0' }
    const child = spawn(process.execPath, ['-e', SCRIPT], { env, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true })
    return { child, argv: ['scripted'], mode: 'real' as const }
  }
}

/** Resolves with the run's `exit` event; rejects if none arrives in `ms`. */
function exitOf(runs: RunManagerHandle, id: string, ms = 5000): Promise<RunInfo> {
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => { off(); reject(new Error(`no exit event for ${id} within ${ms} ms`)) }, ms)
    const off = runs.on((ev) => {
      if (ev.type === 'exit' && ev.run.id === id) { clearTimeout(t); off(); resolve(ev.run) }
    })
  })
}

describe('how a run ends', () => {
  const REQUEST = { binary: 'ofgpu-k-epsilon', casePath: 'cases/plume.jsonc', positionals: [], args: [], label: null }

  it('a NaN line with no run ended line still ends the run: exit event, diverged, exit code 1', async () => {
    const ws: TempWorkspace = await makeTempWorkspace()
    const runs = await createRunManager({ config: ws.config, dispatch: scripted([{ text: '*** NaN/Inf ***' }], 1) })
    try {
      const run = await runs.start(REQUEST)
      const exited = exitOf(runs, run.id)
      const out = await exited
      expect(out.status).toBe('diverged')
      expect(out.exitCode).toBe(1)
      expect(typeof out.endedAt).toBe('string')
      expect(out.endWord).toBeUndefined()
    } finally {
      await runs.shutdown()
      await ws.cleanup()
    }
  }, 15_000)

  async function endsWith(lines: Scripted, code: number): Promise<RunInfo> {
    const ws: TempWorkspace = await makeTempWorkspace()
    const runs = await createRunManager({ config: ws.config, dispatch: scripted(lines, code) })
    try {
      const run = await runs.start(REQUEST)
      return await exitOf(runs, run.id)
    } finally {
      await runs.shutdown()
      await ws.cleanup()
    }
  }

  it('closeStatus is the ending table, row for row', () => {
    const rows: Array<{ code: number | null; signal: string | null; current: RunStatus; endWord: RunEndWord | undefined; error: string | null; status: RunStatus }> = [
      { code: 3, signal: null, current: 'running', endWord: 'refused', error: null, status: 'failed' },
      { code: 1, signal: null, current: 'running', endWord: 'error', error: null, status: 'failed' },
      { code: 2, signal: null, current: 'running', endWord: 'diverged', error: null, status: 'diverged' },
      { code: 0, signal: null, current: 'running', endWord: 'budget', error: null, status: 'done' },
      { code: 0, signal: null, current: 'running', endWord: undefined, error: null, status: 'done' },
      { code: 0, signal: null, current: 'running', endWord: undefined, error: 'x', status: 'failed' },
      { code: 1, signal: null, current: 'running', endWord: undefined, error: null, status: 'failed' },
      { code: 3, signal: null, current: 'running', endWord: undefined, error: null, status: 'failed' },
      { code: null, signal: 'SIGTERM', current: 'running', endWord: undefined, error: null, status: 'killed' },
      { code: 1, signal: null, current: 'killed', endWord: undefined, error: null, status: 'killed' },
      { code: 1, signal: null, current: 'diverged', endWord: undefined, error: null, status: 'diverged' },
    ]
    for (const { code, signal, current, endWord, error, status } of rows) {
      expect(closeStatus({ code, signal, current, endWord, error })).toBe(status)
    }
  }, 15_000)

  it('a refused run ends failed with its own word, apart from an errored one', async () => {
    const out = await endsWith([
      { text: 'error: -writeInterval: "10" is not supported by ofgpu', stream: 'stderr' },
      { text: 'run ended: refused | -writeInterval: "10" is not supported by ofgpu | exit code 3' },
    ], 3)
    expect(out.status).toBe('failed')
    expect(out.exitCode).toBe(3)
    expect(out.endWord).toBe('refused')
    expect(out.endDetail).toBe('-writeInterval: "10" is not supported by ofgpu')
    expect(out.error).toBe('-writeInterval: "10" is not supported by ofgpu')
  }, 15_000)

  it('an errored run ends failed with the error word', async () => {
    const out = await endsWith([{ text: 'run ended: error | boom | exit code 1' }], 1)
    expect(out.status).toBe('failed')
    expect(out.exitCode).toBe(1)
    expect(out.endWord).toBe('error')
    expect(out.error).toBe('boom')
  }, 15_000)

  it('a diverged run ends diverged', async () => {
    const out = await endsWith([{ text: 'run ended: diverged | diverged at outer iteration 12: a field went non-finite (NaN/Inf) | exit code 2' }], 2)
    expect(out.status).toBe('diverged')
    expect(out.exitCode).toBe(2)
    expect(out.endWord).toBe('diverged')
  }, 15_000)

  it('a budget run ends done with no error', async () => {
    const out = await endsWith([{ text: 'run ended: budget | 30 iterations reached | exit code 0' }], 0)
    expect(out.status).toBe('done')
    expect(out.exitCode).toBe(0)
    expect(out.endWord).toBe('budget')
    expect(out.error).toBeNull()
  }, 15_000)

  // T20-GUI-01: ofgpu-decompose's notice N1d (SPEC-LIT 138.9) and ofgpu-par's PASS verdict are not errors.
  it('an exit-0 run whose log holds a notice and a PASS verdict ends done with no error', async () => {
    const out = await endsWith([
      { text: "ofgpu-decompose: note: cases/channel: ofgpu-decompose runs the sweep, reduction and Krylov gates of SPEC-LIT 71.8, 72.8 and 73.8 on the case's mesh with the gates' own systems and controls, and uses nothing else the case states (SPEC-LIT 138.9). Not used:", stream: 'stderr' },
      { text: '  system/fvSolution (SIMPLE, solvers/U, solvers/p)', stream: 'stderr' },
      { text: '  (the gates run the same with or without them)', stream: 'stderr' },
      { text: "ofgpu-par: PASS - 2 worlds, 4 rotations, every gate bit for bit (worst == 0) with the whole mesh's iteration counts, 3.2 s" },
    ], 0)
    expect(out.status).toBe('done')
    expect(out.error).toBeNull()
  }, 15_000)

  it('a plain finished run is done and its snapshot carries no end word key at all', async () => {
    const out = await endsWith([{ text: '    400  epsilon res 3.612e-04 (14)  k res 2.081e-04 (9)' }], 0)
    expect(out.status).toBe('done')
    expect(out.endWord).toBeUndefined()
    expect('endWord' in out).toBe(false)
  }, 15_000)

  it('a run stopped while it is still starting is never spawned', async () => {
    const ws: TempWorkspace = await makeTempWorkspace()
    let spawned = 0
    const inner = scripted([{ text: 'iterating 100 times' }], 0, true)
    const runs = await createRunManager({ config: ws.config, dispatch: (o) => { spawned++; return inner(o) } })
    try {
      const run = await runs.start(REQUEST)
      const stopped = await runs.stop(run.id)
      expect(stopped.status).toBe('killed')
      await new Promise((resolve) => setTimeout(resolve, 500))
      expect(spawned).toBe(0)
      expect(runs.get(run.id)?.status).toBe('killed')
    } finally {
      await runs.shutdown()
      await ws.cleanup()
    }
  }, 15_000)

  // GUI-16 4.
  it('progress lines on stderr move the run on, and are neither log nor problem', async () => {
    const ws: TempWorkspace = await makeTempWorkspace()
    const lines: Scripted = [{ text: 'solving' }, { text: 'progress: 3 of 40 iterations, region die', stream: 'stderr' }, { text: 'progress: 12 of 40 iterations, region permissive', stream: 'stderr' }, { text: 'progress: made', stream: 'stderr' }]
    const runs = await createRunManager({ config: ws.config, dispatch: scripted(lines, 0, true) })
    try {
      const run = await runs.start(REQUEST)
      const now = await runs.wait(run.id, { maxMs: 5000, untilIter: 12 })
      expect(now).toMatchObject({ iter: 12, targetIter: 40, part: 'region permissive', pace: { done: 12, unit: 'steps', part: 'region permissive' } })
      await new Promise((done) => setTimeout(done, 200))
      expect(runs.log(run.id, 1, 100).lines.filter((l) => l.stream !== 'system').map((l) => l.text).sort()).toEqual(['progress: made', 'solving'])
    } finally {
      await runs.shutdown()
      await ws.cleanup()
    }
  }, 15_000)

  it('stop() resolves on the process close, not on the guard', async () => {
    const ws: TempWorkspace = await makeTempWorkspace()
    const runs = await createRunManager({ config: ws.config, dispatch: scripted([{ text: 'iterating 100 times' }], 0, true) })
    try {
      const run = await runs.start(REQUEST)
      await runs.wait(run.id, { maxMs: 5000, untilStatus: ['running'] })
      expect(runs.get(run.id)?.status).toBe('running')
      expect(runs.get(run.id)?.targetIter).toBe(100)
      const t0 = Date.now()
      const stopped = await runs.stop(run.id)
      const elapsed = Date.now() - t0
      expect(stopped.status).toBe('killed')
      expect(typeof stopped.endedAt).toBe('string')
      expect(elapsed).toBeLessThan(6000)
    } finally {
      await runs.shutdown()
      await ws.cleanup()
    }
  }, 15_000)
})

// GUI-19 (docs/17 C565): the lines of three real runs of ofgpu-ultrafast (6 fills and 2 end times with 2 checks on finer cells,
// verify -fine, verify -with ofgpu-vof), but for most of the step lines. stdout and stderr are two pipes: in what order the
// lines of one come among those of the other is not known, here as in the studio.
describe('a map and a check have one share, and it only goes up', () => {
  const replay = async (kind: 'map' | 'fine' | 'with', binary: string, args: Array<{ flag: string; value: string | number | boolean }>) => {
    const lines = (JSON.parse(await fsp.readFile(path.join(import.meta.dirname, 'fixtures', 'tankProgress.json'), 'utf8')) as Record<string, Scripted>)[kind]
    const ws: TempWorkspace = await makeTempWorkspace()
    const runs = await createRunManager({ config: ws.config, dispatch: scripted(lines, 0) })
    try {
      // The case ends at 3 s and `with` was asked to 2 s: the program's own end counts.
      await fsp.copyFile(path.join(REPO_ROOT, 'cases', 'sloshingTank.jsonc'), path.join(ws.root, 'cases', 't.jsonc'))
      const seen: RunInfo[] = []
      runs.on((ev) => { if (ev.type === 'updated') seen.push(structuredClone(ev.run)) })
      const run = await runs.start({ binary, casePath: 'cases/t.jsonc', positionals: [], args, label: null })
      await runs.wait(run.id, { maxMs: 60_000 })
      const live = seen.filter((r) => r.status === 'running')
      const shares = live.map((r) => runProgress(r, r.pace?.at ?? 0)?.share ?? null)
      const told = shares.filter((s) => s !== null)
      expect(told).toEqual([...told].sort((a, b) => a - b))
      // Neither the bar's lines nor their part are lines of the log.
      expect(runs.log(run.id, 1, 1000).lines.some((l) => l.text.startsWith('progress:'))).toBe(false)
      return { live, shares, told: [...new Set(told)], parts: [...new Set(live.map((r) => r.part))].filter((p) => p !== undefined) }
    } finally {
      await runs.shutdown()
      await ws.cleanup()
    }
  }
  it('of a map the share is that of its rows; the lines between them say which condition it is at, and its checks have none', async () => {
    const { live, shares, told, parts } = await replay('map', 'ofgpu-ultrafast-map', [{ flag: '-over', value: 'fill=0.3:0.8:0.1' }, { flag: '-over', value: 'run.endTime=40,60' }, { flag: '-verify', value: 2 }, { flag: '-fine', value: true }])
    expect(told.map((s) => Math.round(12 * s))).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    // The time left is the program's own word, the same as beside the table: "[3/12] ...; about 23 s left".
    const third = live.find((r) => r.iter === 3)!
    expect(runProgress(third, third.pace!.at)).toMatchObject({ state: 'told', left: 23, atMost: false })
    expect(parts).toEqual(expect.arrayContaining(['run 1 of 12', 'run 12 of 12', 'check 1 of 2, the fast solver', 'check 1 of 2, the finer cells', 'check 2 of 2, the finer cells']))
    expect(shares.at(-1)).toBeNull()
    // The steps of a check are not the map's: 6,988 of 12 was on the page before.
    expect([Math.max(...live.map((r) => r.iter)), live.at(-1)!.targetIter]).toEqual([12, 12])
  }, 90_000)
  it('a check on finer cells is both halves, half and half', async () => {
    const { live, told, parts } = await replay('fine', 'ofgpu-ultrafast-verify', [{ flag: '-fine', value: true }])
    expect(told[0]).toBeCloseTo(19.1687 / 80)
    expect(told).toContain(0.5)
    expect(told).toContain((40 + 9.45159) / 80)
    expect(told.at(-1)).toBe(1)
    expect(parts).toEqual(['the fast solver', 'the finer cells'])
    // The pace of the first half is not that of the second.
    for (const r of live.filter((r) => r.pace && r.part === 'the fast solver')) expect(runProgress(r, r.pace!.at)).toMatchObject({ state: 'begun', left: null })
  }, 90_000)
  it('a check beside ofgpu-vof is told by the long half, to the end that this run has', async () => {
    const { told, parts } = await replay('with', 'ofgpu-ultrafast-verify', [{ flag: '-with', value: 'ofgpu-vof' }, { flag: '-until', value: 2 }])
    expect(told.at(-1)).toBe(1)
    expect(told.length).toBeGreaterThan(3)
    expect(parts).toEqual(['the accurate solver'])
  }, 90_000)
})
