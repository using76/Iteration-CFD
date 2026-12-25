// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// How long a step of ofgpu-vof takes on the tanks of the studio's form, for the numbers in shared/src/tankSpeed.ts.
//
//   npx tsx scripts/tank-speed.ts run --bin <folder of ofgpu-vof> --out <file.jsonl> [--rounds 3] [--cells 2000,50000,400000]
//   npx tsx scripts/tank-speed.ts fit <file.jsonl> ...
//
// `run` takes both preconditioners by turns, with and without evaporation, and asks nvidia-smi all the while what the other
// programs on the card do. `fit` prints TANK_SPEED, to be put into tankSpeed.ts, and how far each run is from it.
import { spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { newTankCase, newTankForm, tankAccurateStep, tankCellsFor, withTankEvaporation, type TankForm } from '@cfd/shared'

interface Row {
  cells: number
  heat: boolean
  preconditioner: string
  steps: number
  /** Of the stepping alone, and of the whole program, s. */
  seconds: number
  all: number
  /** Percent of the card's time that the other programs took, the mean of the samples. */
  others: number
}

/** Seconds of tank time that keep a run to a minute or so. */
const SPAN: Array<[number, number]> = [[5e3, 3], [1e5, 1], [Infinity, 0.35]]

function tank(cells: number, heat: boolean, preconditioner: string): TankForm {
  let f = withTankEvaporation({ ...newTankForm(), loads: null }, heat)
  f = { ...f, cells: tankCellsFor(f, (2 / cells) ** (1 / 3)) }
  // It moves from the start: a tank at rest is solved in no time at all.
  return { ...f, motion: { ...f.motion!, ramp: 0, moves: { ...f.motion!.moves, roll: [{ amplitude: 4, period: 1.4, phase: 90 }] } }, accurateStep: tankAccurateStep(f), endTime: SPAN.find(([n]) => cells < n)![1], pressureSolver: { preconditioner, own: true } }
}

async function once(exe: string, dir: string, cells: number, heat: boolean, preconditioner: string): Promise<Row> {
  const f = tank(cells, heat, preconditioner)
  const file = path.join(dir, `t${cells}_${heat ? 'heat' : 'cold'}_${preconditioner}.jsonc`)
  fs.writeFileSync(file, newTankCase(f))
  const started = Date.now()
  const p = spawn(exe, [file, '-noWrite', '-reportEvery', '1000000'], { windowsHide: true })
  let said = ''
  p.stdout.on('data', (b) => (said += String(b)))
  p.stderr.on('data', (b) => (said += String(b)))
  const samples = new Map<number, number>()
  let n = 0
  const watch = spawn('nvidia-smi', ['pmon', '-s', 'u', '-d', '1'], { windowsHide: true })
  let rest = ''
  watch.stdout.on('data', (b) => {
    const lines = (rest + String(b)).split('\n')
    rest = lines.pop()!
    for (const l of lines) {
      const v = l.trim().split(/\s+/)
      if (v[0] === '#') continue
      // One sample of all programs begins with the first of them.
      if (!samples.size || samples.has(Number(v[1]))) {
        n++
        samples.clear()
      }
      samples.set(Number(v[1]), 1)
      if (Number(v[1]) !== p.pid && v[3] !== '-') busy += Number(v[3])
    }
  })
  let busy = 0
  const code = await new Promise((done) => p.on('close', done))
  watch.kill()
  const m = /(\d+) steps to t = \S+ in ([\d.]+) s/.exec(said)
  if (code !== 0 || !m) throw new Error(`${file}: ${said.slice(-800)}`)
  return { cells: f.cells[0] * f.cells[1] * f.cells[2], heat, preconditioner, steps: Number(m[1]), seconds: Number(m[2]), all: (Date.now() - started) / 1000, others: n ? busy / n : NaN }
}

const [command, ...rest] = process.argv.slice(2)
const flag = (name: string, or: string): string => (rest.includes(name) ? rest[rest.indexOf(name) + 1] : or)
if (command === 'run') {
  const out = flag('--out', 'tank-speed.jsonl')
  const exe = path.join(flag('--bin', '.'), process.platform === 'win32' ? 'ofgpu-vof.exe' : 'ofgpu-vof')
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tank-speed-'))
  for (let round = 0; round < Number(flag('--rounds', '3')); round++)
    for (const cells of flag('--cells', '2000,50000,400000').split(',').map(Number))
      for (const heat of [false, true])
        for (const q of round % 2 ? ['cartesianMG', 'DIC'] : ['DIC', 'cartesianMG']) {
          const row = await once(exe, dir, cells, heat, q)
          fs.appendFileSync(out, `${JSON.stringify(row)}\n`)
          console.log(`${row.cells} ${heat ? 'heat' : 'cold'} ${q}: ${row.steps} steps, ${((1000 * row.seconds) / row.steps).toFixed(1)} ms each, ${(row.all - row.seconds).toFixed(1)} s round them, others ${row.others.toFixed(0)} %`)
        }
  fs.rmSync(dir, { recursive: true })
}

if (command === 'fit') {
  const rows = rest.flatMap((f) => fs.readFileSync(f, 'utf8').trim().split('\n').map((l) => JSON.parse(l) as Row))
  const mean = (v: number[]) => Math.exp(v.reduce((a, b) => a + Math.log(b), 0) / v.length)
  // What a step would take alone on the card.
  const alone = (r: Row) => ((1000 * r.seconds) / r.steps) * (1 - r.others / 100)
  const sizes = [...new Set(rows.map((r) => r.cells))].sort((a, b) => a - b)
  // More cells do not take less time: sizes that seem to by the scatter of the runs share their mean.
  const of = (q: string, heat: boolean): number[] => {
    const v = sizes.map((n) => rows.filter((r) => r.cells === n && r.preconditioner === q && r.heat === heat).map(alone))
    for (let i = 1; i < v.length; i++) if (mean(v[i]) < mean(v[i - 1])) v[i - 1] = v[i] = [...v[i - 1], ...v[i]]
    return v.map((w) => Number(mean(w).toPrecision(3)))
  }
  const both = (q: string) => ({ cold: of(q, false), heat: of(q, true) })
  const steps = { DIC: both('DIC'), cartesianMG: both('cartesianMG') }
  const loads = rows.map((r) => r.others)
  console.log(`export const TANK_SPEED: TankSpeed = ${JSON.stringify({ cells: sizes, round: Number(mean(rows.map((r) => r.all - r.seconds)).toFixed(1)), measuredAt: [Math.round(Math.min(...loads)), Math.round(Math.max(...loads))], steps })}`)
  for (const r of rows) {
    const told = steps[r.preconditioner as 'DIC'][r.heat ? 'heat' : 'cold'][sizes.indexOf(r.cells)] / (1 - r.others / 100)
    const took = (1000 * r.seconds) / r.steps
    console.log(`${r.cells} ${r.heat ? 'heat' : 'cold'} ${r.preconditioner}, others ${r.others.toFixed(0)} %: told ${told.toFixed(0)} ms, took ${took.toFixed(0)}, ratio ${(told / took).toFixed(2)}`)
  }
}
