// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-12: pressing "own period" and "long enough", saving, taking both back and saving again gives the file's very bytes.
import fs from 'node:fs'
import path from 'node:path'
import { newTankCase, readTankForm, TANK_EXAMPLE_IDS, TANK_MOVES, tankEdits, tankExample, tankMoveOwn, tankShortRun, withTankOwnPeriod, type TankForm } from '@cfd/shared'
import { describe, expect, it } from 'vitest'
import { parseJsonc } from '../formats/casejsonc.js'
import { REPO_ROOT } from '../runs/test-helpers.js'
import { applyTankEdits } from './tank.js'

const TABLES = TANK_EXAMPLE_IDS.map((id) => tankExample(id).form.fluid)
const read = (text: string) => {
  const { json } = parseJsonc(text)
  // A named fluid needs its table: those of the examples are at hand.
  for (const table of [null, ...TABLES]) {
    const r = readTankForm(json, table)
    if (r.ok) return { json, table, form: r.form }
  }
  return { json, table: null, form: null }
}
const DIR = path.join(REPO_ROOT, 'ultrafast-mode', 'cases')
const FILES = fs.readdirSync(DIR).filter((n) => n.endsWith('.jsonc')).map((n): [string, string] => [n, fs.readFileSync(path.join(DIR, n), 'utf8')])
const CASES: Array<[string, string]> = [...TANK_EXAMPLE_IDS.map((id): [string, string] => [id, newTankCase(tankExample(id).form)]), ...FILES, ['sloshingTank', fs.readFileSync(path.join(REPO_ROOT, 'cases', 'sloshingTank.jsonc'), 'utf8')]]

describe('G4: taken back byte for byte, with a save between', () => {
  const done: string[] = []
  it.each(CASES)('%s', (name, text) => {
    const { json, table, form } = read(text)
    if (!form?.motion || form.motion.table || form.motion.sea) return
    const move = TANK_MOVES.find((m) => form.motion!.moves[m].length && tankMoveOwn(form, m).own !== null)
    if (!move) return
    const pressed = withTankOwnPeriod(form, move, 0)
    const long = (f: TankForm): TankForm => ({ ...f, endTime: tankShortRun(f)?.end ?? f.endTime * 2 })
    const saved = applyTankEdits(text, tankEdits(json, long(pressed), table))
    expect(saved).not.toBe(text)
    const again = read(saved)
    expect(again.form!.motion!.moves[move][0].period).toBe(pressed.motion!.moves[move][0].period)
    // Not saved, it is the form itself again: nothing to write.
    expect(applyTankEdits(text, tankEdits(json, form, table))).toBe(text)
    expect(applyTankEdits(saved, tankEdits(again.json, form, table))).toBe(text)
    done.push(name)
  })
  it('was tried on several files', () => {
    console.info(`G4: ${done.join(', ')}`)
    expect(done.length).toBeGreaterThanOrEqual(4)
  })
})
