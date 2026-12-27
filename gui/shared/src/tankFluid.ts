// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The liquid of a tank by its name and pressure (GUI-04). The numbers are the
// fast program's own (`ofgpu-ultrafast fluid <name> <Pa>`, ultrafast-mode/THEORY.md 13);
// nothing here knows an equation of state. A case holds them as numbers, for
// both programs, with one comment line that names the fluid and its pressure; or
// it holds `vof.fluid` and `vof.pressure`, which both read (SPEC-LIT 20.20).
import { z } from 'zod'
import type { Locale } from './i18n'

/** The names `ofgpu-ultrafast fluid` knows, in its order. */
export const TANK_CRYOGENS = ['nitrogen', 'parahydrogen', 'normalHydrogen', 'carbonDioxide', 'methane', 'oxygen'] as const
export type TankCryogen = (typeof TANK_CRYOGENS)[number]
export const isTankCryogen = (v: unknown): v is TankCryogen => (TANK_CRYOGENS as readonly unknown[]).includes(v)

/** Absolute pressure a fluid starts at, Pa: 1 atm, and for carbon dioxide, which has no liquid there, the 7 bar of its carriers. */
export const TANK_START_PRESSURE: Record<TankCryogen, number> = { nitrogen: 101325, parahydrogen: 101325, normalHydrogen: 101325, carbonDioxide: 700000, methane: 101325, oxygen: 101325 }

/** The short names used before there was a table. */
export const TANK_ALIAS: Record<'LN2' | 'LH2' | 'LCO2', TankCryogen> = { LN2: 'nitrogen', LH2: 'parahydrogen', LCO2: 'carbonDioxide' }

const SidesSchema = z.object({ rho: z.number().positive(), mu: z.number().positive(), cp: z.number().positive(), kappa: z.number().positive() })
/** What `ofgpu-ultrafast fluid <name> <Pa>` prints: the liquid and its vapour as they are together at that pressure, SI. */
export const TankSaturatedSchema = z.object({
  name: z.enum(TANK_CRYOGENS),
  pressure: z.number().positive().describe('Absolute, Pa'),
  TSat: z.number().positive().describe('K'),
  latentHeat: z.number().positive().describe('J/kg'),
  sigma: z.number().nonnegative().describe('N/m'),
  molarMass: z.number().positive().describe('kg/mol'),
  beta: z.number().optional().describe('How much the liquid expands with heat, 1/K; programs before UF-07a do not print it'),
  liquid: SidesSchema,
  vapour: SidesSchema,
})
export type TankSaturated = z.infer<typeof TankSaturatedSchema>

/** One row of `ofgpu-ultrafast fluid`: where a fluid has a liquid and a vapour. */
export const TankFluidRangeSchema = z.object({ name: z.string(), pressure: z.tuple([z.number(), z.number()]), temperature: z.tuple([z.number(), z.number()]) })
export type TankFluidRange = z.infer<typeof TankFluidRangeSchema>

export interface TankWords {
  ko: string
  en: string
}
export const tankWords = (w: TankWords, locale: Locale): string => (locale === 'ko' ? w.ko : w.en)

/** bar with the digits that say it. */
export const barOf = (pa: number, digits = 6): number => Number((pa / 1e5).toPrecision(digits))
/** Pa of a pressure typed in bar, without the noise of the product. */
export const paOf = (bar: number): number => Number((bar * 1e5).toPrecision(12))
const cut = (v: number, up: boolean): number => {
  const unit = 10 ** (Math.floor(Math.log10(v)) - 2)
  return Number(((up ? Math.ceil(v / unit) : Math.floor(v / unit)) * unit).toPrecision(3))
}
/** A range of pressure in bar, rounded inwards: both ends are in it. */
export const barRange = ([low, high]: readonly [number, number]): [number, number] => [cut(low / 1e5, true), cut(high / 1e5, false)]

/** Where the table missed its own bar of 3 % against NIST's web book (ultrafast-mode/THEORY.md 13.4). */
export const TANK_FLUID_MISSED: Partial<Record<TankCryogen, TankWords>> = {
  parahydrogen: { ko: '이 표의 수소는 끈끈한 정도가 기준(3 %)에 못 미칩니다. NIST 값과 액체는 3.2 %, 증기는 10.7 %까지 다릅니다', en: "The viscosity of hydrogen misses the table's bar of 3 %: up to 3.2 % from NIST in the liquid and 10.7 % in the vapour" },
  normalHydrogen: { ko: '이 표의 노멀 수소는 끈끈한 정도(액체 3.2 %, 증기 10.7 %까지)와 표면장력(21 %까지)이 NIST 값과 기준(3 %)보다 더 다릅니다', en: "Viscosity (up to 3.2 % in the liquid, 10.7 % in the vapour) and surface tension (up to 21 %) of normal hydrogen miss the table's bar of 3 % against NIST" },
  methane: { ko: '이 표의 메탄은 끈끈한 정도가 기준(3 %)에 못 미칩니다. NIST 값과 8.4 %까지 다릅니다', en: "The viscosity of methane misses the table's bar of 3 %: up to 8.4 % from NIST" },
  carbonDioxide: { ko: '이 표의 이산화탄소는 표면장력이 기준(3 %)에 못 미칩니다. NIST 값과 4.0 %까지 다릅니다', en: "The surface tension of carbon dioxide misses the table's bar of 3 %: up to 4.0 % from NIST" },
}

export const TANK_FLUID_KO: Record<TankCryogen, string> = { nitrogen: '질소', parahydrogen: '파라수소', normalHydrogen: '노멀 수소', carbonDioxide: '이산화탄소', methane: '메탄', oxygen: '산소' }

/** A refusal of the program in both languages: its own words, and the same said in Korean with its numbers. Words not known here stay as they are. */
export function tankFluidWords(said: string): TankWords {
  const en = said.replace(/^\s*(ofgpu-ultrafast: )?/, '').trim()
  const unknown = /^"(.*)" is not a fluid known here; the fluids are (.+)$/.exec(en)
  if (unknown) return { en, ko: `"${unknown[1]}"은(는) 표에 없는 유체입니다. 쓸 수 있는 이름: ${unknown[2]}` }
  const range = /^(\S+) (Pa|K): (no liquid below the triple point|above ([\d.]+) of the critical temperature, or not a number); the range of (\w+) is ([\d.]+) to ([\d.]+) K, ([\d.]+) to ([\d.]+) Pa$/.exec(en)
  if (!range) return { ko: en, en }
  const [, value, unit, , high, name, , , p0, p1] = range
  const [low, top] = barRange([Number(p0), Number(p1)])
  const fluid = isTankCryogen(name) ? TANK_FLUID_KO[name] : name
  const given = unit === 'Pa' && Number.isFinite(Number(value)) ? `${barOf(Number(value))} bar` : `${value} ${unit}`
  const why = high === undefined ? '이렇게 낮으면 액체가 없습니다(삼중점 아래)' : `임계온도의 ${high}배보다 뜨거워지는 압력이라 표에 없습니다`
  return { en: `${en} (${low} to ${top} bar)`, ko: `${fluid} ${given}: ${why}. 쓸 수 있는 절대압력은 ${low}~${top} bar입니다` }
}

// ---------------------------------------------------------------------------
// The name in a case
// ---------------------------------------------------------------------------

type Json = Record<string, unknown>
const isObj = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v)

/** The comment line above `vof.phases` that names the fluid the numbers below it are of. */
export const tankFluidLine = (f: Pick<TankSaturated, 'name' | 'pressure'>): string => `// Tank fluid: ${f.name} at ${f.pressure} Pa, absolute. The numbers of both phases are those of "ofgpu-ultrafast fluid" at saturation.`
export const TANK_FLUID_LINE = /^[ \t]*\/\/ Tank fluid: (\w+) at ([\d.eE+-]+) Pa\b[^\r\n]*/m

/** The fluid a case says it holds: by its keys, or by the comment beside its numbers. Keys that say nothing usable are left to `namedFluidFault`. */
export function tankFluidClaim(text: string, json: unknown): { name: string; pressure: number; named: boolean } | null {
  const vof = isObj(json) && isObj(json.vof) ? json.vof : {}
  if (vof.fluid !== undefined || vof.pressure !== undefined) return typeof vof.fluid === 'string' && typeof vof.pressure === 'number' ? { name: vof.fluid, pressure: vof.pressure, named: true } : null
  const m = TANK_FLUID_LINE.exec(text)
  return m && isTankCryogen(m[1]) && Number(m[2]) > 0 ? { name: m[1], pressure: Number(m[2]), named: false } : null
}

/** What is wrong with `vof.fluid` and `vof.pressure` before a table is asked: the refusals of both programs (`write_numbers`, ultrafast-mode/src/case.rs and rust/src/vof_fluid.rs). */
export function namedFluidFault(json: unknown): { pointer: '/vof/fluid' | '/vof/pressure'; words: TankWords } | null {
  const vof = isObj(json) && isObj(json.vof) ? json.vof : null
  if (!vof || (vof.fluid === undefined && vof.pressure === undefined)) return null
  if (vof.fluid === undefined) return { pointer: '/vof/pressure', words: { en: 'belongs to vof.fluid, which the case does not state', ko: 'vof.fluid와 함께 쓰는 값인데 케이스에 vof.fluid가 없습니다' } }
  if (typeof vof.fluid !== 'string') return { pointer: '/vof/fluid', words: { en: `${JSON.stringify(vof.fluid)}; it is a name`, ko: `${JSON.stringify(vof.fluid)}: 유체의 이름이어야 합니다` } }
  if (!isTankCryogen(vof.fluid)) return { pointer: '/vof/fluid', words: tankFluidWords(`"${vof.fluid}" is not a fluid known here; the fluids are ${TANK_CRYOGENS.map((n) => `"${n}"`).join(', ')}`) }
  if (vof.pressure === undefined) return { pointer: '/vof/pressure', words: { en: 'missing; vof.fluid needs the absolute pressure of the tank, Pa', ko: 'vof.fluid에는 탱크의 절대압력(Pa)이 필요합니다' } }
  if (typeof vof.pressure !== 'number') return { pointer: '/vof/pressure', words: { en: `${JSON.stringify(vof.pressure)}; it is a number, Pa, absolute`, ko: `${JSON.stringify(vof.pressure)}: 절대압력(Pa)을 숫자로 적어야 합니다` } }
  return null
}

/** The names the programs give the phases of a fluid it is told by name. */
export const tankPhaseNames = (name: string): [string, string] => [`${name}Liquid`, `${name}Vapour`]

/**
 * The case with the numbers of the fluid it names typed in where it states none itself, and without the name: `write_numbers` of
 * rust/src/vof_fluid.rs, which gives cp and kappa to every case with a temperature. ofgpu-ultrafast goes by the evaporation,
 * and takes neither without the other.
 */
export function withTankNumbers(json: unknown, table: TankSaturated): Json {
  const out = structuredClone(json) as Json
  const vof = out.vof as Json
  delete vof.fluid
  delete vof.pressure
  const hot = isObj(out.initial) && out.initial.T !== undefined && out.initial.T !== null
  // As contains_key: a key that holds null is stated, and is the reader's to refuse.
  const put = (o: Json, key: string, value: unknown) => {
    if (o[key] === undefined) o[key] = value
  }
  put(vof, 'phases', [{}, {}])
  if (Array.isArray(vof.phases) && vof.phases.length === 2) {
    const names = tankPhaseNames(table.name)
    for (const [i, side] of [table.liquid, table.vapour].entries()) {
      const p: unknown = vof.phases[i]
      if (!isObj(p)) continue
      put(p, 'name', names[i])
      put(p, 'rho', side.rho)
      if (p.nu === undefined) put(p, 'mu', side.mu)
      if (hot) {
        put(p, 'cp', side.cp)
        put(p, 'kappa', side.kappa)
      }
    }
  }
  put(vof, 'sigma', table.sigma)
  const change = vof.phaseChange
  // The cavitation models take none of these.
  if (isObj(change) && (change.model === 'Lee' || change.model === 'InterfaceHeat')) {
    put(change, 'TSat', table.TSat)
    put(change, 'latentHeat', table.latentHeat)
    if (change.model === 'InterfaceHeat' && ['Tanasawa', 'Schrage'].includes(String(change.kinetics).trim())) put(change, 'molarMass', table.molarMass)
  }
  return out
}
