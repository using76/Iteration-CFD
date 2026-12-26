// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Three cargoes to begin a tank from (GUI-10): a laboratory cylinder of liquid nitrogen and one tank of a ship each of
// liquid hydrogen and liquid carbon dioxide. Each begins at sizes that somebody published and says which numbers those
// are, and by whom; every other number is a choice of ours and is called so. None of them is that ship or that test. What
// is written is an ordinary case; a comment on top of it keeps what it began from (docs/17 C441).
import type { Locale } from './i18n'
import { newTankForm, tankCellsFor, tankExtent, tankLevelAt, tankVolume, withTankClosed, withTankSaturated, withTankShape, type TankForm } from './tank'
import { barOf, type TankSaturated, type TankWords } from './tankFluid'
import { withTankPressure } from './tankPressure'

export const TANK_EXAMPLE_IDS = ['labNitrogen', 'shipHydrogen', 'shipCarbonDioxide'] as const
export type TankExampleId = (typeof TANK_EXAMPLE_IDS)[number]

export interface TankSource {
  title: string
  url: string
}
export interface TankExampleFact {
  what: TankWords
  value: TankWords
  /** Who states it: places in the example's `sources`. None = we chose it. */
  by: readonly number[]
}
export interface TankExample {
  id: TankExampleId
  title: TankWords
  form: TankForm
  facts: readonly TankExampleFact[]
  sources: readonly TankSource[]
  /** What the figures of such a run are not. */
  cautions: readonly TankWords[]
}

export const TANK_CHOSEN: TankWords = { ko: '우리가 고른 값', en: 'our choice' }
export const tankSay = (w: TankWords, locale: Locale): string => (locale === 'ko' ? w.ko : w.en)

// `ofgpu-ultrafast fluid <name> <Pa>`, as it printed them; a test asks the program again. A save asks it too.
const NITROGEN: TankSaturated = { TSat: 80.8446488, beta: 0.00598769315, latentHeat: 194518.03, liquid: { cp: 2060.61552, kappa: 0.137858622, mu: 0.00014062234, rho: 789.996654 }, molarMass: 0.02801348, name: 'nitrogen', pressure: 150000, sigma: 0.00812287297, vapour: { cp: 1152.42892, kappa: 0.00761011344, mu: 5.71888192e-6, rho: 6.62870025 } }
const HYDROGEN: TankSaturated = { TSat: 20.2712507, beta: 0.0167142225, latentHeat: 446066.072, liquid: { cp: 9728.97026, kappa: 0.100643485, mu: 0.0000131865856, rho: 70.8280952 }, molarMass: 0.00201588, name: 'parahydrogen', pressure: 101325, sigma: 0.00192933335, vapour: { cp: 12027.6907, kappa: 0.0166978869, mu: 1.083292e-6, rho: 1.33860287 } }
const CARBON_DIOXIDE: TankSaturated = { TSat: 237.615722, beta: 0.00380711089, latentHeat: 314188.468, liquid: { cp: 2036.03978, kappa: 0.151341875, mu: 0.000179909712, rho: 1098.61014 }, molarMass: 0.0440098, name: 'carbonDioxide', pressure: 1180000, sigma: 0.0112383561, vapour: { cp: 1077.33688, kappa: 0.0132712156, mu: 1.2129504e-5, rho: 30.6358548 } }

type Moves = Partial<NonNullable<TankForm['motion']>['moves']>
/** A closed round tank of this fluid, the liquid at `liquidT` and the gas at boiling, on cells of about `cell` m. */
function tank(name: string, t: TankSaturated, shape: Partial<Pick<TankForm, 'axis' | 'radius' | 'length' | 'headDepth'>>, cell: number, liquidT: number, moves: Moves, ramp: number, endTime: number): TankForm {
  const plain = newTankForm()
  const round = withTankShape(withTankSaturated(plain, t), { shape: 'cylinder', ...shape })
  const f = withTankClosed({ ...round, name, size: tankExtent(round), cells: tankCellsFor(round, cell), evaporation: { ...round.evaporation!, liquidT, gasT: t.TSat }, motion: { ...plain.motion!, ramp, moves: { ...plain.motion!.moves, roll: [], ...moves } }, endTime }, true)
  return withTankPressure(null, f)
}

const n = (v: number, digits = 3): string => String(Number(v.toPrecision(digits)))
const celsius = (K: number): string => `${(K - 273.15).toFixed(1)} °C`
const fact = (ko: string, en: string, value: TankWords, by: readonly number[] = []): TankExampleFact => ({ what: { ko, en }, value, by })

const pressureFact = (f: TankForm): TankExampleFact =>
  fact('기체 압력(절대)', 'Gas pressure (absolute)', { ko: `${n(barOf(f.fluid!.pressure), 4)} bar. 이 압력에서 끓는점은 ${celsius(f.fluid!.TSat)}`, en: `${n(barOf(f.fluid!.pressure), 4)} bar, at which it boils at ${celsius(f.fluid!.TSat)}` })
const cellFact = (f: TankForm): TankExampleFact => fact('칸 수와 계산 시간', 'Cells and end time', { ko: `${f.cells.join(' × ')}칸, ${f.endTime}초`, en: `${f.cells.join(' × ')}, ${f.endTime} s` })
const rollFact = (f: TankForm): TankExampleFact => {
  const [r, q] = [f.motion!.moves.roll[0], f.motion!.moves.pitch[0]]
  return fact('움직임', 'Motion', { ko: `좌우로 ${r.amplitude}°씩 ${r.period}초에 한 번, 앞뒤로 ${q.amplitude}°씩 ${q.period}초에 한 번. 배가 흔히 하는 정도로 정했고, 실제 배의 움직임이 아닙니다`, en: `rolling ${r.amplitude}° to either side every ${r.period} s and pitching ${q.amplitude}° every ${q.period} s: of the size that ships do, and not the motion of a real ship` })
}
/** What a ship does in a moderate sea: a roll of 8 to 15 s, a shorter pitch a few times smaller. Neither is at an own period of these tanks. */
const SHIP: Moves = { roll: [{ amplitude: 5, period: 10, phase: 0 }], pitch: [{ amplitude: 1, period: 8, phase: 0 }] }
const roundFact = (f: TankForm): TankExampleFact => fact('지름과 길이', 'Diameter and length', { ko: `안지름 ${n(2 * f.radius)} m, 끝까지 ${n(tankExtent(f)[0])} m. 공개된 자료를 찾지 못해 부피에 맞춘 값`, en: `${n(2 * f.radius)} m inside, ${n(tankExtent(f)[0])} m from end to end: we found none published and took these to fit the volume` })
const fillFact = (f: TankForm): TankExampleFact => {
  const share = Math.round((100 * tankVolume(f, f.level!)) / tankVolume(f, tankExtent(f)[2]))
  return fact('채운 양', 'Fill', { ko: `부피의 ${share} %`, en: `${share} % of the volume` })
}

/** The words there are already: tankBoilOffCaveat, the note on buoyancy, and what ultrafast-mode/README.md found beside experiments. */
const notVoyage = (f: TankForm): TankWords => ({ ko: `${f.endTime}초 계산입니다. 이 움직임과 이만큼 지난 온도층에만 맞습니다. 실제 배의 하루 증발률(BOR)이 아닙니다.`, en: `A run of ${f.endTime} s. It holds for this motion and this age of the warm layer alone. It is not a ship's daily boil-off rate (BOR).` })
const LAYER: TankWords = { ko: '증발량은 수면 아래 얇은 온도층의 법칙으로 냅니다. 문헌의 실험과 견주면 수면이 거칠게 부서질 때는 두 배 안팎으로 맞고, 약하게 부서질 때는 열 배 넘게 적을 수 있습니다. 수면이 부서지면 칸 크기와 시간 간격에 따라서도 크게 달라집니다.', en: 'Evaporation comes from a law for the thin layer under the surface. Beside published experiments it is right within a factor of about two where the surface breaks hard, and may be more than ten times too small where it breaks weakly. Where it breaks it depends strongly on the cells and the time step too.' }
const RISING: TankWords = { ko: '벽 옆의 흐름은 칸보다 훨씬 얇습니다. 흐름의 방향과 온도층은 나오지만 벽이 전하는 열의 크기는 믿지 마세요.', en: 'The flow along a wall is far thinner than a cell: the direction of the flow and the layers of temperature come out, the heat a wall passes does not.' }

const WARMER: TankWords = { ko: '얼마나 증발하는지는 액체가 끓는점보다 얼마나 따뜻한지에 거의 비례합니다. 그 온도는 우리가 고른 값이니, 증발한 양보다 가만히 둔 탱크의 몇 배인지를 보세요. 계산이 끝나면 결과 화면의 단추로 견줄 수 있습니다.', en: 'How much evaporates goes nearly with how far the liquid is above its boiling point, and that is our choice: look at how many times more than the same tank standing still, rather than at the mass. The results page has a button for it.' }

/** Beside the same tank standing still, with ofgpu-ultrafast of UF-11 (tankStill.test.ts). */
const GENTLE = { ko: '이 움직임으로는 가만히 둔 탱크와 거의 같게 증발합니다(60초에 1.01배, 칸을 2배까지 잘게 나누어도 1 % 안에서 같음).', en: 'With this motion it evaporates about as much as standing still (1.01 times in 60 s, the same within 1 % on cells up to twice as fine).' }

function labNitrogen(): TankExample {
  const start = tank('labNitrogenTank', NITROGEN, { axis: 'up', radius: 0.091, length: 0.8, headDepth: 0 }, 0.0065, Number((NITROGEN.TSat - 1).toFixed(6)), { sway: [{ amplitude: 0.003, period: 0.4762, phase: 0 }] }, 1, 10)
  const f = { ...start, level: 0.45 }
  return {
    id: 'labNitrogen', form: f,
    title: { ko: '액체질소 실험 용기 (높이 0.8 m)', en: 'Liquid nitrogen, laboratory cylinder (0.8 m high)' },
    sources: [{ title: 'J. H. Agui, J. P. Moder, "Modeling of Non-isothermal Cryogenic Fluid Sloshing", NASA NTRS 20150022179 (2015)', url: 'https://ntrs.nasa.gov/citations/20150022179' }],
    facts: [
      fact('모양과 크기', 'Shape and size', { ko: '세운 원통, 지름 182 mm, 높이 800 mm', en: 'upright cylinder, 182 mm across and 800 mm high' }, [0]),
      fact('액체', 'Liquid', { ko: '액체질소, 높이 450 mm (절반쯤)', en: 'liquid nitrogen, 450 mm high (about half full)' }, [0]),
      fact('움직임', 'Motion', { ko: '좌우로 3 mm씩, 1초에 2.1번. 액체가 스스로 출렁이는 빠르기에 가까움', en: '3 mm to either side, 2.1 times a second, close to the liquid\'s own sway' }, [0]),
      pressureFact(f),
      fact('처음 온도', 'Temperature at the start', { ko: `액체 ${celsius(f.evaporation!.liquidT)}(끓는점보다 1 K 차갑게), 기체는 끓는점`, en: `liquid ${celsius(f.evaporation!.liquidT)}, 1 K below boiling; the gas at boiling` }),
      fact('벽', 'Walls', { ko: '단열. 논문의 용기는 벽 몇 곳으로 열이 조금 들어옴', en: 'insulated; in the paper a little heat enters at some places of the wall' }),
      cellFact(f),
    ],
    cautions: [
      { ko: '흔들린 찬 액체가 기체를 식혀 압력이 내려갑니다. 실험에서도 압력이 내려갔지만 처음 압력과 온도가 달라 크기는 견줄 수 없습니다. 논문에는 처음 압력이 2.5 kPa로 적혀 있는데, 액체질소가 있을 수 없는 압력이라 쓰지 않았습니다.', en: 'Cold liquid stirred up cools the gas and the pressure falls. It fell in the test too, but from another pressure and temperature: do not compare how far. The paper prints 2.5 kPa for the pressure at the start; no liquid nitrogen exists at that pressure, so we did not take it.' },
      { ko: '압력이 내려가는 크기도 믿지 마세요. 액체산소를 똑같이 3 mm로 흔든 문헌의 실험에서, 이 계산은 수면을 지나는 열을 실제보다 열 배 넘게 적게 냈습니다.', en: 'Do not trust how far the pressure falls. In a published test with liquid oxygen, shaken by the same 3 mm, this program passed more than ten times too little heat through the surface.' },
      LAYER,
    ],
  }
}

function shipHydrogen(): TankExample {
  const start = tank('shipHydrogenTank', HYDROGEN, { axis: 'along', radius: 4.4, length: 17.6, headDepth: 2.2 }, 0.22, Number((HYDROGEN.TSat + 0.3).toFixed(6)), SHIP, 10, 60)
  const f: TankForm = { ...start, level: tankLevelAt(start, 0.7), wall: { kind: 'outside', h: 0.005, TInf: 300 }, buoyancy: true }
  const wall = f.wall as Extract<TankForm['wall'], { kind: 'outside' }>
  return {
    id: 'shipHydrogen', form: f,
    title: { ko: '액화수소 배 탱크 (1,250 m³)', en: "Liquid hydrogen, ship's tank (1,250 m³)" },
    sources: [
      { title: 'JSME, "Development of the World\'s First Liquefied Hydrogen Carrier" (2023)', url: 'https://www.jsme.or.jp/english/about/awards/2023-2/award2023-nt8/' },
      { title: 'Kawasaki Technical Review 182, "Hydrogen Transportation: Development of Liquefied Hydrogen Carrier" (2021)', url: 'https://global.kawasaki.com/en/corp/rd/magazine/182/pdf/n182en07.pdf' },
    ],
    facts: [
      fact('부피', 'Volume', { ko: `1,250 m³ (이 모양으로는 ${Math.round(tankVolume(f, tankExtent(f)[2])).toLocaleString('en')} m³)`, en: `1,250 m³ (${Math.round(tankVolume(f, tankExtent(f)[2])).toLocaleString('en')} m³ in this shape)` }, [0, 1]),
      fact('모양', 'Shape', { ko: '누운 원통 하나, 진공 단열', en: 'one lying cylinder, vacuum insulated' }, [0, 1]),
      fact('액체', 'Liquid', { ko: '액화수소, 약 -253 °C', en: 'liquid hydrogen at about -253 °C' }, [0, 1]),
      roundFact(f), fillFact(f), pressureFact(f),
      fact('처음 온도', 'Temperature at the start', { ko: `액체 ${celsius(f.evaporation!.liquidT)}, 끓는점보다 0.3 K 따뜻하게. 탱크 압력이 1.10 bar였다가 위의 기체를 빼내 내려간 뒤와 같습니다. 압력이 내려가면 액체는 그만큼 끓는점보다 따뜻해져 증발합니다`, en: `liquid ${celsius(f.evaporation!.liquidT)}, 0.3 K above boiling, as after gas was drawn off a tank that stood at 1.10 bar: when the pressure falls the liquid is left warmer than its boiling point, and evaporates` }),
      rollFact(f),
      fact('벽으로 드는 열', 'Heat through the wall', { ko: `${wall.h} W/(m²·K), 바깥 ${wall.TInf} K. 자료의 값이 아님`, en: `${wall.h} W/(m² K) from ${wall.TInf} K outside; from no publication` }),
      cellFact(f),
    ],
    cautions: [notVoyage(f), WARMER, { ko: `${GENTLE.ko} 옆으로 출렁이는 탱크의 고유 주기인 3.27초로 흔들면 수면이 부서지고 약 60배가 증발했습니다.`, en: `${GENTLE.en} Rolled at the tank's own period across, 3.27 s, its surface broke and about 60 times as much evaporated.` }, RISING, LAYER],
  }
}

function shipCarbonDioxide(): TankExample {
  const start = tank('shipCarbonDioxideTank', CARBON_DIOXIDE, { axis: 'along', radius: 5.5, length: 35.8, headDepth: 2.75 }, 0.275, 238.15, SHIP, 10, 60)
  const f: TankForm = { ...start, level: tankLevelAt(start, 0.7) }
  return {
    id: 'shipCarbonDioxide', form: f,
    title: { ko: '액화이산화탄소 배 탱크 (3,750 m³)', en: "Liquid carbon dioxide, ship's tank (3,750 m³)" },
    sources: [
      { title: 'LNG Prime, "First Northern Lights LCO2 carrier gets tanks"', url: 'https://lngprime.com/asia/first-northern-lights-lco2-carrier-gets-tanks/102556/' },
      { title: 'Offshore Magazine, "Bernhard Schulte receives fourth LCO2 carrier for Northern Lights project"', url: 'https://www.offshore-mag.com/vessels/news/55379646/bernhard-schulte-receives-fourth-lco2-carrier-for-northern-lights-project' },
    ],
    facts: [
      fact('부피', 'Volume', { ko: `탱크 하나에 3,750 m³. 길이 130 m인 배에 두 개`, en: '3,750 m³ a tank, two on a ship 130 m long' }, [0]),
      fact('모양', 'Shape', { ko: '압력을 견디는 원통(Type C)', en: 'a cylinder that holds pressure (Type C)' }, [0, 1]),
      fact('액체 온도', 'Temperature of the liquid', { ko: '-35 °C. 자료에 적힌 가장 낮은 온도', en: '-35 °C, the lowest that is stated' }, [1]),
      roundFact(f), fillFact(f),
      { ...pressureFact(f), value: { ko: `${pressureFact(f).value.ko}. 액체보다 ${n(f.evaporation!.liquidT - f.fluid!.TSat, 1)} K 낮게 정해, 위의 기체를 조금 빼낸 뒤처럼 액체가 증발합니다. 자료에는 가장 높은 압력 19 bar(게이지)만 있음`, en: `${pressureFact(f).value.en}. That is ${n(f.evaporation!.liquidT - f.fluid!.TSat, 1)} K below the liquid, as after some gas was drawn off, so that the liquid evaporates; what is published is the highest pressure, 19 bar gauge` } },
      rollFact(f),
      fact('벽', 'Walls', { ko: '단열', en: 'insulated' }),
      cellFact(f),
    ],
    cautions: [notVoyage(f), WARMER, { ko: `${GENTLE.ko} 옆으로 출렁이는 탱크의 고유 주기인 3.67초로 흔들면 수면이 부서지고 약 60배가 증발했습니다.`, en: `${GENTLE.en} Rolled at the tank's own period across, 3.67 s, its surface broke and about 60 times as much evaporated.` }, LAYER, { ko: '이 유체의 결과는 잰 값과 견주어 본 적이 없습니다.', en: 'For this fluid there is no comparison with measurements.' }],
  }
}

const MAKE: Record<TankExampleId, () => TankExample> = { labNitrogen, shipHydrogen, shipCarbonDioxide }
export const tankExample = (id: TankExampleId): TankExample => MAKE[id]()
export const TANK_EXAMPLE_TITLES: ReadonlyArray<{ id: TankExampleId; title: TankWords }> = TANK_EXAMPLE_IDS.map((id) => ({ id, title: tankExample(id).title }))
/** Beside every example. */
export const TANK_EXAMPLE_IS: TankWords = { ko: '공개된 숫자에서 출발한 본보기입니다. 그 배나 그 실험이 아니며, 결과도 그쪽의 값이 아닙니다.', en: 'A starting point made from published numbers. It is not that ship or that test, and its results are not theirs.' }

const BEGUN = '// Begun from the example '
/** The lines on top of a new case: what it began from, which of those numbers somebody published and which are ours. */
export function tankBegunComment(id: TankExampleId): string {
  const x = tankExample(id)
  return [
    `${BEGUN}${id} of the studio's tank form. ${TANK_EXAMPLE_IS.en}`,
    ...x.facts.map((f) => `//   ${f.by.length ? 'published' : TANK_CHOSEN.en}: ${f.what.en}: ${f.value.en}${f.by.length ? ` (${f.by.map((i) => x.sources[i].url).join(', ')})` : ''}`),
    '// Those are the numbers it began with: what was changed since is in the case below.',
  ].join('\n') + '\n'
}
/** What the comments of a case say it began from. */
export interface TankBegun {
  example: TankExampleId
  published: string[]
  ourChoice: string[]
}
export function tankBegunFrom(text: string): TankBegun | null {
  const lines = text.slice(0, 20_000).split(/\r?\n/)
  const at = lines.findIndex((l) => l.startsWith(BEGUN))
  const example = at < 0 ? undefined : TANK_EXAMPLE_IDS.find((id) => lines[at].startsWith(`${BEGUN}${id} `))
  if (!example) return null
  const end = lines.findIndex((l, i) => i > at && !l.startsWith('//   '))
  const of = (word: string) => lines.slice(at + 1, end < 0 ? undefined : end).flatMap((l) => (l.startsWith(`//   ${word}: `) ? [l.slice(word.length + 7)] : []))
  return { example, published: of('published'), ourChoice: of(TANK_CHOSEN.en) }
}
