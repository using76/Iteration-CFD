// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Endings of a run that the studio tells in its own words, with what to do (GUI-18); all others keep the program's.
import type { TankWords } from './tankFluid'

/** The iterated fvDOM solve of ofgpu-lowmach (rust/src/radiation/dom.rs, DomSolve::solve). */
export const RE_FVDOM_NO_NUMBER = /fvDOM: G is not a finite number in (\d+) of (\d+) cells/
/** For the problems panel and the assistant. */
export const FVDOM_CURE = 'Set "solver": "sweep" in the radiation block of the case (in a case folder: solver sweep; in constant/radiationProperties) and run it again: it solves the same equations by another method. If the temperature itself ran away first, this does not help: use a smaller time step or lower relaxation factors.'

/** Null: the program's own words are all there is. */
export function runEndingWords(error: string | null | undefined): TankWords | null {
  const m = RE_FVDOM_NO_NUMBER.exec(error ?? '')
  if (!m) return null
  const [bad, all] = m.slice(1).map((v) => Number(v).toLocaleString('en-US'))
  return {
    ko: `열복사 계산이 발산했습니다. 칸 ${all}개 가운데 ${bad}개에서 복사량이 숫자가 아닌 값이 되었습니다. 케이스의 radiation 항목에 "solver": "sweep"을 적고 다시 계산하세요. 같은 식을 다른 방법으로 풉니다. 온도가 먼저 잘못된 값이 되었다면 이것으로는 낫지 않으니 시간 간격이나 완화 계수를 줄이세요.`,
    en: `The heat radiation could not be solved: in ${bad} of ${all} cells it is no longer a number. Set "solver": "sweep" in the radiation block of the case and run it again: it solves the same equations by another method. If the temperature itself ran away first, this does not help: use a smaller time step or lower relaxation factors.`,
  }
}
