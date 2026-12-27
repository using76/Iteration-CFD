// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// How far a run is and what it still needs, in one wording wherever a run is shown (GUI-14); the numbers are runProgress's.
import { runExpectedWords, runPartWords, runProgress, TANK_MAP_BINARY, tankTime, type Locale, type RunExpected, type RunInfo } from '@cfd/shared'
import { useLocale, useNow, useT, type Translate } from '../../app/hooks'

/** "42 % · 약 3분 남음 (이 계산의 속도로 잼) · 2분 지남", with the part it is in before it; without a known end the time gone alone. */
export function progressText(run: RunInfo, now: number, t: Translate, locale: Locale): string {
  if (run.status === 'queued') return t('pace.waiting')
  const p = runProgress(run, now)
  const time = (s: number) => tankTime(s, locale)
  const gone = t('tank.elapsed', { time: time(runGoneMs(run, now) / 1000) })
  const part = run.part === undefined ? null : runPartWords(run.part, locale)
  if (!p) return part === null ? gone : `${part} · ${gone}`
  const left = {
    told: () => t(p.part !== null ? (p.atMost ? 'pace.mostPart' : 'pace.leftPart') : p.atMost ? 'pace.most' : 'pace.left', { time: time(p.left!) }),
    begun: () => t('pace.begun'),
    changing: () => t('pace.changing'),
    stands: () => t('pace.stands', { time: time(p.waited) }),
    ending: () => t(p.part !== null ? 'pace.partDone' : 'pace.ending'),
  }[p.state]()
  // The share is of the part alone, or of all of them with the one it is in beside it.
  return `${p.part !== null ? `${p.part}: ` : ''}${Math.floor(100 * p.share)} %${p.part === null && part !== null ? ` (${part})` : ''} · ${left} · ${gone}`
}

/** From the start of its process; of a run that waits, or of an older version, from when it was asked for. */
export function runGoneMs(run: Pick<RunInfo, 'startedAt' | 'beganAt' | 'endedAt'>, now: number): number {
  return Math.max(0, (run.endedAt ? Date.parse(run.endedAt) : now) - Date.parse(run.beganAt ?? run.startedAt))
}

/** The bar of a running run with its words. `bare`: the words alone, for a list. */
export function RunProgress({ run, bare = false }: { run: RunInfo; bare?: boolean }) {
  const t = useT()
  const locale = useLocale()
  const now = useNow(1000)
  const p = runProgress(run, now)
  const words = <span className="run-progress-words" data-testid="run-progress" data-state={p?.state ?? 'none'} title={p?.state === 'told' ? t('pace.how') : undefined}>{progressText(run, now, t, locale)}</span>
  if (bare) return words
  return (
    <>
      <div className={`progress${p === null ? ' indeterminate' : ''}`}>
        <i style={p === null ? undefined : { width: `${100 * p.share}%` }} />
      </div>
      {words}
    </>
  )
}

/** What a run will take, before it starts (GUI-15); nothing where no run like it was finished here. */
export function RunExpectedLine({ expected }: { expected: RunExpected | null }) {
  const t = useT()
  const locale = useLocale()
  if (!expected) return null
  const w = runExpectedWords(expected, locale)
  return <p className="tank-hint" data-testid="run-expected"><b>{t('pace.expected')}</b> {w.time}. {w.note}</p>
}

/** What the last finished run of a page took. */
export function RunTook({ run }: { run: RunInfo }) {
  const t = useT()
  const locale = useLocale()
  if (run.status !== 'done' || !run.endedAt) return null
  return <p className="tank-hint run-took" data-testid="run-took">{t(run.iter > 0 && !run.part && run.binary !== TANK_MAP_BINARY ? 'pace.took' : 'pace.tookBare', { program: run.binary, time: tankTime(runGoneMs(run, 0) / 1000, locale), n: run.iter.toLocaleString('en-US') })}</p>
}
