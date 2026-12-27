// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-20: the pressure of this case could be solved faster (cartesianMG): said once beside the run, changed in the file by
// the button alone, and taken back by another while the file is as the button left it.
import { MG_MANY_CELLS, type PressureOffer, type PressurePressed } from '@cfd/shared'
import { useCallback, useEffect, useState } from 'react'
import { api } from '../api/rest'
import { useT, type Translate } from '../app/hooks'
import { Icon } from '../components/common/Icon'
import { fsEvents } from '../state/fsEvents'

export interface PressureOfferViewProps {
  offer: PressureOffer | null
  pressed: PressurePressed | null
  error: string | null
  disabled: boolean
  t: Translate
  onPress(): void
  onUndo(): void
}
export function PressureOfferView({ offer, pressed, error, disabled, t, onPress, onUndo }: PressureOfferViewProps) {
  return (
    <>
      {pressed ? (
        <div className="notice-card info" role="status" data-testid="pressure-pressed">
          <span className="grow">{t('pressure.pressed', { file: pressed.file })}</span>
          <button className="btn btn-sm" disabled={disabled} data-testid="pressure-undo" onClick={onUndo}>{t('tank.pressUndo')}</button>
        </div>
      ) : offer ? (
        <div className="notice-card info" data-testid="pressure-faster">
          <Icon name="zap" size={14} />
          <span className="grow">{t(offer.cells >= MG_MANY_CELLS ? 'pressure.offerMany' : 'pressure.offer')}</span>
          <button className="btn btn-sm" disabled={disabled} title={t('pressure.what', { fields: offer.fields.join(', ') })} data-testid="pressure-press" onClick={onPress}>{t('tank.pressureMg')}</button>
        </div>
      ) : null}
      {error ? <p className="tank-bad" role="alert" data-testid="pressure-error">{error}</p> : null}
    </>
  )
}

/** `unfit`: the newest run of this case was with -graph, which refuses the word, or with -rigidBody, where it is untried. */
export function PressureCard({ path, program, unfit, disabled, onChanged }: { path: string; program: string; unfit: boolean; disabled: boolean; onChanged(): void }) {
  const t = useT()
  const [offer, setOffer] = useState<PressureOffer | null>(null)
  const [pressed, setPressed] = useState<PressurePressed | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const ask = useCallback(() => api.casePressure(path).then((r) => setOffer(r.offer), () => setOffer(null)), [path])
  useEffect(() => {
    setPressed(null)
    setError(null)
    void ask()
  }, [ask])
  useEffect(() => fsEvents.subscribe((paths) => {
    if (paths.some((p) => p === path || p === `${path}/system/fvSolution` || p.startsWith(`${path}/constant/`))) void ask()
  }), [path, ask])

  const doing = async (what: () => Promise<void>) => {
    setBusy(true)
    setError(null)
    try {
      await what()
    } catch {
      // The file is another by now: neither the offer nor the way back is of it.
      setPressed(null)
      setError(t('pressure.changed'))
    } finally {
      setBusy(false)
      await ask()
      onChanged()
    }
  }
  return (
    <PressureOfferView
      offer={offer && offer.drivers.includes(program) && !unfit ? offer : null} pressed={pressed} error={error} disabled={disabled || busy} t={t}
      onPress={() => void doing(async () => setPressed(await api.casePressurePress(path, offer!.hash)))}
      onUndo={() => void doing(async () => {
        await api.writeFile(pressed!.file, pressed!.before, pressed!.hash)
        setPressed(null)
      })}
    />
  )
}
