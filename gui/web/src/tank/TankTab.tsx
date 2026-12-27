// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The tank tab (GUI-02): set a tank up, run it fast or accurately, check one
// against the other, and see what came out. The server reads and writes the case
// file and the tables; the runs are the run manager's, as the assistant's are.
import { argsAgain, newTankForm, TANK_BREAKING, tankOtherWayPath, tankStillPath, tankExample, tankExtent, type TankExampleId, type TankSaturated, type TankSeaReply, type TankOwn, type TankOwnReply, tankOwnKey, tankSpeeds, TANK_START_PRESSURE, tankAccurateBar, tankFluidOf, tankMixesBar, tankNamedBar, tankNotes, tankNoteText, withBoilingDefault, withTankHoles, withTankPreconditioner, withTankPressure, withTankSaturated, TANK_MAP_BINARY, TANK_MG, tankCost, tankNeedsFast, type RunInfo, type RunSpeed, type TankFluidRange, type TankCryogen, type TankCaseReply, type TankForm, type TankResultsReply, type TankSaveReply } from '@cfd/shared'
import { useCallback, useDeferredValue, useEffect, useMemo, useRef, useState } from 'react'
import { basename, useLocale, useT, type Translate } from '../app/hooks'
import { tankRunLabel } from '../app/runName'
import { api } from '../api/rest'
import { RunProgress, RunTook } from '../components/common/RunProgress'
import { Icon } from '../components/common/Icon'
import { useExplorerStore } from '../state/explorerStore'
import { fsEvents } from '../state/fsEvents'
import { useSessionStore } from '../state/sessionStore'
import { useUiStore } from '../state/uiStore'
import { Num, Row } from './fields'
import { TankDrawing } from './TankDrawing'
import { latest } from './tankFluids'
import { cardLoad, estimateNote, estimateText, LongEnough, FasterCard, loadText, TankFormView, type TankFluids } from './TankFormView'
import { TankMapPane } from './TankMapTab'
import { TankResultsView, TankVerifyView } from './TankResultsView'
import { takeShipFile, type ShipShelf } from './shipFile'
import { TankBegunCard, TankStart } from './TankStart'
import { pressed, takeBack, type TankPress } from './tankPress'
import { showTank } from './tankView'
import { TANK_BINARIES, tankRunArgs, tankRunBuild, tankRunGraph, type TankAction } from './tankRun'
import './tank.css'

const live = (r: RunInfo) => r.status === 'running' || r.status === 'queued'

/** The two twins that the server writes beside a tank, by the end of their paths. */
const TWINS = [['still', tankStillPath(''), 'tank.still.run'], ['mixing', tankOtherWayPath(''), 'tank.ways.run']] as const
const twinOf = (r: RunInfo) => TWINS.find(([, file]) => r.casePath?.endsWith(file) === true)

function RunBar({ run, t }: { run: RunInfo; t: Translate }) {
  const checking = run.binary === TANK_BINARIES.verify
  const what = twinOf(run)?.[2] ?? (run.binary === TANK_MAP_BINARY ? 'tank.map' : checking ? 'tank.check' : run.binary === TANK_BINARIES.accurate ? 'tank.accurate' : 'tank.fast')
  return (
    <div className="tank-runbar" data-testid="tank-runbar" data-binary={run.binary}>
      <b>{t(what)}</b>
      <span>{t(run.status === 'queued' ? 'tank.queued' : 'tank.running')}</span>
      <RunProgress run={run} />
      <button className="btn btn-sm btn-danger" data-testid="tank-stop" onClick={() => void api.stopRun(run.id).catch(() => undefined)}>
        <Icon name="stop" size={11} /> {t('tank.stop')}
      </button>
    </div>
  )
}

/** Written only where nothing of that name is: `new` is the hash of no file, so the server refuses with 409 where one is. */
const SHELF: ShipShelf = {
  read: (p) => api.readFile(p).then((r) => r.content),
  write: (p, text) => api.writeFile(p, text, 'new').then(() => undefined),
}

const message = (err: unknown) => (err instanceof Error ? err.message : String(err))

const NO_ANSWER = { ko: '물성표를 읽지 못했습니다. 다시 해 보거나 다른 값을 고르세요.', en: 'The table could not be read. Try again, or choose another value.' }

type Section = 'setup' | 'results' | 'verify' | 'map'
/** What a new tank's tab leaves to the tab of its file. */
const handover = new Map<string, { saved: TankSaveReply; section: Section }>()

export function TankTab({ path, active }: { path: string; active: boolean }) {
  const t = useT()
  const locale = useLocale()
  const [section, setSection] = useState<Section>(() => handover.get(path)?.section ?? 'setup')
  const [reply, setReply] = useState<TankCaseReply | null>(null)
  const [form, setForm] = useState<TankForm | null>(path ? null : newTankForm)
  const [saved, setSaved] = useState<TankSaveReply | null>(() => handover.get(path)?.saved ?? null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [frames, setFrames] = useState(30)
  const [boilingSet, setBoilingSet] = useState(false)
  // What a new tank began as, and the table's nitrogen of the plain box, for when that is chosen again.
  const [example, setExample] = useState<TankExampleId | null>(null)
  const nitrogen = useRef<TankSaturated | null>(null)
  const change = (next: TankForm) => {
    const kept = withTankPressure(path ? (reply?.form ?? null) : null, form ? withBoilingDefault(form, next, !path) : next)
    if (kept.evaporation?.boiling !== form?.evaporation?.boiling) setBoilingSet(kept.evaporation?.boiling === true && !next.evaporation?.boiling)
    setForm(kept)
    return kept
  }
  // What the form was before each press that offered a value; the last can be taken back while the form is as that press left it.
  const [presses, setPresses] = useState<TankPress[]>([])
  const press = (next: TankForm) => {
    if (!form || next === form) return
    const kept = change(next)
    setPresses((p) => pressed(p, form, kept))
  }
  const back = form && takeBack(presses, form)
  const [results, setResults] = useState<TankResultsReply | null>(null)
  const [otherPath, setOtherPath] = useState('')
  const [other, setOther] = useState<TankResultsReply | null>(null)

  const dirty = !path || JSON.stringify(form) !== JSON.stringify(reply?.form ?? null)
  const dirtyRef = useRef(dirty)
  dirtyRef.current = dirty

  // The fluid table: the fluids once, then one of them at a pressure while it is typed.
  const [ranges, setRanges] = useState<TankFluidRange[] | null>(null)
  const [ask, setAsk] = useState<TankFluids['ask']>(null)
  const asker = useMemo(
    () =>
      latest(
        (q: { name: TankCryogen; pressure: number }) => api.tankFluid(q),
        (q, a) => {
          if (a?.table) {
            const { table } = a
            setForm((f) => f && withTankSaturated(f, table))
            setAsk(null)
          } else setAsk({ ...q, words: a?.words ?? NO_ANSWER })
        },
      ),
    [],
  )
  const forget = useCallback(() => {
    asker.drop()
    setAsk(null)
  }, [asker])
  useEffect(() => {
    let on = true
    // A new tank starts with liquid nitrogen from the table, where there is one and nothing else was chosen meanwhile.
    void api.tankFluid(path ? null : { name: 'nitrogen', pressure: TANK_START_PRESSURE.nitrogen }).then((r) => {
      if (!on) return
      setRanges(r.ranges)
      const { table } = r
      nitrogen.current = table
      if (table) setForm((f) => (f && tankFluidOf(f) === 'LN2' ? withTankSaturated(f, table) : f))
    }).catch(() => undefined)
    return () => {
      on = false
      asker.drop()
    }
  }, [path, asker])
  const begin = (id: TankExampleId | null) => {
    forget()
    setBoilingSet(false)
    setExample(id)
    setForm(id ? tankExample(id).form : nitrogen.current ? withTankSaturated(newTankForm(), nitrogen.current) : newTankForm())
  }
  const fluids: TankFluids = {
    ranges, ask,
    onAsk: (name, pressure) => {
      setAsk({ name, pressure, words: null })
      asker.ask({ name, pressure })
    },
    onDrop: forget,
  }

  const load = useCallback(async () => {
    if (!path) return
    try {
      const r = await api.tank(path)
      forget()
      setReply(r)
      setForm(r.form)
      setError(null)
    } catch (err) {
      setError(message(err))
    }
  }, [path, forget])
  const loadResults = useCallback(async () => {
    if (path) setResults(await api.tankResults(path).catch(() => null))
  }, [path])
  useEffect(() => {
    void load()
    void loadResults()
  }, [load, loadResults])
  // The assistant or the editor changed the file: show it, unless the form holds changes of its own (the save then says so).
  useEffect(() => fsEvents.subscribe((paths) => {
    if (path && paths.includes(path) && !dirtyRef.current) void load()
  }), [path, load])

  const allRuns = useSessionStore((s) => s.runs)
  const runs = useMemo(() => Object.values(allRuns).filter((r) => path !== '' && r.casePath === path && [...Object.values(TANK_BINARIES), TANK_MAP_BINARY].includes(r.binary)).sort((a, b) => (a.startedAt < b.startedAt ? 1 : -1)), [allRuns, path])
  const twins = useMemo(() => Object.values(allRuns).filter((r) => path !== '' && (r.casePath === tankStillPath(path) || r.casePath === tankOtherWayPath(path))).sort((a, b) => (a.startedAt < b.startedAt ? 1 : -1)), [allRuns, path])
  const going = [...runs, ...twins].filter(live)
  const newest = runs.find((r) => r.binary !== TANK_MAP_BINARY)
  const map = runs.find((r) => r.binary === TANK_MAP_BINARY) ?? null
  const cardBusy = useSessionStore((s) => cardLoad(s.gpu))
  const [speeds, setSpeeds] = useState<RunSpeed[]>([])
  // The tables grow while a run writes them, and are whole once it ends.
  const key = [newest, map, twins[0]].map((r) => `${r?.id ?? ''}:${r?.status ?? ''}`).join()
  useEffect(() => {
    void loadResults()
    if (!going.length || !active) return
    const id = setInterval(() => void loadResults(), 2000)
    return () => clearInterval(id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, going.length, active, loadResults])
  useEffect(() => {
    // A finished run has just added its own.
    if (!going.length) void api.runSpeeds().then((r) => setSpeeds(r.speeds)).catch(() => undefined)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  useEffect(() => {
    let on = true
    if (!otherPath) setOther(null)
    else void api.tankResults(otherPath).then((r) => on && setOther(r)).catch(() => on && setOther(null))
    return () => {
      on = false
    }
  }, [otherPath])

  const nodes = useExplorerStore((s) => s.nodes)
  const cases = useMemo(() => Object.keys(nodes).filter((p) => /\.jsonc$/i.test(p) && !/\.(cht|dc)\.jsonc$/i.test(p) && p !== path).sort(), [nodes, path])
  const sessionId = useSessionStore((s) => s.currentSessionId)

  /** Write the form; the path it is in, or null when it could not be written. */
  const save = async (now: TankForm | null = form): Promise<TankSaveReply | string | null> => {
    if (!now) return null
    if (path && !dirty && now === form) return path
    const target = path || `cases/${now.name.trim().replace(/[^\p{L}\p{N}_-]+/gu, '_') || 'tank'}.jsonc`
    setBusy(true)
    try {
      const r = await api.tankSave({ path: target, form: now, baseHash: reply?.hash ?? null, create: !path, example: path ? null : example })
      setReply(r)
      setForm(r.form ?? now)
      setSaved(r)
      setError(null)
      return r
    } catch (err) {
      setError(message(err))
      return null
    } finally {
      setBusy(false)
    }
  }
  /** A new tank has a file now: its own tab takes over. */
  const settle = (r: TankSaveReply | string, to: Section) => {
    if (path || typeof r === 'string') return
    const at = r.path
    handover.set(at, { saved: r, section: to })
    useUiStore.getState().openTankTab(at)
    useUiStore.getState().closeTab('tank:')
    useUiStore.getState().activateTab(`tank:${at}`)
  }
  /** One press: into the file at once, or among changes that are not saved yet. */
  const faster = () => {
    if (!form) return
    const next = withTankPreconditioner(form, TANK_MG)
    if (path && !dirty) void save(next)
    else setForm(next)
  }
  const startMap = async (binary: string, args: Parameters<typeof api.startRun>[0]['args']) => {
    const r = await save()
    if (!r) return
    const at = typeof r === 'string' ? r : r.path
    await api.startRun({ binary, casePath: at, args, label: tankRunLabel(binary, basename(at), locale), sessionId }).then(() => setError(null), (err) => setError(t('tank.startFailed', { msg: message(err) })))
  }
  const startTwin = async (twin: 'still' | 'mixing') => {
    setBusy(true)
    await api.tankStill({ twin, path, label: tankRunLabel(TANK_BINARIES.fast, `${basename(path)} (${t(twin === 'still' ? 'tank.still.run' : 'tank.ways.run')})`, locale), sessionId }).then(() => setError(null), (err) => setError(t('tank.startFailed', { msg: message(err) })))
    setBusy(false)
  }
  const start = async (action: TankAction, args = form && tankRunArgs(action, form, frames, locale)) => {
    const r = await save()
    if (!r || !args) return
    const [at, told] = typeof r === 'string' ? [r, reply] : [r.path, r]
    let to: Section = action === 'verify' ? 'verify' : 'results'
    try {
      await api.startRun({ binary: TANK_BINARIES[action], casePath: at, args: tankRunGraph(action, args, told), label: tankRunLabel(TANK_BINARIES[action], basename(at), locale), sessionId, ...tankRunBuild(action, told) })
      setSection(to)
    } catch (err) {
      to = 'setup'
      setError(t('tank.startFailed', { msg: message(err) }))
    }
    settle(r, to)
  }

  /** That run once more with its own options; without its record, with the button's. */
  const again = (action: TankAction, run: RunInfo | undefined) => void start(action, run && argsAgain(run.binary, run.argv))

  // What the program says of the ship in the form's sea, saved or not.
  const seaKey = active && form?.motion?.sea ? JSON.stringify([form.motion.sea, form.motion.pivot, form.endTime, tankExtent(form), form.flat]) : null
  const [sea, setSea] = useState<{ key: string; reply: TankSeaReply } | null>(null)
  const seaAsker = useRef<ReturnType<typeof latest<{ key: string; path: string; form: TankForm }, TankSeaReply>> | null>(null)
  seaAsker.current ??= latest(({ path: p, form: f }) => api.tankSea({ path: p, form: f }), (q, a) => a && setSea({ key: q.key, reply: a }))
  const askSea = (f: TankForm | null = form) => f && seaKey && seaAsker.current!.ask({ key: seaKey, path: path || 'cases/tank.jsonc', form: f })
  useEffect(() => {
    if (!seaKey) return
    const id = setTimeout(() => askSea(), 400)
    return () => clearTimeout(id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seaKey, path])
  const seaBad = form?.motion?.sea && sea?.key === seaKey && (sea.reply.ship?.fault || sea.reply.refused) ? t('tank.sea.noRun') : null

  // The own periods with the plates come in when the program has them; until then, and without it, those of the bare tank stand.
  const ownKey = active && form?.baffles.length ? tankOwnKey(form) : null
  const [counted, setCounted] = useState<TankOwn | null>(null)
  const ownAsker = useRef<ReturnType<typeof latest<TankForm, TankOwnReply>> | null>(null)
  ownAsker.current ??= latest((f) => api.tankOwn(f), (_, a) => a?.own && setCounted(a.own))
  useEffect(() => {
    if (!ownKey || !form || counted?.key === ownKey) return
    const id = setTimeout(() => ownAsker.current!.ask(form), 400)
    return () => clearTimeout(id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ownKey, counted?.key])

  const settled = useDeferredValue(form)
  const pace = useMemo(() => (settled ? tankSpeeds(settled, speeds, reply?.accurateGraph ?? false) : speeds), [settled, speeds, reply?.accurateGraph])
  const notes = useMemo(() => (settled ? tankNotes(settled, pace, counted, reply?.accurateNames ?? true) : []), [settled, pace, counted, reply?.accurateNames])
  const wrong = notes.some((n) => n.level === 'error')
  const bar = form && tankAccurateBar(form)
  // An ofgpu-vof from before it could read a fluid's name.
  const byName = form !== null && reply?.accurateNames === false && tankNamedBar(form)
  // A new tank asks nothing of the server until it is saved: the run itself then says what is not built.
  const [hasFast, hasAccurate] = [reply?.fast ?? true, reply?.accurate ?? true]
  // A changed form is another tank than the one that ran.
  const noAgain = dirty || wrong || !hasFast
  const button = (action: TankAction, icon: 'zap' | 'validate' | 'play', label: string, hint: string, blocked: string | null) => (
    <button className={`btn${action === 'fast' ? ' btn-primary' : ''}`} disabled={busy || wrong || ask !== null || !form || blocked !== null || seaBad !== null || going.length > 0} title={blocked ?? seaBad ?? hint} onClick={() => void start(action)} data-testid={`tank-run-${action}`}>
      <Icon name={icon} size={13} /> {label}
    </button>
  )

  return (
    <div className="tank-tab" data-testid="tank-tab" data-path={path}>
      <header className="tank-head">
        <nav role="tablist">
          {(['setup', 'results', 'verify', 'map'] as const).map((s) => (
            <button key={s} role="tab" aria-selected={section === s} className={section === s ? 'on' : ''} disabled={!path && s !== 'setup'} onClick={() => setSection(s)} data-testid={`tank-section-${s}`}>
              {t(`tank.${s}`)}
            </button>
          ))}
        </nav>
        <span className="grow mono">{path}</span>
        {path ? (
          <button className="btn btn-sm" onClick={() => useUiStore.getState().openFile(path)}>
            <Icon name="braces" size={12} /> {t('tank.openFile')}
          </button>
        ) : null}
      </header>
      {going.map((r) => (
        <RunBar key={r.id} run={r} t={t} />
      ))}
      {error ? <div className="notice-card error" role="alert" data-testid="tank-error">{error}</div> : null}
      {!going.length && newest && (newest.status === 'failed' || newest.status === 'diverged') ? <div className="notice-card warning" data-testid="tank-failed">{t('tank.runFailed', { msg: newest.error ?? String(newest.exitCode ?? '') })}</div> : null}
      {!going.length && newest ? <RunTook run={newest} /> : null}
      <div className="tank-body">
        {section === 'results' ? (
          <>
            <div className="tank-over">
              <label>
                {t('tank.overlay')}{' '}
                <select value={otherPath} onChange={(e) => setOtherPath(e.target.value)} data-testid="tank-overlay">
                  <option value="">{t('tank.overlayNone')}</option>
                  {cases.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </label>
            </div>
            {results ? <TankResultsView data={results} other={other} t={t} going={going.length > 0 || busy} onStill={() => void startTwin('still')} onWays={() => void startTwin('mixing')} onAgain={noAgain ? undefined : (r) => again('fast', runs.find((q) => q.id === r.runId))} onOpenFile={(p) => useUiStore.getState().openFile(p)} onView={(s) => showTank(s, t)} /> : <p className="tank-empty">{t('tank.none')}</p>}
          </>
        ) : section === 'verify' ? (
          results ? <TankVerifyView data={results} t={t} going={going.some((r) => r.binary === TANK_BINARIES.verify)} busy={going.length > 0 || busy} onAgain={noAgain ? undefined : () => again('verify', runs.find((q) => q.binary === TANK_BINARIES.verify))} onOpenFile={(p) => useUiStore.getState().openFile(p)} /> : <p className="tank-empty">{t('tank.noVerify')}</p>
        ) : section === 'map' && form ? (
          <TankMapPane path={path} form={form} dirty={dirty} run={map} going={going.length > 0} active={active} load={cardBusy} speeds={speeds} counted={counted} blocked={wrong ? t('tank.map.wrongForm') : seaBad !== null ? seaBad : ask !== null || !hasFast ? t('tank.notBuilt', { name: 'ofgpu-ultrafast' }) : null} t={t} onStart={startMap} onOpenTank={(p) => useUiStore.getState().openTankTab(p)} onOpenFile={(p) => useUiStore.getState().openFile(p)} onError={(err) => setError(message(err))} />
        ) : form ? (
          <div className="tank-setup">
            <TankFormView form={form} isNew={!path} t={t} fluids={fluids} onChange={(next) => void change(next)} onPress={press} boilingSet={boilingSet} speeds={pace} counted={counted} sea={{ reply: sea?.reply ?? null, onAgain: () => askSea(), onTake: (file) => takeShipFile(file, path || 'cases/tank.jsonc', SHELF) }} start={path ? (reply?.begunFrom ? <TankBegunCard id={reply.begunFrom.example} t={t} /> : null) : <TankStart example={example} t={t} onStart={begin} />} />
            <aside className="tank-aside">
              <TankDrawing form={form} t={t} />
              {back ? (
                <div className="notice-card info" role="status" data-testid="tank-pressed">
                  <span className="grow">{t('tank.pressed')}</span>
                  <button className="btn btn-sm" data-testid="tank-press-undo" onClick={() => {
                    setForm(back.form)
                    setPresses(back.rest)
                  }}>
                    {t('tank.pressUndo')}
                  </button>
                </div>
              ) : null}
              <div className="tank-notes" data-testid="tank-notes">
                {notes.filter((n) => n.code !== 'pressureFaster').map((n) => (
                  <div key={n.code + n.en} className={`notice-card ${n.level === 'info' ? 'info' : n.level}`} data-code={n.code}>
                    <Icon name={n.level === 'info' ? 'info' : 'warning'} size={14} />
                    <span className="grow">{tankNoteText(n, locale)}</span>
                    {n.code === 'named' && form.fluid ? (
                      <button className="btn btn-sm" data-testid="tank-write-numbers" onClick={() => setForm({ ...form, fluid: { ...form.fluid!, named: false } })}>
                        {t('tank.writeNumbers')}
                      </button>
                    ) : null}
                    <LongEnough code={n.code} form={form} counted={counted} t={t} onPress={press} />
                    {n.code === 'pressureUnfit' ? (
                      <button className="btn btn-sm" data-testid="tank-pressure-dic" onClick={() => setForm(withTankPreconditioner(form, 'DIC'))}>
                        {t('tank.pressureDic')}
                      </button>
                    ) : null}
                    {n.code === 'plateDivides' ? (
                      <button className="btn btn-sm" data-testid="tank-make-holes" onClick={() => setForm(withTankHoles(form))}>
                        {t('tank.load.hole')}
                      </button>
                    ) : null}
                  </div>
                ))}
              </div>
              {!path ? (
                <Row label={t('tank.name')} hint={t('tank.nameHint')}>
                  <input type="text" className="tank-text" value={form.name} aria-label={t('tank.name')} data-testid="tank-name" onChange={(e) => setForm({ ...form, name: e.target.value })} />
                </Row>
              ) : null}
              <Row label={t('tank.frames')}>
                <Num id="tank-frames" value={frames} unit="" step="1" onChange={(v) => v !== null && Number.isInteger(v) && v >= 0 && v <= 500 && setFrames(v)} />
              </Row>
              <div className="tank-actions">
                <button className="btn" disabled={busy || wrong || ask !== null || !dirty} onClick={() => void save().then((r) => r && settle(r, 'setup'))} data-testid="tank-save">
                  <Icon name="check" size={13} /> {t(path ? 'tank.save' : 'tank.create')}
                </button>
                {button('fast', 'zap', t('tank.fast'), t('tank.fastHint'), hasFast ? null : t('tank.notBuilt', { name: 'ofgpu-ultrafast' }))}
                {button('accurate', 'play', t('tank.accurate'), t('tank.accurateHint'), bar ? t(({ shape: 'tank.noShape', sealed: 'tank.noSealed', closed: 'tank.noClosed', buoyancy: 'tank.noBuoyancy', walls: 'tank.noWalls' } as const)[bar]) : form && tankMixesBar(form) ? t('tank.noMixing') : form?.motion?.sea ? t('tank.noSea') : byName ? t('tank.needNumbers') : hasAccurate ? null : t('tank.notBuilt', { name: 'ofgpu-vof' }))}
                {button('verify', 'validate', t('tank.check'), t(bar ? 'tank.checkFineHint' : 'tank.checkHint'), !hasFast ? t('tank.notBuilt', { name: 'ofgpu-ultrafast' }) : !bar && !hasAccurate ? t('tank.notBuilt', { name: 'ofgpu-vof' }) : null)}
              </div>
              <FasterCard notes={notes} t={t} disabled={busy || going.length > 0} onPress={faster} />
              <p className="tank-hint">{t('tank.estimate')}: {estimateText(form, t, pace)}. {!tankNeedsFast(form) && cardBusy !== null && !going.length && !tankCost(form, 0, pace).accurate.measured ? <b data-testid="tank-load-now">{t('tank.accurate')}: {loadText(cardBusy, tankCost(form, cardBusy).accurate.now, t)}. </b> : null}{estimateNote(form, t, speeds)}{form.motion ? <b data-testid="tank-estimate-breaks">. {t('tank.estimateBreaks', { times: String(TANK_BREAKING) })}</b> : null}</p>
              {path && dirty ? <p className="tank-hint">{t('tank.unsaved')}</p> : null}
              {saved && !dirty && saved.hash === reply?.hash ? (
                <div data-testid="tank-saved">
                  {saved.schemaErrors.length ? (
                    <div className="notice-card error">
                      <span className="grow">{t('tank.schemaBad')}: {saved.schemaErrors.map((e) => `${e.pointer} ${e.message}`).join('; ')}</span>
                    </div>
                  ) : null}
                  <div className={`notice-card ${saved.check.ran && !saved.check.ok ? 'error' : 'info'}`}>
                    <span className="grow">
                      {t('tank.saved')}. {!saved.check.ran ? saved.check.lines.join(' ') : t(saved.check.ok ? 'tank.checkOk' : 'tank.checkBad')}
                    </span>
                  </div>
                  <details>
                    <summary>{t('tank.checkLines')}</summary>
                    <pre className="tank-said">{saved.check.lines.join('\n')}</pre>
                  </details>
                </div>
              ) : null}
            </aside>
          </div>
        ) : reply ? (
          <div className="notice-card warning" data-testid="tank-cannot">
            <span className="grow">
              {t('tank.cannot')} ({(locale === 'ko' ? reply.reasonKo : null) ?? reply.reason})
            </span>
          </div>
        ) : error ? null : (
          <div className="editor-loading"><span className="spinner" /></div>
        )}
      </div>
    </div>
  )
}
