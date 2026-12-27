// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The page 측정 (GUI-13) of a case that a flow program runs: set points, forces and averages, run it, and see the curves
// while it runs and after. The server reads and writes the file and the tables; the run is the run manager's.
import { monitorEmpty, monitorFaults, runEndingWords, takesMonitor, type MonitorCaseReply, type MonitorResultsReply, type MonitorSaveReply, type MonitorSpec, type RunExpected, type RunInfo } from '@cfd/shared'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api/rest'
import { useLocale, useT } from '../app/hooks'
import { RunExpectedLine, RunProgress, RunTook } from '../components/common/RunProgress'
import { Icon } from '../components/common/Icon'
import { fsEvents } from '../state/fsEvents'
import { useSessionStore } from '../state/sessionStore'
import { useUiStore } from '../state/uiStore'
import { Num, Pick, Row } from '../tank/fields'
import { actions } from '../ws/actions'
import { MonitorResults } from './MonitorResults'
import { MonitorSetup } from './MonitorSetup'
import { PressureCard } from './PressureCard'
import '../tank/tank.css'
import './monitor.css'

const message = (err: unknown) => (err instanceof Error ? err.message : String(err))
const isLive = (r: RunInfo) => r.status === 'running' || r.status === 'queued'

function MonitorRunBar({ run }: { run: RunInfo }) {
  const t = useT()
  return (
    <div className="tank-runbar" data-testid="monitor-runbar">
      <b>{run.binary}</b>
      <span>{t(run.status === 'queued' ? 'tank.queued' : 'tank.running')}</span>
      <RunProgress run={run} />
      <button className="btn btn-sm btn-danger" data-testid="monitor-stop" onClick={() => void api.stopRun(run.id).catch(() => undefined)}><Icon name="stop" size={11} /> {t('tank.stop')}</button>
    </div>
  )
}

export function MonitorTab({ path, active }: { path: string; active: boolean }) {
  const t = useT()
  const locale = useLocale()
  const [section, setSection] = useState<'setup' | 'results'>('setup')
  const [reply, setReply] = useState<MonitorCaseReply | null>(null)
  const [spec, setSpec] = useState<MonitorSpec | null>(null)
  const [saved, setSaved] = useState<MonitorSaveReply | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [chosen, setChosen] = useState<string | null>(null)
  const [endTime, setEndTime] = useState<number | null>(null)
  const [iterations, setIterations] = useState<number | null>(null)
  const [results, setResults] = useState<MonitorResultsReply | null>(null)
  const [from, setFrom] = useState<number | null>(null)

  const dirty = spec !== null && reply !== null && JSON.stringify(spec) !== JSON.stringify(reply.spec)
  const dirtyRef = useRef(dirty)
  dirtyRef.current = dirty

  const load = useCallback(async () => {
    try {
      const r = await api.monitor(path)
      setReply(r)
      setSpec(r.spec)
      setError(null)
    } catch (err) {
      setError(message(err))
    }
  }, [path])
  // The solve of the pressure changed in the file: what is typed here and not saved stays.
  const [changes, setChanges] = useState(0)
  const pressureChanged = () => {
    setChanges((n) => n + 1)
    void api.monitor(path).then((r) => {
      setReply(r)
      if (!dirtyRef.current) setSpec(r.spec)
    }, () => undefined)
  }
  // A slower answer for the figures' older start must not overwrite the newer.
  const asked = useRef(0)
  const loadResults = useCallback(async () => {
    const n = ++asked.current
    const r = await api.monitorResults(path, from).catch(() => null)
    if (n === asked.current && r) setResults(r)
  }, [path, from])
  useEffect(() => void load(), [load])
  useEffect(() => fsEvents.subscribe((paths) => {
    if (paths.some((p) => p === path || p === `${path}/monitor.jsonc`) && !dirtyRef.current) void load()
  }), [path, load])

  const allRuns = useSessionStore((s) => s.runs)
  const runs = useMemo(() => Object.values(allRuns).filter((r) => r.casePath === path && takesMonitor(r.binary)).sort((a, b) => (a.startedAt < b.startedAt ? 1 : -1)), [allRuns, path])
  const going = runs.filter(isLive)
  const key = `${runs[0]?.id ?? ''}:${runs[0]?.status ?? ''}`
  useEffect(() => {
    void loadResults()
    if (!going.length || !active) return
    const id = setInterval(() => void loadResults(), 2000)
    return () => clearInterval(id)
  }, [key, going.length, active, loadResults])
  const sessionId = useSessionStore((s) => s.currentSessionId)

  const selection = useUiStore((s) => s.selection)
  const picked = selection?.kind === 'cell' ? (selection.center ?? 'noCentre') : null

  const programs = reply?.facts.programs ?? []
  // The program that takes what is set, unless one is chosen: where averages are asked, not one that iterates.
  const fit = reply && spec ? programs.find((q) => !monitorFaults(spec, reply.facts, q).length) : undefined
  const program = programs.find((q) => q.name === chosen) ?? fit ?? programs[0] ?? null
  const faults = reply && spec ? monitorFaults(spec, reply.facts, program) : []
  const needsTime = program?.steadyBy === 'run' && spec?.average != null && !(endTime !== null && endTime > 0)

  const timed = program?.steadyBy === 'run' && endTime !== null && endTime > 0
  const iterates = program !== null && (program.steady || (program.steadyBy === 'run' && !timed))

  const argsOf = (r: MonitorCaseReply) => [...(r.runArgs[program!.name] ?? []), ...(timed ? [{ flag: '-endTime', value: endTime! }] : []), ...(iterates && iterations !== null ? [{ flag: '-iters', value: iterations }] : [])]
  // Asked again after a run, which may be the first of its kind here.
  const [expected, setExpected] = useState<RunExpected | null>(null)
  const ask = reply && program && !needsTime ? JSON.stringify({ binary: program.name, casePath: path, args: argsOf(reply) }) : null
  useEffect(() => {
    let old = false
    if (ask === null || going.length) setExpected(null)
    else void api.runExpected(JSON.parse(ask) as Parameters<typeof api.runExpected>[0]).then((r) => !old && setExpected(r.expected), () => !old && setExpected(null))
    return () => void (old = true)
  }, [ask, reply?.hash, going.length, key, changes])

  const save = async (): Promise<MonitorCaseReply | null> => {
    if (!reply || !spec) return null
    if (!dirty) return reply
    setBusy(true)
    try {
      const r = await api.monitorSave({ path, spec, baseHash: reply.hash })
      setReply(r)
      setSpec(r.spec)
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
  const run = async () => {
    const r = await save()
    if (!r || !program) return
    setBusy(true)
    try {
      await api.startRun({ binary: program.name, casePath: path, args: argsOf(r), label: t('monitor.runLabel'), sessionId })
      setSection('results')
    } catch (err) {
      setError(message(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="tank-tab monitor-tab" data-testid="monitor-tab" data-path={path}>
      <header className="tank-head">
        <nav role="tablist">
          {(['setup', 'results'] as const).map((s) => (
            <button key={s} role="tab" aria-selected={section === s} className={section === s ? 'on' : ''} onClick={() => setSection(s)} data-testid={`monitor-section-${s}`}>{t(`monitor.${s}`)}</button>
          ))}
        </nav>
        <span className="grow mono">{path}</span>
        {reply && reply.hash !== null ? <button className="btn btn-sm" onClick={() => useUiStore.getState().openFile(reply.file)}><Icon name="braces" size={12} /> {t('tank.openFile')}</button> : null}
      </header>
      {going.map((r) => <MonitorRunBar key={r.id} run={r} />)}
      {error ? <div className="notice-card error" role="alert" data-testid="monitor-error">{error}</div> : null}
      {!going.length && runs[0] && (runs[0].status === 'failed' || runs[0].status === 'diverged') ? <div className="notice-card warning" data-testid="monitor-failed">{t('tank.runFailed', { msg: runEndingWords(runs[0].error)?.[locale] ?? runs[0].error ?? String(runs[0].exitCode ?? '') })}</div> : null}
      {!going.length && runs[0] ? <RunTook run={runs[0]} /> : null}
      <div className="tank-body">
        {section === 'results' ? (
          results && (results.tables.length || results.averages) ? <MonitorResults r={results} t={t} locale={locale} onFrom={setFrom} onView={() => actions.openInViewer(results.dir, results.runId)} /> : <p className="tank-empty">{t(going.length ? 'monitor.waiting' : 'monitor.nothing')}</p>
        ) : !reply || !spec ? (
          error ? null : <p className="tank-empty"><span className="spinner" /></p>
        ) : reply.unread ? (
          <div className="notice-card warning" data-testid="monitor-unread">{t('monitor.unread', { file: reply.file, at: reply.unread })}</div>
        ) : !programs.length ? (
          <div className="notice-card info" data-testid="monitor-none">{t(reply.facts.twoPhase ? 'monitor.fastOnly' : 'monitor.none')}</div>
        ) : (
          <div className="tank-setup">
            <MonitorSetup reply={reply} spec={spec} program={program?.name ?? null} picked={picked} t={t} locale={locale} onSpec={setSpec} onOpenView={() => useUiStore.getState().openTab({ id: 'viewer', kind: 'viewer' })} />
            <aside className="tank-aside">
              <section className="tank-card">
                <h3>{t('tank.run')}</h3>
                <Row label={t('monitor.program')}>
                  {programs.length > 1 ? <Pick id="monitor-program" label={t('monitor.program')} value={program!.name} options={programs.map((q) => ({ value: q.name, label: q.name }))} onChange={setChosen} /> : <code>{program!.name}</code>}
                </Row>
                {program!.steadyBy === 'run' ? <Row label={t('monitor.endTime')} hint={t('monitor.endTimeHint')}><Num id="monitor-end" empty value={endTime} unit="s" onChange={setEndTime} /></Row> : null}
                {iterates ? <Row label={t('monitor.iterations')} hint={t('monitor.iterationsHint')}><Num id="monitor-iterations" empty value={iterations} step="1" unit="" onChange={(v) => (v === null || (Number.isInteger(v) && v > 0)) && setIterations(v)} /></Row> : null}
                {iterates ? <p className="tank-hint">{t('monitor.iterates')}</p> : null}
                <RunExpectedLine expected={expected} />
                <PressureCard path={path} program={program!.name} unfit={runs[0]?.argv.some((a) => a === '-graph' || a === '-rigidBody') === true} disabled={busy || going.length > 0} onChanged={pressureChanged} />
                {needsTime ? <p className="tank-bad" data-testid="monitor-needs-time">{t('monitor.needsTime')}</p> : null}
                <div className="tank-actions">
                  <button className="btn" disabled={busy || !dirty || faults.length > 0} data-testid="monitor-save" onClick={() => void save()}><Icon name="check" size={13} /> {t('tank.save')}</button>
                  <button className="btn btn-primary" disabled={busy || faults.length > 0 || needsTime || going.length > 0 || monitorEmpty(spec)} data-testid="monitor-run" onClick={() => void run()}><Icon name="play" size={13} /> {t('monitor.run')}</button>
                </div>
                {faults.length ? <p className="tank-bad" data-testid="monitor-faults">{t('monitor.faults')}</p> : dirty ? <p className="tank-hint">{t('tank.unsaved')}</p> : null}
                {saved && !dirty && saved.hash === reply.hash ? (
                  <div data-testid="monitor-saved">
                    <p className="tank-hint">{t('monitor.savedIn', { file: saved.file })}</p>
                    {saved.schemaErrors.length ? <div className="notice-card warning"><span className="grow">{saved.schemaErrors.slice(0, 4).map((e) => `${e.pointer}: ${e.message}`).join('\n')}</span></div> : null}
                  </div>
                ) : null}
                <p className="tank-hint">{t('monitor.left')}</p>
              </section>
            </aside>
          </div>
        )}
      </div>
    </div>
  )
}
