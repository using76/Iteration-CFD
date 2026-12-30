// Server entry point: config -> state directories -> case schema -> dataset
// service -> run manager -> hub -> agent service -> HTTP/WS server, with the
// run/gpu/problems/watcher events wired into the hub.
import fs from 'node:fs'
import fsp from 'node:fs/promises'
import { runResultPath } from '@cfd/shared'
import { createAgentService, warnActiveTurns } from './agent/service.js'
import { ChatError, type AgentService } from './agent/types.js'
import { loadConfig, type ServerConfig } from './config.js'
import { createLlmSettingsHandle, loadLlmSettings, resolveEffectiveLlm } from './agent/llmSettings.js'
import { createDatasetService } from './datasets/service.js'
import { setResultRuns } from './formats/results.js'
import type { DatasetService } from './datasets/types.js'
import { startHostSampler } from './host.js'
import { buildHello, registerApiRoutes, webDistDir } from './http/routes.js'
import { Router } from './http/router.js'
import { createHttpServer } from './http/server.js'
import { createLogger, type Logger } from './log.js'
import { createProblemsTracker } from './problems.js'
import { loadCaseSchema, loadOptionalCaseSchema, schemaCandidates, schemaCandidatesFor, setCaseSchema, setChtSchema, setDcSchema, type CaseSchema } from './registry/schema.js'
import { findBinary } from './runs/dispatch.js'
import { createRunManager, type RunManagerHandle } from './runs/manager.js'
import { loadDefaultTools, setDefaultTools } from './tools/defaults.js'
import { setTankFluidProgram } from './tools/tankFluid.js'
import { createWorkspaceWatcher, type WorkspaceWatcher } from './workspace/watch.js'
import { createHub, type HubHandle } from './ws/hub.js'

export interface StudioServer {
  config: ServerConfig
  hub: HubHandle
  runs: RunManagerHandle
  agent: AgentService
  datasets: DatasetService
  schema: CaseSchema
  address: { host: string; port: number }
  shutdown(): Promise<void>
}

/** Stand-in used when the dataset module has not been wired yet: every call reports why. */
function unavailableDatasets(reason: string): DatasetService {
  const fail = () => Promise.reject(new Error(`dataset service unavailable: ${reason}`))
  return {
    open: fail,
    get: () => undefined,
    blob: () => Promise.resolve(null),
    ensureField: fail,
    fieldStats: fail,
    discover: fail,
    cut: fail,
    iso: fail,
    streamlines: fail,
    locate: fail,
    centre: fail,
    onProgress: () => () => {},
    evict: () => {},
    cacheBytes: () => 0,
  }
}

/** Stand-in used when the agent module has not been wired yet: chat frames get an error back. */
function unavailableAgent(reason: string): AgentService {
  return {
    async handleClientMessage(client, msg) {
      client.send({ t: 'error', message: `assistant unavailable (${reason}); ${msg.t} ignored`, fatal: false })
      return true
    },
    listSessions: () => [],
    getSessionState: () => null,
    createSession: () => {
      throw new Error(`assistant unavailable: ${reason}`)
    },
    chat: async () => {
      throw new ChatError(503, `assistant unavailable: ${reason}`)
    },
    deleteSession: () => false,
    notifyRunEnded: () => {},
    activeTurns: () => [],
    shutdown: async () => {},
  }
}

function tryCreate<T>(what: string, create: () => T, fallback: (reason: string) => T, log: Logger): T {
  try {
    return create()
  } catch (err) {
    const reason = (err as Error).message
    log.warn(`${what} not available: ${reason}`)
    return fallback(reason)
  }
}

function requireApiKey(config: ServerConfig, log: Logger): void {
  // The stored settings count: a key entered through the UI and saved to
  // config/llm.json is as good as an env key, including across restarts.
  const eff = resolveEffectiveLlm(config, loadLlmSettings(config.configDir))
  if (eff.provider === 'mock' || config.allowNoApiKey) return
  if (eff.provider === 'zai') {
    if (eff.zaiKey) return
    log.error(`No z.ai API key. Enter one in the settings popover, set ZAI_API_KEY, or put the key in CFD_ZAI_KEY_FILE (default ${config.zai?.keyFile ?? '~/.claude/zai-key'}); or run CFD_LLM=anthropic with ANTHROPIC_API_KEY, or CFD_ALLOW_NO_API_KEY=1 / CFD_DEMO=1 for the scripted mock assistant.`)
    process.exit(1)
  }
  if (eff.anthropicKey) return
  log.error('No API key for the Anthropic client. Enter one in the settings popover, or set ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN); or run CFD_LLM=zai with ZAI_API_KEY (or the key file ~/.claude/zai-key); or start with CFD_ALLOW_NO_API_KEY=1 / CFD_LLM=mock / CFD_DEMO=1 to use the scripted mock assistant.')
  process.exit(1)
}

/** Boot everything and start listening. Exported so tests and the e2e harness can start an in-process server. */
export async function startStudioServer(config: ServerConfig = loadConfig(), log: Logger = createLogger(config.logLevel)): Promise<StudioServer> {
  requireApiKey(config, log)
  await Promise.all([config.sessionsDir, config.runsDir, config.cacheDir, config.configDir].map((d) => fsp.mkdir(d, { recursive: true })))
  // The runtime provider/key handle: reads config/llm.json once, rebuilds the
  // client when the settings UI applies a change, and is what hello reports.
  const llmSettings = createLlmSettingsHandle(config, log.child('llm'))

  const schema = loadCaseSchema(schemaCandidates(config.workspaceRoot, config.guiDir))
  setCaseSchema(schema)
  // The cht schema is OPTIONAL: the solver's §96 unit generates
  // docs/schema/cht-1.json, so a workspace may not carry one yet.
  const chtSchema = loadOptionalCaseSchema(schemaCandidatesFor(config.workspaceRoot, config.guiDir, 'cht-1.json'))
  setChtSchema(chtSchema)
  setDcSchema(loadOptionalCaseSchema(schemaCandidatesFor(config.workspaceRoot, config.guiDir, 'dc-1.json')))
  log.info(chtSchema ? `cht schema: ${chtSchema.path}` : 'cht schema: none (docs/schema/cht-1.json not found)')
  // The shipped custom tools go under the user's own before anything can run one.
  const defaultTools = await loadDefaultTools(config, log.child('tools'))
  setDefaultTools(defaultTools)
  if (defaultTools.length) log.info(`default tools: ${defaultTools.map((t) => t.name).join(', ')}`)
  const datasets = tryCreate('dataset service', () => createDatasetService({ config }), unavailableDatasets, log)
  const runs = await createRunManager({ config, log: log.child('runs') })
  setTankFluidProgram(() => findBinary(config, 'ofgpu-ultrafast', 'single'))
  setResultRuns(() => ({ root: config.workspaceRoot, runs: runs.list() }))
  await runs.gpuMonitor.start()

  let agent: AgentService | null = null
  const hub = createHub({
    hello: () => buildHello(config, runs, llmSettings.view()),
    sessions: () => agent?.listSessions() ?? [],
    runs,
    log: log.child('ws'),
  })

  // ---- run events -> clients ----------------------------------------------
  const runSessions = new Map<string, string | null>()
  const firstWritten = new Set<string>()
  runs.on((ev) => {
    switch (ev.type) {
      case 'started':
        hub.broadcast({ t: 'run.started', run: ev.run })
        break
      case 'updated':
        hub.sendToRun(ev.run.id, { t: 'run.updated', run: ev.run })
        break
      case 'log':
        hub.sendToRun(ev.runId, { t: 'run.log', runId: ev.runId, lines: ev.lines })
        break
      case 'residual':
        hub.sendToRun(ev.runId, { t: 'run.residual', runId: ev.runId, rec: ev.rec })
        break
      case 'metric':
        hub.sendToRun(ev.runId, { t: 'run.metric', runId: ev.runId, rec: ev.rec })
        break
      case 'written':
        hub.sendToRun(ev.runId, { t: 'run.written', runId: ev.runId, dir: ev.dir })
        if (!firstWritten.has(ev.runId)) {
          firstWritten.add(ev.runId)
          const run = runs.get(ev.runId)
          hub.broadcast({ t: 'viewer.open', path: (run && runResultPath({ ...run, written: [ev.dir] })) ?? ev.dir, runId: ev.runId })
        }
        break
      case 'exit':
        hub.broadcast({ t: 'run.exit', run: ev.run })
        firstWritten.delete(ev.run.id)
        runSessions.delete(ev.run.id)
        agent?.notifyRunEnded(ev.run.id)
        break
    }
  })
  runs.gpuMonitor.onChange((gpu) => hub.broadcast({ t: 'gpu', gpu }))
  datasets.onProgress((progress) => hub.broadcast({ t: 'dataset.progress', progress }))
  const hostSampler = startHostSampler(hub, log.child('host'))
  const problems = createProblemsTracker({ runs, hub })

  agent = tryCreate('agent service', () => createAgentService({ config, hub, runs, datasets, llmSettings }), unavailableAgent, log)
  hub.onClientMessage(async (client, msg) => {
    await agent!.handleClientMessage(client, msg)
  })

  // ---- workspace watcher --------------------------------------------------
  let watcher: WorkspaceWatcher | null = null
  try {
    watcher = createWorkspaceWatcher({
      root: config.workspaceRoot,
      ignore: [config.runsDir, config.sessionsDir, config.cacheDir],
      onChange: (paths) => hub.broadcast({ t: 'fs.changed', paths }),
      onError: (err) => log.warn(`watcher: ${err.message}`),
    })
  } catch (err) {
    log.warn(`workspace watcher disabled: ${(err as Error).message}`)
  }

  // ---- http ---------------------------------------------------------------
  const router = registerApiRoutes(new Router(), { config, hub, runs, agent, datasets, schema, chtSchema: () => chtSchema, llmSettings })
  const httpServer = createHttpServer({ config, router, hub, staticDir: webDistDir(config), log: log.child('http') })
  const address = await httpServer.listen()
  const eff = llmSettings.view()
  log.info(`http://${address.host}:${address.port}  mode=${config.demo ? 'demo' : 'real'} llm=${eff.provider} model=${eff.model} gpu=${runs.gpu().state} workspace=${config.workspaceRoot}${webDistDir(config) ? '' : ' (web not built; use the Vite dev server)'}`)

  let closing: Promise<void> | null = null
  const shutdown = () => {
    if (closing) return closing
    closing = (async () => {
      log.info('shutting down')
      hostSampler.stop()
      problems.close()
      await watcher?.close()
      // A session whose turn is still running learns why the socket died: the same
      // line goes to the log and to that session's window, before close() cuts them.
      warnActiveTurns(agent, hub, log)
      hub.close()
      await httpServer.close()
      await runs.shutdown()
      await agent?.shutdown()
    })()
    return closing
  }

  return { config, hub, runs, agent, datasets, schema, address, shutdown }
}

async function main(): Promise<void> {
  const config = loadConfig()
  const log = createLogger(config.logLevel)
  const studio = await startStudioServer(config, log)
  const stop = (signal: string) => {
    log.info(`${signal} received`)
    void studio.shutdown().then(
      () => process.exit(0),
      () => process.exit(1),
    )
    setTimeout(() => process.exit(1), 8000).unref()
  }
  // A death must always leave one line naming the reason. The logger buffers through
  // the event loop, which an `exit` handler has already left, so this one writes the
  // line synchronously on fd 2 - the only kind of write that survives process.exit().
  process.on('exit', (code) => {
    if (code !== 0) fs.writeSync(2, `[cfd-server] exiting with code ${code}\n`)
  })
  process.on('beforeExit', (code) => log.info(`event loop drained (code ${code})`))
  process.on('SIGINT', () => stop('SIGINT'))
  process.on('SIGTERM', () => stop('SIGTERM'))
  // A write stream that loses its file, a socket that errors after its handler
  // is gone: node's default for an unhandled 'error' event is to kill the
  // process, and a solver mid-run dies with it and leaves no log of why. Log
  // it, then shut down the way a signal would so the run files are closed.
  process.on('uncaughtException', (err) => {
    log.error(`uncaught exception: ${err.stack ?? String(err)}`)
    stop('uncaughtException')
  })
  process.on('unhandledRejection', (reason) => {
    log.error(`unhandled rejection: ${reason instanceof Error ? (reason.stack ?? reason.message) : String(reason)}`)
    stop('unhandledRejection')
  })
}

const invokedDirectly = process.argv[1] && /[\\/]main\.(ts|js)$/.test(process.argv[1])
if (invokedDirectly) {
  main().catch((err: unknown) => {
    console.error(`[cfd-server] fatal: ${(err as Error).stack ?? String(err)}`)
    process.exit(1)
  })
}
