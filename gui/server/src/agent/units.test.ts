import fsp from 'node:fs/promises'
import path from 'node:path'
import type { BetaMessageParam, BetaRawMessageStreamEvent } from '@anthropic-ai/sdk/resources/beta/messages/messages'
import { BINARIES, DEFAULT_SESSION_SETTINGS, getBinary, TOOL_NAMES, type RunInfo, type ServerMsg, type ToolCallRecord } from '@cfd/shared'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { STATIC_SYSTEM } from '../prompts/system.js'
import { runStart } from '../tools/run.js'
import { tankRead, tankSet } from '../tools/tank.js'
import { buildStreamParams } from './anthropic.js'
import { createApprovalManager } from './approvals.js'
import { classifyTool, parsePolicyOverrides } from './policy.js'
import { buildVolatileContext, foldContextIntoUser, systemParam } from './prompt.js'
import { buildQuickMessage } from './quick.js'
import { appendUserTurn, createSessionStore, repairDanglingToolUses, stateOf, titleFromText } from './session.js'
import { fakeRuns, makeWorkspace, type TempWorkspace } from './test-fakes.js'
import { until } from './test-util.js'
import { createStreamProjector, projectAssistant, projectUser } from './ui-projection.js'
import { detectScenario, extractFacts, planResponse } from './mockLlm.js'

let ws: TempWorkspace
beforeAll(async () => {
  ws = await makeWorkspace()
})
afterAll(() => ws.cleanup())

describe('session store', () => {
  it('round-trips a session through disk atomically', async () => {
    const dir = path.join(ws.tmp, 'sessions-rt')
    const store = createSessionStore(dir, 'claude-opus-5')
    const rec = store.create({ locale: 'en' })
    appendUserTurn(rec, { role: 'user', content: 'A rather long first message that should become the title of the session, truncated' }, { synthetic: false, entitle: true })
    rec.messages.push({ role: 'assistant', content: [{ type: 'thinking', thinking: 't', signature: 'sig' }, { type: 'text', text: 'hi' }] })
    rec.runs.push('r_1')
    rec.allowedTools.push('case_edit')
    await store.save(rec)
    expect(rec.title.length).toBeLessThanOrEqual(60)
    expect(rec.title.endsWith('…')).toBe(true)
    const files = await fsp.readdir(dir)
    expect(files).toEqual([`${rec.id}.json`])
    const again = createSessionStore(dir, 'claude-opus-5')
    const loaded = again.get(rec.id)!
    expect(loaded.messages).toEqual(rec.messages)
    expect(loaded.ui).toEqual(rec.ui)
    expect(loaded.runs).toEqual(['r_1'])
    expect(loaded.allowedTools).toEqual(['case_edit'])
    expect(loaded.settings).toEqual({ ...DEFAULT_SESSION_SETTINGS, locale: 'en' })
    expect(again.list().map((s) => s.id)).toEqual([rec.id])
    const state = stateOf(loaded, { pendingApprovals: [], turnActive: false, customTools: [] })
    expect(state.messages).toHaveLength(1)
    expect(await again.delete(rec.id)).toBe(true)
    expect(await fsp.readdir(dir)).toEqual([])
  })

  it('repairs a tool_use that never got its result', () => {
    const messages: BetaMessageParam[] = [
      { role: 'user', content: 'run it' },
      { role: 'assistant', content: [{ type: 'text', text: 'starting' }, { type: 'tool_use', id: 'toolu_a', name: 'run_start', input: {} }] },
    ]
    expect(repairDanglingToolUses(messages)).toBe(1)
    expect(messages).toHaveLength(3)
    const blocks = messages[2].content as Array<{ type: string; tool_use_id?: string; is_error?: boolean; content?: string }>
    expect(messages[2].role).toBe('user')
    expect(blocks[0]).toMatchObject({ type: 'tool_result', tool_use_id: 'toolu_a', is_error: true })
    expect(JSON.parse(blocks[0].content!).error.code).toBe('INTERRUPTED')
    // Idempotent: a repaired history is already answered.
    expect(repairDanglingToolUses(messages)).toBe(0)
  })

  it('repairs only the unanswered half of a partly answered round', () => {
    const messages: BetaMessageParam[] = [
      { role: 'user', content: 'two things' },
      {
        role: 'assistant',
        content: [
          { type: 'tool_use', id: 'toolu_a', name: 'file_read', input: {} },
          { type: 'tool_use', id: 'toolu_b', name: 'run_start', input: {} },
        ],
      },
      { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_b', content: 'ok', is_error: false }] },
    ]
    expect(repairDanglingToolUses(messages)).toBe(1)
    expect(messages).toHaveLength(3)
    const blocks = messages[2].content as Array<{ type: string; tool_use_id: string }>
    // The synthetic result leads: tool_result blocks come first in the message.
    expect(blocks.map((b) => b.tool_use_id)).toEqual(['toolu_a', 'toolu_b'])
  })

  it('repairs a session file that was written mid-tool-round', async () => {
    const dir = path.join(ws.tmp, 'sessions-dangling')
    await fsp.mkdir(dir, { recursive: true })
    const rec = {
      id: 's_dangling',
      title: 't',
      createdAt: '2026-09-07T00:00:00.000Z',
      updatedAt: '2026-09-07T00:00:00.000Z',
      model: 'claude-opus-5',
      settings: DEFAULT_SESSION_SETTINGS,
      messages: [
        { role: 'user', content: 'mesh it' },
        { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_x', name: 'mesh_generate', input: {} }] },
      ],
      ui: [],
      toolCalls: [],
      runs: [],
      allowedTools: [],
    }
    await fsp.writeFile(path.join(dir, 's_dangling.json'), JSON.stringify(rec))
    const loaded = createSessionStore(dir, 'claude-opus-5').get('s_dangling')!
    expect(loaded.messages).toHaveLength(3)
    expect((loaded.messages[2].content as Array<{ tool_use_id: string }>)[0].tool_use_id).toBe('toolu_x')
  })

  it('skips corrupt files and titles empty text', async () => {
    const dir = path.join(ws.tmp, 'sessions-bad')
    await fsp.mkdir(dir, { recursive: true })
    await fsp.writeFile(path.join(dir, 'x.json'), '{not json')
    expect(createSessionStore(dir, 'm').list()).toEqual([])
    expect(titleFromText('   ', 'ko')).toBe('새 대화')
  })
})

describe('projection', () => {
  it('projects assistant content, tool cards, diffs and images', () => {
    const call: ToolCallRecord = { toolUseId: 'tu1', name: 'case_edit', input: { path: 'a' }, policy: 'ask', status: 'ok', summary: 'Edited case (a)', resultPreview: '{}', error: null, runId: null, startedAt: 1, endedAt: 2 }
    const ui = projectAssistant(
      'm1',
      [
        { type: 'thinking', thinking: 'hmm', signature: 's' },
        { type: 'redacted_thinking', data: 'x' },
        { type: 'text', text: 'Done.' },
        { type: 'tool_use', id: 'tu1', name: 'case_edit', input: { path: 'a' } },
        { type: 'tool_use', id: 'tu2', name: 'gpu_info', input: {} },
      ],
      new Map([['tu1', call]]),
      { createdAt: 5, stopReason: 'tool_use', model: 'claude-opus-5', suggestions: ['next'], extras: { diffs: [{ path: 'a', before: 'x', after: 'y', applied: true, toolUseId: 'tu1' }], images: [{ base64: 'AA', mime: 'image/png', alt: 'shot' }] } },
    )
    expect(ui.blocks.map((b) => b.kind)).toEqual(['thinking', 'thinking', 'text', 'tool', 'tool', 'diff', 'image'])
    expect(ui.blocks[3]).toEqual({ kind: 'tool', call })
    const pending = ui.blocks[4]
    expect(pending.kind === 'tool' ? pending.call.status : null).toBe('pending')
    expect(ui.model).toBe('claude-opus-5')
    expect(ui.suggestions).toEqual(['next'])
    expect(projectUser('u1', { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'x', content: '{}' }] }, { createdAt: 1, synthetic: false })).toBeNull()
    const user = projectUser('u2', { role: 'user', content: [{ type: 'text', text: 'hi' }, { type: 'text', text: '<file path="a">..</file>' }] }, { createdAt: 1, synthetic: true, notices: ['@a (3 bytes)'] })
    expect(user?.blocks.map((b) => b.kind)).toEqual(['text', 'text', 'notice'])
    expect(user?.synthetic).toBe(true)
  })

  it('streams block_start / delta / tool events and tracks completeness', () => {
    const sent: ServerMsg[] = []
    const p = createStreamProjector((m) => sent.push(m), 's', 'm1')
    const events: BetaRawMessageStreamEvent[] = [
      { type: 'content_block_start', index: 0, content_block: { type: 'thinking', thinking: '', signature: '' } },
      { type: 'content_block_delta', index: 0, delta: { type: 'thinking_delta', thinking: 'plan', estimated_tokens: null } },
      { type: 'content_block_delta', index: 0, delta: { type: 'signature_delta', signature: 'SIG' } },
      { type: 'content_block_stop', index: 0 },
      { type: 'content_block_start', index: 1, content_block: { type: 'text', text: '', citations: null } },
      { type: 'content_block_delta', index: 1, delta: { type: 'text_delta', text: 'Hel' } },
      { type: 'content_block_delta', index: 1, delta: { type: 'text_delta', text: 'lo' } },
      { type: 'content_block_stop', index: 1 },
      { type: 'content_block_start', index: 2, content_block: { type: 'tool_use', id: 'tu1', name: 'gpu_info', input: {} } },
      { type: 'content_block_delta', index: 2, delta: { type: 'input_json_delta', partial_json: '{' } },
      { type: 'content_block_delta', index: 2, delta: { type: 'input_json_delta', partial_json: '}' } },
      { type: 'content_block_stop', index: 2 },
      { type: 'content_block_start', index: 3, content_block: { type: 'tool_use', id: 'tu2', name: 'run_wait', input: {} } },
      { type: 'content_block_delta', index: 3, delta: { type: 'input_json_delta', partial_json: '{"runId": "r' } },
    ]
    for (const ev of events) p.onEvent(ev)
    expect(sent.map((m) => m.t)).toEqual(['msg.block_start', 'msg.delta', 'msg.block_start', 'msg.delta', 'msg.delta', 'tool.start', 'tool.input_delta', 'tool.input_delta', 'tool.start', 'tool.input_delta'])
    expect(sent[0]).toMatchObject({ t: 'msg.block_start', blockIndex: 0, kind: 'thinking' })
    expect(sent[5]).toMatchObject({ t: 'tool.start', blockIndex: 2, toolUseId: 'tu1', name: 'gpu_info' })
    expect(p.completeContent()).toEqual([
      { type: 'thinking', thinking: 'plan', signature: 'SIG' },
      { type: 'text', text: 'Hello' },
      { type: 'tool_use', id: 'tu1', name: 'gpu_info', input: {} },
    ])
  })

  it('carries a block type it does not model through completeContent', () => {
    const sent: ServerMsg[] = []
    const p = createStreamProjector((m) => sent.push(m), 's', 'm1')
    // A `fallback` block marks where one model declined and another continued;
    // it sits between two thinking runs and the API rejects the next request if
    // it is missing. The projector has no case for it, and used to drop it.
    const fallback = { type: 'fallback', from: { model: 'claude-fable-5-1' }, to: { model: 'claude-opus-5' } }
    const events = [
      { type: 'content_block_start', index: 0, content_block: { type: 'thinking', thinking: 'a', signature: 'S' } },
      { type: 'content_block_stop', index: 0 },
      { type: 'content_block_start', index: 1, content_block: fallback },
      { type: 'content_block_stop', index: 1 },
      { type: 'content_block_start', index: 2, content_block: { type: 'text', text: 'b', citations: null } },
      { type: 'content_block_stop', index: 2 },
    ] as unknown as BetaRawMessageStreamEvent[]
    for (const ev of events) p.onEvent(ev)
    expect(p.completeContent()).toEqual([{ type: 'thinking', thinking: 'a', signature: 'S' }, fallback, { type: 'text', text: 'b' }])
    // Nothing to show for it, so no frame is emitted either.
    expect(sent.filter((m) => m.t === 'msg.block_start')).toHaveLength(2)
  })
})

describe('policy', () => {
  const settings = { ...DEFAULT_SESSION_SETTINGS }
  it('applies defaults, settings, allowlist and overrides', () => {
    expect(classifyTool('case_read', {}, { settings, allowedTools: [], overrides: {} })).toBe('auto')
    expect(classifyTool('case_edit', { dryRun: false }, { settings, allowedTools: [], overrides: {} })).toBe('ask')
    expect(classifyTool('case_edit', { dryRun: true }, { settings, allowedTools: [], overrides: {} })).toBe('auto')
    expect(classifyTool('case_edit', { dryRun: false }, { settings, allowedTools: ['case_edit'], overrides: {} })).toBe('auto')
    expect(classifyTool('run_start', {}, { settings: { ...settings, autoApprove: 'all' }, allowedTools: [], overrides: {} })).toBe('auto')
    expect(classifyTool('shell_exec', {}, { settings: { ...settings, autoApprove: 'all' }, allowedTools: ['shell_exec'], overrides: {} })).toBe('never')
    expect(classifyTool('shell_exec', {}, { settings, allowedTools: [], overrides: { shell_exec: 'ask' } })).toBe('ask')
    expect(classifyTool('viewer_command', {}, { settings: { ...settings, autoApprove: 'none' }, allowedTools: [], overrides: {} })).toBe('auto')
    expect(classifyTool('run_wait', {}, { settings: { ...settings, autoApprove: 'none' }, allowedTools: [], overrides: {} })).toBe('auto')
    expect(classifyTool('my_custom', {}, { settings, allowedTools: [], overrides: {} })).toBe('ask')
    expect(parsePolicyOverrides('{"tools":{"shell_exec":"ask","x":"bogus"}}')).toEqual({ shell_exec: 'ask' })
    expect(parsePolicyOverrides('{"file_write":"auto"}')).toEqual({ file_write: 'auto' })
    expect(parsePolicyOverrides('nope')).toEqual({})
  })

  it('gui_control run commands are approved exactly as run_start / run_stop', () => {
    const reads = { settings, allowedTools: [] as string[], overrides: {} }
    // A delegated start waits like run_start under reads; a plain screen command stays auto.
    expect(classifyTool('gui_control', { type: 'start_run' }, reads)).toBe('ask')
    expect(classifyTool('gui_control', { type: 'select_tab', tab: 'results' }, reads)).toBe('auto')
    expect(classifyTool('gui_control', { type: 'start_run' }, { ...reads, settings: { ...settings, autoApprove: 'all' } })).toBe('auto')
    expect(classifyTool('gui_control', { type: 'start_run' }, { ...reads, overrides: { run_start: 'never' } })).toBe('never')
    expect(classifyTool('gui_control', { type: 'stop_run', runId: 'r_1' }, reads)).toBe('ask')
    expect(classifyTool('gui_control', { type: 'stop_run', runId: 'r_1' }, { ...reads, settings: { ...settings, autoApprove: 'all' } })).toBe('auto')
    expect(classifyTool('gui_control', { type: 'stop_run', runId: 'r_1' }, { ...reads, overrides: { run_stop: 'never' } })).toBe('never')
    expect(classifyTool('gui_control', { type: 'run', action: 'run' }, reads)).toBe('ask')
    expect(classifyTool('gui_control', { type: 'run', action: 'stop' }, reads)).toBe('ask')
    expect(classifyTool('gui_control', { type: 'set_run_setting', binary: 'ofgpu-k-epsilon' }, reads)).toBe('auto')
  })
})

describe('approval manager', () => {
  it('resolves per tool_use id, batches, expires and cancels', async () => {
    const resolved: Array<[string[], string]> = []
    const mgr = createApprovalManager((ids, d) => resolved.push([ids, d]))
    const req = mgr.request('t1', [
      { toolUseId: 'a', name: 'run_start', input: {}, summary: 's', preview: null },
      { toolUseId: 'b', name: 'file_write', input: {}, summary: 's', preview: 'p' },
    ])
    expect(req.approval.toolUseIds).toEqual(['a', 'b'])
    expect(mgr.pending()).toHaveLength(1)
    expect(mgr.resolve(['a'], 'approved')).toEqual(['a'])
    expect(await req.outcomes.get('a')).toEqual({ decision: 'approved', reason: null })
    expect(mgr.pending()[0].toolUseIds).toEqual(['b'])
    mgr.resolve(['b', 'zzz'], 'denied', 'no')
    expect(await req.outcomes.get('b')).toEqual({ decision: 'denied', reason: 'no' })
    expect(mgr.pending()).toHaveLength(0)
    expect(resolved).toEqual([
      [['a'], 'approved'],
      [['b'], 'denied'],
    ])
    const short = mgr.request('t2', [{ toolUseId: 'c', name: 'x', input: {}, summary: 's', preview: null }], 10)
    expect((await short.outcomes.get('c'))?.decision).toBe('expired')
    const cancelled = mgr.request('t3', [{ toolUseId: 'd', name: 'x', input: {}, summary: 's', preview: null }])
    mgr.cancelAll('bye')
    expect(await cancelled.outcomes.get('d')).toEqual({ decision: 'denied', reason: 'bye' })
  })
})

describe('prompt', () => {
  it('static system prompt is stable and mentions every binary and tool rule', () => {
    expect(STATIC_SYSTEM).toBe(STATIC_SYSTEM)
    expect(STATIC_SYSTEM).not.toMatch(/\d{4}-\d{2}-\d{2}T/)
    for (const b of ['ofgpu-k-epsilon', 'ofgpu-generate-mesh', 'ofgpu-vof', 'ofgpu-decompose']) expect(STATIC_SYSTEM).toContain(b)
    expect(STATIC_SYSTEM).toContain('kOmegaSST')
    expect(STATIC_SYSTEM).toContain('suggest_followups')
    expect(STATIC_SYSTEM).toContain('case_edit')
    expect(STATIC_SYSTEM).toContain('Korean')
    const sys = systemParam()
    expect(sys[0].cache_control).toEqual({ type: 'ephemeral' })
    const params = buildStreamParams('claude-opus-5', { system: sys, messages: [], tools: [], maxTokens: 64000, effort: 'high', signal: new AbortController().signal })
    expect(params).toMatchObject({ model: 'claude-opus-5', max_tokens: 64000, thinking: { type: 'adaptive', display: 'summarized' }, output_config: { effort: 'high' }, betas: ['server-side-fallback-2026-07-01'], fallbacks: 'default' })
    // Without this the whole conversation is re-processed uncached each round.
    expect(params.cache_control).toEqual({ type: 'ephemeral' })
  })

  // GUI-02: which program reads which case is said once, from the registry, in the prompt and in run_start.
  it('says which programs read a JSONC case and which need a directory, as the registry has it', () => {
    const names = (jsonc: boolean) => BINARIES.filter((b) => !b.pending && b.accepts.length > 0 && b.accepts.includes('jsonc') === jsonc).map((b) => b.name)
    const listed = (text: string, re: RegExp) => [...(re.exec(text)?.[1] ?? '').matchAll(/ofgpu-[a-z-]+/g)].map((m) => m[0]).sort()
    expect(names(true)).toEqual(expect.arrayContaining(['ofgpu-vof', 'ofgpu-ultrafast', 'ofgpu-par', 'ofgpu-decompose']))
    expect(listed(STATIC_SYSTEM, /- JSONC cases are read only by (.*?)\./)).toEqual(names(true).sort())
    expect(listed(STATIC_SYSTEM, /- An OpenFOAM case directory is needed by (.*?)\(/)).toEqual(names(false).sort())
    for (const n of names(true)) expect(runStart.description).toContain(n)
  })

  it('tells of the gas driver\'s models, GAMG\'s drivers, the vof block and the fast solver with its check', () => {
    expect(STATIC_SYSTEM).not.toMatch(/only ofgpu-compressible runs it, laminar only/)
    expect(STATIC_SYSTEM).toMatch(/SpalartAllmaras \(with initial nuTilda and nut\)/)
    expect(STATIC_SYSTEM).toMatch(/GAMG .*: ofgpu-buoyant p, ofgpu-vof p_rgh, ofgpu-lowmach p/)
    for (const w of ['InterfaceHeat', 'tankHistory.csv', 'ofgpu-ultrafast-verify', 'verify.md', 'vof.tank', 'marangoni', 'vof.fluid', 'vof.pressure', 'tank_fluid', 'normalHydrogen', 'writeNumbers']) expect(STATIC_SYSTEM).toContain(w)
    expect(STATIC_SYSTEM).toMatch(/and the optional species, chemistry, combustion, radiation, parcels, dust, vent and vof blocks/)
  })

  it('GUI-23: says that the data-centre program writes its room and how to look at it, and when a tank goes with -graph', () => {
    expect(STATIC_SYSTEM).toMatch(/ofgpu-datacentre writes the mesh and its last state.*Yv.*viewer_command load <stem>_jsonc/)
    expect(STATIC_SYSTEM).toMatch(/run_start ofgpu-vof, with the flag -graph when tank_read's accurateGraph is true/)
    expect(STATIC_SYSTEM).toMatch(/not with -graph \(ofgpu-vof takes the two together\)/)
    expect(tankRead.description).toContain('accurateGraph')
  })

  it('GUI-24: the accurate program closes a tank too; the check of such a tank is still one of the cells', () => {
    const said = STATIC_SYSTEM + tankSet.description + BINARIES.map((b) => b.purpose + b.flags.map((f) => f.description).join()).join()
    expect(said).not.toMatch(/It alone closes a tank|it alone reads vof\.tank \([^)]*\), a closed tank|runs none of these \(closed tank|ofgpu-vof has none of them/)
    expect(STATIC_SYSTEM).toMatch(/Both programs run a closed tank .*vof\.gasSpace.*vof\.buoyancy.*SPEC-LIT 20\.21/)
    expect(STATIC_SYSTEM).toMatch(/built before that is refused by run_start/)
    for (const w of [STATIC_SYSTEM, getBinary('ofgpu-ultrafast-verify')!.purpose, tankSet.description]) expect(w).toMatch(/closed (tank|with a pressure).*-fine|-fine.*closed (tank|with a pressure)/)
    expect(getBinary('ofgpu-vof')!.purpose).toMatch(/vof\.gasSpace.*vof\.buoyancy/)
    expect(getBinary('ofgpu-vof')!.flags.find((f) => f.name === '-graph')!.description).toMatch(/closed tank/)
  })

  it('volatile context lists runs in a parseable form and folds into the user turn', () => {
    const runs = fakeRuns()
    const text = buildVolatileContext({
      workspaceRoot: '/w',
      mode: 'demo',
      gpu: runs.gpu(),
      runs: [{ id: 'r_1', binary: 'ofgpu-k-epsilon', status: 'running', iter: 120, targetIter: 400, casePath: 'cases/plume.jsonc', written: [], error: null } as unknown as RunInfo],
      context: { activeFile: 'cases/plume.jsonc', activeRun: 'r_1', attachments: [], attachmentIds: [], selection: null },
      customTools: ['t1'],
      locale: 'ko',
      now: new Date('2026-09-07T00:00:00Z'),
    })
    expect(text).toContain('- run r_1 | ofgpu-k-epsilon | running | iter 120/400 | case cases/plume.jsonc')
    expect(text).toContain("User's active file: cases/plume.jsonc")
    expect(text).toContain('Local time: 2026-09-07T00:00:00.000Z')
    const folded = foldContextIntoUser([{ role: 'user', content: 'hi' }, { role: 'assistant', content: 'yo' }, { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'x', content: '{}' }] }], 'CTX')
    const last = folded[2]
    expect(Array.isArray(last.content) && last.content.length).toBe(2)
    expect(Array.isArray(last.content) && last.content[1].type === 'text' ? last.content[1].text : '').toBe('[context]\nCTX')
    expect(folded[0].content).toBe('hi')
  })

  it('tells the model which language to answer in, and that is the only thing the locale changes', () => {
    const facts = { workspaceRoot: '/w', mode: 'demo' as const, gpu: fakeRuns().gpu(), runs: [], context: null, customTools: [], now: new Date('2026-09-11T00:00:00Z') }
    const ko = buildVolatileContext({ ...facts, locale: 'ko' })
    const en = buildVolatileContext({ ...facts, locale: 'en' })
    expect(ko).toContain('Reply to the operator in Korean, keeping code, paths, flags and field names exactly as written.')
    expect(en).toContain('Reply to the operator in English, keeping code, paths, flags and field names exactly as written.')
    expect(en.replace('in English', 'in Korean')).toBe(ko)
    // in the volatile half, so a mid-session switch lands on the next turn without touching the cached static prompt
    expect(systemParam()[0].text).not.toContain('Reply to the operator')
    expect(ko).not.toContain('UI language:')
  })

  it('lists the five NEWEST finished runs, in the order RunManager.list() hands them over', () => {
    // list() is newest-first; taking the tail handed the model r_1..r_5 out of a store of
    // eighty and it told the user the run history had been lost.
    const finished = (n: number): RunInfo =>
      ({ id: `r_${n}`, binary: 'ofgpu-k-epsilon', status: 'done', iter: 2000, targetIter: 2000, casePath: 'cases/plume.jsonc', written: [], error: null }) as unknown as RunInfo
    const text = buildVolatileContext({
      workspaceRoot: '/w',
      mode: 'demo',
      gpu: fakeRuns().gpu(),
      runs: [88, 87, 86, 85, 84, 83, 2, 1].map(finished), // newest first, as list() returns them
      context: null,
      customTools: [],
      locale: 'en',
      now: new Date('2026-09-11T00:00:00Z'),
    })
    for (const id of ['r_88', 'r_87', 'r_86', 'r_85', 'r_84']) expect(text).toContain(`- run ${id} |`)
    for (const id of ['r_83', 'r_2', 'r_1']) expect(text).not.toContain(`- run ${id} |`)
  })
})

describe('quick actions', () => {
  it('builds the messages, attaching the log tail for explain', async () => {
    const runs = fakeRuns({ endStatus: 'failed' })
    await runs.start({ binary: 'ofgpu-k-epsilon', casePath: 'cases/plume.jsonc', args: [], positionals: [], label: null, sessionId: null })
    await until(() => runs.get('r_1')?.status === 'failed')
    const base = { casePath: null, runId: null, activeFile: null, locale: 'en' as const, runs }
    expect(buildQuickMessage({ ...base, action: 'mesh', casePath: 'cases/channel' }).text).toContain('Generate a mesh for cases/channel')
    expect(buildQuickMessage({ ...base, action: 'run', activeFile: 'cases/plume.jsonc' }).text).toContain('Run the appropriate solver for cases/plume.jsonc')
    const explain = buildQuickMessage({ ...base, action: 'explain' })
    expect(explain.text).toContain('Explain the error in run r_1')
    expect(explain.text).toContain('Problems:')
    expect(explain.text).toContain('kOmegaSST')
    expect(explain.text).toContain('```')
    expect(buildQuickMessage({ ...base, action: 'postprocess', casePath: 'cases/plume.jsonc' }).text).toContain('cases/plume_jsonc')
    expect(buildQuickMessage({ ...base, action: 'validate' }).text).toContain('ofgpu-validate')
    expect(buildQuickMessage({ ...base, action: 'export' }).text).toContain('field_stats')
    expect(buildQuickMessage({ ...base, action: 'create_tool', locale: 'ko' }).text).toContain('custom_tool_create')
    expect(buildQuickMessage({ ...base, action: 'run', locale: 'ko' }).text).toContain('솔버')
  })
})

describe('mock script', () => {
  it('detects scenarios in both languages and reads facts from tool results', () => {
    expect(detectScenario('메쉬 만들어줘')).toBe('mesh')
    expect(detectScenario('Run the solver')).toBe('run')
    expect(detectScenario('3D 뷰어로 보여줘')).toBe('viewer')
    expect(detectScenario('explain the error')).toBe('explain')
    expect(detectScenario('endTime 바꿔줘')).toBe('edit')
    expect(detectScenario('error-test')).toBe('error')
    expect(detectScenario('what is this')).toBe('default')
    const facts = extractFacts([
      { role: 'user', content: 'run it' },
      { role: 'assistant', content: [{ type: 'tool_use', id: 't1', name: 'run_start', input: { binary: 'x' } }] },
      { role: 'user', content: [{ type: 'tool_result', tool_use_id: 't1', content: JSON.stringify({ runId: 'r_9', written: ['cases/plume_jsonc/1'] }) }] },
      { role: 'system', content: '- run r_2 | x | done | iter 1' },
    ])
    expect(facts.lastRunId).toBe('r_9')
    expect(facts.lastWrittenDir).toBe('cases/plume_jsonc/1')
    expect(facts.lastResult?.name).toBe('run_start')
    expect(facts.results).toHaveLength(1)
    expect(facts.korean).toBe(false)
    expect(TOOL_NAMES).toContain('suggest_followups')
  })

  it('detects the ontology scenario and still reads the typed text past an image block', () => {
    expect(detectScenario('register cases/x.png in the ontology')).toBe('ontology')
    expect(detectScenario('온톨로지에서 첨부를 조회해줘')).toBe('ontology')
    // the ontology arm sits first of the natural ones: this prompt also matches run
    expect(detectScenario('run the case')).toBe('run')
    const messages: BetaMessageParam[] = [
      {
        role: 'user',
        content: [
          { type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'iVBORw0KGgo=' } },
          { type: 'text', text: 'what does the ontology know about the attachments on this case' },
        ],
      },
    ]
    // humanTextOf reads the FIRST text block, so the image riding ahead of the typed
    // text must not detune the script: the answer is still the Attachment query
    const plan = planResponse(messages, { errorThrown: false })
    expect(plan.stopReason).toBe('tool_use')
    const call = plan.blocks.find((b) => b.type === 'tool_use') as { name: string; input: Record<string, unknown> } | undefined
    expect(call?.name).toBe('ontology_query')
    expect((call?.input as { objectType?: string }).objectType).toBe('Attachment')
  })

  it('drives the split viewport with three gui_control calls, one per turn', () => {
    expect(detectScenario('split-test: put the two results side by side')).toBe('split')
    const ask: BetaMessageParam = { role: 'user', content: 'split-test: put the two results side by side' }
    const answered = (id: string, input: Record<string, unknown>): BetaMessageParam[] => [
      { role: 'assistant', content: [{ type: 'tool_use', id, name: 'gui_control', input }] },
      { role: 'user', content: [{ type: 'tool_result', tool_use_id: id, content: '{"ok":true}' }] },
    ]
    const callOf = (messages: BetaMessageParam[]) =>
      planResponse(messages, { errorThrown: false }).blocks.find((b) => b.type === 'tool_use') as { name: string; input: Record<string, unknown> } | undefined
    const first = callOf([ask])
    expect(first?.name).toBe('gui_control')
    expect(first?.input.type).toBe('split_view')
    expect(first?.input.on).toBe(true)
    const soFar = [ask, ...answered('g1', first!.input)]
    const second = callOf(soFar)
    expect(second?.input.type).toBe('open_result_in_view')
    expect(second?.input.view).toBe('B')
    expect(second?.input.path).toBe('demo://channel2d')
    const third = callOf([...soFar, ...answered('g2', second!.input)])
    expect(third?.input.type).toBe('link_cameras')
    expect(third?.input.on).toBe(true)
    const end = planResponse([...soFar, ...answered('g2', second!.input), ...answered('g3', third!.input)], { errorThrown: false })
    expect(end.stopReason).toBe('end_turn')
    expect(end.blocks.find((b) => b.type === 'tool_use')).toBeUndefined()
  })
})
