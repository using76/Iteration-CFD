// Request assembly around the static system prompt: the cacheable system
// param, the volatile context (appended after the user turn as a
// role:"system" message, or folded into the user turn when the API rejects
// that role), and the run-notice user message.
import type { BetaMessageParam, BetaTextBlockParam } from '@anthropic-ai/sdk/resources/beta/messages/messages'
import type { GpuState, RunInfo, UserContext } from '@cfd/shared'
import { runEndingWords } from '@cfd/shared'
import { STATIC_SYSTEM } from '../prompts/system.js'

export const CONTEXT_PREFIX = '[context]'
export const RUN_NOTICE_PREFIX = '[run notice]'
export const BUDGET_EXHAUSTED_TEXT = 'Tool budget exhausted: summarise what you did and what remains, without calling tools.'

// Appended to the static system prompt here rather than in prompts/system.ts
// so the registry-generated prompt stays about the solver; both halves are
// constant, so the cache_control breakpoint keeps hitting.
export const GUI_CONTROL_PARAGRAPH = `You can also steer the operator's screen directly with gui_control: select_tab, show_field, select_step (a project tree node by id or label: geometry, mesh, physics, boundaries, solver, run, results, or a child such as boundaries/<patch>; it fills Properties and opens that panel, the Boundaries nodes also the Boundary editor; NO_STEP lists the ids), open_panel (AI Assistant, Properties, Inspector, Post), set_tool (select, move, pan, box, probe), set_projection, fit_view, show_overlay (axes, colorbars), set_centerline {quantity, component, p0, p1, path, time} (a centreline chart of a field or Temperature/Velocity/Pressure along the longest axis through the domain centre, or along p0..p1, of the result on screen or path; the result carries the 121 samples; NO_RESULT with nothing on screen), run (start/stop) and notify (a toast on their screen).
The workspace commands, one line each:
- open_case {path}: open a case in the studio; save_case {force}: save it (the screen reports dirty when there are unsaved edits, and refuses a case whose validation found errors unless force is set).
- validate_case {path}: check the case and publish the findings to the Problems list without writing; new_case {template, name, dir}: create one from "empty" or a mesh preset and open it.
- set_run_setting {binary, flag, value, precision} edits this session's run draft on the server (binary first, then flags; value null removes a flag; precision double (default) or single runs the f32 build); start_run starts that draft on the case the screen has open and asks the operator exactly like run_start; stop_run {runId} stops a run (null = the run on screen) and asks like run_stop.
- follow_run {runId}: follow a run from the Runs tab, so the log, the charts and the status bar are about that run.
- open_mesh_dialog {mode, preset, cells, outputDir, config, check, dryRun, layoutDir}: edit this session's mesh draft (kept on the server and shown in gui_state meshDraft; a field you leave out keeps its value, and null clears outputDir, config, layoutDir or check) and show it in the mesh dialog - cells is one number or [nx, ny, nz] (a 2-D preset is one cell deep and refuses one number with CELLS_2D), config opens the automesher half, and mode regions with layoutDir meshes a STEP config into fluid + solid region meshes; start_mesh: run the draft through mesh_generate (mesh_regions for the regions form) with that tool's approval and follow the run (NO_MESH_DRAFT without a draft).
- open_mesh_view {representation, patches}: open a mesh in the viewer, drawn surface + edges unless representation says otherwise - the mesh dialog draft's output (outputDir, the -check case, or the regions layoutDir), else the open case's own mesh (NO_MESH when there is neither).
- show_chart {chart, runId}: open a chart panel (residuals | metrics | surface); open_result {path, timeIndex, region}: load a result (or one region of a multi-region case) into the viewer.
- show_metric {metric, slot, mode}: pick what the metrics card draws - a metric this run reported, on the left (slot 1) or right (slot 2) axis, or mode "sweeps" for the linear-solver sweep counts.
- set_log_filter {text, streams, follow}: narrow the Log tab to lines containing text, to the stdout/stderr/system chips given, and follow the tail or stop following.
- set_post {colormap, range, component, representation, opacity, patches, log}: change how the result is rendered.
- post_field {field, component, colormap, range, log} / post_representation {mode, opacity, patches}: the Post panel's two halves, one field or one surface setting at a time.
- post_time {index}: step the open result through its time directories; post_screenshot: save the view as a PNG with its legend.
- post_warp {field, scale}: deform the drawn surface by a point displacement field (scale 1 = true deformed shape; field null or scale 0 removes it).
- add_layer {kind, args} / remove_layer {id}: add or remove a viewer layer (slice, plane, isoSurface, streamlines, glyphs).
- set_camera {preset}: snap the view (iso, +x, -x, +y, -y, +z, -z, fit); probe {x, y}: read the value under a screen point.
- open_tab {kind, label, path} (kind tank with a case's path: the tank form, its runs and plots) / close_tab {id}: arrange the workspace tabs; set_locale {locale}: switch the UI language (ko | en).
- open_boundary_editor: open the Boundary editor on the open case (each patch's type and per-field conditions; the operator's edits there are set_patch commands; NO_CASE when no case is open); set_patch {patch, kind, field, value, bc, fields, reset}: give a patch one of the editor's types (velocity-inlet, pressure-outlet, no-slip-wall, fixed-temperature-wall, heat-flux-wall, slip-wall, symmetry, empty, and wedge on a wedge mesh's ymin/ymax), or write one field's condition (field + value for fixedValue, or bc for the full condition), or several in one edit (fields: {U: {value: [1, 0, 0]}, T: {value: 300}}, instead of field; a velocity-inlet on a case that solves T needs both), or reset it to the solver's default (its own rule removed); the edit is written to the open case through case_edit and asks for approval like case_edit; an unknown patch is refused NO_PATCH with the list, a preset or condition the field does not take, or a field the case does not solve in fields, PATCH_FIELD, a preset the mesh does not allow PATCH_KIND.
- open_session {sessionId}: reopen an earlier conversation; set_setting {autoApprove, effort, notifyOnRunEnd, locale}: change the session's settings, only the fields given; run_custom_tool {name, input}: run a registered custom tool from the list, exactly as custom_tool_run (its approval, refusals and result).
- split_view {on}: show or close a second viewport half; focus_view {view}: make A or B the half the panels act on; open_result_in_view {view, path, timeIndex}: load a result into one half; link_cameras {on}: mirror the leader's camera into the other half; compare_run {runId}: overlay a second run on the residual chart (null removes it).
- geometry_open {path} / geometry_import_step {path}: open a surface (or a STEP, one part per solid) in the Geometry tab — these gui_control forms put it ON SCREEN; the server tools of the same names only read it for you; geometry_part {name, action, newName}: show, hide, keep_only, drop, select or rename a part; geometry_transform {op, value, pivot}: translate (metres), rotate (degrees), scale, mirror, undo, redo, reset — the view shows it live, nothing is written; geometry_boolean {op, a, b}: fuse, cut or common of two parts of an STL or a STEP (closed parts; the result opens as a new tab); geometry_save {path, binary, keepVisibleOnly, overwrite}: write the edited surface. gui_state's geometry section says what is open, its parts and whether it is closed.
Call gui_state to read what the screen currently shows — before assuming what the user is looking at, and after changing it. When the operator asks to see something, do it with gui_control (viewer_command for the 3D scene) instead of describing how, then say in one short sentence what you changed on their screen.`

export function systemParam(): BetaTextBlockParam[] {
  return [{ type: 'text', text: `${STATIC_SYSTEM}\n\n${GUI_CONTROL_PARAGRAPH}`, cache_control: { type: 'ephemeral' } }]
}

export interface VolatileFacts {
  workspaceRoot: string
  mode: 'real' | 'demo'
  gpu: GpuState
  runs: RunInfo[]
  context: UserContext | null
  customTools: string[]
  locale: 'ko' | 'en'
  now: Date
}

function runLine(r: RunInfo): string {
  const progress = r.targetIter ? `iter ${r.iter}/${r.targetIter}` : `iter ${r.iter}`
  const tail = [r.casePath ? `case ${r.casePath}` : null, r.written.length ? `written ${r.written[r.written.length - 1]}` : null, r.error ? `error ${r.error.slice(0, 120)}` : null].filter(Boolean).join(' | ')
  return `- run ${r.id} | ${r.binary} | ${r.status} | ${progress}${tail ? ` | ${tail}` : ''}`
}

/**
 * The one sentence that makes the model answer in the operator's language. It
 * sits in the volatile context, not the cached static prompt, so the session's
 * locale setting is read every turn and a switch mid-conversation lands on the
 * next reply; code, paths, flags and field names stay as written either way.
 */
export function languageInstruction(locale: 'ko' | 'en'): string {
  return `Reply to the operator in ${locale === 'ko' ? 'Korean' : 'English'}, keeping code, paths, flags and field names exactly as written.`
}

export function buildVolatileContext(f: VolatileFacts): string {
  const gpu = f.gpu.name ? `${f.gpu.state} (${f.gpu.name}${f.gpu.memUsedMB !== null && f.gpu.memTotalMB !== null ? `, ${f.gpu.memUsedMB}/${f.gpu.memTotalMB} MB` : ''})` : f.gpu.state
  const active = f.runs.filter((r) => r.status === 'running' || r.status === 'queued')
  // RunManager.list() is newest-first, so the five most recent finished runs are the
  // *head* of the filtered list. Taking the tail handed the model the five oldest runs
  // in the store and it read that as "the run history was lost".
  const recent = f.runs.filter((r) => r.status !== 'running' && r.status !== 'queued').slice(0, 5)
  const lines = [
    `Workspace root: ${f.workspaceRoot}`,
    `Mode: ${f.mode}${f.mode === 'demo' ? ' (mock solver and mock results; no GPU)' : ''}`,
    `GPU: ${gpu}`,
    `Active runs:${active.length ? '' : ' none'}`,
    ...active.map(runLine),
  ]
  if (recent.length) lines.push('Recent runs:', ...recent.map(runLine))
  if (f.context?.activeFile) lines.push(`User's active file: ${f.context.activeFile}`)
  if (f.context?.activeRun) lines.push(`User's selected run: ${f.context.activeRun}`)
  if (f.context?.activeStep) lines.push(`User's active step: ${f.context.activeStep}`)
  if (f.context?.activeTab) lines.push(`User's active tab: ${f.context.activeTab}`)
  lines.push(`Custom tools: ${f.customTools.length ? f.customTools.join(', ') : 'none'}`)
  lines.push(languageInstruction(f.locale))
  lines.push(`Local time: ${f.now.toISOString()}`)
  return lines.join('\n')
}

export function volatileSystemMessage(text: string): BetaMessageParam {
  return { role: 'system', content: text }
}

/** Same context as a text block appended to the last user turn (fallback when role:"system" is rejected). */
export function foldContextIntoUser(messages: BetaMessageParam[], text: string): BetaMessageParam[] {
  const out = messages.map((m) => ({ ...m }))
  for (let i = out.length - 1; i >= 0; i--) {
    if (out[i].role !== 'user') continue
    const m = out[i]
    const block: BetaTextBlockParam = { type: 'text', text: `${CONTEXT_PREFIX}\n${text}` }
    m.content = typeof m.content === 'string' ? [{ type: 'text', text: m.content }, block] : [...m.content, block]
    return out
  }
  return [...out, { role: 'user', content: [{ type: 'text', text: `${CONTEXT_PREFIX}\n${text}` }] }]
}

/** The screen-facing text of the notice: no prefix, no words in the operator's mouth. */
export function runNoticeText(run: RunInfo, locale: 'ko' | 'en'): string {
  const written = run.written.length ? run.written[run.written.length - 1] : null
  const error = runEndingWords(run.error)?.[locale] ?? run.error
  if (locale === 'ko') {
    const status = { done: '완료', failed: '실패', killed: '중단', diverged: '발산', running: '실행 중', queued: '대기' }[run.status]
    return `실행 ${run.id} (${run.binary}${run.casePath ? `, ${run.casePath}` : ''})이(가) ${run.iter}회 반복 후 ${status} 상태로 끝났습니다.${written ? ` 결과: ${written}.` : ''}${error ? ` 오류: ${error}` : ''} 결과를 짧게 요약하고 다음 단계를 제안해 주세요.`
  }
  return `run ${run.id} (${run.binary}${run.casePath ? `, ${run.casePath}` : ''}) ended with status ${run.status} after ${run.iter} iterations.${written ? ` Results: ${written}.` : ''}${error ? ` Error: ${error}` : ''} Summarise the outcome briefly and suggest the next step.`
}

/** What the model receives: the same notice as a marked user turn, so it knows the words are the system's, not the operator's. */
export function runNoticeUserText(run: RunInfo, locale: 'ko' | 'en'): string {
  return `${RUN_NOTICE_PREFIX} ${runNoticeText(run, locale)}`
}
