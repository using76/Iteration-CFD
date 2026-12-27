// The tool registry: the fixed, ordered tool array the model sees (order
// matters for prompt caching), the JSON-schema sanitiser, and runTool(),
// which validates the input with zod, applies the timeout and caps the
// result size before the loop turns it into a tool_result block.
import fsp from 'node:fs/promises'
import path from 'node:path'
import type { BetaImageBlockParam, BetaTextBlockParam, BetaTool, BetaToolResultBlockParam } from '@anthropic-ai/sdk/resources/beta/messages/messages'
import { TOOL_NAMES } from '@cfd/shared'
import { z } from 'zod'
import { toWorkspaceRel } from '../workspace/paths.js'
import { autonomyAttempts } from './autonomy.js'
import { autonomyProposeEdit } from './autonomyEdit.js'
import { caseCreate, caseEdit, caseRead, caseValidate } from './case.js'
import { cadBuild, cadEvaluate, cadStudyStatus } from './cadLoop.js'
import { cadProposeEdit } from './cadEdit.js'
import { cadRequirementsApply, cadRequirementsPropose, cadTemplateList } from './cadReqs.js'
import { cadTemplateFreeze, cadTemplatePropose } from './cadTemplate.js'
import { errorMessage, fail, type ToolContext, type ToolDef, type ToolResult } from './context.js'
import { customToolCreate, customToolRun } from './custom.js'
import { forgive } from './forgive.js'
import { fileList, fileRead, fileSearch, fileWrite } from './files.js'
import { geometryEdit, geometryImportStep, meshRegions, regionsCheck } from './geomTool.js'
import { geometryInfo, geometryOpen, geometrySave } from './geometry.js'
import { gpuInfo } from './gpu.js'
import { guiControl, guiState } from './gui.js'
import { meshGenerate } from './mesh.js'
import { ontologyAct, ontologyApply, ontologyQuery } from './ontology.js'
import { fieldStats, residualsGet, resultsDiscover } from './results.js'
import { runLog, runStart, runStatus, runStop, runWait } from './run.js'
import { lineSampleTool } from './sample.js'
import { shellExec } from './shell.js'
import { specLookup } from './spec.js'
import { suggestFollowups } from './suggest.js'
import { monitorReadTool, monitorSetTool } from './monitor.js'
import { tankFluidTool, tankRead, tankResultsTool, tankMixingTool, tankSet, tankStillTool } from './tank.js'
import { plotResiduals, viewerCommand } from './viewer.js'

export type { ToolContext, ToolDef, ToolResult } from './context.js'

export const TOOL_TIMEOUT_MS = 120_000
export const RESULT_CAP_BYTES = 32 * 1024
export const PREVIEW_CAP = 4 * 1024

export const TOOLS: ToolDef[] = [
  caseRead,
  caseValidate,
  caseCreate,
  caseEdit,
  meshGenerate,
  runStart,
  runWait,
  runStatus,
  runLog,
  runStop,
  resultsDiscover,
  fieldStats,
  lineSampleTool,
  geometryOpen,
  geometryInfo,
  geometrySave,
  geometryImportStep,
  geometryEdit,
  meshRegions,
  regionsCheck,
  autonomyAttempts,
  autonomyProposeEdit,
  residualsGet,
  viewerCommand,
  plotResiduals,
  guiControl,
  guiState,
  fileRead,
  fileList,
  fileSearch,
  fileWrite,
  specLookup,
  gpuInfo,
  customToolCreate,
  customToolRun,
  shellExec,
  suggestFollowups,
  ontologyQuery,
  ontologyAct,
  ontologyApply,
  cadTemplateList,
  cadRequirementsPropose,
  cadRequirementsApply,
  cadBuild,
  cadEvaluate,
  cadStudyStatus,
  cadProposeEdit,
  cadTemplatePropose,
  cadTemplateFreeze,
  tankRead,
  tankSet,
  tankResultsTool,
  tankStillTool,
  tankMixingTool,
  tankFluidTool,
  monitorSetTool,
  monitorReadTool,
]

const byName = new Map<string, ToolDef>(TOOLS.map((t) => [t.name, t]))

for (const name of TOOL_NAMES) if (!byName.has(name)) throw new Error(`tools/index.ts: no implementation for ${name}`)

export function getTool(name: string): ToolDef | undefined {
  return byName.get(name)
}

// ---------------------------------------------------------------------------
// JSON schema
// ---------------------------------------------------------------------------

const SAFE = Number.MAX_SAFE_INTEGER

type Node = Record<string, unknown>

const isObjectBranch = (b: unknown): b is Node => typeof b === 'object' && b !== null && (b as Node).type === 'object' && !!(b as Node).properties

const stringChoices = (spec: Node): string[] | null => {
  if (typeof spec.const === 'string') return [spec.const]
  if (Array.isArray(spec.enum) && spec.enum.every((v) => typeof v === 'string')) return spec.enum as string[]
  return null
}

/** Two branches say the same thing when only their prose differs. */
const shapeKey = (spec: Node): string => JSON.stringify({ ...spec, description: undefined })

/** One property seen in several branches: the same spec, one string enum, or an `anyOf` of what differs. */
function mergeSpecs(specs: Node[]): Node {
  const distinct = new Map<string, Node>()
  for (const s of specs) if (!distinct.has(shapeKey(s))) distinct.set(shapeKey(s), s)
  if (distinct.size === 1) return specs.find((s) => typeof s.description === 'string') ?? specs[0]
  const choices = specs.map(stringChoices)
  if (choices.every((c) => c !== null)) {
    const description = specs.find((s) => typeof s.description === 'string')?.description
    return { type: 'string', enum: [...new Set(choices.flat() as string[])], ...(description ? { description } : {}) }
  }
  return { anyOf: [...distinct.values()] }
}

/** `select_tab (tab), show_field (field), fit_view` - what each branch wants beyond the discriminator. */
function branchHint(branches: Node[], key: string): string {
  return branches
    .map((b) => {
      const name = ((b.properties as Node)[key] as Node).const as string
      const extra = (Array.isArray(b.required) ? (b.required as string[]) : []).filter((r) => r !== key)
      return extra.length ? `${name} (${extra.join(', ')})` : name
    })
    .join(', ')
}

/**
 * A discriminated union reaches us as a bare `oneOf`: no `type`, no `properties`.
 * Weaker models answer that shape with `{}` and every call dies in validation, so
 * give the root an object envelope - the union of the branches' properties, the
 * discriminator as one enum naming what each variant needs - and keep the branches
 * underneath, which still decide what is actually valid.
 */
function envelopeUnion(root: Node): Node {
  const key = Array.isArray(root.oneOf) ? 'oneOf' : Array.isArray(root.anyOf) ? 'anyOf' : null
  if (!key || root.type !== undefined || root.properties !== undefined) return root
  const branches = root[key] as unknown[]
  if (!branches.length || !branches.every(isObjectBranch)) return root
  const objects = branches as Node[]

  const specs = new Map<string, Node[]>()
  for (const b of objects) {
    for (const [name, spec] of Object.entries(b.properties as Node)) {
      const list = specs.get(name) ?? []
      list.push(spec as Node)
      specs.set(name, list)
    }
  }
  const properties: Node = {}
  for (const [name, list] of specs) properties[name] = mergeSpecs(list)

  const required = (Array.isArray(objects[0].required) ? (objects[0].required as string[]) : []).filter((name) =>
    objects.every((b) => Array.isArray(b.required) && (b.required as string[]).includes(name)),
  )
  // The discriminator: required everywhere and a literal in every branch.
  const discriminator = required.find((name) => objects.every((b) => typeof ((b.properties as Node)[name] as Node)?.const === 'string'))
  if (discriminator) properties[discriminator] = { ...(properties[discriminator] as Node), description: branchHint(objects, discriminator) }

  return { type: 'object', properties, ...(required.length ? { required } : {}), additionalProperties: false, [key]: branches }
}

/** Strip `$schema` and the ±MAX_SAFE_INTEGER bounds zod adds to integers; keep every object closed (additionalProperties:false); give a bare union an object root. */
export function sanitizeSchema(schema: unknown): Record<string, unknown> {
  const walk = (node: unknown): unknown => {
    if (Array.isArray(node)) return node.map(walk)
    if (typeof node !== 'object' || node === null) return node
    const src = node as Record<string, unknown>
    const out: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(src)) {
      if (k === '$schema') continue
      if ((k === 'minimum' && v === -SAFE) || (k === 'maximum' && v === SAFE)) continue
      out[k] = walk(v)
    }
    if (out.type === 'object' && out.properties && out.additionalProperties === undefined) out.additionalProperties = false
    return out
  }
  const out = walk(schema)
  return (typeof out === 'object' && out !== null ? envelopeUnion(out as Node) : out) as Record<string, unknown>
}

let definitions: BetaTool[] | null = null

export function toolDefinitions(): BetaTool[] {
  if (!definitions) {
    definitions = TOOLS.map((t) => ({
      name: t.name,
      description: t.description,
      input_schema: sanitizeSchema(z.toJSONSchema(t.schema, { io: 'input' })) as BetaTool['input_schema'],
    }))
  }
  return definitions
}

/**
 * A tool input as the model meant it: the literal "null" / "undefined" / ""
 * a weaker model sends for a field it wanted to leave out are resolved
 * against the tool's own schema (see forgive.ts) before zod judges the call.
 * An unknown tool's input passes through untouched.
 */
export function forgiveToolInput(name: string, input: unknown): unknown {
  const def = toolDefinitions().find((d) => d.name === name)
  return def ? forgive(input, def.input_schema) : input
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

function withTimeout<T>(p: Promise<T>, ms: number, signal: AbortSignal, what: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`${what} timed out after ${Math.round(ms / 1000)} s`)), ms)
    const onAbort = () => {
      clearTimeout(timer)
      reject(new Error('cancelled by user'))
    }
    if (signal.aborted) onAbort()
    else signal.addEventListener('abort', onAbort, { once: true })
    p.then(
      (v) => {
        clearTimeout(timer)
        signal.removeEventListener('abort', onAbort)
        resolve(v)
      },
      (err) => {
        clearTimeout(timer)
        signal.removeEventListener('abort', onAbort)
        reject(err)
      },
    )
  })
}

function issues(err: z.ZodError): string {
  return err.issues.map((i) => `${i.path.length ? i.path.join('.') : '(root)'}: ${i.message}`).join('; ')
}

/**
 * How long this tool may block: its own timeoutMs if it names one, the
 * configured long-tool budget if it is a `kind: 'long'` tool (meshing), and
 * otherwise the default two minutes.
 */
export function toolTimeoutMs(tool: ToolDef, ctx: Pick<ToolContext, 'config'>): number {
  if (tool.timeoutMs !== undefined) return tool.timeoutMs
  if (tool.kind === 'long') return ctx.config.longToolTimeoutMs
  return TOOL_TIMEOUT_MS
}

export async function runTool(name: string, input: unknown, ctx: ToolContext): Promise<ToolResult> {
  const tool = byName.get(name)
  if (!tool) return fail('UNKNOWN_TOOL', `no tool named ${name}`)
  const forgiven = forgiveToolInput(name, input)
  const refused = tool.refuse?.(forgiven, ctx) ?? null
  if (refused) return refused
  const parsed = tool.schema.safeParse(forgiven)
  if (!parsed.success) return fail('INVALID_INPUT', `invalid input for ${name}: ${issues(parsed.error)}`)
  if (ctx.signal.aborted) return fail('CANCELLED', 'cancelled by user')
  try {
    const result = await withTimeout(tool.run(parsed.data, ctx), toolTimeoutMs(tool, ctx), ctx.signal, name)
    return await capResult(result, ctx)
  } catch (err) {
    const message = errorMessage(err)
    return fail(ctx.signal.aborted ? 'CANCELLED' : /timed out/.test(message) ? 'TIMEOUT' : 'TOOL_ERROR', message)
  }
}

export function stringifyData(data: unknown): string {
  try {
    return JSON.stringify(data) ?? 'null'
  } catch (err) {
    return JSON.stringify({ error: { code: 'UNSERIALISABLE', message: errorMessage(err) } })
  }
}

async function capResult(result: ToolResult, ctx: ToolContext): Promise<ToolResult> {
  const text = stringifyData(result.data)
  if (Buffer.byteLength(text, 'utf8') <= RESULT_CAP_BYTES) return result
  let moreAt: string | null = null
  try {
    const dir = path.join(ctx.config.cacheDir, 'tool-results')
    await fsp.mkdir(dir, { recursive: true })
    const file = path.join(dir, `${ctx.toolUseId.replace(/[^\w.-]/g, '_')}.json`)
    await fsp.writeFile(file, text, 'utf8')
    const rel = toWorkspaceRel(ctx.workspaceRoot, file)
    moreAt = rel.startsWith('..') ? file : rel
  } catch {
    moreAt = null
  }
  const wrap = (preview: string) => ({ truncated: true, bytes: Buffer.byteLength(text, 'utf8'), moreAt, preview })
  let preview = text.slice(0, RESULT_CAP_BYTES - 512)
  while (preview.length && Buffer.byteLength(JSON.stringify(wrap(preview)), 'utf8') > RESULT_CAP_BYTES) preview = preview.slice(0, Math.floor(preview.length * 0.9))
  return { ...result, data: wrap(preview) }
}

// ---------------------------------------------------------------------------
// tool_result assembly
// ---------------------------------------------------------------------------

export interface ToolResultBlockParts {
  block: BetaToolResultBlockParam
  preview: string
}

export function toolResultBlock(toolUseId: string, result: ToolResult): ToolResultBlockParts {
  const text = stringifyData(result.data)
  const preview = text.length > PREVIEW_CAP ? `${text.slice(0, PREVIEW_CAP)}…` : text
  if (result.images?.length) {
    const content: Array<BetaImageBlockParam | BetaTextBlockParam> = [
      ...result.images.map((img): BetaImageBlockParam => ({ type: 'image', source: { type: 'base64', media_type: img.mime, data: img.base64 } })),
      { type: 'text', text },
    ]
    return { block: { type: 'tool_result', tool_use_id: toolUseId, content, is_error: !result.ok }, preview }
  }
  return { block: { type: 'tool_result', tool_use_id: toolUseId, content: text, is_error: !result.ok }, preview }
}
