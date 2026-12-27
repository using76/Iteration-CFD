// Keeps shared/registry.ts in step with the Rust sources: Cargo [[bin]]
// names/paths, the flag set of every `fn usage()` binary, the `const USAGE`
// text of the others, and the model names.
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { BC_CATALOGUE, BINARIES, BINARY_NAMES, checkArgValue, getBinary, getModel, MESH_KINDS, MESH_PRESETS, MODELS, PICK_LISTS, PIPELINES, TANK_CRYOGENS, toolPolicy, type BinarySpec } from '@cfd/shared'
import { REPO_ROOT } from '../runs/test-helpers.js'

/** OFGPU_RUST_DIR judges the registry against the sources of another checkout. */
const RUST = process.env.OFGPU_RUST_DIR ? path.resolve(process.env.OFGPU_RUST_DIR) : path.join(REPO_ROOT, 'rust')
const read = (p: string) => fs.readFileSync(p, 'utf8')
/** The source file of a registry entry, in the package folder it names (rust/ unless it says otherwise). */
const sourceOf = (b: BinarySpec) => path.join(b.root ? path.join(REPO_ROOT, b.root) : RUST, b.source)

function cargoBins(): Array<{ name: string; path: string }> {
  const text = read(path.join(RUST, 'Cargo.toml'))
  const out: Array<{ name: string; path: string }> = []
  for (const m of text.matchAll(/\[\[bin\]\]\s*\nname = "([^"]+)"\s*\npath = "([^"]+)"/g)) out.push({ name: m[1], path: m[2] })
  return out
}

/** The concatenated string literal of `fn usage()` with Rust's `\`-newline continuations and `{}` expanded.
 *  Three shapes, tried in order: `eprintln!("<literal>")`; `eprintln!("{}", usage_text())`, whose
 *  literal is the first one in `fn usage_text()`'s `format!`; and `fn usage() -> String { "<literal>" }`. */
function usageText(source: string): string {
  const expand = (lit: string): string =>
    lit
      .replace(/\\\r?\n\s*/g, '')
      .replace(/\\n/g, '\n')
      .replace(/\{\}/g, '\n  -permissive     downgrade unsupported-setting errors to warnings')
  const LIT = '"((?:[^"\\\\]|\\\\[\\s\\S])*)"'
  const direct = source.match(new RegExp(`fn usage\\(\\)\\s*\\{\\s*eprintln!\\(\\s*${LIT}`))
  if (direct && direct[1] !== '{}') return expand(direct[1])
  const text = source.match(/fn usage\(\)\s*\{\s*eprintln!\(\s*"\{\}",\s*usage_text\(\)\)/)
  if (text) {
    const t = source.match(new RegExp(`fn usage_text\\(\\)\\s*->\\s*String\\s*\\{[\\s\\S]*?format!\\(\\s*${LIT}`))
    if (!t) throw new Error('no fn usage() literal')
    return expand(t[1])
  }
  const ret = source.match(new RegExp(`fn usage\\(\\)\\s*->\\s*String\\s*\\{\\s*${LIT}`))
  if (ret) return expand(ret[1])
  throw new Error('no fn usage() literal')
}

function constUsage(source: string): string {
  const m = source.match(/const USAGE: &str = "((?:[^"\\]|\\[\s\S])*)"/)
  if (!m) throw new Error('no const USAGE')
  return m[1].replace(/\\\r?\n\s*/g, '')
}

const flagTokens = (text: string) => new Set([...text.matchAll(/(?<=[\s[])(-[A-Za-z][A-Za-z0-9]*)(?=[\s\]])/g)].map((m) => m[1]))

describe('registry <-> rust sources', () => {
  it('MESH_KINDS is the kind list of the mesh generator usage line, in order', () => {
    const m = read(path.join(RUST, 'src/bin/generate_mesh.rs')).match(/usage: ofgpu-generate-mesh <([^>]+)>/)
    expect([...MESH_KINDS]).toEqual(m![1].split('|'))
    expect(MESH_PRESETS.map((p) => p.kind)).toEqual([...MESH_KINDS])
    // The MCP server keeps its own copy.
    expect(read(path.join(REPO_ROOT, 'mcp/server.mjs'))).toContain(`const MESH_PRESETS = [${MESH_KINDS.map((k) => `'${k}'`).join(', ')}]`)
  })

  it('lists exactly the Cargo [[bin]] targets with their source paths', () => {
    const cargo = cargoBins().sort((a, b) => a.name.localeCompare(b.name))
    const reg = BINARIES.filter((b) => !b.pending && !b.root).map((b) => ({ name: b.name, path: b.source })).sort((a, b) => a.name.localeCompare(b.name))
    expect(reg).toEqual(cargo)
    for (const b of BINARIES.filter((b) => !b.pending)) expect(fs.existsSync(sourceOf(b)), b.source).toBe(true)
    // ofgpu-ultrafast is a Cargo package of its own whose one binary has the package's name; `verify` and `map` are
    // the same program with a subcommand in front.
    const own = BINARIES.filter((b) => b.root)
    expect(own.map((b) => [b.name, b.root, b.program ?? b.name, b.subcommand ?? null])).toEqual([['ofgpu-ultrafast', 'ultrafast-mode', 'ofgpu-ultrafast', null], ['ofgpu-ultrafast-verify', 'ultrafast-mode', 'ofgpu-ultrafast', 'verify'], ['ofgpu-ultrafast-map', 'ultrafast-mode', 'ofgpu-ultrafast', 'map']])
    expect(read(path.join(REPO_ROOT, 'ultrafast-mode', 'Cargo.toml'))).toMatch(/\[package\]\s*\nname = "ofgpu-ultrafast"/)
    // A pending entry is a promise the tree keeps honest: as long as the flag
    // is set, the Cargo target must NOT exist yet.
    for (const b of BINARIES.filter((b) => b.pending)) expect(fs.existsSync(path.join(RUST, b.source)), `${b.name} is pending but ${b.source} exists: drop pending and pin it`).toBe(false)
  })

  it('has the same flag set as every fn usage()', () => {
    for (const b of BINARIES.filter((x) => !x.pending && x.usageKind === 'usageFn')) {
      const usage = usageText(read(sourceOf(b)))
      const inUsage = [...flagTokens(usage)].sort()
      const inSpec = b.flags.map((f) => f.name).sort()
      expect(inSpec, `${b.name}: registry flags vs usage()`).toEqual(inUsage)
    }
  })

  it('mentions every registry flag in the const USAGE binaries', () => {
    for (const b of BINARIES.filter((x) => !x.pending && x.usageKind === 'constUsage')) {
      const usage = constUsage(read(sourceOf(b)))
      for (const f of b.flags) expect(usage, `${b.name} ${f.name}`).toContain(f.name)
      const tokens = [...flagTokens(usage)].filter((t) => t.length > 2)
      for (const t of tokens) expect(b.flags.map((f) => f.name), `${b.name}: ${t} documented but not in the registry`).toContain(t)
    }
  })

  it('knows the fluids of ofgpu-ultrafast by the names it has, in its order, and its command (GUI-04)', () => {
    const src = read(path.join(REPO_ROOT, 'ultrafast-mode', 'src', 'saturation.rs'))
    const body = /pub fn name\(self\) -> &'static str \{([\s\S]*?)\n {4}\}/.exec(src)![1]
    const names = [...body.matchAll(/=> "(\w+)"/g)].map((m) => m[1])
    expect([...TANK_CRYOGENS]).toEqual(names)
    expect(read(path.join(REPO_ROOT, 'mcp/server.mjs'))).toContain(`const FLUIDS = [${names.map((n) => `'${n}'`).join(', ')}]`)
    expect(read(path.join(REPO_ROOT, 'ultrafast-mode', 'src', 'main.rs'))).toMatch(/fn fluid\(args/)
    const purpose = getBinary('ofgpu-ultrafast')!.purpose
    for (const w of [...names, 'vof.fluid', 'vof.pressure', 'ofgpu-ultrafast fluid']) expect(purpose).toContain(w)
  })

  it('names every model somewhere in rust/src', () => {
    const files: string[] = []
    const walk = (dir: string) => {
      for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
        const p = path.join(dir, e.name)
        if (e.isDirectory()) walk(p)
        else if (e.name.endsWith('.rs')) files.push(p)
      }
    }
    walk(path.join(RUST, 'src'))
    const corpus = files.map(read).join('\n')
    for (const m of MODELS) expect(corpus.includes(m.name), `model ${m.name}`).toBe(true)
    for (const m of MODELS) for (const d of m.drivers) expect(BINARIES.map((b) => b.name), `${m.name} driver ${d}`).toContain(d)
  })

  it('keeps the mesh-step pipeline out of the Cargo list and in step with step_mesh.py\'s own argparse', () => {
    const step = PIPELINES.find((p) => p.name === 'mesh-step')!
    expect(step.pipeline).toBe(true)
    expect(BINARY_NAMES).not.toContain('mesh-step')
    expect(getBinary('mesh-step')).toBe(step)
    expect(fs.existsSync(path.join(REPO_ROOT, step.source)), step.source).toBe(true)
    // the script the .cmd wraps declares the flags; the registry must offer exactly those
    const py = read(path.join(REPO_ROOT, 'tools', 'mesh', 'step_mesh.py'))
    const declared = [...py.matchAll(/ap\.add_argument\('(--[a-z-]+)'/g)].map((m) => m[1]).sort()
    expect(step.flags.map((f) => f.name).sort()).toEqual(declared)
    expect(py).toMatch(/ap\.add_argument\('config'/)
    expect(step.positionals.map((p) => p.name)).toEqual(['config'])
    // a flag argparse gives a metavar takes a value; the rest are bare. Read that from the
    // script rather than naming the flags here, so a new one cannot be typed wrongly in silence.
    const takesValue = new Set(
      [...py.matchAll(/ap\.add_argument\('(--[a-z-]+)'[^)]*metavar=/g)].map((m) => m[1]),
    )
    expect(takesValue.size, 'argparse declares at least one value-taking flag').toBeGreaterThan(0)
    for (const f of step.flags) expect(f.type, f.name).toBe(takesValue.has(f.name) ? 'string' : 'flag')
  })

  it('geometry_pipelines_shape: geom-tool and regions-from-msh are .py pipelines beside the binaries', () => {
    expect(PIPELINES.map((p) => p.name)).toEqual(['mesh-step', 'geom-tool', 'regions-from-msh', 'autonomy-campaign', 'autonomy-preflight', 'cad-loop'])
    for (const [name, positionals] of [['geom-tool', ['command', 'file']], ['regions-from-msh', ['msh', 'outDir']]] as const) {
      const pipeline = PIPELINES.find((p) => p.name === name)!
      expect(pipeline.pipeline).toBe(true)
      expect(BINARY_NAMES).not.toContain(name)
      expect(getBinary(name)).toBe(pipeline)
      expect(pipeline.source.endsWith('.py'), pipeline.source).toBe(true)
      expect(pipeline.kind).toBe('mesh')
      expect(pipeline.gpu).toBe(false)
      expect(pipeline.positionals.map((p) => p.name)).toEqual([...positionals])
    }
    const geom = PIPELINES.find((p) => p.name === 'geom-tool')!
    expect(geom.flags.map((f) => f.name).sort()).toEqual(['--json', '--ops', '--out', '--scale', '--stl-size'])
    const regions = PIPELINES.find((p) => p.name === 'regions-from-msh')!
    expect(regions.flags.map((f) => f.name).sort()).toEqual(['--fluid', '--material', '--overwrite', '--tolerance', '--units'])
    expect(regions.flags.some((f) => f.name === '--fluent')).toBe(false)
    expect(regions.flags.find((f) => f.name === '--material')?.repeatable).toBe(true)
    expect(regions.flags.find((f) => f.name === '--overwrite')?.type).toBe('flag')
    // The scripts land with the feat/automesher branch (M1-M4) and are not
    // asserted to exist here; when one is present, every registry flag must be
    // declared by its argparse. The script may declare more (--fluent, which
    // M4 refuses by name), so the check is a subset, not an equality.
    for (const pipeline of [geom, regions]) {
      const abs = path.join(REPO_ROOT, pipeline.source)
      if (!fs.existsSync(abs)) continue
      const py = fs.readFileSync(abs, 'utf8')
      const declared = [...py.matchAll(/add_argument\('(--[a-z-]+)'/g)].map((m) => m[1])
      for (const f of pipeline.flags) expect(declared, `${pipeline.name} ${f.name}`).toContain(f.name)
    }
  })

  it('cad_loop_pipeline: loop.py beside the binaries, its verbs and flags from the script itself', () => {
    const p = PIPELINES.find((x) => x.name === 'cad-loop')!
    expect(p).toBeTruthy()
    expect(p.pipeline).toBe(true)
    expect(BINARY_NAMES).not.toContain('cad-loop')
    expect(getBinary('cad-loop')).toBe(p)
    expect(p.source).toBe('tools/cad/loop.py')
    expect([p.kind, p.gpu, p.longRunning, p.usageKind, p.positionals.map((x) => x.name)]).toEqual(['analysis', false, true, 'none', ['verb', 'study']])
    expect(p.flags.map((f) => f.name)).toEqual(['--registry', '--unattended'])
    // The verbs are main()'s own `want` keys minus the ones cad_evaluate owns, and the flags are
    // the two the USAGE text documents; read the real script at REPO_ROOT, not a fixture.
    const py = read(path.join(REPO_ROOT, p.source))
    const want = py.match(/want = \{([^}]*)\}/)![1]
    const keys = [...want.matchAll(/"([a-z]+)":/g)].map((m) => m[1])
    const verbs = p.positionals[0].values!
    for (const v of verbs) expect(keys, `verb ${v} is a main() verb`).toContain(v)
    for (const v of ['init', 'intake', 'launch']) expect(verbs, `${v} stays with cad_evaluate`).not.toContain(v)
    const usage = py.match(/^USAGE = \(([\s\S]*?)\)\s*\n\s*\n/m)![1]
    for (const f of p.flags) expect(usage, `USAGE documents ${f.name}`).toContain(f.name)
    const verb = p.positionals[0]
    expect(checkArgValue(verb, 'run')).toBeNull()
    expect(checkArgValue(verb, 'init')).toMatch(/must be one of/)
  })

  it('agrees with driver_for on which driver builds the k-epsilon family', () => {
    const common = read(path.join(RUST, 'src', 'bin', 'common', 'mod.rs'))
    expect(common).toMatch(/RasModel::KEpsilon \| RasModel::RealizableKE \| RasModel::RNGkEpsilon => "ofgpu-k-epsilon"/)
    const ke = BINARIES.find((b) => b.name === 'ofgpu-k-epsilon')!
    expect(ke.builds).toEqual(expect.arrayContaining(['kEpsilon', 'realizableKE', 'RNGkEpsilon']))
  })

  it('autonomy_campaign_pipeline: campaign.py beside the binaries, its run flags from the script\'s own argparse', () => {
    const p = PIPELINES.find((x) => x.name === 'autonomy-campaign')!
    expect(p).toBeTruthy()
    expect(p.pipeline).toBe(true)
    expect(BINARY_NAMES).not.toContain('autonomy-campaign')
    expect(getBinary('autonomy-campaign')).toBe(p)
    expect(p.source).toBe('tools/autonomy/campaign.py')
    expect([p.kind, p.gpu, p.longRunning, p.positionals]).toEqual(['mesh', false, true, []])
    const flag = (n: string) => p.flags.find((f) => f.name === n)!
    for (const n of ['--run', '--manifest', '--mode', '--out', '--tag', '--run-id', '--streams']) expect(p.flags.map((f) => f.name)).toContain(n)
    const texts = [fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), 'fixtures', 'campaign_cli.4f56fd1.txt'), 'utf8')]
    const real = path.join(REPO_ROOT, 'tools', 'autonomy', 'campaign.py')
    if (fs.existsSync(real)) texts.push(read(real))
    for (const text of texts) {
      const decl = new Map([...text.matchAll(/ap\.add_argument\("(--[a-z-]+)"([^\n]*)/g)].map((m) => [m[1], m[2]] as const))
      for (const f of p.flags) {
        expect(decl.has(f.name), `${f.name} is declared by campaign.py`).toBe(true)
        const rest = decl.get(f.name) ?? ''
        const want = rest.includes('action="store_true"') ? 'flag' : rest.includes('type=int') ? 'int' : rest.includes('type=float') ? 'float' : null
        if (want) expect(f.type, f.name).toBe(want)
        else expect(['string', 'path', 'enum', 'list'], f.name).toContain(f.type)
      }
      expect([...decl.keys()].filter((n) => !p.flags.some((f) => f.name === n)).sort()).toEqual(['--compare', '--gate', '--json', '--parts', '--replay', '--selftest', '--status', '--summary'])
      const tuple = (name: string) => [...text.match(new RegExp(`^${name} = \\(([^)]*)\\)`, 'm'))![1].matchAll(/"([^"]+)"/g)].map((m) => m[1])
      expect(flag('--mode').values).toEqual(tuple('MODES'))
      expect(text).toMatch(/^SYSTEMS = MODES\[:-1\]/m)
      expect(flag('--system').values).toEqual(tuple('MODES').slice(0, -1))
      expect(flag('--ablate').values).toEqual(tuple('ABLATABLE'))
      expect(flag('--streams').description).toContain(`1..${Number(text.match(/^MAX_STREAMS = (\d+)/m)![1])}`)
    }
    expect(checkArgValue(flag('--streams'), '4')).toBeNull()
    expect(checkArgValue(flag('--mode'), 'rules')).toBeNull()
    expect(checkArgValue(flag('--mode'), 'bogus')).toMatch(/--mode must be one of/)
    expect(checkArgValue(flag('--ablate'), 'preflight,remedies')).toBeNull()
    expect(checkArgValue(flag('--ablate'), 'quality')).toMatch(/unknown quality/)
    expect(checkArgValue(flag('--run'), true)).toBeNull()
    expect(toolPolicy('run_start')).toBe('ask')
  })

  it('autonomy_preflight_pipeline: preflight.py beside the binaries, its config flags from the script\'s own parser', () => {
    const p = PIPELINES.find((x) => x.name === 'autonomy-preflight')!
    expect(p).toBeTruthy()
    expect(p.pipeline).toBe(true)
    expect(BINARY_NAMES).not.toContain('autonomy-preflight')
    expect(getBinary('autonomy-preflight')).toBe(p)
    expect(p.source).toBe('tools/autonomy/preflight.py')
    expect([p.kind, p.gpu, p.longRunning, p.positionals.map((x) => x.name)]).toEqual(['mesh', false, false, ['config']])
    const texts = [fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), 'fixtures', 'preflight_cli.209852c.txt'), 'utf8')]
    const real = path.join(REPO_ROOT, 'tools', 'autonomy', 'preflight.py')
    if (fs.existsSync(real)) texts.push(read(real))
    for (const text of texts) {
      const body = (name: string) => {
        const at = text.indexOf(`def ${name}(`)
        expect(at, name).toBeGreaterThanOrEqual(0)
        const end = text.indexOf('\ndef ', at + 1)
        return text.slice(at, end < 0 ? undefined : end)
      }
      const cfg = body('_main_config')
      const valued = new Set([...cfg.matchAll(/a == "(--[a-z-]+)" or a\.startswith\("--[a-z-]+="\)/g)].map((m) => m[1]))
      const bare = new Set([...cfg.matchAll(/elif a == "(--[a-z-]+)":/g)].map((m) => m[1]))
      for (const f of p.flags) {
        expect(valued.has(f.name) || bare.has(f.name), `${f.name} is parsed by preflight.py`).toBe(true)
        expect(f.type === 'flag', f.name).toBe(bare.has(f.name))
      }
      expect([...valued, ...bare].filter((n) => !p.flags.some((f) => f.name === n)).sort()).toEqual(['--records'])
      expect([...body('main').matchAll(/"(--[a-z-]+)" in args/g)].map((m) => m[1])).toEqual(['--selftest', '--gate'])
      expect(cfg).toContain('print("PREFLIGHT PASS")')
      expect(cfg).toContain('return 3')
    }
    expect(p.flags.find((f) => f.name === '--arg')!.repeatable).toBe(true)
    expect(toolPolicy('run_start')).toBe('ask')
  })
})

// docs/17 BC-22: the studio's boundary-condition catalogue is the one the solver generates. The JSON
// and shared/bcCatalogue.data.ts come from rust/src/field/catalogue_json.rs; this block also reads the
// two Rust sources directly, so a catalogue edit that was not regenerated fails here too.
describe('bc catalogue <-> rust sources', () => {
  const noComments = (text: string) => text.replace(/\/\/[^\n]*/g, '')

  it('is the solver-generated docs/schema/bc-catalogue-1.json', () => {
    const json = JSON.parse(read(path.join(REPO_ROOT, 'docs', 'schema', 'bc-catalogue-1.json')))
    expect(BC_CATALOGUE).toEqual(json)
  })

  it('lists exactly IMPLEMENTED_BC_NAMES, in its order', () => {
    const field = read(path.join(RUST, 'src', 'field.rs'))
    const body = field.match(/pub const IMPLEMENTED_BC_NAMES: &\[&str\] = &\[([\s\S]*?)\];/)
    expect(body, 'IMPLEMENTED_BC_NAMES in rust/src/field.rs').toBeTruthy()
    const names = [...noComments(body![1]).matchAll(/"([^"]+)"/g)].map((m) => m[1])
    expect(names.length).toBeGreaterThan(0)
    expect(BC_CATALOGUE.implemented).toEqual(names)
    expect(BC_CATALOGUE.counts.implemented).toBe(names.length)
  })

  it('has the rows of rust/src/field/catalogue.rs, in order, with their statuses', () => {
    const src = noComments(read(path.join(RUST, 'src', 'field', 'catalogue.rs')))
    const rows = [...src.matchAll(/Entry \{ family: "([^"]*)", name: "([^"]*)", status: Status::(\w+)/g)].map((m) => ({ family: m[1], name: m[2], status: m[3].toLowerCase() }))
    expect(rows.length).toBeGreaterThan(0)
    expect(BC_CATALOGUE.entries.map((e) => ({ family: e.family, name: e.name, status: e.status }))).toEqual(rows)
    for (const st of ['implemented', 'alias', 'planned', 'owned', 'refused'] as const) expect(BC_CATALOGUE.counts[st], st).toBe(rows.filter((r) => r.status === st).length)
  })
})

// GUI-02: the model lists and the drivers' own gates. Everything on the right-hand side is read out of
// the Rust sources, so a model or a gate that moves there fails here until shared/registry.ts follows.
describe('models and drivers <-> the solver\'s registries', () => {
  const COMMON = read(path.join(RUST, 'src', 'bin', 'common', 'mod.rs'))
  const REG = read(path.join(RUST, 'src', 'models', 'registry.rs'))
  const bin = (f: string) => read(path.join(RUST, 'src', 'bin', f))
  /** The rows of `const <name>: &[..] = &[ .. ];`: spelling -> the rest of the tuple. */
  const table = (name: string): Array<[string, string]> => {
    const m = REG.match(new RegExp(`const ${name}: [^=]*= &\\[([\\s\\S]*?)\\n\\];`))
    expect(m, name).toBeTruthy()
    return [...m![1].matchAll(/\(\s*"([^"]+)",\s*([^)]*)\)/g)].map((x) => [x[1], x[2].trim()])
  }
  const last = (s: string) => s.split('::').pop()!
  /** One entry per model the solver knows: its first spelling, the RasModel it becomes, the kind it is read under, its other spellings. */
  const solver: Array<{ name: string; variant: string; kind: 'RAS' | 'LES'; aliases: string[] }> = []
  const group = (rows: Array<[string, string]>, kind: 'RAS' | 'LES', variant: (rest: string) => string) => {
    const by = new Map<string, string[]>()
    for (const [n, rest] of rows) by.set(rest, [...(by.get(rest) ?? []), n])
    for (const [rest, names] of by) solver.push({ name: names[0], variant: variant(rest), kind, aliases: names.slice(1) })
  }
  group(table('REGISTRY'), 'RAS', last)
  group(table('HYBRID_REGISTRY'), 'LES', (r) => (last(r) === 'Sa' ? 'HybridSa' : 'HybridSst'))
  group(table('LES_REGISTRY'), 'LES', () => 'Les')
  const namesOf = (variants: Iterable<string>) => [...variants].flatMap((v) => solver.filter((s) => s.variant === v).map((s) => s.name)).sort()
  const variantsIn = (text: string) => new Set([...text.matchAll(/RasModel::(\w+)/g)].map((m) => m[1]))
  const cut = (src: string, from: string, to: RegExp) => {
    const at = src.indexOf(from)
    expect(at, from).toBeGreaterThanOrEqual(0)
    const end = src.slice(at).search(to)
    expect(end, `${from} .. ${to}`).toBeGreaterThan(0)
    return src.slice(at, at + end)
  }
  const buildsOf = (name: string) => [...BINARIES.find((b) => b.name === name)!.builds].sort()

  it('G1 lists every model of REGISTRY, HYBRID_REGISTRY and LES_REGISTRY once, by its first spelling, with its other spellings and its kind', () => {
    expect(solver.length).toBeGreaterThan(20)
    expect(MODELS.map((m) => m.name).sort()).toEqual(solver.map((s) => s.name).sort())
    for (const s of solver) {
      const m = MODELS.find((x) => x.name === s.name)!
      expect([m.name, m.kind, [...(m.aliases ?? [])].sort()]).toEqual([s.name, s.kind, [...s.aliases].sort()])
      for (const a of s.aliases) expect(getModel(a), a).toBe(m)
    }
  })

  it('G2 asks for exactly the fields each model transports', () => {
    const body = cut(REG, 'pub fn transported_fields(self)', /\n    \}\n/)
    const fields = new Map<string, string[]>()
    for (const arm of body.matchAll(/((?:\|?\s*Self::\w+\s*)+)=>\s*&\[([^\]]*)\]/g))
      for (const v of arm[1].matchAll(/Self::(\w+)/g)) fields.set(v[1], [...arm[2].matchAll(/"([^"]+)"/g)].map((x) => x[1]))
    for (const s of solver) {
      const m = MODELS.find((x) => x.name === s.name)
      // The one-equation subgrid model is an LES variant that solves k (SPEC-LIT 162.4); every other LES is algebraic.
      const want = s.name === 'kEqn' ? ['k'] : fields.get(s.variant)
      expect(want, s.variant).toBeDefined()
      expect([s.name, m?.equations, m?.requires.initial ?? []]).toEqual([s.name, want, want])
    }
  })

  it('G3 names, for every model, the drivers driver_for names', () => {
    const body = cut(COMMON, 'pub fn driver_for(m: RasModel)', /\n\}\n/).replace(/\/\/[^\n]*/g, '')
    const arms = new Map<string, string[]>()
    for (const arm of body.matchAll(/((?:\|?\s*RasModel::\w+\s*)+)=>\s*\{?\s*"([^"]*)"/g))
      for (const v of arm[1].matchAll(/RasModel::(\w+)/g)) arms.set(v[1], [...arm[2].matchAll(/ofgpu-[a-z-]+/g)].map((x) => x[0]))
    for (const s of solver) {
      expect(arms.has(s.variant), `driver_for(${s.variant})`).toBe(true)
      expect(MODELS.find((m) => m.name === s.name)?.drivers, `${s.name}: driver_for names ${arms.get(s.variant)}`).toEqual(expect.arrayContaining(arms.get(s.variant)!))
    }
  })

  it('G4 the frozen-flow drivers build what the match in their own source accepts', () => {
    for (const [name, file] of [['ofgpu-k-epsilon', 'k_epsilon.rs'], ['ofgpu-k-omega', 'k_omega.rs'], ['ofgpu-sa', 'sa.rs']] as const) {
      const src = bin(file)
      const gate = src.slice(src.indexOf('let selection = select_turbulence_model(')).match(/match selection\.model \{\s*((?:\|?\s*RasModel::\w+\s*)+)=>\s*\{\}/)
      expect(gate, `${file}: match selection.model { .. => {} }`).toBeTruthy()
      expect([name, buildsOf(name)]).toEqual([name, namesOf(variantsIn(gate![1]))])
    }
    const plume = cut(bin('plume.rs'), 'fn select_plume_closure(', /\n\}\n/)
    const ok = new Set([...plume.slice(plume.indexOf('match selection.model')).matchAll(/((?:\|?\s*RasModel::\w+\s*)+)=>/g)].flatMap((m) => [...variantsIn(m[1])]))
    expect(plume).toMatch(/selection\.model == RasModel::Laminar[\s\S]*?return Err/)
    expect(buildsOf('ofgpu-plume')).toEqual(namesOf(ok))
  })

  it('G5 the coupled drivers build what build_coupled builds: every model there is', () => {
    const body = cut(REG, "pub fn build_coupled<'m>(", /\n\}\n/)
    const arms = new Set([...body.matchAll(/^ {8}((?:\| )?RasModel::\w+(?: \| RasModel::\w+)*) =>/gm)].flatMap((m) => [...variantsIn(m[1])]))
    for (const name of ['ofgpu-buoyant', 'ofgpu-lowmach']) {
      expect(bin(`${name.slice(6)}.rs`)).toContain('build_coupled(')
      expect([name, buildsOf(name)]).toEqual([name, namesOf(arms)])
    }
  })

  it('G6 ofgpu-vof builds laminar and VOF_RAS_MODELS; ofgpu-compressible laminar, SpalartAllmaras, and kOmegaSST beside a dust block', () => {
    const vof = read(path.join(RUST, 'src', 'vof.rs')).match(/VOF_RAS_MODELS: [^=]*= &?\[([^\]]*)\]/)
    expect(vof, 'VOF_RAS_MODELS in rust/src/vof.rs').toBeTruthy()
    const names = new Set([...vof![1].matchAll(/"([^"]+)"/g)].map((m) => getModel(m[1])?.name ?? m[1]))
    expect(buildsOf('ofgpu-vof')).toEqual(['laminar', ...names].sort())
    const comp = bin('compressible.rs')
    expect(comp).toMatch(/let is_dust_sst = lowered\.is_some_and\(\|l\| l\.dust\.is_some\(\)\)\s*&& sel\.model == RasModel::KOmegaSST/)
    expect(comp).toMatch(/let is_sa = sel\.model == RasModel::SpalartAllmaras/)
    expect(comp).toMatch(/if !is_laminar && !is_dust_sst && !is_sa \{/)
    const c = BINARIES.find((b) => b.name === 'ofgpu-compressible')!
    expect([c.builds, c.buildsWith]).toEqual([['laminar', 'SpalartAllmaras'], { dust: ['kOmegaSST'] }])
  })

  it('G7 MODELS.drivers and BINARIES.builds say the same thing', () => {
    for (const m of MODELS) expect([m.name, [...m.drivers].sort()]).toEqual([m.name, BINARIES.filter((b) => b.kind === 'solver' && b.builds.includes(m.name)).map((b) => b.name).sort()])
  })

  it('a default field of the viewer is one that its driver writes and no other driver names', () => {
    const src = (b: { source: string }) => fs.readFileSync(path.join(REPO_ROOT, 'rust', b.source), 'utf8')
    const solvers = BINARIES.filter((b) => b.kind === 'solver' && !b.root)
    for (const b of solvers.filter((x) => x.defaultField)) expect(solvers.filter((x) => src(x).includes(`"${b.defaultField}"`)).map((x) => x.name)).toEqual([b.name])
    expect(BINARIES.filter((b) => b.defaultField).map((b) => [b.name, b.defaultField])).toEqual([['ofgpu-compressible', 'Mach']])
  })

  it('GUI-09 cartesianMG is offered, for the driver that builds it', () => {
    expect(PICK_LISTS.preconditioners).toContain('cartesianMG')
    // GUI-20: PbicgstabBackend builds its levels for p; a data-centre case has no word for a preconditioner.
    expect(read(path.join(RUST, 'src', 'pressure', 'mod.rs'))).toMatch(/CartesianMg::for_field\(gpu, hm, "p"\)/)
    expect(read(path.join(RUST, 'src', 'io', 'case.rs'))).toMatch(/s == "cartesianMG" && matches!\(var, "p" \| "p_rgh" \| "G"\)/)
    const takes = BINARIES.filter((b) => b.kind === 'solver' && !b.root && b.name !== 'ofgpu-datacentre').flatMap((b) => {
      const src = bin(path.basename(b.source))
      return /p_rgh: cartesianMG as/.test(src) ? [`${b.name} p_rgh`] : /PbicgstabBackend/.test(src) ? [`${b.name} p`] : []
    })
    expect(BINARIES.filter((b) => b.cartesianMG).map((b) => `${b.name} ${b.cartesianMG}`)).toEqual(takes)
  })

  it('G8 GAMG is offered, for the drivers whose pressure solve takes it', () => {
    expect(PICK_LISTS.linearSolvers).toContain('GAMG')
    expect(PICK_LISTS.preconditioners).toContain('GAMG')
    // PbicgstabBackend is the pressure backend GAMG is served on (SPEC-LIT 141.7); ofgpu-vof has its own on p_rgh (20.10).
    const takes = BINARIES.filter((b) => b.kind === 'solver' && !b.root).filter((b) => /PbicgstabBackend|p_rgh: GAMG as/.test(bin(path.basename(b.source)))).map((b) => b.name)
    // A data-centre case names only pbicgstab or pcg (its own text), so the backend's GAMG cannot be asked for there.
    expect(read(path.join(RUST, 'src', 'io', 'case_dc.rs'))).toMatch(/available: pbicgstab, pcg\./)
    expect(BINARIES.filter((b) => b.gamg).map((b) => b.name)).toEqual(takes.filter((n) => n !== 'ofgpu-datacentre'))
    expect(BINARIES.filter((b) => b.gamg).map((b) => `${b.name} ${b.gamg}`)).toEqual(['ofgpu-buoyant p', 'ofgpu-vof p_rgh', 'ofgpu-lowmach p'])
  })
})
