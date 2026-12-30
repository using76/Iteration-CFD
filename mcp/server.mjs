#!/usr/bin/env node
// An MCP server that hands the ofgpu solvers to any MCP client.
//
// Stdio JSON-RPC, no dependencies. The Model Context Protocol is a small
// protocol and a 2 MB SDK to speak it would be the largest thing in this
// repository by file count, so it is spoken directly here: `initialize`,
// `tools/list`, `tools/call`, and the notifications a client sends that need
// no answer. Anything else gets a proper JSON-RPC error rather than silence.
//
// What it exposes is the binaries, not a reimplementation of them: probe,
// mesh generation, the solver drivers, the fast sloshing solver's check, the
// validation suite, and two read-only helpers for finding cases and reading back what a run wrote. The
// long ones stream nothing -- MCP tool calls are request/response -- so they
// return the tail of the log and the exit code, which is what a model needs to
// decide what to do next.
//
// Safety, deliberately: no shell. Every child process is spawned with an
// argument array, the binary is looked up by name in fixed directories, and every
// path a caller gives is resolved and checked to be inside the workspace root.
// A tool call cannot run something that is not an ofgpu binary and cannot
// touch a file outside the workspace.
import { spawn } from 'node:child_process'
import { existsSync, readFileSync, readdirSync, realpathSync, statSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import readline from 'node:readline'
import { fileURLToPath } from 'node:url'

const PROTOCOL_VERSION = '2025-06-18'
const SERVER = { name: 'ofgpu', version: '0.1.0' }

// ---------------------------------------------------------------- config ---

/** Where the ofgpu-*.exe live. Set OFGPU_BIN_DIR, or let it find a build tree. */
const here = path.dirname(fileURLToPath(import.meta.url))

function binDir() {
  if (process.env.OFGPU_BIN_DIR) return path.resolve(process.env.OFGPU_BIN_DIR)
  for (const rel of ['../rust/target/release', '../bin', '../../bin']) {
    const dir = path.resolve(here, rel)
    if (existsSync(dir)) return dir
  }
  return path.resolve(here, '../rust/target/release')
}

/** The one directory tool calls may read and write inside. */
function workspace() {
  if (process.env.OFGPU_WORKSPACE) return path.resolve(process.env.OFGPU_WORKSPACE)
  return process.cwd()
}

const BIN_DIR = binDir()
/** ofgpu-ultrafast is a Cargo package of its own; its build tree is looked in after BIN_DIR. */
const ULTRAFAST_DIR = path.resolve(here, '../ultrafast-mode/target/release')
const WORKSPACE = workspace()
const EXE = process.platform === 'win32' ? '.exe' : ''

/** Seconds a tool call may run before it is killed and reports what it had. */
const DEFAULT_TIMEOUT_S = Number(process.env.OFGPU_MCP_TIMEOUT_S || 3600)

/** How much of a solver's log to hand back; the interesting part is the end. */
const LOG_TAIL_LINES = 60

/**
 * Each solver: its program, the case formats it reads, and which of the tool's
 * options it has, by the flag they become. An option missing here is refused
 * by name instead of being handed to a driver that does not know it.
 * gui/server/src/registry/mcp.test.ts holds this to the studio's registry, and
 * that to the programs' own usage texts.
 */
const TURB = { iterations: '-iters', checkEvery: '-check' }
const TIME = { endTime: '-endTime', deltaT: '-deltaT', writeInterval: '-writeInterval' }
const OUTPUT = { output: '-output' }
const MONITOR = { monitor: '-monitor' }
const SOLVERS = {
  'k-epsilon': { name: 'ofgpu-k-epsilon', formats: ['dir', 'jsonc'], options: { ...TURB, ...OUTPUT, ...MONITOR }, about: 'k-epsilon on a frozen velocity field' },
  'k-omega': { name: 'ofgpu-k-omega', formats: ['dir'], options: { ...TURB, ...OUTPUT, ...MONITOR }, about: 'Wilcox k-omega on a frozen velocity field (not SST)' },
  sa: { name: 'ofgpu-sa', formats: ['dir'], options: { ...TURB, ...OUTPUT, ...MONITOR }, about: 'Spalart-Allmaras on a frozen velocity field' },
  lowmach: { name: 'ofgpu-lowmach', formats: ['dir', 'jsonc'], options: { ...TURB, ...TIME, ...OUTPUT, ...MONITOR }, about: 'low-Mach flow with variable density, heat, species and every turbulence model; on a full box of cells without a cyclic pair `"solver": "PCG", "preconditioner": "cartesianMG"` for `p`, and for `G` of radiation P1, gives the answer of `DIC` within the tolerance in a fraction of the time on large meshes; every other field or mesh is refused' },
  buoyant: { name: 'ofgpu-buoyant', formats: ['dir'], options: { ...TURB, ...TIME, ...OUTPUT, ...MONITOR }, about: 'buoyant flow, every turbulence model; on a full box of cells without a cyclic pair `"solver": "PCG", "preconditioner": "cartesianMG"` for `p` in system/fvSolution gives the answer of `DIC` within the tolerance in a fraction of the time on large meshes; every other field or mesh is refused, and so is a run with -graph' },
  compressible: { name: 'ofgpu-compressible', formats: ['dir', 'jsonc'], options: { iterations: '-iters', checkEvery: '-reportEvery', writeInterval: '-writeInterval', ...OUTPUT, ...MONITOR }, about: 'all-speed gas flow; the case states the gas (physics.compressible)' },
  vof: { name: 'ofgpu-vof', formats: ['dir', 'jsonc'], options: { ...TIME, maxCo: '-maxCo', checkEvery: '-reportEvery', tankHistory: '-tankHistory', graph: '-graph', ...OUTPUT, ...MONITOR }, about: 'liquid and gas with a free surface, sloshing in a moving tank, evaporation; a cryogen by name (`vof.fluid` with `vof.pressure`, Pa absolute; see ofgpu_fluid) in place of the numbers of both phases; a closed tank (`vof.gasSpace`: the pressure of the gas follows from the heat, `vent.setPressure` in Pa absolute lets gas out) and buoyancy (`vof.buoyancy`), both with evaporation (`vof.phaseChange`, model InterfaceHeat) and without `graph`; an older build answers ``unknown field `gasSpace` ``; on a full box of cells `"solver": "PCG", "preconditioner": "cartesianMG"` for `p_rgh` gives the answer of `DIC` in a fraction of the time, and any other mesh is refused' },
  ultrafast: { name: 'ofgpu-ultrafast', formats: ['jsonc'], options: { endTime: '-endTime', writeInterval: '-write', maxCo: '-maxCo', checkEvery: '-reportEvery', cells: '-cells' }, about: 'the same vof case fast and in single precision, for screening; it takes a cryogen by name (`vof.fluid`), a closed tank and buoyancy as vof does; it alone has heat through the walls from outside: `T` of a wall with type externalConvection (`h` W/(m2 K), `TInf` K), a heat of its own (`wall`: `rhoCpDelta` J/(m2 K), `TStart` K) or `layer` "age", and boiling at such walls: `vof.phaseChange.boiling` "poolBoiling" (needs `vof.fluid`; `bulkSuperheat` K, 2; its heat may be wrong by a factor of two or three, and in a closed tank whose pressure rises the boiled mass, `wallBoiled` in tankHistory.csv, depends on the cells); `vof.phaseChange.mixing` "waves" ("none" is the default) counts what waves that do not break mix into the warm layer under the surface: a law from small tanks, untested in a ship\'s, where it changed the evaporated mass 1.3 to 4.3 times in the tanks tried first, and more in others, so run a ship\'s tank with it and without and give both values; the two are no bounds, the true value can be larger than both (in a gentle experiment the law was not made from, the pressure fell by 10.1 % where the runs gave 1.4 to 2.8 % without it and 2.1 to 4.2 % with it); it alone also writes what the liquid does to the tank: `vof.loads` {`about`: point of the moments, m; `patches`: "all" or names of walls} gives tankLoads.csv (N, N m, by gauge pressure) and `vof.pressurePoints` [{`name`, `position`: a point on a wall, m}] gives tankPressures.csv; `vof` refuses both keys and ofgpu_verify takes them out for it. The largest pressure where a wave hits grows as the cells shrink: never quote it as a design figure, give the mean of the highest tenth, and no figure of the friction. `forceBalance` below 1 % says that the forces add up. A plate without a hole that leaves a room closed all round is refused' },
  plume: { name: 'ofgpu-plume', formats: ['dir'], options: { ...TURB, ...TIME }, about: 'temperature and k-epsilon with buoyancy on a frozen velocity field' },
  cht: { name: 'ofgpu-cht', formats: ['jsonc'], options: {}, about: 'conjugate heat transfer (a regions case)' },
  datacentre: { name: 'ofgpu-datacentre', formats: ['jsonc'], options: {}, about: 'data-centre room airflow (a room case); after the last iteration it writes the mesh and the last U, p (kinematic, m2/s2), T, phi, k, epsilon, nut and, in a humid case, Yv (kg of water vapour a kg of moist air) into <stem>_jsonc/' },
}

/** Stands wherever a run with evaporation can be read. */
const BOIL_OFF = "Whenever you give a boil-off a day, say the length of the run with it and that it holds for this motion and this age of the warm layer alone, and, where the surface broke, that it depends on the cells and the time step; it is never a ship's daily boil-off rate (BOR)."

/** The fluids `ofgpu-ultrafast fluid` knows; gui/server/src/registry/sync.test.ts holds this to the program. */
const FLUIDS = ['nitrogen', 'parahydrogen', 'normalHydrogen', 'carbonDioxide', 'methane', 'oxygen']

const MESH_PRESETS = ['channel', 'cavity', 'step', 'big', 'plume', 'room', 'damBreak', 'plate']

// ------------------------------------------------------------- utilities ---

class ToolError extends Error {}

/** Resolve a caller-supplied path inside the workspace, or refuse it. */
function insideWorkspace(rel, what = 'path') {
  if (typeof rel !== 'string' || rel.length === 0) throw new ToolError(`${what} is required`)
  const abs = path.resolve(WORKSPACE, rel)
  const root = WORKSPACE.endsWith(path.sep) ? WORKSPACE : WORKSPACE + path.sep
  if (abs !== WORKSPACE && !abs.startsWith(root)) {
    throw new ToolError(`${what} must stay inside the workspace (${WORKSPACE}): got ${rel}`)
  }
  return abs
}

function binary(name) {
  const own = name === 'ofgpu-ultrafast'
  const dirs = own ? [BIN_DIR, ULTRAFAST_DIR] : [BIN_DIR]
  const abs = dirs.map((d) => path.join(d, name + EXE)).find((p) => existsSync(p))
  if (!abs) {
    throw new ToolError(
      `${name}${EXE} is not in ${dirs.join(' or ')}. Build it with \`cargo build --release\` in ${own ? 'ultrafast-mode' : 'rust'}/, or set OFGPU_BIN_DIR to the installed bin directory.`,
    )
  }
  return abs
}

/** A case the caller names, as the path the solver gets; refused when it is outside, missing, or of a format the solver does not read. */
function caseArg(given, solver, what = 'casePath') {
  const abs = insideWorkspace(given, what)
  if (!existsSync(abs)) throw new ToolError(`${given} does not exist`)
  const format = statSync(abs).isDirectory() ? 'dir' : 'jsonc'
  const { formats } = SOLVERS[solver]
  if (!formats.includes(format)) throw new ToolError(`${solver} reads ${formats[0] === 'dir' ? 'an OpenFOAM case directory' : 'a *.jsonc case'} only, and ${given} is ${format === 'dir' ? 'a directory' : 'a file'}`)
  return path.relative(WORKSPACE, abs).replace(/\\/g, '/')
}

/** The program and command line of an ofgpu_solve call. */
function solveArgv(args) {
  const solver = Object.hasOwn(SOLVERS, args.solver ?? '') ? SOLVERS[args.solver] : null
  if (!solver) throw new ToolError(`unknown solver ${args.solver}; one of ${Object.keys(SOLVERS).join(', ')}`)
  const argv = [caseArg(args.casePath, args.solver)]
  const given = { ...args }
  if (given.iterations && given.checkEvery === undefined) given.checkEvery = Math.max(1, Math.floor(given.iterations / 10))
  for (const [key, value] of Object.entries(given)) {
    if (['solver', 'casePath', 'commandOnly'].includes(key) || value === undefined || value === null || value === false) continue
    const flag = solver.options[key]
    // The one option that names a file.
    if (flag && key === 'monitor') insideWorkspace(value, 'monitor')
    if (!flag) throw new ToolError(`${args.solver} has no option ${key}; it takes ${Object.keys(solver.options).join(', ') || 'none: the case says everything'}`)
    argv.push(flag, ...(value === true ? [] : [value].flat().map(String)))
  }
  return { name: solver.name, argv }
}

/** The command line of an ofgpu_verify call, with ofgpu-vof named where its path will go. */
function verifyArgv(args) {
  const argv = ['verify', caseArg(args.casePath, 'ultrafast')]
  if (args.against === 'vof') argv.push('-with', 'ofgpu-vof')
  else if (args.against === 'finerCells') argv.push('-fine')
  else throw new ToolError(`against must be vof or finerCells, got ${args.against}`)
  if (args.until !== undefined) argv.push('-until', String(args.until))
  if (args.cells) argv.push('-cells', ...args.cells.map(String))
  if (args.accurateCells) argv.push('-accurateCells', ...args.accurateCells.map(String))
  if (args.accurateCase) argv.push('-accurateCase', caseArg(args.accurateCase, 'vof', 'accurateCase'))
  if (args.maxCo !== undefined) argv.push('-maxCo', String(args.maxCo))
  if (args.lang) argv.push('-lang', args.lang)
  return argv
}

/** The command line of an ofgpu_map call. */
function mapArgv(args) {
  if (!Array.isArray(args.over) || !args.over.length) throw new ToolError('over must name at least one value, such as fill=0.2:0.9:0.1')
  const argv = ['map', caseArg(args.casePath, 'ultrafast')]
  for (const w of args.over) {
    if (typeof w !== 'string' || !/^[A-Za-z][\w.[\]]*=[-+\d.eE:,]+$/.test(w)) throw new ToolError(`not a value and its range: ${w}`)
    argv.push('-over', w)
  }
  if (args.endTime !== undefined) argv.push('-endTime', String(args.endTime))
  if (args.cells) argv.push('-cells', ...args.cells.map(String))
  if (args.verify && args.verify !== 'none') argv.push('-verify', String(args.verifyRows ?? 3), ...(args.verify === 'vof' ? ['-with', 'ofgpu-vof'] : ['-fine']))
  if (args.lang) argv.push('-lang', args.lang)
  if (args.checkOnly) argv.push('-check')
  return argv
}

/** Stop a run and whatever it started: a verify run has an ofgpu-vof below it. */
function killTree(child) {
  if (process.platform === 'win32') spawn('taskkill', ['/pid', String(child.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' }).on('error', () => child.kill('SIGKILL'))
  else {
    try {
      process.kill(-child.pid, 'SIGKILL')
    } catch {
      child.kill('SIGKILL')
    }
  }
}

function tail(text, lines = LOG_TAIL_LINES) {
  const all = text.split(/\r?\n/)
  if (all.length <= lines) return text.trimEnd()
  return ['… ' + (all.length - lines) + ' earlier line(s) omitted', ...all.slice(-lines)].join('\n').trimEnd()
}

/**
 * Run one ofgpu binary. No shell: argv is an array and the executable is one
 * this file resolved by name, so nothing a caller writes can become a command.
 */
function runBinary(name, args, timeoutS = DEFAULT_TIMEOUT_S) {
  const exe = binary(name)
  return new Promise((resolve) => {
    const child = spawn(exe, args, { cwd: WORKSPACE, windowsHide: true, detached: process.platform !== 'win32' })
    let out = ''
    let err = ''
    let killed = false
    const cap = (s) => (s.length > 4_000_000 ? s.slice(-2_000_000) : s)
    child.stdout.on('data', (d) => (out = cap(out + d)))
    child.stderr.on('data', (d) => (err = cap(err + d)))
    const timer = setTimeout(() => {
      killed = true
      killTree(child)
    }, timeoutS * 1000)
    child.on('error', (e) => {
      clearTimeout(timer)
      resolve({ code: null, out, err: String(e.message), killed })
    })
    child.on('close', (code) => {
      clearTimeout(timer)
      resolve({ code, out, err, killed })
    })
  })
}

/** One text block, plus isError when the process did not succeed. */
function reportOf(label, r, lines = LOG_TAIL_LINES) {
  const parts = [`$ ${label}`]
  if (r.killed) parts.push(`(killed after ${DEFAULT_TIMEOUT_S}s: raise OFGPU_MCP_TIMEOUT_S if the case needs longer)`)
  parts.push(`exit code: ${r.code === null ? 'n/a' : r.code}`)
  const body = tail(r.out, lines)
  if (body) parts.push('', body)
  // A run writes where it stands every two seconds there: 20 such lines would push out what went wrong.
  // One that a kill cut short has no line end.
  const e = tail(r.err.split(/\r?\n/).filter((l, i, all) => !/^\s*progress: \d+(?: of \d+)? (steps|iterations)\b/.test(l) && !(i === all.length - 1 && /^progress: [\d of]*[a-z]*$/.test(l))).join('\n'), 20)
  if (e) parts.push('', 'stderr:', e)
  if (/boil-off|evaporated|borPerDay|증발/i.test(body)) parts.push('', BOIL_OFF)
  return { text: parts.join('\n'), isError: r.killed || (r.code !== 0 && r.code !== null) }
}

// ----------------------------------------------------------------- tools ---

const TOOLS = [
  {
    name: 'ofgpu_probe',
    title: 'Check the GPU',
    description:
      'Report the GPU the solvers would run on and verify that the device result is bitwise identical to the host result. Run this first: everything else needs a CUDA 13 capable NVIDIA GPU.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    readOnly: true,
    async run() {
      return reportOf('ofgpu-probe', await runBinary('ofgpu-probe', [], 120))
    },
  },
  {
    name: 'ofgpu_list_cases',
    title: 'List the cases in the workspace',
    description:
      'List the runnable cases under the workspace: the *.jsonc case definitions and any OpenFOAM case directories (a directory holding constant/ and system/). Use it before meshing or solving to find out what is there.',
    inputSchema: {
      type: 'object',
      properties: {
        dir: { type: 'string', description: 'Workspace-relative directory to look in. Default: cases' },
      },
      additionalProperties: false,
    },
    readOnly: true,
    async run(args) {
      const rel = args.dir ?? 'cases'
      const abs = insideWorkspace(rel, 'dir')
      if (!existsSync(abs)) throw new ToolError(`${rel} does not exist`)
      const lines = []
      for (const entry of readdirSync(abs, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
        const child = path.join(abs, entry.name)
        if (entry.isFile() && entry.name.endsWith('.jsonc')) {
          lines.push(`${path.posix.join(rel.replace(/\\/g, '/'), entry.name)}  (jsonc case definition)`)
        } else if (entry.isDirectory() && existsSync(path.join(child, 'system'))) {
          const times = readdirSync(child).filter((n) => /^\d+(\.\d+)?$/.test(n) && n !== '0')
          const mesh = existsSync(path.join(child, 'constant', 'polyMesh')) ? 'meshed' : 'no polyMesh'
          const solved = times.length ? `results at ${times.sort().join(', ')}` : 'no results'
          lines.push(`${path.posix.join(rel.replace(/\\/g, '/'), entry.name)}/  (case directory, ${mesh}, ${solved})`)
        }
      }
      return { text: lines.length ? lines.join('\n') : `${rel} holds no cases`, isError: false }
    },
  },
  {
    name: 'ofgpu_generate_mesh',
    title: 'Generate a mesh',
    description:
      'Write a complete, ready-to-run case: constant/polyMesh, the transport and turbulence dictionaries, system/, and a 0/ directory. With `stl` the geometry is cut out of the block (cut-cell), which is how external-aerodynamics cases are built. Cut-cell meshing is CPU-bound and a 128-cube can take 10-20 minutes.',
    inputSchema: {
      type: 'object',
      properties: {
        preset: { type: 'string', enum: MESH_PRESETS, description: 'Base geometry. `big` is a unit cube tunnel and takes a single cell count.' },
        outputDir: { type: 'string', description: 'Workspace-relative directory to write the case into. Must not already exist.' },
        cells: {
          type: 'array',
          items: { type: 'integer', minimum: 1 },
          minItems: 1,
          maxItems: 3,
          description: 'Cell counts: [n] for the `big` preset (n^3), otherwise [nx, ny, nz].',
        },
        stl: { type: 'string', description: 'Workspace-relative STL to carve out of the block. Must be a closed manifold (SPEC-LIT §23.2).' },
        stlPatchName: { type: 'string', description: 'Wall patch name for the STL surface. Default: the STL file stem.' },
        cutCell: { type: 'boolean', description: 'Cut cells at the STL surface rather than stair-stepping. Default true when stl is given.' },
        wallModel: { type: 'string', enum: ['standard', 'spalding', 'rough', 'lowRe'], description: 'Wall treatment preset (SPEC-LIT §29.1).' },
        cyclic: { type: 'string', enum: ['x', 'y', 'z'], description: 'Make this axis periodic.' },
      },
      required: ['preset', 'outputDir'],
      additionalProperties: false,
    },
    async run(args) {
      const out = insideWorkspace(args.outputDir, 'outputDir')
      if (existsSync(out)) throw new ToolError(`${args.outputDir} already exists; the mesher will not overwrite a case`)
      const argv = [args.preset, path.relative(WORKSPACE, out).replace(/\\/g, '/')]
      if (args.cells) argv.push(...args.cells.map(String))
      if (args.stl) {
        const stl = insideWorkspace(args.stl, 'stl')
        if (!existsSync(stl)) throw new ToolError(`${args.stl} does not exist`)
        const name = args.stlPatchName ?? path.basename(stl).replace(/\.stl$/i, '')
        argv.push('-stl', `${name}=${path.relative(WORKSPACE, stl).replace(/\\/g, '/')}`)
        if (args.cutCell !== false) argv.push('-cutcell')
      } else if (args.cutCell) {
        throw new ToolError('cutCell needs an stl to cut against')
      }
      if (args.wallModel) argv.push('-wallModel', args.wallModel)
      if (args.cyclic) argv.push('-cyclic', args.cyclic)
      return reportOf(`ofgpu-generate-mesh ${argv.join(' ')}`, await runBinary('ofgpu-generate-mesh', argv))
    },
  },
  {
    name: 'ofgpu_solve',
    title: 'Run a solver',
    description:
      'Run one of the GPU-resident solvers on a case directory or a *.jsonc case, and return the tail of its log: residuals or step lines, the wall time, and where the results were written. The whole time-integration loop stays on the device, so a 2-million-cell steady RANS case is seconds to a minute, not hours. `k-epsilon`, `k-omega`, `sa` and `plume` run on a velocity field they never touch: what comes back is the initial U. A case that needs a velocity field must use `lowmach`, `buoyant`, `compressible`, `vof` or `ultrafast`. A liquid with a free surface (dam break, a sloshing tank, evaporation) is a *.jsonc with a `vof` block: `ultrafast` answers in seconds to minutes, `vof` is the accurate one; check the first with ofgpu_verify. Options a solver does not have are refused by name. '
      + BOIL_OFF,
    inputSchema: {
      type: 'object',
      properties: {
        solver: { type: 'string', enum: Object.keys(SOLVERS), description: `Which driver to run. ${Object.entries(SOLVERS).map(([k, v]) => `${k}: ${v.about}`).join('; ')}.` },
        casePath: { type: 'string', description: 'Workspace-relative case directory or *.jsonc file.' },
        iterations: { type: 'integer', minimum: 1, description: 'Iterations (or time steps) to run. Default: what the case says. Not for vof and ultrafast (give endTime), cht and datacentre (the case says it).' },
        endTime: { type: 'number', exclusiveMinimum: 0, description: 'Physical end time in seconds, for a transient run.' },
        deltaT: { type: 'number', exclusiveMinimum: 0, description: 'Time step in seconds.' },
        writeInterval: { type: 'number', exclusiveMinimum: 0, description: 'Seconds of physical time between written states.' },
        maxCo: { type: 'number', exclusiveMinimum: 0, description: 'Largest Courant number of a step (vof, ultrafast).' },
        cells: { type: 'array', items: { type: 'integer', minimum: 1 }, minItems: 3, maxItems: 3, description: 'ultrafast: another mesh for the same box, [nx, ny, nz].' },
        tankHistory: { type: 'boolean', description: 'vof: write tankHistory.csv (liquid volume, centroid, interface area per step). A case with a tank motion writes it anyway, and ultrafast always does.' },
        graph: { type: 'boolean', description: 'vof: send each step to the card as one CUDA graph: the same numbers to the bit, sooner on a mesh of up to some hundred thousand cells or a card that other programs use. Refused by name in the single build, with a turbulence closure, GAMG, `backward`, outerCorrectors above 1 or marangoni.' },
        monitor: { type: 'string', description: 'Workspace-relative file with any of three blocks at its top (SPEC-LIT 166): `probes` [{name, point, fields, interval}] writes the values at points to probes.csv; `forces` [{name, patches, about, pressure "full" or "solved", interval, reference {U, area, length, rho, drag, lift}}] the force and moment on those walls, the friction part and, with a reference, Cd, Cl, Cm to forces.csv; `average` {from, fields, variance} adds <field>Mean and <field>Var to the results. The first lines of each table, begun with #, say its axes, units and which pressure is in it: read them before giving a number. Meant for a case directory: a *.jsonc case states the same three keys in its own `output`, and both at once are refused. Averages need a run in time (endTime), and neither they nor probes go with a mesh that moves. k-epsilon, k-omega and sa solve no pressure and give friction alone. Not for ultrafast, which refuses a case with `output` and has vof.loads and vof.pressurePoints.' },
        checkEvery: { type: 'integer', minimum: 1, description: 'Print residuals or a step line every N. Default: iterations / 10 where iterations is given.' },
        output: { type: 'string', enum: ['foam', 'vtu', 'nvdb', 'vdb', 'usda'], description: 'Result format. Default foam (OpenFOAM ASCII).' },
        commandOnly: { type: 'boolean', description: 'Return the command line and run nothing.' },
      },
      required: ['solver', 'casePath'],
      additionalProperties: false,
    },
    async run(args) {
      const { name, argv } = solveArgv(args)
      const label = `${name} ${argv.join(' ')}`
      if (args.commandOnly) return { text: `$ ${label}`, isError: false }
      return reportOf(label, await runBinary(name, argv))
    },
  },
  {
    name: 'ofgpu_verify',
    title: 'Check the fast sloshing solver',
    description:
      'Run `ultrafast` on a two-phase *.jsonc case and compare it with `vof`, the accurate solver, on the same case (`against: "vof"`: minutes to hours), or with itself on cells of 1/1.5 the size (`against: "finerCells"`: a mesh check, not a second opinion). Returns the report with its verdict: centroid path, liquid volume, interface area and evaporated mass, each with both values and the difference; it is also written to <case>_verify/verify.md with verify.csv. An exit code of 1 means that the comparison is not whole (a run stopped, or the two are not of the same problem) and the report says why. Agreement of the two programs is not agreement with an experiment. Once the surface breaks, the evaporated mass is judged at the end alone, by 25 %: both renew the surface by one law, so agreement there is that law stated twice. A case with `vof.gasSpace` (a closed tank), `vof.buoyancy`, boiling (`vof.phaseChange.boiling`) or a wall whose `T` has type externalConvection, `wall` or `layer` takes `finerCells` alone: `vof` has no such boiling or wall, and a closed tank or buoyancy, which it runs by itself, is not compared with it here yet. `vof.loads` and `vof.pressurePoints` hinder neither: they are taken out for `vof`. So is `vof.phaseChange.mixing`; where waves did mix the layer the evaporated mass is not judged, for `vof` has no such law. '
      + BOIL_OFF,
    inputSchema: {
      type: 'object',
      properties: {
        casePath: { type: 'string', description: 'Workspace-relative *.jsonc case with a `vof` block.' },
        against: { type: 'string', enum: ['vof', 'finerCells'], description: 'What to compare with.' },
        until: { type: 'number', exclusiveMinimum: 0, description: "Compare to this time in seconds. Default: the case's end time." },
        cells: { type: 'array', items: { type: 'integer', minimum: 1 }, minItems: 3, maxItems: 3, description: "The fast solver's mesh, [nx, ny, nz]. Default: the case's." },
        accurateCells: { type: 'array', items: { type: 'integer', minimum: 1 }, minItems: 3, maxItems: 3, description: "vof's mesh, [nx, ny, nz]. Default: the case's." },
        accurateCase: { type: 'string', description: "Workspace-relative case of the same tank for vof. A case with vof.tank needs it, for vof does not know that key." },
        maxCo: { type: 'number', exclusiveMinimum: 0, description: "The fast solver's largest Courant number. Default 2." },
        lang: { type: 'string', enum: ['ko', 'en'], description: 'Language of the report. Default ko.' },
        commandOnly: { type: 'boolean', description: 'Return the command line and run nothing.' },
      },
      required: ['casePath', 'against'],
      additionalProperties: false,
    },
    async run(args) {
      const argv = verifyArgv(args)
      const label = `ofgpu-ultrafast ${argv.join(' ')}`
      if (args.commandOnly) return { text: `$ ${label}`, isError: false }
      // The one place a program's path is an argument: this file finds it, no caller writes it.
      if (args.against === 'vof') argv[argv.indexOf('-with') + 1] = binary('ofgpu-vof')
      return reportOf(label, await runBinary('ofgpu-ultrafast', argv), 160)
    },
  },
  {
    name: 'ofgpu_map',
    title: 'Many conditions of a sloshing tank',
    description:
      'Run `ultrafast` at every combination of ranges of a tank case (how full, period and size of a motion, any number by its place in the file), several side by side, and return its report with the worst conditions; <case>_map/map.csv has a row for each. The same call goes on after a stop or a time limit: rows that are done are kept. `checkOnly: true` says how many runs it is and which cannot be run, without a GPU. An exit code of 1 means that some rows failed; the others stand. A row with `trust` no is told only with its `warnings`; an empty figure is none, not zero; nothing is read between two rows. '
      + BOIL_OFF,
    inputSchema: {
      type: 'object',
      properties: {
        casePath: { type: 'string', description: 'Workspace-relative *.jsonc case with a `vof` block.' },
        over: { type: 'array', items: { type: 'string' }, minItems: 1, maxItems: 20, description: 'One word for each value, WHAT=from:to:step or WHAT=v1,v2,... WHAT is fill (share of the tank, 0 to 1), surge|sway|heave|roll|pitch|yaw with .period (s) or .amplitude (m, or degrees), where the case states one harmonic, or a place in the file such as vof.pressure. 10,000 combinations at most.' },
        endTime: { type: 'number', exclusiveMinimum: 0, description: "End time of every run in seconds. Default: the case's." },
        cells: { type: 'array', items: { type: 'integer', minimum: 1 }, minItems: 3, maxItems: 3, description: "Mesh, [nx, ny, nz]. Default: the case's." },
        verify: { type: 'string', enum: ['none', 'vof', 'finerCells'], description: 'Solve the rows that matter most again, with the accurate solver (minutes to hours) or on cells of 1/1.5 the size. Default none.' },
        verifyRows: { type: 'integer', minimum: 1, description: 'How many of them. Default 3.' },
        lang: { type: 'string', enum: ['ko', 'en'], description: 'Language of the report. Default ko.' },
        checkOnly: { type: 'boolean', description: 'Count the runs and say which cannot be run; no GPU.' },
        commandOnly: { type: 'boolean', description: 'Return the command line and run nothing.' },
      },
      required: ['casePath', 'over'],
      additionalProperties: false,
    },
    async run(args) {
      const argv = mapArgv(args)
      const label = `ofgpu-ultrafast ${argv.join(' ')}`
      if (args.commandOnly) return { text: `$ ${label}`, isError: false }
      if (args.verify === 'vof') argv[argv.indexOf('-with') + 1] = binary('ofgpu-vof')
      return reportOf(label, await runBinary('ofgpu-ultrafast', argv), 160)
    },
  },
  {
    name: 'ofgpu_fluid',
    title: 'A liquefied gas at a pressure',
    description:
      "The numbers of a liquefied gas and its vapour at saturation, from the table of `ultrafast` (its command `fluid`; no GPU, 0.05 s): TSat, latentHeat, sigma, molarMass (kg/mol) and rho, mu, cp, kappa of both phases, SI, as JSON. Without a fluid: the list with each one's range of pressure and temperature. A case may name them instead of its numbers, for `vof`, `ultrafast` and ofgpu_verify alike: `\"vof\": { \"fluid\": \"nitrogen\", \"pressure\": 101325, ... }`; a number the case states itself goes first. A `vof` that answers unknown field `fluid` is an older build: build it anew or write the numbers.",
    inputSchema: {
      type: 'object',
      properties: {
        fluid: { type: 'string', enum: FLUIDS, description: 'parahydrogen is stored liquid hydrogen, normalHydrogen the just liquefied one.' },
        pressureBar: { type: 'number', exclusiveMinimum: 0, description: 'ABSOLUTE pressure of the tank in bar (gauge + 1.013). Default 1.01325, carbonDioxide 7: it has no liquid under 5.18.' },
        commandOnly: { type: 'boolean', description: 'Return the command line and run nothing.' },
      },
      additionalProperties: false,
    },
    readOnly: true,
    async run(args) {
      if (args.fluid === undefined && args.pressureBar !== undefined) throw new ToolError(`pressureBar needs a fluid; one of ${FLUIDS.join(', ')}`)
      if (args.fluid !== undefined && !FLUIDS.includes(args.fluid)) throw new ToolError(`unknown fluid ${args.fluid}; one of ${FLUIDS.join(', ')}`)
      const pa = Number(((args.pressureBar ?? (args.fluid === 'carbonDioxide' ? 7 : 1.01325)) * 1e5).toPrecision(12))
      const argv = ['fluid', ...(args.fluid === undefined ? [] : [args.fluid, String(pa)])]
      const label = `ofgpu-ultrafast ${argv.join(' ')}`
      if (args.commandOnly) return { text: `$ ${label}`, isError: false }
      return reportOf(label, await runBinary('ofgpu-ultrafast', argv, 60))
    },
  },
  {
    name: 'ofgpu_validate',
    title: 'Run the validation suite',
    description:
      'Run ofgpu-validate: manufactured solutions, analytic solutions and published benchmarks. It never compares against another CFD code (SPEC-LIT §10, §22). Use it to check a build, not to check a case.',
    inputSchema: {
      type: 'object',
      properties: { filter: { type: 'string', description: 'Only run checks whose name contains this.' } },
      additionalProperties: false,
    },
    readOnly: true,
    async run(args) {
      const argv = args.filter ? [args.filter] : []
      return reportOf(`ofgpu-validate ${argv.join(' ')}`, await runBinary('ofgpu-validate', argv))
    },
  },
  {
    name: 'ofgpu_read_case_file',
    title: 'Read a case file',
    description:
      'Read one text file from the workspace: a case definition, a dictionary under constant/ or system/, or a field file under a time directory. Field files in a solved case are large, so this returns at most 400 lines.',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Workspace-relative file path.' },
        maxLines: { type: 'integer', minimum: 1, maximum: 2000, description: 'Lines to return. Default 400.' },
      },
      required: ['path'],
      additionalProperties: false,
    },
    readOnly: true,
    async run(args) {
      const abs = insideWorkspace(args.path, 'path')
      if (!existsSync(abs) || !statSync(abs).isFile()) throw new ToolError(`${args.path} is not a file`)
      const max = args.maxLines ?? 400
      const lines = readFileSync(abs, 'utf8').split(/\r?\n/)
      const head = lines.slice(0, max).join('\n')
      const note = lines.length > max ? `\n\n… ${lines.length - max} more line(s); ask for a larger maxLines to see them.` : ''
      return { text: head + note, isError: false }
    },
  },
]

const BY_NAME = new Map(TOOLS.map((t) => [t.name, t]))

// -------------------------------------------------------------- protocol ---

function send(msg) {
  process.stdout.write(JSON.stringify(msg) + '\n')
}

function result(id, value) {
  send({ jsonrpc: '2.0', id, result: value })
}

function failure(id, code, message) {
  send({ jsonrpc: '2.0', id, error: { code, message } })
}

async function handle(msg) {
  const { id, method, params } = msg
  // A notification has no id and takes no reply, whatever it asks for.
  const isNotification = id === undefined || id === null

  switch (method) {
    case 'initialize':
      return result(id, {
        protocolVersion: PROTOCOL_VERSION,
        capabilities: { tools: { listChanged: false } },
        serverInfo: SERVER,
        instructions:
          `The ofgpu solvers, running on this machine's GPU. Workspace: ${WORKSPACE}. Binaries: ${BIN_DIR}.\n` +
          'Call ofgpu_probe first to confirm the GPU. Cut-cell mesh generation is CPU-bound and slow (10-20 min for a 128-cube); ' +
          'solving is GPU-resident and fast. Every path is workspace-relative and paths outside the workspace are refused.',
      })

    case 'tools/list':
      return result(id, {
        tools: TOOLS.map((t) => ({
          name: t.name,
          title: t.title,
          description: t.description,
          inputSchema: t.inputSchema,
          annotations: { readOnlyHint: Boolean(t.readOnly), destructiveHint: false, openWorldHint: false },
        })),
      })

    case 'tools/call': {
      const tool = BY_NAME.get(params?.name)
      if (!tool) return failure(id, -32602, `no such tool: ${params?.name}`)
      try {
        const r = await tool.run(params.arguments ?? {})
        return result(id, { content: [{ type: 'text', text: r.text }], isError: r.isError })
      } catch (e) {
        // A tool that refuses reports through the result, not the transport:
        // the model is supposed to read the reason and try something else.
        const why = e instanceof ToolError ? e.message : `unexpected failure: ${e?.message ?? e}`
        return result(id, { content: [{ type: 'text', text: why }], isError: true })
      }
    }

    case 'ping':
      return result(id, {})

    default:
      if (isNotification) return
      return failure(id, -32601, `method not found: ${method}`)
  }
}

/** One line of the client's. */
function onLine(line) {
  const text = line.trim()
  if (!text) return
  let msg
  try {
    msg = JSON.parse(text)
  } catch {
    return send({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'parse error' } })
  }
  // One in-flight call at a time would serialise a probe behind a 20-minute
  // mesh; let the client decide what to run concurrently.
  void handle(msg).catch((e) => {
    if (msg.id !== undefined && msg.id !== null) failure(msg.id, -32603, String(e?.message ?? e))
  })
}

/** Started as a program, not imported by a test. */
const main = process.argv[1] && existsSync(process.argv[1]) && realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url))
if (main) {
  const rl = readline.createInterface({ input: process.stdin })
  rl.on('line', onLine)
  rl.on('close', () => process.exit(0))
}

export { TOOLS, SOLVERS, solveArgv, verifyArgv, mapArgv, insideWorkspace, tail, WORKSPACE, BIN_DIR }
