// The catalogue of everything the existing program exposes: its binaries and
// their command lines, the turbulence models and which driver builds each, the
// wall treatments, algorithms, mesh presets, patch kinds and output formats.
// Facts come from rust/Cargo.toml, rust/src/bin/*.rs (usage() / const USAGE),
// rust/src/bin/common/mod.rs (driver_for, json case handling) and
// docs/schema/case-1.json. A vitest sync test on the server keeps this in step
// with the Rust sources.

export type ArgType = 'int' | 'float' | 'string' | 'path' | 'enum' | 'flag' | 'list' | 'time'

export interface FlagSpec {
  /** As typed on the command line, e.g. "-iters". */
  name: string
  type: ArgType
  values?: string[]
  default?: string | number | boolean | null
  repeatable?: boolean
  description: string
  /** Another flag this one only makes sense with (e.g. "-Ks" needs "-wallModel rough"). */
  requires?: string
  /** How many command-line words the value is ("-cells nx ny nz" is 3). The value is one string of that many words; `argWords` splits it. */
  count?: number
  /** The value names an ofgpu binary; the dispatcher puts the path of its executable there, never a path the caller wrote. */
  program?: true
}

export interface PositionalSpec {
  name: string
  type: ArgType
  values?: string[]
  optional?: boolean
  description: string
}

export type CaseFormat = 'foamDir' | 'jsonc'
export type BinaryKind = 'mesh' | 'solver' | 'analysis' | 'bench' | 'diagnostic'
export type OutputFormat = 'foam' | 'vtu' | 'nvdb' | 'vdb' | 'usda'
export type UsageKind = 'usageFn' | 'constUsage' | 'inline' | 'none'

export interface BinarySpec {
  /** Cargo [[bin]] name. */
  name: string
  /** Source path under `root` (rust/ unless that says otherwise), from Cargo.toml. */
  source: string
  purpose: string
  kind: BinaryKind
  positionals: PositionalSpec[]
  flags: FlagSpec[]
  /** Which case formats the driver reads. Empty for binaries that take no case. */
  accepts: CaseFormat[]
  /** Turbulence models this driver can construct. */
  builds: string[]
  residualStyle: 'kEpsilon' | 'kOmega' | 'sa' | 'plume' | 'buoyant' | 'lowmach' | 'vof' | 'ultrafast' | 'datacentre' | 'compressible' | 'generic' | 'cht' | 'none'
  /** `json` is set only where the driver writes a JSON document of its own; absent means it writes none. */
  writes: { formats: OutputFormat[]; restart: boolean; csv: boolean; json?: boolean }
  longRunning: boolean
  /** Whether the run needs the GPU (serialised on the single-GPU queue). */
  gpu: boolean
  usageKind: UsageKind
  /** One-line summary shown in the CFD Tools panel and the system prompt. */
  summary: string
  /** Set on a script pipeline (PIPELINES): a command script run through the shell, not a Cargo binary. */
  pipeline?: boolean
  /**
   * Declared before its Cargo [[bin]] exists in this tree. The sync test
   * skips a pending entry's Cargo/usage pins and instead asserts its source is
   * still absent, so the flag cannot outlive the binary's arrival;
   * `availableBinaries` never offers it and the static system prompt does not
   * list it.
   */
  pending?: boolean
  /**
   * Flags the studio shows together as one run option (the run draft still
   * sets each flag by name through set_run_setting). `ranksTransport` is
   * ofgpu-par's ranks / transport pair, -np and -comm (PAR-17).
   */
  runOptions?: RunOptionGroup[]
  /**
   * Set on a driver that reads only a case stating a gas: a JSONC case with
   * `physics.compressible`, an OpenFOAM case with
   * `constant/thermophysicalProperties` (SPEC-LIT §122.6). `driversFor` keeps
   * it out of every other case's suggestions and keeps the others out of a
   * gas case's.
   */
  compressible?: true
  /**
   * The top-level block a JSONC case must hold for this driver to read it: `vof`, `regions`, `room`.
   * `driversFor` offers the driver for such a case alone, and no other driver for it.
   */
  caseBlock?: string
  /** Models it builds only in a case that holds the named block (ofgpu-compressible: kOmegaSST beside `dust`, SPEC-LIT §158.6). */
  buildsWith?: Record<string, string[]>
  /** The field its results are coloured by when they are opened (absent: the velocity). It has to be one that no other driver writes. */
  defaultField?: string
  /** The pressure equation it takes GAMG on, in a case's `solvers` (absent: it refuses GAMG or cannot be asked for it). */
  gamg?: 'p' | 'p_rgh'
  /** The pressure equation it takes `preconditioner cartesianMG` on, on a full box of cells (SPEC-LIT 20.18): `p_rgh` with PCG, `p` with PCG or PBiCGStab. */
  cartesianMG?: 'p' | 'p_rgh'
  /** The Cargo package folder, from the repository root, when it is not rust/. Its target/release is searched for the program. */
  root?: string
  /** The program's file name when it is not `name` (a second entry of one program). */
  program?: string
  /** The word that goes before the case on the command line (`verify`). */
  subcommand?: string
  /** What the default output folder's name adds to the case's stem; `_jsonc` when absent. */
  outputSuffix?: string
  /** The one build it has. A run in the other precision is refused rather than relabelled. */
  onlyPrecision?: 'double' | 'single'
}

export interface RunOptionGroup {
  /** The i18n key suffix of the group's label: `cfd.runOption.<key>`. */
  key: 'ranksTransport'
  /** Names of flags of the same binary, in display order. */
  flags: string[]
}

const OUTPUT_LIST: FlagSpec = {
  name: '-output',
  type: 'list',
  values: ['foam', 'vtu', 'nvdb', 'vdb', 'usda'],
  default: 'foam',
  description: 'Comma list of result formats. Must not be combined with an `output` block in a JSONC case.',
}
const PERMISSIVE: FlagSpec = {
  name: '-permissive',
  type: 'flag',
  description: 'Downgrade unsupported settings from an error to a warning that says what was substituted (SPEC-LIT §13.4).',
}
const ITERS: FlagSpec = { name: '-iters', type: 'int', description: 'Outer iterations (default: from the case endTime).' }
const FIXED_ITERS: FlagSpec = { name: '-fixedIters', type: 'int', description: 'Run the linear solver for exactly N sweeps with zero host transfers.' }
const CHECK: FlagSpec = { name: '-check', type: 'int', default: 25, description: 'Test convergence and print residuals every N iterations.' }
const WRITE: FlagSpec = { name: '-write', type: 'string', description: 'Time directory name to write into (default: from the case).' }
const NO_WRITE: FlagSpec = { name: '-noWrite', type: 'flag', description: 'Do not write fields (timing runs).' }
const GRAPH: FlagSpec = { name: '-graph', type: 'flag', description: 'Capture the time loop as a CUDA graph.' }
const END_TIME: FlagSpec = { name: '-endTime', type: 'time', description: 'Transient mode: physical end time in seconds.' }
const DELTA_T: FlagSpec = { name: '-deltaT', type: 'time', description: 'Time step in seconds.' }
const WRITE_INTERVAL: FlagSpec = { name: '-writeInterval', type: 'time', description: 'Seconds of physical time between writes.' }
const WRITE_EVERY: FlagSpec = { name: '-writeEvery', type: 'int', description: 'Steady mode: write every N iterations (a transient run refuses it - it has -writeInterval).' }
const OUTER_ITERS: FlagSpec = { name: '-outerIters', type: 'int', description: 'PIMPLE outer correctors per time step.' }
const NO_POTENTIAL: FlagSpec = { name: '-noPotential', type: 'flag', description: 'Skip the potential-flow initial flux.' }
const INLET_PATCH: FlagSpec = { name: '-inletPatch', type: 'string', description: 'Name of the inlet patch for the potential-flow start.' }
const OUTLET_PATCH: FlagSpec = { name: '-outletPatch', type: 'string', description: 'Name of the outlet patch for the potential-flow start.' }
const RESTART_WRITE: FlagSpec = { name: '-restartWrite', type: 'int', description: 'Write a restart checkpoint every N steps.' }
const RESTART_FROM: FlagSpec = { name: '-restartFrom', type: 'path', description: 'Resume from a checkpoint file.' }

const MONITOR: FlagSpec = {
  name: '-monitor',
  type: 'path',
  description: 'File with the three blocks `probes`, `forces` and `average` at its top (SPEC-LIT §166): values at points and forces on walls in time (probes.csv, forces.csv), and time averages among the result fields. For a case that is written as dictionaries; a .jsonc case states them in its own `output`, and both at once are refused.',
}

const STEADY_TURB_FLAGS = [ITERS, FIXED_ITERS, WRITE, NO_WRITE, CHECK, PERMISSIVE, OUTPUT_LIST, MONITOR]

/** What `build_coupled` (rust/src/models/registry.rs) builds: every model. A case's gravity then refuses some of them by name (MODELS says which). */
const COUPLED_MODELS = [
  'laminar', 'kEpsilon', 'buoyantKEpsilon', 'LaunderSharmaKE', 'realizableKE', 'RNGkEpsilon', 'kOmega', 'kOmega2006', 'kOmegaSST', 'kOmegaSSTLM', 'kOmegaSSTGamma', 'kOmegaSSTSAS', 'SpalartAllmaras',
  'SpalartAllmarasDES', 'SpalartAllmarasDDES', 'SpalartAllmarasIDDES', 'kOmegaSSTDES', 'kOmegaSSTDDES', 'kOmegaSSTIDDES', 'Smagorinsky', 'WALE', 'Deardorff', 'Vreman', 'Sigma', 'kEqn',
]

export const MESH_KINDS = ['channel', 'cavity', 'step', 'big', 'plume', 'room', 'damBreak', 'plate'] as const
export type MeshKind = (typeof MESH_KINDS)[number]

export interface MeshPreset {
  kind: MeshKind
  title: string
  defaultCells: [number, number, number]
  description: string
  /** Which solver runs the generated case. */
  solvers: string[]
}

export const MESH_PRESETS: MeshPreset[] = [
  { kind: 'channel', title: 'Plane channel', defaultCells: [200, 120, 1], description: '2-D plane channel graded to both walls (expansion 20), 1/7-power frozen velocity.', solvers: ['ofgpu-k-epsilon', 'ofgpu-k-omega', 'ofgpu-sa'] },
  { kind: 'cavity', title: 'Lid-driven cavity', defaultCells: [128, 128, 1], description: '2-D square cavity, four walls, stream-function recirculation.', solvers: ['ofgpu-k-epsilon', 'ofgpu-k-omega', 'ofgpu-sa'] },
  { kind: 'step', title: 'Backward-facing step box', defaultCells: [300, 100, 1], description: '2-D downstream box of a backward-facing step.', solvers: ['ofgpu-k-epsilon', 'ofgpu-k-omega', 'ofgpu-sa'] },
  { kind: 'big', title: 'Uniform benchmark cube', defaultCells: [160, 160, 160], description: 'Uniform n^3 box for benchmarks (second form: `big <dir> [n]`).', solvers: ['ofgpu-k-epsilon', 'ofgpu-bench'] },
  { kind: 'plume', title: 'Buoyant plume', defaultCells: [98, 42, 20], description: '3-D room with a hot floor inlet window and an x-max outlet.', solvers: ['ofgpu-plume', 'ofgpu-buoyant'] },
  { kind: 'room', title: 'Ventilated room', defaultCells: [60, 40, 30], description: '3-D room with a supply inlet and an outlet (data-centre style).', solvers: ['ofgpu-buoyant'] },
  { kind: 'damBreak', title: 'Dam break (VOF)', defaultCells: [150, 90, 1], description: '2-D collapsing water column (Martin & Moyce 1952).', solvers: ['ofgpu-vof'] },
  { kind: 'plate', title: 'Flat plate', defaultCells: [150, 80, 1], description: '2-D laminar flat plate, 1 m long, with a symmetry floor ahead of its leading edge (SPEC-LIT §144.1).', solvers: ['ofgpu-buoyant', 'ofgpu-lowmach'] },
]

export const BINARIES: BinarySpec[] = [
  {
    name: 'ofgpu-generate-mesh',
    source: 'src/bin/generate_mesh.rs',
    purpose: 'Write a complete, ready-to-run OpenFOAM-format test case: structured block mesh, initial fields and system dictionaries.',
    summary: 'Generate a structured mesh + case directory from a preset.',
    kind: 'mesh',
    positionals: [
      { name: 'kind', type: 'enum', values: [...MESH_KINDS], description: 'Case preset.' },
      { name: 'outputDir', type: 'path', description: 'Directory to create.' },
      { name: 'nx', type: 'int', optional: true, description: 'Cells in x (for `big` a single n means n^3).' },
      { name: 'ny', type: 'int', optional: true, description: 'Cells in y.' },
      { name: 'nz', type: 'int', optional: true, description: 'Cells in z.' },
    ],
    flags: [
      { name: '-stl', type: 'string', repeatable: true, description: '`[name=]path` — carve the block against a closed STL surface (castellated).' },
      { name: '-cutcell', type: 'flag', description: 'Embedded-boundary cut cells instead of castellation (needs -stl).' },
      { name: '-s', type: 'int', default: 16, description: 'Cut-cell supersample lattice size.', requires: '-cutcell' },
      { name: '-thetaMin', type: 'float', default: 0.2, description: 'Small-cell merge threshold.', requires: '-cutcell' },
      { name: '-extent', type: 'string', description: 'Six numbers `xlo xhi ylo yhi zlo zhi` in metres - replace the preset block extent. Refused with plume/room/damBreak (their openings and water column are placed from the preset extents).' },
      { name: '-grading', type: 'string', repeatable: true, description: '`x|y|z=ratio` - one-sided cell growth on that axis: last cell / first cell, so ratio > 1 puts the smallest cell at the low end (the ground for z).' },
      { name: '-inflow', type: 'enum', values: ['uniform'], description: '`step` only: the free stream U_ref, uniform, in place of the preset power-law inflow (SPEC-LIT §110.3).' },
      { name: '-wallModel', type: 'enum', values: ['standard', 'spalding', 'rough', 'lowRe'], description: 'Wall-treatment preset written into 0/ (SPEC-LIT §29.1).' },
      { name: '-Ks', type: 'float', description: 'Sand-grain roughness height in m.', requires: '-wallModel' },
      { name: '-Cs', type: 'float', default: 0.5, description: 'Roughness constant.', requires: '-wallModel' },
      { name: '-cyclic', type: 'enum', values: ['x', 'y', 'z'], repeatable: true, description: 'Make the two faces of this axis a cyclic pair.' },
      { name: '-upstream', type: 'float', description: '`plate` only: length in m of the symmetry floor ahead of the leading edge (SPEC-LIT §144.1).' },
      { name: '-length', type: 'float', description: '`plate` only: plate length in m.' },
      { name: '-height', type: 'float', description: '`plate` only: domain height in m above the plate.' },
      { name: '-ratios', type: 'string', description: '`plate` only: three numbers `rUp rPlate rY` - the expansion ratios upstream, along the plate and normal to it.' },
      { name: '-uInf', type: 'float', description: '`plate` only: free-stream speed in m/s.' },
      { name: '-nu', type: 'float', description: '`plate` only: kinematic viscosity in m^2/s.' },
      PERMISSIVE,
    ],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: ['foam'], restart: false, csv: false },
    longRunning: false,
    gpu: false,
    usageKind: 'usageFn',
  },
  {
    name: 'ofgpu-convert-mesh',
    source: 'src/bin/convert_mesh.rs',
    purpose: 'Read a Gmsh MSH 4.1 ASCII mesh and write it as an OpenFOAM-format polyMesh (physical surfaces become patches, typed by the wall_/empty_/symmetry_ name prefixes or -type) and, on request, as an ANSYS Fluent mesh.',
    summary: 'Convert a Gmsh .msh to a solver case, and to a Fluent mesh.',
    kind: 'mesh',
    positionals: [
      { name: 'msh', type: 'path', description: 'Gmsh MSH 4.1 ASCII file with physical groups.' },
      { name: 'outCaseDir', type: 'path', description: 'Case directory that receives constant/polyMesh (an existing polyMesh is refused).' },
    ],
    flags: [
      { name: '-type', type: 'string', repeatable: true, description: '`patchName=type` — patch type override (wall, patch, empty, symmetry ...).' },
      { name: '-fluent', type: 'path', description: 'Also write an ANSYS Fluent ASCII mesh to this path (tetrahedral meshes only).' },
      { name: '-fluentType', type: 'string', repeatable: true, description: '`patchName=zone` — Fluent zone override (wall, velocity-inlet, pressure-inlet, pressure-outlet, outflow, symmetry, interior).' },
      { name: '-keepRegions', type: 'flag', description: 'Keep every cell region (default: keep the largest and drop the sealed pockets, printing the regions: line).' },
    ],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: ['foam'], restart: false, csv: false },
    longRunning: false,
    gpu: false,
    usageKind: 'usageFn',
  },
  {
    name: 'ofgpu-automesher',
    source: 'src/bin/automesher.rs',
    purpose: 'Our own mesher. Reads an AutomeshConfig JSONC whose "kind" picks the path, loads and merges the input STLs, requires a closed surface and runs the §92.2 stage-0 domain check. kind "hexDominant" (the default when absent, SPEC-LIT §92) runs the §92.14 pipeline - octree refinement, castellation, snapping, layers. kind "tet" (SPEC-LIT §116, no gmsh) runs the native tetrahedral mesher - surfprep, sizefield, remesh, recover, refine, optimise, emit - and its summary carries a "tet" block (tetrahedron and prism counts, the dihedral bounds, the Steiner points, the time of each stage); -stopAfter is refused on a tet config. A banner is printed before each stage. When every §92.3 gate (G1-G7) holds it writes <case_dir>/constant/polyMesh and <name>_summary.json; a failed gate names the cells and writes neither. -check runs the gate on a polyMesh that already exists; -dryRun stops after the surface summary. The polyhedral (§92.5) path is specified but not implemented.',
    summary: 'Automesher: config + STLs to a gate-checked polyMesh, hex-dominant or (kind "tet") tetrahedral; -check judges an existing mesh; -dryRun checks a config.',
    kind: 'mesh',
    positionals: [
      { name: 'config', type: 'path', description: 'AutomeshConfig JSONC file; its "kind" is "hexDominant" (default; worked example: tools/automesher/examples/nh3_site.json) or "tet" (worked example: tools/automesher/examples/box_sphere_tet.json).' },
    ],
    flags: [
      { name: '-stopAfter', type: 'enum', values: ['octree', 'castellate', 'snap', 'features', 'split', 'layers'], description: 'The stop rule of SPEC-LIT §92.14: the stages up to and including STAGE run and the mesh that stage returned is written. "features" is a spelling of "snap". Hex-dominant only: refused on a kind "tet" config, whose stages run as one (§116.16).' },
      { name: '-tag', type: 'string', description: "This run's output is its own: the case directory and the mesh name each gain _NAME, so two runs of one config do not overwrite each other. NAME is a suffix, not a path." },
      { name: '-runId', type: 'string', description: "The run this mesh belongs to, recorded in the summary's identity block. 1 to 64 characters from [A-Za-z0-9._-]; without it OFGPU_RUN_ID is used, and without that the summary records run_id: null." },
      { name: '-schema', type: 'flag', description: 'Print the JSON Schema of the config to stdout and exit 0 (no config read; other arguments ignored).' },
      { name: '-check', type: 'path', description: 'Run the §92.3 quality gate on <caseDir>/constant/polyMesh with the config thresholds: measured summary + exit 0, or the refusal naming cells + exit 1.' },
      { name: '-dryRun', type: 'flag', description: 'Everything up to the surface summary, then exit 0 without attempting the meshing stages.' },
    ],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: ['foam'], restart: false, csv: false },
    longRunning: true,
    gpu: false,
    usageKind: 'usageFn',
  },
  {
    name: 'ofgpu-k-epsilon',
    source: 'src/bin/k_epsilon.rs',
    purpose: 'Solve the k and epsilon transport equations on a frozen velocity field (standard, realizable or RNG k-epsilon, chosen by the case).',
    summary: 'k-epsilon family on a frozen U (JSONC or OpenFOAM case).',
    kind: 'solver',
    positionals: [{ name: 'case', type: 'path', description: 'OpenFOAM case directory or a .jsonc case file.' }],
    flags: STEADY_TURB_FLAGS,
    accepts: ['foamDir', 'jsonc'],
    builds: ['kEpsilon', 'realizableKE', 'RNGkEpsilon', 'laminar'],
    residualStyle: 'kEpsilon',
    writes: { formats: ['foam', 'vtu', 'nvdb', 'vdb', 'usda'], restart: false, csv: false },
    longRunning: true,
    gpu: true,
    usageKind: 'usageFn',
  },
  {
    name: 'ofgpu-k-omega',
    source: 'src/bin/k_omega.rs',
    purpose: 'Solve k and omega (Wilcox 1988 k-omega) on a frozen velocity field. It computes no wall distance, so the SST family is not built here: run that with ofgpu-buoyant or ofgpu-lowmach (or ofgpu-vof in a two-phase case).',
    summary: 'Wilcox k-omega on a frozen U (OpenFOAM case directory).',
    kind: 'solver',
    positionals: [{ name: 'caseDir', type: 'path', description: 'OpenFOAM case directory.' }],
    flags: STEADY_TURB_FLAGS,
    accepts: ['foamDir'],
    builds: ['kOmega', 'laminar'],
    residualStyle: 'kOmega',
    writes: { formats: ['foam', 'vtu', 'nvdb', 'vdb', 'usda'], restart: false, csv: false },
    longRunning: true,
    gpu: true,
    usageKind: 'usageFn',
  },
  {
    name: 'ofgpu-sa',
    source: 'src/bin/sa.rs',
    purpose: 'Solve the Spalart-Allmaras nuTilda equation (and its DES/DDES/IDDES hybrids) on a frozen velocity field.',
    summary: 'Spalart-Allmaras (+ SA-background DES) on a frozen U.',
    kind: 'solver',
    positionals: [{ name: 'caseDir', type: 'path', description: 'OpenFOAM case directory.' }],
    flags: STEADY_TURB_FLAGS,
    accepts: ['foamDir'],
    builds: ['SpalartAllmaras', 'SpalartAllmarasDES', 'SpalartAllmarasDDES', 'SpalartAllmarasIDDES', 'laminar'],
    residualStyle: 'sa',
    writes: { formats: ['foam', 'vtu', 'nvdb', 'vdb', 'usda'], restart: false, csv: false },
    longRunning: true,
    gpu: true,
    usageKind: 'usageFn',
  },
  {
    name: 'ofgpu-plume',
    source: 'src/bin/plume.rs',
    purpose: 'Frozen-flow plume: k-epsilon (kEpsilon, buoyantKEpsilon, RNGkEpsilon, and without gravity realizableKE) with buoyancy production and a transported temperature T on a fixed flux (phi from disk, else potential flow); U and p are not solved. Steady or transient.',
    summary: 'Frozen-flow plume (k, epsilon, T; U held) — OpenFOAM case directory.',
    kind: 'solver',
    positionals: [{ name: 'caseDir', type: 'path', description: 'OpenFOAM case directory.' }],
    flags: [ITERS, FIXED_ITERS, CHECK, WRITE, NO_WRITE, GRAPH, END_TIME, DELTA_T, WRITE_INTERVAL, OUTER_ITERS, NO_POTENTIAL, INLET_PATCH, OUTLET_PATCH, PERMISSIVE],
    accepts: ['foamDir'],
    builds: ['kEpsilon', 'buoyantKEpsilon', 'RNGkEpsilon', 'realizableKE'],
    residualStyle: 'plume',
    writes: { formats: ['foam'], restart: false, csv: false },
    longRunning: true,
    gpu: true,
    usageKind: 'usageFn',
  },
  {
    name: 'ofgpu-buoyant',
    source: 'src/bin/buoyant.rs',
    purpose: 'General buoyant SIMPLE/PIMPLE solver with the coupled turbulence registry (every model there is: k-epsilon and k-omega families, SST, transition, SAS, LES, DES, and Spalart-Allmaras without gravity), pressure backends and restart.',
    summary: 'Coupled buoyant solver (SIMPLE/PIMPLE, any registry model, restart).',
    kind: 'solver',
    positionals: [{ name: 'caseDir', type: 'path', description: 'OpenFOAM case directory.' }],
    flags: [
      ITERS, FIXED_ITERS, CHECK, WRITE, NO_WRITE, GRAPH, END_TIME, DELTA_T, WRITE_INTERVAL, OUTER_ITERS,
      { name: '-nCorrectors', type: 'int', description: 'PIMPLE outer correctors per unit of work (default 2); overrides nOuterCorrectors.' },
      { name: '-backend', type: 'enum', values: ['auto', 'pbicgstab', 'fft', 'amgx', 'gamg'], default: 'auto', description: 'Pressure linear backend.' },
      { name: '-probe', type: 'flag', description: 'Print per-layer probes.' },
      NO_POTENTIAL, INLET_PATCH, OUTLET_PATCH, OUTPUT_LIST, RESTART_WRITE, RESTART_FROM, PERMISSIVE, MONITOR,
    ],
    accepts: ['foamDir'],
    builds: COUPLED_MODELS,
    gamg: 'p',
    cartesianMG: 'p',
    residualStyle: 'buoyant',
    writes: { formats: ['foam', 'vtu', 'nvdb', 'vdb', 'usda'], restart: true, csv: false },
    longRunning: true,
    gpu: true,
    usageKind: 'usageFn',
  },
  {
    name: 'ofgpu-vof',
    source: 'src/bin/vof.rs',
    purpose: 'Two-phase solver for a liquid and a gas (volume of fluid: interface compression, Zalesak FCT, surface tension, contact angles) with an adaptive time step. A tank can be moved by a given motion (`vof.motion`: roll, sway and so on, SPEC-LIT §20.13), the liquid can evaporate at the surface (`vof.phaseChange`), a cryogen can be stated by name (`vof.fluid` and `vof.pressure`, SPEC-LIT §20.20; the names are under ofgpu-ultrafast), which fills in the numbers of both phases at saturation where the case states none, a tank can be closed so that its gas has a pressure of its own that follows from the heat, with a vent (`vof.gasSpace`), and what is warm can rise (`vof.buoyancy`; both SPEC-LIT §20.21, with evaporation model InterfaceHeat), and temperature, Marangoni stress and a turbulence model (kEpsilon, realizableKE, kOmegaSST) are taken too. A run with a tank motion writes tankHistory.csv: the effective gravity, the liquid volume and centroid and the interface area of every step.',
    summary: 'Two-phase liquid and gas: dam break, sloshing in a moving tank, evaporation; adaptive dt.',
    kind: 'solver',
    positionals: [{ name: 'case', type: 'path', description: 'A .jsonc case file with a `vof` block, or an OpenFOAM case directory.' }],
    flags: [
      END_TIME, DELTA_T,
      { name: '-maxCo', type: 'float', description: 'Courant ceiling for the adaptive step.' },
      { name: '-maxDeltaT', type: 'time', description: 'Upper bound on the adaptive time step.' },
      WRITE_INTERVAL, NO_WRITE,
      { name: '-surge', type: 'flag', description: 'Report the Martin & Moyce surge-front position.' },
      { name: '-a', type: 'float', description: 'Initial column width (m).' },
      OUTPUT_LIST, RESTART_WRITE, RESTART_FROM,
      { name: '-reportEvery', type: 'int', description: 'Print a step line every N steps.' },
      { name: '-forceSplitDouble', type: 'flag', description: 'Single build only: evaluate the VOF face pressure/gravity force split in double precision, which cuts the ~1e-5 m/s spurious velocity f32 round-off leaves at a water/air density jump. A little slower; off by default; no effect in the f64 build (SPEC-LIT §120.7).' },
      { name: '-tankHistory', type: 'flag', description: 'Write tankHistory.csv (time, effective gravity, liquid volume and centroid, interface area, one row per step). A case with a tank motion writes it without the flag (SPEC-LIT §20.14).' },
      { name: '-graph', type: 'flag', description: 'Send each step to the card as one CUDA graph: the same numbers to the bit, sooner on a mesh of up to some hundred thousand cells or a card that other programs use. The program refuses it, and says why, in the single build and beside a turbulence closure, GAMG, ddt backward, nOuterCorrectors above 1, the Marangoni force, a closed tank or buoyancy (SPEC-LIT §81.16).' },
      { name: '-device', type: 'enum', values: ['gpu', 'cpu'], default: 'gpu', description: "The NVIDIA card, or the processor's cores, for a machine without a card or a case of a few thousand cells: the same kernels, slower than the card on larger meshes. cpu needs `cargo build --release` in cpu/ once, and takes no -graph (SPEC-LIT §81.18)." },
      { name: '-threads', type: 'int', description: 'With -device cpu alone: how many threads (default: the physical cores). The numbers are the same for any count.' },
      PERMISSIVE, MONITOR,
    ],
    accepts: ['foamDir', 'jsonc'],
    builds: ['laminar', 'kEpsilon', 'realizableKE', 'kOmegaSST'],
    caseBlock: 'vof',
    gamg: 'p_rgh',
    cartesianMG: 'p_rgh',
    residualStyle: 'vof',
    writes: { formats: ['foam', 'vtu', 'nvdb', 'vdb', 'usda'], restart: true, csv: true },
    longRunning: true,
    gpu: true,
    usageKind: 'usageFn',
  },
  {
    name: 'ofgpu-ultrafast',
    root: 'ultrafast-mode',
    source: 'src/main.rs',
    purpose: 'Fast sloshing solver for screening many conditions: the same .jsonc case with a `vof` block that ofgpu-vof reads, in single precision with schemes and a time step of its own, hundreds of times faster. Laminar, on a uniform box, or on a tank inside it (`vof.tank`); tank motion and evaporation with a surface layer law. It takes a cryogen by name (`vof.fluid`: nitrogen, parahydrogen, normalHydrogen, carbonDioxide, methane, oxygen; `vof.pressure`, Pa absolute) as ofgpu-vof does, and fills in the numbers of both phases at saturation from the same table; numbers in the case win. It closes a tank (`vof.gasSpace`: a gas pressure of its own that follows from the heat, with a vent) and has buoyancy (`vof.buoyancy`), as ofgpu-vof does, and it alone knows walls that heat comes through from outside (`T` with type externalConvection), that hold heat of their own (`wall`) or whose layer goes by its age (`layer`), and boiling at them (`vof.phaseChange.boiling` "poolBoiling", by a curve that measurements scatter round by a factor of two or three), without liquid that rises along the wall, and what waves that do not break mix into the warm layer (`vof.phaseChange.mixing` "waves", off unless stated; from small tanks and far too weak in the one gentle experiment it was not made from, untested in a ship\'s), and it alone writes the force and the moment on the tank, each wall and each baffle (`vof.loads` {about, patches}; tankLoads.csv) and the pressure at points of the walls (`vof.pressurePoints` [{name, position}]; tankPressures.csv), of which the largest value where a wave hits grows as the cells shrink and is no design figure; it refuses plates that part the tank into rooms unless each has an open side (a hole joins them); with evaporation it ends with the boil-off a day of that run, which holds for its motion and its age of the warm layer alone and is not the rate of a ship. `ofgpu-ultrafast fluid <name> <Pa>` prints the numbers of a fluid as JSON, `fluid` alone the list (the tank_fluid tool asks it). It has no surface tension and no turbulence model and refuses the Tanasawa and Schrage kinetics. Check a chosen condition with ofgpu-ultrafast-verify or ofgpu-vof (boiling and such walls with -fine alone, for ofgpu-vof has neither; a closed tank and buoyancy with -fine too, or with ofgpu-vof by itself, for the check does not compare the two there yet; the loads, the points and `mixing` are taken out for ofgpu-vof, and where waves did mix the layer the evaporated mass is not judged). Writes tankHistory.csv, the two tables above and .vti fields (+ .pvd).',
    summary: 'Fast sloshing screening on the ofgpu-vof case (single precision, seconds instead of minutes); verify before quoting.',
    kind: 'solver',
    positionals: [{ name: 'case', type: 'path', description: 'A .jsonc case file with a `vof` block.' }],
    flags: [
      { name: '-cells', type: 'int', count: 3, description: 'Another mesh for the same box: three numbers, nx ny nz. Not beside -coarsen.' },
      { name: '-coarsen', type: 'int', description: "1/N of the case's cells along each axis." },
      { name: '-maxCo', type: 'float', default: 2, description: 'Largest Courant number of a flow step.' },
      { name: '-endTime', type: 'time', description: 'Physical end time in seconds, instead of run.endTime.' },
      { name: '-out', type: 'path', description: 'Folder for the results (default: <case>_ultrafast beside the case).' },
      { name: '-write', type: 'time', description: 'Write the fields every DT seconds of physical time (default: at the end alone).' },
      { name: '-noWrite', type: 'flag', description: 'Write nothing, not even tankHistory.csv.' },
      { name: '-reportEvery', type: 'int', default: 100, description: 'Print a step line every N steps.' },
      { name: '-check', type: 'flag', description: 'Read the case, print what was read, and stop.' },
      { name: '-noGraph', type: 'flag', description: 'Launch the kernels one by one (slow; for tests).' },
      { name: '-device', type: 'enum', values: ['gpu', 'cpu'], default: 'gpu', description: "The NVIDIA card, or the processor's cores, for a machine without a card or a case of a few thousand cells: the same kernels, slower than the card on larger meshes. cpu needs `cargo build --release` in cpu/ once." },
      { name: '-threads', type: 'int', description: 'With -device cpu alone: how many threads (default: the physical cores).' },
    ],
    accepts: ['jsonc'],
    builds: ['laminar'],
    caseBlock: 'vof',
    onlyPrecision: 'single',
    outputSuffix: '_ultrafast',
    residualStyle: 'ultrafast',
    writes: { formats: [], restart: false, csv: true },
    longRunning: true,
    gpu: true,
    usageKind: 'constUsage',
  },
  {
    name: 'ofgpu-ultrafast-verify',
    root: 'ultrafast-mode',
    program: 'ofgpu-ultrafast',
    subcommand: 'verify',
    source: 'src/verify.rs',
    purpose: 'Check the fast solver on one case: runs ofgpu-ultrafast, then ofgpu-vof on the same case (-with ofgpu-vof; minutes to hours, with percent and time left), or the fast solver on finer cells (-fine), and compares the centroid path, volume, interface area and evaporation. Writes verify.md with a verdict and verify.csv. Once the surface breaks, the evaporated mass is judged at the end alone, by 25 %: both programs renew the layer by one law, so agreement there is that law stated twice, not a measured rate. Give exactly one of -with and -fine; boiling (vof.phaseChange.boiling) or a wall with externalConvection, "wall" or "layer" takes -fine alone, for ofgpu-vof has neither, and so does a closed tank (vof.gasSpace) or buoyancy, which ofgpu-vof runs by itself and this check does not hand it yet; `vof.loads` and `vof.pressurePoints` hinder neither. It ends with exit code 1 when the comparison is not whole; verify.md says why.',
    summary: 'Compare the fast sloshing solver with ofgpu-vof (or with itself on finer cells) and write verify.md with a verdict.',
    kind: 'analysis',
    positionals: [{ name: 'case', type: 'path', description: 'The .jsonc case file the fast solver ran.' }],
    flags: [
      { name: '-with', type: 'enum', values: ['ofgpu-vof'], program: true, description: 'Check against ofgpu-vof; the studio puts the path of the built program there.' },
      { name: '-fine', type: 'flag', description: 'Check against the fast solver itself on cells of 1/1.5 the size (a mesh check, not a second opinion).' },
      { name: '-until', type: 'time', description: 'Compare to this physical time in seconds, instead of run.endTime.' },
      { name: '-cells', type: 'int', count: 3, description: "The fast solver's mesh, nx ny nz (default: the case's)." },
      { name: '-accurateCells', type: 'int', count: 3, description: "ofgpu-vof's mesh, nx ny nz (default: the case's)." },
      { name: '-accurateCase', type: 'path', description: "ofgpu-vof's own case for the same tank. A case with vof.tank needs it: ofgpu-vof does not know that key." },
      { name: '-maxCo', type: 'float', default: 2, description: "The fast solver's largest Courant number." },
      { name: '-out', type: 'path', description: 'Folder for all of it (default: <case>_verify beside the case).' },
      { name: '-lang', type: 'enum', values: ['ko', 'en'], default: 'ko', description: "The report's language." },
      { name: '-device', type: 'enum', values: ['gpu', 'cpu'], default: 'gpu', description: 'As for ofgpu-ultrafast; of the fast solver alone: ofgpu-vof runs on the card here.' },
      { name: '-threads', type: 'int', description: 'With -device cpu alone: how many threads (default: the physical cores).' },
    ],
    accepts: ['jsonc'],
    builds: ['laminar'],
    caseBlock: 'vof',
    onlyPrecision: 'single',
    outputSuffix: '_verify',
    residualStyle: 'ultrafast',
    writes: { formats: [], restart: false, csv: true },
    longRunning: true,
    gpu: true,
    usageKind: 'constUsage',
  },
  {
    name: 'ofgpu-ultrafast-map',
    root: 'ultrafast-mode',
    program: 'ofgpu-ultrafast',
    subcommand: 'map',
    source: 'src/map.rs',
    purpose: 'Many conditions of one tank at once: runs ofgpu-ultrafast at every combination of ranges of its values, several side by side, and writes one row for each to map.csv, with map.md (the worst conditions, tables of two values, what the numbers do not hold for). A row whose `trust` is no is not to be quoted without its `warnings`; an empty figure is one the row does not have. The same command goes on after a stop: rows that are done are taken from map.jsonl. borPerDay is the mean of a short motion drawn out to a day, never the boil-off of a voyage.',
    summary: 'Run the fast sloshing solver over ranges of fill, motion and more, and write one row for each condition (map.csv, map.md).',
    kind: 'analysis',
    positionals: [{ name: 'case', type: 'path', description: 'The .jsonc case file whose values are varied.' }],
    flags: [
      { name: '-over', type: 'string', description: 'A value and what it takes, WHAT=from:to:step or WHAT=v1,v2,...; give it once for each value, every combination is run (10,000 at most). WHAT: fill (share of the tank, 0 to 1), surge|sway|heave|roll|pitch|yaw with .period (s) or .amplitude (m, or degrees; the case states that one harmonic), or a number by its place in the file (vof.pressure).' },
      { name: '-cells', type: 'int', count: 3, description: 'Another mesh for the same box, nx ny nz.' },
      { name: '-endTime', type: 'time', description: 'Physical end time of every run in seconds, instead of run.endTime.' },
      { name: '-maxCo', type: 'float', default: 2, description: 'Largest Courant number of a flow step.' },
      { name: '-out', type: 'path', description: 'Folder for all of it (default: <case>_map beside the case).' },
      { name: '-beside', type: 'int', default: 8, description: 'Runs side by side on the card.' },
      { name: '-histories', type: 'flag', description: "Keep each run's case, tankHistory.csv and loads in runs/<condition>/ (much disk for a large map)." },
      { name: '-verify', type: 'int', description: 'Solve the N rows that matter most again (the largest, the middle one, the one nearest to breaking, then the next largest), with one of -with and -fine.' },
      { name: '-with', type: 'enum', values: ['ofgpu-vof'], program: true, description: 'Solve them with ofgpu-vof; the studio puts the path of the built program there.' },
      { name: '-fine', type: 'flag', description: 'Solve them with the fast solver on cells of 1/1.5 the size (a mesh check, not a second opinion).' },
      { name: '-accurateCase', type: 'path', description: "ofgpu-vof's own case for the same tank; the values go into it too." },
      { name: '-lang', type: 'enum', values: ['ko', 'en'], default: 'ko', description: 'The language of map.md.' },
      { name: '-check', type: 'flag', description: 'Say how many runs it is and whether each can be run, and stop; needs no GPU.' },
      { name: '-device', type: 'enum', values: ['gpu', 'cpu'], default: 'gpu', description: 'As for ofgpu-ultrafast; on the processor the runs go one after the other, each with all threads.' },
      { name: '-threads', type: 'int', description: 'With -device cpu alone: how many threads (default: the physical cores).' },
    ],
    accepts: ['jsonc'],
    builds: ['laminar'],
    caseBlock: 'vof',
    onlyPrecision: 'single',
    outputSuffix: '_map',
    residualStyle: 'ultrafast',
    writes: { formats: [], restart: false, csv: true },
    longRunning: true,
    gpu: true,
    usageKind: 'constUsage',
  },
  {
    name: 'ofgpu-lowmach',
    source: 'src/bin/lowmach.rs',
    purpose: 'Low-Mach variable-density solver (SPEC-LIT §25/§26): sealed or open enclosures, heaters, species, reactions, radiation, parcels, moving meshes, wall heat transfer, with the coupled turbulence registry (every model there is).',
    summary: 'Low-Mach variable-density solver (JSONC case).',
    kind: 'solver',
    positionals: [{ name: 'case', type: 'path', description: 'A .jsonc case file (or OpenFOAM directory).' }],
    flags: [
      ITERS, CHECK, END_TIME, DELTA_T,
      { name: '-sealed', type: 'flag', description: 'Closed enclosure: thermodynamic pressure p0 evolves.' },
      { name: '-p0', type: 'float', description: 'Initial thermodynamic pressure in Pa.' },
      { name: '-heaterPower', type: 'float', description: 'Heater power in W.' },
      OUTPUT_LIST, WRITE_INTERVAL, WRITE_EVERY, RESTART_WRITE, RESTART_FROM,
      { name: '-rigidBody', type: 'path', description: 'Rigid-body file: the whole mesh moves as one six-degree-of-freedom rigid body driven by the flow and by jet thrusters (SPEC-LIT §161); transient and laminar only.' },
      { name: '-backend', type: 'enum', values: ['pbicgstab', 'amgx'], default: 'pbicgstab', description: "Who solves the pressure (SPEC-LIT §161.28). pbicgstab: the case's own entry for p. amgx: NVIDIA AMGX to the same tolerance, for a mesh that is no full box and has about a million cells or more; the program refuses it unless it was built with --features amgx and AMGX_DLL names the library. On a full box give p the preconditioner cartesianMG instead." },
      { name: '-pLog', type: 'path', description: 'Write one CSV row a pressure solve to this file: step, solve, backend, iterations, first and last residual, converged, seconds.' },
      { name: '-graph', type: 'flag', description: 'Send each step to the card as one CUDA graph: the same numbers to the bit, sooner, most of all up to some hundred thousand cells or on a card that others use. In time and steady. Refused by name in the single build and beside GAMG, -backend amgx, -pLog, a moving mesh, chemistry, dust, parcels, fvDOM, s2s, a thermostat, and models other than laminar, kEpsilon and kOmegaSST (SPEC-LIT §81.17).' },
      PERMISSIVE, MONITOR,
    ],
    accepts: ['jsonc', 'foamDir'],
    builds: COUPLED_MODELS,
    gamg: 'p',
    cartesianMG: 'p',
    residualStyle: 'lowmach',
    writes: { formats: ['foam', 'vtu', 'nvdb', 'vdb', 'usda'], restart: true, csv: false },
    longRunning: true,
    gpu: true,
    usageKind: 'usageFn',
  },
  {
    name: 'ofgpu-cht',
    source: 'src/bin/cht.rs',
    purpose: 'Multi-region conduction with conjugate interfaces, conjugate natural convection in a closed cavity (SPEC-LIT §46/§47, §59/§60), and - with a `mechanics` block on a solid region and `"run": {"mode": "stress"}` - the thermo-elastic displacement of §95 solved after the thermal solve (SPEC-LIT §96). The case\'s `output` block (`{"exact": {"format": "vtu"}}`) writes one real-point VTU per region under `<stem>_jsonc/VTK/<region>.vtu` with T (cell + point) and, for a mechanical region, u (cell + point), sigma (9 components), vonMises, sigmaPrincipal and magU.',
    summary: 'Conjugate heat transfer and thermal stress (JSONC case); one VTU per region, optional CSV.',
    kind: 'solver',
    positionals: [{ name: 'case', type: 'path', description: 'A .jsonc CHT case file.' }],
    flags: [
      { name: '-csv', type: 'path', description: 'Write interface/region results to this CSV.' },
      { name: '-history', type: 'path', description: 'Transient conduction only: a CSV with one line per region and time step (minimum, volume mean and maximum temperature; on a reacting region its power and state of charge; SPEC-LIT §163.10).' },
      { name: '-snapshots', type: 'path', requires: '-snapshotInterval', description: 'Transient conduction only: a folder for the temperature of every cell at t = 0 and then every -snapshotInterval seconds.' },
      { name: '-snapshotInterval', type: 'time', requires: '-snapshots', description: 'Seconds between two snapshots; given together with -snapshots or not at all.' },
    ],
    accepts: ['jsonc'],
    builds: ['laminar'],
    caseBlock: 'regions',
    residualStyle: 'cht',
    writes: { formats: ['vtu'], restart: false, csv: true },
    longRunning: true,
    gpu: true,
    usageKind: 'constUsage',
  },
  {
    name: 'ofgpu-compressible',
    source: 'src/bin/compressible.rs',
    purpose: 'Pressure-based all-speed compressible solver (SPEC-LIT §122 to §127), driven by nothing but the case: the gas is the JSONC `physics.compressible` block or an OpenFOAM case\'s constant/thermophysicalProperties. `ddt` steadyState or localEuler is a steady SIMPLE run, Euler or backward a transient PIMPLE run at the case\'s deltaT. It runs laminar or with SpalartAllmaras (which needs initial nuTilda and nut, §127.1), on one GPU; a case with a `dust` block may run kOmegaSST and a pressure vent (§158). It refuses by name what it does not have (every other turbulence model, decomposition, mesh motion, sources, a Boussinesq body force, non-Newtonian rheology; §122.4). Writes p (gauge, about pOperating), U, T, rho and Mach through the one output pipeline (§44).',
    summary: 'All-speed compressible solver, laminar or Spalart-Allmaras (JSONC case with physics.compressible, or OpenFOAM directory).',
    kind: 'solver',
    positionals: [{ name: 'case', type: 'path', description: 'A .jsonc case file with physics.compressible, or an OpenFOAM case directory with constant/thermophysicalProperties.' }],
    flags: [
      { name: '-iters', type: 'int', description: 'Steps (transient) or SIMPLE iterations (steady); default endTime/deltaT of the case.' },
      { name: '-reportEvery', type: 'int', default: 10, description: 'Print the last outer iteration\'s line every N steps (always on the first and the last step).' },
      OUTPUT_LIST,
      { name: '-writeInterval', type: 'time', description: 'Transient runs only: write every W seconds of physical time (SPEC-LIT §44.4).' },
      { name: '-writeEvery', type: 'int', description: 'Steady runs only: write every N iterations.' },
      { name: '-noWrite', type: 'flag', description: 'Write nothing, not even the final state.' },
      PERMISSIVE, MONITOR,
    ],
    accepts: ['jsonc', 'foamDir'],
    builds: ['laminar', 'SpalartAllmaras'],
    buildsWith: { dust: ['kOmegaSST'] },
    residualStyle: 'compressible',
    defaultField: 'Mach',
    writes: { formats: ['foam', 'vtu', 'nvdb', 'vdb', 'usda'], restart: false, csv: false },
    longRunning: true,
    gpu: true,
    usageKind: 'usageFn',
    compressible: true,
  },
  {
    name: 'ofgpu-datacentre',
    source: 'src/bin/datacentre.rs',
    purpose: 'Data-centre airflow: fans with performance curves, porous jumps, humid air, RCI/RTI/SHI/RHI metrics. After the last iteration it writes the mesh and the last state (U, p, T, phi, k, epsilon, nut, and Yv in a humid case) into <stem>_jsonc/; p is kinematic, m²/s² (SPEC-LIT §55.9).',
    summary: 'Data-centre airflow with fans and rack metrics (JSONC case).',
    kind: 'solver',
    positionals: [{ name: 'case', type: 'path', description: 'A .jsonc data-centre case file.' }],
    flags: [
      { name: '-json', type: 'path', description: 'Write the whole SPEC-LIT S55 report as one JSON document (schema "ofgpu-datacentre/1"): every metric, every caveat, the continuity closure and the fan operating points as fields.' },
      { name: '-run-id', type: 'string', description: 'The run id stamped into the -json document. Default: v_<compact UTC stamp of the start>.' },
      { name: '-csv', type: 'path', description: 'Write rack/fan metrics to this CSV.' },
      { name: '-write', type: 'string', description: 'Name of the folder the last fields go to, in <stem>_jsonc beside the case (default: the number of iterations).' },
      { name: '-noWrite', type: 'flag', description: 'Write no mesh and no fields.' },
      { name: '-schema', type: 'flag', description: 'Print the JSON Schema of the .dc.jsonc case format to stdout and exit 0 (no case read; other arguments ignored).' },
      PERMISSIVE,
    ],
    accepts: ['jsonc'],
    builds: ['kEpsilon'],
    caseBlock: 'room',
    residualStyle: 'datacentre',
    writes: { formats: ['foam'], restart: false, csv: true, json: true },
    longRunning: true,
    gpu: true,
    usageKind: 'constUsage',
  },
  {
    name: 'ofgpu-decompose',
    source: 'src/bin/decompose.rs',
    purpose: 'Partition a mesh (Hilbert, linear, round-robin) and verify partition-invariant reductions and distributed solves on one GPU.',
    summary: 'Mesh decomposition diagnostics.',
    kind: 'analysis',
    positionals: [{ name: 'case', type: 'path', description: 'OpenFOAM case directory or .jsonc case. Only its mesh is used; every other setting it states is named in a notice on stderr (SPEC-LIT 138.9).' }],
    flags: [
      { name: '-parts', type: 'list', default: '2,3,4', description: 'Part counts to try.' },
      { name: '-method', type: 'enum', values: ['hilbert', 'linear', 'roundrobin', 'all'], default: 'hilbert', description: 'Partitioner.' },
      { name: '-sweeps', type: 'int', default: 8, description: 'Jacobi sweeps per run.' },
      { name: '-alpha', type: 'float', default: 0.5, description: 'Under-relaxation factor.' },
      { name: '-quiet', type: 'flag', description: 'Print only the verdict.' },
    ],
    accepts: ['foamDir', 'jsonc'],
    builds: [],
    residualStyle: 'none',
    writes: { formats: [], restart: false, csv: false },
    longRunning: false,
    gpu: true,
    usageKind: 'constUsage',
  },
  {
    name: 'ofgpu-par',
    source: 'src/bin/par.rs',
    purpose: 'Run the halo, reduction and Krylov gates SPMD on a case\'s mesh, one rank per part on its own GPU handle, against the whole mesh bit for bit; the case\'s other settings are not used and are named in a notice (SPEC-LIT 138.8, 138.9).',
    summary: 'Parallel (SPMD) gate driver.',
    kind: 'analysis',
    positionals: [{ name: 'case', type: 'path', description: 'OpenFOAM case directory or .jsonc case. Only its mesh is used; every other setting it states is named in a notice on stderr (SPEC-LIT 138.9).' }],
    flags: [
      { name: '-np', type: 'list', default: '2,3,4', description: 'Ranks: a comma list of rank counts, one SPMD world per count (e.g. 2 or 2,3,4).' },
      { name: '-comm', type: 'enum', values: ['threads'], default: 'threads', description: 'Transport: threads, one process with one thread per rank. MPI is not offered: the driver refuses it until PAR-06 (deferred).' },
      { name: '-method', type: 'enum', values: ['hilbert', 'linear', 'roundrobin', 'all'], default: 'all', description: 'Partitioner.' },
      { name: '-sweeps', type: 'int', default: 8, description: 'Jacobi sweeps in the halo gate.' },
      { name: '-alpha', type: 'float', default: 0.5, description: 'Under-relaxation factor.' },
      { name: '-quiet', type: 'flag', description: 'Print only the gate lines and the verdict.' },
      { name: '-solve', type: 'enum', values: ['simple', 'restart'], description: 'Mode that reads no case; the studio puts it first on the command line. simple runs the decomposed-cavity gate of SPEC-LIT 139.4 (PAR-10c); restart runs the decomposed-I/O gate of SPEC-LIT 139.7 (PAR-15): write a processorN set, restart from it, reconstruct it, refuse a set from another P.' },
      { name: '-n', type: 'int', default: 64, description: 'Cells per side of the -solve or -bench cavity: default 64 for -solve simple, 16 for -solve restart and 32 for -bench.' },
      { name: '-iters', type: 'int', default: 5, description: 'For -solve restart, the steps before the restart write; for -bench, the timed steps.' },
      { name: '-dir', type: 'path', description: '-solve restart case directory the restart set is written to; the default <temp>/ofgpu-par-restart-<pid> is removed at the end.' },
      { name: '-bench', type: 'enum', values: ['strong', 'weak'], description: 'Mode that reads no case; the studio puts it first on the command line: measure the per-iteration time, the halo exchange latency L_ex and the allgather latency L_ag for the threads transport (SPEC-LIT 140, PAR-16). The efficiency is REFUSED when ranks > devices.' },
      { name: '-warm', type: 'int', default: 2, description: '-bench warm-up steps before timing.' },
      { name: '-exchanges', type: 'int', default: 100, description: '-bench timed halo exchanges.' },
      { name: '-json', type: 'path', description: '-bench writes the measurements as JSON to this file.' },
      { name: '-check', type: 'flag', description: 'Run every check the run makes before it opens a device (the refusal list of SPEC-LIT 139.10, the case loader, -np and -method), say what the run does, and name the case\'s unused settings. No device is opened.' },
      { name: '-backend', type: 'enum', values: ['pbicgstab', 'pcg'], description: 'The KRYLOV gate\'s solver: the one named runs alone; without the flag both PCG and PBiCGStab run. Anything else is refused by name (SPEC-LIT 139.10).' },
      { name: '-graph', type: 'flag', description: 'Capture the run in a CUDA graph; refused on the decomposed path (SPEC-LIT 139.10).' },
    ],
    accepts: ['foamDir', 'jsonc'],
    builds: [],
    residualStyle: 'none',
    writes: { formats: [], restart: false, csv: false },
    longRunning: false,
    gpu: true,
    usageKind: 'constUsage',
    runOptions: [{ key: 'ranksTransport', flags: ['-np', '-comm'] }],
  },
  {
    name: 'ofgpu-validate',
    source: 'src/bin/validate.rs',
    purpose: 'Run every validation gate (MMS, analytic solutions, published benchmarks) and print the pass/miss/open registry.',
    summary: 'Full validation suite (900+ gates, long).',
    kind: 'diagnostic',
    positionals: [],
    flags: [],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: [], restart: false, csv: false },
    longRunning: true,
    gpu: true,
    usageKind: 'none',
  },
  {
    name: 'ofgpu-bench',
    source: 'src/bin/bench.rs',
    purpose: 'Time the turbulence closure on a uniform box of the given size.',
    summary: 'Solver throughput benchmark on an nx ny nz box.',
    kind: 'bench',
    positionals: [
      { name: 'nx', type: 'int', description: 'Cells in x.' },
      { name: 'ny', type: 'int', description: 'Cells in y.' },
      { name: 'nz', type: 'int', description: 'Cells in z.' },
    ],
    flags: [ITERS, FIXED_ITERS, { name: '-model', type: 'string', description: 'Turbulence model name to benchmark.' }],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: [], restart: false, csv: false },
    longRunning: true,
    gpu: true,
    usageKind: 'none',
  },
  {
    name: 'ofgpu-graph-bench',
    source: 'src/bin/graph_bench.rs',
    purpose: 'Compare eager kernel launches against a captured CUDA graph.',
    summary: 'CUDA-graph launch benchmark.',
    kind: 'bench',
    positionals: [],
    flags: [],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: [], restart: false, csv: false },
    longRunning: true,
    gpu: true,
    usageKind: 'inline',
  },
  {
    name: 'ofgpu-dispatch-bench',
    source: 'src/bin/dispatch_bench.rs',
    purpose: 'Measure kernel dispatch overhead.',
    summary: 'Kernel dispatch benchmark.',
    kind: 'bench',
    positionals: [],
    flags: [],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: [], restart: false, csv: false },
    longRunning: false,
    gpu: true,
    usageKind: 'none',
  },
  {
    name: 'ofgpu-probe',
    source: 'src/bin/probe.rs',
    purpose: 'Toolchain vertical slice: load a kernel, run it, compare bit-for-bit. Prints the device name.',
    summary: 'GPU self-test (device name, precision).',
    kind: 'diagnostic',
    positionals: [],
    flags: [],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: [], restart: false, csv: false },
    longRunning: false,
    gpu: true,
    usageKind: 'none',
  },
  {
    name: 'ofgpu-regions',
    source: 'src/bin/regions.rs',
    purpose: 'The region layout of docs/10 §C: `split <polyMeshDir> <outDir> [-fluid <zone>]` turns one polyMesh with cellZones into one polyMesh per zone plus regions.json (R7); `check <regions.json>` prints the layout and solver pairing reports and refuses a layout that breaks R1-R6; `list <regions.json>` lists the regions.',
    summary: 'Region layout: split a zoned polyMesh, check or list a regions.json.',
    kind: 'mesh',
    positionals: [
      { name: 'command', type: 'enum', values: ['split', 'check', 'list'], description: 'split | check | list' },
      { name: 'input', type: 'path', description: 'polyMesh directory (split) or regions.json (check, list)' },
      { name: 'outDir', type: 'path', optional: true, description: 'Output directory (split only)' },
    ],
    flags: [{ name: '-fluid', type: 'string', description: 'split: the cellZone that is the fluid region (the others are solids).' }],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: ['foam'], restart: false, csv: false },
    longRunning: false,
    gpu: false,
    usageKind: 'constUsage',
  },
  {
    name: 'ofgpu-sample',
    source: 'src/bin/sample.rs',
    purpose: 'The post-processing sampler the published fluid gates of SPEC-LIT §110 record their measurements with; it reads a written time and never solves. `column <case> <time> <axis> <c1> <c2> [-at v1,v2,...] [-mean]` prints the cells whose centres lie on the line along <axis> through (c1, c2) - coordinate, Ux Uy Uz, T when present, cell volume - sorted along <axis>; `wall <case> <time> <patch> <axis>` prints every face of <patch> sorted along <axis> with its owner-cell velocity and distance, then every sign change of the owner-cell <axis> velocity as a crossing (the reattachment search of Gate 110-B). <case> is a .jsonc case file or an OpenFOAM case directory, passed as a positional after the subcommand (not as casePath); fields come from its output root /<time>/U and /T. `volume <case> <time|latest>` writes the volume files a run would have written at that time, without solving (SPEC-LIT §117.11): every volScalarField and volVectorField of the time directory through the writers of the run itself, on the Cartesian cells of a uniform box or on the §117.3-117.4 lattice of any other polyMesh, whose report (fluid fraction included) is printed.',
    summary: 'Sample a cell column or a wall patch from a written time (SPEC-LIT §110 gates), or write its volume files (SPEC-LIT §117.11).',
    kind: 'analysis',
    positionals: [
      { name: 'command', type: 'enum', values: ['column', 'wall', 'volume'], description: 'column | wall | volume' },
      { name: 'case', type: 'path', description: 'A .jsonc case file or an OpenFOAM case directory' },
      { name: 'time', type: 'string', description: 'The written time directory to read, e.g. 2000' },
      { name: 'axisOrPatch', type: 'string', description: 'column: the axis x|y|z; wall: the patch name' },
      { name: 'c1OrAxis', type: 'string', description: 'column: <c1>, the first non-axis coordinate (x-y-z order, axis omitted); wall: the axis x|y|z' },
      { name: 'c2', type: 'string', optional: true, description: 'column only: <c2>, the second non-axis coordinate' },
    ],
    flags: [
      { name: '-at', type: 'list', description: "column: stations along <axis>, comma separated, each linearly interpolated between the two nearest cell centres; a station outside the column's range is refused." },
      { name: '-mean', type: 'flag', description: 'column: also print the cell-volume-weighted mean of each column.' },
      { name: '-vdb', type: 'flag', description: 'volume: write OpenVDB (.vdb); replaces the format of the case output.visualisation block.' },
      { name: '-nvdb', type: 'flag', description: 'volume: write NanoVDB (.nvdb).' },
      { name: '-usda', type: 'flag', description: 'volume: write the USD stage (.usda) that references the volume files.' },
      { name: '-lattice', type: 'string', description: 'volume: the whole output.visualisation.lattice block as JSON, e.g. {"voxel": 0.01, "box": [...]} (SPEC-LIT §117.3-117.4).' },
      { name: '-fields', type: 'list', description: 'volume: the fields to write, comma separated (default: the selection of the case, else every field of the time directory).' },
      { name: '-precision', type: 'enum', values: ['fp32', 'fp16'], description: 'volume: the voxel precision.' },
      { name: '-freestream', type: 'float', description: 'volume: print the median U.x over the fluid voxels of the xMax plane of the lattice and |median - Ux| / |Ux| against this Ux.' },
      { name: '-out', type: 'path', description: 'volume: output directory (default <output root>/volume_<time>).' },
      { name: '-stem', type: 'string', default: 'volume', description: 'volume: file stem, VDB/<stem>_000000.vdb|.nvdb and <stem>.usda.' },
      { name: '-isaac', type: 'flag', description: 'volume: the Isaac profile of SPEC-LIT §117.9; refused by name in this build, which has no Isaac profile.' },
    ],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: [], restart: false, csv: false },
    longRunning: false,
    gpu: false,
    usageKind: 'usageFn',
  },
]

export const BINARY_NAMES = BINARIES.map((b) => b.name)

/**
 * Script pipelines a client can start beside the ofgpu-* binaries. They are
 * not Cargo [[bin]] targets, so they stay out of BINARIES (the server's sync
 * test pins that list to rust/Cargo.toml) and out of BINARY_NAMES (a .cmd is
 * not something findBinary would ever see). dispatch() runs them through the
 * shell; everything else - validation, queueing, the streamed log - is the
 * ordinary run path.
 */
export const PIPELINES: BinarySpec[] = [
  {
    name: 'mesh-step',
    source: 'tools/mesh/run_step_mesh.cmd',
    purpose: 'Run the STEP -> Gmsh meshing pipeline (tools/mesh/step_mesh.py via run_step_mesh.cmd): one JSON config in, a Gmsh 4.1 mesh, a binary .vtk and a summary JSON out, checkpointed per stage. Stage banners stream to the run log as they happen.',
    summary: 'STEP pipeline: one JSON config to a Gmsh mesh + summary, checkpointed, banners in the log.',
    kind: 'mesh',
    positionals: [{ name: 'config', type: 'path', description: 'Pipeline JSON config (see tools/mesh/examples/); read from the workspace, so pass a workspace path.' }],
    flags: [
      { name: '--from-checkpoint', type: 'flag', description: 'Start from the saved pool checkpoint (work/<name>_pools.brep), skipping the boolean work.' },
      { name: '--stop-after-checkpoint', type: 'flag', description: 'Stop after the checkpoint stage; the next run can reuse it with --from-checkpoint.' },
      { name: '--tag', type: 'string', description: 'Suffix for this run: outputs and the mesh name gain _NAME, so two runs of one config do not overwrite each other.' },
      { name: '--run-id', type: 'string', description: 'The run this mesh belongs to, recorded in the summary identity block (1 to 64 characters from [A-Za-z0-9._-]); OFGPU_RUN_ID is the fallback.' },
      { name: '--dry-run', type: 'flag', description: 'Stop after the cut and print volumes, masses, surface counts and ground heights without meshing.' },
    ],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: [], restart: false, csv: false },
    longRunning: true,
    gpu: false,
    usageKind: 'none',
    pipeline: true,
  },
  {
    name: 'geom-tool',
    source: 'tools/geom/geom_tool.py',
    purpose: 'Run the geometry tool (tools/geom/geom_tool.py, gmsh) on a STEP/BREP/XAO/IGES/STL file: info lists the solids as JSON (tags, names, materials, CAD volumes), export writes the file back by extension (.step/.brep/.xao as solids, .stl as a binary surface mesh), edit applies an ops JSON and writes --out.',
    summary: 'Geometry tool: info, export and edit on a CAD file (solid list JSON, STL surface mesh, ops JSON).',
    kind: 'mesh',
    positionals: [
      { name: 'command', type: 'enum', values: ['info', 'export', 'edit'], description: 'info lists the solids of a STEP/BREP/XAO file (surfaces for IGES, discrete surfaces for STL); export writes it by extension (mm STEP, BREP, XAO, or a binary STL surface mesh); edit applies an ops JSON and writes --out' },
      { name: 'file', type: 'path', description: 'The geometry file (workspace path)' },
    ],
    flags: [
      { name: '--json', type: 'path', description: 'info: write the solid list as JSON here (file only, never stdout)' },
      { name: '--out', type: 'path', description: 'export/edit: the output file; the extension picks the format' },
      { name: '--ops', type: 'path', description: 'edit: the ops JSON (version 1, fourteen op names)' },
      { name: '--scale', type: 'float', description: 'File units to metres (default by extension: STEP/IGES 0.001, BREP/XAO/STL 1.0); must be > 0' },
      { name: '--stl-size', type: 'float', description: 'export to .stl: surface-mesh size in metres (default: bounding-box diagonal / 20)' },
    ],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: [], restart: false, csv: false },
    longRunning: false,
    gpu: false,
    usageKind: 'none',
    pipeline: true,
  },
  {
    name: 'regions-from-msh',
    source: 'tools/mesh/regions_from_msh.py',
    purpose: 'Split a Gmsh 4.1 mesh with named volumes (a step_mesh.py run with regions.solids) into docs/10 §C\'s region layout: one polyMesh per volume under <outDir>/<region>/polyMesh, the regions.json manifest beside them, and the fluid/solid interface pairs written as <this>_to_<other> patches (R1-R6).',
    summary: 'Region layout: a Gmsh mesh with named volumes to regions.json + one polyMesh per region.',
    kind: 'mesh',
    positionals: [
      { name: 'msh', type: 'path', description: 'Gmsh 4.1 mesh with named volumes (a step_mesh.py run with regions.solids)' },
      { name: 'outDir', type: 'path', description: 'Layout directory: regions.json + <region>/polyMesh per volume' },
    ],
    flags: [
      { name: '--fluid', type: 'string', description: 'Which volume is the fluid (default: the one named fluid; "none" for a solid-only layout)' },
      { name: '--material', type: 'string', repeatable: true, description: 'REGION=NAME, recorded in regions.json' },
      { name: '--units', type: 'string', description: 'regions.json units (default m)' },
      { name: '--tolerance', type: 'float', description: 'Interface pairing tolerance written to regions.json (default 1e-9)' },
      { name: '--overwrite', type: 'flag', description: 'Replace an outDir that already holds regions.json' },
    ],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: [], restart: false, csv: false },
    longRunning: true,
    gpu: false,
    usageKind: 'none',
    pipeline: true,
  },
  {
    name: 'autonomy-campaign',
    source: 'tools/autonomy/campaign.py',
    purpose: 'Run an autonomous mesh-setup campaign (tools/autonomy/campaign.py, docs/15): for every geometry of a manifest it repairs and fingerprints the surface, builds attempt 1 from the setup rules under the preflight veto, meshes it with ofgpu-automesher on the CPU, scores it and applies bounded remedies, appending one autonomy-attempt/1 row per attempt to <out>/attempts.jsonl and one end record per geometry to geometries.jsonl, then summary.json. Always pass --run. Exits 0 when the campaign completes and 2 with "campaign: <why>" on a refusal; the held-out manifest (test) is refused outside mode evaluate. Read what it wrote with autonomy_attempts.',
    summary: 'Autonomy campaign: mesh-setup attempts over a manifest, rows in <out>/attempts.jsonl (read them with autonomy_attempts).',
    kind: 'mesh',
    positionals: [],
    flags: [
      { name: '--run', type: 'flag', description: 'Run the campaign; always pass it (without it the script refuses).' },
      { name: '--manifest', type: 'string', description: 'tuning, test (the sealed held-out split: mode evaluate only) or a manifest JSONL file' },
      { name: '--mode', type: 'enum', values: ['b0-template', 'b0-lhs', 'rules', 'rules+prior', 'rules+opt', 'full', 'evaluate'], description: 'Who decides the attempts; evaluate runs --system on the held-out split' },
      { name: '--out', type: 'path', description: 'The campaign directory it writes (campaign.json, attempts.jsonl, geometries.jsonl, summary.json); its basename is the default run id' },
      { name: '--system', type: 'enum', values: ['b0-template', 'b0-lhs', 'rules', 'rules+prior', 'rules+opt', 'full'], description: 'Mode evaluate only: the system under test' },
      { name: '--ablate', type: 'list', values: ['preflight', 'remedies'], description: 'Comma list of layers to switch off (never on a baseline system)' },
      { name: '--run-id', type: 'string', description: 'Campaign id recorded in every row (1 to 64 characters from [A-Za-z0-9._-]); default the basename of --out' },
      { name: '--tag', type: 'string', description: 'A name recorded in the campaign header' },
      { name: '--streams', type: 'int', description: 'Concurrent mesher processes, 1..6 (the house cap while the solver owns the machine)' },
      { name: '--timeout', type: 'float', description: 'Seconds one mesher attempt may run before it is killed (default 3600)' },
      { name: '--probe-timeout', type: 'float', description: 'Seconds the octree cost probe may run (default 900)' },
      { name: '--audit-mod', type: 'int', description: 'Audit every Nth attempt: re-gate with -check and re-run for an equal content hash (default 10)' },
      { name: '--ids', type: 'string', description: 'Comma list of geometry ids: only these rows of the manifest' },
      { name: '--limit', type: 'int', description: 'Only the first N geometries of the manifest' },
      { name: '--binary', type: 'path', description: 'The ofgpu-automesher executable (default the release build)' },
      { name: '--resume', type: 'flag', description: 'Continue an interrupted campaign in the same --out' },
      { name: '--quiet', type: 'flag', description: 'No per-geometry console lines' },
    ],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: [], restart: false, csv: false },
    longRunning: true,
    gpu: false,
    usageKind: 'none',
    pipeline: true,
  },
  {
    name: 'autonomy-preflight',
    source: 'tools/autonomy/preflight.py',
    purpose: 'Check one automesher config against the L0 preflight of the autonomous mesh setup (tools/autonomy/preflight.py, docs/15 section C): the STL closed and consistently wound, the quality block byte-equal to the reference, no forbidden flag, every knob on the whitelist and in range, the non-orthogonality floor, the y+ window and first-layer thickness, the domain margin and, with --octree-probe, the cell budget. Prints one pass/refuse/abstain line per check naming its rule id (the autonomy-preflight/1 JSON with --json), then PREFLIGHT PASS or PREFLIGHT REFUSED: <rule ids>. Exits 0 on a pass, 3 on a refusal, 2 on a caller error. Relative STL paths resolve against the working directory. It writes no file.',
    summary: 'Autonomy preflight: the L0 checks on one automesher config, each named by rule id (exit 0 pass, 3 refused).',
    kind: 'mesh',
    positionals: [{ name: 'config', type: 'path', description: 'The automesher config JSON to check (workspace path)' }],
    flags: [
      { name: '--edits', type: 'path', description: 'A JSON file holding the edit list [{pointer, from, to}] that produced the config; every pointer is checked against the knob whitelist' },
      { name: '--arg', type: 'string', repeatable: true, description: 'One mesher command-line argument the config would run with, checked for forbidden flags such as -permissive' },
      { name: '--flow', type: 'path', description: 'A FlowSpec JSON (u_ref_m_s, l_ref_m, nu_m2_s) for the y+ window check' },
      { name: '--fingerprint', type: 'path', description: 'The geometry fingerprint JSON (tools/autonomy/features.py) for the y+ and thickness checks' },
      { name: '--h-wall-min', type: 'float', description: 'The measured shortest wall edge in metres, in place of the castellated prediction' },
      { name: '--octree-probe', type: 'flag', description: 'Run the mesher to the octree stage in a temporary directory and check n_leaves against the cell budget' },
      { name: '--snap-probe', type: 'flag', description: 'Run the mesher to the snap stage in a temporary directory and use its shortest wall edge' },
      { name: '--binary', type: 'path', description: 'The ofgpu-automesher executable the probes run (default the release build)' },
      { name: '--json', type: 'flag', description: 'Print the autonomy-preflight/1 result as JSON before the verdict line' },
    ],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: [], restart: false, csv: false },
    longRunning: false,
    gpu: false,
    usageKind: 'none',
    pipeline: true,
  },
  {
    name: 'cad-loop',
    source: 'tools/cad/loop.py',
    purpose:
      "Walk an initialised CAD study (docs/16 §D S3-S11, the stub evaluator) in the run log: the loop re-derives every row from the study's own inputs, prints one decision/eval line per step and one canonical JSON line last. run walks to the next rest point - attended it stops when the ladder asks for an LLM consult, --unattended runs on to the stop and the L2 confirmation; status reads the rows only; replay re-derives every row and reports the first mismatch. init stays with cad_evaluate, which always passes --registry.",
    summary: 'CAD study loop: run/status/replay of one initialised study (stub evaluator), one JSON line last.',
    kind: 'analysis',
    positionals: [
      {
        name: 'verb',
        type: 'enum',
        values: ['run', 'status', 'replay'],
        description: 'run walks the study to its next rest point; status reads the rows only; replay re-derives every row and reports the first mismatch',
      },
      { name: 'study', type: 'path', description: 'The study directory cad/<study_id>/study (workspace path)' },
    ],
    flags: [
      { name: '--registry', type: 'path', description: 'Always cad/studies.jsonl, the registry cad_evaluate initialised the study with' },
      { name: '--unattended', type: 'flag', description: 'run only: the ladder LLM-consult pause does not stop the walk' },
    ],
    accepts: [],
    builds: [],
    residualStyle: 'none',
    writes: { formats: [], restart: false, csv: false },
    longRunning: true,
    gpu: false,
    usageKind: 'none',
    pipeline: true,
  },
]

export function getBinary(name: string): BinarySpec | undefined {
  return BINARIES.find((b) => b.name === name) ?? PIPELINES.find((b) => b.name === name)
}

// ---------------------------------------------------------------------------
// Models and the pick-lists
// ---------------------------------------------------------------------------

export type ModelFamily = 'RAS' | 'LES' | 'DES' | 'transition' | 'laminar'

export interface ModelSpec {
  /** The solver's first spelling of the model (rust/src/models/registry.rs). */
  name: string
  family: ModelFamily
  title: string
  equations: string[]
  /** Drivers that build this model, in preference order. */
  drivers: string[]
  /** `turbulence.kind` this model is read under; the detached-eddy hybrids are LES. */
  kind: 'RAS' | 'LES'
  /** Extra requirements the validator checks. */
  requires: { wallTreatment?: 'lowRe'; initial?: string[] }
  specRef: string
  notes: string
  /** Other spellings the solver takes for the same model. */
  aliases?: string[]
}

export const MODELS: ModelSpec[] = [
  { name: 'kEpsilon', family: 'RAS', title: 'Standard k-epsilon', equations: ['k', 'epsilon'], drivers: ['ofgpu-k-epsilon', 'ofgpu-plume', 'ofgpu-buoyant', 'ofgpu-lowmach', 'ofgpu-vof', 'ofgpu-datacentre'], kind: 'RAS', requires: { initial: ['k', 'epsilon'] }, specRef: '§6.1', notes: 'Launder & Spalding 1974 coefficients.', aliases: ['KEpsilon'] },
  { name: 'realizableKE', family: 'RAS', title: 'Realizable k-epsilon', equations: ['k', 'epsilon'], drivers: ['ofgpu-k-epsilon', 'ofgpu-buoyant', 'ofgpu-lowmach', 'ofgpu-plume', 'ofgpu-vof'], kind: 'RAS', requires: { initial: ['k', 'epsilon'] }, specRef: '§40', notes: 'C_mu is a field; refuses standard-model coefficients like C1. The buoyant drivers refuse it in a case with gravity (§40.5).', aliases: ['RealizableKE'] },
  { name: 'RNGkEpsilon', family: 'RAS', title: 'RNG k-epsilon', equations: ['k', 'epsilon'], drivers: ['ofgpu-k-epsilon', 'ofgpu-buoyant', 'ofgpu-lowmach', 'ofgpu-plume'], kind: 'RAS', requires: { initial: ['k', 'epsilon'] }, specRef: '§41', notes: 'Diffusivity alpha (nu + nu_t).', aliases: ['RNGKEpsilon'] },
  { name: 'buoyantKEpsilon', family: 'RAS', title: 'Standard k-epsilon with buoyancy production', equations: ['k', 'epsilon'], drivers: ['ofgpu-buoyant', 'ofgpu-lowmach', 'ofgpu-plume'], kind: 'RAS', requires: { initial: ['k', 'epsilon'] }, specRef: '§165.1', notes: 'Only in a case with gravity: it is kEpsilon with the buoyancy production G_b, and is refused without it.' },
  { name: 'LaunderSharmaKE', family: 'RAS', title: 'Launder-Sharma low-Re k-epsilon', equations: ['k', 'epsilon'], drivers: ['ofgpu-buoyant', 'ofgpu-lowmach'], kind: 'RAS', requires: { wallTreatment: 'lowRe', initial: ['k', 'epsilon'] }, specRef: '§33', notes: 'Needs wallTreatment lowRe and a wall-resolving mesh.' },
  { name: 'kOmega', family: 'RAS', title: 'Wilcox k-omega (1988)', equations: ['k', 'omega'], drivers: ['ofgpu-k-omega', 'ofgpu-buoyant', 'ofgpu-lowmach'], kind: 'RAS', requires: { initial: ['k', 'omega'] }, specRef: '§6.2', notes: '', aliases: ['KOmega'] },
  { name: 'kOmega2006', family: 'RAS', title: 'Wilcox k-omega (2006)', equations: ['k', 'omega'], drivers: ['ofgpu-lowmach', 'ofgpu-buoyant'], kind: 'RAS', requires: { initial: ['k', 'omega'] }, specRef: '§143', notes: 'Only with gravity (0 0 0): it has no buoyancy production (§143.4).', aliases: ['KOmega2006'] },
  { name: 'kOmegaSST', family: 'RAS', title: 'Menter k-omega SST', equations: ['k', 'omega'], drivers: ['ofgpu-buoyant', 'ofgpu-lowmach', 'ofgpu-vof'], kind: 'RAS', requires: { initial: ['k', 'omega'] }, specRef: '§6.3', notes: 'Blending functions F1/F2. Not in ofgpu-k-omega, which computes no wall distance. ofgpu-compressible runs it only beside a dust block (§158.6).', aliases: ['KOmegaSST'] },
  { name: 'kOmegaSSTSAS', family: 'RAS', title: 'k-omega SST-SAS (scale-adaptive)', equations: ['k', 'omega'], drivers: ['ofgpu-buoyant', 'ofgpu-lowmach'], kind: 'RAS', requires: { initial: ['k', 'omega'] }, specRef: '§164', notes: 'Resolves unsteady motion where the mesh and the time step allow it.' },
  { name: 'kOmegaSSTLM', family: 'transition', title: 'k-omega SST-LM (Langtry-Menter transition)', equations: ['k', 'omega', 'gamma', 'ReThetat'], drivers: ['ofgpu-buoyant', 'ofgpu-lowmach'], kind: 'RAS', requires: { initial: ['k', 'omega', 'gamma', 'ReThetat'] }, specRef: '§88/§89', notes: 'Only with gravity (0 0 0).' },
  { name: 'kOmegaSSTGamma', family: 'transition', title: 'k-omega SST gamma (2015 transition)', equations: ['k', 'omega', 'gamma'], drivers: ['ofgpu-buoyant', 'ofgpu-lowmach'], kind: 'RAS', requires: { initial: ['k', 'omega', 'gamma'] }, specRef: '§90/§91', notes: 'Only with gravity (0 0 0). Galilean invariant, unlike kOmegaSSTLM.' },
  { name: 'SpalartAllmaras', family: 'RAS', title: 'Spalart-Allmaras', equations: ['nuTilda'], drivers: ['ofgpu-sa', 'ofgpu-lowmach', 'ofgpu-buoyant', 'ofgpu-compressible'], kind: 'RAS', requires: { initial: ['nuTilda'] }, specRef: '§56', notes: 'In the coupled drivers only with gravity (0 0 0): it has no k equation for the buoyancy production (§56.8). ofgpu-compressible also needs initial nut (§127.1).', aliases: ['SpalartAllmarras'] },
  { name: 'SpalartAllmarasDES', family: 'DES', title: 'SA-DES97', equations: ['nuTilda'], drivers: ['ofgpu-sa', 'ofgpu-lowmach', 'ofgpu-buoyant'], kind: 'LES', requires: { initial: ['nuTilda'] }, specRef: '§57', notes: 'turbulence.kind LES, three-dimensional meshes. In the coupled drivers only with gravity (0 0 0): it has no k equation for the buoyancy production (§56.8).' },
  { name: 'SpalartAllmarasDDES', family: 'DES', title: 'SA-DDES', equations: ['nuTilda'], drivers: ['ofgpu-sa', 'ofgpu-lowmach', 'ofgpu-buoyant'], kind: 'LES', requires: { initial: ['nuTilda'] }, specRef: '§57', notes: 'turbulence.kind LES, three-dimensional meshes. In the coupled drivers only with gravity (0 0 0): it has no k equation for the buoyancy production (§56.8).' },
  { name: 'SpalartAllmarasIDDES', family: 'DES', title: 'SA-IDDES', equations: ['nuTilda'], drivers: ['ofgpu-sa', 'ofgpu-lowmach', 'ofgpu-buoyant'], kind: 'LES', requires: { initial: ['nuTilda'] }, specRef: '§57', notes: 'turbulence.kind LES, three-dimensional meshes. In the coupled drivers only with gravity (0 0 0): it has no k equation for the buoyancy production (§56.8).' },
  { name: 'kOmegaSSTDES', family: 'DES', title: 'SST-DES', equations: ['k', 'omega'], drivers: ['ofgpu-buoyant', 'ofgpu-lowmach'], kind: 'LES', requires: { initial: ['k', 'omega'] }, specRef: '§57', notes: 'turbulence.kind LES, three-dimensional meshes.' },
  { name: 'kOmegaSSTDDES', family: 'DES', title: 'SST-DDES', equations: ['k', 'omega'], drivers: ['ofgpu-buoyant', 'ofgpu-lowmach'], kind: 'LES', requires: { initial: ['k', 'omega'] }, specRef: '§57', notes: 'turbulence.kind LES, three-dimensional meshes.' },
  { name: 'kOmegaSSTIDDES', family: 'DES', title: 'SST-IDDES', equations: ['k', 'omega'], drivers: ['ofgpu-buoyant', 'ofgpu-lowmach'], kind: 'LES', requires: { initial: ['k', 'omega'] }, specRef: '§57', notes: 'turbulence.kind LES, three-dimensional meshes.' },
  { name: 'Smagorinsky', family: 'LES', title: 'Smagorinsky LES', equations: [], drivers: ['ofgpu-buoyant', 'ofgpu-lowmach'], kind: 'LES', requires: {}, specRef: '§30', notes: 'Werner-Wengle wall model by default.', aliases: ['smagorinsky'] },
  { name: 'WALE', family: 'LES', title: 'WALE LES', equations: [], drivers: ['ofgpu-buoyant', 'ofgpu-lowmach'], kind: 'LES', requires: {}, specRef: '§30', notes: '', aliases: ['Wale'] },
  { name: 'Deardorff', family: 'LES', title: 'Deardorff LES', equations: [], drivers: ['ofgpu-buoyant', 'ofgpu-lowmach'], kind: 'LES', requires: {}, specRef: '§6.5', notes: 'Algebraic subgrid viscosity.' },
  { name: 'Vreman', family: 'LES', title: 'Vreman LES', equations: [], drivers: ['ofgpu-buoyant', 'ofgpu-lowmach'], kind: 'LES', requires: {}, specRef: '§162.1', notes: 'No subgrid viscosity in a pure shear layer.' },
  { name: 'Sigma', family: 'LES', title: 'Sigma LES', equations: [], drivers: ['ofgpu-buoyant', 'ofgpu-lowmach'], kind: 'LES', requires: {}, specRef: '§162.2', notes: 'From the singular values of the velocity gradient.' },
  { name: 'kEqn', family: 'LES', title: 'Yoshizawa one-equation subgrid LES', equations: ['k'], drivers: ['ofgpu-buoyant', 'ofgpu-lowmach'], kind: 'LES', requires: { initial: ['k'] }, specRef: '§162.4', notes: 'Transports the subgrid k.' },
  { name: 'laminar', family: 'laminar', title: 'Laminar (no closure)', equations: [], drivers: ['ofgpu-k-epsilon', 'ofgpu-k-omega', 'ofgpu-sa', 'ofgpu-buoyant', 'ofgpu-lowmach', 'ofgpu-vof', 'ofgpu-ultrafast', 'ofgpu-cht', 'ofgpu-compressible'], kind: 'RAS', requires: {}, specRef: '§5', notes: 'nu_t frozen at zero.' },
]

/** The model a case names, by any spelling the solver takes. */
export function getModel(name: string): ModelSpec | undefined {
  return MODELS.find((m) => m.name === name || m.aliases?.includes(name))
}

/** Static pick-lists. The server overwrites the enum-backed ones from docs/schema/case-1.json at startup. */
export const PICK_LISTS = {
  turbulenceKinds: ['RAS', 'LES'],
  wallTreatments: ['standard', 'spalding', 'rough', 'lowRe'],
  algorithms: ['SIMPLE', 'PISO', 'PIMPLE'],
  meshKinds: ['cartesian', 'polymesh'],
  // PatchPresetKind of docs/schema/case-1.json; farfield and supersonicInlet need physics.compressible
  patchKinds: ['wall', 'inlet', 'open', 'empty', 'symmetry', 'wedge', 'farfield', 'supersonicInlet'],
  buoyancy: ['densityRatio', 'boussinesq'],
  ddt: ['steadyState', 'Euler', 'backward', 'CrankNicolson', 'localEuler'],
  exactFormats: ['foam', 'vtu'],
  visualisationFormats: ['vdb', 'nvdb'],
  sceneFormats: ['usda'],
  // GAMG is for the pressure equation of the drivers marked `gamg` in BINARIES alone.
  linearSolvers: ['PBiCGStab', 'PCG', 'GAMG'],
  // cartesianMG likewise, of the drivers marked `cartesianMG`.
  preconditioners: ['diagonal', 'DIC', 'DILU', 'Jacobi', 'GAMG', 'cartesianMG', 'none'],
  divSchemes: ['Gauss upwind', 'Gauss linear', 'Gauss linearUpwind grad(U)', 'Gauss cubic', 'Gauss QUICK', 'Gauss Gamma', 'Gauss limitedLinear 1', 'Gauss vanLeer', 'Gauss Minmod', 'bounded Gauss upwind'],
}

/** Where a JSONC case's output goes: `<stem>_jsonc/` next to the file (bin/common/mod.rs), or the driver's own `outputSuffix`. */
export function jsonCaseOutputDir(casePath: string, suffix = '_jsonc'): string {
  const slash = Math.max(casePath.lastIndexOf('/'), casePath.lastIndexOf('\\'))
  const dir = slash >= 0 ? casePath.slice(0, slash + 1) : ''
  const file = slash >= 0 ? casePath.slice(slash + 1) : casePath
  const dot = file.lastIndexOf('.')
  const stem = dot > 0 ? file.slice(0, dot) : file
  return `${dir}${stem}${suffix}`
}

/** Where the 3-D view opens a run: the folder of its times, which then shows the last. The first folder it wrote would show that time alone (GUI-24). */
export function runResultPath(run: { written: readonly string[]; outputRoot: string | null; casePath: string | null }): string | null {
  const [first] = run.written
  const root = run.outputRoot ?? run.casePath
  if (!first) return root
  const at = Math.max(first.lastIndexOf('/'), first.lastIndexOf('\\'))
  const folder = first.slice(0, Math.max(at, 0)).replace(/\\/g, '/')
  return folder !== '' && folder === run.outputRoot?.replace(/\\/g, '/') && /^[\d.]/.test(first.slice(at + 1)) && Number.isFinite(Number(first.slice(at + 1))) ? run.outputRoot : first
}

export function isJsonCase(path: string): boolean {
  return /\.jsonc?$/i.test(path)
}

/**
 * Drivers that can run a given model on a given case format, in preference order.
 * `compressible` says whether the case states a gas (`statesCompressible`): true keeps
 * only the drivers marked `compressible`, false drops them, absent does not filter.
 * `blocks` are the top-level blocks the case holds (`statedBlocks`): a driver with a
 * `caseBlock` is kept only for a case that holds it, and such a case keeps no other
 * driver; absent does not filter.
 */
export function driversFor(model: string | null, format: CaseFormat, compressible?: boolean, blocks?: readonly string[]): string[] {
  const name = model === null ? null : (getModel(model)?.name ?? model)
  const special = blocks?.some((k) => BINARIES.some((b) => b.caseBlock === k)) ?? false
  const out: string[] = []
  for (const b of BINARIES) {
    if (b.kind !== 'solver') continue
    if (!b.accepts.includes(format)) continue
    const builds = [...b.builds, ...(blocks ?? []).flatMap((k) => b.buildsWith?.[k] ?? [])]
    if (name && !builds.includes(name)) continue
    if (compressible !== undefined && compressible !== (b.compressible === true)) continue
    if (blocks && (b.caseBlock ? !blocks.includes(b.caseBlock) : special)) continue
    out.push(b.name)
  }
  return out
}

/** The field a result opens coloured by when none is asked for: its driver's own (`defaultField`), known by the field being there; else U. */
export function defaultFieldOf(fields: readonly string[]): string {
  return BINARIES.find((b) => b.defaultField !== undefined && fields.includes(b.defaultField))?.defaultField ?? 'U'
}

/** The top-level blocks a parsed JSONC case holds (null counts as absent). */
export function statedBlocks(json: unknown): string[] {
  if (!json || typeof json !== 'object' || Array.isArray(json)) return []
  return Object.entries(json).filter(([, v]) => v !== null && v !== undefined).map(([k]) => k)
}

/** Whether a parsed JSONC case states a gas: `physics.compressible` is an object (SPEC-LIT §122.6). */
export function statesCompressible(json: unknown): boolean {
  if (!json || typeof json !== 'object') return false
  const physics = (json as { physics?: unknown }).physics
  if (!physics || typeof physics !== 'object') return false
  const gas = (physics as { compressible?: unknown }).compressible
  return !!gas && typeof gas === 'object' && !Array.isArray(gas)
}

/** A number, or a string that is entirely a number. Anything else is NaN. */
function numericValue(value: unknown): number {
  if (typeof value === 'number') return value
  if (typeof value === 'string' && value.trim() !== '') return Number(value.trim())
  return Number.NaN
}

/** The command-line words of a value: one, or for a flag with a `count` the words of its string. */
export function argWords(spec: FlagSpec | PositionalSpec | undefined, value: unknown): string[] {
  const s = String(value)
  return ((spec as FlagSpec | undefined)?.count ?? 1) > 1 ? s.trim().split(/\s+/) : [s]
}

type RunArgs = Array<{ flag: string; value: string | boolean }>
/** The options on an earlier run's command line as a request states them, to start that run again. */
export function argsAgain(binary: string, argv: readonly string[]): RunArgs {
  const flags = getBinary(binary)?.flags ?? []
  return argv.flatMap((word, i): RunArgs => {
    const spec = flags.find((f) => f.name === word)
    if (!spec) return []
    if (spec.type === 'flag') return [{ flag: word, value: true }]
    const value = argv.slice(i + 1, i + 1 + (spec.count ?? 1)).join(' ')
    // Where a request names a program, the command line has its path.
    return [{ flag: word, value: (spec.program ? spec.values?.find((v) => value.includes(v)) : undefined) ?? value }]
  })
}

/** Validate one command-line value against a flag or positional spec. Returns an error message or null. */
export function checkArgValue(spec: FlagSpec | PositionalSpec, value: unknown): string | null {
  const count = (spec as FlagSpec).count ?? 1
  if (count > 1) {
    const words = argWords(spec, value)
    const one = { name: spec.name, type: spec.type, description: '' }
    return words.length === count && words.every((w) => checkArgValue(one, w) === null) ? null : `${spec.name} expects ${count} numbers separated by spaces, got ${JSON.stringify(value)}`
  }
  switch (spec.type) {
    case 'flag':
      return value === true || value === null || value === undefined ? null : `${spec.name} takes no value`
    // Number(null) is 0, Number(true) is 1 and Number('') is 0, so the old
    // Number(value) test let null, true and the empty string through and handed
    // the driver the literal strings "null", "true" and "".
    case 'int':
      return Number.isInteger(numericValue(value)) ? null : `${spec.name} expects an integer, got ${JSON.stringify(value)}`
    case 'float':
    case 'time':
      return Number.isFinite(numericValue(value)) ? null : `${spec.name} expects a number, got ${JSON.stringify(value)}`
    case 'enum':
      return spec.values && spec.values.includes(String(value)) ? null : `${spec.name} must be one of ${spec.values?.join(', ')}`
    case 'list':
      if (typeof value !== 'string') return `${spec.name} expects a comma list`
      if (spec.values) {
        const bad = value.split(',').map((s) => s.trim()).filter((s) => !spec.values!.includes(s))
        if (bad.length) return `${spec.name}: unknown ${bad.join(', ')} (available: ${spec.values.join(', ')})`
      }
      return null
    case 'string':
    case 'path':
      return typeof value === 'string' && value.length > 0 ? null : `${spec.name} expects a string`
  }
}
