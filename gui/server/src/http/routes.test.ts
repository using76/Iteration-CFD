import fs from 'node:fs'
import path from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import type { ServerMsg } from '@cfd/shared'
import { parse as parseJsonc } from 'jsonc-parser'
import { ChatError } from '../agent/types.js'
import { loadCaseSchema, loadOptionalCaseSchema, type CaseSchema } from '../registry/schema.js'
import { makeTempWorkspace, REPO_ROOT, testConfig, type TempWorkspace } from '../runs/test-helpers.js'
import { setSchemaValidator } from '../tools/case.js'
import { registerApiRoutes } from './routes.js'
import { Router } from './router.js'
import { createHttpServer, type HttpServerHandle } from './server.js'
import { newTankForm } from '@cfd/shared'
import { fakeAgent, fakeDatasets, fakeRun, fakeRunManager, type FakeRuns } from './test-fakes.js'

let ws: TempWorkspace
let srv: HttpServerHandle
let base: string
let runs: FakeRuns
let cht: CaseSchema | null = null
const broadcasts: ServerMsg[] = []
const agent = fakeAgent()
const datasets = fakeDatasets()

beforeAll(async () => {
  ws = await makeTempWorkspace()
  fs.mkdirSync(path.join(ws.root, 'rust', 'target'), { recursive: true })
  fs.writeFileSync(path.join(ws.root, 'rust', 'target', 'x.txt'), 'hidden')
  fs.writeFileSync(path.join(ws.root, 'README.md'), 'read me\nkEpsilon here\n')
  const config = testConfig(ws)
  runs = fakeRunManager()
  runs.runs.set('r_1', fakeRun('r_1'))
  runs.lines.set('r_1', [1, 2, 3].map((seq) => ({ seq, stream: 'stdout' as const, text: `line ${seq}`, ts: seq })))
  runs.residualRecs.set('r_1', [{ seq: 1, iter: 1, time: null, wall: null, fields: { k: 0.5 }, solverIters: null, raw: '1 k res 0.5' }])
  const schema = loadCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
  const router = registerApiRoutes(new Router(), { config, hub: { broadcast: (m) => broadcasts.push(m) }, runs, agent, datasets, schema, chtSchema: () => cht, gitStatus: async () => ({ available: true, branch: 'main', upstream: null, ahead: 0, behind: 0, changes: [], error: null }) })
  srv = createHttpServer({ config, router, hub: null, staticDir: null })
  base = `http://127.0.0.1:${(await srv.listen()).port}`
})
afterAll(async () => {
  await srv.close()
  await ws.cleanup()
})

// Test-only loose typing: the assertions below are the type checks.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Loose = any
const get = (p: string) => fetch(`${base}${p}`)
const json = async (p: string): Promise<Loose> => (await get(p)).json()
const postJson = (u: string, body: unknown, method = 'POST') => fetch(u, { method, body: JSON.stringify(body), headers: { 'content-type': 'application/json' } })

// Stubs for the geometry tool routes: the real scripts land with the
// feat/automesher branch and need gmsh, so the test writes lookalikes that
// record argv and emit the canned info document and tetrahedron STL.
const GEOM_STUB = `import json, os, sys
def flag(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None
cmd, f = sys.argv[1], sys.argv[2]
if cmd == 'info':
    doc = {"version":1,"tool":"geom_tool","file":f,"format":"step","scale":0.001,"units":"m","duplicates_removed":None,"sidecar":None,"note":"stub note","surfaces":[],"discrete":[],"solids":[{"tag":1,"name":"block","material":None,"matched":"centroid","volume":2.0,"bbox":[0,0,0,2,1,1],"centroid":[1,0.5,0.5],"n_faces":6,"closed":True},{"tag":2,"name":"hole","material":"steel","matched":"tag","volume":0.1256637061435917,"bbox":[0.8,0.3,-1,1.2,0.7,2],"centroid":[1,0.5,0.5],"n_faces":3,"closed":True}]}
    open(flag('--json'), 'w', encoding='utf-8').write(json.dumps(doc))
    sys.exit(0)
if cmd == 'export':
    b = os.path.splitext(os.path.basename(f))[0]
    k = int(b.split('part-')[1]) if 'part-' in b else 1
    v = [(0,0,0),(k,0,0),(0,k,0),(0,0,k)]; lines = ['solid part']
    for a, c, d in [(0,2,1),(0,1,3),(0,3,2),(1,2,3)]:
        lines += ['facet normal 0 0 0', 'outer loop'] + ['vertex %d %d %d' % v[i] for i in (a, c, d)] + ['endloop', 'endfacet']
    open(flag('--out'), 'w', encoding='utf-8').write(chr(10).join(lines + ['endsolid part']) + chr(10))
    sys.exit(0)
if cmd == 'edit':
    ops = json.load(open(flag('--ops'), encoding='utf-8')); out = flag('--out')
    open(out, 'w', encoding='utf-8').write(open(f, encoding='utf-8').read() if os.path.getsize(f) else 'stub')
    print('ops[0] %s: block, hole -> block' % ops['ops'][0]['op'])
    sys.exit(0)
print('geom_tool: unknown command', file=sys.stderr)
sys.exit(2)
`

describe('api routes', () => {
  it('health, hello, registry and the schema', async () => {
    expect(await json('/api/health')).toEqual({ ok: true, version: '0.0.0-test', mode: 'demo' })
    const hello = await json('/api/hello')
    expect(hello).toMatchObject({ mode: 'demo', llm: 'mock', workspaceRoot: ws.root, availableBinaries: ['ofgpu-k-epsilon'], platform: process.platform })
    expect(hello.gpu.state).toBe('demo')
    const reg = await json('/api/registry')
    expect(reg.binaries.map((b: { name: string }) => b.name)).toContain('ofgpu-k-epsilon')
    expect(reg.pickLists.patchKinds).toEqual(['wall', 'inlet', 'open', 'empty', 'symmetry', 'wedge', 'farfield', 'supersonicInlet'])
    expect(reg.meshPresets.length).toBe(8)
    expect(reg.caseBlocks.radiation.choices['radiation.model']).toEqual(['P1', 'fvDOM', 's2s', 'viewFactor'])
    expect(Object.keys(reg.caseBlocks)).toEqual(['initial', 'species', 'chemistry', 'combustion', 'radiation', 'parcels', 'dust', 'vent'])
    const schema = await get('/api/schema/case-1.json')
    expect(schema.headers.get('content-type')).toContain('json')
    expect(((await schema.json()) as { title: string }).title).toBe('JsonCase')
  })

  it('serves the tree, files and search under the workspace only', async () => {
    const tree = await json('/api/fs/tree?depth=2')
    expect(tree.path).toBe('')
    expect(tree.children.map((c: { name: string }) => c.name)).toEqual(expect.arrayContaining(['cases', 'README.md']))
    const rust = tree.children.find((c: { name: string }) => c.name === 'rust')
    expect(rust.children.map((c: { name: string }) => c.name)).not.toContain('target')
    expect((await get('/api/fs/tree?path=..')).status).toBe(403)
    expect((await get('/api/fs/tree?path=missing')).status).toBe(404)

    const file = await json('/api/fs/file?path=cases/plume.jsonc')
    expect(file.path).toBe('cases/plume.jsonc')
    expect(file.hash).toMatch(/^[0-9a-f]{40}$/)
    expect((await get('/api/fs/file?path=../../../etc/passwd')).status).toBe(403)
    expect((await get('/api/fs/file?path=' + encodeURIComponent(path.join(ws.tmp, 'runs')))).status).toBe(403)
    expect((await get('/api/fs/file')).status).toBe(400)

    const search = await json('/api/fs/search?q=kEpsilon&glob=*.md')
    expect(search.hits).toEqual([{ path: 'README.md', line: 2, col: 1, text: 'kEpsilon here' }])
    expect((await get('/api/fs/search?q=(&regex=1')).status).toBe(400)
    expect(await json('/api/git/status')).toMatchObject({ available: true, branch: 'main' })
  })

  it('writes with conflict detection and broadcasts fs.changed', async () => {
    const put = (body: unknown) => postJson(`${base}/api/fs/file`, body, 'PUT')
    const created = await put({ path: 'cases/new.jsonc', content: '{}', baseHash: null })
    expect(created.status).toBe(200)
    const { hash } = (await created.json()) as { hash: string }
    expect(broadcasts.at(-1)).toEqual({ t: 'fs.changed', paths: ['cases/new.jsonc'] })
    const stale = await put({ path: 'cases/new.jsonc', content: '{"a":1}', baseHash: 'deadbeef' })
    expect(stale.status).toBe(409)
    expect(((await stale.json()) as { currentHash: string }).currentHash).toBe(hash)
    const fresh = await put({ path: 'cases/new.jsonc', content: '{"a":1}', baseHash: hash })
    expect(fresh.status).toBe(200)
    expect((await put({ path: '../x', content: '', baseHash: null })).status).toBe(403)
    expect((await put({ path: 'cases/x', content: 5, baseHash: null })).status).toBe(400)
  })

  it('validates an editor buffer without writing it (save_case, STU-05)', async () => {
    const disk = fs.readFileSync(path.join(ws.root, 'cases', 'plume.jsonc'), 'utf8')
    const bad = disk.replace('"cells":  [98, 42, 20]', '"cells":  "eight"')
    expect(bad).not.toBe(disk)
    const res = await postJson(`${base}/api/case/validate`, { path: 'cases/plume.jsonc', content: bad })
    expect(res.status).toBe(200)
    const body = (await res.json()) as Loose
    expect(body.ok).toBe(false)
    expect(body.errors).toHaveLength(1)
    expect(broadcasts.some((m) => m.t === 'problems' && m.path === 'cases/plume.jsonc' && m.items.length === 1)).toBe(true)
    expect(fs.readFileSync(path.join(ws.root, 'cases', 'plume.jsonc'), 'utf8')).toBe(disk)
    expect((await postJson(`${base}/api/case/validate`, { path: '../x.jsonc', content: '{}' })).status).toBe(403)
    expect((await postJson(`${base}/api/case/validate`, { path: 'README.md', content: '' })).status).toBe(400)
  })

  it('validates a mock-LLM case with a radiation block (CHR-28)', async () => {
    // The temp workspace has no docs/schema, so the route would fall back to
    // structuralValidate; inject the real one for this check.
    const real = loadCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')])
    setSchemaValidator((json) => real.validate(json))
    try {
      const disk = fs.readFileSync(path.join(ws.root, 'cases', 'plume.jsonc'), 'utf8')
      const json = parseJsonc(disk, [], { allowTrailingComma: true }) as { radiation?: Record<string, unknown> }
      json.radiation = { model: 'P1', absorption: { model: 'constant', kappa: 0.5 }, walls: { floor: { emissivity: 0.8 } }, every: 1 }
      const res = await postJson(`${base}/api/case/validate`, { path: 'cases/plume.jsonc', content: JSON.stringify(json) })
      expect(res.status).toBe(200)
      const body = (await res.json()) as Loose
      expect(body.ok).toBe(true)
      expect(body.errors).toEqual([])
      json.radiation = { model: 'P1', absorbtion: {} }
      const bad = (await (await postJson(`${base}/api/case/validate`, { path: 'cases/plume.jsonc', content: JSON.stringify(json) })).json()) as Loose
      expect(bad.ok).toBe(false)
      expect(bad.errors.map((e: { pointer: string }) => e.pointer)).toContain('/radiation/absorbtion')
      // the route validates a buffer: the file on disk never changes
      expect(fs.readFileSync(path.join(ws.root, 'cases', 'plume.jsonc'), 'utf8')).toBe(disk)
    } finally {
      setSchemaValidator(null)
    }
  })

  it("serves the Boundary editor's table and applies its set_patch (STU-07b)", async () => {
    const disk = fs.readFileSync(path.join(ws.root, 'cases', 'plume.jsonc'), 'utf8')
    fs.writeFileSync(path.join(ws.root, 'cases', 'bnd.jsonc'), disk)
    const table = await json('/api/case/boundary?path=cases/bnd.jsonc')
    expect(table.format).toBe('jsonc')
    expect(table.patches.map((r: { name: string }) => r.name)).toEqual(['wallXMin', 'outlet', 'wallYMin', 'wallYMax', 'floor', 'ceiling', 'inlet'])
    expect((await get('/api/case/boundary')).status).toBe(400)
    const res = await postJson(`${base}/api/case/patch`, { path: 'cases/bnd.jsonc', edit: { type: 'set_patch', patch: 'outlet', kind: 'no-slip-wall' } })
    expect(res.status).toBe(200)
    expect(((await res.json()) as Loose).applied).toBe(true)
    expect(fs.readFileSync(path.join(ws.root, 'cases', 'bnd.jsonc'), 'utf8')).not.toBe(disk)
    expect(broadcasts.some((m) => m.t === 'fs.changed' && m.paths.includes('cases/bnd.jsonc'))).toBe(true)
    expect((await json('/api/case/boundary?path=cases/bnd.jsonc')).patches[1]).toMatchObject({ name: 'outlet', kind: 'wall', preset: 'no-slip-wall' })
    const refused = await postJson(`${base}/api/case/patch`, { path: 'cases/bnd.jsonc', edit: { type: 'set_patch', patch: 'nozzle', kind: 'no-slip-wall' } })
    expect(refused.status).toBe(400)
    expect(((await refused.json()) as Loose).code).toBe('NO_PATCH')
    expect((await postJson(`${base}/api/case/patch`, { path: 'cases/bnd.jsonc', edit: { type: 'fit_view' } })).status).toBe(400)
  })

  it('exposes runs, logs, residuals and stop', async () => {
    expect((await json('/api/runs')).map((r: { id: string }) => r.id)).toEqual(['r_1'])
    expect((await json('/api/runs/r_1')).status).toBe('done')
    expect((await get('/api/runs/r_9')).status).toBe(404)
    const log = await json('/api/runs/r_1/log?fromSeq=2&max=10')
    expect(log.lines.map((l: { seq: number }) => l.seq)).toEqual([2, 3])
    expect(log.nextSeq).toBe(4)
    expect((await json('/api/runs/r_1/log?grep=line%203')).lines).toHaveLength(1)
    const csv = await get('/api/runs/r_1/residuals.csv')
    expect(csv.headers.get('content-type')).toContain('text/csv')
    expect(await csv.text()).toBe('iter,time,k\n1,,0.5\n')
    expect((await json('/api/runs/r_1/residuals')).residuals).toHaveLength(1)
    const started = await postJson(`${base}/api/runs`, { binary: 'ofgpu-k-epsilon', casePath: 'cases/plume.jsonc', args: [{ flag: '-iters', value: 10 }], positionals: [], label: 'x' })
    expect(started.status).toBe(200)
    expect(((await started.json()) as { label: string }).label).toBe('x')
    expect(await (await postJson(`${base}/api/run-expected`, { binary: 'ofgpu-k-epsilon', casePath: 'cases/plume.jsonc', args: [] })).json()).toEqual({ expected: null })
    expect(await (await postJson(`${base}/api/run-expected`, { binary: 'ofgpu-lowmach', casePath: '../outside.jsonc', args: [] })).json()).toEqual({ expected: null })
    const bad = await postJson(`${base}/api/runs`, { binary: 'ofgpu-bad', casePath: null, args: [], positionals: [], label: null })
    expect(bad.status).toBe(400)
    expect((await postJson(`${base}/api/runs`, { casePath: 1 })).status).toBe(400)
    // A cross-site form can post text/plain but never application/json.
    expect((await fetch(`${base}/api/runs`, { method: 'POST', body: JSON.stringify({ casePath: 1 }) })).status).toBe(415)
    const stop = await fetch(`${base}/api/runs/r_1/stop`, { method: 'POST' })
    expect(((await stop.json()) as { status: string }).status).toBe('killed')
    expect(runs.stopped).toEqual(['r_1'])
  })

  it('delegates sessions and datasets', async () => {
    expect(await json('/api/sessions')).toEqual([])
    const s = agent.createSession()
    expect((await json('/api/sessions')).length).toBe(1)
    expect((await json(`/api/sessions/${s.id}`)).id).toBe(s.id)
    expect((await get('/api/sessions/nope')).status).toBe(404)
    expect(await (await fetch(`${base}/api/sessions/${s.id}`, { method: 'DELETE' })).json()).toEqual({ deleted: true })
    const open = await postJson(`${base}/api/datasets/open`, { path: 'cases/plume.jsonc', timeIndex: 'last' })
    expect(await open.json()).toMatchObject({ datasetId: 'd_1', status: 'loading' })
    expect(datasets.opened).toEqual(['cases/plume.jsonc'])
    expect((await postJson(`${base}/api/datasets/open`, { path: '../../etc' })).status).toBe(403)
    expect((await get('/api/datasets/d_9')).status).toBe(404)
    const blob = await get('/api/datasets/d_1/blob/f32')
    expect(blob.headers.get('content-type')).toBe('application/octet-stream')
    expect(new Float32Array(await blob.arrayBuffer())).toEqual(new Float32Array([1, 2, 3]))
    expect((await get('/api/datasets/d_1/blob/nope')).status).toBe(404)
    const cut = await postJson(`${base}/api/datasets/d_cut/cut`, { origin: [0, 0, 0], normal: [1, 0, 0] })
    expect(cut.status).toBe(200)
    expect(await cut.json()).toMatchObject({ key: 'cut.fake', id: 'd_cut', origin: [0, 0, 0], normal: [1, 0, 0] })
    expect((await postJson(`${base}/api/datasets/d_9/cut`, { origin: [0, 0, 0], normal: [1, 0, 0] })).status).toBe(404)
    const refused = await postJson(`${base}/api/datasets/d_cut/cut`, { origin: [1, 0, 0], normal: [1, 0, 0] })
    expect(refused.status).toBe(400)
    expect(JSON.stringify(await refused.json())).toContain('NO_PLANE_CUT')
    expect((await postJson(`${base}/api/datasets/d_cut/cut`, { origin: [0, 0], normal: [1, 0, 0] })).status).toBe(400)
    const iso = await postJson(`${base}/api/datasets/d_cut/iso`, { field: 'p', timeIndex: 0, values: [0.5] })
    expect(iso.status).toBe(200)
    expect(await iso.json()).toMatchObject({ key: 'iso.fake', id: 'd_cut', field: 'p', timeIndex: 0, values: [0.5] })
    expect((await postJson(`${base}/api/datasets/d_9/iso`, { field: 'p', timeIndex: 0, values: [0.5] })).status).toBe(404)
    const noIso = await postJson(`${base}/api/datasets/d_cut/iso`, { field: 'U', timeIndex: 0, values: [0.5] })
    expect(noIso.status).toBe(400)
    expect(JSON.stringify(await noIso.json())).toContain('NO_POLY_ISO')
    expect((await postJson(`${base}/api/datasets/d_cut/iso`, { field: 'p', timeIndex: 0, values: [] })).status).toBe(400)
    const stream = await postJson(`${base}/api/datasets/d_cut/streamlines`, { field: 'U', timeIndex: 0, seeds: [0.1, 0.2, 0.3] })
    expect(stream.status).toBe(200)
    expect(await stream.json()).toMatchObject({ key: 'stream.fake', id: 'd_cut', field: 'U', seeds: [0.1, 0.2, 0.3], direction: 'both', maxLength: null, lineCount: 1 })
    expect((await postJson(`${base}/api/datasets/d_9/streamlines`, { field: 'U', timeIndex: 0, seeds: [0, 0, 0] })).status).toBe(404)
    const noStream = await postJson(`${base}/api/datasets/d_cut/streamlines`, { field: 'p', timeIndex: 0, seeds: [0, 0, 0] })
    expect(noStream.status).toBe(400)
    expect(JSON.stringify(await noStream.json())).toContain('NO_POLY_STREAM')
    expect((await postJson(`${base}/api/datasets/d_cut/streamlines`, { field: 'U', timeIndex: 0, seeds: [] })).status).toBe(400)
    const hit = await postJson(`${base}/api/datasets/d_cut/locate`, { point: [0.2, 0.3, 0.4] })
    expect(hit.status).toBe(200)
    expect(await hit.json()).toEqual({ point: [0.2, 0.3, 0.4], cell: 0, method: 'contains', center: [0.5, 0.5, 0.5] })
    expect(await (await postJson(`${base}/api/datasets/d_cut/locate`, { point: [2, 0, 0] })).json()).toMatchObject({ cell: null, method: null })
    expect((await postJson(`${base}/api/datasets/d_9/locate`, { point: [0, 0, 0] })).status).toBe(404)
    const noLocate = await postJson(`${base}/api/datasets/d_cut/locate`, { point: [0, -11, 0] })
    expect(noLocate.status).toBe(400)
    expect(JSON.stringify(await noLocate.json())).toContain('NO_POINT_LOCATE')
    expect((await postJson(`${base}/api/datasets/d_cut/locate`, { point: [0, 0] })).status).toBe(400)
    expect(await json('/api/results?root=cases')).toMatchObject({ root: 'cases' })
    expect((await get('/api/results?root=..')).status).toBe(403)
  })

  it('answers the case patch list from the mesh, then the case file, then with none', async () => {
    // No polyMesh: the case file's own rules, named by `match` and typed by `kind`.
    const declared = await json('/api/case/patches?path=cases/plume.jsonc')
    expect(declared.source).toBe('case')
    expect(declared.patches.map((p: { name: string }) => p.name)).toEqual(['inlet', 'outlet', '.*'])
    expect(declared.patches[0]).toEqual({ name: 'inlet', type: 'inlet', nFaces: 0, startFace: 0 })

    // A polyMesh beside the case wins: the boundary file's own names, types and face ranges.
    const meshed = path.join(ws.root, 'cases', 'meshed', 'constant', 'polyMesh')
    fs.mkdirSync(meshed, { recursive: true })
    fs.writeFileSync(
      path.join(meshed, 'boundary'),
      ['FoamFile { version 2.0; format ascii; class polyBoundaryMesh; object boundary; }', '2', '(', 'inlet { type patch; nFaces 40; startFace 100; }', 'walls { type wall; nFaces 60; startFace 140; }', ')'].join('\n'),
    )
    const fromMesh = await json('/api/case/patches?path=cases/meshed')
    expect(fromMesh.source).toBe('polyMesh')
    expect(fromMesh.patches).toEqual([
      { name: 'inlet', type: 'patch', nFaces: 40, startFace: 100 },
      { name: 'walls', type: 'wall', nFaces: 60, startFace: 140 },
    ])

    // Neither is an answer, not a 404.
    fs.mkdirSync(path.join(ws.root, 'cases', 'bare'), { recursive: true })
    expect(await json('/api/case/patches?path=cases/bare')).toEqual({ patches: [], source: 'none' })
    expect((await get('/api/case/patches')).status).toBe(400)
    expect((await get('/api/case/patches?path=..')).status).toBe(403)
  })

  it('geometry_routes', async () => {
    fs.mkdirSync(path.join(ws.root, 'cases'), { recursive: true })
    fs.writeFileSync(path.join(ws.root, 'cases', 'tet.stl'), 'solid tet\nfacet normal 0 0 0\nouter loop\nvertex 0 0 0\nvertex 0 1 0\nvertex 1 0 0\nendloop\nendfacet\nfacet normal 0 0 0\nouter loop\nvertex 0 0 0\nvertex 0 0 1\nvertex 0 1 0\nendloop\nendfacet\nfacet normal 0 0 0\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 0 1\nendloop\nendfacet\nfacet normal 0 0 0\nouter loop\nvertex 1 0 0\nvertex 0 1 0\nvertex 0 0 1\nendloop\nendfacet\nendsolid tet\n')
    const opened = (await (await postJson(`${base}/api/geometry/open`, { path: 'cases/tet.stl' })).json()) as Loose
    expect(opened.info.triangleCount).toBe(4)
    const id = opened.id as string
    expect(((await json(`/api/geometry/${id}`)) as Loose).id).toBe(id)
    const blob = await get(`/api/geometry/${id}/blob/positions`)
    expect(blob.status).toBe(200)
    expect(blob.headers.get('content-type')).toBe('application/octet-stream')
    expect(blob.headers.get('content-length')).toBe('48')
    expect((await get(`/api/geometry/${id}/blob/colours`)).status).toBe(400)
    expect((await get('/api/geometry/nope')).status).toBe(404)
    expect((await postJson(`${base}/api/geometry/open`, { path: '../x.stl' })).status).toBe(403)
    expect((await postJson(`${base}/api/geometry/open`, { path: 'README.md' })).status).toBe(400)
    expect((await postJson(`${base}/api/geometry/${id}/save`, { path: 'cases/tet2.stl' })).status).toBe(200)
    expect((await postJson(`${base}/api/geometry/${id}/save`, { path: 'cases/tet2.stl' })).status).toBe(409)
    const over = { path: 'cases/tet2.stl', overwrite: true, transform: [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] }
    expect((await postJson(`${base}/api/geometry/${id}/save`, over)).status).toBe(200)
    expect(broadcasts.at(-1)).toEqual({ t: 'fs.changed', paths: ['cases/tet2.stl'] })
    expect((((await (await fetch(`${base}/api/geometry/${id}`, { method: 'DELETE' })).json()) as Loose)).evicted).toBe(id)
    expect((await get(`/api/geometry/${id}/blob/positions`)).status).toBe(404)
    expect(((await json('/api/registry')) as Loose).pipelines.map((p: { name: string }) => p.name)).toContain('mesh-step')
  })

  it('tank_routes', async () => {
    const form = { ...newTankForm(), name: 'routeTank' }
    const at = 'cases/routeTank.jsonc'
    const save = (body: object) => postJson(`${base}/api/tank`, { path: at, form, baseHash: null, create: false, ...body })
    const made = (await (await save({ create: true })).json()) as Loose
    expect(made).toMatchObject({ path: at, created: true, schemaErrors: [] })
    expect((await save({ create: true })).status).toBe(409)
    const seen = (await json(`/api/tank?path=${at}`)) as Loose
    expect(seen.form).toEqual(made.form)
    expect((await save({ form: { ...form, endTime: 3 }, baseHash: 'not the hash' })).status).toBe(409)
    expect(((await (await save({ form: { ...seen.form, endTime: 3 }, baseHash: seen.hash })).json()) as Loose).edited).toEqual(['/run/endTime'])
    expect(await json(`/api/tank/results?path=${at}`)).toMatchObject({ path: at, results: [], verify: null })
    expect((await get('/api/tank?path=../x.jsonc')).status).toBe(403)
    expect((await get('/api/tank?path=cases/none.jsonc')).status).toBe(404)
    expect((await get('/api/tank')).status).toBe(400)
    // GUI-04: this workspace has no ofgpu-ultrafast, so there is no table; half a question is refused.
    expect(await json('/api/tank/fluid')).toEqual({ ranges: null, table: null, words: null })
    expect(await json('/api/tank/fluid?name=nitrogen&pressure=101325')).toMatchObject({ table: null })
    for (const q of ['name=nitrogen', 'pressure=1', 'name=nitrogen&pressure=x']) expect((await get(`/api/tank/fluid?${q}`)).status, q).toBe(400)
  })

  it('geometry_tool_routes', async () => {
    for (const d of ['tools/geom', 'tools/mesh']) fs.mkdirSync(path.join(ws.root, ...d.split('/')), { recursive: true })
    fs.writeFileSync(path.join(ws.root, 'tools', 'geom', 'geom_tool.py'), GEOM_STUB, 'utf8')
    fs.writeFileSync(path.join(ws.root, 'cases', 'two.step'), '', 'utf8')
    const imported = (await (await postJson(`${base}/api/geometry/import-step`, { path: 'cases/two.step', tags: null, stlSize: null })).json()) as Loose
    expect(typeof imported.id).toBe('string')
    expect(imported.triangleCount).toBe(8)
    expect(imported.solids).toHaveLength(2)
    expect(imported.step.spawns).toBe(5)
    expect(imported.info).toBeUndefined()
    const editBody = { path: 'cases/two.step', ops: '[{"op":"cut","object":["block"],"tools":["hole"]}]', out: 'cases/two_cut.step' }
    const edited = (await (await postJson(`${base}/api/geometry/edit`, editBody)).json()) as Loose
    expect(edited.path).toBe('cases/two_cut.step')
    expect(edited.applied).toEqual(['ops[0] cut: block, hole -> block'])
    expect(broadcasts.at(-1)).toEqual({ t: 'fs.changed', paths: ['cases/two_cut.step'] })
    expect((await postJson(`${base}/api/geometry/edit`, editBody)).status).toBe(409)
    expect((await postJson(`${base}/api/geometry/edit`, { ...editBody, path: '../x.step' })).status).toBe(403)
    expect((await postJson(`${base}/api/geometry/edit`, { ...editBody, ops: '[]', out: 'cases/z.step' })).status).toBe(400)
    expect((await postJson(`${base}/api/geometry/import-step`, { path: 'cases/none.step', tags: null, stlSize: null })).status).toBe(404)
  })

  it('geometry_boolean_route', async () => {
    const CUBE = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
    const TRI = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    const stl = (name: string, dx: number, skipLast = false): string => {
      const lines = [`solid ${name}`]
      for (const t of skipLast ? TRI.slice(0, -1) : TRI) {
        lines.push('facet normal 0 0 0', 'outer loop')
        for (const i of t) lines.push(`vertex ${CUBE[i][0] + dx} ${CUBE[i][1]} ${CUBE[i][2]}`)
        lines.push('endloop', 'endfacet')
      }
      return `${lines.join('\n')}\nendsolid ${name}\n`
    }
    fs.mkdirSync(path.join(ws.root, 'cases'), { recursive: true })
    fs.writeFileSync(path.join(ws.root, 'cases', 'two.stl'), stl('a', 0) + stl('b', 0.5), 'utf8')
    fs.writeFileSync(path.join(ws.root, 'cases', 'open.stl'), stl('a', 0, true) + stl('b', 0.5), 'utf8')
    const body = { path: 'cases/two.stl', op: 'cut', a: 'a', b: 'b', out: null, overwrite: null }
    const cut = (await (await postJson(`${base}/api/geometry/boolean`, body)).json()) as Loose
    expect(cut.path).toBe('cases/two-cut.stl')
    expect(Math.abs(cut.volume - 0.5) / 0.5).toBeLessThanOrEqual(1e-12)
    expect(broadcasts.at(-1)).toEqual({ t: 'fs.changed', paths: ['cases/two-cut.stl'] })
    expect((await postJson(`${base}/api/geometry/boolean`, body)).status).toBe(409)
    const open = await postJson(`${base}/api/geometry/boolean`, { path: 'cases/open.stl', op: 'fuse', a: 'a', b: 'b', out: null, overwrite: null })
    expect(open.status).toBe(400)
    expect(((await open.json()) as Loose).code).toBe('STL-OPEN')
    expect((await postJson(`${base}/api/geometry/boolean`, { ...body, path: '../x.stl' })).status).toBe(403)
  })
})

describe('auth token', () => {
  it('requires the token on /api when configured', async () => {
    const config = testConfig(ws, { authToken: 'secret' })
    const router = registerApiRoutes(new Router(), { config, hub: { broadcast: () => {} }, runs, agent, datasets, schema: loadCaseSchema([path.join(REPO_ROOT, 'docs', 'schema', 'case-1.json')]) })
    const s = createHttpServer({ config, router, hub: null, staticDir: null })
    const b = `http://127.0.0.1:${(await s.listen()).port}`
    try {
      expect((await fetch(`${b}/api/health`)).status).toBe(401)
      expect((await fetch(`${b}/api/health?token=secret`)).status).toBe(200)
      expect((await fetch(`${b}/api/health`, { headers: { authorization: 'Bearer secret' } })).status).toBe(200)
      expect((await fetch(`${b}/api/health`, { headers: { authorization: 'Bearer wrong' } })).status).toBe(401)
    } finally {
      await s.close()
    }
  })
})

describe('cht routes', () => {
  it('serves cht-1.json when the workspace has it, 404 otherwise', async () => {
    const missing = await get('/api/schema/cht-1.json')
    expect(missing.status).toBe(404)
    expect(((await missing.json()) as { error: string }).error).toMatch(/cht-1\.json/)
    const schemaDir = path.join(ws.root, 'docs', 'schema')
    fs.mkdirSync(schemaDir, { recursive: true })
    const file = path.join(schemaDir, 'cht-1.json')
    fs.writeFileSync(
      file,
      '{"$schema":"https://json-schema.org/draft/2020-12/schema","title":"ChtCase","type":"object","properties":{"name":{"type":"string"},"regions":{"type":"array"}},"required":["name","regions"]}',
    )
    cht = loadOptionalCaseSchema([file])
    const served = await get('/api/schema/cht-1.json')
    expect(served.status).toBe(200)
    expect(served.headers.get('content-type')).toContain('application/schema+json')
    expect((await served.text()).includes('"ChtCase"')).toBe(true)
    cht = null
  })

  it('opens a dataset by region and answers a region patch list from the case', async () => {
    const opened = await postJson(`${base}/api/datasets/open`, { path: 'cases/plume.jsonc', region: 'flap' })
    expect(opened.status).toBe(200)
    expect(datasets.opened.at(-1)).toBe('cases/plume.jsonc')
    expect(datasets.openedOpts.at(-1)?.region).toBe('flap')

    fs.mkdirSync(path.join(ws.root, 'cases'), { recursive: true })
    fs.copyFileSync(path.join(REPO_ROOT, 'cases', 'dieStack.cht.jsonc'), path.join(ws.root, 'cases', 'dieStack.cht.jsonc'))
    const die = await json('/api/case/patches?path=cases/dieStack.cht.jsonc&region=die')
    expect(die.source).toBe('case')
    expect(die.patches).toHaveLength(6)
    expect(die.patches.map((p: { name: string }) => p.name)).toEqual(['dieSideXMin', 'dieSideXMax', 'dieSideYMin', 'dieSideYMax', 'dieToSolder', 'dieTop'])
    const byName = new Map<string, string>(die.patches.map((p: { name: string; type: string }) => [p.name, p.type]))
    expect(byName.get('dieToSolder')).toBe('interface')
    expect(byName.get('dieTop')).toBe('wall')
    expect(byName.get('dieSideXMin')).toBe('wall')

    const nope = await get('/api/case/patches?path=cases/dieStack.cht.jsonc&region=nope')
    expect(nope.status).toBe(404)
    expect(((await nope.json()) as { error: string }).error).toMatch(/die, solder, spreader, grease/)

    // Without region the route is byte-for-byte what it was.
    const whole = await json('/api/case/patches?path=cases/dieStack.cht.jsonc')
    expect(whole).toEqual({ patches: [], source: 'none' })
  })

  it('answers the region layout with a cell count per region', async () => {
    // A docs/10 §C layout written by hand: two regions, one interface, and the
    // owner header note only on the fluid side (M4's writer puts it there).
    const meshDir = path.join(ws.root, 'cases', 'site', 'mesh')
    fs.mkdirSync(path.join(meshDir, 'fluid', 'polyMesh'), { recursive: true })
    fs.mkdirSync(path.join(meshDir, 'flap', 'polyMesh'), { recursive: true })
    fs.writeFileSync(
      path.join(meshDir, 'regions.json'),
      JSON.stringify({
        version: 1,
        units: 'm',
        regions: [
          { name: 'fluid', kind: 'fluid', polyMesh: 'fluid/polyMesh' },
          { name: 'flap', kind: 'solid', polyMesh: 'flap/polyMesh', material: 'steel' },
        ],
        interfaces: [{ regions: ['fluid', 'flap'], patches: ['fluid_to_flap', 'flap_to_fluid'], faces: 240, tolerance: 1e-9 }],
        source: { tool: 'step_mesh', version: '1.0', geometry: 'site.step', config: 'site.json' },
      }),
    )
    fs.writeFileSync(
      path.join(meshDir, 'fluid', 'polyMesh', 'owner'),
      ['FoamFile { version 2.0; format ascii; class labelList; location "0"; object owner; }', '    note        "nPoints:100  nCells:240  nFaces:700  nInternalFaces:460";', '460', '(', '0 1 2', ')'].join('\n'),
    )
    fs.writeFileSync(path.join(meshDir, 'fluid', 'polyMesh', 'boundary'), 'FoamFile { version 2.0; format ascii; class polyBoundaryMesh; object boundary; }')
    fs.writeFileSync(path.join(meshDir, 'flap', 'polyMesh', 'boundary'), 'FoamFile { version 2.0; format ascii; class polyBoundaryMesh; object boundary; }')

    const layout = await json('/api/mesh/regions?dir=cases/site/mesh')
    expect(layout.dir).toBe('cases/site/mesh')
    expect(layout.version).toBe(1)
    expect(layout.units).toBe('m')
    expect(layout.regions[0]).toEqual({ name: 'fluid', kind: 'fluid', polyMesh: 'fluid/polyMesh', material: null, cells: 240, ok: true, error: null })
    expect(layout.regions[1].cells).toBeNull()
    expect(layout.regions[1].material).toBe('steel')
    expect(layout.interfaces).toEqual([{ regions: ['fluid', 'flap'], patches: ['fluid_to_flap', 'flap_to_fluid'], faces: 240, tolerance: 1e-9 }])
    expect(layout.source).toMatchObject({ tool: 'step_mesh' })

    expect((await get('/api/mesh/regions')).status).toBe(400)
    expect((await get('/api/mesh/regions?dir=..')).status).toBe(403)
    expect((await get('/api/mesh/regions?dir=cases/site')).status).toBe(404)
    fs.writeFileSync(path.join(meshDir, 'regions.json'), '{ not json')
    expect((await get('/api/mesh/regions?dir=cases/site/mesh')).status).toBe(400)
  })

})

describe('chat route', () => {
  it('POST /api/chat forwards the request to the agent and maps its errors', async () => {
    const res = await postJson(base + '/api/chat', { text: 'hi', attachmentIds: ['at_1'], autoApprove: 'all' })
    expect(res.status).toBe(200)
    const body = (await res.json()) as Loose
    expect(body.sessionId).toBe('s_1')
    expect(body.status).toBe('done')
    expect(agent.chatRequests.at(-1)).toEqual({ sessionId: null, text: 'hi', attachments: [], attachmentIds: ['at_1'], activeFile: null, autoApprove: 'all', locale: null, timeoutMs: null })
    agent.chatImpl = async () => {
      throw new ChatError(409, 'a turn is already active in this session; cancel it first')
    }
    const refused = await postJson(base + '/api/chat', { text: 'hi' })
    expect(refused.status).toBe(409)
    const refusedBody = (await refused.json()) as Loose
    expect(refusedBody.error).toBe('a turn is already active in this session; cancel it first')
    agent.chatImpl = null
    const invalid = await postJson(base + '/api/chat', {})
    expect(invalid.status).toBe(400)
    expect(Array.isArray(((await invalid.json()) as Loose).issues)).toBe(true)
  })

  it('POST /api/chat refuses a body that is not application/json', async () => {
    const res = await fetch(base + '/api/chat', { method: 'POST', body: '{"text":"hi"}', headers: { 'content-type': 'text/plain' } })
    expect(res.status).toBe(415)
  })
})
