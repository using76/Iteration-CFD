#!/usr/bin/env node
// Talk to the MCP server the way a client does, and say what came back.
//
// This is the check the README tells people to run when a client says
// "ofgpu: failed to connect" and gives no reason. It exercises the protocol
// (initialize, tools/list, a read-only call, an unknown method, a refused
// path) rather than the solvers, so it passes on a machine with no GPU -- if
// it fails here, the problem is the server or the config, not CUDA.
import { spawn } from 'node:child_process'
import { copyFileSync, linkSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import process from 'node:process'
import readline from 'node:readline'

const here = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'))
const server = path.join(here, 'server.mjs')
const workspace = process.env.OFGPU_WORKSPACE ?? path.resolve(here, '..')

const pending = new Map()
let nextId = 1
function serve(root, env = {}) {
  const child = spawn(process.execPath, [server], { cwd: root, env: { ...process.env, OFGPU_WORKSPACE: root, ...env }, stdio: ['pipe', 'pipe', 'inherit'] })
  readline.createInterface({ input: child.stdout }).on('line', (line) => {
    if (!line.trim()) return
    let msg
    try {
      msg = JSON.parse(line)
    } catch {
      console.log('  ! not JSON:', line.slice(0, 120))
      return
    }
    const resolve = pending.get(msg.id)
    if (resolve) {
      pending.delete(msg.id)
      resolve(msg)
    }
  })
  return child
}
let child = serve(workspace)

function call(method, params) {
  const id = nextId++
  return new Promise((resolve, reject) => {
    pending.set(id, resolve)
    child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n')
    setTimeout(() => {
      if (pending.delete(id)) reject(new Error(`${method} timed out`))
    }, 60000)
  })
}

let failures = 0
function check(label, ok, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'}  ${label}${detail ? ' — ' + detail : ''}`)
  if (!ok) failures++
}

const init = await call('initialize', { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'smoke', version: '0' } })
check('initialize', init.result?.serverInfo?.name === 'ofgpu', init.result?.serverInfo?.name ?? JSON.stringify(init.error))
child.stdin.write(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }) + '\n')

const list = await call('tools/list', {})
const names = (list.result?.tools ?? []).map((t) => t.name)
check('tools/list', names.length === 9 && names.includes('ofgpu_map') && names.includes('ofgpu_verify') && names.includes('ofgpu_fluid'), names.join(', '))
check('every tool has a schema', (list.result?.tools ?? []).every((t) => t.inputSchema?.type === 'object'))

// A boil-off a day out of a run of seconds is easily taken for a ship's: both tools that can give one say what it is.
const says = (name) => (list.result?.tools ?? []).find((t) => t.name === name)?.description ?? ''
check('the boil-off caveat stands in ofgpu_solve, ofgpu_verify and ofgpu_map', ['ofgpu_solve', 'ofgpu_verify', 'ofgpu_map'].every((n) => /length of the run.*never a ship's daily boil-off rate/.test(says(n))))
check('a closed tank, buoyancy, boiling and walls with an outside are sent to finerCells', /vof\.gasSpace.*vof\.buoyancy.*phaseChange\.boiling.*externalConvection.*finerCells/.test(says('ofgpu_verify')))
check('both programs close a tank and have buoyancy: neither tool says that ultrafast alone does', ((said) => /vof[^]*closed tank \(`vof\.gasSpace`[^]*buoyancy \(`vof\.buoyancy`/.test(said) && !/alone closes a tank/.test(said))((list.result?.tools ?? []).find((t) => t.name === 'ofgpu_solve')?.inputSchema.properties.solver.description ?? '') && !/`vof` has none of them/.test(says('ofgpu_verify')))
check('what waves mix is named, with both values and that they are no bounds, and that ofgpu_verify leaves the mass out', /phaseChange\.mixing.*1\.3 to 4\.3 times.*no bounds, the true value can be larger/.test((list.result?.tools ?? []).find((t) => t.name === 'ofgpu_solve')?.inputSchema.properties.solver.description ?? '') && /phaseChange\.mixing.*evaporated mass/.test(says('ofgpu_verify')))
check('cartesianMG is told of vof, lowmach and buoyant, with the fields and the mesh', ((said) => /vof[^]*for `p_rgh`/.test(said) && /lowmach[^]*for `p`, and for `G` of radiation P1/.test(said) && /buoyant[^]*for `p` in system\/fvSolution/.test(said) && (said.match(/full box of cells/g) ?? []).length >= 3)((list.result?.tools ?? []).find((t) => t.name === 'ofgpu_solve')?.inputSchema.properties.solver.description ?? ''))
check('the loads and pressure points are named, and a peak is not to be quoted', /vof\.loads.*vof\.pressurePoints.*grows as the cells shrink.*never quote/.test((list.result?.tools ?? []).find((t) => t.name === 'ofgpu_solve')?.inputSchema.properties.solver.description ?? '') && /vof\.loads.*vof\.pressurePoints.*taken out/.test(says('ofgpu_verify')))

const cases = await call('tools/call', { name: 'ofgpu_list_cases', arguments: {} })
check('ofgpu_list_cases', cases.result?.isError === false, (cases.result?.content?.[0]?.text ?? '').split('\n')[0])

// A path outside the workspace must come back as a refusal, not a read.
const escape = await call('tools/call', { name: 'ofgpu_read_case_file', arguments: { path: '../../../etc/hosts' } })
check('refuses a path outside the workspace', escape.result?.isError === true, escape.result?.content?.[0]?.text?.slice(0, 80))

// The command lines, with nothing run (commandOnly): needs the two shipped cases, no GPU and no build.
const line = async (name, args) => {
  const r = await call('tools/call', { name, arguments: { ...args, commandOnly: true } })
  return `${r.result?.isError ? 'refused: ' : ''}${r.result?.content?.[0]?.text ?? JSON.stringify(r.error)}`
}
const tank = 'cases/sloshingTank.jsonc'
for (const [name, args, want] of [
  ['ofgpu_solve', { solver: 'vof', casePath: tank, endTime: 0.5, tankHistory: true }, `$ ofgpu-vof ${tank} -endTime 0.5 -tankHistory`],
  ['ofgpu_solve', { solver: 'vof', casePath: tank, graph: true }, `$ ofgpu-vof ${tank} -graph`],
  ['ofgpu_solve', { solver: 'ultrafast', casePath: tank, cells: [50, 40, 1], writeInterval: 0.1 }, `$ ofgpu-ultrafast ${tank} -cells 50 40 1 -write 0.1`],
  ['ofgpu_solve', { solver: 'compressible', casePath: 'cases/sodShockTube.jsonc', iterations: 50 }, '$ ofgpu-compressible cases/sodShockTube.jsonc -iters 50 -reportEvery 5'],
  ['ofgpu_solve', { solver: 'vof', casePath: tank, endTime: 0.5, monitor: tank }, `$ ofgpu-vof ${tank} -endTime 0.5 -monitor ${tank}`],
  ['ofgpu_solve', { solver: 'ultrafast', casePath: tank, monitor: tank }, 'refused: ultrafast has no option monitor;'],
  ['ofgpu_solve', { solver: 'vof', casePath: tank, monitor: '../../m.jsonc' }, 'refused: '],
  ['ofgpu_solve', { solver: 'vof', casePath: tank, iterations: 10 }, 'refused: vof has no option iterations;'],
  ['ofgpu_solve', { solver: 'buoyant', casePath: tank }, 'refused: buoyant reads an OpenFOAM case directory only'],
  ['ofgpu_verify', { casePath: tank, against: 'vof', until: 0.2, lang: 'en' }, `$ ofgpu-ultrafast verify ${tank} -with ofgpu-vof -until 0.2 -lang en`],
  ['ofgpu_verify', { casePath: tank, against: 'finerCells' }, `$ ofgpu-ultrafast verify ${tank} -fine`],
  ['ofgpu_fluid', { fluid: 'nitrogen', pressureBar: 3 }, '$ ofgpu-ultrafast fluid nitrogen 300000'],
  ['ofgpu_fluid', { fluid: 'carbonDioxide' }, '$ ofgpu-ultrafast fluid carbonDioxide 700000'],
  ['ofgpu_fluid', {}, '$ ofgpu-ultrafast fluid'],
  ['ofgpu_fluid', { fluid: 'propane' }, 'refused: unknown fluid propane'],
  ['ofgpu_map', { casePath: tank, over: ['fill=0.2:0.9:0.1', 'roll.period=6,8'], verify: 'vof', lang: 'en' }, `$ ofgpu-ultrafast map ${tank} -over fill=0.2:0.9:0.1 -over roll.period=6,8 -verify 3 -with ofgpu-vof -lang en`],
  ['ofgpu_map', { casePath: tank, over: ['-with=1'] }, 'refused: not a value and its range: -with=1'],
  ['ofgpu_verify', { casePath: tank, against: 'C:/other.exe' }, 'refused: against must be vof or finerCells'],
]) {
  const got = await line(name, args)
  check(`${name} ${args.solver ?? args.against ?? args.fluid ?? ''}`, want.startsWith('refused') ? got.startsWith(want) : got === want, got)
}

const missing = await call('tools/call', { name: 'nope', arguments: {} })
check('unknown tool is a JSON-RPC error', missing.error?.code === -32602)

const bad = await call('does/not/exist', {})
check('unknown method is method-not-found', bad.error?.code === -32601)

const pong = await call('ping', {})
check('ping', pong.result !== undefined)

child.stdin.end()

// Where a run stands, on stderr, is no reason for its end. The program here is node itself, which runs the file that its
// first argument names: `verify`, with lines of a real run and the reason it gave up at.
const made = mkdtempSync(path.join(os.tmpdir(), 'ofgpu-smoke-'))
try {
  const exe = path.join(made, 'bin', `ofgpu-ultrafast${process.platform === 'win32' ? '.exe' : ''}`)
  mkdirSync(path.join(made, 'bin'))
  try {
    linkSync(process.execPath, exe)
  } catch {
    copyFileSync(process.execPath, exe)
  }
  const real = [...Array(30)].map((_, i) => `progress: ${337 + 10 * i} steps, t = ${7 + i / 4} of 40 s, the finer cells`)
  writeFileSync(path.join(made, 'case.jsonc'), '{}')
  child = serve(made, { OFGPU_BIN_DIR: path.join(made, 'bin') })
  const run = async (lines, code) => {
    writeFileSync(path.join(made, 'verify'), `process.stderr.write(${JSON.stringify(lines)}); process.exitCode = ${code}`)
    return (await call('tools/call', { name: 'ofgpu_verify', arguments: { casePath: 'case.jsonc', against: 'finerCells' } })).result
  }
  const bad = await run(['ofgpu-ultrafast: a planted fault', ...real, 'progress: 25 of 2'].join('\n'), 1)
  const said = bad?.content?.[0]?.text ?? ''
  check('a failed run gives its reason and no progress line', bad?.isError === true && /stderr:\nofgpu-ultrafast: a planted fault$/.test(said), JSON.stringify(said.slice(-120)))
  const good = await run(`${real.join('\n')}\n`, 0)
  check('progress lines alone are no failure and are not told', good?.isError === false && !/progress|stderr/.test(good?.content?.[0]?.text ?? ''), JSON.stringify(good?.content?.[0]?.text ?? ''))
  child.stdin.end()
  await new Promise((done) => child.on('close', done))
} finally {
  rmSync(made, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
}
console.log(failures ? `\n${failures} check(s) failed` : '\nall checks passed')
process.exit(failures ? 1 : 0)
