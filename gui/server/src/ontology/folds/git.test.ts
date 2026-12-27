// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// gui/server/src/ontology/folds/git.test.ts — the commit fold reads the history once and after that
// what is new, and the rows it leaves are those of a full read (docs/17 C618). The repositories are
// made here; the last group reads this one through a clone of its own, whose branch it moves.
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterAll, describe, expect, test } from 'vitest'
import { ONTOLOGY, ONTOLOGY_VERSION } from '@cfd/shared'
import { formatReport, importAll, writerFromStore, type ImportReport } from '../import.js'
import { debugSql, openOntologyStore, type OntologyStore } from '../store.js'

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../../../..')
const FIXED = '2026-01-01T00:00:00.000Z'
const made: string[] = []
const stores: OntologyStore[] = []
afterAll(() => {
  for (const s of stores) s.close()
  for (const d of made) fs.rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

function tempDir(): string {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), 'cfd-gitlog-'))
  made.push(d)
  return d
}
function git(cwd: string, ...args: string[]): string {
  return execFileSync('git', ['-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', '-c', 'commit.gpgsign=false', '-c', 'core.autocrlf=false', ...args], { cwd, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], maxBuffer: 64 * 1024 * 1024 }).trim()
}
function commit(dir: string, subject: string, files: Record<string, string | Buffer>): string {
  for (const [name, content] of Object.entries(files)) {
    fs.mkdirSync(path.dirname(path.join(dir, name)), { recursive: true })
    fs.writeFileSync(path.join(dir, name), content)
  }
  git(dir, 'add', '-A')
  git(dir, 'commit', '-q', '--allow-empty', '-m', subject)
  return git(dir, 'rev-parse', 'HEAD')
}
/** Three commits on main. */
function repository(): string {
  const dir = tempDir()
  git(dir, 'init', '-q', '-b', 'main')
  commit(dir, 'first', { 'a.txt': 'a\n', 'b.txt': 'b\n' })
  commit(dir, 'second | with a pipe', { 'a.txt': 'a2\n' })
  commit(dir, 'third', { 'c/d.txt': 'd\n', 'c/e.txt': 'e\n', 'c/f.txt': 'f\n' })
  return dir
}

function mirror(): OntologyStore {
  const s = openOntologyStore({ path: ':memory:', ontology: ONTOLOGY })
  stores.push(s)
  return s
}
const readInto = (store: OntologyStore, root: string, gitLimitMs?: number, guiDir = root): Promise<ImportReport> =>
  importAll({ workspaceRoot: root, guiDir, writer: writerFromStore(store, ONTOLOGY), ontologyVersion: ONTOLOGY_VERSION, now: () => FIXED, gitLimitMs })
const rowsOf = (store: OntologyStore): string => JSON.stringify(debugSql(store, 'SELECT * FROM "obj_Commit" ORDER BY id'))
const commits = (r: ImportReport) => r.folds.find((f) => f.type === 'Commit')!
async function fullRead(root: string): Promise<string> {
  const s = mirror()
  await readInto(s, root)
  return rowsOf(s)
}

describe('the commit fold', () => {
  test('the second import reads the commits since the first alone, and leaves the rows of a full read', async () => {
    const dir = repository()
    const store = mirror()
    const first = commits(await readInto(store, dir))
    expect(first).toMatchObject({ inserted: 3, unchanged: 0 })
    expect(first.notes.join('\n')).toContain('read the whole history, 3 commits')
    commit(dir, 'fourth', { 'a.txt': 'a4\n', 'b.txt': 'b4\n' })
    commit(dir, 'fifth', {})
    const second = commits(await readInto(store, dir))
    expect(second).toMatchObject({ inserted: 2, updated: 0, unchanged: 3 })
    expect(second.notes.join('\n')).toContain('read 2 commits that are new since')
    expect(rowsOf(store)).toBe(await fullRead(dir))
    const third = commits(await readInto(store, dir))
    expect(third).toMatchObject({ inserted: 0, updated: 0, unchanged: 5 })
    expect(third.notes.join('\n')).toContain('read 0 commits that are new since')
  }, 60_000)

  test('a merge brings in the commits of the side branch, older than the newest one held', async () => {
    const dir = repository()
    git(dir, 'checkout', '-q', '-b', 'side', 'HEAD~2')
    commit(dir, 'on the side', { 'side.txt': 's\n' })
    git(dir, 'checkout', '-q', 'main')
    const store = mirror()
    await readInto(store, dir)
    git(dir, 'merge', '-q', '--no-ff', '-m', 'merge', 'side')
    expect(commits(await readInto(store, dir))).toMatchObject({ inserted: 2, updated: 0, unchanged: 3 })
    expect(rowsOf(store)).toBe(await fullRead(dir))
  }, 60_000)

  test('a rewritten history is read whole; the commit it lost keeps its row, and no run is tied to it', async () => {
    const dir = repository()
    const lost = git(dir, 'rev-parse', 'HEAD')
    const store = mirror()
    await readInto(store, dir)
    git(dir, 'commit', '-q', '--amend', '-m', 'third, in other words')
    const again = commits(await readInto(store, dir))
    expect(again).toMatchObject({ inserted: 1, updated: 0, unchanged: 2 })
    expect(again.notes.join('\n')).toContain('no ancestor of HEAD')
    expect(store.count('Commit')).toBe(4)
    // After it, an import reads what is new again, and still holds the lost commit for no commit of HEAD.
    commit(dir, 'fourth', { 'a.txt': 'a4\n' })
    const gui = tempDir()
    fs.mkdirSync(path.join(gui, 'runs', 'r_1'), { recursive: true })
    fs.writeFileSync(path.join(gui, 'runs', 'r_1', 'run.json'), JSON.stringify({ id: 'r_1', binary: 'ofgpu-vof', argv: [], status: 'done', startedAt: FIXED, iter: 1, written: [], converged: false, logLines: 1, mode: 'real', gitSha: lost }))
    const later = await readInto(store, dir, undefined, gui)
    expect(commits(later)).toMatchObject({ inserted: 1, updated: 0, unchanged: 3 })
    expect(commits(later).notes.join('\n')).toContain('read 1 commit that is new since')
    expect(store.links({ linkType: 'atCommit' })).toHaveLength(0)
  }, 60_000)

  test('an emptied store, a store that lost a row, another branch and an older reader each make it read all again', async () => {
    const dir = repository()
    const store = mirror()
    await readInto(store, dir)
    const whole = async (inserted: number, updated: number, why: string) => {
      const c = commits(await readInto(store, dir))
      expect(c).toMatchObject({ inserted, updated, unchanged: 3 - inserted - updated })
      expect(c.notes.join('\n')).toContain('read the whole history, 3 commits: ' + why)
      expect(rowsOf(store)).toBe(await fullRead(dir))
    }
    store.reset()
    await whole(3, 0, 'the mirror holds no commit')
    store.deleteObject('Commit', git(dir, 'rev-parse', 'HEAD~1'))
    await whole(1, 0, 'the mirror does not hold the commits it held')
    git(dir, 'checkout', '-q', '-b', 'other')
    await whole(0, 3, 'the branch is not main any more')
    const mark = JSON.parse(store.meta('commitsRead')!) as Record<string, unknown>
    store.setMeta('commitsRead', JSON.stringify({ ...mark, reader: 0 }))
    store.raw().exec(`UPDATE "obj_Commit" SET props = json_set(props, '$.nFiles', 99)`)
    await whole(0, 3, 'they were read by another version of the reader')
  }, 60_000)

  test('a read that runs into the limit says so, writes nothing, and is no "no commits"', async () => {
    const dir = repository()
    const store = mirror()
    const report = await readInto(store, dir, 1)
    expect(store.count('Commit')).toBe(0)
    expect(store.meta('commitsRead')).toBeNull()
    expect(report.errors).toEqual([{ source: 'git:HEAD', message: expect.stringContaining('stopped at its limit of 0.001 s') }])
    const said = commits(report).skipped.find((s) => s.what === 'the commits')
    expect(said?.why).toContain('not read: git was stopped at its limit')
    expect(formatReport(report)).toContain('this is not a history without commits')
    // The next import reads them.
    expect(commits(await readInto(store, dir)).inserted).toBe(3)
  }, 60_000)

  test('the files of a commit are counted as git log --shortstat counts them', async () => {
    const dir = repository()
    const long = Array.from({ length: 50 }, (_, i) => `line ${i}`).join('\n')
    commit(dir, 'a name in Korean, one with a space, bytes', { '격자 파일.txt': 'x\n', ' lead.txt': 'y\n', 'raw.bin': Buffer.from([0, 1, 2, 0, 255]), 'long.txt': long })
    fs.renameSync(path.join(dir, 'long.txt'), path.join(dir, 'renamed.txt'))
    fs.rmSync(path.join(dir, 'a.txt'))
    commit(dir, 'a rename and a deletion', { 'raw.bin': Buffer.from([0, 1, 3, 0, 255]) })
    git(dir, 'update-index', '--chmod=+x', 'b.txt')
    git(dir, 'commit', '-q', '-m', 'the mode alone')
    commit(dir, 'nothing', {})
    const store = mirror()
    await readInto(store, dir)
    const stat = git(dir, 'log', '--shortstat', '--format=%x1e%H').split('\x1e').slice(1)
    const counted = stat.map((c) => [c.slice(0, 40), Number(/(\d+) files? changed/.exec(c)?.[1] ?? 0)])
    expect(counted.map((c) => c[1])).toEqual([0, 1, 3, 4, 3, 1, 2])
    expect(counted.map(([sha]) => [sha, store.get('Commit', String(sha))!.props.nFiles])).toEqual(counted)
  }, 60_000)

  test('this repository, cut at several places, ends with the rows of a full read', async () => {
    const clone = path.join(tempDir(), 'clone')
    git(REPO_ROOT, 'clone', '-q', '--shared', '--no-checkout', '--single-branch', REPO_ROOT, clone)
    const head = git(clone, 'rev-parse', 'HEAD')
    const line = git(clone, 'rev-list', '--first-parent', head).split('\n')
    const side = git(clone, 'rev-list', '--merges', '--max-count=1', head)
    const cuts = [line[1], line[Math.floor(line.length / 3)], line.at(-1)!, ...(side ? [git(clone, 'rev-parse', side + '^2')] : [])]
    const all = Number(git(clone, 'rev-list', '--count', head))
    const whole = await fullRead(clone)
    for (const cut of cuts) {
      git(clone, 'update-ref', 'HEAD', cut)
      const store = mirror()
      const before = commits(await readInto(store, clone)).inserted
      git(clone, 'update-ref', 'HEAD', head)
      const after = commits(await readInto(store, clone))
      expect(after).toMatchObject({ inserted: all - before, updated: 0, unchanged: before })
      expect(after.notes.join('\n')).toContain('new since')
      expect(rowsOf(store) === whole).toBe(true)
    }
  }, 240_000)
})
