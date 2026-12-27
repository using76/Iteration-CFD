// gui/server/src/ontology/folds/git.ts — a pure parser plus a thin spawn: one git log, six
// US-separated fields with a leading RS so the names of a commit's files stay in its own record
// (C12). The first import reads the whole history of HEAD; the next ones read from the newest
// commit the mirror holds to HEAD (docs/17 C618). What was read is kept as one mark beside the
// rows, written in the same transaction. The mark is used only where the rows would be those of a
// full read; anything else reads it all again. The one thing held rows do not follow is an
// abbreviation that git lengthens for a single older commit because a new object begins alike.
// CommitFile rows, --all and the commit topology are declared refusals, not omissions (D11).
import { execFile } from 'node:child_process'
import { scrubbedEnv } from '../../env.js'
import { emptyFoldReport, skip, upsert, type FoldContext, type FoldReport, type MirrorRow } from './base.js'

/** Raise it whenever a Commit row would come out otherwise for the same commit: the arguments, the parser, the properties. */
const READER = 1
const MARK = 'commitsRead'
const MAX_COMMITS = 5000
const LIMIT_MS = 30_000

// `--name-only`, not `--shortstat`: the count of files needs no line of their contents compared, and
// that comparison was 16.4 s of 16.8 s over 1,205 commits. A name with a control character is quoted
// by git, so a line is a file. Both find renames alike and say nothing of a merge.
const GIT_LOG_ARGV = [
  'log', '--no-color', '--max-count=' + MAX_COMMITS, '--date=iso-strict', '--name-only',
  '--format=%x1e%H%x1f%h%x1f%an%x1f%ad%x1f%cd%x1f%s%x1f',
]

type GitResult = { ok: true; stdout: string } | { ok: false; error: string; stopped: boolean }

async function spawnGit(argv: string[], cwd: string, limitMs: number): Promise<GitResult> {
  return new Promise((resolve) => {
    execFile('git', ['-C', cwd, ...argv], { cwd, timeout: limitMs, windowsHide: true, maxBuffer: 16 * 1024 * 1024, env: scrubbedEnv() }, (err, stdout, stderr) => {
      if (!err) { resolve({ ok: true, stdout: String(stdout) }); return }
      // Node kills the child for its time and for its buffer; the second has a code of its own.
      const stopped = err.killed === true && err.code !== 'ERR_CHILD_PROCESS_STDIO_MAXBUFFER'
      resolve({ ok: false, stopped, error: stopped ? `git was stopped at its limit of ${limitMs / 1000} s` : (String(stderr) || err.message).trim() })
    })
  })
}

/** What the mirror holds of the history: every commit of `head`, `commits` in number, and `outside`, the rows of commits HEAD does not have. */
interface Mark { reader: number; head: string; shortSha: string; branch: string | null; commits: number; outside: string[] }

function markOf(text: string | null): Mark | null {
  if (text === null) return null
  try {
    const m = JSON.parse(text) as Mark
    return typeof m.head === 'string' && Number.isInteger(m.commits) && Array.isArray(m.outside) ? m : null
  } catch { return null }
}

/** Split on RS, drop the first (empty) chunk, split each chunk on US, and refuse a chunk that
 *  does not yield seven parts (six fields plus the names of its files, one a line). The RS leads
 *  and a US trails so the names land in the same chunk as their own commit, in a seventh part the
 *  six fields never see. A subject containing a pipe survives whole. */
export function parseGitLog(stdout: string): Array<Record<string, unknown>> {
  const rows: Array<Record<string, unknown>> = []
  for (const chunk of stdout.split('\x1e').slice(1)) {
    const parts = chunk.split('\x1f')
    if (parts.length !== 7) continue
    const [sha, shortSha, author, authoredAt, committedAt, subject, files] = parts
    rows.push({
      sha, shortSha, author, authoredAt, committedAt, subject,
      nFiles: files.split('\n').filter((name) => name !== '').length,
    })
  }
  return rows
}

const plural = (n: number, what: string): string => n + ' ' + what + (n === 1 ? '' : 's')

/** A read that failed: said in the Commit report itself, whose zeros would pass for a history without commits, and in the errors. */
function notRead(rep: FoldReport, reports: FoldReport[], why: string): Error {
  skip(rep, 'the commits', 'not read: ' + why + '; this is not a history without commits, and the mirror keeps those it held')
  return Object.assign(new Error('the commits were not read: ' + why), { source: 'git:HEAD', reports })
}

export async function foldCommits(ctx: FoldContext): Promise<FoldReport[]> {
  const rep = emptyFoldReport(ctx.type.commit)
  const t0 = Date.now()
  const reports = [rep]
  if (!ctx.writer.hasObjectType(ctx.type.commit)) {
    skip(rep, ctx.type.commit, 'not declared in the ontology registry; the fold writes no row')
    return reports
  }
  const git = async (...argv: string[]): Promise<GitResult> => {
    const res = await spawnGit(argv, ctx.workspaceRoot, ctx.gitLimitMs ?? LIMIT_MS)
    if (!res.ok && res.stopped) throw notRead(rep, reports, res.error)
    return res
  }
  const need = async (...argv: string[]): Promise<string> => {
    const res = await git(...argv)
    if (!res.ok) throw notRead(rep, reports, 'git ' + argv[0] + ' failed (' + res.error + '); the tree may not be a repository')
    return res.stdout
  }
  // HEAD is asked for once: a commit made while this runs belongs to the next import.
  const [shallow, head, ref] = (await need('rev-parse', '--is-shallow-repository', 'HEAD', '--abbrev-ref', 'HEAD')).trim().split(/\r?\n/)
  const branch = ref === 'HEAD' ? null : ref
  const mark = markOf(await ctx.writer.getMark(MARK))
  const held = new Set(await ctx.writer.listKeys(ctx.type.commit))

  /** Why the commits held cannot stand for a read of them, or null. */
  const whyAll = async (): Promise<string | null> => {
    if (held.size === 0) return 'the mirror holds no commit'
    if (mark === null) return 'the mirror does not say up to where it was read'
    if (mark.reader !== READER) return 'they were read by another version of the reader'
    if (held.size !== mark.commits + mark.outside.length || !held.has(mark.head) || !mark.outside.every((sha) => held.has(sha))) return 'the mirror does not hold the commits it held'
    if (mark.branch !== branch) return 'the branch is not ' + (mark.branch ?? 'a detached HEAD') + ' any more'
    // A shallow clone can be given its older commits later, below the newest one held.
    if (shallow !== 'false') return 'the repository is a shallow clone'
    const short = await git('rev-parse', '--short', mark.head)
    if (!short.ok) return 'the newest commit held is not in the repository any more'
    if (short.stdout.trim() !== mark.shortSha) return 'git abbreviates its commits to another length'
    if (mark.head !== head && !(await git('merge-base', '--is-ancestor', mark.head, head)).ok) return 'the newest commit held is no ancestor of HEAD: the history was rewritten'
    return null
  }
  const why = await whyAll()
  const since = why === null ? mark : null
  let rows = since?.head === head ? [] : parseGitLog(await need(...GIT_LOG_ARGV, since ? since.head + '..' + head : head))
  let whole = since === null
  if (since !== null && since.commits + rows.length > MAX_COMMITS) {
    rows = parseGitLog(await need(...GIT_LOG_ARGV, head))
    whole = true
  }

  const read = new Set(rows.map((r) => String(r.sha)))
  const outside = (whole ? [...held] : since!.outside).filter((sha) => !read.has(sha))
  if (!whole) {
    // Held and not read again: unchanged, and there for the runs to link to, as after a full read.
    const others = new Set(outside)
    const seen = new Set([...held].filter((sha) => !others.has(sha) && !read.has(sha)))
    ctx.seen.set(ctx.type.commit, seen)
    rep.unchanged += seen.size
  }
  for (const r of rows) {
    const sha = String(r.sha)
    const row: MirrorRow = {
      objectType: ctx.type.commit,
      primaryKey: sha,
      properties: {
        sha,
        shortSha: String(r.shortSha),
        subject: String(r.subject),
        author: String(r.author),
        authoredAt: String(r.authoredAt),
        committedAt: String(r.committedAt),
        nFiles: Number(r.nFiles),
        branch,
      },
      sourcePath: 'git:HEAD',
      importedAt: ctx.now(),
    }
    await upsert(ctx, rep, row)
  }
  // Three declared refusals (D11): the topology, the file list, and other branches.
  const total = whole ? rows.length : since!.commits + rows.length
  if (rows.length > 0 || whole) {
    const shortSha = String(rows.find((r) => r.sha === head)?.shortSha ?? '')
    await ctx.writer.putMark(MARK, JSON.stringify({ reader: READER, head, shortSha, branch, commits: total, outside } satisfies Mark))
  }
  skip(rep, 'commit parents', 'the ontology declares no parent property and no commit-to-commit link; the merge topology is not in the stage-0 mirror', total)
  skip(rep, 'CommitFile', 'one row per commit and file would be reached by no declared link; --name-only buys nFiles without the rows', total)
  skip(rep, '--all', 'the log reads HEAD only: the mirror records the branch the product is actually on', 1)
  rep.notes.push(whole
    ? 'read the whole history, ' + plural(total, 'commit') + ': ' + (why ?? 'it is longer than the ' + MAX_COMMITS + ' commits a read takes')
    : 'read ' + plural(rows.length, 'commit') + (rows.length === 1 ? ' that is' : ' that are') + ' new since ' + since!.shortSha + '; ' + plural(since!.commits, 'commit') + ' held from before')
  rep.notes.push('every imported Commit row names git:HEAD as its source: a commit has no file, and that is the one reserved form (C14)')
  rep.seconds = (Date.now() - t0) / 1000
  return reports
}
