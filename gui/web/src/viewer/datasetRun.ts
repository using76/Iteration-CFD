// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// Which run made the results on the screen. The viewer names that run and no
// other: the run the panels follow may belong to another case.
import { getBinary, jsonCaseOutputDir, type RunInfo } from '@cfd/shared'

const norm = (p: string): string => p.replace(/\\/g, '/').replace(/\/+$/, '')

/** The solver run whose results lie at a dataset's path: the closest folder wins, then the newest run; null when none is known. */
export function runOfDataset(runs: Record<string, RunInfo>, datasetPath: string): RunInfo | null {
  // A case file opened by itself shows the results beside it.
  const at = norm(/\.jsonc?$/i.test(datasetPath) ? jsonCaseOutputDir(datasetPath) : datasetPath)
  let best: { run: RunInfo; root: string } | null = null
  for (const run of Object.values(runs)) {
    if (getBinary(run.binary)?.kind !== 'solver') continue
    // Waiting, or failed before it wrote: the files are an earlier run's.
    if (run.status === 'queued' || (run.status === 'failed' && !run.written.length)) continue
    for (const root of [run.outputRoot, ...run.written].flatMap((r) => (r ? [norm(r)] : []))) {
      if (at !== root && !at.startsWith(`${root}/`)) continue
      if (!best || root.length > best.root.length || (root.length === best.root.length && run.startedAt > best.run.startedAt)) best = { run, root }
    }
  }
  return best?.run ?? null
}
