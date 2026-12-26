// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The stages of an ofgpu-automesher run as its run row shows them: read from
// the <name>_summary.json the run says it wrote (rust/src/automesher/driver.rs,
// tet_summary_json and summary_json). The last stage of a tetrahedral run,
// "emit", also carries what the wall layers came to.

/** The counters of the emit stage, in the order the solver writes them. */
export const EMIT_COUNTERS = ['n_prisms', 'n_layer_points', 'inflate_rounds', 'n_cut', 'n_collapsed', 'n_tapered', 'coverage'] as const
export type EmitCounter = (typeof EMIT_COUNTERS)[number]

export interface MeshStageRow {
  stage: string
  seconds: number | null
  /** The emit stage's counters that are not zero; empty for every other stage and for a mesh without wall layers. */
  counters: Array<{ name: EmitCounter; value: number }>
}

/** The summary file a run's log names, or null while it has named none. */
export function automesherSummaryPath(lines: readonly string[]): string | null {
  for (let i = lines.length - 1; i >= 0; i--) {
    const m = /^ofgpu-automesher: wrote (.+_summary\.json)$/.exec(lines[i].trimEnd())
    if (m) return m[1].replace(/\\/g, '/')
  }
  return null
}

/** The stage rows of a summary; [] when the object is not one. */
export function meshStageRows(summary: unknown): MeshStageRow[] {
  const stages = typeof summary === 'object' && summary !== null ? (summary as { stages?: unknown }).stages : null
  if (!Array.isArray(stages)) return []
  const out: MeshStageRow[] = []
  for (const raw of stages) {
    if (typeof raw !== 'object' || raw === null || typeof (raw as { stage?: unknown }).stage !== 'string') continue
    const s = raw as Record<string, unknown> & { stage: string }
    const counters: MeshStageRow['counters'] = []
    // Without prisms there are no wall layers, and the one round and the full cover the solver writes then say nothing.
    if (s.stage === 'emit' && typeof s.n_prisms === 'number' && s.n_prisms > 0) {
      for (const name of EMIT_COUNTERS) {
        const v = s[name]
        if (typeof v === 'number' && Number.isFinite(v) && v !== 0) counters.push({ name, value: v })
      }
    }
    out.push({ stage: s.stage, seconds: typeof s.seconds === 'number' && Number.isFinite(s.seconds) ? s.seconds : null, counters })
  }
  return out
}
