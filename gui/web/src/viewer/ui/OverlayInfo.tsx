// Top-left facts: case / solver / mesh / iteration / residual, all of the
// results on the screen and of the run that made them.
import { getBinary, t, type Locale, type RunInfo, type ViewerDataset } from '@cfd/shared'
import { leadingField } from '../../chart/series'

const fileName = (p: string): string => p.split('/').pop()!.replace(/\.jsonc?$/i, '')

/** `run` is the run that made these results (runOfDataset), null when it is not known: then only the results are named. */
export function overlayLines(locale: Locale, manifest: ViewerDataset | null, run: RunInfo | null): [string, string][] {
  if (!manifest) return []
  const str = (v: unknown) => (typeof v === 'string' && v ? v : null)
  // The file's name first: the name written inside a copied case is often still the old one.
  const caseFile = str(manifest.meta.caseJsonc) ?? run?.casePath ?? null
  const lines: [string, string][] = [[t(locale, 'viewer.case'), caseFile ? fileName(caseFile) : (str(manifest.meta.caseName) ?? manifest.name)]]
  if (run) {
    const solver = (getBinary(run.binary)?.name ?? run.binary).replace(/^ofgpu-/, '')
    const model = str(manifest.meta.model)
    lines.push([t(locale, 'viewer.solver'), model ? `${solver} (${model})` : solver])
  }
  lines.push([t(locale, 'viewer.mesh'), `${manifest.cellCount.toLocaleString()} ${t(locale, 'viewer.cellsUnit')}`])
  if (run) {
    lines.push([t(locale, 'viewer.iter'), run.targetIter ? `${run.iter.toLocaleString()} / ${run.targetIter.toLocaleString()}` : run.iter.toLocaleString()])
    const residual = leadingField(run.lastResidual)
    if (residual) lines.push([`${t(locale, 'run.residual')} (${residual.field})`, residual.value.toExponential(1)])
  }
  return lines
}

export function OverlayInfo({ lines }: { lines: [string, string][] }) {
  if (!lines.length) return null
  return (
    <div className="v3d-card v3d-overlay" data-testid="viewer-overlay">
      {lines.map(([k, v]) => (
        <div key={k}>
          <span className="k">{k}: </span>
          <span>{v}</span>
        </div>
      ))}
    </div>
  )
}
