// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// A tank's result in the 3-D viewer: the liquid, which is what one looks at.
import type { RunInfo, ViewerCommand } from '@cfd/shared'
import { useSessionStore } from '../state/sessionStore'
import { useUiStore, type Tab } from '../state/uiStore'
import { getViewerApi } from '../viewer'
import type { ShownResult } from './TankResultsView'

export function tankViewCommands(s: ShownResult): ViewerCommand[] {
  const field = s.liquid ? `alpha.${s.liquid}` : null
  const load: ViewerCommand = { type: 'load', path: s.result.viewer!, timeIndex: 'last', field }
  if (!field || s.flat) return [load]
  return [load, { type: 'setRepresentation', mode: 'surface', opacity: 0.12 }, { type: 'addIsoSurface', id: 'tank-liquid', field, values: [0.5] }]
}

export function showTank(s: ShownResult): void {
  const ui = useUiStore.getState()
  ui.openViewerTab()
  if (s.result.runId) ui.setActiveRun(s.result.runId)
  void (async () => {
    for (const cmd of tankViewCommands(s)) {
      const r = await getViewerApi().execute(cmd)
      if (!r.ok) return useSessionStore.getState().addNote('warning', `viewer: ${r.error?.code}: ${r.error?.message}`)
    }
  })()
}

/** The studio opens the viewer when a run ends; one whose tank is open shows its results there. */
export function keepsTank(tabs: readonly Tab[], run: Pick<RunInfo, 'casePath'> | undefined): boolean {
  return run !== undefined && tabs.some((t) => t.kind === 'tank' && t.path !== '' && t.path === run.casePath)
}
