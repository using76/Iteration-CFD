// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// A tank's result in the 3-D viewer: the liquid, which is what one looks at.
import { tankOtherWayPath, tankStillPath, type RunInfo, type ViewerCommand } from '@cfd/shared'
import type { Translate } from '../app/hooks'
import { useSessionStore } from '../state/sessionStore'
import { useUiStore, type Tab } from '../state/uiStore'
import { getViewerApi } from '../viewer'
import type { ShownResult } from './TankResultsView'

const LIQUID = '#3f86e0'
/** A plate stands in the liquid: it is seen through it. */
const LIQUID_OVER_PLATES = 0.55
const WALL = '#8fa3ba'

/** The liquid as a body inside a clear wall: the tank's own when the case has one, else the sides of the block. */
export function tankViewCommands(s: ShownResult, t: Translate): ViewerCommand[] {
  const field = s.liquid ? `alpha.${s.liquid}` : null
  const load: ViewerCommand = { type: 'load', path: s.result.viewer!, timeIndex: 'last', field }
  // The accurate program knows no baffles; plates in the case are then newer than its run.
  const own = s.shaped && s.result.kind === 'fast'
  // Liquid that hides nothing has nothing to show through it.
  const liquid = own && s.plates.length ? { opacity: LIQUID_OVER_PLATES } : {}
  const plates = (own ? s.plates : []).map((p, i): ViewerCommand => ({ type: 'addPlate', id: `tank-baffle-${i + 1}`, ...p, label: t('tank.baffleN', { n: i + 1 }) }))
  if (!field || s.flat) return [load, ...plates]
  return [
    load,
    { type: 'setRepresentation', mode: 'surface', opacity: 0.12 },
    { type: 'addIsoSurface', id: 'tank-liquid', field, values: [0.5], ...liquid, color: LIQUID, label: t('tank.viewLiquid') },
    ...(own ? ([{ type: 'addIsoSurface', id: 'tank-wall', field: 'open', values: [0.5], opacity: 0.18, color: WALL, label: t('tank.wall') }, { type: 'setRepresentation', mode: 'surface', opacity: 0 }] satisfies ViewerCommand[]) : []),
    ...plates,
  ]
}

export function showTank(s: ShownResult, t: Translate): void {
  const ui = useUiStore.getState()
  ui.openViewerTab()
  if (s.result.runId) ui.setActiveRun(s.result.runId)
  void (async () => {
    for (const cmd of tankViewCommands(s, t)) {
      const r = await getViewerApi().execute(cmd)
      if (!r.ok) return useSessionStore.getState().addNote('warning', `viewer: ${r.error?.code}: ${r.error?.message}`)
    }
  })()
}

/** The studio opens the viewer when a run ends; one whose tank is open shows its results there, as do the same tank standing still and the one with the wave mixing the other way, and one whose page 측정 is open. */
export function keepsTank(tabs: readonly Tab[], run: Pick<RunInfo, 'casePath'> | undefined): boolean {
  return run !== undefined && tabs.some((t) => (t.kind === 'monitors' && t.path === run.casePath) || (t.kind === 'tank' && t.path !== '' && (t.path === run.casePath || tankStillPath(t.path) === run.casePath || tankOtherWayPath(t.path) === run.casePath)))
}
