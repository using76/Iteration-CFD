// Hosts the viewer module's Viewer3D and hands it the runs, of which it names
// the one that made the results it shows.
import { useEffect } from 'react'
import { useLocale } from '../../app/hooks'
import { useSessionStore } from '../../state/sessionStore'
import { useUiStore } from '../../state/uiStore'
import { Viewer3D } from '../../viewer'
import { getWsClient } from '../../ws/client'

export function ViewerTab({ active }: { active: boolean }) {
  const locale = useLocale()
  const runs = useSessionStore((s) => s.runs)
  const viewSplit = useUiStore((s) => s.viewSplit)
  const focusedView = useUiStore((s) => s.focusedView)
  const setFocusedView = useUiStore((s) => s.setFocusedView)

  useEffect(() => {
    if (!active) return
    getWsClient().viewer.attach()
    const id = setTimeout(() => getWsClient().viewer.attach(), 500)
    return () => clearTimeout(id)
  }, [active])

  return (
    <div className={`viewer-tab${viewSplit ? ' split' : ''}`} data-testid="viewer-tab">
      <div
        className={`viewer-pane${viewSplit && focusedView === 'A' ? ' focused' : ''}`}
        data-view="A"
        onMouseDown={() => viewSplit && setFocusedView('A')}
      >
        <Viewer3D view="A" runs={runs} locale={locale} />
      </div>
      {viewSplit ? (
        <div className={`viewer-pane${focusedView === 'B' ? ' focused' : ''}`} data-view="B" onMouseDown={() => setFocusedView('B')}>
          <Viewer3D view="B" runs={runs} locale={locale} />
        </div>
      ) : null}
    </div>
  )
}
