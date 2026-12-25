import { isMac, useT } from '../../app/hooks'
import { useUiStore } from '../../state/uiStore'
import { Icon } from '../common/Icon'

export function EmptyState() {
  const t = useT()
  const openTankTab = useUiStore((s) => s.openTankTab)
  const mod = isMac() ? '⌘' : 'Ctrl'
  return (
    <div className="empty-state" data-testid="empty-state">
      <Icon name="logo" size={48} />
      <h3>{t('tab.emptyTitle')}</h3>
      <p>{t('tab.emptyBody')}</p>
      <button className="btn btn-primary" onClick={() => openTankTab('')} data-testid="empty-new-tank">
        <Icon name="tank" size={14} /> {t('tank.new')}
      </button>
      <div className="keys">
        <span>
          <span className="kbd">{mod}+K</span> {t('palette.placeholder')}
        </span>
        <span>
          <span className="kbd">{mod}+J</span> {t('palette.toggleBottom')}
        </span>
      </div>
    </div>
  )
}
