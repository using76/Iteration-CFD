// Field dropdown (with component sub-choice), tool buttons, representation
// presets and the settings gear.
import type { ReactElement } from 'react'
import { averageFieldName, t, type FieldComponent, type FieldInfo, type Locale } from '@cfd/shared'
import type { ViewerTool } from '../controller/model'
import { IconPan, IconRotate, IconSection, IconSelect, IconSettings, IconZoom } from './icons'

export type RepresentationPreset = 'surface' | 'surfaceEdges' | 'surfaceStreamlines' | 'wireframe' | 'slice' | 'iso' | 'outline' | 'points'

export const REPRESENTATION_PRESETS: readonly RepresentationPreset[] = ['surface', 'surfaceEdges', 'surfaceStreamlines', 'wireframe', 'slice', 'iso', 'outline', 'points']

const NAMED_FIELDS = ['U', 'p', 'p_rgh', 'T', 'k', 'epsilon', 'omega', 'nut', 'rho', 'alpha', 'Yv'] as const
const COMPONENTS: FieldComponent[] = ['magnitude', 'x', 'y', 'z']

export function fieldOptionValue(name: string, component: FieldComponent | null): string {
  return `${name}|${component ?? ''}`
}

export function fieldOptions(locale: Locale, fields: FieldInfo[]): { value: string; label: string }[] {
  const out: { value: string; label: string }[] = []
  for (const f of fields) {
    const named = NAMED_FIELDS.find((n) => n === f.name)
    const base = named ? t(locale, `viewer.field.${named}`) : (averageFieldName(f.name, locale === 'ko') ?? f.name)
    if (f.components === 3) for (const c of COMPONENTS) out.push({ value: fieldOptionValue(f.name, c), label: `${base} ${c === 'magnitude' ? t(locale, 'viewer.magnitude') : c.toUpperCase()}` })
    else out.push({ value: fieldOptionValue(f.name, null), label: base === f.name || base.endsWith(`(${f.name})`) ? base : `${base} (${f.name})` })
  }
  return out
}

const TOOLS: { tool: ViewerTool; Icon: (p: { size?: number }) => ReactElement }[] = [
  { tool: 'select', Icon: IconSelect },
  { tool: 'pan', Icon: IconPan },
  { tool: 'rotate', Icon: IconRotate },
  { tool: 'zoom', Icon: IconZoom },
  { tool: 'section', Icon: IconSection },
]

export interface ToolbarProps {
  locale: Locale
  fields: FieldInfo[]
  fieldValue: string
  onField: (name: string, component: FieldComponent | null) => void
  tool: ViewerTool
  onTool: (t: ViewerTool) => void
  representation: RepresentationPreset
  onRepresentation: (r: RepresentationPreset) => void
  settingsOpen: boolean
  onToggleSettings: () => void
  disabled: boolean
}

export function Toolbar(p: ToolbarProps) {
  const options = fieldOptions(p.locale, p.fields)
  return (
    <div className="v3d-toolbar" data-testid="viewer-toolbar">
      <select
        className="v3d-select field"
        title={t(p.locale, 'viewer.field')}
        value={p.fieldValue}
        disabled={p.disabled || !options.length}
        onChange={(e) => {
          const [name, comp] = e.target.value.split('|')
          p.onField(name, (comp || null) as FieldComponent | null)
        }}
      >
        {!options.length && <option value="">{t(p.locale, 'viewer.field')}</option>}
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
      <div className="spacer" />
      <div className="v3d-tools" role="toolbar">
        {TOOLS.map(({ tool, Icon }) => (
          <button key={tool} className={p.tool === tool ? 'active' : ''} title={t(p.locale, `viewer.tool.${tool}`)} onClick={() => p.onTool(tool)} data-tool={tool}>
            <Icon size={16} />
          </button>
        ))}
      </div>
      <div className="spacer" />
      <select className="v3d-select rep" title={t(p.locale, 'viewer.representation')} value={p.representation} disabled={p.disabled} onChange={(e) => p.onRepresentation(e.target.value as RepresentationPreset)}>
        {REPRESENTATION_PRESETS.map((r) => (
          <option key={r} value={r}>
            {t(p.locale, `viewer.rep.${r}`)}
          </option>
        ))}
      </select>
      <button className={`v3d-iconbtn${p.settingsOpen ? ' active' : ''}`} title={t(p.locale, 'common.settings')} onClick={p.onToggleSettings} data-testid="viewer-settings-button">
        <IconSettings size={16} />
      </button>
    </div>
  )
}
