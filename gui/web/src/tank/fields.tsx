// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The tank form's inputs.
import { useEffect, useState, type ReactNode } from 'react'

export const shown = (v: number, digits = 4): string => String(Number(v.toPrecision(digits)))

export function Row({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <label className="tank-row">
      <span className="tank-label">
        {label}
        {hint ? <small>{hint}</small> : null}
      </span>
      <span className="tank-value">{children}</span>
    </label>
  )
}

/** A number with its unit. What is typed goes on as soon as it is a number; `empty` lets the box be cleared (null). */
export function Num({ value, unit, onChange, empty, id, step = 'any', label }: { value: number | null; unit: string; onChange(v: number | null): void; empty?: boolean; id?: string; step?: string; label?: string }) {
  const [text, setText] = useState(value === null ? '' : String(value))
  useEffect(() => {
    // The value was changed elsewhere (another field, a reload), not by this box.
    setText((t) => (t.trim() !== '' && Number(t) === value ? t : value === null ? '' : String(value)))
  }, [value])
  return (
    <>
      <input
        type="number"
        className="tank-num"
        data-testid={id}
        aria-label={label}
        step={step}
        value={text}
        onChange={(e) => {
          setText(e.target.value)
          const v = e.target.value.trim()
          if (v === '') {
            if (empty) onChange(null)
          } else if (Number.isFinite(Number(v))) onChange(Number(v))
        }}
        onBlur={() => setText(value === null ? '' : String(value))}
      />
      <span className="tank-unit">{unit}</span>
    </>
  )
}

export function Choice<T extends string>({ value, options, onChange, id, label }: { value: T; options: Array<{ value: T; label: string; title?: string; disabled?: boolean }>; onChange(v: T): void; id?: string; label?: string }) {
  return (
    <span className="tank-choice" role="group" aria-label={label} data-testid={id}>
      {options.map((o) => (
        <button key={o.value} type="button" className={o.value === value ? 'on' : ''} aria-pressed={o.value === value} title={o.title} disabled={o.disabled} data-value={o.value} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </span>
  )
}

export function Pick<T extends string>({ value, options, onChange, id, label }: { value: T; options: Array<{ value: T; label: string; disabled?: boolean }>; onChange(v: T): void; id?: string; label?: string }) {
  return (
    <select className="tank-pick" value={value} data-testid={id} aria-label={label} onChange={(e) => onChange(e.target.value as T)}>
      {options.map((o) => (
        <option key={o.value} value={o.value} disabled={o.disabled}>
          {o.label}
        </option>
      ))}
    </select>
  )
}

export function Card({ title, children, id }: { title: string; children: ReactNode; id: string }) {
  return (
    <section className="tank-card" data-testid={`tank-card-${id}`}>
      <h3>{title}</h3>
      {children}
    </section>
  )
}
