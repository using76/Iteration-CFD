// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-16 (C548): the top bar gives the width back in the search box, not in letters that fold or lie over each other.
// No browser lays this out here: what is held is what made it overlap, a side that may be narrower than its content.
import fs from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'

const css = fs.readFileSync(path.join(import.meta.dirname, '../../styles/app.css'), 'utf8')
const rule = (name: string) => css.split('\n').find((l) => l.startsWith(`${name} {`)) ?? ''

describe('the top bar', () => {
  it('has sides that keep the width of their content, and names on one line', () => {
    for (const side of ['.titlebar-left', '.titlebar-right']) expect(rule(side)).not.toMatch(/min-width: 0/)
    for (const name of ['.brand', '.gpu-badge', '.profile-chip']) expect(rule(name)).toContain('white-space: nowrap')
  })
})
