// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
import { describe, expect, it } from 'vitest'
import type { FieldInfo } from '@cfd/shared'
import { fieldOptions } from './Toolbar'

describe('the fields of a humid room', () => {
  it('GUI-23: water vapour is named, and its name in the files stays beside it', () => {
    const Yv: FieldInfo = { name: 'Yv', components: 1, location: 'cell', range: null, unit: 'kg/kg', perTime: [] }
    expect([fieldOptions('ko', [Yv])[0].label, fieldOptions('en', [Yv])[0].label]).toEqual(['수증기 질량 비율 (Yv)', 'Water vapour mass fraction (Yv)'])
  })
})
