// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
import { describe, expect, it } from 'vitest'
import { runName, tankRunLabel } from './runName'

describe('a run\'s name (C383)', () => {
  it('a tank\'s run is named in the language of the screen, whichever it was started in', () => {
    for (const binary of ['ofgpu-ultrafast', 'ofgpu-vof', 'ofgpu-ultrafast-verify', 'ofgpu-ultrafast-map']) {
      const [ko, en] = [tankRunLabel(binary, '질소: 1.jsonc', 'ko'), tankRunLabel(binary, '질소: 1.jsonc', 'en')]
      expect(ko).not.toBe(en)
      for (const label of [ko, en]) expect([runName({ binary, label }, 'ko'), runName({ binary, label }, 'en')]).toEqual([ko, en])
    }
  })

  it('every other label stays as it was given, and a run without one is its program', () => {
    expect(runName({ binary: 'ofgpu-ultrafast', label: 'my screening' }, 'ko')).toBe('my screening')
    expect(runName({ binary: 'ofgpu-lowmach', label: 'Fast: x' }, 'ko')).toBe('Fast: x')
    expect(runName({ binary: 'ofgpu-lowmach', label: null }, 'ko')).toBe('ofgpu-lowmach')
  })
})
