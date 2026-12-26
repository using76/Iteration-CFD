// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// An open geometry tab follows its file: when a boolean writes the same
// result file again, the tab shows the new one without being reopened.
import { beforeEach, describe, expect, it, vi } from 'vitest'
vi.mock('../api/rest', () => ({ api: { geometryOpen: vi.fn(), geometryImportStep: vi.fn() } }))
import type { GeometryInfo } from '@cfd/shared'
import { api } from '../api/rest'
import { fsEvents } from './fsEvents'
import { followGeometry, useGeometryStore } from './geometryStore'

const OUT = 'cases/two-cut.stl'
const answer = (id: string, triangleCount: number) => ({ id, info: { id, path: OUT, triangleCount } as unknown as GeometryInfo })
const settled = () => new Promise((r) => setTimeout(r, 0))
const entry = () => useGeometryStore.getState().byPath[OUT]

beforeEach(() => {
  useGeometryStore.setState({ byPath: {} })
  vi.mocked(api.geometryOpen).mockReset()
})

describe('followGeometry', () => {
  it('reads the file again when it is written over, and only then', async () => {
    vi.mocked(api.geometryOpen).mockResolvedValueOnce(answer('g1', 24)).mockResolvedValueOnce(answer('g2', 36))
    const stop = followGeometry(OUT)
    await settled()
    expect(entry()).toMatchObject({ status: 'ready', id: 'g1' })
    fsEvents.emit(['cases/other.stl'])
    await settled()
    expect(api.geometryOpen).toHaveBeenCalledTimes(1)
    fsEvents.emit([OUT])
    await settled()
    expect(entry()).toMatchObject({ status: 'ready', id: 'g2', info: { triangleCount: 36 } })
    stop()
    fsEvents.emit([OUT])
    await settled()
    expect(api.geometryOpen).toHaveBeenCalledTimes(2)
  })

  it('an answer that comes after a later one is not shown', async () => {
    let first: (v: ReturnType<typeof answer>) => void = () => undefined
    vi.mocked(api.geometryOpen).mockReturnValueOnce(new Promise((r) => (first = r)) as never).mockResolvedValueOnce(answer('g2', 36))
    const stop = followGeometry(OUT)
    fsEvents.emit([OUT])
    await settled()
    first(answer('g1', 24))
    await settled()
    expect(entry()).toMatchObject({ id: 'g2' })
    stop()
  })
})
