// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// What a data-centre case says of its patches and racks (GUI-23).
import fs from 'node:fs'
import { describe, expect, it } from 'vitest'
import { roomOf } from './room'

const shipped = JSON.parse(fs.readFileSync(new URL('../../../cases/coldAisle.dc.jsonc', import.meta.url), 'utf8').replace(/\/\/.*$/gm, '')) as Record<string, unknown>

describe('the room of a .dc.jsonc', () => {
  it('names what every patch of the shipped room is, its racks, and the height of their inlets', () => {
    expect(roomOf(shipped)).toEqual({
      patches: [
        { name: 'westWall', face: 'xmin', kind: 'adiabaticWall', wall: true },
        { name: 'corridorGrille', face: 'xmax', kind: 'tile', wall: false },
        { name: 'southWall', face: 'ymin', kind: 'adiabaticWall', wall: true },
        { name: 'northWall', face: 'ymax', kind: 'adiabaticWall', wall: true },
        { name: 'floorSupply', face: 'zmin', kind: 'tile', wall: false },
        { name: 'ceilingReturn', face: 'zmax', kind: 'fan', wall: false },
      ],
      racks: ['rackA', 'rackB'],
      boxes: [
        { name: 'rackA', min: [1.2, 0.4, 0.1], max: [1.8, 2, 2] },
        { name: 'rackB', min: [3, 0.4, 0.1], max: [3.6, 2, 2] },
      ],
      cut: { axis: 'z', position: 1.05 },
    })
  })
  it('C626: a rack without a box that can be read has a name and is not drawn', () => {
    const zone = { min: [0, 0, 0], max: [1, 1, 1] }
    const r = roomOf({ ...shipped, racks: [{ name: 'a' }, { name: 'b', zone: { min: [0, 0], max: [1, 1, 1] } }, { zone }, { name: 'c', zone }, { name: 'flat', zone: { min: [0, 0, 1], max: [1, 1, 1] } }] })
    expect([r?.racks, r?.boxes]).toEqual([['a', 'b', 'c', 'flat'], [{ name: 'c', ...zone }]])
  })
  it('cuts across gravity, through the middle of a room without racks, and is no room of any other case', () => {
    const up = roomOf({ ...shipped, air: { gravity: [0, -9.81, 0] } })
    expect(up?.cut).toEqual({ axis: 'y', position: 1.2 })
    expect(roomOf({ ...shipped, racks: [] })?.cut).toEqual({ axis: 'z', position: 1.5 })
    expect([roomOf({ mesh: { kind: 'cartesian' } }), roomOf(null), roomOf({ room: {} })]).toEqual([null, null, null])
  })
})
