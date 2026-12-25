// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// GUI-02: mcp/server.mjs keeps a small table of its own (it has no dependencies); this holds it to the
// studio's registry, which sync.test.ts holds to the programs' usage texts.
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import { beforeAll, describe, expect, it } from 'vitest'
import { BINARIES, getBinary } from '@cfd/shared'
import { REPO_ROOT } from '../runs/test-helpers.js'

interface McpServer {
  SOLVERS: Record<string, { name: string; formats: string[]; options: Record<string, string> }>
  TOOLS: Array<{ name: string; inputSchema: { properties: Record<string, unknown> } }>
}

describe('mcp/server.mjs <-> the registry', () => {
  let mcp: McpServer
  beforeAll(async () => {
    mcp = (await import(/* @vite-ignore */ pathToFileURL(path.join(REPO_ROOT, 'mcp', 'server.mjs')).href)) as McpServer
  })

  it('runs every solver there is, on the case formats it reads', () => {
    expect(Object.values(mcp.SOLVERS).map((s) => s.name).sort()).toEqual(BINARIES.filter((b) => b.kind === 'solver' && !b.pending).map((b) => b.name).sort())
    for (const s of Object.values(mcp.SOLVERS)) expect([s.name, s.formats.map((f) => (f === 'dir' ? 'foamDir' : f)).sort()]).toEqual([s.name, [...getBinary(s.name)!.accepts].sort()])
  })

  it('hands a solver only flags it has, and offers every option in the tool', () => {
    const offered = Object.keys(mcp.TOOLS.find((t) => t.name === 'ofgpu_solve')!.inputSchema.properties)
    for (const s of Object.values(mcp.SOLVERS)) {
      const flags = getBinary(s.name)!.flags.map((f) => f.name)
      for (const [option, flag] of Object.entries(s.options)) {
        expect(flags, `${s.name} ${option}`).toContain(flag)
        expect(offered).toContain(option)
      }
    }
  })
})
