// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
import { defineConfig } from 'vitest/config'

// A test here may start Python or read a whole mesh, which on a machine busy with
// solver builds takes longer than vitest's 5 s though nothing is wrong (docs/17, C380).
export default defineConfig({ test: { testTimeout: 30_000 } })
