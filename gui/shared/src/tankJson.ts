// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// What the tank files share to look into a case that may hold anything, and the words of ofgpu-ultrafast's reader.
export type Json = Record<string, unknown>
export const isObj = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v)
export const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
export const obj = (v: unknown): Json => (isObj(v) ? v : {})

/** What a type is to the program's reader. */
export const kindWords = (v: unknown): string => (v === null ? 'null' : typeof v === 'string' ? `string ${JSON.stringify(v)}` : typeof v === 'boolean' ? `boolean \`${v}\`` : Array.isArray(v) ? 'sequence' : typeof v === 'object' ? 'map' : `${Number.isInteger(v) ? 'integer' : 'floating point'} \`${String(v)}\``)
export const UNKNOWN_KEY = 'not a key this solver knows; ofgpu-ultrafast solves two phases in a tank'
