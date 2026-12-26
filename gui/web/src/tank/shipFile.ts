// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.). See LICENSE at the repository root.
// No GPL-licensed source was consulted.
// The ship's response file, from the person's own computer into the folder of the case (docs/17 C432): read here by the
// rule the listed ones are read by, and never written over a file that says something else.
import { parseTankRao, type TankWords } from '@cfd/shared'

/** The two calls of the workspace that this needs; `write` refuses with status 409 where `path` is there already. */
export interface ShipShelf {
  read(path: string): Promise<string>
  write(path: string, text: string): Promise<void>
}

const MOST_BYTES = 2_000_000

/** A table kept by a Korean Windows editor may be in its old encoding: read as such where it is no UTF-8. */
function textOf(bytes: Uint8Array): string {
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  } catch {
    return new TextDecoder('euc-kr').decode(bytes)
  }
}

/** A name every system takes, with an ending that the list looks for. */
export function shipFileName(name: string): string {
  const safe = name.replace(/^.*[\\/]/, '').replace(/[<>:"|?*\p{Cc}]/gu, '_').replace(/^\.+/, '').trim() || 'ship'
  return /\.(txt|csv|dat|rao)$/i.test(safe) ? safe : `${safe}.txt`
}

/** The name the form then holds, or why the file was not taken. */
export async function takeShipFile(file: { name: string; size: number; arrayBuffer(): Promise<ArrayBuffer> }, casePath: string, shelf: ShipShelf): Promise<{ rao: string } | { fault: TankWords }> {
  const name = shipFileName(file.name)
  if (file.size > MOST_BYTES) return { fault: { ko: `${name}: 파일이 너무 큽니다. 배의 응답 표가 아닌 듯합니다.`, en: `${name}: the file is too large to be a ship's response.` } }
  const text = textOf(new Uint8Array(await file.arrayBuffer()))
  const read = parseTankRao(text)
  if (!read.ok) return { fault: { ko: `${name}: ${read.ko} 작업 폴더에 넣지 않았습니다.`, en: `${name}: ${read.en} It was not put into the workspace.` } }
  const at = [...casePath.split('/').slice(0, -1), name].join('/')
  try {
    await shelf.write(at, text)
  } catch (err) {
    if ((err as { status?: number }).status !== 409) throw err
    if ((await shelf.read(at).catch(() => null)) !== text) {
      return { fault: { ko: `${at}: 이름이 같고 내용이 다른 파일이 이미 있어 덮어쓰지 않았습니다. 파일 이름을 바꾸어 다시 넣으세요.`, en: `${at}: a file of this name is there already and says something else, so it was not written over. Give yours another name and add it again.` } }
    }
  }
  return { rao: name }
}
