# MCP 사용법 — Iterations / ofgpu MCP server

AI 클라이언트가 이 저장소의 솔버를 **직접 실행**하게 하는 MCP 서버입니다.
Claude Code, Claude Desktop, 그 밖에 Model Context Protocol을 말하는 어떤
클라이언트든 붙일 수 있습니다. 붙이고 나면 "이 STL로 격자 만들고 k-epsilon으로
2500번 돌려줘" 한마디에 실제 GPU에서 계산이 돕니다.

An MCP server that lets an AI client **actually run** the solvers in this
repository. Works with Claude Code, Claude Desktop, or any client that speaks the
Model Context Protocol. Once it is connected, "mesh this STL and solve it with
k-epsilon for 2,500 iterations" runs on the real GPU.

---

## 1. 준비물 / What you need

| | |
|---|---|
| Node.js | 18 이상 (의존성은 없습니다 — 파일 하나입니다) |
| GPU | CUDA 13을 지원하는 NVIDIA GPU |
| 솔버 바이너리 | `rust/target/release/ofgpu-*` 또는 설치 프로그램이 넣어 준 `bin/` |

바이너리가 없다면 저장소 루트에서:

```powershell
cd rust
cargo build --release
```

빠른 출렁임 솔버(`ofgpu-ultrafast`)는 따로 빌드합니다. `ultrafast-mode` 폴더에서 같은 명령을 쓰십시오.

설치 프로그램(`iterations-*.exe`)으로 설치했다면 이미 있습니다 —
보통 `C:\Program Files\Iterations\bin`.

---

## 2. 붙이기 / Connecting

### Claude Code

프로젝트 루트에서 한 줄이면 됩니다.

```powershell
claude mcp add ofgpu -- node "C:\path\to\Iteration-CFD\mcp\server.mjs"
```

작업 폴더와 바이너리 위치를 명시하려면:

```powershell
claude mcp add ofgpu ^
  -e OFGPU_WORKSPACE=C:\path\to\Iteration-CFD ^
  -e OFGPU_BIN_DIR=C:\path\to\Iteration-CFD\rust\target\release ^
  -- node "C:\path\to\Iteration-CFD\mcp\server.mjs"
```

붙었는지 확인: `claude mcp list`

### Claude Desktop

`claude_desktop_config.json`에 다음을 넣습니다.
(Windows: `%APPDATA%\Claude\claude_desktop_config.json`,
macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "ofgpu": {
      "command": "node",
      "args": ["C:\\path\\to\\Iteration-CFD\\mcp\\server.mjs"],
      "env": {
        "OFGPU_WORKSPACE": "C:\\path\\to\\Iteration-CFD",
        "OFGPU_BIN_DIR": "C:\\path\\to\\Iteration-CFD\\rust\\target\\release"
      }
    }
  }
}
```

넣고 나서 Claude Desktop을 완전히 종료했다가 다시 켜야 반영됩니다.

### 그 밖의 클라이언트 / Other clients

stdio로 JSON-RPC를 주고받는 표준 MCP 서버입니다. 실행 명령은
`node <경로>/mcp/server.mjs` 하나뿐이고, 설정은 아래 환경 변수로만 합니다.

---

## 3. 환경 변수 / Environment

| 변수 | 뜻 | 기본값 |
|---|---|---|
| `OFGPU_WORKSPACE` | 도구가 읽고 쓸 수 있는 **유일한** 폴더 | 서버를 띄운 현재 폴더 |
| `OFGPU_BIN_DIR` | `ofgpu-*` 실행 파일이 있는 폴더 | `mcp/` 옆의 `rust/target/release`. `ofgpu-ultrafast`는 여기에 없으면 `ultrafast-mode/target/release`에서도 찾습니다 |
| `OFGPU_MCP_TIMEOUT_S` | 도구 하나가 돌 수 있는 최대 초 | `3600` |

---

## 4. 도구 목록 / The tools

| 도구 | 하는 일 | 읽기 전용 |
|---|---|---|
| `ofgpu_probe` | GPU를 확인하고 장치 결과가 호스트 결과와 비트 단위로 같은지 검사 | ○ |
| `ofgpu_list_cases` | 작업 폴더의 케이스 목록 — `*.jsonc`와 OpenFOAM 케이스 디렉터리, 격자·결과 유무까지 | ○ |
| `ofgpu_generate_mesh` | 바로 돌릴 수 있는 케이스 생성. `stl`을 주면 컷셀로 형상을 파냅니다 | |
| `ofgpu_solve` | 솔버 11종 중 하나 실행, 잔차나 스텝 로그의 끝부분을 돌려줍니다 | |
| `ofgpu_map` | 탱크 하나를 채운 양 · 움직임의 주기와 크기 등 여러 조건의 모든 조합으로 돌리고, 가장 나쁜 조건이 든 보고서를 돌려줍니다 | |
| `ofgpu_verify` | 빠른 출렁임 솔버(`ultrafast`)의 답을 정확한 솔버(`vof`)나 더 잘게 나눈 격자와 비교하고 판정이 든 보고서를 돌려줍니다 | |
| `ofgpu_fluid` | 액화가스(질소·수소·이산화탄소·메탄·산소)와 그 증기가 그 절대압력에서 갖는 끓는점·증발잠열·밀도·점도 등. GPU를 쓰지 않습니다 | ○ |
| `ofgpu_validate` | 검증 스위트 실행 (인위해법·해석해·공개 벤치마크) | ○ |
| `ofgpu_read_case_file` | 케이스 파일 한 개 읽기 (최대 400줄) | ○ |

`ofgpu_solve`의 `solver` 값과 읽는 케이스:

| `solver` | 읽는 케이스 | 받는 항목 |
|---|---|---|
| `k-epsilon` | 폴더, `*.jsonc` | `iterations`, `checkEvery`, `output`, `monitor` |
| `k-omega`, `sa` | 폴더 | 위와 같음 |
| `lowmach` | 폴더, `*.jsonc` | 위에 더해 `endTime`, `deltaT`, `writeInterval` |
| `buoyant` | 폴더 | `lowmach`와 같음 |
| `plume` | 폴더 | `lowmach`와 같고 `output`과 `monitor`는 없음 |
| `compressible` | 폴더, 기체 물성이 적힌 `*.jsonc` | `iterations`, `checkEvery`, `writeInterval`, `output`, `monitor` |
| `vof` | 폴더, `vof`가 적힌 `*.jsonc` | `endTime`, `deltaT`, `writeInterval`, `maxCo`, `tankHistory`, `graph`, `checkEvery`, `output`, `monitor` |
| `ultrafast` | `vof`가 적힌 `*.jsonc` | `endTime`, `writeInterval`, `maxCo`, `cells`, `checkEvery` |
| `cht`, `datacentre` | 전용 `*.jsonc` | 없음. 케이스가 정합니다 |

`vof`의 `graph: true`는 스텝마다 할 일을 한 묶음으로 그래픽카드에 보냅니다. 답은 마지막 비트까지 같고, 칸이 수십만 개까지이거나
다른 프로그램이 카드를 함께 쓸 때 빨라집니다. 난류 모델, `GAMG`, `backward`, 1보다 큰 `outerCorrectors`, `marangoni`가 있는
케이스와 단정밀도 빌드는 거절합니다. `datacentre`는 끝나면 격자와 마지막 상태를 `<stem>_jsonc/`에 적습니다.

`graph: true` of `vof` sends each step to the card as one CUDA graph: the same numbers to the bit, sooner on up to some
hundred thousand cells or on a card that other programs use. It is refused with a turbulence closure, `GAMG`, `backward`,
`outerCorrectors` above 1 or `marangoni`, and by the single build. `datacentre` writes its mesh and its last state into
`<stem>_jsonc/` when it is done.

솔버에 없는 항목을 주면 실행하지 않고 그 항목의 이름을 알려 줍니다. `commandOnly: true`를 주면
실행하지 않고 명령 줄만 돌려줍니다.

Options a solver does not have are refused by name. `commandOnly: true` returns the
command line and runs nothing.

### 점의 값, 벽이 받는 힘, 시간 평균 / Points, forces on walls, time averages

위 표에 `monitor`가 있는 일곱 솔버는 고른 점의 값(`probes`)을 `probes.csv`에, 고른 벽이 받는 힘과 모멘트(`forces`)를
`forces.csv`에 적고, 정한 시각부터의 평균과 분산(`average`)을 결과에 함께 적습니다. `*.jsonc` 케이스는 `output` 안에 세 항목을
적고, 폴더 케이스는 세 항목을 적은 파일을 `monitor`로 줍니다. 표의 `#`로 시작하는 줄에 축, 단위, 힘에 든 압력이 적혀 있으니
숫자를 말하기 전에 읽으십시오. 평균은 시간에 따라 푸는 계산에서만 냅니다. `ultrafast`에는 `loads`와 `pressurePoints`가 있습니다.

The seven solvers with `monitor` in the table write values at points (`probes`) to `probes.csv`, the force and moment on
chosen walls (`forces`) to `forces.csv`, and averages with their variance from a given time on (`average`) into the
results. A `*.jsonc` case has the three keys in its `output`; a case directory gets them from a file named by `monitor`.
The lines of a table that begin with `#` say its axes, its units and which pressure is in the force: read them before
giving a number. Averages need a run in time. `ultrafast` has `loads` and `pressurePoints` instead.

### 출렁이는 탱크 / A sloshing tank

여러 조건을 한 번에 보려면 `ofgpu_map`을 쓰십시오. `checkOnly: true`는 몇 개를 돌리는지와 돌릴 수 없는 조건만 말합니다.
시간 제한에 걸리면 같은 호출이 이어서 돕니다. `trust`가 `no`인 줄은 까닭(`warnings`)과 함께만 인용하고, 빈칸은 0이 아닙니다.

`ofgpu_map` runs every combination of ranges; `checkOnly: true` only counts them and names those that
cannot be run. After a time limit the same call goes on. A row whose `trust` is `no` is quoted only
with its `warnings`, and an empty figure is not zero.

`ultrafast`로 여러 조건을 몇 초씩 돌려 보고, 고른 조건은 `ofgpu_verify`로 확인하십시오.
`against: "vof"`는 정확한 솔버를 함께 돌리므로 몇 분에서 몇 시간이 걸립니다. 시간 제한은
`OFGPU_MCP_TIMEOUT_S`입니다. 보고서는 케이스 옆의 `<케이스>_verify/verify.md`에도 남습니다.
두 솔버가 맞는다는 것이 실험과 맞는다는 뜻은 아닙니다. 수면이 부서지면 증발량은 끝나는 시각의 값만으로 25 % 안인지
판정합니다. 부서진 수면의 법칙이 두 솔버에서 같으므로, 이때 맞는 것은 같은 법칙을 두 번 셈한 것입니다.

액화가스는 케이스에 이름과 절대압력(Pa)만 적어도 됩니다. `"fluid": "nitrogen", "pressure": 101325`를 `vof`에
넣으면 `ultrafast`, `vof`, `ofgpu_verify`가 모두 두 상의 값을 표에서 채웁니다. 케이스에 직접 적은 값이 먼저입니다.
그 값은 `ofgpu_fluid`로 볼 수 있습니다. `vof`가 ``unknown field `fluid` ``라고 거부하면 이름을 모르는 옛 판이니
`ofgpu-vof`를 새로 빌드하거나 값을 숫자로 적으십시오.

`ofgpu_fluid` gives a cryogen's numbers at a pressure. A case may name the fluid (`vof.fluid`, `vof.pressure`)
for `ultrafast`, `vof` and `ofgpu_verify` alike; a number the case states itself goes first. A `vof` that answers
``unknown field `fluid` `` is an older build: build `ofgpu-vof` anew, or write the numbers.

밀폐 탱크(`vof.gasSpace`)와 부력(`vof.buoyancy`)은 `ultrafast`와 `vof`가 모두 풉니다. 밀폐 탱크는 들어온 열로 기체 압력이
오르고, `"vent": {"setPressure": 150000}`(절대압력, Pa)을 적으면 그 압력에서 기체를 내보냅니다. `ofgpu_verify`는
이런 탱크를 아직 `against: "finerCells"`로만 받고, 이것은 칸 크기를 보는 검사이지 다른 솔버의 확인이 아닙니다.
두 솔버를 견주려면 `vof`도 따로 돌려 두 `tankHistory.csv`를 나란히 보십시오. `vof`가 ``unknown field `gasSpace` ``라고
거부하면 옛 판이니 새로 빌드하십시오.
하루 증발률은 몇 초의 계산을 하루로 늘린 값입니다. 그 움직임과 그만큼 지난 온도층에만 맞고, 수면이 부서지면
칸 크기와 시간 간격에 따라서도 달라집니다. 선박의 BOR로 쓰지 마십시오.

`ultrafast` and `vof` both run a closed tank (`vof.gasSpace`, with an optional `vent`) and buoyancy (`vof.buoyancy`).
`ofgpu_verify` takes them with `against: "finerCells"` alone so far, a check of the cells and not a second opinion: to
compare the two solvers run `vof` as well and set the two `tankHistory.csv` side by side. A `vof` that answers
``unknown field `gasSpace` `` is an older build. A boil-off a day is a run of seconds stretched to a day: it holds for that
motion and that age of the warm layer alone and is not a ship's BOR.

벽에서 들어오는 열도 `ultrafast`만 풉니다. 벽의 `T`에 `{"type": "externalConvection", "h": 0.05, "TInf": 300}`을
적으면 바깥의 열이 들어옵니다. `h`는 단열재의 열전도율을 두께로 나눈 값(W/(m²·K))입니다. 벽 자체가 지닌 열은
`"wall": {"rhoCpDelta": 2000, "TStart": 30}`으로 적습니다. 벽을 따라 데워진 액체가 오르는
것은 계산에 없습니다.

벽이 끓는점보다 뜨거우면 `"phaseChange": {"model": "InterfaceHeat", "boiling": "poolBoiling"}`으로 벽에서 끓는 열을
넣습니다. 유체 이름(`vof.fluid`)이 있어야 합니다. 이 열은 두세 배까지 틀릴 수 있습니다. 압력이 오르는 밀폐
탱크에서는 끓은 양(`wallBoiled`)과 압력이 칸 크기에 매이므로 값을 쓰기 전에 `finerCells`로 확인하십시오.

Heat through the walls is for `ultrafast` alone too: `T` with `externalConvection`, `h` (the insulation's conductivity
over its thickness) and `TInf`, and the wall's own heat in `wall`. No liquid rises along the
wall. `"boiling": "poolBoiling"` in `vof.phaseChange` boils liquid at walls hot enough for it (it needs `vof.fluid`). That
heat may be wrong by a factor of two or three. In a closed tank whose pressure rises, the boiled mass (`wallBoiled`) and
the pressure depend on the cells: check with `finerCells` before you use a figure.

부서지지 않는 파도가 수면 아래 온도층을 섞는 몫은 `"phaseChange"`에 `"mixing": "waves"`를 적으면 넣습니다(`ultrafast`만
압니다. 적지 않으면 `"none"`). 작은 탱크에서 잰 식이고 배의 탱크에서는 확인되지 않았습니다. 배의 탱크에서는 이
한 줄이 증발량을 1.3~4.3배, 탱크에 따라 그보다 더 바꾸므로, 넣은 계산과 뺀 계산을 모두 돌려 두 값을 함께 쓰십시오. 두 값은
한계가 아니며, 실제 값은 둘보다 클 수 있습니다. 식을 만들 때 쓰지 않은 실험에서 살살 흔들었더니 압력이 10.1 % 떨어졌는데
계산은 빼면 1.4~2.8 %, 넣으면 2.1~4.2 %였습니다. `ofgpu_verify`는 `vof`를 돌릴 때 이 항목을 빼고, 파도가 층을 섞은 계산이면 증발량은 판정하지 않습니다.

`"mixing": "waves"` in `vof.phaseChange` counts what waves that do not break mix into the warm layer under the surface
(`ultrafast` alone; `"none"` when it is absent). The law was measured in small tanks and is untested in a ship's, where it
changes the evaporated mass 1.3 to 4.3 times or more: run such a tank with it and without, and give both
values. They are no bounds: the true value can be larger than both. In a gentle experiment that the law was not made from,
the pressure fell by 10.1 % where the runs gave 1.4 to 2.8 % without it and 2.1 to 4.2 % with it.
`ofgpu_verify` takes the key out for `vof` and, where waves did mix the layer, leaves the evaporated mass unjudged.

탱크가 받는 힘은 `"loads": {}`을 `vof`에 넣으면 `tankLoads.csv`에, 벽 위 점의 압력은
`"pressurePoints": [{"name": "P1", "position": [0, 0.3, 0.4]}]`을 넣으면 `tankPressures.csv`에 스텝마다 적힙니다.
`ultrafast`만 아는 항목이라 `vof`를 따로 돌리려면 두 항목을 빼야 합니다. `ofgpu_verify`는 알아서 뺍니다.
파도가 부딪히는 순간의 가장 큰 압력은 칸을 잘게 나눌수록 커지므로 설계 값으로 쓰거나 인용하지 마십시오.

`"loads": {}` in `vof` writes the force and the moment on the tank to `tankLoads.csv`, and `pressurePoints` the pressure at
points of its walls to `tankPressures.csv`, both at every step. `ultrafast` alone knows the two keys: take them out before you
run `vof` on its own (`ofgpu_verify` does so by itself). The largest pressure where a wave hits grows as the cells shrink: it
is no design figure and must not be quoted.

바다의 파도로 배를 흔들려면 `vof.motion`에 `centre`와 `"spectrum": {"Hs": 4, "Tp": 10, "heading": 90, "rao": "ship.txt", "seed": 1}`을
적습니다. `ultrafast`만 읽고, `ofgpu_verify`는 만든 움직임을 표로 적어 `vof`에도 줍니다. `rao`는 케이스 옆의 배의 응답 파일이며 없으면
계산하지 않습니다. 배의 응답을 지어내지 마십시오. 설명서의 보기 숫자도 배의 값이 아닙니다. 피크 주기 100개보다 짧은 계산의 가장 큰 값은
그 바다의 가장 큰 값이 아닙니다.

A sea moves the ship by `centre` and `"spectrum": {"Hs", "Tp", "heading", "rao", "seed"}` in `vof.motion`. `ultrafast` alone reads
it; `ofgpu_verify` hands `vof` the motion as a table. `rao` is the file of the ship's response beside the case, without which nothing
is run: never make one up, and the numbers of the manual's example are no ship's. The largest values of a run shorter than 100 peak
periods are not those of the sea.

칸막이 없는 상자 탱크라면 `vof`의 압력 풀이에 `"solver": "PCG", "preconditioner": "cartesianMG"`를 적으십시오
(`numerics.solvers`의 `p_rgh`). `DIC`와 허용 오차 안에서 같은 답을 훨씬 빨리 냅니다. 상자가 아닌 격자에서는
거절하므로 `DIC`를 씁니다. `lowmach`와 `buoyant`도 상자 격자(주기 경계 없음)에서 `p`에 같은 두 낱말을 받고,
`lowmach`는 복사 P1의 `G`에도 받습니다. 폴더 케이스에서는 `system/fvSolution`에 적습니다. `U`, `T`, `k`에 적거나 `-graph`로 돌리면 거절합니다.

On a box without plates give `p_rgh` in `numerics.solvers` `"solver": "PCG", "preconditioner": "cartesianMG"`: `vof` then gives
the answer of `DIC`, to the stated tolerance, much sooner. Any other mesh is refused; it takes `DIC`.
`lowmach` and `buoyant` take the same two words for `p` on a box without a cyclic pair, and `lowmach` for `G` of radiation P1 too; a
folder has them in `system/fvSolution`. On `U`, `T` or `k`, and with `-graph`, they are refused.

---

## 5. 해 보기 / A first conversation

동봉된 경주차 샘플([`cases/racecar.md`](../cases/racecar.md))로 시작하는 것이
가장 빠릅니다. 클라이언트에 이렇게 말하면 됩니다.

> GPU 먼저 확인하고, `cases/racecar.stl`을 `big` 프리셋 128 격자에 컷셀로 넣어서
> `cases/racecar_case`를 만들어 줘. 다 되면 k-epsilon으로 2500번 돌리고 잔차가
> 어떻게 떨어졌는지 알려 줘.

클라이언트는 `ofgpu_probe` → `ofgpu_generate_mesh` → `ofgpu_solve`를 차례로
부릅니다. 격자 생성이 10–20분 걸린다는 것만 감안하십시오 — 형상 분류가
CPU에서 도는 구간입니다. 솔브는 40초 안팎입니다.

> Check the GPU, then cut `cases/racecar.stl` into a 128-cube `big` block as
> `cases/racecar_case`, and when that finishes solve it with k-epsilon for 2,500
> iterations and tell me how the residuals came down.

---

## 6. 무엇을 못 하게 되어 있는가 / What it will not do

이 서버는 AI가 부르는 것이므로, 부를 수 있는 범위를 좁게 못 박아 두었습니다.

- **셸이 없습니다.** 자식 프로세스는 언제나 인자 배열로 실행되고, 실행 파일은
  이 파일이 이름으로 찾아낸 `ofgpu-*` 하나뿐입니다. 호출자가 쓴 문자열이
  명령이 되는 경로가 없습니다.
- **작업 폴더 밖으로 나가지 못합니다.** 모든 경로는 `OFGPU_WORKSPACE` 기준으로
  해석한 뒤 그 안인지 검사하고, 아니면 거절합니다.
- **덮어쓰지 않습니다.** `ofgpu_generate_mesh`는 이미 있는 폴더를 대상으로
  하면 거절합니다.
- **파일을 지우지 않습니다.** 지우는 도구가 없습니다.

The server is called by a model, so what it can be made to do is pinned down:
no shell, argv arrays only, executables resolved by name from fixed directories,
every path resolved and checked against the workspace root, no overwrite, and no
delete tool at all.

---

## 7. 점검 / Checking it works

서버만 따로 두드려 볼 수 있습니다.

```powershell
node mcp\smoke.mjs
```

`initialize`, `tools/list`, 그리고 읽기 전용 도구 호출까지 왕복해 보고 결과를
출력합니다. GPU가 없는 기계에서도 프로토콜 부분은 통과해야 정상입니다.

---

## 라이선스 / Licence

이 폴더도 저장소와 같은 조건입니다 — Prosperity Public License 3.0.0과
라이선서 해석 조항. 개인·교육·정부·자선, 그리고 **공공을 목적으로 하는 연구**는
무료이고, 특정 제품이나 산업 이전을 목적으로 하는 기술개발은 정부출연연구기관에서
수행하더라도 30일 시험 후 유상 라이선스입니다. 자세한 것은
[`LICENSING.md`](../LICENSING.md).

문의: simul@msimul.com
