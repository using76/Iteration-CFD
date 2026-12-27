# Test cases

`ofgpu-generate-mesh` writes a complete, ready-to-run case: `constant/polyMesh`,
`constant/physicalProperties`, `constant/momentumTransport`, `system/{controlDict,
fvSchemes,fvSolution}` and a `0/` directory with `U`, `k`, `epsilon`, `omega`, `nut` —
and, for `channel`, `cavity`, `step`, `big` and the buoyant pair (`plume`, `room`),
`p` and `T` too, on the block and the cut-cell path alike. `damBreak` is the one
exception: the two-phase path puts `alpha.water` and `p_rgh` in `0/` instead.

```powershell
cargo run --release --bin ofgpu-generate-mesh -- <case> <outputDir> [nx ny nz] [-stl [name=]path]... [-extent xlo xhi ylo yhi zlo zhi] [-grading x|y|z=r]... [-wallModel standard|spalding|rough|lowRe [-Ks x [-Cs y]]] [-permissive]
```

### `-wallModel` — 벽 처리 프리셋 (SPEC-LIT §29.1)

한 케이스의 모든 벽에 `nut`/`k`/`epsilon`/`omega`(그리고 에너지 방정식을 풀 때는
`T`까지) 경계 타입을 **일관된 한 행**으로 채워 넣습니다 — 필드마다 따로 골라
서로 모순되는 조합(예: 서브레이어를 직접 해상하는 `nutLowReWallFunction`과
벽함수로 강제하는 `epsilonWallFunction`을 같이 씀)을 만드는 실수를 막기 위한
것입니다.

| 프리셋 | `nut` | `k` | `epsilon`/`omega` | `T` (에너지 방정식을 풀 때) |
|---|---|---|---|---|
| `standard` (기본값) | `nutkWallFunction` | `kqRWallFunction` | `epsilonWallFunction`/`omegaWallFunction` | `thermalWallFunction` |
| `spalding` | `nutUWallFunction` | `kqRWallFunction` | `epsilonWallFunction`/`omegaWallFunction` | `thermalWallFunction` |
| `rough` | `nutkRoughWallFunction`(`-Ks` 필요, `-Cs` 기본 0.5) | `kqRWallFunction` | `epsilonWallFunction`/`omegaWallFunction` | `thermalWallFunction` |
| `lowRe` | `nutLowReWallFunction` | `kLowReWallFunction` | `epsilon`: `fixedValue`(값 없음 → 0) / `omega`: `zeroGradient` (분자 점성만) | 손대지 않음 — 해상된 서브레이어 자체의 분자 저항을 그대로 둠 |

`simulationType LES;`인 케이스는 `k`/`epsilon`/`omega` 완결식이 없으므로 위 표는
`nut` 열 하나로 줄어듭니다 — SPEC-LIT §30.1의 자체 표(§29.1의 유일한 생존
멤버, 다른 답으로): `standard`/`spalding` 둘 다 `wernerWengleWallFunction`
(Werner & Wengle 1991 — 첫 셀 평균 속도로 적분·역해한 멱법칙, Newton 반복 없음)
으로 읽히고, `lowRe`는 그대로 `nutLowReWallFunction`(`nu_t,w = 0`)이며, `rough`는
아직 LES 벽모형이 없어 둘 중 하나를 이름으로 밝힌 §13.4 오류로 거부됩니다(조용한
대체 없음 — 미래 작업). (2026-12-19, T20-TRB-04b) LES `kEqn`만은 `k`를 수송하므로
`k`를 적지 않은 JSONC 벽 규칙의 `k`는 `lowRe`에서 `fixedValue 0`, 그 밖에서는
`zeroGradient`이고, `kLowReWallFunction`은 두 형식 모두에서 이름으로 거부됩니다
(SPEC-LIT §162.5).

(2026-12-20, T20-TRB-04c) JSONC LES 케이스는 이제 이 표 그대로 낮춰집니다 — 그 전에는
JSONC LES 케이스의 `standard`/`spalding` 벽이 벽모형 없이 돌았습니다; JSONC 규칙은
`wernerWengleWallFunction`을 직접 적을 수 있고, 벽이 벽모형을 받는 LES 케이스는
`initial.nut`을 적어야 하며, RAS 모델 아래의 `wernerWengleWallFunction`은 거부됩니다
(SPEC-LIT §162.7).

`-wallModel`을 주지 않으면 기존 동작(레거시 기본값) 그대로입니다. `rough`는
`-Ks`(모래알 거칠기, m)가 필수이고 `-Cs`(거칠기 상수, 기본 0.5)는 선택입니다.
예:

```powershell
cargo run --release --bin ofgpu-generate-mesh -- plume ..\cases\plumeRough 30 20 10 -wallModel rough -Ks 0.003
```

`Ks -> 0`은 매끈한 벽함수를 반올림 오차 수준까지 정확히 재현합니다
(`ofgpu-validate`의 상시 게이트, 최상위 README "검증" 절 참고). 필드별
명시적 패치 타입 > 패치별 `wallTreatment` 오버라이드 > 케이스 기본값 순으로
우선하며, 한 벽 패치의 네(다섯) 필드가 서로 다른 행에 걸쳐 있으면 이름을
밝힌 오류로 거부합니다 — `-permissive`는 `nut`의 선택이 함의하는 행으로
대체하고 무엇으로 바꿨는지 출력합니다.

`-stl [name=]path` (반복 가능) — 어느 케이스든 블록 격자를 STL 표면으로 계단식
(castellated)으로 조각합니다 (SPEC-LIT §23). 표면 안에 셀 중심이 놓인 셀은 제거되고,
그 자리에 STL의 `solid` 이름(이진 STL은 파일 이름, `name=`으로 재지정)을 딴
새 wall 패치가 생깁니다. 새 패치는 blockgen이 벽에 쓰는 것과 같은 벽 경계조건을
받으므로 생성된 케이스는 그대로 실행됩니다. 표면은 닫혀 있어야 하며, 열린
표면은 열린 모서리 개수를 보고하고 거부됩니다 — `-permissive`는 패리티 투표로
대체하고 계속합니다. 예:

```powershell
cargo run --release --bin ofgpu-generate-mesh -- plume ..\cases\plumeCol 60 40 30 -stl column=column.stl
```

케이스별 설명입니다. 어느 것도 운동량 방정식을 풀지 않습니다 — **U와 phi는 고정**이고,
난류 모델만 그 위에서 수렴시킵니다. 그래서 각 케이스의 관건은 "고정된 U가 물리적으로
말이 되는가"와 "phi가 이산적으로 보존되는가"입니다.

| Case | Default size | Geometry | Frozen velocity field |
|---|---|---|---|
| `channel` | 200 x 120 x 1 | 평면 채널, 양 벽으로 expansion 20 grading | 1/7 멱법칙 프로파일 `U = (Uref (1-\|y\|)^(1/7), 0, 0)` |
| `cavity` | 128 x 128 x 1 | 정사각 공동, 네 면 모두 wall | 유선함수 `psi = A sin(pi x/Lx) sin(pi y/Ly)` 에서 나온 단일 재순환 셀 |
| `step` | 300 x 100 x 1 | 후향계단의 **하류 박스만** (계단면 없음) | 1/7 멱법칙 |
| `big` | 160^3 | 균일 정육면체, 벤치마크용 | 1/7 멱법칙 |

## Notes that matter

**`channel`** — `U`가 `y`에만 의존하므로 `phi = interpolate(U) & Sf`가 **정확히**
이산 보존입니다 (`max |sum_f phi| = 8.7e-19`). 두 모델 모두 몇백 회에 잔차 1e-8까지
떨어집니다. 첫 셀 중심이 y+ ≈ 11.5에 놓이기 때문에, 이 케이스는 omega 벽함수의
분기 전환 문제를 그대로 드러냅니다 — 그래서 생성되는 `constant/momentumTransport`가
`blended yes`를 씁니다. 최상위 README의 해당 절을 보세요.

**`cavity`** — 유선함수에서 만든 속도장이라 해석적으로는 발산이 0이지만,
면으로 보간한 `phi`는 이산적으로 완전 보존은 아닙니다 (`max |sum_f phi| ≈ 1e-6`).
이건 결함이 아니라 의도된 것입니다: `bounded Gauss` 스킴의
`- fvm::Sp(fvc::div(phi), psi)` 보정이 실제로 필요한 상황을 만들어 줍니다.
관통류가 없는 재순환 유동이라 수렴은 느립니다 — 2만 회에 1e-8입니다.

> 정지한 유체에 뚜껑만 움직이는 진짜 lid-driven cavity를 **고정 U**로 돌리면,
> 전단이 맨 윗줄 셀에만 있어서 나머지는 순수 확산 문제가 됩니다.
> 난류 모델을 시험하는 케이스로는 의미가 없어서 재순환장을 넣었습니다.

**`step`** — 이름과 달리 진짜 후향계단이 아닙니다. `blockgen`은 직육면체 블록
하나만 만들 수 있어서 계단면도, 입구 채널 오프셋도 없습니다. 실제 BFS 메쉬와
같은 셀 수·종횡비를 갖는 박스라 성능 측정과 경계조건 배관 확인에는 쓸 만하지만,
그 해는 박리 유동이 아니라 발달하는 평면 채널입니다.

**`big`** — 3-D 균일 격자. 벤치마크 전용이고 물리적 의미는 없습니다.

## Running

```powershell
cd ..\rust

# k-epsilon
cargo run --release --bin ofgpu-k-epsilon -- ..\cases\channel -iters 4000 -check 400

# k-omega  (momentumTransport의 model을 kOmega로 바꾼 뒤)
cargo run --release --bin ofgpu-k-omega   -- ..\cases\channelKW -iters 4000 -check 400
```

결과는 `<caseDir>/1/`에 OpenFOAM ASCII 형식으로 쓰이므로 ParaView나 `foamToVTK`로
바로 열립니다.

## `racecar` — 외부 공력 샘플

`racecar.stl`(자체 생성 형상 1,040 삼각형)과 `racecar.cmd`만 들어 있습니다.
메쉬도 결과도 없습니다 — 합쳐 1 GB가 넘고, 그것을 만드는 것이 이 프로그램이
하는 일입니다.

```powershell
cd cases
.\racecar.cmd          # 메쉬 몇 분(모든 코어 병렬) + 솔브 1-2분(GPU) -> racecar_case
```

레시피는 두 단계입니다 — 메쉬를 만들고, `ofgpu-lowmach`로 풉니다. `p`와 `T`는
생성기가 `0/`에 직접 쓰므로(`channel`, `cavity`, `step`, `big`과 부력 쌍이 그
대상) 예전의 복사 단계는 필요 없어졌고, `racecar.fields/`는 그 시절 원본이
참고용으로 남아 있을 뿐입니다.

메쉬 단계의 형상 분류(`classify`, `classify_cutcells`)는 모든 코어에서 병렬로
돕니다 — 32코어에서 측정한 경주차 96³ 조각이 559초에서 48초로 줄었습니다(약
11.6배). 이 샘플 크기인 128³은 수 분입니다.

자세한 것은 [`racecar.md`](racecar.md) — 크기를 바꾸는 법, 컷셀이 닫힌
다양체를 요구하는 이유, 뷰어에서 무엇을 보게 되는지까지.

## JSONC 케이스 (`*.jsonc`)

`ofgpu-lowmach`, `ofgpu-k-epsilon`, `ofgpu-compressible`, `ofgpu-vof`는 OpenFOAM 케이스 디렉터리 대신 주석과
trailing comma를 허용하는 JSON 파일 하나로도 케이스를 읽습니다
(`docs/05-io-redesign.md` §4.1; 스키마는 `docs/schema/case-1.json`,
`ofgpu::io::case_json::emit_schema`로 자동 생성). 디렉터리 대신 `.jsonc`/`.json`
파일 경로를 넘기면 됩니다 — 출력은 `<stem>_jsonc/`에 씁니다.

**정정.** 이 문단은 오랫동안 "`ofgpu-buoyant` 등 부력 계열 드라이버"라고
적혀 있었지만 `ofgpu-buoyant`는 JSONC를 읽지 않습니다 —
`read_poly_mesh`만 호출하며 `.jsonc` 경로를 주면 "OpenFOAM 케이스가 아니다"로
실패합니다. `ofgpu-plume`, `ofgpu-k-omega`, `ofgpu-vof`도 마찬가지로 디렉터리
전용입니다. 문서가 실제와 어긋난 것 자체가 SPEC-LIT §13.4.1이 말하는 결함의
문서 쪽 절반이라 여기 남겨 둡니다.
*(2026-12-22)* T20-VOF-09부터 `ofgpu-vof`는 JSONC도 읽습니다(SPEC-LIT §20.12).

**JSONC 케이스가 이름은 대지만 어떤 드라이버도 구현하지 않는 블록**
(SPEC-LIT §13.4.2): `output` 블록 전체, `run.adjustTimeStep: true`,
`run.maxCo`. 셋 다 §13.4 오류이며 오류 메시지가 대안(`-output`,
`-writeInterval`, `-restartWrite`, `-deltaT`, 그리고 이 크레이트에서 유일하게
스텝을 조절하는 `ofgpu-vof`)을 이름으로 밝힙니다. `-permissive`는 무엇으로
대체했는지 출력하고 계속 진행합니다. `run.endTime`/`run.deltaT`와
`adjustTimeStep: false`는 그대로 지켜집니다.
*(2026-12-22)* `ofgpu-vof`는 자신의 JSONC 케이스에서 `run.adjustTimeStep`, `run.maxCo`,
`run.maxDeltaT`를 지키고 `output` 블록은 거부합니다(SPEC-LIT §20.12).

`mesh.grading` — 축별 격자 조밀화(선택). 기본은 균일 격자이며, 이 키가 아예
없거나 축 항목이 비어 있으면 이전과 **비트 단위로 동일한** 메쉬가 나옵니다.
`blockgen`의 `GradedAxis`(`expansion`, `two_sided`)를 그대로 JSON으로 옮긴
것입니다 — `expansion`은 `twoSided: true`일 때 중앙 셀/벽 셀의 비, `false`
(기본값, 벽 하나만 조밀화)일 때는 `hi`쪽 셀/`lo`쪽 셀의 비이며 반드시 0보다
커야 합니다. `<= 0`인 `expansion`이나 인식하지 못하는 키는 SPEC-LIT §13.4
오류(대상 축을 이름으로 밝힘)이고, `-permissive`는 그 축을 균일 격자로
되돌리고 무엇으로 바꿨는지 출력합니다:

```jsonc
"mesh": {
  ...,
  "grading": { "y": { "expansion": 6.0, "twoSided": true } },
},
```

예시는 [`../docs/case-example.json`](../docs/case-example.json)의 주석 처리된
`grading` 줄을, 실제로 켜서 쓰는 예는 아래 `channelPeriodicFluxLowRe.jsonc`(벽법선
방향 y+ ≈ 1을 노리는 two-sided grading)를 보십시오.

`mesh.cyclic` — SPEC-LIT §31.1의 cyclic 패치 쌍, §34.2에서 여러 쌍으로
일반화됨. `mesh.boundaries`의 여섯 이름 중 마주보는 두 개(`xmin`/`xmax`,
`ymin`/`ymax`, `zmin`/`zmax` 중 하나)를 `a`/`b`로 지정하면 그 두 면이
경계가 아니라 결합된 한 쌍이 됩니다. `transform`은 `"translate"`만 지원 —
축의 길이만큼 평행이동한다는 뜻이며, 회전 쌍(`"rotate"`)은 면 매칭·벡터
변환이 아직 없어 `translate`를 이름으로 밝힌 SPEC-LIT §13.4 오류입니다.
`mesh.cyclic` 배열은 이제 축마다 하나씩, 개수 제한 없이 받습니다 — 두
방향 모두 주기인 평면 채널, 세 방향 모두 주기인 완전 주기 박스까지
오늘 선언할 수 있습니다(아래 `channelPeriodicFluxWF.jsonc`/
`channelPeriodicFluxLowRe.jsonc`가 x 하나만 쓰는 예입니다). 같은 축을 두
쌍이 동시에 주장하면 축을 이름으로 밝힌 오류이고, cyclic으로 지정된
패치는 `patches[]`의 구체적 규칙(`empty`/`symmetry` 같은 constraint
포함)으로 또 지정할 수 없습니다(양쪽 이름을 밝힌 오류) — 다만 만능
규칙(`".*"`)은 상관없고, 오히려 `resolve_patch_rule`이 모든 패치 이름에
대해 규칙 하나를 요구하므로 cyclic 패치들을 받아줄 만능 규칙이 case
끝에 있어야 합니다(값 자체는 cyclic 패치에는 적용되지 않습니다 — 모든
필드가 자동으로 `cyclic` 타입이 됩니다):

```jsonc
"mesh": {
  ...,
  "cyclic": [
    { "a": "streamwiseMin", "b": "streamwiseMax", "transform": "translate" },
  ],
},
```

`blockgen`의 `-cyclic x|y|z` 플래그(반복 지정 가능, OpenFOAM 형식 케이스)와
같은 짝짓기·같은 두 불변식(전단사, `Sf_a == -Sf_b`, 쌍마다 검증)을 씁니다 —
자세한 내용은 SPEC-LIT §31.1/§34.2와 `../README.en.md`의 "Cyclic
patches" 행을 보십시오. 실제로 켜서 쓰는 예는 아래
`channelPeriodicWF.jsonc`/`channelPeriodicFluxWF.jsonc`입니다.

`"kind": "empty"`/`"symmetry"` — SPEC-LIT §34.1의 constraint 패치. JSONC가
전에는 `wall`/`inlet`/`open`만 표현할 수 있어 2차원 케이스를 아예 쓸 수
없었습니다; 이제 `mesh.boundaries`에서 한 축을 1칸으로 만들고 그 두 면을
`empty`로 선언하면 됩니다:

```jsonc
"boundaries": { ..., "zmin": "back", "zmax": "front" },
"cells": [8, 50, 1],
```

```jsonc
"patches": [
  { "match": "(back|front)", "kind": "empty" },
  { "match": ".*", "kind": "wall" },
],
```

경계조건이 아니라 CONSTRAINT입니다 — `empty`/`symmetry` 규칙이 `U`/`p`/`T`
등 필드별 BC까지 같이 지정하면 그 필드를 이름으로 밝힌 오류이고, `empty`는
셀이 두 개 이상인 축에서는 슬롯과 실제 셀 개수를 밝혀 거부합니다. 아래
`channelPeriodicFluxWF.jsonc`/`channelPeriodicFluxLowRe.jsonc`가 이제 이
방식으로 옆벽 없는 진짜 평면 채널입니다.

`sources` — SPEC-LIT §18/§31.1의 체적 소스, JSONC 쪽 입구입니다. 오늘은
두 종류를 지원합니다. `momentumSource`: 전체 도메인에 걸친 균일 체적력(단위
질량당, m/s²) — periodic 케이스처럼 유입 경계가 없어 질량유량을 지정할 수
없는 케이스가 유동을 몰아가는 유일한 방법입니다. `field`는 반드시 `"U"`여야
하고(체적력은 벡터라 운동량 방정식에만 뜻이 있음), 다른 값은 이름을 밝힌
오류입니다. `thermostat`(SPEC-LIT §35.1): 도메인의 체적평균(mixed-mean이
아님) 온도에 거는 균일 비례 제어기, `q = -rho_cp (T_mean - target)/tau` —
언제나 `T` 방정식 전체 도메인(`selection`은 생략하거나 `"all"`만 허용)에
걸립니다. 닫힌 주기 도메인에서 모든 열 경계가 Neumann이면(양쪽 벽
fixed-flux, 스트림방향 cyclic, 앞뒤 empty) 정상상태 온도 방정식이 순수
Neumann이 되어 더하는 상수만큼 부정확해지는데(§8.5가 압력에 대해 이미
하는 것과 같은 null space, `T`로 읽은 것), 이 제어기가 그 상수를 고정합니다.
`tau`는 생략하면 도메인 자체의 flow-through 시간(`V^(1/3)/U_ref`)으로
기본값이 잡히고, 명시적으로 줄 수도 있습니다.

`weighting`(SPEC-LIT §35.3): 제어기가 요구하는 TOTAL 파워를 어떻게
분배하는가. 균일 체적 싱크는 상수만 고정하는 것이 아니라 프로파일까지
바꿉니다 — 주기 완전발달 덕트에서 온도장을 주기적으로 만드는 보정항은
국소 스트림방향 질량유속 `rho u . e_hat`에 비례하고, 균일 형태는 그 항의
슬러그류 극한(`rho u . e_hat -> rho_bar U_b`)입니다. 균일 싱크는 근벽
(`u . e_hat < U_b`)에서 필요보다 많은 열을 빼고 코어에서는 적게 빼므로
`(T_w - T_b)`를 줄이고 `Nu`를 높게 편향시킵니다. `"weighting": "massFlux"`가
올바른 분배이고, `"direction"`이 스트림방향 `e_hat`입니다(생략하면 메쉬의
단 하나뿐인 cyclic 쌍의 축에서 가져오고, cyclic 쌍이 없거나 둘 이상이면
추측하지 않고 §13.4 오류). 기본값은 의도적으로 `"uniform"`입니다 —
`docs/07-lowmach-solver.md` §1.1에 기록된 모든 측정이 균일 형태로 이루어졌고
비트 단위로 재현되어야 하므로, `massFlux`는 명시적 opt-in입니다. `uniform`에
`direction`을 같이 주는 것은 읽고 무시하는 셈이라 §13.4 오류입니다.
두 종류 모두 같은 `crate::sources::SourceSpec` 레지스트리로 내려가지만
(OpenFOAM 형식 케이스의 `constant/fvSources`는 box/sphere 선택과 함께 이
둘을 포함해 일곱 종류의 항을 지원), 이 배열은 그 전체 표면을 복제하지
않고 페리오딕/닫힌 케이스에 필요한 이 두 가지만 추가합니다:

```jsonc
"sources": [
  { "type": "momentumSource", "field": "U", "bodyForce": [3.9, 0, 0] },
  { "type": "thermostat", "target": 293.15, "tau": 0.02 },
  // SPEC-LIT §35.3의 질량유속 가중 (opt-in):
  // { "type": "thermostat", "target": 293.15, "tau": 0.02,
  //   "weighting": "massFlux", "direction": [1, 0, 0] },
],
```

| Case | 드라이버 | 설명 |
|---|---|---|
| `dieStack.cht.jsonc` | `ofgpu-cht` | **SPEC-LIT §46/§47** — 켤레 열전달(conjugate heat transfer)의 첫 케이스이자, 이 저장소에서 처음으로 **여러 영역(region)** 을 하나의 열 메쉬로 이어 붙여 푸는 케이스입니다. 100 W를 소산하는 10 x 10 x 0.7 mm 실리콘 다이 → 솔더 TIM1 → 구리 스프레더 → 그리스 TIM2 → 등온 냉각판, 접촉저항 3개(§47.5)와 메쉬축 대각 이방성 전도도 (§46.3, 면내 120 / 두께방향 30 W/(m K))를 포함합니다. **확장자 `.cht.jsonc`** 는 이 문서의 다른 모든 케이스가 쓰는 유동 케이스 형식(`io::case_json`)이 아니라 다영역 전도 형식(`io::case_cht`)임을 뜻하며, 두 형식의 shipped-case 검사도 서로 나뉘어 있습니다. 스택 전체가 1차원이므로 **닫힌 해**가 있고 실측이 그것을 재현합니다: 접합부 온도 **649.7118 K**(닫힌 해 `300 + q(3.380452e-4) + 11.6667`, 상대오차 1e-8 이내), 세 계면 각각 **−100.000000 / +100.000000 W**, §47.12 Gate 4 보존 불균형 **0.000e0**, 최대 계면 온도 **점프** 40.000000 K = `q * 4e-5`(§47.3의 Robin 삼중항이 불연속을 실을 수 있기 때문 — cyclic 보간으로는 불가능). **§13.4.1 짝 시험**: 접촉저항 하나를 `2.5e-5` → `7.5e-5`로 바꾸면 접합부가 정확히 `q dRc` = 50 K 올라갑니다. 실행: `cargo run --release --bin ofgpu-cht -- ..\cases\dieStack.cht.jsonc -csv dieStack.csv` **열응력(SPEC-LIT §96)**: 다이·솔더·스프레더가 `mechanics` 블록을 얻었고 `run.mode: "stress"`로 돌면 전도 해 뒤 각 영역의 선형 열변형이 풀리고 영역별 VTU가 `<case>_jsonc/VTK/`에 쓰입니다(그리스는 T만). 실측: 다이 max|u| 1.2112e-5 m / 최대 폰 미제스 2.68e6 Pa, 솔더 1.4789e-4 m / 2.36e8 Pa, 스프레더 9.1757e-5 m / 6.18e8 Pa — 케이스 헤더가 밝히는 세 이상화 아래의 **선형탄성 비교 수치**이며 열인장이므로 닫힌해 시험은 그대로 통과 |
| `bimetalStrip.cht.jsonc` | `ofgpu-cht` | **SPEC-LIT §95/§96** — 바이메탈 온도계 띠의 티모셴코(1925, DOI 10.1364/JOSA.11.000233) 폐곡률 케이스. 60 x 10 x 0.625 mm의 강/황동이 **한 영역**의 `materials` 존 목록(기본 `series` 결합, §95.8)으로, z 한 셀이라 앞·뒷면이 실제 traction-free → 평면응력 그대로. 양끝 303.15 K, 추적 열원으로 실제 정상 해가 10 K 승온. 실측(RTX 5070 Ti, f64): 마지막 x열 평균 팁 처짐 **−2.1291e-5 m** 대 닫힌 해 **−2.0728e-5 m**(**2.7 %**, 시험이 단언하는 10 % 밴드 안, 부호 −y = 황동이 볼록면), 565 외부 반복. **§13.4.1 짝 시험** 열 개가 같은 경로를 검증(`io::case_cht::tests::pair_*`): E, ν, TRef, 트랙션, 고정변위, 대칭, tolerance, maxOuter, 결합 처리 — 각각 하나를 바꾸면 답이 바뀌거나 거부됨. 실행: `cargo run --release --bin ofgpu-cht -- ..\cases\bimetalStrip.cht.jsonc` |
| `kaminskiPrakash.cht.jsonc` | `ofgpu-cht` | **SPEC-LIT §59/§60** — 이 저장소의 첫 **켤레 유체/고체(conjugate fluid-solid)** 케이스이자, §47.12가 이름 붙이고 §47.14가 “실행되지 않음”으로 기록해 두었던 **Gate 5**(Kaminski & Prakash 1986, DOI 10.1016/0017-9310(86)90017-7)를 실제로 돌리는 케이스입니다. 1 x 1 정사각 밀폐공간 — 왼쪽 `0 <= x <= 0.2`는 전도하는 고체 벽(바깥면 `T_h` 고정), 나머지 `0.2 <= x <= 1`은 공기(먼 쪽 면 `T_c` 고정), 위/아래는 고체·유체 모두 단열. `regions[1].material.kappa`가 곧 **전도도비 `Kr`**입니다(유체의 `kappa`가 1이므로). 무차원화: `rho = cp = kappa_f = 1`로 `alpha = 1`, `mu = 0.71`로 `Pr = 0.71`, 따라서 `buoyancy.g[1] = -2130 Ra`이고 파일에 적힌 `-2.13e8`은 **`Ra = 1e5`**입니다. `dT/TRef = 3.3e-4`이므로 §9의 `g(TRef/T - 1)`가 Boussinesq에서 벗어나는 몫은 `3.3e-4`입니다(가정이 아니라 계산된 값, §59.9).
　　**유체 영역은 닫힌 공동(closed cavity)입니다**: `empty`가 아닌 모든 패치는 no-slip 벽이고, 입구/출구는 이름으로 거부됩니다(§60.2). 그것이 §47.12의 Gate 6(Qu & Mudawar 2002, 마이크로채널 히트싱크)이 아직 이 형식으로 표현조차 되지 않는 이유이며 §60.6이 그렇게 적어 둡니다.
　　**실측(RTX 5070 Ti, f64).** 평균 Nusselt 수는 (S60.1)의 `Nu = |Q| L/(k_f dT H d_z)`이고, 드라이버가 찍는 **냉각벽 / 가열벽 / 계면** 세 열유량에서 각각 독립적으로 계산됩니다 — 정상상태에서 셋은 같은 수이며, 그 퍼짐이 이 케이스 자신의 수렴 척도입니다. 이 파일이 적은 `Ra = 1e5`, 80x80에서 `Kr = 0.1 / 1 / 10`(= `regions[1].material.kappa`) → `Nu = 0.42507 / 2.24840 / 4.21565`이고, 같은 격자에서 `Ra = 1e4`이면 `0.38080 / 1.52290 / 2.26916`입니다. 60x60 → 80x80 격자 변화는 모든 점에서 **0.38 % 이하**. Belazizia 등(2012)의 표(§60.5가 **2차 출처**임을 명시)에 대해 `Ra = 1e5`에서 **-7.79 % / -4.32 % / -0.81 %**, `Ra = 1e4`에서 **-7.12 % / -3.00 % / -0.48 %** — 전도가 지배하는 `Kr = 0.1`에서 벌어지고 대류가 지배하는 `Kr = 10`에서는 사실상 일치합니다. §60.5가 그 진단과, **Kaminski & Prakash 원논문 자체는 유료 장벽 뒤에 있어 표를 읽지 못했다는 사실**을 기록합니다. 함께 도는 게이트: **Gate 59-B**(전도 극한 `Nu = 1/(D/Kr + 1 - D)`를 `1e-8` 이내로 재현 — 출판 데이터가 전혀 필요 없는 해석해)와 **Gate 59-A**(de Vahl Davis 1983 정사각 공동, 같은 형식·같은 솔버에서 `Ra = 1e3/1e4/1e5` → `1.1186 / 2.2505 / 4.5458`, 출판값 `1.118 / 2.243 / 4.519` 대비 `+0.06 / +0.34 / +0.59 %`). 실행: `cargo run --release --bin ofgpu-cht -- ..\cases\kaminskiPrakash.cht.jsonc -csv kp.csv` |
| `flatPlateLaminar.jsonc` | `ofgpu-lowmach` | **SPEC-LIT §144.1** — 평판 하네스(docs/17 VAL-30)의 층류 평판. x [-0.25, 1.0] m, y [0, 0.25] m, z 한 셀(0.01 m); 바닥은 앞전 x = 0 앞이 `symmetry`, 뒤가 `plate` 벽, U = 1 m/s, nu = 5e-6 m2/s로 `Re_L = 2e5`. 출구와 윗면은 p = 0으로 열려 있습니다. **이 파일의 격자는 x 균일**(dx = 1/120 m, 앞전이 30번 절점)이고 y만 벽으로 조밀합니다 — JSONC `cartesian` 격자는 축마다 한쪽 끝을 향한 비율 하나만 가지므로 내부의 앞전으로 양쪽에서 조밀하게 할 수 없습니다. 양쪽으로 조밀한 §144.1 격자는 `ofgpu-generate-mesh plate <dir>`(같은 상자, 같은 패치 이름)이며, 벽 셀 y+의 Blasius 추정(첫 평판 면 1.39, 뒷전 0.22)을 출력합니다. **미검증**: 기록된 실행이 없고, Blasius 게이트는 VAL-31의 몫입니다 |
| `zpgPlateSST.jsonc` | `ofgpu-lowmach` | **SPEC-LIT §144.5** — NASA TMR의 압력구배 없는 난류 평판(2DZP, docs/17 VAL-34)을 k-omega SST로. TMR의 상자 x [-1/3, 2] m, y [0, 1] m, z 한 셀(0.01 m); 바닥은 앞전 x = 0 앞이 `symmetry`, 뒤가 `plate` 벽, U = 1 m/s, nu = 2e-7 m2/s로 TMR의 단위 길이당 Re = 5e6(뒷전 Re_x = 1e7). 자유류 난류는 TMR SST 페이지의 Tu 0.039 %, mu_t/mu 0.009(k = 2.2815e-7, omega = 126.75). **이 파일의 격자는 x 균일**(dx = 1/120 m, 앞전이 40번 절점)이고 y만 벽으로 조밀합니다(비율 54200, 벽 셀 2.0e-6 m). 벽은 §29.1의 `standard` 행입니다. Gate 132-Z는 양쪽으로 조밀한 하네스 격자를 메모리에서 풉니다. SA 쌍둥이 파일은 `zpgPlateSA.jsonc`입니다(T20-TRB-02). **미검증**: 기록된 실행이 없습니다 |
| `zpgPlateSA.jsonc` | `ofgpu-lowmach` | **SPEC-LIT §144.5** — 위 `zpgPlateSST.jsonc`의 Spalart-Allmaras 쌍둥이(docs/17 VAL-34, B21, T20-TRB-02). 같은 상자, 격자(x 균일, y 비율 54200), 패치, U = 1 m/s, nu = 2e-7 m2/s. 자유류는 TMR SA 페이지의 nu~ = 3 nu = 6e-7 m2/s(Spalart & Rumsey 2007, 유입 nu_t/nu = chi f_v1(3) = 0.2104). 벽은 `wallTreatment` `lowRe` 행(nut `nutLowReWallFunction`)과 리더의 nuTilda 벽 기본값 `fixedValue` 0입니다 — SA에는 k가 없으므로 k 기반 nut 벽함수는 거부됩니다(§56.7). **미검증**: 50회 스모크 실행만 §144.5에 기록되어 있고, 결과에 대한 주장은 없습니다 |
| `t3aPlateLM.jsonc` | `ofgpu-lowmach` | **SPEC-LIT §144.3** — ERCOFTAC T3A 평판(우회 천이)을 Langtry-Menter `kOmegaSSTLM`으로(docs/17 B21, T20-TRB-02). Gate 88-T/90-T 하네스의 리그: 앞전이 입구에서 0.25 m 뒤(x = 0), 평판 3 m, H 0.5 m, U = 1 m/s, nu = 5e-6 m2/s(TMR의 Re/m = 2e5). 자유류는 TMR의 Tu 5.855 %, mu_t/mu 11.90: k = 0.00514215375, omega = 86.42275210084034, gamma = 1, ReThetat = `re_thetat_inlet(5.855)` = 108.41486914151307. **이 파일의 격자는 x 균일**(dx = 0.0125 m, 앞전이 20번 절점)이고 y만 벽으로 조밀합니다(비율 1000, 벽 셀 5.197e-5 m). 벽은 §29.1의 `standard` 행입니다(하네스의 k = 0 + nutLowReWallFunction 조합은 29.1 표의 한 행이 아닙니다). T3B와 T3A-는 측정 Tu(x)에 맞춘 유입이 필요해 하네스에만 있습니다(§144.7). **미검증**: 50회 스모크 실행만 §144.3에 기록되어 있습니다 |
| `t3aPlateGamma.jsonc` | `ofgpu-lowmach` | **SPEC-LIT §144.3** — 위 `t3aPlateLM.jsonc`를 Menter 2015 단일 방정식 `kOmegaSSTGamma`로(모든 ReThetat 항목을 뺀 같은 케이스). **미검증**: 50회 스모크 실행만 §144.3에 기록되어 있습니다 |
| `pipeTurb576.jsonc` | `ofgpu-lowmach` | **SPEC-LIT §143.5** — TG0의 완전발달 난류 원관(§114.1, docs/17 VAL-23, Gate 131-P), Re_tau = 576.69, k-omega SST 벽 해상. §119의 진짜 wedge(5도, x가 반지름, z가 관축, 원주방향 한 셀) 위에서 R = 0.025 m, 주기 길이 0.1 m(z 4칸, `zmin`/`zmax` cyclic), 체적력 g_z = 2 u_tau^2/R = 9.78347667 m/s2로 구동, k/omega 해법 tolerance 1e-12(§114.5의 O1). **이 파일은 level 1**(반지름 80칸, 벽 셀 (R/2358)/2, expansion 0.00297925479726894); level 0/2는 `cells`와 `expansion`만 바꾼 복사본입니다. 만능 규칙(`.*`)이 k, omega, nut을 직접 이름하는 이유: 이름하지 않으면 cyclic 면이 `wall` 규칙의 벽함수 타입을 물려받아 그 옆 셀이 벽 셀로 고정되고 관이 x 방향 불변성을 잃습니다(§143.5의 측정, REVIEW-LATER). 수렴에 level 0 12 000, level 1 24 000, level 2 80 000 반복이 필요합니다(계획의 8000으로는 고정점에 못 미침). 실측(level 2): U_b 6.005781, f 0.0271240, Prandtl 대비 +5.18 %(u_val 0.66 %, 미결정 OPEN), Blasius +1.70 %, 로그법칙 1.177(OPEN), 중심 결손 -11.21 %(**MISSES**); 같은 셀의 1차원 oracle(§143.1)과 4e-5 이내. `"model": "kOmega2006"`으로 바꾼 level 0 복사본(반지름 40칸)은 §143.4의 오라클 검사입니다(2026-12-19, T20-TRB-03b): 같은 셀의 Wilcox 2006 oracle과 U_b, f 상대차 3e-7 이내 |
| `pipeTurb2358.jsonc` | `ofgpu-lowmach` | **SPEC-LIT §143.5** — 위와 같은 관, Re_tau = 2358, g_z = 163.567108 m/s2, level 1. 실측(level 2, 80 000 반복): U_b 30.005245, f 0.0181678, Prandtl +0.84 %, Blasius +1.84 %(둘 다 밴드 안), 로그법칙 1.230(**MISSES**), 중심 결손 -18.39 %(**MISSES**, 모델의 중심 와점성 때문, §114.3); oracle과 4e-6 이내 |
| `compressibleTube.jsonc` | `ofgpu-compressible` | **SPEC-LIT §125.8** — `ofgpu-compressible` 드라이버 시험(src/bin/compressible.rs, CMP-15)이 돌리는 50셀 관을 스튜디오의 압축성 템플릿으로 둔 것(docs/17 CMP-29). 길이 1 m, 단면 한 셀; 공기(`physics.compressible`: gamma 1.4, W 0.0289647 kg/mol, Sutherland 점성, pOperating 1e5 Pa — p는 그 둘레의 게이지 압력) 300 K, 50 m/s, 320 K 고정속도 입구, 고정 p 출구, 대칭 측면; 과도 Euler 1e-5 s 세 걸음. **충격파관이 아닙니다**: JSONC `initial`은 균일하여 Sod의 불연속을 적을 수 없고, Sod 게이트는 `ofgpu-validate`의 몫(docs/17 CMP-19)입니다. **미검증**: 스모크 케이스이며 어떤 게이트도 그 값을 읽지 않습니다 |
| `sodShockTube.jsonc` | `ofgpu-compressible` | **SPEC-LIT §125.8.1** — Sod 충격파관(Sod 1978)을 JSONC `initial.regions`로 적은 케이스(docs/17 CMP-28). Gate CMP-SOD(§127.6.1)와 같은 200셀 관, 공기 mu 0, p_op = p_L = 1e5 Pa; 오른쪽 절반(x >= 0.5)은 p -90000, T 278.69 K. 게이트의 PIMPLE leg(외부 5회, p 비완화, van Leer)로 176 스텝에 t = 6.3246e-4 s까지. 게이트가 아니며 정해와 비교하는 시험은 없습니다. 실측: f64 25.3 s, f32 39.3 s, bound 없음 |
| `damBreak.jsonc` | `ofgpu-vof` | **SPEC-LIT §20.12** — 두 상(물/공기) 댐 붕괴의 JSONC 케이스: `ofgpu-generate-mesh damBreak <dir> 60 36 1`이 디렉터리로 쓰는 케이스와 같은 유체·수치 설정이다. 0.25 x 0.15 m 수조 왼쪽 아래의 0.05 x 0.1 m 물기둥을 `initial.regions[].alpha`로 적었다. `p`는 `p_rgh`(Pa)이다. 대기 경계의 속도는 `inletOutlet`이다(생성기는 `pressureInletOutletVelocity`를 쓴다). 게이트가 아니라 예제다. |
| `sloshingTank.jsonc` | `ofgpu-vof` | **SPEC-LIT §20.14** — 흔들리는 수조의 슬로싱: 폭 1.0 m, 높이 0.8 m인 2차원 수조(50 x 40칸)에 물 0.5 m, 위는 공기, 윗면은 열림. 바닥 가운데를 중심으로 ±3도, 주기 1.2 s로 구른다(1차 고유주기는 1.18 s). 탱크 고정 좌표계에서 풀므로 격자는 움직이지 않고 벽은 `U = 0`이며, 운동은 체적력으로 들어간다. 적응 시간 간격(`maxCo` 0.4)으로 3 s(약 3.5 s부터 물이 열린 윗면으로 넘친다). `sloshingTank_jsonc/tankHistory.csv`에 단계마다 각도, `g_eff`, 액체 부피와 중심, 계면 넓이를 적는다. 게이트가 아니라 예제다. |
| `nitrogenTankAccurate.jsonc` | `ofgpu-vof` | **SPEC-LIT §20.20** — 이름으로 적은 액체질소(1기압) 수조: 폭 0.2 m, 높이 0.16 m, 2차원 50 x 40칸, 액체 0.1 m. 포화보다 2 K 따뜻한 액체를 1차 고유주기 0.529 s로 한 주기 흔든다. `ofgpu-ultrafast`도 같은 파일을 읽는다. 증발량은 격자에 따라 달라지므로 게이트가 아니라 예제다 |
| `nh3PuffBox.jsonc` | `ofgpu-lowmach` | **SPEC-LIT §133.13** — 비반응 화학종 혼합물(T20-SPC-01)의 예제: 2 x 1 x 1 m 상자(`cells [40, 20, 20]`)에 공기가 `airInlet`(x 최소면)으로 0.5 m/s 들어오고, 바닥의 0.2 m 정사각 창 `nh3Inlet`(4 x 4 칸)으로 순수 NH3가 0.1 m/s 들어옵니다. `species` 블록에 `chemistry`/`combustion` 블록이 없으므로 반응 없는 가변밀도 혼합물로 돕니다: NH3를 풀고 AIR는 `1 - 합`으로 닫으며, 밀도는 (133.19)-(133.20)의 혼합물 상태방정식입니다. `W`(kg/mol)는 NH3 0.017031(표준 원자량 N 14.007, H 1.008)과 AIR 0.0289647(드라이버 기본 기체), `D_NH3` 2.0e-5 m2/s는 **인용값이 아닌 예시 크기**이고(T20-SPC-06), `cp`는 `species.cp`로 구성원마다 줍니다(NH3 2093.4 J/(kg K)는 NIST-JANAF 표 H-083의 Cp°(298.15 K) 35.652 J/(K mol)를 위의 `W`로 나눈 값, AIR 1006은 드라이버 기본값, SPEC-LIT §133.14). 케이스가 등온이므로 이 실행에서 `cp`는 결과를 바꾸지 않고 키를 보여 줍니다. 중력 `[0, 0, -9.81]`이 켜져 있고 체적력이 혼합물 밀도(§133.14의 가상 온도)를 읽으므로 암모니아가 떠오릅니다. `endTime` 4 s, `deltaT` 0.01 s. **시연이며 검증된 확산 케이스가 아닙니다** |
| `nh3LeakBox.jsonc` | `ofgpu-lowmach` | **SPEC-LIT §133.15** — 비반응 혼합물의 체적 원천·초기 영역·시간 변화 유입구(T20-SPC-03) 예제: `nh3PuffBox.jsonc`와 같은 상자·공기 흐름·`W`·`D_NH3`·`cp`·중력에, 바닥 창 `nh3Inlet`의 NH3를 `uniformFixedValue` 표 `[[0, 1], [2, 1], [2.1, 0]]`로 주어 2 s 동안 순수 암모니아를 내보낸 뒤 공기로 바꾸고(시간에 따라 바뀌는 것은 `Y`뿐이며 창의 `U`는 0.1 m/s 그대로), `species.sources`로 상자 `[0.4, 0.4, 0]`-`[0.6, 0.6, 0.1]`(32칸, 4.0e-3 m3)에 NH3 1.0e-3 kg/s(0.25 kg/(m3 s))를 넣고, `species.regions`로 `[1.2, 0.2, 0]`-`[1.6, 0.8, 0.3]`에 NH3 0.02의 초기 구름을 둡니다. 원천이 더한 기체는 (133.33)-(133.35)대로 출구로 나갑니다. 정상상태 실행(`-iters`)은 창의 표를 `fixedValue`로 바꿔야 합니다(D7). `endTime` 4 s, `deltaT` 0.01 s, 전체 400 스텝(`-endTime 4 -deltaT 0.01`)이 11.1 s(f64, RTX 5070 Ti). **시연이며 검증된 확산 케이스가 아닙니다** |
| `nozzle/` | `ofgpu-compressible` | **SPEC-LIT §125.8.2** — Gate CMP-NOZ의 아음속 덕트(§127.5.2)를 OpenFOAM 케이스 디렉터리로 둔 레시피(docs/17 CMP-28). polyMesh는 `nozzle_duct(&DuctSpec::default())`에 시험으로 고정. p_b/p_t1 = 0.95, localEuler maxCo 1, 15000 반복. 게이트는 M(x) 기준을 미달합니다(6.001e-3 대 0.005). 실측: f64 463 s, bound 없음; 실행법은 `cases/nozzle/README.md` |
| `plume.jsonc` | `ofgpu-k-epsilon -permissive` | `plumeB`(OpenFOAM 형식)의 JSONC 재현 — 두 형식이 같은 필드를 만든다는 B3 게이트. **`-permissive`가 필요해졌습니다(SPEC-LIT §13.4)**: 이 케이스는 `physics.gravity [0, 0, -9.81]`을 이름하는데(짝인 `plumeB`의 `constant/g`도 같습니다), `ofgpu-k-epsilon`은 얼린 `U` 위에서 난류 두 방정식만 풀고 온도장을 읽지 않으므로 §17의 부력 생성 `G_b = (nu_t/Pr_t) g·grad(T)/T`를 만들 재료가 없습니다. `KEpsilon::set_buoyancy`는 처음부터 있었고 아무도 부르지 않았습니다 — 즉 이 명령은 **예전에도 `G_b`를 0으로 두고 돌았고, 그 사실을 말하지 않았을 뿐입니다**. `-permissive`는 무엇을 대체했는지 출력하고 예전과 **비트 단위로 같은** 결과를 냅니다(측정: `cases/channel`·`cases/channelKW`·`plumeB` 모두 수정 전후 필드 파일이 완전히 동일). 부력이 실제로 필요하면 `ofgpu-lowmach`(JSONC)나 `ofgpu-plume`/`ofgpu-buoyant`(디렉터리)를 쓰십시오 |
| `channelThermalWF.jsonc` | `ofgpu-lowmach` | SPEC-LIT §29.3/§30.3의 게이트, 메쉬 (a): 2.0 m(L/Dh = 50) 입구구동 평면 채널/덕트, 위아래 벽 `Tw = 373.15 K`, 중력 0. 벽법선 방향 균일 격자(6칸) — 측정 y+ 21.95/37.90/40.29(목표 30-60), `standard` 프리셋, `thermalWallFunction`이 실제로 일을 해야 하는 조건. **재실행(SPEC-LIT §13.4.1)**: 고쳐진 드라이버로 6,000 반복을 다시 돌려 y+ **21.95/37.76/40.31**, 총 벽 열유입 **157.035 W**, `T_b` 308.039 K, `U_b` 3.00469 m/s, `\|U\|` 잔차 9.4e-10. 위 y+는 사실상 변하지 않았다 **재실행(드라이버 분리, SPEC-LIT §26.1 이후 처음)**: 이 행의 숫자는 §25.1의 발산 구속조건에 전도항이 들어가기 전(§26.1 이전)에 기록된 것이고, 두 flux 쌍둥이와 달리 그 뒤로 다시 돌린 적이 없다. 같은 명령을 오늘 다시 돌린 결과: y+ **21.943/39.119/43.298**, 총 벽 열유입 **161.539 W**(157.035 W에서 +2.9%), `T_b` **308.064 K**, `U_b` **3.15454 m/s**(3.00469에서 +5.0%), `|U|` 잔차 9.6e-10. **이 이동은 드라이버 분리 때문이 아니다** — 분리 전후의 두 바이너리가 이 케이스에서 출력 한 줄까지 동일하다(측정). 위 숫자들은 기록으로 남기되 현재 값이 아님을 여기에 표시한다(SPEC-LIT §13.4.3) |
| `retired/channelThermalLowRe.jsonc` | — (실행되지 않음) | **폐기됨. 케이스가 아니라 기록입니다** — SPEC-LIT §29.3 게이트의 해상 leg. `wallTreatment lowRe`와 `turbulence.model kEpsilon`을 함께 이름하는데 나중에 들어온 SPEC-LIT §33 규칙이 그 조합을 §13.4 오류로 거부하므로 그대로는 실행되지 않으며, 되살리지 않았습니다. 살아 있는 후속 케이스는 `channelPeriodicFluxLowRe.jsonc`입니다. 이 파일이 낸 숫자(y+ 0.43/0.89/1.02, 벽 열유입 비율 0.381)와 왜 되살리지 않았는지는 `cases/retired/README.md` |
| `channelPeriodicWF.jsonc` | `ofgpu-lowmach` | SPEC-LIT §31의 페리오딕 재시도, 메쉬 (a): 위 두 케이스와 같은 단면(0.04 m × 0.04 m)·`Tw`를 스트림방향 **cyclic**(`mesh.cyclic`, 0.08 m, 8칸)으로 바꾸고, 유입 대신 `sources[]` `momentumSource`(체적력 3.9 m/s²)로, 에너지는 `-heaterPower -6`(균일 도메인 열싱크)로 구동 — 벽법선 균일 6칸, `standard`/`thermalWallFunction`. 측정 y+ 40.25/41.73/43.41, 완전 수렴(`\|U\|` 잔차 1.3e-10). **재실행(SPEC-LIT §13.4.1)**: 고쳐진 드라이버로 3,000 반복을 다시 돌려 y+ **40.14/41.80/43.64**, 총 벽 열유입 **6.00555 W**(싱크 −6 W와 §31의 에너지 균형이 여전히 닫힘), `T_b` 314.243 K, `U_b` 3.53146 m/s, `\|U\|` 잔차 1.0e-9 — y+도 열균형도 실질적으로 변하지 않았다 **재실행(드라이버 분리, SPEC-LIT §26.1 이후 처음)**: 이 행도 §26.1 이전 기록이다. 오늘 같은 명령으로 다시 돌린 결과: y+ **40.138/41.791/43.636**, 총 벽 열유입 **6.00374 W**(6.00555 W에서 −0.03%), `T_b` **314.255 K**, `U_b` **3.53192 m/s**, `|U|` 잔차 4.9e-8(1.0e-9에서). 열균형은 여전히 닫힌다(싱크 −6 W 대 벽열 6.00374 W). **드라이버 분리 때문이 아니다** — 분리 전후의 두 바이너리가 출력 한 줄까지 동일하다 **재실행 (2026-12-18, T20-TRB-01 — cyclic seam이 더는 벽 셀이 아님, A39/A96)**: `field_setup::faces_where`가 이제 topology가 정하는 패치(cyclic 등)를 건너뛰므로, catch-all 규칙이 두 cyclic 패치에 붙인 wall-function 이름이 더는 seam 셀을 벽 셀로 고정하지 않는다. 같은 명령(3,000 반복, `-heaterPower -6`)으로 다시 돌린 결과: y+(wallHot) 40.138/41.791/43.636 → **41.952/43.172/44.393**, 총 벽 열유입 6.00374 → **6.00389 W**, `T_b` 314.255 → **316.056 K**, `U_b` 3.53192 → **3.35838 m/s**, Nu 23.2958 → 24.2216. 출력되는 `|U|` 잔차는 4.9e-8 → 1.1e-3인데, 유동이 스트림방향으로 불변이 되면서 정규화 분모가 사라진 탓이다(1,000 반복부터 평평하고 `contErr`는 6,000 반복에 2.4e-14). 6,000 반복 재실행에서 `U_b`와 y+는 그대로이고 `T_b`는 +0.033 K, 벽 열유입은 6.0000 W가 된다 — 3,000 반복의 에너지 방정식은 수정 전처럼 아직 자리를 잡는 중이다 |
| `retired/channelPeriodicLowRe.jsonc` | — (실행되지 않음) | **폐기됨. 케이스가 아니라 기록입니다** — SPEC-LIT §31 페리오딕 재시도의 해상 leg. 위와 같은 이유로 실행되지 않습니다(같은 §33 규칙). 측정값은 y+ 0.302/0.310/0.318이며 `\|U\|` 잔차가 ~1e-5에서 정체했습니다. 살아 있는 후속 케이스와 전체 사유는 `cases/retired/README.md` |
| `channelPeriodicFluxWF.jsonc` | `ofgpu-lowmach` | SPEC-LIT §32의 재설계된 게이트, SPEC-LIT §34로 진짜 2차원 평면 채널로 재구성한 메쉬 (a): 스트림방향 cyclic, 앞뒤 `empty`(옆벽 없음), 위아래 가열벽만 — 고정 열유속(`fixedFluxTemperature`, `q = 500 W/m2`, 양쪽 가열벽), SPEC-LIT §35.1의 `sources[]` thermostat(`target 293.15`, `tau 0.02`, 예전 `-heaterPower -3.2`를 대체)으로 균형을 맞춤(§32.2). `standard`/`thermalWallFunction`, 측정 y+ 56.8/57.7/58.5, bit 단위로 고정된 상태로 수렴(`\|U\|` 잔차 1.4e-10). 평면 채널이라 가열-둘레와 젖은-둘레가 일치하여 `D_h` = 2H = 0.08 m 하나뿐 — Re = 28,638, Nu = 65.24(변화 없음) — Gnielinski −4.5%, Dittus-Boelter −11.5%, 둘 다 안쪽(**게이트 닫힘, 유지**). 열평형: thermostat 출력 −3.2 W 대 측정 벽열 3.2 W, 차이 2.8e-7 W(반올림 수준). **나중 보정(SPEC-LIT §32.4/§32.5)**: 위 Gnielinski 값은 Petukhov의 매끄러운 **원관** 마찰계수 `f`로 평가한 것이므로 §32.4가 말하는 **절대 예측** 판정이다. 이 leg가 실제로 실현하는 `f` = 0.02162(원관 상관식보다 −9.6%)로 평가하면 Nu_Gn = 61.30, +6.4% — **레이놀즈 유사** 판정으로도 밴드 안쪽. 단, 이 `f`는 아직 벽면 전단력의 직접 측정이 아니라 체적력 균형에서 추론한 값이다(§32.5.3) **재실행(SPEC-LIT §32.5.3/§35.3)**: 이 케이스는 이제 thermostat에 `"weighting": "massFlux"`를 명시한다. `uniform`으로의 통제 재실행은 위 숫자를 마지막 자릿수까지 그대로 재현했고, `massFlux`에서는 Nu = 64.32(−1.41%), T_w = 317.567 K, T_b = 293.256 K, Re = 28,622, thermostat 출력 −3.20335 W(에너지 불균형 0.105%). 절대 예측 판정은 여전히 닫힌다 — Gnielinski −5.8%, Dittus-Boelter −12.8%. 하지만 `f`를 벽에서 직접 측정하자 0.017247(`rho u_tau^2` 형태) / 0.019960(점성 형태)로, 예전에 추론했던 0.02162보다 8–25% 낮다 — **레이놀즈 유사 판정은 더 이상 닫히지 않는다**(+33.8%, 점성 `f`로도 +14.4%). 예전의 “+6.4%, 두 leg 모두 통과”는 추론된 `f`가 만든 허상이었다. 힘 균형은 이 leg에서 운동학적 단위로 +0.000% 정확히 닫힌다(SPEC-LIT §32.5.2의 보정) **재실행(SPEC-LIT §13.4.1/§32.5.5 — 케이스가 실제로 요구하는 numerics로)**: 위 블록의 모든 숫자는 이 파일의 `numerics` 블록을 **하나도 읽지 않는** 드라이버가 낸 것이다 — 운동량이 `MomentumControls::default()`, 즉 `bounded Gauss upwind`로 돌았고 이 파일은 `bounded` 없는 `Gauss linearUpwind grad(U)`를 이름한다. 고쳐서 다시 돌린 결과: `T_b` = 293.251 K \| `T_w` = 317.483 K \| ΔT = 24.2318 K \| `U_b` = 5.3972 m/s \| Re = 28,785 \| **Nu = 64.5257**(64.3168에서 +0.32%) \| y+ 56.89/57.78/58.59 \| thermostat 출력 −3.2034 W 대 벽열 3.2 W(+0.106%) \| `f` 측정값 0.017129(`rho u_tau^2`) / 0.019760(점성). 판정은 실질적으로 그대로다 — **절대 예측 닫힘**(Gnielinski at 원관 `f` = 0.023878 → 68.5979, −5.9%; Dittus-Boelter 74.0568, −12.9%), **레이놀즈 유사 열림**(+34.4%, 점성 `f`로도 +15.4%). 움직인 것은 힘 균형이다: 운동학적 불일치가 −0.113% → **−0.005%**. 통제 실험으로 `div(phi,U)`를 손으로 `bounded Gauss upwind`로 되돌리면 옛 기록이 유효숫자 5자리까지 재현된다(Nu 64.3136 대 64.3168) — 즉 이것은 같은 케이스의 재실행이지 다른 케이스가 아니다 **재실행(SPEC-LIT §26.1 — 에너지 불균형의 원인을 찾아 닫음)**: §25.1의 발산 구속조건 `div u = Q/(rho cp T)`가 `Q`에서 전도항 `div(k_eff grad T)`를 빠뜨린 채 구현되어 있었다. 넣고 다시 돌린 결과(이 파일 그대로, 40,000 반복): `T_w` = 317.497 K \| `T_b` = 293.251 K \| ΔT = 24.2454 K \| `U_b` = 5.39407 m/s \| Re = 28,768 \| **Nu = 64.4894**(−0.06%) \| thermostat 출력 −3.20056 W 대 벽열 3.2 W(**+0.106% → +0.0174%**) \| `f` 측정값 0.017140 \| 힘 균형 −0.005%(그대로) \| `contErr` 2.90e-8 → 1.99e-8. 판정은 그대로다 — 절대 예측 −5.9%(Gnielinski at 원관 `f` = 0.0238816 → 68.5672), Dittus-Boelter −12.9%, 레이놀즈 유사 +34.3%(열림). 이 leg은 대조군이고 대조군답게 거의 움직이지 않았다 **재실행 (2026-12-18, T20-TRB-01 — cyclic seam이 더는 벽 셀이 아님, A39/A96)**: `field_setup::faces_where`가 이제 topology가 정하는 패치를 건너뛰므로 이 파일 그대로가 SPEC-LIT §32.5.3.1의 seam 없는 leg과 bit 단위로 같다. 같은 명령(40,000 반복): `T_w` 317.497 → **316.396 K** \| `T_b` 293.251 → **293.329 K** \| ΔT 24.2454 → **23.0664 K** \| `U_b` 5.39407 → **5.13648 m/s** \| Re 28,768 → **27,395** \| **Nu 64.4894 → 67.8038** \| y+ 56.88/57.77/58.57 → **59.93**(균일 — 유동이 스트림방향으로 불변) \| thermostat 출력 −3.20056 W(차이 −5.57e-4 W) → **−3.2 W(차이 4.67e-8 W)** \| `f` 측정값 0.0171402 → **0.0204168**. 판정: 절대 예측(Gnielinski at 원관 `f` = 0.0241695) −5.9 % → **+2.7 %**, Dittus-Boelter −12.9 % → **−4.7 %**, 레이놀즈 유사 +34.3 % → +23.2 %(여전히 열림). 출력되는 `|U|` 잔차는 10,000 반복부터 0.20으로 평평한데(모든 출력 필드가 고정되고 `contErr` 2.9e-14), 사라지는 정규화 분모 탓이며 조정하지 않았다 |
| `channelPeriodicFluxLowRe.jsonc` | `ofgpu-lowmach` | `channelPeriodicFluxWF.jsonc`의 해상 짝, 같은 방식으로 재구성 — 동일 `q_w`, 동일 thermostat(`target 293.15`, `tau 0.02`), 앞뒤 `empty`, 벽법선만 y+ ~ 1을 노리는 two-sided grading(`expansion: 200`, 50칸). `LaunderSharmaKE`/`lowRe`(SPEC-LIT §33)로 실행: 옛 덕트의 속도 붕괴는 완전히 사라짐. **SPEC-LIT §35의 thermostat 적용 후: 에너지 방정식의 표류가 완전히 사라짐** — T0 = 293.15 K와 T0 = 400 K에서 각각 40,000 반복을 돌리면 T_mean(293.574 K)·T_b(292.817 K)·U_b(4.84388 m/s)·thermostat 출력(−3.28977 W)까지 마지막 출력 자릿수까지 동일하게 수렴(§35.2가 요구하는 바로 그 회귀 검증). 열평형은 반올림 수준이 아니라 2.8%의 차이(−3.28977 W 대 3.2 W) — 이 메쉬 고유의 압력 솔버 허용오차 바닥(`contErr` 9.2e-8, `relTol`을 1e-4로 조이면 3,317 반복째에 NaN으로 발산)에서 비롯된 것으로 추적, 조정하지 않고 그대로 보고. 게이트: Re = 25,834, Nu = 73.40 — Dittus-Boelter +8.1%(±20-25% 밴드 안쪽), Gnielinski +16.3%(±10% 밴드 밖) — 두 상관식 모두를 요구하는 §32.4 기준으로는 **게이트가 완전히 닫히지 않음**(WF 짝은 완전히 닫힘), 두 메쉬 Nu 비율 1.125. 예전의 "+31%/+41%, 표류 계속"과는 질적으로 다른, 훨씬 작은 미스 — Launder-Sharma의 근벽 열전달 예측 자체를(§33.3이 검증한 것은 운동량 로그법칙뿐) 시사. **나중 보정(SPEC-LIT §32.4/§32.5)**: 위 +16.3%는 Petukhov의 매끄러운 **원관** 마찰계수 `f`로 평가한 **절대 예측** 판정이며, 그 판정에서 게이트는 여전히 열려 있다. 이 leg가 실제로 실현하는 `f` = 0.02653(원관 상관식보다 +8.2%)로 평가하면 Nu_Gn = 68.72, +6.8% — **레이놀즈 유사** 판정으로는 두 leg 모두 밴드 안쪽이다. 두 메쉬는 같은 체적력에서 서로 22.7% 다른 `f`를 실현하며, 그 두 `f`로 Gnielinski가 예측하는 Nu 비는 1.121로 측정값 1.125와 거의 일치한다 — 즉 1.125라는 두 메쉬 비율의 대부분은 열전달이 아니라 **운동량** 차이로 설명된다(재실행 전의 가설이지 측정 결과가 아님). 두 `f` 모두 체적력 균형에서 추론한 값이고, 벽면 전단력의 직접 측정은 드라이버에 구현·단위시험됐으나 두 케이스 중 어느 쪽도 아직 재실행하지 않았다. 파일 자체 헤더와 `docs/07-lowmach-solver.md` §1.1에 전체 진단이 있음 **재실행(SPEC-LIT §32.5.3/§35.3, 결정적 실험)**: 이 케이스도 이제 `"weighting": "massFlux"`를 명시한다. 같은 메쉬에서 토큰 하나만 바꿔 40,000 반복씩 두 번 돌렸다(`uniform` 쪽은 위 기록을 마지막 자릿수까지 재현). 결과: `T_w − T_b`가 21.2703 → 22.1503 K(+4.14%)로 **넓어지고** Nu는 73.4006 → 70.4707(**−3.99%**)로 **낮아졌다** — §35.3.2의 예측 방향과 정확히 일치하며, WF 쌍둥이는 같은 변경에 −1.41%만 움직여 오차가 해상 메쉬에 더 많이 실린다는 예측까지 확인됐다(두 메쉬 Nu 비 1.125 → 1.096). 그래도 게이트는 열려 있다: 절대 예측 판정 +16.3% → **+11.8%**(±10% 밴드 밖 — 단 이 leg의 에너지 불균형 3.26%가 Nu에 그대로 불확실성으로 실린다), Dittus-Boelter +3.9%(밴드 안). 직접 측정한 `f` = 0.023870은 추론값 0.02653보다 11% 낮고 원관 상관식보다도 2.7% 낮아 레이놀즈 유사 판정도 +15.2%로 **닫히지 않는다**. 또 이 leg은 힘 균형이 −3.9% 어긋나는데(WF 쌍둥이는 +0.000%), 가열을 끄고 같은 메쉬를 돌리면 −0.00%로 정확히 닫힌다 — 메쉬나 모델이 아니라 에너지 방정식과의 결합이 원인이라는 뜻이다 **재실행(SPEC-LIT §13.4.1/§32.5.5), 그리고 이 leg에서는 판정이 움직였다**: 위의 모든 숫자도 이 파일의 `numerics` 블록을 읽지 않는 드라이버가 낸 것이다. 고쳐서 다시 돌린 결과: `T_b` = 292.800 K \| `T_w` = 314.186 K \| ΔT = 21.3862 K \| `U_b` = 4.92909 m/s \| Re = 26,288 \| **Nu = 72.9988**(70.4707에서 +3.59%) \| 최악 벽인접 y+ 0.00185363, y+<20 셀 192/400 \| thermostat 출력 −3.29963 W 대 벽열 3.2 W(**+3.11%**) \| `f` 측정값 0.023936. 판정: **절대 예측은 더 밖으로 나갔다** — Gnielinski at 원관 `f` = 0.024416 → 63.9587, **+11.8% → +14.1%**이며 이 leg의 ±3.1% 에너지 불균형 불확실성(Nu ∈ [70.7, 75.3])으로도 밴드 가장자리에 닿지 않는다. Dittus-Boelter는 68.8722, +6.0%로 여전히 안쪽. 레이놀즈 유사도 +16.6%로 열림. **대신 −3.79%였던 힘 균형이 −0.000%로 완전히 닫혔다.** `div(phi,U)`만 4가지로 바꿔 돌린 고립 실험이 원인을 특정한다: 1차 → 2차 정확도는 Nu의 +0.07%밖에 되지 않고, `bounded` 토큰 하나가 Nu의 +3.5%와 힘 불균형 3.79% 전부를 설명한다(SPEC-LIT §3.1 — 저-마하에서 `div u`는 수렴 오차가 아니라 규정된 물리량이므로, 운동량 방정식의 bounded 보정은 실제 운동량을 지운다). 두 메쉬 Nu 비율 1.096 → **1.131** **재실행(SPEC-LIT §26.1 — 3년 묵은 에너지 불균형이 닫혔다)**: 위 블록이 남긴 유일한 미해결 항목인 **+3.11% 에너지 불균형**의 원인은 §25.1의 발산 구속조건이었다. `Q = q'''_c + div(k_eff grad T) − div(q_r)`에서 전도항이 빠져 있어서, 팽창이 0이어야 할 이 채널에 −0.07 s⁻¹의 가짜 팽창장이 규정되고 있었다. 넣고 다시 돌린 결과(이 파일 그대로, 40,000 반복): `T_b` = 292.773 K \| `T_w` = 314.549 K \| ΔT = 21.7767 K \| `U_b` = 4.93682 m/s \| Re = 26,330 \| **Nu = 71.683**(−1.80%) \| 최악 벽인접 y+ 0.00179449, y+<20 셀 192/400 \| **thermostat 출력 −3.20000 W 대 벽열 3.2 W, 차이 −2.84e-6 W(+3.11% → +0.000089%)** \| `f` 측정값 0.023832 \| 힘 균형 −0.000%(그대로) \| **`contErr` 1.101e-7 → 6.7253e-14**. 판정: 절대 예측 +14.1% → **+11.9%**(여전히 밴드 밖이지만 이제 불확실성이 ±0.0001%라 미스가 결정적이다), Dittus-Boelter +4.0%, 레이놀즈 유사 +14.9%. `PrtModel KaysCrawford`에서는 +6.4% → **+4.3%**로 더 깊이 안쪽에 들어간다. 부수적으로 두 가지가 폐기된다 — 이 메쉬의 `contErr` 바닥은 압력 솔버 허용오차가 아니라 그 가짜 팽창장이었고, `div(phi,U)`의 `bounded` 토큰도 이제 이 케이스에서 힘 균형을 +0.000%로 남긴다(예전 −3.787%). SPEC-LIT §3.1의 규칙 자체는 그대로다: 팽창이 실제로 0이 아닌 강한 부력 플룸에서는 여전히 틀린 보정이다 |

| `channelDns180.jsonc` | `ofgpu-lowmach` | **SPEC-LIT §110.2 Gate 110-A**(Re_tau = 178.12 leg) — `channelPeriodicFluxLowRe.jsonc`의 몸통에서 thermostat을 지우고 벽을 단열로, 벽 이름을 `wallLower`/`wallUpper`로 바꾸고 체적력만 힘 균형 `g_x = (Re_tau·nu/h)^2/h = 0.89231 m/s2`(h = 0.02 m, nu = 1.5e-5 m2/s)으로 바꾼 케이스. `LaunderSharmaKE`/`lowRe`, `cells [8, 64, 1]` — **이 파일이 64 레벨**이며 §110.2의 메쉬 시퀀스 N_y = 32/64/128은 `cells`만 고친 스크래치 사본으로 돈다. 측정: `ofgpu-sample column cases/channelDns180.jsonc 40000 y 0.045 0.02 -mean`. 키 `mkm99-chan180`(reference/mkm99/chan180.means)은 **배포되지 않는다**(§110.1) — 이 트리에서 게이트는 missing-key 경로를 취한다. **UNVERIFIED: §110.5의 표를 채운 실행이 아직 없다** |
| `channelDns395.jsonc` | `ofgpu-lowmach` | **SPEC-LIT §110.2 Gate 110-A**(Re_tau = 392.24 leg) — 위와 같은 몸통, 체적력만 `g_x = 4.32709 m/s2`(u_tau = sqrt(g_x h) = 0.29418 m/s). 측정과 키·UNVERIFIED 사유는 180 leg와 같고, 키는 `mkm99-chan395` |
| `channelDns590.jsonc` | `ofgpu-lowmach` | **SPEC-LIT §110.2 Gate 110-A**(Re_tau = 587.19 leg) — 위와 같은 몸통, 체적력만 `g_x = 9.69728 m/s2`(u_tau = 0.44039 m/s). 키는 `mkm99-chan590`, UNVERIFIED 사유도 같음 |
| `plumeMcCaffrey.jsonc` | `ofgpu-lowmach` | **SPEC-LIT §110.4 Gate 110-C** — `plume.jsonc`의 몸통을 3.3 x 3.3 x 4 m 박스(`cells [66, 66, 80]`, 0.05 m — **이 파일이 66 레벨**, 시퀀스 [33,33,40]/[66,66,80]/[132,132,160])로 다시 경계 짓고, 바닥의 0.3 m 정사각 창(±0.15, 6 x 6 칸 = 정확히 0.09 m2)을 뜨거운 기체 입구로, 위 경계를 열린 `outlet`으로 둔 케이스. **불꽃이 아니라 뜨거운 기체 입구다**: Q = 57.5 kW는 엔탈피로 전부 들어가고(U_in = 2.3985 m/s, §110.4의 산술), 복사는 모델되지 않는다 — 그래서 P1/P2가 밴드 밖으로 나가는 것이 이 게이트가 잴 측정이다. 경계가 ±1.65인 이유(±1.5가 아니라)는 입구 면적이 반올림에 좌우되지 않게 하기 위함 — 파일 헤더에 반복. 측정: `ofgpu-sample column cases/plumeMcCaffrey.jsonc 4000 z 0 0 -at 1.25,1.5,1.75,2.0,2.25,2.5`. 키 `mccaffrey1979-table1`은 §110.4의 fenced 블록 그대로 손으로 놓아야 하고 **이 트리에는 없다**. **UNVERIFIED: §110.5의 표를 채운 실행이 아직 없다** |
| `backstep.cmd` | `ofgpu-generate-mesh` → `ofgpu-lowmach` → `ofgpu-sample` | **SPEC-LIT §110.3 Gate 110-B** — Driver & Seegmiller(1985) 후방계단, 끝까지 도는 레시피. `backstep.stl`의 닫힌 박스를 한 블록에서 깎아내는 캐스텔레이션(§23.4, 컷셀 없음): `step %1 %2 %3 1 -stl step=backstep.stl -extent -110 30 0 9 0 1 -grading x=1 -grading y=1 -wallModel spalding`으로 메쉬를 만들고(도메인은 무차원 H 단위, x = 0의 계단이 모든 레벨에서 온칸 열에 걸린다), powershell 두 줄로 `nu`를 Re_H = 36 000에 맞는 2.7778e-4로, 모델을 kOmegaSST로 바꾼 뒤(레시피가 결정하는 곳) 6,000 반복을 돌리고 `ofgpu-sample wall %1 6000 lowerWall x`(재부착 탐색)와 `ofgpu-sample column %1 6000 y -4 0.5 -at ...`(입구 경계층, §110.3의 INPUT DIFFERENCE)를 찍는다. 세 레벨: `backstep.cmd backstep_c 700 90` / `backstep_m 1400 180` / `backstep_f 2800 360`(dx = 0.2H/0.1H/0.05H, dy = dx/2). 8H/9H·H = 1.27 cm·U_ref = 44.2는 **UNVERIFIED**(§110.3이 스스로 말한다)이고, 나머지 세 항목은 cmd 파일 안 `rem`으로 UNVERIFIED 표시 — **§110.5의 표를 채운 실행이 아직 없다** |

```powershell
cd ..\rust
# SPEC-LIT §29.3/§30.3의 게이트 (비주기, 첫 두 시도) — 정상상태까지 돌리고
# "integrated wall heat flux" 줄을 비교합니다.
cargo run --release --bin ofgpu-lowmach -- ..\cases\channelThermalWF.jsonc    -iters 6000 -check 2000

# SPEC-LIT §31의 페리오딕 재시도 — 두 케이스의 -heaterPower 값이 다른 이유는
# cases/retired/channelPeriodicLowRe.jsonc 헤더와 docs/07-lowmach-solver.md §1.1을 보십시오.
cargo run --release --bin ofgpu-lowmach -- ..\cases\channelPeriodicWF.jsonc    -iters 3000  -check 3000 -heaterPower -6

# SPEC-LIT §29.3/§31의 해상(lowRe) leg 두 개는 이 목록에서 빠졌습니다. 실행되지
#   않는 명령을 싣느니 빼는 편이 낫기 때문입니다 — 두 케이스는 `cases/retired/`로
#   옮겨졌고, 무엇이 대신하는지와 그 숫자가 어떤 조건에서 나왔는지는
#   `cases/retired/README.md`에 있습니다. 살아 있는 해상 leg는 아래
#   `channelPeriodicFluxLowRe.jsonc`입니다.

# SPEC-LIT §32의 재설계된 게이트 — 고정 열유속. -heaterPower는 SPEC-LIT §35.1의
# sources[] thermostat(target 293.15, tau 0.02, 두 케이스 동일)로 대체됐으므로
# CLI 플래그가 필요 없습니다.
cargo run --release --bin ofgpu-lowmach -- ..\cases\channelPeriodicFluxWF.jsonc    -iters 40000 -check 5000
cargo run --release --bin ofgpu-lowmach -- ..\cases\channelPeriodicFluxLowRe.jsonc -iters 40000 -check 5000
# SPEC-LIT §35: thermostat 덕에 에너지 방정식의 표류가 사라졌습니다 - T0 = 293.15 K와
# T0 = 400 K에서 각각 위 LowRe 명령을 돌리면(초기 T만 바꿔서) 이제 마지막 출력
# 자릿수까지 동일한 T_mean/T_b/U_b/thermostat 출력으로 수렴합니다(§35.2의 회귀
# 검증).
#
# 재실행(SPEC-LIT §32.5.3/§35.3): 두 케이스 모두 thermostat에
# "weighting": "massFlux" 를 명시하게 바뀌었으므로 위 두 명령은 이제
# 올바른 분포의 보상 소스로 동작합니다. 예전 기록을 그대로 재현하려면
# 그 토큰을 "uniform"으로만 바꾸면 되며, 그것이 이번 재판정에 쓴 통제
# 실험입니다(마지막 자릿수까지 예전 기록과 일치).
#
# 재실행(SPEC-LIT §13.4.1/§32.5.5): 위 두 명령이 내는 숫자도 바뀌었습니다. 예전
# 기록은 이 두 파일의 numerics 블록을 전혀 읽지 않는 드라이버가 낸 것이고, 지금은
# 두 케이스가 이름하는 Gauss linearUpwind grad(U)로 실제로 돕니다.
#
# 판정(자세한 것은 docs/07-lowmach-solver.md §1.1의 마지막 소절):
#   * WF leg    - 절대 예측 판정에서 여전히 닫힌다(Gnielinski -5.9%, Dittus-Boelter -12.9%)
#   * LowRe leg - Dittus-Boelter는 통과(+6.0%), Gnielinski는 +14.1%로 밴드 밖이며
#     예전(+11.8%)보다 더 벌어졌습니다 - 이 leg의 +-3.1% 에너지 불균형으로도
#     밴드에 닿지 않으므로 이제 판정이 확정적입니다(열림)
#   * f를 벽에서 직접 측정한 뒤로는 레이놀즈 유사 판정이 두 leg 모두
#     닫히지 않습니다(+34.4%, +16.6%) - 예전의 "+6.4%/+6.8%"는 추론된 f가
#     만든 허상이었습니다.
#   * 반면 힘 균형은 두 leg 모두 닫혔습니다(-0.005%, -0.000%) - LowRe leg의
#     -3.79% 불일치는 div(phi,U)의 `bounded` 토큰 하나가 전부였습니다(SPEC-LIT §3.1).
# ofgpu-lowmach는 이제 벽면 전단력에서 f를 직접 측정하고, 힘 균형을 이 크레이트가
# 실제로 조립하는 운동량 방정식과 같은 운동학적 단위(m4/s2)로 비교해
# 출력합니다(SPEC-LIT §32.5.2의 보정).
# docs/07-lowmach-solver.md §1.1에 전체 표와 진단이 있습니다.
```

저-마하 솔버 설명과 네 채널 케이스가 실제로 낸 벽 열유속·비율은
[`../docs/07-lowmach-solver.md`](../docs/07-lowmach-solver.md)를 보십시오.

## 직접 만든 OpenFOAM 케이스 쓰기

그대로 넣으면 됩니다. 제약은 하나뿐입니다 — **ASCII 형식이어야 합니다.**
바이너리로 쓰인 케이스는 먼저 변환하세요.

```bash
foamFormatConvert -constant -time 0
```

지원하는 경계조건: `fixedValue`, `zeroGradient`, `fixedGradient`, `mixed`,
`inletOutlet`, `calculated`, `empty`, `symmetry`/`symmetryPlane`/`slip`, `cyclic`,
`noSlip`, 그리고 벽함수 `nutkWallFunction`, `nutUWallFunction`,
`nutLowReWallFunction`, `nutkRoughWallFunction`/`nutURoughWallFunction`
(`Ks`/`Cs` 항목 필요, SPEC-LIT §15.3), `epsilonWallFunction`, `omegaWallFunction`,
`kqRWallFunction`, `kLowReWallFunction`, 그리고 `T`의 `thermalWallFunction`
(Jayatilleke 열 벽함수, SPEC-LIT §29.3 — OpenFOAM의
`compressible::alphatJayatillekeWallFunction`도 별칭으로 인식하며 무엇으로
해석했는지 출력). 모르는 타입은 `calculated`로 처리합니다.

## Gmsh 메쉬 가져오기 — `ofgpu-convert-mesh`

Gmsh 메쉬(MSH 4.1 ASCII)를 케이스 디렉터리의 `constant/polyMesh`로 바꿔 씁니다.
`wall*`/`empty*`/`symmetry*`로 시작하는 패치 이름에는 타입이 붙고, `-type
이름=타입`으로 직접 정할 수도 있습니다.

```bash
ofgpu-convert-mesh in.msh outCase [-type wall_ground=wall]
```

`-fluent out.msh`를 붙이면 같은 메쉬를 ANSYS Fluent ASCII 메쉬 파일로도 써
줍니다(Fluent에서 File > Read > Mesh로 읽습니다; 사면체 메쉬 전용). 패치의
Fluent 존 타입은 기본값(벽은 `wall`, `symmetry*`는 `symmetry`,
`east`/`inlet*`/`*_source`는 `velocity-inlet`, 나머지는 `pressure-outlet`)이
적용되고, `-fluentType 이름=존`으로 바꿀 수 있습니다.
