# 동결 배터리 열폭주 전파 — AI로 따라 하기 (실습 폴더)

사용후 배터리를 얼리면 못 관통 열폭주가 이웃 셀로 번지지 않는지를, Claude Code 에 **말로 시켜서** 계산해 보는 실습입니다.
가지고 있는 논문이나 기존 자료가 있으면 폴더째 이 폴더에 넣고(예: `자료/`), 계산 결과와 비교해 달라고 할 수 있습니다.

| | 무엇을 | 어떻게 | 걸리는 시간 |
|---|---|---|---|
| 1부 | 각형 셀 6개 적층 모듈 — 얼리면 전파가 얼마나 늦어지고 몇 도에서 멈추는가 | 0-D 계산 (셀 하나 = 온도 하나) | 수 초 |
| 검증 | 3-D 솔버가 1부와 같은 답을 내는가 | Iterations CFD (GPU) | 약 10 초 |
| 2부 | 18650 셀 20개 팩 — 정렬 · 엇갈림 배열, 상온과 동결 | Iterations CFD (GPU) · 격자 약 5만 4천 칸 | 한 조건에 10 ~ 40 초 |

## 준비물

- Windows 10/11 (또는 Linux), **NVIDIA 그래픽 카드** (1부는 그래픽 카드 없이도 됩니다)
- NVIDIA 그래픽 카드가 없는 PC 에서도 3-D(검증 · 2부 · 3부의 3d)가 CPU 로 됩니다(GPU 보다 느립니다). 이때는 `pip install scipy` 가 필요합니다.
- Python 3.10 이상과 패키지: `pip install numpy matplotlib pillow mcp`
- Claude Code: `npm install -g @anthropic-ai/claude-code` (Node.js 20 이상), 처음 실행할 때 로그인
- 해석 프로그램 `ofgpu-cht`: 저장소에서 `cd rust && cargo build --release --bin ofgpu-cht` (자세한 것은 `../README.md`)
- 확인: 이 폴더에서 `powershell -ExecutionPolicy Bypass -File .\설치확인.ps1`

## 시작하기

1. 이 폴더(`tools/battery/practice`)를 탐색기로 엽니다. 주소창을 클릭하고 `powershell` 을 입력한 뒤 Enter.
2. 열린 창에 `claude` 를 입력하고 Enter.
3. 처음 한 번, 이 폴더를 믿는지 묻습니다 (`Accessing workspace` 화면). **↓ 키**로 `Yes, I trust this folder` 로 내려간 뒤 Enter.
   (처음에는 `No, continue without these permissions` 에 놓여 있습니다. 그대로 Enter 를 누르면 계산 도구가 연결되지 않습니다.)
4. `/mcp` 를 입력하고 Enter — `iterations-battery` 앞에 초록색 `✔` 와 `9 tools` 가 보이면 준비 끝. Esc 로 닫습니다.
5. `프롬프트_모음.md` 의 질문을 차례로 붙여 넣습니다.

결과 그림과 수치는 `cases/<case 이름>/` 폴더에 생깁니다 (`cases/` 는 저장소에 올라가지 않습니다).

이 폴더를 다른 곳으로 복사해 쓸 때는 `.mcp.json` 의 `"../battery_mcp.py"` 를 저장소의 `tools/battery/battery_mcp.py`
전체 경로로 바꿉니다 (예: `"C:/work/Iteration-CFD/tools/battery/battery_mcp.py"`). 계산 결과는 `claude` 를 실행한 폴더의 `cases/` 에 생깁니다.

## 폴더 구성

| 파일 · 폴더 | 내용 |
|---|---|
| `프롬프트_모음.md` | 실습 질문 (복사해서 붙여 넣기) |
| `CLAUDE.md` | AI가 이 폴더에서 지키는 규칙 |
| `.mcp.json` · `.claude/settings.json` | 계산 도구(MCP 서버) 연결과 사용 허락 |
| `설치확인.ps1` | 실습 전 환경 점검 |
| `../` (`tools/battery`) | 계산 도구. `battery_mcp.py`(MCP 서버) · `tr_pipeline.py`(단계) · `tr0d.py`(0-D 모델) · `pack3d.py`(3-D 팩의 격자 · 케이스) · `check.py`(시험) |
| `cases/` | 계산 결과가 쌓이는 곳 |

## 도구 아홉 개

| 도구 | 하는 일 |
|---|---|
| `run_stack` | [1부] 적층 모듈의 전파 계산 (화학계 · 주변 온도 · 셀 수) |
| `find_critical_temperature` | [1부] 전파가 멈추는 온도 찾기 |
| `verify_solver` | [검증] 같은 적층 문제를 3-D 솔버로 풀어 0-D 와 견주기 |
| `create_pack` | [2부 ①] 18650 팩의 형상과 격자 (정렬 · 엇갈림, 줄 수 · 셀 수) |
| `set_pack_conditions` | [2부 ②] 화학계 · 주변 온도 · 해석 시간 · 못 관통 셀 |
| `run_pack` | [2부 ③] GPU 해석 |
| `get_pack_results` | [2부 ④] 셀별 도달 시각 · 전파 순서 · 그림 |
| `run_module` | [3부] 논문 프리셋(ILASS · PSEP · Bugryniec)의 각형 모듈 한 번 계산 (0-D 또는 3-D) |
| `find_module_threshold` | [3부] 논문 프리셋 모듈에서 전파가 멈추는 온도 찾기 (논문 값은 `../VALIDATION.md`) |

## 모델과 한계

- 반응 모델: 네 가지 분해 반응(SEI · 음극 · 양극 · 전해질)과 내부 단락 발열. Bugryniec & Brown (2026) 의 식과 상수 (SPEC-LIT §163).
- 열은 셀 사이 접촉과 셀 안 전도로만 옮겨 갑니다. 가스 분출 · 화염 · 복사는 계산하지 않습니다.
- 주변으로 나가는 열은 방열 계수 하나(기본 17.70 W/m²K)로 둡니다.
- 두 값(분해 반응열 배율 1.085, 지름 방향 열전도율 4 W/mK)은 이 실습의 기본 조건으로 고른 값입니다. 실험으로 검증한 값이 아닙니다.
- 결과는 모델 계산값입니다. 실제 배터리의 저장 · 운송 기준으로 쓰려면 실험 검증이 따로 필요합니다.

## 잘 안 될 때

| 증상 | 확인할 것 |
|---|---|
| `/mcp` 에 `iterations-battery` 가 없음 | 폴더 신뢰 화면에서 `No` 를 고른 경우입니다. `/exit` 로 나갔다가 `claude` 를 다시 실행해 `Yes, I trust this folder` 를 고릅니다. |
| `/mcp` 에 `iterations-battery` 가 `✘ failed` | `python ../battery_mcp.py` 를 직접 실행해 오류를 봅니다. 대개 `pip install mcp` 가 빠진 경우입니다. 폴더를 복사해 왔다면 `.mcp.json` 의 경로를 확인합니다. |
| `ofgpu-cht 실행 파일을 찾지 못했습니다` | 저장소에서 `cd rust && cargo build --release --bin ofgpu-cht` 로 빌드했는지, 또는 환경 변수 `OFGPU_BIN_DIR` 가 실행 파일이 있는 폴더를 가리키는지 확인합니다. |
| `no kernel image is available` | 그래픽 카드와 빌드가 맞지 않는 경우입니다. 이 PC 에서 다시 빌드합니다. |
| 솔버가 바로 실패 | 그래픽 드라이버를 최신으로 올립니다. `python ../check.py solver` 의 메시지를 봅니다. |
| 한글이 깨져 보임 | Windows 터미널(또는 PowerShell 7)을 씁니다. |
| 실행해도 되는지 묻는 화면이 뜸 | 계산 도구와 파일 읽기는 묻지 않고 실행되게 해 두었습니다(`.claude/settings.json`). 그 밖의 일을 실행해도 되는지 묻는 화면이 나오면 내용을 읽어 보고, 잘 모르겠으면 Esc 로 거절한 뒤 질문을 다시 넣습니다. |
