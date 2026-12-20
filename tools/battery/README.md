# tools/battery — 리튬이온 배터리 열폭주 전파 실습 도구

`ofgpu-cht` 의 열폭주 반응 발열원(SPEC-LIT §163)을 쓰는 교육 · 실습용 파이썬 도구입니다.
못 관통(내부 단락)으로 열폭주한 셀 하나에서 이웃 셀로 열폭주가 번지는지, 배터리를 얼리면 멈추는지를 계산합니다.
Claude Code 같은 AI 도구에 MCP 서버로 연결해 말로 조건을 주고 계산할 수 있습니다.

결과는 모델 계산값입니다. 반응식과 상수는 Bugryniec & Brown, *J. Energy Storage* 143 (2026) 119679
(DOI 10.1016/j.est.2025.119679) 의 것이고, 아래의 기본 조건 몇 개는 이 교육 과정에서 고른 값입니다.
어느 것도 실험으로 검증한 값이 아니며, 실제 배터리의 안전 기준으로 쓰려면 실험 검증이 따로 필요합니다.

## 파일

| 파일 | 하는 일 |
|---|---|
| `tr0d.py` | 0-D(집중정수) 모델. 각형 셀 n 개를 겹친 모듈에서 셀 하나 = 온도 하나 + 반응 진행 변수 6개. GPU 가 필요 없습니다. `ofgpu-cht` 의 반응 열원과 같은 식 · 같은 적분 순서입니다. |
| `pack3d.py` | 3-D 18650 원통 셀 팩. 복셀 격자(셀마다 영역 하나)와 `ofgpu-cht` 케이스 파일을 쓰고, 솔버를 돌리고, 셀별 도달 시각을 정리합니다. 0-D 모델과 같은 적층 문제를 솔버용 케이스로 쓰는 `write_stack_case` 도 있습니다. |
| `tr_pipeline.py` | 실습의 계산 단계(적층 계산 · 차단 온도 탐색 · 솔버 검증 · 팩 만들기 · 조건 · 실행 · 결과 그림). `python tr_pipeline.py <단계> <작업 폴더> <json 인자> <결과 json>` |
| `battery_mcp.py` | 위 단계를 도구 일곱 개로 내놓는 MCP 서버(stdio): `run_stack`, `find_critical_temperature`, `verify_solver`, `create_pack`, `set_pack_conditions`, `run_pack`, `get_pack_results` |
| `check.py` | 환경 시험. `python check.py stack` (0-D) · `python check.py solver` (솔버로 같은 적층 문제를 풀어 0-D 와 견준다) |
| `practice/` | 실습 폴더 틀: `CLAUDE.md`(AI 규칙) · `.mcp.json` · `.claude/settings.json` · `프롬프트_모음.md` · `설치확인.ps1` · `README.md` |

Blender 로 팩의 온도를 그리는 `render_pack.py` 는 이 저장소에 넣지 않았습니다(Blender 의 `bpy` 를 씁니다). 실습에는 필요 없는 선택 도구로, 저장소 밖에 둡니다.

## 준비

- Python 3.10 이상: `pip install numpy matplotlib pillow mcp`
- 3-D 부분(`pack3d.py`, `verify_solver`, 2부 도구)은 NVIDIA GPU 와 CUDA 가 필요합니다. 0-D 부분은 GPU 없이 됩니다.
- 솔버 빌드 (저장소 루트에서):

```
cd rust && cargo build --release --bin ofgpu-cht
```

`pack3d.py` 는 실행 파일을 이 차례로 찾습니다: 환경 변수 `OFGPU_BIN_DIR` 의 폴더 → `tools/battery/bin/<sm120|sm86>`, `tools/battery/bin`
(실습 폴더에 실행 파일을 넣어 둔 경우) → `rust/target/release/ofgpu-cht(.exe)`. Windows 와 Linux 모두 됩니다.
`bin/` 의 실행 파일은 저장소에 올리지 않습니다.

## 실행

0-D 적층 모듈 (NMC, +25 °C 와 -60 °C, 셀 6개):

```
python tools/battery/tr0d.py NMC 25,-60
```

같은 적층 문제를 `ofgpu-cht` 로 풀어 0-D 와 견주기:

```
python tools/battery/check.py solver
```

3-D 18650 팩 (작업 폴더, 배열, 화학계, 초기 온도 °C, 해석 시간 s, [격자 크기 mm]):

```
python tools/battery/pack3d.py work aligned NMC 20 600 1.9
```

`work/aligned_h1.9/` 에 격자 · 케이스(`*.cht.jsonc`) · `history.csv` · `summary.json` 이 생깁니다. 격자를 키우면(예: 4.0) 빨라집니다.

## MCP 서버 (Claude Code)

`practice/` 폴더에서 `claude` 를 실행하면 `practice/.mcp.json` 이 이 폴더의 `battery_mcp.py` 를 띄웁니다:

```json
{
  "mcpServers": {
    "iterations-battery": {
      "command": "python",
      "args": ["../battery_mcp.py"],
      "env": { "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "MCP_TOOL_TIMEOUT": "1800000" }
    }
  }
}
```

다른 폴더에서 쓰려면 `args` 를 `tools/battery/battery_mcp.py` 의 전체 경로로 바꿉니다. 계산 결과는 `claude` 를 실행한 폴더
(또는 환경 변수 `BATTERY_WORKSPACE`) 의 `cases/<case 이름>/` 에 생깁니다. 실습 순서는 `practice/README.md` 에 있습니다.

## English

`tools/battery` holds the course tools for the lithium-ion thermal-runaway heat source of `ofgpu-cht` (SPEC-LIT §163): a 0-D lumped
stack model (`tr0d.py`, the solver's own reaction equations and sub-step order, no GPU), a 3-D 18650 pack generator and runner for
`ofgpu-cht` (`pack3d.py`), the course pipeline (`tr_pipeline.py`) and an MCP server (`battery_mcp.py`) that exposes it to an AI assistant
such as Claude Code; `practice/` is the student folder template. Requirements: Python 3.10+, `pip install numpy matplotlib pillow mcp`,
an NVIDIA GPU for the 3-D part, and `cd rust && cargo build --release --bin ofgpu-cht`. The reaction model is Bugryniec & Brown,
J. Energy Storage 143 (2026) 119679; a few defaults (heat scale 1.085, radial conductivity 4 W/mK, h 17.70 W/m2K, contact 0.247 W/K)
are course choices. Nothing here is validated against experiment; the results are model results.
