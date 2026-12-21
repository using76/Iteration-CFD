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
| `module.py` | 논문(ILASS · PSEP) 프리셋의 각형 셀 모듈. 0-D 와 3-D(`ofgpu-cht`) 엔진, 임계 보관 온도 이분법. 아래 절 참고 |
| `cpu3d.py` | 3-D 의 CPU 엔진(numpy/scipy). `ofgpu-cht` 와 같은 명령 줄 · 같은 케이스 · 같은 출력으로, 같은 이산 문제를 직접 풀이(LU)로 풉니다. NVIDIA GPU 가 없는 PC 에서 3-D 를 풀 때 씁니다. 아래 "3-D 를 CPU 로" 참고 |
| `presets/` | `module.py` 의 프리셋 JSON. 값마다 출처(`source`) |
| `VALIDATION.md` | `module.py` 로 두 논문의 수치를 다시 푼 결과(논문 · 우리 · 차이) |
| `battery_mcp.py` | 위 단계를 도구 아홉 개로 내놓는 MCP 서버(stdio): `run_stack`, `find_critical_temperature`, `verify_solver`, `create_pack`, `set_pack_conditions`, `run_pack`, `get_pack_results`, `run_module`, `find_module_threshold` |
| `check.py` | 환경 시험. `python check.py stack` (0-D) · `python check.py solver [--device auto\|gpu\|cpu]` (3-D 로 같은 적층 문제를 풀어 0-D 와 견주고, 쓴 장치를 출력) · `python check.py cpu3d` (같은 문제를 CPU 엔진과 GPU 솔버로 풀어 셀별 도달 시각을 견준다. GPU 가 없으면 CPU 쪽만) |
| `practice/` | 실습 폴더 틀: `CLAUDE.md`(AI 규칙) · `.mcp.json` · `.claude/settings.json` · `프롬프트_모음.md` · `설치확인.ps1` · `README.md` |

Blender 로 팩의 온도를 그리는 `render_pack.py` 는 이 저장소에 넣지 않았습니다(Blender 의 `bpy` 를 씁니다). 실습에는 필요 없는 선택 도구로, 저장소 밖에 둡니다.

## 준비

- Python 3.10 이상: `pip install numpy matplotlib pillow mcp`
- scipy (3-D 를 CPU 로 풀 때만): `pip install scipy`
- 3-D 부분(`pack3d.py`, `verify_solver`, 2부 도구, `module.py --engine 3d`)은 NVIDIA GPU 가 있으면 `ofgpu-cht` 로, 없으면 CPU 엔진
  `cpu3d.py` 로 풉니다(아래 "3-D 를 CPU 로"). 0-D 부분은 GPU 없이 됩니다.
- 솔버 빌드 (GPU 로 풀 때, 저장소 루트에서):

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

## 3-D 를 CPU 로 (`cpu3d.py`, `device`)

NVIDIA GPU 가 없는 PC 에서도 3-D 가 됩니다. `cpu3d.py` 는 `ofgpu-cht` 와 같은 케이스 폴더(`*.cht.jsonc` + `mesh/`)를 읽어 같은 이산
문제를 풉니다: 같은 복셀 격자, 같은 면 컨덕턴스(S46.4), 같은 접촉 저항 결합(S47.4), 같은 방열 조건(S98.1), 음해 오일러 한 걸음,
같은 반응 적분과 순서(§163.7 · §163.11 · §163.12). 선형 계는 걸음마다 PCG 대신 한 번 분해한 LU 로 풉니다(f64). 결과 파일
(`history.csv` · 스냅숏 · `-csv`)의 이름 · 열 · 단위가 같아서, 판정 · 그림 · 임계 온도 · MCP 의 글은 바뀌지 않습니다. 이 엔진이 풀지 않는
항목(유체 영역, 곡선 물성, 열원, 복사, 응력, 축에 나란하지 않은 격자 등)이 케이스에 있으면 이름을 대고 거절합니다.

어느 장치로 풀지는 `device` 로 정합니다: `auto`(기본 — `ofgpu-cht` 실행 파일이 있고 `nvidia-smi` 가 GPU 를 보이면 GPU, 아니면 CPU) ·
`gpu`(GPU 가 없으면 이름을 대고 거절) · `cpu`. GPU 가 있는 PC 에서 `auto` 는 예전과 똑같이 돕니다. 3-D 결과 JSON 에는 쓴 장치가
`"device"` 로 남습니다(GPU 이름 또는 `"cpu (numpy/scipy)"`).

```
python tools/battery/module.py --workdir work --preset ilass_nmc --T0 -30 --engine 3d --device cpu
python tools/battery/check.py solver --device cpu
python tools/battery/check.py cpu3d          # CPU 엔진과 GPU 솔버의 셀별 도달 시각 비교 (GPU 가 없으면 CPU 쪽만)
python tools/battery/cpu3d.py <case.cht.jsonc> -history out.csv   # ofgpu-cht 와 같은 명령 줄
```

MCP 도구 `verify_solver` · `run_pack` · `run_module` · `find_module_threshold` 는 `device` 매개변수를 받습니다(기본 `auto`).

걸리는 시간(이 PC: 4 스레드 CPU, RTX 5070 Ti 와 비교; `VALIDATION.md` 의 "CPU 3-D engine (BAT-03)"): 1부 검증(`check.py solver`) 약 2 초(GPU 4 초),
3부 모듈 한 번 5 ~ 20 초(전파) · 약 2 ~ 2.5 분(차단 — 15,000 s 를 끝까지 푼다), 3부 3-D 임계 온도 이분법 약 10 분(GPU 약 9 분),
2부 팩(5만 4천 칸, 600 s) 약 30 초(GPU 약 16 초). CPU 가 느린 PC 에서는 그만큼 더 걸립니다.

## 논문 프리셋의 각형 모듈 (`module.py`)

두 논문의 각형 셀 모듈을 프리셋으로 다시 풉니다. 0-D(셀 하나 = 온도 하나, 수 초)와 3-D(`ofgpu-cht`, 분 단위) 두 엔진이 같은 입력을 받습니다.

- ILASS: 오혜정 · 김지태 · 신동환 · 이현석 · 전영주 · 강철 · 문주현, 「동결 및 상온 보관 조건에서 사용후 리튬이온 배터리 모듈의 열폭주 전파 임계온도」(ILASS-Korea 원고)
- PSEP: H. Oh, J.T. Kim, D.H. Shin, J.H. Moon, *Process Saf. Environ. Prot.* (2026) 110043, doi 10.1016/j.psep.2026.110043 (uncorrected proof)

```
python tools/battery/module.py --list-presets
python tools/battery/module.py --workdir work --preset ilass_nmc --T0 25                      # 0-D 한 번
python tools/battery/module.py --workdir work --preset ilass_nmc --T0 25 --engine 3d          # 같은 조건을 3-D 로
python tools/battery/module.py --workdir work --preset psep_A1 --threshold -120 20 --tol 0.1  # 임계 보관 온도 이분법
```

옵션: `--T0` 보관 온도 °C · `--G-star` 셀 사이 컨덕턴스 배수 · `--h-dis` 방열 W/m²K · `--soc0` · `--n-cells` · `--window` s ·
`--judge` 판정 온도 °C (기본 200) · `--trigger-cell` · `--trigger-T` °C · `--trigger-rise` K · `--engine 0d|3d` ·
`--kinetics regionMean|cell` · `--cell-size` mm · `--dt` s. 결과는 `<workdir>/cases/<case>/` 에 `summary.json`(판정 · 셀별 200 °C
도달 시각 · 셀별 최고 온도 · 완료 시각 · 걸린 시간 · 엔진 · 프리셋) · `history.csv` · `temperature.png`, 이분법은 `threshold.json`
(계산마다 한 줄) 입니다. MCP 도구는 `run_module`, `find_module_threshold` 입니다.

프리셋(`presets/*.json`, 값마다 `source` 에 출처): `ilass_nmc` · `ilass_lfp` (ILASS 의 1-노드 '레거시' 모델, 6셀, 15,000 s) ·
`psep_legacy` (같은 모델, PSEP Table 2 주 (a) 의 20셀 · 60,000 s) · `psep_I1` · `psep_A1` (PSEP 의 단락 문 + SOC 제한, 4셀 · 40,000 s;
A1 은 ARC 와 맞는 전해질 A_ele = 2.98e9) · `bugryniec2026_nmc` · `bugryniec2026_lfp` (원 논문 값; 그 논문의 본문은 이 저장소에 없어
몇 값은 "OUR READING" 으로 표시). 프리셋은 반응열을 늘리지 않습니다(H_ne = 2.149e6, 2부 팩의 1.085 배는 쓰지 않음).

3-D 모델: 셀마다 영역 하나, 열전도율은 이방성 [λx, 30, 30] W/mK, 셀 사이 면은 §47 접촉 저항 `Rc`, 셀 위에 부스바 다리 영역,
노출면은 방열 `externalConvection`. 셀 사이 컨덕턴스는 2-셀 정상 계산으로 G* × G_inter,0 에 맞추고(`summary.json` 의
`calibration`, 목표와의 차이 2 % 안) 결과를 `cases/<case>/_calib/` 에 남겨 다시 씁니다. λx 가 정해져 있어 몸체 경로는 G* ≤ 1 정도까지만
만들 수 있고, 그보다 크면 3-D 는 이름을 대고 거절합니다.

한계(정직하게): 가스 분출 · 화염 · 복사 열전달이 없습니다. 반응 상수는 상온 ARC 시험으로 맞춘 값이고, 영하 보관에서 검증되지
않았습니다. PSEP 가 보인 대로 임계 온도는 모델의 형태(단락 문 · SOC 제한 · 전해질 상수)에 따라 수십 K 달라집니다 — 같은 상온
보정으로 −88.8 °C(I-1)와 −59.1 °C(A-1)가 나옵니다. 관통 셀은 논문대로 보관 온도와 상관없이 179 °C(LFP 112 °C)에서 시작합니다.
3-D 엔진은 1-노드용으로 맞춘 λx · h_int 를 그대로 쓰므로 실험에 맞춰진 모델이 아닙니다: 같은 정상 컨덕턴스에서 임계 온도가 0-D 보다
약 50 K 낮게 나옵니다(ILASS NMC G* = 1 에서 −112 °C 대 −64 °C). 논문의 임계 온도는 0-D 값이고, 3-D 값은 모델 형태의 영향을 보이는
예로만 씁니다. 논문 값과의 비교는 `VALIDATION.md` 에 있습니다.

케이스 파일에서 쓰는 네 가지(교육 자료 4장):

- 단락 문과 SOC 제한: thermalRunaway 반응 항목의 `"shortCircuitGate": {"temperature": 403.15, "width": 2.0}` (K, K) 과
  `"socLimiter": 1e-3` (S0, 단위 없음). 둘 다 없으면 예전과 비트 단위로 같습니다(SPEC-LIT §163.12).
- 이방성 열전도율: 영역의 `"material": {"kappa": [kx, ky, kz]}` (격자 축 순서, W/mK; 숫자 하나면 등방).
- 계면 접촉 저항: `"interfaces": [{..., "Rc": 0.001}]`, 단위 m²·K/W (없으면 완전 접촉, §47).
- `-history` 의 `T_mean` 은 영역의 부피 가중 평균(Σ T·V / Σ V)입니다. 밀도가 하나인 영역에서는 질량 가중 평균과 같습니다.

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
and for the 3-D part either an NVIDIA GPU with `cd rust && cargo build --release --bin ofgpu-cht`, or `pip install scipy` for the
CPU engine `cpu3d.py`, which reads the same case directory, solves the same discrete problem (direct LU, f64) and writes the same
files; a `device` setting (`auto` default, `gpu`, `cpu`; `module.py --device`, `check.py solver --device`, and a `device` parameter
on the MCP tools `verify_solver`, `run_pack`, `run_module`, `find_module_threshold`) picks it, and `auto` falls back to the CPU when
no GPU is found. The reaction model is Bugryniec & Brown,
J. Energy Storage 143 (2026) 119679; a few defaults (heat scale 1.085, radial conductivity 4 W/mK, h 17.70 W/m2K, contact 0.247 W/K)
are course choices. Nothing here is validated against experiment; the results are model results. `module.py` re-solves the prismatic
modules of two papers (ILASS-Korea manuscript; Oh et al., PSEP (2026) 110043) from `presets/*.json` (every number with its source) with
a 0-D or a 3-D (`ofgpu-cht`) engine and bisects the critical store temperature; `VALIDATION.md` sets its numbers against the papers'.
Limits: no venting, flame or radiation; kinetics calibrated at room temperature; the threshold depends on the model form (PSEP);
the 3-D engine carries the one-node λx and h_int uncalibrated and puts T_cr about 50 K colder than 0-D (VALIDATION.md).
