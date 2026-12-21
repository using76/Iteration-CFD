#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
# Source-available, not Open Source. See LICENSE at the repository root.
# No GPL-licensed source was consulted.
"""동결 사용후 배터리의 열폭주 전파를 대화로 계산하는 MCP 서버 (Iterations CFD · ofgpu-cht).

실행: python battery_mcp.py   (stdio). 작업 폴더는 환경 변수 BATTERY_WORKSPACE, 없으면 현재 폴더.
도구 호출 시각은 <작업 폴더>/cases/_mcp_calls.jsonl 에 남는다.
"""
import asyncio, json, os, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    from mcp.server.mcpserver import MCPServer, Context
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:                                           # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer, Context
    from mcp.server.fastmcp.exceptions import ToolError

WS = os.environ.get("BATTERY_WORKSPACE") or os.getcwd()
PIPE_PY = os.path.join(HERE, "tr_pipeline.py")
LAYOUT_KO = {"aligned": "사각 정렬", "staggered": "육방 엇갈림"}
KIN_KO = {"regionMean": "셀 평균 온도로 반응", "cell": "격자 칸마다 반응"}

mcp = MCPServer("iterations-battery", instructions=(
    "리튬이온 배터리의 못 관통(내부 단락) 열폭주가 이웃 셀로 번지는지, 얼리면 멈추는지를 계산한다. "
    "1부(0-D, 수 초): 각형 셀을 겹친 모듈 — run_stack, find_critical_temperature. "
    "2부(3-D, Iterations CFD GPU 솔버 — GPU 가 없는 PC 에서는 같은 문제를 CPU 엔진이 푼다, device 매개변수): "
    "18650 원통 셀 팩 — create_pack → set_pack_conditions → run_pack → get_pack_results. "
    "verify_solver 는 1부와 같은 문제를 3-D 솔버로 풀어 두 계산이 같은지 확인한다. "
    "조건(배열 · 화학계 · 온도)이 다르면 case 이름을 다르게 준다. 2부의 네 도구는 같은 case 이름을 쓴다. "
    "3부(논문 프리셋의 각형 모듈, 0-D 또는 3-D): run_module, find_module_threshold — 프리셋은 ilass_nmc, ilass_lfp, "
    "psep_legacy, psep_I1, psep_A1, bugryniec2026_nmc, bugryniec2026_lfp."))


def log(tool, phase, **kw):
    os.makedirs(os.path.join(WS, "cases"), exist_ok=True)
    with open(os.path.join(WS, "cases", "_mcp_calls.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(t=time.time(), tool=tool, phase=phase, **kw), ensure_ascii=False) + "\n")


async def step(fn, case, **kw):
    """한 단계를 따로 띄운 파이썬에서 돌린다(표준 출력이 MCP 통신과 섞이지 않게)."""
    fd, outp = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    args = dict(name=case, **{k: v for k, v in kw.items() if v is not None})
    proc = await asyncio.create_subprocess_exec(sys.executable, PIPE_PY, fn, WS, json.dumps(args), outp,
                                                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    await proc.wait()
    try:
        res = json.load(open(outp, encoding="utf-8"))
    except Exception:
        res = dict(error=f"{fn} 단계가 결과 없이 끝났습니다 (exit {proc.returncode}).")
    finally:
        try:
            os.remove(outp)
        except OSError:
            pass
    if "error" in res:
        raise ToolError(res["error"])
    return res["ok"]


async def run(tool, fn, case, **kw):
    log(tool, "start", case=case, args={k: v for k, v in kw.items() if v is not None})
    try:
        r = await step(fn, case, **kw)
    except ToolError as e:
        log(tool, "error", case=case, error=str(e))
        raise
    log(tool, "end", case=case)
    return r


def sec(v):
    return "—" if v is None else f"{v:,.0f} s"


# ------------------------------------------------------------------ 1부
@mcp.tool(structured_output=False)
async def run_stack(case: str, chemistry: str = "NMC", ambient_c: float = 25.0, n_cells: int = 6) -> str:
    """[1부 · 0-D] 각형 셀을 겹친 모듈에서 1번 셀을 못으로 찔렀을 때 열폭주가 끝 셀까지 번지는지 계산한다.

    셀 하나를 온도 하나로 보는 집중정수 모델이다(셀 0.72 kg, 148 × 91.3 × 26.5 mm). 셀 안에서는 네 가지 분해 반응과
    내부 단락 발열을 계산하고, 셀 사이는 열저항 하나, 주변으로는 방열 계수로 열이 나간다.
      chemistry  "NMC" (25 Ah) 또는 "LFP" (16.25 Ah)
      ambient_c  주변 온도이자 셀의 처음 온도 [°C]. 얼린 배터리는 음수 (예: -60)
      n_cells    겹친 셀 수 (기본 6)
    '도달'은 셀 온도가 200 °C 를 넘는 것. 그림: cases/<case>/stack_temperature.png
    """
    r = await run("run_stack", "run_stack", case, chemistry=chemistry, ambient_c=ambient_c, n_cells=n_cells)
    n = r["n_cells"]
    times = " · ".join(f"{i + 1}번 {sec(t)}" for i, t in enumerate(r["t_reach_s"]) if i > 0)
    if r["t_complete_s"]:
        head = (f"전파됨: 끝 셀({n}번)까지 {r['t_complete_s']:,.0f} s · 셀 사이 평균 간격 {r['interval_s']:,.0f} s")
    else:
        head = (f"전파 차단: {n} 셀 가운데 {r['reached']} 셀만 열폭주 · 이웃 셀 최고 {r['peak_others_C']:.0f} °C")
    return (f"0-D 계산 완료: {case} · {r['chemistry']} {n}셀 적층 · 주변 {r['ambient_c']:+.1f} °C ({r['seconds']:.1f} 초)\n"
            f"  {head}\n"
            f"  셀별 도달 시각(200 °C): {times}\n"
            f"  최고 온도: 못 관통 셀 {r['peak_nail_C']:.0f} °C · 나머지 셀 최고 {r['peak_others_C']:.0f} °C\n"
            f"  못 관통 셀의 시작 온도 {r['trigger_C']:.0f} °C · 방열 계수 {r['h_dis']:.2f} W/m²K · 셀 사이 {r['G_inter']:.4f} W/K\n"
            f"  그림 {r['figure']}")


@mcp.tool(structured_output=False)
async def find_critical_temperature(case: str, chemistry: str = "NMC", n_cells: int = 6) -> str:
    """[1부 · 0-D] 얼마나 얼려야 열폭주 전파가 멈추는지 찾는다(주변 온도를 0.5 °C 눈금으로 좁혀 간다).

    run_stack 과 같은 모델을 온도를 바꿔 가며 여러 번 돌린다. 그림: cases/<case>/critical.png
    """
    r = await run("find_critical_temperature", "find_critical", case, chemistry=chemistry, n_cells=n_cells)
    rows = "\n".join(f"    {t['ambient_c']:+7.1f} °C   " + (f"전파 {t['t_complete_s']:>8,.0f} s" if t["t_complete_s"]
                     else f"차단 (이웃 셀 최고 {t['peak_neighbour_C']:.0f} °C)") for t in r["trials"])
    return (f"차단 온도 탐색 완료: {case} · {r['chemistry']} {r['n_cells']}셀 적층 ({r['seconds']:.1f} 초 · 계산 {len(r['trials'])}회)\n"
            f"  {r['T_propagates_C']:+.1f} °C 까지는 끝 셀까지 전파 · {r['T_blocked_C']:+.1f} °C 부터 차단\n"
            f"  → 차단 경계 약 {r['T_critical_C']:+.2f} °C\n"
            f"  계산한 온도\n{rows}\n"
            f"  그림 {r['figure']}")


@mcp.tool(structured_output=False)
async def verify_solver(case: str, chemistry: str = "NMC", ambient_c: float = 25.0, n_cells: int = 6,
                        device: str = "auto") -> str:
    """[검증] run_stack 과 같은 적층 문제를 3-D 솔버(Iterations CFD · ofgpu-cht)로 풀어 0-D 계산과 견준다.

    셀 하나를 격자 한 칸짜리 영역으로 놓아 3-D 솔버가 0-D 모델과 같은 문제를 풀게 한다. 두 계산의 셀별 도달 시각이
    같으면 솔버의 반응 · 접촉 저항 · 방열 계산이 맞게 들어간 것이다. 그림: cases/<case>/verify.png
      device  "auto"(기본: GPU 가 있으면 GPU, 없으면 CPU) · "gpu" · "cpu" (CPU 엔진 cpu3d.py, numpy/scipy)
    """
    r = await run("verify_solver", "verify_solver", case, chemistry=chemistry, ambient_c=ambient_c, n_cells=n_cells,
                  device=device)
    rows = "\n".join(f"    {i + 1}번 셀   0-D {sec(a):>9}   3-D 솔버 {sec(b):>9}"
                     for i, (a, b) in enumerate(zip(r["t_reach_0d_s"], r["t_reach_cfd_s"])))
    if r["same_cells"] and r["max_diff_s"] is not None:
        verdict = f"셀별 도달 시각 차이 최대 {r['max_diff_s']:.1f} s (시간 간격 {r['dt']} s)"
    elif r["same_cells"]:
        verdict = "두 계산 모두 못 관통 셀 말고는 도달하지 않음"
    else:
        verdict = "두 계산에서 열폭주한 셀이 다릅니다 — 조건을 확인하세요"
    return (f"검증 완료: {case} · {r['chemistry']} {r['n_cells']}셀 적층 · 주변 {r['ambient_c']:+.1f} °C "
            f"(솔버 {r['seconds']:.0f} 초 · {r.get('device') or r['gpu']})\n"
            f"  끝 셀 도달: 0-D {sec(r['t_complete_0d_s'])} · 3-D 솔버 {sec(r['t_complete_cfd_s'])}\n"
            f"  {verdict}\n{rows}\n"
            f"  그림 {r['figure']}")


# ------------------------------------------------------------------ 2부
@mcp.tool(structured_output=False)
async def create_pack(case: str, layout: str = "정렬", rows: int = 2, cols: int = 10, cell_size_mm: float = 1.9) -> str:
    """[2부 · 3-D ①] 18650 원통 셀(지름 18 · 길이 65 mm · 45 g) 팩의 형상과 격자를 만든다.

      layout        "정렬" = 사각 정렬(윗줄이 아랫줄 바로 위) · "엇갈림" = 육방 엇갈림(윗줄이 반 칸 밀림)
      rows, cols    줄 수 · 한 줄의 셀 수 (기본 2 × 10 = 20 셀). 피치 19 mm
      cell_size_mm  격자 한 칸의 크기 (기본 1.9 mm → 약 5만 4천 칸)
    셀 번호는 아랫줄 왼쪽부터 1, 2, …, 윗줄은 cols+1 부터. 그림: cases/<case>/pack_layout.png
    """
    r = await run("create_pack", "create_pack", case, layout=layout, rows=rows, cols=cols, cell_size_mm=cell_size_mm)
    cc = r["contacts_per_cell"]; a = r["exposed_area_cm2"]; m = r["mesh_cells_per_battery_cell"]
    return (f"형상 · 격자 완료: {case} · 18650 {r['rows']}×{r['cols']} = {r['n_battery_cells']} 셀 · {LAYOUT_KO[r['layout']]} ({r['seconds']:.1f} 초)\n"
            f"  격자 {r['mesh_cells']:,} 칸 (한 칸 {r['cell_size_mm']:g} mm · 셀 하나에 {m[0]:,}~{m[1]:,} 칸)\n"
            f"  셀끼리 맞닿은 곳 {r['n_contacts']} 곳 · 셀 하나의 접촉 수 {min(cc)}~{max(cc)} 개\n"
            f"  셀 하나의 바깥 면적 {a[0]:.1f}~{a[1]:.1f} cm²\n"
            f"  그림 {r['figure']}")


@mcp.tool(structured_output=False)
async def set_pack_conditions(case: str, chemistry: str = "NMC", ambient_c: float = 20.0, end_time_s: float | None = None,
                              nail_cell: int = 1, radial_conductivity: float | None = None,
                              reaction_mode: str = "셀평균") -> str:
    """[2부 · 3-D ②] 팩의 해석 조건을 넣는다.

      chemistry            "NMC" 또는 "LFP"
      ambient_c            주변 온도이자 팩의 처음 온도 [°C]
      end_time_s           해석할 시간 [s]. 비우면 온도에 맞춰 정한다(+20 °C 600 s … -100 °C 2,800 s)
      nail_cell            못으로 찌르는 셀 번호 (기본 1 = 모서리 셀)
      radial_conductivity  셀의 지름 방향 열전도율 [W/mK]. 비우면 기본값 4 (길이 방향은 30)
      reaction_mode        "셀평균" = 셀 하나가 제 평균 온도로 반응(기본) · "격자칸" = 격자 칸마다 제 온도로 반응
    고정값: 방열 계수 17.70 W/m²K · 접촉 하나 0.247 W/K · 시간 간격 0.5 s · 판정 = 셀 평균 200 °C
    """
    r = await run("set_pack_conditions", "set_pack_conditions", case, chemistry=chemistry, ambient_c=ambient_c,
                  end_time_s=end_time_s, nail_cell=nail_cell, radial_conductivity=radial_conductivity, reaction_mode=reaction_mode)
    k = r["kappa"]
    return (f"조건 완료: {case} · {r['chemistry']} · 주변 {r['ambient_c']:+.1f} °C · {LAYOUT_KO[r['layout']]}\n"
            f"  못 관통 셀 {r['nail_cell']}번 — 시작 온도 {r['trigger_C']:.0f} °C (나머지 셀은 {r['ambient_c']:+.1f} °C)\n"
            f"  해석 시간 {r['end_time_s']:,.0f} s · 시간 간격 {r['dt']} s · {r['steps']:,} 걸음\n"
            f"  열전도율 지름 {k[0]:g} · 길이 {k[2]:g} W/mK · 방열 {r['h_dis']:.2f} W/m²K · 접촉 {r['g_contact']:.3f} W/K\n"
            f"  반응: {KIN_KO[r['kinetics']]} · 판정 {r['judge_C']:.0f} °C")


@mcp.tool(structured_output=False)
async def run_pack(case: str, ctx: Context, device: str = "auto") -> str:
    """[2부 · 3-D ③] 팩의 열전도와 열폭주 반응을 시간에 따라 푼다(Iterations CFD · ofgpu-cht). GPU 에서 10초 ~ 1분 걸린다.

      device  "auto"(기본: NVIDIA GPU 가 있으면 GPU, 없으면 CPU) · "gpu" · "cpu" (CPU 엔진 cpu3d.py, numpy/scipy —
              같은 문제를 같은 격자 · 같은 식으로 푼다. 기본 팩에서 GPU 의 약 두 배 시간)
    """
    log("run_pack", "start", case=case, args=dict(device=device))
    try:
        c = await step("pack_command", case, device=device)
        t0 = time.time()
        with open(c["log"], "w", encoding="utf-8") as fh:
            proc = await asyncio.create_subprocess_exec(*c["cmd"], cwd=c["cwd"], stdout=fh, stderr=asyncio.subprocess.STDOUT)
            pos, hot, t_now = 0, set(), 0.0
            while True:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
                    break
                except asyncio.TimeoutError:
                    pass
                try:
                    with open(c["history"], encoding="utf-8") as hf:
                        hf.seek(pos)
                        chunk = hf.read()
                        cut = chunk.rfind("\n")
                        if cut >= 0:
                            pos += len(chunk[:cut + 1].encode("utf-8"))
                            for line in chunk[:cut].splitlines():
                                p = line.split(",")
                                if len(p) > 4 and p[0].isdigit():
                                    t_now = float(p[1])
                                    if float(p[4]) >= 473.15:
                                        hot.add(p[2])
                    await ctx.report_progress(t_now, c["end_time_s"],
                                              f"{t_now:,.0f}/{c['end_time_s']:,.0f} s · 열폭주 {len(hot)}/{c['n']} 셀")
                except Exception:
                    pass
        r = await step("finish_pack", case, seconds=time.time() - t0, gpu=c["gpu"], returncode=proc.returncode,
                       device=c.get("device"))
    except ToolError as e:
        log("run_pack", "error", case=case, error=str(e))
        raise
    except Exception as e:
        log("run_pack", "error", case=case, error=str(e))
        raise ToolError(str(e))
    log("run_pack", "end", case=case)
    tail = (f"전체 전파 {r['t_complete_s']:,.0f} s" if r["t_complete_s"] else f"전파 차단 — 열폭주 {r['reached']}/{r['n_cells']} 셀")
    return (f"해석 완료: {case} · {r['steps']:,} 걸음({r['t_sim_s']:,.0f} s) · 격자 {r['mesh_cells']:,} 칸 · "
            f"{r['seconds']:.0f} 초 · {r.get('device') or r['gpu']}\n"
            f"  {tail} · 반응으로 나온 열 {r['energy_released_kJ']:,.0f} kJ")


@mcp.tool(structured_output=False)
async def get_pack_results(case: str) -> str:
    """[2부 · 3-D ④] 해석 결과에서 셀마다 열폭주에 도달한 시각, 전파 순서, 최고 온도를 뽑고 그림을 쓴다.

    그림: pack_history.png(셀 평균 온도) · pack_front.png(도달 시각 지도) · pack_topview.png · .gif(위에서 본 온도)
    """
    r = await run("get_pack_results", "get_pack_results", case)
    n = r["n_cells"]; tr = r["t_reach_s"]; cols = r["cols"]
    cell = lambda i: f"{i + 1:>2}번 {('—' if tr[i] is None else format(tr[i], ',.0f')):>5}"
    table = "\n".join(f"    {j + 1}째 줄  " + "  ".join(cell(i) for i in range(j * cols, (j + 1) * cols)) for j in range(r["rows"]))
    if r["t_complete_s"]:
        head = (f"전체 전파: {n} 셀 모두 열폭주 · 완료 {r['t_complete_s']:,.0f} s (한 칸 전진에 평균 {r['seconds_per_column']:.0f} s)")
    else:
        rise = f" · 이웃 셀 최고 승온 {r['neighbour_rise_K']:.0f} K" if r.get("neighbour_rise_K") is not None else ""
        head = f"전파 차단: {n} 셀 가운데 {r['reached']} 셀만 열폭주{rise}"
    figs = "\n".join(f"    {f}" for f in r["figures"])
    return (f"결과: {case} · {LAYOUT_KO[r['layout']]} · {r['chemistry']} · 주변 {r['ambient_c']:+.1f} °C\n"
            f"  {head}\n"
            f"  셀별 도달 시각 [s] (셀 평균 200 °C · 1째 줄이 아랫줄)\n{table}\n"
            f"  셀 평균 최고 온도: 못 관통 셀 {r['peak_nail_C']:.0f} °C · 나머지 셀 최고 {r['peak_others_C']:.0f} °C "
            f"(격자 칸 최고 {r['peak_local_C']:.0f} °C)\n"
            f"  그림\n{figs}")


# ------------------------------------------------------------------ 3부: 논문 프리셋의 각형 모듈
MODULE_DOC = """
      preset          ilass_nmc · ilass_lfp (ILASS = PSEP '레거시') · psep_legacy (20셀 · 60,000 s) · psep_I1 · psep_A1
                      (PSEP, 단락 문 · SOC 제한 켬) · bugryniec2026_nmc · bugryniec2026_lfp (원 논문 값). 수치마다 출처는
                      tools/battery/presets/<preset>.json 의 "source"
      T0_c            보관(초기 · 주위) 온도 [°C]
      G_star          셀 사이 컨덕턴스 배수 G* (몸체 · 부스바 두 경로 모두). 1 = 밀착
      h_dis           방열 계수 [W/m²K] (비우면 프리셋 값, 17.70)
      soc0            보관 SOC (0~1) · n_cells 셀 수 · window_s 판정 시간 [s] · judge_c 판정 온도 [°C] (기본 200)
      trigger_cell    관통 셀 번호 (기본 1) · trigger_c 관통 셀 시작 온도 [°C] (기본 프리셋 179 / 112)
      trigger_rise_k  관통 셀을 T0 + 이 값 [K] 에서 시작 (PSEP 3.7 의 민감도)
      engine          "0d" (셀 하나 = 온도 하나, 수 초) 또는 "3d" (Iterations CFD · ofgpu-cht, 분 단위)
      device          3d 를 풀 장치: "auto"(기본 — GPU 가 있으면 GPU, 없으면 CPU) · "gpu" · "cpu" (cpu3d.py, numpy/scipy)
      kinetics        3d 에서 "regionMean" (셀 평균 온도로 반응 = 1-노드) 또는 "cell" (격자 칸마다 반응)
      cell_size_mm    3d 격자 칸 크기 (기본 6 mm) · dt 시간 간격 [s] (기본 0.5)"""


def _verdict_ko(v):
    return "전파" if v == "propagated" else "차단"


def _doc(extra):
    """도구 설명(docstring) 뒤에 공통 매개변수 설명을 붙인다 — mcp.tool 이 읽기 전에."""
    def deco(f):
        f.__doc__ = (f.__doc__ or "") + extra
        return f
    return deco


@mcp.tool(structured_output=False)
@_doc(MODULE_DOC)
async def run_module(case: str, preset: str = "ilass_nmc", T0_c: float = 25.0, G_star: float | None = None,
                     h_dis: float | None = None, soc0: float | None = None, n_cells: int | None = None,
                     window_s: float | None = None, judge_c: float | None = None, trigger_cell: int | None = None,
                     trigger_c: float | None = None, trigger_rise_k: float | None = None, engine: str = "0d",
                     kinetics: str | None = None, cell_size_mm: float | None = None, dt: float | None = None,
                     device: str = "auto") -> str:
    """[3부] 논문(ILASS · PSEP)의 각형 셀 모듈 하나를 계산한다: 관통 셀에서 이웃 셀로 열폭주가 번지는지.
    결과: cases/<case>/summary.json (판정 · 셀별 200 °C 도달 시각 · 최고 온도) · history.csv · temperature.png
    """
    r = await run("run_module", "module_run", case, preset=preset, T0_c=T0_c, G_star=G_star, h_dis=h_dis, soc0=soc0,
                  n_cells=n_cells, window_s=window_s, judge_c=judge_c, trigger_cell=trigger_cell, trigger_c=trigger_c,
                  trigger_rise_k=trigger_rise_k, engine=engine, kinetics=kinetics, cell_size_mm=cell_size_mm, dt=dt,
                  device=device)
    cross = " · ".join(f"{k[4:].lstrip('0')}번 {sec(v)}" for k, v in r["t_cross_s"].items())
    peaks = " · ".join(f"{v:.0f}" for v in r["T_peak_C"].values())
    cal = r.get("calibration")
    extra = (f"\n  3-D 보정: 셀 사이 G {cal['G_measured_WK']:.5f} W/K (목표 {cal['G_target_WK']:.5f}, 차이 {100 * cal['error']:+.3f} %)"
             if cal else "")
    dev = f" · {r['device']}" if r.get("device") else ""
    return (f"계산 완료: {case} · {r['preset']} · {r['engine']}{dev} · 보관 {r['T0_C']:+.1f} °C · G* {r['G_star']:g} · "
            f"h {r['h_dis']:g} W/m²K ({r['wall_s']:.1f} 초)\n"
            f"  판정: {_verdict_ko(r['verdict'])} — {r['n_cells']} 셀 가운데 {r['reached']} 셀 열폭주 · 완료 {sec(r['t_complete_s'])}\n"
            f"  셀별 200 °C 도달: {cross}\n  셀별 최고 온도 [°C]: {peaks}\n"
            f"  관통 셀 시작 {r['trigger_C']:.1f} °C · G_inter {r['G_inter']:.4f} W/K{extra}\n"
            f"  그림 cases/{case}/temperature.png")


@mcp.tool(structured_output=False)
@_doc(MODULE_DOC)
async def find_module_threshold(case: str, preset: str = "ilass_nmc", lo_c: float = -120.0, hi_c: float = 20.0,
                                tol_k: float = 0.5, G_star: float | None = None, h_dis: float | None = None,
                                soc0: float | None = None, n_cells: int | None = None, window_s: float | None = None,
                                judge_c: float | None = None, trigger_cell: int | None = None, trigger_c: float | None = None,
                                trigger_rise_k: float | None = None, engine: str = "0d", kinetics: str | None = None,
                                cell_size_mm: float | None = None, dt: float | None = None, device: str = "auto") -> str:
    """[3부] 임계 보관 온도 T_cr 를 이분법으로 찾는다(두 논문의 정의: 전파가 아직 관측되는 가장 낮은 온도).
    lo_c 에서는 차단, hi_c 에서는 전파여야 한다. tol_k 까지 좁힌다. 결과: cases/<case>/threshold.json (계산마다 기록)
    """
    r = await run("find_module_threshold", "module_threshold", case, preset=preset, lo_c=lo_c, hi_c=hi_c, tol_k=tol_k,
                  G_star=G_star, h_dis=h_dis, soc0=soc0, n_cells=n_cells, window_s=window_s, judge_c=judge_c,
                  trigger_cell=trigger_cell, trigger_c=trigger_c, trigger_rise_k=trigger_rise_k, engine=engine,
                  kinetics=kinetics, cell_size_mm=cell_size_mm, dt=dt, device=device)
    rows = "\n".join(f"    {t['T0_C']:+8.2f} °C  {_verdict_ko(t['verdict'])}" for t in r["runs"])
    dev = f" · {r['device']}" if r.get("device") else ""
    return (f"임계 온도 탐색 완료: {case} · {r['preset']} · {r['engine']}{dev} ({r['wall_s']:.0f} 초 · 계산 {r['n_runs']}회)\n"
            f"  {r['T_propagates_C']:+.2f} °C 에서 전파 · {r['T_arrested_C']:+.2f} °C 에서 차단 → T_cr ≈ {r['T_cr_C']:+.2f} °C\n"
            f"  계산한 온도\n{rows}")


if __name__ == "__main__":
    mcp.run()
