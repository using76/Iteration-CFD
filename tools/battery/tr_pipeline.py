#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
# Source-available, not Open Source. See LICENSE at the repository root.
# No GPL-licensed source was consulted.
"""동결 배터리 열폭주 전파 실습의 계산 단계들.

MCP 서버(battery_mcp.py)가 단계마다 파이썬을 따로 띄워 부른다:
    python tr_pipeline.py <함수 이름> <작업 폴더> <json 인자> <결과 json 경로>
결과 파일에는 {"ok": ...} 또는 {"error": "..."} 가 들어간다. 케이스마다 <작업 폴더>/cases/<case>/ 를 쓴다.
"""
import json, math, os, pathlib, re, shutil, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tr0d, pack3d

CHEM_KO = {"NMC": "NMC", "LFP": "LFP"}
LAYOUT = {"aligned": "aligned", "정렬": "aligned", "사각": "aligned", "사각정렬": "aligned",
          "staggered": "staggered", "엇갈림": "staggered", "육방": "staggered", "육방엇갈림": "staggered", "hex": "staggered"}
LAYOUT_KO = {"aligned": "사각 정렬", "staggered": "육방 엇갈림"}
KIN = {"regionMean": "regionMean", "셀평균": "regionMean", "cell": "cell", "격자칸": "cell"}
KIN_KO = {"regionMean": "셀 평균 온도로 반응", "cell": "격자 칸마다 반응"}
INK, ORANGE, CYAN = "#101418", "#F0531C", "#0E9FBF"


class Stop(Exception):
    """사용자에게 그대로 보여 줄 오류."""


def case_dir(ws, name):
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,60}", str(name or "")):
        raise Stop("case 이름은 영문 · 숫자 · 밑줄 · 하이픈만 씁니다 (예: NMC_25C, PACK_ALIGNED_20C).")
    d = pathlib.Path(ws).resolve() / "cases" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def chem_of(v):
    c = str(v or "").strip().upper()
    if c not in CHEM_KO:
        raise Stop("chemistry 는 NMC 또는 LFP 입니다.")
    return c


def check_temp(T):
    T = float(T)
    if not -150.0 <= T <= 60.0:
        raise Stop("주변 온도는 -150 ~ +60 °C 사이로 넣습니다.")
    return T


def jdump(path, obj):
    pathlib.Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def jload(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ 그림
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 12,
                         "axes.edgecolor": INK, "axes.linewidth": 1.2, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "savefig.dpi": 150, "axes.titleweight": "bold"})
    return plt


def _cell_colors(n):
    """관통 셀은 주황, 나머지는 파랑에서 청록으로."""
    import matplotlib
    cm = matplotlib.colormaps["viridis"]
    return [ORANGE] + [cm(0.15 + 0.75 * i / max(1, n - 2)) for i in range(n - 1)]


T_STOPS = [(-100, "#101A4A"), (0, "#1E4FD0"), (100, "#17B5C8"), (200, "#F2D024"), (500, "#F0531C"), (700, "#D8261C"), (900, "#FFE9C0")]
T_RANGE = (-100.0, 900.0)      # 온도 색 눈금 — 모든 그림 공통. 200 °C(판정) 아래는 남색-청록, 위는 노랑-빨강


def _temp_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    lo, hi = T_RANGE
    return LinearSegmentedColormap.from_list("heat", [((v - lo) / (hi - lo), c) for v, c in T_STOPS])


def fig_histories(path, t, T, names, title, judge=200.0, reach=None, t_max=None):
    plt = _plt()
    n = len(names)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    cols = _cell_colors(n)
    for i in range(n):
        ax.plot(t, T[i], color=cols[i], lw=2.0 if i == 0 else 1.6, label=names[i] if n <= 8 else None)
    ax.axhline(judge, color=INK, lw=1.0, ls="--")
    ax.text(0.995, judge, f" 판정 {judge:.0f} °C ", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=10)
    if reach:
        for i, r in enumerate(reach):
            if r is not None and i > 0:
                ax.plot([r], [judge], "o", ms=5, color=cols[i], mec="white", mew=0.8)
    ax.set_xlabel("시간 [s]"); ax.set_ylabel("셀 온도 [°C]"); ax.set_title(title, loc="left")
    if t_max: ax.set_xlim(0, t_max)
    else: ax.set_xlim(0, t[-1])
    if n <= 8: ax.legend(frameon=False, ncol=min(n, 6), loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.grid(axis="y", color="#D9DCD6", lw=0.8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ------------------------------------------------------------------ 1부: 0-D 적층 모듈
def run_stack(ws, name, chemistry="NMC", ambient_c=25.0, n_cells=6):
    """각형 셀 n 개를 겹친 모듈(셀 하나 = 온도 하나). 1번 셀이 못 관통 셀."""
    d = case_dir(ws, name); chem = chem_of(chemistry); T0 = check_temp(ambient_c); n = int(n_cells)
    if not 2 <= n <= 30:
        raise Stop("셀 수는 2 ~ 30 개입니다.")
    o, t, T = tr0d.run_stack(chem, T0, n_cells=n)
    names = [f"{i + 1}번 셀" for i in range(n)]
    np.savetxt(d / "stack_history.csv", np.column_stack([t, T.T]), delimiter=",", fmt="%.3f",
               header="time_s," + ",".join(f"T{i + 1}_C" for i in range(n)), comments="")
    tmax = None
    if o["t_complete_s"]: tmax = min(t[-1], o["t_complete_s"] * 1.25 + 60)
    fig_histories(d / "stack_temperature.png", t, T, names,
                  f"{chem} {n}셀 적층 · 주변 {T0:+.0f} °C — " + ("끝 셀까지 전파" if o["t_complete_s"] else "전파 차단"),
                  reach=o["t_reach_s"], t_max=tmax)
    out = dict(kind="stack", case=name, chemistry=chem, ambient_c=T0, n_cells=n, reached=o["reached"],
               t_reach_s=o["t_reach_s"], t_complete_s=o["t_complete_s"], interval_s=o.get("interval_s"),
               peak_nail_C=o["T_max_C"][0], peak_others_C=max(o["T_max_C"][1:]), trigger_C=o["trigger_C"],
               h_dis=o["h_dis"], G_inter=o["G_inter"], heat_scale=tr0d.HEAT_SCALE_REPORT, t_sim_s=o["t_sim_s"],
               seconds=o["wall_s"], figure=f"cases/{name}/stack_temperature.png")
    jdump(d / "stack.json", out)
    return out


def find_critical(ws, name, chemistry="NMC", n_cells=6):
    """전파가 멈추는 주변 온도를 0.5 °C 눈금의 이분법으로 찾는다."""
    d = case_dir(ws, name); chem = chem_of(chemistry); n = int(n_cells)
    t0 = time.time(); trials = {}

    def run(Tc):
        if Tc not in trials:
            o = tr0d.run_stack(chem, Tc, n_cells=n)[0]
            trials[Tc] = dict(ambient_c=Tc, reached=o["reached"], t_complete_s=o["t_complete_s"],
                              peak_neighbour_C=max(o["T_max_C"][1:]))
        return trials[Tc]["t_complete_s"] is not None

    lo, hi = -240, 50                      # 반 도 단위 (-120 °C, +25 °C)
    if not run(hi / 2): raise Stop("+25 °C 에서도 전파되지 않습니다. 조건을 확인하세요.")
    if run(lo / 2): raise Stop("-120 °C 에서도 전파됩니다. 이 범위에서는 차단 온도가 없습니다.")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if run(mid / 2): hi = mid
        else: lo = mid
    T_prop, T_block = hi / 2, lo / 2
    # 곡선용: 전파되는 쪽의 몇 점
    for Tc in [25.0, 0.0, -20.0, -40.0, -60.0]:
        if Tc > T_prop: run(Tc)
    rows = sorted(trials.values(), key=lambda r: -r["ambient_c"])
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ok = [r for r in rows if r["t_complete_s"]]
    ax.plot([r["ambient_c"] for r in ok], [r["t_complete_s"] for r in ok], "o-", color=CYAN, lw=2, ms=6, label="끝 셀까지 전파")
    ymax = max(r["t_complete_s"] for r in ok) * 1.15
    bad = [r for r in rows if not r["t_complete_s"]]
    ax.plot([r["ambient_c"] for r in bad], [ymax * 0.04] * len(bad), "x", color=INK, ms=8, mew=2, label="차단")
    ax.axvline((T_prop + T_block) / 2, color=ORANGE, lw=2, ls="--")
    ax.text((T_prop + T_block) / 2, ymax * 0.97, f" 차단 경계 {((T_prop + T_block) / 2):+.2f} °C", color=ORANGE, va="top", ha="left",
            fontweight="bold")
    ax.set_xlabel("주변(초기) 온도 [°C]"); ax.set_ylabel("끝 셀 도달 시간 [s]"); ax.set_ylim(0, ymax)
    ax.set_title(f"{chem} {n}셀 적층 — 얼릴수록 전파가 늦어지다가 멈춘다", loc="left")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.9)); ax.grid(axis="y", color="#D9DCD6", lw=0.8)
    fig.tight_layout(); fig.savefig(d / "critical.png"); plt.close(fig)
    out = dict(kind="critical", case=name, chemistry=chem, n_cells=n, T_propagates_C=T_prop, T_blocked_C=T_block,
               T_critical_C=(T_prop + T_block) / 2, trials=rows, seconds=time.time() - t0,
               figure=f"cases/{name}/critical.png")
    jdump(d / "critical.json", out)
    return out


def verify_solver(ws, name, chemistry="NMC", ambient_c=25.0, n_cells=6, short_gate=None, soc_limiter=None, device="auto"):
    """같은 적층 문제를 3-D 솔버(ofgpu-cht)로 풀어 0-D 계산과 견준다. 셀 하나 = 영역 하나 = 격자 1칸.
    short_gate = [Tg, w] (K) 와 soc_limiter = S0 를 주면 두 계산 모두 PSEP 의 보정(SPEC-LIT §163.12)을 켠다.
    device = "auto" | "gpu" | "cpu" — 3-D 를 풀 장치 (pack3d.solver_command). GPU 가 없으면 auto 는 CPU 엔진을 쓴다."""
    d = case_dir(ws, name); chem = chem_of(chemistry); T0 = check_temp(ambient_c); n = int(n_cells)
    gate = tuple(short_gate) if short_gate is not None else None
    opt = {} if gate is None and soc_limiter is None else dict(gate=gate, soc_limiter=soc_limiter)
    o, t, T = tr0d.run_stack(chem, T0, n_cells=n, **opt)
    end = (o["t_complete_s"] + 300.0) if o["t_complete_s"] else 3000.0
    end = math.ceil(end / 100.0) * 100.0
    path, meta = pack3d.write_stack_case(d, chem, T0, n_cells=n, end_time=end, name="stack", **opt)
    try:
        r = pack3d.run_solver(path, device=device)
    except (ValueError, RuntimeError) as e:
        raise Stop(str(e))
    s = pack3d.summarize(path, device=r["device"])
    th, names, Tm, Tx, Q, soc = pack3d.read_history(d / "stack.history.csv")
    a, b = o["t_reach_s"], [s["t_reach_s"][k] for k in names]
    same = all((x is None) == (y is None) for x, y in zip(a, b))
    diffs = [abs(x - y) for x, y in zip(a, b) if x is not None and y is not None]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    cols = _cell_colors(n)
    for i in range(n):
        ax.plot(t, T[i], color=cols[i], lw=2.2, label="0-D 계산 (선)" if i == 0 else None)
        k = slice(0, None, max(1, len(th) // 60))
        ax.plot(th[k], Tm[i][k], "o", ms=4, color=cols[i], mec=INK, mew=0.5, label="3-D 솔버 (점)" if i == 0 else None)
    ax.axhline(200, color=INK, lw=1, ls="--")
    ax.set_xlim(0, end); ax.set_xlabel("시간 [s]"); ax.set_ylabel("셀 온도 [°C]")
    ax.set_title(f"검증: {chem} {n}셀 적층 · {T0:+.0f} °C — 0-D 계산과 3-D 솔버", loc="left")
    ax.legend(frameon=False, loc="upper right"); ax.grid(axis="y", color="#D9DCD6", lw=0.8)
    fig.tight_layout(); fig.savefig(d / "verify.png"); plt.close(fig)
    out = dict(kind="verify", case=name, chemistry=chem, ambient_c=T0, n_cells=n, t_reach_0d_s=a, t_reach_cfd_s=b,
               t_complete_0d_s=o["t_complete_s"], t_complete_cfd_s=s["t_complete_s"], same_cells=same,
               max_diff_s=max(diffs) if diffs else None, peak_0d_C=o["T_max_C"], peak_cfd_C=[s["peak_mean_C"][k] for k in names],
               dt=0.5, seconds=r["wall_s"], gpu=r["gpu"], device=r["device"], figure=f"cases/{name}/verify.png", **opt)
    jdump(d / "verify.json", out)
    return out


# ------------------------------------------------------------------ 2부: 3-D 18650 팩
def fig_layout(path, pack, nail=None):
    plt = _plt()
    from matplotlib.patches import Circle
    fig, ax = plt.subplots(figsize=(11, 3.6))
    R = pack["cell"]["D_mm"] / 2
    byname = {r["name"]: r for r in pack["regions"]}
    for i in pack["interfaces"]:
        a, b = byname[i["regions"][0]], byname[i["regions"][1]]
        ax.plot([a["x_mm"], b["x_mm"]], [a["y_mm"], b["y_mm"]], color=CYAN, lw=5, solid_capstyle="round", zorder=1)
    for k, r in enumerate(pack["regions"]):
        hot = r["name"] == nail
        ax.add_patch(Circle((r["x_mm"], r["y_mm"]), R, fc=ORANGE if hot else "white", ec=INK, lw=1.6, zorder=2))
        ax.text(r["x_mm"], r["y_mm"], str(k + 1), ha="center", va="center", fontsize=11, fontweight="bold",
                color="white" if hot else INK, zorder=3)
    xs = [r["x_mm"] for r in pack["regions"]]; ys = [r["y_mm"] for r in pack["regions"]]
    ax.set_xlim(min(xs) - R - 4, max(xs) + R + 4); ax.set_ylim(min(ys) - R - 4, max(ys) + R + 4)
    ax.set_aspect("equal"); ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    ax.set_title(f"18650 {pack['rows']}×{pack['cols']} 팩 · {LAYOUT_KO[pack['layout']]} — 접촉 {pack['n_contacts']}곳(청록 선)"
                 + (" · 주황 = 못 관통 셀" if nail else ""), loc="left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def create_pack(ws, name, layout="aligned", rows=2, cols=10, cell_size_mm=1.9):
    d = case_dir(ws, name)
    lay = LAYOUT.get(str(layout).strip().replace(" ", ""))
    if not lay: raise Stop("layout 은 '정렬'(aligned) 또는 '엇갈림'(staggered) 입니다.")
    rows, cols, h = int(rows), int(cols), float(cell_size_mm)
    if not (1 <= rows <= 6 and 2 <= cols <= 20): raise Stop("rows 는 1~6, cols 는 2~20 입니다.")
    if not 0.8 <= h <= 4.0: raise Stop("격자 크기는 0.8 ~ 4.0 mm 입니다 (기본 1.9 mm).")
    if (d / "mesh").exists(): shutil.rmtree(d / "mesh")
    pack = pack3d.build_pack(d, lay, rows, cols, h)
    fig_layout(d / "pack_layout.png", pack)
    regs = pack["regions"]
    out = dict(kind="pack", case=name, layout=lay, rows=rows, cols=cols, n_battery_cells=len(regs), cell_size_mm=h,
               mesh_cells=pack["total_cells"], mesh_cells_per_battery_cell=[min(r["n_cells"] for r in regs), max(r["n_cells"] for r in regs)],
               grid=pack["grid"], n_contacts=pack["n_contacts"], contacts_per_cell=pack["contacts_per_cell"],
               exposed_area_cm2=[min(r["outer_area_m2"] for r in regs) * 1e4, max(r["outer_area_m2"] for r in regs) * 1e4],
               seconds=pack["seconds"], figure=f"cases/{name}/pack_layout.png")
    for f in ("pack_run.json", "pack_results.json", "pack_conditions.json"):
        if (d / f).exists(): (d / f).unlink()
    return out


def default_end_time(T0, chem="NMC"):
    """비워 두었을 때의 해석 시간. 이 자료의 기본 조건에서 전파가 끝나는 시간보다 넉넉하게 잡는다(LFP 는 두 배)."""
    return float(600 + 100 * math.ceil(0.22 * max(0.0, -T0))) * (2.0 if chem == "LFP" else 1.0)


def set_pack_conditions(ws, name, chemistry="NMC", ambient_c=20.0, end_time_s=None, nail_cell=1,
                        radial_conductivity=None, reaction_mode="셀평균"):
    d = case_dir(ws, name)
    if not (d / "pack.json").exists(): raise Stop(f"먼저 create_pack 으로 '{name}' 의 형상과 격자를 만드세요.")
    pack = jload(d / "pack.json")
    chem = chem_of(chemistry); T0 = check_temp(ambient_c)
    kin = KIN.get(str(reaction_mode).strip().replace(" ", ""))
    if not kin: raise Stop("reaction_mode 는 '셀평균' 또는 '격자칸' 입니다.")
    n = len(pack["regions"]); nail = int(nail_cell)
    if not 1 <= nail <= n: raise Stop(f"못 관통 셀 번호는 1 ~ {n} 입니다.")
    kr = float(radial_conductivity) if radial_conductivity else pack3d.KAPPA[0]
    if not 0.05 <= kr <= 100: raise Stop("지름 방향 열전도율은 0.05 ~ 100 W/mK 입니다.")
    end = float(end_time_s) if end_time_s else default_end_time(T0, chem)
    if not 20 <= end <= 20000: raise Stop("해석 시간은 20 ~ 20,000 초입니다.")
    nm = f"cell{nail:02d}"
    path, meta = pack3d.write_pack_case(d, pack, chem, T0, end, kappa=(kr, kr, pack3d.KAPPA[2]), nail=nm, kinetics=kin, name="pack")
    fig_layout(d / "pack_layout.png", pack, nail=nm)
    out = dict(kind="conditions", case=name, chemistry=chem, ambient_c=T0, end_time_s=end, dt=meta["dt"], steps=int(round(end / meta["dt"])),
               nail_cell=nail, trigger_C=meta["trigger_C"], h_dis=meta["h_dis"], g_contact=meta["g_contact"], kappa=meta["kappa"],
               kinetics=kin, cell_mass_g=pack["cell"]["mass_kg"] * 1000, cp=pack["cell"]["cp"], judge_C=pack3d.JUDGE_C,
               heat_scale=meta["heat_scale"], layout=pack["layout"])
    jdump(d / "pack_conditions.json", out)
    for f in ("pack_run.json", "pack_results.json"):
        if (d / f).exists(): (d / f).unlink()
    return out


def pack_command(ws, name, device="auto"):
    """run_pack 이 띄울 명령. (명령 줄, 작업 폴더, history 경로, 끝 시각, 스냅숏 간격)"""
    d = case_dir(ws, name)
    if not (d / "pack_conditions.json").exists(): raise Stop(f"먼저 set_pack_conditions 로 '{name}' 의 조건을 넣으세요.")
    c = jload(d / "pack_conditions.json")
    try:
        pre, label, gpu = pack3d.solver_command(device)
    except (ValueError, RuntimeError) as e:
        raise Stop(str(e))
    snap = max(2.0, round(c["end_time_s"] / 600.0, 1))        # 스냅숏 간격: 2 초, 긴 해석은 600장이 되게
    if (d / "pack_snap").exists(): shutil.rmtree(d / "pack_snap")
    cmd = pre + ["pack.cht.jsonc", "-history", "pack.history.csv", "-snapshots", "pack_snap", "-snapshotInterval", str(snap)]
    return dict(cmd=cmd, cwd=str(d), history=str(d / "pack.history.csv"), log=str(d / "pack.log"), end_time_s=c["end_time_s"],
                snapshot_s=snap, gpu=gpu, device=label, n=len(jload(d / "pack.json")["regions"]))


def finish_pack(ws, name, seconds, gpu, returncode, device=None):
    d = case_dir(ws, name)
    if returncode != 0:
        tail = ""
        try: tail = "".join(open(d / "pack.log", encoding="utf-8", errors="replace").readlines()[-10:])
        except OSError: pass
        raise Stop(f"솔버가 실패했습니다 (exit {returncode}).\n{tail}")
    s = pack3d.summarize(d / "pack.cht.jsonc", device=device)
    out = dict(kind="run", case=name, seconds=seconds, gpu=gpu, steps=int(round(s["t_sim_s"] / s["dt"])), t_sim_s=s["t_sim_s"],
               mesh_cells=s["total_cells"], reached=s["reached"], n_cells=s["n_cells"], t_complete_s=s["t_complete_s"],
               energy_released_kJ=s["energy_released_J"] / 1000.0)
    if device: out["device"] = device
    jdump(d / "pack_run.json", out)
    return out


def _topview(d, pack):
    """스냅숏(격자 칸마다의 온도)을 위에서 본 지도(z 평균)로 줄인다 → (시각, 지도[nt, nx, ny] °C, 격자선)."""
    import csv
    snap = d / "pack_snap"
    rows = list(csv.DictReader(open(snap / "snapshots.csv", encoding="utf-8")))
    cells = np.loadtxt(snap / "cells.csv", delimiter=",", skiprows=1, usecols=(2, 3))
    lines = np.load(d / "pack_lines.npy", allow_pickle=True)
    xs, ys = np.asarray(lines[0], float) * 1e-3, np.asarray(lines[1], float) * 1e-3
    ix = np.clip(np.searchsorted(xs, cells[:, 0]) - 1, 0, len(xs) - 2)
    iy = np.clip(np.searchsorted(ys, cells[:, 1]) - 1, 0, len(ys) - 2)
    flat = ix * (len(ys) - 1) + iy
    cnt = np.bincount(flat, minlength=(len(xs) - 1) * (len(ys) - 1)).astype(float)
    ts, maps = [], []
    for r in rows:
        T = np.fromfile(snap / r["file"], dtype="<f4")
        s = np.bincount(flat, weights=T, minlength=len(cnt))
        m = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan) - 273.15
        maps.append(m.reshape(len(xs) - 1, len(ys) - 1).astype(np.float32)); ts.append(float(r["time"]))
    return np.array(ts), np.array(maps), xs * 1e3, ys * 1e3


def get_pack_results(ws, name, keep_snapshots=False):
    d = case_dir(ws, name)
    if not (d / "pack_run.json").exists(): raise Stop(f"먼저 run_pack 으로 '{name}' 을 해석하세요.")
    pack, cond, run = jload(d / "pack.json"), jload(d / "pack_conditions.json"), jload(d / "pack_run.json")
    s = jload(d / "pack.summary.json")
    t, names, Tm, Tx, Q, soc = pack3d.read_history(d / "pack.history.csv")
    n = len(names); T0 = cond["ambient_c"]; nail = f"cell{cond['nail_cell']:02d}"
    reach = [s["t_reach_s"][k] for k in names]
    done = sorted([(r, i + 1) for i, r in enumerate(reach) if r is not None])
    title = (f"18650 {pack['rows']}×{pack['cols']} · {LAYOUT_KO[pack['layout']]} · {cond['chemistry']} · 주변 {T0:+.0f} °C — "
             + (f"전체 전파 {s['t_complete_s']:.0f} s" if s["t_complete_s"] else f"전파 차단 ({s['reached']}/{n} 셀)"))
    tmax = min(t[-1], s["t_complete_s"] * 1.3 + 30) if s["t_complete_s"] else None
    fig_histories(d / "pack_history.png", t, Tm, [f"{i + 1}" for i in range(n)], title, reach=reach, t_max=tmax)

    # 도달 시각 지도
    plt = _plt()
    from matplotlib.patches import Circle
    import matplotlib
    R = pack["cell"]["D_mm"] / 2
    fig, ax = plt.subplots(figsize=(11, 3.9))
    tmx = max([r for r in reach if r is not None] + [1.0])
    cm = matplotlib.colormaps["YlOrRd_r"]
    for k, r in enumerate(pack["regions"]):
        v = reach[k]
        fc = "#D9DCD6" if v is None else cm(0.08 + 0.8 * v / tmx)
        ax.add_patch(Circle((r["x_mm"], r["y_mm"]), R, fc=fc, ec=INK, lw=1.4))
        ax.text(r["x_mm"], r["y_mm"] + 2.2, str(k + 1), ha="center", va="center", fontsize=8, color=INK)
        ax.text(r["x_mm"], r["y_mm"] - 2.0, "—" if v is None else ("못" if r["name"] == nail else f"{v:.0f}"), ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=INK)
    xs_ = [r["x_mm"] for r in pack["regions"]]; ys_ = [r["y_mm"] for r in pack["regions"]]
    ax.set_xlim(min(xs_) - R - 4, max(xs_) + R + 4); ax.set_ylim(min(ys_) - R - 4, max(ys_) + R + 4); ax.set_aspect("equal")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    ax.set_title("셀마다 열폭주에 도달한 시각 [s] (셀 평균 200 °C) — 회색은 도달하지 않은 셀", loc="left")
    fig.tight_layout(); fig.savefig(d / "pack_front.png"); plt.close(fig)

    # 위에서 본 온도 지도
    figs = [f"cases/{name}/pack_history.png", f"cases/{name}/pack_front.png"]
    if (d / "pack_snap" / "snapshots.csv").exists():
        ts, maps, xs, ys = _topview(d, pack)
        np.savez_compressed(d / "pack_topview.npz", t=ts, T=maps, x=xs, y=ys)
        if not keep_snapshots: shutil.rmtree(d / "pack_snap", ignore_errors=True)
    if (d / "pack_topview.npz").exists():
        z = np.load(d / "pack_topview.npz"); ts, maps, xs, ys = z["t"], z["T"], z["x"], z["y"]
        if s["t_complete_s"]:
            t_end = s["t_complete_s"] * 1.05
            want = [f * t_end for f in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]
        else:                                    # 차단: 못 관통 셀이 달아올랐다 식는 앞부분을 촘촘히 본다
            t_end = min(ts[-1], 900.0)
            want = [0.0, 10.0, 60.0, 180.0, 600.0, min(ts[-1], 1800.0)]
        picks = [int(np.argmin(np.abs(ts - v))) for v in want]
        fig, axes = plt.subplots(3, 2, figsize=(12, 6.2))
        vmin, vmax = T_RANGE
        for ax, k in zip(axes.T.ravel(), picks):
            im = ax.imshow(maps[k].T, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap=_temp_cmap(), vmin=vmin, vmax=vmax,
                           interpolation="nearest")
            ax.set_facecolor("#EEF0EC"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)
            ax.set_title(f"t = {ts[k]:.0f} s", loc="left", fontsize=12)
        cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02); cb.set_label("온도 [°C] (위에서 본 모습 · 길이 방향 평균)")
        fig.suptitle(title, x=0.02, ha="left", fontweight="bold")
        fig.savefig(d / "pack_topview.png", bbox_inches="tight"); plt.close(fig)
        figs.append(f"cases/{name}/pack_topview.png")
        try:
            _gif(d / "pack_topview.gif", ts, maps, xs, ys, vmin, vmax, t_end)
            figs.append(f"cases/{name}/pack_topview.gif")
        except Exception:
            pass

    others = [s["peak_mean_C"][k] for k in names if k != nail]
    cols = pack["cols"]
    out = dict(kind="results", case=name, layout=pack["layout"], rows=pack["rows"], cols=pack["cols"],
               chemistry=cond["chemistry"], ambient_c=T0, n_cells=n,
               reached=s["reached"], t_complete_s=s["t_complete_s"], t_reach_s=reach, order=[c for _, c in done],
               seconds_per_column=(s["t_complete_s"] / (cols - 1) if s["t_complete_s"] else None),
               peak_nail_C=s["peak_mean_C"][nail], peak_others_C=max(others), peak_local_C=s["peak_local_C"],
               neighbour_rise_K=s.get("neighbour_rise_K"), energy_released_kJ=s["energy_released_J"] / 1000.0,
               t_sim_s=s["t_sim_s"], mesh_cells=s["total_cells"], solver_seconds=run["seconds"], kappa=cond["kappa"],
               kinetics=cond["kinetics"], figures=figs)
    jdump(d / "pack_results.json", out)
    return out


def _gif(path, ts, maps, xs, ys, vmin, vmax, t_end):
    from PIL import Image, ImageDraw, ImageFont
    cm = _temp_cmap()
    keep = [k for k in range(len(ts)) if ts[k] <= t_end * 1.02] or list(range(len(ts)))
    keep = keep[::max(1, len(keep) // 60)]
    sc = max(2, int(900 / maps.shape[1]))
    try: font = ImageFont.truetype("malgunbd.ttf", 22)
    except OSError: font = ImageFont.load_default()
    frames = []
    for k in keep:
        m = maps[k].T[::-1]
        rgba = cm(np.clip((m - vmin) / (vmax - vmin), 0, 1))
        rgba[np.isnan(m)] = (0.93, 0.94, 0.92, 1.0)
        im = Image.fromarray((rgba[:, :, :3] * 255).astype(np.uint8)).resize((m.shape[1] * sc, m.shape[0] * sc), Image.NEAREST)
        canvas = Image.new("RGB", (im.width + 40, im.height + 70), "white")
        canvas.paste(im, (20, 50))
        ImageDraw.Draw(canvas).text((20, 12), f"t = {ts[k]:.0f} s", fill=INK, font=font)
        frames.append(canvas)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=120, loop=0)


# ------------------------------------------------------------------ 3부: 논문 프리셋의 각형 모듈 (module.py)
def _module_kw(T0_c=None, G_star=None, h_dis=None, soc0=None, n_cells=None, window_s=None, judge_c=None, trigger_cell=None,
               trigger_c=None, trigger_rise_k=None, engine=None, kinetics=None, cell_size_mm=None, dt=None, device=None):
    return dict(T0_C=T0_c, G_star=G_star, h_dis=h_dis, soc0=soc0, n_cells=n_cells, window_s=window_s, judge_C=judge_c,
                trigger_cell=trigger_cell, T_trigger_C=trigger_c, trigger_rise_K=trigger_rise_k, engine=engine, kinetics=kinetics,
                cell_size_mm=cell_size_mm, dt=dt, device=device)


def module_run(ws, name, preset="ilass_nmc", **kw):
    """module.py 의 계산 한 번. 결과: cases/<name>/summary.json · history.csv · temperature.png"""
    import module
    try:
        r = module.run_module(ws, name, preset, **_module_kw(**kw))
    except module.Stop as e:
        raise Stop(str(e))
    r["case"] = name
    return r


def module_threshold(ws, name, preset="ilass_nmc", lo_c=-120.0, hi_c=20.0, tol_k=0.5, **kw):
    """module.py 의 임계 보관 온도 이분법. 결과: cases/<name>/threshold.json"""
    import module
    try:
        r = module.find_threshold(ws, name, preset, lo_c, hi_c, tol_k, **_module_kw(**kw))
    except module.Stop as e:
        raise Stop(str(e))
    return r


FUNCS = dict(run_stack=run_stack, find_critical=find_critical, verify_solver=verify_solver, create_pack=create_pack,
             set_pack_conditions=set_pack_conditions, pack_command=pack_command, finish_pack=finish_pack,
             get_pack_results=get_pack_results, module_run=module_run, module_threshold=module_threshold)

if __name__ == "__main__":
    fn, ws, args, outp = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4]
    try:
        res = dict(ok=FUNCS[fn](ws, **args))
    except Stop as e:
        res = dict(error=str(e))
    except Exception as e:                                  # noqa: BLE001 — 도구 오류로 그대로 돌려준다
        import traceback
        res = dict(error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
    pathlib.Path(outp).write_text(json.dumps(res, ensure_ascii=False, default=float), encoding="utf-8")
