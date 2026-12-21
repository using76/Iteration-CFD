#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
# Source-available, not Open Source. See LICENSE at the repository root.
# No GPL-licensed source was consulted.
"""각형 셀 모듈(셀 N 개를 x 방향으로 한 줄 적층)의 열폭주 전파 — 두 논문의 모델을 프리셋으로 쓴다.

  ILASS  오혜정 외, 동결 및 상온 보관 사용후 리튬이온 배터리 모듈의 열폭주 전파 임계온도 (2026 원고)
  PSEP   H. Oh et al., Process Saf. Environ. Prot. (2026) 110043, doi 10.1016/j.psep.2026.110043
두 논문 모두 Bugryniec & Brown, J. Energy Storage 143 (2026) 119679 의 모델(SPEC-LIT §163) 위에 서 있다.
프리셋(presets/*.json)마다 수치 하나하나의 출처(논문 · 표 · 쪽)를 "source" 에 적었다.

엔진
  0d  셀 하나 = 온도 하나(논문의 1-노드 열저항 네트워크). tr0d.react 로 반응, 음해법으로 전도. GPU 불필요.
  3d  ofgpu-cht(GPU) 또는 cpu3d.py(CPU, numpy/scipy — 같은 케이스 · 같은 이산 문제, --device) 로 셀마다 상자 영역 하나(복셀 격자): 열전도율 [lam_x, lam_y, lam_z](비등방), 셀 사이 면은
      §47 접촉 저항 Rc [m2 K/W], 부스바는 셀 윗면의 두 '다리'를 잇는 고체 다리 영역, 노출면에 h_dis.
      정상 상태 2-셀 열전도 계산으로 셀 사이 컨덕턴스를 G* x G_inter,0 에 2 % 안으로 맞춘다(보정 결과를 요약에 남긴다).
      --kinetics regionMean = 셀의 부피 평균 온도로 반응(1-노드와 같은 화학), cell = 격자 칸마다 제 온도로 반응.
판정: 셀의 질량(=부피, 셀 안 밀도가 하나) 평균 온도가 judge(기본 200 C)를 넘으면 열폭주. 관통 셀 말고 한 셀이라도
넘으면 '전파(propagated)', 아니면 '차단(arrested)'. 임계 보관 온도 T_cr 는 두 논문처럼 '전파가 아직 관측되는 가장 낮은
온도'와 '차단되는 가장 높은 온도'의 구간으로 낸다.
"""
import argparse, json, pathlib, re, subprocess, sys, time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tr0d, pack3d

KELVIN = 273.15
PRESET_DIR = HERE / "presets"


class Stop(Exception):
    """사용자에게 그대로 보여 줄 오류."""


def list_presets():
    return sorted(p.stem for p in PRESET_DIR.glob("*.json"))


def load_preset(name):
    p = PRESET_DIR / f"{name}.json"
    if not re.fullmatch(r"[A-Za-z0-9_]{1,60}", str(name)) or not p.is_file():
        raise Stop(f"프리셋 '{name}' 이 없습니다. 있는 것: {', '.join(list_presets())}")
    return json.loads(p.read_text(encoding="utf-8"))


def model_params(pr, soc0=None):
    """프리셋의 수치로 tr0d 의 매개변수 dict. 반응열 배수는 쓰지 않는다(heat_scale = 1, 논문 값 그대로)."""
    over = dict(pr["params"])
    if soc0 is not None:
        over["soc0"] = float(soc0)
    return tr0d.params(pr["chem"], heat_scale=1.0, **over)


def g_face(p, h_int):
    """셀 몸체를 통과하는 경로: 1 / (2 Rx + Rcont), Rx = (D/2)/(lam_x Ax), Rcont = 1/(h_int Ax) — PSEP 식 (1)."""
    Ax = p["W"] * p["H"]
    return 1.0 / (2.0 * (p["D"] / 2.0) / (p["lam_x"] * Ax) + 1.0 / (h_int * Ax))


def g_inter0(p, pr):
    """G_inter,0 = 몸체 경로 + 부스바 경로 (W/K)."""
    return g_face(p, pr["h_int"]) + pr["G_busbar"]


# ------------------------------------------------------------------ 조건
DEFAULTS = dict(T0_C=25.0, G_star=1.0, h_dis=None, soc0=None, n_cells=None, window_s=None, judge_C=None, trigger_cell=1,
                T_trigger_C=None, trigger_rise_K=None, engine="0d", kinetics="regionMean", cell_size_mm=6.0, dt=0.5,
                device="auto")


def resolve(preset, **kw):
    """프리셋 + 사용자가 준 조건 → 계산에 쓰는 값 전부. 주지 않은 값은 프리셋(없으면 위의 기본값)을 쓴다."""
    pr = load_preset(preset)
    c = dict(DEFAULTS); c.update({k: v for k, v in kw.items() if v is not None})
    c["preset"] = preset
    for k, pk in (("h_dis", "h_dis"), ("n_cells", "n_cells"), ("window_s", "window_s"), ("judge_C", "judge_C")):
        if c[k] is None: c[k] = pr[pk]
    c["n_cells"] = int(c["n_cells"]); c["trigger_cell"] = int(c["trigger_cell"])
    for k in ("T0_C", "G_star", "h_dis", "window_s", "judge_C", "dt", "cell_size_mm"):
        c[k] = float(c[k])
    if not 2 <= c["n_cells"] <= 40: raise Stop("셀 수(n_cells)는 2 ~ 40 입니다.")
    if not 1 <= c["trigger_cell"] <= c["n_cells"]: raise Stop(f"관통 셀 번호는 1 ~ {c['n_cells']} 입니다.")
    if not -200.0 <= c["T0_C"] <= 80.0: raise Stop("보관 온도(T0)는 -200 ~ +80 C 사이로 넣습니다.")
    if not (c["G_star"] > 0 and c["h_dis"] > 0 and c["window_s"] > 0 and c["dt"] > 0):
        raise Stop("G*, h_dis, window, dt 는 0 보다 커야 합니다.")
    if c["soc0"] is not None and not 0.0 <= float(c["soc0"]) <= 1.0: raise Stop("soc0 는 0 ~ 1 입니다.")
    if c["engine"] not in ("0d", "3d"): raise Stop("engine 은 0d 또는 3d 입니다.")
    if c["kinetics"] not in ("regionMean", "cell"): raise Stop("kinetics 는 regionMean 또는 cell 입니다.")
    c["device"] = str(c["device"]).strip().lower()
    if c["device"] not in pack3d.DEVICES: raise Stop("device 는 auto, gpu, cpu 가운데 하나입니다.")
    p = model_params(pr, c["soc0"])
    if c["trigger_rise_K"] is not None:
        trig, how = c["T0_C"] + float(c["trigger_rise_K"]), f"T0 + {float(c['trigger_rise_K']):g} K (--trigger-rise)"
    elif c["T_trigger_C"] is not None:
        trig, how = float(c["T_trigger_C"]), "given"
    elif pr["T_trigger_C"] is not None:
        trig, how = float(pr["T_trigger_C"]), "preset (the paper's fixed start, every store)"
    else:
        rise = p["gamma"] * p["H_ec"] / p["Cp"]
        trig, how = c["T0_C"] + rise, f"T0 + gamma H_ec / Cp = T0 + {rise:.2f} K (B&B Eq. 18 as tr0d reads it)"
    c["trigger_C"], c["trigger_how"] = trig, how
    c["G_inter0"] = g_inter0(p, pr)
    c["G_inter"] = c["G_star"] * c["G_inter0"]
    c["gate"] = pr["gate"]; c["soc_limiter"] = pr["soc_limiter"]
    return pr, p, c


# ------------------------------------------------------------------ 0-D 엔진
def run_0d(pr, p, c, stop_first=False):
    """논문의 1-노드 네트워크. tr0d.react(반응) → 음해법 전도, tr0d.run_stack 과 같은 순서.
    stop_first: 관통 셀 말고 한 셀이 판정 온도를 넘는 순간 멈춘다(이분법용 — 전파 여부만 필요할 때)."""
    m = tr0d.specific(p)
    n, nail, dt, judge = c["n_cells"], c["trigger_cell"] - 1, c["dt"], c["judge_C"]
    T0 = c["T0_C"] + KELVIN
    C = p["M"] * p["Cp"]
    Gamb = np.array([tr0d.g_amb(p, c["h_dis"], end=(i == 0 or i == n - 1)) for i in range(n)])
    L = np.diag(Gamb.copy())
    for i in range(n - 1):
        g = c["G_inter"]
        L[i, i] += g; L[i + 1, i + 1] += g; L[i, i + 1] -= g; L[i + 1, i] -= g
    Minv = np.linalg.inv(np.eye(n) * C / dt + L)
    T = np.full(n, T0); T[nail] = c["trigger_C"] + KELVIN
    S = [[p["c_sei0"], p["c_ne0"], p["t_sei0"], p["c_pe0"], p["c_ele0"], p["soc0"]] for _ in range(n)]
    gam = [p["gamma"] if i == nail else 0.0 for i in range(n)]
    gate = tuple(c["gate"]) if c["gate"] else None
    gates = [None if i == nail else gate for i in range(n)]
    rec = max(dt, c["window_s"] / 3000.0)
    ts, Ts = [0.0], [T - KELVIN]
    reach = [0.0 if T[i] - KELVIN >= judge else None for i in range(n)]
    Tmax = T.copy()
    wall, t, next_rec, quiet = time.time(), 0.0, rec, None
    for k in range(int(round(c["window_s"] / dt))):
        for i in range(n):
            T[i], _ = tr0d.react(T[i], S[i], dt, m, p["Cp"], gam[i], 2.0, gate=gates[i], soc_limiter=c["soc_limiter"])
        Tmax = np.maximum(Tmax, T)
        T = Minv @ (C / dt * T + Gamb * T0)
        Tmax = np.maximum(Tmax, T)
        t = (k + 1) * dt
        for i in range(n):
            if reach[i] is None and T[i] - KELVIN >= judge: reach[i] = t
        if t >= next_rec - 1e-9:
            ts.append(t); Ts.append(T - KELVIN); next_rec += rec
        others = [r for i, r in enumerate(reach) if i != nail]
        if stop_first and any(r is not None for r in others): break
        if all(r is not None for r in reach):
            quiet = quiet or t + 600.0                     # 다 번지면 600 s 더 보고 끝낸다(최고 온도까지)
            if t >= quiet: break
    if ts[-1] != t: ts.append(t); Ts.append(T - KELVIN)
    return summary(c, pr, reach, [float(v) - KELVIN for v in Tmax], t, time.time() - wall,
                   np.array(ts), np.array(Ts).T, [f"cell{i + 1:02d}" for i in range(n)])


def summary(c, pr, reach, peaks, t_sim, wall, ts, Ts, names):
    nail = c["trigger_cell"] - 1
    others = [r for i, r in enumerate(reach) if i != nail]
    prop = any(r is not None for r in others)
    done = [r for r in reach if r is not None]
    keep = {k: c[k] for k in ("preset", "engine", "T0_C", "G_star", "h_dis", "soc0", "n_cells", "window_s", "judge_C",
                              "trigger_cell", "trigger_C", "trigger_how", "G_inter0", "G_inter", "gate", "soc_limiter", "dt")}
    if c["engine"] == "3d": keep.update(kinetics=c["kinetics"], cell_size_mm=c["cell_size_mm"])
    return dict(keep, title=pr["title"], verdict="propagated" if prop else "arrested",
                reached=len(done), t_cross_s=dict(zip(names, reach)),
                t_complete_s=(max(done) if len(done) == len(reach) else None),
                T_peak_C=dict(zip(names, peaks)), t_sim_s=float(t_sim), wall_s=round(wall, 2),
                _t=ts, _T=Ts, _names=names)


# ------------------------------------------------------------------ 3-D 격자: 셀 상자 + 부스바 다리
BRIDGE_DELTA_MM = 2.0   # 다리의 '다리(leg)' 층과 '경간(span)' 층 두께 (PSEP Table 1 의 부스바 높이 2.0 mm)
LEG_WIDTH_MM = 6.0      # 다리(leg) 발자국의 y 폭 (x 폭은 셀 두께의 가운데 절반) — 격자 칸 크기와 상관없이 같은 크기
BRIDGE_RHO_C = (10.0, 1000.0)   # 다리의 rho [kg/m3], c [J/kg K] — 열용량을 거의 없게(논문의 부스바는 질량 없는 컨덕턴스)


def module_grid(p, n, cell_mm):
    """셀 n 개(x 방향 적층) + 다리 n-1 개 + 양 끝의 가짜 칸(끝면 경계 이름용)의 복셀 지도.
    영역 번호: 0..n-1 셀, n..2n-2 다리, 2n-1 = xlo, 2n = xhi (가짜, 격자에 쓰지 않는다)."""
    D, W, H = p["D"] * 1e3, p["W"] * 1e3, p["H"] * 1e3
    nx = max(2, int(round(D / cell_mm))); ny = max(5, int(round(W / cell_mm))); nz = max(2, int(round(H / cell_mm)))
    xs = np.concatenate([[-D / nx], np.linspace(0.0, n * D, n * nx + 1), [n * D + D / nx]])
    ys = np.linspace(0.0, W, ny + 1)
    zs = np.concatenate([np.linspace(0.0, H, nz + 1), [H + BRIDGE_DELTA_MM, H + 2 * BRIDGE_DELTA_MM]])
    rid = np.full((len(xs) - 1, ny, nz + 2), -1, dtype=np.int64)
    for i in range(n):
        rid[1 + i * nx:1 + (i + 1) * nx, :, :nz] = i
    rid[0, :, :nz] = 2 * n - 1; rid[-1, :, :nz] = 2 * n
    # 다리의 발자국은 격자와 상관없이 같은 크기: x 는 셀 두께의 가운데 절반, y 는 LEG_WIDTH_MM.
    # (한 칸 발자국이면 칸을 줄일수록 셀 안 퍼짐 저항이 커져 3 mm 칸에서 부스바 경로를 맞출 수 없었다.)
    wy = max(1, int(round(LEG_WIDTH_MM / (W / ny)))); lx = max(1, nx // 2); x0 = (nx - lx) // 2
    rows = (ny // 4, (3 * ny) // 4 - wy + 1)            # 두 단자의 y 위치, 다리는 번갈아 쓴다
    for k in range(n - 1):
        j = slice(rows[k % 2], rows[k % 2] + wy)
        a = 1 + k * nx + x0; b = 1 + (k + 1) * nx + x0
        rid[a:a + lx, j, nz] = n + k; rid[b:b + lx, j, nz] = n + k      # 두 다리(leg): 두 셀의 윗면 가운데
        rid[a:b + lx, j, nz + 1] = n + k                                  # 경간(span)
    names = [f"cell{i + 1:02d}" for i in range(n)] + [f"bus{k + 1:02d}" for k in range(n - 1)] + ["xlo", "xhi"]
    return dict(rid=rid, xs=xs, ys=ys, zs=zs, names=names, nx=nx, ny=ny, nz=nz, n=n)


def write_module_mesh(mesh_dir, G):
    """영역마다 polyMesh 와 mesh/regions.json. 맞닿은 영역의 면 짝은 pack3d._region_mesh 가 맞춘다."""
    n = G["n"]; real = 2 * n - 1
    regions, interfaces, seen = [], [], set()
    for r in range(real):
        m = pack3d._region_mesh(G, r)
        pack3d._write_polymesh(mesh_dir / G["names"][r] / "polyMesh", m)
        regions.append(dict(name=G["names"][r], n_cells=m["n_cells"], volume_m3=m["volume_m3"],
                            patches={pp["name"]: dict(nb=pp["nb"], area_m2=pp["area_m2"], faces=pp["n"]) for pp in m["patches"]}))
        for pp in m["patches"]:
            if 0 <= pp["nb"] < real and (pp["nb"], r) not in seen:
                seen.add((r, pp["nb"]))
                a, b = G["names"][r], G["names"][pp["nb"]]
                interfaces.append(dict(regions=[a, b], patches=[f"{a}_to_{b}", f"{b}_to_{a}"], faces=pp["n"], area_m2=pp["area_m2"]))
    manifest = dict(version=1, units="m", regions=[dict(name=r["name"], kind="solid", polyMesh=f"{r['name']}/polyMesh") for r in regions],
                    interfaces=[dict(regions=i["regions"], patches=i["patches"], faces=i["faces"]) for i in interfaces])
    mesh_dir.mkdir(parents=True, exist_ok=True)
    (mesh_dir / "regions.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return regions, interfaces


def module_case(p, G, regions, interfaces, rc_face, k_bus, bc_cell, bc_ends, reactions=None, initial_T=300.0,
                nail=None, nail_T=None, run=None, numerics=None):
    """케이스 dict. bc_cell(region 이름, 바깥 면적 비) → 셀 노출면 조건, bc_ends(region 이름, 'xlo'|'xhi') → 끝면 조건."""
    V = p["D"] * p["W"] * p["H"]
    regs = []
    for r in regions:
        nm = r["name"]
        if nm.startswith("cell"):
            mat = dict(rho=p["M"] / V, c=p["Cp"], kappa=[p["lam_x"], p["lam_y"], p["lam_z"]])
        else:
            mat = dict(rho=BRIDGE_RHO_C[0], c=BRIDGE_RHO_C[1], kappa=k_bus)
        pats = []
        for pn, pp in r["patches"].items():
            other = G["names"][pp["nb"]] if pp["nb"] >= 0 else None
            if other in ("xlo", "xhi"):
                pats.append(dict(match=pn, T=bc_ends(nm, other)))
            elif pn == "outer":
                pats.append(dict(match=pn, T=bc_cell(nm) if nm.startswith("cell") else dict(type="zeroGradient")))
        reg = dict(name=nm, material=mat, patches=pats)
        if reactions and nm.startswith("cell"):
            reg["reaction"] = "nail" if nm == nail else "cell"
            if nm == nail: reg["initialT"] = nail_T
        regs.append(reg)
    itf = []
    for i in interfaces:
        e = dict(regionA=i["regions"][0], patchA=i["patches"][0], regionB=i["regions"][1], patchB=i["patches"][1])
        if all(x.startswith("cell") for x in i["regions"]):
            e["Rc"] = rc_face
        itf.append(e)
    doc = dict(name="module", mesh=dict(regions="mesh/regions.json"), regions=regs, interfaces=itf,
               initial=dict(T=initial_T), run=run,
               numerics=numerics or dict(solver="PCG", preconditioner="DIC", tolerance=1e-9, maxIter=2000))
    if reactions: doc["reactions"] = reactions
    return doc


def _region_means_csv(path, names):
    """-csv 의 칸 온도 → 영역별 평균(셀 안 칸의 부피가 같으므로 산술 평균이 부피 평균)."""
    import csv
    acc = {}
    for row in csv.DictReader(open(path, encoding="utf-8")):
        a = acc.setdefault(row["region"], [0.0, 0])
        a[0] += float(row["T"]); a[1] += 1
    return {k: v[0] / v[1] for k, v in acc.items() if k in names}


def measure_g(p, cell_mm, rc_face, k_bus, work, q_watts=1.0, pre=None):
    """2-셀 정상 열전도: cell01 의 끝면으로 q_watts 를 넣고 cell02 의 끝면을 300 K 로 잡는다. 나머지 면은 단열.
    G = q / (T1_평균 - T2_평균), W/K. 셀 안 온도는 선형이라 1-노드의 Rx = D/(2 lam_x Ax) 와 같은 정의다."""
    G = module_grid(p, 2, cell_mm)
    work = pathlib.Path(work); work.mkdir(parents=True, exist_ok=True)
    regions, interfaces = write_module_mesh(work / "mesh", G)
    Ax = p["W"] * p["H"]
    ends = lambda nm, side: (dict(type="fixedFluxTemperature", q=q_watts / Ax) if side == "xlo" else dict(type="fixedValue", value=300.0))
    doc = module_case(p, G, regions, interfaces, rc_face, k_bus, lambda nm: dict(type="zeroGradient"), ends,
                      run=dict(steady=True), numerics=dict(solver="PCG", preconditioner="DIC", tolerance=1e-12, maxIter=20000))
    (work / "g.cht.jsonc").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    if pre is None:
        pre = pack3d.solver_command("auto")[0]
    r = subprocess.run(pre + ["g.cht.jsonc", "-csv", "g.csv"], cwd=work, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"보정 계산이 실패했습니다 (exit {r.returncode}): {r.stdout[-800:]} {r.stderr[-800:]}")
    m = _region_means_csv(work / "g.csv", ("cell01", "cell02"))
    return q_watts / (m["cell01"] - m["cell02"])


def calibrate(p, pr, G_star, cell_mm, root, pre=None):
    """3-D 모델의 셀 사이 컨덕턴스를 G* x G_inter,0 에 맞춘다(2 % 안, 목표 0.2 %).
    몸체 경로: lam_x 는 논문 값 그대로 두고 접촉 저항 Rc 로 G* x 1/(2Rx + Rcont) 를 맞춘다(G* = 1 이면 Rc = 1/h_int 그대로).
    부스바 경로: 다리 영역의 열전도율 k_bus 를 2-셀 정상 계산으로 맞춘다. 결과는 root/_calib/ 에 남겨 다시 쓴다."""
    Ax = p["W"] * p["H"]; Rx = (p["D"] / 2.0) / (p["lam_x"] * Ax)
    t_face = G_star * g_face(p, pr["h_int"]); target = G_star * g_inter0(p, pr)
    rc_face = Ax * (1.0 / t_face - 2.0 * Rx)
    if rc_face < 0.0:
        raise Stop(f"3-D 모델로는 G* = {G_star:g} 를 만들 수 없습니다: lam_x = {p['lam_x']:g} 인 셀 몸체만으로도 "
                   f"몸체 경로가 1/(2Rx) = {1.0 / (2.0 * Rx):.4f} W/K 를 넘지 못하는데, G* x 1/(2Rx + Rcont) = {t_face:.4f} W/K 가 "
                   f"필요합니다. 0d 엔진을 쓰세요.")
    key = (f"lx{p['lam_x']:g}_ly{p['lam_y']:g}_lz{p['lam_z']:g}_hi{pr['h_int']:g}_gb{pr['G_busbar']:g}_g{G_star:g}_c{cell_mm:g}"
           f"_D{p['D']:g}_W{p['W']:g}_H{p['H']:g}_leg{LEG_WIDTH_MM:g}_d{BRIDGE_DELTA_MM:g}")
    cache = pathlib.Path(root) / "_calib" / f"{key}.json"
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    G = module_grid(p, 2, cell_mm)
    d = BRIDGE_DELTA_MM * 1e-3
    k = G_star * pr["G_busbar"] * (p["D"] + 2 * d) / (LEG_WIDTH_MM * 1e-3 * d)   # 첫 추정: 길이 / 단면
    hist, t0 = [], time.time()
    for _ in range(8):
        g = measure_g(p, cell_mm, rc_face, k, cache.parent / key, pre=pre)
        hist.append(dict(k_bus=k, G_measured=g))
        if abs(g / target - 1.0) < 0.0005: break
        if len(hist) < 2:
            k *= (target - t_face) / max(g - t_face, 1e-6 * target)
            continue
        # 다리 경로는 셀 안 저항과 직렬: 1/(G - G_face) = R_s + c/k 를 마지막 두 점으로 맞추고 목표의 k 를 푼다
        (k1, g1), (k2, g2) = [(h["k_bus"], h["G_measured"]) for h in hist[-2:]]
        y1, y2 = 1.0 / max(g1 - t_face, 1e-12), 1.0 / max(g2 - t_face, 1e-12)
        c_ = (y2 - y1) / (1.0 / k2 - 1.0 / k1); r_s = y2 - c_ / k2
        y_t = 1.0 / (target - t_face)
        k = c_ / (y_t - r_s) if y_t > r_s and c_ > 0 else 2.0 * k
    out = dict(rc_face_m2KW=rc_face, k_bus_WmK=k, G_target_WK=target, G_measured_WK=g, error=g / target - 1.0,
               G_face_target_WK=t_face, iterations=hist, cell_mm=cell_mm, grid_per_cell=[G["nx"], G["ny"], G["nz"]],
               seconds=round(time.time() - t0, 1))
    if abs(out["error"]) > 0.02:
        raise Stop(f"보정이 2 % 안에 들지 않았습니다: {out}")
    cache.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def run_3d(pr, p, c, case_dir, stop_first=False, progress=None):
    """ofgpu-cht(또는 c["device"] 에 따라 CPU 엔진 cpu3d.py) 로 모듈을 푼다. 전파가 정해지면(stop_first) 또는 모든 셀이
    넘은 뒤 600 s 가 지나면 솔버를 멈춘다. 두 엔진은 같은 케이스 폴더 · 같은 명령 줄 · 같은 history.csv 를 쓴다."""
    d = pathlib.Path(case_dir); d.mkdir(parents=True, exist_ok=True)
    try:
        pre, device, gpu = pack3d.solver_command(c["device"])
    except (ValueError, RuntimeError) as e:
        raise Stop(str(e))
    print(f"3-D device: {device}", file=sys.stderr, flush=True)
    cal = calibrate(p, pr, c["G_star"], c["cell_size_mm"], d.parent, pre=pre)
    n = c["n_cells"]; G = module_grid(p, n, c["cell_size_mm"])
    regions, interfaces = write_module_mesh(d / "mesh", G)
    T0 = c["T0_C"] + KELVIN; D, W, H = p["D"], p["W"], p["H"]
    scale = {}
    for r in regions:
        if not r["name"].startswith("cell"): continue
        i = int(r["name"][4:]) - 1
        mesh_a = sum(pp["area_m2"] for pn, pp in r["patches"].items()
                     if pn == "outer" or (pp["nb"] >= 0 and G["names"][pp["nb"]] in ("xlo", "xhi")))
        true_a = 2 * D * H + 2 * D * W + (W * H if i in (0, n - 1) else 0.0)
        scale[r["name"]] = true_a / mesh_a                 # 다리 발자국만큼 줄어든 노출 면적을 h 로 메운다
    conv = lambda nm: dict(type="externalConvection", h=c["h_dis"] * scale[nm], TInf=T0)
    gate = c["gate"]; s0 = c["soc_limiter"]
    reactions = dict(cell=pack3d.reaction_block(pr["chem"], 0.0, kinetics=c["kinetics"], gate=gate, soc_limiter=s0, p=p),
                     nail=pack3d.reaction_block(pr["chem"], p["gamma"], kinetics=c["kinetics"], soc_limiter=s0, p=p))
    nail = f"cell{c['trigger_cell']:02d}"
    doc = module_case(p, G, regions, interfaces, cal["rc_face_m2KW"], cal["k_bus_WmK"], conv, lambda nm, side: conv(nm),
                      reactions=reactions, initial_T=T0, nail=nail, nail_T=c["trigger_C"] + KELVIN,
                      run=dict(steady=False, endTime=c["window_s"], deltaT=c["dt"]))
    (d / "module.cht.jsonc").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    hist = d / "module.history.csv"
    if hist.exists(): hist.unlink()
    cells = [f"cell{i + 1:02d}" for i in range(n)]
    reach, t_now, pos, quiet, killed = {}, 0.0, 0, None, None
    t0 = time.time()
    with open(d / "module.log", "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(pre + ["module.cht.jsonc", "-history", hist.name], cwd=d, stdout=fh, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            time.sleep(1.0)
            if not hist.exists(): continue
            with open(hist, encoding="utf-8") as hf:
                hf.seek(pos); chunk = hf.read(); cut = chunk.rfind("\n")
            if cut < 0: continue
            pos += len(chunk[:cut + 1].encode("utf-8"))
            for line in chunk[:cut].splitlines():
                q = line.split(",")
                if len(q) < 5 or not q[0].isdigit(): continue
                t_now = float(q[1])
                if q[2] in cells and q[2] not in reach and float(q[4]) - KELVIN >= c["judge_C"]: reach[q[2]] = t_now
            if progress: progress(t_now, c["window_s"], len(reach))
            if stop_first and any(k != nail for k in reach):
                # 몇 걸음 더 보고 멈춘다: 멈춘 자리의 마지막 걸음은 영역 일부만 적혀 버려지므로
                quiet = quiet or min(v for k, v in reach.items() if k != nail) + 20.0 * c["dt"]
                if t_now >= quiet: killed = "propagation decided"
            elif len(reach) == n:
                quiet = quiet or t_now + 600.0
                if t_now >= quiet: killed = "every cell crossed, 600 s more seen"
            if killed:
                proc.kill(); proc.wait(); break
    wall = time.time() - t0
    if killed:                                              # 멈춘 자리의 반쯤 쓴 줄은 버린다
        txt = hist.read_text(encoding="utf-8", errors="replace")
        hist.write_text(txt[:txt.rfind("\n") + 1], encoding="utf-8")
    if proc.returncode not in (0, None) and not killed:
        tail = "".join(open(d / "module.log", encoding="utf-8", errors="replace").readlines()[-12:])
        raise RuntimeError(f"{'ofgpu-cht' if gpu else 'cpu3d.py'} 가 실패했습니다 (exit {proc.returncode}).\n{tail}")
    t, names, Tm, Tx, Q, soc = pack3d.read_history(hist)
    idx = [names.index(nm) for nm in cells]
    rch = []
    for i in idx:
        k = np.nonzero(Tm[i] >= c["judge_C"])[0]
        rch.append(float(t[k[0]]) if len(k) else None)
    out = summary(c, pr, rch, [float(Tm[i].max()) for i in idx], t[-1], wall, t, Tm[idx], cells)
    if killed and (out["verdict"] != "propagated" if stop_first else out["reached"] < n):
        raise RuntimeError(f"멈춘 까닭({killed})과 남은 이력이 맞지 않습니다: {hist}")
    out.update(calibration=cal, gpu=gpu, device=device, solver_stopped=killed, T_local_peak_C=float(Tx[idx].max()),
               h_scale=scale, mesh_cells=int(sum(r["n_cells"] for r in regions)))
    return out


# ------------------------------------------------------------------ 한 번 계산 · 결과 파일
def case_dir(workdir, case):
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,60}", str(case or "")):
        raise Stop("case 이름은 영문 · 숫자 · 밑줄 · 하이픈만 씁니다 (예: ILASS_NMC_25C).")
    return pathlib.Path(workdir).resolve() / "cases" / case


def run_once(pr, p, c, d, stop_first=False, progress=None):
    if c["engine"] == "0d":
        return run_0d(pr, p, c, stop_first=stop_first)
    return run_3d(pr, p, c, d / f"run3d_{c['T0_C']:+.2f}C".replace("+", "p").replace("-", "m").replace(".", "_")
                  if stop_first else d / "run3d", stop_first=stop_first, progress=progress)


def write_outputs(d, s, figure=True):
    """요약 JSON(_ 로 시작하는 배열은 빼고), 셀 온도 이력 CSV, 그림."""
    d.mkdir(parents=True, exist_ok=True)
    t, T, names = s["_t"], s["_T"], s["_names"]
    np.savetxt(d / "history.csv", np.column_stack([t, T.T]), delimiter=",", fmt="%.6g",
               header="time_s," + ",".join(f"{nm}_C" for nm in names), comments="")
    out = {k: v for k, v in s.items() if not k.startswith("_")}
    out["files"] = dict(summary="summary.json", history="history.csv")
    if figure:
        try:
            import tr_pipeline
            title = (f"{s['preset']} · {s['engine']} · 보관 {s['T0_C']:+.1f} °C · G* {s['G_star']:g} · h {s['h_dis']:g} — "
                     + ("전파" if s["verdict"] == "propagated" else "차단"))
            tr_pipeline.fig_histories(d / "temperature.png", t, T, names, title, judge=s["judge_C"],
                                      reach=[s["t_cross_s"][nm] for nm in names])
            out["files"]["figure"] = "temperature.png"
        except Exception as e:                                       # noqa: BLE001 — 그림이 없어도 결과는 남긴다
            out["figure_error"] = str(e)
    (d / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return out


def run_module(workdir, case, preset, **kw):
    """조건 하나를 계산해 <workdir>/cases/<case>/ 에 summary.json · history.csv · temperature.png 를 쓴다."""
    pr, p, c = resolve(preset, **kw)
    d = case_dir(workdir, case)
    s = run_once(pr, p, c, d)
    return write_outputs(d, s)


def find_threshold(workdir, case, preset, lo, hi, tol=0.5, progress=None, **kw):
    """임계 보관 온도 T_cr 의 이분법. 두 논문의 정의: 전파가 아직 관측되는 가장 낮은 온도(hi 쪽 끝)와 차단되는 가장
    높은 온도(lo 쪽 끝) 사이. 한 번 한 번은 관통 셀 말고 한 셀이 판정 온도를 넘는 순간 멈춘다(그 뒤는 판정에 상관없다)."""
    kw.pop("T0_C", None)
    d = case_dir(workdir, case); d.mkdir(parents=True, exist_ok=True)
    lo, hi, tol = float(lo), float(hi), float(tol)
    if not (hi > lo and tol > 0): raise Stop("--threshold LO HI 는 LO < HI, --tol 은 0 보다 커야 합니다.")
    runs, t0, used = [], time.time(), []

    def prop(T):
        pr, p, c = resolve(preset, T0_C=T, **kw)
        s = run_once(pr, p, c, d, stop_first=True)
        if s.get("device"): used.append(s["device"])
        others = [v for k, v in s["T_peak_C"].items() if k != f"cell{c['trigger_cell']:02d}"]
        first = min((v for k, v in s["t_cross_s"].items() if v and k != f"cell{c['trigger_cell']:02d}"), default=None)
        runs.append(dict(T0_C=T, verdict=s["verdict"], t_first_neighbour_s=first, peak_neighbour_C=max(others),
                         t_sim_s=s["t_sim_s"], wall_s=s["wall_s"]))
        if progress: progress(len(runs), runs[-1])
        return s["verdict"] == "propagated", c
    ok_hi, c = prop(hi)
    if not ok_hi: raise Stop(f"{hi:+.2f} °C 에서도 전파되지 않습니다. HI 를 올리세요. ({runs})")
    if prop(lo)[0]: raise Stop(f"{lo:+.2f} °C 에서도 전파됩니다. LO 를 내리세요. ({runs})")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if prop(mid)[0]: hi = mid
        else: lo = mid
    keep = {k: c[k] for k in ("preset", "engine", "G_star", "h_dis", "soc0", "n_cells", "window_s", "judge_C", "trigger_cell",
                              "trigger_how", "G_inter0", "G_inter", "gate", "soc_limiter", "dt")}
    if c["engine"] == "3d": keep.update(kinetics=c["kinetics"], cell_size_mm=c["cell_size_mm"], device=used[-1] if used else None)
    out = dict(keep, kind="threshold", case=case, T_propagates_C=hi, T_arrested_C=lo, T_cr_C=hi, T_cr_mid_C=0.5 * (lo + hi),
               tol_K=tol, runs=sorted(runs, key=lambda r: r["T0_C"]), n_runs=len(runs), wall_s=round(time.time() - t0, 1),
               definition="T_cr = the coldest store temperature at which propagation is still observed (the bracket's warm end)")
    (d / "threshold.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return out


def main(argv=None):
    a = argparse.ArgumentParser(description="각형 셀 모듈 열폭주 전파 (ILASS / PSEP 프리셋, 0-D 또는 ofgpu-cht 3-D)")
    a.add_argument("--workdir", default="."); a.add_argument("--case", default=None)
    a.add_argument("--preset", default="ilass_nmc"); a.add_argument("--list-presets", action="store_true")
    a.add_argument("--T0", type=float, default=None, help="보관(초기 · 주위) 온도 °C")
    a.add_argument("--G-star", type=float, default=None); a.add_argument("--h-dis", type=float, default=None)
    a.add_argument("--soc0", type=float, default=None); a.add_argument("--n-cells", type=int, default=None)
    a.add_argument("--window", type=float, default=None, help="s"); a.add_argument("--judge", type=float, default=None, help="°C")
    a.add_argument("--trigger-cell", type=int, default=None); a.add_argument("--trigger-T", type=float, default=None, help="°C")
    a.add_argument("--trigger-rise", type=float, default=None, help="관통 셀을 T0 + 이 값(K)에서 시작 (PSEP 3.7 의 민감도)")
    a.add_argument("--engine", choices=("0d", "3d"), default=None); a.add_argument("--kinetics", choices=("regionMean", "cell"), default=None)
    a.add_argument("--device", choices=("auto", "gpu", "cpu"), default=None,
                   help="3d 를 풀 장치: auto(기본 — GPU 가 있으면 GPU, 없으면 CPU) · gpu(ofgpu-cht) · cpu(cpu3d.py, numpy/scipy)")
    a.add_argument("--cell-size", type=float, default=None, help="3d 격자 칸 크기 mm"); a.add_argument("--dt", type=float, default=None)
    a.add_argument("--threshold", type=float, nargs=2, metavar=("LO", "HI"), default=None); a.add_argument("--tol", type=float, default=0.5)
    o = a.parse_args(argv)
    if o.list_presets:
        for nm in list_presets(): print(nm, "-", load_preset(nm)["title"])
        return 0
    kw = dict(T0_C=o.T0, G_star=o.G_star, h_dis=o.h_dis, soc0=o.soc0, n_cells=o.n_cells, window_s=o.window, judge_C=o.judge,
              trigger_cell=o.trigger_cell, T_trigger_C=o.trigger_T, trigger_rise_K=o.trigger_rise, engine=o.engine,
              kinetics=o.kinetics, cell_size_mm=o.cell_size, dt=o.dt, device=o.device)
    try:
        if o.threshold:
            case = o.case or f"{o.preset}_threshold"
            r = find_threshold(o.workdir, case, o.preset, o.threshold[0], o.threshold[1], o.tol,
                               progress=lambda k, run: print(f"  run {k}: {run['T0_C']:+8.3f} C  {run['verdict']}  "
                                                             f"({run['wall_s']:.1f} s)", flush=True), **kw)
            print(f"T_cr {r['T_cr_C']:+.3f} C: propagates at {r['T_propagates_C']:+.3f}, arrested at {r['T_arrested_C']:+.3f} "
                  f"({r['n_runs']} runs, {r['wall_s']:.0f} s)")
        else:
            case = o.case or f"{o.preset}_{(o.T0 if o.T0 is not None else 25.0):+.0f}C".replace("+", "p").replace("-", "m")
            r = run_module(o.workdir, case, o.preset, **kw)
            print(json.dumps({k: r[k] for k in ("verdict", "reached", "t_cross_s", "t_complete_s", "T_peak_C", "wall_s", "device") if k in r},
                             ensure_ascii=False, default=float))
    except Stop as e:
        print("error:", e, file=sys.stderr); return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
