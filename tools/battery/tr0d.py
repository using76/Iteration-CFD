#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
# Source-available, not Open Source. See LICENSE at the repository root.
# No GPL-licensed source was consulted.
"""0-D(집중정수) 열폭주 전파 모델 — Bugryniec & Brown, J. Energy Storage 143 (2026) 119679 의 식 (4)-(18).
셀 하나 = 온도 1개 + 반응 진행 변수 6개. 직렬 스택의 이웃 셀과는 G_inter, 주변과는 G_amb 로 열을 주고받는다.
값의 출처: 논문 Table 1-4. 관통 셀 시작 온도(179 / 112 C)는 식 (18). 방열 계수 h_dis = 17.70 W/m2K 와 셀 사이
G_inter = 0.1151 W/K 는 이 교육 과정의 기본 조건이다(논문의 기준 사례는 25 W/m2K · 0.102 W/K — 아래 __main__ 의 예).

적분 방법 — Iterations CFD(ofgpu-cht)의 thermalRunaway 반응 열원과 같은 순서:
  (1) 반응: 셀마다 단열로 dt 동안 적분한다. 한 번에 오르는 온도가 dT_max 를 넘지 않게 잘게 나누고,
      반응물은 그 구간의 온도에서 닫힌 식으로 줄인다(남은 양보다 더 쓰지 않는다 → 낸 열의 합이 정확하다).
  (2) 전도: 반응이 올린 온도에서 시작해 셀 사이 · 주변과의 열교환을 음해법(implicit Euler)으로 한 걸음.
"""
import math, sys, time
import numpy as np

KB = 1.38e-23            # 논문의 R_gas (볼츠만 상수, Ea 는 J/입자)
CHEM = {
    "NMC": dict(A_pe=6.67e11, Ea_pe=2.03e-19, H_pe=3.140e5, cap_Ah=25.0, volt=3.7),
    "LFP": dict(A_pe=2.00e8, Ea_pe=3.62e-19, H_pe=1.947e5, cap_Ah=16.25, volt=3.2),
}
BASE = dict(
    A_sei=1.67e13, Ea_sei=2.24e-19, H_sei=2.570e5, c_sei0=0.15,
    A_ne=1.67e12, Ea_ne=2.24e-19, H_ne=1.714e6, c_ne0=0.75, t_sei0=0.033,
    c_pe0=0.04,
    A_ele=1.00e13, Ea_ele=1.75e-19, H_ele=7.200e5, c_ele0=1.0,
    A_ec=1.67e10, Ea_ec=1.40e-19, eta=0.12, gamma=0.51, soc0=1.0,
    m_ne=0.13, m_pe=0.29, m_ele=0.18,          # 0.72 kg 셀 안의 반응물 질량 (kg)
    M=0.72, Cp=1100.0,
    W=0.1480, H=0.0913, D=0.0265,
    lam_x=0.15, lam_y=30.0, lam_z=30.0,
)


HEAT_SCALE_REPORT = 1.085   # 분해 반응열 4개에 곱하는 배수. 이 교육 과정의 기본 조건에서 고른 보정값이다(논문 그대로는 1).
                            # 실험으로 검증한 값이 아니다. heat_scale=1 로 주면 논문의 값으로 계산한다.


def params(chem="NMC", heat_scale=HEAT_SCALE_REPORT, **over):
    p = dict(BASE); p.update(CHEM[chem]); p.update(over)
    for k in ("H_sei", "H_ne", "H_pe", "H_ele"):
        if k not in over: p[k] *= heat_scale
    p["H_ec"] = p["cap_Ah"] * p["volt"] * 3600.0
    p["T_trig_rise"] = p["gamma"] * p["H_ec"] / p["Cp"]      # 식 (18) — 논문 값 179 / 112 C 는 M 을 곱하지 않은 값이다
    return p


def specific(p):
    """셀 1 kg 당 값 — 3-D 해석의 반응 열원에 그대로 넣는 값."""
    M = p["M"]
    return dict(
        gasConstant=KB,
        sei=dict(A=p["A_sei"], Ea=p["Ea_sei"], H=p["H_sei"], massFraction=p["m_ne"] / M, c0=p["c_sei0"]),
        anode=dict(A=p["A_ne"], Ea=p["Ea_ne"], H=p["H_ne"], massFraction=p["m_ne"] / M, c0=p["c_ne0"], tSei0=p["t_sei0"]),
        cathode=dict(A=p["A_pe"], Ea=p["Ea_pe"], H=p["H_pe"], massFraction=p["m_pe"] / M, c0=p["c_pe0"]),
        electrolyte=dict(A=p["A_ele"], Ea=p["Ea_ele"], H=p["H_ele"], massFraction=p["m_ele"] / M, c0=p["c_ele0"]),
        short=dict(A=p["A_ec"], Ea=p["Ea_ec"], energy=p["H_ec"] / M, efficiency=p["eta"], soc0=p["soc0"]),
    )


def gate_value(T, gate):
    """SPEC-LIT (S163.12): 내부 단락 소모율에 곱하는 문(gate) 1/(1+exp(-(T-Tg)/w)). gate = (Tg [K], w [K])."""
    try:
        return 1.0 / (1.0 + math.exp(-(T - gate[0]) / gate[1]))
    except OverflowError:                    # 솔버(Rust)에서는 exp 가 inf 가 되어 0
        return 0.0


def limited_drain(se, ah, s0):
    """SPEC-LIT (S163.13): S1 (S1 + S0) = se (S1 + S0) - ah S1 의 0 이상인 근 — SOC 는 0 아래로 가지 않는다."""
    b = s0 - se + ah
    d = math.sqrt(b * b + 4.0 * se * s0)
    return 0.5 * (d - b) if b <= 0.0 else 2.0 * se * s0 / (b + d)


def react(T, s, dt, m, cp, gamma, dT_max=2.0, h_min=1e-9, gate=None, soc_limiter=None):
    """단열 반응 한 걸음. T (K), s = [c_sei, c_ne, t_sei, c_pe, c_ele, soc], m = specific(p), cp (J/kg K).
    돌려주는 값: 새 온도, 낸 열(J/kg). s 는 제자리에서 바뀐다. ofgpu-cht 의 reaction.rs 와 같은 식 · 같은 순서.
    gate = (Tg, w) [K] 이면 단락 소모율에 문을 곱하고, soc_limiter = S0 이면 [SOC > 0] 대신 S/(S+S0) 를 쓴다
    (PSEP 110043 의 두 보정, SPEC-LIT §163.12). 둘 다 None 이면 예전과 같은 계산이다."""
    R = m["gasConstant"]
    w_sei = m["sei"]["massFraction"] * m["sei"]["H"]; w_ne = m["anode"]["massFraction"] * m["anode"]["H"]
    w_pe = m["cathode"]["massFraction"] * m["cathode"]["H"]; w_el = m["electrolyte"]["massFraction"] * m["electrolyte"]["H"]
    w_sc = m["short"]["energy"] * (1.0 - m["short"]["efficiency"] - gamma)
    t0 = m["anode"]["tSei0"]
    rem = dt; h = dt; q = 0.0
    while rem > 0.0:
        rt = R * T
        k_sei = m["sei"]["A"] * math.exp(-m["sei"]["Ea"] / rt)
        k_ne = m["anode"]["A"] * math.exp(-m["anode"]["Ea"] / rt)
        k_pe = m["cathode"]["A"] * math.exp(-m["cathode"]["Ea"] / rt)
        k_el = m["electrolyte"]["A"] * math.exp(-m["electrolyte"]["Ea"] / rt)
        k_sc = m["short"]["A"] * math.exp(-m["short"]["Ea"] / rt)
        if gate is not None:
            k_sc = k_sc * gate_value(T, gate)
        c_sei, c_ne, t_sei, c_pe, c_el, soc = s
        while True:
            d_sei = -c_sei * math.expm1(-k_sei * h)                                   # 쓴 양(>= 0)
            d_ne = min(c_ne, t0 * math.log1p(k_ne * c_ne * h / t0 * math.exp(-t_sei / t0)))
            x = k_pe * h
            c_pe1 = 1.0 if x > 700.0 else c_pe * math.exp(x) / (1.0 - c_pe + c_pe * math.exp(x))
            d_pe = c_pe1 - c_pe                                                       # 생긴 양(>= 0)
            d_el = -c_el * math.expm1(-k_el * h)
            # 식 (16): 첫 항은 구간의 평균 농도로, 둘째 항은 지수로. SOC 는 0 에서 멈춘다.
            if soc_limiter is None:
                drain = k_sc * (1.0 - 0.5 * (c_pe + c_pe1)) * (c_ne - 0.5 * d_ne) * h if soc > 0.0 else 0.0
                soc1 = max(0.0, soc * math.exp(d_pe - d_ne) - drain)
            else:
                soc1 = limited_drain(soc * math.exp(d_pe - d_ne),
                                     k_sc * (1.0 - 0.5 * (c_pe + c_pe1)) * (c_ne - 0.5 * d_ne) * h, soc_limiter)
            dq = w_sei * d_sei + w_ne * d_ne + w_pe * d_pe + w_el * d_el + w_sc * (soc - soc1)
            dT = dq / cp
            if abs(dT) <= dT_max or h <= h_min: break
            h *= max(0.1, 0.8 * dT_max / abs(dT))
        s[0] = c_sei - d_sei; s[1] = c_ne - d_ne; s[2] = t_sei + d_ne; s[3] = c_pe1; s[4] = c_el - d_el; s[5] = soc1
        T += dT; q += dq; rem -= h
        if rem <= 1e-12 * dt: break
        h = min(rem, 2.0 * h if abs(dT) < 0.5 * dT_max else h)
    return T, q


def g_amb(p, h_dis, end=False):
    """주변으로 나가는 열 컨덕턴스(W/K): 면마다 셀 안 전도 저항 + 1/(h A) 를 직렬로."""
    Axz, Axy, Azy = p["D"] * p["H"], p["W"] * p["D"], p["W"] * p["H"]
    Ry = (p["W"] / 2) / (p["lam_y"] * Axz); Rz = (p["H"] / 2) / (p["lam_z"] * Axy); Rx = (p["D"] / 2) / (p["lam_x"] * Azy)
    g = 2 / (Ry + 1 / (h_dis * Axz)) + 2 / (Rz + 1 / (h_dis * Axy))
    if end: g += 1 / (Rx + 1 / (h_dis * Azy))
    return g


def run_stack(chem="NMC", T0_C=25.0, n_cells=6, h_dis=17.70, G_inter=0.1151, t_end=None, T_trigger_C=None,
              judge_C=200.0, dt=0.5, dT_max=2.0, record_dt=None, stop_when_done=True, gate=None, soc_limiter=None,
              stop_first=False, **over):
    """직렬 n 셀 스택. 1번 셀이 관통 셀(시작 온도 = 트리거 온도, gamma = 0.51), 나머지는 T0. 주변 온도 = T0.
    gate = (Tg, w) [K]: 관통 셀이 아닌 셀의 단락에 문을 단다. soc_limiter = S0: 모든 셀의 단락에 S/(S+S0) 를 쓴다.
    stop_first: 관통 셀 말고 한 셀이라도 판정 온도를 넘으면 그 자리에서 멈춘다(전파 여부만 볼 때).
    돌려주는 값: (요약 dict, 기록 시각 배열, 셀 온도[C] 배열(n, 기록 수))."""
    p = params(chem, **over); m = specific(p)
    T0 = T0_C + 273.15
    trig = (T_trigger_C if T_trigger_C is not None else 25.0 + p["T_trig_rise"]) + 273.15
    n = n_cells
    C = p["M"] * p["Cp"]
    Gamb = np.array([g_amb(p, h_dis, end=(i == 0 or i == n - 1)) for i in range(n)])
    # 전도 한 걸음: (C/dt + L) T1 = C/dt T* + Gamb T0  — L 은 셀 사이 + 주변 컨덕턴스 행렬
    L = np.diag(Gamb.copy())
    for i in range(n - 1):
        L[i, i] += G_inter; L[i + 1, i + 1] += G_inter; L[i, i + 1] -= G_inter; L[i + 1, i] -= G_inter
    Minv = np.linalg.inv(np.eye(n) * C / dt + L)
    T = np.full(n, T0); T[0] = trig
    S = [[p["c_sei0"], p["c_ne0"], p["t_sei0"], p["c_pe0"], p["c_ele0"], p["soc0"]] for _ in range(n)]
    gam = [p["gamma"]] + [0.0] * (n - 1)
    if t_end is None: t_end = 12000.0 if T0_C > -40 else 60000.0
    rec = record_dt or max(dt, t_end / 4000.0)
    ts, Ts = [0.0], [T.copy() - 273.15]
    reach = [0.0 if T[i] - 273.15 >= judge_C else None for i in range(n)]
    Tmax = T.copy()
    wall = time.time(); t = 0.0; nsteps = int(round(t_end / dt)); next_rec = rec; quiet_after = None
    gates = [None] + [gate] * (n - 1)
    for k in range(nsteps):
        for i in range(n):
            T[i], _ = react(T[i], S[i], dt, m, p["Cp"], gam[i], dT_max, gate=gates[i], soc_limiter=soc_limiter)
        Tmax = np.maximum(Tmax, T)
        T = Minv @ (C / dt * T + Gamb * T0)
        t = (k + 1) * dt
        for i in range(n):
            if reach[i] is None and T[i] - 273.15 >= judge_C: reach[i] = t
        if t >= next_rec - 1e-9:
            ts.append(t); Ts.append(T.copy() - 273.15); next_rec += rec
        if stop_first and any(r is not None for r in reach[1:]):
            break
        if stop_when_done:
            if all(r is not None for r in reach):
                quiet_after = quiet_after or t + 600.0          # 다 번지면 10분 더 보고 끝낸다
                if t >= quiet_after: break
            elif t > 600.0 and T.max() - T0 < 5.0:               # 다 식었으면 더 볼 것이 없다
                break
    done = [r for r in reach if r is not None]
    out = dict(chem=chem, T0_C=T0_C, n_cells=n, h_dis=h_dis, G_inter=G_inter, trigger_C=trig - 273.15, dt=dt,
               reached=len(done), t_reach_s=reach, t_complete_s=(max(done) if len(done) == n else None),
               T_max_C=[float(v) - 273.15 for v in Tmax], t_sim_s=t, wall_s=time.time() - wall)
    if len(done) == n and n > 1: out["interval_s"] = (max(done) - reach[0]) / (n - 1)
    return out, np.array(ts), np.array(Ts).T


def critical_temperature(chem="NMC", lo=-120.0, hi=25.0, tol=0.5, **kw):
    """전파가 막히기 시작하는 초기(=주변) 온도를 이분법으로 찾는다. hi 에서는 전파, lo 에서는 차단이어야 한다."""
    def full(Tc): return run_stack(chem, Tc, **kw)[0]["t_complete_s"] is not None
    if not full(hi) or full(lo): return None
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if full(mid): hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)


if __name__ == "__main__":
    chem = sys.argv[1] if len(sys.argv) > 1 else "NMC"
    temps = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [25, -60, -63, -64, -80, -100]
    kw = {}
    for a in sys.argv[3:]:
        k, v = a.split("="); kw[k] = float(v) if k != "n_cells" else int(v)
    # 논문 기준 사례: python tr0d.py NMC 25 heat_scale=1 h_dis=25 G_inter=0.102
    for T0 in temps:
        o, t, T = run_stack(chem, T0, **kw)
        tc = f"{o['t_complete_s']:.0f} s" if o["t_complete_s"] else "-"
        iv = f"{o['interval_s']:.0f}" if "interval_s" in o else "-"
        print(f"{chem} T0={T0:+6.1f} C  reached {o['reached']}/{o['n_cells']}  complete {tc:>9}  interval {iv:>5}  "
              f"Tmax cell1 {o['T_max_C'][0]:.0f}  others max {max(o['T_max_C'][1:]):.0f}  ({o['wall_s']:.1f} s wall)", flush=True)


def run_network(chem, T0_C, C_cell, G, Gamb, cp, nail=0, t_end=3000.0, dt=0.5, dT_max=2.0, judge_C=200.0, **over):
    """셀 n 개의 일반 열저항 네트워크(셀 = 온도 1개). G: (n, n) 셀 사이 컨덕턴스 W/K, Gamb: (n,) 주변으로 W/K,
    C_cell: 셀 열용량 J/K, cp: J/kg K. 반응은 셀 1 kg 당 값으로 계산한다(팩의 '셀 평균 온도 반응' 극한)."""
    p = params(chem, **over); m = specific(p)
    n = len(Gamb); T0 = T0_C + 273.15
    trig = 25.0 + p["T_trig_rise"] + 273.15
    L = np.diag(np.asarray(Gamb, float) + G.sum(axis=1)) - G
    Minv = np.linalg.inv(np.eye(n) * C_cell / dt + L)
    T = np.full(n, T0); T[nail] = trig
    S = [[p["c_sei0"], p["c_ne0"], p["t_sei0"], p["c_pe0"], p["c_ele0"], p["soc0"]] for _ in range(n)]
    gam = [p["gamma"] if i == nail else 0.0 for i in range(n)]
    reach = [0.0 if i == nail else None for i in range(n)]
    Tmax = T.copy()
    for k in range(int(round(t_end / dt))):
        for i in range(n):
            T[i], _ = react(T[i], S[i], dt, m, cp, gam[i], dT_max)
        Tmax = np.maximum(Tmax, T)
        T = Minv @ (C_cell / dt * T + np.asarray(Gamb) * T0)
        t = (k + 1) * dt
        for i in range(n):
            if reach[i] is None and T[i] - 273.15 >= judge_C: reach[i] = t
        Tmax = np.maximum(Tmax, T)
    done = [r for r in reach if r is not None]
    return dict(reached=len(done), t_reach_s=reach, t_complete_s=(max(done) if len(done) == n else None),
                T_max_C=[float(v) - 273.15 for v in Tmax])
