#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
# Source-available, not Open Source. See LICENSE at the repository root.
# No GPL-licensed source was consulted.
"""실습 환경 시험. python tools/battery/check.py [stack|solver [--device auto|gpu|cpu]|cpu3d]

stack   1부의 0-D 계산이 되는지 (NMC 6셀 · +25 °C, 끝 셀 도달 약 957 s)
solver  2부의 3-D 솔버가 이 PC 에서 도는지 (같은 문제를 3-D 로 풀어 0-D 와 견준다). --device 를 주지 않으면 auto:
        NVIDIA GPU 가 있으면 ofgpu-cht, 없으면 CPU 엔진(cpu3d.py, numpy/scipy). 쓴 장치를 출력한다.
cpu3d   CPU 엔진과 GPU 솔버가 같은 답을 내는지 (solver 와 같은 문제를 두 장치로 풀어 셀별 도달 시각을 견준다).
        GPU 가 없는 PC 에서는 CPU 쪽만 푼다.
"""
import os, pathlib, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tr_pipeline as P
import pack3d

args = sys.argv[1:]
what = args[0] if args else "stack"
device = "auto"
if "--device" in args:
    i = args.index("--device")
    device = args[i + 1] if i + 1 < len(args) else ""
ws = tempfile.mkdtemp(prefix="battery_check_")
try:
    if what == "stack":
        r = P.run_stack(ws, "CHECK", "NMC", 25.0)
        print(f"0-D 계산: 끝 셀 도달 {r['t_complete_s']:.0f} s (기대값 약 957 s)")
        ok = r["t_complete_s"] is not None and abs(r["t_complete_s"] - 957.0) < 5.0
    elif what == "cpu3d":
        rows = {}
        try:
            pack3d.solver_command("gpu")
            devs = ("gpu", "cpu")
        except RuntimeError as e:
            print(f"GPU 없음 — CPU 쪽만 풉니다 ({e})")
            devs = ("cpu",)
        for dv in devs:
            r = P.verify_solver(ws, f"CHECK_{dv}", "NMC", 25.0, device=dv)
            rows[dv] = r
            print(f"{dv}: {r['device']} · {r['seconds']:.1f} 초 · 셀별 도달 시각 [s] {r['t_reach_cfd_s']}")
        r = rows["cpu"]
        ok = r["same_cells"] and r["max_diff_s"] is not None and r["max_diff_s"] <= 1.0          # CPU 엔진 대 0-D
        if "gpu" in rows:
            a, b = rows["gpu"]["t_reach_cfd_s"], r["t_reach_cfd_s"]
            same = all((x is None) == (y is None) for x, y in zip(a, b))
            diff = max((abs(x - y) for x, y in zip(a, b) if x is not None and y is not None), default=0.0)
            print(f"CPU 대 GPU: 셀별 도달 시각 차이 최대 {diff:g} s (허용: 기록 간격 {r['dt']} s)")
            ok = ok and same and diff <= r["dt"]
    else:
        r = P.verify_solver(ws, "CHECK", "NMC", 25.0, device=device)
        print(f"3-D 솔버: 끝 셀 도달 {r['t_complete_cfd_s']} s · 0-D {r['t_complete_0d_s']} s · 장치 {r['device']} · {r['seconds']:.0f} 초")
        ok = r["same_cells"] and r["max_diff_s"] is not None and r["max_diff_s"] <= 1.0
    print("통과" if ok else "확인 필요")
    sys.exit(0 if ok else 1)
except Exception as e:                                       # noqa: BLE001
    print("실패:", e)
    sys.exit(1)
