#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
# Source-available, not Open Source. See LICENSE at the repository root.
# No GPL-licensed source was consulted.
"""실습 환경 시험. python tools/battery/check.py [stack|solver]

stack   1부의 0-D 계산이 되는지 (NMC 6셀 · +25 °C, 끝 셀 도달 약 957 s)
solver  2부의 3-D 솔버(ofgpu-cht)가 이 PC 의 그래픽 카드에서 도는지 (같은 문제를 솔버로 풀어 0-D 와 견준다)
"""
import os, pathlib, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tr_pipeline as P

what = sys.argv[1] if len(sys.argv) > 1 else "stack"
ws = tempfile.mkdtemp(prefix="battery_check_")
try:
    if what == "stack":
        r = P.run_stack(ws, "CHECK", "NMC", 25.0)
        print(f"0-D 계산: 끝 셀 도달 {r['t_complete_s']:.0f} s (기대값 약 957 s)")
        ok = r["t_complete_s"] is not None and abs(r["t_complete_s"] - 957.0) < 5.0
    else:
        r = P.verify_solver(ws, "CHECK", "NMC", 25.0)
        print(f"3-D 솔버: 끝 셀 도달 {r['t_complete_cfd_s']} s · 0-D {r['t_complete_0d_s']} s · {r['gpu']} · {r['seconds']:.0f} 초")
        ok = r["same_cells"] and r["max_diff_s"] is not None and r["max_diff_s"] <= 1.0
    print("통과" if ok else "확인 필요")
    sys.exit(0 if ok else 1)
except Exception as e:                                       # noqa: BLE001
    print("실패:", e)
    sys.exit(1)
