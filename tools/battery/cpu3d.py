#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
# Source-available, not Open Source. See LICENSE at the repository root.
# No GPL-licensed source was consulted.
"""ofgpu-cht 의 CPU 판 — 이 교육 과정의 3-D 열폭주 케이스를 numpy/scipy 로 푼다(NVIDIA GPU 가 없는 PC 용).

    python cpu3d.py <case.cht.jsonc> [-csv <out.csv>] [-history <out.csv>]
                    [-snapshots <dir> -snapshotInterval <seconds>]

명령 줄도, 읽는 케이스 파일과 격자도, 쓰는 파일(이름 · 열 · 단위)도 ofgpu-cht 와 같다. 그래서 pack3d.py · module.py ·
tr_pipeline.py 가 쓴 케이스 폴더를 그대로 풀고, 결과를 읽는 쪽은 아무것도 바뀌지 않는다(케이스 하나, 엔진 둘).

푸는 문제는 ofgpu-cht 가 푸는 것과 같은 이산 문제다(SPEC-LIT §46, §47, §98.1, §163):
  - 격자: 영역마다 축에 나란한 상자 칸(복셀) — mesh/regions.json 의 polyMesh 또는 케이스의 bounds 블록.
  - 면 컨덕턴스: 한쪽 칸에서 본 Dhat = (E.E)/(E.d), E = K Sf (S46.4), 안쪽 면은 두 쪽의 직렬 (S46.2).
  - 접촉 면: h_G = 1/(1/C_A + Rc + 1/C_B), 두 쪽 모두 A 쪽 면적 (S47.4, S47.9). 짝은 면 중심이 같은 면끼리.
  - 바깥 면: externalConvection 은 h C/(h + C) (S98.1), fixedValue 는 C, fixedFluxTemperature 는 q, zeroGradient 는 0.
  - 시간: 음해 오일러(implicit Euler) 한 걸음에 선형 계 한 번. 계수 행렬이 바뀌지 않으므로 한 번 LU 분해하고
    걸음마다 앞뒤 대입만 한다(직접 풀이 — GPU 의 PCG 허용 오차 1e-9 보다 정확하다). f64.
  - 반응: 걸음 머리의 온도에서 단열로 dt 를 적분하고(부분 걸음 maxTemperatureStep, S163.7), 낸 열을 rho q/dt 로
    전도 걸음에 넣는다(S163.8). kinetics regionMean 은 영역의 부피 평균 온도로 상태 한 벌(S163.11), cell 은 칸마다.
    shortCircuitGate · socLimiter (S163.12, S163.13) 도 같은 식 · 같은 순서다(rust/src/cht/reaction.rs 를 옮겼다).
이 엔진이 하지 않는 항목(유체 영역, 곡선 물성, 열원, 복사, 응력, 비직교 격자 ...)은 이름을 대고 거절한다.
scipy 는 이 엔진을 돌릴 때만 부른다. 없으면 'pip install scipy' 를 안내한다.
"""
import json, math, os, pathlib, re, sys, time
import numpy as np

DEVICE_LABEL = "cpu (numpy/scipy)"
H_MIN = 1.0e-9                         # reaction.rs 의 가장 짧은 부분 걸음, s
RESIDUAL_LIMIT = 1.0e-10               # S46.7 의 비등방 잔차 한계 (cht.rs ANISOTROPY_RESIDUAL_LIMIT)

USAGE = """python cpu3d.py <case.cht.jsonc> [-csv <out.csv>] [-history <out.csv>]
                [-snapshots <dir> -snapshotInterval <seconds>]
ofgpu-cht 와 같은 명령 줄 · 같은 출력의 CPU 엔진 (numpy/scipy, 직접 풀이)."""


class Refused(Exception):
    """이 엔진이 풀지 않는 케이스 — 무엇이 문제인지 이름을 댄다."""


def require_scipy():
    """scipy 가 없으면 안내와 함께 멈춘다(3-D CPU 엔진만 scipy 가 필요하다)."""
    try:
        import scipy.sparse, scipy.sparse.linalg  # noqa: F401
    except ImportError as e:
        raise RuntimeError("3-D 를 CPU 로 풀려면 scipy 가 필요합니다: 'pip install scipy' 로 설치한 뒤 다시 실행하세요. "
                           f"({e})") from e


# ------------------------------------------------------------------ Rust 의 숫자 모양
def rexp(x, p):
    """Rust 의 {:.pe} — 지수에 + 와 앞자리 0 을 쓰지 않는다 (1.000000e3, 2.5e-7)."""
    x = float(x)
    if not math.isfinite(x):
        return "NaN" if x != x else ("inf" if x > 0 else "-inf")
    m, e = f"{x:.{p}e}".split("e")
    return f"{m}e{int(e)}"


# ------------------------------------------------------------------ 케이스 읽기
def _keys(d, allowed, path):
    if not isinstance(d, dict):
        raise Refused(f"{path}: 객체여야 합니다")
    bad = sorted(set(d) - set(allowed))
    if bad:
        raise Refused(f"{path}: {', '.join(bad)} 는 CPU 엔진(cpu3d.py)이 풀지 않는 항목입니다 "
                      f"(이 엔진이 읽는 항목: {', '.join(allowed)}). GPU 의 ofgpu-cht 로 푸세요.")


def _num(v, path):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise Refused(f"{path}: 숫자여야 합니다 (CPU 엔진은 곡선 · 표를 풀지 않습니다): {v!r}")
    return float(v)


def _strip_jsonc(text):
    """// 와 /* */ 주석을 지운다(문자열 안은 그대로)."""
    out, i, n, s = [], 0, len(text), None
    while i < n:
        ch = text[i]
        if s:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1]); i += 2; continue
            if ch == s: s = None
            i += 1; continue
        if ch == '"':
            s = ch; out.append(ch); i += 1; continue
        if text.startswith("//", i):
            j = text.find("\n", i); i = n if j < 0 else j; continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2); i = n if j < 0 else j + 2; continue
        out.append(ch); i += 1
    return "".join(out)


def _read_foam_list(path):
    """pack3d._write_list 가 쓴 ascii 목록의 본문 (개수, 본문 문자열)."""
    text = pathlib.Path(path).read_text(encoding="utf-8")
    head = text.find("}")
    if head < 0 or "format      ascii" not in text[:head + 1] and "ascii" not in text[:head + 1]:
        raise Refused(f"{path}: ascii polyMesh 파일이 아닙니다")
    m = re.search(r"\n\s*(\d+)\s*\n\(", text[head:])
    if not m:
        raise Refused(f"{path}: 목록의 개수를 찾지 못했습니다")
    n = int(m.group(1))
    start = head + m.end()
    end = text.rfind(")")
    return n, text[start:end]


def read_polymesh(d):
    """영역 하나의 polyMesh (points, faces, owner, neighbour, boundary) → 칸 · 면 기하."""
    d = pathlib.Path(d)
    n, body = _read_foam_list(d / "points")
    pts = np.array(body.replace("(", " ").replace(")", " ").split(), dtype=float).reshape(n, 3)
    n, body = _read_foam_list(d / "faces")
    counts = re.findall(r"(\d+)\(", body)
    if len(counts) != n or any(c != "4" for c in counts):
        raise Refused(f"{d / 'faces'}: 사각형 면만 풉니다 (상자 칸 격자)")
    faces = np.array(re.sub(r"\d+\(", " ", body).replace(")", " ").split(), dtype=np.int64).reshape(n, 4)
    n, body = _read_foam_list(d / "owner")
    owner = np.array(body.split(), dtype=np.int64)
    n2, body = _read_foam_list(d / "neighbour")
    neigh = np.array(body.split(), dtype=np.int64) if n2 else np.zeros(0, np.int64)
    btext = (d / "boundary").read_text(encoding="utf-8")
    patches = []
    for m in re.finditer(r"(\S+)\s*\{([^}]*)\}", btext[btext.find("}") + 1:]):
        body = m.group(2)
        nf = re.search(r"nFaces\s+(\d+)\s*;", body); sf = re.search(r"startFace\s+(\d+)\s*;", body)
        if not (nf and sf):
            continue
        patches.append((m.group(1), int(nf.group(1)), int(sf.group(1))))
    # 면 기하: 사각형의 중심과 면적 벡터 (평면 사각형이면 정확하다)
    P = pts[faces]                                            # (nf, 4, 3)
    cf = P.mean(axis=1)
    sf = 0.5 * np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
    n_cells = int(max(owner.max(), neigh.max() if neigh.size else -1)) + 1
    nin = neigh.size
    # 칸 중심: 여섯 면 중심의 평균 (상자에서 정확), 부피: 발산 정리
    cnt = np.bincount(owner, minlength=n_cells) + np.bincount(neigh, minlength=n_cells)
    if np.any(cnt != 6):
        raise Refused(f"{d}: 면이 6 개가 아닌 칸이 있습니다 — 상자 칸(복셀) 격자만 풉니다")
    cc = np.zeros((n_cells, 3))
    for a in range(3):
        cc[:, a] = (np.bincount(owner, weights=cf[:, a], minlength=n_cells)
                    + np.bincount(neigh, weights=cf[:nin, a], minlength=n_cells)) / 6.0
    fv = np.einsum("ij,ij->i", cf, sf) / 3.0
    vol = np.bincount(owner, weights=fv, minlength=n_cells) - np.bincount(neigh, weights=fv[:nin], minlength=n_cells)
    bpatch = {}
    for name, nf, st in patches:
        bpatch[name] = np.arange(st, st + nf) - nin           # 경계 면 번호 (0 부터)
    nb = faces.shape[0] - nin
    return dict(n_cells=n_cells, c=cc, v=vol,
                owner=owner[:nin], neigh=neigh, sf=sf[:nin], cf=cf[:nin],
                b_cell=owner[nin:], b_sf=sf[nin:], b_cf=cf[nin:], patches=bpatch, n_b=nb)


def block_mesh(blk, path):
    """케이스의 bounds 블록(축에 나란한 상자, 고른 칸) → 칸 · 면 기하."""
    _keys(blk, ("bounds", "cells", "boundaries"), path)
    lo = np.array([_num(v, f"{path}/bounds/min") for v in blk["bounds"]["min"]])
    hi = np.array([_num(v, f"{path}/bounds/max") for v in blk["bounds"]["max"]])
    nx, ny, nz = (int(v) for v in blk["cells"])
    b = blk["boundaries"]
    _keys(b, ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"), f"{path}/boundaries")
    n = (nx, ny, nz)
    h = (hi - lo) / np.array(n, float)
    I, J, K = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    idx = I + nx * (J + ny * K)                               # blockgen 의 번호: i 가 가장 빠르다 (cells.csv · -csv 의 차례)
    cc = np.stack([lo[0] + (I.ravel() + 0.5) * h[0], lo[1] + (J.ravel() + 0.5) * h[1], lo[2] + (K.ravel() + 0.5) * h[2]], axis=1)
    cc = cc[np.argsort(idx.ravel())]
    ncell = nx * ny * nz
    vol = np.full(ncell, h[0] * h[1] * h[2])
    area = (h[1] * h[2], h[0] * h[2], h[0] * h[1])
    own, nei, sfs, cfs = [], [], [], []
    ijk = (I, J, K)
    for a in range(3):
        sl = [slice(None)] * 3; sl[a] = slice(0, n[a] - 1); sl = tuple(sl)
        sr = [slice(None)] * 3; sr[a] = slice(1, n[a]); sr = tuple(sr)
        o, q = idx[sl].ravel(), idx[sr].ravel()
        own.append(o); nei.append(q)
        s = np.zeros((o.size, 3)); s[:, a] = area[a]; sfs.append(s)
        c = cc[o].copy(); c[:, a] += 0.5 * h[a]; cfs.append(c)
    bc, bsf, bcf, patches, start = [], [], [], {}, 0
    for a, (lo_name, hi_name) in enumerate(((b["xmin"], b["xmax"]), (b["ymin"], b["ymax"]), (b["zmin"], b["zmax"]))):
        for side, name in ((-1, lo_name), (1, hi_name)):
            sel = [slice(None)] * 3; sel[a] = 0 if side < 0 else n[a] - 1
            cells = idx[tuple(sel)].ravel()
            s = np.zeros((cells.size, 3)); s[:, a] = side * area[a]
            c = cc[cells].copy(); c[:, a] += side * 0.5 * h[a]
            bc.append(cells); bsf.append(s); bcf.append(c)
            patches.setdefault(name, []).append(np.arange(start, start + cells.size)); start += cells.size
    return dict(n_cells=ncell, c=cc, v=vol, owner=np.concatenate(own), neigh=np.concatenate(nei),
                sf=np.concatenate(sfs), cf=np.concatenate(cfs), b_cell=np.concatenate(bc), b_sf=np.concatenate(bsf),
                b_cf=np.concatenate(bcf), patches={k: np.concatenate(v) for k, v in patches.items()}, n_b=start)


STAGE_KEYS = ("A", "Ea", "H", "massFraction", "c0")


def lower_reaction(name, doc, path):
    """케이스의 thermalRunaway 블록 → reaction.rs 의 ThermalRunaway 와 같은 수 (S163.8 의 거절과 함께)."""
    _keys(doc, ("thermalRunaway",), path)
    tr = doc["thermalRunaway"]; p = f"{path}/thermalRunaway"
    _keys(tr, ("gasConstant", "sei", "anode", "cathode", "electrolyte", "short", "maxTemperatureStep", "kinetics",
               "shortCircuitGate", "socLimiter"), p)

    def pos(v, what):                                       # reaction.rs validate 의 pos: 양의 유한한 수
        if not (v > 0 and math.isfinite(v)):
            raise Refused(f"{p}/{what} = {v} 는 양의 유한한 수여야 합니다 (SPEC-LIT 163.8)")
        return v
    st = {}
    for k in ("sei", "anode", "cathode", "electrolyte"):
        _keys(tr[k], STAGE_KEYS + (("tSei0",) if k == "anode" else ()), f"{p}/{k}")
        s = {kk: _num(tr[k][kk], f"{p}/{k}/{kk}") for kk in STAGE_KEYS}
        if not 0.0 < s["massFraction"] <= 1.0:
            raise Refused(f"{p}/{k}/massFraction = {s['massFraction']} 는 (0, 1] 밖입니다 (SPEC-LIT 163.8)")
        pos(s["A"], f"{k}/A"); pos(s["Ea"], f"{k}/Ea")
        if not (s["H"] >= 0 and math.isfinite(s["H"]) and 0.0 <= s["c0"] <= 1.0):
            raise Refused(f"{p}/{k}: H 는 0 이상의 유한한 수, c0 는 [0, 1] 이어야 합니다 (SPEC-LIT 163.8)")
        st[k] = dict(a=s["A"], ea=s["Ea"], heat=s["massFraction"] * s["H"], c0=s["c0"])
    if not 0.0 < st["cathode"]["c0"] < 1.0:
        raise Refused(f"{p}/cathode/c0 = {st['cathode']['c0']} — 양극 반응은 c(1-c) 라 0 도 1 도 아닌 곳에서 시작합니다 (SPEC-LIT 163.8)")
    sc = tr["short"]
    _keys(sc, ("A", "Ea", "energy", "efficiency", "spent", "soc0"), f"{p}/short")
    spent = _num(sc.get("spent", 0.0), f"{p}/short/spent")
    eff = _num(sc["efficiency"], f"{p}/short/efficiency")
    energy = _num(sc["energy"], f"{p}/short/energy")
    if not (0 <= eff <= 1 and 0 <= spent <= 1 and energy > 0 and math.isfinite(energy) and 1.0 - eff - spent >= 0):
        raise Refused(f"{p}/short: efficiency · spent 는 [0, 1], 합은 1 이하, energy 는 양수여야 합니다 (SPEC-LIT 163.8)")
    pos(_num(sc["A"], f"{p}/short/A"), "short/A"); pos(_num(sc["Ea"], f"{p}/short/Ea"), "short/Ea")
    if not 0.0 <= _num(sc["soc0"], f"{p}/short/soc0") <= 1.0:
        raise Refused(f"{p}/short/soc0 = {sc['soc0']} 는 [0, 1] 밖입니다 (SPEC-LIT 163.8)")
    kin = tr.get("kinetics", "cell")
    if kin not in ("cell", "regionMean"):
        raise Refused(f'{p}/kinetics: "{kin}" is not one of [cell, regionMean] (SPEC-LIT 163.11)')
    gate = None
    if "shortCircuitGate" in tr:
        g = tr["shortCircuitGate"]; _keys(g, ("temperature", "width"), f"{p}/shortCircuitGate")
        gate = (_num(g["temperature"], f"{p}/shortCircuitGate/temperature"), _num(g["width"], f"{p}/shortCircuitGate/width"))
        if not (math.isfinite(gate[0]) and gate[1] > 0 and math.isfinite(gate[1])):
            raise Refused(f"{p}/shortCircuitGate: temperature 는 유한, width 는 양의 유한한 수여야 합니다 (SPEC-LIT 163.12)")
    s0 = None
    if "socLimiter" in tr:
        s0 = _num(tr["socLimiter"], f"{p}/socLimiter")
        if not (s0 > 0 and math.isfinite(s0)):
            raise Refused(f"{p}/socLimiter = {s0} 는 양의 유한한 수여야 합니다 (SPEC-LIT 163.12)")
    mts = pos(_num(tr.get("maxTemperatureStep", 2.0), f"{p}/maxTemperatureStep"), "maxTemperatureStep")
    R = pos(_num(tr["gasConstant"], f"{p}/gasConstant"), "gasConstant")
    t0 = pos(_num(tr["anode"]["tSei0"], f"{p}/anode/tSei0"), "anode/tSei0")
    return dict(name=name, R=R, sei=st["sei"], anode=st["anode"], cathode=st["cathode"], electrolyte=st["electrolyte"],
                t_sei0=t0, short_a=_num(sc["A"], f"{p}/short/A"), short_ea=_num(sc["Ea"], f"{p}/short/Ea"),
                short_heat=energy * (1.0 - eff - spent), soc0=_num(sc["soc0"], f"{p}/short/soc0"), mts=mts,
                region_mean=(kin == "regionMean"), gate=gate, soc_limiter=s0)


BC_KEYS = {"fixedValue": ("type", "value"), "zeroGradient": ("type",), "fixedFluxTemperature": ("type", "q"),
           "externalConvection": ("type", "h", "TInf")}


def load_case(case_path):
    """케이스 파일 → 푸는 데 필요한 것 전부. 이 엔진이 하지 않는 항목은 Refused."""
    case_path = pathlib.Path(case_path)
    root = case_path.parent
    try:
        doc = json.loads(_strip_jsonc(case_path.read_text(encoding="utf-8")))
    except json.JSONDecodeError as e:
        raise Refused(f"{case_path}: JSON 으로 읽지 못했습니다: {e}") from e
    _keys(doc, ("name", "mesh", "regions", "interfaces", "reactions", "initial", "run", "numerics"), "case")
    run = doc["run"]; _keys(run, ("steady", "mode", "endTime", "deltaT"), "run")
    if run.get("mode", "thermal") != "thermal":
        raise Refused(f"run/mode: \"{run['mode']}\" — CPU 엔진은 열전도(thermal)만 풉니다")
    steady = bool(run.get("steady", False))
    num = doc.get("numerics", {}); _keys(num, ("solver", "preconditioner", "tolerance", "maxIter", "nNonOrthogonalCorrectors"),
                                          "numerics")
    init = doc["initial"]; _keys(init, ("T",), "initial")
    T_init = _num(init["T"], "initial/T")
    manifest, man_itf = {}, []
    if "mesh" in doc:
        _keys(doc["mesh"], ("regions",), "mesh")
        mp = (root / doc["mesh"]["regions"]).resolve()
        man = json.loads(mp.read_text(encoding="utf-8"))
        for r in man.get("regions", []):
            if r.get("kind", "solid") != "solid":
                raise Refused(f"{mp}: 영역 '{r['name']}' 이 고체가 아닙니다 — CPU 엔진은 고체 전도만 풉니다")
            manifest[r["name"]] = (mp.parent / r["polyMesh"]).resolve()
        man_itf = man.get("interfaces", [])
    reactions = {}
    for k, v in (doc.get("reactions") or {}).items():
        reactions[k] = lower_reaction(k, v, f"reactions/{k}")
    regions, used = [], set()
    for i, r in enumerate(doc["regions"]):
        p = f"regions/{r.get('name', i)}"
        _keys(r, ("name", "kind", "mesh", "material", "reaction", "initialT", "patches"), p)
        if r.get("kind", "solid") != "solid":
            raise Refused(f"{p}/kind: \"{r['kind']}\" — CPU 엔진은 고체 영역만 풉니다 (유체는 GPU 의 ofgpu-cht)")
        if "mesh" in r:
            m = r["mesh"]
            if "polyMesh" in m:
                _keys(m, ("polyMesh",), f"{p}/mesh")
                mesh = read_polymesh((root / m["polyMesh"]).resolve())
            else:
                mesh = block_mesh(m, f"{p}/mesh")
        elif r["name"] in manifest:
            mesh = read_polymesh(manifest[r["name"]])
        else:
            raise Refused(f"{p}: 격자가 없습니다 (mesh 도, mesh.regions 의 항목도 없음)")
        mat = r["material"]; _keys(mat, ("rho", "c", "kappa"), f"{p}/material")
        rho, c = _num(mat["rho"], f"{p}/material/rho"), _num(mat["c"], f"{p}/material/c")
        kap = mat["kappa"]
        kap = [kap] if not isinstance(kap, list) else kap
        kap = [_num(v, f"{p}/material/kappa") for v in kap]
        if len(kap) == 1: kap = kap * 3
        if len(kap) != 3 or min(kap) <= 0 or rho <= 0 or c <= 0:
            raise Refused(f"{p}/material: rho · c 는 양수, kappa 는 양수 하나 또는 세 개 [kx, ky, kz] 여야 합니다")
        rx = r.get("reaction")
        if rx is not None:
            if rx not in reactions:
                raise Refused(f"{p}/reaction: '{rx}' 가 reactions 에 없습니다 (있는 것: {', '.join(reactions)}) (SPEC-LIT 163.8)")
            if steady:
                raise Refused(f"{p}/reaction: 정상 상태 케이스에는 반응을 둘 수 없습니다 — 진행 변수는 시간으로 적분합니다 (SPEC-LIT 163.8)")
            used.add(rx)
        it = r.get("initialT")
        if it is not None:
            it = _num(it, f"{p}/initialT")
            if not (it > 0 and math.isfinite(it)):
                raise Refused(f"{p}/initialT = {it} 는 양의 유한한 수여야 합니다 (SPEC-LIT 163.8)")
        rules = {}
        for q in r.get("patches", []):
            _keys(q, ("match", "kind", "T"), f"{p}/patches")
            if q.get("kind", "wall") != "wall":
                raise Refused(f"{p}/patches/{q['match']}/kind: \"{q['kind']}\" — 고체 벽만 풉니다")
            t = q["T"]
            if t.get("type") not in BC_KEYS:
                raise Refused(f"{p}/patches/{q['match']}/T: \"{t.get('type')}\" 는 CPU 엔진이 풀지 않는 조건입니다 "
                              f"(푸는 것: {', '.join(BC_KEYS)})")
            _keys(t, BC_KEYS[t["type"]], f"{p}/patches/{q['match']}/T")
            if q["match"] in rules:
                raise Refused(f"{p}/patches: '{q['match']}' 가 두 번 나옵니다")
            if q["match"] not in mesh["patches"]:
                raise Refused(f"{p}/patches: '{q['match']}' 라는 패치가 격자에 없습니다 (있는 것: {', '.join(mesh['patches'])})")
            rules[q["match"]] = t
        regions.append(dict(name=r["name"], mesh=mesh, rho=rho, c=c, kappa=np.array(kap), reaction=rx, initialT=it, rules=rules))
    unused = sorted(set(reactions) - used)
    if unused:
        raise Refused(f"reactions/{unused[0]}: 어느 영역도 이 반응을 쓰지 않습니다 — 솔버가 무시할 설정입니다 (SPEC-LIT 163.8)")
    names = [r["name"] for r in regions]
    itfs = []
    for k, it in enumerate(doc.get("interfaces", [])):
        p = f"interfaces[{k}]"
        _keys(it, ("regionA", "patchA", "regionB", "patchB", "Rc", "thicknessLayers", "kappaLayers"), p)
        if "Rc" in it and ("thicknessLayers" in it or "kappaLayers" in it):
            raise Refused(f"{p}: Rc 와 thicknessLayers/kappaLayers 를 함께 쓸 수 없습니다")
        rc = _num(it.get("Rc", 0.0), f"{p}/Rc")
        if "thicknessLayers" in it or "kappaLayers" in it:          # case_cht.rs: 둘 다 · 같은 길이 · t >= 0, k > 0
            ts, ks = it.get("thicknessLayers"), it.get("kappaLayers")
            if ts is None or ks is None or len(ts) != len(ks):
                raise Refused(f"{p}: thicknessLayers 와 kappaLayers 는 같은 층을 말하므로 둘 다, 같은 길이로 적어야 합니다 (SPEC-LIT S47.11)")
            ts, ks = [_num(a, f"{p}/thicknessLayers") for a in ts], [_num(b, f"{p}/kappaLayers") for b in ks]
            if any(a < 0 or not b > 0 for a, b in zip(ts, ks)):
                raise Refused(f"{p}: 층 두께는 0 이상, 층 열전도율은 양수여야 합니다 (SPEC-LIT S47.11)")
            rc = sum(a / b for a, b in zip(ts, ks))
        if rc < 0:
            raise Refused(f"{p}/Rc = {rc} 는 음수입니다")
        itfs.append((it["regionA"], it["patchA"], it["regionB"], it["patchB"], rc))
    case_pairs = list(itfs)
    for mi in man_itf:                                   # 케이스가 적지 않은 manifest 의 접촉면은 Rc = 0 (완전 접촉)
        (a, b), (pa, pb) = mi["regions"], mi["patches"]
        same = [q for q in case_pairs if {(q[0], q[1]), (q[2], q[3])} == {(a, pa), (b, pb)}]
        if same:
            continue                                     # 케이스의 항목(과 그 Rc)이 이미 이 짝이다
        clash = [q for q in case_pairs if {(q[0], q[1]), (q[2], q[3])} & {(a, pa), (b, pb)}]
        if clash:                                        # case_cht.rs R8: 패치 하나에 짝이 둘일 수 없다
            q = clash[0]
            raise Refused(f"interfaces: 케이스의 짝 ({q[0]}:{q[1]} <-> {q[2]}:{q[3]}) 이 mesh.regions 의 짝 "
                          f"({a}:{pa} <-> {b}:{pb}) 과 패치를 나눠 씁니다 — 패치 하나에 짝이 둘일 수 없습니다")
        itfs.append((a, pa, b, pb, 0.0))
    for a, pa, b, pb, _ in itfs:
        for rn, pn in ((a, pa), (b, pb)):
            if rn not in names:
                raise Refused(f"interfaces: 영역 '{rn}' 이 케이스에 없습니다")
            if pn not in regions[names.index(rn)]["mesh"]["patches"]:
                raise Refused(f"interfaces: 영역 '{rn}' 에 패치 '{pn}' 가 없습니다")
            if pn in regions[names.index(rn)]["rules"]:
                raise Refused(f"regions/{rn}/patches/{pn}: 접촉면 패치에 경계 조건을 함께 적었습니다")
    covered = {(a, pa) for a, pa, _, _, _ in itfs} | {(b, pb) for _, _, b, pb, _ in itfs}
    for r in regions:
        for pn in r["mesh"]["patches"]:
            if pn not in r["rules"] and (r["name"], pn) not in covered:
                raise Refused(f"regions/{r['name']}: 패치 '{pn}' 에 조건이 없습니다 — 모든 패치는 patches 나 interfaces 에 "
                              "한 번 나와야 합니다")
    if steady:
        dt, end = None, None
    else:
        dt, end = _num(run["deltaT"], "run/deltaT"), _num(run["endTime"], "run/endTime")
        if not (dt > 0 and end > 0):
            raise Refused("run: deltaT · endTime 은 양수여야 합니다")
    return dict(name=doc.get("name", case_path.stem), regions=regions, interfaces=itfs, reactions=reactions,
                T_init=T_init, steady=steady, dt=dt, end=end,
                tol=float(num.get("tolerance", 1e-9)), solver=num.get("solver", "PCG"))


# ------------------------------------------------------------------ 이산화 (SPEC-LIT §46, §47, §98.1)
def _dhat(kappa, sf, d, where):
    """(S46.4) 한쪽 칸에서 본 Dhat = (E.E)/(E.d), E = K Sf. 축에 나란하지 않은 면은 거절한다(S46.7)."""
    E = sf * kappa
    ee = np.einsum("ij,ij->i", E, E); ed = np.einsum("ij,ij->i", E, d)
    if np.any(~(ed > 0)):
        raise Refused(f"{where}: K.Sf 가 칸 중심에서 면으로 가는 방향과 맞지 않는 면이 있습니다 (SPEC-LIT 46.4)")
    dh = ee / ed
    nf = sf / np.linalg.norm(sf, axis=1)[:, None]
    r = E - nf * (dh * np.einsum("ij,ij->i", nf, d))[:, None]
    res = np.linalg.norm(r, axis=1) / (dh * np.linalg.norm(d, axis=1))
    if res.size and res.max() > RESIDUAL_LIMIT:
        raise Refused(f"{where}: 비등방 잔차 {res.max():.3e} > {RESIDUAL_LIMIT:g} — 격자 축과 열전도율 축이 맞지 않습니다 "
                      "(SPEC-LIT 46.4, S46.7). CPU 엔진은 축에 나란한 상자 칸 격자만 풉니다")
    return dh


def assemble(case):
    """전도 연산자 L (대칭, W/K), 바깥 조건의 상수 항 b (W), 칸 부피 · rho c · 중심 · 영역 범위."""
    import scipy.sparse as sp
    regs = case["regions"]
    off, n = [], 0
    for r in regs:
        off.append(n); n += r["mesh"]["n_cells"]
    rows, cols, vals = [], [], []
    diag = np.zeros(n); b = np.zeros(n)
    Cb = {}
    for k, r in enumerate(regs):
        m, o, K = r["mesh"], off[k], r["kappa"]
        if m["owner"].size:
            dp = _dhat(K, m["sf"], m["cf"] - m["c"][m["owner"]], f"regions/{r['name']}")
            dn = _dhat(K, m["sf"], m["c"][m["neigh"]] - m["cf"], f"regions/{r['name']}")
            g = 1.0 / (1.0 / dp + 1.0 / dn)
            P, Q = m["owner"] + o, m["neigh"] + o
            rows += [P, Q]; cols += [Q, P]; vals += [-g, -g]
            np.add.at(diag, P, g); np.add.at(diag, Q, g)
        db = _dhat(K, m["b_sf"], m["b_cf"] - m["c"][m["b_cell"]], f"regions/{r['name']}")
        mag = np.linalg.norm(m["b_sf"], axis=1)
        Cb[k] = (db / mag, mag)                              # C = Dhat_b / |Sf|, W/(m2 K)
        for pn, t in r["rules"].items():
            f = m["patches"][pn]; cell = m["b_cell"][f] + o
            C, A = Cb[k][0][f], mag[f]
            if t["type"] == "zeroGradient":
                continue
            if t["type"] == "fixedValue":
                g = C * A; tv = _num(t["value"], f"regions/{r['name']}/patches/{pn}/T/value")
                np.add.at(diag, cell, g); np.add.at(b, cell, g * tv)
            elif t["type"] == "fixedFluxTemperature":
                q = _num(t["q"], f"regions/{r['name']}/patches/{pn}/T/q")
                np.add.at(b, cell, q * A)
            elif t["type"] == "externalConvection":
                h = _num(t["h"], f"regions/{r['name']}/patches/{pn}/T/h (CPU 엔진은 상관식을 풀지 않습니다)")
                tinf = _num(t["TInf"], f"regions/{r['name']}/patches/{pn}/T/TInf")
                if not (h > 0 and math.isfinite(h) and tinf > 0 and math.isfinite(tinf)):     # case_cht.rs lower_film · lower_absolute
                    raise Refused(f"regions/{r['name']}/patches/{pn}/T: h = {h} · TInf = {tinf} 는 양의 유한한 수여야 합니다 "
                                  "(h = 0 은 zeroGradient 의 다른 이름) (SPEC-LIT 98.5)")
                g = np.where(C > 0, A * (h * C) / (h + C), 0.0)                              # (S98.1) 직렬
                np.add.at(diag, cell, g); np.add.at(b, cell, g * tinf)
    names = [r["name"] for r in regs]
    n_pairs = 0
    for a, pa, bb, pb, rc in case["interfaces"]:
        ia, ib = names.index(a), names.index(bb)
        ma, mb = regs[ia]["mesh"], regs[ib]["mesh"]
        fa, fb = ma["patches"][pa], mb["patches"][pb]
        if fa.size != fb.size:
            raise Refused(f"interfaces {a}:{pa} / {bb}:{pb}: 면 수가 다릅니다 ({fa.size} / {fb.size})")
        ca, cb = ma["b_cf"][fa], mb["b_cf"][fb]
        sa, sb = np.lexsort(ca.T[::-1]), np.lexsort(cb.T[::-1])
        fa, fb = fa[sa], fb[sb]
        scale = max(1e-12, float(np.ptp(np.concatenate([ma["c"], mb["c"]]), axis=0).max()))
        if np.abs(ma["b_cf"][fa] - mb["b_cf"][fb]).max() > 1e-6 * scale:
            raise Refused(f"interfaces {a}:{pa} / {bb}:{pb}: 두 쪽 면의 중심이 맞지 않습니다 (등각 접촉면만 풉니다)")
        CA, AA = Cb[ia][0][fa], Cb[ia][1][fa]
        CB = Cb[ib][0][fb]
        with np.errstate(divide="ignore"):
            g = np.where((CA > 0) & (CB > 0), AA / (1.0 / CA + rc + 1.0 / CB), 0.0)     # (S47.4), A 쪽 면적 (S47.9)
        P = ma["b_cell"][fa] + off[ia]; Q = mb["b_cell"][fb] + off[ib]
        rows += [P, Q]; cols += [Q, P]; vals += [-g, -g]
        np.add.at(diag, P, g); np.add.at(diag, Q, g)
        n_pairs += fa.size
    rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(diag)
    L = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    V = np.concatenate([r["mesh"]["v"] for r in regs])
    rc_ = np.concatenate([np.full(r["mesh"]["n_cells"], r["rho"] * r["c"]) for r in regs])
    C = np.concatenate([r["mesh"]["c"] for r in regs])
    return dict(L=L, b=b, V=V, rho_c=rc_, centres=C, off=off + [n], n=n, n_pairs=n_pairs,
                n_internal=sum(r["mesh"]["owner"].size for r in regs))


# ------------------------------------------------------------------ 반응 (SPEC-LIT §163.7, reaction.rs 를 옮김)
def _consts(m, t):
    rt = m["R"] * t
    return (m["sei"]["a"] * math.exp(-m["sei"]["ea"] / rt), m["anode"]["a"] * math.exp(-m["anode"]["ea"] / rt),
            m["cathode"]["a"] * math.exp(-m["cathode"]["ea"] / rt),
            m["electrolyte"]["a"] * math.exp(-m["electrolyte"]["ea"] / rt), m["short_a"] * math.exp(-m["short_ea"] / rt))


def _gate(g, t):
    try:
        return 1.0 / (1.0 + math.exp(-(t - g[0]) / g[1]))
    except OverflowError:                                   # Rust: exp 가 inf → 1/inf = 0
        return 0.0


def limited_drain(se, ah, s0):
    """(S163.13): S1 (S1 + S0) = se (S1 + S0) - ah S1 의 0 이상인 근."""
    b = s0 - se + ah
    d = math.sqrt(b * b + 4.0 * se * s0)
    return 0.5 * (d - b) if b <= 0.0 else 2.0 * se * s0 / (b + d)


def advance(m, t, s, dt, c):
    """reaction.rs ThermalRunaway::advance — 칸(또는 영역) 하나를 dt 동안 단열로. s 는 제자리에서 바뀐다. (새 T, J/kg)."""
    t0 = m["t_sei0"]; mts = m["mts"]
    hs, hn, hp, he, hsc = m["sei"]["heat"], m["anode"]["heat"], m["cathode"]["heat"], m["electrolyte"]["heat"], m["short_heat"]
    rem, h, q = dt, dt, 0.0
    while rem > 0.0:
        k = _consts(m, t)
        k_ec = k[4] if m["gate"] is None else k[4] * _gate(m["gate"], t)
        c_sei, c_ne, t_sei, c_pe, c_ele, soc = s
        while True:
            d_sei = -c_sei * math.expm1(-k[0] * h)
            d_ne = min(t0 * math.log1p(k[1] * c_ne * h / t0 * math.exp(-t_sei / t0)), c_ne)
            x = k[2] * h
            if x > 700.0:
                c_pe1 = 1.0
            else:
                e = math.exp(x); c_pe1 = c_pe * e / (1.0 - c_pe + c_pe * e)
            d_pe = c_pe1 - c_pe
            d_ele = -c_ele * math.expm1(-k[3] * h)
            if m["soc_limiter"] is None:
                drain = k_ec * (1.0 - 0.5 * (c_pe + c_pe1)) * (c_ne - 0.5 * d_ne) * h if soc > 0.0 else 0.0
                soc1 = max(soc * math.exp(d_pe - d_ne) - drain, 0.0)
            else:
                soc1 = limited_drain(soc * math.exp(d_pe - d_ne),
                                     k_ec * (1.0 - 0.5 * (c_pe + c_pe1)) * (c_ne - 0.5 * d_ne) * h, m["soc_limiter"])
            dq = hs * d_sei + hn * d_ne + hp * d_pe + he * d_ele + hsc * (soc - soc1)
            d_t = dq / c
            if abs(d_t) <= mts or h <= H_MIN:
                break
            h *= max(0.8 * mts / abs(d_t), 0.1)
        s[:] = [c_sei - d_sei, c_ne - d_ne, t_sei + d_ne, c_pe1, c_ele - d_ele, soc1]
        t += d_t; q += dq; rem -= h
        if rem <= 1.0e-12 * dt:
            break
        h = min(rem, 2.0 * h if abs(d_t) < 0.5 * mts else h)
    return t, q


def advance_cells(m, T, S, dt, c):
    """advance 를 칸마다(kinetics cell) — 칸마다 제 부분 걸음을 numpy 로 한꺼번에. S: (6, n), 제자리. 돌려주는 값 q (J/kg)."""
    n = T.size
    t = T.astype(float).copy(); q = np.zeros(n)
    rem = np.full(n, dt); h = np.full(n, dt)
    act = np.arange(n)
    t0 = m["t_sei0"]; mts = m["mts"]
    hs, hn, hp, he, hsc = m["sei"]["heat"], m["anode"]["heat"], m["cathode"]["heat"], m["electrolyte"]["heat"], m["short_heat"]
    R = m["R"]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        while act.size:
            ta = t[act]; rt = R * ta
            k0 = m["sei"]["a"] * np.exp(-m["sei"]["ea"] / rt); k1 = m["anode"]["a"] * np.exp(-m["anode"]["ea"] / rt)
            k2 = m["cathode"]["a"] * np.exp(-m["cathode"]["ea"] / rt)
            k3 = m["electrolyte"]["a"] * np.exp(-m["electrolyte"]["ea"] / rt)
            kec = m["short_a"] * np.exp(-m["short_ea"] / rt)
            if m["gate"] is not None:
                kec = kec * (1.0 / (1.0 + np.exp(-(ta - m["gate"][0]) / m["gate"][1])))
            c_sei, c_ne, t_sei, c_pe, c_ele, soc = (S[i, act] for i in range(6))
            ha = h[act].copy()
            out = [np.empty(act.size) for _ in range(7)]
            todo = np.arange(act.size)
            while todo.size:
                hh = ha[todo]
                d_sei = -c_sei[todo] * np.expm1(-k0[todo] * hh)
                d_ne = np.minimum(t0 * np.log1p(k1[todo] * c_ne[todo] * hh / t0 * np.exp(-t_sei[todo] / t0)), c_ne[todo])
                x = k2[todo] * hh
                e = np.exp(np.minimum(x, 700.0))
                cp = c_pe[todo]
                c_pe1 = np.where(x > 700.0, 1.0, cp * e / (1.0 - cp + cp * e))
                d_pe = c_pe1 - cp
                d_ele = -c_ele[todo] * np.expm1(-k3[todo] * hh)
                so = soc[todo]
                ah = kec[todo] * (1.0 - 0.5 * (cp + c_pe1)) * (c_ne[todo] - 0.5 * d_ne) * hh
                se = so * np.exp(d_pe - d_ne)
                if m["soc_limiter"] is None:
                    soc1 = np.maximum(se - np.where(so > 0.0, ah, 0.0), 0.0)
                else:
                    s0 = m["soc_limiter"]
                    bq = s0 - se + ah
                    dq_ = np.sqrt(bq * bq + 4.0 * se * s0)
                    soc1 = np.where(bq <= 0.0, 0.5 * (dq_ - bq), 2.0 * se * s0 / np.where(bq + dq_ > 0, bq + dq_, 1.0))
                dq = hs * d_sei + hn * d_ne + hp * d_pe + he * d_ele + hsc * (so - soc1)
                d_t = dq / c
                ok = (np.abs(d_t) <= mts) | (hh <= H_MIN)
                acc = todo[ok]
                for arr, val in zip(out, (d_sei, d_ne, c_pe1, d_ele, soc1, dq, d_t)):
                    arr[acc] = val[ok]
                bad = todo[~ok]
                ha[bad] = ha[bad] * np.maximum(0.8 * mts / np.abs(d_t[~ok]), 0.1)
                todo = bad
            d_sei, d_ne, c_pe1, d_ele, soc1, dq, d_t = out
            S[0, act] = c_sei - d_sei; S[1, act] = c_ne - d_ne; S[2, act] = t_sei + d_ne
            S[3, act] = c_pe1; S[4, act] = c_ele - d_ele; S[5, act] = soc1
            t[act] = ta + d_t; q[act] += dq
            r = rem[act] - ha; rem[act] = r
            done = r <= 1.0e-12 * dt
            h[act] = np.minimum(r, np.where(np.abs(d_t) < 0.5 * mts, 2.0 * ha, ha))
            act = act[~done]
    return q


# ------------------------------------------------------------------ 풀이
def _fmt_hist(step, time_, name, lo, mean, hi, power, soc):
    s = "" if soc is None else f"{soc:.6f}"
    return f"{step},{time_:.6f},{name},{lo:.4f},{mean:.4f},{hi:.4f},{rexp(power, 6)},{s}\n"


def run(case_path, csv=None, history=None, snapshots=None, interval=None, out=print):
    require_scipy()
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
    t_wall = time.time()
    try:
        case = load_case(case_path)
    except KeyError as e:                             # 케이스에 꼭 있어야 할 항목이 없다
        raise Refused(f"{case_path}: 케이스에 {e} 항목이 없습니다 (ofgpu-cht 의 케이스 형식이 요구하는 항목)") from e
    regs = case["regions"]
    out(f"cpu3d (ofgpu-cht 의 CPU 엔진, {DEVICE_LABEL}) | case '{case['name']}' | "
        f"{'steady' if case['steady'] else 'transient'} | conduction (SPEC-LIT 46/47)")
    if (history or snapshots) and case["steady"]:
        raise Refused("-history and -snapshots follow a transient conduction case step by step; this case is steady (SPEC-LIT 163.10)")
    a = assemble(case)
    n, off, V = a["n"], a["off"], a["V"]
    for k, r in enumerate(regs):
        out(f"  region {k} '{r['name']}': {r['mesh']['n_cells']} cells, rho c = {r['rho'] * r['c']:.4e} J/(m^3 K), "
            f"k = {r['kappa'].min():.4g} .. {r['kappa'].max():.4g} W/(m K)"
            + (f", reaction '{r['reaction']}'" if r["reaction"] else "")
            + (f", initialT {r['initialT']:.4f} K" if r["initialT"] is not None else ""))
    out(f"  device {DEVICE_LABEL} | {n} cells, {a['n_internal']} internal faces, {a['n_pairs']} interface face pairs | "
        f"direct LU (numerics: {case['solver']} tolerance {case['tol']:g} on the GPU)")
    T = np.full(n, case["T_init"])
    for k, r in enumerate(regs):
        if r["initialT"] is not None:
            T[off[k]:off[k + 1]] = r["initialT"]
    names = [r["name"] for r in regs]
    if case["steady"]:
        lu = sla.splu(a["L"].tocsc())
        T = lu.solve(a["b"])
        res = np.abs(a["L"] @ T - a["b"]).max() / max(1e-300, np.abs(a["b"]).max())
        out(f"\n  steps 1 | direct solve, relative residual {res:.3e}")
        for k, nm in enumerate(names):
            sl = slice(off[k], off[k + 1])
            out(f"  region '{nm}': T = {T[sl].min():.4f} .. {T[sl].max():.4f} K, volume mean "
                f"{np.dot(T[sl], V[sl]) / V[sl].sum():.4f} K")
        if csv:
            _write_csv(csv, names, off, a["centres"], T)
            out(f"  wrote {csv}")
        out(f"  wall {time.time() - t_wall:.2f} s")
        return T
    dt, end = case["dt"], case["end"]
    x = end / dt                                      # Rust 의 (endTime/deltaT).round(): .5 는 0 에서 먼 쪽으로
    steps = math.floor(x)
    steps += 1 if x - steps >= 0.5 else 0
    if steps < 1:
        raise Refused(f"run: endTime {end} is shorter than one deltaT {dt}")
    M = a["rho_c"] * V / dt
    A = (a["L"] + sp.diags(M)).tocsc()
    lu = sla.splu(A)                                  # COLAMD: 54,400 칸 팩에서 분해 약 1 s (MMD 는 약 1 분)
    # 반응 상태
    rx = []
    for k, r in enumerate(regs):
        if r["reaction"] is None:
            rx.append(None); continue
        m = case["reactions"][r["reaction"]]
        s0 = [m["sei"]["c0"], m["anode"]["c0"], m["t_sei0"], m["cathode"]["c0"], m["electrolyte"]["c0"], m["soc0"]]
        nc = off[k + 1] - off[k]
        st = list(s0) if m["region_mean"] else np.tile(np.array(s0)[:, None], (1, nc))
        rx.append(dict(m=m, s=st))
    any_rx = any(x is not None for x in rx)
    power = [0.0] * len(regs)
    energy = [0.0] * len(regs)
    vol_r = [V[off[k]:off[k + 1]].sum() for k in range(len(regs))]

    def soc_of(k):
        x = rx[k]
        if x is None:
            return None
        if x["m"]["region_mean"]:
            return x["s"][5]
        sl = slice(off[k], off[k + 1])
        return float(np.dot(x["s"][5], V[sl]) / vol_r[k])

    hf = open(history, "w", encoding="utf-8", newline="\n") if history else None
    if hf:
        hf.write("step,time,region,T_min,T_mean,T_max,reaction_W,soc\n")
    starts = np.array(off[:-1])
    snap = None
    if snapshots:
        d = pathlib.Path(snapshots); d.mkdir(parents=True, exist_ok=True)
        snap = dict(dir=d, every=float(interval), n=0, index="index,step,time,file\n")

    def observe(step, time_):
        if hf:
            lo = np.minimum.reduceat(T, starts); hi = np.maximum.reduceat(T, starts)
            mean = np.add.reduceat(T * V, starts) / np.array(vol_r)
            hf.write("".join(_fmt_hist(step, time_, names[k], lo[k], mean[k], hi[k], power[k] if any_rx else 0.0,
                                       soc_of(k) if any_rx else None) for k in range(len(regs))))
        if snap:
            if step == 0:
                due = True
            else:
                due = math.floor((time_ + 1.0e-9 * dt) / snap["every"]) > math.floor((time_ - dt + 1.0e-9 * dt) / snap["every"])
            if due:
                if snap["n"] == 0:
                    rows = ["region,cell,x,y,z,V\n"]
                    C = a["centres"]
                    for k, nm in enumerate(names):
                        for c_ in range(off[k], off[k + 1]):
                            rows.append(f"{nm},{c_},{rexp(C[c_, 0], 9)},{rexp(C[c_, 1], 9)},{rexp(C[c_, 2], 9)},{rexp(V[c_], 9)}\n")
                    (snap["dir"] / "cells.csv").write_text("".join(rows), encoding="utf-8", newline="\n")
                nm = f"T_{snap['n']:04d}.f32"
                T.astype("<f4").tofile(snap["dir"] / nm)
                snap["index"] += f"{snap['n']},{step},{time_:.6f},{nm}\n"
                snap["n"] += 1
                (snap["dir"] / "snapshots.csv").write_text(snap["index"], encoding="utf-8", newline="\n")

    observe(0, 0.0)
    rhs_b = a["b"]
    last_flush, last_say = time.time(), time.time()
    for step in range(steps):
        time_ = float(step + 1) * dt
        su = np.zeros(n)
        if any_rx:
            for k, x in enumerate(rx):
                if x is None:
                    continue
                m, sl = x["m"], slice(off[k], off[k + 1])
                r = regs[k]
                if m["region_mean"]:
                    tm = float(np.dot(T[sl], V[sl]) / vol_r[k])
                    _, q = advance(m, tm, x["s"], dt, r["c"])
                    w = r["rho"] * q / dt
                    su[sl] = w
                    power[k] = w * vol_r[k]
                else:
                    q = advance_cells(m, T[sl], x["s"], dt, r["c"])
                    w = r["rho"] * q / dt
                    su[sl] = w
                    power[k] = float(np.dot(w, V[sl]))
                energy[k] += power[k] * dt
        T = lu.solve(M * T + rhs_b + su * V)
        observe(step + 1, time_)
        now = time.time()
        if hf and now - last_flush > 0.5:
            hf.flush(); last_flush = now
        if now - last_say > 10.0:
            out(f"  t = {time_:.1f} / {steps * dt:.1f} s ({100.0 * (step + 1) / steps:.0f} %), wall {now - t_wall:.0f} s", flush=True)
            last_say = now
    if hf:
        hf.close()
    out(f"\n  steps {steps} | direct solve (LU factorised once)")
    for k, nm in enumerate(names):
        sl = slice(off[k], off[k + 1])
        out(f"  region '{nm}': T = {T[sl].min():.4f} .. {T[sl].max():.4f} K, volume mean {np.dot(T[sl], V[sl]) / vol_r[k]:.4f} K")
    if any_rx:
        out(f"\n  reaction heat released over the run: {sum(energy):.6e} J in all (SPEC-LIT 163.7)")
    if history:
        out(f"  wrote {history} ({steps + 1} time levels)")
    if snap:
        out(f"  wrote {snapshots} ({snap['n']} snapshots, one every {snap['every']:g} s)")
    if csv:
        _write_csv(csv, names, off, a["centres"], T)
        out(f"  wrote {csv}")
    out(f"  wall {time.time() - t_wall:.1f} s")
    return T


def _write_csv(path, names, off, C, T):
    rows = ["region,cell,x,y,z,T\n"]
    for k, nm in enumerate(names):
        for c in range(off[k], off[k + 1]):
            rows.append(f"{nm},{c},{rexp(C[c, 0], 9)},{rexp(C[c, 1], 9)},{rexp(C[c, 2], 9)},{rexp(T[c], 9)}\n")
    pathlib.Path(path).write_text("".join(rows), encoding="utf-8", newline="\n")


def main(argv=None):
    for f in (sys.stdout, sys.stderr):                 # ofgpu-cht 처럼 UTF-8 로 쓴다 (Windows 의 cp949 콘솔 · 파이프에서도)
        try: f.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError): pass
    argv = list(sys.argv[1:] if argv is None else argv)
    case = csv = hist = snaps = None
    every = None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-csv", "-history", "-snapshots", "-snapshotInterval"):
            if i + 1 >= len(argv):
                print(f"{a} needs a value\n\n{USAGE}", file=sys.stderr); return 1
            v = argv[i + 1]; i += 2
            if a == "-csv": csv = v
            elif a == "-history": hist = v
            elif a == "-snapshots": snaps = v
            else:
                try:
                    every = float(v)
                except ValueError:
                    every = -1.0
                if not every > 0:
                    print("-snapshotInterval needs a positive number of seconds", file=sys.stderr); return 1
            continue
        if a in ("-h", "--help"):
            print(USAGE); return 0
        if a.startswith("-"):
            print(f"unknown option `{a}`\n\n{USAGE}", file=sys.stderr); return 1
        case = a; i += 1
    if case is None:
        print(USAGE, file=sys.stderr); return 1
    if (snaps is None) != (every is None):
        print("-snapshots <dir> and -snapshotInterval <seconds> are given together or not at all", file=sys.stderr); return 1
    try:
        run(case, csv=csv, history=hist, snapshots=snaps, interval=every, out=lambda *x, **k: print(*x, flush=True))
    except (Refused, RuntimeError) as e:
        print(f"\ncpu3d: {e}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
