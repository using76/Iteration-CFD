#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
# Source-available, not Open Source. See LICENSE at the repository root.
# No GPL-licensed source was consulted.
"""18650 팩의 3-D 열폭주 전파 해석 — Iterations CFD(ofgpu-cht) 용 격자 · 케이스 · 실행 · 결과 정리.

형상: 18650 원통 셀(지름 18 · 길이 65 mm · 45 g)을 피치 19 mm 로 rows x cols 개 놓는다.
  aligned   사각 정렬 — 윗줄이 아랫줄 바로 위. 안쪽 셀의 접촉 3개.
  staggered 육방 엇갈림 — 윗줄이 반 피치 밀려 있다. 안쪽 셀의 접촉 4개.
격자: 한 변 h 의 정육면체 칸(복셀). 칸의 중심이 가장 가까운 셀 축에서 R_f 안에 있으면 그 셀의 칸이다.
  R_f = sqrt((피치/2)^2 + (접촉 띠/2)^2) — 이웃한 두 셀이 접촉 띠(공칭 3.8 mm) 폭만큼 맞닿게 하는 반지름.
맞춤: 복셀 격자는 원을 계단으로 만든다. 그래서 두 가지를 실제 값에 맞춘다(패치마다 면적을 보정하는 일).
  - 밀도: 셀 하나의 질량이 45 g 이 되게 (영역마다)
  - 접촉 저항: 접촉 하나의 컨덕턴스가 0.247 W/K 가 되게 Rc = (맞닿은 면적) / 0.247
  방열 계수 h_dis 는 격자의 바깥 면에 그대로 건다(바깥 면적은 격자가 정한다 — pack.json 의 outer_area_m2).
반응: kinetics = "regionMean" 이면 셀 하나가 반응 상태 한 벌을 갖고 셀의 부피 평균 온도로 반응한다(0-D 화학을 3-D 열전도에 얹는 방식).
      kinetics = "cell" 이면 격자 칸마다 제 온도로 반응한다(접촉부가 먼저 달아올라 그 자리에서 불이 붙는다).
"""
import json, math, os, pathlib, re, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tr0d

KELVIN = 273.15
CELL = dict(D_mm=18.0, L_mm=65.0, mass_kg=0.045, pitch_mm=19.0, band_mm=3.8, cp=1100.0)
G_CONTACT = 0.247          # W/K — 접촉 하나 (접촉 층 저항 4.05 K/W). 이 교육 과정의 기본 조건
H_DIS = 17.70              # W/m2K — 방열 계수. 이 교육 과정의 기본 조건 (tr0d 와 같은 값)
KAPPA = (4.0, 4.0, 30.0)   # W/mK — 셀 안 열전도율 (x, y, z). 축 방향 30 은 논문의 면 방향 값,
                           # 지름 방향 4 는 이 교육 과정에서 고른 값이다(실험으로 검증한 값이 아니다).
KINETICS = "regionMean"
JUDGE_C = 200.0            # 셀의 부피 평균 온도가 이 값을 넘으면 '열폭주 도달'


def find_solver():
    """ofgpu-cht 실행 파일을 찾는다. 찾는 차례:
    (1) 환경 변수 OFGPU_BIN_DIR 의 폴더,
    (2) 이 파일 옆(또는 한 단계 위)의 bin/<sm120|sm86>, bin — 실습 폴더에 빌드한 실행 파일을 넣어 둔 경우(그래픽 카드에 맞는 쪽 먼저),
    (3) 저장소의 빌드 결과 <저장소>/rust/target/release (cd rust && cargo build --release --bin ofgpu-cht).
    Windows 는 ofgpu-cht.exe, Linux 는 ofgpu-cht."""
    env = os.environ.get("OFGPU_BIN_DIR")
    here = pathlib.Path(__file__).resolve().parent
    cands = [pathlib.Path(env)] if env else []
    gpu = ""
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=20).stdout.strip().splitlines()[0]
    except Exception:
        pass
    order = ["sm120", "sm86"] if re.search(r"RTX\s*50", gpu) else ["sm86", "sm120"]
    for base in (here / "bin", here.parent / "bin"):
        cands += [base / o for o in order] + [base]
    cands.append(here.parent.parent / "rust" / "target" / "release")      # tools/battery → 저장소 루트
    names = ("ofgpu-cht.exe", "ofgpu-cht") if os.name == "nt" else ("ofgpu-cht", "ofgpu-cht.exe")
    for c in cands:
        for nm in names:
            exe = c / nm
            if exe.is_file():
                return exe, gpu
    raise FileNotFoundError("ofgpu-cht 실행 파일을 찾지 못했습니다. 저장소에서 'cd rust && cargo build --release --bin ofgpu-cht' 로 "
                            "빌드했는지, 또는 OFGPU_BIN_DIR 가 실행 파일이 있는 폴더를 가리키는지 확인하세요.")


DEVICES = ("auto", "gpu", "cpu")


def solver_command(device="auto"):
    """3-D 를 어느 엔진으로 풀지 정한다. (명령 앞부분 리스트, 쓰는 장치 이름, GPU 이름) 을 돌려준다.
      gpu   ofgpu-cht (NVIDIA GPU). 실행 파일이나 GPU 가 없으면 이름을 대고 거절한다.
      cpu   cpu3d.py — 같은 케이스 · 같은 출력의 CPU 엔진(numpy/scipy). scipy 가 없으면 'pip install scipy' 안내.
      auto  (기본) ofgpu-cht 실행 파일이 있고 nvidia-smi 가 GPU 를 보이면 gpu, 아니면 cpu.
    두 엔진 모두 '<case.cht.jsonc> -history ... -csv ... -snapshots ...' 의 같은 명령 줄을 받는다."""
    dev = str(device or "auto").strip().lower()
    if dev not in DEVICES:
        raise ValueError(f"device 는 {', '.join(DEVICES)} 가운데 하나입니다 (받은 값: {device!r})")
    if dev in ("auto", "gpu"):
        try:
            exe, gpu = find_solver()
        except FileNotFoundError as e:
            exe, gpu, why = None, "", str(e)
        else:
            why = "nvidia-smi 가 NVIDIA GPU 를 보이지 않습니다"
        if exe is not None and gpu:
            return [str(exe)], gpu, gpu
        if dev == "gpu":
            raise RuntimeError(f"device=\"gpu\" 로 3-D 를 GPU 에서 풀 수 없습니다: {why.rstrip('. ')}. "
                               "device 를 \"auto\" 나 \"cpu\" 로 주면 CPU 엔진(cpu3d.py, numpy/scipy)이 같은 문제를 풉니다.")
    import cpu3d
    cpu3d.require_scipy()
    return [sys.executable, str(pathlib.Path(__file__).resolve().parent / "cpu3d.py")], cpu3d.DEVICE_LABEL, ""


# ------------------------------------------------------------------ 형상과 격자
def centres(layout, rows, cols, pitch):
    """셀 축의 (x, y) [mm]. 번호는 아랫줄 왼쪽부터 1, 2, ... , 윗줄은 cols+1 부터."""
    out = []
    for j in range(rows):
        for i in range(cols):
            if layout == "aligned":
                out.append((i * pitch, j * pitch))
            elif layout == "staggered":
                out.append((i * pitch + (pitch / 2 if j % 2 else 0.0), j * pitch * math.sqrt(3) / 2))
            else:
                raise ValueError("layout 은 aligned 또는 staggered")
    return np.array(out)


def voxelize(layout="aligned", rows=2, cols=10, h_mm=1.9, cell=CELL):
    p, band = cell["pitch_mm"], cell["band_mm"]
    Rf = math.sqrt((p / 2) ** 2 + (band / 2) ** 2)
    ctr = centres(layout, rows, cols, p)
    # 격자선: 첫 셀의 축이 격자선 위에 오게 한다(정렬 배치의 셀 사이 중간면도 격자선이 된다).
    def lines(lo, hi):
        a = math.floor((lo - Rf) / h_mm - 1e-9); b = math.ceil((hi + Rf) / h_mm + 1e-9)
        return np.arange(a, b + 1) * h_mm
    xs = lines(ctr[:, 0].min(), ctr[:, 0].max()); ys = lines(ctr[:, 1].min(), ctr[:, 1].max())
    nz = max(1, round(cell["L_mm"] / h_mm)); zs = np.linspace(0.0, cell["L_mm"], nz + 1)
    xc, yc = 0.5 * (xs[:-1] + xs[1:]), 0.5 * (ys[:-1] + ys[1:])
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    d2 = (X[..., None] - ctr[:, 0]) ** 2 + (Y[..., None] - ctr[:, 1]) ** 2          # (nx, ny, 셀 수)
    near = d2.argmin(axis=2)
    rid2 = np.where(d2.min(axis=2) <= Rf * Rf, near, -1)
    rid = np.repeat(rid2[:, :, None], nz, axis=2)
    names = [f"cell{i + 1:02d}" for i in range(len(ctr))]
    return dict(rid=rid, xs=xs, ys=ys, zs=zs, names=names, centres=ctr, Rf=Rf, layout=layout, rows=rows, cols=cols,
                h_mm=h_mm, cell=dict(cell))


_HEAD = """FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    location    "constant/polyMesh";
    object      {obj};
}}

"""
# 한 칸의 여섯 면을 이루는 꼭짓점 순서(바깥을 향하는 방향)
_QUADS = {
    (0, 1): ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)), (0, -1): ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),
    (1, 1): ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)), (1, -1): ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
    (2, 1): ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)), (2, -1): ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)),
}


def _region_mesh(G, r):
    """영역 r 의 polyMesh 자료. 맞닿은 두 영역은 같은 순서로 면을 적는다(k 번째 면끼리 짝)."""
    rid, xs, ys, zs = G["rid"], G["xs"], G["ys"], G["zs"]
    nx, ny, nz = rid.shape
    flat = rid.ravel()
    cells = np.flatnonzero(flat == r)
    loc = np.full(rid.size, -1, dtype=np.int64); loc[cells] = np.arange(cells.size)
    I, J, K = np.unravel_index(cells, rid.shape); ijk = (I, J, K)
    stride = (ny * nz, nz, 1); npy, npz = ny + 1, nz + 1
    dx, dy, dz = np.diff(xs), np.diff(ys), np.diff(zs)

    def quad(axis, side, sel):
        return np.stack([((I[sel] + di) * npy + (J[sel] + dj)) * npz + (K[sel] + dk) for di, dj, dk in _QUADS[(axis, side)]], axis=1)

    io, inb, iq, groups = [], [], [], {}
    name = G["names"][r]
    for axis in (0, 1, 2):
        for side in (1, -1):
            n_idx = ijk[axis] + side
            inside = (n_idx >= 0) & (n_idx < rid.shape[axis])
            nflat = cells + side * stride[axis]
            nb = np.full(cells.size, -1, dtype=np.int64); nb[inside] = flat[nflat[inside]]
            same = nb == r
            if side == 1:
                io.append(loc[cells[same]]); inb.append(loc[nflat[same]]); iq.append(quad(axis, side, same))
            key = (cells if side == 1 else nflat) + axis * (rid.size + stride[0])
            for code in np.unique(nb[~same]):
                sel = (~same) & (nb == code)
                pname = f"{name}_to_{G['names'][code]}" if code >= 0 else "outer"
                g = groups.setdefault(pname, dict(own=[], quad=[], key=[], nb=int(code), area=0.0))
                g["own"].append(loc[cells[sel]]); g["quad"].append(quad(axis, side, sel)); g["key"].append(key[sel])
                d = [dx[I[sel]], dy[J[sel]], dz[K[sel]]]; d.pop(axis)
                g["area"] += float(np.sum(d[0] * d[1])) * 1e-6
    own, nei, qd = np.concatenate(io), np.concatenate(inb), np.concatenate(iq)
    order = np.lexsort((nei, own)); own, nei, qd = own[order], nei[order], qd[order]
    ext = sorted(k for k, v in groups.items() if v["nb"] < 0)
    itf = sorted((k for k, v in groups.items() if v["nb"] >= 0), key=lambda k: groups[k]["nb"])
    patches, b_own, b_quad = [], [], []
    for pname in ext + itf:
        g = groups[pname]
        o, q, k = np.concatenate(g["own"]), np.concatenate(g["quad"]), np.concatenate(g["key"])
        s = np.argsort(k, kind="stable")
        b_own.append(o[s]); b_quad.append(q[s])
        patches.append(dict(name=pname, n=int(o.size), nb=g["nb"], area_m2=g["area"]))
    faces = np.concatenate([qd] + b_quad); owner = np.concatenate([own] + b_own)
    used = np.unique(faces); faces = np.searchsorted(used, faces)
    pi, rem = np.divmod(used, npy * npz); pj, pk = np.divmod(rem, npz)
    pts = np.stack([xs[pi], ys[pj], zs[pk]], axis=1) * 1e-3
    vol = float(np.sum(dx[I] * dy[J] * dz[K])) * 1e-9
    return dict(points=pts, faces=faces, owner=owner, neighbour=nei, patches=patches, n_cells=int(cells.size), volume_m3=vol)


def _write_list(path, cls, obj, n, body):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(_HEAD.format(cls=cls, obj=obj)); fh.write(f"{n}\n(\n"); fh.write(body); fh.write("\n)\n")


def _write_polymesh(pm, m):
    pm.mkdir(parents=True, exist_ok=True)
    _write_list(pm / "points", "vectorField", "points", len(m["points"]), "\n".join("(%.17g %.17g %.17g)" % tuple(p) for p in m["points"]))
    _write_list(pm / "faces", "faceList", "faces", len(m["faces"]), "\n".join("4(%d %d %d %d)" % tuple(f) for f in m["faces"]))
    _write_list(pm / "owner", "labelList", "owner", len(m["owner"]), "\n".join(map(str, m["owner"].tolist())))
    _write_list(pm / "neighbour", "labelList", "neighbour", len(m["neighbour"]), "\n".join(map(str, m["neighbour"].tolist())))
    start, rows = len(m["neighbour"]), []
    for p in m["patches"]:
        rows.append(f"    {p['name']}\n    {{\n        type            patch;\n        nFaces          {p['n']};\n        startFace       {start};\n    }}")
        start += p["n"]
    _write_list(pm / "boundary", "polyBoundaryMesh", "boundary", len(m["patches"]), "\n".join(rows))


def build_pack(case_dir, layout="aligned", rows=2, cols=10, h_mm=1.9):
    """격자 파일(영역마다 polyMesh + mesh/regions.json)을 쓰고 요약(pack.json)을 돌려준다."""
    case_dir = pathlib.Path(case_dir); mesh_dir = case_dir / "mesh"
    t0 = time.time()
    G = voxelize(layout, rows, cols, h_mm)
    c = G["cell"]
    regions, interfaces, seen = [], [], set()
    for r, name in enumerate(G["names"]):
        m = _region_mesh(G, r)
        _write_polymesh(mesh_dir / name / "polyMesh", m)
        contacts = {G["names"][p["nb"]]: dict(faces=p["n"], area_m2=p["area_m2"]) for p in m["patches"] if p["nb"] >= 0}
        outer = next((p for p in m["patches"] if p["name"] == "outer"), None)
        regions.append(dict(name=name, n_cells=m["n_cells"], volume_m3=m["volume_m3"], x_mm=float(G["centres"][r, 0]),
                            y_mm=float(G["centres"][r, 1]), outer_area_m2=outer["area_m2"] if outer else 0.0, contacts=contacts))
        for p in m["patches"]:
            if p["nb"] >= 0 and (p["nb"], r) not in seen:
                seen.add((r, p["nb"]))
                other = G["names"][p["nb"]]
                interfaces.append(dict(regions=[name, other], patches=[f"{name}_to_{other}", f"{other}_to_{name}"], faces=p["n"],
                                       area_m2=p["area_m2"]))
    manifest = dict(version=1, units="m", regions=[dict(name=r["name"], kind="solid", polyMesh=f"{r['name']}/polyMesh") for r in regions],
                    interfaces=[dict(regions=i["regions"], patches=i["patches"], faces=i["faces"]) for i in interfaces])
    (mesh_dir / "regions.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    D, L = c["D_mm"] * 1e-3, c["L_mm"] * 1e-3
    area_cyl = math.pi * D * L + 2 * math.pi * D * D / 4
    band_area = c["band_mm"] * 1e-3 * L
    for r in regions:
        r["true_exposed_area_m2"] = area_cyl - len(r["contacts"]) * band_area
    pack = dict(layout=layout, rows=rows, cols=cols, h_mm=h_mm, cell=c, Rf_mm=G["Rf"],
                grid=[len(G["xs"]) - 1, len(G["ys"]) - 1, len(G["zs"]) - 1], dz_mm=float(G["zs"][1] - G["zs"][0]),
                total_cells=int(sum(r["n_cells"] for r in regions)), regions=regions, interfaces=interfaces,
                n_contacts=len(interfaces), contacts_per_cell=sorted({len(r["contacts"]) for r in regions}),
                seconds=round(time.time() - t0, 2))
    (case_dir / "pack.json").write_text(json.dumps(pack, ensure_ascii=False, indent=1), encoding="utf-8")
    np.save(case_dir / "pack_rid.npy", G["rid"][:, :, 0].astype(np.int16))
    np.save(case_dir / "pack_lines.npy", np.array([G["xs"], G["ys"]], dtype=object), allow_pickle=True)
    return pack


# ------------------------------------------------------------------ 케이스 파일
def reaction_block(chem, spent=0.0, heat_scale=tr0d.HEAT_SCALE_REPORT, max_step=2.0, kinetics="cell", gate=None,
                   soc_limiter=None, p=None):
    """케이스의 reactions 항목 하나. gate = (Tg, w) [K] 와 soc_limiter = S0 는 SPEC-LIT §163.12 의 shortCircuitGate ·
    socLimiter (없으면 쓰지 않는다 — 예전과 같은 케이스). p 를 주면 tr0d.params 대신 그 매개변수를 쓴다."""
    m = tr0d.specific(p if p is not None else tr0d.params(chem, heat_scale=heat_scale))
    sh = dict(m["short"]); sh["spent"] = spent
    if spent == 0.0: sh.pop("spent")
    block = dict(gasConstant=m["gasConstant"], sei=m["sei"], anode=m["anode"], cathode=m["cathode"],
                 electrolyte=m["electrolyte"], short=sh, maxTemperatureStep=max_step, kinetics=kinetics)
    if gate is not None: block["shortCircuitGate"] = dict(temperature=float(gate[0]), width=float(gate[1]))
    if soc_limiter is not None: block["socLimiter"] = float(soc_limiter)
    return {"thermalRunaway": block}


def write_pack_case(case_dir, pack, chem="NMC", T0_C=20.0, end_time=300.0, dt=0.5, kappa=KAPPA, h_dis=H_DIS,
                    g_contact=G_CONTACT, nail="cell01", heat_scale=tr0d.HEAT_SCALE_REPORT, name=None, kinetics=KINETICS,
                    true_area=False):
    """팩 케이스 파일(<이름>.cht.jsonc)을 쓴다. 관통 셀은 트리거 온도에서 시작하고(gamma = 0.51), 나머지는 T0."""
    case_dir = pathlib.Path(case_dir)
    p = tr0d.params(chem, heat_scale=heat_scale)
    T0 = T0_C + KELVIN
    trig = 25.0 + p["T_trig_rise"] + KELVIN
    c = pack["cell"]
    regions = []
    for r in pack["regions"]:
        rho = c["mass_kg"] / r["volume_m3"]
        h_eff = h_dis * r["true_exposed_area_m2"] / r["outer_area_m2"] if true_area else h_dis
        reg = dict(name=r["name"], material=dict(rho=round(rho, 3), c=c["cp"], kappa=list(kappa)),
                   reaction=("nail" if r["name"] == nail else "cell"),
                   patches=[dict(match="outer", T=dict(type="externalConvection", h=round(h_eff, 4), TInf=T0))])
        if r["name"] == nail: reg["initialT"] = round(trig, 3)
        regions.append(reg)
    interfaces = [dict(regionA=i["regions"][0], patchA=i["patches"][0], regionB=i["regions"][1], patchB=i["patches"][1],
                       Rc=i["area_m2"] / g_contact) for i in pack["interfaces"]]
    name = name or f"pack_{pack['layout']}_{chem}_{T0_C:+.0f}C"
    doc = dict(name=name, mesh=dict(regions="mesh/regions.json"), regions=regions, interfaces=interfaces,
               reactions=dict(cell=reaction_block(chem, 0.0, heat_scale, kinetics=kinetics),
                              nail=reaction_block(chem, p["gamma"], heat_scale, kinetics=kinetics)),
               initial=dict(T=T0), run=dict(steady=False, endTime=float(end_time), deltaT=float(dt)),
               numerics=dict(solver="PCG", preconditioner="DIC", tolerance=1e-9, maxIter=2000))
    path = case_dir / f"{name}.cht.jsonc"
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    meta = dict(name=name, chem=chem, T0_C=T0_C, end_time=end_time, dt=dt, kappa=list(kappa), h_dis=h_dis, g_contact=g_contact,
                nail=nail, trigger_C=trig - KELVIN, heat_scale=heat_scale, layout=pack["layout"], kinetics=kinetics,
                h_mm=pack["h_mm"], total_cells=pack["total_cells"])
    (case_dir / f"{name}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return path, meta


def write_stack_case(case_dir, chem="NMC", T0_C=25.0, n_cells=6, end_time=1500.0, dt=0.5, h_dis=H_DIS, G_inter=0.1151,
                     heat_scale=tr0d.HEAT_SCALE_REPORT, name=None, gate=None, soc_limiter=None):
    """0-D 모델과 같은 문제를 CFD 솔버로: 각형 셀 n 개를 영역 하나 = 격자 1칸으로 놓는다(집중정수 극한).
    셀 안 전도 저항이 없도록 열전도율을 크게 두고, 셀 사이는 Rc = A / G_inter, 주변은 h = G_amb / A_바깥."""
    case_dir = pathlib.Path(case_dir); case_dir.mkdir(parents=True, exist_ok=True)
    p = tr0d.params(chem, heat_scale=heat_scale)
    T0 = T0_C + KELVIN; trig = 25.0 + p["T_trig_rise"] + KELVIN
    D, W, H = p["D"], p["W"], p["H"]
    rho = p["M"] / (D * W * H)
    A_x = W * H
    regions, interfaces = [], []
    for i in range(n_cells):
        nm = f"cell{i + 1:02d}"
        end = i == 0 or i == n_cells - 1
        g = tr0d.g_amb(p, h_dis, end=end)
        A_out = 2 * D * H + 2 * W * D + (A_x if end else 0.0)
        bnd = dict(xmin=f"{nm}_xm", xmax=f"{nm}_xp", ymin="side_ym", ymax="side_yp", zmin="side_zm", zmax="side_zp")
        bc = dict(type="externalConvection", h=g / A_out, TInf=T0)
        patches = [dict(match=m, T=bc) for m in ("side_ym", "side_yp", "side_zm", "side_zp")]
        if i == 0: patches.append(dict(match=f"{nm}_xm", T=bc))
        if i == n_cells - 1: patches.append(dict(match=f"{nm}_xp", T=bc))
        reg = dict(name=nm, mesh=dict(bounds=dict(min=[i * D, 0.0, 0.0], max=[(i + 1) * D, W, H]), cells=[1, 1, 1], boundaries=bnd),
                   material=dict(rho=rho, c=p["Cp"], kappa=1.0e6), reaction=("nail" if i == 0 else "cell"), patches=patches)
        if i == 0: reg["initialT"] = trig
        regions.append(reg)
        if i < n_cells - 1:
            nx = f"cell{i + 2:02d}"
            interfaces.append(dict(regionA=nm, patchA=f"{nm}_xp", regionB=nx, patchB=f"{nx}_xm", Rc=A_x / G_inter))
    name = name or f"stack{n_cells}_{chem}_{T0_C:+.0f}C"
    doc = dict(name=name, regions=regions, interfaces=interfaces,
               reactions=dict(cell=reaction_block(chem, 0.0, heat_scale, gate=gate, soc_limiter=soc_limiter),
                              nail=reaction_block(chem, p["gamma"], heat_scale, soc_limiter=soc_limiter)),
               initial=dict(T=T0), run=dict(steady=False, endTime=float(end_time), deltaT=float(dt)),
               numerics=dict(solver="PCG", preconditioner="DIC", tolerance=1e-10, maxIter=500))
    path = case_dir / f"{name}.cht.jsonc"
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    meta = dict(name=name, chem=chem, T0_C=T0_C, end_time=end_time, dt=dt, h_dis=h_dis, G_inter=G_inter, n_cells=n_cells,
                trigger_C=trig - KELVIN, heat_scale=heat_scale, layout="stack")
    if gate is not None: meta["gate"] = list(gate)
    if soc_limiter is not None: meta["soc_limiter"] = soc_limiter
    (case_dir / f"{name}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return path, meta


# ------------------------------------------------------------------ 실행과 결과
def run_solver(case_path, snapshot_s=None, log=None, device="auto"):
    """ofgpu-cht (또는 device 에 따라 CPU 엔진 cpu3d.py) 를 돌린다. 결과: <이름>.history.csv, (선택) <이름>_snap/ , <이름>.log"""
    case_path = pathlib.Path(case_path)
    pre, label, gpu = solver_command(device)
    print(f"3-D device: {label}", flush=True)
    stem = case_path.name.replace(".cht.jsonc", "")
    hist = case_path.with_name(stem + ".history.csv")
    cmd = pre + [case_path.name, "-history", hist.name]
    if snapshot_s:
        cmd += ["-snapshots", stem + "_snap", "-snapshotInterval", str(snapshot_s)]
    logp = pathlib.Path(log) if log else case_path.with_name(stem + ".log")
    t0 = time.time()
    with open(logp, "w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=case_path.parent, stdout=fh, stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0
    if rc != 0:
        tail = "".join(open(logp, encoding="utf-8", errors="replace").readlines()[-12:])
        raise RuntimeError(f"{'ofgpu-cht' if gpu else 'cpu3d.py'} 가 실패했습니다 (exit {rc}).\n{tail}")
    return dict(history=str(hist), log=str(logp), wall_s=wall, gpu=gpu, solver=pre[-1], device=label)


def read_history(path):
    """history.csv → (시각 배열, 영역 이름, 평균 · 최고 온도[C] 배열 (영역 수, 시각 수), 반응 열 W)."""
    import csv
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    names = []
    for r in rows:
        if r["region"] not in names: names.append(r["region"])
        elif r["region"] == names[0] and len(names) > 1: break
    n = len(names); nt = len(rows) // n
    arr = lambda k: np.array([float(r[k] or 0.0) for r in rows[:n * nt]]).reshape(nt, n).T
    t = np.array([float(rows[i * n]["time"]) for i in range(nt)])
    return t, names, arr("T_mean") - KELVIN, arr("T_max") - KELVIN, arr("reaction_W"), arr("soc")


def summarize(case_path, judge_C=JUDGE_C, device=None):
    case_path = pathlib.Path(case_path)
    stem = case_path.name.replace(".cht.jsonc", "")
    meta = json.load(open(case_path.with_name(stem + ".meta.json"), encoding="utf-8"))
    t, names, Tm, Tx, Q, soc = read_history(case_path.with_name(stem + ".history.csv"))
    reach = []
    for i in range(len(names)):
        k = np.nonzero(Tm[i] >= judge_C)[0]
        reach.append(float(t[k[0]]) if len(k) else None)
    done = [r for r in reach if r is not None]
    n = len(names)
    out = dict(meta, n_cells=n, reached=len(done), t_reach_s=dict(zip(names, reach)),
               t_complete_s=(max(done) if len(done) == n else None),
               peak_mean_C={nm: float(Tm[i].max()) for i, nm in enumerate(names)},
               peak_local_C=float(Tx.max()), t_sim_s=float(t[-1]),
               energy_released_J=float(np.trapezoid(Q.sum(axis=0), t)) if hasattr(np, "trapezoid") else float(np.trapz(Q.sum(axis=0), t)))
    if len(done) == n and n > 1: out["interval_s"] = (max(done) - min(done)) / (n - 1)
    if device: out["device"] = device                        # 3-D 를 푼 장치 (GPU 이름 또는 cpu (numpy/scipy))
    others = [out["peak_mean_C"][nm] for nm in names if nm != meta.get("nail", "cell01")]
    out["neighbour_rise_K"] = (max(others) - meta["T0_C"]) if (others and len(done) <= 1) else None
    json.dump(out, open(case_path.with_name(stem + ".summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return out


if __name__ == "__main__":
    # python pack3d.py <작업 폴더> <layout> <chem> <T0_C> <end_time> [h_mm] [k_r] [kinetics] [heat_scale]
    ws, layout, chem, T0, tend = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
    h = float(sys.argv[6]) if len(sys.argv) > 6 else 1.9
    kr = float(sys.argv[7]) if len(sys.argv) > 7 else KAPPA[0]
    kin = sys.argv[8] if len(sys.argv) > 8 else KINETICS
    hs = float(sys.argv[9]) if len(sys.argv) > 9 else tr0d.HEAT_SCALE_REPORT
    d = pathlib.Path(ws) / f"{layout}_h{h:g}"
    if not (d / "pack.json").exists():
        pk = build_pack(d, layout, h_mm=h)
        print("mesh", pk["total_cells"], "cells", pk["n_contacts"], "contacts", pk["contacts_per_cell"], pk["seconds"], "s", flush=True)
    pk = json.load(open(d / "pack.json", encoding="utf-8"))
    path, meta = write_pack_case(d, pk, chem, T0, tend, kappa=(kr, kr, KAPPA[2]), kinetics=kin, heat_scale=hs,
                                 name=f"pack_{layout}_{chem}_{T0:+.0f}C_k{kr:g}_{kin}_s{hs:g}")
    r = run_solver(path, snapshot_s=None)
    s = summarize(path)
    tc = f"{s['t_complete_s']:.0f} s" if s["t_complete_s"] else "-"
    print(f"{layout} {chem} T0={T0:+.0f} k_r={kr:g} {kin} s{hs:g}: reached {s['reached']}/{s['n_cells']} complete {tc} peak mean {max(s['peak_mean_C'].values()):.0f} C "
          f"local {s['peak_local_C']:.0f} C  rise {s['neighbour_rise_K']}  wall {r['wall_s']:.1f} s", flush=True)
