#!/usr/bin/env python3
# meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
# Source-available, not Open Source. See LICENSE at the repository root.
# No GPL-licensed source was consulted.
"""
cantera_mixdiff.py - write the NH3/air oracle tables of SPEC-LIT 133.17.

An OFFLINE tool. It runs Cantera 3.2.0 as an external oracle and writes two
small CSV files; nothing in Cargo, npm or any runtime path imports Cantera.

    python tools/oracle/cantera_mixdiff.py --out reference/cantera-mixdiff

writes `mixdiff.csv` (858 rows: Cantera's `mix_diff_coeffs`) and
`binary.csv` (91 rows: `binary_diff_coeffs` at X_NH3 = 0.5) and prints each
file's sha256, which `reference/PROVENANCE.md` pins (rows
`cantera-mixdiff-mix` and `cantera-mixdiff-binary`).

The venv (never a shared Python):

    py -3.12 -m venv <scratch>/venv
    <scratch>/venv/Scripts/python -m pip install cantera==3.2.0
    <scratch>/venv/Scripts/python -I tools/oracle/cantera_mixdiff.py --out reference/cantera-mixdiff

Any Cantera version but 3.2.0 is refused by name: the tables are defined on
that release.

Licence basis. Cantera is BSD-3-Clause. The files are numerical output of a
run of it; no Cantera source, data file or mechanism is copied, and Cantera
is neither distributed nor a dependency, so NOTICE carries no Cantera
licence (docs/20a section 0: only copied code puts a licence into NOTICE).
The phase is written here from public-domain inputs, not from gri30.yaml
(GRI-Mech 3.0 has a disclaimer and no licence, SPEC-LIT 129.6).

Inputs.
- Lennard-Jones 12-6 constants: Svehla, "Estimated viscosities and thermal
  conductivities of gases at high temperatures", NASA TR R-132 (1962), NTRS
  19630012982, Table I(a), pp. 20-23 (a US-Government work, public domain),
  read from the page images: sigma (Angstrom) and eps/k (K) -
  NH3 2.900/558.3, Air 3.711/78.6, N2 3.798/71.4, O2 3.467/106.7,
  Ar 3.542/93.3. No dipole moment or polarizability is given to Cantera.
- Element weights N, H, O, Ar are Cantera's own (facts); the pseudo-element
  `Ai` carries air's 28.9647 g/mol, so the AIR member is air as one
  pseudo-species. Its geometry is `atom`, which does not enter D.
- Thermo: constant cp with T-min 200 K and T-max 1500 K, so Cantera fits
  its transport over 200-1500 K. cp does not enter D.
- Dry air: N2 0.78084, O2 0.20946, Ar 0.00934 (US Standard Atmosphere
  1976), normalised over the three.

States: T in {200, 250, 293.15, 300, 350, 400, 500, 600, 800, 1000, 1200,
1500} K at 101325 Pa, plus 300 K at 202650 Pa; X_NH3 in {0, 0.01, 0.05,
0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99, 1}, the rest air - as AIR in `nh3_air`,
split N2/O2/Ar in `nh3_n2_o2_ar`. `pure = 1` flags a member whose X is
exactly 1 (Cantera writes D = 0 there). Numbers are Python `repr`; the
files are ASCII with LF line ends.
"""
import argparse
import hashlib
import os
import sys

SVEHLA = {  # NASA TR R-132 Table I(a): (sigma Angstrom, eps/k K)
    "NH3": (2.900, 558.3),
    "AIR": (3.711, 78.6),
    "N2": (3.798, 71.4),
    "O2": (3.467, 106.7),
    "AR": (3.542, 93.3),
}
COMPOSITION = {  # (elements, transport geometry)
    "NH3": ("{N: 1, H: 3}", "nonlinear"),
    "AIR": ("{Ai: 1}", "atom"),
    "N2": ("{N: 2}", "linear"),
    "O2": ("{O: 2}", "linear"),
    "AR": ("{Ar: 1}", "atom"),
}
TEMPERATURES = [200.0, 250.0, 293.15, 300.0, 350.0, 400.0, 500.0, 600.0, 800.0, 1000.0, 1200.0, 1500.0]
X_NH3 = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0]
DRY_AIR = [("N2", 0.78084), ("O2", 0.20946), ("AR", 0.00934)]
MIXTURES = [("nh3_air", ["NH3", "AIR"]), ("nh3_n2_o2_ar", ["NH3", "N2", "O2", "AR"])]


def phase_yaml(names):
    """The phase definition, written from the inputs above."""
    text = (
        "units: {length: cm, quantity: mol, activation-energy: cal/mol}\n"
        "elements:\n- symbol: Ai\n  atomic-weight: 28.9647\n"
        "phases:\n- name: gas\n  thermo: ideal-gas\n  elements: [N, H, O, Ar, Ai]\n"
        f"  species: [{', '.join(names)}]\n  transport: mixture-averaged\n"
        "  state: {T: 300.0, P: 1 atm}\n"
        "species:\n"
    )
    for name in names:
        sigma, eps = SVEHLA[name]
        elements, geometry = COMPOSITION[name]
        text += (
            f"- name: {name}\n  composition: {elements}\n"
            "  thermo: {model: constant-cp, T0: 298.15 K, h0: 0 J/mol, s0: 0 J/mol/K, "
            "cp0: 29.1 J/mol/K, T-min: 200 K, T-max: 1500 K}\n"
            f"  transport: {{model: gas, geometry: {geometry}, diameter: {sigma}, well-depth: {eps}}}\n"
        )
    return text


def mole_fractions(names, x):
    """X_NH3 = x; the rest air, as AIR or split over dry air's three."""
    out = {"NH3": x}
    if names == ["NH3", "AIR"]:
        out["AIR"] = 1.0 - x
    else:
        total = sum(v for _, v in DRY_AIR)
        for name, v in DRY_AIR:
            out[name] = (1.0 - x) * v / total
    return out


def tables(ct):
    """The two tables' lines, header first."""
    states = [(t, ct.one_atm) for t in TEMPERATURES] + [(300.0, 2.0 * ct.one_atm)]
    mix = ["mixture,T_K,p_Pa,X_NH3,member,W_kgmol,X,Y,D_mix_m2s,pure"]
    binary = ["mixture,T_K,p_Pa,i,j,D_bin_m2s"]
    for label, names in MIXTURES:
        gas = ct.Solution(yaml=phase_yaml(names))
        w = [float(v) / 1000.0 for v in gas.molecular_weights]
        print(f"{label}: W {w}; Cantera fit errors {dict(gas.transport_fitting_errors)}")
        for t, p in states:
            for x in X_NH3:
                gas.TPX = t, p, mole_fractions(names, x)
                d = gas.mix_diff_coeffs
                xs = [float(v) for v in gas.X]
                ys = [float(v) for v in gas.Y]
                for k, name in enumerate(names):
                    pure = 1 if xs[k] == 1.0 else 0
                    mix.append(",".join([label, repr(t), repr(p), repr(x), name, repr(w[k]),
                                         repr(xs[k]), repr(ys[k]), repr(float(d[k])), str(pure)]))
            gas.TPX = t, p, mole_fractions(names, 0.5)
            b = gas.binary_diff_coeffs
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    binary.append(",".join([label, repr(t), repr(p), names[i], names[j],
                                            repr(float(b[i][j]))]))
    return mix, binary


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--out", required=True, help="directory to write mixdiff.csv and binary.csv into")
    args = ap.parse_args()
    try:
        import cantera as ct
    except ImportError:
        return "cantera_mixdiff: Cantera is not importable; run from the venv the docstring describes"
    if ct.__version__ != "3.2.0":
        return f"cantera_mixdiff: Cantera {ct.__version__} refused - the oracle is defined on Cantera 3.2.0"
    mix, binary = tables(ct)
    os.makedirs(args.out, exist_ok=True)
    for name, lines in (("mixdiff.csv", mix), ("binary.csv", binary)):
        data = ("\n".join(lines) + "\n").encode("ascii")
        with open(os.path.join(args.out, name), "wb") as f:
            f.write(data)
        print(f"{name}: {len(lines) - 1} rows, sha256 {hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
