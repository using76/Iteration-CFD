#!/usr/bin/env python3
# meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
# Source-available, not Open Source. See LICENSE at the repository root.
# No GPL-licensed source was consulted.
"""site.py - the docs/vv portal (docs/19 §6 P, §7-2, §8).

Reads the VER/VAL records docs/vv/results/<id>.json and their formula manifests
docs/vv/formulas/<id>.json, holds both to docs/19 §8 (keys in order, types, enums, pairing)
and renders docs/vv/site/: an index and one static HTML page per id (equations, parameters,
both engines' status, inline SVG charts with a legend and a data table, metrics, notes,
sources), byte-identical run to run. The site is generated on demand and not tracked by
git (the JSON files are the record); equations are typeset in the reader's browser by
KaTeX 0.19.1 from jsDelivr pinned with subresource integrity, and offline the page shows
the TeX source the manifest records. This tool never opens a URL.

Usage:
  python -I tools/vv/site.py [--vv-dir DIR] [--out DIR]   build (after a passing check) - default DIR docs/vv, OUT DIR/site
  python -I tools/vv/site.py --check [--vv-dir DIR]       verify the data only; write nothing
  python -I tools/vv/site.py --lint [--out DIR]           structural HTML check of a built site
  python -I tools/vv/site.py --selftest                   every rule, in temporary folders
Exit 0 ok, 1 a problem (named on stderr), 2 the tool could not do its work. Python standard library only.
"""
import argparse
import contextlib
import hashlib
import html
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
from html.parser import HTMLParser
from typing import NamedTuple

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_VV = os.path.join(ROOT, "docs", "vv")
ID_PATTERN = r"^[A-Z]+-[0-9]{2}(-[A-Za-z0-9]+)*$"
ID_RE = re.compile(ID_PATTERN)
RESULTS_KEYS = ("section", "engines", "field", "charts", "metrics", "notes")
ENGINE_KEYS = ("label", "comparable", "reason")
CHART_KEYS = ("title", "x_label", "y_label", "x_log", "y_log", "caption", "series")
SERIES_KEYS = ("label", "engine", "style", "x", "y")
METRIC_KEYS = ("label", "f64", "single", "expect")
FORMULAS_KEYS = ("id", "title", "intro", "equations", "parameters", "sources")
EQUATION_KEYS = ("env", "tex")
SOURCE_KEYS = ("cite", "doi_or_url")
ENGINES = ("exact", "f64", "ref", "single")
STYLES = ("dash", "dots", "line")
ENVS = ("equation",)
KATEX_CSS = ("https://cdn.jsdelivr.net/npm/katex@0.19.1/dist/katex.min.css",
             "sha384-WwGtaC6ywCHxA5cstpj/3+xIZvTez8dq2IcBQaXRkenHZ7FVVq1ZROtURwfbtTlG")
KATEX_JS = ("https://cdn.jsdelivr.net/npm/katex@0.19.1/dist/katex.min.js",
            "sha384-a1WQdjRj162i159OYq041X6I4K8NenkrI09LlPmiHg0YOb7CR+wJOraXwK9abpnE")
SERIES_LIGHT = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SERIES_DARK = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")
SURFACE = {"light": ("#ffffff", "#191919", "#666666"), "dark": ("#191919", "#efefef", "#9c9c9c")}  # surface, text, secondary
FLAG_WORDS = ("out of band", "MISSED", "UNCONVERGED")
VERDICT_KO = ("판정(통과/빗나감)은 ofgpu-validate의 레지스트리가 내립니다(SPEC-LIT §69, §94); "
              "이 표는 기록된 값입니다.")
KATEX_KO = "수식은 온라인이면 KaTeX 0.19.1 (MIT)로 조판하고, 오프라인이면 TeX 원문을 보입니다."
VOID = frozenset("area base br col embed hr img input link meta source track wbr".split())
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")


class Problem(NamedTuple):
    rel: str
    path: str
    what: str

    def __str__(self):
        return f"{self.rel}: {self.path}: {self.what}" if self.path else f"{self.rel}: {self.what}"


class ToolError(Exception):
    """The tool could not do its work (exit 2)."""


# ---- reading: the strict JSON of docs/19 §8 ----
class _JsonRefusal(ValueError):
    pass


def _pairs_hook(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise _JsonRefusal(f"duplicate key {k!r}")
        out[k] = v
    return out


def _constant(name):
    raise _JsonRefusal(f"non-finite literal {name}")


def load_strict(path, rel):
    """(bytes, parsed document or None, problems): byte rules first, then the strict parse."""
    with open(path, "rb") as f:
        data = f.read()
    problems = []
    if data.startswith(b"\xef\xbb\xbf"):
        problems.append(Problem(rel, "", "bytes: starts with a byte-order mark"))
    if b"\r" in data:
        problems.append(Problem(rel, "", "bytes: CR (\\r) found; docs/vv files are LF-only"))
    if not data.endswith(b"\n") or data.endswith(b"\n\n"):
        problems.append(Problem(rel, "", "bytes: does not end with exactly one newline"))
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        problems.append(Problem(rel, "", f"not JSON: not UTF-8 ({e})"))
        return data, None, problems
    try:
        doc = json.loads(text, object_pairs_hook=_pairs_hook, parse_constant=_constant)
    except _JsonRefusal as e:
        problems.append(Problem(rel, "", f"not JSON: {e}"))
        return data, None, problems
    except ValueError as e:
        problems.append(Problem(rel, "", f"not JSON: {e}"))
        return data, None, problems
    return data, doc, problems


def _is_number(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    return isinstance(v, int) or math.isfinite(v)


def _got(v):
    r = repr(v)
    if len(r) > 60:
        r = r[:57] + "..."
    return f"got {r} ({type(v).__name__})"


def _join(path, key):
    if isinstance(key, int):
        return f"{path}[{key}]"
    return key if path in ("", "(top)") else f"{path}.{key}"


_KINDS = {
    "str": ("a str", lambda v: isinstance(v, str)),
    "nstr": ("a non-empty str", lambda v: isinstance(v, str) and v != ""),
    "bool": ("a bool", lambda v: isinstance(v, bool)),
    "list": ("a list", lambda v: isinstance(v, list)),
    "nlist": ("a non-empty list", lambda v: isinstance(v, list) and len(v) > 0),
    "object": ("an object", lambda v: isinstance(v, dict)),
    "numnull": ("a number or null", lambda v: v is None or _is_number(v)),
    "objnull": ("an object or null", lambda v: v is None or isinstance(v, dict)),
}


class _Check:
    """The problems of one file, each at a JSON path."""

    def __init__(self, rel):
        self.rel = rel
        self.problems = []

    def add(self, path, what):
        self.problems.append(Problem(self.rel, path, what))

    def value(self, v, path, kind):
        desc, ok = _KINDS[kind]
        if ok(v):
            return True
        self.add(path, f"expected {desc}, {_got(v)}")
        return False

    def obj(self, v, path, want):
        """An object whose keys are exactly `want`, in order; the object (even when its keys differ) or None."""
        if not self.value(v, path, "object"):
            return None
        if tuple(v) != tuple(want):
            self.add(path, f"keys are [{', '.join(v)}] - docs/19 §8 wants [{', '.join(want)}] in this order")
        return v

    def field(self, o, path, key, kind):
        """o[key] checked as `kind` when present (a missing key is the keys problem); the value or None."""
        if key not in o:
            return None
        v = o[key]
        return v if self.value(v, _join(path, key), kind) else None

    def enum(self, o, path, key, allowed):
        if key not in o:
            return
        v = o[key]
        if self.value(v, _join(path, key), "str") and v not in allowed:
            self.add(_join(path, key), f"{v!r} is not one of {', '.join(allowed)}")

    def unique(self, items, path, key):
        seen = {}
        for i, it in enumerate(items):
            v = it.get(key) if isinstance(it, dict) else None
            if not isinstance(v, str) or v == "":
                continue
            if v in seen:
                self.add(f"{path}[{i}].{key}", f"{v!r} repeats {path}[{seen[v]}].{key}")
            else:
                seen[v] = i


def _check_series(c, s, path):
    if c.obj(s, path, SERIES_KEYS) is None:
        return
    c.field(s, path, "label", "nstr")
    c.enum(s, path, "engine", ENGINES)
    c.enum(s, path, "style", STYLES)
    lens = {}
    for axis in ("x", "y"):
        v = s.get(axis)
        if axis not in s or not c.value(v, _join(path, axis), "list"):
            continue
        if not v:
            c.add(path, f"{axis} is empty")
            continue
        lens[axis] = len(v)
        for j, p in enumerate(v):
            c.value(p, f"{path}.{axis}[{j}]", "numnull")
    if len(lens) == 2 and lens["x"] != lens["y"]:
        c.add(path, f"x has {lens['x']} points, y has {lens['y']}")


def check_results(rel, stem, doc):
    c = _Check(rel)
    if c.obj(doc, "(top)", RESULTS_KEYS) is None:
        return c.problems
    sec = c.field(doc, "", "section", "str")
    if sec is not None and sec != stem:
        c.add("section", f"{sec!r} is not the file's id {stem!r}")
    eng = doc.get("engines")
    if "engines" in doc and c.obj(eng, "engines", ("f64", "single")) is not None:
        for key in ("f64", "single"):
            if key not in eng:
                continue
            p = f"engines.{key}"
            if c.obj(eng[key], p, ENGINE_KEYS) is not None:
                c.field(eng[key], p, "label", "nstr")
                c.field(eng[key], p, "comparable", "bool")
                c.field(eng[key], p, "reason", "str")
    c.field(doc, "", "field", "objnull")
    charts = c.field(doc, "", "charts", "list")
    for i, ch in enumerate(charts or []):
        p = f"charts[{i}]"
        if c.obj(ch, p, CHART_KEYS) is None:
            continue
        c.field(ch, p, "title", "nstr")
        for key, kind in (("x_label", "str"), ("y_label", "str"), ("x_log", "bool"), ("y_log", "bool"),
                          ("caption", "str")):
            c.field(ch, p, key, kind)
        for j, s in enumerate(c.field(ch, p, "series", "list") or []):
            _check_series(c, s, f"{p}.series[{j}]")
    c.unique(charts or [], "charts", "title")
    metrics = c.field(doc, "", "metrics", "list")
    for i, m in enumerate(metrics or []):
        p = f"metrics[{i}]"
        if c.obj(m, p, METRIC_KEYS) is None:
            continue
        c.field(m, p, "label", "nstr")
        for key in ("f64", "single", "expect"):
            c.field(m, p, key, "numnull")
    c.unique(metrics or [], "metrics", "label")
    for i, n in enumerate(c.field(doc, "", "notes", "list") or []):
        c.value(n, f"notes[{i}]", "str")
    return c.problems


def check_formulas(rel, stem, doc):
    c = _Check(rel)
    if c.obj(doc, "(top)", FORMULAS_KEYS) is None:
        return c.problems
    fid = c.field(doc, "", "id", "str")
    if fid is not None and fid != stem:
        c.add("id", f"{fid!r} is not the file's id {stem!r}")
    c.field(doc, "", "title", "nstr")
    c.field(doc, "", "intro", "nstr")
    for i, e in enumerate(c.field(doc, "", "equations", "nlist") or []):
        p = f"equations[{i}]"
        if c.obj(e, p, EQUATION_KEYS) is not None:
            c.enum(e, p, "env", ENVS)
            c.field(e, p, "tex", "nstr")
    c.field(doc, "", "parameters", "object")
    for i, s in enumerate(c.field(doc, "", "sources", "nlist") or []):
        p = f"sources[{i}]"
        if c.obj(s, p, SOURCE_KEYS) is not None:
            c.field(s, p, "cite", "nstr")
            c.field(s, p, "doi_or_url", "nstr")
    return c.problems


def _json_names(d):
    try:
        names = os.listdir(d)
    except OSError as e:
        raise ToolError(f"cannot read {d}: {e}") from e
    return sorted(n for n in names if n.endswith(".json") and os.path.isfile(os.path.join(d, n)))


def check_tree(vv_dir):
    """All problems of results/ and formulas/ (file-name order) and the (id, results, formulas,
    sha256 results, sha256 formulas) of every id whose two files parsed, ids sorted."""
    problems, docs = [], {"results": {}, "formulas": {}}
    for sub, checker in (("results", check_results), ("formulas", check_formulas)):
        d = os.path.join(vv_dir, sub)
        for name in _json_names(d):
            rel, stem = f"{sub}/{name}", name[:-len(".json")]
            if not ID_RE.match(stem):
                problems.append(Problem(rel, "", f"the file name is not an id ({ID_PATTERN})"))
                continue
            try:
                data, doc, probs = load_strict(os.path.join(d, name), rel)
            except OSError as e:
                raise ToolError(f"cannot read {rel}: {e}") from e
            if doc is not None:
                probs += checker(rel, stem, doc)
                docs[sub][stem] = (doc, hashlib.sha256(data).hexdigest())
            else:
                docs[sub][stem] = None
            problems += probs
    for sub, other in (("results", "formulas"), ("formulas", "results")):
        for stem in sorted(set(docs[sub]) - set(docs[other])):
            problems.append(Problem(f"{sub}/{stem}.json", "", f"no {other}/{stem}.json"))
    problems.sort(key=lambda p: p.rel)
    pairs = []
    for stem in sorted(set(docs["results"]) & set(docs["formulas"])):
        r, f = docs["results"][stem], docs["formulas"][stem]
        if r is not None and f is not None:
            pairs.append((stem, r[0], f[0], r[1], f[1]))
    return problems, pairs


def _report_check(problems, pairs, vv_dir):
    if problems:
        _print_problems(problems)
        print(f"vv: {len(problems)} problems in {len({p.rel for p in problems})} files", file=sys.stderr)
        return 1
    ids = [p[0] for p in pairs]
    print(f"vv: {len(ids)} results and {len(ids)} formulas files conform to docs/19 §8: {', '.join(ids)}")
    return 0


# ---- charts: inline SVG, honest ranges (D5) ----
PX0, PX1, PY0, PY1 = 72.0, 624.0, 16.0, 344.0


def _esc(v):
    return html.escape(str(v), quote=True)


def _f2(v):
    return f"{v:.2f}"


def _g6(v):
    s = f"{v:.6g}"
    return "0" if s == "-0" else s


def _log_axis(vals):
    lo = math.floor(math.log10(min(vals)))
    hi = math.ceil(math.log10(max(vals)))
    if hi == lo:
        hi += 1
    stride = max(1, math.ceil((hi - lo) / 8))
    return float(lo), float(hi), [(float(e), f"1e{e}") for e in range(lo, hi + 1, stride)]


def _lin_axis(vals):
    lo, hi = min(vals), max(vals)
    if lo == hi:
        d = 1.0 if lo == 0 else abs(lo) * 0.1
        lo, hi = lo - d, hi + d
    k = math.floor(math.log10((hi - lo) / 7))
    for kk in range(k - 1, k + 4):
        for m in (1, 2, 5):
            s = m * 10.0 ** kk
            a, b = math.floor(lo / s), math.ceil(hi / s)
            if b - a + 1 <= 8:
                return a * s, b * s, [(i * s, _g6(i * s)) for i in range(a, b + 1)]
    raise AssertionError("no nice step")  # unreachable: 5 * 10^(k+3) spans any range in one interval


def _axis(vals, log):
    if log:
        vals = [v for v in vals if v > 0]
        if not vals:
            return 0.0, 1.0, [(0.0, "1e0"), (1.0, "1e1")]
        return _log_axis(vals)
    if not vals:
        return 0.0, 1.0, [(0.0, "0"), (1.0, "1")]
    return _lin_axis(vals)


def _drawable(v, log):
    return v is not None and (not log or v > 0)


def _base_label(label):
    for suffix in (" (f64)", " (single)"):
        if label.endswith(suffix):
            return label[: -len(suffix)]
    return label


def _colours(series):
    """The colour token of each series: s1..s8 by base label in order of first appearance among
    f64/single series, text-2 for a 9th base label and beyond and for ref, text for exact."""
    slots, out = {}, []
    for s in series:
        if s["engine"] == "ref":
            out.append("text-2")
        elif s["engine"] == "exact":
            out.append("text")
        else:
            k = slots.setdefault(_base_label(s["label"]), len(slots) + 1)
            out.append(f"s{k}" if k <= 8 else "text-2")
    return out


def _diamond(x, y, h=4.5):
    return (f"M{_f2(x)},{_f2(y - h)} L{_f2(x + h)},{_f2(y)} L{_f2(x)},{_f2(y + h)} "
            f"L{_f2(x - h)},{_f2(y)} Z")


def _swatch(style, few, col):
    """The legend's 28x12 picture of a series' mark."""
    c = f"var(--{col})"
    if style == "line":
        body = f'<line x1="2" y1="6" x2="26" y2="6" stroke-width="2" style="stroke:{c}"/>'
        if few:
            body += f'<circle cx="14" cy="6" r="4" style="fill:{c}"/>'
    elif style == "dash":
        body = (f'<line x1="1" y1="6" x2="27" y2="6" stroke-width="1.5" stroke-dasharray="6 4" '
                f'style="stroke:{c}"/>')
    elif few:
        body = f'<path d="{_diamond(14, 6)}" stroke-width="1.5" style="stroke:{c};fill:var(--surface)"/>'
    else:
        body = f'<circle cx="14" cy="6" r="1.5" style="fill:{c}"/>'
    return f'<svg class="sw" width="28" height="12" viewBox="0 0 28 12" aria-hidden="true">{body}</svg>'


def _series_svg(s, col, sx, sy, x_log, y_log):
    """One series' marks: polylines broken at undrawn points, markers with a <title> each."""
    c = f"var(--{col})"
    label, style, few = s["label"], s["style"], len(s["x"]) <= 20
    segs, cur, marks = [], [], []
    for x, y in zip(s["x"], s["y"]):
        if not (_drawable(x, x_log) and _drawable(y, y_log)):
            if cur:
                segs.append(cur)
            cur = []
            continue
        px, py = sx(x), sy(y)
        cur.append((px, py))
        tip = f"<title>{_esc(f'{label}: x = {x!r}, y = {y!r}')}</title>"
        if style == "line" and few:
            marks.append(f'<circle cx="{_f2(px)}" cy="{_f2(py)}" r="4" style="fill:{c}">{tip}</circle>')
        elif style == "dots" and few:
            marks.append(f'<path d="{_diamond(px, py)}" stroke-width="1.5" '
                         f'style="stroke:{c};fill:var(--surface)">{tip}</path>')
        elif style == "dots":
            marks.append(f'<circle cx="{_f2(px)}" cy="{_f2(py)}" r="1.5" style="fill:{c}">{tip}</circle>')
    if cur:
        segs.append(cur)
    out = []
    if style in ("line", "dash"):
        width = ' stroke-width="2"' if style == "line" else ' stroke-width="1.5" stroke-dasharray="6 4"'
        tip = "" if (style == "line" and few) else f"<title>{_esc(label)}</title>"
        for seg in segs:
            if len(seg) < 2:
                continue
            pts = " ".join(f"{_f2(px)},{_f2(py)}" for px, py in seg)
            out.append(f'<polyline points="{pts}" fill="none"{width} style="stroke:{c}">{tip}</polyline>')
    return (f'<g class="series" data-colour="{col}">' + "".join(out) + "".join(marks) + "</g>")


def _cell(v):
    return "—" if v is None else _esc(repr(v))


def render_chart(chart, n):
    """<figure id="chart-n">: the title, the SVG, the legend, the "not drawn" note, the caption and the data table."""
    xl, yl, series = chart["x_log"], chart["y_log"], chart["series"]
    xs, ys, undrawn = [], [], 0
    for s in series:
        for x, y in zip(s["x"], s["y"]):
            if _drawable(x, xl) and _drawable(y, yl):
                xs.append(x)
                ys.append(y)
            else:
                undrawn += 1
    (x0, x1, xt), (y0, y1, yt) = _axis(xs, xl), _axis(ys, yl)

    def sx(v):
        u = math.log10(v) if xl else v
        return PX0 + (u - x0) / (x1 - x0) * (PX1 - PX0)

    def sy(v):
        u = math.log10(v) if yl else v
        return PY1 - (u - y0) / (y1 - y0) * (PY1 - PY0)

    def gx(u):
        return PX0 + (u - x0) / (x1 - x0) * (PX1 - PX0)

    def gy(u):
        return PY1 - (u - y0) / (y1 - y0) * (PY1 - PY0)

    parts = [f'<svg viewBox="0 0 640 400" role="img" aria-label="{_esc(chart["title"])}">']
    for u, lab in xt:
        parts.append(f'<line class="grid" x1="{_f2(gx(u))}" y1="{_f2(PY0)}" x2="{_f2(gx(u))}" y2="{_f2(PY1)}"/>'
                     f'<text class="tick" x="{_f2(gx(u))}" y="{_f2(PY1 + 16)}" text-anchor="middle">{_esc(lab)}</text>')
    for u, lab in yt:
        parts.append(f'<line class="grid" x1="{_f2(PX0)}" y1="{_f2(gy(u))}" x2="{_f2(PX1)}" y2="{_f2(gy(u))}"/>'
                     f'<text class="tick" x="{_f2(PX0 - 6)}" y="{_f2(gy(u) + 4)}" text-anchor="end">{_esc(lab)}</text>')
    parts.append(f'<line class="axis" x1="{_f2(PX0)}" y1="{_f2(PY1)}" x2="{_f2(PX1)}" y2="{_f2(PY1)}"/>'
                 f'<line class="axis" x1="{_f2(PX0)}" y1="{_f2(PY0)}" x2="{_f2(PX0)}" y2="{_f2(PY1)}"/>')
    parts.append(f'<text class="axl" x="{_f2((PX0 + PX1) / 2)}" y="392" text-anchor="middle">'
                 f'{_esc(chart["x_label"])}</text>'
                 f'<text class="axl" x="14" y="{_f2((PY0 + PY1) / 2)}" text-anchor="middle" '
                 f'transform="rotate(-90 14 {_f2((PY0 + PY1) / 2)})">{_esc(chart["y_label"])}</text>')
    cols = _colours(series)
    for s, col in zip(series, cols):
        parts.append(_series_svg(s, col, sx, sy, xl, yl))
    parts.append("</svg>")
    legend = "".join(f'<li>{_swatch(s["style"], len(s["x"]) <= 20, col)} {_esc(s["label"])}</li>'
                     for s, col in zip(series, cols))
    parts.append(f'<ul class="legend">{legend}</ul>')
    if undrawn:
        word = "point" if undrawn == 1 else "points"
        parts.append(f'<p class="undrawn">{undrawn} {word} not drawn: null, or not positive on a log axis</p>')
    parts.append(f"<figcaption>{_esc(chart['caption'])}</figcaption>")
    rows = "".join(f"<tr><td>{_esc(s['label'])}</td><td>{_esc(s['engine'])}</td><td>{_cell(x)}</td>"
                   f"<td>{_cell(y)}</td></tr>" for s in series for x, y in zip(s["x"], s["y"]))
    parts.append("<details><summary>데이터 표</summary><table class=\"data\"><thead><tr><th>계열</th><th>엔진</th>"
                 f"<th>x</th><th>y</th></tr></thead><tbody>{rows}</tbody></table></details>")
    return (f'<figure id="chart-{n}"><h3>{_esc(chart["title"])}</h3>' + "\n".join(parts) + "</figure>")


# ---- pages ----
def _css():
    def props(mode, series):
        surf, text, text2 = SURFACE[mode]
        slots = "".join(f"--s{i}:{c};" for i, c in enumerate(series, 1))
        return f"--surface:{surf};--text:{text};--text-2:{text2};{slots}"
    return (
        f":root{{{props('light', SERIES_LIGHT)}}}\n"
        f"@media (prefers-color-scheme: dark){{:root{{{props('dark', SERIES_DARK)}}}}}\n"
        "body{margin:0;background:var(--surface);color:var(--text);"
        "font:15px/1.55 system-ui,-apple-system,'Segoe UI','Malgun Gothic',sans-serif}\n"
        "header,main,footer{max-width:960px;margin:0 auto;padding:12px 20px}\n"
        "header a{color:var(--text);font-weight:600;text-decoration:none}\n"
        "a{color:var(--s1)}\nh1{font-size:1.5em}h2{font-size:1.2em;margin-top:2em}h3{font-size:1em}\n"
        "table{border-collapse:collapse;margin:.5em 0}th,td{border-bottom:1px solid "
        "color-mix(in srgb,var(--text-2) 35%,transparent);padding:3px 10px;text-align:left;vertical-align:top}\n"
        "td.num{font-variant-numeric:tabular-nums;text-align:right}\n"
        "div.eq{overflow-x:auto;margin:.6em 0}div.eq code{white-space:pre-wrap;color:var(--text-2)}\n"
        # a named monospace face: a Korean system's default one (GulimChe) draws U+005C as a won sign,
        # which would show the offline TeX as "₩frac"
        "code,pre{font-family:Consolas,'Cascadia Mono',Menlo,'DejaVu Sans Mono',monospace}\n"
        "figure{margin:1.5em 0;max-width:640px}figure svg[role=img]{width:100%;max-width:640px;height:auto}\n"
        ".grid{stroke:var(--text-2);stroke-opacity:.25;stroke-width:1}.axis{stroke:var(--text-2);stroke-width:1}\n"
        ".tick{fill:var(--text-2);font-size:11px}.axl{fill:var(--text);font-size:13px}\n"
        "ul.legend{list-style:none;padding:0;margin:.3em 0;display:flex;flex-wrap:wrap;gap:4px 16px}\n"
        "ul.legend li{white-space:nowrap}svg.sw{vertical-align:middle}\n"
        "p.undrawn,figcaption,footer{color:var(--text-2);font-size:.9em}\n"
        "span.tag{display:inline-block;border:1px solid var(--text-2);border-radius:3px;padding:0 4px;"
        "font-size:.8em;margin-right:6px}\n"
        "li.flag{border-left:3px solid var(--s8);padding-left:6px}\npre{overflow-x:auto}\n"
    )


_KATEX_RUN = ('document.addEventListener("DOMContentLoaded",function(){if(!window.katex){return;}'
              'document.querySelectorAll("div.eq").forEach(function(el){'
              'katex.render(el.textContent,el,{displayMode:true,throwOnError:false});});});')


def _page(title, body, footer_files):
    files = "".join(f"<li><code>{_esc(rel)}</code> sha256 <code>{sha}</code></li>" for rel, sha in footer_files)
    return (
        "<!DOCTYPE html>\n<html lang=\"ko\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"<title>{_esc(title)}</title>\n"
        f"<link rel=\"stylesheet\" href=\"{KATEX_CSS[0]}\" integrity=\"{KATEX_CSS[1]}\" crossorigin=\"anonymous\">\n"
        f"<script defer src=\"{KATEX_JS[0]}\" integrity=\"{KATEX_JS[1]}\" crossorigin=\"anonymous\"></script>\n"
        f"<style>\n{_css()}</style>\n</head>\n<body>\n"
        "<header><a href=\"index.html\">VER/VAL 결과 포털</a></header>\n"
        f"<main>\n{body}\n</main>\n"
        f"<footer><p>원본 데이터 (docs/vv):</p><ul>{files}</ul><p>{_esc(KATEX_KO)}</p></footer>\n"
        f"<script>{_KATEX_RUN}</script>\n</body>\n</html>\n"
    )


def _num_td(v):
    if v is None:
        return '<td class="num">—</td>'
    return f'<td class="num" title="{_esc(repr(v))}">{_esc(_g6(v))}</td>'


def _yes(b):
    return "예" if b else "아니오"


def _section(sid, heading, inner):
    return f'<section id="{sid}">\n<h2>{_esc(heading)}</h2>\n{inner}\n</section>'


def _note_li(note):
    cls = ' class="flag"' if any(w in note for w in FLAG_WORDS) else ""
    for tag in ("f64", "single"):
        if note.startswith(tag + ":"):
            return f'<li{cls}><span class="tag">{tag}</span>{_esc(note[len(tag) + 1:].lstrip())}</li>'
    return f"<li{cls}>{_esc(note)}</li>"


def _source_li(src):
    ref = src["doi_or_url"]
    if DOI_RE.match(ref):
        link = f'<a href="https://doi.org/{_esc(ref)}">doi:{_esc(ref)}</a>'
    elif ref.startswith(("http://", "https://")):
        link = f'<a href="{_esc(ref)}">{_esc(ref)}</a>'
    else:
        link = _esc(ref)
    return f"<li>{_esc(src['cite'])} — {link}</li>"


def _param_value(v):
    if isinstance(v, str):
        return _esc(v)
    return f"<code>{_esc(json.dumps(v, ensure_ascii=False))}</code>"


def render_page(pair):
    pid, r, f, sha_r, sha_f = pair
    eqs = "\n".join(f'<div class="eq"><code>{_esc(e["tex"])}</code></div>' for e in f["equations"])
    params = "".join(f"<tr><td>{_esc(k)}</td><td>{_param_value(v)}</td></tr>" for k, v in f["parameters"].items())
    engines = "".join(f"<tr><td>{k}</td><td>{_esc(e['label'])}</td><td>{_yes(e['comparable'])}</td>"
                      f"<td>{_esc(e['reason'])}</td></tr>" for k, e in r["engines"].items())
    charts = ("\n".join(render_chart(c, i) for i, c in enumerate(r["charts"], 1))
              or "<p>이 절은 수렴 그래프를 기록하지 않았습니다.</p>")
    metrics = "".join(f"<tr><td>{_esc(m['label'])}</td>{_num_td(m['f64'])}{_num_td(m['single'])}"
                      f"{_num_td(m['expect'])}</tr>" for m in r["metrics"])
    notes = "".join(_note_li(n) for n in r["notes"]) or "<li>메모 없음</li>"
    parts = [
        f"<h1>{_esc(f['title'])}</h1>\n<p>{_esc(f['intro'])}</p>",
        _section("equations", "수식", eqs),
        _section("parameters", "매개변수",
                 f"<table><thead><tr><th>이름</th><th>값</th></tr></thead><tbody>{params}</tbody></table>"),
        _section("engines", "엔진", "<table><thead><tr><th>키</th><th>레이블</th><th>비교 가능</th><th>사유</th>"
                 f"</tr></thead><tbody>{engines}</tbody></table>"),
        _section("charts", "수렴 그래프", charts),
        _section("metrics", "지표", "<table><thead><tr><th>지표</th><th>f64</th><th>single</th><th>expect</th>"
                 f"</tr></thead><tbody>{metrics}</tbody></table>\n<p>{_esc(VERDICT_KO)}</p>"),
        _section("notes", "메모", f"<ul>{notes}</ul>"),
        _section("sources", "참고 문헌", "<ol>" + "".join(_source_li(s) for s in f["sources"]) + "</ol>"),
    ]
    if r["field"] is not None:
        parts.append(_section("field", "필드",
                              f"<pre>{_esc(json.dumps(r['field'], ensure_ascii=False, indent=2))}</pre>"))
    return _page(f"{pid} — {f['title']}", "\n".join(parts),
                 [(f"results/{pid}.json", sha_r), (f"formulas/{pid}.json", sha_f)])


def render_index(pairs):
    rows = "".join(
        f'<tr><td><a href="{_esc(pid)}.html">{_esc(pid)}</a></td><td>{_esc(f["title"])}</td>'
        f'<td>{_yes(r["engines"]["f64"]["comparable"])}</td><td>{_yes(r["engines"]["single"]["comparable"])}</td>'
        f'<td class="num">{len(r["charts"])}</td><td class="num">{len(r["metrics"])}</td>'
        f'<td class="num">{len(r["notes"])}</td></tr>' for pid, r, f, _, _ in pairs)
    intro = ("이 포털은 VER/VAL 절이 남긴 결과(docs/vv/results)와 그 수식(docs/vv/formulas)을 보입니다. "
             "페이지는 저장소에 넣지 않고 <code>python -I tools/vv/site.py</code>로 다시 만듭니다. "
             + _esc(VERDICT_KO))
    body = (f"<h1>VER/VAL 결과 포털</h1>\n<p>{intro}</p>\n<table><thead><tr><th>id</th><th>제목</th>"
            "<th>f64 실행</th><th>single 실행</th><th>그래프</th><th>지표</th><th>메모</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>")
    files = [x for pid, _, _, sr, sf in pairs for x in ((f"results/{pid}.json", sr), (f"formulas/{pid}.json", sf))]
    return _page("VER/VAL 결과 포털", body, files)


def build(vv_dir, out_dir):
    """Check, then write index.html and <id>.html for every id and delete any other *.html in out_dir."""
    problems, pairs = check_tree(vv_dir)
    if problems:
        return _report_check(problems, pairs, vv_dir)
    pages = {"index.html": render_index(pairs)}
    for pair in pairs:
        pages[f"{pair[0]}.html"] = render_page(pair)
    try:
        os.makedirs(out_dir, exist_ok=True)
        for name in sorted(os.listdir(out_dir)):
            if name.endswith(".html") and name not in pages and os.path.isfile(os.path.join(out_dir, name)):
                os.remove(os.path.join(out_dir, name))
        for name, text in pages.items():
            with open(os.path.join(out_dir, name), "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
    except OSError as e:
        raise ToolError(f"cannot write {out_dir}: {e}") from e
    print(f"site: wrote {len(pages)} pages to {out_dir}")
    return 0


# ---- --lint: the structure of a built site (html.parser) ----
class _Lint(HTMLParser):
    def __init__(self, name):
        super().__init__(convert_charrefs=True)
        self.name, self.problems, self.stack = name, [], []
        self.ids, self.links, self.counts = {}, [], {"html": 0, "head": 0, "body": 0, "script": 0}
        self.titles, self.in_title, self.charset = [], False, False

    def bad(self, line, what):
        self.problems.append(Problem(self.name, f"line {line}", what))

    def _attrs(self, tag, attrs, line):
        a = dict(attrs)
        if tag in ("html", "head", "body", "script"):
            self.counts[tag] += 1
        if tag == "html" and not a.get("lang"):
            self.bad(line, "<html> has no lang")
        if tag == "meta" and (a.get("charset") or "").lower() == "utf-8":
            self.charset = True
        if "id" in a:
            if a["id"] in self.ids:
                self.bad(line, f"id {a['id']!r} repeats line {self.ids[a['id']]}")
            else:
                self.ids[a["id"]] = line
        if "href" in a and tag != "link":
            self.links.append((line, a.get("href") or ""))
        if tag == "script" and "src" in a:
            self._pinned(line, "<script src>", a, a["src"], KATEX_JS)
        if tag == "link" and (a.get("rel") or "").lower() == "stylesheet":
            self._pinned(line, "<link rel=stylesheet>", a, a.get("href"), KATEX_CSS)

    def _pinned(self, line, what, a, url, pin):
        if url != pin[0] or a.get("integrity") != pin[1] or a.get("crossorigin") != "anonymous":
            self.bad(line, f"{what} {url!r} is not D2's pinned KaTeX file with its integrity and crossorigin")

    def handle_starttag(self, tag, attrs):
        line = self.getpos()[0]
        self._attrs(tag, attrs, line)
        if tag == "title" and self.stack and self.stack[-1][0] == "head":
            self.in_title = True
            self.titles.append("")
        if tag not in VOID:
            self.stack.append((tag, line))

    def handle_startendtag(self, tag, attrs):
        self._attrs(tag, attrs, self.getpos()[0])

    def handle_endtag(self, tag):
        line = self.getpos()[0]
        if tag in VOID:
            return
        if tag == "title":
            self.in_title = False
        if self.stack and self.stack[-1][0] == tag:
            self.stack.pop()
            return
        if not self.stack:
            self.bad(line, f"stray </{tag}>")
            return
        top, at = self.stack[-1]
        self.bad(line, f"</{tag}> closes <{top}> opened at line {at}")
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        if self.in_title:
            self.titles[-1] += data

    def finish(self, text):
        self.feed(text)
        self.close()
        line = text.count("\n") + 1
        for tag, at in self.stack:
            self.bad(at, f"unclosed <{tag}> opened at line {at}")
        if not text.startswith("<!DOCTYPE html>"):
            self.bad(1, "does not start with <!DOCTYPE html>")
        for tag in ("html", "head", "body"):
            if self.counts[tag] != 1:
                self.bad(line, f"{self.counts[tag]} <{tag}> elements, want one")
        if len(self.titles) != 1 or not self.titles[0].strip():
            self.bad(line, "want one non-empty <title> in <head>")
        if not self.charset:
            self.bad(line, 'no <meta charset="utf-8">')
        if self.counts["script"] > 2:
            self.bad(line, f"{self.counts['script']} <script> elements, at most 2")


_HREF_RE = re.compile(r"^([^/\\#?:]+\.html)?(?:#(.+))?$")


def lint_site(out_dir):
    """The structural problems of every *.html directly in out_dir, file-name order."""
    try:
        names = sorted(n for n in os.listdir(out_dir)
                       if n.endswith(".html") and os.path.isfile(os.path.join(out_dir, n)))
    except OSError as e:
        raise ToolError(f"cannot read {out_dir}: {e}") from e
    if not names:
        raise ToolError(f"no *.html in {out_dir}; build the site first")
    pages, problems = {}, []
    for name in names:
        with open(os.path.join(out_dir, name), encoding="utf-8") as f:
            text = f.read()
        lint = _Lint(name)
        lint.finish(text)
        pages[name] = lint
    for name in names:
        lint = pages[name]
        for line, href in lint.links:
            if href.startswith(("http://", "https://")):
                continue
            m = _HREF_RE.match(href) if href else None
            if not m or not (m.group(1) or m.group(2)):
                lint.bad(line, f"href {href!r} is neither http(s) nor a page of the site")
                continue
            target = m.group(1) or name
            if target not in pages:
                lint.bad(line, f"href {href!r}: no {target} in the site")
            elif m.group(2) and m.group(2) not in pages[target].ids:
                lint.bad(line, f"href {href!r}: no id {m.group(2)!r} in {target}")
        problems += lint.problems
    return problems


# ---- selftest ----
def _st_pair():
    results = {
        "section": "VER-99",
        "engines": {"f64": {"label": "f64 build", "comparable": True, "reason": "ran"},
                    "single": {"label": "single build", "comparable": False, "reason": "not run"}},
        "field": None,
        "charts": [{"title": "error against h", "x_label": "h", "y_label": "L2 error",
                    "x_log": True, "y_log": True, "caption": "a test chart",
                    "series": [
                        {"label": "upwind (f64)", "engine": "f64", "style": "line",
                         "x": [0.25, 0.125, 0.0625], "y": [0.1, 0.05, 0.025]},
                        {"label": "upwind (single)", "engine": "single", "style": "dots",
                         "x": [0.25, 0.125, 0.0625], "y": [0.1, 0.05, 0.026]},
                        {"label": "slope 1", "engine": "ref", "style": "dash",
                         "x": [0.25, 0.0625], "y": [0.1, 0.025]}]}],
        "metrics": [{"label": "order upwind", "f64": 1.0, "single": 0.98, "expect": 1.0},
                    {"label": "order other", "f64": None, "single": 2.01, "expect": 2.0}],
        "notes": ["a note holding <script>& in its text", "f64: out of band on the coarse level"],
    }
    formulas = {
        "id": "VER-99", "title": "VER-99: 시험 항목", "intro": "선택 시험용 개요.",
        "equations": [{"env": "equation", "tex": "\\frac{a}{b} \\le c & d"}],
        "parameters": {"a": 1, "name": "x", "nested": {"k": [1, 2]}},
        "sources": [{"cite": "Roache (2002)", "doi_or_url": "10.1115/1.1436090"},
                    {"cite": "A book", "doi_or_url": "none (a book)"}],
    }
    return results, formulas


def _st_write(vv, results, formulas):
    for sub, doc in (("results", results), ("formulas", formulas)):
        os.makedirs(os.path.join(vv, sub), exist_ok=True)
        if doc is not None:
            with open(os.path.join(vv, sub, "VER-99.json"), "w", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")


def _st_edit_bytes(path, fn):
    with open(path, "rb") as f:
        data = f.read()
    with open(path, "wb") as f:
        f.write(fn(data))


def _st_mutations():
    """S2-S15: (name, mutate(vv, results, formulas) -> None, contract substring)."""
    def doc(fn, which="r"):
        def m(vv, r, f):
            fn(r if which == "r" else f)
            _st_write(vv, r, f)
        return m

    def raw(fn, which="results"):
        def m(vv, r, f):
            _st_write(vv, r, f)
            _st_edit_bytes(os.path.join(vv, which, "VER-99.json"), fn)
        return m

    def drop_formulas(vv, r, f):
        _st_write(vv, r, None)

    def copy_file(vv, r, f):
        _st_write(vv, r, f)
        shutil.copyfile(os.path.join(vv, "results", "VER-99.json"),
                        os.path.join(vv, "results", "VER-99 copy.json"))

    return [
        ("S2 engine f32", doc(lambda r: r["charts"][0]["series"][0].update(engine="f32")),
         "results/VER-99.json: charts[0].series[0].engine: 'f32' is not one of exact, f64, ref, single"),
        ("S3 dropped y point", doc(lambda r: r["charts"][0]["series"][1]["y"].pop()),
         "charts[0].series[1]: x has 3 points, y has 2"),
        ("S4 section is not the stem", doc(lambda r: r.update(section="VER-98")),
         "section: 'VER-98' is not the file's id 'VER-99'"),
        ("S5 formulas removed", drop_formulas, "results/VER-99.json: no formulas/VER-99.json"),
        ("S6 metric a string", doc(lambda r: r["metrics"][0].update(f64="0.85")),
         "metrics[0].f64: expected a number or null, got '0.85' (str)"),
        ("S7 metric a bool", doc(lambda r: r["metrics"][1].update(single=True)),
         "metrics[1].single: expected a number or null, got True (bool)"),
        ("S8 sources dropped", doc(lambda f: f.pop("sources"), "f"),
         "formulas/VER-99.json: (top): keys are [id, title, intro, equations, parameters] - "
         "docs/19 §8 wants [id, title, intro, equations, parameters, sources] in this order"),
        ("S9 NaN literal", raw(lambda b: b.replace(b"0.025", b"NaN", 1)), "not JSON: non-finite literal NaN"),
        ("S10 CR", raw(lambda b: b.replace(b"\n", b"\r\n")), "bytes: CR (\\r) found; docs/vv files are LF-only"),
        ("S11 BOM", raw(lambda b: b"\xef\xbb\xbf" + b), "bytes: starts with a byte-order mark"),
        ("S12 duplicated key", raw(lambda b: b.replace(b'"field": null,', b'"field": null,\n  "field": null,')),
         "not JSON: duplicate key 'field'"),
        ("S13 file name not an id", copy_file,
         "results/VER-99 copy.json: the file name is not an id (" + ID_PATTERN + ")"),
        ("S14 two charts one title", doc(lambda r: r["charts"].append(json.loads(json.dumps(r["charts"][0])))),
         "charts[1].title: 'error against h' repeats charts[0].title"),
        ("S15 env align", doc(lambda f: f["equations"][0].update(env="align"), "f"),
         "equations[0].env: 'align' is not one of equation"),
    ]


def _st_read_tree(d):
    out = {}
    for name in sorted(os.listdir(d)):
        with open(os.path.join(d, name), "rb") as f:
            out[name] = f.read()
    return out


def _st_lint_copy(tmp, site, tag, fn):
    """Copy the built site, edit VER-99.html with fn(text) -> text, return lint_site's problems."""
    dst = os.path.join(tmp, "lint_" + tag)
    shutil.copytree(site, dst)
    page = os.path.join(dst, "VER-99.html")
    if not os.path.isfile(page):
        return ["the build wrote no VER-99.html"]
    with open(page, encoding="utf-8") as f:
        text = f.read()
    with open(page, "w", encoding="utf-8", newline="\n") as f:
        f.write(fn(text))
    return [str(p) for p in lint_site(dst)]


def _st_chart(series, x_log=True, y_log=True):
    return {"title": "t", "x_label": "x", "y_label": "y", "x_log": x_log, "y_log": y_log,
            "caption": "c", "series": series}


def selftest():
    fails = []
    k = 0

    def case(name, ok, detail=""):
        nonlocal k
        k += 1
        if not ok:
            fails.append(f"{name}: {detail}")

    with tempfile.TemporaryDirectory() as tmp:
        vv = os.path.join(tmp, "vv")
        r, f = _st_pair()
        _st_write(vv, r, f)
        probs, pairs = check_tree(vv)
        case("S1 the valid pair passes", not probs and [p[0] for p in pairs] == ["VER-99"],
             f"problems {[str(p) for p in probs]}, ids {[p[0] for p in pairs]}")
        for i, (name, mutate, want) in enumerate(_st_mutations()):
            bad = os.path.join(tmp, f"bad{i}")
            r, f = _st_pair()
            mutate(bad, r, f)
            got = [str(p) for p in check_tree(bad)[0]]
            case(name, len(got) == 1 and want in got[0], f"want one problem with {want!r}, got {got}")
        site_a, site_b, site_c = (os.path.join(tmp, n) for n in ("site_a", "site_b", "site_c"))
        moved = os.path.join(tmp, "elsewhere", "deeper", "vv")
        shutil.copytree(vv, moved)
        with contextlib.redirect_stdout(io.StringIO()):
            codes = (build(vv, site_a), build(vv, site_b), build(moved, site_c))
        ta, tb, tc = (_st_read_tree(d) for d in (site_a, site_b, site_c))
        case("S16 builds are byte-identical", codes == (0, 0, 0) and ta == tb == tc
             and sorted(ta) == ["VER-99.html", "index.html"], f"codes {codes}, files {sorted(ta)}")
        page = ta.get("VER-99.html", b"").decode("utf-8")
        lint = [str(p) for p in lint_site(site_a)]
        scripts = [v.decode("utf-8").count("<script") for v in ta.values()]
        case("S17 lint passes, 2 scripts a page, text escaped",
             not lint and scripts == [2, 2] and "&lt;script&gt;&amp;" in page
             and "\\le c &amp; d" in page and "<script>&" not in page,
             f"lint {lint}, scripts {scripts}")
        got = _st_lint_copy(tmp, site_a, "table", lambda t: t.replace("</table>", "", 1))
        case("S18a a deleted </table> is named", len(got) == 1 and "<table> opened at line" in got[0], f"{got}")
        got = _st_lint_copy(tmp, site_a, "id", lambda t: t.replace('id="notes"', 'id="metrics"', 1))
        case("S18b a duplicated id is named", len(got) == 1 and "'metrics'" in got[0], f"{got}")
        got = _st_lint_copy(tmp, site_a, "href",
                            lambda t: t.replace("</main>", '<p><a href="VER-98.html">x</a></p></main>', 1))
        case("S18c a dead link is named", len(got) == 1 and "VER-98.html" in got[0], f"{got}")
    s = render_chart(_st_chart([{"label": "a (f64)", "engine": "f64", "style": "line",
                                 "x": [1.0, 2.0, 3.0, 4.0], "y": [1.0, None, 0.0, 0.1]}]), 1)
    svg = s.split("</svg>")[0]
    case("S19 null and 0.0 on a log axis are not drawn", "2 points not drawn" in s and svg.count("<circle") == 2
         and "y = 0.0" not in svg and "y = None" not in svg, f"{svg.count('<circle')} markers")
    nine = [{"label": f"scheme{i} (f64)", "engine": "f64", "style": "line", "x": [1.0, 2.0], "y": [1.0, 2.0]}
            for i in range(1, 10)]
    colours = re.findall(r'<g class="series" data-colour="([^"]+)"', render_chart(_st_chart(nine, False, False), 1))
    case("S20 the 9th base label is drawn in the secondary colour",
         colours == [f"s{i}" for i in range(1, 9)] + ["text-2"], f"colours {colours}")
    for line in fails:
        print("FAIL " + line, file=sys.stderr)
    print(f"site selftest: {k - len(fails)} of {k} cases pass")
    return 1 if fails else 0


def _print_problems(problems):
    for p in problems:
        print(str(p), file=sys.stderr)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="The docs/vv portal (docs/19 §6 P, §7-2, §8).")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify the data only; write nothing")
    mode.add_argument("--lint", action="store_true", help="structural HTML check of a built site")
    mode.add_argument("--selftest", action="store_true", help="every rule, in temporary folders")
    ap.add_argument("--vv-dir", default=None, help="the vv folder (default docs/vv)")
    ap.add_argument("--out", default=None, help="the site folder (default <vv-dir>/site)")
    a = ap.parse_args(argv)
    vv_dir = a.vv_dir if a.vv_dir is not None else DEFAULT_VV
    out_dir = a.out if a.out is not None else os.path.join(vv_dir, "site")
    try:
        if a.selftest:
            return selftest()
        if a.lint:
            problems = lint_site(out_dir)
            if problems:
                _print_problems(problems)
                print(f"site: {len(problems)} problems in {len({p.rel for p in problems})} pages", file=sys.stderr)
                return 1
            n = len([x for x in os.listdir(out_dir) if x.endswith(".html")])
            print(f"site: {n} pages structurally valid")
            return 0
        if a.check:
            problems, pairs = check_tree(vv_dir)
            return _report_check(problems, pairs, vv_dir)
        return build(vv_dir, out_dir)
    except ToolError as e:
        print(f"vv: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
