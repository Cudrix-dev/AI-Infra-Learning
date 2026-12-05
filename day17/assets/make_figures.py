"""Draw the Day 17 figures from one session's JSON files (run on the server by run_server_once.sh, stage `figures`).

    python day17/assets/make_figures.py outputs/day17_vllm_rollout/session_<run-id> --out <dir>

Static SVGs for the GUIDE (GitHub renders them as images, so no hover layer): one measure per panel (no dual axes),
2 px lines, 8 px markers, recessive grid, a legend plus direct end labels for every multi-series panel, text in ink
colours only. Series colours: the dataviz reference palette's categorical slots in fixed order (blue, orange, aqua,
violet); the first three are validated all-pairs, violet is only used on line charts (adjacent pairs).
Figures (each skipped when its input is missing):
  d17_closed_loop.svg     Exp 1 + 12: tokens/s and TPOT p50 vs concurrency, measured vs the calibrated simulator
  d17_open_loop.svg       Exp 3 + 12: TTFT p99 vs offered load (fraction of capacity), measured vs simulator
  d17_graph_steps.svg     Exp 5: decode step time vs batch size per CUDA-graph mode (log scale)
  d17_tail_timeline.svg   Exp 9: running requests and tokens/s over one rollout batch
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

FONT = "Segoe UI, -apple-system, Helvetica, Arial, sans-serif"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]


class Svg:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.p = [f'<rect width="{w}" height="{h}" rx="12" fill="{SURFACE}"/>']

    def text(self, x, y, s, size=12, fill=INK2, anchor="start", weight="normal"):
        self.p.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
                      f'text-anchor="{anchor}" font-weight="{weight}">{html.escape(s)}</text>')

    def line(self, x1, y1, x2, y2, color=GRID, w=1.0, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.p.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
                      f'stroke-width="{w}"{d}/>')

    def poly(self, pts, color, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        s = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.p.append(f'<polyline points="{s}" fill="none" stroke="{color}" stroke-width="2" '
                      f'stroke-linejoin="round" stroke-linecap="round"{d}/>')

    def dot(self, x, y, color, hollow=False):
        fill = SURFACE if hollow else color
        self.p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{fill}" stroke="{SURFACE if not hollow else color}"'
                      f' stroke-width="2"/>')

    def save(self, path):
        Path(path).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
                              f'width="{self.w}" height="{self.h}">\n' + "\n".join(self.p) + "\n</svg>\n")


def nice_ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    t = math.floor(lo / step) * step
    out = []
    while t <= hi + 1e-9 * step:
        out.append(round(t, 10))
        t += step
    return out


def fmt(v):
    if v >= 1000:
        return f"{v / 1000:g}k"
    return f"{v:g}"


def panel(svg, x0, y0, w, h, series, title, xlabel, ylabel, xlog=False, ylog=False, xticks=None, ymin0=True):
    """series: [{"name", "pts": [(x, y)], "color", "dash", "hollow"}]. Draws axes, grid, lines, end labels."""
    xs = [x for s in series for x, _ in s["pts"]]
    ys = [y for s in series for _, y in s["pts"]]
    if not xs:
        return
    fx = (lambda v: math.log2(v)) if xlog else (lambda v: v)
    fy = (lambda v: math.log10(v)) if ylog else (lambda v: v)
    xa, xb = fx(min(xs)), fx(max(xs))
    if ylog:
        ya, yb = math.floor(fy(min(ys))), math.ceil(fy(max(ys)))
        yt = [10 ** k for k in range(ya, yb + 1)]
    else:
        yt = nice_ticks(0 if ymin0 else min(ys), max(ys) * 1.05)
        ya, yb = yt[0], yt[-1]
    multi = len(series) > 1                  # >= 2 series: a legend row under the title + direct end labels
    label_w = max(6.6 * len(s["name"]) for s in series) + 18 if multi else 0
    L, R, T, B = x0 + 58, x0 + w - 24 - label_w, y0 + (60 if multi else 38), y0 + h - 42
    if multi:
        legend(svg, L, y0 + 40, series)

    def X(v):
        return L + (fx(v) - xa) / ((xb - xa) or 1) * (R - L)

    def Y(v):
        return B - (fy(v) - (ya if not ylog else ya)) / ((yb - ya) or 1) * (B - T)
    svg.text(x0 + 8, y0 + 18, title, size=13.5, fill=INK, weight="600")
    for t in yt:
        svg.line(L, Y(t), R, Y(t))
        svg.text(L - 8, Y(t) + 4, fmt(t), size=11, fill=MUTED, anchor="end")
    for t in (xticks or sorted(set(xs))):
        svg.text(X(t), B + 16, fmt(t), size=11, fill=MUTED, anchor="middle")
    svg.line(L, B, R, B, color=MUTED, w=1)
    svg.text((L + R) / 2, B + 34, xlabel, size=11.5, anchor="middle")
    svg.p.append(f'<text transform="translate({x0 + 14:.1f},{(T + B) / 2:.1f}) rotate(-90)" font-family="{FONT}" '
                 f'font-size="11.5" fill="{INK2}" text-anchor="middle">{html.escape(ylabel)}</text>')
    ends = []
    for s in series:
        pts = sorted(s["pts"])
        svg.poly([(X(x), Y(y)) for x, y in pts], s["color"], s.get("dash"))
        for x, y in pts:
            svg.dot(X(x), Y(y), s["color"], s.get("hollow", False))
        ends.append([Y(pts[-1][1]), s["name"], X(pts[-1][0])])
    ends.sort()
    for i in range(1, len(ends)):                      # keep end labels 13 px apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 13)
    for yv, name, xv in ends if multi else []:
        svg.text(xv + 9, yv + 4, name, size=11, fill=INK2)


def legend(svg, x, y, series):
    for s in series:
        d = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        svg.p.append(f'<line x1="{x}" y1="{y - 4}" x2="{x + 22}" y2="{y - 4}" stroke="{s["color"]}" stroke-width="2"{d}/>')
        svg.dot(x + 11, y - 4, s["color"], s.get("hollow", False))
        svg.text(x + 28, y, s["name"], size=11.5)
        x += 36 + 7 * len(s["name"])


def load(s, n):
    p = Path(s) / f"{n}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("session")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    made = []
    serve, sim = load(a.session, "serve"), load(a.session, "sim_calib")
    simsw = {r["C"]: r for r in ((sim or {}).get("experiments", {}).get("sweep", {}).get("rows", []))}
    if serve:
        meas = serve["closed"]
        Cs = [r["C"] for r in meas]
        s1 = [{"name": "measured", "pts": [(r["C"], r["tok_s"]) for r in meas], "color": SERIES[0]}]
        s2 = [{"name": "measured", "pts": [(r["C"], r["tpot_p50"] * 1e3) for r in meas], "color": SERIES[0]}]
        if simsw:
            s1.append({"name": "simulator", "pts": [(c, simsw[c]["tok_s"]) for c in Cs if c in simsw], "color": SERIES[1],
                       "dash": "6 4", "hollow": True})
            s2.append({"name": "simulator", "pts": [(c, simsw[c]["tpot_p50"] * 1e3) for c in Cs if c in simsw],
                       "color": SERIES[1], "dash": "6 4", "hollow": True})
        svg = Svg(960, 380)
        panel(svg, 0, 20, 480, 340, s1, "Output tokens/s vs clients (closed loop)", "concurrent clients C (log2)",
              "tokens / s", xlog=True, xticks=Cs)
        panel(svg, 480, 20, 480, 340, s2, "TPOT p50 vs clients", "concurrent clients C (log2)", "TPOT p50 (ms)",
              xlog=True, xticks=Cs)
        svg.save(out / "d17_closed_loop.svg")
        made.append("d17_closed_loop.svg")
        if serve.get("open"):
            so = [{"name": "measured", "pts": [(r["frac"], r["ttft_p99"] * 1e3) for r in serve["open"]],
                   "color": SERIES[0]}]
            sop = (sim or {}).get("experiments", {}).get("open", {}).get("rows", [])
            if sop:
                so.append({"name": "simulator", "pts": [(r["frac"], r["ttft_p99"] * 1e3) for r in sop], "color": SERIES[1],
                           "dash": "6 4", "hollow": True})
            svg = Svg(560, 380)
            panel(svg, 0, 20, 560, 340, so, "TTFT p99 vs offered load (open loop, Poisson)",
                  "offered rate / measured capacity", "TTFT p99 (ms, log)", ylog=True,
                  xticks=[r["frac"] for r in serve["open"]])
            svg.save(out / "d17_open_loop.svg")
            made.append("d17_open_loop.svg")
    gs = [(m, load(a.session, f"graph_{m}")) for m in ("default", "piecewise", "full_decode_only", "eager")]
    gs = [(m, g) for m, g in gs if g]
    if gs:
        names = {"default": "default (FULL_AND_PIECEWISE)", "piecewise": "PIECEWISE",
                 "full_decode_only": "FULL_DECODE_ONLY", "eager": "eager (no graphs)"}
        ser = [{"name": names[m], "pts": [(r["B"], r["step_s"] * 1e3) for r in g["rows"]], "color": SERIES[i]}
               for i, (m, g) in enumerate(gs)]
        svg = Svg(760, 420)
        panel(svg, 0, 10, 760, 400, ser, "Pure-decode step time vs batch size", "batch size B (log2)",
              "step time (ms, log)", xlog=True, ylog=True, xticks=[1, 2, 4, 8, 16, 32, 64, 128, 256])
        svg.save(out / "d17_graph_steps.svg")
        made.append("d17_graph_steps.svg")
    tail = load(a.session, "tail")
    if tail:
        tl = tail["tail"]["timeline"]
        svg = Svg(960, 380)
        panel(svg, 0, 20, 480, 340, [{"name": "running", "pts": [(r["t"], r["active"]) for r in tl], "color": SERIES[0]}],
              "Requests still running", "seconds since the batch started", "running requests",
              xticks=nice_ticks(0, tl[-1]["t"], 6))
        panel(svg, 480, 20, 480, 340, [{"name": "tok/s", "pts": [(r["t"], r["tok_s"]) for r in tl], "color": SERIES[0]}],
              "Generated tokens per second", "seconds since the batch started", "tokens / s",
              xticks=nice_ticks(0, tl[-1]["t"], 6))
        svg.save(out / "d17_tail_timeline.svg")
        made.append("d17_tail_timeline.svg")
    print(f"FIGURES: done ({len(made)}: {', '.join(made)}) -> {out}")


if __name__ == "__main__":
    main()
