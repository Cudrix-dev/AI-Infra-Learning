"""Day 18 - figures from one session directory, as plain SVG (no plotting library needed on the server).

    python day18/assets/make_figures.py SESSION_DIR --out DIR

  fig_log_w_hist.svg   log w = log pi_old - log mu per sampled token, processed vs raw mu (ratio_exp.json)
  fig_verl_ratio.svg   the traced verl run: max |r - 1| per policy-loss call (first vs later mini-batch) and the
                       range of the IS weight w in the same call (verl_trace.json)
  fig_verl_phases.svg  seconds per phase of each verl step (verl_trace.json, timing_s/*)
Colors: categorical slots 1-6 of a validated palette (blue, orange, aqua, yellow, magenta, green) on a white
surface; every mark has a <title> (hover text) and every figure a legend. Prints FIGURES: done.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
FONT = "font-family='system-ui, -apple-system, Segoe UI, sans-serif'"


def esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class SVG:
    def __init__(self, w, h, title):
        self.w, self.h, self.parts = w, h, []
        self.text(16, 24, title, size=15, weight=600)

    def text(self, x, y, s, size=12, color=TEXT, anchor="start", weight=400, rotate=None):
        tr = f" transform='rotate({rotate} {x} {y})'" if rotate is not None else ""
        self.parts.append(f"<text x='{x:.1f}' y='{y:.1f}' {FONT} font-size='{size}' fill='{color}' "
                          f"text-anchor='{anchor}' font-weight='{weight}'{tr}>{esc(s)}</text>")

    def line(self, x1, y1, x2, y2, color=GRID, width=1):
        self.parts.append(f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' stroke='{color}' "
                          f"stroke-width='{width}'/>")

    def rect(self, x, y, w, h, color, tip=None, rx=2):
        t = f"<title>{esc(tip)}</title>" if tip else ""
        self.parts.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{max(w, 0):.1f}' height='{max(h, 0):.1f}' rx='{rx}' "
                          f"fill='{color}'>{t}</rect>")

    def path(self, d, color, width=2, tip=None):
        t = f"<title>{esc(tip)}</title>" if tip else ""
        self.parts.append(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='{width}' "
                          f"stroke-linejoin='round'>{t}</path>")

    def legend(self, x, y, items):
        for i, (label, color) in enumerate(items):
            self.rect(x, y + 18 * i - 9, 12, 12, color)
            self.text(x + 18, y + 18 * i + 1, label, size=12, color=TEXT)

    def save(self, path: Path):
        path.write_text(f"<svg xmlns='http://www.w3.org/2000/svg' width='{self.w}' height='{self.h}' "
                        f"viewBox='0 0 {self.w} {self.h}'><rect width='100%' height='100%' fill='{SURFACE}'/>"
                        + "".join(self.parts) + "</svg>\n")


def fig_log_w(r: dict, out: Path) -> bool:
    h = r.get("hist_log_w")
    if not h:
        return False
    edges, series = h["edges"], [("processed mu (log softmax(z/T))", h["processed"], SERIES[0]),
                                 ("raw mu (log softmax(z), vLLM default)", h["raw"], SERIES[1])]
    W, H, x0, x1, y0, y1 = 760, 380, 70, 560, 50, 320
    s = SVG(W, H, f"log w = log pi_old - log mu per sampled token (T = {r['engine']['temperature']})")
    top = max(max(c) for _, c, _ in series)
    ymax = math.ceil(math.log10(top + 1))
    X = lambda v: x0 + (v - edges[0]) / (edges[-1] - edges[0]) * (x1 - x0)  # noqa: E731
    Y = lambda c: y1 - math.log10(c + 1) / ymax * (y1 - y0)  # noqa: E731
    for k in range(ymax + 1):
        s.line(x0, Y(10 ** k - 1), x1, Y(10 ** k - 1))
        s.text(x0 - 8, Y(10 ** k - 1) + 4, f"{10 ** k:,}" if k else "0", size=11, color=TEXT2, anchor="end")
    for v in (-1, -0.5, 0, 0.5, 1):
        s.text(X(v), y1 + 18, f"{v:g}", size=11, color=TEXT2, anchor="middle")
    s.line(x0, y1, x1, y1, color=TEXT2)
    s.text((x0 + x1) / 2, y1 + 38, "log w (clamped to [-1, 1]); TIS at C = 2 acts only right of log 2 = 0.69",
           size=12, color=TEXT2, anchor="middle")
    s.text(18, (y0 + y1) / 2, "tokens (log scale)", size=12, color=TEXT2, anchor="middle", rotate=-90)
    s.line(X(math.log(2)), y0, X(math.log(2)), y1, color=TEXT2)
    s.line(X(-math.log(2)), y0, X(-math.log(2)), y1, color=TEXT2)
    for label, counts, color in series:
        d = f"M{X(edges[0]):.1f},{Y(0):.1f}"
        for i, c in enumerate(counts):
            d += f" L{X(edges[i]):.1f},{Y(c):.1f} L{X(edges[i + 1]):.1f},{Y(c):.1f}"
        d += f" L{X(edges[-1]):.1f},{Y(0):.1f}"
        s.path(d, color, tip=f"{label}: {int(sum(counts))} tokens")
    wp, wr = r["w_processed"], r["w_raw"]
    s.legend(580, 70, [(n.split(" (")[0], c) for n, _, c in series])
    s.text(580, 120, f"processed: mean abs log w {wp['mean_abs_log_w']:.4f}", size=11, color=TEXT2)
    s.text(580, 136, f"raw: mean abs log w {wr['mean_abs_log_w']:.4f}", size=11, color=TEXT2)
    s.text(580, 152, f"MIS [1/2, 2] masks {wp['mis_frac_masked']:.4f} vs {wr['mis_frac_masked']:.4f}", size=11,
           color=TEXT2)
    s.text(580, 168, f"TIS at 2 truncates {wp['frac_hit']:.4f} vs {wr['frac_hit']:.4f}", size=11, color=TEXT2)
    s.save(out / "fig_log_w_hist.svg")
    return True


def fig_verl_ratio(t: dict, out: Path, mb: int = 2) -> bool:
    pg = t.get("pg", [])
    if not pg:
        return False
    n = len(pg)
    W, H = 760, 400
    s = SVG(W, H, "Traced verl run: PPO ratio r vs rollout-correction weight w, per policy-loss call")
    # panel A: max |r - 1|
    x0, x1, y0, y1 = 70, 360, 70, 320
    top = max(0.05, max(r["ratio_max_dev"] for r in pg)) * 1.1
    s.text(x0, 52, "max abs(r - 1), r = pi_theta / pi_old", size=12, color=TEXT2)
    for k in range(5):
        v = top * k / 4
        y = y1 - v / top * (y1 - y0)
        s.line(x0, y, x1, y)
        s.text(x0 - 8, y + 4, f"{v:.2f}", size=11, color=TEXT2, anchor="end")
    bw = (x1 - x0) / n
    for i, r in enumerate(pg):
        first = i % mb == 0
        v = r["ratio_max_dev"]
        hgt = v / top * (y1 - y0)
        c = SERIES[0] if first else SERIES[1]
        s.rect(x0 + i * bw + 3, y1 - max(hgt, 1.5), bw - 6, max(hgt, 1.5), c,
               tip=f"call {r['call']} ({'first' if first else 'later'} mini-batch): max abs(r-1) {v:.3g}, "
                   f"{r['bitwise_mismatch']} of {r['tokens']} tokens not bitwise equal to pi_old")
        if first:
            s.text(x0 + i * bw + bw / 2, y1 - 6, "0", size=11, color=TEXT, anchor="middle")
        s.text(x0 + i * bw + bw / 2, y1 + 16, str(r["call"]), size=11, color=TEXT2, anchor="middle")
    s.line(x0, y1, x1, y1, color=TEXT2)
    s.text((x0 + x1) / 2, y1 + 34, "policy-loss call (2 mini-batches per step)", size=12, color=TEXT2,
           anchor="middle")
    # panel B: w range
    x0b, x1b = 440, 730
    lo = min(r.get("is_weights", {}).get("min", 1) for r in pg)
    hi = max(r.get("is_weights", {}).get("max", 1) for r in pg)
    lo, hi = min(lo, 0.5), max(hi, 2.0)
    Yw = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)  # noqa: E731
    s.text(x0b, 52, "w = pi_old / mu: min to max (TIS cap 2)", size=12, color=TEXT2)
    for v in (0.5, 1.0, 1.5, 2.0):
        s.line(x0b, Yw(v), x1b, Yw(v), color=TEXT2 if v in (1.0, 2.0) else GRID)
        s.text(x0b - 8, Yw(v) + 4, f"{v:.1f}", size=11, color=TEXT2, anchor="end")
    for i, r in enumerate(pg):
        w = r.get("is_weights")
        if not w:
            continue
        c = SERIES[0] if i % mb == 0 else SERIES[1]
        s.rect(x0b + i * bw + bw / 2 - 5, Yw(w["max"]), 10, Yw(w["min"]) - Yw(w["max"]), c,
               tip=f"call {r['call']}: w in [{w['min']:.3f}, {w['max']:.3f}], mean {w['mean']:.4f}")
        s.text(x0b + i * bw + bw / 2, y1 + 16, str(r["call"]), size=11, color=TEXT2, anchor="middle")
    s.text((x0b + x1b) / 2, y1 + 34, "policy-loss call", size=12, color=TEXT2, anchor="middle")
    s.legend(70, 380, [("first mini-batch of a step (before any update)", SERIES[0])])
    s.legend(440, 380, [("later mini-batch (after one update)", SERIES[1])])
    s.save(out / "fig_verl_ratio.svg")
    return True


def fig_verl_phases(t: dict, out: Path) -> bool:
    steps = t.get("steps", [])
    if not steps:
        return False
    phases = ["gen", "old_log_prob", "ref", "adv", "update_actor", "update_weights"]
    W, H = 760, 140 + 36 * len(steps)
    s = SVG(W, H, "Traced verl run: seconds per phase of each step (timing_s)")
    x0, x1, y0 = 80, 640, 60
    tot = max(sum(st.get(f"timing_s/{p}", 0) for p in phases) for st in steps)
    for k in range(6):
        v = tot * k / 5
        x = x0 + v / tot * (x1 - x0)
        s.line(x, y0 - 6, x, y0 + 36 * len(steps))
        s.text(x, y0 + 36 * len(steps) + 16, f"{v:.1f}", size=11, color=TEXT2, anchor="middle")
    for i, st in enumerate(steps):
        y = y0 + 36 * i
        s.text(x0 - 8, y + 19, f"step {st['step']}", size=12, color=TEXT, anchor="end")
        x = x0
        for j, p in enumerate(phases):
            v = st.get(f"timing_s/{p}", 0) or 0
            w = v / tot * (x1 - x0)
            s.rect(x, y + 4, max(w - 2, 0.5), 24, SERIES[j], tip=f"step {st['step']} {p}: {v:.3f} s")
            x += w
        s.text(x + 6, y + 21, f"step total {st.get('timing_s/step', 0):.1f} s", size=11, color=TEXT2)
    yl = y0 + 36 * len(steps) + 40
    for j, p in enumerate(phases):
        s.rect(x0 + 110 * j, yl, 12, 12, SERIES[j])
        s.text(x0 + 110 * j + 16, yl + 10, p, size=11, color=TEXT)
    s.text(x0 + 330, yl + 40, "seconds (step 1 includes one-time warm-up)", size=12, color=TEXT2, anchor="middle")
    s.save(out / "fig_verl_phases.svg")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s, out = Path(a.session), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    made = []

    def load(n):
        try:
            return json.loads((s / n).read_text())
        except (OSError, ValueError):
            return None

    r, t = load("ratio_exp.json"), load("verl_trace.json")
    if r and fig_log_w(r, out):
        made.append("fig_log_w_hist.svg")
    if t and fig_verl_ratio(t, out):
        made.append("fig_verl_ratio.svg")
    if t and fig_verl_phases(t, out):
        made.append("fig_verl_phases.svg")
    print(f"FIGURES: done ({', '.join(made) or 'none: no inputs'}) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
