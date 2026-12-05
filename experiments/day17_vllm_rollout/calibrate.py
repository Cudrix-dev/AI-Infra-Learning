"""Day 17 - fit the simulator's step-cost model to this host's measured vLLM steps (GUIDE §3, Exp 12).

Inputs (both measured on the GPU, neither is the closed-loop sweep the simulator will then predict - held out):
  graph_default.json   pure-decode step time per batch size B (graph_bench --mode default)  -> decode_table
  serve.json           prefill probe: TTFT of one request vs prompt length P               -> per_prefill_token,
                                                                                             first_token_overhead
Model: step(rows, prefill_tokens) = interp(decode_table, rows) + per_prefill_token * prefill_tokens.
  per_prefill_token     least-squares slope of TTFT over P for P >= 512 (below that the step is fixed-cost bound)
  first_token_overhead  TTFT(P=16) - step(1 row, 16 tokens): admission, IPC and the wait for the next step boundary,
                        which the simulator does not model as a step
Also fits the straight line step = base + per_seq * B over B <= 64 for the GUIDE's "a + b x tokens" discussion.

    python experiments/day17_vllm_rollout/calibrate.py --graph graph_default.json --serve serve.json --out calib.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def lsq(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return my - b * mx, b


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--graph", required=True)
    ap.add_argument("--serve", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = json.loads(Path(a.graph).read_text())
    s = json.loads(Path(a.serve).read_text())
    table = sorted((r["B"], r["step_s"]) for r in g["rows"])
    small = [(b, t) for b, t in table if b <= 64]
    base, per_seq = lsq([b for b, _ in small], [t for _, t in small])
    pf = [r for r in s["prefill"] if r["P"] >= 512]
    _, per_tok = lsq([r["P"] for r in pf], [r["ttft_med"] for r in pf])
    p16 = next(r for r in s["prefill"] if r["P"] == 16)
    overhead = p16["ttft_med"] - (table[0][1] + per_tok * 16)
    out = {"base": base, "per_seq": per_seq, "per_prefill_token": per_tok, "per_kv_token": 0.0,
           "decode_table": table, "first_token_overhead": max(0.0, overhead),
           "note": f"calibrated from {Path(a.graph).name} + {Path(a.serve).name} prefill probe",
           "fit_line_B_le_64": {"base_ms": base * 1e3, "per_seq_us": per_seq * 1e6},
           "prefill_points": [(r["P"], r["ttft_med"]) for r in s["prefill"]]}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"CALIB decode line (B <= 64): step = {base * 1e3:.3f} ms + {per_seq * 1e6:.2f} us x B; table "
          f"{[(b, round(t * 1e3, 3)) for b, t in table]}")
    print(f"CALIB prefill: {per_tok * 1e6:.3f} us per prompt token (P >= 512 slope) = "
          f"{1 / per_tok / 1e3 if per_tok > 0 else float('nan'):.0f} k tokens/s; first-token overhead "
          f"{out['first_token_overhead'] * 1e3:.2f} ms")
    ok = per_tok > 0 and base > 0 and len(table) >= 5
    print(f"CALIBRATE: {'PASSED' if ok else 'FAILED'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
