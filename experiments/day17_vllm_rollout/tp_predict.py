"""Day 17 - Exp 14 [derived]: two GPUs as TP=2 or as two replicas (DP=2)? A prediction, not a measurement (GUIDE §8).

This rental has ONE GPU, so nothing here ran on two. Inputs, all measured on THIS host's single GPU:
  calib.json     the pure-decode step time per batch size, step1(B)               (calibrate.py <- graph_bench)
  roofline.json  the memory-bound part of that step, t_mem(B) = bytes(B) / measured BW               (roofline.py)
Assumptions (printed; change them with the flags):
  - TP=2 splits the weight and K/V bytes in half, so t_mem halves; the rest of the step (launches, sampling, host
    work, scheduling) does NOT shrink: step2(B) = step1(B) - t_mem(B) / 2 + 2 L x t_ar(B)
  - one all-reduce after attention and one after the MLP in every layer (Megatron TP, Day 12): 2 L per step, each of
    B x hidden x 2 bytes; t_ar = alpha + bytes / busbw, alpha from --ar-alpha-us. The default pair brackets it:
    8 us (a custom one-shot all-reduce over NVLink [assumption]) and 50 us (Day 13's measured 1 MiB NCCL
    all-reduce kernel on the NV12 4 x A100 box, partner skew included [measured on Day 13]).
  - DP=2: two independent copies of today's engine, each with C / 2 of the clients.
Decode-only closed loop (TTFT ignored): tokens/s = rows / step, TPOT = step.

    python experiments/day17_vllm_rollout/tp_predict.py --calib calib.json --roofline roofline.json --json tp.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sched_common import StepCost  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--calib", required=True)
    ap.add_argument("--roofline", required=True)
    ap.add_argument("--ar-alpha-us", default="8,50")
    ap.add_argument("--ar-busbw-GBs", type=float, default=150.0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    cost = StepCost.from_json(a.calib)
    rf = json.loads(Path(a.roofline).read_text())
    m, bw = rf["model"], rf["copy_bw"]
    L, h = m["L"], m["hidden"]
    ctx = 80

    def step1(B):
        return cost.rows_time(B)

    def t_mem(B):
        return (m["decode_weight_bytes"] + B * ctx * m["kv_bytes_per_token"]) / bw

    out = {"assumptions": {"alpha_us": a.ar_alpha_us, "busbw_GBs": a.ar_busbw_GBs, "ctx": ctx,
                           "allreduces_per_step": 2 * L}, "rows": []}
    print(f"TP_PREDICT [derived] {2 * L} all-reduces per decode step; t_mem(1) = {t_mem(1) * 1e3:.3f} ms of a measured "
          f"{step1(1) * 1e3:.3f} ms step ({t_mem(1) / step1(1) * 100:.0f} % of it is the weight/KV read that TP splits)",
          flush=True)
    for alpha in [float(x) * 1e-6 for x in a.ar_alpha_us.split(",")]:
        def t_ar(B, alpha=alpha):
            return alpha + B * h * 2 / (a.ar_busbw_GBs * 1e9)

        def step2(B):
            return step1(B) - t_mem(B) / 2 + 2 * L * t_ar(B)
        for C in (1, 8, 32, 64, 128, 256, 512):
            dp_step = step1(max(1, C // 2)) if C > 1 else step1(1)
            dp_tok = C / dp_step if C > 1 else 1 / step1(1)          # C=1: one replica idles
            tp_tok = C / step2(C)
            row = {"alpha_us": alpha * 1e6, "C": C, "dp_tok_s": dp_tok, "dp_tpot": dp_step, "tp_tok_s": tp_tok,
                   "tp_tpot": step2(C), "single_gpu_tpot": step1(C), "winner": "TP=2" if tp_tok > dp_tok else "DP=2"}
            out["rows"].append(row)
            print(f"TP_PREDICT alpha {alpha * 1e6:4.0f} us  C={C:3d}: DP=2 {dp_tok:8.0f} tok/s TPOT "
                  f"{dp_step * 1e3:6.3f} ms | TP=2 {tp_tok:8.0f} tok/s TPOT {step2(C) * 1e3:6.3f} ms | one GPU TPOT "
                  f"{step1(C) * 1e3:6.3f} ms -> {row['winner']}", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    print("TP_PREDICT: PASSED (a derived prediction; nothing ran on two GPUs)", flush=True)


if __name__ == "__main__":
    main()
