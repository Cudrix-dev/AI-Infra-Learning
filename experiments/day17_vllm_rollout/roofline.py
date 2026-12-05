"""Day 17 - Exp 13: why decode is memory-bound and prefill compute-bound, on THIS GPU (GUIDE §3).

Measures (vLLM venv, torch only, ~1 min):
  copy      HBM bandwidth: y.copy_(x) of 2 GiB, bytes read + written / time
  gemm      BF16 peak: 8192 x 8192 x 8192 matmul, 2 m n k / time
  sweep     a weight-streaming GEMM: x(B, 8192) @ W(8192, 8192) BF16 (W = 128 MiB, larger than the 40 MiB L2) for
            B = 1 .. 4096: time stays ~flat while W's bytes dominate, then grows with B once FLOPs dominate.
            The measured knee is this GPU's ridge point in batch rows.
Then uses the model shape (engine facts from graph_default.json) to compute, for each measured vLLM decode step
(graph_bench, B rows, ~80 tokens of context each), the roofline lower bound
    t_min(B) = max(bytes(B) / BW, flops(B) / peak),  bytes = weights + lm_head + K/V read,  flops = 2 x params x B
and reports measured / bound. For prefill: flops per prompt token / measured peak vs calibrate.py's slope.

    /workspace/venv-vllm/bin/python experiments/day17_vllm_rollout/roofline.py --graph graph_default.json \
        --calib calib.json --json roofline.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

SPEC = {  # vendor datasheet numbers (dense BF16 TFLOPS, HBM GB/s): [spec], used only to compare
    "a100 80gb pcie": (312e12, 1935e9), "a100-sxm4-80gb": (312e12, 2039e9), "a100-sxm4-40gb": (312e12, 1555e9),
    "a100-pcie-40gb": (312e12, 1555e9),
}


def timed(fn, iters):
    fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = float("inf")
    for _ in range(3):
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / 1e3 / iters)
    return best


def model_shape(f):
    L, h, I, V = f["layers"], f["hidden"], f["intermediate"], f["vocab"]
    kv = f["kv_heads"] * f["head_dim"]
    per_layer = h * h + h * kv * 2 + h * h + 3 * h * I          # q, k, v, o, gate, up, down (matmul weights)
    biases = h + 2 * kv
    body = L * (per_layer + biases + 2 * h) + h
    emb = V * h
    params = body + emb + (0 if f.get("tie_word_embeddings") else emb)
    return {"L": L, "hidden": h, "kv_dim": kv, "matmul_params_per_layer": per_layer, "params_total": params,
            "decode_weight_bytes": 2 * (L * per_layer + emb),        # layer weights + the lm_head, read once a step
            "kv_bytes_per_token": 2 * L * kv * 2, "heads": f["heads"], "head_dim": f["head_dim"], "vocab": V}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--graph", required=True)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    dev = torch.cuda.get_device_name()
    spec = SPEC.get(dev.lower().replace("nvidia ", ""), (None, None))
    # ---- probes
    n = 2 << 30
    # Copy random bytes. A dev run copied never-written (torch.empty) memory and got MORE than the datasheet
    # bandwidth; the same copy of zeros is measured too, so the gap is a measurement, not a guess about its cause.
    x = torch.randint(0, 256, (n,), dtype=torch.uint8, device="cuda")
    y = torch.empty_like(x)
    t = timed(lambda: y.copy_(x), 10)
    bw = 2 * n / t
    x.zero_()
    bw_zero = 2 * n / timed(lambda: y.copy_(x), 10)
    print(f"ROOFLINE copy of 2 GiB: random bytes {bw / 1e9:.0f} GB/s, zeros {bw_zero / 1e9:.0f} GB/s", flush=True)
    del x, y
    A = torch.randn(8192, 8192, dtype=torch.bfloat16, device="cuda")
    B = torch.randn(8192, 8192, dtype=torch.bfloat16, device="cuda")
    t = timed(lambda: A @ B, 10)
    peak = 2 * 8192 ** 3 / t
    print(f"ROOFLINE {dev}: HBM copy {bw / 1e9:.0f} GB/s (spec {spec[1] / 1e9 if spec[1] else float('nan'):.0f}), "
          f"BF16 GEMM {peak / 1e12:.0f} TFLOPS (spec {spec[0] / 1e12 if spec[0] else float('nan'):.0f}); measured ridge "
          f"{peak / bw:.0f} FLOP/byte", flush=True)
    W = B
    sweep = []
    for rows in (1, 8, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        xb = torch.randn(rows, 8192, dtype=torch.bfloat16, device="cuda")
        t = timed(lambda: xb @ W, 20)
        wbytes = 8192 * 8192 * 2
        sweep.append({"B": rows, "t_s": t, "eff_GBs": (wbytes + 2 * rows * 8192 * 2) / t / 1e9,
                      "TFLOPS": 2 * rows * 8192 * 8192 / t / 1e12, "intensity": 2 * rows * 8192 * 8192 /
                      (wbytes + 2 * rows * 8192 * 2)})
        r = sweep[-1]
        print(f"ROOFLINE gemm B={rows:5d}: {t * 1e6:8.1f} us  {r['eff_GBs']:6.0f} GB/s  {r['TFLOPS']:6.1f} TFLOPS  "
              f"intensity {r['intensity']:7.1f} FLOP/B", flush=True)
    flat = sweep[0]["t_s"]
    knee = next((r["B"] for r in sweep if r["t_s"] > 2 * flat), None)
    print(f"ROOFLINE weight-streaming GEMM: time doubles from B=1 at B={knee} rows (intensity ~B FLOP/byte; the "
          f"measured ridge is {peak / bw:.0f})", flush=True)
    # ---- the model
    g = json.loads(Path(a.graph).read_text())
    m = model_shape(g["facts"])
    ctx = 32 + 48                                     # graph_bench: prompt 32, timed tokens 8..88 -> ~80 context
    rows = []
    for r in g["rows"]:
        Bn = r["B"]
        byts = m["decode_weight_bytes"] + Bn * ctx * m["kv_bytes_per_token"]
        flops = 2 * Bn * (m["L"] * m["matmul_params_per_layer"] + m["vocab"] * m["hidden"]) \
            + 4 * Bn * ctx * m["L"] * m["heads"] * m["head_dim"]
        t_mem, t_cmp = byts / bw, flops / peak
        bound = max(t_mem, t_cmp)
        rows.append({"B": Bn, "measured_s": r["step_s"], "t_mem": t_mem, "t_compute": t_cmp, "bound_s": bound,
                     "measured_over_bound": r["step_s"] / bound, "bound": "memory" if t_mem >= t_cmp else "compute"})
    for r in rows:
        if r["B"] in (1, 8, 16, 32, 64, 128, 256):
            print(f"ROOFLINE decode B={r['B']:3d}: measured {r['measured_s'] * 1e3:6.3f} ms, bound {r['bound_s'] * 1e3:6.3f}"
                  f" ms ({r['bound']}: memory {r['t_mem'] * 1e3:.3f}, compute {r['t_compute'] * 1e3:.3f}) -> "
                  f"{r['measured_over_bound']:.1f}x the bound", flush=True)
    out = {"device": dev, "spec": {"flops": spec[0], "bw": spec[1]}, "copy_bw": bw, "copy_bw_zeros": bw_zero, "gemm_peak": peak,
           "ridge": peak / bw, "sweep": sweep, "knee_rows": knee, "model": m, "decode": rows}
    print(f"ROOFLINE model: {m['params_total'] / 1e6:.0f} M params, {m['decode_weight_bytes'] / 2**20:.0f} MiB read per "
          f"decode step + {m['kv_bytes_per_token']} B of K/V per context token per sequence", flush=True)
    if a.calib and Path(a.calib).exists():
        c = json.loads(Path(a.calib).read_text())
        fl_tok = 2 * m["L"] * m["matmul_params_per_layer"]
        out["prefill"] = {"flops_per_token": fl_tok, "bound_s_per_token": fl_tok / peak,
                          "measured_s_per_token": c["per_prefill_token"],
                          "mfu": fl_tok / c["per_prefill_token"] / peak}
        p = out["prefill"]
        print(f"ROOFLINE prefill: {fl_tok / 1e9:.2f} GFLOP per prompt token -> bound {p['bound_s_per_token'] * 1e6:.2f} us"
              f"/token at the measured peak; calibrated {p['measured_s_per_token'] * 1e6:.2f} us/token = "
              f"{p['mfu'] * 100:.0f} % of the GEMM peak", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    ok = bw > 0 and peak > 0 and rows
    print(f"ROOFLINE: {'PASSED' if ok else 'FAILED'}", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
