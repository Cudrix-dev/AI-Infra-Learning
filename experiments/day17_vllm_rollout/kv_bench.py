"""Day 17 - Exp 6: where the KV pool size comes from, and what happens when it runs out (GUIDE §2).

  (a) pool size: two engines at gpu_memory_utilization 0.80 and 0.40. vLLM profiles one dummy forward pass, then
      gives the KV cache whatever is left of utilization x total memory after weights, peak activations and
      (estimated) CUDA-graph memory. Bytes per block = 2 (K and V) x layers x kv_heads x head_dim x block_size x 2 (BF16).
  (b) pressure: the same 64 concurrent requests (prompt 128, output 512, greedy, ignore_eos) on the 0.80 engine and on
      an engine whose pool is forced to 1,024 blocks (num_gpu_blocks_override; peak demand is 64 x 640 / 16 = 2,560
      blocks). vLLM v1 preempts by RECOMPUTE: the newest running request loses its blocks and is re-prefilled later
      (prompt + the tokens it already generated). We measure preemptions (vllm:num_preemptions), wall time, tokens/s,
      the peak KV usage gauge, and whether the greedy outputs stay identical to the unconstrained run.

    /workspace/venv-vllm/bin/python experiments/day17_vllm_rollout/kv_bench.py --json kv.json
"""

from __future__ import annotations

import argparse
import asyncio
import random

from vllm_common import (
    dump, log, make_engine, metrics_delta, metrics_snapshot, now, rand_prompt, run_async, sampling, stream_request,
)

MiB = 2**20


def block_bytes(f) -> int:
    return 2 * f["layers"] * f["kv_heads"] * f["head_dim"] * f["block_size"] * 2


async def pressure(eng, prompts, O):
    m0 = metrics_snapshot()
    peak = [0.0]
    stop = asyncio.Event()

    async def poll():
        while not stop.is_set():
            u = metrics_snapshot(("vllm:kv_cache_usage_perc",)).get("vllm:kv_cache_usage_perc", 0.0)
            peak[0] = max(peak[0], u)
            await asyncio.sleep(0.05)
    pt = asyncio.create_task(poll())
    t = now()
    recs = await asyncio.gather(*(stream_request(eng, p, sampling(O), f"kv{i}", t) for i, p in enumerate(prompts)))
    wall = now() - t
    stop.set()
    await pt
    d = metrics_delta(m0, metrics_snapshot())
    toks = sum(len(r.token_ids) for r in recs)
    return {"wall_s": wall, "tok_s": toks / wall, "preemptions": d.get("vllm:num_preemptions", 0),
            "prompt_tokens_metric": d.get("vllm:prompt_tokens"), "peak_kv_usage": peak[0],
            "e2e_max": max(r.times[-1] - r.t_sched for r in recs)}, [r.token_ids for r in recs]


async def main(a) -> int:
    rng = random.Random(5)
    prompts = [rand_prompt(rng, 128) for _ in range(a.n)]
    res = {"engines": {}}
    outs = {}
    for name, kw in [("util080", {}), ("util040", {"gpu_memory_utilization": 0.40}),
                     ("override1024", {"num_gpu_blocks_override": a.blocks})]:
        if name == "util040" and a.quick:
            continue
        eng, f = await make_engine("0.5b", **kw)
        try:
            bb = block_bytes(f)
            row = {"facts": f, "block_bytes": bb, "kv_pool_GiB": f["num_gpu_blocks"] * bb / 2**30,
                   "kv_tokens": f["num_gpu_blocks"] * f["block_size"]}
            if name != "util040":
                await asyncio.gather(*(stream_request(eng, rand_prompt(rng, 64), sampling(16), f"w{i}", now())
                                       for i in range(8)))
                p, toks = await pressure(eng, prompts, a.out)
                row["pressure"] = p
                outs[name] = toks
                log(f"KV {name}: {f['num_gpu_blocks']} blocks x {bb / MiB:.3f} MiB = {row['kv_pool_GiB']:.2f} GiB "
                    f"({row['kv_tokens']} tokens); {a.n} x ({128}+{a.out}) tokens: wall {p['wall_s']:.2f} s, "
                    f"{p['tok_s']:.0f} tok/s, preemptions {p['preemptions']}, peak KV usage "
                    f"{p['peak_kv_usage'] * 100:.1f} %, slowest request {p['e2e_max']:.2f} s")
            else:
                log(f"KV {name}: {f['num_gpu_blocks']} blocks x {bb / MiB:.3f} MiB = {row['kv_pool_GiB']:.2f} GiB")
            res["engines"][name] = row
        finally:
            eng.shutdown()
        await asyncio.sleep(2)
    a_toks, b_toks = outs["util080"], outs["override1024"]
    same = sum(1 for x, y in zip(a_toks, b_toks) if x == y)
    first_div = [next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None) for x, y in zip(a_toks, b_toks)]
    res["greedy_identical"] = same
    res["first_divergence"] = first_div
    e = res["engines"]
    if "util040" in e:
        d_blocks = e["util080"]["facts"]["num_gpu_blocks"] - e["util040"]["facts"]["num_gpu_blocks"]
        res["delta_blocks_GiB"] = d_blocks * e["util080"]["block_bytes"] / 2**30
        log(f"KV 0.80 - 0.40 utilization: {d_blocks} blocks = {res['delta_blocks_GiB']:.2f} GiB of KV pool")
    log(f"KV greedy outputs identical with and without preemption: {same}/{a.n} (first divergence positions of the "
        f"others: {sorted(x for x in first_div if x is not None)[:12]})")
    dump(a.json, res)
    pre = e["override1024"]["pressure"]["preemptions"]
    ok = pre > 0 and e["util080"]["pressure"]["preemptions"] == 0
    log(f"KV_BENCH: preemptions {pre} under pressure, 0 without: {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=1024)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json", default=None)
    run_async(main(ap.parse_args()))
