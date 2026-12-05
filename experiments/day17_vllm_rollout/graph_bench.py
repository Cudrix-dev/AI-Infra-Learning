"""Day 17 - Exp 3: decode step time per batch size B, with and without CUDA graphs (GUIDE §4).

One engine per run (vLLM reads the graph settings at start-up):
  --mode eager              enforce_eager=True: no torch.compile, no graphs; every op launched from Python
  --mode default            vLLM's default: torch.compile + cudagraph_mode FULL_AND_PIECEWISE (FULL graphs for
                            uniform decode batches, PIECEWISE graphs - attention left outside - for mixed batches)
  --mode piecewise          cudagraph_mode PIECEWISE only: decode also runs attention eagerly between graph pieces
  --mode full_decode_only   cudagraph_mode FULL_DECODE_ONLY: FULL graphs for decode, mixed batches eager

For each B: B requests sent together (prompt 32 random tokens, 96 output tokens, ignore_eos), so after one prefill
step every step is a pure decode of exactly B rows. The step time is the median client-side inter-token gap of
tokens 8 ... 88 (steady state), median over requests, best of 2 repetitions. The padded size is the captured size
vLLM replays for B (the next capture size >= B: CudaGraphManager / CudagraphDispatcher, GUIDE Stop 4).

    /workspace/venv-vllm/bin/python experiments/day17_vllm_rollout/graph_bench.py --mode default --json g.json
"""

from __future__ import annotations

import argparse
import asyncio
import bisect
import random

from vllm_common import dump, log, make_engine, now, pct, rand_prompt, run_async, sampling, stream_request

SIZES = [1, 2, 3, 4, 8, 9, 16, 17, 24, 25, 32, 33, 48, 49, 64, 65, 96, 128, 129, 192, 256]
QUICK = [1, 8, 9, 16, 17, 64, 256]
MODES = {
    "eager": {"enforce_eager": True},
    "default": {},
    "piecewise": {"compilation_config": {"cudagraph_mode": "PIECEWISE"}},
    "full_decode_only": {"compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"}},
}


def padded(B, sizes):
    if not sizes:
        return None
    i = bisect.bisect_left(sorted(sizes), B)
    return sorted(sizes)[i] if i < len(sizes) else None


async def decode_step(eng, B, rng, O=96, reps=2):
    best = None
    for k in range(reps):
        t = now()
        recs = await asyncio.gather(*(stream_request(eng, rand_prompt(rng, 32), sampling(O), f"g{B}-{k}-{i}", t)
                                      for i in range(B)))
        meds = [pct(r.metrics()["itl"][8:O - 8], 50) for r in recs]
        v = pct(meds, 50)
        best = v if best is None else min(best, v)
    return best


async def main(a) -> int:
    rng = random.Random(1)
    eng, facts = await make_engine("0.5b", **MODES[a.mode])
    rows = []
    try:
        await decode_step(eng, 8, rng, O=32, reps=1)          # warmup
        caps = facts.get("capture_sizes") or []
        for B in (QUICK if a.quick else SIZES):
            s = await decode_step(eng, B, rng)
            p = None if a.mode == "eager" else padded(B, caps)
            rows.append({"B": B, "step_s": s, "padded_to": p, "tok_s": B / s})
            log(f"GRAPH {a.mode:16s} B={B:3d}  step {s * 1e3:6.3f} ms  -> {B / s:8.0f} tok/s  "
                f"replayed size {p if p is not None else '-'}")
    finally:
        eng.shutdown()
    res = {"mode": a.mode, "facts": facts, "rows": rows}
    dump(a.json, res)
    ok = len(rows) > 0 and all(r["step_s"] and r["step_s"] > 0 for r in rows)
    log(f"GRAPH_BENCH mode {a.mode}: {len(rows)} batch sizes, KV blocks {facts['num_gpu_blocks']}, init "
        f"{facts['init_s']:.1f} s: {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=list(MODES), default="default")
    ap.add_argument("--json", default=None)
    ap.add_argument("--quick", action="store_true")
    run_async(main(ap.parse_args()))
