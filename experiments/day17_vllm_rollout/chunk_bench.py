"""Day 17 - Exp 4: head-of-line blocking by a long prompt, chunked prefill on vs off (GUIDE §1).

32 requests are decoding (prompt 64, 1,500 output tokens, about 3.5 s). At t = 1.0 s one request with a LONG prompt (7,000 random
tokens, 32 output tokens) arrives. We record every decode token's timestamp and the long request's TTFT.

  --chunked off --budget 8192   the whole 7,000-token prefill runs in ONE step together with the 32 decodes: every
                                decoding request sees one long inter-token gap (ITL spike); the long prompt's TTFT is
                                one big step
  --chunked on  --budget 2048   the prefill is split into ~2,048-token chunks over 4 steps, each shared with the 32
                                decodes: smaller ITL spikes, spread over more steps; the long prompt's TTFT grows a bit
  --chunked on  --budget 512    (optional) smaller chunks: lower spikes, longer TTFT

Reported: decode ITL p50 before the arrival, max ITL and number of "slow" gaps (> 2 x baseline) in the 1 s after it,
the long prompt's TTFT, and the steps vLLM needed for the prefill (from the decode-gap pattern) [measured, client].

    /workspace/venv-vllm/bin/python experiments/day17_vllm_rollout/chunk_bench.py --chunked off --budget 8192 --json c.json
"""

from __future__ import annotations

import argparse
import asyncio
import random

from vllm_common import dump, log, make_engine, now, pct, rand_prompt, run_async, sampling, stream_request


async def main(a) -> int:
    rng = random.Random(3)
    kw = {"enable_chunked_prefill": a.chunked == "on", "max_num_batched_tokens": a.budget}
    eng, facts = await make_engine("0.5b", **kw)
    res = {"chunked": a.chunked, "budget": a.budget, "facts": facts, "trials": []}
    try:
        await asyncio.gather(*(stream_request(eng, rand_prompt(rng, 64), sampling(32), f"w{i}", now())
                               for i in range(8)))
        for trial in range(a.trials):
            t0 = now()
            dec = [asyncio.create_task(stream_request(eng, rand_prompt(rng, 64), sampling(a.decode_len),
                                                      f"d{trial}-{i}", t0)) for i in range(32)]
            t_arr = t0 + 1.0
            longr = asyncio.create_task(stream_request(eng, rand_prompt(rng, a.long_len), sampling(32),
                                                       f"long{trial}", t_arr))
            recs = await asyncio.gather(*dec)
            lr = await longr
            base, after = [], []
            for r in recs:
                for t_prev, t in zip(r.times, r.times[1:]):
                    g = t - t_prev
                    if t < t_arr:
                        if t_prev > t0 + 0.5:
                            base.append(g)
                    elif t_prev < t_arr + 1.0:
                        after.append(g)
            b50 = pct(base, 50)
            slow = [g for g in after if g > 2 * b50]
            # one decode stream's gaps after the arrival: each slow gap is one step that carried prefill tokens
            r0 = recs[0]
            r0_after = [t - p for p, t in zip(r0.times, r0.times[1:]) if p >= t_arr - 0.05 and t <= lr.times[0] + 0.05]
            steps_with_prefill = sum(1 for g in r0_after if g > 2 * b50)
            row = {"trial": trial, "itl_base_p50": b50, "itl_max_after": max(after) if after else None,
                   "n_slow_gaps_one_stream": steps_with_prefill, "slow_gaps_all": len(slow),
                   "slow_gap_mean": sum(slow) / len(slow) if slow else None,
                   "long_ttft": lr.times[0] - lr.t_sched, "long_e2e": lr.times[-1] - lr.t_sched,
                   "decode_e2e_p50": pct([r.times[-1] - r.t_sched for r in recs], 50)}
            res["trials"].append(row)
            log(f"CHUNK chunked={a.chunked} budget={a.budget} trial {trial}: decode ITL p50 {b50 * 1e3:.2f} ms before; "
                f"after the {a.long_len}-token arrival max ITL {row['itl_max_after'] * 1e3:.1f} ms, slow steps seen by "
                f"one stream {steps_with_prefill} (mean slow gap "
                f"{(row['slow_gap_mean'] or 0) * 1e3:.1f} ms); long prompt TTFT {row['long_ttft'] * 1e3:.1f} ms")
    finally:
        eng.shutdown()
    dump(a.json, res)
    ok = all(t["itl_max_after"] is not None and t["long_ttft"] > 0 for t in res["trials"])
    log(f"CHUNK_BENCH chunked={a.chunked} budget={a.budget}: {len(res['trials'])} trials: "
        f"{'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chunked", choices=["on", "off"], default="on")
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--long-len", type=int, default=7000)
    ap.add_argument("--decode-len", type=int, default=1500)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--json", default=None)
    run_async(main(ap.parse_args()))
