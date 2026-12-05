"""Day 17 - Exp 8 and 9: what an RL rollout asks of the engine (GUIDE §6).

  --exp prefix_n   GRPO-style groups: 32 prompts x n = 8 samples (prompt 1,024 random tokens, 256 sampled output
                   tokens, temperature 1, ignore_eos), prefix caching ON vs OFF (two engines). vLLM turns n = 8 into 8
                   child requests with the same prompt; with caching on, the first child's prompt blocks are hit by the
                   other 7 (and shared: one copy in the pool). Measured: wall time, prefix-cache queries/hits, peak
                   KV usage, tokens/s.
  --exp tail       256 chat prompts (math and writing tasks of mixed difficulty), temperature 1, max_tokens 2,048,
                   natural EOS, all sent at t = 0: the response-length distribution, how many requests are still
                   running over time, tokens/s over time, and the straggler cost of a synchronous RL step (time to the
                   LAST response vs to 50 / 90 / 99 % of them).
  --exp waves      the same 256 prompts with 64 slots: static batching (4 waves of 64, each wave waits for its
                   slowest request) vs continuous batching (a 64-wide closed loop over the same prompts).

    /workspace/venv-vllm/bin/python experiments/day17_vllm_rollout/rl_bench.py --exp tail --json tail.json
"""

from __future__ import annotations

import argparse
import asyncio
import random

from vllm_common import (
    dump, log, make_engine, metrics_delta, metrics_snapshot, now, pct, rand_prompt, run_async, sampling,
    stream_request,
)

TASKS = [
    "What is {a} * {b}? Answer with just the number.",
    "Compute {a} + {b} - {c}. Show your steps briefly.",
    "Solve step by step: a shop sells pencils at {a} cents each. How much do {b} pencils cost in dollars?",
    "Prove that the sum of the first {a} odd numbers is a perfect square. Be rigorous and detailed.",
    "Write a short poem (4 lines) about the number {a}.",
    "Explain in detail, with an example, how long division of {a} by {c} works.",
    "Is {a} a prime number? Explain your reasoning.",
    "List all the divisors of {b}, then explain how you found them step by step.",
]


def chat_prompts(tok, n, seed=0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        q = TASKS[i % len(TASKS)].format(a=rng.randrange(12, 999), b=rng.randrange(12, 999), c=rng.randrange(2, 97))
        text = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        out.append(list(tok.encode(text, add_special_tokens=False)))   # transformers 5: tokenize=True gives a BatchEncoding
    return out


async def peak_kv(stop, peak):
    while not stop.is_set():
        u = metrics_snapshot(("vllm:kv_cache_usage_perc",)).get("vllm:kv_cache_usage_perc", 0.0)
        peak[0] = max(peak[0], u)
        await asyncio.sleep(0.05)


async def run_prefix_n(a):
    rng = random.Random(11)
    prompts = [rand_prompt(rng, 1024) for _ in range(32)]
    res = {}
    for name, caching in [("prefix_on", True), ("prefix_off", False)]:
        eng, f = await make_engine("0.5b", enable_prefix_caching=caching)
        try:
            await asyncio.gather(*(stream_request(eng, rand_prompt(rng, 64), sampling(8), f"w{i}", now())
                                   for i in range(4)))
            m0 = metrics_snapshot()
            stop, peak = asyncio.Event(), [0.0]
            pt = asyncio.create_task(peak_kv(stop, peak))
            t = now()

            async def group(i, p):
                sp = sampling(256, temperature=1.0, n=a.n, seed=1000 + i, final_only=True)
                last = None
                async for out in eng.generate({"prompt_token_ids": p}, sp, f"g{i}"):
                    last = out
                return last
            outs = await asyncio.gather(*(group(i, p) for i, p in enumerate(prompts)))
            wall = now() - t
            stop.set()
            await pt
            d = metrics_delta(m0, metrics_snapshot())
            toks = sum(len(o.token_ids) for out in outs for o in out.outputs)
            q, h = d.get("vllm:prefix_cache_queries", 0), d.get("vllm:prefix_cache_hits", 0)
            row = {"wall_s": wall, "tok_s": toks / wall, "gen_tokens": toks, "prefix_queries": q, "prefix_hits": h,
                   "hit_rate": h / q if q else 0.0, "peak_kv_usage": peak[0],
                   "peak_kv_blocks": peak[0] * f["num_gpu_blocks"], "prompt_tokens_metric":
                   d.get("vllm:prompt_tokens"), "num_cached_tokens": [o.num_cached_tokens for o in outs],
                   "facts": f}
            res[name] = row
            log(f"PREFIX_N {name}: 32 prompts x n={a.n} (1,024 + 256 tokens): wall {wall:.2f} s, {row['tok_s']:.0f} "
                f"tok/s, prefix-cache hits {h}/{q} tokens ({row['hit_rate'] * 100:.1f} %), peak KV "
                f"{row['peak_kv_blocks']:.0f} blocks")
        finally:
            eng.shutdown()
        await asyncio.sleep(2)
    on, off = res["prefix_on"], res["prefix_off"]
    res["speedup"] = off["wall_s"] / on["wall_s"]
    ok = on["hit_rate"] > 0.5 and off["prefix_hits"] == 0
    log(f"RL_BENCH prefix_n: caching on is {res['speedup']:.2f}x faster, peak KV {on['peak_kv_blocks']:.0f} vs "
        f"{off['peak_kv_blocks']:.0f} blocks: {'PASSED' if ok else 'FAILED'}")
    return res, ok


def timeline(recs, t0, dt=0.25):
    end = max(r.times[-1] for r in recs if r.times)
    nb = int((end - t0) / dt) + 1
    counts = [0] * nb
    for r in recs:
        for x in r.times:
            counts[min(nb - 1, int((x - t0) / dt))] += 1
    rows = []
    for k in range(nb):
        t = t0 + k * dt
        active = sum(1 for r in recs if r.times and r.t_send <= t < r.times[-1])
        rows.append({"t": k * dt, "active": active, "tok_s": counts[k] / dt})
    return rows


async def run_tail(a, eng):
    tok = eng.get_tokenizer()
    prompts = chat_prompts(tok, a.n_tail)
    t = now()
    recs = await asyncio.gather(*(stream_request(eng, p, sampling(a.max_tokens, temperature=1.0, ignore_eos=False,
                                                                   seed=2000 + i), f"t{i}", t)
                                  for i, p in enumerate(prompts)))
    lens = [len(r.token_ids) for r in recs]
    done = sorted(r.times[-1] - t for r in recs)
    n = len(done)
    tl = timeline(recs, t)
    t_end = done[-1]
    t90 = done[int(0.9 * n) - 1]
    mean_active = sum(x["active"] for x in tl) / len(tl)
    res = {"n": n, "lens": lens, "done_s": done, "timeline": tl, "len_p50": pct(lens, 50), "len_p90": pct(lens, 90),
           "len_p99": pct(lens, 99), "len_max": max(lens), "truncated": sum(1 for r in recs if r.finish == "length"),
           "t50": done[int(0.5 * n) - 1], "t90": t90, "t99": done[int(0.99 * n) - 1], "t100": t_end,
           "tail_fraction": (t_end - t90) / t_end, "mean_active": mean_active,
           "tokens": sum(lens), "tok_s_overall": sum(lens) / t_end, "prompt_len_p50": pct([len(p) for p in prompts], 50)}
    peak_rate = max(x["tok_s"] for x in tl)
    res["peak_tok_s"] = peak_rate
    log(f"TAIL {n} prompts, temperature 1, max_tokens {a.max_tokens}: response length p50/p90/p99/max "
        f"{res['len_p50']}/{res['len_p90']}/{res['len_p99']}/{res['len_max']} ({res['truncated']} hit the cap)")
    log(f"TAIL done by 50/90/99/100 %: {res['t50']:.2f} / {res['t90']:.2f} / {res['t99']:.2f} / {t_end:.2f} s; the last "
        f"10 % of responses take {res['tail_fraction'] * 100:.0f} % of the step; mean running {mean_active:.1f} of {n}; "
        f"overall {res['tok_s_overall']:.0f} tok/s vs peak {peak_rate:.0f}")
    return res, prompts


async def run_waves(a, eng, prompts, slots=64):
    def sp(i):
        return sampling(a.max_tokens, temperature=1.0, ignore_eos=False, seed=2000 + i)
    # static: waves of `slots`, the next wave starts when the whole wave is done
    t = now()
    static_lens = []
    for w in range(0, len(prompts), slots):
        tw = now()
        rs = await asyncio.gather(*(stream_request(eng, prompts[i], sp(i), f"sw{i}", tw)
                                    for i in range(w, min(w + slots, len(prompts)))))
        static_lens += [len(r.token_ids) for r in rs]
    t_static = now() - t
    # continuous: `slots` workers pull the next prompt as soon as one finishes
    t = now()
    q = list(range(len(prompts)))
    cont_lens = []

    async def worker():
        while q:
            i = q.pop(0)
            r = await stream_request(eng, prompts[i], sp(i), f"cw{i}", now())
            cont_lens.append(len(r.token_ids))
    await asyncio.gather(*(worker() for _ in range(slots)))
    t_cont = now() - t
    res = {"slots": slots, "static_s": t_static, "continuous_s": t_cont, "speedup": t_static / t_cont,
           "static_tokens": sum(static_lens), "continuous_tokens": sum(cont_lens)}
    log(f"WAVES {len(prompts)} prompts, {slots} slots: static {t_static:.2f} s ({sum(static_lens)} tokens) vs continuous "
        f"{t_cont:.2f} s ({sum(cont_lens)} tokens): {res['speedup']:.2f}x")
    return res


async def main(a) -> int:
    if a.exp == "prefix_n":
        res, ok = await run_prefix_n(a)
    else:
        eng, f = await make_engine("0.5b")
        try:
            tok = eng.get_tokenizer()
            warm = chat_prompts(tok, 8, seed=99)
            await asyncio.gather(*(stream_request(eng, p, sampling(32), f"w{i}", now()) for i, p in enumerate(warm)))
            res = {"facts": f}
            res["tail"], prompts = await run_tail(a, eng)
            if a.exp == "tail+waves":
                res["waves"] = await run_waves(a, eng, prompts)
        finally:
            eng.shutdown()
        ok = res["tail"]["t100"] > res["tail"]["t90"] > 0
        log(f"RL_BENCH {a.exp}: {'PASSED' if ok else 'FAILED'}")
    dump(a.json, res)
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exp", choices=["prefix_n", "tail", "tail+waves"], default="tail")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--n-tail", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--json", default=None)
    run_async(main(ap.parse_args()))
