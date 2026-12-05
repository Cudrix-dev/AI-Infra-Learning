"""Day 17 - Exp 10: do the engine's log-probs depend on what else is in the batch? (GUIDE §6)

8 target chat prompts, greedy, 96 new tokens, logprobs=1 (vLLM returns the sampled token's log-prob; default
logprobs_mode is raw_logprobs: log-softmax of the model's logits before any sampling transform). Each target runs in
four batch compositions:
  alone     B = 1, nothing else running
  b64       sent together with 63 noise requests (random prompts 16-1,500 tokens, 64-256 output tokens)
  b128_late sent 0.2 s after 127 noise requests started: it joins a running batch (its prefill shares a step with
            decodes; its decode rows sit at a different position in a different-sized batch)
  alone2    alone again: its prompt is now in the prefix cache, so its prefill computes only the last block
For each composition vs `alone`: identical tokens?, the first divergent position, and on the common prefix the max
|delta log-prob| and the fraction of bitwise-equal log-probs.

--mode bi runs the same with VLLM_BATCH_INVARIANT=1 (set by the runner before Python starts; vLLM reads it at import):
vLLM swaps in batch-invariant matmul / softmax / RMSNorm kernels (model_executor/determinism/batch_invariant.py).

--trainer (default on): after the engine is shut down, Hugging Face transformers recomputes the `alone` tokens
teacher-forced in FP32 and in BF16 on the GPU: the trainer-vs-engine log-prob gap and the ratio pi_trainer / pi_engine
at identical weights (Day 16 measured 0.965-1.033 for its toy engine).

    VLLM_BATCH_INVARIANT=1 /workspace/venv-vllm/bin/python experiments/day17_vllm_rollout/logprob_bench.py --mode bi
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import random
import struct

from rl_bench import chat_prompts
from vllm_common import dump, log, make_engine, now, pct, rand_prompt, run_async, sampling, stream_request


def compare(a_toks, a_lp, b_toks, b_lp):
    n = min(len(a_toks), len(b_toks))
    div = next((i for i in range(n) if a_toks[i] != b_toks[i]), None)
    m = n if div is None else div + 1           # the first divergent token's own log-prob is still comparable
    d = [abs(x - y) for x, y in zip(a_lp[:m], b_lp[:m])]
    eq = sum(1 for x, y in zip(a_lp[:m], b_lp[:m]) if struct.pack("f", x) == struct.pack("f", y))
    return {"identical": div is None and len(a_toks) == len(b_toks), "first_div": div, "max_abs": max(d) if d else 0.0,
            "bitwise_frac": eq / m if m else 1.0, "compared": m}


async def noise(eng, rng, k, tag, t):
    return [asyncio.create_task(stream_request(eng, rand_prompt(rng, rng.randrange(16, 1500)),
                                               sampling(rng.randrange(64, 256)), f"{tag}{i}", t)) for i in range(k)]


async def run_engine_part(a):
    rng = random.Random(21)
    eng, f = await make_engine("0.5b")
    comps = {}
    try:
        tok = eng.get_tokenizer()
        targets = chat_prompts(tok, 8, seed=7)
        await asyncio.gather(*(stream_request(eng, rand_prompt(rng, 64), sampling(16), f"w{i}", now()) for i in range(8)))
        sp = sampling(96, logprobs=1)
        for name in ["alone", "b64", "b128_late", "alone2"]:
            outs = []
            for j, p in enumerate(targets):
                t = now()
                bg = []
                if name == "b64":
                    bg = await noise(eng, rng, 63, f"n{j}-", t)
                    r = await stream_request(eng, p, sp, f"{name}-{j}", t)
                elif name == "b128_late":
                    bg = await noise(eng, rng, 127, f"m{j}-", t)
                    r = await stream_request(eng, p, sp, f"{name}-{j}", t + 0.2)
                else:
                    r = await stream_request(eng, p, sp, f"{name}-{j}", t)
                for x in bg:
                    await x
                outs.append({"tokens": r.token_ids, "logprobs": r.logprobs, "num_cached": r.num_cached})
            comps[name] = outs
    finally:
        eng.shutdown()
    return f, targets, comps


def trainer_part(targets, alone):
    import torch
    from transformers import AutoModelForCausalLM
    res = {}
    for dt_name, dt in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=dt).cuda().eval()
        diffs, ratios = [], []
        with torch.no_grad():
            for p, o in zip(targets, alone):
                ids = torch.tensor([p + o["tokens"]], device="cuda")
                logits = model(ids).logits.float()[0]
                lps = torch.log_softmax(logits, -1)
                n0 = len(p)
                for k, tid in enumerate(o["tokens"]):
                    lp_t = lps[n0 - 1 + k, tid].item()
                    d = lp_t - o["logprobs"][k]
                    diffs.append(d)
                    ratios.append(math.exp(d))
        del model
        torch.cuda.empty_cache()
        ad = [abs(x) for x in diffs]
        res[dt_name] = {"n": len(diffs), "mean": sum(diffs) / len(diffs), "mean_abs": sum(ad) / len(ad),
                        "p99_abs": pct(ad, 99), "max_abs": max(ad), "ratio_min": min(ratios), "ratio_max": max(ratios),
                        "frac_outside_1pct": sum(1 for r in ratios if abs(r - 1) > 0.01) / len(ratios),
                        "frac_outside_clip": sum(1 for r in ratios if r < 0.8 or r > 1.2) / len(ratios)}
        s = res[dt_name]
        log(f"TRAINER {dt_name} teacher-forced vs engine, {s['n']} tokens: mean {s['mean']:+.5f}, mean |d| "
            f"{s['mean_abs']:.4f}, p99 {s['p99_abs']:.4f}, max {s['max_abs']:.4f}; ratio {s['ratio_min']:.4f}-"
            f"{s['ratio_max']:.4f}, outside +-1 %: {s['frac_outside_1pct'] * 100:.1f} %, outside [0.8,1.2]: "
            f"{s['frac_outside_clip'] * 100:.2f} %")
    return res


async def main(a) -> int:
    bi_env = os.environ.get("VLLM_BATCH_INVARIANT", "0")
    if (a.mode == "bi") != (bi_env == "1"):
        log(f"--mode {a.mode} needs VLLM_BATCH_INVARIANT={'1' if a.mode == 'bi' else '0'} in the environment "
            f"(found {bi_env})")
        return 2
    f, targets, comps = await run_engine_part(a)
    res = {"mode": a.mode, "facts": f, "compare": {}}
    base = comps["alone"]
    for name in ["b64", "b128_late", "alone2"]:
        rows = [compare(x["tokens"], x["logprobs"], y["tokens"], y["logprobs"]) for x, y in zip(base, comps[name])]
        agg = {"identical": sum(r["identical"] for r in rows), "n": len(rows),
               "max_abs": max(r["max_abs"] for r in rows),
               "bitwise_frac_mean": sum(r["bitwise_frac"] for r in rows) / len(rows),
               "first_div": [r["first_div"] for r in rows],
               "num_cached": [y["num_cached"] for y in comps[name]]}
        res["compare"][name] = agg
        log(f"LOGPROB {a.mode} {name:9s} vs alone: identical sequences {agg['identical']}/{agg['n']}, max |dlogp| "
            f"{agg['max_abs']:.3e}, bitwise-equal log-probs {agg['bitwise_frac_mean'] * 100:.1f} %, first "
            f"divergence {agg['first_div']}, cached prompt tokens {agg['num_cached']}")
    res["alone"] = base
    if a.trainer:
        res["trainer"] = trainer_part(targets, base)
    dump(a.json, res)
    ok = all(v["n"] == 8 for v in res["compare"].values())
    if a.mode == "bi":
        inv = all(v["identical"] == 8 and v["max_abs"] == 0.0 for k, v in res["compare"].items())
        log(f"LOGPROB batch-invariant mode bitwise identical across all compositions: {inv}")
        res["bi_invariant"] = inv
        dump(a.json, res)
    log(f"LOGPROB_BENCH mode {a.mode}: {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["default", "bi"], default="default")
    ap.add_argument("--no-trainer", dest="trainer", action="store_false")
    ap.add_argument("--json", default=None)
    run_async(main(ap.parse_args()))
