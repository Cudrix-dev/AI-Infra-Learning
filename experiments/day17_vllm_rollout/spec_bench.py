"""Day 17 - Exp 11: speculative decoding on one GPU (GUIDE §7).

Target Qwen2.5-1.5B-Instruct (BF16). One engine per --method:
  none    plain decoding
  draft   speculative_config {"method": "draft_model", "model": Qwen2.5-0.5B-Instruct, "num_speculative_tokens": K}
          (same tokenizer and vocabulary); the draft model runs K autoregressive steps, the target verifies K + 1
          positions in ONE forward pass, the rejection sampler keeps the longest accepted prefix + one target token
  ngram   speculative_config {"method": "ngram", "num_speculative_tokens": K, "prompt_lookup_min": 2,
          "prompt_lookup_max": 4}: proposals copied from an earlier occurrence of the last n-gram in the context
Workloads (greedy, max 256 new tokens, natural EOS):
  copy    "copy this code, then explain it" with the code in the prompt (n-gram friendly)
  chat    math / writing chat prompts (Exp 9's task mix)
For each concurrency C in --conc: a closed loop of C clients over 2 x C requests (at least 8). Measured: output
tokens/s, TPOT p50 (client), and from vLLM's counters the acceptance rate = accepted / drafted tokens, the mean
accepted length per draft = accepted / drafts, and the per-position acceptance.

    /workspace/venv-vllm/bin/python experiments/day17_vllm_rollout/spec_bench.py --method draft --json spec_draft.json
"""

from __future__ import annotations

import argparse
import asyncio

from rl_bench import chat_prompts
from vllm_common import (
    MODELS, dump, log, make_engine, metrics_delta, metrics_snapshot, now, pct, run_async, sampling, stream_request,
)

CODE = ("def merge_sort(xs):\n    if len(xs) <= 1:\n        return xs\n    mid = len(xs) // 2\n"
        "    left = merge_sort(xs[:mid])\n    right = merge_sort(xs[mid:])\n    out = []\n    i = j = 0\n"
        "    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            out.append(left[i])\n"
        "            i += 1\n        else:\n            out.append(right[j])\n            j += 1\n"
        "    return out + left[i:] + right[j:]\n")


def copy_prompts(tok, n):
    out = []
    for i in range(n):
        q = f"Here is a Python function (variant {i}):\n```python\n{CODE}```\nRewrite it exactly, renaming merge_sort to " \
            f"sort_{i}, then explain each line."
        text = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        out.append(list(tok.encode(text, add_special_tokens=False)))
    return out


async def run_level(eng, prompts, C, max_tokens):
    n = max(8, 2 * C)
    q = list(range(n))
    recs = []
    m0 = metrics_snapshot()

    async def client():
        while q:
            i = q.pop(0)
            recs.append(await stream_request(eng, prompts[i % len(prompts)], sampling(max_tokens, ignore_eos=False),
                                             f"s{C}-{i}", now()))
    t = now()
    await asyncio.gather(*(client() for _ in range(C)))
    wall = now() - t
    d = metrics_delta(m0, metrics_snapshot())
    toks = sum(len(r.token_ids) for r in recs)
    drafts = d.get("vllm:spec_decode_num_drafts", 0)
    dtok = d.get("vllm:spec_decode_num_draft_tokens", 0)
    acc = d.get("vllm:spec_decode_num_accepted_tokens", 0)
    per_pos = d.get("vllm:spec_decode_num_accepted_tokens_per_pos")
    # Engine iterations as one client sees them: the tokens of one step arrive in ONE streamed output (equal
    # timestamps), so the gaps between distinct timestamps are step times and tokens / arrivals = tokens per step.
    # Early vs late (first vs last 16 steps of responses with >= 48 steps): does a step get slower with context?
    iters, early, late, arrivals = [], [], [], 0
    for r in recs:
        u = sorted(set(r.times))
        arrivals += len(u)
        g = [b - a for a, b in zip(u, u[1:])]
        iters += g
        if len(g) >= 48:
            early += g[:16]
            late += g[-16:]
    return {"C": C, "n": n, "tok_s": toks / wall, "wall_s": wall, "tokens": toks,
            "step_p50": pct(iters, 50), "tokens_per_step": toks / arrivals if arrivals else None,
            "step_early_p50": pct(early, 50), "step_late_p50": pct(late, 50),
            "tpot_p50": pct([r.metrics()["tpot"] for r in recs], 50), "ttft_p50": pct([r.metrics()["ttft"] for r in recs], 50),
            "drafts": drafts, "draft_tokens": dtok, "accepted": acc,
            "acceptance_rate": acc / dtok if dtok else None, "mean_accepted_per_draft": acc / drafts if drafts else None,
            "per_pos_rate": [x / drafts for x in per_pos] if per_pos and drafts else None}


async def main(a) -> int:
    spec = None
    if a.method == "draft":
        spec = {"method": "draft_model", "model": MODELS["0.5b"], "num_speculative_tokens": a.k}
    elif a.method == "ngram":
        spec = {"method": "ngram", "num_speculative_tokens": a.k, "prompt_lookup_min": 2, "prompt_lookup_max": 4}
    eng, f = await make_engine("1.5b", speculative_config=spec, max_model_len=4096)
    rows = []
    try:
        tok = eng.get_tokenizer()
        loads = {"copy": copy_prompts(tok, 64), "chat": chat_prompts(tok, 64, seed=5)}
        await run_level(eng, loads["chat"], 4, 32)                       # warmup
        for wl in a.workloads.split(","):
            for C in [int(x) for x in a.conc.split(",")]:
                r = await run_level(eng, loads[wl], C, a.max_tokens)
                r["workload"] = wl
                rows.append(r)
                acc = (f"acceptance {r['acceptance_rate'] * 100:5.1f} %, {r['mean_accepted_per_draft']:.2f} accepted / draft, "
                       f"per position {[round(x, 2) for x in r['per_pos_rate']]}" if r["acceptance_rate"] is not None
                       else "no speculation")
                log(f"SPEC {a.method:5s} {wl:4s} C={C:3d}: {r['tok_s']:7.0f} tok/s, TPOT p50 {r['tpot_p50'] * 1e3:6.2f} ms, "
                    f"TTFT p50 {r['ttft_p50'] * 1e3:6.1f} ms; step p50 {r['step_p50'] * 1e3:6.2f} ms x "
                    f"{r['tokens_per_step']:.2f} tokens (early/late {r['step_early_p50'] * 1e3:.2f}/"
                    f"{r['step_late_p50'] * 1e3:.2f} ms); {acc}")
    finally:
        eng.shutdown()
    res = {"method": a.method, "k": a.k, "facts": f, "rows": rows}
    dump(a.json, res)
    ok = len(rows) > 0 and (a.method == "none" or all(r["drafts"] > 0 for r in rows))
    log(f"SPEC_BENCH method {a.method}: {len(rows)} cases: {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", choices=["none", "draft", "ngram"], default="none")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--conc", default="1,64")
    ap.add_argument("--workloads", default="copy,chat")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--json", default=None)
    run_async(main(ap.parse_args()))
