"""Day 18 - the seeded stochastic rollout for the importance-sampling experiment (GUIDE §6, Block 2 Stage 7).

vLLM 0.33.0 (venv-vllm) samples n responses for each of the first GSM8K test prompts with Qwen2.5-0.5B-Instruct and
records, for every sampled token, the behavior log-prob mu that the engine reports. The engine's logprobs_mode decides
what mu is:
  processed_logprobs   log softmax(z / T) - the distribution the token was sampled from (after temperature)
  raw_logprobs         log softmax(z)     - vLLM's DEFAULT: the model's T = 1 distribution, NOT the sampling one
Sampling itself does not depend on the mode, so with the same per-request seeds both runs should sample the same tokens
and differ only in the reported mu. One engine per GPU at a time: run the two modes as two processes.
run_server_once.sh starts both with VLLM_ENABLE_V1_MULTIPROCESSING=0 (engine core in this process, not a separate
one). With the default (1) one user run had only 9/32 rows token-identical across the two processes; with 0 two runs
had 32/32 [not isolated: one failure vs two passes; without the flag the pre-test runs had 32, 30 and 28 of 32].
The setting is recorded in the output as "v1_multiprocessing".

  /workspace/venv-verl/bin/python prep_prompts.py --out DIR/prompts.json
  python rollout_bench.py --mode processed --prompts DIR/prompts.json --out DIR
  python rollout_bench.py --mode raw --prompts DIR/prompts.json --out DIR
Writes DIR/rollouts_<mode>.json: token ids and per-token mu (small: 32 responses), plus the engine settings.
"""

from __future__ import annotations

import argparse
import json
import os
import time

for k, v in {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "HF_HUB_OFFLINE": "1",
             "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"}.items():
    os.environ.setdefault(k, v)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def load_prompts(path: str, n: int) -> list[dict]:
    """prompts.json from prep_prompts.py (venv-vllm has no pyarrow, so the parquet is converted in venv-verl)."""
    with open(path) as f:
        return json.load(f)[:n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["processed", "raw"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", required=True, help="prompts.json written by prep_prompts.py")
    ap.add_argument("--n-prompts", type=int, default=8)
    ap.add_argument("--n", type=int, default=4, help="samples per prompt (a GRPO group)")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    import vllm
    from vllm import LLM, SamplingParams

    prompts = load_prompts(args.prompts, args.n_prompts)
    t0 = time.time()
    llm = LLM(MODEL, seed=0, logprobs_mode=f"{args.mode}_logprobs", gpu_memory_utilization=0.35, max_model_len=1024,
              enforce_eager=True, enable_prefix_caching=False)
    t_load = time.time() - t0
    tok = llm.get_tokenizer()
    # transformers 5.20: render the chat template to text, then encode (tokenize=True returns a BatchEncoding)
    prompt_ids = [tok.encode(tok.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True),
                             add_special_tokens=False) for p in prompts]
    reqs, params, meta = [], [], []
    for i, ids in enumerate(prompt_ids):
        for j in range(args.n):
            reqs.append({"prompt_token_ids": ids})
            # one request per sample with its own seed: the sampled tokens do not depend on batching or on the mode.
            # top_p 1, top_k 0 (off), no penalties: the sampling distribution is exactly softmax(z / T).
            params.append(SamplingParams(n=1, temperature=args.temp, top_p=1.0, top_k=0, min_p=0.0,
                                         repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                                         max_tokens=args.max_tokens, logprobs=0, seed=args.seed + 1000 * i + j))
            meta.append((i, j))
    t1 = time.time()
    outs = llm.generate(reqs, params, use_tqdm=False)
    t_gen = time.time() - t1
    rows = []
    for (i, j), ids, o in zip(meta, [r["prompt_token_ids"] for r in reqs], outs):
        c = o.outputs[0]
        toks = list(c.token_ids)
        mu = [float(lp[t].logprob) for lp, t in zip(c.logprobs, toks)]
        rows.append({"prompt_idx": i, "sample": j, "prompt": list(ids), "response": toks, "mu": mu,
                     "finish": "length" if c.finish_reason == "length" else "stop", "text": c.text,
                     "answer": prompts[i]["answer"]})
    n_tok = sum(len(r["response"]) for r in rows)
    out = {"mode": args.mode, "logprobs_mode": f"{args.mode}_logprobs", "vllm": vllm.__version__, "model": MODEL,
           "temperature": args.temp, "top_p": 1.0, "top_k": 0, "seed": args.seed, "n_prompts": args.n_prompts,
           "n": args.n, "max_tokens": args.max_tokens, "pad_token_id": tok.pad_token_id,
           "eos_token_id": tok.eos_token_id, "load_s": t_load, "generate_s": t_gen, "response_tokens": n_tok,
           "v1_multiprocessing": os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "unset (vLLM default 1)"),
           "rows": rows}
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"rollouts_{args.mode}.json")
    with open(path, "w") as f:
        json.dump(out, f)
    trunc = sum(r["finish"] == "length" for r in rows)
    print(f"ROLLOUT mode={args.mode} vllm={vllm.__version__} T={args.temp} rows={len(rows)} tokens={n_tok} "
          f"truncated={trunc} load {t_load:.1f} s generate {t_gen:.2f} s -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
