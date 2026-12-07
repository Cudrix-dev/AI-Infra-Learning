"""Day 18 - export the first N GSM8K test prompts (verl's parquet, chat messages + ground truth) to a small JSON file.
Run with venv-verl's Python (it has pyarrow; venv-vllm does not, and Day 17's venv stays untouched):
    /workspace/venv-verl/bin/python prep_prompts.py --out DIR/prompts.json [--n 8]"""
import argparse
import json

import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/workspace/data/gsm8k/test.parquet")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=8)
a = ap.parse_args()
rows = pq.read_table(a.data).slice(0, a.n).to_pylist()
out = [{"messages": [dict(m) for m in r["prompt"]], "answer": str(r["reward_model"]["ground_truth"])} for r in rows]
with open(a.out, "w") as f:
    json.dump(out, f, indent=1)
print(f"PROMPTS {len(out)} GSM8K test prompts -> {a.out}")
