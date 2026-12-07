"""Day 18 - turn one traced verl run into tables (GUIDE Block 3 and §7). Reads OUT_DIR/verl_stdout.log (verl's console
metrics, one line per step) and OUT_DIR/trace/*.jsonl (verl_trace.py). Prints TRACE lines; checks:

  trace.patched           the hooks ran inside the actor worker (pg and batch records exist)
  trace.loss_parity       every policy-loss call: |verl pg_loss - IMPL pg_loss| < 1e-6 (same tensors, same config)
  trace.grpo_parity       every GRPO call: |verl advantage - IMPL grpo_advantage| < 1e-5
  IMPL is the module the hook recomputed with (DAY18_TRACE_IMPL: ppo_ref, or my_ppo for --impl mine), read from the
  records' "impl" field. The record fields abs_diff, ref_pg_loss and max_abs_diff_vs_ppo_ref keep their old names (so
  older archives still read) but hold the difference to IMPL.
  trace.first_mb_r_is_1   the FIRST mini-batch of every step has ratio r = pi_theta / pi_old exactly 1 (pi_old was
                          recomputed by the same actor, same weights, no update yet)
  trace.later_mb_r_moves  every later mini-batch of a step has max |r - 1| > 0 (the first update moved the policy)
  trace.is_weights_tis    verl's rollout_is_weights equal min(pi_old / mu, 2) (token TIS, threshold 2)

  With --bypass (a run with algorithm.rollout_correction.bypass_mode=True) trace.first_mb_r_is_1 is replaced by
  trace.bypass_old_is_mu (old_log_probs == rollout_log_probs bitwise) and trace.bypass_first_mb_r_not_1.

  python read_verl_trace.py OUT_DIR [--bypass] [--json FILE]     exit 0 passed, 1 failed
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

PHASES = ["gen", "reward", "old_log_prob", "ref", "adv", "update_actor", "update_weights", "step"]
KEYS = ["critic/score/mean", "critic/advantages/max", "critic/advantages/min", "response_length/mean",
        "response_length/clip_ratio", "actor/pg_loss", "actor/pg_clipfrac", "actor/ppo_kl", "actor/kl_loss",
        "actor/grad_norm", "actor/old_logprobs_mismatch_count", "training/rollout_logprobs_mismatch_count",
        "training/rollout_probs_diff_mean", "training/rollout_probs_diff_max", "rollout_corr/rollout_is_mean",
        "rollout_corr/rollout_is_min", "rollout_corr/rollout_is_max", "rollout_corr/rollout_is_std",
        "rollout_corr/rollout_is_ratio_fraction_high", "rollout_corr/k3_kl", "perf/total_num_tokens",
        "actor/perf/max_memory_allocated_gb"]


def parse_steps(path: str) -> list[dict]:
    steps = []
    if not os.path.exists(path):
        return steps
    for line in open(path, errors="replace"):
        m = re.search(r"step:(\d+) - (.*)$", line)
        if not m:
            continue
        d = {"step": int(m.group(1))}
        for kv in m.group(2).split(" - "):
            k, _, v = kv.partition(":")
            v = re.sub(r"^np\.\w+\((.*)\)$", r"\1", v.strip())
            try:
                d[k.strip()] = float(v)
            except ValueError:
                d[k.strip()] = v
        steps.append(d)
    return steps


def load(trace_dir: str, kind: str) -> list[dict]:
    recs = []
    for f in sorted(glob.glob(os.path.join(trace_dir, f"{kind}_*.jsonl"))):
        recs += [json.loads(x) for x in open(f) if x.strip()]
    return sorted(recs, key=lambda r: r["t"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--json", default=None)
    ap.add_argument("--bypass", action="store_true",
                    help="a run with rollout_correction.bypass_mode=True: expect pi_old == mu and r != 1 at once")
    ap.add_argument("--mini-batches-per-step", type=int, default=2,
                    help="train_batch_size * n / ppo_mini_batch_size / n = 8 / 4 = 2 in verl_step.sh")
    a = ap.parse_args()
    steps = parse_steps(os.path.join(a.out_dir, "verl_stdout.log"))
    tdir = os.path.join(a.out_dir, "trace")
    pg, batch, grpo, err = (load(tdir, k) for k in ("pg", "batch", "grpo", "error"))
    patched = load(tdir, "patched")
    # the implementation verl was compared with, as the hook recorded it (several names would mean a mixed trace dir)
    impl = "/".join(sorted({str(r.get("impl", "ppo_ref")) for r in pg + grpo})) or "ppo_ref"
    res = {"steps": steps, "impl": impl, "pg": pg, "batch_first": batch[:1], "grpo": grpo, "errors": err}
    results = []

    def check(name, ok, detail):
        results.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"CHECK {name:28s} {'ok  ' if ok else 'FAIL'} {detail}")

    print(f"TRACE {len(steps)} steps; {len(pg)} policy-loss calls, {len(batch)} ppo_loss calls, {len(grpo)} GRPO calls,"
          f" {len(err)} hook errors; patched in {len({p['pid'] for p in patched})} processes")
    for e in err[:5]:
        print(f"TRACE hook error in {e.get('where')}: {e.get('error')}")

    print("TRACE phase seconds per step (timing_s/*):")
    print("TRACE   step " + " ".join(f"{p:>14s}" for p in PHASES))
    for s in steps:
        print(f"TRACE   {s['step']:4d} " + " ".join(f"{s.get('timing_s/' + p, float('nan')):14.3f}" for p in PHASES))
    print("TRACE step metrics:")
    for k in KEYS:
        print(f"TRACE   {k:44s} " + " ".join(f"{s.get(k, float('nan')):12.5g}" for s in steps))

    if batch:
        b0 = batch[0]
        print("TRACE the actor update's TensorDict (first ppo_loss call):")
        for k, v in b0["data_keys"].items():
            if "nested" in v or k in ("dp_size", "batch_num_tokens", "global_batch_size", "temperature",
                                      "use_remove_padding", "use_dynamic_bsz", "micro_batch_size_per_gpu",
                                      "max_token_len_per_gpu", "use_fused_kernels"):
                print(f"TRACE   {k:24s} {v}")
    mb = a.mini_batches_per_step
    print(f"TRACE policy-loss calls (one per micro-batch; micro = mini here); |diff| = |verl pg_loss - {impl} pg_loss|:")
    print("TRACE   call  B    R  tokens  verl_pg_loss       |diff|  max|r-1|  bitwise!=old  clipfrac  w_min  w_max")
    for r in pg:
        w = r.get("is_weights", {})
        print(f"TRACE   {r['call']:4d} {r['B']:2d} {r['R']:4d} {r['tokens']:7d} {r['verl_pg_loss']:+.6f} "
              f"{r['abs_diff']:11.2e} {r['ratio_max_dev']:9.3e} {r['bitwise_mismatch']:12d} "
              f"{r['verl_metrics'].get('actor/pg_clipfrac', 0):9.5f} {w.get('min', float('nan')):6.3f} "
              f"{w.get('max', float('nan')):6.3f}")
    for r in batch:
        w = r.get("w_from_old_and_rollout")
        if w:
            print(f"TRACE   w = pi_old/mu call {r['call']}: [{w['min']:.3f}, {w['max']:.3f}] mean {w['mean']:.4f} "
                  f"mean|log w| {w['mean_abs_log_w']:.4f} frac>2 {w['frac_gt_2']:.4f} |log w|>0.01 "
                  f"{w['frac_abs_log_w_gt_0.01']:.3f}; old==mu bitwise {w['old_equals_rollout_bitwise']:.3f}; "
                  f"verl w vs min(w,2) {r.get('verl_is_weights_vs_min_w_2', float('nan')):.1e}")
    for g in grpo:
        print(f"TRACE   GRPO call {g['call']}: B {g['B']} groups {g['n_groups']} (all-equal {g['groups_all_equal']}),"
              f" rows with A != 0: {g['rows_nonzero_adv']}, |verl - {g.get('impl', 'ppo_ref')}| "
              f"{g['max_abs_diff_vs_ppo_ref']:.1e}")

    check("trace.patched", pg and batch, f"{len(pg)} pg / {len(batch)} batch records from the actor process")
    check("trace.loss_parity", pg and max(r["abs_diff"] for r in pg) < 1e-6,
          f"max |verl - {impl}| pg_loss over {len(pg)} calls: {max((r['abs_diff'] for r in pg), default=-1):.2e}")
    check("trace.grpo_parity", grpo and max(g["max_abs_diff_vs_ppo_ref"] for g in grpo) < 1e-5,
          f"max |verl - {impl}| advantage over {len(grpo)} calls: "
          f"{max((g['max_abs_diff_vs_ppo_ref'] for g in grpo), default=-1):.2e}")
    firsts = pg[::mb]
    laters = [r for i, r in enumerate(pg) if i % mb]
    if not a.bypass:
        check("trace.first_mb_r_is_1", firsts and all(r["ratio_max_dev"] == 0 and r["bitwise_mismatch"] == 0
                                                      for r in firsts),
              f"first mini-batch of each step: max|r-1| {[r['ratio_max_dev'] for r in firsts]}")
    else:
        # bypass_mode: old_log_probs := rollout_log_probs, so the 'PPO ratio' of the first mini-batch is pi / mu
        olds = [r["w_from_old_and_rollout"]["old_equals_rollout_bitwise"] for r in batch
                if "w_from_old_and_rollout" in r]
        check("trace.bypass_old_is_mu", olds and min(olds) == 1.0,
              f"share of tokens with old_log_probs == rollout_log_probs bitwise: {olds}")
        check("trace.bypass_first_mb_r_not_1", firsts and all(r["ratio_max_dev"] > 1e-3 for r in firsts),
              f"first mini-batch of each step, BEFORE any update: max|r-1| "
              f"{[round(r['ratio_max_dev'], 4) for r in firsts]} (r = pi / mu: the trainer-engine mismatch is clipped "
              f"as if it were policy change)")
    check("trace.later_mb_r_moves", laters and all(r["ratio_max_dev"] > 0 for r in laters),
          f"later mini-batches: max|r-1| {[round(r['ratio_max_dev'], 4) for r in laters]}")
    tis = [r["verl_is_weights_vs_min_w_2"] for r in batch if "verl_is_weights_vs_min_w_2" in r]
    if tis or not a.bypass:
        check("trace.is_weights_tis", tis and max(tis) < 1e-5,
              f"max |verl rollout_is_weights - min(pi_old/mu, 2)| {max(tis, default=-1):.1e} over {len(tis)} calls")
    failed = [r["check"] for r in results if not r["ok"]]
    print(f"READ_VERL_TRACE: {len(results)} checks, {len(failed)} failed: {'PASSED' if not failed else failed}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"results": results, **res}, f, indent=1, default=str)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
