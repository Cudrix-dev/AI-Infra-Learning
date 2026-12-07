"""Day 18 - one session directory -> summary.md (the tables notes.md asks for). Reads the JSON files the stages wrote;
a missing file becomes a 'not run' line, never an error. Prints SUMMARY: done.

    python summarize.py SESSION_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def f(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    return f"{x:.2e}" if x != 0 and (abs(x) < 10 ** -(nd - 1) or abs(x) >= 1e5) else f"{x:.{nd}f}"


def checks_table(title, d, lines):
    lines.append(f"\n## {title}\n")
    if not d:
        lines.append("not run\n")
        return
    lines.append("| check | ok | detail |\n|---|---|---|")
    for r in d.get("results", []):
        lines.append(f"| `{r['check']}` | {'ok' if r['ok'] else 'FAIL'} | {r['detail'].replace('|', '/')} |")


def main() -> int:
    s = Path(sys.argv[1])
    L = [f"# Day 18 session {s.name}\n"]
    host = load(s / "host.json") or {}
    L.append(f"Host: {host.get('gpus', '?')} GPU, torch {host.get('torch', '?')}, cgroup CPU quota "
             f"{f(host.get('cpu_quota'), 2)} CPUs, pids.max {host.get('pids_max', '?')}, affinity "
             f"{host.get('affinity', '?')} CPUs.\n")

    checks_table("CPU checks (check_ppo.py)", load(s / "check_ppo.json"), L)
    ctl = load(s / "controls.json")
    L.append("\n## Planted-bug controls\n")
    if ctl:
        L.append("| control | detected | failed checks |\n|---|---|---|")
        for k, v in ctl["controls"].items():
            L.append(f"| `{k}` | {'yes' if v['detected'] else 'NO'} | {', '.join(v['failed'])} |")
    else:
        L.append("not run")

    r = load(s / "ratio_exp.json")
    L.append("\n## Importance-sampling experiment (rollout_bench.py + ratio_exp.py)\n")
    if r and "engine" in r:
        e = r["engine"]
        L.append(f"Engine: vLLM {e['vllm']}, {e['model']}, T = {e['temperature']}, top_p {e['top_p']}, top_k "
                 f"{e['top_k']} (off), seed {e['seed']}, {e['n_prompts']} prompts x n = {e['n']}, "
                 f"{e['response_tokens']} response tokens; rows identical across modes: "
                 f"{r['rows_identical_across_modes']}. Trainer: HF float32 SDPA.\n")
        L.append("| comparison (sampled tokens) | median abs diff of log-prob | mean |\n|---|---|---|")
        for (k, v), v2 in zip(r["logprob_2x2"].items(), r.get("logprob_2x2_mean", {}).values()):
            L.append(f"| {k.replace('median ', '').replace('|', '/')} | {f(v)} | {f(v2)} |")
        L.append("\n| w = pi_old / mu | mean | min | max | mean abs log w | TIS at 2: truncated | MIS [1/2, 2]: masked |"
                 "\n|---|---|---|---|---|---|---|")
        for name in ("w_processed", "w_raw"):
            w = r[name]
            L.append(f"| {name[2:]} mu | {f(w['w_mean'])} | {f(w['w_min'])} | {f(w['w_max'])} | "
                     f"{f(w['mean_abs_log_w'])} | {f(w['frac_hit'])} | {f(w['mis_frac_masked'])} |")
        fm = r.get("first_minibatch", {})
        a1 = r.get("after_one_step", {})
        L.append("\n| ratio r = pi_theta / pi_old | max abs(r - 1) | clipfrac |\n|---|---|---|")
        L.append(f"| mini-batch 1, before any update | {f(fm.get('correct', {}).get('ratio_max_dev'))} | "
                 f"{f(fm.get('correct', {}).get('clipfrac'))} |")
        L.append(f"| control: pi_old := mu (processed), before any update | "
                 f"{f(fm.get('mu_as_old', {}).get('ratio_max_dev'))} | {f(fm.get('mu_as_old', {}).get('clipfrac'))} |")
        L.append(f"| mini-batch 2 after one step on mini-batch 1 | {f(a1.get('mb2', {}).get('ratio_max_dev'))} | "
                 f"{f(a1.get('mb2', {}).get('clipfrac'))} |")
        L.append(f"| mini-batch 1 again after its step | {f(a1.get('mb1_again', {}).get('ratio_max_dev'))} | "
                 f"{f(a1.get('mb1_again', {}).get('clipfrac'))} |")
        L.append(f"\nw unchanged by the step: {a1.get('w_unchanged')}. pi_old from 8-row instead of 4-row micro-batches:"
                 f" {fm.get('old_from_8row_microbatches_bitwise_mismatch')} tokens not bitwise equal, max abs(r - 1) "
                 f"{f(fm.get('old_from_8row_microbatches_max_abs_r_minus_1'))}.")
        p = r.get("padding_gpu", {})
        L.append(f"GPU padding parity {p.get('shape_minimal')} vs {p.get('shape_padded')}: loss rel {f(p.get('loss_rel'))}, "
                 f"grad rel {f(p.get('grad_rel'))}.")
        lm = r.get("logits_memory", {})
        if lm:
            L.append(f"Logits [{lm['rows']}, {lm['L']}, {lm['V']}] float32 = {lm['logits_bytes'] / 2**30:.2f} GiB; extra "
                     f"peak of a full log-softmax {lm['peak_extra_full_logsoftmax'] / 2**30:.2f} GiB vs per-row gather "
                     f"- logsumexp {lm['peak_extra_row_logsumexp'] / 2**30:.2f} GiB (max abs diff {f(lm['max_abs_diff'])}).")
    checks_table("ratio_exp checks", r, L)

    for tag, fname in (("verl run (3 steps, traced)", "verl_trace.json"),
                       ("verl bypass_mode run (optional)", "verl_trace_bypass.json"),
                       ("verl Dr. GRPO run (optional)", "verl_trace_drgrpo.json")):
        t = load(s / fname)
        L.append(f"\n## {tag}\n")
        if not t:
            L.append("not run")
            continue
        steps = t.get("steps", [])
        if steps:
            keys = ["timing_s/gen", "timing_s/old_log_prob", "timing_s/ref", "timing_s/adv", "timing_s/update_actor",
                    "timing_s/update_weights", "timing_s/step", "critic/score/mean", "actor/pg_loss",
                    "actor/pg_clipfrac", "actor/ppo_kl", "actor/kl_loss", "actor/old_logprobs_mismatch_count",
                    "rollout_corr/rollout_is_min", "rollout_corr/rollout_is_max", "response_length/mean"]
            L.append("| metric | " + " | ".join(f"step {x['step']}" for x in steps) + " |")
            L.append("|---|" + "---|" * len(steps))
            for k in keys:
                L.append(f"| `{k}` | " + " | ".join(f(x.get(k)) for x in steps) + " |")
        pg = t.get("pg", [])
        if pg:
            L.append("\n| loss call | rows | tokens | verl pg_loss | abs diff vs impl | max abs(r - 1) | not bitwise = old |"
                     " w min | w max |\n|---|---|---|---|---|---|---|---|---|")
            for x in pg:
                w = x.get("is_weights", {})
                L.append(f"| {x['call']} | {x['B']} | {x['tokens']} | {f(x['verl_pg_loss'])} | {f(x['abs_diff'])} | "
                         f"{f(x['ratio_max_dev'])} | {x['bitwise_mismatch']} | {f(w.get('min'))} | {f(w.get('max'))} |")
        checks_table(f"{tag}: checks", t, L)
    (s / "summary.md").write_text("\n".join(L) + "\n")
    print(f"SUMMARY: done -> {s / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
