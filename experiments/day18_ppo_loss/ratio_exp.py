"""Day 18 - the importance-sampling experiment on a real model (GUIDE §6, Block 2 Stage 7). GPU, venv-vllm, no vLLM.

Input: DIR/rollouts_processed.json and DIR/rollouts_raw.json from rollout_bench.py (same seeds, two log-prob modes).
The trainer is Qwen2.5-0.5B-Instruct from transformers in FLOAT32 (vLLM sampled in bf16: a small, real mismatch).

  1. pi_old: the trainer's log-prob of every sampled token at the rollout temperature T, computed ONCE per batch,
     before any update, and detached (as verl's compute_log_prob, GUIDE Stop 5).
  2. Two ratios, kept apart:
       r = pi_theta / pi_old    the PPO ratio: clipped, carries the gradient, exactly 1 before the first step
       w = pi_old / mu          the rollout correction: detached, fixed for the batch, truncated at 2 (TIS)
  3. One PPO step on mini-batch 1 (AdamW, lr 1e-6, token-mean, micro-batches of 4 rows), then mini-batch 2:
     r moves, w does not.
  4. Controls: mu used as pi_old (r != 1 before any step), raw mu at T != 1 (w spreads far wider).
  5. Padding parity on the GPU: loss and gradient at minimal padding vs +16 prompt / +32 response columns.
  6. Logits memory: peak extra memory of a full float32 log-softmax vs a gather - logsumexp per micro-batch.
Checks print CHECK lines; exit 0 passed, 1 failed, 3 INCOMPLETE (--impl mine with a TODO left). Metrics -> --json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")

import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ppo_common as C  # noqa: E402
import ppo_ref as REF  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CAP = 2.0


def gsm8k_flexible(text: str, answer: str) -> float:
    """verl utils/reward_score/gsm8k.py, method='flexible': the last number in the text, compared as a string."""
    nums = re.findall(r"(\-?[0-9\.\,]+)", text)
    final = None
    for final in reversed(nums):
        if final not in ("", "."):
            break
    return 1.0 if final is not None and final == answer else 0.0


def pad_rows(rows, R, device, dtype=torch.float32):
    t = torch.zeros(len(rows), R, dtype=dtype)
    for i, r in enumerate(rows):
        t[i, :len(r)] = torch.tensor(r, dtype=dtype)
    return t.to(device)


def to_dev(b: dict, device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}


def stats(x: torch.Tensor) -> dict:
    x = x.double().flatten()
    if x.numel() == 0:
        return {}
    q = torch.quantile(x[:100000], torch.tensor([0.01, 0.5, 0.99], dtype=torch.float64, device=x.device))
    return {"min": float(x.min()), "p01": float(q[0]), "p50": float(q[1]), "p99": float(q[2]), "max": float(x.max()),
            "mean": float(x.mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="ref")
    ap.add_argument("--rollouts", required=True, help="directory with rollouts_processed.json and rollouts_raw.json")
    ap.add_argument("--json", default=None)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-6)
    args = ap.parse_args()

    impl = C.load_impl(args.impl)
    ck = C.Checker(f"ratio_exp impl={args.impl}")
    out: dict = {"impl": args.impl}
    try:
        run(impl, args, ck, out)
    except C.IncompleteError as e:
        print(f"INCOMPLETE: {e} (my_ppo.py still has a TODO; finish check_ppo.py first)", flush=True)
        ck.dump(args.json, {"incomplete": str(e), **out})
        return 3
    failed = ck.failed
    print(f"RATIO_EXP (impl {args.impl}): {len(ck.results)} checks, {len(failed)} failed: "
          f"{'PASSED' if not failed else 'FAILED ' + str(failed)}", flush=True)
    ck.dump(args.json, out)
    return 0 if not failed else 1


def run(impl, args, ck, out) -> None:
    from transformers import AutoModelForCausalLM

    dev = torch.device("cuda")
    rp = json.loads((Path(args.rollouts) / "rollouts_processed.json").read_text())
    rr = json.loads((Path(args.rollouts) / "rollouts_raw.json").read_text())
    T = float(rp["temperature"])
    assert rp["logprobs_mode"] == "processed_logprobs" and rr["logprobs_mode"] == "raw_logprobs"
    rows_p, rows_r = rp["rows"], rr["rows"]
    same = [a["response"] == b["response"] for a, b in zip(rows_p, rows_r)]
    out["engine"] = {k: rp[k] for k in ("vllm", "model", "temperature", "top_p", "top_k", "seed", "n_prompts", "n",
                                         "max_tokens", "response_tokens", "generate_s")}
    out["rows_identical_across_modes"] = f"{sum(same)}/{len(same)}"
    # Two engine processes with the same per-request seeds sample the same tokens only while their bf16 logits agree
    # bitwise; batch composition can differ between the processes (Day 17 Exp 10), so a few rows may split. The raw-mu
    # comparisons below use the identical rows only. (Appendix B: the first version required all rows and failed with
    # 30/32 in run a100_ref_core.)
    split_at = []
    for i, (a, b) in enumerate(zip(rows_p, rows_r)):
        if a["response"] != b["response"]:
            k = next((j for j, (x, y) in enumerate(zip(a["response"], b["response"])) if x != y),
                     min(len(a["response"]), len(b["response"])))
            split_at.append({"row": i, "first_different_token": k, "len_processed": len(a["response"]),
                             "len_raw": len(b["response"])})
    out["rows_split"] = split_at
    ck.check("ratio.same_tokens_most_rows", sum(same) >= 0.75 * len(same),
             f"{sum(same)}/{len(same)} responses token-identical between the processed and the raw engine process "
             f"(same seeds); split rows (row, first different token): "
             f"{[(s['row'], s['first_different_token']) for s in split_at]}; raw comparisons use identical rows only")

    samples = [{"prompt": r["prompt"], "response": r["response"], "finish": r["finish"], "group": r["prompt_idx"]}
               for r in rows_p]
    pad = int(rp["pad_token_id"])
    b = to_dev(C.call_or_incomplete(impl.build_batch, samples, pad), dev)
    P, R, B = b["prompt_len"], b["response_len"], len(samples)
    mask = b["response_mask"]
    m = mask > 0
    mu_p = pad_rows([r["mu"] for r in rows_p], R, dev)
    mu_r = pad_rows([r["mu"] for r in rows_r], R, dev)
    same_rows = torch.tensor(same, device=dev)
    scores = torch.tensor([gsm8k_flexible(r["text"], r["answer"]) for r in rows_p], dtype=torch.float32, device=dev)
    groups = [s["group"] for s in samples]
    out["batch"] = {"B": B, "P": P, "R": R, "trained_tokens": int(m.sum()), "truncated": sum(
        s["finish"] == "length" for s in samples), "score_mean": float(scores.mean()),
        "groups_all_equal": sum(len(set(scores[[i for i in range(B) if groups[i] == g]].tolist())) == 1
                                for g in sorted(set(groups)))}

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    model.train()  # Qwen2 has no dropout at these settings: train() and eval() give the same forward
    params = [p for p in model.parameters() if p.requires_grad]
    out["trainer"] = {"dtype": "float32", "attn": "sdpa", "load_s": time.time() - t0,
                      "params": sum(p.numel() for p in params)}

    def logits_of(rows, bb=None):
        bb = bb or b
        return model(input_ids=bb["input_ids"][rows], attention_mask=bb["attention_mask"][rows],
                     position_ids=bb["position_ids"][rows], use_cache=False).logits

    def forward_logp(rows, bb=None, temp=T):
        bb = bb or b
        return C.call_or_incomplete(impl.response_logprobs, logits_of(rows, bb), bb["input_ids"][rows],
                                    bb["prompt_len"], temp)

    micro = [list(range(i, min(i + args.micro, B))) for i in range(0, B, args.micro)]

    # ---- 1. pi_old: once per batch, before any update, detached; also the trainer at T = 1 for the comparison
    with torch.no_grad():
        old = torch.cat([forward_logp(rows) for rows in micro]).detach()
        old_t1 = torch.cat([REF.response_logprobs(logits_of(rows), b["input_ids"][rows], P, 1.0) for rows in micro])
        old_mb8 = torch.cat([forward_logp(list(range(i, min(i + 8, B)))) for i in range(0, B, 8)]).detach()
    d = lambda x, y, sel=m: (x - y)[sel].abs()  # noqa: E731
    sel_r = m & same_rows[:, None]
    cmp = {"median |pi_old(T) - mu_processed|": float(d(old, mu_p).median()),
           "median |pi_old(T) - mu_raw|": float(d(old, mu_r, sel_r).median()),
           "median |pi(T=1) - mu_raw|": float(d(old_t1, mu_r, sel_r).median()),
           "median |pi(T=1) - mu_processed|": float(d(old_t1, mu_p).median())}
    out["logprob_2x2"] = cmp
    cmp_mean = {"mean |pi_old(T) - mu_processed|": float(d(old, mu_p).mean()),
                "mean |pi_old(T) - mu_raw|": float(d(old, mu_r, sel_r).mean()),
                "mean |pi(T=1) - mu_raw|": float(d(old_t1, mu_r, sel_r).mean()),
                "mean |pi(T=1) - mu_processed|": float(d(old_t1, mu_p).mean())}
    out["logprob_2x2_mean"] = cmp_mean
    for (k, v), v2 in zip(cmp.items(), cmp_mean.values()):
        print(f"RATIO 2x2 {k:36s} {v:.3e}   (mean {v2:.3e})")
    # Most sampled tokens have p close to 1, where log p is near 0 at ANY temperature, so the median gap is small in
    # absolute terms; the test is the ORDER: the matching pair must be >= 10x closer than the mismatched pair.
    # (Appendix B: the first version used absolute thresholds, 0.02 / 0.05 on the median, and failed for that reason.)
    a, b_ = cmp["median |pi_old(T) - mu_processed|"], cmp["median |pi(T=1) - mu_processed|"]
    ck.check("ratio.processed_mu_is_the_sampling_policy", a < 1e-3 and 10 * a < b_,
             f"median |dlogp| processed mu vs trainer at T={T}: {a:.2e}, vs trainer at T=1: {b_:.2e} ({b_ / max(a, 1e-30):.0f}x)")
    a, b_ = cmp["median |pi(T=1) - mu_raw|"], cmp["median |pi_old(T) - mu_raw|"]
    ck.check("ratio.raw_mu_is_the_T1_policy", a < 1e-3 and 10 * a < b_,
             f"median |dlogp| raw mu vs trainer at T=1: {a:.2e}, vs trainer at T={T}: {b_:.2e} ({b_ / max(a, 1e-30):.0f}x)"
             f": raw at T != 1 is the T = 1 policy, the wrong mu")

    # ---- 2. w = pi_old / mu: detached, fixed for the whole batch
    w, w_met = C.call_or_incomplete(impl.rollout_correction, old, mu_p, mask, CAP, "truncate")
    _, w_met_mask = C.call_or_incomplete(impl.rollout_correction, old, mu_p, mask, CAP, "mask")
    mask_raw = mask * same_rows[:, None].to(mask.dtype)
    _, w_met_raw = C.call_or_incomplete(impl.rollout_correction, old, mu_r, mask_raw, CAP, "truncate")
    _, w_met_raw_mask = C.call_or_incomplete(impl.rollout_correction, old, mu_r, mask_raw, CAP, "mask")
    log_w = (old - mu_p)[m]
    out["w_processed"] = {**w_met, "mis_frac_masked": w_met_mask["frac_hit"], "dist": stats(torch.exp(log_w)),
                          "frac_abs_log_w_gt_0.01": float((log_w.abs() > 0.01).float().mean())}
    out["w_raw"] = {**w_met_raw, "mis_frac_masked": w_met_raw_mask["frac_hit"],
                    "dist": stats(torch.exp((old - mu_r)[sel_r]))}
    for name, met in (("processed", out["w_processed"]), ("raw", out["w_raw"])):
        print(f"RATIO w[{name:9s}] mean {met['w_mean']:.4f} min {met['w_min']:.4f} max {met['w_max']:.4f} "
              f"mean|log w| {met['mean_abs_log_w']:.3e} TIS truncated {met['frac_hit']:.4f} "
              f"MIS masked {met['mis_frac_masked']:.4f}")
    edges = torch.linspace(-1.0, 1.0, 41)
    lw_r = (old - mu_r)[sel_r].clamp(-1.0, 1.0).float().cpu()
    out["hist_log_w"] = {"edges": edges.tolist(),
                         "processed": torch.histogram(log_w.clamp(-1.0, 1.0).float().cpu(), bins=edges)[0].tolist(),
                         "raw": torch.histogram(lw_r, bins=edges)[0].tolist(), "note": "log w clamped to [-1, 1]"}
    w_saved = w.clone()

    adv = C.call_or_incomplete(impl.grpo_advantage, scores, groups, mask.float())

    # ---- 4 (before any update). controls
    mb1, mb2 = list(range(0, B // 2)), list(range(B // 2, B))
    # pi_theta exactly as the update computes it: grad enabled, same 4-row micro-batches as pi_old
    lp1 = torch.cat([forward_logp(rows).detach() for rows in micro if rows[0] in mb1])
    with torch.no_grad():
        _, met_ok = C.call_or_incomplete(impl.ppo_policy_loss, lp1, old[mb1], adv[mb1], mask[mb1],
                                         is_weights=w[mb1])
        _, met_bug = C.call_or_incomplete(impl.ppo_policy_loss, lp1, mu_p[mb1], adv[mb1], mask[mb1])
    out["first_minibatch"] = {"correct": met_ok, "mu_as_old": met_bug,
                              "old_from_8row_microbatches_max_abs_r_minus_1": float(
                                  (torch.exp(old_mb8 - old) - 1)[m].abs().max()),
                              "old_from_8row_microbatches_bitwise_mismatch": int(((old_mb8 != old) & m).sum())}
    print(f"RATIO first mini-batch, before any update: r = pi/pi_old max|r-1| {met_ok['ratio_max_dev']:.3e} "
          f"clipfrac {met_ok['clipfrac']:.4f} | control mu-as-old: max|r-1| {met_bug['ratio_max_dev']:.3e} "
          f"clipfrac {met_bug['clipfrac']:.4f}")
    print(f"RATIO pi_old from 8-row micro-batches vs 4-row: {out['first_minibatch']['old_from_8row_microbatches_bitwise_mismatch']}"
          f" of {int(m.sum())} tokens not bitwise equal, max|r-1| "
          f"{out['first_minibatch']['old_from_8row_microbatches_max_abs_r_minus_1']:.3e}")
    ck.check("ratio.first_minibatch_r_is_1", met_ok["ratio_max_dev"] == 0.0 and met_ok["clipfrac"] == 0.0,
             f"max|r-1| {met_ok['ratio_max_dev']:.1e} while w already spans [{w_met['w_min']:.3f}, {w_met['w_max']:.3f}]")
    ck.check("ratio.control_mu_as_old_caught", met_bug["ratio_max_dev"] > 1e-3,
             f"with pi_old := mu the 'PPO ratio' is pi/mu before any update: max|r-1| {met_bug['ratio_max_dev']:.3f}, "
             f"clipfrac {met_bug['clipfrac']:.4f} -> the r = 1 check fails")
    # The raw-mode error is a spread of w BELOW 1 (pi_T / pi_1 < 1 for unlikely tokens), which an upper cap of 2 does
    # not touch: TIS truncation is no detector here; the w spread and the MIS mask [1/2, 2] are.
    n_tok = max(int(m.sum()), 1)
    ck.check("ratio.control_raw_mu_caught",
             w_met_raw["mean_abs_log_w"] > 3 * w_met["mean_abs_log_w"]
             and w_met_raw_mask["frac_hit"] > 10 * max(w_met_mask["frac_hit"], 1 / n_tok),
             f"mean|log w| raw {w_met_raw['mean_abs_log_w']:.4f} vs processed {w_met['mean_abs_log_w']:.4f}; "
             f"MIS [1/2, 2] masks raw {w_met_raw_mask['frac_hit']:.4f} vs {w_met_mask['frac_hit']:.4f}; "
             f"TIS at 2 truncates raw {w_met_raw['frac_hit']:.4f} vs {w_met['frac_hit']:.4f}")

    # ---- 5. padding parity on the GPU (before any update; rows of mini-batch 1)
    sub = [samples[i] for i in mb1]
    pp = {}
    for tag, (pp_, rp_) in {"minimal": (None, None), "padded": (P + 16, R + 32)}.items():
        bb = to_dev(C.call_or_incomplete(impl.build_batch, sub, pad, prompt_pad_to=pp_, response_pad_to=rp_), dev)
        rows_all = list(range(len(sub)))
        with torch.no_grad():
            o_ = torch.cat([forward_logp(rows_all[i:i + args.micro], bb) for i in range(0, len(sub), args.micro)])
        mu_ = pad_rows([rows_p[i]["mu"] for i in mb1], bb["response_len"], dev)
        w_, _ = C.call_or_incomplete(impl.rollout_correction, o_, mu_, bb["response_mask"], CAP, "truncate")
        a_ = C.call_or_incomplete(impl.grpo_advantage, scores[mb1], [groups[i] for i in mb1],
                                  bb["response_mask"].float())
        for p in params:
            p.grad = None
        loss, _ = C.call_or_incomplete(impl.minibatch_gradient, lambda rows, bb=bb: forward_logp(rows, bb), bb, o_,
                                       a_, params, args.micro, 1, w_, {"mode": "token-mean", "clip_low": 0.2,
                                                                       "clip_high": 0.28})
        pp[tag] = (loss, torch.cat([p.grad.flatten() for p in params if p.grad is not None]).clone(),
                   bb["input_ids"].shape)
        for p in params:
            p.grad = None
    dl = abs(pp["minimal"][0] - pp["padded"][0]) / max(abs(pp["minimal"][0]), 1e-30)
    dg = float((pp["minimal"][1] - pp["padded"][1]).norm() / pp["minimal"][1].norm().clamp(min=1e-30))
    out["padding_gpu"] = {"shape_minimal": list(pp["minimal"][2]), "shape_padded": list(pp["padded"][2]),
                          "loss_rel": dl, "grad_rel": dg, "loss": pp["minimal"][0]}
    del pp
    torch.cuda.empty_cache()
    ck.check("ratio.padding_parity_gpu_fp32", dl < 1e-4 and dg < 1e-3,
             f"{out['padding_gpu']['shape_minimal']} vs {out['padding_gpu']['shape_padded']}: loss rel {dl:.1e}, "
             f"grad rel {dg:.1e} (float32 + SDPA: not bitwise, shape-dependent kernels)")

    # ---- 3. one PPO step on mini-batch 1, then look at mini-batch 2 (and mini-batch 1 again)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    for p in params:
        p.grad = None
    loss1, _ = C.call_or_incomplete(impl.minibatch_gradient, forward_logp, b, old, adv, params,
                                    [r for r in micro if r[0] in mb1], 1, w,
                                    {"mode": "token-mean", "clip_low": 0.2, "clip_high": 0.28})
    gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    opt.step()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        lp2 = torch.cat([forward_logp(rows) for rows in micro if rows[0] in mb2])
        _, met2 = C.call_or_incomplete(impl.ppo_policy_loss, lp2, old[mb2], adv[mb2], mask[mb2], 0.2, 0.28,
                                       is_weights=w[mb2])
        lp1b = torch.cat([forward_logp(rows) for rows in micro if rows[0] in mb1])
        _, met1b = C.call_or_incomplete(impl.ppo_policy_loss, lp1b, old[mb1], adv[mb1], mask[mb1], 0.2, 0.28,
                                        is_weights=w[mb1])
        r2 = torch.exp(lp2 - old[mb2])[m[mb2]]
    out["after_one_step"] = {"loss_mb1": loss1, "grad_norm": gn, "mb2": met2, "mb1_again": met1b,
                             "r_mb2": stats(r2), "frac_abs_r_minus_1_gt_1e-3": float(((r2 - 1).abs() > 1e-3).float()
                                                                                    .mean()),
                             "w_unchanged": bool(torch.equal(w, w_saved))}
    print(f"RATIO after one step (lr {args.lr}, grad norm {gn:.3e}): mini-batch 2 max|r-1| {met2['ratio_max_dev']:.3e} "
          f"clipfrac {met2['clipfrac']:.4f} ppo_kl {met2['ppo_kl']:.3e}; mini-batch 1 again max|r-1| "
          f"{met1b['ratio_max_dev']:.3e}; w unchanged {out['after_one_step']['w_unchanged']}")
    ck.check("ratio.after_step_r_moves_w_fixed",
             met2["ratio_max_dev"] > 1e-4 and met1b["ratio_max_dev"] > 1e-4 and torch.equal(w, w_saved),
             f"r spreads to [{out['after_one_step']['r_mb2']['min']:.4f}, {out['after_one_step']['r_mb2']['max']:.4f}]"
             f" on mini-batch 2; w is the same tensor, values unchanged")

    # ---- 6. logits memory (one micro-batch): full float32 log-softmax vs gather - logsumexp
    rows = micro[0]
    with torch.no_grad():
        lg = logits_of(rows)
        ids = b["input_ids"][rows]
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        a = REF.response_logprobs(lg, ids, P, T)
        peak_full = torch.cuda.max_memory_allocated() - base
        del a
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        z = lg[:, P - 1:P - 1 + R]
        parts = []
        for j in range(len(rows)):  # one row at a time: [R, V] float32 at most
            zj = z[j].float() / T
            parts.append(zj.gather(-1, ids[j, P:].unsqueeze(-1)).squeeze(-1) - torch.logsumexp(zj, -1))
        b_lp = torch.stack(parts)
        peak_row = torch.cuda.max_memory_allocated() - base
        diff = float((b_lp - REF.response_logprobs(lg, ids, P, T)).abs()[m[rows]].max())
    V = lg.shape[-1]
    out["logits_memory"] = {"rows": len(rows), "L": int(lg.shape[1]), "R": R, "V": V,
                            "logits_bytes": lg.numel() * lg.element_size(), "peak_extra_full_logsoftmax": peak_full,
                            "peak_extra_row_logsumexp": peak_row, "max_abs_diff": diff}
    print(f"RATIO logits [{len(rows)}, {lg.shape[1]}, {V}] {lg.dtype}: {lg.numel() * lg.element_size() / 2**30:.2f} GiB; "
          f"extra peak full log-softmax {peak_full / 2**30:.2f} GiB vs per-row gather-logsumexp {peak_row / 2**30:.2f} GiB"
          f" (max |diff| {diff:.1e})")


if __name__ == "__main__":
    raise SystemExit(main())
