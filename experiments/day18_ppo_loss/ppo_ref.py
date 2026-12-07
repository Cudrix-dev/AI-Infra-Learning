"""Day 18 - the REFERENCE for the eight TODOs in my_ppo.py. Read it after your version runs (GUIDE Block 2).

Every function here is also what the GPU stages (ratio_exp.py) and the verl-trace parity check (verl_trace.py) use when
run with --impl ref, so it doubles as the loss code Day 19 builds on. The verl v0.10.0 function each piece mirrors is
named in its docstring (paths relative to the verl package, lines in GUIDE Block 3).

Conventions (the same as verl's padded layout, GUIDE §1):
  * a batch row is [left-padded prompt | right-padded response], width P + R;
  * response_mask[b, j] = 1 when response token j of row b is TRAINED (a real sampled token that is not a tool output);
  * log-probs, advantages, weights and losses are [B, R] tensors aligned with the response tokens;
  * every mask enters arithmetic as the dtype of the tensor it masks (no bool * float surprises).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

AGG_MODES = ("token-mean", "seq-mean-token-sum", "seq-mean-token-mean", "seq-mean-token-sum-norm")


# ---------------------------------------------------------------------------------------------- TODO 1: the batch
def build_batch(samples: list[dict[str, Any]], pad_id: int, prompt_pad_to: int | None = None,
                response_pad_to: int | None = None, overlong: str = "keep") -> dict[str, Any]:
    """Left-pad prompts, right-pad responses, and build the four tensors a trainer needs (GUIDE §1).

    samples[i] = {"prompt": [ids], "response": [ids], "train": [0/1 per response token] (optional, default all 1),
                  "finish": "stop" | "length"}.
    Returns input_ids, attention_mask, position_ids [B, P+R] (long), response_mask [B, R] (long), responses [B, R],
    prompt_len P, response_len R.
      * attention_mask: 1 on every real token (prompt and response), 0 on padding.
      * position_ids = cumsum(attention_mask) - 1, clamped at 0: the first REAL token of every row is position 0,
        whatever its left padding (verl utils/model.py compute_position_id_with_mask).
      * response_mask: 1 on real response tokens whose "train" flag is 1. The EOS token a finished response ends with
        IS trained (stopping was the policy's action); a truncated response ("length") has no EOS and every one of its
        tokens is trained, unless overlong == "mask", which zeroes the whole truncated response (DAPO's overlong
        filtering, an option, GUIDE §1 Q1). Tool-output tokens (train 0) are context, not actions.
    """
    P = max(len(s["prompt"]) for s in samples)
    R = max(len(s["response"]) for s in samples)
    P = P if prompt_pad_to is None else prompt_pad_to
    R = R if response_pad_to is None else response_pad_to
    B = len(samples)
    input_ids = torch.full((B, P + R), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, P + R), dtype=torch.long)
    response_mask = torch.zeros((B, R), dtype=torch.long)
    for b, s in enumerate(samples):
        p, r = list(s["prompt"]), list(s["response"])
        assert len(p) <= P and len(r) <= R, "pad length shorter than a sequence"
        input_ids[b, P - len(p):P] = torch.tensor(p, dtype=torch.long)
        attention_mask[b, P - len(p):P] = 1
        if r:
            input_ids[b, P:P + len(r)] = torch.tensor(r, dtype=torch.long)
            attention_mask[b, P:P + len(r)] = 1
            train = s.get("train") or [1] * len(r)
            response_mask[b, :len(r)] = torch.tensor(train, dtype=torch.long)
        if overlong == "mask" and s.get("finish") == "length":
            response_mask[b] = 0
    position_ids = torch.clamp(torch.cumsum(attention_mask, dim=-1) - 1, min=0)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "position_ids": position_ids,
            "response_mask": response_mask, "responses": input_ids[:, P:], "prompt_len": P, "response_len": R}


# ---------------------------------------------------------------------------------------------- TODO 2: log-probs
def response_logprobs(logits: torch.Tensor, input_ids: torch.Tensor, prompt_len: int,
                      temperature: float = 1.0) -> torch.Tensor:
    """log pi(response token j | everything before it) for every response position: [B, R] (GUIDE §1).

    The logit at position t predicts token t + 1, so response token j (at position P + j) is scored by the logits at
    position P + j - 1: take logits[:, P-1 : P+R-1], divide by the ROLLOUT's temperature, log-softmax in FP32, gather
    the response ids. Padding positions get a value too; the mask removes them later.
    Mirrors verl utils/torch_functional.py logprobs_from_logits and the logits.div_(temperature) in the engine.
    """
    R = input_ids.shape[1] - prompt_len
    z = logits[:, prompt_len - 1:prompt_len - 1 + R].float() / temperature
    target = input_ids[:, prompt_len:prompt_len + R]
    return torch.log_softmax(z, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)


# ---------------------------------------------------------------------------------------------- TODO 3: aggregation
def agg_loss(loss_mat: torch.Tensor, mask: torch.Tensor, mode: str, global_tokens: float | None = None,
             global_seqs: float | None = None, horizon: float | None = None, dp_size: int = 1) -> torch.Tensor:
    """Reduce a [b, R] per-token loss over a (micro-)batch to a scalar (GUIDE §2). verl trainer/ppo/core_algos.py agg_loss.

    The normalizer is the GLOBAL one when given (all tokens / all sequences of the mini-batch, across micro-batches and
    DP ranks); only when it is None do we fall back to this micro-batch's own count (the gradient-accumulation bug
    when micro-batches differ). The result is multiplied by dp_size because DDP/FSDP AVERAGE gradients over ranks.
      token-mean               sum(loss * mask) / N_tokens
      seq-mean-token-sum       sum_i sum_t loss_it / N_seqs               (long sequences weigh more)
      seq-mean-token-mean      sum_i [sum_t loss_it / L_i] / N_seqs        (each sequence weighs the same)
      seq-mean-token-sum-norm  sum_i sum_t loss_it / (N_seqs * horizon)    (Dr. GRPO: a CONSTANT horizon)
    A sequence with no trained token is not counted in N_seqs.
    """
    m = mask.to(loss_mat.dtype)
    if mode == "token-mean":
        n = m.sum() if global_tokens is None else global_tokens
        return (loss_mat * m).sum() / n * dp_size
    seq_tokens = m.sum(-1)
    seq_present = (seq_tokens > 0).to(loss_mat.dtype)
    n_seq = seq_present.sum() if global_seqs is None else global_seqs
    seq_sum = (loss_mat * m).sum(-1)
    if mode == "seq-mean-token-sum":
        return seq_sum.sum() / n_seq * dp_size
    if mode == "seq-mean-token-mean":
        return (seq_sum / seq_tokens.clamp(min=1)).sum() / n_seq * dp_size
    if mode == "seq-mean-token-sum-norm":
        assert horizon is not None, "Dr. GRPO needs a constant horizon (not the padded width)"
        return seq_sum.sum() / n_seq / horizon * dp_size
    raise ValueError(mode)


# ---------------------------------------------------------------------------------------------- TODO 4: PPO loss
def ppo_policy_loss(logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, mask: torch.Tensor,
                    clip_low: float = 0.2, clip_high: float | None = None, clip_c: float | None = 3.0,
                    is_weights: torch.Tensor | None = None, agg: dict | None = None) -> tuple[torch.Tensor, dict]:
    """Token-level clipped PPO surrogate (GUIDE §4). verl core_algos.py compute_policy_loss_vanilla.

    r = exp(logp - old_logp) (log-ratio clamped to [-20, 20]); per token
      pg = max(-A r, -A clip(r, 1 - clip_low, 1 + clip_high))      clip_high None -> clip_low (symmetric)
      for A < 0 and clip_c set (dual clip): pg = min(pg, -A clip_c)
      pg *= is_weights                                              the DETACHED rollout-correction weight w (TODO 6)
    loss = agg_loss(pg, mask, **agg). Metrics (masked means unless said): clipfrac (pg2 > pg1), clipfrac_lower (dual
    clip active), ppo_kl = mean(old_logp - logp), ratio_max_dev = max |r - 1| over trained tokens.
    """
    agg = agg or {"mode": "token-mean"}
    clip_high = clip_low if clip_high is None else clip_high
    m = mask.to(logp.dtype)
    log_ratio = torch.clamp(logp - old_logp, -20.0, 20.0)
    ratio = torch.exp(log_ratio)
    pg1 = -adv * ratio
    pg2 = -adv * torch.clamp(ratio, 1 - clip_low, 1 + clip_high)
    pg = torch.maximum(pg1, pg2)
    clipfrac = ((pg2 > pg1).to(m.dtype) * m).sum() / m.sum().clamp(min=1)
    lower = torch.zeros((), dtype=m.dtype)
    if clip_c is not None:
        pg3 = -adv * clip_c
        dual = torch.minimum(pg, pg3)
        lower = (((pg > pg3) & (adv < 0)).to(m.dtype) * m).sum() / m.sum().clamp(min=1)
        pg = torch.where(adv < 0, dual, pg)
    if is_weights is not None:
        pg = pg * is_weights.detach()
    loss = agg_loss(pg, mask, **agg)
    with torch.no_grad():  # metrics only: no graph, and no "requires_grad tensor to scalar" warning from float()
        dev = ((ratio - 1).abs() * m).max() if m.sum() > 0 else torch.zeros(())
        ppo_kl = ((old_logp - logp) * m).sum() / m.sum().clamp(min=1)
    metrics = {"clipfrac": float(clipfrac), "clipfrac_lower": float(lower),
               "ppo_kl": float(ppo_kl), "ratio_max_dev": float(dev)}
    return loss, metrics


# ---------------------------------------------------------------------------------------------- TODO 5: KL
def kl_estimate(logp: torch.Tensor, ref_logp: torch.Tensor, kind: str) -> torch.Tensor:
    """Per-token estimate of KL(pi || pi_ref) from tokens SAMPLED FROM pi (GUIDE §5). verl core_algos.py kl_penalty_forward.

    With x = log pi_ref(a) - log pi(a) (note the order):
      k1 = -x = logp - ref_logp                 unbiased, high variance, can be negative per token
      k2 = x^2 / 2                              biased (its mean is not the KL), its GRADIENT is the KL's
      k3 = exp(x) - x - 1 >= 0                  unbiased and low variance ("low_var_kl"); x clamped to [-20, 20],
                                                the result clamped to [-10, 10] as verl does
    """
    if kind == "k1":
        return logp - ref_logp
    if kind == "k2":
        return 0.5 * (logp - ref_logp) ** 2
    if kind == "k3":
        x = torch.clamp(ref_logp - logp, -20.0, 20.0)
        return torch.clamp(torch.exp(x) - x - 1, -10.0, 10.0)
    raise ValueError(kind)


# ---------------------------------------------------------------------------------------------- TODO 6: correction
def rollout_correction(old_logp: torch.Tensor, behavior_logp: torch.Tensor, mask: torch.Tensor, cap: float = 2.0,
                       mode: str = "truncate") -> tuple[torch.Tensor, dict]:
    """The rollout-correction weight w = pi_old(a) / mu(a), fixed for the batch and DETACHED (GUIDE §6).

    old_logp: the TRAINER's log-prob at the rollout's weights and temperature (recomputed once per batch);
    behavior_logp: mu, the ENGINE's log-prob of the token it actually sampled (processed: after temperature).
      mode "truncate" (TIS): w = min(w, cap)                           verl rollout_is="token"
      mode "mask"   (MIS): w kept where 1/cap <= w <= cap, else 0     verl rollout_rs with a token threshold
    Padding positions get w = 0. Metrics over trained tokens: mean, min, max, the fraction truncated or masked, and
    mean |log w| (0 when trainer and engine agree exactly).
    """
    m = mask.to(old_logp.dtype)
    log_w = torch.clamp(old_logp - behavior_logp, -20.0, 20.0).detach()
    w = torch.exp(log_w)
    if mode == "truncate":
        hit = w > cap
        w_out = torch.clamp(w, max=cap)
    elif mode == "mask":
        hit = (w > cap) | (w < 1.0 / cap)
        w_out = torch.where(hit, torch.zeros_like(w), w)
    else:
        raise ValueError(mode)
    w_out = w_out * m
    n = m.sum().clamp(min=1)
    sel = m > 0
    metrics = {"w_mean": float((w * m).sum() / n), "w_min": float(w[sel].min()) if sel.any() else 1.0,
               "w_max": float(w[sel].max()) if sel.any() else 1.0, "frac_hit": float((hit.to(m.dtype) * m).sum() / n),
               "mean_abs_log_w": float((log_w.abs() * m).sum() / n)}
    return w_out.detach(), metrics


# ---------------------------------------------------------------------------------------------- TODO 7: GRPO
def grpo_advantage(scores: torch.Tensor, group_ids: list, mask: torch.Tensor, eps: float = 1e-6,
                   norm_by_std: bool = True) -> torch.Tensor:
    """Outcome reward -> per-token advantage by group normalization (GUIDE §3). verl core_algos.py
    compute_grpo_outcome_advantage.

    scores [B] (one scalar per response); responses with the same group id answered the same prompt.
      A_i = (s_i - mean_g) / (std_g + eps)   std = the UNBIASED sample std (torch.std), as verl
      A_i = s_i - mean_g                     when norm_by_std is False (Dr. GRPO)
      a group of size 1 uses mean 0 and std 1 (verl's convention), so A = s / (1 + eps)
    The scalar is broadcast over the response's trained tokens: A[b, j] = A_b * mask[b, j]. A group whose rewards are
    all equal gets A = 0 for every member: no learning signal from that prompt.
    """
    s = scores.to(torch.float64)
    out = torch.zeros_like(s)
    groups: dict[Any, list[int]] = {}
    for i, g in enumerate(group_ids):
        groups.setdefault(g, []).append(i)
    for idx in groups.values():
        v = s[idx]
        mean, std = (v.mean(), v.std()) if len(idx) > 1 else (torch.zeros(()), torch.ones(()))
        out[idx] = (v - mean) / (std + eps) if norm_by_std else v - mean
    return out.to(mask.dtype if mask.is_floating_point() else torch.float32).unsqueeze(-1) * mask


# ---------------------------------------------------------------------------------------------- TODO 8: one mini-batch
def minibatch_gradient(forward_logp, batch: dict, old_logp: torch.Tensor, adv: torch.Tensor, params: list,
                       micro_rows: list[list[int]] | int, dp_size: int = 1, is_weights: torch.Tensor | None = None,
                       loss_cfg: dict | None = None, ref_logp: torch.Tensor | None = None, kl_coef: float = 0.0,
                       kl_kind: str = "k3") -> tuple[float, dict]:
    """The gradient of ONE PPO mini-batch, computed in micro-batches on dp_size simulated data-parallel ranks, equal to
    the gradient of the whole mini-batch in one piece (GUIDE §2). verl workers/utils/losses.py ppo_loss + the engine's
    micro-batch loop; dp_size simulates DDP/FSDP's gradient AVERAGE over ranks.

    forward_logp(rows) -> [len(rows), R] log-probs (with grad) of those batch rows at the current parameters.
    micro_rows: a list of micro-batches (row-index lists) or an int (micro-batch size, consecutive rows). Rank k owns
    micro-batches k, k + dp_size, ...
    1. global normalizers from the WHOLE mini-batch: N_tokens = sum(mask), N_seqs = rows with a trained token;
    2. per rank: zero the grads, run its micro-batches, loss = ppo_policy_loss(..., agg = {mode, global normalizers,
       horizon, dp_size}) (+ kl_coef * agg_loss(kl_estimate(...)) if ref_logp is given), backward each (accumulate);
    3. average the ranks' gradients into p.grad (what the all-reduce does).
    Returns (the summed loss, as the optimizer sees it, and metrics of the first micro-batch).
    """
    cfg = dict(loss_cfg or {})
    mode = cfg.pop("mode", "token-mean")
    horizon = cfg.pop("horizon", None)
    mask = batch["response_mask"]
    B = mask.shape[0]
    if isinstance(micro_rows, int):
        micro_rows = [list(range(i, min(i + micro_rows, B))) for i in range(0, B, micro_rows)]
    agg = {"mode": mode, "global_tokens": mask.sum().item(), "global_seqs": (mask.sum(-1) > 0).sum().item(),
           "horizon": horizon, "dp_size": dp_size}
    rank_grads, total, first_metrics = [], 0.0, None
    for k in range(dp_size):
        for p in params:
            p.grad = None
        for rows in micro_rows[k::dp_size]:
            logp = forward_logp(rows)
            w = None if is_weights is None else is_weights[rows]
            loss, metrics = ppo_policy_loss(logp, old_logp[rows], adv[rows], mask[rows], is_weights=w, agg=agg, **cfg)
            if ref_logp is not None and kl_coef:
                loss = loss + kl_coef * agg_loss(kl_estimate(logp, ref_logp[rows], kl_kind), mask[rows], **agg)
            loss.backward()
            total += loss.item() / dp_size
            first_metrics = first_metrics or metrics
        rank_grads.append([None if p.grad is None else p.grad.detach().clone() for p in params])
    for i, p in enumerate(params):
        gs = [g[i] for g in rank_grads if g[i] is not None]
        p.grad = sum(gs) / dp_size if gs else None
    return total, first_metrics or {}


def grad_vector(params) -> torch.Tensor:
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])


def rel_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    den = max(float(a.norm()), float(b.norm()), 1e-300)
    return float((a - b).norm()) / den


def logsumexp_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax(logits) per row without forming p * log p twice: H = logsumexp(z) - sum softmax(z) z.
    (Reading aid for the optional logits-memory stage; not a TODO.)"""
    lse = torch.logsumexp(logits, dim=-1)
    return lse - (torch.softmax(logits, dim=-1) * logits).sum(-1)


__all__ = ["AGG_MODES", "build_batch", "response_logprobs", "agg_loss", "ppo_policy_loss", "kl_estimate",
           "rollout_correction", "grpo_advantage", "minibatch_gradient", "grad_vector", "rel_diff", "math", "F"]
