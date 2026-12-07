"""Day 18 - YOUR token-level PPO loss with response_mask. Fill in the TODOs in order (GUIDE Block 2). Keep the names and
signatures: check_ppo.py, ratio_exp.py and the verl-trace parity check call them, and Day 19 reuses them.

  Stage 1  TODO 1 build_batch, TODO 2 response_logprobs   -> python check_ppo.py --impl mine --tests batch,logprob
  Stage 2  TODO 3 agg_loss, TODO 4 ppo_policy_loss         -> python check_ppo.py --impl mine --tests agg,loss
  Stage 3  TODO 5 kl_estimate, TODO 7 grpo_advantage       -> python check_ppo.py --impl mine --tests kl,grpo
  Stage 4  TODO 6 rollout_correction                       -> python check_ppo.py --impl mine --tests is
  Stage 5  TODO 8 minibatch_gradient                       -> python check_ppo.py --impl mine --tests padding,split
           everything + parity with the reference          -> python check_ppo.py --impl mine
(run from experiments/day18_ppo_loss on the server with /workspace/venv-verl/bin/python; CPU only, about 20 s.)

While a function still raises NotImplementedError, check_ppo.py prints INCOMPLETE and exits 3. The reference is
ppo_ref.py: read it after your version runs. Shapes: B rows, P padded prompt width, R padded response width. Every
[B, R] tensor is aligned with the RESPONSE tokens; masks are long/float 0-1 tensors.
"""

from __future__ import annotations

import torch  # noqa: F401


# ---------------------------------------------------------------------------------------------- TODO 1 (20 min)
def build_batch(
    samples, pad_id, prompt_pad_to=None, response_pad_to=None, overlong="keep"
):
    """TODO(1): left-pad prompts, right-pad responses (GUIDE §1, P1-P2).

    samples[i] = {"prompt": [ids], "response": [ids], "train": optional [0/1 per response token], "finish":
    "stop" | "length"}. P = prompt_pad_to or the longest prompt; R = response_pad_to or the longest response.
    Return a dict with
      input_ids       [B, P+R] long   prompt right-aligned in [0, P), response left-aligned in [P, P+R), pad_id elsewhere
      attention_mask  [B, P+R] long   1 on real tokens
      position_ids    [B, P+R] long   cumsum(attention_mask) - 1, clamped at 0
      response_mask   [B, R]   long   1 on response tokens that are TRAINED: real (not padding) and train flag 1
                                      (EOS included). overlong == "mask": a response with finish "length" gets all 0.
      responses       [B, R]          input_ids[:, P:]
      prompt_len P, response_len R    ints
    Question for yourself: why left-pad the prompt and right-pad the response, and not pad both on the right?
    """
    P = prompt_pad_to
    R = response_pad_to
    if P is None:
        P = max(len(sample["prompt"]) for sample in samples)
    if R is None:
        R = max(len(sample["response"]) for sample in samples)

    input_ids = torch.full((len(samples), P + R), pad_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    response_mask = torch.zeros((len(samples), R), dtype=torch.long)

    for i, sample in enumerate(samples):
        prompt = sample["prompt"]
        response = sample["response"]
        response_len = len(response)
        if len(prompt) > P or response_len > R:
            raise ValueError("Padding width is shorter than the prompt or response")

        start = P - len(prompt)
        end = P + response_len
        input_ids[i, start:P] = torch.as_tensor(prompt, dtype=torch.long)
        input_ids[i, P:end] = torch.as_tensor(response, dtype=torch.long)
        attention_mask[i, start:end] = 1

        if overlong == "mask" and sample.get("finish") == "length":
            continue
        train = sample.get("train", [1] * response_len)
        response_mask[i, :response_len] = torch.as_tensor(train, dtype=torch.long)

    position_ids = (attention_mask.cumsum(dim=1) - 1).clamp_min(0)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "response_mask": response_mask,
        "responses": input_ids[:, P:],
        "prompt_len": P,
        "response_len": R,
    }


# ---------------------------------------------------------------------------------------------- TODO 2 (15 min)
def response_logprobs(logits, input_ids, prompt_len, temperature=1.0):
    """TODO(2): log pi(a_j | s_j) of every response token, [B, R] (GUIDE §1, P3).

    logits [B, P+R, V] from the model on the whole batch row. The logit at position t predicts token t+1. Divide by the
    rollout's temperature, log-softmax in float32, gather the response ids. One slice and one gather: no Python loop.
    """
    target_ids = input_ids[:, prompt_len:]  # [B, R]
    prediction_logits = logits[:, prompt_len - 1 : -1, :]  # [B, R, V], V is vocab size
    log_probs = torch.log_softmax(
        prediction_logits.float() / temperature, dim=-1
    )  # [B, R, V]
    index = target_ids.unsqueeze(-1)  # [B, R] → [B, R, 1]
    selected = log_probs.gather(dim=-1, index=index)
    return selected.squeeze(-1)  # [B, R, 1] → [B, R]


# ---------------------------------------------------------------------------------------------- TODO 3 (20 min)
def agg_loss(
    loss_mat, mask, mode, global_tokens=None, global_seqs=None, horizon=None, dp_size=1
):
    """TODO(3): reduce a [b, R] per-token loss to a scalar (GUIDE §2, P4-P6).

    modes: "token-mean"                sum(loss*mask) / N_tokens
           "seq-mean-token-sum"        sum over sequences of their token sums / N_seqs
           "seq-mean-token-mean"       sum over sequences of their token means / N_seqs
           "seq-mean-token-sum-norm"   seq-mean-token-sum / horizon          (Dr. GRPO; horizon is a constant)
    N_tokens / N_seqs are global_tokens / global_seqs when given (the WHOLE mini-batch), else this call's own counts.
    A sequence with no trained token does not count in N_seqs. Multiply the result by dp_size (DDP averages grads).
    """
    if mode == "token-mean":
        numerator = (loss_mat * mask).sum()
        denominator = mask.sum() if global_tokens is None else global_tokens
        return (numerator / denominator) * dp_size
    seq_sum = (loss_mat * mask).sum(dim=-1)
    seq_len = mask.sum(dim=-1)
    valid_seqs = seq_len > 0
    if mode == "seq-mean-token-sum":
        return (
            seq_sum[valid_seqs].sum()
            / (valid_seqs.sum() if global_seqs is None else global_seqs)
            * dp_size
        )
    elif mode == "seq-mean-token-mean":
        seq_mean = seq_sum[valid_seqs] / seq_len[valid_seqs]
        return (
            seq_mean.sum()
            / (valid_seqs.sum() if global_seqs is None else global_seqs)
            * dp_size
        )
    elif mode == "seq-mean-token-sum-norm":
        if horizon is None:
            raise ValueError("horizon must be provided for seq-mean-token-sum-norm")
        return (
            seq_sum[valid_seqs].sum()
            / (valid_seqs.sum() if global_seqs is None else global_seqs)
            / horizon
            * dp_size
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")


# ---------------------------------------------------------------------------------------------- TODO 4 (20 min)
def ppo_policy_loss(
    logp,
    old_logp,
    adv,
    mask,
    clip_low=0.2,
    clip_high=None,
    clip_c=3.0,
    is_weights=None,
    agg=None,
):
    """TODO(4): token-level clipped PPO surrogate (GUIDE §4, P8). Returns (loss, metrics).

    r = exp(clamp(logp - old_logp, -20, 20)); pg1 = -A r; pg2 = -A clip(r, 1-clip_low, 1+clip_high) (clip_high None ->
    clip_low); pg = max(pg1, pg2); if clip_c is not None: where A < 0, pg = min(pg, -A clip_c) (dual clip);
    if is_weights is not None: pg = pg * is_weights.detach(); loss = agg_loss(pg, mask, **(agg or {"mode":
    "token-mean"})).
    metrics (floats, over trained tokens): "clipfrac" = mean(pg2 > pg1), "clipfrac_lower" = mean(dual clip active,
    i.e. pg > -A clip_c and A < 0), "ppo_kl" = mean(old_logp - logp), "ratio_max_dev" = max |r - 1|.
    """
    if clip_high is None:
        clip_high = clip_low

    log_ratio = (logp - old_logp).clamp(-20, 20)
    ratio = log_ratio.exp()

    loss_raw = -adv * ratio
    loss_clipped = -adv * ratio.clamp(1 - clip_low, 1 + clip_high)
    pg = torch.max(loss_raw, loss_clipped)
    clip_active = loss_clipped > loss_raw
    dual_active = torch.zeros_like(clip_active)

    if clip_c is not None:
        cap = -adv * clip_c
        dual_active = (adv < 0) & (pg > cap)
        pg = torch.where(adv < 0, torch.minimum(pg, cap), pg)

    if is_weights is not None:
        pg = pg * is_weights.detach()

    loss = agg_loss(pg, mask, **(agg or {"mode": "token-mean"}))
    with torch.no_grad():
        valid = mask.bool()
        count = valid.sum().clamp_min(1)

        clipfrac = (clip_active & valid).sum() / count
        clipfrac_lower = (dual_active & valid).sum() / count
        ppo_kl = ((old_logp - logp) * valid).sum() / count

        deviation = (ratio - 1).abs().masked_fill(~valid, 0)
        metrics = {
            "clipfrac": clipfrac.item(),
            "clipfrac_lower": clipfrac_lower.item(),
            "ppo_kl": ppo_kl.item(),
            "ratio_max_dev": deviation.max().item() if deviation.numel() else 0.0,
        }

    return loss, metrics


# ---------------------------------------------------------------------------------------------- TODO 5 (10 min)
def kl_estimate(logp, ref_logp, kind):
    """TODO(5): per-token estimate of KL(pi || pi_ref) from tokens sampled from pi (GUIDE §5, P9).

    x = ref_logp - logp.  k1 = -x;  k2 = x^2 / 2;  k3 = exp(x) - x - 1 with x clamped to [-20, 20] and the result to
    [-10, 10]. Which of the three is an unbiased estimate of the KL VALUE, and which has the right GRADIENT?
    """
    x = ref_logp - logp

    if kind == "k1":
        return -x

    if kind == "k2":
        return 0.5 * x**2

    if kind == "k3":
        x = x.clamp(-20, 20)
        estimate = torch.exp(x) - x - 1
        return estimate.clamp(-10, 10)

    raise ValueError(f"Unknown KL estimator: {kind}")


# ---------------------------------------------------------------------------------------------- TODO 6 (15 min)
def rollout_correction(old_logp, behavior_logp, mask, cap=2.0, mode="truncate"):
    """TODO(6): the rollout-correction weight w = pi_old / mu, detached and fixed for the batch (GUIDE §6, P10-P12).

    log w = clamp(old_logp - behavior_logp, -20, 20), detached.
      "truncate": w = min(w, cap)                         (TIS)
      "mask":     w = 0 where w > cap or w < 1/cap        (MIS: drop the token from the loss)
    Return (w * mask, metrics) with metrics over trained tokens, from the UNtruncated w: "w_mean", "w_min", "w_max",
    "frac_hit" (fraction truncated or masked), "mean_abs_log_w".
    """
    log_w = (old_logp - behavior_logp).clamp(-20, 20).detach()
    w = log_w.exp()

    if mode == "truncate":
        hit = w > cap
        w_out = w.clamp_max(cap)
    elif mode == "mask":
        hit = (w > cap) | (w < 1 / cap)
        w_out = w.masked_fill(hit, 0)
    else:
        raise ValueError(f"Unknown rollout correction mode: {mode}")

    w_out = w_out * mask
    valid = mask.bool()
    count = valid.sum().clamp_min(1)
    valid_w = w[valid]

    metrics = {
        "w_mean": (valid_w.sum() / count).item(),
        "w_min": valid_w.min().item() if valid_w.numel() else 1.0,
        "w_max": valid_w.max().item() if valid_w.numel() else 1.0,
        "frac_hit": (hit[valid].sum() / count).item(),
        "mean_abs_log_w": (log_w[valid].abs().sum() / count).item(),
    }
    return w_out, metrics


# ---------------------------------------------------------------------------------------------- TODO 7 (10 min)
def grpo_advantage(scores, group_ids, mask, eps=1e-6, norm_by_std=True):
    """TODO(7): GRPO advantage from one scalar reward per response (GUIDE §3, P7).

    Group the rows by group_ids (same prompt). A_i = (s_i - mean_g) / (std_g + eps) with the UNBIASED std (torch.std);
    without norm_by_std: A_i = s_i - mean_g. A group of size 1: mean 0, std 1. Return A_i broadcast over the trained
    tokens: [B, R] = A[:, None] * mask (as mask's float dtype, or float32 if mask is long).
    """
    rows_by_group = {}
    for row, group_id in enumerate(group_ids):
        rows_by_group.setdefault(group_id, []).append(row)
    scores = scores.to(torch.float64)
    advantages = torch.zeros_like(scores)
    for rows in rows_by_group.values():
        group_scores = scores[rows]

        if len(rows) == 1:
            mean, std = 0.0, 1.0
        else:
            mean = group_scores.mean()
            std = group_scores.std(correction=1)

        centered = group_scores - mean
        if norm_by_std:
            centered = centered / (std + eps)
        advantages[rows] = centered
    output_dtype = mask.dtype if mask.is_floating_point() else torch.float32
    return advantages.to(output_dtype).unsqueeze(-1) * mask


# ---------------------------------------------------------------------------------------------- TODO 8 (20 min)
def minibatch_gradient(
    forward_logp,
    batch,
    old_logp,
    adv,
    params,
    micro_rows,
    dp_size=1,
    is_weights=None,
    loss_cfg=None,
    ref_logp=None,
    kl_coef=0.0,
    kl_kind="k3",
):
    """TODO(8): the gradient of one PPO mini-batch, from micro-batches on dp_size simulated ranks (GUIDE §2, P5-P6).

    forward_logp(rows) -> [len(rows), R] log-probs WITH grad. micro_rows: list of row lists, or an int size.
    loss_cfg: {"mode": agg mode, "horizon": for Dr. GRPO, plus ppo_policy_loss kwargs such as clip_low}.
    1. From the WHOLE mini-batch: global_tokens = mask.sum(), global_seqs = rows with any trained token.
    2. Rank k takes micro-batches k, k+dp_size, ...: set every p.grad = None, then for each micro-batch: loss =
       ppo_policy_loss(logp, old_logp[rows], adv[rows], mask[rows], is_weights=w[rows], agg={mode, global_tokens,
       global_seqs, horizon, dp_size}, **rest of loss_cfg) (+ kl_coef * agg_loss(kl_estimate(logp, ref_logp[rows],
       kl_kind), ...) when ref_logp is given); loss.backward().
    3. p.grad = mean over ranks of the rank's accumulated gradient (the all-reduce).
    Return (sum of loss.item() / dp_size over all micro-batches, metrics of the first micro-batch).
    """
    mask = batch["response_mask"]  # [B, R]
    global_tokens = mask.sum().item()
    global_seqs = mask.sum(dim=-1).gt(0).sum().item()
    batch_size = mask.shape[0]
    #  if micro_rows is the maximum rows per micro-batch, convert it to a list of row serial numbers
    if isinstance(micro_rows, int):
        micro_size = micro_rows
        micro_rows = [
            list(range(start, min(start + micro_size, batch_size)))
            for start in range(0, batch_size, micro_size)
        ]
    cfg = dict(loss_cfg or {})
    agg = {
        "mode": cfg.pop("mode", "token-mean"),
        "horizon": cfg.pop("horizon", None),
        "global_tokens": global_tokens,
        "global_seqs": global_seqs,
        "dp_size": dp_size,
    }
    total_loss = 0.0
    first_metrics = None
    rank_grads = []
    for rank in range(dp_size):
        for param in params:
            param.grad = None

        for rows in micro_rows[rank::dp_size]:
            logp = forward_logp(rows)
            weights = None if is_weights is None else is_weights[rows]
            loss, metrics = ppo_policy_loss(
                logp,
                old_logp[rows],
                adv[rows],
                mask[rows],
                is_weights=weights,
                agg=agg,
                **cfg,
            )
            if ref_logp is not None and kl_coef != 0:
                kl_per_token = kl_estimate(logp, ref_logp[rows], kl_kind)
                kl_loss = agg_loss(kl_per_token, mask[rows], **agg)
                loss = loss + kl_coef * kl_loss

            loss.backward()
            total_loss += loss.item() / dp_size

            if first_metrics is None:
                first_metrics = metrics
        rank_grads.append(
            [None if p.grad is None else p.grad.detach().clone() for p in params]
        )
    for i, param in enumerate(params):
        grads = [per_rank[i] for per_rank in rank_grads if per_rank[i] is not None]
        param.grad = sum(grads) / dp_size if grads else None

    return total_loss, first_metrics or {}
