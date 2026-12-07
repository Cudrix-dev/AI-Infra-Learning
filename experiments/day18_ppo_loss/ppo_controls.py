"""Day 18 - planted bugs. Each control is the reference with ONE piece replaced, plus the exact set of checks in
check_ppo.py that must FAIL for it (and no other). `python check_ppo.py --controls all` runs them; a control is
DETECTED when its failed checks equal EXPECTED[name]. Predict each set before you read it (GUIDE Block 2, Stage 6).

A replaced function is seen by the WHOLE pipeline, as it would be if the bug sat in one file: while any control
function runs, ppo_ref's module globals point at the replacement, so ppo_ref.minibatch_gradient calls the buggy
agg_loss, ppo_ref.ppo_policy_loss calls it too, and so on. The replacements call the ORIGINAL reference pieces
(_ORIG), never the routed names, so they cannot recurse into themselves.

Two controls are not in a TODO function but in the pipeline around them, and are switched by attributes the checks
read: `engine_logprobs` ("processed" or "raw": what the simulated engine reports as mu) and `old_from` ("trainer" or
"behavior": where pi_old comes from). ratio_exp.py applies the same two on the GPU with real vLLM log-probs.
"""

from __future__ import annotations

import functools
from types import SimpleNamespace

import torch

import ppo_ref as ref
from ppo_common import FUNCS

_ORIG = {f: getattr(ref, f) for f in FUNCS}


def _mask_off_by_one(samples, pad_id, prompt_pad_to=None, response_pad_to=None, overlong="keep"):
    """response_mask taken one position late (as if from attention_mask[:, P+1:]): the first sampled token is never
    trained and the token after EOS (padding) is."""
    b = _ORIG["build_batch"](samples, pad_id, prompt_pad_to, response_pad_to, overlong)
    m = b["response_mask"]
    b["response_mask"] = torch.cat([torch.zeros_like(m[:, :1]), m[:, :-1]], dim=1)
    return b


def _missing_shift(logits, input_ids, prompt_len, temperature=1.0):
    """The logit at position P + j used for token P + j: it predicts the NEXT token, so every score is wrong."""
    R = input_ids.shape[1] - prompt_len
    z = logits[:, prompt_len:prompt_len + R].float() / temperature
    return torch.log_softmax(z, -1).gather(-1, input_ids[:, prompt_len:].unsqueeze(-1)).squeeze(-1)


def _no_temperature(logits, input_ids, prompt_len, temperature=1.0):
    """The trainer scores at temperature 1 although the rollout sampled at T: pi_old is not the sampling policy."""
    return _ORIG["response_logprobs"](logits, input_ids, prompt_len, 1.0)


def _pad_dependent_norm(loss_mat, mask, mode, global_tokens=None, global_seqs=None, horizon=None, dp_size=1):
    """Normalizers taken from the PADDED shape: token-mean divides by every position (mean of the [b, R] tensor),
    Dr. GRPO's horizon is the padded width R (verl's own default when loss_scale_factor is None, GUIDE Stop 3)."""
    m = mask.to(loss_mat.dtype)
    if mode == "token-mean":
        return (loss_mat * m).sum() / m.numel() * dp_size
    if mode == "seq-mean-token-sum-norm":
        return _ORIG["agg_loss"](loss_mat, mask, mode, global_tokens, global_seqs, mask.shape[-1], dp_size)
    return _ORIG["agg_loss"](loss_mat, mask, mode, global_tokens, global_seqs, horizon, dp_size)


def _kl_wrong_sign(logp, ref_logp, kind):
    """k3 with x = logp - ref_logp instead of ref_logp - logp: still >= 0, still looks like a KL, estimates the wrong
    quantity."""
    if kind == "k3":
        x = torch.clamp(logp - ref_logp, -20.0, 20.0)
        return torch.clamp(torch.exp(x) - x - 1, -10.0, 10.0)
    return _ORIG["kl_estimate"](logp, ref_logp, kind)


def _micro_mean_of_means(forward_logp, batch, old_logp, adv, params, micro_rows, dp_size=1, is_weights=None,
                         loss_cfg=None, ref_logp=None, kl_coef=0.0, kl_kind="k3"):
    """The classic gradient-accumulation bug: every micro-batch normalizes by ITS OWN token / sequence count and the
    micro losses are divided by the number of micro-batches (a mean of micro-batch means)."""
    cfg = dict(loss_cfg or {})
    mode, horizon = cfg.pop("mode", "token-mean"), cfg.pop("horizon", None)
    mask = batch["response_mask"]
    B = mask.shape[0]
    if isinstance(micro_rows, int):
        micro_rows = [list(range(i, min(i + micro_rows, B))) for i in range(0, B, micro_rows)]
    k_per_rank = [len(micro_rows[k::dp_size]) for k in range(dp_size)]
    rank_grads, total, first = [], 0.0, None
    for k in range(dp_size):
        for p in params:
            p.grad = None
        for rows in micro_rows[k::dp_size]:
            agg = {"mode": mode, "horizon": horizon}
            w = None if is_weights is None else is_weights[rows]
            loss, met = _ORIG["ppo_policy_loss"](forward_logp(rows), old_logp[rows], adv[rows], mask[rows],
                                                 is_weights=w, agg=agg, **cfg)
            loss = loss / k_per_rank[k]
            loss.backward()
            total += loss.item() / dp_size
            first = first or met
        rank_grads.append([None if p.grad is None else p.grad.detach().clone() for p in params])
    for i, p in enumerate(params):
        gs = [g[i] for g in rank_grads if g[i] is not None]
        p.grad = sum(gs) / dp_size if gs else None
    return total, first or {}


CONTROLS = {
    "mask_off_by_one": {"build_batch": _mask_off_by_one},
    "missing_shift": {"response_logprobs": _missing_shift},
    "no_temperature": {"response_logprobs": _no_temperature},
    "pad_dependent_norm": {"agg_loss": _pad_dependent_norm},
    "micro_mean_of_means": {"minibatch_gradient": _micro_mean_of_means},
    "kl_wrong_sign": {"kl_estimate": _kl_wrong_sign},
    "raw_behavior_logprob": {"engine_logprobs": "raw"},
    "mu_as_old": {"old_from": "behavior"},
}

# The checks each control must fail - exactly these, no others. Why each set is what it is: GUIDE Block 2, Stage 6.
EXPECTED = {
    # the batch checks see the mask directly; the trainer-vs-mu check sees a padding slot (mu = 0 there) in the mask;
    # the two token-COUNT normalizers see one more or one fewer token when the padded width changes. The sum modes do
    # not: in the padding check the extra slot carries advantage 0 (advantages are stored per real token).
    "mask_off_by_one": {"batch.hand", "batch.pad_to", "batch.overlong_mask", "is.behavior_matches_trainer",
                        "padding.token-mean", "padding.seq-mean-token-mean"},
    # wrong scores everywhere, but pi_old is computed with the SAME wrong function, so r = 1 still holds at the start
    # and padding / splitting still agree: only the hand values and the engine's mu disagree.
    "missing_shift": {"logprob.hand", "logprob.teacher_forcing", "is.behavior_matches_trainer"},
    "no_temperature": {"logprob.hand", "logprob.teacher_forcing", "is.behavior_matches_trainer"},
    # agg.hand and agg.length_bias compare exact normalized values; padding and split see the shape-dependent count.
    "pad_dependent_norm": {"agg.hand", "agg.length_bias", "padding.token-mean", "padding.seq-mean-token-sum-norm", "split.micro",
                           "split.dp"},
    "micro_mean_of_means": {"split.micro", "split.dp"},
    "kl_wrong_sign": {"kl.hand", "kl.known_answer"},
    "raw_behavior_logprob": {"is.behavior_matches_trainer"},
    "mu_as_old": {"is.first_minibatch_ratio"},
}


def _routed(fn, repl: dict):
    """fn with ppo_ref's globals pointing at the replacements while it runs."""
    if not repl:
        return fn

    @functools.wraps(fn)
    def call(*args, **kwargs):
        saved = {n: getattr(ref, n) for n in repl}
        for n, f in repl.items():
            setattr(ref, n, f)
        try:
            return fn(*args, **kwargs)
        finally:
            for n, f in saved.items():
                setattr(ref, n, f)
    return call


def make(name: str) -> SimpleNamespace:
    if name not in CONTROLS:
        raise KeyError(f"unknown control {name!r}; known: {', '.join(CONTROLS)}")
    spec = CONTROLS[name]
    repl = {k: v for k, v in spec.items() if k in FUNCS}
    ns = {f: _routed(repl.get(f, _ORIG[f]), repl) for f in FUNCS}
    ns.update({"engine_logprobs": "processed", "old_from": "trainer"})
    ns.update({k: v for k, v in spec.items() if k not in FUNCS})
    return SimpleNamespace(name=name, **ns)
