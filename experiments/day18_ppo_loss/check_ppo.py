"""Day 18 - CPU checks of the token-level PPO loss (GUIDE Block 2). Run on the server, from this directory or the
project root, with venv-verl's Python (torch + transformers; no GPU needed, about 6 s; the controls about 20 s):

    $XPY experiments/day18_ppo_loss/check_ppo.py --impl mine [--tests batch,logprob,...]
    $XPY experiments/day18_ppo_loss/check_ppo.py --controls all
(XPY=/workspace/venv-verl/bin/python)

Groups: batch, logprob, agg, loss, kl, grpo, is, padding, split, parity (parity only for --impl mine).
Exit codes: 0 every check passed; 1 a check failed (or a control was not detected); 3 my_ppo.py still has TODOs.
Every check is hand-worked or has an exact (float64) answer; the tolerances are float64 round-off, so a "small"
difference is a real difference. split also prints the negative-control matrix: which aggregation modes and which
micro-batch / DP splits DO change the gradient when the normalizer is local (GUIDE §2, P5-P6).
"""

from __future__ import annotations

import argparse
import math
import sys

import torch

import ppo_common as C
import ppo_ref as REF

GROUPS = ("batch", "logprob", "agg", "loss", "kl", "grpo", "is", "padding", "split", "parity")
TOL = 1e-10  # float64: anything above this is a different computation, not round-off


def T(x, dtype=torch.float64):
    return torch.tensor(x, dtype=dtype)


# ---------------------------------------------------------------------------------------------- batch (TODO 1)
HAND = [
    {"prompt": [1, 5, 6], "response": [11, 12, 2], "finish": "stop"},                               # EOS
    {"prompt": [1, 8], "response": [13, 14, 15, 16], "finish": "length"},                           # truncated
    {"prompt": [1], "response": [11, 60, 61, 12, 2], "train": [1, 0, 0, 1, 1], "finish": "stop"},   # tool tokens
]
HAND_IDS = [[1, 5, 6, 11, 12, 2, 0, 0], [0, 1, 8, 13, 14, 15, 16, 0], [0, 0, 1, 11, 60, 61, 12, 2]]
HAND_ATT = [[1, 1, 1, 1, 1, 1, 0, 0], [0, 1, 1, 1, 1, 1, 1, 0], [0, 0, 1, 1, 1, 1, 1, 1]]
HAND_POS = [[0, 1, 2, 3, 4, 5, 5, 5], [0, 0, 1, 2, 3, 4, 5, 5], [0, 0, 0, 1, 2, 3, 4, 5]]
HAND_RM = [[1, 1, 1, 0, 0], [1, 1, 1, 1, 0], [1, 0, 0, 1, 1]]


def group_batch(ck, impl):
    def hand():
        b = C.call_or_incomplete(impl.build_batch, HAND, C.PAD)
        got = {k: b[k].tolist() for k in ("input_ids", "attention_mask", "position_ids", "response_mask")}
        want = {"input_ids": HAND_IDS, "attention_mask": HAND_ATT, "position_ids": HAND_POS, "response_mask": HAND_RM}
        bad = [k for k in want if got[k] != want[k]]
        ok = not bad and b["prompt_len"] == 3 and b["response_len"] == 5
        return ok, "P=3 R=5, ids/attention/positions/response_mask as hand-worked" if ok else \
            f"differs in {bad}: " + "; ".join(f"{k}={got[k]}" for k in bad)[:300]

    def pad_to():
        a = C.call_or_incomplete(impl.build_batch, HAND, C.PAD)
        b = C.call_or_incomplete(impl.build_batch, HAND, C.PAD, prompt_pad_to=5, response_pad_to=8)
        ok = b["input_ids"].shape == (3, 13) and b["response_mask"].shape == (3, 8)
        # the real tokens keep their ids and positions; masks just grow by zeros
        ok &= torch.equal(b["input_ids"][:, 2:5], a["input_ids"][:, 0:3]) and \
            torch.equal(b["position_ids"][:, 2:10], a["position_ids"][:, 0:8])
        ok &= torch.equal(b["response_mask"][:, :5], a["response_mask"]) and int(b["response_mask"][:, 5:].sum()) == 0
        ok &= b["response_mask"].sum().item() == 10
        return ok, f"P 3->5, R 5->8: same real tokens, same positions, {int(b['response_mask'].sum())} trained tokens"

    def overlong():
        b = C.call_or_incomplete(impl.build_batch, HAND, C.PAD, overlong="mask")
        ok = b["response_mask"].tolist() == [HAND_RM[0], [0, 0, 0, 0, 0], HAND_RM[2]]
        return ok, f"truncated row masked: {b['response_mask'][1].tolist()}"

    ck.run("batch.hand", hand)
    ck.run("batch.pad_to", pad_to)
    ck.run("batch.overlong_mask", overlong)


# ---------------------------------------------------------------------------------------------- logprob (TODO 2)
def group_logprob(ck, impl):
    def hand():
        g = torch.Generator().manual_seed(1)
        B, P, R, V, temp = 2, 3, 4, 7, 0.7
        logits = torch.randn(B, P + R, V, generator=g, dtype=torch.float64) * 3
        ids = torch.randint(0, V, (B, P + R), generator=g)
        got = C.call_or_incomplete(impl.response_logprobs, logits, ids, P, temp)
        want = torch.empty(B, R, dtype=torch.float32)
        for b in range(B):
            for j in range(R):  # response token j sits at P + j and is predicted by the logits at P + j - 1
                want[b, j] = torch.log_softmax(logits[b, P + j - 1].float() / temp, -1)[ids[b, P + j]]
        err = float((got.float() - want).abs().max())
        return got.shape == (B, R) and err < 1e-6, f"max |diff| vs a per-token loop {err:.2e} (T = 0.7, float32)"

    def teacher_forcing():
        model = C.tiny_model(seed=3)
        samples = C.make_samples(n=8, seed=4)
        temp = 0.7
        b = C.call_or_incomplete(impl.build_batch, samples, C.PAD, prompt_pad_to=11, response_pad_to=17)
        with torch.no_grad():
            lp = C.call_or_incomplete(impl.response_logprobs, C.model_logits(model, b), b["input_ids"],
                                      b["prompt_len"], temp)
            worst = 0.0
            for i, s in enumerate(samples):  # each sequence ALONE, no padding at all, scored token by token
                seq = torch.tensor([s["prompt"] + s["response"]])
                z = model(input_ids=seq, use_cache=False).logits[0].double()
                p = len(s["prompt"])
                for j, tok in enumerate(s["response"]):
                    ref = torch.log_softmax(z[p + j - 1] / temp, -1)[tok]
                    worst = max(worst, abs(float(lp[i, j]) - float(ref)))
        return worst < 1e-5, f"padded batch vs each sequence alone: max |dlogp| {worst:.2e} over 8 rows (float32 " \
                             f"log-softmax of float64 logits)"

    ck.run("logprob.hand", hand)
    ck.run("logprob.teacher_forcing", teacher_forcing)


# ---------------------------------------------------------------------------------------------- agg (TODO 3)
LM = T([[1.0, 2.0, 3.0, 0.0], [4.0, 0.0, 0.0, 0.0]])
MK = T([[1, 1, 1, 0], [1, 0, 0, 0]])
AGG_WANT = {"token-mean": 10 / 4, "seq-mean-token-sum": 10 / 2, "seq-mean-token-mean": (6 / 3 + 4 / 1) / 2,
            "seq-mean-token-sum-norm": 10 / 2 / 8}


def group_agg(ck, impl):
    def hand():
        got = {m: float(C.call_or_incomplete(impl.agg_loss, LM, MK, m, horizon=8)) for m in AGG_WANT}
        bad = {m: (got[m], AGG_WANT[m]) for m in AGG_WANT if abs(got[m] - AGG_WANT[m]) > TOL}
        g2 = float(C.call_or_incomplete(impl.agg_loss, LM, MK, "token-mean", global_tokens=8, dp_size=2))
        ok = not bad and abs(g2 - 10 / 8 * 2) < TOL
        return ok, "token-mean 2.5, seq-sum 5, seq-mean 3, Dr.GRPO(H=8) 0.625; global N=8 x dp 2 -> 2.5" if ok else \
            f"got {got}, global/dp {g2}"

    def length_bias():
        # d loss / d loss_mat[i, t]: the weight each trained token gets; row 0 has 3 tokens, row 1 has 1
        want = {"token-mean": [1 / 4, 1 / 4], "seq-mean-token-sum": [1 / 2, 1 / 2],
                "seq-mean-token-mean": [1 / 6, 1 / 2], "seq-mean-token-sum-norm": [1 / 16, 1 / 16]}
        lines, ok = [], True
        for m, (w_long, w_short) in want.items():
            lm = LM.clone().requires_grad_(True)
            C.call_or_incomplete(impl.agg_loss, lm, MK, m, horizon=8).backward()
            g = lm.grad
            ok &= abs(float(g[0, 0]) - w_long) < TOL and abs(float(g[1, 0]) - w_short) < TOL and float(g[0, 3]) == 0
            lines.append(f"{m} {float(g[0, 0]):.4g}/{float(g[1, 0]):.4g}")
        return ok, "per-token weight, long row / short row: " + ", ".join(lines)

    ck.run("agg.hand", hand)
    ck.run("agg.length_bias", length_bias)


# ---------------------------------------------------------------------------------------------- loss (TODO 4)
def group_loss(ck, impl):
    # five tokens: r = 1.3, 0.7, 1.1, 1.0, 4.0 with A = +1, -1, -1, +2, -1
    r = T([[1.3, 0.7, 1.1, 1.0, 4.0]])
    A = T([[1.0, -1.0, -1.0, 2.0, -1.0]])
    m = T([[1, 1, 1, 1, 1]])
    old = T([[-1.0, -1.2, -0.5, -2.0, -3.0]])
    logp = old + torch.log(r)

    def hand():
        # eps 0.2, dual c 3:  -1.2 (clipped high), 0.8 (clipped low), 1.1, -2, min(4, 3) = 3 (dual)
        loss, met = C.call_or_incomplete(impl.ppo_policy_loss, logp, old, A, m, 0.2, None, 3.0)
        want = (-1.2 + 0.8 + 1.1 - 2.0 + 3.0) / 5
        # clip-higher 0.28: token 0 -> -1.28 ; no dual clip: token 4 -> 4
        loss_h, _ = C.call_or_incomplete(impl.ppo_policy_loss, logp, old, A, m, 0.2, 0.28, None)
        want_h = (-1.28 + 0.8 + 1.1 - 2.0 + 4.0) / 5
        ok = abs(float(loss) - want) < TOL and abs(float(loss_h) - want_h) < TOL
        # clipfrac counts tokens 0 and 1 only: token 4 is dual-clipped (pg2 < pg1 there), which clipfrac_lower counts
        ok &= abs(met["clipfrac"] - 2 / 5) < TOL and abs(met["clipfrac_lower"] - 1 / 5) < TOL
        ok &= abs(met["ratio_max_dev"] - 3.0) < 1e-9
        ok &= abs(met["ppo_kl"] - float(-torch.log(r).mean())) < 1e-9
        return ok, f"loss {float(loss):.4f} (want {want:.4f}), clip-higher {float(loss_h):.4f} (want {want_h:.4f}), " \
                   f"clipfrac {met['clipfrac']:.2f}, lower {met['clipfrac_lower']:.2f}"

    def grad_zero_when_clipped():
        lp = logp.clone().requires_grad_(True)
        loss, _ = C.call_or_incomplete(impl.ppo_policy_loss, lp, old, A, m, 0.2, None, 3.0)
        loss.backward()
        g = lp.grad[0]
        # d/dlogp of -A r / 5 = -A r / 5 for unclipped tokens 2, 3; zero for the clipped 0, 1 and the dual-clipped 4
        want = [0.0, 0.0, 1.1 / 5, -2.0 / 5, 0.0]
        ok = all(abs(float(g[i]) - want[i]) < 1e-9 for i in range(5))
        return ok, f"dL/dlogp {[round(float(x), 4) for x in g]} (clipped tokens get 0)"

    def is_weights():
        w = T([[2.0, 1.0, 1.0, 0.5, 1.0]]).requires_grad_(True)
        loss_w, _ = C.call_or_incomplete(impl.ppo_policy_loss, logp, old, A, m, 0.2, None, 3.0, w)
        want = (2 * -1.2 + 0.8 + 1.1 + 0.5 * -2.0 + 3.0) / 5
        detached = not loss_w.requires_grad or torch.autograd.grad(loss_w, w, allow_unused=True)[0] is None
        return abs(float(loss_w) - want) < TOL and detached, \
            f"weighted loss {float(loss_w):.4f} (want {want:.4f}); no gradient flows into w: {detached}"

    ck.run("loss.hand", hand)
    ck.run("loss.grad_zero_when_clipped", grad_zero_when_clipped)
    ck.run("loss.is_weights", is_weights)


# ---------------------------------------------------------------------------------------------- kl (TODO 5)
def group_kl(ck, impl):
    def hand():
        lp, rf = T([math.log(0.5)]), T([math.log(0.25)])
        got = {k: float(C.call_or_incomplete(impl.kl_estimate, lp, rf, k)) for k in ("k1", "k2", "k3")}
        want = {"k1": math.log(2), "k2": 0.5 * math.log(2) ** 2, "k3": 0.5 + math.log(2) - 1}
        ok = all(abs(got[k] - want[k]) < TOL for k in want)
        return ok, f"pi(a) = 0.5, ref(a) = 0.25: k1 {got['k1']:.4f}, k2 {got['k2']:.4f}, k3 {got['k3']:.4f}"

    def known_answer():
        pi = T([0.40, 0.25, 0.15, 0.10, 0.06, 0.04])
        rf = T([0.20, 0.20, 0.20, 0.20, 0.10, 0.10])
        kl = float((pi * (pi / rf).log()).sum())
        g = torch.Generator().manual_seed(5)
        a = torch.multinomial(pi, 400_000, replacement=True, generator=g)
        lp, lr = pi.log()[a], rf.log()[a]
        est = {k: C.call_or_incomplete(impl.kl_estimate, lp, lr, k) for k in ("k1", "k2", "k3")}
        mean = {k: float(v.mean()) for k, v in est.items()}
        se = {k: float(v.std()) / math.sqrt(len(a)) for k, v in est.items()}
        ok = abs(mean["k1"] - kl) < 4 * se["k1"] and abs(mean["k3"] - kl) < 4 * se["k3"]
        ok &= abs(mean["k2"] - kl) > 4 * se["k2"]  # k2 is biased
        ok &= float(est["k3"].std()) < float(est["k1"].std()) and float(est["k3"].min()) >= 0
        return ok, f"exact KL {kl:.4f}; means k1 {mean['k1']:.4f} k2 {mean['k2']:.4f} k3 {mean['k3']:.4f}; " \
                   f"std k1 {float(est['k1'].std()):.3f} k3 {float(est['k3'].std()):.3f}"

    ck.run("kl.hand", hand)
    ck.run("kl.known_answer", known_answer)


# ---------------------------------------------------------------------------------------------- grpo (TODO 7)
def group_grpo(ck, impl):
    def hand():
        scores = T([1, 0, 0, 1, 1, 1, 1, 1, 1])
        groups = [0, 0, 0, 0, 1, 1, 1, 1, 2]
        mask = T([[1, 1, 0]] * 9)
        a = C.call_or_incomplete(impl.grpo_advantage, scores, groups, mask)
        d = C.call_or_incomplete(impl.grpo_advantage, scores, groups, mask, 1e-6, False)
        s = math.sqrt(1 / 3)  # unbiased std of [1, 0, 0, 1]
        want = [0.5 / (s + 1e-6), -0.5 / (s + 1e-6)] * 1
        ok = a.shape == (9, 3) and abs(float(a[0, 0]) - want[0]) < 1e-9 and abs(float(a[1, 1]) - want[1]) < 1e-9
        ok &= float(a[:, 2].abs().max()) == 0 and float(a[4:8].abs().max()) == 0
        ok &= abs(float(a[8, 0]) - 1 / (1 + 1e-6)) < 1e-9 and abs(float(d[0, 0]) - 0.5) < 1e-12
        return ok, f"[1,0,0,1] -> {float(a[0, 0]):+.4f}/{float(a[1, 0]):+.4f}; all-equal group -> 0; size-1 -> " \
                   f"{float(a[8, 0]):.4f}; Dr.GRPO +-{float(d[0, 0]):.2f}"

    ck.run("grpo.hand", hand)


# ---------------------------------------------------------------------------------------------- is (TODO 6)
def importance_known_answer(cap: float = 1.5, n: int = 64, reps: int = 4000, seed: int = 7):
    """E_pi[f] from samples of mu: plain IS, truncated IS (min(w, cap)) and masked IS, against exact answers."""
    pi = T([0.05, 0.10, 0.15, 0.20, 0.25, 0.25])
    mu = T([0.30, 0.25, 0.20, 0.10, 0.10, 0.05])
    f = T([1.0, 0.0, 2.0, -1.0, 3.0, 1.0])
    exact = float((pi * f).sum())
    w_all = pi / mu
    exact_tis = float((mu * torch.clamp(w_all, max=cap) * f).sum())
    keep = (w_all <= cap) & (w_all >= 1 / cap)
    exact_mis = float((mu * torch.where(keep, w_all, torch.zeros_like(w_all)) * f).sum())
    g = torch.Generator().manual_seed(seed)
    a = torch.multinomial(mu.expand(reps, -1), n, replacement=True, generator=g)
    w = w_all[a]
    plain = (w * f[a]).mean(1)
    tis = (torch.clamp(w, max=cap) * f[a]).mean(1)
    mis = (torch.where(keep[a], w, torch.zeros_like(w)) * f[a]).mean(1)
    return {"exact": exact, "exact_tis": exact_tis, "exact_mis": exact_mis, "plain": plain, "tis": tis, "mis": mis,
            "w_max": float(w_all.max()), "frac_trunc": float((mu * (w_all > cap)).sum()), "pi": pi, "mu": mu, "f": f}


def engine_rollout(model, engine_model, prompts, temp, max_new, mode, seed):
    """A toy 'engine': samples autoregressively from engine_model (a bf16-rounded copy: the trainer/engine mismatch)
    at temperature temp and reports, for each sampled token, mu = log softmax(z / T) ('processed') or log softmax(z)
    ('raw'). Returns samples in build_batch format plus the per-token behavior log-probs."""
    g = torch.Generator().manual_seed(seed)
    out, beh = [], []
    with torch.no_grad():
        for k, p in enumerate(prompts):
            seq, lps = list(p), []
            for _ in range(max_new):
                z = engine_model(input_ids=torch.tensor([seq]), use_cache=False).logits[0, -1].double()
                probs = torch.softmax(z / temp, -1)
                tok = int(torch.multinomial(probs, 1, generator=g))
                lps.append(float(torch.log_softmax(z / temp if mode == "processed" else z, -1)[tok]))
                seq.append(tok)
                if tok == C.EOS:
                    break
            out.append({"prompt": list(p), "response": seq[len(p):], "group": k // 4,
                        "finish": "stop" if seq[-1] == C.EOS else "length"})
            beh.append(lps)
    return out, beh


def pad_rows(rows, R, dtype=torch.float64):
    t = torch.zeros(len(rows), R, dtype=dtype)
    for i, r in enumerate(rows):
        t[i, :len(r)] = torch.tensor(r, dtype=dtype)
    return t


def group_is(ck, impl):
    def known_answer():
        k = importance_known_answer()
        se = float(k["plain"].std()) / math.sqrt(len(k["plain"]))
        ok = abs(float(k["plain"].mean()) - k["exact"]) < 4 * se                       # plain IS: unbiased
        se_t = float(k["tis"].std()) / math.sqrt(len(k["tis"]))
        ok &= abs(float(k["tis"].mean()) - k["exact_tis"]) < 4 * se_t                  # TIS: unbiased for ITS target
        ok &= abs(k["exact_tis"] - k["exact"]) > 10 * se_t                             # ... which is biased
        ok &= float(k["tis"].std()) < float(k["plain"].std())                          # ... with lower variance
        # the impl's rollout_correction must produce exactly min(w, cap) / the mask
        lw_pi, lw_mu = k["pi"].log().unsqueeze(0), k["mu"].log().unsqueeze(0)
        one = torch.ones_like(lw_pi)
        w_t, met = C.call_or_incomplete(impl.rollout_correction, lw_pi, lw_mu, one, 1.5, "truncate")
        w_m, _ = C.call_or_incomplete(impl.rollout_correction, lw_pi, lw_mu, one, 1.5, "mask")
        w_all = (k["pi"] / k["mu"]).unsqueeze(0)
        ok &= torch.allclose(w_t, torch.clamp(w_all, max=1.5), atol=1e-12)
        ok &= torch.allclose(w_m, torch.where((w_all <= 1.5) & (w_all >= 1 / 1.5), w_all, torch.zeros_like(w_all)),
                             atol=1e-12)
        ok &= abs(met["w_max"] - float(w_all.max())) < 1e-12 and abs(met["frac_hit"] - 3 / 6) < 1e-12  # w = 2, 2.5, 5 > 1.5
        return ok, f"E_pi f = {k['exact']:.4f}; plain IS {float(k['plain'].mean()):.4f} (std {float(k['plain'].std()):.3f}); " \
                   f"TIS C=1.5 {float(k['tis'].mean()):.4f} = its target {k['exact_tis']:.4f} (std {float(k['tis'].std()):.3f})"

    # The engine simulation shared by the next three checks.
    state = {}

    def setup():
        if state:
            return state
        model = C.tiny_model(seed=11)
        engine = C.tiny_model(seed=11)
        with torch.no_grad():  # the engine runs the same weights rounded to bf16: a small, real mismatch
            for p in engine.parameters():
                p.copy_(p.to(torch.bfloat16).to(p.dtype))
        temp = 0.7
        prompts = [s["prompt"] for s in C.make_samples(n=16, seed=12)]
        mode = getattr(impl, "engine_logprobs", "processed")
        samples, beh = engine_rollout(model, engine, prompts, temp, 12, mode, seed=13)
        b = C.call_or_incomplete(impl.build_batch, samples, C.PAD)
        mu = pad_rows(beh, b["response_len"])
        fwd = C.make_forward(model, b, impl, temp)
        with torch.no_grad():
            trainer_old = fwd(list(range(len(samples)))).double()
        old = mu if getattr(impl, "old_from", "trainer") == "behavior" else trainer_old
        w, met = C.call_or_incomplete(impl.rollout_correction, trainer_old, mu, b["response_mask"], 2.0, "truncate")
        scores = torch.tensor([float(len(s["response"]) % 3 == 0) for s in samples], dtype=torch.float64)
        adv = C.call_or_incomplete(impl.grpo_advantage, scores, [s["group"] for s in samples],
                                   b["response_mask"].double())
        state.update(model=model, b=b, mu=mu, old=old, trainer_old=trainer_old, w=w, met=met, adv=adv, fwd=fwd,
                     temp=temp, mode=mode, samples=samples)
        return state

    def behavior_matches_trainer():
        s = setup()
        m = s["b"]["response_mask"] > 0
        with torch.no_grad():  # the trainer's log-prob at temperature 1, for the 2 x 2 comparison
            lg = C.model_logits(s["model"], s["b"])
            at1 = REF.response_logprobs(lg, s["b"]["input_ids"], s["b"]["prompt_len"], 1.0).double()
            atT = REF.response_logprobs(lg, s["b"]["input_ids"], s["b"]["prompt_len"], s["temp"]).double()
        d_T = float((s["trainer_old"] - s["mu"])[m].abs().median())
        d_1 = float((at1 - s["mu"])[m].abs().median())
        ref_T = float((atT - s["mu"])[m].abs().median())
        ok = d_T < 0.02 and s["met"]["mean_abs_log_w"] < 0.02 and s["met"]["mean_abs_log_w"] > 0
        return ok, f"engine reports {s['mode']} log-probs; median |trainer(T) - mu| {d_T:.2e} " \
                   f"(reference trainer at T: {ref_T:.2e}, at T=1: {d_1:.2e}); mean |log w| {s['met']['mean_abs_log_w']:.2e}"

    def first_minibatch_ratio():
        s = setup()
        rows = list(range(8))
        logp = s["fwd"](rows)
        _, met = C.call_or_incomplete(impl.ppo_policy_loss, logp, s["old"][rows], s["adv"][rows],
                                      s["b"]["response_mask"][rows], is_weights=s["w"][rows])
        ok = met["ratio_max_dev"] == 0.0 and met["clipfrac"] == 0.0
        return ok, f"first mini-batch before any step: max |r - 1| = {met['ratio_max_dev']:.2e}, clipfrac " \
                   f"{met['clipfrac']:.3f}; w already spreads: [{s['met']['w_min']:.4f}, {s['met']['w_max']:.4f}]"

    def after_one_step():
        s = setup()
        params = [p for p in s["model"].parameters()]
        b, rows1, rows2 = s["b"], list(range(8)), list(range(8, 16))
        sub1 = {k: (v[rows1] if torch.is_tensor(v) else v) for k, v in b.items()}
        C.call_or_incomplete(impl.minibatch_gradient, C.make_forward(s["model"], sub1, impl, s["temp"]), sub1,
                             s["old"][rows1], s["adv"][rows1], params, 8, 1, s["w"][rows1])
        w_before = s["w"].clone()
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-0.5)
            _, met2 = C.call_or_incomplete(impl.ppo_policy_loss, s["fwd"](rows2), s["old"][rows2], s["adv"][rows2],
                                           b["response_mask"][rows2], is_weights=s["w"][rows2])
            _, met1 = C.call_or_incomplete(impl.ppo_policy_loss, s["fwd"](rows1), s["old"][rows1], s["adv"][rows1],
                                           b["response_mask"][rows1], is_weights=s["w"][rows1])
        ok = met2["ratio_max_dev"] > 1e-4 and met1["ratio_max_dev"] > 1e-4 and torch.equal(w_before, s["w"])
        return ok, f"after one SGD step: max |r - 1| {met1['ratio_max_dev']:.3e} (mini-batch 1 again), " \
                   f"{met2['ratio_max_dev']:.3e} (mini-batch 2); w unchanged"

    ck.run("is.known_answer", known_answer)
    ck.run("is.behavior_matches_trainer", behavior_matches_trainer)
    ck.run("is.first_minibatch_ratio", first_minibatch_ratio)
    ck.run("is.after_one_step", after_one_step)


# ---------------------------------------------------------------------------------------------- padding (TODO 8)
def per_sample_inputs(samples, seed=21):
    """Per-token old log-prob offsets, behavior log-prob offsets and advantages stored PER SAMPLE (lists), so the same
    numbers can be laid out at any padding."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for s in samples:
        n = len(s["response"])
        out.append({"old_off": (torch.randn(n, generator=g, dtype=torch.float64) * 0.3).tolist(),
                    "mu_off": (torch.randn(n, generator=g, dtype=torch.float64) * 0.4).tolist(),
                    "adv": [float(torch.randn(1, generator=g, dtype=torch.float64))] * n})
    return out


def loss_and_grad(impl, model, samples, extra, P, R, mode, micro, dp, temp=1.0):
    b = C.call_or_incomplete(impl.build_batch, samples, C.PAD, prompt_pad_to=P, response_pad_to=R)
    fwd = C.make_forward(model, b, impl, temp)
    with torch.no_grad():
        logp0 = fwd(list(range(len(samples)))).double()
    old = logp0 + pad_rows([e["old_off"] for e in extra], b["response_len"])
    mu = old + pad_rows([e["mu_off"] for e in extra], b["response_len"])
    adv = pad_rows([e["adv"] for e in extra], b["response_len"])
    w, _ = C.call_or_incomplete(impl.rollout_correction, old, mu, b["response_mask"], 2.0, "truncate")
    params = list(model.parameters())
    loss, _ = C.call_or_incomplete(impl.minibatch_gradient, fwd, b, old, adv, params, micro, dp, w,
                                   {"mode": mode, "horizon": 32.0, "clip_low": 0.2, "clip_high": 0.28})
    return loss, REF.grad_vector(params).clone()


def group_padding(ck, impl):
    model = C.tiny_model(seed=21)
    samples = C.make_samples(n=12, seed=22)
    extra = per_sample_inputs(samples)
    for mode in REF.AGG_MODES:
        def one(mode=mode):
            l1, g1 = loss_and_grad(impl, model, samples, extra, None, None, mode, 12, 1)
            l2, g2 = loss_and_grad(impl, model, samples, extra, 15, 23, mode, 12, 1)
            dl, dg = abs(l1 - l2) / max(abs(l1), 1e-300), REF.rel_diff(g1, g2)
            return dl < TOL and dg < TOL, f"pad (P, R) = minimal vs (15, 23): loss rel {dl:.1e}, grad rel {dg:.1e}"
        ck.run(f"padding.{mode}", one)


# ---------------------------------------------------------------------------------------------- split (TODO 8)
def local_norm_gradient(model, b, old, adv, w, micro_rows, dp, mode, horizon):
    """The 'mean of micro-batch means' computation with the REFERENCE pieces: each micro-batch normalizes by its own
    count, divided by the number of micro-batches of its rank. Used for the negative-control matrix only."""
    params = list(model.parameters())
    fwd = C.make_forward(model, b, REF, 1.0)
    acc = None
    for k in range(dp):
        for p in params:
            p.grad = None
        mine = micro_rows[k::dp]
        for rows in mine:
            loss, _ = REF.ppo_policy_loss(fwd(rows), old[rows], adv[rows], b["response_mask"][rows], is_weights=w[rows],
                                          agg={"mode": mode, "horizon": horizon}, clip_low=0.2, clip_high=0.28)
            (loss / len(mine)).backward()
        g = REF.grad_vector(params).clone()
        acc = g if acc is None else acc + g
    return acc / dp


def group_split(ck, impl):
    model = C.tiny_model(seed=31)
    samples = C.make_samples(n=12, seed=32)
    extra = per_sample_inputs(samples, seed=33)
    uneven = [[0, 1, 2, 3, 4], [5], [6, 7, 8, 9, 10, 11]]
    equal = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]

    def micro():
        worst = []
        for mode in REF.AGG_MODES:
            _, g1 = loss_and_grad(impl, model, samples, extra, None, None, mode, 12, 1)
            _, g2 = loss_and_grad(impl, model, samples, extra, None, None, mode, uneven, 1)
            worst.append(REF.rel_diff(g1, g2))
        return max(worst) < TOL, f"1 micro-batch vs 3 uneven ones (5, 1, 6 rows): worst grad rel {max(worst):.1e} " \
                                 f"over the 4 modes"

    def dp():
        worst = []
        for mode in REF.AGG_MODES:
            _, g1 = loss_and_grad(impl, model, samples, extra, None, None, mode, 12, 1)
            _, g3 = loss_and_grad(impl, model, samples, extra, None, None, mode, equal, 2)
            worst.append(REF.rel_diff(g1, g3))
        return max(worst) < TOL, f"1 rank vs 2 simulated DP ranks x 2 micro-batches: worst grad rel {max(worst):.1e}"

    ck.run("split.micro", micro)
    ck.run("split.dp", dp)

    # The negative-control matrix (always with the reference, not a pass/fail of the impl): which modes and splits
    # change the gradient when every micro-batch normalizes locally. Printed, and its pattern asserted.
    def matrix():
        b = REF.build_batch(samples, C.PAD)
        with torch.no_grad():
            logp0 = C.make_forward(model, b, REF)(list(range(12))).double()
        old = logp0 + pad_rows([e["old_off"] for e in extra], b["response_len"])
        mu = old + pad_rows([e["mu_off"] for e in extra], b["response_len"])
        adv = pad_rows([e["adv"] for e in extra], b["response_len"])
        w, _ = REF.rollout_correction(old, mu, b["response_mask"], 2.0, "truncate")
        rows = {}
        print("SPLIT matrix: grad rel diff of 'mean of micro-batch means' vs the whole mini-batch (global normalizer)")
        print(f"SPLIT   {'mode':26s} {'uneven 5/1/6':>13s} {'equal 3x4':>11s} {'DP2 x 2 equal':>14s} {'mode vs token-mean':>19s}")
        g_tok = local_norm_gradient(model, b, old, adv, w, [list(range(12))], 1, "token-mean", 32.0)
        for mode in REF.AGG_MODES:
            whole = local_norm_gradient(model, b, old, adv, w, [list(range(12))], 1, mode, 32.0)
            r = [REF.rel_diff(whole, local_norm_gradient(model, b, old, adv, w, s, d, mode, 32.0))
                 for s, d in ((uneven, 1), (equal, 1), (equal, 2))]
            rows[mode] = r + [REF.rel_diff(whole, g_tok)]
            print(f"SPLIT   {mode:26s} {r[0]:13.2e} {r[1]:11.2e} {r[2]:14.2e} {rows[mode][3]:19.2e}")
        ok = all(v > 1e-3 for v in rows["token-mean"][:3])           # token counts differ in every split
        for mode in REF.AGG_MODES[1:]:
            ok &= rows[mode][0] > 1e-3 and rows[mode][1] < TOL and rows[mode][2] < TOL  # only unequal ROW counts hurt
            ok &= rows[mode][3] > 1e-2                                # a different mode is a different objective
        return ok, "token-mean changes under every split; the seq-mean modes only when micro-batches hold different " \
                   "numbers of rows; every mode differs from token-mean (length weighting)"

    ck.run("split.matrix_negative_control", matrix)


# ---------------------------------------------------------------------------------------------- parity (mine only)
def group_parity(ck, impl):
    def one():
        model = C.tiny_model(seed=41)
        samples = C.make_samples(n=12, seed=42)
        extra = per_sample_inputs(samples, seed=43)
        worst = 0.0
        for mode in REF.AGG_MODES:
            state = {k: v.clone() for k, v in model.state_dict().items()}
            l1, g1 = loss_and_grad(impl, model, samples, extra, None, None, mode, [[0, 1, 2, 3], [4, 5, 6, 7, 8, 9, 10, 11]], 1, 0.7)
            model.load_state_dict(state)
            l2, g2 = loss_and_grad(REF, model, samples, extra, None, None, mode, [[0, 1, 2, 3], [4, 5, 6, 7, 8, 9, 10, 11]], 1, 0.7)
            worst = max(worst, abs(l1 - l2) / max(abs(l2), 1e-300), REF.rel_diff(g1, g2))
        return worst < TOL, f"mine vs ref, 4 modes, T = 0.7, 2 micro-batches: worst loss/grad rel {worst:.1e}"

    ck.run("parity.ref", one)


RUNNERS = {"batch": group_batch, "logprob": group_logprob, "agg": group_agg, "loss": group_loss, "kl": group_kl,
           "grpo": group_grpo, "is": group_is, "padding": group_padding, "split": group_split, "parity": group_parity}


def run_impl(impl, groups, quiet=False) -> tuple[C.Checker, list[str]]:
    ck = C.Checker(f"check_ppo {impl.name}")
    incomplete = []
    torch.set_default_dtype(torch.float64)
    for gname in groups:
        try:
            RUNNERS[gname](ck, impl)
        except C.IncompleteError as e:
            incomplete.append(f"{gname} ({e})")
            print(f"CHECK {gname + '.*':34s} INCOMPLETE {e}", flush=True)
    return ck, incomplete


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--impl", default="ref", help="ref | mine | a control name")
    ap.add_argument("--tests", default="all", help="comma-separated groups (default all)")
    ap.add_argument("--controls", default=None, help="'all' or comma-separated control names")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    if a.controls:
        import ppo_controls as PC
        names = list(PC.CONTROLS) if a.controls == "all" else a.controls.split(",")
        groups = [g for g in GROUPS if g != "parity"]
        detected, report = 0, {}
        for name in names:
            print(f"\n=== control {name}: {PC.make(name).__dict__.get('name')} ===")
            ck, _ = run_impl(C.load_impl(name), groups)
            failed, want = set(ck.failed), PC.EXPECTED[name]
            ok = failed == want
            detected += ok
            report[name] = {"failed": sorted(failed), "expected": sorted(want), "detected": ok}
            print(f"VERDICT {name:22s} {'DETECTED' if ok else 'NOT AS EXPECTED'}: failed {sorted(failed)}" +
                  ("" if ok else f"; expected {sorted(want)}"))
        print(f"\nCHECK_PPO controls: {detected}/{len(names)} detected: {'PASSED' if detected == len(names) else 'FAILED'}")
        if a.json:
            C.Checker("controls").dump(a.json, {"controls": report})
        sys.exit(0 if detected == len(names) else 1)

    groups = GROUPS if a.tests == "all" else tuple(a.tests.split(","))
    if a.impl != "mine":
        groups = tuple(g for g in groups if g != "parity")
    try:
        impl = C.load_impl(a.impl)
    except C.IncompleteError as e:
        print(f"CHECK_PPO (impl {a.impl}): INCOMPLETE ({e})")
        sys.exit(3)
    ck, incomplete = run_impl(impl, groups)
    n, nf = len(ck.results), len(ck.failed)
    ck.dump(a.json, {"incomplete": incomplete})
    if incomplete:
        print(f"CHECK_PPO (impl {a.impl}): INCOMPLETE: {len(incomplete)} group(s) still raise NotImplementedError "
              f"({', '.join(incomplete)}); {n} checks ran, {nf} failed")
        sys.exit(3)
    print(f"CHECK_PPO (impl {a.impl}): {n} checks, {nf} failed: {'PASSED' if nf == 0 else 'FAILED ' + str(ck.failed)}")
    sys.exit(0 if nf == 0 else 1)


if __name__ == "__main__":
    main()
