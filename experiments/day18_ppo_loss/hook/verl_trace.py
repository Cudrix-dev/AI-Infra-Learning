"""Day 18 - trace hooks for ONE real verl run (GUIDE Block 3, Stops 3-5, 7). Observe only: every wrapper calls verl's own
function, returns verl's result unchanged and records metrics next to it. Nothing here changes the update.

Patched right after the module is first imported, in every process (an import-time finder, because
verl/workers/engine_workers.py binds `ppo_loss` by name at import):
  verl.trainer.ppo.core_algos   POLICY_LOSS_REGISTRY["vanilla"]  -> record pg (ratio r, IS weight w, normalizers) and
                                                                  recompute the loss with IMPL.ppo_policy_loss
                                ADV_ESTIMATOR_REGISTRY["grpo"] and compute_grpo_outcome_advantage
                                                                 -> recompute with IMPL.grpo_advantage
  verl.workers.utils.losses     ppo_loss                         -> record the TensorDict keys the actor update gets,
                                                                  and w = pi_old / mu from old_log_probs and
                                                                  rollout_log_probs (the TIS weights verl applies)
IMPL, the comparison module, is DAY18_TRACE_IMPL (default ppo_ref; my_ppo for --impl mine); every record stores it
as "impl". The fields ref_pg_loss, ref_metrics and max_abs_diff_vs_ppo_ref keep their old names but hold IMPL's
values.
Output: DAY18_TRACE_DIR/<kind>_<pid>.jsonl, one JSON object per call, metrics only (no tensors). read_verl_trace.py
turns them into tables.
"""

from __future__ import annotations

import importlib.abc
import json
import os
import sys
import threading
import time

DIR = os.environ.get("DAY18_TRACE_DIR", "")
# the implementation verl is compared with: ppo_ref (default) or my_ppo (run_server_once.sh --impl mine)
IMPL = os.environ.get("DAY18_TRACE_IMPL", "ppo_ref")
_lock = threading.Lock()
_calls: dict[str, int] = {}


def _emit(kind: str, rec: dict) -> None:
    rec = {"kind": kind, "pid": os.getpid(), "t": round(time.time(), 3), **rec}
    with _lock:
        with open(os.path.join(DIR, f"{kind}_{os.getpid()}.jsonl"), "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")


def _impl():
    import importlib
    return importlib.import_module(IMPL)


def _n(kind: str) -> int:
    with _lock:
        _calls[kind] = _calls.get(kind, 0) + 1
        return _calls[kind]


def _f(x):
    try:
        return float(x)
    except Exception:  # noqa: BLE001
        return None if x is None else str(x)


# ---------------------------------------------------------------------------------------------- core_algos
def _patch_core_algos(mod) -> None:
    orig_pg = mod.POLICY_LOSS_REGISTRY["vanilla"]

    def traced_vanilla(old_log_prob, log_prob, advantages, response_mask, loss_agg_mode="token-mean", config=None,
                       rollout_is_weights=None, **kw):
        loss, met = orig_pg(old_log_prob=old_log_prob, log_prob=log_prob, advantages=advantages,
                            response_mask=response_mask, loss_agg_mode=loss_agg_mode, config=config,
                            rollout_is_weights=rollout_is_weights, **kw)
        try:
            _trace_pg(old_log_prob, log_prob, advantages, response_mask, loss_agg_mode, config, rollout_is_weights,
                      loss, met)
        except Exception as e:  # noqa: BLE001
            _emit("error", {"where": "vanilla", "error": repr(e)[:300]})
        return loss, met

    mod.POLICY_LOSS_REGISTRY["vanilla"] = traced_vanilla

    orig_grpo = mod.ADV_ESTIMATOR_REGISTRY["grpo"]

    def traced_grpo(token_level_rewards, response_mask, index, epsilon=1e-6, norm_adv_by_std_in_grpo=True,
                    config=None, **kw):
        adv, ret = orig_grpo(token_level_rewards=token_level_rewards, response_mask=response_mask, index=index,
                             epsilon=epsilon, norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo, config=config, **kw)
        try:
            import torch

            impl = _impl()
            scores = token_level_rewards.detach().double().sum(-1).cpu()
            m = response_mask.detach().double().cpu()
            mine = impl.grpo_advantage(scores, list(index), m, epsilon, norm_adv_by_std_in_grpo)
            diff = float((mine - adv.detach().double().cpu()).abs().max())
            groups = {}
            for g, s in zip(list(index), scores.tolist()):
                groups.setdefault(str(g), []).append(s)
            _emit("grpo", {"call": _n("grpo"), "B": int(m.shape[0]), "R": int(m.shape[1]),
                           "scores": scores.tolist(), "n_groups": len(groups),
                           "groups_all_equal": sum(len(set(v)) == 1 for v in groups.values()),
                           "rows_nonzero_adv": int((adv.detach().abs().sum(-1) > 0).sum()),
                           "response_tokens": m.sum(-1).long().tolist(), "max_abs_diff_vs_ppo_ref": diff, "impl": IMPL,
                           "norm_by_std": bool(norm_adv_by_std_in_grpo), "epsilon": epsilon,
                           "dtype": str(token_level_rewards.dtype), "torch": torch.__version__})
        except Exception as e:  # noqa: BLE001
            _emit("error", {"where": "grpo", "error": repr(e)[:300]})
        return adv, ret

    mod.ADV_ESTIMATOR_REGISTRY["grpo"] = traced_grpo
    # trainer/ppo/trainer_utils.py calls core_algos.compute_grpo_outcome_advantage by attribute, not via the registry
    mod.compute_grpo_outcome_advantage = traced_grpo


def _trace_pg(old_log_prob, log_prob, advantages, response_mask, loss_agg_mode, config, w, loss, met) -> None:
    import torch

    impl = _impl()
    gbi =dict(getattr(config, "global_batch_info", {}) or {})
    m = response_mask.detach().bool()
    with torch.no_grad():
        lp, olp = log_prob.detach().float(), old_log_prob.detach().float()
        log_r = torch.clamp(lp - olp, -20, 20)
        r = torch.exp(log_r)
        cl = config.clip_ratio_low if config.clip_ratio_low is not None else config.clip_ratio
        ch = config.clip_ratio_high if config.clip_ratio_high is not None else config.clip_ratio
        agg = {"mode": loss_agg_mode, "global_tokens": gbi.get("batch_num_tokens"),
               "global_seqs": gbi.get("global_batch_size"), "horizon": gbi.get("loss_scale_factor"),
               "dp_size": int(gbi.get("dp_size") or 1)}
        if agg["mode"] == "seq-mean-token-sum-norm" and agg["horizon"] is None:
            agg["horizon"] = m.shape[-1]  # verl's default (GUIDE Stop 3): the padded width
        mine, mine_met = impl.ppo_policy_loss(lp, olp, advantages.detach().float(), m.long(), clip_low=cl,
                                              clip_high=ch, clip_c=config.get("clip_ratio_c", 3.0),
                                              is_weights=None if w is None else w.detach().float(), agg=agg)
        rec = {"call": _n("pg"), "impl": IMPL, "B": int(m.shape[0]), "R": int(m.shape[1]), "tokens": int(m.sum()),
               "loss_agg_mode": loss_agg_mode, "global_batch_info": {k: _f(v) for k, v in gbi.items()},
               "clip": [cl, ch, config.get("clip_ratio_c", 3.0)], "dtype": str(log_prob.dtype),
               "verl_pg_loss": float(loss.detach()), "ref_pg_loss": float(mine),
               "abs_diff": abs(float(loss.detach()) - float(mine)),
               "verl_metrics": {k: _f(v) for k, v in met.items()},
               "ref_metrics": {k: _f(v) for k, v in mine_met.items()},
               "ratio_max_dev": float((r - 1).abs()[m].max()) if m.any() else 0.0,
               "mean_abs_log_r": float(log_r.abs()[m].mean()) if m.any() else 0.0,
               "bitwise_mismatch": int(((lp != olp) & m).sum()),
               "adv_nonzero_tokens": int(((advantages.detach() != 0) & m).sum())}
        if w is not None and m.any():
            wv = w.detach().float()[m]
            rec["is_weights"] = {"min": float(wv.min()), "max": float(wv.max()), "mean": float(wv.mean()),
                                 "frac_eq_0": float((wv == 0).float().mean())}
    _emit("pg", rec)


# ---------------------------------------------------------------------------------------------- losses.ppo_loss
def _patch_losses(mod) -> None:
    orig = mod.ppo_loss

    def traced_ppo_loss(config, model_output, data, dp_group=None):
        try:
            _trace_batch(config, model_output, data)
        except Exception as e:  # noqa: BLE001
            _emit("error", {"where": "ppo_loss", "error": repr(e)[:300]})
        return orig(config, model_output, data, dp_group)

    mod.ppo_loss = traced_ppo_loss


def _describe(v) -> str:
    import torch
    if torch.is_tensor(v):
        if getattr(v, "is_nested", False):
            return f"nested[{v.size(0)}, j] {v.dtype}"
        return f"{tuple(v.shape)} {v.dtype}"
    s = repr(v)
    return s if len(s) < 60 else s[:57] + "..."


def _trace_batch(config, model_output, data) -> None:
    import torch
    n = _n("batch")
    rec = {"call": n, "data_keys": {k: _describe(data[k]) for k in sorted(data.keys())},
           "model_output_keys": {k: _describe(v) for k, v in model_output.items()},
           "loss_agg_mode": config.loss_agg_mode, "use_kl_loss": bool(config.use_kl_loss),
           "kl_loss_type": config.kl_loss_type, "kl_loss_coef": float(config.kl_loss_coef)}
    keys = set(data.keys())
    if {"old_log_probs", "rollout_log_probs", "response_mask"} <= keys:
        fields = ["old_log_probs", "rollout_log_probs", "response_mask"]
        if "rollout_is_weights" in keys:
            fields.append("rollout_is_weights")
        d = data.select(*fields).to_padded_tensor()
        m = d["response_mask"].bool()
        with torch.no_grad():
            log_w = (d["old_log_probs"].float() - d["rollout_log_probs"].float())[m]
            w = torch.exp(log_w)
            rec["w_from_old_and_rollout"] = {
                "min": float(w.min()), "max": float(w.max()), "mean": float(w.mean()),
                "mean_abs_log_w": float(log_w.abs().mean()), "frac_gt_2": float((w > 2).float().mean()),
                "frac_lt_0.5": float((w < 0.5).float().mean()), "frac_abs_log_w_gt_0.01": float(
                    (log_w.abs() > 0.01).float().mean()),
                "old_equals_rollout_bitwise": float((log_w == 0).float().mean()), "tokens": int(m.sum())}
            if "rollout_is_weights" in d.keys():
                got = d["rollout_is_weights"].float()[m]
                want = torch.clamp(w, max=2.0)
                rec["verl_is_weights_vs_min_w_2"] = float((got - want).abs().max())
    _emit("batch", rec)


# ---------------------------------------------------------------------------------------------- the import hook
_TARGETS = {"verl.trainer.ppo.core_algos": _patch_core_algos, "verl.workers.utils.losses": _patch_losses}


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in _TARGETS:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module

        def exec_module(module, _orig=orig_exec, _patch=_TARGETS[fullname], _name=fullname):
            _orig(module)
            try:
                _patch(module)
                _emit("patched", {"module": _name, "argv0": (sys.argv or [""])[0][-80:]})
            except Exception as e:  # noqa: BLE001
                _emit("error", {"where": f"patch {_name}", "error": repr(e)[:300]})

        spec.loader.exec_module = exec_module
        return spec


def install() -> None:
    if DIR and not any(isinstance(f, _Finder) for f in sys.meta_path):
        os.makedirs(DIR, exist_ok=True)
        sys.meta_path.insert(0, _Finder())
