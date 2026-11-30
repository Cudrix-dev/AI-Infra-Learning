"""Day 16 - the five negative controls (GUIDE §5). Each plants ONE realistic weight-sync bug. A control run passes
when the check named in `must_fail` fails; every other check's verdict is reported too, so you can see which bugs
the greedy-output check alone would have missed.

  where    the bug lives on the trainer side (sender), in the engine's loader, or in the update protocol
"""

from __future__ import annotations

import torch

CONTROLS = {
    "one_rank_shard": {
        "where": "sender",
        "bug": "only trainer rank 0's Shard(0) rows reach the engine; rank 1's rows keep their old (v0) values "
               "(the end state of a sharded send whose rank-1 half never arrived)",
        "must_fail": {"digest"},
    },
    "qkv_order": {
        "where": "engine loader",
        "bug": "k_proj is written into the v rows of the fused qkv_proj and v_proj into the k rows "
               "(shape-valid: n_kv*hd rows each)",
        "must_fail": {"digest"},
    },
    "transpose": {
        "where": "sender",
        "bug": "every o_proj weight is sent transposed (a [in, out] vs [out, in] convention mix-up; square, so no "
               "shape error)",
        "must_fail": {"digest"},
    },
    "missing_tie": {
        "where": "engine loader",
        "bug": "the loader REBINDS embed.weight to a new Parameter instead of copying into it: lm_head.weight still "
               "points at the old tensor, so the output head keeps version 0",
        "must_fail": {"digest", "tie"},
    },
    "skip_cache_reset": {
        "where": "update protocol",
        "bug": "apply_update never calls reset_prefix_cache(): cached prompts keep K/V and logits computed with v0",
        "must_fail": {"cache"},
    },
}

ENGINE_CONTROLS = {"qkv_order", "missing_tie"}  # handled inside engine.Engine._load


def sender_control(bucket: list, control: str, sd_v0: dict | None) -> list:
    """Apply a sender-side control to one bucket of (name, full BF16 tensor) on trainer rank 0."""
    if control == "transpose":
        return [(n, t.t().contiguous() if n.endswith("attn.o_proj.weight") else t) for n, t in bucket]
    if control == "one_rank_shard":
        out = []
        for n, t in bucket:
            rows = t.shape[0]
            r0 = (rows + 1) // 2  # FSDP2 Shard(0) on 2 ranks: rank 0 owns rows [0, ceil(rows / 2))
            t = t.clone()
            t[r0:] = sd_v0[n][r0:].to(device=t.device, dtype=t.dtype)
            out.append((n, t))
        return out
    return bucket


def detected(control: str, failed: set) -> bool:
    return CONTROLS[control]["must_fail"] <= failed


def describe() -> str:
    return "\n".join(f"  {k:17s} [{v['where']}] {v['bug']} -> must fail: {sorted(v['must_fail'])}"
                     for k, v in CONTROLS.items())


__all__ = ["CONTROLS", "ENGINE_CONTROLS", "sender_control", "detected", "describe", "torch"]
