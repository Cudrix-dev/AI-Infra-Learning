"""Day 16 - the reference for the four YOU WRITE parts in my_sync.py, plus extra gather strategies and the
hooks the negative controls use. Read it after your version runs (GUIDE Block 2).

  TODO 1 load_weights      trainer names/layout -> inference names/layout, IN PLACE  (GUIDE §2, the mapping table)
  TODO 2 stream_gather     FSDP2 DTensor shards -> full BF16 tensors on trainer rank 0, bucket by bucket (§1)
  TODO 3 pack_bucket / unpack_bucket   many tensors <-> one flat uint8 buffer at aligned offsets  (§3)
  TODO 4 apply_update      the engine-side update protocol, in order, with phase timings  (§4)
"""

from __future__ import annotations

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from d16_common import now, timer

ALIGN = 256  # bytes; every packed tensor starts at a multiple of this (a dtype view needs element alignment, and
#              256 B keeps each tensor on its own cache line / DMA segment)

# --------------------------------------------------------------------------------------------- TODO 1: the mapping
# (trainer suffix, inference suffix, shard id). vLLM writes the same table as `orig_to_new_stacked` /
# `stacked_params_mapping` (llama.py, Block 3 Stop 5); its QKVParallelLinear.weight_loader turns the shard id into a
# row offset exactly like shard_rows() below.
STACKED = [
    (".attn.q_proj.weight", ".qkv_proj.weight", "q"),
    (".attn.k_proj.weight", ".qkv_proj.weight", "k"),
    (".attn.v_proj.weight", ".qkv_proj.weight", "v"),
    (".mlp.gate_proj.weight", ".gate_up_proj.weight", "gate"),
    (".mlp.up_proj.weight", ".gate_up_proj.weight", "up"),
]
RENAMES = [("blocks.", "layers."), (".attn.o_proj.", ".o_proj."), (".mlp.down_proj.", ".down_proj.")]


def shard_rows(cfg, shard: str) -> tuple[int, int]:
    """Row range [lo, hi) of one stacked shard inside its fused parameter."""
    q, kv = cfg.n_heads * cfg.hd, cfg.n_kv * cfg.hd
    return {"q": (0, q), "k": (q, q + kv), "v": (q + kv, q + 2 * kv),
            "gate": (0, cfg.ffn), "up": (cfg.ffn, 2 * cfg.ffn)}[shard]


def map_name(name: str) -> tuple[str, str | None]:
    """Trainer parameter name -> (inference parameter name, shard id or None)."""
    shard = None
    for src, dst, sid in STACKED:
        if name.endswith(src):
            name, shard = name[: -len(src)] + dst, sid
            break
    for a, b in RENAMES:
        name = name.replace(a, b)
    return name, shard


@torch.no_grad()
def load_weights(model, weights, *, qkv_order=("q", "k", "v"), rebind=()) -> set[str]:
    """Copy (trainer name, tensor) pairs into the inference model IN PLACE. Returns the loaded targets, one entry per
    fused slice ('layers.0.qkv_proj.weight:q'), so the caller can check coverage.

    * a tied head is skipped: lm_head.weight IS embed.weight (vLLM: "skipped because it is tied", utils.py)
    * stacked shards go to their row slice of the fused parameter (narrow(0, lo, hi - lo) is a view: copy_ writes
      straight into the fused tensor)
    * copy_ casts (FP32 -> BF16) and moves (host/peer -> this GPU) as needed
    * the shape is checked: a wrong slice or a transposed square matrix only passes this check if it is square
    Control hooks (ref only): qkv_order writes shards into another shard's rows; rebind replaces a parameter object
    instead of copying into it (that unties the head)."""
    cfg = model.cfg
    params = dict(model.named_parameters())  # tied: lm_head.weight is absent (same object as embed.weight)
    loaded = set()
    canon = ("q", "k", "v")
    for name, w in weights:
        if cfg.tie and name == "lm_head.weight":
            continue
        target, shard = map_name(name)
        if target not in params:
            raise KeyError(f"{name} -> {target}: no such inference parameter")
        p = params[target]
        dst = p
        if shard is not None:
            s = qkv_order[canon.index(shard)] if shard in canon else shard
            lo, hi = shard_rows(cfg, s)
            dst = p.narrow(0, lo, hi - lo)
        if tuple(dst.shape) != tuple(w.shape):
            raise ValueError(f"{name} {tuple(w.shape)} does not fit {target}{'' if shard is None else ':' + shard} "
                             f"{tuple(dst.shape)}")
        if target in rebind:  # CONTROL missing_tie: a new Parameter object; lm_head still points at the old one
            owner, attr = target.rsplit(".", 1)
            setattr(model.get_submodule(owner), attr,
                    nn.Parameter(w.to(device=p.device, dtype=p.dtype).clone(), requires_grad=False))
        else:
            dst.copy_(w)
        loaded.add(target if shard is None else f"{target}:{shard}")
    return loaded


def expected_targets(cfg) -> set[str]:
    """Every entry load_weights must produce for a full update (coverage check)."""
    out = {"embed.weight", "norm.weight"} | ({"lm_head.weight"} if not cfg.tie else set())
    for i in range(cfg.n_layers):
        p = f"layers.{i}."
        out |= {p + "attn_norm.weight", p + "o_proj.weight", p + "mlp_norm.weight", p + "down_proj.weight"}
        out |= {f"{p}qkv_proj.weight:{s}" for s in "qkv"} | {f"{p}gate_up_proj.weight:{s}" for s in ("gate", "up")}
    return out


# --------------------------------------------------------------------------------------------- TODO 2: the gather
def aligned(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def stream_gather(model, bucket_bytes: int, dtype, rank: int, rec: dict | None = None, device=None):
    """Yield one bucket at a time: a list of (name, tensor). On rank 0 the tensors are FULL, cast to `dtype`, on the
    GPU; on every other rank they are None (same names, same bucket boundaries, so all ranks can step in lockstep).

    EVERY trainer rank must iterate the generator to the end: full_tensor() is an all-gather (Block 3 Stop 1).
    Peak extra memory: one FP32 full tensor + one bucket of BF16 tensors on rank 0 (the whole-model gather would hold
    every full tensor at once, GUIDE P2). named_parameters() lists the tied embedding once; state_dict() would
    list it twice and gather + send it twice (P3). bucket_bytes = 0 gives one tensor per bucket."""
    bucket, size = [], 0
    esize = torch.empty(0, dtype=dtype).element_size()
    for name, p in model.named_parameters():
        n = aligned(p.numel() * esize)  # computed from the GLOBAL shape: identical on every rank
        if bucket and size + n > bucket_bytes:
            yield bucket
            bucket, size = [], 0
        with timer(rec, "sync.gather", device), torch.no_grad():  # no_grad: the result must not carry autograd
            full = p.full_tensor() if isinstance(p, DTensor) else p.detach()  # (a CUDA tensor that requires grad
            #                                                     cannot be sent as an IPC handle; Appendix B.3)
        if rank == 0:
            with timer(rec, "sync.cast", device):
                t = full.to(dtype)
        else:
            t = None
        del full
        bucket.append((name, t))
        size += n
    if bucket:
        yield bucket


def unit_gather(model, dtype, rank: int):
    """Alternative (gather_probe only): one FSDP all-gather per FSDP unit (module.unshard()), instead of one per
    tensor. Yields (name, tensor) on rank 0. The root unit owns what the blocks left over (Day 07)."""
    from torch.distributed.fsdp import FSDPModule

    units = [(f"blocks.{i}.", b) for i, b in enumerate(model.blocks)] + [("", model)]
    for prefix, unit in units:
        assert isinstance(unit, FSDPModule)
        unit.unshard()  # synchronous all-gather of this unit's parameters into their unsharded storage
        for name, p in unit.named_parameters(prefix=prefix.rstrip(".")):
            if prefix == "" and name.startswith("blocks."):
                continue  # a child unit's parameter (still sharded)
            if rank == 0:
                yield name, p.detach().to(dtype)
        unit.reshard()


# --------------------------------------------------------------------------------------------- TODO 3: buckets
def pack_bucket(tensors, buf: torch.Tensor) -> tuple[list[dict], int]:
    """Copy each tensor's bytes into `buf` (uint8, same device) at ALIGN-ed offsets. Returns (meta, used bytes).
    meta: [{name, dtype, shape, offset, nbytes}] - everything the receiver needs to rebuild views."""
    meta, off = [], 0
    for name, t in tensors:
        n = t.numel() * t.element_size()
        if off + n > buf.numel():
            raise ValueError(f"bucket of {buf.numel()} B is too small for {name} at offset {off} ({n} B)")
        buf[off:off + n].copy_(t.contiguous().view(-1).view(torch.uint8))
        meta.append({"name": name, "dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape),
                     "offset": off, "nbytes": n})
        off = aligned(off + n)
    return meta, off


def unpack_bucket(buf: torch.Tensor, meta: list[dict]) -> list[tuple[str, torch.Tensor]]:
    """Views (no copy) into `buf`, one per meta entry. They alias the bucket: load them before it is reused."""
    out = []
    for m in meta:
        raw = buf[m["offset"]:m["offset"] + m["nbytes"]]
        out.append((m["name"], raw.view(getattr(torch, m["dtype"])).view(m["shape"])))
    return out


# --------------------------------------------------------------------------------------------- TODO 4: the protocol
def apply_update(engine, send_all, version: int, mode: str = "wait", rec: dict | None = None,
                 reset_cache: bool = True) -> dict:
    """Drive one weight update of the engine (an EngineClient or LocalClient). Order matters:

      1 pause(mode)        nothing may decode while the weights are half old, half new
      2 begin_update(v)    the engine refuses generation and accepts loads
      3 send_all(rec)      every bucket: gather -> cast -> pack -> transfer -> load
      4 reset_prefix_cache every cached prompt K/V was computed with the old weights
      5 finish_update(v)   only now does the new version become visible (tokens are tagged v from here on)
      6 resume()           kept requests continue, new ones are admitted
    reset_cache=False is the skip_cache_reset control. Returns the phase record (seconds)."""
    rec = {} if rec is None else rec
    t0 = now()
    t = now()
    rec["pause_info"] = engine.call("pause", mode=mode)
    rec["sync.pause"] = now() - t
    t = now()
    engine.call("begin_update", version=version)
    rec["sync.begin"] = now() - t
    send_all(rec)
    t = now()
    if reset_cache:
        rec["dropped_prefix_entries"] = engine.call("reset_prefix_cache")
    rec["sync.reset"] = now() - t
    t = now()
    rec["finish_info"] = engine.call("finish_update", version=version)
    rec["sync.finish"] = now() - t
    t = now()
    engine.call("resume")
    rec["sync.resume"] = now() - t
    rec["sync.e2e"] = now() - t0
    return rec
