"""Day 16 - YOUR pieces. Fill in the TODOs in order (GUIDE Block 2). Keep the names and signatures.

  Stage 1  TODO 1 load_weights     -> python experiments/day16_weight_sync/check_layout.py --impl mine --tests load
  Stage 2  TODO 3 pack / unpack    -> python experiments/day16_weight_sync/check_layout.py --impl mine --tests bucket
  Stage 3  TODO 4 apply_update     -> python experiments/day16_weight_sync/check_layout.py --impl mine --tests protocol
  Stage 4  TODO 2 stream_gather    -> torchrun --nproc_per_node 2 experiments/day16_weight_sync/sync_main.py \
                                          --impl mine --stage semantic --quick
While a function still contains `raise NotImplementedError`, check_layout.py prints INCOMPLETE for its tests and exits
3, and sync_main.py --impl mine exits 3 before it starts a process group. The reference is sync_ref.py: read it after
your version runs. You may import helpers from sync_ref (shard_rows, map_name, aligned, ALIGN) - the table and the
offsets are the exercise in TODO 1, so try writing them yourself first.
"""

from __future__ import annotations

import torch
from torch.distributed.tensor import DTensor  # noqa: F401  (TODO 2)

from d16_common import now, timer  # noqa: F401
from sync_ref import ALIGN, aligned  # noqa: F401


# ---------------------------------------------------------------------------------------------- TODO 1 (35 min)
@torch.no_grad()
def load_weights(model, weights) -> set[str]:
    """Copy (trainer name, tensor) pairs into the InferLM `model` IN PLACE; return the loaded targets.

    The mapping table is d16_model.py's docstring (and GUIDE §2):
      blocks.{i}.attn.{q,k,v}_proj.weight  -> layers.{i}.qkv_proj.weight      rows q | k | v   (H*hd, KV*hd, KV*hd)
      blocks.{i}.mlp.{gate,up}_proj.weight -> layers.{i}.gate_up_proj.weight  rows gate | up  (F, F)
      blocks.{i}.attn.o_proj / mlp.down_proj -> layers.{i}.o_proj / down_proj ; blocks. -> layers. everywhere
      lm_head.weight -> skip when model.cfg.tie (it IS embed.weight)
    Return one entry per target, and per fused slice "layers.{i}.qkv_proj.weight:q" etc. (coverage check).
    Rules: write with copy_ into the existing parameter (or a narrow() view of it), never replace the Parameter;
    raise if a shape does not fit. GUIDE P5: what breaks if you write `module.weight = nn.Parameter(w)` instead?
    """
    # TODO(1a): params = dict(model.named_parameters()); why is lm_head.weight not in it?
    # TODO(1b): for each (name, w): skip the tied head; map the name; find the row slice for stacked shards.
    # TODO(1c): check the shape, copy_ in place, record the target.
    cfg = model.cfg
    # weights are from the trainer, params are the InferLM model's parameters
    params = dict(model.named_parameters())
    loaded: set[str] = set()
    fused_suffixes = {
        ".q_proj.weight": (".qkv_proj.weight", "q"),
        ".k_proj.weight": (".qkv_proj.weight", "k"),
        ".v_proj.weight": (".qkv_proj.weight", "v"),
        ".gate_proj.weight": (".gate_up_proj.weight", "gate"),
        ".up_proj.weight": (".gate_up_proj.weight", "up"),
    }
    q_rows = cfg.n_heads * cfg.hd  # hd means head dimension
    kv_rows = cfg.n_kv * cfg.hd
    ffn_rows = cfg.ffn
    row_ranges = {
        "q": (0, q_rows),
        "k": (q_rows, q_rows + kv_rows),
        "v": (q_rows + kv_rows, q_rows + 2 * kv_rows),
        "gate": (0, ffn_rows),
        "up": (ffn_rows, 2 * ffn_rows),
    }
    for name, weight in weights:
        if name == "lm_head.weight" and cfg.tie:
            continue
        target = name.replace("blocks.", "layers.", 1)
        # 1 means replace only the first occurrence
        target = target.replace(".attn.", ".", 1)
        target = target.replace(".mlp.", ".", 1)
        shard = None
        for source_suffix, (target_suffix, marker) in fused_suffixes.items():
            if target.endswith(source_suffix):
                target = target.removesuffix(source_suffix) + target_suffix
                shard = marker
                break
        dst = params[target]
        if shard is not None:
            start_row, end_row = row_ranges[shard]
            dst = dst.narrow(0, start_row, end_row - start_row)
            #  narrow(dim, start, length) returns a view of the original tensor along the specified dimension
        if dst.shape != weight.shape:
            raise ValueError(
                f"Shape mismatch for {target}: expected {dst.shape}, got {weight.shape}"
            )
        dst.copy_(weight)
        loaded_key = target if shard is None else f"{target}:{shard}"
        loaded.add(loaded_key)
    return loaded


# ---------------------------------------------------------------------------------------------- TODO 2 (25 min)
def stream_gather(
    model, bucket_bytes: int, dtype, rank: int, rec: dict | None = None, device=None
):
    """Generator: yield buckets (lists of (name, tensor)) of the FSDP2 model's parameters.

    On rank 0 each tensor is the FULL parameter cast to `dtype` (on the GPU); on other ranks it is None, but the
    names and the bucket boundaries are the same. A new bucket starts when adding the next tensor would exceed
    bucket_bytes (count aligned(numel * dtype size) per tensor, from the GLOBAL shape). bucket_bytes = 0 means one
    tensor per bucket. Every rank must iterate to the end: p.full_tensor() is a collective.
    Time the all-gather as rec["sync.gather"] and the cast as rec["sync.cast"] with `with timer(rec, name, device):`
    (rec is None on ranks other than 0: the timer then does nothing).
    GUIDE P2/P3: why named_parameters() and not state_dict()? What is the peak extra memory on rank 0? On rank 1?
    """
    # TODO(2a): iterate model.named_parameters(); compute the aligned BF16 size from p.numel().
    # TODO(2b): flush the bucket before a tensor that would not fit.
    # TODO(2c): full = p.full_tensor() for a DTensor (timed), cast on rank 0 (timed), drop the FP32 copy.
    #           Gather under torch.no_grad(): a parameter's full_tensor() otherwise requires grad, and torch refuses
    #           to send such a tensor to another process (per-tensor IPC).
    bucket = []
    bucket_size = 0
    element_size = torch.empty(
        (), dtype=dtype, device="cpu"
    ).element_size()  # Get the size of the specified dtype
    for name, param in model.named_parameters():
        aligned_size = aligned(param.numel() * element_size)
        if (
            bucket and (bucket_size + aligned_size > bucket_bytes)
        ):  # when bucket_bytes is 0, this condition will always be true, so each tensor will be in its own bucket
            yield bucket  # yield pauses the function and returns the current bucket to the caller
            bucket = []
            bucket_size = 0
        with (
            timer(rec, "sync.gather", device),
            torch.no_grad(),
        ):  # timer is used to measure the time taken for the all-gather operation
            if isinstance(param, DTensor):
                full = param.full_tensor()  # Gather the full tensor from all ranks
            else:
                full = param.detach()  # If not a DTensor, just detach the parameter
        if rank == 0:
            with timer(rec, "sync.cast", device):
                value = full.to(
                    dtype=dtype
                )  # transfer the FP32 to BF16 on the GPU (timed)
        else:
            value = None  # On other ranks, we don't need the actual tensor, just the name and size
        del full
        bucket.append((name, value))
        bucket_size += aligned_size

    if bucket:
        yield bucket  # yield the last bucket if it has any tensors


# ---------------------------------------------------------------------------------------------- TODO 3 (20 min)
def pack_bucket(tensors, buf: torch.Tensor) -> tuple[list[dict], int]:
    """Copy each tensor's bytes into `buf` (a flat uint8 tensor on the same device) at ALIGN-ed offsets.

    Returns (meta, used_bytes) with meta = [{"name", "dtype" (e.g. "bfloat16"), "shape" (list), "offset", "nbytes"}].
    Raise ValueError if the bucket is too small. Hint: t.contiguous().view(-1).view(torch.uint8).
    """
    # TODO(3a): walk the tensors, copy bytes at `off`, record meta, advance off = aligned(off + nbytes).
    meta = []
    offset = 0
    for name, tensor in tensors:
        nbytes = tensor.numel() * tensor.element_size()
        end = nbytes + offset
        if end > buf.numel():
            raise ValueError(
                f"{name} needs bytes [{offset}, {end}), "
                f"but the bucket has only {buf.numel()} bytes"
            )
        raw = tensor.contiguous().view(-1).view(torch.uint8)
        buf[offset:end].copy_(raw)
        meta.append(
            {
                "name": name,
                "dtype": str(tensor.dtype).removeprefix("torch."),
                "shape": list(tensor.shape),
                "offset": offset,
                "nbytes": nbytes,
            }
        )
        offset = aligned(end)
    return meta, offset  # offset is the total number of bytes used in the buffer


def unpack_bucket(
    buf: torch.Tensor, meta: list[dict]
) -> list[tuple[str, torch.Tensor]]:
    """Inverse of pack_bucket: (name, view) pairs that ALIAS buf (no copy). GUIDE P6: when may the sender reuse buf?"""
    # TODO(3b): slice, view as the dtype (getattr(torch, m["dtype"])), view as the shape.
    result = []
    for item in meta:
        start = item["offset"]
        end = start + item["nbytes"]
        raw = buf[start:end]
        dtype = getattr(torch, item["dtype"])
        tensor = raw.view(dtype).view(item["shape"])
        result.append((item["name"], tensor))
    return result


# ---------------------------------------------------------------------------------------------- TODO 4 (15 min)
def apply_update(
    engine, send_all, version: int, mode: str = "wait", rec: dict | None = None
) -> dict:
    """Drive one weight update through the engine's RPCs: engine.call(name, **kwargs). Available:
         pause(mode=...)  begin_update(version=...)  reset_prefix_cache()  finish_update(version=...)  resume()
       and send_all(rec), which streams every bucket (gather, cast, pack, transfer, load) and adds its phases to rec.
    Record rec["sync.pause"], ["sync.begin"], ["sync.reset"], ["sync.finish"], ["sync.resume"] and ["sync.e2e"]
    (seconds, now() from d16_common). Keep the returned dicts of pause and finish_update as rec["pause_info"] and
    rec["finish_info"]. GUIDE §4 / P8: which order makes the update atomic for every request, and which call
    keeps a cached prompt from being served with K/V computed by the old weights?
    """
    # TODO(4a): the six steps, in order, each timed.
    if rec is None:
        rec = {}
    update_start = now()

    with timer(rec, "sync.pause"):
        rec["pause_info"] = engine.call(
            "pause", mode=mode
        )  # pause the engine generation
    # and then begin the update
    with timer(rec, "sync.begin"):
        engine.call("begin_update", version=version)
    send_all(rec)

    with timer(rec, "sync.reset"):
        rec["dropped_prefix_entries"] = engine.call(
            "reset_prefix_cache"
        )  # reset the old prefix cache

    with timer(rec, "sync.finish"):
        rec["finish_info"] = engine.call("finish_update", version=version)

    with timer(rec, "sync.resume"):
        engine.call("resume")

    rec["sync.e2e"] = now() - update_start
    return rec
