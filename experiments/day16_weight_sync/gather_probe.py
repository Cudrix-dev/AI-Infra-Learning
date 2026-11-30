"""Day 16 - who holds what, and what a full gather costs (GUIDE §1, Exp 1). torchrun, 2 ranks, no engine.

    torchrun --standalone --nproc_per_node 2 experiments/day16_weight_sync/gather_probe.py --size L

  placements   for a few parameters: the DTensor placement, global shape, local shape and local rows on each rank
               (FSDP2 = Shard(0) over the 2-rank mesh: rank r owns rows [r * ceil(R/2), ...)).
  equal        full_tensor() == redistribute([Replicate()]).to_local() == the concatenation of both local shards.
  keys         named_parameters() vs state_dict() vs get_model_state_dict(): how many keys, is the tied tensor
               listed twice, which ranks get tensors, on which device, as DTensor or plain tensor.
  strategies   peak GPU memory above the sharded baseline, time, and rank-0 host RSS growth for
                 whole_gpu    get_model_state_dict(full_state_dict=True)                    every rank, every tensor
                 whole_cpu    get_model_state_dict(full_state_dict=True, cpu_offload=True)  rank 0 only, on the host
                 per_tensor   stream_gather(bucket 0): one full FP32 tensor at a time, BF16 on rank 0
                 per_bucket   stream_gather(256 MiB): a bucket of BF16 on rank 0 at a time
                 per_unit     module.unshard() per FSDP unit (one all-gather per block)
               The prediction to check is GUIDE P2.
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "day07_fsdp2"))

from d16_common import MiB, dump_json, env_summary, host_rss_mib  # noqa: E402
from d16_model import PRESETS, TrainerLM  # noqa: E402
import sync_ref  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--size", default="L", choices=tuple(PRESETS))
    p.add_argument("--strategies", default="whole_gpu,whole_cpu,per_tensor,per_bucket,per_unit")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", device_id=dev, timeout=datetime.timedelta(minutes=10))
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    from torch.distributed.tensor import DTensor, Replicate

    from fsdp_setup import apply_fully_shard, broadcast_module_state

    cfg = PRESETS[a.size]
    torch.manual_seed(0)
    with torch.device(dev):
        model = TrainerLM(cfg)
    broadcast_module_state(model)
    apply_fully_shard(model, "block")
    out = {"size": a.size, "n_params": cfg.n_params(), "fp32_mib": cfg.n_params() * 4 / MiB, "world": world}
    if rank == 0:
        out["env"] = env_summary()
        print(f"gather_probe: size {a.size}, {cfg.n_params() / 1e6:.1f} M params = {out['fp32_mib']:.0f} MiB FP32, "
              f"{world} ranks", flush=True)

    # ---------------------------------------------------------------- placements: who holds what
    rows = []
    names = ["embed.weight", "blocks.0.attn.q_proj.weight", "blocks.0.attn.k_proj.weight", "blocks.0.attn_norm.weight",
             "norm.weight"]
    params = dict(model.named_parameters())
    for n in names:
        q = params[n]
        loc = q.to_local()
        R = q.shape[0]
        start = rank * ((R + world - 1) // world)
        rows.append({"name": n, "rank": rank, "placements": str(q.placements), "global": list(q.shape),
                     "local": list(loc.shape), "rows": [start, start + loc.shape[0]], "local_mib": loc.numel() * 4 / MiB})
    allrows = [None] * world
    dist.all_gather_object(allrows, rows)
    if rank == 0:
        print("\nPLACEMENTS (FSDP2 fully_shard per block + root)")
        for r in sorted(sum(allrows, []), key=lambda x: (names.index(x["name"]), x["rank"])):
            print(f"  {r['name']:32s} rank {r['rank']}: {r['placements']:12s} global {r['global']} -> local "
                  f"{r['local']} rows [{r['rows'][0]}, {r['rows'][1]}) {r['local_mib']:.2f} MiB")
        out["placements"] = sum(allrows, [])

    # ---------------------------------------------------------------- full_tensor == redistribute == cat(shards)
    q = params["blocks.0.attn.k_proj.weight"]
    full = q.full_tensor()
    red = q.redistribute(q.device_mesh, [Replicate()]).to_local()
    shards = [torch.empty_like(q.to_local()) for _ in range(world)]
    dist.all_gather(shards, q.to_local().contiguous())
    cat = torch.cat(shards)[: q.shape[0]]
    eq = bool(torch.equal(full, red) and torch.equal(full, cat))
    if rank == 0:
        print(f"\nEQUAL full_tensor() == redistribute([Replicate()]).to_local() == cat(local shards): {eq}")
    out["equal"] = eq
    del full, red, shards, cat

    # ---------------------------------------------------------------- keys
    sd_plain = model.state_dict()
    np_names = [n for n, _ in model.named_parameters()]
    sd_full = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    k = {"named_parameters": len(np_names), "state_dict": len(sd_plain), "dcp_full_cpu": len(sd_full),
         "tied_in_named_parameters": "lm_head.weight" in np_names, "tied_in_state_dict": "lm_head.weight" in sd_plain,
         "state_dict_types": sorted({type(v).__name__ for v in sd_plain.values()}),
         "dcp_full_cpu_devices": sorted({str(v.device) for v in sd_full.values()}),
         "dcp_full_cpu_types": sorted({type(v).__name__ for v in sd_full.values()}),
         "dcp_tie_same_object": bool(sd_full and sd_full["lm_head.weight"].data_ptr() == sd_full["embed.weight"].data_ptr())}
    keys = [None] * world
    dist.all_gather_object(keys, k)
    if rank == 0:
        print("\nKEYS")
        for r, kk in enumerate(keys):
            print(f"  rank {r}: named_parameters {kk['named_parameters']} (tied head listed: "
                  f"{kk['tied_in_named_parameters']}), state_dict {kk['state_dict']} (tied head listed: "
                  f"{kk['tied_in_state_dict']}, types {kk['state_dict_types']}), get_model_state_dict(full, cpu_offload) "
                  f"{kk['dcp_full_cpu']} keys on {kk['dcp_full_cpu_devices']} as {kk['dcp_full_cpu_types']}, "
                  f"tied entries one tensor: {kk['dcp_tie_same_object']}")
        out["keys"] = keys
    del sd_plain, sd_full
    _ = DTensor  # (imported for readers: every parameter above is one)

    # ---------------------------------------------------------------- strategies
    def run(name):
        if name == "whole_gpu":
            sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True))
            n = sum(v.numel() for v in sd.values())
            del sd
            return n
        if name == "whole_cpu":
            sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
            n = sum(v.numel() for v in sd.values())
            out.setdefault("rss_after_whole_cpu", {})[rank] = host_rss_mib()
            del sd
            return n
        if name in ("per_tensor", "per_bucket"):
            bb = 0 if name == "per_tensor" else 256 * MiB
            n = 0
            for b in sync_ref.stream_gather(model, bb, torch.bfloat16, rank):
                n += sum(t.numel() for _, t in b if t is not None)
            return n
        n = 0
        for _, t in sync_ref.unit_gather(model, torch.bfloat16, rank):
            n += t.numel()
        return n

    res = []
    for s in [x for x in a.strategies.split(",") if x]:
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        rss0 = host_rss_mib()
        dist.barrier()
        t0 = time.perf_counter()
        n = run(s)
        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated(dev) - base
        # whole_cpu: RSS while its dict is alive (read inside run()); the others: RSS after the run. (The first
        # version used whole_cpu's number for every later strategy: pre-test bug, GUIDE Appendix B.)
        rss1 = out["rss_after_whole_cpu"][rank] if s == "whole_cpu" else host_rss_mib()
        r = {"strategy": s, "rank": rank, "seconds": dt, "peak_above_sharded_mib": peak / MiB, "elements_on_rank": n,
             "rss_growth_mib": rss1 - rss0}
        rr = [None] * world
        dist.all_gather_object(rr, r)
        if rank == 0:
            res += rr
            print(f"\nSTRATEGY {s}:")
            for x in rr:
                print(f"  rank {x['rank']}: {x['seconds'] * 1e3:8.1f} ms, peak GPU memory above the sharded baseline "
                      f"{x['peak_above_sharded_mib']:8.1f} MiB ({x['peak_above_sharded_mib'] / out['fp32_mib']:.2f} x the "
                      f"FP32 model), elements returned {x['elements_on_rank'] / 1e6:.1f} M, host RSS growth "
                      f"{x['rss_growth_mib']:.0f} MiB", flush=True)
    out["strategies"] = res
    if rank == 0:
        biggest = max(p.numel() for p in model.parameters()) * 4 / MiB
        out["largest_param_fp32_mib"] = biggest
        print(f"\n[derived] largest single parameter (FP32): {biggest:.1f} MiB; whole FP32 model {out['fp32_mib']:.0f} MiB")
        dump_json(a.json, out)
        print(f"\nGATHER_PROBE (size {a.size}): {'PASSED' if eq else 'FAILED'}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return 0 if eq else 1


if __name__ == "__main__":
    sys.exit(main())
