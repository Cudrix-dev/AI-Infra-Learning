# Day 16: training → rollout weight sync (FSDP2 trainer on 2 GPUs → a separate inference process)

Guide: [day16/GUIDE.md](../../day16/GUIDE.md). Notes template: [day16/notes.md](../../day16/notes.md). System figure: [day16/assets/d16_weight_sync_system.svg](../../day16/assets/d16_weight_sync_system.svg).

A 2-rank FSDP2 trainer (FP32 master weights, separate q/k/v and gate/up, tied embedding) streams its weights into a toy inference engine in its own process (BF16, fused `qkv_proj` / `gate_up_proj`, KV cache, prefix cache, greedy decode, weight versions). Three transports: a 2-rank NCCL weight-update group, CUDA IPC of the trainer's GPU bucket, and a shared-memory host bucket (pageable or page-locked). Nothing beyond torch is installed: vLLM, verl and OpenRLHF are only **read**, from pinned shallow clones (`setup_sources.sh`). Tested with torch **2.14.1+cu130**, Python 3.12, 2 × A100-SXM4-40GB (NV12).

## Files

| File | What it is |
| --- | --- |
| `my_sync.py` | **YOU WRITE**: TODO 1 `load_weights`, TODO 2 `stream_gather`, TODO 3 `pack_bucket` / `unpack_bucket`, TODO 4 `apply_update`. Stubs make the tools exit 3. |
| `sync_ref.py` | the reference for the four TODOs, the name/layout table (`STACKED`, `RENAMES`), `unit_gather` (one all-gather per FSDP unit) and the control hooks |
| `d16_model.py` | `TrainerLM` and `InferLM` (the two layouts of one Llama-style model), the 3 sizes S / M / L, the per-mode Markov language, trainer-side greedy decoding and teacher-forced log-probs |
| `engine.py` | the engine: requests, KV cache, prefix cache, the update protocol (pause / begin / load / reset / finish / resume), the receive side of every transport, sleep / wake_up; `EngineClient` runs it as a separate process |
| `transports.py` | the send side (`Sender`) of `shm_pageable`, `shm_pinned`, `ipc`, `ipc_same`, `nccl`, bucketed or per tensor |
| `d16_controls.py` | the five negative controls and which check must catch each |
| `d16_common.py` | the phase names (`PHASES`) and table, synchronized timers, digests, memory, host info (reuses Day 15's `rl_common`) |
| `sync_main.py` | the torchrun driver: `--stage semantic` (Exp 3 + 4) and `--stage timing` (Exp 2 + 5) |
| `check_layout.py` | single-GPU unit checks of the TODOs and the engine |
| `gather_probe.py` | Exp 1: placements, keys, whole vs streamed gathers (peak memory, time) |
| `transport_bench.py` | Exp 2: host copies, CUDA IPC open / read / lifetime, NCCL broadcast vs size |
| `summarize.py` | the tables of one session into `summary.md` |
| `find_symbols.py` | file:line of the Block 3 stops in the installed torch and the pinned checkouts |
| `setup_sources.sh` | shallow clones of vLLM v0.33.0, verl v0.9.1, OpenRLHF v0.11.2 into `/workspace/src` (read only) |
| `run_server_once.sh` | every stage, checked, archived with a SHA256SUMS manifest |
| `download_results.ps1` | download + verify the archive on Windows |

## Commands

From the project root on the server (`source .venv/bin/activate` first):

```bash
python experiments/day16_weight_sync/check_layout.py --impl mine --tests load       # TODO 1
python experiments/day16_weight_sync/check_layout.py --impl mine --tests bucket     # TODO 3
python experiments/day16_weight_sync/check_layout.py --impl mine --tests protocol   # TODO 4
torchrun --standalone --nproc_per_node 2 experiments/day16_weight_sync/sync_main.py --impl mine --stage semantic --quick   # TODO 2 + all
torchrun --standalone --nproc_per_node 2 experiments/day16_weight_sync/sync_main.py --stage semantic --controls qkv_order
torchrun --standalone --nproc_per_node 2 experiments/day16_weight_sync/sync_main.py --stage timing --size L --transports nccl,ipc
RID=day16_$(date -u +%Y%m%dT%H%M%SZ)_mine; nohup bash experiments/day16_weight_sync/run_server_once.sh "$RID" --impl mine --core > /workspace/$RID.log 2>&1 &
```

From Windows, after the run:

```powershell
experiments/day16_weight_sync/download_results.ps1 -Remote root@<host> -Port <port> -RunId <RID>
```

## Runner modes and exit codes

| Mode | Stages |
| --- | --- |
| `--quick` | environment, compile, todos, check_layout, figures, semantic `--quick` (nccl, no controls), timing S (nccl) |
| `--core` | everything required: + symbols, gather (L), bench, semantic (3 transports, 5 controls, in-flight), timing S / M / L (5 transports), per-tensor M, split placement L, `--lockstep none` L |
| `--full` (also the default without a mode flag) | `--core` + optional: bucket sizes 16 / 64 / 1024 MiB (L, nccl), a semantic run with pause mode `keep` |

`--impl mine` makes check_layout and every sync use `my_sync.py`; the controls' planted bugs always come from the reference hooks. While TODOs remain, the runner stops after `todos` + `check_layout` with exit code 3 and still writes the archive.

Exit codes: 0 every check passed (a control passes when its planted bug is **detected** by the check named in `d16_controls.py`), 1 a check failed or a stage raised, 3 TODOs left. `torchrun` reports a failed rank as exit 1; `--check-todos` runs without torchrun so that the 3 survives.

## Measurement rules used here

- Every phase timer synchronizes its device before and after (`d16_common.timer`), so the phases are **serial**: their sum is close to `sync.e2e`. A pipelined implementation (double buffering, as in vLLM's `packed_nccl_broadcast_producer` or verl's NCCL checkpoint engine) would overlap them; that is not measured here.
- Trainer-side phases are timed on trainer rank 0. Engine-side phases (`h2d`, `nccl_recv`, `load`) are timed inside the engine and returned with each ack. `sync.wait` is the sender's wall time waiting for the ack ([derived]: engine work + one pipe round trip).
- Timing runs use random-init weights and one optimizer step before every timed sync, so every sync moves new bytes. Warmup syncs (`--warmup`, default 1) are excluded; tables show the median, min and max of `--repeats` (default 3).
- No full tensors are written to disk: digests (SHA-256 of the bytes, 16 hex digits) stand in for them.
- Memory: the torch allocator per process (`memory_allocated` / `reserved` / peak) and `nvidia-smi --query-compute-apps` per PID, which also counts each CUDA context.

## Deviations from vLLM / verl / OpenRLHF (on purpose)

- **One engine, one GPU, no tensor parallelism.** vLLM's `weight_loader` also slices each shard for its TP rank; here TP = 1, so only the stacked-shard offsets matter.
- **Serial phases.** No double buffer, no overlap of gather and transfer (see above).
- **Prefix cache.** A dict from prompt to (K/V, last logits, version), not paged blocks; the invalidation question is the same.
- **The engine's control channel** is a `torch.multiprocessing` Pipe, not Ray or an HTTP endpoint; the RPC names follow vLLM's (`pause_generation`, `update_weights`, `reset_prefix_cache`, `finish_weight_update`).
