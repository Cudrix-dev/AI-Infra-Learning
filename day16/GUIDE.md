# Day 16: training → rollout weight sync (FSDP2 trainer on 2 GPUs → a separate inference process)

> **Status, 2026-11-30 [measured].** The server `ref` and `mine` core runs (`day16_20261130T122642Z_ref` and `day16_20261130T122642Z_mine`) both exited 0 and passed all 16 required stage checks on 2 × A100-SXM4-40GB (NV12). Both archive hashes and all 62 manifest entries per run were verified. See [Appendix C](#appendix-c-personal-server-runs-2026-11-30-measured) and the completed [notes.md](notes.md). The November 28 baseline and development history are in [Appendix A](#appendix-a-server-pre-test-assistant-run-2026-11-28-pre-test) and [Appendix B](#appendix-b-failed-development-runs-and-the-fixes-pre-test).

## Required to close Day 16 (about 4 h including the run)

| # | You can explain | Evidence | Where |
| --- | --- | --- | --- |
| 1 | **Sharded → full.** What each FSDP2 rank holds, what `full_tensor()` and `get_model_state_dict(full_state_dict, cpu_offload)` return on each rank, and the peak memory of a whole-model gather vs a per-tensor or per-bucket stream | `gather.log` (placements, keys, 5 strategies) | §1, TODO 2 |
| 2 | **Layout conversion.** The name/layout table from separate q/k/v + FP32 to fused `qkv_proj` + BF16, the tied head, which mistakes a shape check catches and which it cannot | `check_layout --impl mine --tests load` PASSED; the mapping table in notes §4 | §2, TODO 1, Stop 4 |
| 3 | **Transports, timed per phase.** Host (pageable vs pinned), CUDA IPC (same GPU, peer GPU, handle lifetime), NCCL broadcast over its own group, bucketed vs per tensor; which phase dominates at which size | `bench.log`, `timing_{S,M,L}.log`, `timing_M_pt.log`, `summary.md` | §3, TODO 3 |
| 4 | **Inference-side state.** Why an update needs pause → begin → load → reset → finish → resume, what wait / abort / keep do to requests in flight, and why the prefix cache must be dropped | `check_layout --tests protocol` PASSED; `semantic.log` `CHECK inflight` (3 modes) | §4, TODO 4, Stop 5 |
| 5 | **Placement and memory.** The measured memory of every process in the colocated and split layouts, and what sleep levels 1/2 free | `timing_L.log`, `timing_L_split.log` memory lines and `SLEEP` | §5 |
| 6 | **Test power and the BF16 gap.** Whether the greedy test can distinguish a no-op sync; the FP32-trainer vs BF16-engine log-prob gap for the same weight version, near-tie flips, and what that means for Day 15's ratio | `semantic.log` power curve + `LOGPROB GAP`; `semantic_small.log` | §6 |
| 7 | **Negative controls.** Five planted sync bugs, the check that catches each, and which ones the greedy check alone misses | `semantic.log`, `semantic_small.log` `VERDICT` lines | §7 |

**Done means**

- [ ] P1–P12 predicted in notes §1 *before* opening the answers. Notes §1 records the predictions made during tutoring and which questions had only a partial prediction.
- [x] `my_sync.py` TODO 1–4 written and all 24 `check_layout.py --impl mine` checks passed on the server.
- [x] `ref` and `mine` finished with exit 0 and `CORE_SUCCESS.txt`. Downloaded archives and manifests verified.
- [x] Instance stop confirmed in the Vast console (container 63320827, confirmed by you on 2026-11-30). The local logs show both GPUs idle after the run.
- [x] Notes §2–§7 filled with measured results, §8 contains the Block 3 map, and §9 answers the seven Questions.

**Optional (not needed to close the day):** P13–P14; the full-mode stages (bucket sizes 16 / 64 / 1024 MiB; a semantic run with pause mode `keep` for the main sync); Block 3 Stop 7 (OpenRLHF). Reading only: vLLM's real `update_weights` path end to end, sleep mode's CuMem allocator, multi-engine broadcast, TP > 1 on the engine side.

**Scope on purpose.**

- **Hardware.** One host, 2 × A100-SXM4-40GB with NV12. The trainer is 2 ranks (FSDP2, one process per GPU). The engine is a third process, colocated on `cuda:1` by default.
- **Models.** Our own Llama-style decoder (RMSNorm, RoPE, GQA, SwiGLU, tied embedding) in two layouts: `TrainerLM` (FP32, separate q/k/v and gate/up) and `InferLM` (BF16, fused `qkv_proj` / `gate_up_proj`, KV cache). Sizes S 23.6 M, M 190 M and L 1.15 B parameters.
- **Not included.** No vLLM install (its source is read, not run), no continuous batching or TTFT (Day 17), no `response_mask` or verl update trace (Day 18), no engine-side tensor parallelism, no pipelined (overlapped) transfer. The toy engine decodes greedily, one request group at a time.

---

## Time budget and cut order

| Block | README budget | Required | Optional |
| --- | --- | --- | --- |
| 1 Design | 30 min | P1–P12, about 3 min each with the numbers given (35 min) | P13–P14 (+10 min) |
| 2 Code | 2 h | Stage 0 read (10 min), TODO 1 loader (35), TODO 3 buckets (20), TODO 4 protocol (15), TODO 2 gather (25), controls (15): 2 h | — |
| 3 Read | 1 h | Stops 1–6 (50 min) + 10 min for notes §8 | Stop 7 (+10 min) |
| 4 Run + summarize | 30–60 min | upload (5), run `--impl mine --core` (about 9 min on the pre-test host), download + stop (5), notes §2–§7 (30) | full mode, `--full` (+3 min of run time) |

The required total is about 4 h 15 min.

**Cut order if you run out of time:**

1. Run with `--core`, not the full mode.
2. Drop Stop 7, P13–P14.
3. Drop the Exp 5 split-placement discussion (keep its numbers in notes §6).
4. Run the server with `--impl ref` and defer the `--impl mine` rerun. TODO 1, 3 and 4 must still pass `check_layout.py --impl mine` on the server.

---

## What is new today (and what you already have)

You already have: FSDP2 and DTensor (Day 07: `fully_shard`, `Shard(0)`, unshard/reshard per unit), NCCL collectives and their bandwidth (Days 02–04), BF16 vs FP32 numerics (Day 09), the actor–learner loop with `policy_version`, digests and the PPO ratio (Day 15). Day 15 moved a 36 KB policy through Ray's object store; today the same "publish new weights" step moves 45 MiB to 2.2 GiB, out of a *sharded* trainer, into a model with a *different layout*, in a process that keeps *state computed with the old weights*.

New today:

- **Two layouts of one model.** The trainer's parameters are not the engine's parameters. A converter must rename, fuse, cast and respect the tie, and some mistakes are invisible to shape checks.
- **Three ways to move GPU bytes between processes.** Through host memory, by mapping the other process's GPU memory (CUDA IPC), or with a collective over a group made for this purpose.
- **An engine is a state machine.** Weights, KV cache, prefix cache and in-flight requests must change together, and every token must say which version produced it.
- **Equal is not identical.** A BF16 engine and an FP32 trainer with bit-identical BF16 weights still disagree on log-probs and on near-tie tokens. A test must be designed to see bugs through that noise.

---

## Concept map

| Concept | Class | Taught at | Exercised by |
| --- | --- | --- | --- |
| DTensor `Shard(0)`, `to_local`, `full_tensor`, `redistribute` | required | §1 P1, Stop 1 | `gather.log` placements, `EQUAL`; TODO 2 |
| `get_model_state_dict` + `StateDictOptions(full_state_dict, cpu_offload)` | required | §1 P1–P2, Stop 1 | `gather.log` keys, `whole_cpu` |
| Whole-model gather vs per-tensor / per-bucket / per-unit streaming | required | §1 P2 | `gather.log` strategies |
| Name and layout conversion, stacked (fused) parameters | required | §2 P3, Stop 4 | TODO 1, `check_layout load` |
| Tied embedding (state_dict twice, rebind unties) | required | §2 P4 | `check_layout load`, control `missing_tie` |
| FP32 → BF16 cast | required | §2, §6 | TODO 2 (cast on rank 0), `bf16_visibility` |
| Host transport: pageable vs pinned, shared memory | required | §3 P5 | `bench.log` host table, `shm_pageable` / `shm_pinned` timing |
| CUDA IPC: same GPU, peer GPU, lifetime and ref counting | required | §3 P6, Stop 3 | `bench.log` IPC + lifetime probe, `ipc` / `ipc_same` |
| NCCL weight-update group, bucketed broadcast | required | §3 P5, Stops 5–7 | `nccl` timing, `bench.log` broadcasts |
| Bucketed vs per-tensor transfer | required | §3 Q3, P13 | `timing_M_pt`, `bench.log` many-vs-one |
| Pipelined / double-buffered transfer | reading-only | §3, Stops 5–6 | — |
| Update protocol and atomicity, weight versions per token | required | §4 P7, Stop 5 | TODO 4, `check_layout protocol` |
| Prefix / KV cache invalidation | required | §4 P8 | control `skip_cache_reset` |
| In-flight requests: wait / abort / keep | required | §4 P7 | `CHECK inflight` |
| Colocated vs split placement, measured memory budget | required | §5 P9 | `timing_L`, `timing_L_split` |
| Sleep / offload levels 1 and 2 | optional | §5 P14 | `SLEEP` lines in `timing_L.log` |
| Test power (outputs must differ before the sync) | required | §6 P10 | `power` curve and `CHECK power` |
| BF16 vs FP32 log-prob gap, near-tie argmax flips, the ratio at lag 0 | required | §6 P12 | `LOGPROB GAP` |
| Rollout importance-sampling correction (TIS) | reading-only | §6 Q6, Stop 6 pointer | — |
| Negative controls and their detecting checks | required | §7 P11 | `VERDICT` lines in both semantic logs |

---

## Read this first: the host and the processes

![Day 16 system: two trainer ranks, the engine process, the three transports and the update protocol](assets/d16_weight_sync_system.svg)

- **Trainer**: `torchrun --nproc_per_node 2`. Rank r on `cuda:r`, FSDP2 `fully_shard` per block + root (Day 07's `apply_fully_shard(model, "block")`). FP32 master weights, AdamW, BF16 autocast for the forward.
- **Engine**: spawned by trainer rank 0 with `torch.multiprocessing` (`spawn`), on `cuda:1` (`cuda:0` for `ipc_same`). Before it creates its model it removes `RANK`, `WORLD_SIZE`, `MASTER_ADDR` … from its environment: it is not a trainer rank and must never join the trainer's default group.
- **Control channel**: a Pipe. Rank 0 sends `(command, kwargs)`, the engine replies with a dict (or a traceback). Tensors in kwargs travel the torch way: CPU tensors in shared memory as a file descriptor, CUDA tensors as an IPC handle.
- **Lockstep**: every bucket needs an all-gather on *both* trainer ranks, but only rank 0 talks to the engine. After each bucket the ranks meet in a **gloo** (CPU) barrier. Without it (`--lockstep none`), rank 1 runs ahead into the next all-gather and waits inside an NCCL kernel on the GPU it shares with the engine.

Record the topology with every run (`environment.log`): `nvidia-smi topo -m` (NV12 here), `cat /sys/fs/cgroup/cpu.max` (30.72 CPUs on the pre-test host), `/dev/shm` (62 GB). Compare timings only within one host.

## Files

See [experiments/day16_weight_sync/README.md](../experiments/day16_weight_sync/README.md) for every file and command. The ones you edit or read most: `my_sync.py` (you), `sync_ref.py` (reference), `engine.py`, `transports.py`, `sync_main.py`.

---

## Block 1: Design (35 min). Predict first, then open the answer

Write each prediction in notes §1 before you open its answer. The question and answer tables use the November 28 pre-test host. Compare the November 30 measurements in [notes.md](notes.md) and [Appendix C](#appendix-c-personal-server-runs-2026-11-30-measured).

### §1 Sharded → full weights: who holds what, and what a gather costs

FSDP2 turns every parameter into a DTensor with placement `Shard(0)` over the 2-rank mesh. Rank r stores rows $[r \lceil R/2 \rceil, \min(R, (r+1) \lceil R/2 \rceil))$ of an $R$-row parameter. `p.full_tensor()` is an all-gather on the default group, so both ranks must call it, in the same order, for the same tensor. The engine needs full tensors, in BF16, on one GPU.

**P1.** Size L (1.15 B parameters, 4,378 MiB in FP32). (a) What do rank 0 and rank 1 hold of `embed.weight` [32000, 2048]: which rows, how many MiB? (b) `named_parameters()` lists 218 tensors. How many keys does `model.state_dict()` have, and of which type? (c) `get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))`: how many keys on rank 0, how many on rank 1, on which device? Are the two tied entries one tensor?

<details><summary>Answer P1</summary>

Measured in `gather.log` [pre-test]:

- (a) Rank 0 rows [0, 16000), rank 1 rows [16000, 32000), 125 MiB each. The 1-D norms are sharded the same way (1,024 of 2,048 elements each).
- (b) 219 keys, all DTensors: `state_dict()` lists the tied tensor under both names (`embed.weight` and `lm_head.weight`), `named_parameters()` dedups it. `full_tensor()` equals `redistribute(mesh, [Replicate()]).to_local()` and the concatenation of both local shards (`EQUAL … True`).
- (c) Rank 0: 219 plain CPU tensors. Rank 1: **0 keys**. With `full_state_dict` and `cpu_offload`, DCP gathers on every rank but keeps the result only on `ranks_only=(0,)` (`state_dict.py:479`, `_state_dict_utils.py:84`). The two tied entries are **two separate CPU copies** (`tied entries one tensor: False`). A sender that walks this dict would gather, copy and send the 250 MiB embedding twice.

</details>

**P2.** Same model. Predict, for rank 0 and rank 1, the peak GPU memory **above the sharded baseline** and the wall time of each gather strategy:

| Strategy | What it does |
| --- | --- |
| `whole_gpu` | `get_model_state_dict(full_state_dict=True)`: every full FP32 tensor on the GPU of every rank |
| `whole_cpu` | the same with `cpu_offload=True` |
| `per_tensor` | `stream_gather(bucket 0)`: one FP32 full tensor at a time, cast to BF16 on rank 0 |
| `per_bucket` | `stream_gather(256 MiB)`: BF16 tensors held until 256 MiB are collected |
| `per_unit` | `module.unshard()` per FSDP unit (one all-gather per block, then the root) |

The largest parameter is the embedding, 250 MiB in FP32.

<details><summary>Answer P2</summary>

| Strategy | rank 0 peak | rank 1 peak | time | note |
| --- | ---: | ---: | ---: | --- |
| `whole_gpu` | 4,628 MiB (1.06×) | 4,628 MiB | 148 ms | the whole FP32 model on **both** GPUs, plus the tied copy |
| `whole_cpu` | 250 MiB | 250 MiB | 3,155 ms (rank 1: 2,664) | GPU peak = one tensor; rank 0 host RSS +4,564 MiB |
| `per_tensor` | 376 MiB | 250 MiB | 89 ms | 250 FP32 + 125 BF16 of the embedding |
| `per_bucket` | 548 MiB | 250 MiB | 90 ms | + the BF16 tensors waiting in the bucket |
| `per_unit` | 523 MiB | 500 MiB | 70 ms | one unit unsharded at a time; the root unit holds the embedding |

[pre-test, `gather.log`]. A streamed gather needs about one largest tensor (plus one bucket on the sender); a whole-model gather needs the whole model on every rank. At 7 B in FP32 (28 GB) the whole gather does not fit next to a trainer on a 40 GB GPU; the stream does. The streamed strategies grow rank 0's host RSS by at most 1 MiB. (The first core run reported `whole_cpu`'s RSS for every later strategy: Appendix B.2.)

</details>

**Question 1.** `whole_cpu` took 3.2 s, `per_tensor` 89 ms, for the same bytes gathered. Where does the extra time go (look at `bench.log`: D2H into pageable memory runs at about 11 GB/s)? If the destination is a BF16 engine on a GPU, which of the five would you use, and what would you change in it? When is `cpu_offload=True` still the right tool?

### §2 Layout and name conversion

The trainer and the engine compute the same function with different parameter layouts ([`d16_model.py`](../experiments/day16_weight_sync/d16_model.py) docstring):

| Trainer (`TrainerLM`, FP32) | Engine (`InferLM`, BF16) | How |
| --- | --- | --- |
| `embed.weight` [V, d] | `embed.weight` [V, d] | copy + cast |
| `blocks.i.attn_norm.weight` [d] | `layers.i.attn_norm.weight` | rename |
| `blocks.i.attn.q_proj.weight` [H·hd, d] | `layers.i.qkv_proj.weight` rows $[0, H \cdot hd)$ | stacked, shard `q` |
| `blocks.i.attn.k_proj.weight` [KV·hd, d] | `layers.i.qkv_proj.weight` rows $[H \cdot hd, (H+KV) \cdot hd)$ | stacked, shard `k` |
| `blocks.i.attn.v_proj.weight` [KV·hd, d] | `layers.i.qkv_proj.weight` rows $[(H+KV) \cdot hd, (H+2KV) \cdot hd)$ | stacked, shard `v` |
| `blocks.i.attn.o_proj.weight` [d, H·hd] | `layers.i.o_proj.weight` | rename |
| `blocks.i.mlp.gate_proj.weight` [F, d] | `layers.i.gate_up_proj.weight` rows $[0, F)$ | stacked, shard `gate` |
| `blocks.i.mlp.up_proj.weight` [F, d] | `layers.i.gate_up_proj.weight` rows $[F, 2F)$ | stacked, shard `up` |
| `blocks.i.mlp.down_proj.weight` [d, F] | `layers.i.down_proj.weight` | rename |
| `norm.weight`, `lm_head.weight` (tied) | `norm.weight`, `lm_head.weight` **is** `embed.weight` | skip the head |

vLLM writes the same table as `orig_to_new_stacked` (`llama.py:349`) and turns the shard id into a row offset in `QKVParallelLinear.weight_loader` (`linear.py:1211`, offsets `:1282`). Rope tables are non-persistent buffers: never synced, recomputed.

**P3.** Size S (d = 512, H = 8, KV = 2, hd = 64, F = 1408). `load_weights` checks that each incoming tensor has the shape of its destination slice. Which of these mistakes raise an error, and which load silently? (a) k and v written into each other's rows; (b) every `o_proj` sent transposed; (c) `k_proj` sent transposed; (d) gate and up swapped; (e) an FP32 tensor copied into a BF16 parameter.

<details><summary>Answer P3</summary>

- (a) **silent**: with GQA both slices are [KV·hd, d] = [128, 512].
- (b) **silent**: `o_proj` is [d, H·hd] = [512, 512], square (also at M and L).
- (c) **raises**: [512, 128] does not fit [128, 512] (`check_layout` `shape_error` PASS).
- (d) **silent**: both [F, d].
- (e) **correct, silently**: `copy_` casts (round to nearest even), exactly what `.to(torch.bfloat16)` would give, so the digests still match.

Three of the five are shape-valid. That is why the semantic stage compares a SHA-256 digest of every engine tensor with an independent reference conversion, and why `qkv_order` and `transpose` are negative controls (§7).

</details>

**P4.** The engine's `lm_head.weight` is the same `Parameter` object as `embed.weight`. Your loader receives `embed.weight` and runs `model.embed.weight = nn.Parameter(w)` instead of `copy_`. After the update: which tensor does the output layer use, what does `state_dict()` show for the two keys, and which check catches it?

<details><summary>Answer P4</summary>

The module attribute `embed.weight` now points at the new tensor, but `lm_head.weight` still points at the **old** Parameter: the input embedding is v1, the output head stays v0. `state_dict()` shows two different tensors, so `lm_head.weight`'s digest fails, and `tie_ok()` (same `data_ptr`) fails. This is control `missing_tie`. Rebinding also changes the address of every rebound parameter, which breaks anything that captured it (CUDA Graphs, the KV-cache kernels of a real engine). The loader writes **in place** with `copy_` into the existing tensor or a `narrow()` view of it (`check_layout` `in_place`).

</details>

**Question 2.** vLLM runs the engine with tensor parallelism. With TP = 2, `QKVParallelLinear` on TP rank 1 holds the second half of the q heads and the second half of the kv heads, stacked q | k | v locally. For size L (H = 16, KV = 4, hd = 128), which rows of the trainer's full `q_proj` and `k_proj` end up on TP rank 1, and at which local row offsets? What changes when KV < TP (say KV = 1)? Read `linear.py:1211`–`:1288` to check.

### §3 Transports, each phase timed

One sync of size L moves 2,189 MiB of BF16 in 9 buckets of 256 MiB. Each bucket: gather (all-gather of FP32 shards, both ranks) → cast (FP32 → BF16, rank 0) → pack (copy into the GPU bucket at 256 B-aligned offsets) → transfer → load (copy into the engine's parameter slices). The transports:

| Transport | Transfer step | One-time setup |
| --- | --- | --- |
| `shm_pageable` | D2H into a `/dev/shm` bucket (trainer), H2D out of it (engine) | `share_memory_()`; the engine gets a file descriptor |
| `shm_pinned` | the same, both processes `cudaHostRegister` the pages | register 256 MiB: 32 ms |
| `ipc` | the engine reads the trainer's GPU bucket directly (peer read over NVLink) | `reduce_tensor` → handle, opened once |
| `ipc_same` | the same, engine on the trainer's GPU | — |
| `nccl` | one broadcast per bucket, group {trainer rank 0, engine} | `TCPStore` + `ProcessGroupNCCL` + one warmup broadcast |

`bench.log` [pre-test], at 256 MiB: D2H pageable 11.3 GB/s, into unregistered shm 15.2, pinned 20.3, registered shm 23.5; H2D pageable 14.4, pinned 23.8, registered shm 25.0; IPC peer read 257 GB/s (same GPU 659); NCCL broadcast 239 GB/s.

**P5.** For size L with 256 MiB buckets, predict for each transport the time of the transfer phases (d2h + h2d, or nccl, or the read inside load) per sync, and the end-to-end time `sync.e2e`. Which phase dominates for the fast transports? Then do the same for size S (45 MiB, one bucket, 74 tensors).

<details><summary>Answer P5</summary>

Medians of 3 timed syncs after 1 warmup, in ms [pre-test, `timing_L.log`]. Size L, 9 buckets of 256 MiB.

| Transport | gather | cast + pack | d2h | h2d | nccl | load | wait | e2e | GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `shm_pageable` | 125.5 | 21.7 | 166.3 | 192.1 | | 17.0 | 212.8 | 546.3 | 4.2 |
| `shm_pinned` | 118.0 | 16.7 | 100.3 | 92.8 | | 14.8 | 109.7 | 357.3 | 6.4 |
| `ipc` | 88.4 | 17.0 | | | | 24.3 | 26.6 | 144.9 | 15.9 |
| `ipc_same` | 83.5 | 16.9 | | | | 15.9 | 18.2 | 130.6 | 17.6 |
| `nccl` | 88.7 | 17.0 | | | 10.1 | 15.2 | 19.1 | 147.5 | 15.6 |

- **The transfer phases follow the microbenchmarks** [derived from `bench.log`, 2,295 MB per sync]. Registered shm: D2H at 23.5 GB/s is 98 ms and H2D at 25.0 GB/s is 92 ms; measured 100 and 93. Unregistered shm: D2H at 15.2 GB/s is 151 ms and H2D at 14.4 GB/s is 159 ms; measured 166 and 192. NCCL at 239 GB/s is 9.6 ms; measured 10.1. The IPC peer read at 257 GB/s is 8.9 ms; the peer `load` minus the same-GPU `load` is 8.4 ms.
- **How the phases add up.** The engine's `h2d` and `load` run inside the sender's `wait`, so e2e ≈ pause + gather + cast + pack + d2h + wait + reset + finish. For `shm_pageable` that sum is 527 of 546 ms; for `nccl` it is 135 of 148 ms. The remaining 12–19 ms is the per-bucket gloo barrier and the RPC round trips [derived].
- **The gather dominates the fast transports**: 84–89 ms of 131–148 ms, about 60 %. The NCCL transfer is 7 %. Going faster means overlapping bucket k + 1's gather with bucket k's transfer (two buckets, reading-only today) or gathering fewer bytes, not a faster wire.
- **A second run moved one transport.** In the full-mode run on the same host `shm_pinned` took 451 ms (D2H 176 ms instead of 100); the others stayed within 6 % (Appendix A.4).
- **Size S** (`timing_S.log`, 45 MiB, 1 bucket): e2e 58.5 (`nccl`), 59.8 (`shm_pageable`), 63.6 (`ipc_same`), 67.4 (`shm_pinned`), 70.1 (`ipc`) ms. The gather of 74 tensors takes 36–49 ms; every transfer phase is under 10 ms. At this size the transport hardly matters, and the per-tensor all-gathers do. Size M (360 MiB): 145.6, 123.7, 85.8, 80.0 and 77.9 ms in the order of the L table.

</details>

**P6.** Three correctness rules every transport obeys. Say for each what goes wrong without it. (a) The sender calls `torch.cuda.synchronize()` after packing and before telling the engine to read. (b) The sender reuses its bucket only after the engine's ack. (c) For CUDA IPC: the producer deletes its tensor while the engine still holds the handle; what happens to the producer's `memory_allocated`, and can its allocator reuse the block?

<details><summary>Answer P6</summary>

- (a) The pack is asynchronous on the trainer's stream. The engine runs in another process on another stream (or reads the bytes over the host), and CUDA orders nothing across processes for you. Without the sync the engine can read a half-written bucket: random wrong weights, a digest failure on some runs only.
- (b) `unpack_bucket` returns **views** into the bucket; `load_weights` copies out of them. If the sender packs the next bucket before the engine has loaded, the engine copies the next bucket's bytes into this bucket's parameters. The ack is the "consumer done" signal. A pipelined implementation uses two buckets (vLLM's `packed_nccl_broadcast_producer`, verl's NCCL checkpoint engine) for the same reason.
- (c) Lifetime probe [pre-test, `bench.log`]: after the producer's `del`, `memory_allocated` stays 256 MiB; a new 256 MiB allocation takes a **new** block (512 MiB). Only after the consumer drops its tensor **and** the producer calls `torch.cuda.ipc_collect()` does allocated return to 256 (the new tensor); `reserved` stays 512 until `empty_cache()`. The block was kept alive by the ref counter that `reduce_tensor` attached (`reductions.py:347`). Also: the first open of a handle in a consumer on the *other* GPU took 209 ms (it creates a CUDA context on the producer's GPU, 416 MiB in `nvidia-smi`); later opens took 0.3 ms.

</details>

**Question 3.** Per-tensor transfer (OpenRLHF's `_broadcast_param`, one broadcast or one IPC handle per parameter) vs bucketed. `bench.log`: 2048 broadcasts of 128 KiB took 107 ms (52 µs each), one 256 MiB bucket 1.1 ms. Size M sends 146 tensors: 9 per block × 16 blocks, plus the embedding and the final norm (the tied head is not sent). Predict the per-tensor NCCL and IPC e2e for M from these numbers and compare with `timing_M_pt.log`. At what tensor count does per-tensor stop mattering?

### §4 Inference-side state: versions, atomicity, caches, requests in flight

The engine is a state machine: `running` → `paused` → `updating` → `paused` → `running`. Generation is refused unless running; loading is refused unless updating. The update protocol (TODO 4):

1. `pause(mode)`: nothing may decode while the weights are half old, half new.
2. `begin_update(v)`.
3. `send_all(rec)`: every bucket.
4. `reset_prefix_cache()`: every cached prompt K/V was computed with v − 1.
5. `finish_update(v)`: only now does the new version become visible; tokens are tagged v from here on.
6. `resume()`.

Pause modes follow vLLM's `pause_generation` (`core.py:2225`, default `abort`, `clear_cache=True`): **wait** drains the requests in flight with the old weights, **abort** stops them and returns partial outputs, **keep** freezes them and lets them continue after the update.

**P7.** Eight requests (prompt 32 tokens, 48 new tokens) are in flight after 13 tokens (1 from the prefill + 12 decode steps) on v1. The update to v2 arrives. For each mode predict: the versions of each request's tokens, how long the pause takes (in decode steps), how many tokens are wasted, and whether a kept request's continuation equals what v2 would produce from a fresh prefill of the same prefix.

<details><summary>Answer P7</summary>

[pre-test, `semantic.log` `CHECK inflight`, size S, 8 requests × (32 + 48) tokens, update after 13 tokens]

| Mode | Versions of each request's tokens | Pause | Update e2e | Tokens wasted | Kept continuation = fresh v2 prefill? |
| --- | --- | ---: | ---: | ---: | --- |
| `wait` | all 48 on v1 | 35 decode steps, 252.8 ms | 324.4 ms | 0 | — |
| `abort` | 13 on v1, returned as partial outputs and discarded; the retry is 48 on v2 | 0 | 79.3 ms | 104 (8 × 13) | — |
| `keep` | 13 on v1, then 35 on v2 | 0 | 60.8 ms | 0 | no: 8/8 differ |

- `wait` delays the update by the longest request's remaining tokens. With RL response lengths in the thousands this is the main cost of the mode.
- `abort` costs the wasted tokens and their recompute, but every sequence is single-version.
- `keep` is the cheapest, but its 35 v2 tokens were computed on K/V that v1 wrote for the first 45 positions. The sequence comes from neither policy, which is why it differs from a fresh v2 prefill in 8 of 8 requests (Question 4).

</details>

**P8.** Control `skip_cache_reset`: `apply_update` never calls `reset_prefix_cache()`. The 64 eval prompts E were generated before the sync (so they are in the prefix cache with v0 K/V and logits); the 64 prompts F are new. Which prompts are served wrongly after the update, and which checks fail?

<details><summary>Answer P8</summary>

Only the cached ones. [pre-test, `semantic.log`]: E 5/64 identical to the trainer at v1, F 51/64 (the same as the clean case: near-ties only). The cache check fails twice over: 64 prefix entries with version 0 after the update, and cached generation equals uncached on only 4/64 prompts. `greedy_F` passes: a test that uses only fresh prompts never sees this bug. The tokens are still tagged version 1, because the engine's version did change; the version tag says which weights were *loaded*, not which weights *computed* the cached K/V.

</details>

**Question 4.** Day 15 tagged each fragment with one `policy_version`. In `keep` mode one sequence is 13 tokens of v1 and 35 of v2, and the v2 tokens were computed on K/V from v1. Which version (or versions) should the trainer attribute to this sequence when it computes the PPO ratio? What does the engine have to return so the trainer can do this correctly, and why can't a per-sequence tag express it? (vLLM attaches a weight version to outputs: `core.py:147`, `_attach_weight_version`.)

### §5 Colocated vs split placement: a measured memory budget

Colocated (default): the engine shares `cuda:1` with trainer rank 1. Split (`timing_L_split`): one trainer rank alone on `cuda:0`, the engine alone on `cuda:1`. The torch allocator only sees its own process; `nvidia-smi --query-compute-apps` sees every process, **including its CUDA context**, and in a container it shows host PIDs (the harness tells the engine apart by which PID is new).

**P9.** Size L, colocated, `nccl`. Predict for `cuda:1`: trainer rank 1's parameters, gradients, AdamW state and forward+backward peak (batch 4 × 256 tokens, vocab 32,000); the engine's weights, KV cache and receive bucket; and the total `nvidia-smi` shows for both processes. Then: what does the `ipc` transport add, and on which GPU?

<details><summary>Answer P9</summary>

[pre-test, `timing_L.log`, size L colocated, `nccl`]. Allocator numbers are each process's own; `nvidia-smi` includes the CUDA context.

| On `cuda:1` | Allocator, MiB | `nvidia-smi`, MiB |
| --- | --- | ---: |
| trainer rank 1 | params 2,189, grads 2,254, AdamW 4,380, fwd+bwd peak above params 5,807; reserved 12,570 | 16,572 |
| engine | weights 2,189 (BF16, full model), KV cache 24, receive bucket 256; allocated 2,503, reserved 2,504 | 3,644 |
| both | | 20,216 of 40,960 |

- **Arithmetic** [derived]: 1,147.8 M parameters × 4 B / 2 ranks = 2,189 MiB of FP32 parameters per rank, the same again for gradients, and twice that for AdamW's two states. The engine needs 1,147.8 M × 2 B = 2,189 MiB, the whole model on one GPU. The measured gradients are 65 MiB above the parameters [not isolated].
- **Above the allocators.** The engine shows 3,036 MiB with the shm transports and 3,644 with NCCL: about 530 MiB of CUDA context, and about 600 MiB more for the NCCL communicator [derived]. Trainer rank 1 shows 4,002 MiB more than its reserved memory at the budget point: the context, NCCL buffers and allocator growth during the timed syncs [not isolated]. Rank 0 shows 8,422–8,906 MiB because it calls `empty_cache()` in the digest check.
- **`ipc`** needs no receive bucket (2,780 MiB on `cuda:1`), but the engine opens a CUDA context on `cuda:0` to map the trainer's bucket: +416 MiB on trainer rank 0's GPU. Rank 0 holds the 256 MiB send bucket for every transport.
- **Split** (`timing_L_split.log`): one trainer rank holds everything: params 4,379, grads 4,442, AdamW 8,757, fwd+bwd peak 5,739, reserved 24,230 MiB (15,590 in `nvidia-smi` after `empty_cache()`); the engine alone on `cuda:1` shows 3,644. With one rank the "gather" is local (19.5 ms instead of 88.7), so the NCCL sync takes 73.1 ms instead of 147.5.

</details>

**Question 5.** With these numbers, what is the largest model (in parameters) whose trainer (2-rank FSDP2, FP32 + AdamW) and BF16 engine fit together on 2 × 40 GB in the colocated layout? Which term grows fastest? What do sleep levels 1 and 2 free (`SLEEP` lines), what does each cost at wake-up, and why is level 2 fine for RL but not for serving?

### §6 Test power, and the BF16 gap at identical weights

A greedy comparison can detect a no-op sync when the test inputs distinguish v0 from v1 before the update. The semantic stage pretrains the model on a toy language with long, prompt-dependent paths (a per-mode Markov chain, in which the token at position 0 selects the transition table). It then fine-tunes on a variant where 30% of the rows' most likely successors changed. The large-step `power` check requires the v0 engine and v1 trainer to differ before the sync. The small-step stage reports this comparison at the numerical noise floor. The independent digest, tie and cache checks verify the parts of the update that greedy output alone can miss.

Even with bit-identical BF16 weights the engine and the trainer do not compute the same numbers: the trainer recomputes in FP32 without a cache; the engine runs BF16 matmuls, a KV cache and different kernels. Where the trainer's top-1 and top-2 logits are within a few hundredths, greedy decoding may pick the other token, and from there the paths differ. The greedy check therefore allows a divergence only where the trainer's FP32 margin (top-1 minus top-2 logit) is below a near-tie threshold, 0.25 here.

**P10.** Pretrained S model, 64 eval prompts, 48 new tokens. (a) After 1, 4 and 16 fine-tune steps at lr $10^{-3}$, how many of the 64 trainer greedy outputs differ from v0? (b) After **one** step at lr $10^{-5}$ (an RL-sized step)? (c) In that small step, what fraction of the FP32 weights change, and what fraction of their BF16 casts?

<details><summary>Answer P10</summary>

- (a) [pre-test, `semantic.log`] After 1 step 53/64 trainer outputs differ from v0 (2,017 tokens; max $|\Delta \log p|$ on v0's tokens 0.785). After 4 steps 64/64 (2,907; 4.7). After 16 steps 64/64 (2,982; 11.3). The synced v1 is the 16-step model: engine v0 vs trainer v1 differ on 64/64, so `CHECK power` passes with a wide margin.
- (b) [pre-test, `semantic_small.log`] After one step at $10^{-5}$ the trainer's own output changes on 1/64 prompts (7 tokens; max $|\Delta \log p|$ 0.006). Engine v0 vs trainer v1 differ on 7/64 with max 0.040. That is the noise floor: engine v0 vs trainer **v0** already diverge on 8/64, all at near-ties. The greedy check cannot tell a correct sync from no sync here.
- (c) 99.97 % of the FP32 elements changed (Adam moves almost every element by about lr), but only 5.70 % of their BF16 casts. 13 of 74 tensors are bit-identical in BF16, all of them RMSNorm weights (13 of the 17). Those sit near 1.0, where one BF16 step is $2^{-8}$ to $2^{-7}$ (0.004–0.008), far above a $10^{-5}$ update. After 16 steps at $10^{-3}$: 100 % and 98.51 %.

</details>

**P12.** Same weights (the clean v1 sync), the engine's own greedy tokens, teacher-forced in the trainer. Predict: the mean and max of $|\log \pi_{trainer} - \log \pi_{engine}|$ per token; the range of the ratio $\pi_{trainer} / \pi_{engine}$; the fraction of tokens outside PPO's clip range $[0.8, 1.2]$ and outside $[0.99, 1.01]$; how many tokens are not the trainer's argmax, and the trainer's margins there.

<details><summary>Answer P12</summary>

[pre-test, `semantic.log`, clean `nccl` case, 3,072 engine tokens teacher-forced in the trainer]

| Pair | mean | mean abs | p99 abs | max abs |
| --- | ---: | ---: | ---: | ---: |
| trainer FP32 vs engine | +0.00009 | 0.0060 | 0.025 | 0.036 |
| trainer BF16 autocast vs engine | −0.00003 | 0.0032 | 0.036 | 0.056 |
| trainer FP32 vs trainer BF16 autocast | +0.00012 | 0.0059 | 0.025 | 0.042 |

- The ratio $\pi_{trainer} / \pi_{engine}$ spans 0.965 to 1.033. No token is outside $[0.8, 1.2]$; 19.8 % are outside $[0.99, 1.01]$.
- 23 of 3,072 engine tokens are not the trainer's argmax. The trainer's margin there is at most 0.062. 361 positions (12 %) have a margin below 0.25, and the 1 % quantile of all margins is 0.031.
- The trainer under BF16 autocast is closer to the engine on average but not equal, and its maximum is larger: same weights, different kernels, a KV cache vs a full recompute. Neither side is the reference.
- The small-step run shows the same picture (mean abs 0.0066, ratio 0.967–1.036, 23.4 % outside ±1 %, 11 flips). The gap belongs to the two numerics, not to the sync. A log-prob check needs a tolerance above it (0.15 here, four times the maximum).

</details>

**Question 6.** On Day 15 the first-minibatch ratio was exactly 1 at lag 0, because the actor and the learner ran the same code on the same weights in FP32. Here the ratio at lag 0 spans the range above. What does that do to the clip fraction of the first PPO minibatch, and to an RL run that trusts the engine's log-probs as the behaviour policy? verl and OpenRLHF both carry a correction for exactly this (read only: `verl/trainer/ppo/rollout_corr_helper.py:93`, `verl/trainer/config/algorithm.py:85`; `openrlhf/models/loss.py:215`). What does a truncated importance-sampling weight do, and why is recomputing the old log-probs with the trainer (verl's default) a different fix?

### §7 Negative controls: which check catches which bug

| Control | Where the bug lives | The bug | Must fail |
| --- | --- | --- | --- |
| `one_rank_shard` | sender | only rank 0's `Shard(0)` rows reach the engine; rank 1's rows keep v0 | digest |
| `qkv_order` | engine loader | k into v's rows and v into k's rows | digest |
| `transpose` | sender | every `o_proj` sent transposed (square: no shape error) | digest |
| `missing_tie` | engine loader | `embed.weight` rebound instead of copied: the head keeps v0 | digest, tie |
| `skip_cache_reset` | update protocol | no `reset_prefix_cache()` | cache |

The engine-side controls are switched on (`set_control`) **after** the v0 load, so only the update under test is corrupted. Every case prints every check, so you can see which bugs the other checks would have caught.

**P11.** For each control, in the two regimes of P10 (16 steps at $10^{-3}$, and one step at $10^{-5}$), predict whether `greedy_E` / `greedy_F` and `logprob` fail. Which bugs does "same greedy output" alone miss, and in which regime?

<details><summary>Answer P11</summary>

[pre-test, `semantic.log` (16 steps at $10^{-3}$) and `semantic_small.log` (1 step at $10^{-5}$), `VERDICT` lines]

| Control | Large step: failed checks | Greedy alone | Small step: failed checks | Greedy alone |
| --- | --- | --- | --- | --- |
| `one_rank_shard` | digest (0/51 match), greedy E 0/64 and F 0/64, logprob (max 5.4) | caught | digest only (16/51 match) | **missed** (E 55/64, F 51/64) |
| `qkv_order` | digest (43/51), greedy 0/64 and 0/64, logprob (10.3) | caught | digest, greedy 0/64 and 0/64, logprob (11.0) | caught |
| `transpose` | digest (43/51), greedy 0/64 and 0/64, logprob (10.3) | caught | digest, greedy 1/64 and 2/64, logprob (9.2) | caught |
| `missing_tie` | digest (50/51), tie, greedy 6/64 and 3/64, logprob (1.0) | caught | digest, tie | **missed** (E 54/64, F 49/64) |
| `skip_cache_reset` | cache (64 stale entries; cached = uncached on 4/64), greedy E 5/64, logprob (5.5); **greedy F passes** (51/64) | caught, by the cached prompts only | cache only (cached = uncached on 59/64) | **missed** (E 55/64, F 49/64) |

- In the large regime every bug changes the outputs, but `skip_cache_reset` only on cached prompts. A greedy test on fresh prompts alone misses it.
- In the small regime the three bugs that leave part of the model at v0 (rank 1's rows, the output head, the cached K/V) are invisible, because v0 and v1 are almost the same function. The two that scramble the layout are caught in both regimes: they break the model whatever the update size.
- RL updates are small. The proof of a sync is therefore the digest (or a cheaper equivalent, Question 7) plus the cache state; "same greedy output" is a consequence, not the proof.

</details>

**Question 7.** The digest check needs an **independent** expected value: here rank 0 builds a second BF16 `InferLM` with the reference loader and digests it. In production that replica costs a full model of GPU memory. Design a cheaper check that would still catch `one_rank_shard`, `qkv_order` and `missing_tie` (think: what can the trainer compute per tensor while it streams, and what can the engine compute after loading?). Which of the five would your check miss, and what covers that one?

### Optional (P13–P14, +10 min)

**P13.** Bucket size for L over NCCL: 16, 64, 256 and 1,024 MiB. Which phases change with the bucket size, and which do not? (Full-mode stages `bucket_*`.)

<details><summary>Answer P13</summary>

[pre-test, full-mode run `day16_20261128T152753Z_ref_full`, `bucket_*.log` and its `timing_L.log`, size L over NCCL, medians in ms]

| Bucket | Transfers | gather | cast | pack | nccl | load | wait | e2e | Engine bucket, MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 MiB | 122 | 157.5 | 18.8 | 14.2 | 21.7 | 82.8 | 130.6 | 414.9 | 125 |
| 64 MiB | 49 | 110.7 | 12.6 | 6.5 | 9.3 | 34.5 | 56.1 | 221.8 | 125 |
| 256 MiB | 9 | 95.3 | 12.7 | 4.8 | 10.2 | 15.5 | 19.4 | 156.6 | 256 |
| 1,024 MiB | 3 | 81.9 | 12.4 | 4.2 | 9.3 | 6.5 | 7.7 | 125.9 | 1,024 |

- **What changes is the per-bucket cost.** Every bucket costs one gloo barrier on the trainer, one RPC round trip and an unpack on the engine. From 1,024 to 16 MiB the gather grows by 76 ms over 119 more buckets and the load by 76 ms, about 0.6 ms per bucket on each side [derived]. The NCCL time changes only at 16 MiB, where a broadcast runs at about 127 GB/s instead of 239 (`bench.log`).
- **What does not change**: the bytes, the cast, and above 64 MiB the NCCL time.
- **Memory.** A bucket must hold the largest tensor. The 16 and 64 MiB runs therefore allocated 125 MiB (the BF16 embedding), and the 1,024 MiB run allocated 1,024 MiB on both ends: the engine's `nvidia-smi` went from 3,514 to 4,412 MiB. A larger bucket buys fewer round trips with memory on both GPUs.

</details>

**P14.** Engine sleep for size L: level 1 moves the weights to pinned host memory and frees the KV cache and the receive bucket; level 2 discards the weights. Predict the GPU memory freed and the wake-up time of each.

<details><summary>Answer P14</summary>

[pre-test, `timing_L.log` `SLEEP`]. Both levels take the engine from 2,503 MiB allocated to 32 MiB: weights 2,189, KV cache 24 and the receive bucket 256 are freed.

| Case | Sleep | Wake-up |
| --- | ---: | ---: |
| level 1, first call | 3,264 ms | 753 ms |
| level 1, second call | 1,049 ms | 145 ms |
| level 2 | 16.5 ms | 62.9 ms, then a full sync (147.5 ms over NCCL) |

- Level 1 copies 2.2 GB to the host. `.to("cpu").pin_memory()` makes a pageable copy, then allocates and page-locks a new pinned buffer and copies again, on every call; the first call also touches fresh host pages [not isolated per part]. Waking is an H2D from pinned memory: 2,295 MB at 23.8 GB/s is 96 ms [derived], 145 ms measured on the second call.
- Level 2 frees at once and wakes into empty buffers. In RL the next update sends every weight anyway, so nothing is lost. A server has no trainer to refill it, so it would have to reload the model from storage.

</details>

---

## Block 2: Code (2 h)

All checks run on the GPU server. Upload, then from the project root with the venv active.

### Stage 0 (10 min): read the harness

Read in this order: [`d16_model.py`](../experiments/day16_weight_sync/d16_model.py) docstring (the two layouts), [`engine.py`](../experiments/day16_weight_sync/engine.py) (`submit`, `_decode_once`, the update protocol, `load_*`), [`transports.py`](../experiments/day16_weight_sync/transports.py) (`Sender.send_bucket`), and `sync_main.py` `live_send_all` and `update`. Answer for yourself: which process calls `stream_gather`, which calls `load_weights`, and which calls `apply_update`?

### Stage 1 (35 min): **YOU WRITE** `load_weights` (TODO 1a–1c)

```bash
python experiments/day16_weight_sync/check_layout.py --impl mine --tests load
```

Write the mapping table yourself first (you may import `shard_rows` / `map_name` from `sync_ref` only after you tried). The test loads a random `TrainerLM` into an FP32 `InferLM` and compares logits to 1e-4, then BF16 within the BF16 tolerance, checks coverage (74 targets at size S), the tie, loading from `state_dict()` (75 keys), a shape error on a transposed `k_proj`, and that no parameter changed address.

### Stage 2 (20 min): **YOU WRITE** `pack_bucket` / `unpack_bucket` (TODO 3a–3b)

```bash
python experiments/day16_weight_sync/check_layout.py --impl mine --tests bucket
```

Mixed dtypes (BF16, FP32, int64, FP16), a non-contiguous tensor, offsets multiple of 256, views that alias the buffer, `ValueError` on a bucket that is too small.

### Stage 3 (15 min): **YOU WRITE** `apply_update` (TODO 4a)

```bash
python experiments/day16_weight_sync/check_layout.py --impl mine --tests protocol
```

The RPC order, the phase keys, generation refused inside `send_all`, version 1 after the update, the prefix cache empty, new tokens tagged 1.

### Stage 4 (25 min): **YOU WRITE** `stream_gather` (TODO 2a–2c)

```bash
torchrun --standalone --nproc_per_node 2 experiments/day16_weight_sync/sync_main.py --impl mine --stage semantic --quick
```

Two ranks, a pretrained S model, v0 → v1 over NCCL, every check. Iterate `named_parameters()` (not `state_dict()`: P1), compute the bucket boundaries from the **global** shape on every rank, call `full_tensor()` on both ranks, cast on rank 0 only, `del` the FP32 copy before the next tensor.

### Stage 5 (15 min): the negative controls

```bash
torchrun --standalone --nproc_per_node 2 experiments/day16_weight_sync/sync_main.py --impl mine --stage semantic --controls all --no-inflight
torchrun --standalone --nproc_per_node 2 experiments/day16_weight_sync/sync_main.py --impl mine --stage semantic --controls all --no-inflight \
    --ft-steps 1 --ft-lr 1e-5 --power-min 0 --power-dlp 0
```

Read the `VERDICT` lines of both runs against your P11.

### Pitfalls (symptom → cause)

Most of these happened while this day was built (Appendix B).

| Symptom | Cause | Fix |
| --- | --- | --- |
| The run hangs after the last sync, both GPUs idle | `ProcessGroupNCCL.shutdown()` on one end only: the teardown waits for the peer, which is blocked in a pipe `recv` | shut both ends down at once: send `close_nccl`, then shut down locally, then read the reply (`transports.py` `close`) |
| The trainer hangs in `dist.TCPStore(...)` before the engine exists | the master's constructor waits for all workers by default | `wait_for_workers=False`, then tell the engine to join |
| One rank raised, the other sits in a collective for 10 min | the NCCL timeout | print the traceback, write the partial JSON, `os._exit(1)`; torchrun stops the other rank, the engine sees its pipe close |
| The engine joins (or hangs in) the trainer's process group | it inherited `RANK`, `WORLD_SIZE`, `MASTER_*` from torchrun | pop them in the child before anything touches `torch.distributed` (`engine.serve`) |
| Every tensor's digest is wrong after an otherwise clean update | packing not synchronized before the engine reads, or the bucket reused before the ack (P6) | synchronize after pack; one bucket per ack (or two buckets, alternating) |
| `lm_head.weight` digest wrong, `tie` FAIL | the loader rebound `embed.weight` (P4) | `copy_` into the existing tensor |
| Embedding sent twice, coverage counts 75 | iterating `state_dict()` (lists the tied tensor twice) | `named_parameters()`, skip `lm_head.weight` when tied |
| `named_parameters()` yields plain tensors, not DTensors, after an eval forward | FSDP2 leaves the root unit unsharded after a forward without backward | `reshard()` every `FSDPModule` after eval forwards (`reshard_all`) |
| An extra 416 MiB on `cuda:0` after `ipc` | opening a peer-GPU IPC handle creates a CUDA context on that GPU | expected; count it in the budget, or keep IPC on one GPU |
| Trainer memory not freed after an IPC transfer | the consumer still holds the handle; the producer has not called `ipc_collect()` (P6) | drop the consumer's tensor, `torch.cuda.ipc_collect()` |
| Greedy outputs differ on a quarter of the prompts after a clean sync | BF16 near-ties (§6) | compare only up to the first divergence and require a small trainer margin there |
| Fresh prompts pass, cached prompts fail | prefix cache not reset (P8) | `reset_prefix_cache()` inside the update, before `finish_update` |
| The power check fails on the small-step run | the update is below the BF16 noise floor (P10) | expected: in that regime only the digest is a valid test |
| `torchrun` exits 1 although `my_sync.py` still has TODOs | torchrun maps a child's exit 3 to 1 | the runner calls `sync_main.py --check-todos` without torchrun first |
| `nvidia-smi` PIDs match no process | the container's PID namespace: nvidia-smi shows host PIDs | identify the engine as the PID that appears after it starts |

---

## Block 3: Read the source (1 h; Stops 1–6 required, Stop 7 optional)

Pins: torch **2.14.1+cu130** (the installed wheel, git `5c488690`), vLLM **v0.33.0** (`4ba787ec`), verl **v0.9.1** (`1876b06d`), OpenRLHF **v0.11.2** (`17fd4a79`). vLLM, verl and OpenRLHF are shallow clones in `/workspace/src` (`setup_sources.sh`); nothing is installed. Every file:line below was printed by `find_symbols.py` on the pre-test host (`symbols.log`, 0 not found, 0 pin mismatches). Paths are relative to each package root.

### Stop 1 (10 min): the full gather in torch. `distributed/checkpoint/state_dict.py`, `distributed/_state_dict_utils.py`, `distributed/tensor/_api.py`

- `StateDictOptions` `:94`: `full_state_dict` `:131`, `cpu_offload` `:132`, `broadcast_from_rank0` `:136` (for loading).
- `get_model_state_dict` `:1189`; `ranks_only` chosen at `:479` when offloading a full state dict.
- `_iterate_state_dict` `:74`: the `ranks_only` test `:84`. `_gather_state_dict` `:213`, DTensor → full `:276`.
- `DTensor.to_local` `:645`, `redistribute` `:710`, `full_tensor` `:830` (redistribute to `Replicate` + `to_local`, `:838`).
- FSDP2: `fully_shard` `_fully_shard.py:64`, `reshard` `:335`, `unshard` `:345`.

**Question:** in `_iterate_state_dict`, at which point is the full tensor materialized on a rank that is *not* in `ranks_only`, and when is it dropped? So what is the GPU peak of `whole_cpu` on rank 1, and why did `gather.log` show 250 MiB there?

### Stop 2 (10 min): verl's FSDP → rollout gather. `verl/workers/engine/fsdp/transformer_impl.py`, `verl/utils/fsdp_utils.py`

- In `get_per_tensor_param` `:977`, the ordinary FSDP2 path iterates `state_dict()` entries and runs `param.to(device, non_blocking=True).full_tensor()` `:1032` as each item is requested. `to(device)` selects the device and preserves the dtype. The merged-LoRA helper has a separate explicit BF16 cast `:1082`. (`symbols.log` of the 2026-11-28 and 2026-11-30 runs printed `:982` for the gather: that line is a comment that mentions `full_tensor()`. The search pattern in `find_symbols.py` now matches the call.)
- `get_fsdp_full_state_dict` in `fsdp_utils.py` calls DCP `get_model_state_dict` for full-state export.

**Question:** compare `get_per_tensor_param` with your `stream_gather`. Which path casts before yielding? What controls the lifetime of the full tensor? Would materializing the iterator with `list()` change the gather count or the number of full tensors held at once?

### Stop 3 (8 min): CUDA IPC. `torch/multiprocessing/reductions.py`, `torch/cuda/__init__.py`

- `reduce_tensor` `:221`: `_share_cuda_()` `:351` returns the handle of the **whole allocation block** plus an offset; a ref counter is created `:347`.
- `rebuild_cuda_tensor` `:153`: the consumer opens the handle `:179` (`_new_shared_cuda`); `SharedCache` `:59` caches opened handles per process.
- `ipc_collect` `cuda/__init__.py:1284` → `:1294`.

**Question:** the bucket is one 256 MiB tensor, so the engine opens one handle once. What would happen to the open cost and to the producer's memory if, instead, each bucket were a *new* tensor (as in per-tensor IPC)? Which line explains why the producer's memory stays allocated after `del`?

### Stop 4 (8 min): vLLM's loader. `vllm/model_executor/models/llama.py`, `layers/linear.py`, `models/utils.py`

- `LlamaModel` `:347`, `orig_to_new_stacked` `:349` (`".q_proj": (".qkv_proj", "q")` `:351`), `load_weights` `:459`.
- `LlamaForCausalLM` `:464`: `packed_modules_mapping` `:475`, `tie_word_embeddings` `:509`.
- `QKVParallelLinear` `linear.py:1011`, `weight_loader` `:1211`, q offset `:1282`. `MergedColumnParallelLinear` `:686` (gate/up).
- `AutoWeightsLoader` `models/utils.py:216`; `tie_weights` `vocab_parallel_embedding.py:88`.
- Tied aliases in `models/utils.py`: `_get_tied_embedding_params` `:202` finds parameter names that share one embedding tensor, stored as `self.aliased_params` `:259`; `_filter_skipped` `:480` (called `:474`) drops those names before loading; `_check_skipped_aliases` `:491` (called `:477`) raises `ValueError` if the canonical name was not loaded.

**Question:** your `load_weights` skips `lm_head.weight` when tied. Trace the ordinary unquantized Llama path at the pinned vLLM commit, with both the embedding and head on the same worker. Does its `AutoWeightsLoader` skip this name? What happens if the two input entries have different bytes?

### Stop 5 (10 min): vLLM's weight-update RPCs and engine state. `vllm/v1/worker/gpu_worker.py`, `v1/engine/core.py`, `distributed/weight_transfer/`

- Worker: `init_weight_transfer_engine` `:1519`, `update_weights` `:1592`.
- Engine core: `_weight_version` `:147`, `reset_prefix_cache` `:883`, `sleep` `:993`, `wake_up` `:1031`, `pause_generation` `:2225` (modes, `clear_cache: bool = True` `:2226`). `AsyncLLM.pause_generation` `async_llm.py:989`.
- `nccl_engine.py` `receive_weights` `:183` (broadcast per packed bucket or per tensor `:184`); `packed_tensor.py` `packed_nccl_broadcast_producer` `:146` (several buffers in flight).
- `entrypoints/llm.py`: `reset_prefix_cache` `:832`, `sleep` `:839`.

**Question:** map vLLM's pause, worker update and version-tag calls onto your six protocol steps. Which steps does `pause_generation(clear_cache=True)` already do? What differs between keeping a request's tokens and keeping its old K/V?

### Stop 6 (8 min): verl's update path. `verl/checkpoint_engine/`, `verl/workers/rollout/vllm_rollout/bucketed_weight_transfer.py`

- `update_weights` `checkpoint_engine/base.py:354`; `CheckpointEngineManager` `:380`: abort/pause the rollout `:477` … resume `:482`.
- `bucketed_weight_transfer.py`: the bucket's IPC handle made **once** (`reduce_tensor` `:184`), `rebuild_ipc` `:44`, `ipc_collect` `:220`.
- `nccl_checkpoint_engine.py` `send_weights` `:315`.
- Read-only pointer for §6: `trainer/ppo/rollout_corr_helper.py:93`, `trainer/ppo/core_algos.py:2459`, `trainer/config/algorithm.py:85`.

**Question:** verl reuses a single buffer for ordinary buckets during an IPC transfer. Where does the sender wait for each ZeroMQ reply, and what does the receiver synchronize before replying? What goes wrong if the receiver replies as soon as it queues the copy?

### Stop 7 (optional, 10 min): OpenRLHF. `openrlhf/trainer/ray/ppo_actor.py`, `vllm_worker_wrap.py`, `utils/distributed_util.py`

- `broadcast_to_vllm` `ppo_actor.py:409` (prefix-cache reset `:415`), `_broadcast_param` `:421` (one broadcast per tensor `:434`), `_handle_cuda_ipc` `:439`.
- Worker: `init_process_group` `vllm_worker_wrap.py:2`, `update_weight` `:32` (its broadcast `:44`), `update_weight_cuda_ipc` `:52` (the device index patched in the IPC args `:67`).
- `stateless_init_process_group` `distributed_util.py:13`; `reset_prefix_cache` `vllm_engine.py:127`.

**Question:** OpenRLHF resets the prefix cache at the **start** of `broadcast_to_vllm`, before any weight has moved. Is that enough, given what P8 showed? What must also be true about generation during the broadcast? Why does `update_weight_cuda_ipc` patch the device index (`:67`)?

---

## Block 4: Run + summarize (30–60 min)

### Commands (the manual run)

For a same-host comparison, run `--impl ref --core` then `--impl mine --core` in sequence with distinct run IDs. Capture each runner's outer stdout/stderr separately. The download script verifies the session archive and its per-stage logs. Copy any outer terminal logs with a separate `scp` command.

Upload (from Windows, in the repo directory; one tar, not `$TEMP`):

```powershell
tar --exclude=__pycache__ -cf d16_upload.tar README.md common experiments/day07_fsdp2 experiments/day15_ray experiments/day16_weight_sync day16
scp -P <port> d16_upload.tar root@<host>:/workspace/
```

On the server:

```bash
mkdir -p /workspace/AI-Infra-Learning && cd /workspace/AI-Infra-Learning && tar -xf /workspace/d16_upload.tar && ln -sfn /venv/main .venv
source .venv/bin/activate && python -c "import torch; print(torch.__version__, torch.cuda.device_count())"   # 2.14.1+cu130 2
RID=day16_$(date -u +%Y%m%dT%H%M%SZ)_mine
nohup bash experiments/day16_weight_sync/run_server_once.sh "$RID" --impl mine --core > /workspace/$RID.log 2>&1 &
grep "^\[20\|PASSED\|FAILED" /workspace/$RID.log      # poll
```

### Download to Windows, then stop the instance

```powershell
experiments/day16_weight_sync/download_results.ps1 -Remote root@<host> -Port <port> -RunId <RID>
```

Then, on the server: `vastai show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY --raw` and `vastai stop instance $CONTAINER_ID --api-key $CONTAINER_API_KEY`. Stop, do not destroy. Confirm in the Vast console.

### Experiment matrix

| Exp | Stage | What | Read |
| --- | --- | --- | --- |
| 1 | `gather` | placements, keys, 5 gather strategies at size L | §1 |
| 2 | `bench` | host copies, IPC open/read/lifetime, NCCL broadcast vs size, many vs one | §3 |
| 2 | `timing_S/M/L` | 5 transports × 3 sizes, 256 MiB buckets, phase tables, digests | §3 |
| 2 | `timing_M_pt` | per-tensor NCCL and IPC at size M | §3 Q3 |
| 3 | `semantic` | 3 clean transports + 5 controls, the power curve, the log-prob gap | §6, §7 |
| 3b | `semantic_small` | the same controls after one step at lr 1e-5 | §6, §7 |
| 4 | `semantic` (inflight) | wait / abort / keep with 8 requests in flight | §4 |
| 5 | `timing_L`, `timing_L_split`, `timing_L_free` | memory of every process, split placement, no lockstep, sleep | §5 |

### How to read the logs

- `CHECK <name> <detail>: PASS|FAIL`: one line per check. A control case prints all of them, then `VERDICT <control>: failed [...] -> DETECTED|MISSED by [...]; the greedy check alone caught it | MISSED it`.
- `PHASES <transport>`: medians of the timed syncs (after warmup). Phases are serial (every timer synchronizes); `sync.e2e` is pause → resume on trainer rank 0. `sync.wait` is [derived]: the sender waiting for the engine's ack.
- `trainer rank r … memory MiB` and `engine memory MiB`: torch allocator numbers per process; `nvidia-smi: host pid … (engine | trainer rank r)`: driver numbers including the context.
- `summary.md`: every table of the session.

### What to write in `notes.md`

§2 run record, §3 Exp 1, §4 the mapping table and check_layout, §5 Exp 2 phase tables and prediction comparisons, §6 Exp 3/3b/4, §7 Exp 5 memory budget, §8 Block 3 map, §9 the Questions. Label measured results and derivations separately. Use the [completed notes](notes.md) for the November 30 pair.

---

## Self-check (answer aloud, < 2 min each)

1. Why must rank 1 call `full_tensor()` even though it throws the result away?
2. Name two layout mistakes a shape check cannot catch, and the check that does.
3. Why is the bucket reused only after an ack, and what does a double buffer change?
4. Why does `ipc` cost memory on the *other* GPU?
5. Which state, besides weights, must change atomically in an update?
6. Why can "same greedy output after the sync" pass for a broken sync? Give both reasons (power, regime).
7. What is the log-prob ratio between trainer and engine at lag 0 here, and why is it not 1?

---

## Appendix A: server pre-test (assistant run, 2026-11-28) [pre-test]

All numbers in Block 1 come from this run unless a line says otherwise. Downloaded with `download_results.ps1`; the archive SHA-256 and every manifest entry were verified on Windows.

### A.1 Run record

| Item | Core run | `--impl mine` plumbing | Full mode (optional stages) |
| --- | --- | --- | --- |
| Run ID | `day16_20261128T151759Z_ref` | `day16_20261128T151759Z_mine` | ``day16_20261128T152753Z_ref_full`` |
| Command | `run_server_once.sh … --impl ref --core` | `run_server_once.sh … --impl mine --core` | `run_server_once.sh … --impl ref --full` |
| UTC | 15:17:59–15:26:40 (8 min 41 s) | 15:27:01–15:27:15 | 15:27:53–15:38:58 (11 min 5 s) |
| Exit, markers | 0; `CORE_SUCCESS.txt`, `SUCCESS.txt`; `OUTPUT CHECKS PASSED (core): 16 stages` | 3; `INCOMPLETE.txt`; `todos` and `check_layout` exit 3, `INCOMPLETE` for load, bucket and protocol (the engine group, which uses no TODO, passed) | 0; `CORE_SUCCESS.txt`, `SUCCESS.txt`; 16 core stages, then 4 optional stages with exit 0 |
| Archive SHA-256, manifest | `9E8715EB…30FA90FA`, 60/60 | `85E838F4…D3BC1854`, 31/31 | `152F2094…3399D943AA`, 69/69 |
| Local copy | [session](../outputs/day16_downloads/day16_20261128T151759Z_ref/session_day16_20261128T151759Z_ref/) | [session](../outputs/day16_downloads/day16_20261128T151759Z_mine/session_day16_20261128T151759Z_mine/) | [session](../outputs/day16_downloads/day16_20261128T152753Z_ref_full/session_day16_20261128T152753Z_ref_full/) |

**Host** (`environment.log`): Vast.ai container 63028731, `ssh8.vast.ai:28583`. 2 × A100-SXM4-40GB, driver 595.71.05, GPU0–GPU1 NV12, both GPUs on NUMA node 1 (CPU affinity 32-63,96-127). AMD EPYC 7532, 2 sockets, 128 visible CPUs, cgroup `cpu.max` `3071999 100000` = 30.72 CPUs. 503 GB RAM, `/dev/shm` 62 GiB, 60 GB overlay disk. Python 3.12.16, torch 2.14.1+cu130. Source checkouts in `/workspace/src`: `vllm.v0.33.0` (`4ba787ec`), `verl.v0.9.1` (`1876b06d`), `OpenRLHF.v0.11.2` (`17fd4a79`); nothing installed.

**Instance stop:** GPUs idle and no Day 16 processes left; `vastai show instance` reported `running` at \$1.72/h. Stop requested from inside the container at 15:41:46 UTC on 2026-11-28 (`stopping instance 63028731.`); SSH closed immediately, so the final provider status could not be read from the server. Confirm it in the Vast console. The instance was stopped, not destroyed.

### A.2 Required stages (core run)

| Stage | Final line | Key results | Answered in |
| --- | --- | --- | --- |
| `check_layout` | `CHECK_LAYOUT (impl ref, tests load,bucket,protocol,engine): PASSED` | FP32 logits within 1.42e-05; BF16 0.292 (tol 0.369); KV vs no-cache 0.0616, 6/192 flips at margins ≤ 0.031 | P3, P4 |
| `symbols` | `SYMBOLS: 0 not found, 0 pin mismatches` | every file:line of Block 3 | Block 3 |
| `gather` | `GATHER_PROBE (size L): PASSED` | P1 placements and keys; whole GPU 4,628 MiB peak vs streamed 250–548 MiB | P1, P2 |
| `bench` | `TRANSPORT_BENCH (host,ipc,nccl, up to 1024 MiB): PASSED` | pinned D2H 20.3 vs pageable 11.3 GB/s; IPC peer 257 GB/s, first open 209 ms; NCCL 239 GB/s; 2048 × 128 KiB broadcasts 107 ms vs one 256 MiB 1.1 ms | P5, P6, Q3 |
| `semantic` | `3 clean cases, controls 5 detected / 0 missed, 125 s: PASSED` | power 64/64; clean digests 51/51; log-prob max 0.036; 5 controls detected, greedy alone caught all 5 (fresh prompts missed `skip_cache_reset`); 3 in-flight modes | P7, P8, P10–P12 |
| `semantic_small` | `1 clean cases, controls 5 detected / 0 missed, 88 s: PASSED` | power at the noise floor (7/64); 5 controls detected, greedy alone missed 3 | P10, P11 |
| `timing_S` / `_M` / `_L` | `SYNC_MAIN timing … PASSED` (25 / 31 / 82 s) | L e2e 131–546 ms; gather about 60 % for the fast transports | P5, P9, P14 |
| `timing_M_pt` | `… (size M), 17 s: PASSED` | per tensor 346 (`nccl`) and 424 ms (`ipc`) vs 78 and 86 bucketed | Q3 |
| `timing_L_split` | `… (size L), 31 s: PASSED` | one trainer rank, engine alone: 73 ms `nccl`, 71 ms `ipc` | P9 |
| `timing_L_free` | `… (size L), 18 s: PASSED` | `--lockstep none`: 153 vs 148 ms | §5 |

Every timed sync was followed by a digest check of all engine tensors and a served request, and every timing stage passed them.

### A.3 What the pre-test does not cover

- No vLLM, verl or OpenRLHF code was run; their sources were read and their line numbers checked.
- The `--impl mine` run shows the plumbing only: the stubs exit 3 before any GPU work that needs them.
- The core run ran before `--full` was added to the runner's argument parser (GUIDE Block 4); the stages themselves did not change.

### A.4 Optional stages (full mode) [pre-test]

Run `day16_20261128T152753Z_ref_full` (`--impl ref --full`) repeated every core stage and passed them, then ran the four optional stages, all with exit code 0 (`optional_status.txt`).

- **Bucket sweep**: the P13 answer.
- **`semantic_keep`**: the main v0 → v1 sync with pause mode `keep`. Every check passed with the same numbers as the `wait` run (digest 51/51, greedy E 44/64 and F 51/64, log-prob max 0.0355), because no request is in flight when the main sync starts. The modes differ only for requests in flight (P7).
- **Reproducibility on one host.** The check lines of `check_layout`, `gather`, `semantic` and `semantic_small` are identical in both runs: the semantic results are deterministic. Timings moved: size L `nccl` 156.6 vs 147.5 ms, `ipc` 144.5 vs 144.9, `ipc_same` 131.6 vs 130.6, `shm_pageable` 559.8 vs 546.3. `shm_pinned` moved most, 451.4 vs 357.3 ms, with its D2H at 176.3 instead of 100.3 ms and H2D at 108.5 instead of 92.8 [measured]. The cause is not isolated: the host's memory bandwidth is shared, and the registered-memory copies were the only phases that changed this much. Compare transports within one run.

## Appendix B: failed development runs and the fixes [pre-test]

Every failure below happened on the pre-test host (container 63028731) while the day was built, and every fix was rerun there. The logs that exist are kept: the development logs in [`outputs/day16_downloads/dev/`](../outputs/day16_downloads/dev/), the failed core run in [`outputs/day16_downloads/day16_20261128T150858Z_ref/`](../outputs/day16_downloads/day16_20261128T150858Z_ref/).

### B.1 Development runs (`outputs/day16_downloads/dev/`)

| # | Log | Symptom | Cause | Change |
| --- | --- | --- | --- | --- |
| 1 | `sem_quick.log`, `sem_quick3.log` | `RuntimeError: Expected all tensors to be on the same device … cuda:0 and cpu` in the greedy comparison, then in the power check | the trainer's tokens were on `cuda:0`, the engine's came back on the CPU | `compare_greedy`, the power check and the log-prob gap move both sides to the CPU first |
| 2 | `sem_quick.log` | after rank 0's exception rank 1 stayed inside a collective; the run ended only when it was killed (`got signal: 15`) | an exception on one rank leaves the other in an all-gather until the NCCL timeout | `sync_main.main` prints the traceback, writes the partial JSON, prints a `FAILED` line and calls `os._exit(1)`; torchrun then stops the other rank |
| 3 | `sem_quick2.log` | `SyntaxError: unterminated f-string literal` | an edit made through a shell heredoc turned a `\n` escape inside an f-string into a real newline | edited with the editor instead; `run_server_once.sh` compiles every file first (stage `compile`) |
| 4 | `sem_quick4.log` | every check printed `PASS`, then the stage hung after `LOGPROB GAP`, both GPUs idle, until it was killed | `ProcessGroupNCCL.shutdown()` on the trainer end only: it waits for the peer, which was blocked in a pipe `recv` | concurrent teardown: send `close_nccl`, shut down locally, then read the reply (`transports.py`, engine `close_nccl`). `sem_quick5.log` passed |
| 5 | `tb.log`, `tb2.log` | `transport_bench.py` hung after its last NCCL line (no `PASSED`) | the same one-ended shutdown | the same fix; `tb2.log` passed |
| 6 | `timing_S.log` | `nvidia-smi` lines labelled `other (rank 1?)`: no PID matched a process | the container's PID namespace: `nvidia-smi` shows host PIDs | the engine is the PID that appears after it starts; `pt_ipc.log` shows the corrected labels |
| 7 | `timing_S.log` | `SLEEP level 1: 335 -> 288 MiB allocated`: only the 45 MiB of weights were freed | `sleep()` kept the 256 MiB receive bucket | `sleep` frees it, `wake_up` re-allocates it |
| 8 | none kept (interactive run) | `check_layout` `kv_vs_nocache` failed: argmax agreement 0.969 < 0.97 | a random model has near-ties everywhere; argmax agreement is the wrong statistic | the check now requires a small log-prob error and that every argmax flip sits at a no-cache margin below 0.25 |
| 9 | none kept | with an engine-side control, the **initial** check already failed | the control also corrupted the v0 load, so the case never tested the update | `Engine.set_control`, called after the v0 load |
| 10 | none kept | `skip_cache_reset` was caught only by the stale-entry count | the single cached run was compared with a cache the same call had just rebuilt | a second cached generation (`outE2`) that must hit the v1 cache and equal the uncached run; `sem_full.log` shows it failing on 4/64 |
| 11 | none kept | `find_symbols.py`: 2 vLLM patterns not found | vLLM v0.33.0's `llama.py` names the table `orig_to_new_stacked`, not `stacked_params_mapping` | patterns fixed; `SYMBOLS: 0 not found, 0 pin mismatches` |

### B.2 Gather RSS reporting bug (`day16_20261128T150858Z_ref`, `gather.log`)

Every strategy after `whole_cpu` printed `whole_cpu`'s host-RSS growth (about 4.6 GB), because the RSS read inside `whole_cpu` was reused for the later strategies. The GPU peaks and times were right. `gather_probe.py` now reads the RSS after each strategy (`gp.log` is the rerun). Only the `per_*` host-RSS column of that archive is wrong.

### B.3 Failed core run `day16_20261128T150858Z_ref` (exit 1 at `timing_M_pt`)

Every stage before `timing_M_pt` passed. In `timing_M_pt` the `nccl` transport passed and `ipc` failed at its first per-tensor transfer:

```
RuntimeError: Cowardly refusing to serialize non-leaf tensor which requires_grad, since autograd does not support crossing process boundaries.
```

With a bucket the sender packs into a plain buffer, so the IPC handle never carries an autograd graph. Per tensor (`--bucket-mb 0`) the sender handed the result of `full_tensor().to(bfloat16)` itself to `reduce_tensor`, and `full_tensor()` outside `no_grad` returns a tensor that is part of the graph. Fix: `sync_ref.stream_gather` gathers under `torch.no_grad()` (and the hint of TODO 2c in `my_sync.py` says so). `pt_ipc.log`: the per-tensor IPC sync at size S then passed (e2e 222.6 ms). The fail-fast path of B.1 #2 worked as designed: rank 0 dumped `timing_M_pt.json` and exited, rank 1 was stopped by torchrun, and the runner archived the session. The rerun is Appendix A's run.

### B.4 Two runner problems found in the full-mode run

- `run_server_once.sh … --full` first stopped with a usage error (`day16_20261128T152727Z_ref_full.log`, exit 2, no session created): the full mode was the default without a flag, and `--full` was not accepted. The parser now accepts `--full`; the run was restarted as `day16_20261128T152753Z_ref_full`.
- That run's `summary.md` has no bucket or `keep` tables, because `summarize` is a core stage and ran before the optional stages. The runner now runs `summarize` again after them (`summarize_full`). The fix was checked on the server against a copy of the archived JSON files; the result is [`summary_with_optional_stages.md`](../outputs/day16_downloads/day16_20261128T152753Z_ref_full/summary_with_optional_stages.md). The archive itself is unchanged.

## Appendix C: personal server runs (2026-11-30) [measured]

Both runs used container `63320827` at `ssh5.vast.ai:38695` with 2 × A100-SXM4-40GB, NV12, driver 595.71.05, Python 3.12.16, PyTorch 2.14.1+cu130 and NCCL 2.30.7. GPU 0 was attached to NUMA node 0 and GPU 1 to node 1. The CPU quota was 30.72 CPUs and `/dev/shm` was 62 GiB. The queue ran `ref` first and `mine` immediately afterward. [Environment log](../outputs/day16_downloads/day16_20261130T122642Z_ref/session_day16_20261130T122642Z_ref/environment.log) · [Queue log](../outputs/day16_downloads/day16_20261130T122642Z_queue.log)

| Item | `ref --core` | `mine --core` |
| --- | --- | --- |
| Run ID | `day16_20261130T122642Z_ref` | `day16_20261130T122642Z_mine` |
| Time (UTC) | 12:26:42–12:35:53 (9 min 11 s) | 12:35:53–12:44:50 (8 min 57 s) |
| Verified status | Exit 0, 16/16 stages, `CORE_SUCCESS.txt` and `SUCCESS.txt` | Exit 0, 16/16 stages, `CORE_SUCCESS.txt` and `SUCCESS.txt` |
| Verified archive | SHA-256 `6b2cfa12…c333101`, 62/62 manifest entries | SHA-256 `85f8a14d…7449b6e`, 62/62 manifest entries |
| Downloads | [Session](../outputs/day16_downloads/day16_20261130T122642Z_ref/session_day16_20261130T122642Z_ref/) · [Terminal log](../outputs/day16_downloads/day16_20261130T122642Z_ref/day16_20261130T122642Z_ref.terminal.log) | [Session](../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/) · [Terminal log](../outputs/day16_downloads/day16_20261130T122642Z_mine/day16_20261130T122642Z_mine.terminal.log) |

- Both implementations passed all 24 `check_layout` checks with identical recorded results. The archived `mine` snapshot of `my_sync.py` matched the local file byte for byte. Every clean semantic case matched all 51 expected engine digests. Both runs detected all five controls in both update regimes. Greedy output alone missed three in the small-step case. [Layout results](notes.md#4-layout-conversion-and-check_layoutpy)
- L-model NCCL end-to-end time was **152.3 ms for ref and 149.4 ms for mine**. In the `mine` run, the training-side gather took 90.8 ms and the BF16 broadcast took 10.0 ms. For size M in `mine`, batching reduced NCCL **283.4 → 89.2 ms** and IPC **367.9 → 92.4 ms**. These are individual run medians. Scheduling and per-tensor timing variation were not isolated. [Timing and interpretation](notes.md#5-exp-2-transports-each-phase-timed)
- The `keep` continuations differed from a fresh v2 prefill in 8/8 requests in both runs. The clean large-step ratio spanned 0.9651–1.0326, with 0% outside the PPO clip interval. Both GPUs reported 0 MiB after each run and the process listings were empty. The downloaded records do not establish the provider's stop status. [Semantics and request handling](notes.md#6-exp-3-3b-and-4-semantics-controls-requests-in-flight) · [Final GPU snapshot](../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/gpu_after.txt)
