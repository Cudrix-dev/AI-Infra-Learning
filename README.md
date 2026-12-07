# AI Infra Learning

A 20-day study of training and RL infrastructure (Oct 2026). Each day builds one distributed-training mechanism from scratch, then uses the real framework, and the last week wires everything into an end-to-end RL pipeline: rollout → train → weight sync.

Three skills, practised every day:

- **Implementation:** a minimal working version of the mechanism, without high-level frameworks.
- **Source literacy:** trace one call chain to find where communication, parameter updates and scheduling happen.
- **Analysis:** explain why something is fast or slow, backed by correctness checks and profiler data.

Two workloads only, so results stay comparable: a **small transformer on synthetic tokens** (DDP, FSDP, ZeRO, TP, PP, Triton) and an **existing PPO/SAC** implementation (parallel rollout, weight sync, CUDA Graphs, RL throughput).

## Progress (updated 2026-12-06)

Day numbers and directories are fixed; when an objective is covered by earlier work, the day is closed with a record rather than renumbered.

| Day | Status | Evidence |
| --- | --- | --- |
| 1 | Complete | [notes](day01/notes.md) |
| 2 | Complete | [notes](day02/notes.md) |
| 3 | Complete, plus an optimizer CUDA Graph / bucket-view / profiler-interference follow-up | [notes](day03/notes.md), [CUDA_GRAPH.md](day03/CUDA_GRAPH.md) |
| 4 | Complete: parity, five negative controls, collective counts, timing and slow link measured (run `a100_20261102T042757Z`) | [notes](day04/notes.md) |
| 5 | Closed without a separate exercise: the objective was met by the Day 03 follow-up; `torch.compile`, dynamic inputs, RNG, fwd/bwd and distributed capture deferred to Days 10, 17, 20 | [closure record](day05/notes.md) |
| 6 | Complete: own run `a100_20261102T124935Z` (bitwise parity with DDP + AdamW, state per rank logged) and arrival-skew follow-up `a100_sync_20261103T120618Z`; independent reimplementation and unaided final explanation remain open practice items | [guide](day06/GUIDE.md), [measured notes](day06/notes.md), [comm sync](day06/COMM_SYNC.md) |
| 7 | Personal run `a100_manual_20261104_01` passed: FSDP2 parity, collective counts, memory and timing on NVLink and with P2P disabled. Independent reimplementation and unaided explanation remain practice items. | [guide](day07/GUIDE.md), [measured notes](day07/notes.md) |
| 8 | Complete. Personal core run `a100_core_20261108T090011Z` passed parity, count and memory. | [guide](day08/GUIDE.md), [measured notes](day08/notes.md) |
| 9 | Complete. Personal full run `manual_full_20261109T065636Z` passed every check: dtype probe, the fp16-order control detected, checkpointing bitwise equal, the matrix, and the optional DDP stage. Notes are filled with measured results and a post-run debrief. Writing `my_amp.py` (`window_step`, `model_forward`) and passing both `--impl mine` checks is deferred as an open practice item. | [guide](day09/GUIDE.md), [measured notes](day09/notes.md) |
| 10 | Complete. Personal full reference run `ref_20261111T091125Z` passed every check: 381 correctness cases, all three negative controls detected, the RMSNorm reference, and the rows, count, padding, warp and launch benchmarks. Notes are filled with measured results, labelled derivations and open measurements. My kernel (`my_softmax.py`) passed the quick `--impl mine` check on 2026-11-13 (159 cases, 0 failed, A100 80GB). Its full check, its benchmark and the RMSNorm stretch are deferred as open practice items. | [guide](day10/GUIDE.md), [measured notes](day10/notes.md) |
| 11 | Complete. Personal reference run `manual_ref_20261113T062618Z` passed every check: the tiny example, unit tests, FP32 ×1, FP32 ×2 and FP64 parity with the single-GPU MLP, and all eight negative-control cases detected as predicted. My `my_tp.py` passed the tiny example, unit tests and all three parity cases in `manual_mine_20261115T114906Z` (`--impl mine`), with errors identical to the reference's. Notes are filled with measured results and explanations. The Megatron Core `core_v0.19.2` layers passed only in the assistant's pre-test `pretest1`; the optional `--megatron` stage is deferred. | [guide](day11/GUIDE.md), [measured notes](day11/notes.md) |
| 12 | Complete. Personal reference run `manual_ref_20261115T113822Z` passed every check: the simulator matched the hand-worked P = 2, M = 4 example, both schedules at M = 1, 2, 4, 8 matched one-GPU accumulation bitwise (`y` and all gradients), each rank's F/B order and peak in-flight count equalled the simulator's, and all three negative controls were detected. My `my_pp.py` passed the boundary check and all eight GPipe/1F1B cases in `manual_mine_20261115T114621Z` (`--impl mine`), with results identical to the reference's. Notes are filled with measured results, explanations and a Day 13 prediction. The optional slow-stage extension (GUIDE §4) is not done. | [guide](day12/GUIDE.md), [measured notes](day12/notes.md) |
| 13 | Complete. Personal runs `manual_20261121T082746Z_ref` (5 layouts) and `manual_20261121T082746Z_mine` (3 layouts) passed. The learner's mapper matched Megatron across 9 layouts. The runs reproduced single-GPU loss, the derived communication counts, and 1F1B order. Measured notes and TP/PP trace annotations are complete. The profiler stall follow-up verified the GC fix and used Nsight Systems to identify slow NCCL watchdog scans. | [guide](day13/GUIDE.md), [measured notes](day13/notes.md), [profiler follow-up](day13/GUIDE.md#appendix-c-the-host-stall-found-and-fixed-assistant-run-2026-11-22-measured) |
| 14 | Complete. Personal runs `day14_20261127T023509Z_ref` and `day14_20261127T023509Z_mine` (4 × A100-SXM4-40GB, NV12) passed every required stage and exited 0. My `my_moe.py` passed all 29 local checks and the NCCL dispatch check. Its one-GPU baseline had the same digest as the reference's. At EP=4 it matched the one-GPU baseline in all four routing cases (worst rel 6.13e-7; reference 5.93e-7). All five negative controls behaved as predicted. Skew reproduced: large all-to-one took 3.28× / 3.42× the balanced EP=4 step. The optional EP=2 × EDP=2 parity, local-aux and aux-training stages passed with the reference. My EP=2 × EDP=2 parity passed only in an assistant CPU (gloo) check. The runner now passes `--impl` to those stages. Notes are filled with measured results, the Megatron map and explanations. | [guide](day14/GUIDE.md), [measured notes](day14/notes.md), [GPU reruns](day14/GUIDE.md#appendix-c-gpu-reruns-2026-11-27) |
| 15 | Complete. Personal runs `day15_20261128T123501Z_ref` and `day15_20261128T125243Z_mine` (1 × A100-SXM4-40GB, 15.36-CPU quota) passed all 27 core stages and exited 0. My `my_rl.py` (GAE, PPO surrogate, pipelined driver) passed 6 unit checks with 4 controls detected, and its four CartPole learning runs ended with the same final weight digests as `ref`. A first `mine` run computed GAE in float32 and missed the return target on seed 2 (142.6 < 150): a different training run caused by the rounding difference, not a bug. Sync vs async took 187.8 vs 119.3 ms per iteration (1.57×). Async had lag `{0: 2, 1: 44}`, and every fragment matched its published digest. Exp 3 scaling, the RLlib comparison and the Block 3 map are in the notes. The P1–P9 and Exp 3 predictions were reconstructed after the run, and the optional full-mode stages exist only as [pre-test]. | [guide](day15/GUIDE.md), [measured notes](day15/notes.md), [personal runs](day15/GUIDE.md#appendix-c-personal-server-runs-2026-11-28) |
| 16 | Complete. Personal runs `day16_20261130T122642Z_ref` and `day16_20261130T122642Z_mine` (2 × A100-SXM4-40GB, NV12) passed all 16 core stages and exited 0. My `my_sync.py` (loader, streamed gather, bucket pack/unpack, update protocol) passed all 24 `check_layout` checks, and its check and verdict lines match the reference. After a clean sync every engine digest matched (51/51) and the tie held. At size L, NCCL took 149.4 ms end to end, IPC 142.4 and pinned shm 442.5, with the FP32 gather about 61 % of the NCCL time. Bucketing made size M 3.18× (NCCL) and 3.98× (IPC) faster than per-tensor sends. All five negative controls were detected in both step regimes; with a 1e-5 step the greedy check alone missed three of them. The Stop 4 note was corrected after review: vLLM skips the tied head as an alias rather than writing it twice. The P1–P12 predictions were reconstructed after the run, and the optional full-mode stages exist only as [pre-test]. | [guide](day16/GUIDE.md), [measured notes](day16/notes.md), [personal runs](day16/GUIDE.md#appendix-c-personal-server-runs-2026-11-30-measured) |
| 17 | Complete. Personal runs `day17_20261205T142544Z_ref` and `day17_20261205T142544Z_mine` (1 × A100-SXM4-80GB, 15.36-CPU quota) passed all 23 core stages and exited 0. My `my_sched.py` (block pool, scheduler step, metrics) passed 16 checks with all 8 controls detected. It gave the reference's trace digest, and its simulator output matched the reference in all 7 experiments. At C = 256 the closed loop delivered 34,656 tokens/s. The open loop already queued at 0.90 × capacity: TTFT p99 was 1.98 s. Pressure caused 39 preemptions, as the simulator predicted. n = 8 sampling hit 225,792 prefix tokens. A CUDA-graph decode step at B = 1 took 1.99 ms, against 12.26 ms eager. Draft-model speculation (K = 4) was 2.6–2.8× slower than the target alone. Batch-invariant mode gave bitwise-identical log-probs. The calibrated simulator matched 35 of 48 measurements within 0.80–1.25×. Review fixes: closed-loop capacity is now computed from output tokens (the window count had moved in steps of 256 requests; not yet run on a server), and the P6 answer no longer credits every greedy divergence to recompute. The P1–P16 predictions were recorded after the discussion, and the optional full-mode stages exist only as [pre-test]. | [guide](day17/GUIDE.md), [measured notes](day17/notes.md), [personal runs](day17/GUIDE.md#appendix-c-review-of-the-personal-runs-2026-12-05-measured) |
| 18 | Complete. Personal runs `day18_det_20261207T140616Z_ref` and `day18_det_20261207T140616Z_mine` (1 × A100-SXM4-80GB, 15.36-CPU quota) passed all 12 core stages and exited 0. My `my_ppo.py` passed 25 CPU checks, including parity with the reference (worst loss and gradient difference 0); 8/8 planted-bug controls were detected. In the traced 3-step verl GRPO run, verl's `pg_loss` equalled mine on all 6 calls (difference 0) and the GRPO advantages agreed to 1.98e-8. Padding changed neither loss nor gradients (CPU float64 to 1.4e-16; GPU FP32 to 2.0e-5). Before any update the PPO ratio r was exactly 1 while the rollout-correction weight w already spanned 0.469–1.416; with raw log-probs as μ, the mean absolute log w grew 6.8× and MIS masked 96 of 8,565 tokens instead of 1. A first reference run failed the rollout pairing check (9/32 rows); the reruns started the rollouts with `VLLM_ENABLE_V1_MULTIPROCESSING=0` and got 32/32 (not isolated). Review fixes: trace labels name the compared implementation, the reference's metrics warning is gone, and the run script sets the vLLM flag itself (not yet run on a server). The P1–P17 predictions were recorded after the run, and the optional full-mode stages exist only as [pre-test]. | [guide](day18/GUIDE.md), [measured notes](day18/notes.md) |

The day freed by Day 5 is schedule slack for Days 7–8; it is not refilled with new exercises.

**Plan change 2026-11-08.**

- **Day 8 (Option A).** The full ZeRO 0–3 analysis overlapped Days 06 (hand-written ZeRO-1) and 07 (FSDP2). Day 8 now requires only three observations from the completed core run: the bucket collective and reduction frequency, the ZeRO-3 vs ZeRO-2 start-of-step memory, and one accumulation pitfall shown by a negative control. Predictions, the reimplementation, the source walkthrough, and the timing and slow-link analysis are optional; the runner supports `--core` to execute the required stages alone.
- **Day 13 (Megatron Core).** A short four-GPU Megatron Core run (`DP=1, TP=2, PP=2`) replaces the simulation-only part of Day 13 (full brief below the Days 11–15 table). It displaces:
  - the four-logical-rank CPU simulation of `DP=2 × TP=2`, which becomes the fallback, re-targeted to `TP=2 × PP=2`;
  - the own-code `DP=2` or `TP=2` practice on the dual A100;
  - the generic framework-reading hour, which becomes Megatron Core's `parallel_state`, tensor-parallel layers and 1F1B schedule.

  Sequence parallelism stays a drawing. Days 11 and 12 each gain a 10-minute pointer into the matching Megatron Core source. The plan stays at 20 days.

## Plan

### Days 1–5: single-GPU baseline to DDP internals

When parameters, gradients, optimizer state and activations are allocated and freed, and when gradient communication fires during backward.

| Day | Topic | Build | Done when |
| --- | --- | --- | --- |
| 1 | Reproducible single-GPU baseline | Training loop, checkpoint save/resume, timing and peak memory | Resume matches uninterrupted training |
| 2 | Data parallel without DDP | Broadcast params, `all_reduce` grads; ring all-reduce from `send/recv` | N GPUs match 1 GPU on the same global batch |
| 3 | DDP + autograd gradient hooks | Mini bucketed DDP with `register_post_accumulate_grad_hook` | Per-param vs own buckets vs DDP in the profiler |
| 4 | Gradient accumulation | Microbatches with and without `no_sync()` | Matches one equivalent large-batch step |
| 5 | CUDA Graph pitfalls | Originally eager vs `torch.compile` vs manual capture; covered by Day 3's optimizer-graph follow-up, remaining topics deferred ([record](day05/notes.md)) | Met by Day 3: bitwise eager vs replay parity over 24 steps; capture vs replay explained |

### Days 6–10: sharding, precision and kernels

Which memory category each technique cuts, what it costs in communication, and when a hand-written kernel beats PyTorch.

| Day | Topic | Build | Done when |
| --- | --- | --- | --- |
| 6 | ZeRO-1 from scratch | AdamW state sharded across ranks | Matches unsharded AdamW; state per rank logged |
| 7 | FSDP2 | `fully_shard` on the whole model vs per block | DDP vs FSDP2 memory and time; `all_gather` / `reduce_scatter` found |
| 8 | DeepSpeed ZeRO in practice | Same model under ZeRO stages 0–3 with the given runner (full analysis optional since 2026-11-08) | Three observations from my run: (1) the NCCL collective behind ZeRO-1/2 gradient buckets and their reduction frequency at K = 4; (2) why ZeRO-3 starts a step above ZeRO-2 in FP32, from the memory table and census; (3) one accumulation pitfall, shown by a negative control |
| 9 | Mixed precision + activation checkpointing | `autocast`, grad clipping, checkpointing | Drift, memory and time for FP32 vs BF16/FP16 |
| 10 | Triton fused softmax | Row-wise fused softmax (stretch: RMSNorm; optional: `torch.compile` `reduce-overhead`, i.e. CUDA Graphs, where launch time dominates) | Correct across row lengths; GB/s vs eager and `torch.compile` |

### Days 11–15: model parallelism, MoE and RL sampling

Split a model by tensor, sequence, pipeline and expert dimensions, check the hand-written versions against Megatron Core, and decouple rollout workers from the learner.

| Day | Topic | Build | Done when |
| --- | --- | --- | --- |
| 11 | Tensor parallel MLP | Column- then row-parallel linear with custom autograd Functions; pointer: compare with Megatron Core's `ColumnParallelLinear` / `RowParallelLinear` and `tensor_parallel/mappings.py` (prepares Day 13) | Outputs and grads match 1 GPU |
| 12 | GPipe + 1F1B | 2-stage pipeline; CPU schedule simulator; pointer: compare with Megatron Core's `forward_backward_pipelining_without_interleaving` and `p2p_communication` (prepares Day 13) | Bubble and peak in-flight activations for GPipe vs 1F1B |
| 13 | Process groups in Megatron Core | Draw the rank groups for `DP=1, TP=2, PP=2`, then run a small GPT in Megatron Core on a rented 4-GPU instance and capture a short trace; optional `TP=2, PP=1` 2-GPU baseline with the same model, global batch and precision; TP vs TP+SP drawn. Fallback if no 4-GPU host: CPU rank mapper for `TP=2 × PP=2` + 2-GPU `TP=2` and `PP=2` runs (see the Day 13 brief below) | Megatron's TP/PP/DP groups equal my drawn groups (checked by script); annotated trace with one TP all-reduce inside a stage and one PP send/recv between stages, each tied to a Megatron Core source location. Fallback criteria are separate and labelled simulated |
| 14 | MoE + expert parallelism | Top-1 MoE with uneven `all_to_all` dispatch and backward at `EP=4`. Run the single-GPU baseline on the same four-GPU host. | Outputs and gradients match the single-GPU baseline within stated tolerances. Measure balanced vs skewed expert load, capacity drops, and slowest-rank step time. |
| 15 | Ray + RLlib | 2 CPU rollout actors + 1 GPU learner on Ray core (actors, ObjectRefs, `ray.put` once), a minimal PPO learner, every fragment tagged with `policy_version` and a weight digest; sync vs one-step-pipelined async; RLlib PPO on the same env for comparison (see the Day 15 brief) | Time breakdown per phase (rollout, transfer, update, weight sync, idle, end-to-end) for sync and async; staleness explained from the measured lag and the first-minibatch PPO ratio; the negative controls are caught |

### Day 13 brief (for writing the Day 13 guide and code)

The Day 13 guide, code and notes draft were written on 2026-11-16 ([GUIDE](day13/GUIDE.md), [code](experiments/day13_megatron/)) and pre-tested on a four-A100 rental (`pretest3`); `core_v0.19.2` is verified for this run. A first draft had been removed on 2026-11-08. Write the guide for someone who has just built TP and 1F1B by hand and is still new to both: explain each group and each transfer from the Day 11–12 code before naming the Megatron function.

**Goal.** See the hand-written mechanisms of Day 11 (column-, then row-parallel linear) and Day 12 (1F1B over two stages) inside one production job, Megatron Core at `DP=1, TP=2, PP=2` on four GPUs, and show both kinds of communication in a trace.

**Primary deliverables (four GPUs):**

1. **Run configuration:** host, `nvidia-smi topo -m`, the GPU order used, torch/NCCL versions, the Megatron-LM tag and commit, model shape, global batch, precision.
2. **Rank groups drawn before launch, then verified.** Draw the TP, PP, DP, model-parallel and embedding groups for ranks 0–3 by hand, plus a small hand-written rank → (TP, DP, PP) mapper. Then check that the groups Megatron actually created (`parallel_state` getters → `torch.distributed.get_process_group_ranks`) are the same. Megatron's default order is `tp-cp-ep-dp-pp`, TP fastest: TP `[0,1] [2,3]`, PP `[0,2] [1,3]`.
3. **An annotated trace of one steady step** showing:
   - one **TP collective inside a pipeline stage** (an all-reduce from a row-parallel forward or a column-parallel backward);
   - one **PP point-to-point transfer between stages** (activation or activation gradient).

   For each: rank, NCCL kernel, phase, process-group ranks and size, and one Megatron Core source location (file:line in the pinned checkout), with a short explanation.
4. **The 1F1B order** of forward/backward microbatches on both stages, read from the trace, and the idle time it implies.

**Optional:** `DP=1, TP=2, PP=1` on two of the four GPUs as a trace baseline, with the same model, global batch and precision. It shows what PP adds to the schedule: point-to-point kernels, warmup/cooldown order, idle time at the ends, and fewer TP all-reduces per rank.

**Constraints for the guide and code:**

- Pin one Megatron-LM release that works with the image's torch 2.14.1+cu130 / NCCL 2.30.7 without reinstalling torch, and **verify it before relying on it**. The removed draft named `core_v0.13.0` (used from a source clone via `PYTHONPATH`), but it was never tested. Day 11's pre-test (2026-11-13) used `core_v0.19.2` (commit `4b4acac9`) from a source clone on `PYTHONPATH`: it imported with torch 2.14.1+cu130 without Transformer Engine or apex, and its `ColumnParallelLinear` / `RowParallelLinear` passed the Day 11 parity check at TP = 2. That makes it the tested candidate; a GPT training run at this pin is still untested.
- One four-GPU rental only; there is no separate dual-A100 pre-test (changed 2026-11-16). On that machine, check the topology first. Then run `TP=2, PP=1` and `TP=1, PP=2` on the fastest-linked GPU pair as quick smoke tests, and only then `DP=1, TP=2, PP=2` on all four. The two-GPU runs double as the optional baseline and as the fallback's GPU part.
- Include a short topology check for the rental: the TP pairs must sit on the fastest links (all-reduce per layer), and PP pairs can take slower ones. Use the same template image as Days 02–08. Budget about 2 h of rental.
- Keep things simple and readable:
  - Megatron's local layer spec (no Transformer Engine or apex), FP32 with TF32 off, dropout 0, untied embeddings;
  - Day 01's medium shapes (d 512, 8 heads, 6 layers, vocab 8192, sequence 256, 16 sequences per step as 8 microbatches × 2);
  - DP = 1, so no data-parallel gradient sync is needed;
  - `CUDA_DEVICE_MAX_CONNECTIONS=1`.
- Useful trace sources: PyTorch's `record_param_comms` events carry the collective name and the process-group ranks; Python stacks (`with_stack=True`) give the Megatron frame; backward TP all-reduces are launched from autograd's thread.
- Mark simulated four-rank results and measured GPU results separately everywhere.

**Displaced work:**

- The four-logical-rank CPU simulation of `DP=2 × TP=2` becomes the fallback, re-targeted to `TP=2 × PP=2`.
- The own-code `DP=2` / `TP=2` practice on the dual A100 is dropped (Days 11–12 cover the hand-written code).
- The read hour becomes Megatron Core's `parallel_state` (`initialize_model_parallel`, `RankGenerator`), `tensor_parallel/layers.py` + `mappings.py`, and `pipeline_parallel/schedules.py` + `p2p_communication.py`.
- TP vs TP+SP stays a drawing.

**Fallback (no four-GPU host, or Megatron cannot be set up in time), with its own completion criteria:**

- (a) The hand-written mapper for `TP=2 × PP=2` matches Megatron's `RankGenerator` on CPU, labelled simulated.
- (b) A two-GPU `TP=2, PP=1` trace with one TP all-reduce tied to its source.
- (c) A two-GPU `TP=1, PP=2` trace with one send/recv tied to its source, plus the 1F1B order.
- (d) A plain statement that TP and PP were never measured together in one job.

If Megatron will not run at all, read the source at the pinned tag and annotate the Day 11–12 traces with the matching Megatron functions, labelled "source reading, no Megatron run".

### Day 14 brief: Top-1 MoE on one four-GPU server

**Goal.** Follow tokens through routing, expert dispatch, combine and backward. Measure where load imbalance shows up when experts are on different ranks.

| Role | GPUs on the same host | Layout |
| --- | ---: | --- |
| Reference | 1 | Four experts on one GPU, `EP=1`, dense `DP=1`, `EDP=1` |
| Core | 4 | One expert per rank, `EP=4`, dense `DP=4`, `EDP=1`. `TP=PP=CP=ETP=1` |
| Optional | 4 | `EP=2 × EDP=2` with two experts per rank, to verify expert-replica gradient groups |

**Required evidence:**

1. On one GPU, record tokens per expert, max/mean load and drop rate for balanced and skewed inputs at the same token count.
2. On four GPUs, exercise uneven `all_to_all` splits including zero-size splits. Under dropless routing, compare outputs, loss and gradients against the single-GPU reference with identical weights and a matched global batch. Check that negative controls fail for the expected reason.
3. For balanced and skewed four-GPU runs, report tokens received, maximum receive-buffer size, expert and dispatch/combine timing, and slowest-rank step time. Use unprofiled steady steps for timing.

Run all GPU experiments on this host with one process per GPU and log the topology. Keep top-2, grouped GEMM, auxiliary-loss training comparisons and expert-replica experiments optional. Any EP=8 exercise is a CPU simulation. The four-GPU core remains pending until measured.

**As planned on 2026-11-22.** The guide, code and notes template were written on this date: [GUIDE](day14/GUIDE.md), [notes](day14/notes.md), [experiments/day14_moe](experiments/day14_moe/README.md).

- **Model.** The Day 01 GPT with every MLP replaced by a top-1 MoE of E = 4 experts. Parity uses the small preset; timing uses one MoE layer at the medium and large shapes. FP32, TF32 off, dropless at EP=4.
- **Required checks.** All run by `run_server_once.sh --core`:
  1. `route_stats`: Exp 1 (evidence 1).
  2. `check_ep --tests dispatch`: the count exchange and the a2a forward and backward on labelled rows, with zero splits.
  3. `check_ep` parity vs the one-GPU baseline: learned, balanced, ragged and all-to-one routing; outputs, losses, dx, and router, expert and dense gradients; rel ≤ 1e-5, routing and counts exact. Evidence 2.
  4. The five negative controls: the wrong inverse on ragged data and its presorted blind spot, expert gradients summed over EP, a missing 1/DP, and recv = send, which is caught before NCCL.
  5. `bench_skew`: Exp 3, balanced, hot and all-to-one, per-rank phases and the slowest rank, plus a one-GPU reference. Evidence 3.
- **Optional checks.** EP=2 × EDP=2 parity, Megatron's local aux scope, a short aux-loss training run, and a profiled step.
- **Completion.** The `--impl mine` run passes with `CORE_SUCCESS.txt`, and notes §2–§7 are filled.
- **Megatron.** Read only, `core_v0.19.2`, with line numbers checked by `find_symbols.py`. Block 3 stops:
  1. the router and top-k
  2. aux loss and scope
  3. capacity
  4. dispatcher counts and the host sync
  5. the all_to_alls and permutation
  6. DDP expert gradient scaling and the expert groups
  7. optional: expert compute, shared experts, expert bias and sinkhorn
- **Risks.**
  - Learned routing has small top-1 margins (4.6e-4 on CPU), so TF32 or another dtype can flip a token. The harness forces FP32 with TF32 off.
  - Split mismatches hang NCCL instead of erroring. The split metadata is checked collectively before every dispatch.
  - CPU timings are meaningless. Every timing claim waits for the four-GPU run.

### Day 15 brief: actor–learner RL on Ray, CPU rollout actors + one GPU learner

**Goal.** Build the rollout → transfer → update → weight-sync loop of an RL system on Ray core, tag every sample with the weights that produced it, and measure where an iteration's time goes. Then explain staleness from data: how much the policy changed between acting and learning, and what that does to PPO's importance ratio. This is the first RL day. It teaches what Days 1–14 did not: Ray's execution and object model, actor–learner systems, and staleness. Collectives, DDP and sharding are not re-taught.

**Components** (written 2026-11-27: [GUIDE](day15/GUIDE.md), [notes](day15/notes.md), [experiments/day15_ray](experiments/day15_ray/README.md)):

| Piece | Where it runs | What it does |
| --- | --- | --- |
| Rollout actor | Ray actor, `num_cpus=1`, `num_gpus=0` | 4 envs stepped in one process, a CPU copy of the policy, one fragment per `sample()` call, tagged with `policy_version` and a SHA-256 digest of the actor's real weights |
| Learner | Ray actor, `num_gpus=1` | GAE on its CPU, one H2D copy, PPO epochs × minibatches on the GPU, then **one** `ray.put` of the new weights |
| Driver | the script | `sync`: weights → sample → update. `async`: the next fragment is launched before the update (lag 1). Optional `wait`: `ray.wait` first-finished, IMPALA-style |
| RLlib PPO | 2 EnvRunners + 1 GPU Learner | the same job in the real framework, for structure and time split (no numerical parity expected) |

Environments: CartPole-v1 for the learning sanity check and Exp 2. A synthetic env with a busy-wait step cost and a configurable observation size covers the rollout-bound and learner-bound regimes of Exp 3. Ray **2.60.0** (commit `b7f4259e`, released 2026-11-04) with RLlib and gymnasium 1.2.2 installs into the image's Python 3.12 without changing torch 2.14.1 (checked with `pip install --dry-run` against a constraints file).

**Required checks** (all run by `run_server_once.sh --core`):

1. **GAE:** the hand-worked example and a slow O(T²) reference, with a truncation, a termination and a fragment cut. Three controls must fail both: truncation treated as termination, no bootstrap at the cut, and recursion across episode ends.
2. **PPO surrogate:** the hand example (loss, clip fraction, KL, gradient). At lag 0 the ratio is exactly 1. At lag 1, logp recomputed with the learner's weights hides the staleness.
3. **Version bookkeeping:** sync shows lag 0 everywhere; async shows `[0, 1, 1, …]`.
4. **Weight sync:** every fragment's digest equals the learner's digest for the version it claims. Control: an actor that skips one sync is caught by the digest check, and only by it.
5. **Ratio:** in sync, the first minibatch has max|ratio − 1| ≤ 1e-5 and clip fraction 0. In async, a lag-1 batch with ratio exactly 1 is flagged HIDDEN. Control: `recompute_logp` must be flagged.
6. **Learning sanity:** CartPole reaches a mean return ≥ 150 over the last 20 episodes within 61,440 env steps, sync seeds 0–2 and async seed 0. This is a sanity threshold, not a benchmark.
7. **Exp 0 probes:** detected resources vs the cgroup quota; OMP threads and `CUDA_VISIBLE_DEVICES` per actor; call overhead; `ray.get` vs `ray.wait`; `ray.put` once vs pass-by-value; numpy zero-copy vs torch copy; an over-sized actor that never starts.
8. **Exp 2:** the time breakdown for sync vs async, with 2 actors + 1 GPU learner. It covers env step, inference, transfer, GAE, H2D, update, weight sync (d2h, put, get, load), idle per side, end to end and env steps/s, using steady-state medians after warmup. Each mode also gets one `ray.timeline()` trace, outside the timed runs.
9. **Exp 3:** 1/2/4 actors × env cost 0 / 400 µs × sync/async at a fixed global batch. Each case is predicted from Exp 2's per-phase times, then measured, with the cgroup throttling recorded.
10. **Exp 4:** RLlib PPO with 2 EnvRunners × 4 envs + 1 GPU Learner at the same batch sizes. Its timers are mapped to Exp 2's phases, next to raw per-call times.

**Optional:** the `ray.wait` mode at 2 and 4 actors (lag ≈ N − 1); two identical runs per mode (are they bitwise reproducible?); 8 actors over the quota; 1 vs 8 torch threads per actor; Block 3 Stop 6 (IMPALA/APPO, V-trace). Reading only: placement groups, actor fault tolerance, the dashboard, centralized GPU inference (SEED RL), multi-node.

**Completion.** `run_server_once.sh --impl mine --core` passes with `CORE_SUCCESS.txt`. Notes §2–§9 are filled from the logs and Block 3, with the phase table, the Exp 3 prediction made before the run, the lag/ratio explanation and the RLlib map.

**Files.** `day15/GUIDE.md`, `day15/notes.md`; `experiments/day15_ray/`: `rl_common.py`, `rl_ref.py`, `my_rl.py` (TODO 1–3), `rl_controls.py`, `workers.py`, `train.py`, `check_rl.py`, `ray_probes.py`, `rllib_ppo.py`, `summarize.py`, `read_timeline.py`, `find_symbols.py`, `run_server_once.sh`, `download_results.ps1`. The PPO surrogate, GAE and the phase-table format (`rl_common.PHASES`, `SYNC_PHASES`) are written for reuse on Days 16 and 19.

**Block 3 stops** (ray 2.60.0, line numbers checked by `find_symbols.py`):

1. `PPO.training_step`: sample → update → `sync_weights`, and the EMA timers.
2. `EnvRunnerGroup.sync_weights`: one `ray.put`, fire-and-forget `set_state`.
3. `SingleAgentEnvRunner._sample`: `WEIGHTS_SEQ_NO` per timestep, `truncated`, `eps.cut`, the stale-weights guard.
4. `Learner.update`: one version per call, H2D in `_convert_batch_type`, the PPO ratio.
5. The GAE connector and `compute_value_targets`: terminated vs truncated, and which critic produces the values.
6. Optional: IMPALA/APPO's async path and V-trace.
7. Ray core: the cgroup CPU count, `OMP_NUM_THREADS`, `CUDA_VISIBLE_DEVICES` at 0 GPUs, opt-in torch zero-copy.

**Risks.**

- The host's CPUs are shared, and the container's quota (7.68 CPUs on the pre-test host) is far below `os.cpu_count()` (64). Ray detects 7, so more than 6 one-CPU actors next to the learner never start without `--ray-num-cpus`. Every run records `cpu.max` and the throttling counters, and timings are compared only within a host.
- At these sizes the GPU learner is host-bound (about 3.8 ms per optimizer step whatever the batch or width). That hides real GPU-work scaling: "learner-bound" here means Python and launch overhead.
- RLlib's own timers are EMAs (coefficient 0.01), so a short run reports mostly its first iteration. The comparison uses raw wrapped call times next to them.
- A timing in an async iteration includes waiting. `transfer` there contains queueing behind the busy learner.

### Day 16 brief: training → rollout weight sync, a 2-GPU FSDP2 trainer → a separate inference process

**Goal.** Move a trainer's new weights into a running inference engine correctly and measure each phase. The trainer is sharded (FSDP2, 2 ranks), keeps FP32 master weights in a training layout, and the engine is a separate BF16 process with a fused layout, a KV/prefix cache and requests in flight. Day 15 moved a 36 KB policy through Ray's object store; today one sync moves 45 MiB to 2.2 GiB. The day teaches what an RL system's "publish weights" step really is: gather, convert, transfer, swap atomically, and prove it with a test that has power. vLLM serving (continuous batching, TTFT) is Day 17; `response_mask` and the verl update trace are Day 18.

**Components** (written 2026-11-28: [GUIDE](day16/GUIDE.md), [notes](day16/notes.md), [experiments/day16_weight_sync](experiments/day16_weight_sync/README.md)):

| Piece | Where it runs | What it does |
| --- | --- | --- |
| Trainer | `torchrun --nproc_per_node 2`, FSDP2 `fully_shard` per block + root | `TrainerLM` (Llama-style: RMSNorm, RoPE, GQA, SwiGLU, tied embedding; separate q/k/v and gate/up, FP32 + AdamW, BF16 autocast). Streams full tensors out of the `Shard(0)` DTensors bucket by bucket, casts to BF16 on rank 0 |
| Engine | a third process spawned by rank 0 (`cuda:1`, or `cuda:0` for `ipc_same`) | `InferLM` (BF16, fused `qkv_proj` / `gate_up_proj`, KV cache, prefix cache), greedy decode, a state machine running → paused → updating, a weight version on every token |
| Transports | trainer rank 0 → engine | `shm_pageable`, `shm_pinned` (host bucket in `/dev/shm`), `ipc` / `ipc_same` (CUDA IPC handle of the trainer's GPU bucket, opened once), `nccl` (a 2-rank `ProcessGroupNCCL` of its own, one broadcast per 256 MiB bucket) |
| Model sizes | — | S 23.6 M, M 190 M, L 1.15 B parameters (45 / 360 / 2,189 MiB in BF16) |

No vLLM install: vLLM v0.33.0, verl v0.9.1 and OpenRLHF v0.11.2 are shallow source clones for Block 3, pinned by commit. torch 2.14.1+cu130 is the image's wheel.

**Required checks** (all run by `run_server_once.sh --core`):

1. **Gather (Exp 1, size L):** placements per rank, the keys of `named_parameters` / `state_dict` / `get_model_state_dict(full_state_dict, cpu_offload)` per rank and the tie; `full_tensor()` = `redistribute(Replicate)` = cat of shards; peak GPU memory and time of whole-GPU, whole-CPU, per-tensor, per-bucket and per-unit gathers.
2. **Layout and protocol (`check_layout.py`, one GPU):** the converter reproduces the trainer's logits (FP32 to 1e-4, BF16 within tolerance), covers every engine tensor once, keeps the tie, loads in place, raises on a shape error; bucket pack/unpack with mixed dtypes and 256 B alignment; the update protocol's RPC order, refusals, version and cache reset; KV-cache decode vs no-cache recompute.
3. **Transports (Exp 2):** host copies pageable vs pinned vs registered shm, CUDA IPC open/read/lifetime on the same and the peer GPU, NCCL broadcast vs size and many-small vs one-large; then 5 transports × 3 sizes with the phase table (pause, gather, cast, pack, d2h, h2d, nccl, load, wait, reset, finish, e2e) and a digest check after every timed sync; per-tensor vs bucketed at size M.
4. **Semantics (Exp 3):** pretrain the S model on a toy Markov language so greedy outputs are long and prompt-dependent, fine-tune v0 → v1, check **power** (engine v0 differs from trainer v1 before the sync), then after the sync: SHA-256 digest of every engine tensor vs an independent reference conversion, the tie, coverage, versions, prefix-cache state, greedy output on cached and fresh prompts (divergence allowed only at FP32 near-ties, margin < 0.25), teacher-forced log-prob gap. Over NCCL, pinned shm and IPC.
5. **Negative controls:** `one_rank_shard`, `qkv_order`, `transpose`, `missing_tie`, `skip_cache_reset` must each be caught, at lr 1e-3 × 16 steps and again at an RL-sized step (lr 1e-5 × 1, Exp 3b), with a record of which ones the greedy check alone misses.
6. **In-flight requests (Exp 4):** pause modes wait / abort / keep with 8 requests mid-decode: versions per token, pause time, wasted tokens, kept vs fresh prefill.
7. **Placement and memory (Exp 5):** the measured budget of every process (torch allocator and `nvidia-smi`), colocated vs split placement, lockstep vs free-running trainer ranks, sleep levels 1 and 2 with their wake cost.

**Optional:** bucket sizes 16 / 64 / 1,024 MiB; the semantic run with pause mode `keep` for the main sync; Block 3 Stop 7 (OpenRLHF). Reading only: vLLM's `update_weights` path end to end, the CuMem sleep allocator, multi-engine broadcast, engine-side TP, pipelined transfer.

**Completion.** `run_server_once.sh --impl mine --core` passes with `CORE_SUCCESS.txt`. Notes §2–§9 are filled from the logs and Block 3 with labels, including the P5 transport errors, the control × check matrix in both regimes and the measured memory budget.

**Files.** `day16/GUIDE.md`, `day16/notes.md`, `day16/assets/make_figures.py`; `experiments/day16_weight_sync/`: `d16_model.py`, `d16_common.py`, `engine.py`, `transports.py`, `sync_ref.py`, `my_sync.py` (TODO 1–4), `d16_controls.py`, `sync_main.py`, `check_layout.py`, `transport_bench.py`, `gather_probe.py`, `summarize.py`, `find_symbols.py`, `setup_sources.sh`, `run_server_once.sh`, `download_results.ps1`. Day 07's `fsdp_setup.py` is reused unchanged.

**Block 3 stops** (line numbers checked by `find_symbols.py`):

1. torch DCP: `get_model_state_dict`, `ranks_only` with `cpu_offload`, `DTensor.full_tensor`.
2. verl's per-tensor FSDP gather for the rollout.
3. torch CUDA IPC: `reduce_tensor`, the ref counter, `rebuild_cuda_tensor`, `ipc_collect`.
4. vLLM's Llama loader: stacked parameters, `QKVParallelLinear.weight_loader`, the tied head.
5. vLLM's weight-update RPCs, `pause_generation` modes, `reset_prefix_cache`, sleep / wake, weight versions.
6. verl's checkpoint engine and bucketed IPC transfer.
7. Optional: OpenRLHF's per-tensor broadcast and IPC update.

**Risks.**

- "Same greedy output" proves nothing if v0 and v1 already agree, and after an RL-sized step they nearly do. The power check and the digest carry the proof; the greedy check is a consequence.
- BF16 near-ties flip tokens even with identical weights, so an exact-match test fails on a correct sync. The margin rule needs the trainer's FP32 logits at the divergence.
- The engine shares `cuda:1` with trainer rank 1: memory numbers need `nvidia-smi` per process (host PIDs inside the container) as well as each allocator. A peer-GPU IPC open adds a CUDA context on the producer's GPU.
- NCCL group teardown and the TCPStore rendezvous between a torchrun job and a non-torchrun process hang if done on one end only.
- Timings are compared within one host. The cgroup CPU quota and `nvidia-smi topo -m` are recorded with every run.

### Day 17 brief: vLLM as the rollout backend, on one A100

**Goal.** Understand what an inference engine does between two forward passes, and measure it. Day 16 built a toy engine that decodes one request group at a time; a rollout engine instead runs a *scheduler*: every step it chooses which requests get how many tokens under a token budget, keeps their K/V in fixed-size blocks, shares blocks between requests with the same prefix, evicts and recomputes when memory runs out, and replays CUDA graphs for decode steps of changing batch size. The day builds that scheduler as a CPU simulator (the exercises), serves Qwen2.5-0.5B in vLLM 0.33.0 to measure the same quantities, calibrates the simulator's step cost on the measured steps, and compares its predictions with the measurements. RL-specific measurements: n samples per prompt with prefix caching, the response-length tail, log-prob batch invariance, speculative decoding. `response_mask` and the verl update trace are Day 18.

**Components** (written 2026-11-30: [GUIDE](day17/GUIDE.md), [notes](day17/notes.md), [experiments/day17_vllm_rollout](experiments/day17_vllm_rollout/README.md)):

| Piece | Where it runs | What it does |
| --- | --- | --- |
| Scheduler simulator | CPU, `/venv/main` | `sched_common.py` (requests, block pool base, discrete-event loop, step-cost model), `sched_ref.py` / `my_sched.py` (TODO 1 paged block pool with chained prefix hashes, refcounts and LRU eviction; TODO 2 one vLLM-v1 scheduler step: running first, token budget, chunked prefill, prefix hits, recompute preemption; TODO 3 TTFT / TPOT / ITL and nearest-rank percentiles), `check_sched.py` (16 hand-worked checks + 8 planted-bug controls), `sim.py` (the vLLM experiments replayed in the simulator, with a gap table) |
| vLLM engine | 1 × A100, `/workspace/venv-vllm` (vLLM 0.33.0 with its own torch) | `AsyncLLM` + EngineCore process; Qwen2.5-0.5B-Instruct (BF16) for serving, Qwen2.5-1.5B-Instruct as the speculative-decoding target with the 0.5B as draft; one engine at a time |
| Benches | vLLM venv | `serve_bench.py` (prefill probe, closed / open loop, coordinated omission, CPU), `graph_bench.py` (decode step per batch size per CUDA-graph mode), `chunk_bench.py`, `kv_bench.py`, `rl_bench.py` (n samples, length tail, waves), `logprob_bench.py`, `spec_bench.py`, `roofline.py` |
| Analysis | CPU | `calibrate.py` (step cost from measured decode steps + prefill probe), `tp_predict.py` ([derived] TP=2 vs two replicas), `summarize.py`, `day17/assets/make_figures.py` |

**Required checks** (all run by `run_server_once.sh --core`):

1. **Simulator:** `check_sched.py --impl mine` passes 16 checks (pool chain hash, allocate/free order, LRU eviction, longest-prefix lookup, shared refcounts; budget + chunked prefill, no chunking, `max_num_seqs` + threshold, prefix hits and isolation, recompute preemption, static batching; TTFT/TPOT by hand, percentiles, queueing in TTFT; parity with the reference on an 80-request mixed workload). The 8 controls are detected.
2. **Serving (Exp 1–4):** prefill probe; closed loop C = 1 … 256 (tokens/s, TTFT, TPOT p50/p99, Little's law); open loop at 0.25 … 1.2 × capacity; coordinated omission; frontend vs EngineCore CPU, detokenization off, `logprobs=1`.
3. **CUDA graphs (Exp 5):** decode step per batch size (1 … 256, including sizes just above a captured size) with graphs and with `enforce_eager`; KV blocks and start-up time each costs.
4. **Chunked prefill (Exp 6), KV pool and preemption (Exp 7), n samples with prefix caching (Exp 8), the length tail and static vs continuous waves (Exp 9).**
5. **Log-probs (Exp 10):** the same greedy targets alone, in a batch of 64, joined late into 128, and alone again, with default kernels and with `VLLM_BATCH_INVARIANT=1`; trainer (HF, FP32 and BF16) vs engine log-prob ratio.
6. **Speculative decoding (Exp 11):** 1.5B target alone and with the 0.5B draft (K = 4), copy and chat prompts, C = 1 and 64: tokens/s, TPOT, acceptance, tokens per step.
7. **Model vs measurement (Exp 12–14):** calibrate, roofline (HBM bandwidth, BF16 peak, a weight-streaming GEMM sweep), the calibrated simulator against every measurement, and the [derived] TP=2 vs DP=2 prediction.

**Optional (`--full`):** CUDA-graph modes PIECEWISE and FULL_DECODE_ONLY, chunked prefill with budget 512, n-gram speculation, draft K = 1 and 2.

**Completion.** `run_server_once.sh --impl mine --core` passes with `CORE_SUCCESS.txt`. Notes §2–§10 filled from the logs with labels, including the simulator's gap table and where it fails.

**Time.** Required items about 4 h 30 min (the core run itself took 18 min on the pre-test host); everything including the optional items about 5 h 20 min. The GUIDE's time budget gives the cut order.

**Block 3 stops** (vLLM v0.33.0 `4ba787ec`, line numbers checked by `find_symbols.py` against code lines only and the installed wheel): the scheduler step and preemption; KV blocks, hashes, prefix hits and free order; how the KV pool is sized; decode CUDA-graph sizes, padding and dispatch; the EngineCore process, `n` fan-out and output processing; batch-invariant kernels; speculative decoding config and proposers.

**Risks.**

- The serving defaults differ between the offline `LLM` class and `AsyncLLM` (here 2,048 vs 8,192 tokens per step, 128 vs 256 sequences); every bench records what vLLM resolved.
- A client that waits for its previous request before sending the next hides queueing delay (coordinated omission); open-loop latency is measured from the intended send time.
- One vLLM engine owns the GPU at a time; the runner waits until `nvidia-smi` shows no process before the next stage.
- Every timing is one host, one run. The simulator's agreement is reported per quantity, including where it is far off.

### Day 18 brief: verl + LLM RL semantics, on one A100

**Goal.** Write the token-level PPO loss of an LLM RL trainer and prove what it does: which tokens it trains (`response_mask`), how it normalizes over tokens, micro-batches and DP ranks, and that padding changes neither the loss nor the gradients. Keep the PPO ratio $r = \pi_\theta / \pi_{\mathrm{old}}$ apart from the rollout-correction weight $w = \pi_{\mathrm{old}} / \mu$ and measure both on a real model and a real engine. Trace one real verl update from the inside and check its loss against mine. Day 19 reuses the loss and batch code.

**Components** (written 2026-12-05: [GUIDE](day18/GUIDE.md), [notes](day18/notes.md), [experiments/day18_ppo_loss](experiments/day18_ppo_loss/README.md)):

| Piece | Where it runs | What it does |
| --- | --- | --- |
| Loss code | server CPU, `/workspace/venv-verl` | `ppo_ref.py` / `my_ppo.py` (TODO 1 `build_batch`, 2 `response_logprobs`, 3 `agg_loss`, 4 `ppo_policy_loss`, 5 `kl_estimate`, 6 `rollout_correction`, 7 `grpo_advantage`, 8 `minibatch_gradient`), `check_ppo.py` (24 checks on a tiny float64 Qwen2 + 8 planted-bug controls) |
| IS experiment | 1 × A100, `/workspace/venv-vllm` (Day 17's vLLM 0.33.0) | `rollout_bench.py` (seeded rollout at $T = 0.7$ with processed and raw log-probs), `ratio_exp.py` (FP32 HF trainer: the 2 × 2 of log-prob modes, $r$ and $w$ before and after one AdamW step, the μ-as-π_old and raw-μ controls, GPU padding parity, logits memory) |
| verl run | 1 × A100, `/workspace/venv-verl` (verl v0.10.0 + vLLM 0.34.0) | `verl_step.sh` (3 GRPO steps on GSM8K, colocated actor + rollout + reference, pinned to 16 CPUs), `hook/` (observe-only patches in every Ray worker), `read_verl_trace.py` (phase times, per-call $r$ / $w$, 6 checks) |

**Required:** concepts 1 (batch layout and masks), 2 (loss aggregation with a negative control), 7 (rollout correction vs the PPO ratio), 9 (verl's architecture, one traced update) and the "padding changes nothing" check. Chosen: GRPO advantages, KL control, the clipped loss variants. Optional: LM-head memory, rewards. Cut to reading: packing, RLOO, REINFORCE++, GAE. The GUIDE gives the reasons.

**Completion.** `run_server_once.sh --impl mine --core` passes with `CORE_SUCCESS.txt` (with `--impl mine` the IS experiment and the verl trace's parity check run my functions). Notes §2–§9 filled from the logs with labels.

**Time.** Required items about 4 h 30 min (the core run took 4 min 50 s on the pre-test host); everything about 4 h 55 min.

**Block 3 stops** (verl v0.10.0 `769b3e60`, vLLM v0.33.0 `4ba787ec`, checked by `find_symbols.py` against code lines and the installed copies): the batch and position ids; log-probs and the shift; `agg_loss` and the global normalizers; `compute_policy_loss_vanilla`; π_old, μ and the rollout-correction weights (and vLLM's raw vs processed log-probs); KL estimators; GRPO; the step loop; the OpenMP thread count from the affinity mask.

**Risks.**

- The container's affinity mask shows 128 CPUs while the cgroup allows 15.36 CPUs and 3,840 threads; verl sizes OpenMP from the mask. The run pins the job with `taskset -c 0-15`.
- verl v0.10.0 needs vLLM 0.34.0; the IS experiment stays on Day 17's vLLM 0.33.0 so Block 3 reads the engine that produced $\mu$. Two venvs.
- vLLM's seeded sampling is not bitwise reproducible across engine processes; checks compare quantities within one run.
- Three verl steps on one GPU are a trace, not a training curve.

### Days 16–20: LLM RL pipeline, capstone and report

Move weights from a sharded trainer to an inference engine, understand rollout scheduling, trace one verl update, and finish with a distributed PPO backend.

| Day | Topic | Build | Done when |
| --- | --- | --- | --- |
| 16 | Training → rollout weight sync | Gather FSDP2 shards (2-GPU trainer), convert the layout (fused QKV / gate-up, BF16, tied head), load into a separate inference process over host memory, CUDA IPC and NCCL (see the Day 16 brief) | After the sync the engine's greedy output equals the trainer's (outside BF16 near-ties), on outputs that differed before it; every engine tensor's digest matches; five negative controls caught; each phase timed |
| 17 | vLLM as the rollout backend | CPU continuous-batching scheduler; serve a small model in vLLM; read how decode CUDA Graphs handle changing batch sizes (deferred from Day 5) (see the Day 17 brief) | Tokens/s vs concurrency; TTFT measured |
| 18 | verl + LLM RL semantics | Token-level PPO loss with `response_mask`; rollout correction vs the PPO ratio; one traced verl GRPO update (see the Day 18 brief) | Padding changes neither loss nor grads; one verl update traced |
| 19 | Capstone: distributed PPO backend | Single-GPU and DDP backends for my PPO | 1-GPU vs 2-GPU update parity on a frozen batch |
| 20 | Performance report | Profile, fix one bottleneck, A/B test (forward/backward or distributed graph capture only if the bottleneck is launch-bound) | Report + 5-minute talk |

## How each day works

| Block | Time | What I do |
| --- | --- | --- |
| Design | 30 min | Sketch the data flow and communication diagram |
| Code | 2 h | Write the core implementation from scratch |
| Read | 1 h | Trace one call chain in the framework source |
| Run + summarize | 30–60 min | Run experiments, write `dayNN/notes.md`, commit |

Every reported number follows these rules: compile/warmup/steady state reported separately; synchronize before reading a timer; the slowest rank sets the step time; weak and strong scaling kept apart; RL reports always include rollout, update, weight sync and end-to-end time; negative results count if they are diagnosed.

## Repository layout

```
dayNN/                  GUIDE.md (walkthrough and checklist) + notes.md (300–600 word write-up) for each day
experiments/dayNN_*/    Code for each day, with its own README
common/                 Code shared between days
outputs/                Logs, checkpoints and measurements from runs (git-ignored)
```

## Setup

The current experiment environment is **one Linux Vast.ai instance with 2 × NVIDIA A100-SXM4-40GB**, connected by NV12. Use one process per GPU for all GPU experiments, with matching 1-GPU and 2-GPU baselines. Local Windows is used for editing and git. Days 13 and 14 each use a single **4-GPU instance** for their core runs. Day 13 uses Megatron Core `TP=2 × PP=2`, and Day 14 uses `EP=4`. Day 14 runs its one-GPU baseline on the same server. Day 15 needs only **one GPU** (the learner); its rollout actors are CPU-only, so its CPU quota matters more than its GPUs. Larger layouts are studied with a CPU simulator and labelled simulated.

The accepted image already includes Python 3.12, PyTorch 2.14.1+cu130, CUDA build 13.0 and NCCL 2.30.7; the host driver is 595.71.05. **Activate the existing environment before installing anything:**

```bash
cd /workspace/AI-Infra-Learning
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1
unset NCCL_P2P_DISABLE NCCL_SHM_DISABLE NCCL_ALGO
```

The project `.venv` is a symlink to the template's `/venv/main`. Non-interactive SSH commands may need `/venv/main/bin/python` explicitly. On a fresh environment only, install project dependencies from the requirements file (`torch>=2.13`); do not reinstall the host GPU driver:

```bash
python -m pip install -r requirements.txt
```

Check that PyTorch sees the GPUs:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())"
```

Run every script from the project root. Each experiment's README lists its commands and flags. The current remote project was uploaded as a minimal experiment copy, not a full git checkout; do not assume `git pull` is available there until a checkout is created.

## Current experiment hardware (accepted 2026-10-27)

| Machine | Configuration | Used for |
| --- | --- | --- |
| Vast.ai dual A100 | 2 × A100-SXM4-40GB, NV12; default NCCL `P2P/CUMEM/read`; EPYC 7532 host, about 30.72 CPU-equivalents of quota and 129 GB offered RAM | All current and upcoming GPU experiments: 1 → 2 GPU training, communication, profiling and correctness checks |
| Vast.ai 4 × A100 (rented per day) | 4 × A100-SXM4-80GB (Day 13 run) or 40GB (Day 13 stall follow-up, Day 14 pre-test and runs), NV12 between all pairs; topology logged per run | Day 13 Megatron Core `TP=2 × PP=2`; Day 14 `EP=4` and its one-GPU baseline on `cuda:0` of the same host. Stop, do not destroy, after downloading |
| Vast.ai 1 × A100 (Day 15, rented 2026-11-27) | 1 × A100-PCIE-40GB, driver 595.91.07, no NVLink; 64 visible CPUs (affinity 64) but a cgroup quota of 7.68 CPUs (`cpu.max` `768000 100000`), which Ray 2.60.0 truncates to 7; 377 GB RAM, `/dev/shm` 23 GB, 60 GB overlay disk. Ray 2.60.0 + RLlib + gymnasium 1.2.2 installed into `/venv/main` with torch pinned | Day 15 actor–learner runs: CPU rollout actors + one GPU learner. Record `cpu.max` and the throttling counters with every run. Stop, do not destroy, after downloading. The assistant's pre-tests ran on container 62799402, stopped from inside at 05:24 UTC on 2026-11-27. The personal runs on 2026-11-28 used container 63018167: 1 × A100-SXM4-40GB, driver 595.71.05, 128 visible CPUs, a 15.36-CPU quota (Ray: 15) and `/dev/shm` 31 GB. Rollout, PPO update and end-to-end time each took 1.8–1.9× as long as on the pre-test host |
| Vast.ai 2 × A100 (Day 16, rented 2026-11-28) | 2 × A100-SXM4-40GB, NV12, both GPUs NUMA 1 (CPU affinity 32-63,96-127), driver 595.71.05; AMD EPYC 7532 (2 sockets), 128 visible CPUs, cgroup quota 30.72 CPUs (`cpu.max` `3071999 100000`); 503 GB RAM, `/dev/shm` 62 GiB, 60 GB overlay disk; torch 2.14.1+cu130; vLLM v0.33.0, verl v0.9.1 and OpenRLHF v0.11.2 as source checkouts in `/workspace/src` (not installed) | Day 16 weight sync: a 2-rank FSDP2 trainer plus a third engine process sharing `cuda:1`. The assistant's pre-tests ran on container 63028731 (`ssh8.vast.ai:28583`, about 1.72 USD/h) and the stop was requested from inside at 15:41:46 UTC on 2026-11-28. The personal runs on 2026-11-30 used container 63320827 (`ssh5.vast.ai:38695`): same GPU model, NV12 and CPU quota, but GPU 0 on NUMA node 0 (CPU affinity 0-31,64-95) and GPU 1 on NUMA node 1; its stop was confirmed in the Vast console. Stop, do not destroy, after downloading |
| Vast.ai 1 × A100 (Day 17, rented 2026-11-30) | 1 × A100 80GB PCIe (no NVLink), driver 615.78.08, memory clock 1512 MHz, NUMA node 0 (CPU affinity 0-63,128-191); AMD EPYC 7763 (2 sockets), 256 visible CPUs, cgroup quota 30.72 CPUs (`cpu.max` `3071999 100000`); 1007 GB RAM, `/dev/shm` 62 GiB, 60 GB overlay disk; torch 2.14.1+cu130 in `/venv/main`; vLLM 0.33.0 (its own torch 2.14.0+cu130) in `/workspace/venv-vllm`; vLLM source v0.33.0 in `/workspace/src` | Day 17 vLLM serving, CUDA graphs, KV cache, speculative decoding and the simulator's calibration. The assistant's pre-tests ran on container 63336887 (`ssh2.vast.ai:12015`); stopped from inside the container at 16:01:24 UTC on 2026-11-30 (`stopping instance 63336887.`; \$1.44/h while running). Confirm the stop in the Vast console. Stop, do not destroy, after downloading |
| Vast.ai 1 × A100 (Day 18, rented 2026-12-05) | 1 × A100-SXM4-80GB, driver 595.91.07, 400 W, PCI 10:00.0; AMD EPYC 7763 (2 sockets), 128 visible CPUs (affinity 128), **cgroup quota 15.36 CPUs** (`cpu.max` `1536000 100000`), `pids.max` 3840; 1007 GB RAM, 60 GB overlay disk; `/workspace/venv-vllm` (vLLM 0.33.0, torch 2.14.0+cu130) and `/workspace/venv-verl` (verl v0.10.0, vLLM 0.34.0, ray 2.60.0, TransferQueue 0.1.12); verl and vLLM sources in `/workspace/src` | Day 18 loss checks, the IS experiment and the traced verl runs. The assistant's pre-tests ran on container 64250306 (`ssh8.vast.ai:35733`); stopped from inside the container at 18:06:10 UTC on 2026-12-05 (`stopping instance 64250306.`). Confirm the stop in the Vast console. Stop, do not destroy, after downloading |
| Local Windows workspace | Editor and git | Write/review code and notes; retain downloaded results |

The rented GPUs are allocated exclusively, but the entire host CPU/resources are not reserved. Keep `--condition shared` for the existing measurements and repeat timing experiments against their own baselines. P2P is enabled by default; disabling it is only a command-local comparison experiment.

Day 02 acceptance: ring self-test and parity/negative controls passed; 256 MiB builtin all-reduce took about 1.75 ms (153 GB/s), strong scaling reached about 1.40×, and weak throughput scaling about 1.94×. See [Day 02 notes](day02/notes.md) and the [acceptance report](outputs/vast_acceptance_20261027/report.zh-CN.md) for settings and limits. Historical Day 01 timings retain their original machine provenance and are not A100 baselines.

SSH: the endpoint changes with each rental (recent ones: `23.127.144.217:26936`, `ssh6.vast.ai:20163`); take the current host and port from the Vast.ai instance page. Project `/workspace/AI-Infra-Learning`. Rentals also differ in CPU/NUMA placement (the Day 4 pre-test host had the GPUs on different NUMA nodes, the Day 4 run host on the same one), and P2P-disabled sync costs differed by up to ~5× between rentals (~15 to ~75 ms per 105 MiB): record `nvidia-smi topo -m` with every run and compare timings only within a host. `/workspace` currently uses container storage, not a persistent volume: download needed results before recycle/destroy. An idle running instance is still billed.
