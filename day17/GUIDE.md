# Day 17: vLLM as the rollout backend (continuous batching, paged KV, CUDA graphs, RL rollouts on one A100)

> **Status, 2026-11-30 [pre-test].** Written and pre-tested by the assistant on 1 × A100 80GB PCIe (Vast.ai container 63336887). The reference core run `day17_20261130T151656Z_ref` passed 23 required stage checks; the `--impl mine` plumbing run `day17_20261130T151656Z_mine` stopped at the stubs with exit 3 as intended; the full run `day17_20261130T153525Z_ref_full` repeated every core stage and ran the six optional stages, all with exit 0. Archives and manifests were verified on Windows ([Appendix A](#appendix-a-server-pre-test-assistant-run-2026-11-30-pre-test)). The instance was stopped afterwards.

> **December 5 rerun [measured].** The `ref` and `mine` core runs completed in that order on one A100-SXM4-80GB, both with exit code 0. The figures and values labeled [pre-test] come from the original PCIe run. The [Day 17 notes](notes.md) contain the full rerun results, the P1–P18 review, and the source-reading answers.

| Question | December 5 ref | December 5 mine | Interpretation |
| --- | ---: | ---: | --- |
| Does a fixed input reproduce the scheduler trace? | 474 steps, 19 preemptions | 474 steps, 19 preemptions | The traces for all 80 requests produced the same digest. The `mine` implementation passed all 16 checks. |
| Closed-loop throughput and p99 TTFT at C = 256 | 34,468 tok/s / 457.5 ms | 34,656 tok/s / 600.7 ms | Throughput differed by only 0.55%. Tail latency varied more between runs. |
| Open-loop p99 TTFT at 0.90× capacity | 2.81 s | 1.98 s | At 115.2 req/s, first-token waits already reached seconds. A latency target requires a separate check from the 128 req/s closed-loop capacity measurement (counted in the window; 135.4 req/s from output tokens, see P9). |
| Speedup from continuously refilling slots over static waves | 1.82× | 2.52× | Continuous batching finished sooner in both runs. The speedup also depends on the sampled response lengths. |
| Sequence and log-prob agreement with fixed reductions | 8/8 sequences, 100% bitwise log-prob agreement in all three comparisons | 8/8 sequences, 100% bitwise log-prob agreement in all three comparisons | P15 checks the separate question of whether the trainer reproduces these scores. |

The `ref` and `mine` switches select the CPU simulator implementation. Its fixed-input trace tests the scheduler. Both GPU benchmarks use the same vLLM backend. [Reference run](../outputs/day17_downloads/day17_20261205T142544Z_ref/session_day17_20261205T142544Z_ref/summary.md) · [My run](../outputs/day17_downloads/day17_20261205T142544Z_mine/session_day17_20261205T142544Z_mine/summary.md)

## Required to close Day 17 (about 4 h 30 min including the run)

| # | You can explain | Evidence | Where |
| --- | --- | --- | --- |
| 1 | **Continuous batching under a token budget.** What one scheduler step decides (running requests first, then waiting ones; tokens per request; chunked prefill), why a prompt and decodes share a step, and what the budget and `max_num_seqs` trade | `check_sched --impl mine` PASSED (`step` group); `serve.log` closed loop; `chunk_*.log` | §1, §5, TODO 2, Stop 1 |
| 2 | **Paged KV and prefix caching.** Blocks and block tables, the chained block hash, longest-prefix hits that never include the last token, refcounts, the free queue's two ends, recompute preemption; the KV pool size from `gpu_memory_utilization` | `check_sched` (`pool`, `step.prefix_*`, `step.preempt_recompute`); `kv.log`; `prefix.log` | §2, TODO 1, Stops 2–3 |
| 3 | **Why decode is memory-bound and prefill compute-bound**, with this GPU's measured bandwidth and peak, and how far the real step is from the bound | `roofline.log`, `graph_default.log` | §3 |
| 4 | **Serving metrics that do not lie.** TTFT, TPOT / ITL, e2e, p50 / p99 (nearest rank), closed vs open loop, Little's law, coordinated omission, steady state | `check_sched` (`metrics`); `serve.log` CLOSED / OPEN / OMISSION | §4, TODO 3 |
| 5 | **Decode CUDA graphs with changing batch size.** Capture sizes, padding to the next size, FULL vs PIECEWISE, the memory and start-up cost, eager vs graphs per B | `graph_default.log`, `graph_eager.log` | §6, Stop 4 |
| 6 | **The engine's processes and CPU.** `AsyncLLM` in your process, `EngineCore` in a child, IPC, detokenization and log-prob cost against the cgroup quota (30.72 pre-test, 15.36 personal run) | `serve.log` CPU columns and `CPU` section | §4, Stop 5 |
| 7 | **RL rollouts.** n samples sharing a prompt's blocks, the response-length tail, static vs continuous waves, log-probs vs batch composition and batch-invariant mode, and what that means for Day 15–16's ratio | `prefix.log`, `tail.log`, `logprob*.log` | §7, Stop 6 |
| 8 | **Speculative decoding, measured.** Acceptance, tokens per step, the draft's cost, why the gain shrinks with batch size | `spec_none.log`, `spec_draft.log` | §8, Stop 7 |
| 9 | **The simulator vs the engine.** What the calibrated step-cost model predicts well, where it is wrong and why; the [derived] TP=2 vs two replicas answer | `sim_cpu.log`, `calibrate.log`, `sim_calib.log` gap table, `tp_predict.log` | §9 |

**Done means**

- [ ] P1–P16 predicted in notes §1 *before* opening the answers.
- [x] `my_sched.py` TODO 1–3 written; `check_sched.py --impl mine` passes 16 checks on the server; `sim.py --impl mine` runs.
- [x] `run_server_once.sh --impl mine --core` finished with exit 0 and `CORE_SUCCESS.txt`; the archive and manifest verified locally (archive SHA-256 and 90/90 manifest entries).
- [x] Instance stopped (not destroyed) and the stop confirmed in the Vast console.
- [x] Notes §2–§10 filled from your logs with labels; §8 holds the Block 3 map; the Questions answered in §9.

**Optional (not needed to close the day):** P17–P18; the full-mode stages (CUDA-graph modes PIECEWISE and FULL_DECODE_ONLY, chunked prefill with budget 512, n-gram speculation, draft K = 1 and 2); Block 3 Stop 7's proposer code. Reading only: disaggregated prefill, KV offload / connectors, multi-LoRA, structured output, data-parallel engines.

**Scope on purpose.**

- **Hardware.** One A100 80GB per run (PCIe for the pre-test, SXM4 for the personal rerun). One vLLM engine owns the GPU at a time; the runner waits for `nvidia-smi` to show no process between stages. No 2-GPU experiment: tensor parallelism is a [derived] prediction (§9).
- **Models.** Qwen2.5-0.5B-Instruct (BF16, 494 M parameters: small enough that host overheads are visible) for serving; Qwen2.5-1.5B-Instruct as the speculative-decoding target with the 0.5B as its draft (same tokenizer). Both ungated, cached in `/workspace/.hf_home`, run with `HF_HUB_OFFLINE=1`.
- **Engine.** vLLM 0.33.0 (`4ba787ec`), V1 engine with the V2 model runner, FlashAttention backend, `torch.compile` + CUDA graphs `FULL_AND_PIECEWISE` (the default), async scheduling on. Every bench records what vLLM resolved (`ENGINE {...}` line).
- **Not repeated.** CUDA-graph capture/replay basics (Day 03 follow-up, Day 05 closure), TP / Megatron (Days 11–13), the Ray PPO loop (Day 15), weight sync, pause modes, prefix-cache reset after an update and the BF16 vs FP32 gap at equal weights (Day 16). Today links back to them.

---

## Time budget and cut order

| Block | README budget | Required | Optional |
| --- | --- | --- | --- |
| 1 Design | 30 min | P1–P16, about 2 min each with the numbers given (35 min) | P17–P18 (+8 min) |
| 2 Code | 2 h | Stage 0 read (10 min), TODO 1 pool (35), TODO 2 step (45), TODO 3 metrics (15), Stage 4 simulator + controls (15): 2 h | — |
| 3 Read | 1 h | Stops 1–6 (50 min) + 10 min for notes §8 | Stop 7 (+10 min) |
| 4 Run + summarize | 30–60 min | upload (5), `setup_vllm.sh` on a fresh instance (10), `--impl mine --core` (18 min on the pre-test host; write notes while it runs), download + stop (5), notes §2–§10 (35) | `--full` (+6 min of run time), reading the optional logs (+15) |

**Required only:** about 4 h 30 min (35 + 120 + 60 + 55 min; the 18-min run overlaps the notes).
**Everything, optional included:** about 5 h 20 min (+8 min P17–P18, +10 min Stop 7, +6 min of extra run time, +15 min reading the optional logs, +10 min of notes for them).

**Cut order if you run out of time:**

1. Run with `--core`, not `--full`, and skip P17–P18 and Stop 7.
2. In §9, read the gap table instead of explaining every row; keep the three worst rows.
3. Drop Stop 5's output path (keep the process picture).
4. Run the server with `--impl ref` and defer the `--impl mine` rerun. TODO 1–3 must still pass `check_sched.py --impl mine` on the server.

---

## What is new today (and what you already have)

You already have: CUDA-graph capture and replay, static shapes and why a graph needs fixed addresses (Day 03 follow-up, Day 05 closure); BF16 numerics (Day 09); TP all-reduces per layer (Days 11–13); an actor–learner loop with `policy_version` and the PPO ratio (Day 15); a toy engine with a KV cache, prefix cache, pause modes and a weight version per token (Day 16). Day 16's engine decoded one group of requests at a time, each with its own contiguous cache.

New today:

- **A scheduler between forward passes.** Every step chooses which requests run and how many tokens each computes, under a token budget. Prefill and decode are the same operation ("compute these tokens' K/V"), so they share a step.
- **Memory as fixed-size blocks.** K/V live in 16-token blocks, addressed through a per-request block table; identical prefixes share blocks by a chained hash; when blocks run out a request is evicted and later recomputed.
- **A cost model of one step**, measured, and a simulator built on it whose predictions you check against the engine.
- **Measurement discipline for latency:** what a percentile means, when Little's law must hold, and how a load generator can hide queueing.
- **What an RL rollout asks of the engine:** many samples of one prompt, a long tail of response lengths, log-probs that depend on the batch, and speculative decoding.

---

## Concept map

| Concept | Class | Taught at | Exercised by |
| --- | --- | --- | --- |
| Static vs continuous batching, waves | required | §1 P1, §7 P13 | `step.static`, `tail.log` WAVES, `sim tail` |
| Token budget `max_num_batched_tokens`, `max_num_seqs`, defaults per entry point | required | §1 P2, Stop 1 | TODO 2, `step.budget_chunked`, `step.seqs_threshold` |
| Prefill and decode in one step; chunked prefill; `long_prefill_token_threshold` | required | §1, §5 P10 | `chunk_off` / `chunk_on`, `step.no_chunk` |
| Head-of-line blocking (FCFS without chunking) | required | §5 | `step.no_chunk`, `chunk_off` |
| Paged KV blocks, block table, internal fragmentation | required | §2 P3 | TODO 1, `sim frag` |
| Chained block hash, longest-prefix hit, never the last token | required | §2 P4 | `pool.chain`, `pool.lookup_prefix`, `step.prefix_hit` |
| Refcounts, free queue (hashed to the back, unhashed to the front), LRU eviction | required | §2 P4 | `pool.alloc_free`, `pool.evict_lru`, `pool.share_refcount` |
| KV pool size: utilization, profiling run, graph memory | required | §2 P5, Stop 3 | `kv.log` |
| Recompute preemption (newest first, no admission that step) | required | §2 P6, Stop 1 | `step.preempt_recompute`, `kv.log`, `sim preempt` |
| Decode memory-bound vs prefill compute-bound, roofline, ridge point | required | §3 P7–P8 | `roofline.log` |
| TTFT, TPOT / ITL, e2e, p50 / p99 nearest rank | required | §4, TODO 3 | `metrics.*`, `serve.log` |
| Closed vs open loop, Little's law, coordinated omission, warm-up | required | §4 P9 | `serve.log` OPEN / OMISSION |
| Frontend vs EngineCore processes, CPU per token | required | §4 Q4, Stop 5 | `serve.log` CPU |
| Decode CUDA graphs: capture sizes, padding, FULL / PIECEWISE, memory | required | §6 P11–P12, Stop 4 | `graph_*.log` |
| n samples per prompt with prefix caching | required | §7 P14 | `prefix.log`, `sim prefix` |
| Response-length tail and the straggler cost | required | §7 P13 | `tail.log` |
| Log-probs vs batch composition, batch-invariant kernels | required | §7 P15, Stop 6 | `logprob.log`, `logprob_bi.log` |
| Speculative decoding: draft model, n-gram, acceptance, tokens per step | required (draft) / optional (n-gram, K sweep) | §8 P16, P18, Stop 7 | `spec_*.log` |
| Simulator calibration and the gap table | required | §9 | `calibrate.log`, `sim_calib.log` |
| TP=2 vs two replicas | [derived] | §9 P17 | `tp_predict.log` |
| Async scheduling, disaggregated prefill, KV offload | reading-only | Stop 1 SEARCH | — |

---

## Read this first: the processes and where the clock is

- **Your process** runs the bench and vLLM's `AsyncLLM` frontend: it turns a request into an `EngineCoreRequest`, receives outputs, detokenizes, computes log-prob objects and yields `RequestOutput`s to your `async for`. Every bench timestamps each token **here**, when its output arrives (`vllm_common.stream_request`, output kind `DELTA`). That is the latency a rollout worker sees.
- **The EngineCore process** (a child, `VLLM::EngineCore` in `ps`) runs the busy loop: take new requests from a ZMQ socket, `schedule()`, run the model on the GPU, `update_from_output()`, send the outputs back over another socket. With async scheduling on, it schedules step N+1 while step N runs on the GPU.
- **Defaults depend on the entry point.** The offline `LLM` class and the OpenAI server get their budget from a per-hardware table (`arg_utils.py:2940`); `AsyncLLM` built directly falls back to `SchedulerConfig`'s 2,048 tokens and 128 sequences. The benches set `max_num_seqs=256` (the sweep goes to 256 clients) and keep the 2,048-token budget; every log's `ENGINE {...}` line shows what was resolved.

Record the host with every run (`environment.log`): GPU model and memory clock, `nvidia-smi topo -m`, NUMA, `cat /sys/fs/cgroup/cpu.max` (30.72 CPUs here), RAM, `/dev/shm`, both Pythons' versions. Compare timings only within one host.

## Files

See [experiments/day17_vllm_rollout/README.md](../experiments/day17_vllm_rollout/README.md) for every file and command. You edit `my_sched.py`; you read `sched_common.py` first and `sched_ref.py` after your version runs.

---

## Block 1: Design (35 min). Predict first, then open the answer

Write each prediction in notes §1 before opening its answer. Numbers in the answers are from the pre-test runs ([Appendix A](#appendix-a-server-pre-test-assistant-run-2026-11-30-pre-test)) unless a line says otherwise. Model facts you need: Qwen2.5-0.5B has $L = 24$ layers, hidden 896, 14 query heads and 2 KV heads of dimension 64, MLP width 4,864, vocabulary 151,936, a tied embedding; 494 M parameters, about 0.92 GiB in BF16.

### The system at a glance

Every GPU stage runs one vLLM engine as two processes on one GPU; the CPU-side stages are short processes that read what the GPU stages wrote. Each box lists what the process receives (IN), what it does (DOES) and what it hands on (OUT). The numbers are from the core pre-test run [pre-test].

![Day 17 system block diagram: the bench process with the AsyncLLM frontend and load generator, the EngineCore process with its input thread, scheduler, KV cache manager, model runner and output thread, the GPU's memory, and the CPU-side simulator, analysis and runner](assets/d17_system.svg)

| Process | Inputs | Responsibilities | Outputs |
| --- | --- | --- | --- |
| ① Bench process: `AsyncLLM` frontend | prompt token ids and `SamplingParams` from the load generator; `EngineCoreOutputs` from ② over ZMQ | check the parameters and build an `EngineCoreRequest`; fan out `n > 1` into child requests (`ParentRequest`); `OutputProcessor`: detokenize, build log-prob objects, one `RequestOutput` delta stream per request | `EngineCoreRequest` to ② over ZMQ; `RequestOutput` deltas to the load generator |
| ① Bench process: load generator (`vllm_common.py`) | concurrency $C$, Poisson rate, lengths, prompts | closed, open and omission loops; timestamp every token when it arrives; CPU per process; vLLM counters | `<stage>.log` and `<stage>.json` (TTFT, TPOT, ITL, tokens/s, CPU) |
| ② EngineCore: input thread | request bytes from ZMQ | decode them and put them on the busy loop's input queue | new requests for the scheduler |
| ② EngineCore: scheduler | new, waiting and running requests; free blocks | fill one step's budget (2,048 tokens, at most 256 sequences): running requests first, then waiting ones; chunked prefill; prefix hits; preempt the newest request when blocks run out | tokens per request and block tables for this step |
| ② EngineCore: KV cache manager | allocate, free and lookup calls from the scheduler | 16-token blocks with reference counts; hash chain to block for prefix hits; free queue with unhashed blocks at the front and hashed ones at the back | block ids, which address ③'s KV pool |
| ② EngineCore: model runner (in ② with one GPU) | the scheduler's output for the step | copy ids, positions, slot mapping and block tables into fixed buffers; pad to a captured size and replay the FULL (pure decode) or PIECEWISE CUDA graph, else run eager; sample; with speculation, run the proposer and the rejection sampler | token ids and log-probs, applied by `update_from_output` |
| ② EngineCore: output thread | the step's outputs | serialize tokens, log-probs and finish reasons | `EngineCoreOutputs` to ① over ZMQ |
| ③ GPU memory | kernels from the model runner | hold the weights (0.92 GiB), the KV pool (335,667 blocks, 61.5 GiB), the CUDA graphs (51 sizes, about 0.3 GiB) and one step's activations | — |
| ④ Simulator (`check_sched.py`, `sim.py`) | `my_sched.py` or `sched_ref.py`; step costs (round numbers or `calib.json`); measured `<stage>.json` | model ②'s scheduler and block pool on a simulated clock; 16 checks and 8 planted bugs; replay Exp 2–9 | `CHECK` and `VERDICT` lines, `sim_*.json`, `GAP` lines (simulated / measured) |
| ⑤ Analysis (`calibrate`, `roofline`, `tp_predict`, `summarize`, `make_figures`) | `graph_default.json`, `serve.json`, every `<stage>.json` | decode step table and µs per prompt token; roofline on ③ (copy, GEMM peak, bounds); TP = 2 against two replicas [derived]; tables and figures | `calib.json` to ④, `roofline.json`, `tp_predict.json`, `summary.md`, `figures/` |
| ⑥ Runner (`run_server_once.sh`) | the mode (`--quick`, `--core`, `--full`) and `--impl ref` or `mine` | start the stages in order, one engine at a time; wait for an idle GPU; check each stage's final line | the session directory, `SHA256SUMS`, the archive and its `.sha256` |

### §1 Continuous batching: one step, one budget

A step is one forward pass over a set of *tokens*. vLLM v1 does not distinguish phases: each request has `num_computed_tokens` and a total length (prompt + generated), and a step gives it `n` new tokens to compute. A decode has $n = 1$; a prompt's $n$ is its remaining length, or a chunk of it. One step's scheduler (`scheduler.py:699`):

1. **Running requests first**, in order: $n = \min(\text{remaining}, \text{budget})$, capped by `long_prefill_token_threshold`; allocate blocks for them; if blocks run out, **preempt the newest running request** and retry.
2. **Then waiting requests** (FCFS), only if nobody was preempted this step: look up the prefix cache, take what fits in the budget and in `max_num_seqs`, allocate.
3. The model runs once over every scheduled token; requests whose tokens are now all computed sample one token.

Static batching instead admits a batch and runs it until **every** member is done.

**P1.** Closed loop, prompt 256 and output 256 random tokens, one engine, budget 2,048. A step with $B$ decoding requests takes about 1.88 ms at $B = 1$, 2.32 ms at $B = 64$, 5.14 ms at $B = 256$ (pure decode, CUDA graphs). Predict output tokens/s and TPOT p50 at C = 1, 64 and 256 clients. Which is closer to the pure-decode prediction, C = 64 or C = 256, and why?

<details><summary>Answer P1</summary>

Pure decode predicts $C / t_{\text{step}}(C)$: 532, 27,600 and 49,842 tokens/s. Measured [pre-test, `serve.log`]:

| C | tokens/s | TPOT p50 | TTFT p50 / p99 |
| --- | --- | --- | --- |
| 1 | 518 | 1.88 ms | 12.0 / 13.8 ms |
| 64 | 20,823 | 2.80 ms | 60.8 / 172.2 ms |
| 128 | 29,035 | 4.06 ms | 72.4 / 93.8 ms |
| 256 | 34,787 | 6.81 ms | 84.6 / 676.4 ms |

C = 1 reaches 97 % of the prediction: each request also pays its prefill (TTFT 12 ms in a 0.49 s request). C = 64 reaches 75 % and C = 256 reaches 70 %: neither is much closer. What the pure-decode number leaves out is the prompts. Every finished request is replaced by one with a 256-token prompt, so 85 (C = 64) and 137 (C = 256) prompts arrive per second. At the calibrated 8.69 µs per prompt token that is $85 \times 256 \times 8.69$ µs $= 0.19$ s and $137 \times 256 \times 8.69$ µs $= 0.30$ s of prefill per second [derived]: 19 % and 30 % of the GPU's time, close to the measured 25 % and 30 % shortfall. The prefill is mixed into decode steps, which is why TPOT rises above the pure step (2.80 vs 2.32 ms, 6.81 vs 5.14 ms).

At C = 256 the TTFT p99 jumps to 676 ms (459 ms in the full run: tail percentiles moved by up to 2 times between runs, Appendix A.4). C = 256 equals `max_num_seqs`, and with fixed lengths the clients finish and restart together: a wave of new prompts queues behind the 2,048-token budget (P2). That reading fits the p99 but was not traced [not isolated].

![Closed-loop throughput and TPOT, measured vs the calibrated simulator](assets/d17_closed_loop.svg)

</details>

**P2.** All 256 clients send their first 256-token prompt at once. With a budget of 2,048 tokens per step, how many prompts can the first step admit, and roughly how many steps pass before the last prompt gets its first token? What would a budget of 8,192 change, and what would it cost the requests that are already decoding?

<details><summary>Answer P2</summary>

The first step admits 8 prompts ($8 \times 256 = 2{,}048$). Each later step first gives every running request its one decode token, then fills the rest of the budget with prompts, chunking the last one: about 7 new prompts per step while few are running. All 256 are admitted after about 35 steps. Those steps carry about 2,048 tokens each, above the largest captured graph size (512), and one 2,048-token prompt alone has a TTFT of 22 ms [pre-test, `serve.log` PREFILL]. So the last prompt's first token arrives after roughly $35 \times 20$ ms $\approx 0.7$ s [derived]. The steady-state TTFT p99 at C = 256 was 676 ms and 459 ms in two runs [pre-test], the same size, which is why P1 reads it as waves.

At 8,192 the first step completes 32 prompts. Eight steps would spend the entire budget on the 65,536 prompt tokens alone. Giving each active decoder one token per step leaves some prefill for step 9 [derived, fixed 256-token prompts, no early finishes]. Fewer steps can shorten the last prompt’s TTFT; wall time also depends on the cost of each mixed step. The running requests pay: each of those steps holds every decoder for the whole step. `chunk_off` measured that case: 32 decoders and a 7,000-token prompt in one step gave a max ITL of 43–49 ms, 20 times the 2.27 ms normal gap. The budget trades the waiting prompts' TTFT against the running requests' ITL.

</details>

**Question 1.** vLLM caps a step by tokens, not by requests. Why is a token budget the right unit for a step's cost (look at §3: what does a step's time depend on), and what does `max_num_seqs` protect that the token budget does not?

### §2 Paged KV, prefix caching, preemption

K/V for every token of every layer: $2 \times L \times n_{kv} \times d_h \times 2$ bytes $= 2 \cdot 24 \cdot 2 \cdot 64 \cdot 2 = 12{,}288$ bytes per token. vLLM stores them in blocks of 16 tokens (192 KiB per block across all layers). A request owns a **block table**, the list of its block ids; attention kernels read K/V through it, so a request's blocks need not be contiguous.

A full block gets a hash that chains to its parent block: $h_i = H(h_{i-1}, b_i, e)$, where $b_i$ is block $i$'s tokens and $e$ the extra keys (`kv_cache_utils.py:707`). A new request looks up its blocks' hashes in order and stops at the first miss (`single_type_kv_cache_manager.py:796`). The hit is capped at `num_tokens - 1` (`kv_cache_manager.py:302`): the step must compute at least one token to have logits to sample from. A block's refcount counts the requests using it. A freed block with a hash goes to the **back** of the free queue and keeps its hash (still a hit); a block without one goes to the **front** (`block_pool.py:845`–`:847`). New blocks are taken from the front, and taking a block that still has a hash evicts it from the cache. Blocks are registered in the cache when they are **allocated**, for every block that will be full after the step (`kv_cache_manager.py:621`–`:625`).

**P3.** Why must block $i$'s hash include block $i-1$'s hash, and not only block $i$'s tokens? Construct two prompts for which a tokens-only hash would give a wrong hit. Then: with 16-token blocks, what is the expected waste per sequence (the unused part of its last block), and what fraction of the KV is that for the rollouts of Exp 9 (median response about 243 tokens)?

<details><summary>Answer P3</summary>

A block's K/V depend on every earlier token: K and V of layer 2 onward are functions of the hidden states, which attended to the whole prefix. Prompts `A B` and `C B` with the same block `B` have different K/V for `B`. A tokens-only hash would give `C B` the K/V computed after `A`: a silent wrong answer, no crash. Control `no_parent_hash` drops the parent and is caught by `pool.chain` and `step.prefix_isolation`.

Waste: the last block is uniformly between 1 and 16 tokens full, so on average $(16 - 1)/2 = 7.5$ slots are unused per sequence. [pre-test, `sim_calib.log` `frag`, the measured Exp 9 lengths]: 7.6 unused slots per sequence with 16-token blocks, 1.85 % of the allocated KV; with 64-token blocks 7.0 %, with 128-token blocks 13.7 %. Paging moved the waste from "reserve the maximum length" (what Day 16's toy engine did) to under one block per sequence.

</details>

**P4.** Exp 8: 32 different prompts of 1,024 tokens, `n = 8` samples each at temperature 1, 256 output tokens, prefix caching on. vLLM fans `n = 8` out into 8 child requests that arrive together. How many prompt tokens are prefix-cache hits in total (exactly)? Predict the peak number of KV blocks in use with caching on and off.

<details><summary>Answer P4</summary>

Each prompt has 64 full blocks, but the hit never includes the last token, so the lookup covers $\lfloor (1024 - 1)/16 \rfloor = 63$ blocks. The first child misses, its 63 blocks are registered when they are allocated, and the other 7 children of the same prompt hit them **in the same step**. Hits $= 32 \times 7 \times 63 \times 16 = 225{,}792$ of $32 \times 8 \times 1024 = 262{,}144$ prompt tokens (86.1 %).

Peak blocks: with caching, 63 shared blocks per prompt plus each child's own 64th block and 16 blocks of output: at most $32 \cdot 63 + 256 \cdot 17 = 6{,}368$; without, $256 \cdot 80 = 20{,}480$.

[pre-test, `prefix.log`]: hits 225,792 of 262,144 prompt tokens, exactly. Peak KV 6,216 blocks with caching (simulator 6,312), 19,433 without (simulator 19,517); both are below the bounds because the children are admitted over several steps and do not all hold their full outputs at the same moment (the engine's figure is a sampled gauge). Caching on was 2.31× faster (1.91 vs 4.40 s).

</details>

**P5.** The KV pool is what is left of `gpu_memory_utilization` $\times$ GPU memory after the weights, the activation peak of a profiling forward at the maximum batch, and the CUDA-graph pool (`gpu_worker.py:753`). This GPU has 79.3 GiB; utilization 0.80. Predict the number of 16-token blocks. How many sequences of 1,024 tokens fit? What does utilization 0.40 give?

<details><summary>Answer P5</summary>

$0.80 \times 79.3$ GiB $= 63.4$ GiB requested. [pre-test, `kv.log`]: 335,667 blocks × 192 KiB = 61.46 GiB (5,370,672 tokens), so about 2.0 GiB is not KV: 0.92 GiB of weights, the profiling forward's activation peak and the graph memory. A 1,024-token sequence needs 64 blocks: 5,244 of them fit, 20 times more than `max_num_seqs` = 256 lets run. For this model on this GPU the pool is never the limit of a 256 + 256-token workload (peak usage 0.8 % in `kv.log`).

Utilization 0.40: 162,479 blocks = 29.75 GiB. The difference, 173,188 blocks = 31.71 GiB, equals $0.40 \times 79.3$ GiB: everything that is not KV is a fixed cost, and every extra fraction of utilization goes to the pool.

</details>

**P6.** Exp 7 forces pressure: `num_gpu_blocks_override = 1024` (16,384 tokens), 64 requests of 128 prompt + 512 output tokens all at once (each needs 40 blocks at the end, 2,560 in total). Predict: are there preemptions, roughly how many, and is the greedy output the same as without pressure? What does a preemption cost?

<details><summary>Answer P6</summary>

Yes: 2,560 blocks are needed at the end and 1,024 exist. [pre-test, `kv.log`]: 39 preemptions, peak usage 100 %, wall 2.37 s instead of 1.41 s without pressure (13,836 vs 23,229 tokens/s). The simulator predicted exactly 39 preemptions, with the round-number costs and with the calibrated ones, and counts 14,863 recomputed tokens: 36 % extra work [simulator; the engine does not report it].

Greedy output was identical with and without pressure for 62 of 64 requests; the other two diverge at output positions 357 and 455, after the preemptions had started. A recomputed request computes its K/V in one prefill instead of token by token; the BF16 rounding differs and a near-tie flips (Day 16 §6).

That count does not measure recompute alone. The pool cannot run out before about 128 output tokens: $64 \cdot \lceil (128 + k) / 16 \rceil > 1024$ needs $k > 128$. Yet in the 2026-12-05 `ref` run [measured] only 52 of 64 were identical, and 9 of the 12 divergences came at output positions 1–10, before any request could have been preempted. Something else differs between the two engines: most likely the batch each step sees, because the 64 requests reach the engine at slightly different times (the mechanism of Exp 10) [not isolated]. The other three runs diverged no earlier than position 196. Read "identical with vs without pressure" as an upper bound on what recompute preserves, and compare it with the same count between two runs without pressure before blaming recompute.

A preemption costs the recompute (about 9 µs per token here: 600 tokens ≈ 5 ms), the time the request waits to be readmitted, and bitwise reproducibility.

</details>

**Question 2.** vLLM v1 preempts by **recompute** only (free every block, start again from the prompt + the tokens generated so far). Day 16's engine could have swapped K/V to host memory instead. For this model, which is cheaper for a request with 600 computed tokens: recompute (prefill speed from P7) or a PCIe copy of its K/V out and back (about 20 GB/s each way, Day 16's pinned copies)? And which one keeps prefix-cached blocks useful?

### §3 Decode is memory-bound, prefill is compute-bound

A decode step multiplies every weight matrix by $B$ vectors: $2B$ FLOPs per weight, while each weight (2 bytes) is read once per step whatever $B$ is. Arithmetic intensity $\approx B$ FLOP per byte. The GPU's ridge point is peak FLOP/s divided by bandwidth: below it a kernel waits on memory, above it on arithmetic. Prefill computes $P$ tokens per weight read: intensity $\approx P$.

$$t_{\text{step}} \ge \max\left(\frac{\text{bytes}(B)}{\text{BW}}, \frac{\text{FLOPs}(B)}{\text{peak}}\right), \quad \text{bytes}(B) = 2(L p_{\text{layer}} + V h) + B \cdot S \cdot 12{,}288$$

**P7.** The A100 80GB PCIe datasheet says 1,935 GB/s and 312 dense BF16 TFLOPS. One decode step reads about 942 MiB of weights (the layers + the tied head as the output projection). Predict the lower bound of a $B = 1$ step and compare with the measured 1.88 ms. What fills the gap?

<details><summary>Answer P7</summary>

At the datasheet bandwidth, $987.8\text{ MB} / 1935\text{ GB/s} = 0.51$ ms. [pre-test, `roofline.log`] The 2 GiB copy measured 2,116 GB/s with random bytes and 2,114 GB/s with zeros: about 9 % above the datasheet, and independent of the data, so not compression. The cause is not isolated; the bound below uses the measured number, 0.467 ms. The measured step, 1.88 ms, is 4.0 times that bound, and stays 4.5–4.7 times it up to $B = 64$.

What fills the gap [not isolated: no kernel trace in this run]: a decode step is a few hundred small kernels (per layer: norm, QKV, rotary, cache write, attention, output projection, MLP, residuals; then the head and the sampler), each too short to reach full bandwidth. A replayed graph removes the CPU launch cost, not each kernel's ramp-up and tail. The step also samples from 151,936 logits per row. Eager mode, which also pays every launch on the CPU, takes 12.95 ms (P11).

</details>

**P8.** A weight-streaming GEMM, $x_{B \times 8192} W_{8192 \times 8192}$ in BF16 (W = 128 MiB, larger than the 40 MiB L2): from which $B$ does its time start to grow? And the prefill of one token costs $2 \times 24 \times p_{\text{layer}} \approx 0.72$ GFLOP: what time per prompt token do you expect, and what does the measured prefill slope say?

<details><summary>Answer P8</summary>

[pre-test, `roofline.log`] The sweep stays at 81 µs from $B = 1$ to $B = 64$ (1,665 GB/s effective), grows at 128 (114 µs) and doubles at $B = 256$ (195 µs). The measured ridge, GEMM peak over copy bandwidth, is $244\text{ TFLOPS} / 2116\text{ GB/s} = 115$ FLOP/byte, between those two sizes; intensity $\approx B$ for this shape. ($B = 32$ took 105 µs, out of line with its neighbours: probably another kernel choice, not isolated.) The measured GEMM peak is itself 78 % of the 312 TFLOPS datasheet value; this card's power limit is 250 W.

Prefill: 0.72 GFLOP per token at 244 TFLOPS is 2.94 µs per token. The calibrated slope (prompts of 512 tokens and more) is 8.69 µs per token, 34 % of the GEMM peak. Prefill is compute-bound, but this model's 896-wide GEMMs are too narrow to keep the GPU busy, and steps above 512 tokens run outside every captured graph. TTFT is flat at about 10 ms up to $P = 512$ and jumps to 18.9 ms at $P = 1{,}024$ [pre-test, `serve.log`]; the size of that jump fits the second reason, which was not isolated.

</details>

**Question 3.** The measured step at $B = 1$ and at $B = 64$ differ by about 0.44 ms, though the second does 64 times the arithmetic. What does that say about the best batch size for throughput, and why does TPOT still rise at $C = 256$?

### §4 Serving metrics: what to measure and where the clock starts

- **TTFT** = first token's arrival $-$ the request's start time. **TPOT** = the mean gap between later tokens: $(t_{\text{last}} - t_{\text{first}}) / (n - 1)$; **ITL** is each gap. **e2e** = last token $-$ start.
- **Percentiles** here are nearest rank: the smallest sample with at least $q$ % of samples at or below it (TODO 3b). A p99 over 24 requests is the maximum; say how many samples a percentile has.
- **Closed loop**: $C$ clients, each sends its next request when the previous finishes. The load adapts to the server: it can never be overloaded, so it cannot show a queue building up. **Open loop**: requests arrive at times drawn in advance (Poisson at rate $\lambda$), whatever the server does: this is how a rollout coordinator or a public endpoint behaves.
- **Little's law** for any stable system: mean number in the system $L = \lambda W$ (arrival rate times mean time in the system). In a closed loop with zero think time $L = C$.
- **Coordinated omission**: a load generator that sends its next request only after the previous one returned silently stops sending while the server is slow, and then measures latency from the moment it *did* send. Latency must be measured from the **intended** send time.
- **Warm-up and steady state**: the first requests pay graph warm-up, allocator growth and the start burst; each window here starts after a warm-up (3 s closed, 20 % of the duration open).

**P9.** At 1.0 × the closed-loop capacity (the highest req/s of the sweep), 64 synchronous senders try to follow a Poisson schedule. Predict TTFT p99 measured from the actual send and from the intended time. What does the open loop at 1.2 × capacity do over 15 s?

<details><summary>Answer P9</summary>

[pre-test, `serve.log` OMISSION] At 136.8 req/s with 64 synchronous senders, TTFT p99 is 90.4 ms measured from the actual send and 11,863 ms from the intended send time; the senders fell up to 11.9 s behind their schedule. The first number is what a naive benchmark reports.

Open loop [pre-test, `serve.log` OPEN]:

| offered | TTFT p50 / p99 | TPOT p50 | tokens/s | Little: $L$ vs $\lambda W$ |
| --- | --- | --- | --- | --- |
| 0.25 × | 15.6 / 34.2 ms | 2.65 ms | 8,363 | 22.7 vs 22.5 |
| 0.50 × | 32.2 / 56.3 ms | 5.67 ms | 17,802 | 103.2 vs 99.1 |
| 0.75 × | 617 / 1,277 ms | 10.91 ms | 22,793 | 295.3 vs 314.5 |
| 1.00 × | 1,961 / 3,371 ms | 9.33 ms | 26,194 | 451.9 vs 548.1 |
| 1.20 × | 3,999 / 7,076 ms | 9.02 ms | 27,551 | 682.4 vs 1,024.5 |

At 1.2 × the queue grows for the whole window: Little's law fails ($L < \lambda W$) because the system is not in a steady state. Two results were not expected. First, the open loop already queues at 0.75 × the closed-loop capacity (TTFT p50 617 ms here, 271 ms in the full run) ($L = 295$, more than `max_num_seqs` = 256) and tops out at about 27,500 tokens/s, against 34,787 closed. Second, at equal concurrency its steps are slower: at 0.5 ×, $L = 103$ and TPOT 5.67 ms, against 4.06 ms for closed C = 128. The closed loop's capacity was measured with clients that restart in synchronized waves, while Poisson arrivals put a prefill into almost every step. A likely mechanism is that mixed steps run PIECEWISE graphs with attention outside them while pure-decode steps replay one FULL graph, but this run does not isolate it. The conclusion does not depend on the mechanism: the closed-loop capacity is not the rate the engine sustains under open arrivals.

The waves also make the capacity number itself coarse. Up to the 2026-12-05 runs, capacity was the number of requests *sent* in the 12 s window. With 256 clients of identical length that count moves in steps of about 256 requests (21.3 req/s). Both 2026-12-05 runs counted exactly 1,536 = 6 × 256, which is 128.0 req/s, while their output tokens give 34,656 / 256 = 135.4 req/s [measured, derived]. Their "0.75 ×" open-loop row therefore offered about 0.71 × of the engine's rate, and their Little's-law check at $C = 256$ read 240.7 instead of about 256. `serve_bench.py` and `sim.py` now take capacity from output tokens per second ÷ 256. This change has not run on a server yet.

![TTFT p99 vs offered load, measured vs the calibrated simulator](assets/d17_open_loop.svg)

</details>

**Question 4.** In the closed-loop table, the frontend process uses 0.68 CPUs and the EngineCore 1.04 CPUs at C = 256 [pre-test]. With `logprobs=1` tokens/s drops to 13,823 (from 34,787). Where is that time spent, and which process would saturate first on a host with a 4-CPU quota (Day 15's had 7.68)?

### §5 Chunked prefill and head-of-line blocking

With chunked prefill off, a prompt that does not fit the remaining budget is not admitted, and FCFS order means nobody behind it is admitted either (`scheduler.py:1338`). A long prompt that fits runs whole in one step, and every running decode waits for that step.

**P10.** Exp 6: 32 requests are decoding (prompt 64, step ≈ 2.21 ms). At $t = 1$ s a 7,000-token prompt arrives. Predict the largest gap between two tokens of a decoding request (max ITL) and the long prompt's TTFT, for (a) chunking off, budget 8,192 and (b) chunking on, budget 2,048. The prefill slope is 8.69 µs per token [pre-test, `calibrate.log`].

<details><summary>Answer P10</summary>

(a) Chunking off, budget 8,192: the whole prompt runs in one step together with the 32 decodes. Prediction $7000 \times 8.69$ µs $\approx 61$ ms for that step. Measured [pre-test, `chunk_off.log`, 3 trials]: max ITL 43–49 ms, long-prompt TTFT 70–76 ms.

(b) Chunking on, budget 2,048: 32 tokens of each step go to the decodes and the prompt takes the rest, so it runs in four chunks of at most 2,016 tokens. Measured [`chunk_on.log`]: max ITL 17–21 ms over 6–7 slow steps, TTFT 86–88 ms.

Chunking cut the decoders' worst gap by about 2.4 times and cost the long prompt about 15 ms of TTFT. The total slow time one decoder sees is about the same (3 slow steps of 16–24 ms against 6–7 of 12–13 ms): chunking spreads the stall, it does not remove it. The calibrated simulator (§9) gives 19.7 / 77.9 ms with chunking (ratios 1.03 / 0.90) and 63.0 / 71.4 ms without (1.38 / 0.98): its linear prefill cost overestimates one 7,000-token step.

</details>

**Chunked prefill in the rerun [measured].** A 7,000-token prompt arrived while 32 requests were decoding. Across three trials, the maximum inter-token latency (ITL) was 43.6–48.2 ms with chunking off and an 8,192-token budget. With chunking on and a 2,048-token budget, it fell to 19.1–21.6 ms. The long prompt’s time to first token (TTFT) rose from 66.9–72.2 ms to 80.9–84.8 ms. This comparison varies both the scheduling policy and the budget. [Per-trial measurements](../outputs/day17_downloads/day17_20261205T142544Z_mine/session_day17_20261205T142544Z_mine/summary.md)

### §6 Decode CUDA graphs when the batch size keeps changing

A CUDA graph replays a fixed kernel sequence on fixed addresses and shapes (Day 03). A decode batch changes size every step. vLLM captures one graph per size in a list (default $1, 2, 4$, then every 8 up to 248, then every 16 up to the cap, `config/vllm.py:2580`–`:2585`), pads a batch up to the next captured size (`cudagraph_utils.py:391`), and runs eagerly when no graph fits (`:547`). `FULL_AND_PIECEWISE` (default): pure-decode batches replay one FULL graph (attention included); mixed prefill + decode batches replay PIECEWISE graphs (everything except attention captured, attention run eagerly between the pieces).

**P11.** Predict the step time at $B = 8$, $9$ and $16$ with graphs, and at $B = 1$ and $256$ with `enforce_eager`. Which captured size does $B = 17$ replay?

<details><summary>Answer P11</summary>

[pre-test, `graph_default.log`, `graph_eager.log`] Graphs: $B = 8$ 2.125 ms, $B = 9$ 2.111 ms (it replays the size-16 graph), $B = 16$ 2.202 ms; $B = 17$ replays size 24. Padding 9 rows to 16 costs nothing measurable: in the memory-bound range a few more rows are free. Eager: 12.95 ms at $B = 1$ and 19.23 ms at $B = 256$, 6.9 and 3.7 times slower than the graphs. The eager step is the CPU launching a few hundred kernels one by one from Python; it is nearly flat in $B$ because the GPU waits for the CPU.

![Pure-decode step time vs batch size per CUDA-graph mode](assets/d17_graph_steps.svg)

</details>

**P12.** What do the graphs cost? Predict the difference in KV blocks between the graph engine and the eager engine, and in start-up time.

<details><summary>Answer P12</summary>

[pre-test, `ENGINE` lines] 335,667 KV blocks with graphs, 337,256 eager: 1,589 blocks × 192 KiB = 298 MiB, the graph memory that vLLM estimated and subtracted before sizing the pool (Stop 3). That is 0.5 % of the pool for the graphs of 51 capture sizes. Engine start: 18.4 s with graphs, 10.4 s eager (`init_s`), with torch.compile's cache already warm from the development runs on this host; a cold first start also compiles and takes longer [not measured here].

</details>

**Question 5.** Day 05 deferred "CUDA graphs with dynamic inputs" to today. Name the three things that are dynamic in a decode step (batch size, sequence lengths, block tables) and say how vLLM makes each static enough for a graph: which are padded, which are passed through fixed-address buffers, and which are handled by the attention kernel's metadata?

### §7 What an RL rollout asks of the engine

**P13.** Exp 9: 256 chat prompts at temperature 1, `max_tokens` 2,048, all submitted at once (`max_num_seqs` 256). Response lengths have a long tail. Predict when 50 %, 90 % and 100 % of the responses are done, the share of the wall time spent on the last 10 %, and the speed-up of continuous batching (64 slots, refilled as each finishes) over static waves of 64.

<details><summary>Answer P13</summary>

[pre-test, `tail.log`] Response lengths p50/p90/p99/max 243/815/1,805/2,048 (one hit the cap). Done by 50/90/99/100 %: 1.25/2.87/4.24/5.56 s. The last 10 % of the responses take 48 % of the wall time; on average only 59.6 of the 256 requests were running, and the batch made 16,346 tokens/s overall against a peak of 43,324.

Static waves of 64 vs 64 continuously refilled slots: 12.36 vs 8.33 s, 1.48 times. The calibrated simulator predicted 4.16 times (§9). Two candidate reasons, neither isolated: the real run samples new lengths at temperature 1 (the simulator replays this run's lengths), and the real step cost grows with context length (the decode table was measured at about 80 tokens of context), which makes the continuous run's many long sequences dearer and a static wave's thin tail cheaper than modelled.

For RL this tail is the argument for not waiting on the slowest sample: over-sample and drop, cap lengths, or carry unfinished rollouts into the next batch (partial rollouts), as Day 15's actors could.

![Running requests and tokens/s over one rollout batch](assets/d17_tail_timeline.svg)

</details>

**P14.** The same 8 greedy targets (96 tokens, `logprobs=1`) are run (i) alone, (ii) with 63 random requests, (iii) joining 127 running requests 0.2 s late, (iv) alone again. Predict, with default kernels, how many of the 8 sequences are token-identical to (i) in each case. Then with `VLLM_BATCH_INVARIANT=1`.

<details><summary>Answer P14</summary>

[pre-test, `logprob.log`] Default kernels: 3 of 8 sequences identical in every case, including (iv) alone again; max $|\Delta \log p|$ 0.10–0.13; only 3.6–5.6 % of the log-probs bitwise equal. In `logprob_bench.py` the targets are awaited one at a time in (i) and (iv), on the same engine. By (iv) their prompts have already run and cached full blocks can shorten prefill, changing the shape of the work even for an isolated target. The experiment did not trace which kernel or scheduling decision caused a particular token flip [not isolated]. With `VLLM_BATCH_INVARIANT=1` (`logprob_bi.log`): 8 of 8 identical and 100 % of the log-probs bitwise equal in all three cases.

</details>

**P15.** Teacher-force the engine's own greedy outputs through Hugging Face's Qwen2.5-0.5B in FP32 and in BF16, and compute the per-token ratio $\exp(\log p_{\text{trainer}} - \log p_{\text{engine}})$ at identical weights. Predict the range of the ratio and the fraction of tokens outside $1 \pm 1$ %. Compare with Day 16's measured gap.

<details><summary>Answer P15</summary>

[pre-test, `logprob.log`, 768 tokens] FP32 trainer: ratio 0.863–1.151, 27.6 % of the tokens outside $1 \pm 1$ %, none outside $[0.8, 1.2]$, mean $|\Delta \log p|$ 0.0097. BF16 trainer: 0.842–1.126, 27.7 % outside $1 \pm 1$ %. With batch-invariant kernels the gap does not shrink (`logprob_bi.log`): FP32 0.752–1.119, 27.1 % outside $1 \pm 1$ %, 1 token of 768 outside $[0.8, 1.2]$.

Day 16 measured 0.965–1.033 for its own small model through its own toy engine. Qwen2.5-0.5B through vLLM's kernels (FlashAttention, fused norms and activations, BF16 throughout) is further from the Hugging Face implementation. Batch invariance makes the engine agree with *itself*; it does not make it agree with the trainer.

</details>

**Teacher forcing in the rerun [measured].** Suppose the rollout sampled three tokens, `the`, `cat`, and `slept`. The trainer scores `the` given the prompt, `cat` given the prompt plus `the`, and `slept` given the prompt plus `the cat`. The full response is already known. A causal mask lets one forward pass compute all three rows in parallel while each row sees only its own history. With the default engine, 27.6% of the 768 trainer-to-engine probability ratios for the FP32 trainer differed from 1 by more than 1%. All fell within [0.8, 1.2]. With fixed engine reductions, 27.1% still differed from 1 by more than 1%. [Trainer comparison](../outputs/day17_downloads/day17_20261205T142544Z_mine/session_day17_20261205T142544Z_mine/summary.md)

**Question 6.** Day 15's PPO ratio assumed the rollout's log-probs equal the learner's at lag 0. From P14 and P15, list the two separate reasons they do not, and which one batch-invariant mode removes. What would you still need for exact equality? The runs here did not time batch-invariant mode; from the Stop 6 kernels, say where you expect it to cost throughput.

### §8 Speculative decoding, measured

A cheap proposer guesses $K$ tokens; the target scores all $K + 1$ positions in one forward pass; the rejection sampler keeps the longest accepted prefix plus one token from the target. With greedy sampling the output equals the target's own greedy output. If the proposer accepts with per-position rates $a_1 \ge a_2 \ge \dots$ (vLLM reports how many drafts had position $i$ accepted), tokens per step $= 1 + \sum_i a_i$, and

$$\text{speed-up} = \frac{(1 + \sum_i a_i) \cdot t_{\text{target}}}{t_{\text{verify}} + K \cdot t_{\text{draft}}}$$

**P16.** Target Qwen2.5-1.5B (pure decode at $B = 1$: 3.67 ms per token [pre-test]); draft Qwen2.5-0.5B (a graph decode step about 1.88 ms); $K = 4$; acceptance per position about 0.9, 0.8, 0.75, 0.7 on chat prompts. Predict tokens per step, TPOT and the speed-up at $C = 1$. Then predict how the speed-up changes at $C = 64$.

<details><summary>Answer P16</summary>

Prediction from the numbers given: tokens per step $1 + 0.9 + 0.8 + 0.75 + 0.7 = 4.15$. A step costs about $4 \times 1.88$ ms for the drafts plus about 4 ms to verify 5 positions with the 1.5B (about one of its decode steps): $\approx 11.5$ ms, so TPOT $\approx 2.8$ ms, a speed-up of about $3.67 / 2.8 \approx 1.3$ [derived]. At $C = 64$ verification scores $64 \times 5 = 320$ rows, past the GEMM knee of P8, so the target's step is no longer nearly free to widen and the gain shrinks toward 1 or below.

Measured [pre-test, `spec_none.log`, `spec_draft.log`]:

| Prompts, C | plain: tokens/s, TPOT | draft K = 4: tokens/s, TPOT | step, tokens per step | acceptance per position |
| --- | --- | --- | --- | --- |
| copy, 1 | 269, 3.67 ms | 92, 10.17 ms | 44.7 ms, 4.33 | 0.92, 0.87, 0.83, 0.78 |
| chat, 1 | 266, 3.66 ms | 81, 11.52 ms | 49.6 ms, 4.01 | 0.89, 0.81, 0.75, 0.70 |
| copy, 64 | 13,718, 4.23 ms | 4,542, 12.75 ms | 53.2 ms, 4.19 | 0.88, 0.83, 0.80, 0.76 |
| chat, 64 | 9,689, 4.51 ms | 3,408, 11.69 ms | 47.6 ms, 4.08 | 0.90, 0.83, 0.77, 0.71 |

The acceptance matched the prediction; the step cost did not. A speculative step took 45–53 ms instead of about 11.5, so speculation made decoding about 3 times **slower** at both concurrencies. $(49.6 - 3.7) / 4 \approx 11.5$ ms per draft token is close to the 0.5B model's eager step (12.95 ms, P11) and far from its graph step (1.88 ms): in this configuration the draft appears to run without CUDA graphs. That is an inference from step times, not a trace [not isolated]. The full run's $K$ sweep fits it: chat prompts at $C = 1$ took 13.5, 24.5 and 50.7 ms per step for $K = 1$, 2 and 4 (Appendix A.4), 11–13 ms per extra draft token, and every $K$ was slower than plain decoding (TPOT 6.94, 9.21 and 12.43 ms against 3.66). The lesson that does not depend on the cause: measure the proposer's cost, not only its acceptance rate.

**Break-even step time [derived].** For chat at C = 1, the target alone took 3.88 ms per output token. The speculative engine delivered 4.08 tokens per step on average, giving it about 15.8 ms per step to break even. Its measured median step took 44.26 ms. Even accepting all four candidates and delivering five tokens would cost 8.85 ms/token at that step time. The client measured a median TPOT of 10.34 ms with speculation. Estimating this joint engine’s cost requires timing the full draft-and-verify step. [Speculative decoding measurements](../outputs/day17_downloads/day17_20261205T142544Z_mine/session_day17_20261205T142544Z_mine/summary.md)

</details>

### §9 The simulator against the engine, and two GPUs on paper

The simulator (your TODOs + `sched_common.run_engine`) advances a clock by a step cost $t(\text{rows}, \text{prefill tokens}) = \text{interp}(\text{decode table}, \text{rows}) + c_p \cdot \text{prefill tokens}$. `sim_cpu` runs it with round numbers before any GPU measurement; `calibrate.py` replaces them with this host's pure-decode steps (Exp 5) and the prefill probe (Exp 1); `sim_calib` then predicts every other experiment, none of which was used to fit, and prints `GAP` lines (sim / measured).

Read the gap table in `sim_calib.log` [pre-test]:

| Experiment | Quantity | sim / measured |
| --- | --- | --- |
| closed loop C = 1 … 256 | tokens/s | 0.96–1.07 |
| closed loop C = 1 … 256 | TPOT p50 | 0.96–1.09 |
| closed loop C ≤ 8 | TTFT p50 | 0.71–1.01 |
| closed loop C ≥ 16 | TTFT p50 | 0.34–0.54 |
| open loop 0.25 – 0.5 × | TTFT p99 | 0.38–0.52 |
| open loop 0.75 – 1.2 × | TTFT p99 | 0.02–0.53 |
| chunked prefill on | max ITL / long-prompt TTFT | 1.03 / 0.90 |
| chunked prefill off | max ITL / long-prompt TTFT | 1.38 / 0.98 |
| preemption (1,024 blocks) | preemptions / wall | 1.00 (39 and 39) / 0.93 |
| n = 8 prefix | hit tokens / peak blocks on, off / wall on, off | 1.00 / 1.02, 1.00 / 0.87, 0.86 |
| rollout tail | t90 / t100 / tail share | 0.88 / 0.93 / 1.05 |
| waves | static / continuous speed-up | 2.80 (4.16 vs 1.48) |

`SIM gap table: 48 comparisons, 34 within 0.80..1.25 x measured, worst 0.02x`. For comparison, the uncalibrated `sim_cpu` (round numbers: 2.0 ms per step at $B = 1$, 5 µs per prompt token) predicted 49,446 tokens/s at C = 256 against the measured 34,787.

What the simulator gets right is everything decided by the scheduler's arithmetic and the decode table: throughput and TPOT across the sweep, the exact prefix hits, the exact number of preemptions, the peak blocks, the tail's shape, the chunked-prefill ITL. Where it is wrong: (1) TTFT is 2–3 times too low from C = 16 on and in the open loop: the simulator has no frontend (tokenizing, IPC, detokenizing, waking hundreds of client coroutines), no async-scheduling lag, and prices a mixed step as a decode step plus a linear prefill; (2) the open loop sustains a lower rate than the simulated engine, so the measured queue starts at 0.75 × instead of 1.0 ×; (3) the waves speed-up, P13. None of these mechanisms is isolated by this run.

**Simulator calibration in the rerun [measured/derived].** In `mine`, 35 of 48 simulated-to-measured ratios fell within 0.80–1.25. Closed-loop throughput ratios ranged from 0.97 to 1.03, and both the simulator and vLLM recorded 39 KV preemptions. At 0.90× open-loop load, the simulator predicted a p99 TTFT of 362 ms against a measured 1,978 ms. Replaying identical arrivals and recording the actual send, first execution, and first client token would help locate the gap. [Calibration results](../outputs/day17_downloads/day17_20261205T142544Z_mine/session_day17_20261205T142544Z_mine/sim_calib.log)

**Question 7.** Pick the two worst rows of your gap table. For each, name the mechanism the simulator does not model (candidates: async scheduling overlapping CPU and GPU, the frontend's per-token processing and client wake-ups, mixed-batch steps running PIECEWISE graphs instead of FULL, attention cost growing with context, sampling with temperature) and an experiment that would isolate it.

### Optional (P17–P18, +8 min)

**P17 [derived].** Two A100s serving the 0.5B model: tensor parallelism TP = 2 (one engine, every layer split, two all-reduces per layer per step) or two independent replicas (DP = 2)? Predict which gives more tokens/s at $C = 8$ and $C = 256$, and which gives the lower TPOT at $C = 1$. Use 0.47 ms of the 1.88 ms $B = 1$ step as the part that TP halves, and an all-reduce cost of 8–50 µs.

<details><summary>Answer P17</summary>

[derived, `tp_predict.log`] Only 0.47 ms of the 1.88 ms $B = 1$ step is the weight read that TP = 2 halves, and TP adds 48 all-reduces per step. At 8 µs per all-reduce TP = 2 gives a TPOT of 2.03 ms at $C = 1$, worse than one GPU's 1.88 ms; at 50 µs, 4.05 ms. Throughput: two replicas win at every C, for example 3,793 vs 3,512 tokens/s at $C = 8$ and 75,560 vs 47,635 at $C = 256$ (8 µs). For a model this small, replicas win on latency and throughput. TP pays when the weights do not fit on one GPU, or when the weight read dominates the step (large models at small batch). Nothing ran on two GPUs.

</details>

**P18.** Same target, n-gram speculation ($K = 4$, proposals copied from an earlier occurrence of the last 2–4 tokens in the context) on "copy this code, then explain it" prompts and on chat prompts. Predict the acceptance rate on each and whether n-gram beats the draft model at $C = 1$.

<details><summary>Answer P18</summary>

[pre-test, full run, `spec_ngram.log`] Acceptance per position: copy prompts 0.24, 0.20, 0.17, 0.15 (19 % overall, 1.76 tokens per step); chat prompts 0.17, 0.11, 0.07, 0.05 (10 %, 1.39 tokens per step). Both are low: the copy prompts repeat their code only once, and a proposal needs an exact match of the last 2–4 tokens.

Even so, at $C = 1$ n-gram was the fastest configuration measured: TPOT 1.91 ms on copy and 2.46 ms on chat, against 3.67 and 3.66 ms plain (1.9 and 1.5 times faster). Proposing costs almost nothing, and verifying 5 positions cost about one plain step (3.2–3.4 ms per step). At $C = 64$ it lost: 11,402 vs 13,907 tokens/s on copy and 8,107 vs 9,439 on chat (the plain numbers of the same run), because $64 \times 5$ rows are no longer nearly free (P8) and most of them are rejected. Against the draft model at $C = 1$ (TPOT 10.75 ms on copy) n-gram wins by far, but that comparison is dominated by the draft model's step cost (P16).

</details>

---

## Block 2: Code (2 h)

Everything runs on the GPU server, CPU only, in the project venv: upload first (Block 4), then from the project root with `.venv` active. You write the scheduler's core in [`my_sched.py`](../experiments/day17_vllm_rollout/my_sched.py); [`sched_common.py`](../experiments/day17_vllm_rollout/sched_common.py) holds everything that is not an exercise.

### Stage 0 (10 min): read the harness

Read in this order: `sched_common.py` docstring, `Request` (`num_computed`, `blocks`, `block_hashes`, `num_cached_blocks`, `token_times`), `StepPlan`, `SchedConfig`, `BlockPoolBase` (`free` is an `OrderedDict` whose front is evicted first; `cached` maps hash → block; `touch`, `cache_full_blocks`, `check_invariants`), `commit_blocks`, `apply_step`, `StepCost`, `run_engine`. Answer for yourself: who advances `num_computed` (you or `apply_step`)? When is a block's hash registered? Which object owns the clock?

### Stage 1 (35 min): **YOU WRITE** `MyBlockPool` (TODO 1a–1d)

```bash
python experiments/day17_vllm_rollout/check_sched.py --impl mine --tests pool
```

Five checks: `pool.chain` (one hash per full block, chained), `pool.alloc_free` (allocate from the front, all or nothing; `free_blocks([2, 1, 0])` of unhashed blocks leaves the queue `[2, 1, 0, 3, …]`), `pool.evict_lru` (freed cached blocks still hit; reusing one evicts its hash), `pool.lookup_prefix` (stop at the first miss), `pool.share_refcount` (two owners, ref 2). `check_invariants()` runs after every call.

### Stage 2 (45 min): **YOU WRITE** `schedule_step` (TODO 2a–2c)

```bash
python experiments/day17_vllm_rollout/check_sched.py --impl mine --tests step
```

Seven checks, each a small hand-worked case: `step.budget_chunked` (budget 128, three 100-token prompts → step 1 `{r0: 100, r1: 28}`), `step.no_chunk` (FCFS head-of-line), `step.seqs_threshold` (`max_num_seqs`, `long_prefill_token_threshold`), `step.prefix_hit` (48 of 64 tokens shared → computes 20; the same prompt again computes 16), `step.prefix_isolation` (a block after a different prefix is not a hit), `step.preempt_recompute` (6 blocks of 4 tokens: the newest is preempted, recomputed, both finish, all blocks free at the end), `step.static`. Write the running loop first, then preemption, then admission. Follow the order of the docstring's steps: it is vLLM's.

### Stage 3 (15 min): **YOU WRITE** `request_metrics` and `percentile` (TODO 3a–3b)

```bash
python experiments/day17_vllm_rollout/check_sched.py --impl mine --tests metrics
```

`metrics.hand` (tokens at 0.5 / 0.6 / 0.8 / 0.9 s: TTFT 0.5, TPOT 0.1333, ITL `[0.1, 0.2, 0.1]`), `metrics.percentile` (nearest rank), `metrics.queueing` (the clock starts when the client sent, not when the engine scheduled).

### Stage 4 (15 min): the whole simulator, parity and the controls

```bash
python experiments/day17_vllm_rollout/check_sched.py --impl mine                   # 16 checks incl. sim.parity
python experiments/day17_vllm_rollout/check_sched.py --controls all                # 8 planted bugs, all DETECTED
python experiments/day17_vllm_rollout/sim.py --impl mine --exp all --cost default  # Exp 0 on your code
```

`sim.parity` runs 80 mixed requests through a 120-block pool with preemptions and compares a digest of every token's time with the reference: the same digest means your scheduler made the same decision at every step. The controls ([`sched_controls.py`](../experiments/day17_vllm_rollout/sched_controls.py)) plant one bug each into the reference. Before reading their `VERDICT` lines, predict which checks catch `no_parent_hash`, `eager_evict`, `lru_wrong_end`, `no_touch_ref`, `leak_on_preempt`, `ignore_budget`, `tpot_with_ttft` and `clock_at_schedule`.

### Pitfalls (symptom → cause)

Several of these happened while this day was built (Appendix B).

| Symptom | Cause | Fix |
| --- | --- | --- |
| `sim.parity` digest differs, every other check passes | blocks registered after the step instead of at allocation: the other samples of one prompt miss in the same step | `commit_blocks(pool, r, num_computed + n)` right after allocating, in both loops |
| `pool.alloc_free` FAIL: free queue `[3, 4, …, 0, 1, 2]` | unhashed blocks appended to the back | `move_to_end(bid, last=False)` for unhashed blocks, in reverse so the given order survives |
| `step.prefix_hit` computes 0 tokens for a repeated prompt | hit allowed on the last token | hash only $\lfloor (n - 1)/16 \rfloor$ blocks |
| `step.preempt_recompute`: free blocks at the end 4/6 | the victim's blocks dropped instead of freed (`leak_on_preempt`) | `pool.free_blocks(list(reversed(victim.blocks)))` |
| A preempted request is admitted again in the same step | admission not skipped after a preemption | no waiting loop when `plan.preempted` is non-empty |
| `metrics.queueing` TTFT 0.1 instead of 0.5 | clock started at the first schedule | `t0 = r.arrival` |
| `tail` / `logprob` stage dies with `EngineGenerateError` | transformers 5's `apply_chat_template(..., tokenize=True)` returns a `BatchEncoding`; iterating it yields its keys (strings), not token ids | `tokenize=False`, then `tokenizer.encode` |
| A GPU stage fails with CUDA out of memory right after another | the previous engine's `EngineCore` child still holds memory | the runner waits until `nvidia-smi` shows no process (60 s), then kills `[V]LLM::EngineCore` by PID |
| `nvidia-smi` PIDs match no process | the container's PID namespace (host PIDs) | identify by appearance, as on Day 16 |
---

## Block 3: Read the source (1 h; Stops 1–6 required, Stop 7 optional)

Pin: vLLM **v0.33.0** (`4ba787ec`), a shallow clone in `/workspace/src/vllm.v0.33.0` made by `setup_vllm.sh`; the installed wheel was compared file by file (`INSTALLED: 23/23 files identical`). Every file:line below was printed by `find_symbols.py` on the pre-test host (`symbols.log`: `SYMBOLS: 0 not found, 0 pin mismatches, 0 files differ from the wheel`); the patterns match code lines only, never comments or docstrings. Paths are relative to `vllm/`.

### Stop 1 (10 min): one scheduler step. `v1/core/sched/scheduler.py`, `config/scheduler.py`, `engine/arg_utils.py`

- `Scheduler` `:86`, `schedule` `:699`, `_preempt_request` `:1799`, `update_from_output` `:2259`.
- Running first: `while req_index < len(self.running) and token_budget > 0` `:795`; the per-request cap `if 0 < long_prefill_token_threshold < num_new_tokens` `:844`; new in this version, an adaptive cap `:764`.
- Out of blocks: `preempted_req = self.running.pop()` `:970` (the newest); waiting requests only `if not preempted_reqs …` `:1050`; chunking off stops the waiting loop `:1338`.
- Recompute: `request.num_computed_tokens = 0` `:1822`, `self.waiting.prepend_request(request)` `:1842`.
- Defaults: `DEFAULT_MAX_NUM_BATCHED_TOKENS = 2048` `config/scheduler.py:41`, `DEFAULT_MAX_NUM_SEQS = 128` `:43`; the per-hardware table `get_batch_defaults` `arg_utils.py:2940` (A100 tier: `OPENAI_API_SERVER: 2048` `:3001`), the fallback for a usage context not in the table `:3172`.
- Reading only: async scheduling `v1/core/sched/async_scheduler.py:13`; the prefix-hit helper `scheduler.py:664`.

**Question:** your `schedule_step` and vLLM's `schedule` differ in at least two ways (look for the adaptive threshold, the async scheduler's placeholder tokens, and the encoder / structured-output budgets). Which of them would change a number in this day's experiments, and which would not?

### Stop 2 (10 min): blocks, hashes, the free queue. `v1/core/kv_cache_manager.py`, `block_pool.py`, `kv_cache_utils.py`, `single_type_kv_cache_manager.py`

- `KVCacheManager` `:131`: `get_computed_blocks` `:266` (hit capped at `request.num_tokens - 1` `:302`), `allocate_slots` `:380` (cache at allocation: `num_tokens_to_cache = min(` `:621`, `cache_blocks` `:625`), `free` `:629`.
- `BlockPool` `block_pool.py:137`: `get_new_blocks` `:706` (from the front, `popleft_n` `:721`; reusing a cached block evicts it `:729`), `touch` `:792` (a hit on a free block takes it out of the queue `:807`), `free_blocks` `:816` (unhashed to the front, `prepend_n` `:845`; hashed to the back, `append_n` `:847`), `cache_full_blocks` `:230`.
- `hash_block_tokens` `kv_cache_utils.py:707`: `hash_function((parent_block_hash, curr_block_token_ids_tuple, extra_keys))` `:736`; `FreeKVCacheBlockQueue` `:258`, `prepend_n` `:438`; `get_request_block_hasher` `:953`.
- `single_type_kv_cache_manager.py`: `free` `:591` frees a request's blocks tail first (`reversed(...)` `:599`); `FullAttentionManager` `:739`; the lookup stops at the first miss `:796`.

**Question:** a finished request frees its blocks in reverse, and hashed blocks go to the back. Which of a finished prompt's blocks is evicted first when memory gets tight, and why is that the right one to lose? What are `extra_keys` for (name two things besides tokens that change a block's K/V)?

### Stop 3 (7 min): sizing the KV pool. `v1/worker/gpu_worker.py`, `v1/core/kv_cache_utils.py`

- `determine_available_memory` `:641`: a profiling forward at the maximum batch, `profile_run(` `:660`; the CUDA-graph memory estimate `:717`; `self.available_kv_cache_memory_bytes = (` `:753` (requested − non-KV − graphs).
- `_compile_or_warm_up_model` `:940` captures the graphs (`capture_model()` `:994`) **after** the pool was sized.
- The `KV cache size: … tokens` log line, `kv_cache_utils.py:1148`.

**Question:** the eager engine got 337,256 blocks and the graph engine 335,667 [pre-test, `ENGINE` lines]. Which line accounts for the difference, and is the estimate made before or after the graphs exist?

### Stop 4 (9 min): decode CUDA graphs. `config/compilation.py`, `config/vllm.py`, `v1/worker/gpu/cudagraph_utils.py`, `v1/worker/gpu/model_runner.py`

- `CUDAGraphMode` `compilation.py:53`, `FULL_AND_PIECEWISE = (FULL, PIECEWISE)` `:63` (decode-only batches FULL, mixed batches PIECEWISE).
- `_set_cudagraph_sizes` `vllm.py:2398`: `[1, 2, 4]` `:2580`, then `range(8, …, 8)` `:2585`, then by 16.
- `CudaGraphManager` `cudagraph_utils.py:150`: `_init_candidates` `:256` (every token count up to a captured size maps to it, `:391`: the padding), `capture` `:424` (`torch.cuda.graph(` `:498`), `dispatch` `:523` (no graph fits → eager, `:547`), `run_fullgraph` `:555` (`replay()` `:568`).
- `capture_model` `model_runner.py:1086`, `execute_model` `:1764`.

**Question (Day 05's deferred one):** for a FULL decode graph, which inputs live in persistent buffers that each step overwrites (token ids, positions, slot mapping, block table, sequence lengths), and what must the padded rows' slot mapping be so that they do not overwrite real K/V?

### Stop 5 (7 min): two processes. `v1/engine/core.py`, `async_llm.py`, `parallel_sampling.py`, `output_processor.py`

- `EngineCore` `core.py:121`, `step` `:667`; `EngineCoreProc` `:1165`, `run_busy_loop` `:1621`; `process_input_sockets` `:1933`, `process_output_sockets` `:2042` (each in its own thread).
- `AsyncLLM.add_request` `async_llm.py:397`, `generate` `:726`, `_run_output_handler` `:856`. For `n > 1`: `ParentRequest(request)` `:542`, `for idx in range(parent_params.n)` `:544`; `ParentRequest` `parallel_sampling.py:13`, `get_child_info` `:84`.
- `OutputProcessor` `output_processor.py:551`, `process_outputs` `:728`; `IncrementalDetokenizer` `detokenizer.py:31`.

**Question:** with `logprobs=1` tokens/s fell from 34,787 to 13,823 and the frontend went from 0.68 to 1.00 CPU [pre-test, `serve.log`]. Which of the functions above does that work, in which process, and why does one Python thread cap it however many CPUs the cgroup allows?

### Stop 6 (7 min): batch invariance. `envs.py`, `model_executor/determinism/batch_invariant.py`, `config/vllm.py`

- The switch `VLLM_BATCH_INVARIANT` `envs.py:638`; `enable_batch_invariant_mode` `batch_invariant.py:1305`, `init_batch_invariance` `:1433`.
- `torch.library.Library("aten", "IMPL")` `:1314` re-implements aten matmul, softmax and reductions; the per-architecture choice `:1318`.
- The kernels: `matmul_persistent` `:284`, `rms_norm_batch_invariant` `:1065`, `log_softmax` `:564`.
- `if envs.VLLM_BATCH_INVARIANT:` `config/vllm.py:185` turns off a fused path that is not invariant.

**Question:** why does an ordinary cuBLAS GEMM give a row different bits when the number of rows changes (think split-K and tile choice), and why does a kernel with one fixed reduction order per output element not? Which of the usual speed tricks (split-K, shape-specific tile choices) must such a kernel give up?

### Stop 7 (optional, 10 min): speculative decoding. `config/speculative.py`, `v1/spec_decode/`, `v1/sample/rejection_sampler.py`

- `SpeculativeMethod` `speculative.py:74` (`ngram`, `draft_model`, EAGLE, MTP, …), `SpeculativeConfig` `:407`, `num_speculative_tokens` `:413`.
- `DraftModelProposer` `draft_model.py:19`; `NgramProposer` `ngram_proposer.py:12`, `propose` `:138`.
- `RejectionSampler` `rejection_sampler.py:50`, `forward` `:125`.

**Question:** in the draft-model path, is the draft run once per proposed token ($K$ forwards) or once for all $K$? Use the answer to explain the cost per extra draft token in `spec_draft*.log` (§8).

---

## Block 4: Run + summarize (30–60 min)

### Commands (the manual run)

Upload (from Windows, in the repo directory; one tar, not `$TEMP`):

```powershell
tar --exclude=__pycache__ -cf d17_upload.tar README.md experiments/day17_vllm_rollout day17
scp -P <port> d17_upload.tar root@<host>:/workspace/
```

On the server. The first `setup_vllm.sh` without `--check` makes `/workspace/venv-vllm`, clones the pinned source and downloads both models (about 10 min, 13 GB); it sends no personal data.

```bash
mkdir -p /workspace/AI-Infra-Learning && cd /workspace/AI-Infra-Learning && tar -xf /workspace/d17_upload.tar && ln -sfn /venv/main .venv
source .venv/bin/activate
bash experiments/day17_vllm_rollout/setup_vllm.sh --check || bash experiments/day17_vllm_rollout/setup_vllm.sh
python experiments/day17_vllm_rollout/check_sched.py --impl mine          # 16 checks, PASSED (Block 2)
RID=day17_$(date -u +%Y%m%dT%H%M%SZ)_mine
(nohup bash experiments/day17_vllm_rollout/run_server_once.sh "$RID" --impl mine --core > /workspace/$RID.log 2>&1 < /dev/null &)
grep "^\[20\|PASSED\|FAILED\|Run exit" /workspace/$RID.log      # poll
```

The core run took 18 min on the pre-test host; `--full` instead of `--core` adds the optional stages (24 min in all). Never `pkill -f` over ssh (it matches its own session): `pgrep '[V]LLM::EngineCore'`, then `kill <pid>`.

### Download to Windows, then stop the instance

```powershell
experiments/day17_vllm_rollout/download_results.ps1 -Remote root@<host> -Port <port> -RunId <RID>
```

It downloads `day17_<RID>.tar.gz` and its `.sha256`, checks the hash, extracts into `outputs/day17_downloads/<RID>/` and checks every line of `SHA256SUMS`. Then, on the server: `vastai show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY --raw` and `vastai stop instance $CONTAINER_ID --api-key $CONTAINER_API_KEY` (`/opt/instance-tools/bin/vastai` if it is not on the PATH). Stop, do not destroy. Confirm in the Vast console.

### Experiment matrix

| Exp | Stage | What | Read |
| --- | --- | --- | --- |
| 0 | `sim_cpu` | the simulator with round-number costs, before any GPU number | §9 |
| 1 | `serve` PREFILL | TTFT vs prompt length at B = 1 | P8, P10 |
| 2 | `serve` CLOSED | C = 1 … 256, 256 + 256 tokens, warm-up then a timed window | P1, P2, Q3 |
| 3 | `serve` OPEN, OMISSION | Poisson at 0.25 … 1.2 × capacity; 64 synchronous senders | P9 |
| 4 | `serve` CPU | detokenization off; `logprobs=1` | Q4, Stop 5 |
| 5 | `graph_default`, `graph_eager` | pure-decode step time per B; replayed size; KV blocks | P11, P12 |
| 6 | `chunk_off`, `chunk_on` | max ITL and TTFT around a 7,000-token prompt | P10 |
| 7 | `kv` | pool size vs utilization; preemption in 1,024 blocks | P5, P6 |
| 8 | `prefix` | n = 8, prefix caching on / off | P4 |
| 9 | `tail` | 256 rollouts: lengths, timeline, static vs continuous waves | P3, P13 |
| 10 | `logprob`, `logprob_bi` | identity vs batch composition; trainer ratio | P14, P15 |
| 11 | `spec_none`, `spec_draft` | 1.5B target, 0.5B draft with K = 4, C = 1 and 64 | P16 |
| 12 | `calibrate`, `sim_calib` | the cost-model fit; the gap table | §9 |
| 13 | `roofline` | HBM copy, GEMM peak, weight-streaming sweep, bounds | P7, P8 |
| 14 | `tp_predict` | [derived] TP = 2 vs DP = 2 | P17 |
| opt | `graph_piecewise`, `graph_full_decode_only`, `chunk_on_512`, `spec_ngram`, `spec_draft_k1`, `spec_draft_k2` | the same benches with other settings (`--full`) | P11, P10, P18 |

### How to read the logs

- `ENGINE {...}`: what vLLM resolved for that engine (blocks, budget, graph mode, capture sizes, init time). Compare engines through these lines.
- `CLOSED` / `OPEN` / `OMISSION` / `PREFILL`: one line per level. `Little C~x` (closed) and `Little: L vs lambda*W` (open) check the window. `CPU front / core / cgroup` are CPU-seconds per second for the frontend process, the EngineCore process and the whole container; `throttled` counts cgroup throttling periods.
- `GRAPH <mode> B=… replayed size …`: the size vLLM's dispatcher chose for that batch (`-` = eager).
- `GAP <exp> <what>: sim … measured … -> ratio`: one row of §9's table.
- `summary.md`: every table of the session; `figures/`: the SVGs; `stage_times.txt`: seconds and exit code per stage.

### What to write in `notes.md`

§1 predictions (before the run), §2 run record, §3 continuous batching (Exp 1–4), §4 paged KV (Exp 7–8), §5 roofline and graphs (Exp 5, 6, 13), §6 RL rollout (Exp 9–10), §7 speculative decoding (Exp 11), §8 the Block 3 map, §9 the Questions, §10 the simulator's gap table and its limits. Label every number.

---

## Self-check (answer aloud, < 2 min each)

1. What does one vLLM step decide, in which order, and what stops admission?
2. Why does a block's hash chain to its parent, and why is the last prompt token never a hit?
3. Why is a $B = 64$ decode step barely slower than $B = 1$ here, and what makes it grow by $B = 256$?
4. Why can a closed-loop benchmark not show a queue building up, and what does coordinated omission hide?
5. How does a decode CUDA graph handle a batch of 17? What do 51 graphs cost?
6. What does chunked prefill trade, in max ITL and in the long prompt's TTFT?
7. Why do RL rollouts waste GPU time at the end of a batch, and what fixes it?
8. Give the two reasons rollout log-probs differ from the trainer's at lag 0; which one does batch-invariant mode remove?
9. When does speculative decoding help, and why does the gain shrink at large batch?

---

## Appendix A: server pre-test (assistant run, 2026-11-30) [pre-test]

All numbers in Block 1 come from the core run unless a line says otherwise. Every archive was downloaded with `download_results.ps1`; its SHA-256 and every manifest entry were verified on Windows.

### A.1 Run record

| Item | Core run | `--impl mine` plumbing | Full mode (optional stages) |
| --- | --- | --- | --- |
| Run ID | `day17_20261130T151656Z_ref` | `day17_20261130T151656Z_mine` | `day17_20261130T153525Z_ref_full` |
| Command | `run_server_once.sh … --impl ref --core` | `run_server_once.sh … --impl mine --core` | `run_server_once.sh … --impl ref --full` |
| UTC | 15:16:56–15:35:16 (18 min 20 s) | 15:35:16–15:35:25 | 15:35:25–15:59:38 (24 min 13 s) |
| Exit, markers | 0; `CORE_SUCCESS.txt`, `SUCCESS.txt`; `OUTPUT CHECKS PASSED (core): 23 stages` | 3; `INCOMPLETE.txt`; `todos` and `sim_todos` exit 3: `INCOMPLETE` for pool, step, metrics and sim, 0 checks ran | 0; `CORE_SUCCESS.txt`, `SUCCESS.txt`; `OUTPUT CHECKS PASSED (full): 23 stages`, then 6 optional stages + `summarize_full`, `figures_full`, all exit 0 (`optional_status.txt`) |
| Archive SHA-256, manifest | `EEDBCA3C…3FF9CC01`, 81/81 | `5390A0EF…3BFE3514`, 35/35 | `42199161…88989520`, 96/96 |
| Local copy | [session](../outputs/day17_downloads/day17_20261130T151656Z_ref/session_day17_20261130T151656Z_ref/) | [session](../outputs/day17_downloads/day17_20261130T151656Z_mine/session_day17_20261130T151656Z_mine/) | [session](../outputs/day17_downloads/day17_20261130T153525Z_ref_full/session_day17_20261130T153525Z_ref_full/) |

**Host** (`environment.log`): Vast.ai container 63336887, `ssh2.vast.ai:12015`. 1 × A100 80GB PCIe (79.3 GiB visible), driver 615.78.08, max memory clock 1512 MHz, power limit 250 W, NUMA node 0 (CPU affinity 0-63,128-191), no NVLink. AMD EPYC 7763, 2 sockets, 256 visible CPUs, cgroup `cpu.max` `3071999 100000` = 30.72 CPUs. 1007 GB RAM, `/dev/shm` 62 GiB, 60 GB overlay disk. Project venv: Python 3.12.16, torch 2.14.1+cu130. vLLM venv (`/workspace/venv-vllm`, 9.1 GB): vLLM 0.33.0, torch 2.14.0+cu130, transformers 5.20.2, triton 3.8.0, flashinfer 0.7.2.post1. Source `/workspace/src/vllm.v0.33.0` at `4ba787ec`. Models in `/workspace/.hf_home` (3.9 GB): Qwen2.5-0.5B-Instruct `7ae55760`, Qwen2.5-1.5B-Instruct `989aa798`. The installs and downloads sent no personal data (anonymous Hugging Face requests, `VLLM_NO_USAGE_STATS=1`, `DO_NOT_TRACK=1`).

**Instance stop:** after the three archives were downloaded and verified, `nvidia-smi` showed no compute process and no Day 17 process was left; `vastai show instance` reported `actual_status` `running` at \$1.44/h. Stop requested from inside the container at 16:01:24 UTC on 2026-11-30 (`/opt/instance-tools/bin/vastai stop instance 63336887 …`, output `stopping instance 63336887.`, after a warning that the bundled CLI is deprecated). SSH refused connections 9 s later, so the final provider status could not be read from the server. Confirm it in the Vast console. The instance was stopped, not destroyed.

### A.2 Required stages (core run)

| Stage | Final line | Key results | Answered in |
| --- | --- | --- | --- |
| `check_sched` | `CHECK_SCHED controls: 8/8 detected: PASSED` | reference 16/16; every control caught by the checks it must fail | Block 2 |
| `sim_cpu` | `SIM (impl ref, 7 experiments, 14 s): PASSED` | round-number costs: 49,446 tokens/s at C = 256; 39 preemptions; 225,792 hits | §9 |
| `symbols` | `SYMBOLS: 0 not found, 0 pin mismatches, 0 files differ from the wheel` | every file:line of Block 3 | Block 3 |
| `serve` | `SERVE_BENCH closed 9 levels, open 6 rates, capacity 136.8 req/s: PASSED` | C = 256 34,787 tokens/s; omission 90 ms vs 11.9 s; `logprobs=1` 13,823 tokens/s | P1, P2, P9, Q4 |
| `graph_default` / `graph_eager` | `GRAPH_BENCH mode … 21 batch sizes …: PASSED` | 1.88 vs 12.95 ms at $B = 1$; 298 MiB of graphs | P11, P12 |
| `chunk_off` / `chunk_on` | `CHUNK_BENCH … 3 trials: PASSED` | max ITL 43–49 vs 17–21 ms | P10 |
| `kv` | `KV_BENCH: preemptions 39 under pressure, 0 without: PASSED` | 335,667 blocks; greedy 62/64 under pressure | P5, P6 |
| `prefix` | `RL_BENCH prefix_n: caching on is 2.31x faster, peak KV 6216 vs 19433 blocks: PASSED` | 225,792 hits | P4 |
| `tail` | `RL_BENCH tail+waves: PASSED` | last 10 % take 48 %; waves 1.48× | P13 |
| `logprob` / `logprob_bi` | `LOGPROB_BENCH mode default / bi: PASSED` | 3/8 vs 8/8 identical; ratio 0.86–1.15 | P14, P15 |
| `spec_none` / `spec_draft` | `SPEC_BENCH method …: 4 cases: PASSED` | draft K = 4: acceptance 79–85 %, 2.9–3.3× slower | P16 |
| `calibrate`, `roofline` | `CALIBRATE: PASSED`, `ROOFLINE: PASSED` | 8.69 µs per prompt token; 2,116 GB/s, 244 TFLOPS | P7, P8 |
| `sim_calib` | `SIM (impl ref, 7 experiments, 12 s): PASSED` | 48 comparisons, 34 within 0.80–1.25× | §9 |
| `tp_predict` | `TP_PREDICT: PASSED (a derived prediction; nothing ran on two GPUs)` | DP = 2 wins everywhere | P17 |
| `summarize`, `figures`, `verify_core` | `SUMMARY: done`, `FIGURES: done (4 …)`, `OUTPUT CHECKS PASSED (core): 23 stages` | the figures in this guide are from the full run (same plotting code; it adds the PIECEWISE and FULL_DECODE_ONLY curves), copied to `day17/assets/` | — |

### A.3 What the pre-test does not cover

- The `--impl mine` run shows the plumbing only: the stubs exit 3 before any check runs.
- One host, one run per configuration. Run-to-run spread on the same host is visible only where the full run repeated a core stage (A.4).
- No kernel-level trace was taken: the explanations marked [not isolated] (the step's gap to the roofline, the open-loop slowdown, the draft model's step cost, the copy bandwidth above the datasheet) are inferences from timings.
- The batch-invariant mode's throughput cost was not timed.
- Engine start-up times were measured with torch.compile's cache warm from the development runs.
- The core run's `project_snapshot/day17/assets/make_figures.py` is an earlier copy: the fixed figure script was copied to the server while the run was in its `serve` stage, so its `figures` stage ran the fixed script but the snapshot taken at the start holds the old one (Appendix B #9). The full run's snapshot matches the uploaded files.

### A.4 Optional stages (full mode) [pre-test]

Run `day17_20261130T153525Z_ref_full` (`--impl ref --full`) repeated every core stage and passed them, then ran the six optional stages, all with exit code 0 (`optional_status.txt`).

| Stage | Result [pre-test] | Read |
| --- | --- | --- |
| `graph_piecewise` | 7.08 ms per step at $B = 1$, 11.99 ms at $B = 256$ (FULL graphs: 1.88 / 5.14 ms); 335,891 KV blocks | P11; what a mixed step costs |
| `graph_full_decode_only` | 1.86 / 5.25 ms, the same as the default for pure decode; 336,787 KV blocks (fewer graphs held) | P12 |
| `chunk_on_512` | max ITL 11–18 ms, 17–18 slow steps of about 7.8 ms per stream; long-prompt TTFT 134–137 ms | P10 |
| `spec_ngram` | acceptance 19 % (copy) and 10 % (chat); 1.9× and 1.5× faster at $C = 1$, slower at $C = 64$ | P18 |
| `spec_draft_k1` / `spec_draft_k2` | chat, $C = 1$: 13.48 / 24.49 ms per step, 1.90 / 2.70 tokens per step, TPOT 6.94 / 9.21 ms; $C = 64$: TPOT 7.95 / 10.63 ms | P16 |

The PIECEWISE curve is the strongest evidence here for P9's proposed mechanism: a decode step whose attention runs outside the graph costs 7 ms at $B = 1$ instead of 1.9 ms. It is still not a measurement of the open loop's own steps.

**Reproducibility on one host** (the core stages, full run vs core run):

| Quantity | Core run | Full run |
| --- | --- | --- |
| closed C = 256: tokens/s, TTFT p99 | 34,787, 676 ms | 34,427, 459 ms |
| closed C = 64: TTFT p99 | 172 ms | 91 ms |
| capacity; open 0.75 ×: TTFT p50 | 136.8 req/s; 617 ms | 131.7 req/s; 271 ms |
| omission: TTFT p99 actual / intended | 90 ms / 11.9 s | 76 ms / 10.9 s |
| graph step $B = 1$; eager $B = 1$ | 1.880; 12.95 ms | 1.883; 12.59 ms |
| chunk off / on: max ITL | 43–49 / 17–21 ms | 46–49 / 17–19 ms |
| preemptions; greedy identical under pressure | 39; 62/64 | 39; 61/64 |
| prefix hits; peak blocks | 225,792; 6,216 | 225,792; 6,280 |
| tail: length p50; last 10 % share; waves | 243; 48 %; 1.48× | 263; 49 %; 1.48× |
| default log-probs: identical sequences | 3, 3, 3 of 8 | 4, 4, 3 of 8 |
| batch-invariant: identical, bitwise | 8/8, 100 % | 8/8, 100 % |
| draft K = 4, chat $C = 1$: step | 49.6 ms | 50.7 ms |
| HBM copy; GEMM peak | 2,116 GB/s; 244 TFLOPS | 2,116 GB/s; 241 TFLOPS |
| gap table within 0.80–1.25× | 34 of 48 | 34 of 48 |

Medians, throughput, step times and counts repeat within a few percent; the exact counts (preemptions, prefix hits, batch-invariant equality) repeat exactly. Tail latencies do not: TTFT p99 at C = 64 and 256 and the open loop's TTFT near capacity moved by up to 2.3 times between two runs a few minutes apart. Read single p99 values and the open loop near capacity as one sample. The response lengths change because they are re-sampled at temperature 1.

## Appendix B: failed development runs and the fixes [pre-test]

Every failure below happened on the pre-test host (container 63336887) while the day was built (14:20–15:16 UTC), and every fix was rerun there. The development logs that exist are in [`outputs/day17_downloads/dev/server_logs/`](../outputs/day17_downloads/dev/server_logs/): the feasibility probes `feas_*.log`, the development batches `dev/` (their stage exit codes in `dev/batch*.txt`), and the `--quick` session `day17_devquick.tar.gz`. A rerun wrote to the same file names, so the logs of a failed attempt were overwritten unless a row says otherwise.

| # | Where | Symptom | Cause | Change |
| --- | --- | --- | --- | --- |
| 1 | `feas_*.log` (before the benches existed) | 4,096 tokens with the 1.5B target: plain 3,880 tokens/s, draft model 931, n-gram 4,045 | not a failure: the draft model's slow step was visible from the first probe | kept as a measured result (P16) instead of tuned away; `spec_bench.py` later gained the per-step timing that shows it |
| 2 | `dev/batch.txt` 14:49–14:50 | `tail`, `lp_def`, `lp_bi` exit 1 with `vllm.v1.engine.exceptions.EngineGenerateError` | transformers 5.20's `apply_chat_template(..., tokenize=True)` returns a `BatchEncoding`; iterating it yields its keys, so the engine got strings as token ids | `tokenize=False`, then `tokenizer.encode` (`rl_bench.chat_prompts`, `spec_bench.copy_prompts`); `dev/batch2.txt` 15:02–15:04: all three exit 0 |
| 3 | reading `kv_cache_manager.py` against the simulator (no failing log) | with hashes registered after the step, the other samples of a prompt could not hit in the step that admitted them | the simulator registered a block's hash after the step; vLLM registers it at allocation (`kv_cache_manager.py:621`–`:625`), so the other 7 samples of a prompt hit in the **same** step | `sched_common.commit_blocks`, called right after allocating (reference, TODO 2 docstring, Block 2 pitfall); simulator and engine now agree exactly |
| 4 | reading `block_pool.py` (no failing log) | the simulator's free queue appended every freed block at the back | vLLM puts unhashed blocks at the front and hashed ones at the back (`:845`, `:847`), and a request frees its blocks in reverse | reference `free_blocks`, the `pool.alloc_free` check (`[2, 1, 0, 3, …]`), TODO 1d docstring |
| 5 | `find_symbols.py`, first run | 4 patterns not found or matched in a comment | the patterns matched text that lives in a docstring or a comment (a `reversed` free mentioned in a docstring, a log string, a capture-size line inside a docstring), and `capture_model` is called from `_compile_or_warm_up_model` | code-only matching (comments and docstrings masked), patterns repointed; `SYMBOLS: 0 not found` |
| 6 | `sim.py` closed loop | C = 256 gave 128.0 req/s: the busiest levels looked slower than they were | requests still running at the end of the window were not counted | clients stop sending at the window's end and the engine drains; 170.7 req/s with the round-number costs |
| 7 | `sim.py --measured` | gap rows for preemption and prefix missing | wrong JSON keys for `kv.json` and `prefix.json` | `pressure.preemptions`, `pressure.wall_s`, `prefix_hits` |
| 8 | `dev/roof.log` | HBM copy 2,114 GB/s, above the 1,935 GB/s datasheet | suspected: copying never-written `torch.empty` memory, or compression | the probe now copies random bytes and zeros separately: 2,116 and 2,114 GB/s in the core run, so neither explanation holds; the number is reported as measured and the cause is [not isolated] |
| 9 | `dev/` figures | the legend overlapped the title, end labels clipped at the right edge | layout constants | `make_figures.py`: a legend row under the title and room for the end labels; the fixed script reached the server during the core run (A.3) |
| 10 | `rl_bench.py` (development) | building the tokens-per-second timeline was slow | the timeline loop was proportional to bins × tokens | per-token bin counting |
| 11 | Windows → server copies | several `scp` calls ended with `Connection closed` | the Vast SSH proxy | each copy retried in a loop with a few seconds between tries; every archive's hash was verified after download |

The development batches also ran the optional benches early (`dev/g_pw.log`, `g_fdo.log`, `spec_ngram.log`, `spec_draft1.log`, `spec_draft4.log`, at C = 16 instead of 64). Their numbers are close to the full run's and are not used in the answers.

## Appendix C: review of the personal runs (2026-12-05) [measured]

Runs `day17_20261205T142544Z_ref` and `day17_20261205T142544Z_mine` on one A100-SXM4-80GB (400 W, driver 595.91.07, cgroup quota 15.36 CPUs, no throttled periods). Both exited 0 with 23 stage checks passed. Both archives match their `.sha256`, and all 90 manifest entries verify in each. The instance was stopped afterwards; the stop was confirmed in the Vast console.

- **`my_sched.py`.** It passed 16 of 16 checks, and all 8 controls were detected. On the 80-request parity workload it gave the reference's trace digest `b272fe614477d3e7`. Its `sim_cpu.log` differs from the reference's only in the implementation name and the CPU seconds, across all 7 experiments.
- **Capacity was counted coarsely (harness).** The closed loop's request rate counted requests sent in the window. With clients that move in near-lockstep waves, the count moves in steps of about $C$ (§4, P9). From now on, `serve_bench.py` and `sim.py` take capacity from output tokens per second ÷ 256. The `CLOSED` line prints both numbers, and Little's law uses the token-based rate. These edits have not run on a server yet. Earlier `serve.json` files keep the counted value.
- **P6's greedy comparison mixes two effects (guide).** In the `ref` run, divergences came at output positions 1–10, before any preemption was possible. The P6 answer now says so.
- **Not covered.** One run per configuration on this host, so the tail percentiles are single samples. The optional `--full` stages exist only as [pre-test].
