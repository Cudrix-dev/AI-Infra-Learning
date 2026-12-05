# Day 17: vLLM as the rollout backend (notes)

> **December 5, 2026 rerun.** The Mine column reports measurements from the A100-SXM4-80GB. The Pre-test column gives the November 30 PCIe teaching baseline. The December 5 `ref` and `mine` runs used different CPU simulator implementations and the same GPU backend. [My run](../outputs/day17_downloads/day17_20261205T142544Z_mine/session_day17_20261205T142544Z_mine/summary.md) · [Reference run](../outputs/day17_downloads/day17_20261205T142544Z_ref/session_day17_20261205T142544Z_ref/summary.md) · [Guide](GUIDE.md)

Labels follow the Guide. [measured] marks an archived observation, [pre-test] the original PCIe run, [derived] a calculation, [simulated] a simulator result, and [understanding] an explanation. [not isolated] means the experiment could not distinguish the possible causes.

## 1. Predictions and corrections [understanding]

The predictions summarize the reasoning recorded during the discussion. The last column checks each prediction against the rerun. The optional rows indicate where no prediction was recorded.

| Question | My prediction | Correction or result |
| --- | --- | --- |
| P1 · Closed-loop tokens/s, TPOT | A step can produce B tokens in parallel. | [derived] At B = 64, 2.406 ms / 64 = 37.6 µs of elapsed time per token across the system. An individual closed-loop client saw a median TPOT of 2.87 ms. |
| P2 · 256 prompts at once, budget | 32 steps is a lower bound because decoding consumes part of each later step. | [derived] With a budget of 2,048, step 1 finishes 8 prompts. Their 8 decode tokens leave 2,040 slots in step 2, enough to finish 7 new prompts and prefill 248 tokens of the eighth. |
| P3 · Chained hash, fragmentation | A block has 7.5 empty slots on average. | [derived] This holds for the final block when the remainder is uniform. The parent hash incorporates the preceding context. [simulated] Block sizes 16 and 64 wasted 7.3 and 28.2 slots per sequence on average. |
| P4 · n = 8 hits and peak blocks | For each prompt, the next 7 samples hit 63 blocks each. | [derived] 32 × 7 × 63 × 16 = 225,792 hit tokens, matching the counter. If every sample simultaneously held 16 output blocks, the estimate would be 199 × 32 = 6,368 blocks. [measured] Peak simultaneous use was 6,228. |
| P5 · KV pool size | Estimate pool capacity, then compare it with the 256 sequence slots. | [measured] The pool had 335,542 blocks. [derived] A 1,024-token context uses 64 blocks, so 5,242 complete contexts fit. The sequence limit binds first. |
| P6 · Preemption in 1,024 blocks | At least 4 requests must be preempted to let the others grow when the pool is full. | [derived] This is a single-step lower bound when all sequences cross a block boundary together. [measured] The batch incurred 39 preemptions. A resumed request can be preempted again. |
| P7 · Decode bound at B = 1 | At B = 1, reading the weights accounts for much of the work. | [measured] HBM bandwidth was 1,759 GB/s. [derived] Streaming the weights gives a 0.562 ms lower bound. The measured step took 1.991 ms. |
| P8 · GEMM knee, prefill per token | Weight traffic stays roughly fixed as rows double, so compute can become the limiting factor. | [measured] B = 512 was the first sampled weight-streaming GEMM to take at least twice the B = 1 time. Prefill cost 8.846 µs/token. Achieving 28% of peak alone does not identify the whole-step bottleneck. |
| P9 · Coordinated omission, overload | Busy senders can hide the backlog. | [measured] For the same first tokens, p99 TTFT was 102.9 ms from actual send and 10.81 s from intended arrival. |
| P10 · Chunked prefill: max ITL, TTFT | Splitting a long prompt should shorten the worst decode stall. | [measured] Across three trials, maximum ITL was 43.6–48.2 ms with chunking off and 19.1–21.6 ms with it on. Long-prompt TTFT was 66.9–72.2 and 80.9–84.8 ms, respectively. |
| P11 · Step time with padding, eager | B = 9 pads to 16. Eager launch overhead should be more visible at small batches. | [measured] Graph steps at B = 9 and 16 took 2.146 and 2.236 ms. At B = 1, eager and graph steps took 12.255 and 1.991 ms. |
| P12 · Graph memory and start-up | Graph capture trades startup time and KV capacity for faster steps. | [derived] The pool lost 1,589 blocks, about 298 MiB. At a constant B = 256, saving 11.921 ms per step pays back 7.6 s of startup in about 638 steps. |
| P13 · Rollout tail, waves | The last 10% of requests might take half the wall time. | [measured] They took 51.4%. With 64 slots, continuous batching finished in 6.33 s and static waves took 15.96 s. |
| P14 · Log-probs vs batch composition | Identical greedy tokens can still have different scores. | [measured] The default kernels produced 4/8, 5/8, and 3/8 identical sequences in the three comparisons. Batch invariance gave 8/8 and bitwise-identical log-probs in each. |
| P15 · Trainer / engine ratio | Given the same history, the trainer and engine can still assign different probabilities. | [measured] Across 768 positions, 27.6% of FP32 trainer-to-default-engine ratios differed from 1 by more than 1%. All were within [0.8, 1.2]. |
| P16 · Draft-model speculation | First reduce the duration of a draft-and-verify step. | [measured/derived] Chat at C = 1 delivered 4.08 tokens per step on average, giving a break-even step time of about 15.8 ms. At the measured 44.26 ms, even accepting all candidates and delivering 5 tokens would be slower than the target alone. |
| P17 (optional) · TP = 2 vs DP = 2 | No prediction recorded. | [derived] Extrapolating from one GPU at communication startup cost α = 8 µs and C = 256 gives 85,288 tok/s for DP = 2 and 50,546 tok/s for TP = 2. |
| P18 (optional) · n-gram speculation | No prediction recorded. | The rerun covered core stages only. An n-gram proposer can reuse text from earlier in a repetitive context. Its net benefit on this host remains unmeasured. |

## 2. Run record [measured]

| Item | Pre-test `ref` | Mine |
| --- | --- | --- |
| Run ID | `day17_20261130T151656Z_ref` | `day17_20261205T142544Z_mine` |
| Command | `run_server_once.sh … --impl ref --core` | `run_server_once.sh … --impl mine --core` |
| UTC start–end | 15:16:56–15:35:16 (18 min 20 s) | 14:49:23–15:07:02 UTC (17 min 39 s) |
| Exit, markers | 0; `CORE_SUCCESS.txt`; `OUTPUT CHECKS PASSED (core): 23 stages` | Exit 0, `CORE_SUCCESS.txt`, all 23 stage output checks passed |
| Archive SHA-256, manifest | `EEDBCA3C…3FF9CC01`, 81/81 | `C6B82C1E…4A1C81DB`, 90/90 |
| Host | A100 80GB PCIe (driver 615.78.08, 250 W), EPYC 7763, cgroup 30.72 CPUs, NUMA 0 | A100-SXM4-80GB (400 W, driver 595.91.07), EPYC 7763, cgroup 15.36 CPUs, Python 3.12.16, torch 2.14.1+cu130 |
| `check_sched.py --impl mine` | (reference) 16/16, controls 8/8 detected | 16/16 checks passed, 8/8 injected faults detected |
| Stage times (`stage_times.txt`) | serve 348 s, graph_eager 85 s, logprob_bi 85 s, spec_draft 87 s, kv 82 s; every other stage ≤ 63 s | serve 336 s, spec_draft 97 s, logprob_bi 83 s, graph_eager 80 s, kv 74 s |

### Comparing the two runs on the same host [measured]

| Measurement | December 5 ref | December 5 mine | Interpretation |
| --- | ---: | ---: | --- |
| Start and finish (UTC) | 14:28:06–14:49:23 | 14:49:23–15:07:02 | `ref` ran first. The serving engine took 114.3 s and 16.6 s to initialize, respectively. Compare startup separately from serving throughput. |
| Closed-loop output at C = 256 (tok/s) | 34,468 | 34,656 | Throughput differed by 0.55%. The corresponding p99 TTFT values were 457.5 and 600.7 ms. |
| Open-loop p99 TTFT at 96 req/s | 403.3 ms | 65.5 ms | The two observations at the same nominal load differed by a factor of about 6.2. Each run sampled this configuration once. |
| KV preemptions and matching greedy sequences | 39, 52/64 | 39, 61/64 | The resource count reproduced exactly. The number of sequences that diverged varied between runs. In `ref`, 9 of the 12 divergences came at output positions 1–10. The pool cannot run out before about 128 output tokens, so these were not caused by recompute. A likely cause is a different batch composition per step [not isolated]. |
| Static-wave time / continuous-batching time, 64 slots | 1.82× | 2.52× | Continuous refilling finished sooner in both runs. Sampling at temperature 1 also yielded different output token counts. |
| Calibrated ratios within 0.80–1.25× | 35/48 | 35/48 | The worst simulated-to-measured ratios were 0.06× and 0.18×, respectively. |

Both archives passed SHA-256 verification, including all 90 files in each manifest. On the same 80 mixed requests, both schedulers took 474 steps, preempted 19 times, returned all 120 blocks, and produced the trace digest `b272fe614477d3e7`. This fixed-input comparison directly tests the implementation. The GPU timings are repeated observations of each workload on vLLM. [Reference scheduler checks](../outputs/day17_downloads/day17_20261205T142544Z_ref/session_day17_20261205T142544Z_ref/check_sched.log) · [My scheduler checks](../outputs/day17_downloads/day17_20261205T142544Z_mine/session_day17_20261205T142544Z_mine/check_sched.log) · [Final status](../outputs/day17_downloads/day17_20261205T142544Z_mine/session_day17_20261205T142544Z_mine/status.txt)

## 3. Continuous batching and serving metrics (Exp 1–4, `serve.log`)

### 3.1 Prefill probe, B = 1 (TTFT median)

| Prompt tokens | Pre-test | Mine |
| --- | --- | --- |
| 16 | 10.11 ms | 9.14 ms |
| 512 | 10.70 ms | 10.57 ms |
| 1,024 | 18.89 ms | 19.16 ms |
| 2,048 | 21.95 ms | 20.64 ms |
| 4,096 | 38.01 ms | 38.84 ms |
| 8,000 | 77.69 ms | 78.46 ms |
| calibrated slope (`calibrate.log`) | 8.69 µs per token + 8.09 ms | 8.846 µs/token + 7.00 ms first-token overhead |

### 3.2 Closed loop (256 + 256 tokens)

| C | Pre-test tokens/s · TPOT p50 · TTFT p50 / p99 | Mine |
| --- | --- | --- |
| 1 | 518 · 1.88 ms · 12.0 / 13.8 ms | 492 · 2.00 ms · 10.1 / 12.0 ms |
| 8 | 3,473 · 2.20 ms · 27.9 / 42.4 ms | 3,556 · 2.16 ms · 24.6 / 27.7 ms |
| 32 | 12,325 · 2.37 ms · 61.4 / 88.0 ms | 12,072 · 2.43 ms · 57.0 / 90.1 ms |
| 64 | 20,823 · 2.80 ms · 60.8 / 172.2 ms | 20,815 · 2.87 ms · 53.3 / 82.6 ms |
| 128 | 29,035 · 4.06 ms · 72.4 / 93.8 ms | 29,547 · 4.12 ms · 70.1 / 82.2 ms |
| 256 | 34,787 · 6.81 ms · 84.6 / 676.4 ms | 34,656 · 7.01 ms · 85.7 / 600.7 ms |
| Little's law check at C = 256 | $C \approx 248.9$ | 240.7 |

[measured, derived] The 240.7 is mostly a counting artifact. The harness took req/s as the number of requests sent in the 12 s window. All 256 clients start together with identical lengths, so they move in near-lockstep waves and that count moves in steps of about 256. Both December 5 runs counted exactly 1,536 = 6 × 256, which is 128.0 req/s. Output tokens give 34,656 / 256 = 135.4 req/s, and 135.4 × 1.880 s (mean e2e, = 240.7 / 128) ≈ 255 ≈ C. The harness now takes capacity from tokens (GUIDE P9, Appendix C).

P1 comparison [derived, pre-test]: pure decode predicts 532 / 27,600 / 49,842 tokens/s at C = 1 / 64 / 256; prefill share at 8.69 µs per token: 19 % (C = 64), 30 % (C = 256).

[derived, mine] For pure decode, divide B by the step time in seconds. This predicts about 502 / 26,600 / 52,395 tok/s at C = 1 / 64 / 256. The closed loop also prefills arriving prompts. At C = 256 it delivered about 66% of the pure-decode estimate.

### 3.3 Open loop (Poisson) and coordinated omission

| Offered fraction (pre-test × 136.8 req/s, mine × 128.0 req/s) | Pre-test TTFT p50 / p99 · TPOT · $L$ vs $\lambda W$ | Mine |
| --- | --- | --- |
| 0.25 | 15.6 / 34.2 ms · 2.65 ms · 22.7 vs 22.5 | 14.9 / 29.5 ms · 2.65 ms · 21.3 vs 20.9 |
| 0.50 | 32.2 / 56.3 ms · 5.67 ms · 103.2 vs 99.1 | 24.6 / 49.6 ms · 4.02 ms · 70.0 vs 68.4 |
| 0.75 | 617 / 1,277 ms · 10.91 ms · 295.3 vs 314.5 | 44.5 / 65.5 ms · 8.87 ms · 213.7 vs 202.5 |
| 0.90 | 2,155.6 / 3,353.1 ms · 9.33 ms · 472.1 vs 564.0 | 1,219.3 / 1,977.8 ms · 9.31 ms · 376.6 vs 417.0 |
| 1.00 | 1,961 / 3,371 ms · 9.33 ms · 451.9 vs 548.1 | 1,600.4 / 2,738.4 ms · 9.81 ms · 411.2 vs 484.8 |
| 1.20 | 3,999 / 7,076 ms · 9.02 ms · 682.4 vs 1,024.5 | 2,916.2 / 4,755.6 ms · 8.65 ms · 560.8 vs 744.4 |
| Omission, 64 senders at 1.0 × | TTFT p99 90.4 ms (actual send) vs 11,863 ms (intended); lag max 11.89 s | 102.9 ms from actual send, 10,808.2 ms from intended arrival, maximum send lag 10.81 s |

[derived] Because my capacity was undercounted (§3.2), my "0.75" row offered 96 req/s, about 0.71 × the token-based 135.4 req/s. The pre-test's 0.75 row offered 102.6 req/s. So the two runs' 0.75 rows differ in load as well as host, and the gap between 65.5 ms and 1,277 ms is not a clean host comparison. The ref-vs-mine comparison at 96 req/s in §2 used the same load.

![Measured open-loop arrival rate and time to first token](../outputs/day17_downloads/day17_20261205T142544Z_mine/session_day17_20261205T142544Z_mine/figures/d17_open_loop.svg)

### 3.4 CPU (C = 256)

| Case | Pre-test tokens/s · CPU front / core / cgroup | Mine |
| --- | --- | --- |
| default | 34,787 · 0.68 / 1.04 / 1.82 | 34,656 · 0.65 / 1.05 / 1.77 |
| detokenization off | 32,448 · 0.55 / 1.04 / 1.69 | 35,710 · 0.59 / 1.03 / 1.69 |
| `logprobs=1` | 13,823 · 1.00 / 0.61 / 1.71 | 15,308 · 0.98 / 0.67 / 1.72 |
| cgroup throttled periods | 0 in every case | 0 |

## 4. Paged KV (Exp 7–8)

| Quantity | Pre-test | Mine |
| --- | --- | --- |
| Blocks at utilization 0.80 (`kv.log`) | 335,667 = 61.46 GiB | 335,542 = 61.44 GiB |
| Blocks at 0.40 | 162,479 = 29.75 GiB | 162,416 = 29.74 GiB |
| 1,024 blocks, 64 × (128 + 512): preemptions, wall | 39, 2.37 s (no pressure: 0, 1.41 s) | 39, 2.40 s (standard pool yielded 0 preemptions in 1.45 s) |
| Greedy identical with vs without pressure | 62/64 (diverge at 357, 455) | 61/64 (first divergences at 196, 276, 428) |
| n = 8 prefix hits (`prefix.log`) | 225,792 / 262,144 (86.1 %) | 225,792 / 262,144 (86.1%) |
| Peak KV blocks, caching on / off | 6,216 / 19,433 | 6,228 / 19,426 |
| Wall, caching on / off | 1.91 / 4.40 s (2.31×) | 1.896 / 4.289 s (2.26×) |

[derived] If all samples held their full input and output at once, they would occupy 32 × 8 × (1,024 + 256) / 16 = 20,480 blocks with prefix caching off, or 6,368 with it on. The engine admits requests over several steps and returns blocks as requests finish, so measured peaks can fall below these estimates. Under memory pressure, the simulator counted 14,863 recomputed tokens. The engine recorded 39 preemptions and an increase in wall time from 1.45 to 2.40 s. [Engine KV measurements](../outputs/day17_downloads/day17_20261205T142544Z_mine/session_day17_20261205T142544Z_mine/kv.log) · [Simulator pressure test](../outputs/day17_downloads/day17_20261205T142544Z_mine/session_day17_20261205T142544Z_mine/sim_cpu.log)

## 5. Roofline and CUDA graphs (Exp 5, 6, 13)

| Quantity | Pre-test | Mine |
| --- | --- | --- |
| HBM copy, random / zeros (`roofline.log`) | 2,116 / 2,114 GB/s (datasheet 1,935: above it) | 1,759 / 1,759 GB/s (datasheet 2,039: 86 % of it) |
| BF16 GEMM peak, ridge | 244 TFLOPS, 115 FLOP/byte | 284 TFLOPS, 161 FLOP/byte |
| Weight-streaming GEMM: flat until, doubles at | $B = 64$ (81 µs), $B = 256$ (195 µs) | 90.2 / 89.8 / 108.1 / 160.1 / 327.7 µs at B = 1 / 64 / 128 / 256 / 512 |
| Decode B = 1: measured / bound | 1.880 / 0.467 ms (4.0×) | 1.991 / 0.562 ms (3.5×) |
| Prefill: bound / calibrated per token | 2.94 / 8.69 µs (34 % of peak) | 2.52 / 8.85 µs (28%) |
| Graph step B = 1 / 8 / 9 / 16 / 64 / 256 | 1.880 / 2.125 / 2.111 / 2.202 / 2.319 / 5.136 ms | 1.991 / 2.149 / 2.146 / 2.236 / 2.406 / 4.886 ms |
| Eager step B = 1 / 256 | 12.950 / 19.229 ms | 12.255 / 16.807 ms |
| KV blocks graphs / eager; init | 335,667 / 337,256; 18.4 / 10.4 s | 335,542 / 337,131 · 16.7 / 9.1 s |
| Chunk off (8,192): max ITL, long TTFT | 43–49 ms, 70–76 ms | 43.6–48.2 ms, 66.9–72.2 ms |
| Chunk on (2,048): max ITL, long TTFT | 17–21 ms, 86–88 ms | 19.1–21.6 ms, 80.9–84.8 ms |

## 6. RL rollouts (Exp 9–10)

| Quantity | Pre-test | Mine |
| --- | --- | --- |
| Lengths p50 / p90 / p99 / max (`tail.log`) | 243 / 815 / 1,805 / 2,048 | 244 / 799 / 2,048 / 2,048 (6 reached the cap) |
| Done by 50 / 90 / 99 / 100 % | 1.25 / 2.87 / 4.24 / 5.56 s | 1.13 / 2.71 / 5.57 / 5.57 s |
| Share of wall time for the last 10 % | 48 % | 51.4% |
| Mean running; overall vs peak tokens/s | 59.6 of 256; 16,346 vs 43,324 | 57.1 of 256, 17,016 vs 45,704 |
| Static waves vs continuous, 64 slots | 12.36 vs 8.33 s (1.48×) | 15.96 vs 6.33 s (2.52×) |
| Default kernels: identical sequences b64 / b128_late / alone2 | 3/8, 3/8, 3/8 | 4/8, 5/8, 3/8 |
| Default: max $\lvert \Delta \log p \rvert$ | 0.13, 0.10, 0.12 | 0.1351, 0.1501, 0.1119 |
| Batch-invariant: identical, bitwise log-probs | 8/8, 100 % in all three | 8/8 sequences and 100% bitwise agreement in all three comparisons |
| Trainer FP32 ratio, outside $1 \pm 1$ % (default) | 0.863–1.151, 27.6 % | 0.863–1.151, 27.6% |
| Trainer BF16 ratio, outside $1 \pm 1$ % (default) | 0.842–1.126, 27.7 % | 0.842–1.126, 27.7% |
| Trainer FP32 ratio (batch-invariant engine) | 0.752–1.119, 27.1 % | 0.752–1.119, 27.1% (1/768 outside [0.8, 1.2]) |

**Connection to Days 15 and 16.** On Day 17, the final 10% of requests consumed 51.4% of rollout wall time. In Day 15’s one-step-lag pipeline, the slower of rollout and learning determines the approximate steady-state cycle time. If the learner is already slower, faster generation can build a queue of samples from older policy versions. Day 16’s weight synchronization controls version lag. Even at the same version, the trainer can assign a different probability to a recorded token when it scores the rollout with teacher forcing (§9, question 6). [Rollout timeline](../outputs/day17_downloads/day17_20261205T142544Z_mine/session_day17_20261205T142544Z_mine/figures/d17_tail_timeline.svg)

## 7. Speculative decoding (Exp 11)

| Prompts, C | Pre-test plain tok/s · TPOT | Pre-test draft K = 4 tok/s · TPOT · step × tokens/step | Mine |
| --- | --- | --- | --- |
| copy, 1 | 269 · 3.67 ms | 92 · 10.17 ms · 44.7 ms × 4.33 | 254 · 3.89 ms → 94 · 10.05 ms · 44.13 ms × 4.29 |
| chat, 1 | 266 · 3.66 ms | 81 · 11.52 ms · 49.6 ms × 4.01 | 252 · 3.88 ms → 89 · 10.34 ms · 44.26 ms × 4.08 |
| copy, 64 | 13,718 · 4.23 ms | 4,542 · 12.75 ms · 53.2 ms × 4.19 | 13,241 · 4.42 ms → 5,066 · 11.24 ms · 46.90 ms × 4.18 |
| chat, 64 | 9,689 · 4.51 ms | 3,408 · 11.69 ms · 47.6 ms × 4.08 | 9,284 · 4.58 ms → 3,444 · 11.63 ms · 47.49 ms × 4.11 |
| Acceptance per position, chat C = 1 | — | 0.89, 0.81, 0.75, 0.70 | 0.93, 0.85, 0.76, 0.69 |

## 8. Block 3 map [understanding]

| Stop | My one-line summary, with file:line | Where today's experiment shows it |
| --- | --- | --- |
| 1 Scheduler step | `v1/core/sched/scheduler.py:795` schedules running requests first, then admits waiting requests with the remaining budget. | `chunk_on` spreads a long stall across several shorter gaps. |
| 2 Blocks, hashes, free queue | `v1/core/block_pool.py:816` returns zero-reference blocks to the free queue while preserving their hashes until eviction. | Prefix hits covered 225,792 tokens. |
| 3 KV pool size | `v1/worker/gpu_worker.py:753` subtracts non-KV usage, including weights, and the graph estimate before sizing the KV pool. | Reducing utilization from 0.80 to 0.40 reduced the pool from 61.44 to 29.74 GiB. |
| 4 Decode CUDA graphs | `v1/worker/gpu/cudagraph_utils.py:523` selects a captured size and reuses fixed-address buffers. | B = 17 padded to 24 and took 2.283 ms. B = 24 took 2.291 ms. |
| 5 Two processes | `v1/engine/async_llm.py:856` consumes outputs. `v1/engine/output_processor.py:728` handles per-request results. | The frontend averaged 0.98 cores with `logprobs=1`. |
| 6 Batch invariance | `model_executor/determinism/batch_invariant.py:284` fixes the accumulation order for each output element. | All three engine comparisons achieved bitwise agreement. Trainer scores still differed. |
| 7 (optional) Speculative decoding | `v1/spec_decode/draft_model.py:19` proposes candidates. `v1/sample/rejection_sampler.py:125` determines which tokens to deliver after verification. | With K = 4, chat at C = 1 delivered 4.08 tokens per step. |

## 9. Questions [understanding]

1. **Scheduler budget.** Prefilling a 2,048-token prompt and decoding a single token each involve one request, yet they execute very different numbers of rows. The token budget caps new work per step. `max_num_seqs` limits active sequence slots. Attention cost also grows with context length.
2. **KV for 600 tokens.** [derived] At 12 KiB per token, 600 tokens occupy about 7.03 MiB. The assumed 20 GB/s one-way bandwidth gives a round-trip transfer time of about 0.74 ms. Recomputing at the measured prefill slope would take about 5.31 ms. The transfer estimate covers data movement alone. After release for recomputation, full blocks with zero references can still hit by hash until eviction. Swapping preserves a host copy, and reuse requires restoring the data and mappings. The run did not time swapping.
3. **Batch size.** Increasing B from 1 to 64 raised step time from 1.991 to only 2.406 ms as more tokens shared each weight read. C = 256 gave the highest measured closed-loop throughput and a median TPOT of 7.01 ms. With a latency target, choose the highest-throughput configuration that meets the TTFT and ITL limits.
4. **CPU cost of log-probs.** Enabling log-probs cut throughput by 55.8%. Frontend usage rose from 0.65 to 0.98 cores, while EngineCore usage fell from 1.05 to 0.67. Single-threaded output processing was close to one core, so a four-core quota could face the same limit. To isolate the cost, time the GPU step with CUDA events and timestamp IPC receipt, completion of `process_outputs`, and delivery to the client. The logs omit these component timings.
5. **Dynamic graph inputs.** The runner pads the batch to a captured size, such as 17 → 24. Each step writes token IDs, positions, sequence lengths, slot mappings, and block tables into fixed-address buffers. Attention uses the current metadata to read the valid context. An invalid slot sentinel prevents padded rows from writing into live KV.
6. **PPO ratio at lag zero.** Batch composition and prefill shape can change the engine’s floating-point reduction order. The trainer’s dtype, attention implementation, and fused kernels can also affect its scores. Batch invariance eliminated the differences across engine runs in these comparisons. Fixing reductions may restrict shape-specific optimizations. Its throughput cost was not measured separately. With teacher forcing, the trainer shifts the recorded response to form its inputs, scores all histories in parallel under a causal mask, and reads the log-prob of each action actually taken. Bitwise agreement also requires matching inputs, weights, precision, and operations.
7. **Largest simulator gaps.** At 0.90× open-loop load, simulated and measured p99 TTFT were 362.2 and 1,977.8 ms. Replaying the same arrivals at fixed output lengths and timestamping intended arrival, actual send, and first engine execution would distinguish sender delay from engine queueing. At C = 256, closed-loop median TTFT was 27.74 ms in simulation and 85.71 ms on the engine. With identical prompts, record the prefill and decode rows, graph mode, GPU duration, and first client token for each relevant step to test mixed-step cost and frontend delivery delay separately. [Calibration results](../outputs/day17_downloads/day17_20261205T142544Z_mine/session_day17_20261205T142544Z_mine/sim_calib.log)

**Block 3 source-reading questions**

1. While step N runs, the asynchronous scheduler can reserve slots for step N+1. Execution still needs the token chosen at step N. Overlap can change the gap between steps. This text-only workload places no demand on the encoder budget.
2. A request returns hashed blocks from tail to head. Later prefix blocks can then be evicted first, leaving earlier blocks available for more prefix hits. `extra_keys` can include a LoRA adapter ID and an image content ID starting at the first affected block.
3. The worker deducts estimated graph memory when sizing the KV pool, before graph capture. If capture consumes fewer bytes, the existing pool keeps its original block count.
4. Padded and live rows share static buffers. An invalid slot tells the KV-writing kernel to skip a padded row. Physical slot 0 can belong to a live request.
5. The `AsyncLLM` output loop executes Python in the frontend. One such thread can execute on only one core at a time, even with a multi-core quota. The process and cgroup totals also count other threads.
6. Changing the GEMM row count can change the tile choice or split-K reduction order. Fixing the accumulation order for each output element gives consistent results across shapes. Different elements can still run in parallel.
7. Each autoregressive draft candidate depends on the preceding one, so K = 4 requires four sequential draft positions. The target receives the entire candidate sequence and can verify several positions in one forward pass. Throughput depends on elapsed step time and the number of tokens actually delivered.

## 10. The simulator against the engine (Exp 12) and limits

| Experiment | Quantity | Pre-test sim / measured | Mine |
| --- | --- | --- | --- |
| closed loop | tokens/s, C = 1 … 256 | 0.96–1.07 | 0.97–1.03 |
| closed loop | TPOT p50 | 0.96–1.09 | 0.99–1.04 |
| closed loop | TTFT p50, C ≥ 16 | 0.34–0.54 | 0.32–0.69 |
| open loop | TTFT p99, 0.75 – 1.2 × | 0.02–0.53 | 0.18–0.93 |
| chunk on / off | max ITL | 1.03 / 1.38 | 1.01 / 1.41 |
| preemption | count | 1.00 (39 and 39) | 1.00 (39 / 39) |
| prefix | hit tokens, peak blocks | 1.00, 1.02 | 1.00 for hits, 1.01 / 1.00 for peak blocks with caching on / off |
| waves | static / continuous speed-up | 2.80 | 1.41 (simulated 3.545×, measured 2.521×) |
| summary line | All comparisons | 48 comparisons, 34 within 0.80–1.25×, worst 0.02× | 48 comparisons, 35 within 0.80–1.25×, worst 0.18× |

### 10.1 Optional stages (`--full`)

| Stage | Pre-test (`day17_20261130T153525Z_ref_full`) | Mine (if run) |
| --- | --- | --- |
| `graph_piecewise`: step $B = 1$ / 256 | 7.08 / 11.99 ms | Outside the scope of this core run |
| `graph_full_decode_only`: step $B = 1$ / 256 | 1.86 / 5.25 ms | Outside the scope of this core run |
| `chunk_on_512`: max ITL, long TTFT | 11–18 ms, 134–137 ms | Outside the scope of this core run |
| `spec_ngram`, $C = 1$: TPOT copy / chat (plain 3.67 / 3.66) | 1.91 / 2.46 ms; acceptance 19 % / 10 % | Outside the scope of this core run |
| `spec_draft_k1` / `_k2`, chat $C = 1$: step, TPOT | 13.48 / 24.49 ms; 6.94 / 9.21 ms | Outside the scope of this core run |

### 10.2 Limits

- **Queueing.** In `mine`, p99 TTFT rose from 65.5 ms at 0.75× load to 1.98 s at 0.90×. At 1.20×, the queue took another 5.6 s to drain after arrivals stopped. The backlog changed during the observation window, limiting a steady-state interpretation of the difference between mean in-flight requests and λW.
- **Hardware and run order.** The PCIe and SXM4 hosts differed in bandwidth and CPU quota. On the SXM4 host, `ref` ran before `mine`, so cache warming may have affected initialization. Two runs are insufficient to estimate a confidence interval for the tail percentiles.
- **Cost attribution.** Isolated GEMM and HBM probes give reference ceilings. End-to-end time also includes attention, launch, scheduling, and delivery. The draft run lacks a per-kernel trace. A standalone model’s eager or graph step on another machine cannot establish the duration or execution mode of this joint speculative step.
- **Scope.** The two-GPU table extrapolates from a single-GPU cost model. Both December 5 archives cover the core suite. The optional results in §10.1 come from the earlier pre-test. The instance was stopped afterwards; I confirmed the stop in the Vast console.
