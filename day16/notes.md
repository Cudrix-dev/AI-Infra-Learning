# Day 16: training → rollout weight sync, a 2-GPU FSDP2 trainer → a separate inference process (notes)

> **November 30, 2026.** Both personal `--core` runs passed on the same 2 × A100 host. These notes use the November 30 `ref` and `mine` logs as measured results. The November 28 reference baseline and development history are in the guide. [GUIDE](GUIDE.md) · [Pre-test](GUIDE.md#appendix-a-server-pre-test-assistant-run-2026-11-28-pre-test) · [Personal run summary](GUIDE.md#appendix-c-personal-server-runs-2026-11-30-measured)

[measured] identifies archived observations. [pre-test] identifies the November 28 reference runs. [derived] identifies arithmetic on stated inputs. [understanding] records reasoning. [not isolated] marks effects the run design could not separate.

## 1. Predictions and corrections [understanding]

Retrospective notes from the tutoring conversation. Some questions were discussed through smaller examples. A full timestamped P1–P12 prediction set was not recorded before the answers.

| Question | Prediction or reasoning recorded in the conversation | Correction or result |
| --- | --- | --- |
| P1 · Shards and keys | Rank 0 and rank 1 hold 16,000 rows each, 125 MiB per shard. Both must join the gather. Initially expected both ranks to keep the offloaded dictionary. | The shard arithmetic was right. With full CPU offload, rank 0 keeps 219 CPU entries and rank 1 returns an empty dictionary. The tied entries materialize separately. |
| P2 · Gather memory | Streaming lowers the peak by shortening the time each full tensor stays live. For `whole_cpu`, predicted 250 MiB on GPU and about a model's worth on CPU. | Rank 0 needs the 250 MiB FP32 embedding and its 125 MiB BF16 result at the same time during casting. Rank 1 needs only the FP32 temporary. The CPU dictionary also contains the tied copy. See §3 for all five measurements. |
| P3 · Shape checks | K and V occupy [512, 640) and [640, 768). K/V swaps and square `o_proj` transposes pass shape checks. A transposed K fails. | Correct. Gate and up also have identical shapes. Coverage tells us which slices were visited. An independently computed digest verifies their contents. |
| P4 · Tied embeddings | Predicted that once the embedding is rebound, later `copy_` on that new object leaves the head at v0. Rebinding the head to the embedding restores the tie. | Correct. With the tie intact, one in-place copy updates both uses. Equal current values can also occur in two separate objects. |
| P5 · Transport time | Estimated 310.4 ms for both host copies using the pre-test bandwidths. Estimated roughly 5 ms saved if only the BF16 NCCL transfer bandwidth doubled. | Both calculations fit their assumptions. The host transfer carries BF16 in both directions. The measured November 30 host-copy time and a same-host bandwidth estimate are in §5.4. |
| P6 · IPC lifetime and ACK | An early ACK lets the sender overwrite bytes the receiver still needs. A 256 MiB bucket held by the receiver plus a new allocation makes 512 MiB on the sender. | Correct. The sender waits for its writes before notifying the receiver. The receiver waits for its reads before acknowledging. Its mapping keeps the sender's allocation alive. |
| P7 · In-flight requests | Predicted 35 drain steps for `wait`, 104 discarded tokens for `abort`, and version spans of 13 v1 plus 35 v2 for `keep`. | All reproduced. The kept suffixes also differed from fresh v2 prefill in 8/8 requests. |
| P8 · Cache invalidation | Identified E as the group that can read v0 K/V and F as the fresh group. Proposed disabling the cache for a comparison. | Run the **same E prompts** with cache enabled and disabled. Different prompts change the input. Equal greedy output can still hide a stale cache entry, so also inspect its version. |
| P9 · Shared GPU memory | Predicted equal parameter bytes for the train shard and the engine's full copy, plus gradients and optimizer state for the trainer. Identified CUDA context and cuBLAS workspace as other costs. | Both weight copies are about 2,189 MiB. The measured driver usage also includes communication allocations. Compare allocator metrics and driver readings separately. |
| P10 · Small updates | Rejected matching greedy output as proof of synchronization. Suggested checking the version label. | A version label confirms the reported version. An independent digest confirms that the expected BF16 bytes actually arrived. See §6.1 for the measured step-size effect. |
| P11 · Negative controls | Chose SHA-256 for a byte mismatch and object identity for tied parameters. | Both are appropriate. The stale-cache control also requires a cache check. The complete control matrix is in §6.3. |
| P12 · PPO ratio | Expected a small deviation inside the PPO clip interval. Initially divided the two log-probs directly in the example. | Use `exp(logp_trainer - logp_engine)`. For −2.00 and −2.02 the ratio is 1.0202, inside [0.8, 1.2] and outside [0.99, 1.01]. §6.4 has the measured distribution. |

P13–P14 were optional. The November 30 runs exercised the built-in L sleep probe. The bucket sweep is available in the November 28 full-mode archive.

## 2. Run record [measured]

| Item | Reference `ref` | Learner `mine` |
| --- | --- | --- |
| Run ID | `day16_20261130T122642Z_ref` | `day16_20261130T122642Z_mine` |
| Runner flags | `--impl ref --core` | `--impl mine --core` |
| Start and finish, November 30 UTC | 12:26:42–12:35:53 (9 min 11 s) | 12:35:53–12:44:50 (8 min 57 s) |
| Exit and required checks | 0, 16/16, `CORE_SUCCESS.txt` and `SUCCESS.txt` | 0, 16/16, `CORE_SUCCESS.txt` and `SUCCESS.txt` |
| Verified archive SHA-256 | `6b2cfa12d9fa3c9995402f12aa8a2ae8325e6df10ff99d3aa40c63e01c333101` | `85f8a14d41ed6f4195f8f914480b50f268e64b871be85e61df417c24c7449b6e` |
| Manifest | 62/62 entries verified | 62/62 entries verified |
| Downloads | [Session][ref-session] · [Terminal log][ref-terminal] | [Session][mine-session] · [Terminal log][mine-terminal] |

- **Host and topology.** Vast container `63320827`, connected through `ssh5.vast.ai:38695`. Two A100-SXM4-40GB GPUs (40,960 MiB each), driver 595.71.05, NV12, peer access both ways. GPU 0 was on NUMA node 0 (CPU affinity 0–31,64–95), GPU 1 on NUMA node 1 (32–63,96–127). [Environment][mine-env]
- **CPU and memory.** AMD EPYC 7532, 2 sockets, 128 visible CPUs, cgroup `cpu.max=3071999 100000` (30.72 CPUs), 503 GiB reported by `free -g`, 62 GiB `/dev/shm` and 60G overlay reported by `df -h`. [Environment][mine-env] · [Disk snapshot][mine-disk]
- **Software.** Python 3.12.16, torch 2.14.1+cu130 (git `5c488690`), CUDA 13.0, NCCL 2.30.7. Source pins were vLLM v0.33.0 `4ba787ec`, verl v0.9.1 `1876b06d`, OpenRLHF v0.11.2 `17fd4a79`. Both runs reported 0 missing symbols and 0 pin mismatches. [Symbol log][mine-symbols]
- **Verification and shutdown.** The queue ran `ref` and then `mine`. Both archived source snapshots contained a `my_sync.py` byte-identical to the local implementation at verification. Both GPUs reported 0 MiB and the final compute-process listings were empty. The downloaded records do not show the Vast stop; it was confirmed in the Vast console on 2026-11-30. [Queue log][queue] · [GPU snapshot][mine-gpu] · [Process listing][mine-ps]

## 3. Exp 1: who holds what, and what a gather costs (`gather.log`, size L)

Both probes reproduced the same placements and keys. Each GPU holds 16,000 of 32,000 embedding rows, 125 MiB. `full_tensor()`, `redistribute(Replicate()).to_local()` and concatenating the two local shards produced equal data. `named_parameters()` enumerated 218 unique parameters, while `state_dict()` had 219 DTensor entries, including the tied name. Full CPU offload gave rank 0 219 CPU tensors, including two separate copies of the shared embedding, and rank 1 an empty dictionary. Both ranks still participated in the gather. [Reference gather log][ref-gather] · [Learner gather log][mine-gather]

| Strategy | Extra GPU peak r0 / r1, MiB (both runs) | Ref r0 / r1, ms | Mine r0 / r1, ms | Rank 0 host RSS growth, ref / mine MiB |
| --- | ---: | ---: | ---: | ---: |
| `whole_gpu` | 4,628.4 / 4,628.4 | 150.6 / 150.4 | 153.5 / 153.3 | 0 / 0 |
| `whole_cpu` | 250 / 250 | 3,255.6 / 2,757.1 | 3,158.3 / 2,670.7 | 4,596 / 4,584 |
| `per_tensor` | 376 / 250 | 90.2 / 90.0 | 90.8 / 90.6 | 0 / 0 |
| `per_bucket` | 548 / 250 | 91.5 / 91.2 | 90.7 / 90.4 | 0 / 0 |
| `per_unit` | 523 / 500 | 70.1 / 69.7 | 71.6 / 71.3 | 1 / 1 |

The FP32 model is 4,378 MiB and its largest tensor is 250 MiB. Whole-model gathering retains every full tensor, including the tied entry. Streaming limits GPU residency to the current gather, conversion and any BF16 tensors held for the current bucket. `gather_probe.py` uses the same probe implementation in both runs. The end-to-end `mine` timing and semantic stages exercise the learner's `stream_gather()`. [Core runner](../experiments/day16_weight_sync/run_server_once.sh)

## 4. Layout conversion and `check_layout.py`

### 4.1 Mapping table [understanding]

Size S has d = 512, H = 8, KV = 2, hd = 64 and F = 1,408. Fused weights are stacked in row order. The half-open ranges below are the destination rows in the single-GPU engine. [Learner loader](../experiments/day16_weight_sync/my_sync.py)

| Trainer tensor | Engine tensor | Destination rows or action |
| --- | --- | --- |
| `embed.weight` | `embed.weight` | All, in-place copy |
| `blocks.i.attn_norm.weight` | `layers.i.attn_norm.weight` | All |
| `blocks.i.attn.q_proj.weight` | `layers.i.qkv_proj.weight` | [0, 512) |
| `blocks.i.attn.k_proj.weight` | `layers.i.qkv_proj.weight` | [512, 640) |
| `blocks.i.attn.v_proj.weight` | `layers.i.qkv_proj.weight` | [640, 768) |
| `blocks.i.attn.o_proj.weight` | `layers.i.o_proj.weight` | All, 512 × 512 |
| `blocks.i.mlp_norm.weight` | `layers.i.mlp_norm.weight` | All |
| `blocks.i.mlp.gate_proj.weight` | `layers.i.gate_up_proj.weight` | [0, 1408) |
| `blocks.i.mlp.up_proj.weight` | `layers.i.gate_up_proj.weight` | [1408, 2816) |
| `blocks.i.mlp.down_proj.weight` | `layers.i.down_proj.weight` | All |
| `norm.weight` | `norm.weight` | All |
| `lm_head.weight` (tied) | Shares `embed.weight` | Skip this input entry |

Shape checks reject K transposed to [512, 128]. K/V swaps, gate/up swaps and a transposed square `o_proj` all fit the destination shape. The loader validates an exact shape before copying and records each fused slice separately after the write.

### 4.2 `check_layout.py` [measured]

Ref and mine returned identical results for all 24 checks (9 load, 4 bucket, 6 protocol, 5 engine). [Reference check log][ref-check] · [Learner check log][mine-check]

| Check | Result in both runs |
| --- | --- |
| Coverage and tie, FP32 and BF16 | 74/74 targets. `lm_head.weight is embed.weight`. |
| FP32 and BF16 logits | Max error 1.42e−05 with FP32 (tol 1e−4), 0.292 with BF16 (tol 0.369). |
| Load from `state_dict()` | 75 keys versus 74 unique parameters. FP32 max error 1.42e−05. |
| Shape and in-place behavior | Transposed K raises. Existing parameter addresses are preserved. |
| Bucket round trip | Five mixed-dtype tensors, including non-contiguous BF16, round-trip byte-exactly. 5,376 bytes used. Offsets [0, 256, 512, 768, 5120]. Unpacked tensors alias the buffer. A 4,000-byte tensor in a 1,024-byte buffer raises. |
| Update protocol | Pause → begin → send/load → reset → finish → resume. Generation refused during the load. Zero surviving prefix entries, engine and new token tags at version 1. |
| Engine reference checks | Cached versus uncached log-prob max error 0.0616 and 6/192 argmax flips (largest trainer margin 0.031). Repeated prefix hits reproduced misses. All three engine-side controls passed their checks. |

## 5. Exp 2: transports, each phase timed

### 5.1 Microbenchmarks (`bench.log`, GB/s at 256 MiB unless stated) [measured]

| Probe | Ref | Mine |
| --- | ---: | ---: |
| D2H pageable / unregistered shm / pinned / registered shm | 11.23 / 12.01 / 17.03 / 16.44 | 11.16 / 12.10 / 16.59 / 15.65 |
| H2D pageable / pinned / registered shm | 15.28 / 21.04 / 21.61 | 15.25 / 20.83 / 19.23 |
| `cudaHostRegister` at 256 MiB / 1 GiB, ms | 25.8 / 95.1 | 31.4 / 100.9 |
| IPC same GPU, open ms / read GB/s | 0.32 / 656.7 | 0.33 / 657.4 |
| IPC peer GPU, first open at 1 MiB / warm 256 MiB open / 256 MiB read | 214.49 ms / 0.33 ms / 256.9 GB/s | 213.91 ms / 0.30 ms / 257.2 GB/s |
| NCCL 256 MiB / 1 GiB | 1.14 ms (235.6 GB/s) / 4.24 ms (253.1 GB/s) | 1.13 ms (237.0 GB/s) / 4.22 ms (254.3 GB/s) |
| 256 × 1 MiB / 2,048 × 128 KiB / one 256 MiB broadcast, ms | 9.88 / 107.29 / 1.11 | 9.95 / 107.05 / 1.09 |

The IPC lifetime probe reproduced the same allocated/reserved sequence in both runs (MiB). Share 256/256 → producer deletes the local reference 256/256 → allocate a replacement 512/512 → consumer drops its reference 512/512 → producer `ipc_collect()` 256/512 → release the new allocation and `empty_cache()` 0/0. [Reference benchmark][ref-bench] · [Learner benchmark][mine-bench]

### 5.2 Size L, 9 buckets of 256 MiB (medians in ms) [measured]

The phases shown are from `mine`. The payload is 2,189 MiB BF16 (about 2.295 GB).

| Transport | Gather | Cast + pack | D2H | H2D | NCCL | Load | Wait | Ref e2e | Mine e2e |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `shm_pageable` | 129.3 | 17.1 | 230.5 | 190.6 | — | 16.1 | 210.1 | 565.7 | **604.7** |
| `shm_pinned` | 125.6 | 16.3 | 177.9 | 93.0 | — | 14.1 | 109.5 | 440.9 | **442.5** |
| `ipc` | 87.0 | 16.4 | — | — | — | 24.3 | 26.6 | 143.3 | **142.4** |
| `ipc_same` | 82.8 | 16.4 | — | — | — | 14.8 | 17.4 | 132.9 | **129.1** |
| `nccl` | 90.8 | 16.6 | — | — | 10.0 | 14.5 | 18.5 | 152.3 | **149.4** |

`wait` is time on the sender's clock. For the host paths, it overlaps the engine's H2D and load work. For IPC it includes the read during load. Avoid adding both sides of an overlapping interval. Phase medians can also come from different repetitions. The FP32 training gather accounts for about 61% of the `mine` NCCL end-to-end time [derived]. The host paths spend the most time moving bytes through CPU memory. [Reference L timing][ref-l] · [Learner L timing][mine-l] · [Full phase tables][mine-summary]

### 5.3 Sizes S and M, and per-tensor (e2e in ms) [measured]

Each cell is **ref / mine**. Size S sent one bucket for 74 tensors. Size M sent two buckets for 146 tensors, or one transfer per tensor in `M_pt`.

| Run | `shm_pageable` | `shm_pinned` | `ipc` | `ipc_same` | `nccl` |
| --- | ---: | ---: | ---: | ---: | ---: |
| S (45 MiB) | 61.6 / 60.7 | 66.8 / 63.0 | 60.1 / 57.6 | 57.2 / 57.9 | 52.7 / 49.9 |
| M (360 MiB) | 184.8 / 191.3 | 139.3 / 131.9 | 92.5 / 92.4 | 94.8 / 84.1 | 90.3 / 89.2 |
| M per tensor | — | — | 420.8 / 367.9 | — | 380.2 / 283.4 |

In `mine`, bucketing made M about **3.18× faster for NCCL** and **3.98× faster for IPC** [derived]. Per-tensor `mine` used 87.5 ms gather, 20.4 ms broadcast and 55.2 ms load for NCCL. IPC used 102.1 ms gather and 82.3 ms load, with 204.5 ms sender wait. Bucketing keeps the same number of per-parameter gathers while reducing the number of transfers, loads, replies and lockstep barriers. The two sequential runs give workload observations, with variation especially in per-tensor timings. [Reference run tables][ref-summary] · [Learner per-tensor log][mine-mpt]

### 5.4 P5 prediction comparison

| Quantity | Estimate [derived] | November 30 `mine` [measured] |
| --- | ---: | ---: |
| Pageable L D2H + H2D using pre-test bandwidths (15.2 / 14.4 GB/s) | 310.4 ms | 421.1 ms (230.5 + 190.6) |
| Pageable L D2H + H2D using this host's 256 MiB shm rates (12.10 / 15.25 GB/s) | 340.2 ms | 421.1 ms |
| Pinned L D2H + H2D using this host's registered shm rates (15.65 / 19.23 GB/s) | 266.0 ms | 270.9 ms (177.9 + 93.0) |
| L NCCL broadcast alone, payload ÷ 237.0 GB/s | 9.7 ms | 10.0 ms |

No complete e2e prediction table was made before the run. Both host legs carry the full BF16 payload. The pageable microbenchmark underpredicts the full sync copy time on this host. Host-memory contention and NUMA placement are possible contributors [not isolated]. Doubling only the 10.0 ms NCCL phase's bandwidth would save about 5 ms, leaving about 144.4 ms total with other phases fixed [derived]. [Bandwidth probe][mine-bench] · [Full L timing][mine-l]

## 6. Exp 3, 3b and 4: semantics, controls, requests in flight

### 6.1 Test power (S, 64 eval prompts × 48 new tokens) [measured]

The reference and learner JSON records agree exactly on the power curve, BF16 visibility and log-prob statistics. The large-step job fine-tuned in chunks of **1, 3 and 12** steps. The power checkpoints were therefore **1, 4 and 16 cumulative steps**.

| Fine-tune | Prompts changed vs v0 | Tokens changed | Max abs(Δlogp) on v0's tokens |
| --- | ---: | ---: | ---: |
| 1 step at 1e−3 | 53/64 | 2,017 | 0.785 |
| 4 steps cumulative at 1e−3 | 64/64 | 2,907 | 4.715 |
| 16 steps cumulative at 1e−3 | 64/64 | 2,982 | 11.345 |
| 1 step at 1e−5 (Exp 3b) | 1/64 | 7 | 0.006 |

| Visibility of v0 → v1 | FP32 elements changed | BF16 casts changed | Tensors identical in BF16 |
| --- | ---: | ---: | ---: |
| 16 steps at 1e−3 | 100.00% | 98.51% | 0/74 |
| 1 step at 1e−5 | 99.97% | 5.70% | 13/74 (all RMSNorm weights) |

At v0, the BF16 engine and FP32 trainer already diverged on 8/64 prompts, at trainer margins no larger than 0.052. The small-step v1 trainer differed from the v0 engine on only 7/64 prompts. The large-step comparison differed on 64/64. This is why the small-step greedy test has little power to detect a no-op sync. [Large-step log][mine-sem] · [Small-step log][mine-small]

### 6.2 Clean syncs (Exp 3) [measured]

All four clean cases in both implementations matched **51/51 expected engine digests**, loaded **74/74 target slices**, preserved the tie, and reported version 1. Cache hits were 0 on the first E pass and 64 on the repeat, with cached and uncached generation agreeing on 64/64 prompts. E reused the evaluation prompts from v0. F used fresh prompts.

| Case | Greedy E / F identical to FP32 trainer | Max abs(Δlogp) | Ref / mine e2e, ms |
| --- | --- | ---: | ---: |
| Large step, `nccl` | 44/64 / 51/64 | 0.0355 | 47.5 / 38.2 |
| Large step, `shm_pinned` | 44/64 / 51/64 | 0.0355 | 66.6 / 70.2 |
| Large step, `ipc` | 44/64 / 51/64 | 0.0355 | 72.2 / 68.0 |
| Small step, `nccl` | 55/64 / 49/64 | 0.0352 | 39.4 / 39.2 |

These are semantic case times. Section 5 uses the separate timing stage, with warmup and repeated syncs. [Reference semantic log][ref-sem] · [Learner semantic log][mine-sem]

### 6.3 Negative controls: the failed checks in both regimes [measured]

Ref and mine produced the same verdicts. Each run detected 5/5 planted faults at both step sizes.

| Control | Failed checks, 16 steps at 1e−3 | Failed checks, 1 step at 1e−5 | Greedy alone, large / small |
| --- | --- | --- | --- |
| `one_rank_shard` | digest (0/51 match), greedy E/F, logprob | digest only (16/51 match) | caught / missed |
| `qkv_order` | digest (43/51 match), greedy E/F, logprob | digest (43/51 match), greedy E/F, logprob | caught / caught |
| `transpose` | digest (43/51 match), greedy E/F, logprob | digest (43/51 match), greedy E/F, logprob | caught / caught |
| `missing_tie` | digest (50/51 match), tie, greedy E/F, logprob | digest (50/51 match), tie | caught / missed |
| `skip_cache_reset` | cache, greedy E, logprob | cache only | caught on E / missed |

With `skip_cache_reset`, 64 v0 cache entries survived in each regime. Cached and uncached E responses matched on 4/64 large-step prompts and 59/64 small-step prompts. Fresh F still passed in both. Small-step greedy checks missed three faults that left something at v0. Digest, tie and cache checks target different state. [Reference controls][ref-small] · [Learner large-step controls][mine-sem] · [Learner small-step controls][mine-small]

### 6.4 Log-prob gap at identical weights (clean `nccl`, 3,072 tokens) [measured]

Each path scored the same engine-generated tokens under the same textual prefixes. Ref and mine matched on the statistics below.

| Statistic | Large step | Small step |
| --- | --- | --- |
| FP32 trainer vs engine, signed mean / mean abs / p99 abs / max abs | +0.00009 / 0.00604 / 0.02505 / 0.03553 | −0.00005 / 0.00661 / 0.02611 / 0.03516 |
| BF16 autocast trainer vs engine, mean abs / max abs | 0.00321 / 0.05640 | 0.00342 / 0.05710 |
| Probability ratio range | 0.9651–1.0326 | 0.9667–1.0358 |
| Outside [0.8, 1.2] / outside [0.99, 1.01] | 0% / 19.8242% | 0% / 23.3724% |
| Argmax flips / maximum trainer margin at a flip | 23/3,072 / 0.0620 | 11/3,072 / 0.0522 |
| Positions with trainer margin below 0.25 | 361 | 296 |

A correct sync can still have a nonzero numerical gap. BF16 autocast lowered the average gap here and raised the maximum, so matching dtype alone leaves differences from kernels and cached decode. [Large-step log][mine-sem] · [Small-step log][mine-small]

### 6.5 Requests in flight (Exp 4, 8 requests, update after 13 tokens) [measured]

| Mode | Drain steps | Ref / mine pause, ms | Ref / mine update e2e, ms | Outcome in both runs |
| --- | ---: | ---: | ---: | --- |
| `wait` | 35 | 256.3 / 254.5 | 333.2 / 320.6 | All 48 tokens of every request used v1. |
| `abort` | 0 | 0.0 / 0.0 (rounded) | 48.4 / 73.8 | 8 × 13 = 104 tokens discarded. Retried requests ran entirely on v2. |
| `keep` | 0 | 0.0 / 0.0 (rounded) | 61.4 / 75.5 | 13 v1 tokens and 35 v2 tokens. All 8 continuations differed from a fresh v2 prefill because old in-flight K/V was retained. |

The relative times of `abort` and `keep` are individual observations. The token accounting and version behavior reproduced in both runs. [Reference summary][ref-summary] · [Learner summary][mine-summary]

## 7. Exp 5: placement and memory (size L) [measured]

These rounded allocator and driver readings matched between the November 30 runs. GPU 0 also held rank 0's sender buffer. In the `ipc_same` case the engine ran on GPU 0, so its 2,780 MiB driver allocation shared that card.

| Process and placement | PyTorch allocator, MiB | `nvidia-smi`, MiB |
| --- | --- | ---: |
| Colocated trainer rank 0, GPU 0 | params 2,189, grads 2,254, AdamW 4,380, fwd+bwd peak above params 5,807, reserved 12,570 | 8,422–8,906 depending on transport |
| Colocated trainer rank 1, GPU 1 | Same allocator readings as rank 0 | 16,572 |
| Engine on GPU 1, shared-memory transports | weights 2,189, KV 24, bucket 256, reserved 2,504 | 3,036 |
| Engine on GPU 1, NCCL | weights 2,189, KV 24, bucket 256, reserved 2,504 | 3,644 |
| Engine, cross-GPU IPC | weights 2,189, KV 24, receive bucket 0, reserved 2,248 | 2,780 on GPU 1 + 416 on GPU 0 |
| Engine, same-GPU IPC | weights 2,189, KV 24, receive bucket 0, reserved 2,248 | 2,780 on GPU 0 |
| Split trainer alone, GPU 0 | params 4,379, grads 4,442, AdamW 8,757, fwd+bwd peak above params 5,739, reserved 24,230 | 15,590 with NCCL at the logged driver sample |
| Split engine alone, GPU 1, NCCL | weights 2,189, KV 24, bucket 256, reserved 2,504 | 3,644 |

The colocated NCCL driver budget on GPU 1 was **16,572 + 3,644 = 20,216 MiB** [derived]. A half FP32 training copy and a full BF16 engine copy each need about 2,189 MiB. Compare the allocator and driver columns at their recorded sample points. The forward/backward peak above parameters can overlap gradients, so adding all allocator fields would double-count some bytes. [L timing and memory][mine-l] · [Split memory and timing][mine-split]

| Layout or mode | Ref / mine NCCL e2e, ms | Mine gather / broadcast / load, ms |
| --- | ---: | ---: |
| Colocated with lockstep | 152.3 / 149.4 | 90.8 / 10.0 / 14.5 |
| Colocated, `--lockstep none` | 161.2 / 159.3 | 84.6 / 19.4 / 25.6 |
| Split, one trainer rank | 72.6 / 72.3 | 20.0 / 8.9 / 14.5 |

Split IPC was 65.7 / 69.0 ms. The split configuration removes the second trainer rank, so the gather stage becomes local and the trainer must fit its full state on GPU 0. With lockstep disabled in `mine`, the broadcast and engine load took longer even though the gather timing fell. Contention with the next training collective is consistent with the design [not isolated]. [No-lockstep log][mine-free]

| L sleep probe | Ref sleep / wake, ms | Mine sleep / wake, ms |
| --- | ---: | ---: |
| Level 1, first | 3,254.3 / 755.3 | 3,249.3 / 760.8 |
| Level 1, second | 1,017.7 / 148.0 | 1,018.1 / 148.8 |
| Level 2 | 17.4 / 62.0 | 16.1 / 62.9 |

Both levels reduced engine allocation from about 2,503 MiB to 32 MiB. Level 1 keeps a CPU copy of weights for wake-up. Level 2 discards them and needs a fresh weight sync after wake-up. [Sleep lines in L timing][mine-l]

## 8. Block 3 map [understanding]

| Harness path | Source anchor | Connection |
| --- | --- | --- |
| `stream_gather()` | PyTorch `DTensor.full_tensor()`; verl `get_per_tensor_param` | The trainer gathers one tensor at a time. Day 16 casts on rank 0 before appending to a bucket. The ordinary verl FSDP2 generator yields at the gathered dtype. Its merged-LoRA helper explicitly casts to BF16. |
| `whole_cpu` | PyTorch `get_model_state_dict`, `_gather_state_dict`, `_iterate_state_dict` | DTensor replication precedes the `ranks_only` check. Only rank 0 keeps the CPU results under the measured options. |
| `load_weights()` | vLLM `orig_to_new_stacked`, `QKVParallelLinear.weight_loader`, `AutoWeightsLoader` | A name and slice marker select the fused destination. TP additionally selects the source rows for the worker. With tied embeddings, `AutoWeightsLoader` skips the head name as an alias of the embedding and fails if the embedding itself was not loaded, the same rule as Day 16's skip. |
| IPC transport | PyTorch `reduce_tensor`, `rebuild_cuda_tensor`, `ipc_collect`; verl `BucketedWeightSender` and `BucketedWeightReceiver` | A handle identifies the CUDA allocation and an offset locates a storage in it. Share one reusable buffer during the transfer, then exchange metadata and replies for each bucket. |
| NCCL transport | vLLM `NCCLWeightTransferEngine.receive_weights`, `packed_nccl_broadcast_producer`; verl `nccl_checkpoint_engine.send_weights` | A weight-update group connects the sender and rollout workers. Packed broadcasts amortize fixed transfer costs. vLLM supports multiple buffers in flight. |
| `apply_update()` | vLLM `pause_generation`, `start_weight_update`, `update_weights`, `finish_weight_update`, `set_weight_version`, `resume_generation`; verl `CheckpointEngineManager.update_weights` | Freeze generation across a multi-bucket update. vLLM can clear caches as part of pausing. The worker finishes loading and the engine separately sets its version label. |
| Version tags | vLLM engine core `_weight_version` and output attachment | Associate output spans with the version in use. Day 16 records per-token version tags, which expose a request with mixed versions. |
| `sleep` / `wake_up` | vLLM engine core `sleep` and `wake_up` | A sleep mode can free cache and offload or discard weights. Day 16 measured its own sleep probe. |

The pinned source walkthrough is in [GUIDE Block 3](GUIDE.md#block-3-read-the-source-1-h-stops-16-required-stop-7-optional) and the verified file and symbol list is in the [symbol log][mine-symbols]. OpenRLHF Stop 7 is optional.

## 9. Explanations [understanding]

1. **Q1 · Why `whole_cpu` costs seconds.** It materializes FP32 tensors, retains a full CPU dictionary, and copies the tied embedding twice. At 11.16 GB/s, the roughly 4.85 GB represented by the full dictionary would take about 0.44 s to copy [derived]. That bandwidth arithmetic leaves much of the measured 3.16 s unexplained. This run did not isolate dictionary construction, allocation, synchronization and copy overheads. For a BF16 GPU engine, stream and deduplicate the parameters, cast on the sender, and use a GPU transport. CPU offload fits a CPU checkpoint or inspection workload with a tight GPU memory budget. [Gather log][mine-gather] · [Bandwidth probe][mine-bench]
2. **Q2 · TP=2 row mapping.** For L, TP rank 1 reads Q rows [1024, 2048) and K rows [256, 512) of the trainer's respective full projections. It writes Q to local rows [0, 1024) and K to [1024, 1280). With only one K/V head, both TP workers need it. Rank 1 reads K source rows [0, 128) and writes its local rows [1024, 1152). [vLLM QKV loader](https://github.com/vllm-project/vllm/blob/4ba787ec/vllm/model_executor/layers/linear.py)
3. **Q3 · Per-tensor versus bucketed.** At about 52 μs per small NCCL broadcast, 146 calls suggest about 7.6 ms of small-call time [derived]. The entire M update grew by 194.2 ms with NCCL and 275.5 ms with IPC in `mine` [derived]. Per-tensor synchronization, loads, metadata, replies and, for IPC, handle operations are also on the full path. The crossover depends on how the number of transfers times their fixed cost compares with the workload's byte-movement and compute costs. [Per-tensor timing][mine-mpt]
4. **Q4 · Policy versions in a kept request.** Record token IDs, the executed weight version for each token or span, and the actual behavior log-prob at generation. A sequence-level label compresses away the switch. In the toy engine the later tokens read old K/V, so their conditions also include stale state. Recomputing the prefix under the new weights gives the resumed suffix a well-defined new-version computation. A trainer can use recorded behavior log-probs and enforce its own mixed-version or cache policy.
5. **Q5 · Colocated capacity and sleep.** One GPU's steady tensor budget is about 10 bytes per parameter [derived]. The two-rank FP32 trainer contributes 8 bytes per parameter per GPU (weights, grads, and two AdamW moments), and the BF16 engine adds 2. A 40,960 MiB device gives a 4.29B-parameter tensor-only ceiling. Holding the observed L residual driver usage fixed gives roughly 3.3B [derived], an extrapolation that depends on activations, cache size, and other allocations. AdamW's two moments are the largest individual weight-proportional term on the training rank. Level 1 is useful when the engine needs its old weights back. Level 2 suits a rollout replica about to receive new weights. Serving the existing model after level 2 requires reloading it first. [Memory and sleep data][mine-l]
6. **Q6 · Lag-zero ratio and correction.** The measured large-step ratio was 0.9651–1.0326, with 0% beyond [0.8, 1.2]. These greedy tokens are a numerical diagnostic. Recomputing `old_log_prob` with the trainer makes the PPO numerator and denominator agree before the first optimizer step when the trainer uses the same computation. Truncated importance sampling (TIS) addresses the separate fact that rollout drew from its own distribution. It reweights the loss by a capped ratio of trainer-old to rollout probabilities to limit the influence of extreme ratios. Recomputing the old log-probs defines the PPO reference policy. TIS adjusts for the sampling policy, and the two can be combined. [Pinned verl correction helper](https://github.com/verl-project/verl/blob/1876b06d/verl/trainer/ppo/rollout_corr_helper.py) · [Pinned verl config](https://github.com/verl-project/verl/blob/1876b06d/verl/trainer/config/algorithm.py)
7. **Q7 · Cheaper digest check.** As the trainer streams each full weight, compute a digest of the expected BF16 bytes under its canonical source name. The engine hashes the corresponding destination slice using an independent row map. Compare Q, K and V separately to detect swapped bytes even if the sender mislabels them. This also detects partial old shards and square transposes when each expected digest comes from the original untransposed parameter. Check the tied embedding and head's storage identity separately. Stale cache state needs its own version and cached-versus-uncached check.

**Source-stop takeaways.**

- **Stop 1.** Moving the `ranks_only` filter before the collective would leave rank 0 waiting for rank 1. To eliminate the full temporary on rank 1, use communication that collects to one destination.
- **Stop 2.** Materializing the ordinary verl generator with `list()` keeps every yielded full tensor live. The call count is unchanged. With Day 16's generator, such a list on rank 1 contains names and `None` because rank 1 already drops its full tensor before yielding.
- **Stop 3.** Distinct CUDA allocations require their own handles. Different offsets can identify storages within one allocation. A live IPC reference keeps the sender's storage alive after local `del`. The first peer open took 213.91 ms in `mine`; its subsequent 256 MiB open took 0.30 ms. [IPC benchmark][mine-bench]
- **Stop 4.** Day 16 explicitly skips the tied head, and the pinned vLLM Llama path does the same. `tie_weights` (`vocab_parallel_embedding.py:88`) makes `lm_head.weight` the same Parameter as `model.embed_tokens.weight`. `AutoWeightsLoader` records the head as a tied alias (`_get_tied_embedding_params` `utils.py:202`, stored at `:259`). `_filter_skipped` (`:480`) drops the head entry before loading, so the head bytes are never written and conflicting values cannot overwrite the embedding. `_check_skipped_aliases` (`:491`) raises `ValueError` if the embedding itself was not loaded. (Corrected after review: an earlier draft said both names could write the shared storage with the later write winning.) [Llama loader](https://github.com/vllm-project/vllm/blob/4ba787ec/vllm/model_executor/models/llama.py) · [Loader traversal](https://github.com/vllm-project/vllm/blob/4ba787ec/vllm/model_executor/models/utils.py)
- **Stop 5.** vLLM can clear caches while completing the pause. With `keep` and `clear_cache=True`, the completed tokens remain and K/V is recomputed after resume under the new weights: `_finish_pause` (`core.py:948`) calls `_reset_caches()`, whose `reset_prefix_cache(reset_running_requests=True)` preempts every running request, frees its blocks and sets `num_computed_tokens = 0` (`vllm/v1/core/sched/scheduler.py:3194`, `:1822`). With `clear_cache=False` a kept request would continue on K/V computed by the old weights. An old-weight request allowed to run between cache reset and weight update could populate the cache again. [Pinned engine core](https://github.com/vllm-project/vllm/blob/4ba787ec/vllm/v1/engine/core.py)
- **Stop 6.** After packing the shared bucket, the sender waits for its GPU writes, sends metadata over ZeroMQ and blocks on the reply. The receiver loads the tensors and synchronizes its GPU reads before replying. In Day 16, the equivalent wait is `EngineClient.call()` inside `Sender.send_bucket()`. `stream_gather()` is suspended at `yield` until the caller finishes handling the current bucket. [Pinned verl transport](https://github.com/verl-project/verl/blob/1876b06d/verl/workers/rollout/vllm_rollout/bucketed_weight_transfer.py)
- **Stop 7.** Optional OpenRLHF comparison. The checked source pins and file locations are in the [symbol log][mine-symbols].

## 10. Optional stages and measurement limits

### 10.1 Optional stages (full mode)

The November 30 pair used `--core`. The November 28 full-mode pre-test has the 16/64/1024 MiB bucket sweep and the extra main semantic run with `keep`. The required in-flight experiment exercised all three modes in both November 30 runs. [Full-mode pre-test](GUIDE.md#a4-optional-stages-full-mode-pre-test)

### 10.2 Limits [not isolated]

- The November 30 runs were sequential on one host. Timing differences do not establish a speed advantage for either implementation. The November 28 host also had NV12, with both GPUs on the same NUMA node. Host copies and small transfer timings can vary across otherwise successful runs.
- Timings are deliberately synchronized and serial. These runs did not measure gain from overlapping packing, gathering and sending.
- The toy engine's results cover a single inference process and greedy generation. Block 3's vLLM and verl paths were read from source.
- The approximately 65 MiB difference between gradient and parameter allocations, the driver-versus-reserved gap, and the causes of lockstep timing differences were not individually measured.
- The end-of-run logs establish idle GPUs and no remaining compute processes. Vast instance stop status requires a provider-side record.

[ref-session]: ../outputs/day16_downloads/day16_20261130T122642Z_ref/session_day16_20261130T122642Z_ref/
[mine-session]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/
[ref-terminal]: ../outputs/day16_downloads/day16_20261130T122642Z_ref/day16_20261130T122642Z_ref.terminal.log
[mine-terminal]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/day16_20261130T122642Z_mine.terminal.log
[queue]: ../outputs/day16_downloads/day16_20261130T122642Z_queue.log
[ref-gather]: ../outputs/day16_downloads/day16_20261130T122642Z_ref/session_day16_20261130T122642Z_ref/gather.log
[ref-check]: ../outputs/day16_downloads/day16_20261130T122642Z_ref/session_day16_20261130T122642Z_ref/check_layout.log
[ref-bench]: ../outputs/day16_downloads/day16_20261130T122642Z_ref/session_day16_20261130T122642Z_ref/bench.log
[ref-l]: ../outputs/day16_downloads/day16_20261130T122642Z_ref/session_day16_20261130T122642Z_ref/timing_L.log
[ref-sem]: ../outputs/day16_downloads/day16_20261130T122642Z_ref/session_day16_20261130T122642Z_ref/semantic.log
[ref-small]: ../outputs/day16_downloads/day16_20261130T122642Z_ref/session_day16_20261130T122642Z_ref/semantic_small.log
[ref-summary]: ../outputs/day16_downloads/day16_20261130T122642Z_ref/session_day16_20261130T122642Z_ref/summary.md
[mine-gather]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/gather.log
[mine-check]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/check_layout.log
[mine-bench]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/bench.log
[mine-l]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/timing_L.log
[mine-sem]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/semantic.log
[mine-small]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/semantic_small.log
[mine-summary]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/summary.md
[mine-env]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/environment.log
[mine-disk]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/disk_after.txt
[mine-symbols]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/symbols.log
[mine-gpu]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/gpu_after.txt
[mine-ps]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/gpu_processes_after.txt
[mine-mpt]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/timing_M_pt.log
[mine-split]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/timing_L_split.log
[mine-free]: ../outputs/day16_downloads/day16_20261130T122642Z_mine/session_day16_20261130T122642Z_mine/timing_L_free.log
