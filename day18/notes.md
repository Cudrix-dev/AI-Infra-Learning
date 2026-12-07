# Day 18 lab notes — token-level PPO in verl

**Outcome, 7 December 2026.** The reference and learner implementations completed all 12 required core stages on one A100. On the CPU parity fixture, the worst relative loss or gradient difference over four reductions was zero. Inside verl, the learner implementation reproduced the policy-loss scalar on all six observed calls. These tests answer different questions: one compares gradients on a controlled batch, the other checks the framework inputs and loss in a real training step. [CPU checks](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/todos.log) · [Learner trace](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/read_trace.log)

Numbers below are **measured** in the December 7 archives unless marked **derived** or **pre-test**. “Mine” means `my_ppo.py`; “Ref” means `ppo_ref.py`. In the verl stage both runs train with verl's own loss. The hook recomputes the selected implementation on the same tensors. [Guide](GUIDE.md) · [Reference summary](../outputs/day18_downloads/day18_det_20261207T140616Z_ref/session_day18_det_20261207T140616Z_ref/summary.md) · [Learner summary](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/summary.md)

## 1. Predictions and outcomes

This is a retrospective record of the reasoning discussed during the lab. The archive does not establish that every prediction was written before the answers were opened.

| Guide item | Reasoning | Outcome or correction |
| --- | --- | --- |
| P1 · batch layout | Left-pad the prompt and right-pad the response to keep the last prompt token in column P−1. | At P=3 and R=5, widening to P=5 and R=8 preserved real-token positions and all 10 trainable tokens. |
| P2 · actions | Keep sampled EOS and, by default, sampled tokens before truncation. Tool output supplies context. | Masking an overlong response zeroed its whole training row. A zero reward alone leaves the mask intact. |
| P3 · scoring | Score response j from logits at P+j−1, using the rollout temperature and FP32 log-softmax. | The per-token hand check matched exactly. Padded versus individual scoring differed by at most 3.51e-7. A BF16-only log-softmax error was not isolated. |
| P4 · reductions | Decide whether the averaging unit is a token or a response before choosing the denominator. | On the hand fixture the four losses were 2.5, 5, 3 and 0.625 in the order shown in §4. |
| P5 · padding | Extra padding should leave the objective unchanged. | CPU gradients agreed within 1.4e-16 relative difference. GPU gradients differed by 2.0e-5 on this batch. |
| P6 · splitting | Dividing each local sum by the global count reproduces the whole-batch gradient after DP averaging. | Equal row counts still gave a 5.91% gradient difference for locally normalized token-mean. |
| P7 · GRPO | A tied group has zero relative signal. A singleton needs an explicit convention. | The mixed binary group produced ±0.8660. The singleton score of 1 produced approximately 1. |
| P8 · clipping | The sign of the advantage determines whether a ratio beyond a bound enters the plateau. | Two of five tokens triggered ordinary clip and one triggered dual clip. |
| P9 · KL | k1 can be negative on one token. Adding a zero-expectation term preserves the unclamped k3 expectation under on-policy sampling. | k1 and k3 sample means were close to the exact KL. Their sample standard deviations were 0.540 and 0.128. |
| P10 · behavior policy | With this temperature-only sampler, processed log-probs describe the behavior policy. | The processed median scoring discrepancy increased 173-fold when the trainer used T=1. |
| P11 · two ratios | Freeze old log-probs before training the batch. With identical scoring, r starts at 1 and w can already vary. | The first ratio deviation was 0. After one AdamW step it reached 0.7613 on mini-batch 2, with w unchanged. |
| P12 · importance sampling | Capping large weights reduces their influence and changes the expectation. | Plain IS targeted 1.1500; truncation at 1.5 targeted 0.7250. |
| P13 · step order | Generation is sequential within a response. Rescoring can process known tokens in parallel. | Generation took about 2.07 s on each of the two warm steps, the longest named phase. |
| P14 · batch sizes | Eight prompts × four responses give 32 rows, consumed in two optimizer steps per epoch. | Dynamic batching fit each 16-row mini-batch into one loss call. |
| P15 · parity | Compare losses on identical tensors and exercise clipping separately with a hand fixture. | All six live policy-loss differences were zero. |
| P16 · logits memory | Peak memory depends on whether the vocabulary-sized intermediate is materialized. | Full versus per-row scoring added 1.74 versus 0.43 GiB. |
| P17 · rewards | Score extraction and generation length can both change measured success. | The core runs used flexible extraction at 512 tokens; a controlled strict-versus-flexible comparison is unavailable. |

## 2. Run record and archive verification

| December 7 run | Initial reference | Reference rerun | Learner rerun |
| --- | --- | --- | --- |
| Run ID | `day18_20261207T135002Z_ref` | `day18_det_20261207T140616Z_ref` | `day18_det_20261207T140616Z_mine` |
| Impl / mode | ref / core | ref / core | mine / core |
| UTC interval | 13:56:04–13:59:50 (3 m 46 s) | 14:06:49–14:12:28 (5 m 39 s) | 14:12:28–14:17:33 (5 m 05 s) |
| Exit and last verdict | 1 at ratio experiment | 0, CORE_SUCCESS | 0, CORE_SUCCESS |
| CPU checks / detected controls | 24/24, 8/8 | 24/24, 8/8 | 25/25 including parity, 8/8 |
| GPU ratio checks / trace checks | 7/8, trace never started | 8/8, 6/6 | 8/8, 6/6 |
| Paired raw/processed responses | 9/32 | 32/32 | 32/32 |
| Verified archive SHA-256 prefix / manifest files | 64fb26ea81e8 / 48 | fc49c74289a9 / 82 | ab0296d66a5e / 82 |

The first attempt needed 24 matching rows and had nine. The reruns used `VLLM_ENABLE_V1_MULTIPROCESSING=0` only for the standalone vLLM 0.33.0 rollout processes. Seeds, temperature and the 75% acceptance threshold stayed fixed. Comparing the two rerun exports row by row also gave identical prompt IDs, response IDs and reported log-probs across implementations for all 32 rows in each mode. The subsequent verl runs generated their own training batches. [Initial failure](../outputs/day18_downloads/day18_20261207T135002Z_ref/session_day18_20261207T135002Z_ref/ratio_exp.log) · [Scoped launcher](../outputs/day18_downloads/day18_det_20261207T140616Z_terminal/rollout-python) · [Driver exits](../outputs/day18_downloads/day18_det_20261207T140616Z_terminal/driver.log)

Hardware and software: one A100-SXM4-80GB, driver 595.91.07, EPYC 7763, 128 visible CPUs before job pinning, 15.36 CPUs of cgroup quota and pids.max 3840. Python 3.12.16, torch 2.14.0+cu130, transformers 5.20.2; verl 0.10.0.dev with vLLM 0.34.0 in the training environment. Each successful archive and its 82 manifest entries were rehashed locally. The archived learner source matches the workspace copy byte for byte. Instance shutdown requires separate confirmation. [Environment](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/environment.log) · [Ref checksum](../outputs/day18_downloads/day18_det_20261207T140616Z_ref/day18_day18_det_20261207T140616Z_ref.tar.gz.sha256) · [Mine checksum](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/day18_day18_det_20261207T140616Z_mine.tar.gz.sha256)

| Stage, seconds | Ref | Mine |
| --- | ---: | ---: |
| CPU checks plus controls | 19 | 21 |
| Source and environment checks | 17 | 19 |
| Processed / raw rollout | 25 / 25 | 35 / 28 |
| Ratio experiment | 19 | 19 |
| Traced verl stage | 207 | 158 |

Timings come from sequential runs. Cache state, startup costs and sampled training responses were not controlled between them. [Ref stage timings](../outputs/day18_downloads/day18_det_20261207T140616Z_ref/session_day18_det_20261207T140616Z_ref/stage_times.txt) · [Mine stage timings](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/stage_times.txt)

## 3. Batch layout and masks

For the tool example, `input_ids = [0,0,1 | 11,60,61,12,2]`, `attention_mask = [0,0,1 | 1,1,1,1,1]`, `position_ids = [0,0,0 | 1,2,3,4,5]`, and `response_mask = [1,0,0,1,1]`. Scoring token 12 uses the logits after token 61. Removing the tool text from attention would change that conditional probability. Masking its own loss preserves the context and excludes the tool's actions. The off-by-one mask control failed six expected checks; missing shift and missing temperature each failed three. [Learner batch checks](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/todos.log) · [Control verdicts](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/controls.json)

## 4. Aggregation, padding and splitting

The table combines two fixtures. The weights come from one three-token and one one-token response. The split columns give relative gradient errors for a 12-row batch using local denominators. The final column measures the change from choosing a different full-batch objective. [Learner checks](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/todos.log)

| Reduction | Token weight in long / short row | Uneven 5/1/6 | Equal 3×4 | Simulated DP 2×2 | Objective vs token-mean |
| --- | --- | ---: | ---: | ---: | ---: |
| token-mean | 1/4, 1/4 | 0.479 | 0.0591 | 0.0591 | 0 |
| seq-mean-token-sum | 1/2, 1/2 | 0.684 | 3.09e-16 | 3.07e-16 | 0.879 |
| seq-mean-token-mean | 1/6, 1/2 | 0.651 | 3.14e-16 | 3.14e-16 | 0.417 |
| seq-mean-token-sum-norm, H=8 | 1/16, 1/16 | 0.684 | 3.09e-16 | 3.07e-16 | 0.742 |

A token mean needs the global count of trainable tokens. Sequence reductions need the number of rows containing at least one trainable token. The fixed horizon stays independent of tensor width. With these denominators, the worst gradient difference was 3.0e-16 for uneven micro-batches and 3.1e-16 for simulated DP. Local losses include the DP size because the final gradient synchronization averages ranks.

Extra padding on CPU gave relative loss and gradient differences up to 5.6e-16 and 1.4e-16. On the FP32 GPU, widening [16,493] to [16,587] gave 8.1e-7 and 2.0e-5. The padding-dependent denominator control failed six expected checks. [GPU padding measurement](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/ratio_exp.log)

## 5. GRPO, clipped loss and KL

| Learner check | Result |
| --- | --- |
| GRPO rewards [1,0,0,1] | ±0.8660 with sample standard deviation, ±0.5 without it; tied group 0, singleton reward 1 gives 1/(1+epsilon) |
| Five-token policy loss | 0.3400; 0.5240 with clip-higher and dual clip disabled; ordinary and dual clip fractions 0.40 and 0.20 |
| Gradient with respect to log-prob | [0, 0, 0.22, −0.4, 0]; detached IS weights gave loss 0.3000 |
| Exact KL and sample means | exact 0.1533; k1 0.1535, k2 0.1574, k3 0.1536 |
| KL spread | sample standard deviation k1 0.540, k3 0.128 |

For k3, set x = log π_ref − log πθ and compute exp(x) − x − 1. Reversing x can still yield a positive number. With probabilities 0.5 and 0.25 the correct k3 is 0.1931, which makes a sign check possible. Unbiasedness of the unclamped on-policy value does not specify the gradient obtained when differentiating through fixed sampled tokens. [KL and loss fixtures](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/todos.log)

In the learner's three verl steps, 4, 6 and 5 of eight GRPO groups had equal rewards. Only 16, 8 and 12 of 32 rows had nonzero policy advantages. A tied group can still contribute to the loss normalizer and to a separate KL term. Step-level policy clip fractions were 5.7132e-4, 7.3519e-5 and 4.3111e-4. KL losses were 1.7324e-4, 3.8819e-4 and 3.5471e-4. [Learner trace](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/read_trace.log)

## 6. Rollout correction and the PPO ratio

Both offline reruns used 8,565 sampled tokens. The median absolute log-prob differences on the learner run were:

| Trainer temperature | Processed rollout log-prob | Raw rollout log-prob |
| --- | ---: | ---: |
| 0.7, the sampling temperature | 3.456e-5 | 6.089e-3 |
| 1.0 | 5.989e-3 | 2.876e-4 |

| Learner measurement | Processed μ | Raw substituted for μ |
| --- | ---: | ---: |
| Mean w | 1.0000 | 1.0319 |
| Minimum / maximum w | 0.4693 / 1.4164 | 0.0448 / 1.9617 |
| Mean absolute log w | 0.01014 | 0.06920 |
| TIS hits at cap 2 | 0 | 0 |
| MIS hits outside [0.5,2], derived counts | 1/8,565 | 96/8,565 |

The raw-mode substitution increased mean absolute log w by about 6.8×. Every MIS hit was on the lower side since both maxima stayed below 2. Monitoring the TIS hit rate alone would miss this error. [Full-precision GPU results](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/ratio_exp.json)

The PPO ratio r = πθ/πold starts at 1 on every trained token when old and current use identical scoring. The detached rollout correction w = πold/μ can already vary. Substituting μ for old produced a maximum initial ratio deviation of 0.5307 and clip fraction 0.0010. Changing only old-scoring micro-batches from four to eight rows changed 3,393 log-probs bitwise, with maximum ratio deviation 7.010e-5. After one AdamW update the second mini-batch reached r in [0.6864,1.7613] and the first mini-batch revisited reached max abs(r−1) 6.439. The stored w stayed fixed. [Ratio log](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/ratio_exp.log)

On the known-distribution fixture, plain IS estimated 1.1399 (SD 0.313) for a target of 1.1500. TIS at 1.5 estimated 0.7189 (SD 0.188) for its capped target of 0.7250. Clipping reduced dispersion and discarded part of the rare events' contribution. [CPU fixture](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/todos.log)

## 7. A traced verl update

| Run / step | Generate | Old log-prob | Reference | Advantage | Update actor | Sync weights | Step total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ref 1 | 6.092 | 20.910 | 4.865 | 0.112 | 7.965 | 0.333 | 48.862 |
| Ref 2 | 2.073 | 0.828 | 0.643 | 0.078 | 1.480 | 0.331 | 5.453 |
| Ref 3 | 2.070 | 0.709 | 1.025 | 0.127 | 1.331 | 0.331 | 5.612 |
| Mine 1 | 6.080 | 2.425 | 4.961 | 0.061 | 1.601 | 0.643 | 24.445 |
| Mine 2 | 2.075 | 0.860 | 0.648 | 0.110 | 1.463 | 0.329 | 5.504 |
| Mine 3 | 2.073 | 0.692 | 0.978 | 0.116 | 1.331 | 0.337 | 5.546 |

Reward scoring is included in generation; the trace has no separate reward timer. Warm step times overlapped, while the largest first-step difference was old-policy rescoring. A single run in each order cannot attribute the timing difference to the implementation. [Ref trace](../outputs/day18_downloads/day18_det_20261207T140616Z_ref/session_day18_det_20261207T140616Z_ref/read_trace.log) · [Mine trace](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/read_trace.log)

Each step used 32 responses, two 16-row mini-batches and one loss call per mini-batch. Dynamic batching had a 16,384-token budget. The first learner call had 3,390 trained tokens, global batch size 16 and DP size 1. Calls 1, 3 and 5 had exactly zero ratio deviation and zero bitwise mismatches. Calls 2, 4 and 6 reached max abs(r−1) of 0.5057, 0.4594 and 0.4529, with 5,049, 6,637 and 5,616 changed tokens. Actor peak allocation was 9.22–9.89 GB as reported.

Across six calls, the largest absolute policy-loss difference was 0. Across three GRPO calls, the largest advantage difference was 1.98e-8. The largest discrepancy in the TIS weights was 1.2e-7. The trace reader uses a generic reference label; the six raw learner policy records carry `impl=my_ppo`. Three-step scores describe the sampled batches. They give no controlled comparison of learning quality. [Trace records](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/verl/trace) · [Trace checks](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/read_trace.log)

## 8. Block 3 source map and stop answers

Paths and lines use the archived pins. Source checks compared 18 installed files, with zero pin mismatches or file differences. [Symbol map](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/symbols.log)

| Stop | Source and implication |
| --- | --- |
| 1 · layout | `agent_loop.py:877,884,900` left-pads prompts, right-pads responses and intersects the trained-turn mask with valid response positions. Packed attention must preserve each sequence boundary. |
| 2 · targets | `transformer_impl.py:1131,1173` uses rollout temperature and rolls packed IDs by −1. Discard the target that crosses each sequence boundary, including the final wrap. EOS remains a valid target at the previous position. |
| 3 · normalization | `transformer_impl.py:691–692` all-reduces trained token counts. `core_algos.py:1175` scales each local sum by DP size / global count. The gradient average restores the whole-batch mean. An empty rank contributes zero when the global count is positive. |
| 4 · policy loss | `losses.py:57` dispatches via `core_algos.py:70` to `compute_policy_loss_vanilla` at line 1286. Line 1369 multiplies the clipped loss by w. Moving w inside the clip could clip the first update even at r=1. |
| 5 · behavior policy | `trainer_base.py:1818,1924` caches old scores and computes w. In vLLM 0.33.0 V2, `gpu/sample/sampler.py:299` skips top-k/top-p for returned processed scores. With top-p filtering, retained probabilities need renormalization and excluded tokens have zero sampling support. |
| 6 · KL | `core_algos.py:2245,2251` implements low-variance KL using reference minus current log-prob. `losses.py:181` adds the aggregated penalty. Old and current can agree while current and reference differ. |
| 7 · GRPO | `trainer_utils.py:191` calls `core_algos.compute_grpo_outcome_advantage` by module attribute. Group statistics appear at lines 317–326. The scalar reward sits on the last real response token. Moving it preserves GRPO's summed score, but changes which earlier actions receive GAE credit. |
| 8 · controller | `trainer_base.py:630` orders generation, old scores, reference scores, advantages and actor update. The driver schedules work and coordinates advantages; workers execute model forwards and updates. TransferQueue handles identify stored fields. Weight synchronization prepares the next rollout. |
| 9 · threads, optional | `main_ppo.py:124` derives the OpenMP setting through the CPU affinity count at `constants_ppo.py:90`. Ten 128-thread pools imply 1,280 threads before other processes. Affinity pinning limits pool sizing; CPU quota governs execution time and the PID controller governs task slots. |

## 9. Guide questions

1. **Length limits.** Keeping a truncated response trains its sampled prefix. Whole-row masking drops it from both policy terms and the denominator. A length penalty explicitly shifts its reward relative to peers. Under token-mean, masking raises the weight of surviving tokens.
2. **Two mini-batches.** Step 1 of the learner trace used 3,390 and 5,251 valid tokens. Their token-mean coefficients were 1/3,390 and 1/5,251. A shared denominator would reduce the scale of both per-step gradients and change their relative weight. Reproducing a single whole-batch update would also require accumulating before stepping.
3. **Baselines.** For group size four, leave-one-out centering gives 4/3 times the GRPO numerator. Tied rewards give zero under both within-group baselines. Batch-normalized returns can still differ from the whole-batch mean; GAE depends on the value estimates and reward timing. Filtering tied groups can improve signal density at the cost of extra rollouts and a changed training sample.
4. **Entropy.** With logits z, entropy is logsumexp(z) − Σ softmax(z)·z. It needs the whole vocabulary distribution. A large bonus can reward diffuse probabilities over many implausible tokens; this run used entropy coefficient zero.
5. **KL placement.** GRPO collapses token rewards to one response score. Equal total KL penalties at different positions yield the same score. Adding KL to the differentiable loss retains a direct gradient from the affected positions even when the group advantage is zero.
6. **Bypass.** Using rollout scores as old scores saves an actor rescoring pass. PPO then clips πθ/μ, which includes engine–trainer mismatch. This is a trade when that mismatch is measured to be small enough for the chosen clip range.
7. **Colocation.** Sleeping the rollout engine releases GPU allocations for rollout weights and KV cache so training can reuse memory. Resuming and synchronizing actor weights cost about 0.33 s on both warm learner steps. Separate devices can overlap rollout and training when the saved idle time justifies extra GPU memory, transfer cost and possible policy lag.

## 10. Optional evidence and limits

The core GPU experiment measured FP32 logits of shape [4,539,151936] at 1.22 GiB. Full log-softmax added 1.74 GiB peak allocation; the per-row gather/logsumexp path added 0.43 GiB with maximum score difference 2.0e-6. Learner flexible GSM8K scores were 0.5625, 0.15625 and 0.25; the fractions reaching the 512-token limit were 1/32, 4/32 and 1/32. [Memory measurement](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/ratio_exp.log) · [Scores and lengths](../outputs/day18_downloads/day18_det_20261207T140616Z_mine/session_day18_det_20261207T140616Z_mine/read_trace.log)

Both December 7 reruns used `--core`. Optional bypass and Dr. GRPO training measurements belong to the December 5 **pre-test**. Strict scoring at 256 tokens and flexible scoring at 512 changed two variables together, so their separate reward effects remain unresolved. [Historical full-run summary](../outputs/day18_downloads/a100_ref_full/session_a100_ref_full/summary.md)
