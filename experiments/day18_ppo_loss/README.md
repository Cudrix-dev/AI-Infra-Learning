# Day 18: verl + LLM RL semantics (experiments)

Everything here runs on the GPU server, including the CPU-only checks. Windows is for editing, building the upload tar and keeping downloaded results. The guide is [day18/GUIDE.md](../../day18/GUIDE.md); the notes template is [day18/notes.md](../../day18/notes.md).

Two Pythons on the server:

- `/workspace/venv-verl/bin/python` (`$XPY` in the runner): verl v0.10.0 + vLLM 0.34.0, torch 2.14.0, transformers 5.20.2. The CPU checks, the verl run, the trace reader, summaries and figures. Made once by `setup_verl.sh`.
- `/workspace/venv-vllm/bin/python` (`$VPY`): Day 17's vLLM 0.33.0 venv, unchanged. The seeded rollout (`rollout_bench.py`) and the importance-sampling experiment (`ratio_exp.py`).

Why two vLLM versions: verl v0.10.0 needs vLLM 0.34.0 (`start_reload`), and verl v0.9.1 fails on vLLM 0.33.0 with Qwen2.5's tied head (GUIDE Appendix B). The behavior log-prob experiment stays on the 0.33.0 engine whose source Block 3 reads.

## Files

| File | Python | What it is |
| --- | --- | --- |
| `ppo_common.py` | verl | Not an exercise. `load_impl` (ref / mine / a control), a tiny float64 Qwen2 on the CPU (SDPA), synthetic rollouts with every masking case, the `Checker` |
| `my_ppo.py` | verl / vllm | **You write**: TODO 1 `build_batch`, 2 `response_logprobs`, 3 `agg_loss`, 4 `ppo_policy_loss`, 5 `kl_estimate`, 6 `rollout_correction`, 7 `grpo_advantage`, 8 `minibatch_gradient`. Day 19 imports these names |
| `ppo_ref.py` | verl / vllm | The reference for the eight TODOs, with the verl function each one mirrors |
| `ppo_controls.py` | verl | 8 planted bugs and the exact set of checks each must fail; replacements are routed through the whole pipeline |
| `check_ppo.py` | verl | 24 CPU checks in 9 groups (`batch`, `logprob`, `agg`, `loss`, `kl`, `grpo`, `is`, `padding`, `split`) + `parity` for mine; `--controls all`; exit 3 while TODOs remain |
| `prep_prompts.py` | verl | The first N GSM8K test prompts from verl's parquet to `prompts.json` (venv-vllm has no pyarrow) |
| `rollout_bench.py` | vllm | vLLM 0.33.0, T = 0.7, `top_p` 1, `top_k` off, no penalties, a seed per request; `--mode processed|raw` writes token ids and the behavior log-prob mu per token |
| `ratio_exp.py` | vllm | HF Qwen2.5-0.5B FP32 trainer: pi_old once per batch, w = pi_old / mu (TIS / MIS), r = pi_theta / pi_old before and after one AdamW step, the mu-as-old and raw-mu controls, GPU padding parity, logits memory |
| `verl_step.sh` | verl | One real verl GRPO run (1 GPU, hybrid engine, Qwen2.5-0.5B-Instruct, GSM8K), pinned to 16 CPUs, traced |
| `reward_flexible.py` | verl | verl's GSM8K scorer in `flexible` mode (the default `strict` mode gave all-zero rewards) |
| `hook/sitecustomize.py`, `hook/verl_trace.py` | verl | Observe-only patches loaded into every Ray worker: verl's policy loss and GRPO advantage recomputed with `ppo_ref` (or `my_ppo`), r and w per loss call, the actor's TensorDict keys |
| `read_verl_trace.py` | verl | Phase table, step metrics, per-call r / w table, 6 checks (`--bypass` for a bypass-mode run) |
| `summarize.py` | verl | `summary.md` of one session |
| `../../day18/assets/make_figures.py` | verl | Three SVG figures from one session |
| `find_symbols.py` | verl | Block 3 file:line in the pinned verl and vLLM sources; code lines only; compares with the installed copies |
| `setup_verl.sh` | — | One-time: venv-verl, the pinned verl clone, GSM8K, the model; `--check` installs nothing |
| `run_server_once.sh` | — | Every stage, `--quick | --core | --full`, `--impl ref|mine`; archive + `.sha256` + per-file manifest |
| `download_results.ps1` | Windows | Download, check the archive hash, extract, check every manifest entry |

## Checks while you code (server, project root)

```bash
XPY=/workspace/venv-verl/bin/python
D=experiments/day18_ppo_loss
$XPY $D/check_ppo.py --impl mine --tests batch,logprob   # Stage 1: TODO 1-2
$XPY $D/check_ppo.py --impl mine --tests agg,loss        # Stage 2: TODO 3-4
$XPY $D/check_ppo.py --impl mine --tests kl,grpo         # Stage 3: TODO 5, 7
$XPY $D/check_ppo.py --impl mine --tests is              # Stage 4: TODO 6
$XPY $D/check_ppo.py --impl mine --tests padding,split   # Stage 5: TODO 8
$XPY $D/check_ppo.py --impl mine                         # everything + parity with the reference
$XPY $D/check_ppo.py --controls all                      # Stage 6: the planted bugs (reference-based)
```

## The run

```bash
bash experiments/day18_ppo_loss/setup_verl.sh --check
bash experiments/day18_ppo_loss/run_server_once.sh day18_$(date -u +%Y%m%dT%H%M%SZ)_mine --impl mine --core
```

`--core` takes about 5 minutes on the pre-test host, `--full` about 10 (GUIDE Appendix A). Then, on Windows:

```powershell
experiments/day18_ppo_loss/download_results.ps1 -Remote root@HOST -Port PORT -RunId RUN_ID
```

Stop the instance (stop, never destroy) after the download is verified.
