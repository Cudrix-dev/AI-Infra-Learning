# Day 17: vLLM as the rollout backend (experiments)

Everything here runs on the GPU server. Windows is for editing, building the upload tar and keeping downloaded results. The guide is [day17/GUIDE.md](../../day17/GUIDE.md); the notes template is [day17/notes.md](../../day17/notes.md).

Two Pythons on the server:

- `python` = the project `.venv` (a symlink to `/venv/main`, torch 2.14.1): the CPU simulator, its checks, the analysis scripts.
- `/workspace/venv-vllm/bin/python` (`$VPY` in the runner): vLLM 0.33.0 with its own torch 2.14.0. Every GPU stage. Made once by `setup_vllm.sh`.

## Files

| File | Python | What it is |
| --- | --- | --- |
| `sched_common.py` | project | The simulator's data model and loop: `Request`, `StepPlan`, `SchedConfig`, `BlockPoolBase`, `StepCost`, `commit_blocks`, `apply_step`, `run_engine`. Not an exercise: read its docstrings first |
| `my_sched.py` | project | **You write**: TODO 1 `MyBlockPool` (hash chain, lookup, allocate, free), TODO 2 `schedule_step`, TODO 3 `request_metrics` + `percentile` |
| `sched_ref.py` | project | The reference for the three TODOs, with the vLLM file each piece mirrors |
| `sched_controls.py` | project | 8 planted bugs and the checks that must catch them |
| `check_sched.py` | project | 16 hand-worked checks in 4 groups (`pool`, `step`, `metrics`, `sim`) + `--controls all`; exit 3 while TODOs remain |
| `sim.py` | project | The vLLM experiments replayed in the simulator; `--cost default` or a `calib.json`; `--measured <session>` prints the gap table |
| `vllm_common.py` | vLLM | Engine construction (`AsyncLLM`), per-token client timestamps, closed / open / coordinated-omission loops, CPU meter, Prometheus counters |
| `serve_bench.py` | vLLM | Exp 1–4: prefill probe, closed loop C = 1 … 256, open loop, coordinated omission, CPU with detokenization off and `logprobs=1` |
| `graph_bench.py` | vLLM | Exp 5: pure-decode step time per batch size; `--mode default / eager / piecewise / full_decode_only` |
| `chunk_bench.py` | vLLM | Exp 6: 32 decoders + one 7,000-token prompt; `--chunked on|off --budget N` |
| `kv_bench.py` | vLLM | Exp 7: KV pool size vs `gpu_memory_utilization`, preemption in a 1,024-block pool, greedy identity |
| `rl_bench.py` | vLLM | Exp 8 `--exp prefix_n` (n = 8 samples, prefix caching on / off); Exp 9 `--exp tail+waves` (256 rollouts, length tail, static vs continuous) |
| `logprob_bench.py` | vLLM | Exp 10: log-probs vs batch composition, `--mode default|bi` (the latter needs `VLLM_BATCH_INVARIANT=1`); HF trainer FP32 / BF16 ratio |
| `spec_bench.py` | vLLM | Exp 11: `--method none|draft|ngram --k K`, copy and chat prompts, acceptance and tokens per step |
| `calibrate.py` | project | Exp 12: fits `calib.json` from `graph_default.json` + the prefill probe in `serve.json` |
| `roofline.py` | vLLM | Exp 13: HBM copy, BF16 GEMM, weight-streaming GEMM sweep; decode and prefill bounds |
| `tp_predict.py` | project | Exp 14 [derived]: TP=2 vs two replicas from the single-GPU step costs |
| `summarize.py` | project | `summary.md` of one session |
| `find_symbols.py` | project | Block 3 file:line in the pinned vLLM source; code lines only; compares with the installed wheel |
| `setup_vllm.sh` | — | One-time: the vLLM venv, the pinned source, the two models; `--check` installs nothing |
| `run_server_once.sh` | — | Every stage, `--quick | --core | --full`, `--impl ref|mine`; archive + `.sha256` + per-file manifest |
| `download_results.ps1` | Windows | Download, check the archive hash, extract, check every manifest entry |

## Checks while you code (server, project root, venv active)

```bash
python experiments/day17_vllm_rollout/check_sched.py --impl mine --tests pool      # TODO 1
python experiments/day17_vllm_rollout/check_sched.py --impl mine --tests step      # TODO 1 + 2
python experiments/day17_vllm_rollout/check_sched.py --impl mine --tests metrics   # TODO 3
python experiments/day17_vllm_rollout/check_sched.py --impl mine                   # all + parity with the reference
python experiments/day17_vllm_rollout/sim.py --impl mine --exp all --cost default  # the simulator on your code
```

## The run

```bash
bash experiments/day17_vllm_rollout/setup_vllm.sh --check || bash experiments/day17_vllm_rollout/setup_vllm.sh
RID=day17_$(date -u +%Y%m%dT%H%M%SZ)_mine
(nohup bash experiments/day17_vllm_rollout/run_server_once.sh "$RID" --impl mine --core > /workspace/$RID.log 2>&1 < /dev/null &)
grep "^\[20\|PASSED\|FAILED\|Run exit" /workspace/$RID.log      # poll
```

Outputs: `outputs/day17_vllm_rollout/session_<RID>/` (one log and JSON per stage, `summary.md`, `figures/`, `stage_times.txt`, `SHA256SUMS`) and `outputs/day17_exports/day17_<RID>.tar.gz` + `.sha256`.

Exit codes: 0 every requested stage and output check passed; 1 a stage failed; 3 `my_sched.py` still has TODOs (the run stops after `todos`, `INCOMPLETE.txt`).
