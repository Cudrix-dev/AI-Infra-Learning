#!/usr/bin/env bash
# Day 17: every Day 17 stage once on a 1-GPU instance (one vLLM engine at a time), checked and packed into a
# checksummed archive. Run from Linux in the project root; no driver installation and no automatic shutdown (stop -
# not destroy - the instance yourself after downloading).
#   bash experiments/day17_vllm_rollout/run_server_once.sh [run-id] [--impl ref|mine] [--quick | --core | --full]
# Two Pythons: `python` = the project .venv (-> /venv/main: the CPU simulator, checks, summaries); $VPY =
# /workspace/venv-vllm/bin/python (vLLM 0.33.0 and its own torch: every GPU stage). setup_vllm.sh makes the latter.
#   Stages (required = --core):
#     environment     GPU, topo, NUMA, cgroup cpu.max, RAM, disks, both Pythons' versions, project snapshot
#     compile         py_compile of every Day 17 file
#     todos           check_sched.py + sim.py with --impl (mine: exit 3 while my_sched.py has TODOs)
#     check_sched     simulator unit checks + the 8 planted-bug controls (controls always use the reference)
#     sim_cpu         Exp 0: the simulator with the UNCALIBRATED cost model, before any GPU number exists
#     symbols         setup_vllm.sh --check + find_symbols.py (pin, code-only matches, wheel == source)
#     serve           Exp 1-4: prefill probe, closed loop C = 1..256, open loop, coordinated omission, CPU
#     graph_default   Exp 5: pure-decode step time per batch size, CUDA graphs (FULL_AND_PIECEWISE)
#     graph_eager     Exp 5: the same with enforce_eager
#     chunk_off       Exp 6: 32 decoders + a 7,000-token prompt, chunked prefill off, budget 8192
#     chunk_on        Exp 6: chunked prefill on, budget 2048
#     kv              Exp 7: KV pool size vs gpu_memory_utilization, recompute preemption in a 1,024-block pool
#     prefix          Exp 8: 32 prompts x n = 8, prefix caching on / off
#     tail            Exp 9: 256 rollouts at temperature 1: the length tail, static waves vs continuous
#     logprob         Exp 10: engine log-probs vs batch composition (default kernels) + trainer FP32 / BF16 ratio
#     logprob_bi      Exp 10: the same with VLLM_BATCH_INVARIANT=1
#     spec_none       Exp 11: Qwen2.5-1.5B plain decoding, copy + chat, C = 1 and 64
#     spec_draft      Exp 11: + Qwen2.5-0.5B draft model, K = 4
#     calibrate       Exp 12: fit the step-cost model to graph_default + the prefill probe
#     roofline        Exp 13: HBM bandwidth, BF16 peak, weight-streaming GEMM sweep, decode/prefill bounds
#     sim_calib       Exp 12: the simulator with the calibrated cost model vs every measurement (gap table)
#     tp_predict      Exp 14 [derived]: TP=2 vs two replicas from the single-GPU step costs
#     summarize       summary.md
#     figures         day17/assets/make_figures.py -> SVGs in the session
#     verify_core     every required stage's final line checked
#   Optional (--full, also the default without a mode flag; failures recorded, not fatal): graph modes PIECEWISE and
#     FULL_DECODE_ONLY, chunked prefill with budget 512, n-gram speculation, draft K = 1 and K = 2, summarize_full.
#   --impl mine: todos / check_sched / sim_cpu / sim_calib use my_sched.py. While TODOs remain, the run stops after
#     todos with exit code 3 (INCOMPLETE.txt).
#   --quick: environment, compile, todos, check_sched, sim_cpu, symbols, serve --quick, graph_default --quick,
#     summarize, verify_core (~6 min). --core: required (~35 min). --full (default): --core + optional (~50 min).
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PROJECT=$PWD
RID=a100_$(date -u +%Y%m%dT%H%M%SZ)
IMPL=ref
MODE=full
USAGE='Usage: run_server_once.sh [run-id] [--impl ref|mine] [--quick | --core | --full]'
if [[ $# -gt 0 && "$1" != --* ]]; then RID=$1; shift; fi
while [[ $# -gt 0 ]]; do
    case "$1" in
        --impl) IMPL=${2:-}; shift 2 ;;
        --quick) MODE=quick; shift ;;
        --core) MODE=core; shift ;;
        --full) MODE=full; shift ;;
        *) echo "$USAGE" >&2; exit 2 ;;
    esac
done
[[ "$IMPL" == ref || "$IMPL" == mine ]] || { echo '--impl must be ref or mine' >&2; exit 2; }
[[ "$RID" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid run id'; exit 2; }
OUT="$PROJECT/outputs/day17_vllm_rollout"
SESSION="$OUT/session_$RID"
mkdir -p "$OUT" "$PROJECT/outputs/day17_exports"
mkdir "$SESSION" # Refuse to overwrite an existing session.
ARCHIVE="$PROJECT/outputs/day17_exports/day17_$RID.tar.gz"
[[ ! -e "$ARCHIVE" ]] || { echo 'Archive already exists'; exit 2; }
VPY=${VPY:-/workspace/venv-vllm/bin/python}
export DAY17_SESSION="$SESSION" DAY17_OUT="$OUT" DAY17_RID="$RID" DAY17_MODE="$MODE" DAY17_IMPL="$IMPL" DAY17_VPY="$VPY"
printf 'run_id=%s\nimpl=%s\nmode=%s\nstarted_utc=%s\n' "$RID" "$IMPL" "$MODE" "$(date -u +%FT%TZ)" \
    > "$SESSION/commands.txt"

finish() {
    local rc=$?
    trap - EXIT
    set +e
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$SESSION/gpu_processes_after.txt" 2>&1
    printf 'exit_code=%s\nfinished_utc=%s\n' "$rc" "$(date -u +%FT%TZ)" > "$SESSION/status.txt"
    python - <<'PY'
import hashlib, os
from pathlib import Path
session = Path(os.environ['DAY17_SESSION'])
out = session.parent
manifest = session / 'SHA256SUMS'
with manifest.open('w') as f:
    for p in sorted(session.rglob('*')):
        if p.is_file() and p != manifest:
            with p.open('rb') as data:
                digest = hashlib.file_digest(data, 'sha256').hexdigest()
            f.write(f'{digest}  {p.relative_to(out).as_posix()}\n')
PY
    if [[ $? -ne 0 ]]; then echo "Manifest failed; download $SESSION manually."; exit 1; fi
    tar -czf "$ARCHIVE" -C "$OUT" "session_$RID" \
        && (cd "$(dirname "$ARCHIVE")" && sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256")
    if [[ $? -ne 0 ]]; then echo "Packaging failed; download $SESSION manually."; exit 1; fi
    echo "Archive: $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
    echo "Run exit code: $rc (0 = all requested stages and output checks passed, 3 = TODOs left in my_sched.py)"
    exit "$rc"
}
trap finish EXIT

if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
unset CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1 HF_HOME=${HF_HOME:-/workspace/.hf_home} HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false

run_logged() {
    local name=$1
    shift
    printf '\n[%s] %s\n' "$(date -u +%FT%TZ)" "$name"
    printf '%s: %s\n' "$name" "$*" >> "$SESSION/commands.txt"
    local t0=$SECONDS rc=0
    "$@" 2>&1 | tee "$SESSION/$name.log" || rc=$?
    printf '%s %ss rc=%s\n' "$name" "$((SECONDS - t0))" "$rc" >> "$SESSION/stage_times.txt"
    return "$rc"
}
run_optional() {
    local name=$1 rc=0
    run_logged "$@" || rc=$?
    printf '%s exit_code=%s\n' "$name" "$rc" | tee -a "$SESSION/optional_status.txt"
}
gpu_idle() {
    # one engine at a time: wait until no process holds the GPU (an engine core exits a few seconds after shutdown)
    local i
    for i in $(seq 1 30); do
        [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] && return 0
        sleep 2
    done
    echo "WARNING: GPU still busy after 60 s:" | tee -a "$SESSION/gpu_busy.txt"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv | tee -a "$SESSION/gpu_busy.txt"
    for p in $(pgrep -f '[V]LLM::EngineCore' || true); do kill "$p" || true; done
    sleep 5
}
gpu_stage() { run_logged "$@"; gpu_idle; }
gpu_optional() { run_optional "$@"; gpu_idle; }

df -h "$PROJECT" /dev/shm | tee "$SESSION/disk_before.txt"
run_logged environment python - <<'PY'
import json, os, platform, shutil, subprocess, sys
from pathlib import Path
s = Path(os.environ['DAY17_SESSION'])
def sh(*cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
        return (r.stdout + r.stderr).strip()
    except OSError as e:
        return f'{cmd[0]}: {e}'
import torch
info = {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'gpus': torch.cuda.device_count(), 'nproc': os.cpu_count(), 'cpu_max': sh('cat', '/sys/fs/cgroup/cpu.max')}
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'cuda:{i}', p.name, f'{p.total_memory / 2**30:.1f} GiB', f'sm_{p.major}{p.minor}', f'{p.multi_processor_count} SMs')
print(json.dumps(info))
q, per = (info['cpu_max'].split() + ['', ''])[:2]
cpus = int(q) / int(per) if q.isdigit() and per.isdigit() else float('nan')
print(f'cgroup CPU quota: {cpus:.2f} CPUs' + ('  <-- below 16' if cpus < 16 else ''))
print(sh('nvidia-smi', '--query-gpu=index,name,driver_version,pstate,clocks.max.sm,clocks.max.mem,memory.total,pci.bus_id,power.limit', '--format=csv'))
print(sh('nvidia-smi', 'topo', '-m'))
print('lscpu:', [l for l in sh('lscpu').splitlines() if l.startswith(('Model name', 'NUMA', 'Socket', 'Thread', 'CPU(s)'))])
print('free -g:\n' + sh('free', '-g'))
print('/dev/shm:', shutil.disk_usage('/dev/shm'))
print('vllm venv:', sh(os.environ['DAY17_VPY'], '-c', 'import vllm, torch, transformers; print("vllm", vllm.__version__, "torch", torch.__version__, "transformers", transformers.__version__)'))
snapshot = s / 'project_snapshot'
for folder in ['day17', 'experiments/day17_vllm_rollout']:
    if Path(folder).is_dir():
        shutil.copytree(folder, snapshot / folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
if Path('README.md').is_file():
    shutil.copy2('README.md', snapshot / 'README.md')
(s / 'host.json').write_text(json.dumps(info, indent=1, default=str))
PY

D=experiments/day17_vllm_rollout
S=$SESSION
run_logged compile bash -c "$VPY -m py_compile $D/*.py day17/assets/make_figures.py && echo 'COMPILE: ok'"

TODO_RC=0
run_logged todos python $D/check_sched.py --impl "$IMPL" --json "$S/todos.json" || TODO_RC=$?
if [[ $TODO_RC -eq 3 ]]; then
    SIM_RC=0
    run_logged sim_todos python $D/sim.py --impl "$IMPL" || SIM_RC=$?
    printf 'check_sched exit_code=%s\nsim exit_code=%s\n' "$TODO_RC" "$SIM_RC" | tee "$S/INCOMPLETE.txt"
    exit 3
fi
[[ $TODO_RC -eq 0 ]] || exit "$TODO_RC"
run_logged check_sched bash -c "python $D/check_sched.py --impl $IMPL && python $D/check_sched.py --controls all"
run_logged sim_cpu python $D/sim.py --impl "$IMPL" --exp all --cost default --json "$S/sim_cpu.json"
run_logged symbols bash -c "bash $D/setup_vllm.sh --check && python $D/find_symbols.py --installed \
    \$($VPY -c 'import vllm, os; print(os.path.dirname(vllm.__file__))')"
gpu_idle

if [[ $MODE == quick ]]; then
    gpu_stage serve $VPY $D/serve_bench.py --quick --json "$S/serve.json"
    gpu_stage graph_default $VPY $D/graph_bench.py --mode default --quick --json "$S/graph_default.json"
else
    gpu_stage serve $VPY $D/serve_bench.py --json "$S/serve.json"
    gpu_stage graph_default $VPY $D/graph_bench.py --mode default --json "$S/graph_default.json"
    gpu_stage graph_eager $VPY $D/graph_bench.py --mode eager --json "$S/graph_eager.json"
    gpu_stage chunk_off $VPY $D/chunk_bench.py --chunked off --budget 8192 --json "$S/chunk_off.json"
    gpu_stage chunk_on $VPY $D/chunk_bench.py --chunked on --budget 2048 --json "$S/chunk_on.json"
    gpu_stage kv $VPY $D/kv_bench.py --json "$S/kv.json"
    gpu_stage prefix $VPY $D/rl_bench.py --exp prefix_n --json "$S/prefix.json"
    gpu_stage tail $VPY $D/rl_bench.py --exp tail+waves --json "$S/tail.json"
    gpu_stage logprob $VPY $D/logprob_bench.py --mode default --json "$S/logprob.json"
    gpu_stage logprob_bi env VLLM_BATCH_INVARIANT=1 $VPY $D/logprob_bench.py --mode bi --json "$S/logprob_bi.json"
    gpu_stage spec_none $VPY $D/spec_bench.py --method none --json "$S/spec_none.json"
    gpu_stage spec_draft $VPY $D/spec_bench.py --method draft --k 4 --json "$S/spec_draft.json"
    run_logged calibrate python $D/calibrate.py --graph "$S/graph_default.json" --serve "$S/serve.json" \
        --out "$S/calib.json"
    gpu_stage roofline $VPY $D/roofline.py --graph "$S/graph_default.json" --calib "$S/calib.json" \
        --json "$S/roofline.json"
    run_logged sim_calib python $D/sim.py --impl "$IMPL" --exp all --cost "$S/calib.json" --measured "$S" \
        --json "$S/sim_calib.json"
    run_logged tp_predict python $D/tp_predict.py --calib "$S/calib.json" --roofline "$S/roofline.json" \
        --json "$S/tp_predict.json"
fi
run_logged summarize python $D/summarize.py "$S"
run_logged figures bash -c "python day17/assets/make_figures.py '$S' --out '$S/figures'"

run_logged verify_core python - <<'PY'
import os
from pathlib import Path
s, mode = Path(os.environ['DAY17_SESSION']), os.environ['DAY17_MODE']
want = {'compile': 'COMPILE: ok', 'todos': 'CHECK_SCHED (', 'check_sched': 'CHECK_SCHED controls', 'sim_cpu': 'SIM (impl',
        'symbols': 'SYMBOLS: 0 not found, 0 pin mismatches, 0 files differ', 'serve': 'SERVE_BENCH',
        'graph_default': 'GRAPH_BENCH', 'summarize': 'SUMMARY: done', 'figures': 'FIGURES: done'}
if mode != 'quick':
    want |= {'graph_eager': 'GRAPH_BENCH', 'chunk_off': 'CHUNK_BENCH', 'chunk_on': 'CHUNK_BENCH', 'kv': 'KV_BENCH',
             'prefix': 'RL_BENCH prefix_n', 'tail': 'RL_BENCH tail', 'logprob': 'LOGPROB_BENCH',
             'logprob_bi': 'LOGPROB_BENCH', 'spec_none': 'SPEC_BENCH', 'spec_draft': 'SPEC_BENCH',
             'calibrate': 'CALIBRATE:', 'roofline': 'ROOFLINE:', 'sim_calib': 'SIM (impl', 'tp_predict': 'TP_PREDICT:'}
no_verdict = ('SUMMARY: done', 'FIGURES: done', 'COMPILE: ok')
for name, key in want.items():
    lines = [l.strip() for l in (s / f'{name}.log').read_text().splitlines() if l.startswith(key)]
    assert lines, f'{name}: no line starting with {key!r}'
    if key not in no_verdict and not key.startswith('SYMBOLS'):
        assert 'PASSED' in lines[-1] and 'FAILED' not in lines[-1], f'{name}: {lines[-1]}'
    print(f'{name:14s} {lines[-1][:150]}')
print(f'OUTPUT CHECKS PASSED ({mode}): {len(want)} stages')
PY
printf 'Required stages and output checks passed.\n' > "$S/CORE_SUCCESS.txt"

if [[ $MODE == full ]]; then
    gpu_optional graph_piecewise $VPY $D/graph_bench.py --mode piecewise --json "$S/graph_piecewise.json"
    gpu_optional graph_full_decode_only $VPY $D/graph_bench.py --mode full_decode_only \
        --json "$S/graph_full_decode_only.json"
    gpu_optional chunk_on_512 $VPY $D/chunk_bench.py --chunked on --budget 512 --json "$S/chunk_on_512.json"
    gpu_optional spec_ngram $VPY $D/spec_bench.py --method ngram --k 4 --json "$S/spec_ngram.json"
    gpu_optional spec_draft_k1 $VPY $D/spec_bench.py --method draft --k 1 --workloads chat --json "$S/spec_draft_k1.json"
    gpu_optional spec_draft_k2 $VPY $D/spec_bench.py --method draft --k 2 --workloads chat --json "$S/spec_draft_k2.json"
    # summary.md and the figures were written before the optional stages; rewrite them so they include them.
    run_optional summarize_full python $D/summarize.py "$S"
    run_optional figures_full bash -c "python day17/assets/make_figures.py '$S' --out '$S/figures'"
fi
nvidia-smi --query-gpu=index,pstate,temperature.gpu,memory.used --format=csv | tee "$S/gpu_after.txt"
df -h "$PROJECT" /dev/shm | tee "$S/disk_after.txt"
printf 'All requested stages ran; required output checks passed (optional exit codes: optional_status.txt).\n' \
    > "$S/SUCCESS.txt"
