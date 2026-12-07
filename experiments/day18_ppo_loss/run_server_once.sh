#!/usr/bin/env bash
# Day 18: every Day 18 stage once on a 1-GPU instance (one GPU job at a time), checked and packed into a checksummed
# archive. Run from Linux in the project root; no automatic shutdown (stop - not destroy - the instance yourself after
# downloading).
#   bash experiments/day18_ppo_loss/run_server_once.sh [run-id] [--impl ref|mine] [--quick | --core | --full]
# Two Pythons, both made by setup scripts: $XPY = /workspace/venv-verl/bin/python (verl v0.10.0 + vLLM 0.34.0: the
# CPU checks, the verl run, the trace reader, summaries) and $VPY = /workspace/venv-vllm/bin/python (vLLM 0.33.0:
# rollout_bench.py and ratio_exp.py). Nothing runs on Windows.
#   Stages (required = --core):
#     environment      GPU, cgroup cpu.max (quota < 16 CPUs flagged), pids.max, RAM, disk, versions, project snapshot
#     compile          py_compile of every Day 18 file
#     todos            check_ppo.py --impl IMPL (mine: exit 3 while my_ppo.py has TODOs -> INCOMPLETE.txt, stop)
#     check_ppo        the CPU unit checks + the 8 planted-bug controls (controls always use the reference)
#     symbols          setup_verl.sh --check + find_symbols.py (pins, code-only matches, installed == source)
#     prompts          the first 8 GSM8K test prompts -> prompts.json
#     rollout_processed  vLLM 0.33.0, T = 0.7, seeded, logprobs_mode = processed_logprobs (mu = log softmax(z / T))
#     rollout_raw      the same seeds with raw_logprobs (vLLM's default: log softmax(z))
#     ratio_exp        HF FP32 trainer: pi_old, w = pi_old / mu, r = pi / pi_old before / after one step, the two
#                      controls, GPU padding parity, logits memory
#     verl_step        ONE real verl GRPO run, 3 steps, 1 GPU, traced (verl_trace.py hooks in every Ray worker)
#     read_trace       read_verl_trace.py: verl's pg_loss and GRPO advantage vs the IMPL's, r = 1 on the first
#                      mini-batch, w = min(pi_old / mu, 2), the phase table
#     summarize        summary.md
#     figures          day18/assets/make_figures.py -> SVGs in the session
#     verify_core      every required stage's final line checked
#   Optional (--full, the default without a mode flag; failures recorded, not fatal):
#     verl_bypass      verl with rollout_correction.bypass_mode=True: pi_old := mu (verl's own mu-as-old), traced
#     verl_drgrpo      verl with Dr. GRPO (no std, seq-mean-token-sum-norm, loss_scale_factor 512), traced
#     summarize_full, figures_full
#   --impl mine: todos, check_ppo, ratio_exp and the trace parity use my_ppo.py.
#   --quick: environment, compile, todos, check_ppo, symbols, prompts, both rollouts (4 prompts), ratio_exp,
#     summarize, figures, verify_core (~6 min). --core: required (~15 min). --full (default): + optional (~22 min).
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
OUT="$PROJECT/outputs/day18_ppo_loss"
SESSION="$OUT/session_$RID"
mkdir -p "$OUT" "$PROJECT/outputs/day18_exports"
mkdir "$SESSION" # Refuse to overwrite an existing session.
ARCHIVE="$PROJECT/outputs/day18_exports/day18_$RID.tar.gz"
[[ ! -e "$ARCHIVE" ]] || { echo 'Archive already exists'; exit 2; }
XPY=${XPY:-/workspace/venv-verl/bin/python}
VPY=${VPY:-/workspace/venv-vllm/bin/python}
export DAY18_SESSION="$SESSION" DAY18_OUT="$OUT" DAY18_RID="$RID" DAY18_MODE="$MODE" DAY18_IMPL="$IMPL" \
    DAY18_VPY="$VPY" DAY18_XPY="$XPY"
printf 'run_id=%s\nimpl=%s\nmode=%s\nstarted_utc=%s\n' "$RID" "$IMPL" "$MODE" "$(date -u +%FT%TZ)" \
    > "$SESSION/commands.txt"

finish() {
    local rc=$?
    trap - EXIT
    set +e
    RAY_AUTH_MODE=token "$(dirname "$XPY")/ray" stop --force > /dev/null 2>&1
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$SESSION/gpu_processes_after.txt" 2>&1
    printf 'exit_code=%s\nfinished_utc=%s\n' "$rc" "$(date -u +%FT%TZ)" > "$SESSION/status.txt"
    "$XPY" - <<'PY'
import hashlib, os
from pathlib import Path
session = Path(os.environ['DAY18_SESSION'])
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
    echo "Run exit code: $rc (0 = all requested stages and output checks passed, 3 = TODOs left in my_ppo.py)"
    exit "$rc"
}
trap finish EXIT

unset CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1 HF_HOME=${HF_HOME:-/workspace/.hf_home} HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false RAY_USAGE_STATS_ENABLED=0 WANDB_MODE=disabled \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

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
    # one GPU job at a time: stop Ray (verl) and wait until no process holds the GPU
    local i
    RAY_AUTH_MODE=token "$(dirname "$XPY")/ray" stop --force > /dev/null 2>&1 || true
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
run_logged environment "$XPY" - <<'PY'
import json, os, platform, shutil, subprocess, sys
from pathlib import Path
s = Path(os.environ['DAY18_SESSION'])
def sh(*cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
        return (r.stdout + r.stderr).strip()
    except OSError as e:
        return f'{cmd[0]}: {e}'
import torch
info = {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'gpus': torch.cuda.device_count(), 'nproc': os.cpu_count(), 'affinity': len(os.sched_getaffinity(0)),
        'cpu_max': sh('cat', '/sys/fs/cgroup/cpu.max'), 'pids_max': sh('cat', '/sys/fs/cgroup/pids.max')}
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'cuda:{i}', p.name, f'{p.total_memory / 2**30:.1f} GiB', f'sm_{p.major}{p.minor}', f'{p.multi_processor_count} SMs')
print(json.dumps(info))
q, per = (info['cpu_max'].split() + ['', ''])[:2]
cpus = int(q) / int(per) if q.isdigit() and per.isdigit() else float('nan')
info['cpu_quota'] = cpus
print(f'cgroup CPU quota: {cpus:.2f} CPUs' + ('  <-- below 16' if cpus < 16 else ''))
print(f'cgroup pids.max (threads + processes): {info["pids_max"]}')
print(sh('nvidia-smi', '--query-gpu=index,name,driver_version,memory.total,pci.bus_id,power.limit', '--format=csv'))
print('lscpu:', [l for l in sh('lscpu').splitlines() if l.startswith(('Model name', 'NUMA', 'Socket', 'Thread', 'CPU(s)'))])
print('free -g:\n' + sh('free', '-g'))
print('verl venv:', sh(sys.executable, '-c', 'import verl, vllm, torch, transformers, ray; print("verl", verl.__version__, "vllm", vllm.__version__, "torch", torch.__version__, "transformers", transformers.__version__, "ray", ray.__version__)'))
print('vllm venv:', sh(os.environ['DAY18_VPY'], '-c', 'import vllm, torch, transformers; print("vllm", vllm.__version__, "torch", torch.__version__, "transformers", transformers.__version__)'))
snapshot = s / 'project_snapshot'
for folder in ['day18', 'experiments/day18_ppo_loss']:
    if Path(folder).is_dir():
        shutil.copytree(folder, snapshot / folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
if Path('README.md').is_file():
    shutil.copy2('README.md', snapshot / 'README.md')
(s / 'host.json').write_text(json.dumps(info, indent=1, default=str))
PY

D=experiments/day18_ppo_loss
S=$SESSION
FIG=day18/assets/make_figures.py
run_logged compile bash -c "$XPY -m py_compile $D/*.py $D/hook/*.py $FIG && $VPY -m py_compile $D/rollout_bench.py \
    $D/ratio_exp.py && echo 'COMPILE: ok'"

TODO_RC=0
run_logged todos "$XPY" $D/check_ppo.py --impl "$IMPL" --json "$S/todos.json" || TODO_RC=$?
if [[ $TODO_RC -eq 3 ]]; then
    printf 'check_ppo exit_code=%s\n' "$TODO_RC" | tee "$S/INCOMPLETE.txt"
    exit 3
fi
[[ $TODO_RC -eq 0 ]] || exit "$TODO_RC"
run_logged check_ppo bash -c "$XPY $D/check_ppo.py --impl $IMPL --json $S/check_ppo.json && \
    $XPY $D/check_ppo.py --controls all --json $S/controls.json"
run_logged symbols bash -c "bash $D/setup_verl.sh --check && $XPY $D/find_symbols.py \
    --verl-installed \$($XPY -c 'import verl, os; print(os.path.dirname(verl.__file__))') \
    --vllm-installed \$($VPY -c 'import vllm, os; print(os.path.dirname(vllm.__file__))')"
gpu_idle

NP=8
[[ $MODE == quick ]] && NP=4
run_logged prompts "$XPY" $D/prep_prompts.py --out "$S/prompts.json" --n $NP
# The two rollout processes must sample the same tokens (ratio.same_tokens_most_rows needs 24 of 32 rows). vLLM's V1
# engine core in a separate process gave 9/32 in one user run; in-process (=0) gave 32/32 twice (GUIDE App. B #15).
ROLLOUT_ENV=(env VLLM_ENABLE_V1_MULTIPROCESSING=0)
gpu_stage rollout_processed "${ROLLOUT_ENV[@]}" "$VPY" $D/rollout_bench.py --mode processed --prompts "$S/prompts.json" \
    --out "$S/rollout"
gpu_stage rollout_raw "${ROLLOUT_ENV[@]}" "$VPY" $D/rollout_bench.py --mode raw --prompts "$S/prompts.json" \
    --out "$S/rollout"
gpu_stage ratio_exp "$VPY" $D/ratio_exp.py --impl "$IMPL" --rollouts "$S/rollout" --json "$S/ratio_exp.json"
# the traced verl run compares verl's loss with THIS implementation (hook/verl_trace.py reads DAY18_TRACE_IMPL)
TRACE_IMPL=ppo_ref
[[ $IMPL == mine ]] && TRACE_IMPL=my_ppo
if [[ $MODE != quick ]]; then
    gpu_stage verl_step env DAY18_TRACE_IMPL=$TRACE_IMPL bash $D/verl_step.sh "$S/verl" 3
    run_logged read_trace "$XPY" $D/read_verl_trace.py "$S/verl" --json "$S/verl_trace.json"
fi
run_logged summarize "$XPY" $D/summarize.py "$S"
run_logged figures "$XPY" $FIG "$S" --out "$S/figures"

run_logged verify_core "$XPY" - <<'PY'
import os
from pathlib import Path
s, mode = Path(os.environ['DAY18_SESSION']), os.environ['DAY18_MODE']
want = {'compile': 'COMPILE: ok', 'todos': 'CHECK_PPO (impl', 'check_ppo': 'CHECK_PPO controls',
        'symbols': 'SYMBOLS: 0 not found, 0 pin mismatches, 0/', 'prompts': 'PROMPTS',
        'rollout_processed': 'ROLLOUT mode=processed', 'rollout_raw': 'ROLLOUT mode=raw',
        'ratio_exp': 'RATIO_EXP (impl', 'summarize': 'SUMMARY: done', 'figures': 'FIGURES: done'}
if mode != 'quick':
    want |= {'verl_step': 'Training Progress: 100%', 'read_trace': 'READ_VERL_TRACE:'}
no_verdict = ('SUMMARY: done', 'FIGURES: done', 'COMPILE: ok', 'PROMPTS', 'ROLLOUT', 'Training Progress')
for name, key in want.items():
    text = (s / f'{name}.log').read_text(errors='replace')
    if key.startswith('Training Progress'):
        lines = [key] if key in text else []
    else:
        lines = [l.strip() for l in text.splitlines() if l.startswith(key)]
    assert lines, f'{name}: no line starting with {key!r}'
    if not key.startswith(no_verdict) and not key.startswith('SYMBOLS'):
        assert 'PASSED' in lines[-1] and 'FAILED' not in lines[-1], f'{name}: {lines[-1]}'
    print(f'{name:18s} {lines[-1][:150]}')
print(f'OUTPUT CHECKS PASSED ({mode}): {len(want)} stages')
PY
printf 'Required stages and output checks passed.\n' > "$S/CORE_SUCCESS.txt"

if [[ $MODE == full ]]; then
    # verl's own mu-as-old: bypass mode sets old_log_probs = rollout_log_probs. read_verl_trace.py --bypass expects
    # r != 1 on the FIRST mini-batch and pi_old == mu bitwise.
    gpu_optional verl_bypass env DAY18_TRACE_IMPL=$TRACE_IMPL bash $D/verl_step.sh "$S/verl_bypass" 2 \
        algorithm.rollout_correction.bypass_mode=True
    run_optional read_trace_bypass "$XPY" $D/read_verl_trace.py "$S/verl_bypass" --bypass \
        --json "$S/verl_trace_bypass.json"
    # Dr. GRPO: no std normalization, a CONSTANT horizon (512 = max response length) instead of the padded width
    gpu_optional verl_drgrpo env DAY18_TRACE_IMPL=$TRACE_IMPL bash $D/verl_step.sh "$S/verl_drgrpo" 2 \
        algorithm.norm_adv_by_std_in_grpo=False actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm \
        actor_rollout_ref.actor.loss_scale_factor=512
    run_optional read_trace_drgrpo "$XPY" $D/read_verl_trace.py "$S/verl_drgrpo" --json "$S/verl_trace_drgrpo.json"
    run_optional summarize_full "$XPY" $D/summarize.py "$S"
    run_optional figures_full "$XPY" $FIG "$S" --out "$S/figures"
fi
nvidia-smi --query-gpu=index,pstate,temperature.gpu,memory.used --format=csv | tee "$S/gpu_after.txt"
df -h "$PROJECT" /dev/shm | tee "$S/disk_after.txt"
printf 'All requested stages ran; required output checks passed (optional exit codes: optional_status.txt).\n' \
    > "$S/SUCCESS.txt"
