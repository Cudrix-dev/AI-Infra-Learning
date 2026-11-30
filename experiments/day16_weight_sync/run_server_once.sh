#!/usr/bin/env bash
# Day 16: every Day 16 stage once on a 2-GPU instance (FSDP2 trainer on cuda:0 + cuda:1, a separate engine process),
# checked and packed into a checksummed archive. Run from Linux in the project root's venv; no driver installation
# and no automatic shutdown (stop - not destroy - the instance yourself after downloading).
#   bash experiments/day16_weight_sync/run_server_once.sh [run-id] [--impl ref|mine] [--quick | --core | --full]
#   Stages:
#     environment     GPUs, nvidia-smi topo -m, NUMA, cgroup cpu.max, /dev/shm, disk, versions, project snapshot
#     compile         python -m py_compile of every Day 16 file
#     todos           sync_main.py --check-todos (--impl mine: exit 3 while my_sync.py has TODOs)
#     check_layout    single-GPU unit checks: loader, buckets, protocol, engine + engine-side controls
#     figures         day16/assets/make_figures.py -> SVGs (copied into the session)
#     symbols         setup_sources.sh (pinned shallow clones in /workspace/src) + find_symbols.py
#     gather          Exp 1: who holds what, whole vs streamed gathers, size L
#     bench           Exp 2: host / CUDA IPC / NCCL microbenchmarks
#     semantic        Exp 3 + 4: pretrained S, v0 -> v1 over nccl / shm_pinned / ipc, the 5 negative controls,
#                     the log-prob gap, in-flight requests (wait / abort / keep)
#     semantic_small  Exp 3b: the same controls after ONE small step (lr 1e-5): which ones does greedy miss?
#     timing_S/M/L    Exp 2: every transport, bucketed (256 MiB), 1 warmup + 3 timed syncs, memory budget
#     timing_M_pt     per-tensor (no bucket) nccl and ipc, size M
#     timing_L_split  Exp 5: trainer alone on cuda:0 (1 rank), engine alone on cuda:1
#     timing_L_free   --lockstep none (trainer rank 1 not parked in a CPU barrier), nccl
#     summarize       summary.md
#     verify_core     every required stage's final line checked
#   Optional (--full, also the default without a mode flag; failures recorded, not fatal): bucket sweep 16 / 64 / 1024 MiB (L, nccl),
#     semantic with pause mode keep for the main sync.
#   --impl mine: check_layout and the semantic/timing stages use my_sync.py; the controls' planted bugs use the
#     reference hooks. While TODOs remain, the run stops after todos + check_layout with exit code 3.
#   --quick: environment, compile, todos, check_layout, semantic --quick (nccl), timing_S (nccl). --core: required.
#   --full (default): --core + the optional stages.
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
OUT="$PROJECT/outputs/day16_weight_sync"
SESSION="$OUT/session_$RID"
mkdir -p "$OUT" "$PROJECT/outputs/day16_exports"
mkdir "$SESSION" # Refuse to overwrite an existing session.
ARCHIVE="$PROJECT/outputs/day16_exports/day16_$RID.tar.gz"
[[ ! -e "$ARCHIVE" ]] || { echo 'Archive already exists'; exit 2; }
export DAY16_SESSION="$SESSION" DAY16_OUT="$OUT" DAY16_RID="$RID" DAY16_MODE="$MODE" DAY16_IMPL="$IMPL"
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
session = Path(os.environ['DAY16_SESSION'])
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
    echo "Run exit code: $rc (0 = all requested stages and output checks passed, 3 = TODOs left in my_sync.py)"
    exit "$rc"
}
trap finish EXIT

if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
unset CUDA_VISIBLE_DEVICES OMP_NUM_THREADS
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCH_NCCL_ASYNC_ERROR_HANDLING=1

run_logged() {
    local name=$1
    shift
    printf '\n[%s] %s\n' "$(date -u +%FT%TZ)" "$name"
    printf '%s: %s\n' "$name" "$*" >> "$SESSION/commands.txt"
    "$@" 2>&1 | tee "$SESSION/$name.log"
}
run_optional() {
    local name=$1 rc=0
    run_logged "$@" || rc=$?
    printf '%s exit_code=%s\n' "$name" "$rc" | tee -a "$SESSION/optional_status.txt"
}

df -h "$PROJECT" /dev/shm | tee "$SESSION/disk_before.txt"
run_logged environment python - <<'PY'
import json, os, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0, 'experiments/day16_weight_sync')
from d16_common import env_summary
s = Path(os.environ['DAY16_SESSION'])
info = env_summary()
print(json.dumps(info, indent=1, default=str))
def sh(*cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
        return (r.stdout + r.stderr).strip()
    except OSError as e:
        return f'{cmd[0]}: {e}'
import torch
n = torch.cuda.device_count()
assert n >= 2, f'Day 16 needs 2 GPUs, found {n}'
for i in range(n):
    p = torch.cuda.get_device_properties(i)
    print(f'cuda:{i}', p.name, f'{p.total_memory / 2**30:.1f} GiB', f'sm_{p.major}{p.minor}', f'{p.multi_processor_count} SMs')
print('peer access 0<->1:', torch.cuda.can_device_access_peer(0, 1), torch.cuda.can_device_access_peer(1, 0))
print(sh('nvidia-smi', '--query-gpu=index,name,driver_version,pstate,memory.used,memory.total,pci.bus_id', '--format=csv'))
print(sh('nvidia-smi', 'topo', '-m'))
print('cpu.max:', sh('cat', '/sys/fs/cgroup/cpu.max'))
print('numactl -H:\n' + sh('numactl', '-H'))
print('lscpu (model):', [l for l in sh('lscpu').splitlines() if l.startswith(('Model name', 'NUMA', 'Socket', 'Thread'))])
print('free -g:\n' + sh('free', '-g'))
print('/dev/shm:', shutil.disk_usage('/dev/shm'))
print('pip:', sh(sys.executable, '-m', 'pip', 'list', '--format=freeze').replace('\n', ' ')[:4000])
snapshot = s / 'project_snapshot'
for folder in ['day16', 'experiments/day16_weight_sync']:
    if Path(folder).is_dir():
        shutil.copytree(folder, snapshot / folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
if Path('README.md').is_file():
    shutil.copy2('README.md', snapshot / 'README.md')
(s / 'host.json').write_text(json.dumps(info, indent=1, default=str))
PY

D16=experiments/day16_weight_sync
TR=(python -m torch.distributed.run --standalone --nproc_per_node 2)
TR1=(python -m torch.distributed.run --standalone --nproc_per_node 1)
run_logged compile bash -c "python -m py_compile $D16/*.py day16/assets/make_figures.py && echo 'COMPILE: ok'"

TODO_RC=0
run_logged todos python $D16/sync_main.py --impl "$IMPL" --check-todos || TODO_RC=$?
if [[ $TODO_RC -eq 3 ]]; then
    LAYOUT_RC=0
    run_logged check_layout python $D16/check_layout.py --impl "$IMPL" --json "$SESSION/check_layout.json" || LAYOUT_RC=$?
    printf 'todos exit_code=%s\ncheck_layout exit_code=%s\n' "$TODO_RC" "$LAYOUT_RC" | tee "$SESSION/INCOMPLETE.txt"
    exit 3
fi
[[ $TODO_RC -eq 0 ]] || exit "$TODO_RC"
run_logged check_layout python $D16/check_layout.py --impl "$IMPL" --json "$SESSION/check_layout.json"
run_logged figures bash -c "python day16/assets/make_figures.py && mkdir -p '$SESSION/figures' && cp day16/assets/*.svg '$SESSION/figures/'"

if [[ $MODE == quick ]]; then
    run_logged semantic "${TR[@]}" $D16/sync_main.py --stage semantic --impl "$IMPL" --size S --quick \
        --json "$SESSION/semantic.json"
    run_logged timing_S "${TR[@]}" $D16/sync_main.py --stage timing --impl "$IMPL" --size S --transports nccl \
        --json "$SESSION/timing_S.json"
else
    run_logged symbols bash -c "bash $D16/setup_sources.sh /workspace/src && python $D16/find_symbols.py --src /workspace/src"
    run_logged gather "${TR[@]}" $D16/gather_probe.py --size L --json "$SESSION/gather_probe.json"
    run_logged bench python $D16/transport_bench.py --json "$SESSION/transport_bench.json"
    run_logged semantic "${TR[@]}" $D16/sync_main.py --stage semantic --impl "$IMPL" --size S \
        --transports nccl,shm_pinned,ipc --controls all --json "$SESSION/semantic.json"
    # the small-update regime: one RL-sized step (lr 1e-5); the power check only reports, it cannot fail
    run_logged semantic_small "${TR[@]}" $D16/sync_main.py --stage semantic --impl "$IMPL" --size S --transports nccl         --controls all --ft-steps 1 --ft-lr 1e-5 --power-min 0 --power-dlp 0 --no-inflight         --json "$SESSION/semantic_small.json"
    for size in S M L; do
        extra=()
        [[ $size == L ]] && extra=(--sleep-probe)
        run_logged timing_$size "${TR[@]}" $D16/sync_main.py --stage timing --impl "$IMPL" --size $size \
            --transports shm_pageable,shm_pinned,ipc,ipc_same,nccl "${extra[@]}" --json "$SESSION/timing_$size.json"
    done
    run_logged timing_M_pt "${TR[@]}" $D16/sync_main.py --stage timing --impl "$IMPL" --size M --bucket-mb 0 \
        --transports nccl,ipc --json "$SESSION/timing_M_pt.json"
    run_logged timing_L_split "${TR1[@]}" $D16/sync_main.py --stage timing --impl "$IMPL" --size L \
        --transports nccl,ipc --json "$SESSION/timing_L_split.json"
    run_logged timing_L_free "${TR[@]}" $D16/sync_main.py --stage timing --impl "$IMPL" --size L --lockstep none \
        --transports nccl --json "$SESSION/timing_L_free.json"
fi
run_logged summarize python $D16/summarize.py "$SESSION"

run_logged verify_core python - <<'PY'
import os
from pathlib import Path
s, mode = Path(os.environ['DAY16_SESSION']), os.environ['DAY16_MODE']
want = {'compile': 'COMPILE: ok', 'todos': 'TODOS: none left', 'check_layout': 'CHECK_LAYOUT', 'figures': 'FIGURES: done',
        'semantic': 'SYNC_MAIN', 'timing_S': 'SYNC_MAIN', 'summarize': 'SUMMARY: done'}
if mode != 'quick':
    want |= {'symbols': 'SYMBOLS: 0 not found, 0 pin mismatches', 'gather': 'GATHER_PROBE', 'bench': 'TRANSPORT_BENCH',
             'semantic_small': 'SYNC_MAIN', 'timing_M': 'SYNC_MAIN', 'timing_L': 'SYNC_MAIN', 'timing_M_pt': 'SYNC_MAIN', 'timing_L_split': 'SYNC_MAIN',
             'timing_L_free': 'SYNC_MAIN'}
for name, key in want.items():
    lines = [l.strip() for l in (s / f'{name}.log').read_text().splitlines() if l.startswith(key)]
    assert lines, f'{name}: no line starting with {key!r}'
    if key in ('CHECK_LAYOUT', 'SYNC_MAIN', 'GATHER_PROBE', 'TRANSPORT_BENCH'):
        assert lines[-1].endswith('PASSED'), f'{name}: {lines[-1]}'
    print(f'{name:16s} {lines[-1][:160]}')
print(f'OUTPUT CHECKS PASSED ({mode}): {len(want)} stages')
PY
printf 'Required stages and output checks passed.\n' > "$SESSION/CORE_SUCCESS.txt"

if [[ $MODE == full ]]; then
    for mb in 16 64 1024; do
        run_optional bucket_$mb "${TR[@]}" $D16/sync_main.py --stage timing --impl "$IMPL" --size L --bucket-mb $mb \
            --transports nccl --json "$SESSION/bucket_$mb.json"
    done
    run_optional semantic_keep "${TR[@]}" $D16/sync_main.py --stage semantic --impl "$IMPL" --size S --mode keep \
        --controls none --no-inflight --json "$SESSION/semantic_keep.json"
    # summary.md was written before the optional stages; rewrite it so it includes them.
    run_optional summarize_full python $D16/summarize.py "$SESSION"
fi
nvidia-smi --query-gpu=index,pstate,temperature.gpu,memory.used --format=csv | tee "$SESSION/gpu_after.txt"
df -h "$PROJECT" /dev/shm | tee "$SESSION/disk_after.txt"
printf 'All requested stages ran; required output checks passed (optional exit codes: optional_status.txt).\n' \
    > "$SESSION/SUCCESS.txt"
