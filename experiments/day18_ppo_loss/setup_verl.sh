#!/usr/bin/env bash
# Day 18 - the verl environment, next to Day 17's venv-vllm (which stays untouched on vLLM 0.33.0).
#   bash experiments/day18_ppo_loss/setup_verl.sh           build /workspace/venv-verl, clone verl v0.10.0, GSM8K
#   bash experiments/day18_ppo_loss/setup_verl.sh --check   only verify versions, pins and data (no installs)
#
# Why a second venv (GUIDE Appendix B): verl v0.10.0 imports vllm's `start_reload`, which vLLM 0.33.0 does not have;
# verl v0.9.1 runs on 0.33.0 imports but dies on Qwen2.5's tied lm_head (_check_skipped_aliases). verl v0.10.0 +
# vLLM 0.34.0 works. So: venv-vllm = vLLM 0.33.0 (rollout_bench.py, ratio_exp.py, Day 17 source stops), venv-verl =
# copy of it + vLLM 0.34.0 + verl v0.10.0 (verl_step.sh only). Same torch 2.14.0 and transformers 5.20.2 in both.
# Version notes: verl v0.10.0's requirements.txt asks transformers < 5.19 and tensordict <= 0.10.0; this venv has
# transformers 5.20.2 (kept from venv-vllm) and tensordict 0.15.6 (pulled by TransferQueue 0.1.12). The traced run
# worked with both; they are recorded, not hidden.
# Privacy: anonymous downloads only, no tokens, no telemetry.
set -Eeuo pipefail
export DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_TELEMETRY=1 RAY_USAGE_STATS_ENABLED=0
export HF_HOME=${HF_HOME:-/workspace/.hf_home}
W=/workspace
VERL_TAG=v0.10.0
VERL_SHA=769b3e60
SRC=$W/src/verl.$VERL_TAG
PY=$W/venv-verl/bin/python

check() {
    local ok=0
    echo "== versions in venv-verl"
    "$PY" - <<'EOF' || ok=1
import importlib, sys
want = {"verl": "0.10.0", "vllm": "0.34.0", "torch": "2.14.0", "transformers": "5.20.2", "ray": "2.60.0"}
bad = 0
for m, v in want.items():
    try:
        got = importlib.import_module(m).__version__
    except Exception as e:  # noqa: BLE001
        got = f"import failed: {e!r}"[:120]
    flag = "OK" if str(got).startswith(v) else "MISMATCH"
    bad += flag != "OK"
    print(f"  {m:13s} {got:20s} want {v:10s} {flag}")
import tensordict, transfer_queue  # noqa: F401
print(f"  tensordict    {tensordict.__version__}   transfer_queue importable")
sys.exit(1 if bad else 0)
EOF
    echo "== vLLM in venv-vllm (Day 17's, must stay 0.33.0)"
    $W/venv-vllm/bin/python -c "import vllm; v = vllm.__version__; print('  vllm', v, 'OK' if v.startswith('0.33.0') else 'MISMATCH')" \
        | tee /dev/stderr | grep -q OK || ok=1
    echo "== verl source pin"
    local d
    d=$(git -C "$SRC" rev-parse --short=8 HEAD 2>/dev/null || echo missing)
    echo "  $SRC at $d (want $VERL_SHA) $([ "$d" = "$VERL_SHA" ] && echo OK || echo MISMATCH)"
    [ "$d" = "$VERL_SHA" ] || ok=1
    echo "== data and model"
    for f in $W/data/gsm8k/train.parquet $W/data/gsm8k/test.parquet; do
        [ -s "$f" ] && echo "  $f OK" || { echo "  $f MISSING"; ok=1; }
    done
    ls -d "$HF_HOME"/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/* >/dev/null 2>&1 \
        && echo "  Qwen2.5-0.5B-Instruct in $HF_HOME OK" || { echo "  Qwen2.5-0.5B-Instruct MISSING"; ok=1; }
    echo "== host limits (Appendix B: threads)"
    echo "  cgroup pids.max $(cat /sys/fs/cgroup/pids.max 2>/dev/null || echo ?), cpu.max $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo ?), nproc $(nproc)"
    [ $ok -eq 0 ] && echo "SETUP_VERL CHECK: OK" || echo "SETUP_VERL CHECK: FAILED"
    return $ok
}

if [ "${1:-}" = "--check" ]; then
    check
    exit $?
fi

[ -x $W/venv-vllm/bin/python ] || { echo "venv-vllm missing: run Day 17's setup_vllm.sh first"; exit 1; }
cd $W
# 1. a copy of venv-vllm, so torch / CUDA wheels are not downloaded again
[ -d venv-verl ] || cp -a venv-vllm venv-verl
# 2. the pinned source (on the server, anonymous HTTPS clone)
mkdir -p $W/src
[ -d "$SRC" ] || git clone --depth 1 --branch $VERL_TAG https://github.com/volcengine/verl.git "$SRC"
# 3. verl's runtime dependencies, with everything venv-vllm already has frozen (torch above all)
uv pip freeze --python $W/venv-vllm/bin/python | grep -v -E "^(vllm|-e |.* @ )" > $W/verl_constraints.txt
uv pip install --python "$PY" -c $W/verl_constraints.txt \
    accelerate codetiming datasets dill hydra-core pandas peft pybind11 pylatexenc torchdata \
    "ray[default]==2.60.0" "tensordict>=0.8.0,<=0.10.0,!=0.9.0" math_verify latex2sympy2_extended
# 4. vLLM 0.34.0 (verl v0.10.0 needs it) with torch kept at venv-vllm's version, then TransferQueue
uv pip install --python "$PY" "vllm==0.34.0" "torch==$($W/venv-vllm/bin/python -c 'import torch; print(torch.__version__.split("+")[0])')"
uv pip install --python "$PY" "TransferQueue==0.1.12"
# 5. verl itself, from the pinned clone, without letting pip re-resolve anything
uv pip install --python "$PY" --no-deps "$SRC"
# 6. GSM8K in verl's parquet format (verl's own preprocessing script) and the model
mkdir -p $W/data/gsm8k
[ -s $W/data/gsm8k/train.parquet ] || (cd "$SRC" && HF_HUB_OFFLINE=0 "$PY" examples/data_preprocess/gsm8k.py \
    --local_save_dir $W/data/gsm8k)
HF_HUB_OFFLINE=0 "$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')"
check
