#!/usr/bin/env bash
# Day 17 one-time setup on the GPU server (idempotent: each step is skipped when its result is already there).
#   1. a SEPARATE venv for vLLM (/workspace/venv-vllm, uv, on /venv/main's Python 3.12) so /venv/main's torch stays
#      untouched; vllm==0.33.0 brings its own torch / transformers / triton / flashinfer
#   2. the pinned vLLM source (tag v0.33.0 = 4ba787ec) in /workspace/src/vllm.v0.33.0 for Block 3 (not imported)
#   3. the two ungated models into HF_HOME=/workspace/.hf_home (no token, no account)
#   4. every version written to stdout (the runner's `symbols` stage keeps it in setup_vllm.log)
#     bash experiments/day17_vllm_rollout/setup_vllm.sh            # install what is missing, then print versions
#     bash experiments/day17_vllm_rollout/setup_vllm.sh --check    # install nothing; exit 1 if anything is missing
# Privacy: pip / uv, git and the Hub are reached anonymously; nothing here sends a name, e-mail or token.
set -Eeuo pipefail
VENV=${VENV:-/workspace/venv-vllm}
SRC=${SRC:-/workspace/src}
BASE_PY=${BASE_PY:-/venv/main/bin/python}
export HF_HOME=${HF_HOME:-/workspace/.hf_home}
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
TAG=v0.33.0
SHA=4ba787ec9959e566d3b587a796dff07673324da5
MODELS=(Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct)
CHECK=0
[[ "${1:-}" == --check ]] && CHECK=1
UV=$(command -v uv || echo /usr/local/bin/uv)
missing=0

if [[ -x $VENV/bin/python ]] && "$VENV/bin/python" -c "import vllm, sys; sys.exit(vllm.__version__ != '0.33.0')" 2>/dev/null; then
    echo "SETUP venv: vllm 0.33.0 present in $VENV"
elif [[ $CHECK == 1 ]]; then
    echo "SETUP venv: MISSING ($VENV without vllm 0.33.0)"; missing=1
else
    echo "SETUP venv: creating $VENV (uv $("$UV" --version | cut -d' ' -f2), base $BASE_PY)"
    "$UV" venv --python "$BASE_PY" "$VENV"
    "$UV" pip install --python "$VENV/bin/python" "vllm==0.33.0"
fi

if [[ -d $SRC/vllm.$TAG/.git ]] && [[ $(git -C "$SRC/vllm.$TAG" rev-parse HEAD) == "$SHA" ]]; then
    echo "SETUP source: $SRC/vllm.$TAG at $SHA"
elif [[ $CHECK == 1 ]]; then
    echo "SETUP source: MISSING or not at $SHA"; missing=1
else
    mkdir -p "$SRC"
    rm -rf "$SRC/vllm.$TAG"
    git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$TAG" https://github.com/vllm-project/vllm.git \
        "$SRC/vllm.$TAG"
    got=$(git -C "$SRC/vllm.$TAG" rev-parse HEAD)
    [[ $got == "$SHA" ]] || { echo "SETUP source: tag $TAG is $got, expected $SHA"; exit 1; }
    echo "SETUP source: cloned $TAG at $got"
fi

for m in "${MODELS[@]}"; do
    d=$HF_HOME/hub/models--${m/\//--}
    if [[ -d $d/snapshots ]] && ls "$d"/snapshots/*/model.safetensors >/dev/null 2>&1; then
        echo "SETUP model: $m cached ($(ls "$d/snapshots"))"
    elif [[ $CHECK == 1 ]]; then
        echo "SETUP model: MISSING $m"; missing=1
    else
        HF_HUB_OFFLINE=0 "$VENV/bin/hf" download "$m" --quiet >/dev/null
        echo "SETUP model: downloaded $m ($(ls "$d/snapshots"))"
    fi
done

if [[ $missing == 0 ]]; then
    "$VENV/bin/python" - <<'PY'
import importlib, platform
mods = ["vllm", "torch", "transformers", "triton", "flashinfer", "xgrammar", "nvidia.nccl"]
out = [f"python {platform.python_version()}"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        v = getattr(mod, "__version__", None)
        if m == "torch":
            v = f"{v} (CUDA {mod.version.cuda}, NCCL {'.'.join(map(str, mod.cuda.nccl.version()))})"
        out.append(f"{m} {v}")
    except Exception as e:  # noqa: BLE001
        out.append(f"{m} ? ({type(e).__name__})")
print("SETUP versions: " + "; ".join(out))
PY
    du -sh "$VENV" "$HF_HOME" "$SRC/vllm.$TAG" 2>/dev/null | sed 's/^/SETUP size: /'
fi
echo "SETUP_VLLM: $([[ $missing == 0 ]] && echo PASSED || echo 'FAILED (run without --check to install)')"
exit $missing
