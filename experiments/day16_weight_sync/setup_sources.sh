#!/usr/bin/env bash
# Day 16: shallow source checkouts of the libraries Block 3 reads, at the pinned tags. Read-only: nothing is
# installed, nothing is imported, the venv's torch is untouched.
#   bash experiments/day16_weight_sync/setup_sources.sh [/workspace/src]
set -Eeuo pipefail
SRC=${1:-/workspace/src}
mkdir -p "$SRC"
clone() {  # url dir tag sha-prefix
    local url=$1 dir=$2 tag=$3 sha=$4
    if [[ ! -d "$SRC/$dir/.git" ]]; then
        git clone --quiet --depth 1 --branch "$tag" "$url" "$SRC/$dir"
    fi
    local got
    got=$(git -C "$SRC/$dir" rev-parse HEAD)
    if [[ "$got" != "$sha"* ]]; then
        echo "PIN MISMATCH: $dir at $got, expected $tag = $sha" >&2
        return 1
    fi
    echo "$dir $tag $got"
}
clone https://github.com/vllm-project/vllm.git vllm.v0.33.0 v0.33.0 4ba787ec
clone https://github.com/volcengine/verl.git verl.v0.9.1 v0.9.1 1876b06d
clone https://github.com/OpenRLHF/OpenRLHF.git OpenRLHF.v0.11.2 v0.11.2 17fd4a79
echo "SOURCES: ready in $SRC"
