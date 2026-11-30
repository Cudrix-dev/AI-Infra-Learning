"""Day 16 - file:line of the Block 3 reading stops, in the INSTALLED torch and in pinned source checkouts of vLLM, verl
and OpenRLHF (setup_sources.sh clones them; none of them is installed or imported).

    python experiments/day16_weight_sync/find_symbols.py                        # torch from this python, --src /workspace/src
    python experiments/day16_weight_sync/find_symbols.py --src /workspace/src --repos torch,vllm

A text search: `def`/`class` lines, then the first line matching a pattern after a given def (or in the whole file),
then a repository-wide search for a few names whose file moves between versions. A navigation aid, not proof of a
call chain. The GUIDE's line numbers come from this script on the pins below. Exit code 1 if anything is not found.
Pins: torch 2.14.1 (installed wheel), vLLM v0.33.0 (4ba787ec), verl v0.9.1 (1876b06d), OpenRLHF v0.11.2 (17fd4a79).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

PINS = {"vllm": ("v0.33.0", "4ba787ec"), "verl": ("v0.9.1", "1876b06d"), "openrlhf": ("v0.11.2", "17fd4a79")}

# ---------------------------------------------------------------------------------------------- torch (Stops 1-3)
SD = "distributed/checkpoint/state_dict.py"
SDU = "distributed/_state_dict_utils.py"
DT = "distributed/tensor/_api.py"
FS = "distributed/fsdp/_fully_shard/_fully_shard.py"
RED = "multiprocessing/reductions.py"
CU = "cuda/__init__.py"
# ---------------------------------------------------------------------------------------------- vLLM (Stops 4-6)
LL = "model_executor/models/llama.py"
MU = "model_executor/models/utils.py"
LIN = "model_executor/layers/linear.py"
VPE = "model_executor/layers/vocab_parallel_embedding.py"
GW = "v1/worker/gpu_worker.py"
CORE = "v1/engine/core.py"
ALLM = "v1/engine/async_llm.py"
NCE = "distributed/weight_transfer/nccl_engine.py"
PT = "distributed/weight_transfer/packed_tensor.py"
LLM = "entrypoints/llm.py"
# ---------------------------------------------------------------------------------------------- verl (Stop 7)
VTI = "workers/engine/fsdp/transformer_impl.py"
CEB = "checkpoint_engine/base.py"
BWT = "workers/rollout/vllm_rollout/bucketed_weight_transfer.py"
NCK = "checkpoint_engine/nccl_checkpoint_engine.py"
FU = "utils/fsdp_utils.py"
# ---------------------------------------------------------------------------------------------- OpenRLHF (Stop 7)
PA = "trainer/ray/ppo_actor.py"
VW = "trainer/ray/vllm_worker_wrap.py"
DU = "utils/distributed_util.py"
VE = "trainer/ray/vllm_engine.py"

DEFS = [
    ("torch", SD, ["StateDictOptions", "get_model_state_dict", "set_model_state_dict"]),
    ("torch", SDU, ["_iterate_state_dict", "_gather_state_dict", "_offload_state_dict_to_cpu"]),
    ("torch", DT, ["to_local", "redistribute", "full_tensor"]),
    ("torch", FS, ["fully_shard", "unshard", "reshard"]),
    ("torch", RED, ["SharedCache", "rebuild_cuda_tensor", "reduce_tensor", "reduce_storage"]),
    ("torch", CU, ["ipc_collect"]),
    ("vllm", LL, ["LlamaModel", "LlamaForCausalLM", "load_weights"]),
    ("vllm", MU, ["AutoWeightsLoader"]),
    ("vllm", LIN, ["QKVParallelLinear", "MergedColumnParallelLinear"]),
    ("vllm", VPE, ["tie_weights"]),
    ("vllm", GW, ["init_weight_transfer_engine", "update_weights"]),
    ("vllm", CORE, ["reset_prefix_cache", "sleep", "wake_up", "pause_generation"]),
    ("vllm", ALLM, ["pause_generation"]),
    ("vllm", NCE, ["receive_weights"]),
    ("vllm", PT, ["packed_nccl_broadcast_producer"]),
    ("vllm", LLM, ["reset_prefix_cache", "sleep"]),
    ("verl", VTI, ["get_per_tensor_param"]),
    ("verl", CEB, ["CheckpointEngineManager", "update_weights"]),
    ("verl", BWT, ["rebuild_ipc"]),
    ("verl", NCK, ["send_weights"]),
    ("openrlhf", PA, ["broadcast_to_vllm", "_broadcast_param", "_handle_cuda_ipc"]),
    ("openrlhf", VW, ["init_process_group", "update_weight", "update_weight_cuda_ipc"]),
    ("openrlhf", DU, ["stateless_init_process_group"]),
    ("openrlhf", VE, ["reset_prefix_cache"]),
]
# (repo, file, owner def or None for the whole file, regex, what the line shows)
INSIDE = [
    # Stop 1: who holds what, and the full gather
    ("torch", SD, "StateDictOptions", r"full_state_dict: bool = False", "option: gather to full tensors"),
    ("torch", SD, "StateDictOptions", r"cpu_offload: bool = False", "option: offload to CPU (rank 0 only)"),
    ("torch", SD, "StateDictOptions", r"broadcast_from_rank0: bool = False", "option (set_*): load on rank 0, broadcast"),
    ("torch", SD, None, r"ranks_only", "cpu_offload + full_state_dict -> ranks_only=(0,)"),
    ("torch", SDU, "_iterate_state_dict", r"ranks_only", "non-listed ranks drop the gathered tensor"),
    ("torch", SDU, "_gather_state_dict", r"full_tensor\(\)|redistribute\(", "DTensor -> full tensor"),
    ("torch", DT, "full_tensor", r"redistribute\(", "full_tensor = redistribute to Replicate + to_local"),
    # Stop 3: CUDA IPC
    ("torch", RED, "reduce_tensor", r"_share_cuda_\(\)", "the IPC handle of the tensor's whole allocation block"),
    ("torch", RED, "reduce_tensor", r"ref_counter", "a ref counter the consumer decrements on release"),
    ("torch", RED, "rebuild_cuda_tensor", r"_new_shared_cuda\(", "open the handle in the consumer"),
    ("torch", CU, "ipc_collect", r"_ipc_collect\(\)", "free blocks whose consumers released them"),
    # Stop 4: vLLM's loader
    ("vllm", LL, "LlamaModel", r"orig_to_new_stacked=\{", "the (original -> fused, shard id) table"),
    ("vllm", LL, "LlamaModel", r'"\.q_proj": \("\.qkv_proj", "q"\)', "q -> qkv_proj shard 'q'"),
    ("vllm", LL, "LlamaForCausalLM", r"packed_modules_mapping = \{", "which fused modules exist"),
    ("vllm", LL, "LlamaForCausalLM", r"tie_word_embeddings", "the tied head"),
    ("vllm", LIN, "QKVParallelLinear", r"def weight_loader\(", "loaded_shard_id -> row offset"),
    ("vllm", LIN, "QKVParallelLinear", r"loaded_shard_id == \"q\"", "q rows start at 0"),
    # Stop 5: vLLM's update RPCs and engine state
    ("vllm", CORE, "pause_generation", r"\"abort\"|'abort'", "pause modes"),
    ("vllm", CORE, "pause_generation", r"clear_cache: bool = True", "pause clears the cache by default"),
    ("vllm", CORE, None, r"_weight_version", "the engine's weight version"),
    ("vllm", NCE, "receive_weights", r"broadcast", "one broadcast per (packed) bucket or tensor"),
    # Stop 7: the frameworks
    ("verl", VTI, "get_per_tensor_param", r"\.full_tensor\(\) if isinstance", "per-tensor gather, a generator"),
    ("verl", CEB, "update_weights", r"abort|pause", "abort / pause the rollout first"),
    ("verl", CEB, "update_weights", r"resume", "resume afterwards"),
    ("verl", BWT, None, r"reduce_tensor\(", "the bucket's IPC handle, made once"),
    ("verl", BWT, None, r"ipc_collect\(\)", "release IPC memory"),
    ("verl", FU, None, r"get_model_state_dict\(", "DCP full state dict"),
    ("openrlhf", PA, "broadcast_to_vllm", r"reset_prefix_cache", "prefix cache reset"),
    ("openrlhf", PA, "_broadcast_param", r"broadcast\(", "one broadcast per tensor"),
    ("openrlhf", VW, "update_weight_cuda_ipc", r"list_args\[6\]", "patch the device index in the IPC args"),
    ("openrlhf", VW, "update_weight", r"broadcast\(", "receiver side of the broadcast"),
]
# repository-wide: files that move between versions (read-only pointers for later days)
SEARCH = [
    ("verl", r"rollout_is_threshold|rollout_is\b|tis_imp_ratio_cap", "rollout importance-sampling correction (Day 15 ratio)"),
    ("openrlhf", r"vllm_is_truncated_threshold|enable_vllm_is_correction|vllm_kl", "rollout/trainer mismatch correction"),
    ("vllm", r"def collective_rpc\(", "the RPC every update_weights call goes through"),
]


def find_def(lines, name):
    pat = re.compile(rf"^\s*(async\s+)?(def|class)\s+{re.escape(name)}\b")
    for i, line in enumerate(lines):
        if pat.match(line):
            return i
    return None


def git_desc(path: Path) -> str:
    try:
        tag = subprocess.run(["git", "-C", str(path), "describe", "--tags", "--always"], capture_output=True, text=True).stdout.strip()
        sha = subprocess.run(["git", "-C", str(path), "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()
        return f"{tag} ({sha})"
    except OSError:
        return "?"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default="/workspace/src")
    ap.add_argument("--torch", default=None, help="torch package dir (default: import torch)")
    ap.add_argument("--repos", default="torch,vllm,verl,openrlhf")
    a = ap.parse_args()
    roots = {}
    if a.torch:
        roots["torch"] = Path(a.torch)
    else:
        import torch

        roots["torch"] = Path(torch.__file__).parent
    src = Path(a.src)
    roots["vllm"] = src / f"vllm.{PINS['vllm'][0]}" / "vllm"            # setup_sources.sh: <repo>.<tag>/
    roots["verl"] = src / f"verl.{PINS['verl'][0]}" / "verl"
    roots["openrlhf"] = src / f"OpenRLHF.{PINS['openrlhf'][0]}" / "openrlhf"
    want = set(a.repos.split(","))
    print("# Day 16 Block 3 symbols")
    bad_pin = 0
    for r in sorted(want):
        if r == "torch":
            v = (roots["torch"] / "version.py")
            m = re.search(r"__version__ = '([^']+)'", v.read_text()) if v.exists() else None
            g = re.search(r"git_version = '([^']+)'", v.read_text()) if v.exists() else None
            print(f"# torch {m.group(1) if m else '?'} git {g.group(1)[:8] if g else '?'} at {roots['torch']}")
        else:
            d = git_desc(roots[r].parent)
            tag, sha = PINS[r]
            ok = sha in d
            bad_pin += not ok
            print(f"# {r} {d} at {roots[r]} (pin {tag} {sha}: {'OK' if ok else 'MISMATCH'})")
    print()
    missing = 0
    cache = {}

    def lines_of(repo, f):
        key = (repo, f)
        if key not in cache:
            p = roots[repo] / f
            cache[key] = p.read_text(errors="replace").splitlines() if p.exists() else None
        return cache[key]

    for repo, f, names in DEFS:
        if repo not in want:
            continue
        ls = lines_of(repo, f)
        for n in names:
            i = find_def(ls, n) if ls is not None else None
            print(f"{repo}/{f}:{i + 1 if i is not None else '(not found)'}  def/class {n}")
            missing += i is None
    print()
    for repo, f, owner, pat, what in INSIDE:
        if repo not in want:
            continue
        ls = lines_of(repo, f)
        hit = None
        if ls is not None:
            start = 0 if owner is None else find_def(ls, owner)
            if start is not None:
                rx = re.compile(pat)
                for j in range(start, len(ls)):
                    if rx.search(ls[j]):
                        hit = j
                        break
        print(f"{repo}/{f}:{hit + 1 if hit is not None else '(not found)'}  {what}")
        missing += hit is None
    print()
    for repo, pat, what in SEARCH:
        if repo not in want:
            continue
        rx = re.compile(pat)
        hits = []
        for p in sorted(roots[repo].rglob("*.py")):
            for j, line in enumerate(p.read_text(errors="replace").splitlines()):
                if rx.search(line):
                    hits.append(f"{repo}/{p.relative_to(roots[repo]).as_posix()}:{j + 1}")
                    break
        print(f"SEARCH {what}: {len(hits)} files; first {hits[:4]}")
        missing += not hits
    print(f"\nSYMBOLS: {missing} not found, {bad_pin} pin mismatches")
    sys.exit(1 if (missing or bad_pin) else 0)


if __name__ == "__main__":
    main()
