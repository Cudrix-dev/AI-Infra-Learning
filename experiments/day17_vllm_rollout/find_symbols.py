"""Day 17 - file:line of the Block 3 reading stops in the pinned vLLM source checkout (setup_vllm.sh clones it).

    python experiments/day17_vllm_rollout/find_symbols.py --src /workspace/src/vllm.v0.33.0 \
        --installed /workspace/venv-vllm/lib/python3.12/site-packages/vllm

A text search that matches CODE only: comment lines and docstring lines are skipped (Day 16's lesson: a pattern
that also appears in a comment matched the comment, not the call), and a pattern under an owner def/class must lie
inside that owner's body (indentation), not merely after it in the file. Every INSIDE line prints the code it
matched, so a reader can see it is the statement and not a mention. With --installed, every file used here is also
compared byte for byte with the INSTALLED wheel's copy (the code that actually ran in the experiments).
A navigation aid, not proof of a call chain. Exit 1 if anything is not found, the pin differs, or a file differs.
Pin: vLLM v0.33.0 (4ba787ec).
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

PIN = ("v0.33.0", "4ba787ec")

SC = "v1/core/sched/scheduler.py"
KVM = "v1/core/kv_cache_manager.py"
BP = "v1/core/block_pool.py"
KCU = "v1/core/kv_cache_utils.py"
ST = "v1/core/single_type_kv_cache_manager.py"
GW = "v1/worker/gpu_worker.py"
ARG = "engine/arg_utils.py"
SCFG = "config/scheduler.py"
COMP = "config/compilation.py"
VC = "config/vllm.py"
CGU = "v1/worker/gpu/cudagraph_utils.py"
MR = "v1/worker/gpu/model_runner.py"
CORE = "v1/engine/core.py"
ALLM = "v1/engine/async_llm.py"
PS = "v1/engine/parallel_sampling.py"
OP = "v1/engine/output_processor.py"
DTK = "v1/engine/detokenizer.py"
ENVS = "envs.py"
BI = "model_executor/determinism/batch_invariant.py"
SPC = "config/speculative.py"
DM = "v1/spec_decode/draft_model.py"
NG = "v1/spec_decode/ngram_proposer.py"
RS = "v1/sample/rejection_sampler.py"

# (stop, file, [def/class names])
DEFS = [
    (1, SC, ["Scheduler", "schedule", "_preempt_request", "update_from_output"]),
    (1, SCFG, ["SchedulerConfig"]),
    (1, ARG, ["get_batch_defaults"]),
    (2, KVM, ["KVCacheManager", "get_computed_blocks", "allocate_slots", "free"]),
    (2, BP, ["BlockPool", "get_new_blocks", "_maybe_evict_cached_block", "touch", "free_blocks", "cache_full_blocks"]),
    (2, KCU, ["hash_block_tokens", "FreeKVCacheBlockQueue", "prepend_n", "get_request_block_hasher"]),
    (2, ST, ["FullAttentionManager", "free"]),
    (3, GW, ["determine_available_memory", "_compile_or_warm_up_model"]),
    (4, COMP, ["CUDAGraphMode"]),
    (4, VC, ["_set_cudagraph_sizes"]),
    (4, CGU, ["CudaGraphManager", "_init_candidates", "capture", "dispatch", "run_fullgraph"]),
    (4, MR, ["capture_model", "execute_model"]),
    (5, CORE, ["EngineCore", "step", "EngineCoreProc", "run_busy_loop", "process_input_sockets",
               "process_output_sockets"]),
    (5, ALLM, ["generate", "add_request", "_run_output_handler"]),
    (5, PS, ["ParentRequest", "get_child_info"]),
    (5, OP, ["OutputProcessor", "process_outputs"]),
    (5, DTK, ["IncrementalDetokenizer"]),
    (6, BI, ["enable_batch_invariant_mode", "init_batch_invariance", "matmul_persistent", "rms_norm_batch_invariant",
             "log_softmax"]),
    (7, SPC, ["SpeculativeConfig"]),
    (7, DM, ["DraftModelProposer"]),
    (7, NG, ["NgramProposer", "propose"]),
    (7, RS, ["RejectionSampler", "forward"]),
]
# (stop, file, owner def/class or None for the whole file, regex on a CODE line, what it shows)
INSIDE = [
    # Stop 1: one scheduler step
    (1, SC, "schedule", r"while req_index < len\(self\.running\) and token_budget > 0", "running requests first"),
    (1, SC, "schedule", r"if 0 < long_prefill_token_threshold < num_new_tokens", "per-request chunk cap"),
    (1, SC, "schedule", r"self\.adaptive_long_prefill_threshold", "the cap adapts to the queue (new knob)"),
    (1, SC, "schedule", r"preempted_req = self\.running\.pop\(\)", "out of blocks: preempt the NEWEST running"),
    (1, SC, "schedule", r"if not preempted_reqs and", "admit waiting requests only if nobody was preempted"),
    (1, SC, "schedule", r"not self\.scheduler_config\.enable_chunked_prefill", "chunking off: a prompt that does not fit stops the loop"),
    (1, SC, "_preempt_request", r"request\.num_computed_tokens = 0", "recompute preemption: forget the K/V"),
    (1, SC, "_preempt_request", r"self\.waiting\.prepend_request\(request\)", "back to the FRONT of the waiting queue"),
    (1, SCFG, "SchedulerConfig", r"DEFAULT_MAX_NUM_BATCHED_TOKENS: ClassVar\[int\] = ", "fallback budget"),
    (1, SCFG, "SchedulerConfig", r"DEFAULT_MAX_NUM_SEQS: ClassVar\[int\] = ", "fallback max_num_seqs"),
    (1, ARG, "get_batch_defaults", r"UsageContext\.OPENAI_API_SERVER: 2048", "A100 tier: server budget 2048"),
    (1, ARG, None, r"default_max_num_batched_tokens\.get\($", "usage context not in the table -> fallback"),
    # Stop 2: blocks, hashes, prefix hits
    (2, KVM, "get_computed_blocks", r"max_cache_hit_length = request\.num_tokens - 1", "never hit the last token"),
    (2, KVM, "allocate_slots", r"num_tokens_to_cache = min\(", "cache blocks AT ALLOCATION ..."),
    (2, KVM, "allocate_slots", r"self\.coordinator\.cache_blocks\(request, num_tokens_to_cache\)", "... so same-step requests hit"),
    (2, ST, "free", r"self\.block_pool\.free_blocks\(reversed\(", "a request's blocks are freed tail first"),
    (2, BP, "get_new_blocks", r"self\.free_block_queue\.popleft_n\(num_blocks\)", "new blocks from the FRONT"),
    (2, BP, "get_new_blocks", r"self\._maybe_evict_cached_block\(block\)", "reusing a cached block evicts its hash"),
    (2, BP, "touch", r"self\.free_block_queue\.remove\(block\)", "a hit on a free block takes it back"),
    (2, BP, "free_blocks", r"self\.free_block_queue\.prepend_n\(blocks_to_evict_first\)", "unhashed blocks to the FRONT"),
    (2, BP, "free_blocks", r"self\.free_block_queue\.append_n\(blocks_to_evict_last\)", "hashed blocks to the BACK (LRU)"),
    (2, KCU, "hash_block_tokens", r"hash_function\(\(parent_block_hash, curr_block_token_ids_tuple, extra_keys\)\)",
     "hash = f(parent hash, block tokens, extra keys)"),
    (2, ST, "FullAttentionManager", r"if not cached_block:", "stop at the first miss"),
    # Stop 3: how big the KV pool is
    (3, GW, "determine_available_memory", r"self\.model_runner\.profile_run\(", "profiling forward at max batch"),
    (3, GW, "determine_available_memory", r"self\.model_runner\.profile_cudagraph_memory\(\)", "graph memory estimate"),
    (3, GW, "determine_available_memory", r"self\.available_kv_cache_memory_bytes = \(", "requested - non-KV - graphs"),
    (3, KCU, None, r"\"%s KV cache size: %s tokens, \"", "the 'GPU KV cache size' log line"),
    # Stop 4: decode CUDA graphs
    (4, COMP, "CUDAGraphMode", r"FULL_AND_PIECEWISE = \(FULL, PIECEWISE\)", "decode FULL, mixed PIECEWISE"),
    (4, VC, "_set_cudagraph_sizes", r"i for i in \[1, 2, 4\] if i <= max_cudagraph_capture_size", "sizes 1, 2, 4 ..."),
    (4, VC, "_set_cudagraph_sizes", r"range\(8, min\(max_cudagraph_capture_size \+ 1, 256\), 8\)",
     "... then every 8 up to 248 (then every 16)"),
    (4, CGU, "_init_candidates", r"for i in range\(current_range_start, num_tokens \+ 1\):",
     "every size up to a captured size maps to it (padding)"),
    (4, CGU, "capture", r"torch\.cuda\.graph\(", "capture"),
    (4, CGU, "dispatch", r"return BatchExecutionDescriptor\(", "no matching graph -> run eager (NONE)"),
    (4, CGU, "run_fullgraph", r"self\.graphs\[desc\]\.replay\(\)", "replay"),
    (4, GW, "_compile_or_warm_up_model", r"self\.model_runner\.capture_model\(\)", "capture at start-up"),
    # Stop 5: processes, n samples, output path
    (5, CORE, "EngineCoreProc", r"def run_busy_loop", "the engine-core process loop"),
    (5, ALLM, "add_request", r"parent_request = ParentRequest\(request\)", "n > 1: one parent ..."),
    (5, ALLM, "add_request", r"for idx in range\(parent_params\.n\)", "... fans out into n child requests"),
    # Stop 6: batch invariance
    (6, ENVS, None, r"\"VLLM_BATCH_INVARIANT\": lambda", "the switch"),
    (6, BI, "enable_batch_invariant_mode", r"torch\.library\.Library\(\"aten\", \"IMPL\"\)", "re-implements aten ops"),
    (6, BI, "enable_batch_invariant_mode", r"is_device_capability_family\(", "per-architecture kernel choice"),
    (6, VC, None, r"if envs\.VLLM_BATCH_INVARIANT:", "disables a non-invariant fused path"),
    # Stop 7: speculative decoding
    (7, SPC, None, r"^SpeculativeMethod = Literal\[", "the method names (ngram, draft_model, ...)"),
    (7, SPC, "SpeculativeConfig", r"num_speculative_tokens: int = ", "K"),
]
SEARCH = [
    (r"^class AsyncScheduler\b", "async scheduling (schedule step N+1 while N runs)"),
    (r"def _get_local_prefix_cache_hit\(", "the scheduler's prefix-hit helper"),
]


def code_mask(lines: list[str]) -> list[bool]:
    """True for a line of code; False for blank lines, comment lines and docstring lines."""
    out, in_doc, delim = [], False, ""
    for line in lines:
        s = line.strip()
        if in_doc:
            out.append(False)
            if delim in s:
                in_doc = False
            continue
        m = re.match(r'^[rRbBuU]?("""|\'\'\')', s)
        if m:
            delim = m.group(1)
            out.append(False)
            if s.count(delim) == 1:
                in_doc = True
            continue
        out.append(bool(s) and not s.startswith("#"))
    return out


def find_def(lines, mask, name):
    pat = re.compile(rf"^\s*(async\s+)?(def|class)\s+{re.escape(name)}\b")
    for i, line in enumerate(lines):
        if mask[i] and pat.match(line):
            return i
    return None


def body_end(lines, mask, start):
    ind = len(lines[start]) - len(lines[start].lstrip())
    for j in range(start + 1, len(lines)):
        if not mask[j]:
            continue
        s = lines[j].lstrip()
        if len(lines[j]) - len(s) <= ind and not s.startswith((")", "]", "}")):
            return j
    return len(lines)


def git_desc(path: Path) -> str:
    try:
        tag = subprocess.run(["git", "-C", str(path), "describe", "--tags", "--always"], capture_output=True,
                             text=True).stdout.strip()
        sha = subprocess.run(["git", "-C", str(path), "rev-parse", "--short=8", "HEAD"], capture_output=True,
                             text=True).stdout.strip()
        return f"{tag} ({sha})"
    except OSError:
        return "?"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default=f"/workspace/src/vllm.{PIN[0]}")
    ap.add_argument("--installed", default=None, help="the installed vllm package dir, to compare files")
    a = ap.parse_args()
    root = Path(a.src) / "vllm"
    d = git_desc(Path(a.src))
    pin_ok = PIN[1] in d
    print(f"# Day 17 Block 3 symbols\n# vllm {d} at {root} (pin {PIN[0]} {PIN[1]}: {'OK' if pin_ok else 'MISMATCH'})\n")
    cache = {}

    def load(f):
        if f not in cache:
            p = root / f
            ls = p.read_text(errors="replace").splitlines() if p.exists() else None
            cache[f] = (ls, code_mask(ls) if ls is not None else None)
        return cache[f]

    missing = 0
    for stop, f, names in DEFS:
        ls, mask = load(f)
        for n in names:
            i = find_def(ls, mask, n) if ls is not None else None
            print(f"Stop {stop}  vllm/{f}:{i + 1 if i is not None else '(not found)'}  def/class {n}")
            missing += i is None
    print()
    for stop, f, owner, pat, what in INSIDE:
        ls, mask = load(f)
        hit = None
        if ls is not None:
            if owner is None:
                lo, hi = 0, len(ls)
            else:
                lo = find_def(ls, mask, owner)
                hi = body_end(ls, mask, lo) if lo is not None else None
            if lo is not None:
                rx = re.compile(pat)
                hit = next((j for j in range(lo, hi) if mask[j] and rx.search(ls[j])), None)
        code = ls[hit].strip()[:90] if hit is not None else ""
        print(f"Stop {stop}  vllm/{f}:{hit + 1 if hit is not None else '(not found)'}  {what}  | {code}")
        missing += hit is None
    print()
    for pat, what in SEARCH:
        rx = re.compile(pat)
        hits = []
        for p in sorted(root.rglob("*.py")):
            ls = p.read_text(errors="replace").splitlines()
            mask = code_mask(ls)
            j = next((j for j, line in enumerate(ls) if mask[j] and rx.search(line)), None)
            if j is not None:
                hits.append(f"vllm/{p.relative_to(root).as_posix()}:{j + 1}")
        print(f"SEARCH {what}: {len(hits)} files; first {hits[:3]}")
        missing += not hits
    differ = 0
    if a.installed:
        inst = Path(a.installed)
        files = sorted({f for _, f, _ in DEFS} | {f for _, f, *_ in INSIDE})
        for f in files:
            s, i = root / f, inst / f
            same = i.exists() and hashlib.sha256(s.read_bytes()).digest() == hashlib.sha256(i.read_bytes()).digest()
            differ += not same
            if not same:
                print(f"DIFFERS vllm/{f}: the installed copy is not the pinned source")
        print(f"\nINSTALLED: {len(files) - differ}/{len(files)} files identical to the pinned source ({inst})")
    print(f"\nSYMBOLS: {missing} not found, {0 if pin_ok else 1} pin mismatches, {differ} files differ from the wheel")
    sys.exit(1 if (missing or not pin_ok or differ) else 0)


if __name__ == "__main__":
    main()
