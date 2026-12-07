"""Day 18 - file:line of the Block 3 reading stops in the pinned verl and vLLM source checkouts.

    /workspace/venv-verl/bin/python experiments/day18_ppo_loss/find_symbols.py \
        --verl-src /workspace/src/verl.v0.10.0 --vllm-src /workspace/src/vllm.v0.33.0 \
        --verl-installed /workspace/venv-verl/lib/python3.12/site-packages/verl \
        --vllm-installed /workspace/venv-vllm/lib/python3.12/site-packages/vllm

A text search that matches CODE only (Day 16's lesson): comment and docstring lines are skipped, and a pattern under
an owner def/class must lie inside that owner's body (indentation). Every INSIDE line prints the code it matched.
With --*-installed, every file used here is compared byte for byte with the installed copy (the code that ran: verl
in venv-verl for verl_step.sh; vLLM 0.33.0 in venv-vllm for rollout_bench.py). A navigation aid, not proof of a call
chain. Exit 1 if anything is not found, a pin differs, or a file differs.
Pins: verl v0.10.0 (769b3e60), vLLM v0.33.0 (4ba787ec).
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

PINS = {"verl": ("v0.10.0", "769b3e60"), "vllm": ("v0.33.0", "4ba787ec")}

AL = "verl:experimental/agent_loop/agent_loop.py"
UM = "verl:utils/model.py"
PAD = "verl:workers/utils/padding.py"
FS = "verl:workers/engine/fsdp/transformer_impl.py"
TF = "verl:utils/torch_functional.py"
CA = "verl:trainer/ppo/core_algos.py"
LO = "verl:workers/utils/losses.py"
TB = "verl:trainer/ppo/v1/trainer_base.py"
TU = "verl:trainer/ppo/trainer_utils.py"
RC = "verl:trainer/ppo/rollout_corr_helper.py"
RCFG = "verl:workers/config/rollout.py"
VAS = "verl:workers/rollout/vllm_rollout/vllm_async_server.py"
MP = "verl:trainer/main_ppo.py"
CP = "verl:trainer/constants_ppo.py"
VMC = "vllm:config/model.py"
VS = "vllm:v1/sample/sampler.py"
VTK = "vllm:v1/sample/ops/topk_topp_sampler.py"
VS2 = "vllm:v1/worker/gpu/sample/sampler.py"

# (stop, file, [def/class names])
DEFS = [
    (1, AL, ["_postprocess"]),
    (1, UM, ["compute_position_id_with_mask"]),
    (1, PAD, ["left_right_2_no_padding", "no_padding_2_padding"]),
    (2, TF, ["logprobs_from_logits"]),
    (3, CA, ["agg_loss"]),
    (3, FS, ["forward_backward_batch"]),
    (3, LO, ["ppo_loss"]),
    (4, CA, ["compute_policy_loss_vanilla", "get_policy_loss_fn"]),
    (5, TB, ["_compute_old_log_prob"]),
    (5, RC, ["compute_rollout_correction_weights", "compute_rollout_correction_and_add_to_batch"]),
    (5, VS, ["Sampler", "forward", "sample"]),
    (6, CA, ["kl_penalty", "kl_penalty_forward"]),
    (7, CA, ["compute_grpo_outcome_advantage"]),
    (8, TB, ["_step_once", "_compute_ref_log_prob", "_compute_advantage", "_update_actor"]),
    (9, MP, ["TaskRunnerV1"]),
    (9, CP, ["available_physical_cores"]),
]
# (stop, file, owner def/class or None for the whole file, regex on a CODE line, what it shows)
INSIDE = [
    # Stop 1: the batch layout
    (1, AL, None, r'padding_side="left"', "prompts are LEFT-padded"),
    (1, AL, None, r'padding_side="right"', "responses are RIGHT-padded"),
    (1, AL, None, r'response_mask = response_mask_output\["input_ids"\] \* response_output\["attention_mask"\]',
     "response_mask = trained-turn mask x not-padding (tool tokens 0)"),
    (1, UM, "compute_position_id_with_mask", r"torch\.clip\(torch\.cumsum\(mask, dim=-1\) - 1, min=0",
     "position_ids = cumsum(attention_mask) - 1, clamped"),
    # Stop 2: log-probs, the shift, the temperature
    (2, FS, None, r'temperature = micro_batch\["temperature"\]', "the actor scores at the ROLLOUT temperature"),
    (2, FS, None, r"input_ids_rmpad_rolled = torch\.roll\(input_ids_rmpad, shifts=-1, dims=1\)",
     "the one-token shift on packed (unpadded) ids"),
    # Stop 3: aggregation and the global normalizers
    (3, CA, "agg_loss", r"loss = verl_F\.masked_sum\(loss_mat, loss_mask\) / batch_num_tokens \* dp_size",
     "token-mean: GLOBAL token count, times dp_size"),
    (3, CA, "agg_loss", r"loss_scale_factor = horizon", "Dr. GRPO default: horizon = PADDED width (set it!)"),
    (3, FS, "forward_backward_batch", r'batch_num_tokens = data\["loss_mask"\]\.sum\(\)',
     "tokens of the whole mini-batch on this rank ..."),
    (3, FS, "forward_backward_batch", r"torch\.distributed\.all_reduce\(", "... summed over DP ranks"),
    (3, LO, "ppo_loss", r'config\.global_batch_info\["batch_num_tokens"\] = data\["batch_num_tokens"\]',
     "handed to agg_loss through config.global_batch_info"),
    # Stop 4: the clipped surrogate
    (4, CA, "compute_policy_loss_vanilla", r"negative_approx_kl = torch\.clamp\(negative_approx_kl, min=-20\.0",
     "log r clamped to [-20, 20]"),
    (4, CA, "compute_policy_loss_vanilla", r"pg_losses2 = -advantages \* torch\.clamp\(", "clip(r, 1-eps_lo, 1+eps_hi)"),
    (4, CA, "compute_policy_loss_vanilla", r"pg_clipfrac = verl_F\.masked_mean\(torch\.gt\(pg_losses2, pg_losses1\)",
     "clipfrac = share of tokens where the clipped term wins"),
    (4, CA, "compute_policy_loss_vanilla", r"clip_pg_losses2 = torch\.min\(pg_losses3, clip_pg_losses1\)",
     "dual clip for A < 0: at most -A * c"),
    (4, CA, "compute_policy_loss_vanilla", r"pg_losses = pg_losses \* rollout_is_weights",
     "w multiplies the per-token loss (outside the clip)"),
    # Stop 5: pi_old, mu and w
    (5, TB, "_compute_old_log_prob", r'data\["old_log_probs"\] = data\.pop\("rollout_log_probs"\)',
     "bypass mode: pi_old := mu (the mu-as-old pattern, on purpose)"),
    (5, TB, "_compute_old_log_prob", r'"temperature": self\.config\.actor_rollout_ref\.rollout\.temperature',
     "pi_old recomputed at the rollout temperature ..."),
    (5, TB, "_compute_old_log_prob", r'data\["old_log_probs"\] = response_from_nested\(data\.pop\("log_probs"\)',
     "... once per batch, before any update"),
    (5, TB, "_compute_advantage", r"compute_rollout_correction_and_add_to_batch\(data, rollout_corr_config\)",
     "w computed once per batch (adv phase)"),
    (5, RC, "compute_rollout_correction_weights", r"raw_rollout_is_weights: torch\.Tensor = torch\.exp\(log_ratio_safe\)",
     "w = exp(log pi_old - log mu)"),
    (5, RC, "compute_rollout_correction_weights",
     r"rollout_is_weights = raw_rollout_is_weights\.clamp\(max=rollout_is_threshold_upper\)", "TIS: min(w, C)"),
    (5, RC, None, r"rollout_is_weights = rollout_is_weights\.detach\(\)", "w carries no gradient"),
    (5, LO, "ppo_loss", r"old_logprobs_mismatch = \(\(log_prob\.float\(\) != old_log_prob\.float\(\)\) & response_mask\)",
     "metric: tokens where pi_theta != pi_old bitwise"),
    (5, RCFG, None, r'logprobs_mode: Optional\[str\] = "processed_logprobs"', "verl asks vLLM for PROCESSED log-probs"),
    (5, VAS, None, r'"logprobs_mode": self\.config\.logprobs_mode', "... and passes it to the engine"),
    (5, VMC, None, r'logprobs_mode: LogprobsMode = "raw_logprobs"', "vLLM's own default is RAW"),
    (5, VS, "forward", r'if logprobs_mode == "raw_logprobs":', "raw: log-softmax of the logits BEFORE temperature"),
    (5, VS, "sample", r"logits = self\.apply_temperature\(", "temperature, then the random sampler ..."),
    (5, VTK, None, r'elif self\.logprobs_mode == "processed_logprobs":', "... processed: log-probs after temperature"),
    (5, VS2, None, r"skip_top_k_top_p=True", "V2 runner: processed log-probs skip top-k/top-p"),
    # Stop 6: KL
    (6, CA, "kl_penalty_forward", r'if kl_penalty in \("low_var_kl", "k3"\):', "low_var_kl is k3 ..."),
    (6, CA, "kl_penalty_forward", r"return torch\.clamp\(kld, min=-10, max=10\)", "... clamped to [-10, 10]"),
    (6, LO, "ppo_loss", r"kld = kl_penalty\(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=config\.kl_loss_type\)",
     "KL as a loss term (use_kl_loss), same aggregation"),
    # Stop 7: GRPO
    (7, CA, "compute_grpo_outcome_advantage", r"id2std\[idx\] = torch\.tensor\(1\.0\)", "a group of 1: mean 0, std 1"),
    (7, CA, "compute_grpo_outcome_advantage", r"id2std\[idx\] = torch\.std\(scores_tensor\)", "UNBIASED std"),
    (7, CA, "compute_grpo_outcome_advantage",
     r"scores\[i\] = \(scores\[i\] - id2mean\[index\[i\]\]\) / \(id2std\[index\[i\]\] \+ epsilon\)", "(s - mean) / (std + eps)"),
    (7, TU, None, r"advantages, returns = core_algos\.compute_grpo_outcome_advantage\(", "called by attribute"),
    # Stop 8: one step
    (8, TB, "_step_once", r'with marked_timer\("gen", timing_raw', "gen (vLLM, agent loop)"),
    (8, TB, "_step_once", r'with marked_timer\("old_log_prob", timing_raw', "old_log_prob (actor, no grad)"),
    (8, TB, "_step_once", r'with marked_timer\("ref", timing_raw', "ref (reference policy)"),
    (8, TB, "_step_once", r'with marked_timer\("adv", timing_raw', "adv (GRPO + rollout correction)"),
    (8, TB, "_step_once", r'with marked_timer\("update_actor", timing_raw', "update_actor (mini-batches)"),
    # Stop 9: the thread trap
    (9, MP, "TaskRunnerV1", r'os\.environ\["OMP_NUM_THREADS"\] = value', "OMP threads = physical cores in the mask"),
    (9, CP, "available_physical_cores", r"available_cpus = os\.sched_getaffinity\(0\)", "... from the affinity mask"),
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


def git_short(path: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short=8", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or "?"
    except OSError:
        return "?"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verl-src", default="/workspace/src/verl.v0.10.0")
    ap.add_argument("--vllm-src", default="/workspace/src/vllm.v0.33.0")
    ap.add_argument("--verl-installed", default=None)
    ap.add_argument("--vllm-installed", default=None)
    a = ap.parse_args()
    roots = {"verl": Path(a.verl_src) / "verl", "vllm": Path(a.vllm_src) / "vllm"}
    srcs = {"verl": Path(a.verl_src), "vllm": Path(a.vllm_src)}
    pin_bad = 0
    print("# Day 18 Block 3 symbols")
    for k, (tag, sha) in PINS.items():
        got = git_short(srcs[k])
        ok = got == sha
        pin_bad += not ok
        print(f"# {k} {tag} at {roots[k]}: HEAD {got} (pin {sha}: {'OK' if ok else 'MISMATCH'})")
    print()
    cache = {}

    def load(f):
        if f not in cache:
            pkg, rel = f.split(":", 1)
            p = roots[pkg] / rel
            ls = p.read_text(errors="replace").splitlines() if p.exists() else None
            cache[f] = (ls, code_mask(ls) if ls is not None else None)
        return cache[f]

    def label(f):
        pkg, rel = f.split(":", 1)
        return f"{pkg}/{rel}"

    missing = 0
    for stop, f, names in DEFS:
        ls, mask = load(f)
        for n in names:
            i = find_def(ls, mask, n) if ls is not None else None
            print(f"Stop {stop}  {label(f)}:{i + 1 if i is not None else '(not found)'}  def/class {n}")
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
        print(f"Stop {stop}  {label(f)}:{hit + 1 if hit is not None else '(not found)'}  {what}  | {code}")
        missing += hit is None
    differ, n_files = 0, 0
    for pkg, inst in (("verl", a.verl_installed), ("vllm", a.vllm_installed)):
        if not inst:
            continue
        files = sorted({f.split(":", 1)[1] for _, f, *_ in DEFS + INSIDE if f.startswith(pkg + ":")})
        for rel in files:
            s, i = roots[pkg] / rel, Path(inst) / rel
            same = i.exists() and hashlib.sha256(s.read_bytes()).digest() == hashlib.sha256(i.read_bytes()).digest()
            n_files += 1
            differ += not same
            if not same:
                print(f"DIFFERS {pkg}/{rel}: the installed copy is not the pinned source")
        print(f"\nINSTALLED {pkg}: {len(files)} files compared with {inst}")
    print(f"\nSYMBOLS: {missing} not found, {pin_bad} pin mismatches, {differ}/{n_files} files differ from the "
          f"installed copies")
    sys.exit(1 if (missing or pin_bad or differ) else 0)


if __name__ == "__main__":
    main()
