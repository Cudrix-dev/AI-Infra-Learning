"""Day 16 - tables from one run session's JSON files into summary.md (GUIDE Block 4).

    python experiments/day16_weight_sync/summarize.py outputs/day16_weight_sync/session_<run-id>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

MiB = 2**20


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def table(head, rows) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def ms(x) -> str:
    return "" if x is None else f"{x * 1e3:.1f}"


def main() -> int:
    s = Path(sys.argv[1])
    md = [f"# Day 16 summary: {s.name}", ""]
    for stem in ("semantic", "semantic_small", "semantic_keep"):
        md += semantic_section(stem, load(s / f"{stem}.json"))
    md += rest(s)
    (s / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
    print("SUMMARY: done")
    return 0


def semantic_section(stem: str, sem) -> list[str]:
    md = []
    if sem:
        a = sem["args"]
        md += [f"## {stem} (size S, fine-tune {a['ft_steps']} steps at lr {a.get('ft_lr') or a['lr']}, pause mode "
               f"{a['mode']}) [measured]", "", f"pretrain: {sem.get('pretrain')}", ""]
        v = sem.get("bf16_visibility")
        if v:
            md += [f"update v0 -> v1: {v['fp32_changed']:.2%} of FP32 elements changed, {v['bf16_changed']:.2%} of "
                   f"their BF16 casts; {len(v['tensors_unchanged_in_bf16'])} tensors identical in BF16", ""]
        md += ["### Power curve (trainer v_k vs v0 on the eval prompts)", ""]
        md += table(["fine-tune steps", "prompts changed", "tokens changed", "mean abs dlogp", "max abs dlogp"],
                    [[r["ft_steps"], f"{r['prompts_changed']}/{r['n']}", r["tokens_changed"],
                      f"{r['mean_abs_dlogp_on_v0_path']:.3f}", f"{r['max_abs_dlogp_on_v0_path']:.3f}"]
                     for r in sem.get("power_curve", [])])
        md += ["### Cases", ""]
        rows = []
        for c in sem.get("cases", []):
            rows.append([c["key"], ", ".join(c["failed"]) or "-", c["verdict"], c.get("greedy_alone", ""),
                         f"{c['greedy_E']['identical']}/{c['greedy_E']['n']}", f"{c['greedy_F']['identical']}/{c['greedy_F']['n']}",
                         f"{c['logprob']['max_abs']:.4f}", ms(c["phases"].get("sync.e2e"))])
        md += table(["case", "failed checks", "verdict", "greedy alone caught it", "greedy_E identical", "greedy_F identical",
                     "max abs dlogp", "e2e ms"], rows)
        g = sem.get("logprob_gap")
        if g:
            md += ["### Log-prob gap, same weights (clean case)", ""]
            md += table(["pair", "mean", "mean abs", "p99 abs", "max abs"],
                        [[k, f"{g[k]['mean']:+.5f}", f"{g[k]['mean_abs']:.5f}", f"{g[k]['p99_abs']:.5f}", f"{g[k]['max_abs']:.5f}"]
                         for k in ("fp32_vs_engine", "bf16_autocast_vs_engine", "fp32_vs_bf16_autocast")])
            md += [f"ratio min {g['ratio_min']:.4f} max {g['ratio_max']:.4f}; outside [0.8, 1.2] "
                   f"{g['ratio_frac_outside_0.8_1.2']:.4%}; argmax flips {g['argmax_flips']}/{g['positions']}; "
                   f"near-tie positions {g['near_tie_positions']}", ""]
        if sem.get("inflight"):
            md += ["### In-flight requests during an update", ""]
            md += table(["mode", "pause ms", "drain steps", "update e2e ms", "aborted", "kept", "notes"],
                        [[r["mode"], ms(r["pause_s"]), r["drain_steps"], ms(r["update_e2e_s"]), r["aborted"], r["kept"],
                          r.get("versions") or (f"wasted {r['wasted_tokens']} tokens" if "wasted_tokens" in r else
                                                f"kept vs fresh v2 differ {r.get('kept_vs_fresh_v2_differ')}/8")]
                         for r in sem["inflight"]])
    return md


def rest(s: Path) -> list[str]:
    md = []
    timing = sorted(s.glob("timing_*.json")) + sorted(s.glob("bucket_*.json"))
    if timing:
        md += ["## Timing stage: median ms per phase [measured]", ""]
        phases = ["sync.pause", "sync.gather", "sync.cast", "sync.pack", "sync.d2h", "sync.h2d", "sync.nccl", "sync.load",
                  "sync.wait", "sync.reset", "sync.finish", "sync.e2e"]
        rows = []
        for p in timing:
            t = load(p)
            if not t:
                continue
            nb = t["n_params"] * 2
            for kind, v in t.get("transports", {}).items():
                sm = v["summary"]
                e2e = sm.get("sync.e2e", {}).get("median")
                rows.append([p.stem.removeprefix("timing_"), kind, f"{nb / MiB:.0f}"] +
                            [ms(sm.get(k, {}).get("median")) for k in phases] +
                            [f"{nb / e2e / 1e9:.2f}" if e2e else ""])
        md += table(["run", "transport", "MiB"] + [k.removeprefix("sync.") for k in phases] + ["GB/s e2e"], rows)
        md += ["## Memory budget [measured]", ""]
        rows = []
        for p in timing:
            t = load(p)
            if not t:
                continue
            for r, b in enumerate(t.get("trainer_memory", [])):
                rows.append([p.stem.removeprefix("timing_"), f"trainer rank {r}", f"{b['params_mib']:.0f}", f"{b['grads_mib']:.0f}",
                             f"{b['optim_state_mib']:.0f}", f"{b['fwd_bwd_peak_above_params_mib']:.0f}", f"{b['reserved_mib']:.0f}", ""])
            for kind, v in t.get("transports", {}).items():
                e = v["engine_memory"]
                smi = "; ".join(f"pid {a['pid']} GPU{a['gpu']} {a['used_mib']:.0f}" for a in v.get("nvidia_smi", []))
                rows.append([p.stem.removeprefix("timing_"), f"engine ({kind}, {e['device']})", f"{e['weights_mib']:.0f}", "",
                             "", f"KV {e['kv_cache_mib']:.0f} + bucket {e['bucket_mib']:.0f}", f"{e['reserved_mib']:.0f}", smi])
        md += table(["run", "process", "params/weights MiB", "grads", "AdamW", "activations / KV+bucket", "reserved",
                     "nvidia-smi per process MiB"], rows)

    tb = load(s / "transport_bench.json")
    if tb:
        md += ["## Transport microbenchmarks [measured]", ""]
        md += table(["MiB", "D2H pageable", "D2H pinned", "D2H shm", "D2H shm+reg", "H2D pageable", "H2D pinned", "H2D shm+reg"],
                    [[r["bytes"] // MiB] + [f"{r[k]:.2f}" for k in ("d2h_pageable", "d2h_pinned", "d2h_shm", "d2h_shm_registered",
                                                                     "h2d_pageable", "h2d_pinned", "h2d_shm_registered")]
                     for r in tb.get("host", [])])
        md += table(["consumer GPU", "MiB", "open ms", "read GB/s"],
                    [[r["consumer_gpu"], r["bytes"] // MiB, f"{r['open_s'] * 1e3:.2f}", f"{r['read_gbps']:.1f}"]
                     for r in tb.get("ipc", {}).get("read", [])])
        md += table(["MiB", "NCCL broadcast ms", "GB/s"], [[r["bytes"] // MiB, ms(r["s"]), f"{r['gbps']:.1f}"]
                                                         for r in tb.get("nccl", {}).get("bcast", [])])
    gp = load(s / "gather_probe.json")
    if gp:
        md += ["## Gather strategies [measured]", ""]
        md += table(["strategy", "rank", "ms", "peak GPU above sharded MiB", "x FP32 model", "host RSS growth MiB"],
                    [[r["strategy"], r["rank"], ms(r["seconds"]), f"{r['peak_above_sharded_mib']:.0f}",
                      f"{r['peak_above_sharded_mib'] / gp['fp32_mib']:.2f}", f"{r['rss_growth_mib']:.0f}"]
                     for r in gp.get("strategies", [])])
    return md


if __name__ == "__main__":
    sys.exit(main())
