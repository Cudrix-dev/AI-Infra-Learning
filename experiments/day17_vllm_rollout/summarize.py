"""Day 17 - collect one session's JSON files into summary.md (every number here is [measured] by this session,
except the simulator rows, which are predictions, and tp_predict, which is [derived]).

    python experiments/day17_vllm_rollout/summarize.py outputs/day17_vllm_rollout/session_<run-id>
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def load(s: Path, name: str):
    p = s / f"{name}.json"
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except json.JSONDecodeError:
        return None


def ms(x, d=2):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 1e3:.{d}f}"


def num(x, d=0):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.{d}f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def main():
    s = Path(sys.argv[1])
    md = [f"# Day 17 summary: {s.name}\n"]
    st = (s / "status.txt").read_text() if (s / "status.txt").exists() else ""
    md.append(f"Session `{s.name}`. {st.strip().replace(chr(10), ', ') or 'status.txt not written yet'}.\n")
    host = load(s, "host") or {}
    if host:
        md.append(f"Host: Python {host.get('python')}, torch {host.get('torch')} (project venv), {host.get('gpus')} GPU, "
                  f"cgroup `cpu.max` = `{host.get('cpu_max')}`, nproc {host.get('nproc')}.\n")

    serve = load(s, "serve")
    if serve:
        f = serve["facts"]
        md.append("## Exp 1-4 serving (Qwen2.5-0.5B-Instruct, BF16)\n")
        md.append(f"Engine: {f['num_gpu_blocks']:,} KV blocks of {f['block_size']} tokens, budget "
                  f"{f['max_num_batched_tokens']} tokens / step, max_num_seqs {f['max_num_seqs']}, cudagraph "
                  f"`{f['cudagraph_mode']}`, async scheduling {f['async_scheduling']}, init {num(f.get('init_s'), 1)} s.\n")
        md.append("Prefill probe (one request, 8 output tokens):\n")
        md.append(table(["prompt P", "TTFT median ms", "TTFT min ms", "decode ITL at B=1 ms"],
                        [[r["P"], ms(r["ttft_med"]), ms(r["ttft_min"]), ms(r["itl_med_B1"])] for r in serve["prefill"]]))
        md.append("Closed loop, prompt 256 / output 256 random tokens:\n")
        md.append(table(["C", "tok/s", "req/s", "TTFT p50", "TTFT p99", "TPOT p50", "TPOT p99", "Little C", "CPU front",
                         "CPU core", "throttled"],
                        [[r["C"], num(r["tok_s"]), num(r.get("req_s_tok", r["req_s"]), 1),ms(r["ttft_p50"], 1), ms(r["ttft_p99"], 1),
                          ms(r["tpot_p50"]), ms(r["tpot_p99"]), num(r["little_C"], 1),
                          num(r["cpu"]["frontend_cpus"], 2), num(r["cpu"]["enginecore_cpus"], 2),
                          r["cpu"]["nr_throttled"]] for r in serve["closed"]]))
        cap_src = "output tok/s / 256" if "req_s_tok" in serve["closed"][0] else "requests counted in the window"
        md.append(f"Capacity (max req/s over the sweep, from {cap_src}): {num(serve['capacity_req_s'], 1)} req/s.\n")
        if serve.get("open"):
            md.append("Open loop (Poisson), fractions of that capacity:\n")
            md.append(table(["x cap", "req/s offered", "TTFT p50", "TTFT p99", "TPOT p50", "e2e p99 s", "L", "lambda W",
                             "drain s"],
                            [[r["frac"], num(r["rate"], 1), ms(r["ttft_p50"], 1), ms(r["ttft_p99"], 1), ms(r["tpot_p50"]),
                              num(r["e2e_p99"], 3), num(r["inflight_mean"], 1), num(r["little_lambda_W"], 1),
                              num(r["drain_s"], 1)] for r in serve["open"]]))
        om = serve.get("omission")
        if om:
            md.append(f"Coordinated omission at {num(om['rate'], 1)} req/s with {om['senders']} synchronous senders: "
                      f"TTFT p99 {ms(om['actual_send']['ttft_p99'], 1)} ms measured from the actual send vs "
                      f"{ms(om['intended']['ttft_p99'], 1)} ms from the intended time; send lag p50/max "
                      f"{num(om['send_lag_p50'], 2)}/{num(om['send_lag_max'], 2)} s.\n")
        cpu = serve.get("cpu")
        if cpu:
            md.append("CPU cost at the top concurrency (frontend = this process, core = EngineCore):\n")
            md.append(table(["variant", "tok/s", "CPU front", "CPU core", "cgroup CPUs"],
                            [[k, num(v.get("tok_s")), num(v["cpu"]["frontend_cpus"], 2), num(v["cpu"]["enginecore_cpus"], 2),
                              num(v["cpu"]["cgroup_cpus"], 2)] for k, v in cpu.items() if isinstance(v, dict) and "cpu" in v]))

    graphs = {m: load(s, f"graph_{m}") for m in ("default", "eager", "piecewise", "full_decode_only")}
    if graphs["default"]:
        md.append("## Exp 5 decode step time per batch size B (ms, median ITL, prompt 32)\n")
        modes = [m for m, g in graphs.items() if g]
        by = {m: {r["B"]: r for r in graphs[m]["rows"]} for m in modes}
        Bs = sorted(by["default"])
        md.append(table(["B", "padded to"] + modes,
                        [[B, by["default"][B].get("padded_to", "-")] + [ms(by[m].get(B, {}).get("step_s"), 3)
                                                                         for m in modes] for B in Bs]))
        md.append(table(["mode", "KV blocks", "init s", "capture sizes"],
                        [[m, num(graphs[m]["facts"]["num_gpu_blocks"]), num(graphs[m]["facts"].get("init_s"), 1),
                          str(graphs[m]["facts"].get("capture_sizes"))[:60]] for m in modes]))

    chunks = {n: load(s, n) for n in ("chunk_off", "chunk_on", "chunk_on_512")}
    if any(chunks.values()):
        md.append("## Exp 6 chunked prefill: 32 decoders + one 7,000-token prompt at t = 1 s\n")
        rows = []
        for n, c in chunks.items():
            for t in (c or {}).get("trials", []):
                rows.append([n, c["budget"], t["trial"], ms(t["itl_base_p50"]), ms(t["itl_max_after"], 1),
                             t["n_slow_gaps_one_stream"], ms(t["slow_gap_mean"], 1), ms(t["long_ttft"], 1)])
        md.append(table(["config", "budget", "trial", "ITL p50 before", "max ITL after", "slow steps (1 stream)",
                         "mean slow gap", "long TTFT"], rows))

    kv = load(s, "kv")
    if kv:
        md.append("## Exp 7 KV pool and preemption\n")
        rows = []
        for n, e in kv["engines"].items():
            p = e.get("pressure", {})
            rows.append([n, num(e["facts"]["num_gpu_blocks"]), num(e["kv_pool_GiB"], 2), num(e["kv_tokens"]),
                         num(p.get("wall_s"), 2), p.get("preemptions", "-"), num(p.get("peak_kv_usage", math.nan) * 100, 1)])
        md.append(table(["engine", "blocks", "GiB", "tokens", "wall s (64 x 640)", "preemptions", "peak KV %"], rows))
        md.append(f"Greedy outputs identical with and without preemption: {kv.get('greedy_identical')}/64.\n")

    pre = load(s, "prefix")
    if pre:
        md.append("## Exp 8 n = 8 samples per prompt (32 prompts, 1,024 + 256 tokens)\n")
        md.append(table(["caching", "wall s", "tok/s", "hit tokens", "queried", "hit rate", "peak KV blocks"],
                        [[n, num(pre[n]["wall_s"], 2), num(pre[n]["tok_s"]), num(pre[n]["prefix_hits"]),
                          num(pre[n]["prefix_queries"]), f"{pre[n]['hit_rate'] * 100:.1f} %", num(pre[n]["peak_kv_blocks"])]
                         for n in ("prefix_on", "prefix_off") if n in pre]))

    tail = load(s, "tail")
    if tail:
        t = tail["tail"]
        md.append("## Exp 9 the rollout length tail (256 chat prompts, temperature 1, max 2,048 tokens)\n")
        md.append(f"Lengths p50/p90/p99/max {t['len_p50']}/{t['len_p90']}/{t['len_p99']}/{t['len_max']} ({t['truncated']} "
                  f"truncated). Done by 50/90/99/100 %: {num(t['t50'], 2)}/{num(t['t90'], 2)}/{num(t['t99'], 2)}/"
                  f"{num(t['t100'], 2)} s; the last 10 % take {t['tail_fraction'] * 100:.0f} % of the wall time; mean "
                  f"running {num(t['mean_active'], 1)}; {num(t['tok_s_overall'])} tok/s overall vs {num(t['peak_tok_s'])} peak.\n")
        w = tail.get("waves")
        if w:
            md.append(f"Static waves of {w['slots']} vs continuous {w['slots']} slots: {num(w['static_s'], 2)} s vs "
                      f"{num(w['continuous_s'], 2)} s = {w['speedup']:.2f}x ({w['static_tokens']:,} vs "
                      f"{w['continuous_tokens']:,} tokens).\n")

    for n in ("logprob", "logprob_bi"):
        lp = load(s, n)
        if not lp:
            continue
        md.append(f"## Exp 10 log-probs, {lp['mode']} kernels (8 greedy targets, 96 tokens)\n")
        md.append(table(["vs alone", "identical seqs", "max abs dlogp", "bitwise-equal %", "first divergence"],
                        [[k, f"{v['identical']}/{v['n']}", f"{v['max_abs']:.3e}", f"{v['bitwise_frac_mean'] * 100:.1f}",
                          v["first_div"]] for k, v in lp["compare"].items()]))
        tr = lp.get("trainer")
        if tr:
            md.append(table(["trainer dtype", "tokens", "mean d", "mean abs d", "p99 abs", "max abs", "ratio range",
                             "outside 1 %", "outside [0.8, 1.2]"],
                            [[k, v["n"], f"{v['mean']:+.5f}", f"{v['mean_abs']:.4f}", f"{v['p99_abs']:.4f}",
                              f"{v['max_abs']:.4f}", f"{v['ratio_min']:.3f}-{v['ratio_max']:.3f}",
                              f"{v['frac_outside_1pct'] * 100:.1f} %", f"{v['frac_outside_clip'] * 100:.2f} %"]
                             for k, v in tr.items()]))

    spec_rows = []
    for n in ("spec_none", "spec_draft", "spec_ngram", "spec_draft_k1", "spec_draft_k2"):
        sp = load(s, n)
        for r in (sp or {}).get("rows", []):
            spec_rows.append([n, sp["k"] if sp["method"] != "none" else "-", r["workload"], r["C"], num(r["tok_s"]),
                              ms(r["tpot_p50"]), ms(r["ttft_p50"], 1), ms(r.get("step_p50")),
                              num(r.get("tokens_per_step"), 2), ms(r.get("step_early_p50")), ms(r.get("step_late_p50")),
                              "-" if r["acceptance_rate"] is None else f"{r['acceptance_rate'] * 100:.1f} %",
                              num(r["mean_accepted_per_draft"], 2)])
    if spec_rows:
        md.append("## Exp 11 speculative decoding (target Qwen2.5-1.5B-Instruct, greedy, <= 256 tokens)\n")
        md.append(table(["run", "K", "load", "C", "tok/s", "TPOT p50", "TTFT p50", "step p50", "tok/step", "step early",
                         "step late", "acceptance", "accepted/draft"], spec_rows))

    cal = load(s, "calib")
    if cal:
        md.append("## Exp 12 calibration and the simulator\n")
        md.append(f"Decode line (B <= 64): {cal['fit_line_B_le_64']['base_ms']:.3f} ms + "
                  f"{cal['fit_line_B_le_64']['per_seq_us']:.2f} us x B; prefill {cal['per_prefill_token'] * 1e6:.3f} us / "
                  f"prompt token; first-token overhead {cal['first_token_overhead'] * 1e3:.2f} ms.\n")
    for n, label in (("sim_cpu", "uncalibrated (before any GPU number)"), ("sim_calib", "calibrated")):
        sim = load(s, n)
        if sim and sim.get("gaps"):
            md.append(f"Simulator, {label}: sim / measured\n")
            md.append(table(["exp", "quantity", "sim", "measured", "sim/measured"],
                            [[g["exp"], g["what"], f"{g['sim']:.4g}", f"{g['measured']:.4g}", f"{g['ratio']:.2f}"]
                             for g in sim["gaps"]]))
        elif sim:
            sw = sim["experiments"].get("sweep", {}).get("rows", [])
            if sw:
                md.append(f"Simulator, {label}, closed loop:\n")
                md.append(table(["C", "tok/s", "TTFT p50", "TPOT p50"],
                                [[r["C"], num(r["tok_s"]), ms(r["ttft_p50"], 1), ms(r["tpot_p50"])] for r in sw]))

    rf = load(s, "roofline")
    if rf:
        md.append("## Exp 13 roofline\n")
        md.append(f"{rf['device']}: HBM copy {rf['copy_bw'] / 1e9:.0f} GB/s, BF16 GEMM {rf['gemm_peak'] / 1e12:.0f} TFLOPS, "
                  f"ridge {rf['ridge']:.0f} FLOP/B; weight-streaming GEMM doubles its B=1 time at B = {rf['knee_rows']}.\n")
        md.append(table(["B", "measured ms", "bound ms", "bound by", "measured / bound"],
                        [[r["B"], ms(r["measured_s"], 3), ms(r["bound_s"], 3), r["bound"], f"{r['measured_over_bound']:.1f}"]
                         for r in rf["decode"] if r["B"] in (1, 8, 16, 32, 64, 128, 256)]))
        if rf.get("prefill"):
            p = rf["prefill"]
            md.append(f"Prefill: bound {p['bound_s_per_token'] * 1e6:.2f} us / token, calibrated "
                      f"{p['measured_s_per_token'] * 1e6:.2f} us / token ({p['mfu'] * 100:.0f} % of the GEMM peak).\n")

    tp = load(s, "tp_predict")
    if tp:
        md.append("## Exp 14 [derived] TP=2 vs two replicas\n")
        md.append(table(["alpha us", "C", "DP=2 tok/s", "DP=2 TPOT", "TP=2 tok/s", "TP=2 TPOT", "winner"],
                        [[num(r["alpha_us"]), r["C"], num(r["dp_tok_s"]), ms(r["dp_tpot"], 3), num(r["tp_tok_s"]),
                          ms(r["tp_tpot"], 3), r["winner"]] for r in tp["rows"]]))

    for name in ("stage_times.txt", "optional_status.txt"):
        p = s / name
        if p.exists():
            md.append(f"## {name}\n\n```\n{p.read_text().strip()}\n```\n")
    (s / "summary.md").write_text("\n".join(md))
    print(f"SUMMARY: done ({len(md)} blocks) -> {s / 'summary.md'}")


if __name__ == "__main__":
    main()
