"""Day 17 - run the CPU scheduler simulator on the same workloads as the vLLM experiments, and compare (GUIDE §1-§3).

The simulator = your (or the reference) block pool + schedule_step + metrics (my_sched.py / sched_ref.py), the
discrete-event loop of sched_common.py, and a step-cost model: the uncalibrated round numbers (--cost default) or
calib.json fitted by calibrate.py to THIS host's measured pure-decode steps and prefill probe. None of the closed-loop,
open-loop, chunking, preemption, prefix or tail measurements is used for fitting: they are what the simulator
PREDICTS, so the gap table is an honest test of the model.

Experiments (--exp, comma-separated or `all`):
  sweep    closed loop, C = 1..256 clients, prompt 256 / output 256 random tokens   vs serve.json "closed"
  open     Poisson arrivals at 0.25..1.2 x the simulated capacity                    vs serve.json "open" (shape)
  chunk    32 decoders + one 7,000-token prompt at t = 1 s, chunked on (2048) / off  vs chunk_on.json / chunk_off.json
  preempt  64 x (128 + 512) tokens in a 1,024-block pool: recompute preemptions        vs kv.json override1024
  prefix   32 prompts x n = 8 samples, 1,024 + 256 tokens, prefix caching on / off    vs prefix.json
  tail     the MEASURED response lengths of Exp 9 replayed: all at once, and static waves vs continuous (64 slots)
                                                                                     vs tail.json
  frag     internal fragmentation of the measured lengths for block sizes 8..128 (arithmetic, no simulation)

    python experiments/day17_vllm_rollout/sim.py --exp all --cost default                         # CPU only
    python experiments/day17_vllm_rollout/sim.py --exp all --cost calib.json --measured RESULTS   # + gap tables
Exit 0 when every experiment ran and no block leaked, 1 on a failure, 3 if my_sched.py still has TODOs (--impl mine).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sched_common import Engine, Request, SchedConfig, StepCost, make_prompt, run_engine  # noqa: E402

LEVELS = [1, 2, 4, 8, 16, 32, 64, 128, 192, 256]
FRACS = [0.25, 0.5, 0.75, 0.9, 1.0, 1.2]


# ---------------------------------------------------------------------------------------------- plumbing
def load_impl(name: str) -> dict:
    if name == "ref":
        import sched_ref as m
    else:
        import my_sched as m
    from check_sched import GROUPS, todo_left
    left = todo_left(m.IMPL, GROUPS["sim"])
    if left:
        print(f"INCOMPLETE: TODOs left in my_sched.py: {', '.join(left)}; sim.py --impl mine needs all of them; exit 3",
              flush=True)
        raise SystemExit(3)
    return m.IMPL


def load_json(d: Path | None, name: str):
    if d is None:
        return None
    p = d / name
    return json.loads(p.read_text()) if p.exists() else None


def new_engine(impl, cost, num_blocks, bs=16, **cfg) -> Engine:
    c = SchedConfig(**cfg)
    return Engine(c, impl["pool"](num_blocks, bs, c.enable_prefix_caching), impl["schedule_step"], cost)


def stats(impl, cost, reqs, w0=-math.inf, w1=math.inf) -> dict:
    """Latency percentiles over requests ARRIVING in [w0, w1) (as the vLLM benches do); TTFT and e2e include the
    calibrated first-token overhead (admission + IPC, not a step in the simulator)."""
    pct = impl["percentile"]
    ms = [impl["request_metrics"](r) for r in reqs if w0 <= r.arrival < w1 and r.token_times]
    ttft = [m["ttft"] + cost.first_token_overhead for m in ms]
    tpot = [m["tpot"] for m in ms if m["tpot"] is not None]
    itl = [x for m in ms for x in m["itl"]]
    e2e = [m["e2e"] + cost.first_token_overhead for m in ms]
    return {"n_req": len(ms), "ttft_p50": pct(ttft, 50), "ttft_p99": pct(ttft, 99), "tpot_p50": pct(tpot, 50),
            "tpot_p99": pct(tpot, 99), "itl_p50": pct(itl, 50), "itl_max": max(itl) if itl else math.nan,
            "e2e_p50": pct(e2e, 50), "e2e_p99": pct(e2e, 99), "e2e_mean": sum(e2e) / len(e2e) if e2e else math.nan}


GAPS: list[dict] = []


def gap(exp: str, what: str, sim: float | None, meas: float | None, unit: str = "", scale: float = 1.0):
    """One line of the sim-vs-measured table. ratio = sim / measured (1.00 = exact)."""
    if sim is None or meas is None or (isinstance(meas, float) and math.isnan(meas)):
        return
    ratio = sim / meas if meas else math.nan
    GAPS.append({"exp": exp, "what": what, "sim": sim, "measured": meas, "ratio": ratio, "unit": unit})
    print(f"GAP {exp:8s} {what:34s} sim {sim * scale:10.2f}  measured {meas * scale:10.2f} {unit:6s} "
          f"sim/measured {ratio:5.2f}", flush=True)


def leak_free(e: Engine) -> bool:
    e.pool.check_invariants()
    return e.pool.num_free == e.pool.num_blocks and not e.running


# ---------------------------------------------------------------------------------------------- experiments
def exp_sweep(impl, cost, a, meas):
    serve = load_json(meas, "serve.json")
    budget = (serve or {}).get("facts", {}).get("max_num_batched_tokens", 2048)
    rows, rng = [], random.Random(1)
    for C in LEVELS:
        e = new_engine(impl, cost, 40_000, max_num_batched_tokens=budget, max_num_seqs=256)
        k = [0]

        def mk(client, t):
            k[0] += 1
            return Request(f"c{client}-{k[0]}", make_prompt(rng, 256), 256, arrival=t, seed=k[0], client=client)

        first = [mk(c, 0.0) for c in range(C)]
        w0, w1 = a.warm, a.warm + a.dur
        # clients stop sending at w1 and the engine drains, so every request SENT in the window finishes (as in the
        # vLLM bench, whose window_stats counts the requests sent in [w0, w1))
        done, _ = run_engine(e, first, closed_loop=lambda r, t: mk(r.client, t) if t < w1 else None)
        toks = sum(1 for r in done + e.running for x in r.token_times if w0 <= x < w1)
        st = stats(impl, cost, done, w0, w1)
        st.update({"C": C, "tok_s": toks / a.dur, "req_s": st["n_req"] / a.dur, "steps": e.steps})
        rows.append(st)
        print(f"SIM sweep C={C:3d}  {st['tok_s']:9.0f} tok/s  TTFT p50/p99 {st['ttft_p50'] * 1e3:7.1f}/"
              f"{st['ttft_p99'] * 1e3:7.1f} ms  TPOT p50 {st['tpot_p50'] * 1e3:6.2f} ms  req/s {st['req_s']:.1f}",
              flush=True)
    if serve:
        m = {r["C"]: r for r in serve["closed"]}
        for r in rows:
            if r["C"] in m:
                gap("sweep", f"C={r['C']:3d} tok/s", r["tok_s"], m[r["C"]]["tok_s"], "tok/s")
                gap("sweep", f"C={r['C']:3d} TPOT p50", r["tpot_p50"], m[r["C"]]["tpot_p50"], "ms", 1e3)
                gap("sweep", f"C={r['C']:3d} TTFT p50", r["ttft_p50"], m[r["C"]]["ttft_p50"], "ms", 1e3)
    return {"budget": budget, "rows": rows}, True


def exp_open(impl, cost, a, meas, cap_req_s):
    serve = load_json(meas, "serve.json")
    budget = (serve or {}).get("facts", {}).get("max_num_batched_tokens", 2048)
    rows, dur = [], a.open_dur
    for f in FRACS:
        rng = random.Random(int(f * 1000))
        rate, t, reqs = f * cap_req_s, 0.0, []
        while True:
            t += rng.expovariate(rate)
            if t >= dur:
                break
            reqs.append(Request(f"o{len(reqs)}", make_prompt(rng, 256), 256, arrival=t, seed=len(reqs)))
        e = new_engine(impl, cost, 40_000, max_num_batched_tokens=budget, max_num_seqs=256)
        done, t_end = run_engine(e, reqs)
        st = stats(impl, cost, done, 0.2 * dur, dur)
        st.update({"frac": f, "rate": rate, "drain_s": t_end - dur, "leak_free": leak_free(e)})
        rows.append(st)
        print(f"SIM open {f:.2f} x cap ({rate:6.2f} req/s)  TTFT p50/p99 {st['ttft_p50'] * 1e3:8.1f}/"
              f"{st['ttft_p99'] * 1e3:8.1f} ms  TPOT p50 {st['tpot_p50'] * 1e3:6.2f} ms  drain {st['drain_s']:.1f} s",
              flush=True)
    if serve and serve.get("open"):
        m = {round(r["frac"], 2): r for r in serve["open"]}
        for r in rows:
            mr = m.get(round(r["frac"], 2))
            if mr:
                gap("open", f"{r['frac']:.2f} x cap TTFT p99", r["ttft_p99"], mr["ttft_p99"], "ms", 1e3)
    return {"cap_req_s": cap_req_s, "rows": rows}, all(r["leak_free"] for r in rows)


def exp_chunk(impl, cost, a, meas):
    out, ok = {}, True
    for name, chunked, budget in (("chunk_on", True, 2048), ("chunk_off", False, 8192)):
        rng = random.Random(3)
        dec = [Request(f"d{i}", make_prompt(rng, 64), 1500, arrival=0.0, seed=i) for i in range(32)]
        lng = Request("long", make_prompt(rng, 7000), 32, arrival=1.0, seed=99)
        e = new_engine(impl, cost, 40_000, max_num_batched_tokens=budget, max_num_seqs=256,
                       enable_chunked_prefill=chunked)
        run_engine(e, dec + [lng])
        after = [b - p for r in dec for p, b in zip(r.token_times, r.token_times[1:]) if b >= 1.0 and p < 2.0]
        before = [b - p for r in dec for p, b in zip(r.token_times, r.token_times[1:]) if 0.5 < p and b < 1.0]
        row = {"itl_base_p50": impl["percentile"](before, 50), "itl_max_after": max(after),
               "long_ttft": lng.token_times[0] - lng.arrival + cost.first_token_overhead, "leak_free": leak_free(e)}
        out[name] = row
        ok &= row["leak_free"]
        print(f"SIM {name}: decode ITL p50 {row['itl_base_p50'] * 1e3:.2f} ms before, max {row['itl_max_after'] * 1e3:.1f}"
              f" ms after the 7,000-token arrival; long-prompt TTFT {row['long_ttft'] * 1e3:.1f} ms", flush=True)
        m = load_json(meas, f"{name}.json")
        if m and m.get("trials"):
            tr = m["trials"]
            gap("chunk", f"{name} max ITL after", row["itl_max_after"],
                sum(t["itl_max_after"] for t in tr) / len(tr), "ms", 1e3)
            gap("chunk", f"{name} long TTFT", row["long_ttft"], sum(t["long_ttft"] for t in tr) / len(tr), "ms", 1e3)
    return out, ok


def exp_preempt(impl, cost, a, meas):
    kv = load_json(meas, "kv.json")
    eng = (kv or {}).get("engines", {}).get("override1024", {})
    budget = eng.get("facts", {}).get("max_num_batched_tokens", 2048) if isinstance(eng.get("facts"), dict) else 2048
    rng = random.Random(5)
    reqs = [Request(f"p{i}", make_prompt(rng, 128), 512, arrival=0.0, seed=i) for i in range(64)]
    e = new_engine(impl, cost, 1024, max_num_batched_tokens=budget, max_num_seqs=256)
    done, t_end = run_engine(e, reqs)
    rec = sum(r.recomputed for r in done)
    row = {"preemptions": e.preemptions, "recomputed_tokens": rec, "wall_s": t_end, "steps": e.steps,
           "computed_tokens": e.computed_tokens, "useful_tokens": 64 * (128 + 512 - 1), "leak_free": leak_free(e)}
    print(f"SIM preempt: 1,024 blocks, 64 x (128 + 512): {row['preemptions']} preemptions, {rec} tokens recomputed "
          f"({rec / row['useful_tokens'] * 100:.1f} % extra work), wall {t_end:.2f} s", flush=True)
    if eng:
        pr = eng.get("pressure", {})
        gap("preempt", "preemptions", row["preemptions"], pr.get("preemptions"), "")
        gap("preempt", "wall", row["wall_s"], pr.get("wall_s"), "s")
    return row, row["leak_free"]


def exp_prefix(impl, cost, a, meas):
    pm = load_json(meas, "prefix.json")
    out, ok = {}, True
    for name, on in (("prefix_on", True), ("prefix_off", False)):
        rng = random.Random(11)
        reqs = []
        for p in range(32):
            prompt = make_prompt(rng, 1024)
            for k in range(8):
                reqs.append(Request(f"q{p}-{k}", prompt, 256, arrival=0.0, seed=p * 8 + k))
        e = new_engine(impl, cost, 40_000, max_num_batched_tokens=2048, max_num_seqs=256, enable_prefix_caching=on)
        done, t_end = run_engine(e, reqs)
        hits = sum(r.num_cached for r in done)
        row = {"hit_tokens": hits, "prompt_tokens": 32 * 8 * 1024, "peak_blocks": e.peak_used_blocks, "wall_s": t_end,
               "computed_tokens": e.computed_tokens, "leak_free": leak_free(e)}
        out[name] = row
        ok &= row["leak_free"]
        print(f"SIM {name}: hits {hits}/{row['prompt_tokens']} prompt tokens ({hits / row['prompt_tokens'] * 100:.1f} %), "
              f"peak {e.peak_used_blocks} blocks, wall {t_end:.2f} s", flush=True)
        if pm and name in pm:
            mm = pm[name]
            if on:
                gap("prefix", "hit tokens", hits, mm.get("prefix_hits"), "tok")
            gap("prefix", f"{name} peak KV blocks", e.peak_used_blocks, mm.get("peak_kv_blocks"), "blk")
            gap("prefix", f"{name} wall", t_end, mm.get("wall_s"), "s")
    return out, ok


def exp_tail(impl, cost, a, meas):
    tm = load_json(meas, "tail.json")
    if tm and "tail" in tm:
        lens, plen, src = tm["tail"]["lens"], int(tm["tail"].get("prompt_len_p50", 60)), "measured Exp 9 lengths"
    else:
        from sched_common import lognormal_lengths
        lens, plen, src = lognormal_lengths(random.Random(9), 256, 300, 0.9, 8, 2048), 60, "synthetic log-normal lengths"
    out, ok = {"source": src}, True
    rng = random.Random(13)
    prompts = [make_prompt(rng, plen) for _ in lens]

    def reqs(tag):
        return [Request(f"{tag}{i}", prompts[i], max(1, n), arrival=0.0, seed=i) for i, n in enumerate(lens)]

    e = new_engine(impl, cost, 40_000, max_num_batched_tokens=2048, max_num_seqs=256)
    done, t_end = run_engine(e, reqs("t"), log_steps=True)
    fin = sorted(r.finished_at for r in done)
    n = len(fin)
    row = {"t50": fin[n // 2 - 1], "t90": fin[int(0.9 * n) - 1], "t100": fin[-1]}
    row["tail_fraction"] = (row["t100"] - row["t90"]) / row["t100"]
    out["all_at_once"] = row
    ok &= leak_free(e)
    print(f"SIM tail ({src}): done by 50/90/100 % at {row['t50']:.2f} / {row['t90']:.2f} / {row['t100']:.2f} s; "
          f"last 10 % take {row['tail_fraction'] * 100:.0f} % of the step", flush=True)
    t_waves = {}
    for name, static in (("static", True), ("continuous", False)):
        e = new_engine(impl, cost, 40_000, max_num_batched_tokens=2048, max_num_seqs=64, static=static)
        _, t_end = run_engine(e, reqs(name[0]))
        t_waves[name] = t_end
        ok &= leak_free(e)
    out["waves"] = {"static_s": t_waves["static"], "continuous_s": t_waves["continuous"],
                    "speedup": t_waves["static"] / t_waves["continuous"]}
    print(f"SIM waves (64 slots): static {t_waves['static']:.2f} s vs continuous {t_waves['continuous']:.2f} s: "
          f"{out['waves']['speedup']:.2f}x", flush=True)
    if tm and "tail" in tm:
        gap("tail", "t90", row["t90"], tm["tail"]["t90"], "s")
        gap("tail", "t100", row["t100"], tm["tail"]["t100"], "s")
        gap("tail", "tail fraction", row["tail_fraction"], tm["tail"]["tail_fraction"], "")
    if tm and "waves" in tm:
        gap("tail", "static / continuous speedup", out["waves"]["speedup"], tm["waves"]["speedup"], "x")
    return out, ok


def exp_frag(impl, cost, a, meas):
    tm = load_json(meas, "tail.json")
    lens = (tm or {}).get("tail", {}).get("lens") or [300] * 256
    plen = int((tm or {}).get("tail", {}).get("prompt_len_p50", 60))
    rows = []
    for bs in (8, 16, 32, 64, 128):
        tot = [plen + n for n in lens]
        alloc = sum(math.ceil(t / bs) * bs for t in tot)
        waste = alloc - sum(tot)
        rows.append({"block_size": bs, "waste_frac": waste / alloc, "waste_per_seq": waste / len(tot),
                     "expected_per_seq": (bs - 1) / 2})
        print(f"SIM frag block {bs:3d}: {waste / len(tot):6.1f} slots wasted per sequence (uniform-tail estimate "
              f"{(bs - 1) / 2:5.1f}), {waste / alloc * 100:5.2f} % of the allocated KV", flush=True)
    return {"rows": rows}, True


# ---------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--impl", choices=["ref", "mine"], default="ref")
    ap.add_argument("--exp", default="all")
    ap.add_argument("--cost", default="default", help="'default' or a calib.json from calibrate.py")
    ap.add_argument("--measured", default=None, help="directory with serve.json, chunk_*.json, kv.json, prefix.json, "
                                                     "tail.json for the gap tables")
    ap.add_argument("--warm", type=float, default=2.0, help="closed loop: simulated warm-up seconds")
    ap.add_argument("--dur", type=float, default=6.0, help="closed loop: simulated measurement seconds")
    ap.add_argument("--open-dur", type=float, default=15.0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    impl = load_impl(a.impl)
    cost = StepCost() if a.cost == "default" else StepCost.from_json(a.cost)
    meas = Path(a.measured) if a.measured else None
    exps = ["sweep", "open", "chunk", "preempt", "prefix", "tail", "frag"] if a.exp == "all" else a.exp.split(",")
    print(f"SIM impl {a.impl}, cost model: {cost.note}; B=1 step {cost.rows_time(1) * 1e3:.3f} ms, B=64 "
          f"{cost.rows_time(64) * 1e3:.3f} ms, {cost.per_prefill_token * 1e6:.2f} us per prefill token; measured: "
          f"{meas or 'none'}", flush=True)
    res, ok_all, t0 = {"impl": a.impl, "cost": cost.note, "experiments": {}}, True, time.time()
    cap = None
    for x in exps:
        t = time.time()
        if x == "open":
            if cap is None:
                # capacity from tokens (256 output tokens per request), as serve_bench does: the count of requests
                # sent in the window moves in steps of about C because the clients run in near-lockstep waves
                cap = max(r["tok_s"] / 256 for r in res["experiments"].get("sweep", {}).get("rows", [])
                          ) if res["experiments"].get("sweep", {}).get("rows") else 40.0
            r, ok = exp_open(impl, cost, a, meas, cap)
        else:
            r, ok = globals()[f"exp_{x}"](impl, cost, a, meas)
        res["experiments"][x] = r
        ok_all &= ok
        print(f"SIM {x}: {'ok' if ok else 'FAILED (leaked blocks or broken invariants)'} ({time.time() - t:.1f} s CPU)",
              flush=True)
    res["gaps"] = GAPS
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=str))
    if GAPS:
        rs = [g["ratio"] for g in GAPS if g["ratio"] and not math.isnan(g["ratio"])]
        within = sum(1 for x in rs if 0.8 <= x <= 1.25)
        print(f"SIM gap table: {len(rs)} comparisons, {within} within 0.80..1.25 x measured, worst "
              f"{max(rs, key=lambda x: abs(math.log(x))):.2f}x", flush=True)
    print(f"SIM (impl {a.impl}, {len(exps)} experiments, {time.time() - t0:.0f} s): {'PASSED' if ok_all else 'FAILED'}",
          flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
