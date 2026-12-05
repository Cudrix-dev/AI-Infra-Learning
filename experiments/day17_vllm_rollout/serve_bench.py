"""Day 17 - Exp 1, 2, 5, 7: one AsyncLLM engine (Qwen2.5-0.5B-Instruct, BF16, vLLM defaults), four measurements.

  prefill probe   one request at a time, prompt P in 16 ... 8000 tokens, 2 output tokens: TTFT vs P (calibration
                  of the simulator's prefill cost) and the single-request decode step
  closed loop     C = 1 ... 256 clients, prompt 256 / output 256 random tokens, ignore_eos: tokens/s, TTFT, TPOT,
                  ITL, e2e (p50/p99), CPU of the frontend and the EngineCore, cgroup throttling
  open loop       Poisson arrivals at fractions of the closed-loop capacity: the latency knee, Little's law
  omission        the same schedule driven by a client with a fixed number of synchronous senders: latency from the
                  actual send time vs from the intended time (coordinated omission)
  cpu             C = 256 again with detokenize=False, and with logprobs=1 (what an RL rollout asks for)

    /workspace/venv-vllm/bin/python experiments/day17_vllm_rollout/serve_bench.py --json serve.json [--quick]
"""

from __future__ import annotations

import argparse
import asyncio
import random

from vllm_common import (
    CpuMeter, closed_loop, dump, gpu_info, inflight_mean, log, make_engine, metrics_delta, metrics_snapshot, now,
    omitting_loop, open_loop, pct, poisson_times, rand_prompt, run_async, sampling, stream_request, window_stats,
)


async def prefill_probe(eng, lens, reps, rng):
    rows = []
    for P in lens:
        ttft, dec = [], []
        for k in range(reps):
            r = await stream_request(eng, rand_prompt(rng, P), sampling(8), f"pf{P}-{k}", now())
            m = r.metrics()
            ttft.append(m["ttft"])
            dec += m["itl"]
        row = {"P": P, "ttft_med": pct(ttft, 50), "ttft_min": min(ttft), "itl_med_B1": pct(dec, 50)}
        rows.append(row)
        log(f"PREFILL P={P:5d}  TTFT median {row['ttft_med'] * 1e3:7.2f} ms (min {row['ttft_min'] * 1e3:7.2f})  "
            f"decode ITL at B=1 {row['itl_med_B1'] * 1e3:6.2f} ms")
    return rows


async def closed_sweep(eng, levels, P, O, warm, dur, rng, label="closed", **spkw):
    rows = []
    for C in levels:
        def mk(i, C=C):
            return rand_prompt(rng, P), sampling(O, **spkw)
        meter = CpuMeter()
        m0 = metrics_snapshot()
        t_start = now()
        meter_started = False

        async def start_meter():
            nonlocal meter_started
            await asyncio.sleep(warm)
            meter.start()
            meter_started = True
            await asyncio.sleep(dur)
            return meter.stop()
        mt = asyncio.create_task(start_meter())
        recs, t0 = await closed_loop(eng, C, dur, mk, warmup=warm)
        cpu = await mt
        m1 = metrics_snapshot()
        w0, w1 = t0 + warm, t0 + warm + dur
        st = window_stats(recs, w0, w1)
        st.update({"C": C, "P": P, "O": O, "cpu": cpu, "vllm": metrics_delta(m0, m1), "label": label,
                   "inflight_mean": inflight_mean(recs, w0, w1, 0.02), "total_s": now() - t_start})
        # Request rate from tokens: every request generates exactly O tokens (ignore_eos), so tok_s / O is the rate
        # at which requests complete. The count of requests SENT in the window (req_s) is coarse here: C clients
        # with identical lengths start together and stay in near-lockstep waves, so that count moves in steps of
        # about C (at C = 256 and a 12 s window, steps of 21.3 req/s; the 2026-12-05 runs counted exactly 6 x 256).
        st["req_s_tok"] = st["tok_s"] / O
        # Little's law for a closed loop with zero think time: C = throughput(req/s) x mean e2e
        st["little_C"] = st["req_s_tok"] * st["e2e_mean"]
        rows.append(st)
        log(f"CLOSED {label} C={C:3d}  {st['tok_s']:9.0f} tok/s  TTFT p50/p99 {st['ttft_p50'] * 1e3:7.1f}/"
            f"{st['ttft_p99'] * 1e3:7.1f} ms  TPOT p50/p99 {st['tpot_p50'] * 1e3:6.2f}/{st['tpot_p99'] * 1e3:6.2f} ms  "
            f"e2e p50 {st['e2e_p50']:.3f} s  req/s {st['req_s_tok']:.1f} from tokens, {st['req_s']:.1f} counted "
            f"(n {st['n_req']})  Little C~{st['little_C']:.1f}  "
            f"CPU front {cpu['frontend_cpus']:.2f} core {cpu['enginecore_cpus']:.2f} cgroup {cpu['cgroup_cpus']:.2f} "
            f"throttled {cpu['nr_throttled']}")
    return rows


async def open_sweep(eng, cap_req_s, fracs, P, O, dur, rng):
    rows = []
    for f in fracs:
        rate = f * cap_req_s
        offs = poisson_times(random.Random(int(f * 1000)), rate, dur)

        def mk(i):
            return rand_prompt(rng, P), sampling(O)
        recs, t0 = await open_loop(eng, offs, mk, tag=f"o{f}")
        w0, w1 = t0 + 0.2 * dur, t0 + dur             # skip the first 20 % (the system starts empty)
        st = window_stats(recs, w0, w1)
        L = inflight_mean(recs, w0, w1, 0.02)
        lam = st["req_s"]
        st.update({"frac": f, "rate": rate, "n_sent": len(offs), "inflight_mean": L, "little_lambda_W":
                   lam * st["e2e_mean"], "drain_s": max(r.times[-1] for r in recs if r.times) - (t0 + dur)})
        rows.append(st)
        log(f"OPEN rate {rate:6.2f} req/s ({f:.2f} x cap)  TTFT p50/p99 {st['ttft_p50'] * 1e3:8.1f}/"
            f"{st['ttft_p99'] * 1e3:8.1f} ms  TPOT p50 {st['tpot_p50'] * 1e3:6.2f} ms  e2e p50/p99 "
            f"{st['e2e_p50']:.3f}/{st['e2e_p99']:.3f} s  tok/s {st['tok_s']:.0f}  Little: L {L:.1f} vs "
            f"lambda*W {st['little_lambda_W']:.1f}  drain {st['drain_s']:.1f} s")
    return rows


async def omission(eng, rate, senders, P, O, dur, rng):
    offs = poisson_times(random.Random(7), rate, dur)

    def mk(i):
        return rand_prompt(rng, P), sampling(O)
    recs, t0 = await omitting_loop(eng, offs, mk, senders)
    w0, w1 = t0 + 0.2 * dur, t0 + 10 * dur
    right = window_stats(recs, w0, w1, from_actual_send=False)
    wrong = window_stats(recs, w0, w1, from_actual_send=True)
    lag = [r.t_send - r.t_sched for r in recs]
    out = {"rate": rate, "senders": senders, "n": len(recs), "intended": right, "actual_send": wrong,
           "send_lag_p50": pct(lag, 50), "send_lag_max": max(lag), "achieved_req_s": len(recs) /
           (max(r.times[-1] for r in recs) - t0)}
    log(f"OMISSION rate {rate:.2f} req/s, {senders} synchronous senders: TTFT p99 from the actual send "
        f"{wrong['ttft_p99'] * 1e3:.1f} ms, from the intended time {right['ttft_p99'] * 1e3:.1f} ms; e2e p99 "
        f"{wrong['e2e_p99']:.3f} vs {right['e2e_p99']:.3f} s; send lag p50/max {out['send_lag_p50']:.2f}/"
        f"{out['send_lag_max']:.2f} s")
    return out


async def main(a) -> int:
    rng = random.Random(0)
    eng, facts = await make_engine("0.5b")
    res = {"facts": facts, "gpu": gpu_info(), "quick": a.quick}
    try:
        # warm up every shape once (the first requests of a fresh engine pay one-time costs)
        await asyncio.gather(*(stream_request(eng, rand_prompt(rng, 256), sampling(64), f"w{i}", now())
                               for i in range(64)))
        lens = [16, 512, 2048] if a.quick else [16, 128, 512, 1024, 2048, 4096, 8000]
        res["prefill"] = await prefill_probe(eng, lens, 2 if a.quick else 5, rng)
        levels = [1, 16, 64] if a.quick else [1, 2, 4, 8, 16, 32, 64, 128, 256]
        warm, dur = (2.0, 4.0) if a.quick else (3.0, 12.0)
        res["closed"] = await closed_sweep(eng, levels, 256, 256, warm, dur, rng)
        cap = max(r["req_s_tok"] for r in res["closed"])       # from tokens (see closed_sweep), not the count
        res["capacity_req_s"] = cap
        fracs = [0.5, 1.2] if a.quick else [0.25, 0.5, 0.75, 0.9, 1.0, 1.2]
        res["open"] = await open_sweep(eng, cap, fracs, 256, 256, 8.0 if a.quick else 15.0, rng)
        res["omission"] = await omission(eng, 1.0 * cap, 16 if a.quick else 64, 256, 256,
                                         8.0 if a.quick else 15.0, rng)
        top = levels[-1]
        res["cpu"] = {
            "detok_off": (await closed_sweep(eng, [top], 256, 256, warm, dur, rng, label="detok_off",
                                             detokenize=False))[0],
            "logprobs1": (await closed_sweep(eng, [top], 256, 256, warm, dur, rng, label="logprobs1",
                                             logprobs=1))[0],
        }
    finally:
        eng.shutdown()
    dump(a.json, res)
    c = {r["C"]: r for r in res["closed"]}
    ok = all(r["n_req"] > 0 and r["tok_s"] > 0 for r in res["closed"]) and c[levels[-1]]["tok_s"] > c[1]["tok_s"]
    log(f"SERVE_BENCH closed {len(res['closed'])} levels, open {len(res['open'])} rates, capacity {cap:.1f} req/s: "
        f"{'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", default=None)
    ap.add_argument("--quick", action="store_true")
    run_async(main(ap.parse_args()))
