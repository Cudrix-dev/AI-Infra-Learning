"""Day 17 - unit checks of the scheduler simulator (CPU only), hand-worked cases with exact expected numbers.

    python experiments/day17_vllm_rollout/check_sched.py --impl mine --tests pool       # after TODO 1
    python experiments/day17_vllm_rollout/check_sched.py --impl mine --tests step       # after TODO 2
    python experiments/day17_vllm_rollout/check_sched.py --impl mine --tests metrics    # after TODO 3
    python experiments/day17_vllm_rollout/check_sched.py --impl mine                    # all + parity with ref
    python experiments/day17_vllm_rollout/check_sched.py --controls all                 # 8 planted bugs

Groups: pool (TODO 1), step (TODO 1 + 2), metrics (TODO 3), sim (everything: the same mixed workload through
`impl` and the reference must give identical token timestamps, no leaked block, invariants after every step).
Each check prints `CHECK <group>.<name> <detail>: PASS|FAIL`. A group whose function still raises
NotImplementedError prints INCOMPLETE. Exit 0 all passed (or every control detected), 1 a failure, 3 TODOs left.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import random
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sched_ref as REF  # noqa: E402
from sched_common import (  # noqa: E402
    NONE_HASH, RUNNING, WAITING, Engine, Request, SchedConfig, StepCost, apply_step, block_digest, run_engine,
)

GROUPS = {"pool": ["pool"], "step": ["pool", "schedule_step"], "metrics": ["request_metrics", "percentile"],
          "sim": ["pool", "schedule_step", "request_metrics", "percentile"]}


def todo_left(impl: dict, keys: list[str]) -> list[str]:
    left = []
    for k in keys:
        obj = impl[k]
        if isinstance(obj, type):
            for m in ("hash_chain", "lookup", "allocate", "free_blocks"):
                if "raise NotImplementedError" in inspect.getsource(getattr(obj, m)):
                    left.append(f"{obj.__name__}.{m}")
        elif "raise NotImplementedError" in inspect.getsource(obj):
            left.append(obj.__name__)
    return left


class Checker:
    def __init__(self, quiet=False):
        self.results: dict[str, bool] = {}
        self.quiet = quiet

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.results[name] = bool(ok)
        if not self.quiet:
            print(f"CHECK {name} {detail}: {'PASS' if ok else 'FAIL'}", flush=True)
        return ok

    def guard(self, name: str, fn):
        """Run one check function; an exception counts as a FAIL of `name` (a planted bug may crash a case)."""
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            if not self.quiet:
                traceback.print_exc(limit=2)
            self.check(name, False, f"raised {type(e).__name__}: {e}")


# ---------------------------------------------------------------------------------------------- helpers
def mk_engine(impl, cfg: SchedConfig, num_blocks: int, bs: int, prefix=True):
    pool = impl["pool"](num_blocks, bs, prefix)
    return Engine(cfg, pool, impl["schedule_step"], StepCost())


def req(rid, prompt, max_new, arrival=0.0, seed=None):
    stable = sum((i + 1) * ord(ch) for i, ch in enumerate(rid)) % 997      # str hash() is salted per process
    return Request(rid, list(prompt), max_new, arrival, seed=stable if seed is None else seed)


def one_step(engine: Engine, t: float):
    """Schedule, 'run' for 1 time unit, apply. Returns (plan, finished in this step)."""
    plan = engine.schedule_step(engine, t)
    done = []
    apply_step(plan, engine.pool, t + 1.0, done)
    engine.running = [r for r in engine.running if r.state != "finished"]
    engine.pool.check_invariants()
    return plan, done


def nn(plan):
    return {rid: n for rid, n in plan.num_new.items()}


# ---------------------------------------------------------------------------------------------- pool (TODO 1)
def test_pool(impl, c: Checker):
    P = impl["pool"]

    def chain():
        p = P(8, 4)
        toks = list(range(10))
        h = p.hash_chain(toks)
        h0 = block_digest(NONE_HASH, (0, 1, 2, 3))
        h1 = block_digest(h0, (4, 5, 6, 7))
        cont = p.hash_chain(toks[:4]) + p.hash_chain(toks[4:8], parent=h[0] if h else None)
        other = p.hash_chain([99] + toks[1:10])
        ok = len(h) == 2 and h == [h0, h1] and cont == h and len(other) == 2 and other[1] != h[1]
        c.check("pool.chain", ok, f"2 full blocks of 10 tokens, chained to the parent; a different block 0 changes "
                f"block 1's hash ({'yes' if len(other) == 2 and len(h) == 2 and other[1] != h[1] else 'no'})")
    c.guard("pool.chain", chain)

    def alloc_free():
        p = P(8, 4)
        a = p.allocate(3)
        refs = [p.blocks[b].ref for b in (a or [])]
        none = p.allocate(6)
        ok1 = a == [0, 1, 2] and refs == [1, 1, 1] and p.num_free == 5 and none is None and p.num_free == 5
        p.free_blocks([2, 1, 0])
        order = list(p.free.keys())
        p.check_invariants()
        ok2 = order == [2, 1, 0, 3, 4, 5, 6, 7] and p.num_free == 8
        c.check("pool.alloc_free", ok1 and ok2, f"allocate(3) -> {a}, allocate(6) with 5 free -> {none}, "
                f"free order after free([2,1,0]) of unhashed blocks {order} (must be [2, 1, 0, 3, ...]: to the front)")
    c.guard("pool.alloc_free", alloc_free)

    def evict_lru():
        p = P(4, 4)
        a = p.allocate(2)
        hA, hB = p.hash_chain(list(range(8)))
        p.cache_full_blocks(a, [hA, hB])
        p.free_blocks(list(reversed(a)))
        hit_after_free = p.lookup([hA, hB])
        b = p.allocate(3)
        hit_after_alloc = p.lookup([hA, hB])
        p.check_invariants()
        ok = (hit_after_free == [0, 1] and b == [2, 3, 1] and hit_after_alloc == [0] and p.evictions == 1
              and hB not in p.cached and p.blocks[0].hash == hA)
        c.check("pool.evict_lru", ok, f"freed cached blocks still hit {hit_after_free}; allocate(3) took {b}, "
                f"evicting {p.evictions} (block 1, freed last); hit afterwards {hit_after_alloc}")
    c.guard("pool.evict_lru", evict_lru)

    def lookup_stop():
        p = P(8, 4)
        hs = p.hash_chain(list(range(12)))
        a = p.allocate(3)
        p.cache_full_blocks([a[0], a[2]], [hs[0], hs[2]])   # block 1 never cached
        hit = p.lookup(hs)
        off = P(8, 4, enable_prefix_caching=False)
        ok = hit == [a[0]] and off.lookup(hs) == []
        c.check("pool.lookup_prefix", ok, f"cached blocks 0 and 2 of a chain -> hit {hit} (stops at the miss); "
                f"caching off -> []")
    c.guard("pool.lookup_prefix", lookup_stop)

    def share():
        p = P(4, 4)
        a = p.allocate(1)
        h = p.hash_chain([1, 2, 3, 4])
        p.cache_full_blocks(a, h)
        hit = p.lookup(h)
        p.touch(hit)
        r2 = p.blocks[a[0]].ref
        p.free_blocks(a)          # first owner finishes
        alive = p.blocks[a[0]].ref == 1 and a[0] not in p.free
        p.free_blocks(a)          # second owner finishes
        p.check_invariants()
        ok = hit == a and r2 == 2 and alive and p.blocks[a[0]].ref == 0 and a[0] in p.free and p.blocks[a[0]].hash == h[0]
        c.check("pool.share_refcount", ok, f"two owners -> ref {r2}; after the first frees: still in use = {alive}; "
                f"after both: free with its hash kept")
    c.guard("pool.share_refcount", share)


# ---------------------------------------------------------------------------------------------- step (TODO 2)
def test_step(impl, c: Checker):
    def budget_chunked():
        e = mk_engine(impl, SchedConfig(max_num_batched_tokens=128), 1000, 16, prefix=False)
        for i in range(3):
            e.add(req(f"r{i}", range(i * 1000, i * 1000 + 100), 5))
        p1, _ = one_step(e, 0)
        p2, _ = one_step(e, 1)
        ok = nn(p1) == {"r0": 100, "r1": 28} and nn(p2) == {"r0": 1, "r1": 72, "r2": 55}
        ok = ok and all(p.total_tokens <= 128 for p in (p1, p2))
        c.check("step.budget_chunked", ok, f"budget 128, three 100-token prompts: step 1 {nn(p1)}, step 2 {nn(p2)}")
    c.guard("step.budget_chunked", budget_chunked)

    def no_chunk():
        e = mk_engine(impl, SchedConfig(max_num_batched_tokens=128, enable_chunked_prefill=False), 1000, 16, False)
        for i in range(3):
            e.add(req(f"r{i}", range(i * 1000, i * 1000 + 100), 5))
        p1, _ = one_step(e, 0)
        p2, _ = one_step(e, 1)
        ok = nn(p1) == {"r0": 100} and nn(p2) == {"r0": 1, "r1": 100} and len(e.waiting) == 1
        c.check("step.no_chunk", ok, f"chunking off: step 1 {nn(p1)}, step 2 {nn(p2)} (r2 waits behind r1)")
    c.guard("step.no_chunk", no_chunk)

    def seqs_and_threshold():
        e = mk_engine(impl, SchedConfig(max_num_batched_tokens=1000, max_num_seqs=2), 1000, 16, False)
        for i in range(3):
            e.add(req(f"r{i}", range(i * 1000, i * 1000 + 50), 5))
        p1, _ = one_step(e, 0)
        e2 = mk_engine(impl, SchedConfig(max_num_batched_tokens=128, long_prefill_token_threshold=32), 1000, 16, False)
        for i in range(5):
            e2.add(req(f"q{i}", range(i * 1000, i * 1000 + 100), 5))
        p2, _ = one_step(e2, 0)
        ok = nn(p1) == {"r0": 50, "r1": 50} and nn(p2) == {"q0": 32, "q1": 32, "q2": 32, "q3": 32}
        c.check("step.seqs_threshold", ok, f"max_num_seqs 2 -> {nn(p1)}; long_prefill_token_threshold 32, budget "
                f"128 -> {nn(p2)}")
    c.guard("step.seqs_threshold", seqs_and_threshold)

    P = list(range(500, 564))     # a 64-token prompt = 4 blocks of 16

    def prefix_hit():
        e = mk_engine(impl, SchedConfig(), 64, 16, True)
        e.add(req("a", P, 2))
        t = 0
        while e.has_work():
            one_step(e, t)
            t += 1
        b = req("b", P[:48] + list(range(9000, 9020)), 2)
        d = req("d", P, 2)
        e.add(b)
        e.add(d)
        p, _ = one_step(e, t)
        ok = nn(p) == {"b": 20, "d": 16} and b.num_cached == 48 and d.num_cached == 48
        c.check("step.prefix_hit", ok, f"after 'a' (64-token prompt) finished: 'b' shares 48 tokens -> computes "
                f"{nn(p).get('b')}; 'd' = the same 64-token prompt -> computes {nn(p).get('d')} (the last block is "
                f"recomputed so the step has logits to sample from)")
    c.guard("step.prefix_hit", prefix_hit)

    def prefix_isolation():
        e = mk_engine(impl, SchedConfig(), 64, 16, True)
        e.add(req("a", P, 2))
        t = 0
        while e.has_work():
            one_step(e, t)
            t += 1
        x = req("x", P[16:48] + list(range(9000, 9010)), 2)   # a's block 1 content, but at position 0
        e.add(x)
        p, _ = one_step(e, t)
        ok = x.num_cached == 0 and nn(p) == {"x": 42}
        c.check("step.prefix_isolation", ok, f"a prompt that starts with a's SECOND block: cached {x.num_cached} "
                f"tokens (must be 0: those K/V attended to a's first block)")
    c.guard("step.prefix_isolation", prefix_isolation)

    def preempt_recompute():
        e = mk_engine(impl, SchedConfig(max_num_batched_tokens=64), 6, 4, False)
        r0, r1 = req("r0", range(8), 12), req("r1", range(100, 108), 12)
        e.add(r0)
        e.add(r1)
        t, first = 0, None
        while e.has_work() and t < 200:
            plan, _ = one_step(e, t)
            if plan.preempted and first is None:
                first = (t, [r.rid for r in plan.preempted], r1.state, r1.num_computed, e.waiting[0].rid if e.waiting
                         else None, r1.num_preemptions, e.pool.num_free, len(r0.blocks))
            t += 1
        ok = (first is not None and first[1] == ["r1"] and first[2] == WAITING and first[3] == 0 and first[4] == "r1"
              and first[5] == 1 and first[6] == 2 and first[7] == 4)
        ok = ok and len(r0.out) == 12 and len(r1.out) == 12 and e.pool.num_free == 6 and r1.recomputed == 12
        c.check("step.preempt_recompute", ok, f"6 blocks of 4, two 8-token prompts x 12 new tokens: first preemption "
                f"(step, victims, state, num_computed, waiting[0], n_preempt, free, r0 blocks) = {first}; both "
                f"finished {len(r0.out)}/{len(r1.out)} tokens; free at the end {e.pool.num_free}/6; r1 recomputed "
                f"{r1.recomputed}")
    c.guard("step.preempt_recompute", preempt_recompute)

    def static():
        e = mk_engine(impl, SchedConfig(static=True), 100, 16, False)
        e.add(req("a", range(10), 3))
        one_step(e, 0)
        e.add(req("b", range(50, 60), 3))
        p, _ = one_step(e, 1)
        ok = nn(p) == {"a": 1}
        c.check("step.static", ok, f"static batching: 'b' arrives while 'a' runs -> step {nn(p)} (b waits for the "
                f"wave to finish)")
    c.guard("step.static", static)


# ---------------------------------------------------------------------------------------------- metrics (TODO 3)
def test_metrics(impl, c: Checker):
    M, Q = impl["request_metrics"], impl["percentile"]

    def hand():
        r = req("m", [1], 4)
        r.token_times = [0.5, 0.6, 0.8, 0.9]
        m = M(r)
        m2 = M(r, 0.2)
        r1 = req("one", [1], 1)
        r1.token_times = [0.7]
        m1 = M(r1)
        ok = (abs(m["ttft"] - 0.5) < 1e-12 and abs(m["tpot"] - 0.4 / 3) < 1e-12 and abs(m["e2e"] - 0.9) < 1e-12
              and all(abs(a - b) < 1e-12 for a, b in zip(m["itl"], [0.1, 0.2, 0.1])) and len(m["itl"]) == 3
              and m["n_out"] == 4 and abs(m2["ttft"] - 0.3) < 1e-12 and m1["tpot"] is None)
        c.check("metrics.hand", ok, f"tokens at 0.5/0.6/0.8/0.9 s: TTFT {m['ttft']:.4f}, TPOT {m['tpot']}, ITL "
                f"{[round(x, 4) for x in m['itl']]}, e2e {m['e2e']:.4f}; 1-token output TPOT {m1['tpot']}")
    c.guard("metrics.hand", hand)

    def pct():
        xs = list(range(1, 101))
        got = (Q(xs, 50), Q(xs, 99), Q(xs, 100), Q(xs, 0), Q([3, 1, 2], 50), Q(list(range(10)), 99))
        ok = got == (50, 99, 100, 1, 2, 9) and math.isnan(Q([], 50))
        c.check("metrics.percentile", ok, f"nearest rank on 1..100 p50/p99/p100/p0, [3,1,2] p50, 0..9 p99 = {got}")
    c.guard("metrics.percentile", pct)

    def queueing():
        r = req("q", [1], 2, arrival=0.0)
        r.first_scheduled = 0.4
        r.token_times = [0.5, 0.6]
        m = M(r)
        ok = abs(m["ttft"] - 0.5) < 1e-12
        c.check("metrics.queueing", ok, f"sent at 0.0, first scheduled at 0.4, first token at 0.5: TTFT "
                f"{m['ttft']:.3f} (must include the 0.4 s spent waiting)")
    c.guard("metrics.queueing", queueing)


# ---------------------------------------------------------------------------------------------- sim parity
def mixed_workload(seed=0, n=80):
    rng = random.Random(seed)
    shared = [rng.randrange(100, 30000) for _ in range(96)]
    out = []
    for i in range(n):
        plen = rng.choice([20, 70, 150, 300])
        prompt = (shared[: rng.choice([0, 32, 96])] + [rng.randrange(100, 30000) for _ in range(plen)])
        out.append(Request(f"w{i}", prompt, rng.choice([1, 8, 40, 120]), arrival=rng.uniform(0, 0.5), seed=i))
    return out


def run_mixed(impl, blocks=120):
    cfg = SchedConfig(max_num_batched_tokens=256, max_num_seqs=32)
    e = Engine(cfg, impl["pool"](blocks, 16, True), impl["schedule_step"], StepCost())
    orig = e.schedule_step

    def checked(engine, t):
        plan = orig(engine, t)
        engine.pool.check_invariants()
        return plan
    e.schedule_step = checked
    fin, t_end = run_engine(e, arrivals=mixed_workload())
    h = hashlib.sha256()
    for r in sorted(fin, key=lambda r: r.rid):
        h.update(f"{r.rid}:{r.out}:{[round(x, 9) for x in r.token_times]};".encode())
    return {"finished": len(fin), "t_end": t_end, "steps": e.steps, "preemptions": e.preemptions,
            "free_end": e.pool.num_free, "digest": h.hexdigest()[:16],
            "ttft_p99": impl["percentile"]([impl["request_metrics"](r)["ttft"] for r in fin], 99)}


def test_sim(impl, c: Checker):
    def parity():
        a, b = run_mixed(impl), run_mixed(REF.IMPL)
        ok = a == b and a["finished"] == 80 and a["free_end"] == 120 and a["preemptions"] > 0
        c.check("sim.parity", ok, f"80 mixed requests, 120 blocks: impl {a} vs ref digest {b['digest']}")
    c.guard("sim.parity", parity)


TESTS = {"pool": test_pool, "step": test_step, "metrics": test_metrics, "sim": test_sim}


def run_all(impl, groups, c: Checker) -> int:
    rc = 0
    for g in groups:
        left = todo_left(impl, GROUPS[g])
        if left:
            print(f"INCOMPLETE {g}: TODOs left in my_sched.py: {', '.join(left)}", flush=True)
            rc = 3
            continue
        TESTS[g](impl, c)
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--impl", choices=["ref", "mine"], default="ref")
    ap.add_argument("--tests", default="pool,step,metrics,sim")
    ap.add_argument("--controls", default="", help="'all' or a comma list: run each planted bug instead")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    groups = [g for g in a.tests.split(",") if g]
    out = {"impl": a.impl, "groups": groups}
    if a.controls:
        import sched_controls as SC
        names = list(SC.CONTROLS) if a.controls == "all" else a.controls.split(",")
        verdicts = {}
        for name in names:
            c = Checker(quiet=True)
            run_all(SC.build(name), list(TESTS), c)
            failed = sorted(k for k, v in c.results.items() if not v)
            must = SC.CONTROLS[name][1]
            det = all(m in failed for m in must)
            verdicts[name] = {"failed": failed, "must_fail": must, "detected": det}
            print(f"VERDICT {name}: failed {failed} -> {'DETECTED' if det else 'MISSED'} (must fail {must})",
                  flush=True)
        out["controls"] = verdicts
        n_det = sum(v["detected"] for v in verdicts.values())
        ok = n_det == len(verdicts)
        print(f"CHECK_SCHED controls: {n_det}/{len(verdicts)} detected: {'PASSED' if ok else 'FAILED'}", flush=True)
        if a.json:
            Path(a.json).write_text(json.dumps(out, indent=1))
        sys.exit(0 if ok else 1)
    if a.impl == "mine":
        import my_sched
        impl = my_sched.IMPL
    else:
        impl = REF.IMPL
    c = Checker()
    rc = run_all(impl, groups, c)
    n_fail = sum(not v for v in c.results.values())
    out["results"] = c.results
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    if rc == 3:
        print(f"CHECK_SCHED (impl {a.impl}, tests {a.tests}): INCOMPLETE ({len(c.results)} checks ran, {n_fail} "
              f"failed); exit 3", flush=True)
        sys.exit(3)
    status = "PASSED" if n_fail == 0 else "FAILED"
    print(f"CHECK_SCHED (impl {a.impl}, tests {a.tests}): {len(c.results)} checks, {n_fail} failed: {status}",
          flush=True)
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
