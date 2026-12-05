"""Day 17 - negative controls for the scheduler simulator: each plants ONE bug into the reference and names the
checks of check_sched.py that must fail. A control passes (DETECTED) when every check in `must_fail` fails.

    python experiments/day17_vllm_rollout/check_sched.py --controls all
"""

from __future__ import annotations

import sched_ref as R
from sched_common import NONE_HASH, WAITING, block_digest


class _NoParentHash(R.RefBlockPool):
    """Hash each block on its own tokens only: a block that appears after a DIFFERENT prefix (or at a different
    position) collides with a cached one. Its K/V were computed attending to another prefix (and with other RoPE
    positions), so reusing them is silently wrong."""
    def hash_chain(self, tokens, parent=None):
        bs = self.block_size
        return [block_digest(NONE_HASH, tuple(tokens[i * bs:(i + 1) * bs])) for i in range(len(tokens) // bs)]


class _EagerEvict(R.RefBlockPool):
    """free_blocks drops the hash at ref 0: correct memory accounting, but a finished request's prompt is never a
    prefix hit again (prefix caching only works between requests that overlap in time)."""
    def free_blocks(self, block_ids):
        for bid in block_ids:
            b = self.blocks[bid]
            b.ref -= 1
            if b.ref == 0:
                if b.hash is not None and self.cached.get(b.hash) == bid:
                    del self.cached[b.hash]
                b.hash = None
                self.free[bid] = None


class _LruWrongEnd(R.RefBlockPool):
    """allocate takes the MOST recently freed block: the freshest cached prefixes are evicted first."""
    def allocate(self, n):
        if n > len(self.free):
            return None
        out = []
        for _ in range(n):
            bid, _ = self.free.popitem(last=True)
            b = self.blocks[bid]
            if b.hash is not None:
                if self.cached.get(b.hash) == bid:
                    del self.cached[b.hash]
                b.hash = None
                self.evictions += 1
            b.ref = 1
            out.append(bid)
        return out


class _NoTouchRef(R.RefBlockPool):
    """A prefix hit shares the block without taking a reference: when the first owner finishes, the block goes back
    to the free queue while the second request still reads it, and the next allocation overwrites its K/V."""
    def touch(self, block_ids):
        for bid in block_ids:
            if self.blocks[bid].ref == 0:
                del self.free[bid]
                self.blocks[bid].ref = 1


def _preempt_leak(engine, r, plan):
    """Preemption forgets the blocks instead of freeing them: they stay referenced forever (a leak)."""
    engine.running.remove(r)
    r.recomputed += r.num_computed
    r.blocks, r.num_computed, r.num_cached_blocks = [], 0, 0
    r.state = WAITING
    r.num_preemptions += 1
    engine.waiting.appendleft(r)
    plan.preempted.append(r)


def _schedule_leak(engine, now):
    orig = R.preempt
    R.preempt = _preempt_leak
    try:
        return R.schedule_step(engine, now)
    finally:
        R.preempt = orig


def _schedule_ignore_budget(engine, now):
    """Admit and continue every request with ALL its remaining tokens: the step's token count is unbounded, so one
    long prompt makes every decode in the batch wait for it (and a real engine would run out of activation memory)."""
    cfg = engine.cfg
    saved = cfg.max_num_batched_tokens
    cfg.max_num_batched_tokens = 10**9
    try:
        return R.schedule_step(engine, now)
    finally:
        cfg.max_num_batched_tokens = saved


def _metrics_tpot_with_ttft(r, t_start=None):
    m = R.request_metrics(r, t_start)
    m["tpot"] = m["e2e"] / m["n_out"]          # bug: TTFT (queueing + prefill) smeared over every token
    return m


def _metrics_clock_at_schedule(r, t_start=None):
    """Start the latency clock when the ENGINE first scheduled the request, not when the client sent it: the
    queueing delay disappears from TTFT (the coordinated-omission pattern of GUIDE §5)."""
    return R.request_metrics(r, r.first_scheduled if r.first_scheduled is not None else t_start)


CONTROLS = {
    "no_parent_hash": ({"pool": _NoParentHash}, ["pool.chain", "step.prefix_isolation"]),
    "eager_evict": ({"pool": _EagerEvict}, ["pool.evict_lru", "step.prefix_hit"]),
    "lru_wrong_end": ({"pool": _LruWrongEnd}, ["pool.alloc_free", "pool.evict_lru"]),
    "no_touch_ref": ({"pool": _NoTouchRef}, ["pool.share_refcount"]),
    "leak_on_preempt": ({"schedule_step": _schedule_leak}, ["step.preempt_recompute"]),
    "ignore_budget": ({"schedule_step": _schedule_ignore_budget}, ["step.budget_chunked"]),
    "tpot_with_ttft": ({"request_metrics": _metrics_tpot_with_ttft}, ["metrics.hand"]),
    "clock_at_schedule": ({"request_metrics": _metrics_clock_at_schedule}, ["metrics.queueing"]),
}


def build(name: str) -> dict:
    patch, _ = CONTROLS[name]
    impl = dict(R.IMPL)
    impl.update(patch)
    return impl
