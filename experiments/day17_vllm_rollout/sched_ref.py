"""Day 17 - the REFERENCE for the three exercises in my_sched.py (read it after your version runs).

TODO 1  RefBlockPool        paged KV blocks: chain hashes, longest-prefix lookup, allocate with LRU eviction, free
TODO 2  schedule_step       one vLLM-v1-style step: running first, token budget, chunked prefill, prefix hits,
                            recompute preemption of the newest running request when blocks run out
TODO 3  request_metrics     TTFT / TPOT / ITL / e2e from per-token timestamps; nearest-rank percentile

Where each piece lives in vLLM v0.33.0 (GUIDE Block 3, lines printed by find_symbols.py):
  hash_chain      v1/core/kv_cache_utils.py  hash_block_tokens (parent hash, block tokens, extra keys)
  lookup          v1/core/single_type_kv_cache_manager.py  FullAttentionManager.find_longest_cache_hit
  allocate/free   v1/core/block_pool.py  get_new_blocks / free_blocks / touch, FreeKVCacheBlockQueue (kv_cache_utils)
  schedule_step   v1/core/sched/scheduler.py  Scheduler.schedule (running loop, then waiting loop), _preempt_request
"""

from __future__ import annotations

import math

from sched_common import (
    NONE_HASH, RUNNING, WAITING, BlockPoolBase, Engine, Request, StepPlan, block_digest, blocks_needed, commit_blocks,
)


# ---------------------------------------------------------------------------------------------- TODO 1 reference
class RefBlockPool(BlockPoolBase):
    def hash_chain(self, tokens: list[int], parent: bytes | None = None) -> list[bytes]:
        """Hashes of the FULL blocks of `tokens` (a partial tail block gets none), each chained to its parent.
        `parent` continues a chain: hash_chain(a + b) == hash_chain(a) + hash_chain(b, parent=hash_chain(a)[-1])
        when len(a) is a multiple of the block size."""
        bs = self.block_size
        out, prev = [], parent or NONE_HASH
        for i in range(len(tokens) // bs):
            prev = block_digest(prev, tuple(tokens[i * bs: (i + 1) * bs]))
            out.append(prev)
        return out

    def lookup(self, hashes: list[bytes]) -> list[int]:
        """The longest prefix of `hashes` that is cached, as block ids. Stops at the first miss: block i is only
        reusable if blocks 0..i-1 are too (its K/V were computed attending to them)."""
        if not self.enable_prefix_caching:
            return []
        hit = []
        for h in hashes:
            bid = self.cached.get(h)
            if bid is None:
                break
            hit.append(bid)
        return hit

    def allocate(self, n: int) -> list[int] | None:
        """n fresh blocks with ref 1, taken from the FRONT of the free queue (least recently freed). A block that
        still carries a hash is evicted from the prefix cache first. All or nothing: None if fewer than n are free."""
        if n > len(self.free):
            return None
        out = []
        for _ in range(n):
            bid, _ = self.free.popitem(last=False)
            b = self.blocks[bid]
            if b.hash is not None:
                if self.cached.get(b.hash) == bid:
                    del self.cached[b.hash]
                b.hash = None
                self.evictions += 1
            b.ref = 1
            out.append(bid)
        return out

    def free_blocks(self, block_ids: list[int]) -> None:
        """Drop one reference per block (vLLM BlockPool.free_blocks). A block whose count reaches 0:
          - with a hash: to the BACK of the free queue, hash KEPT (a prefix hit until someone needs the space; LRU)
          - without one (a partial tail block, or caching off): to the FRONT, reused first (it can never be a hit)
        Both groups keep the given order. The caller passes a request's blocks in reverse order, so its tail is
        evicted before its (more shareable) head."""
        first, last = [], []
        for bid in block_ids:
            b = self.blocks[bid]
            assert b.ref > 0, f"double free of block {bid}"
            b.ref -= 1
            if b.ref == 0:
                (last if b.hash is not None and self.enable_prefix_caching else first).append(bid)
        for bid in reversed(first):          # prepend, keeping `first` in order at the very front
            self.free[bid] = None
            self.free.move_to_end(bid, last=False)
        for bid in last:
            self.free[bid] = None


# ---------------------------------------------------------------------------------------------- TODO 2 reference
def preempt(engine: Engine, r: Request, plan: StepPlan) -> None:
    """Recompute preemption (vLLM v1's only mode; Scheduler._preempt_request): free every block, forget the
    computed K/V (num_computed = 0), keep the generated tokens, and put the request at the FRONT of the waiting
    queue. If it was already scheduled in this step, give its tokens back to the budget (the caller does that)."""
    engine.running.remove(r)
    engine.pool.free_blocks(list(reversed(r.blocks)))
    r.recomputed += r.num_computed
    r.blocks, r.num_computed, r.num_cached_blocks = [], 0, 0
    r.state = WAITING
    r.num_preemptions += 1
    engine.waiting.appendleft(r)
    plan.preempted.append(r)


def schedule_step(engine: Engine, now: float) -> StepPlan:
    cfg, pool = engine.cfg, engine.pool
    bs = pool.block_size
    plan = StepPlan()
    budget = cfg.max_num_batched_tokens
    running_at_start = bool(engine.running)

    def cap(n: int) -> int:
        if cfg.long_prefill_token_threshold > 0:
            n = min(n, cfg.long_prefill_token_threshold)
        return n

    # (1) the running requests first, oldest first (decodes and unfinished prefill chunks alike)
    i = 0
    while i < len(engine.running) and budget > 0:
        r = engine.running[i]
        remaining = r.num_tokens - r.num_computed
        n = cap(min(remaining, budget))
        if n < remaining and not cfg.enable_chunked_prefill:
            i += 1                                  # cannot take a partial prompt: skip it this step
            continue
        need = blocks_needed(r.num_computed + n, bs) - len(r.blocks)
        while need > pool.num_free:                 # out of blocks: preempt the NEWEST running request
            victim = engine.running[-1]
            if victim.rid in plan.num_new:          # already scheduled this step: return its tokens
                budget += plan.num_new.pop(victim.rid)
                plan.scheduled.remove(victim)
            preempt(engine, victim, plan)
            if victim is r:
                break
        if r.state != RUNNING:                      # r preempted itself: nothing older is left to schedule
            break
        if need > 0:
            r.blocks += pool.allocate(need)
        commit_blocks(pool, r, r.num_computed + n)
        plan.scheduled.append(r)
        plan.num_new[r.rid] = n
        budget -= n
        i += 1

    # (2) waiting requests, FCFS, only if this step preempted nobody (vLLM: same rule)
    if plan.preempted or (cfg.static and running_at_start):
        return plan
    while engine.waiting and budget > 0 and len(engine.running) < cfg.max_num_seqs:
        r = engine.waiting[0]
        hits: list[int] = []
        if cfg.enable_prefix_caching:
            # Never hit the LAST token: the step must compute >= 1 token to get logits to sample from.
            n_full = (r.num_tokens - 1) // bs
            have = len(r.block_hashes)
            if have < n_full:
                parent = r.block_hashes[-1] if have else None
                r.block_hashes += pool.hash_chain(r.tokens[have * bs: n_full * bs], parent)
            hits = pool.lookup(r.block_hashes[:n_full])
        num_cached = len(hits) * bs
        remaining = r.num_tokens - num_cached
        n = cap(min(remaining, budget))
        if n < remaining and not cfg.enable_chunked_prefill:
            break                                   # FCFS: a prompt that does not fit blocks everyone behind it
        need = blocks_needed(num_cached + n, bs) - len(hits)
        revive = sum(1 for bid in hits if pool.blocks[bid].ref == 0)   # hit blocks sitting in the free queue
        if need + revive > pool.num_free:
            break                                   # no preemption for waiting requests: wait
        pool.touch(hits)
        r.blocks = hits + pool.allocate(need)
        r.num_computed, r.num_cached_blocks = num_cached, len(hits)
        commit_blocks(pool, r, num_cached + n)
        if r.num_preemptions == 0:
            r.num_cached = num_cached
        r.state = RUNNING
        engine.waiting.popleft()
        engine.running.append(r)
        plan.scheduled.append(r)
        plan.admitted.append(r)
        plan.num_new[r.rid] = n
        budget -= n
    return plan


# ---------------------------------------------------------------------------------------------- TODO 3 reference
def request_metrics(r: Request, t_start: float | None = None) -> dict:
    """Latency metrics of one finished request. t_start: when the latency clock starts (default r.arrival, the
    intended send time; passing the actual send time of a client that fell behind under-reports queueing)."""
    t0 = r.arrival if t_start is None else t_start
    ts = r.token_times
    itl = [b - a for a, b in zip(ts, ts[1:])]
    return {
        "ttft": ts[0] - t0,
        "tpot": (ts[-1] - ts[0]) / (len(ts) - 1) if len(ts) > 1 else None,   # mean ITL, TTFT excluded
        "itl": itl,
        "e2e": ts[-1] - t0,
        "n_out": len(ts),
    }


def percentile(xs: list[float], q: float) -> float:
    """Nearest-rank percentile: the smallest value with at least q % of the samples at or below it."""
    s = sorted(xs)
    if not s:
        return math.nan
    k = max(0, min(len(s) - 1, math.ceil(q / 100.0 * len(s)) - 1))
    return s[k]


IMPL = {"pool": RefBlockPool, "schedule_step": schedule_step, "request_metrics": request_metrics,
        "percentile": percentile}
