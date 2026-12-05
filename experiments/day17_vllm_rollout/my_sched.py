"""Day 17 - YOUR pieces of the CPU scheduler simulator. Fill in the TODOs in order (GUIDE Block 2). Keep the names
and signatures. All checks run on the server (CPU only, no GPU needed):

  Stage 1  TODO 1 MyBlockPool       -> python experiments/day17_vllm_rollout/check_sched.py --impl mine --tests pool
  Stage 2  TODO 2 schedule_step     -> python experiments/day17_vllm_rollout/check_sched.py --impl mine --tests step
  Stage 3  TODO 3 request_metrics   -> python experiments/day17_vllm_rollout/check_sched.py --impl mine --tests metrics
           all + simulator parity   -> python experiments/day17_vllm_rollout/check_sched.py --impl mine

While a function still contains `raise NotImplementedError`, check_sched.py prints INCOMPLETE for its group and exits
3, and sim.py --impl mine exits 3 before simulating. The reference is sched_ref.py: read it after your version runs.
The data structures you work on (Block, BlockPoolBase.free / .cached, Request, StepPlan, SchedConfig) and the parts
that are not exercises (apply_step, run_engine, the cost model) are in sched_common.py: read its docstrings first.
"""

from __future__ import annotations

import math  # noqa: F401

from sched_common import (  # noqa: F401
    NONE_HASH,
    RUNNING,
    WAITING,
    BlockPoolBase,
    Engine,
    Request,
    StepPlan,
    block_digest,
    blocks_needed,
    commit_blocks,
)


# ---------------------------------------------------------------------------------------------- TODO 1 (35 min)
class MyBlockPool(BlockPoolBase):
    """A paged KV block pool with reference counts and a prefix-hash table (GUIDE §2).

    State (from BlockPoolBase): self.blocks[bid] (.ref, .hash), self.free (OrderedDict bid -> None, front = evict
    first; a block is in it exactly when ref == 0), self.cached (hash -> bid), self.evictions, self.block_size.
    check_invariants() must hold after every call.
    """

    def hash_chain(self, tokens: list[int], parent: bytes | None = None) -> list[bytes]:
        """TODO(1a): one hash per FULL block of `tokens` (no hash for a partial tail block), block i's hash computed
        from block i-1's hash and its own tokens: block_digest(prev, tuple(block_tokens)); prev starts at `parent`
        or NONE_HASH. Why must the parent be in the hash (GUIDE P3)?"""
        previous = NONE_HASH if parent is None else parent
        hashes = []
        for start in range(0, len(tokens), self.block_size):
            block_tokens = tuple(tokens[start : start + self.block_size])
            if len(block_tokens) < self.block_size:
                break  # stop at the first partial block
            current = block_digest(
                previous, block_tokens
            )  # compute the hash for the current block using the previous hash and the current block's tokens
            hashes.append(current)
            previous = current  # update the previous hash for the next iteration
        return hashes

    def lookup(self, hashes: list[bytes]) -> list[int]:
        """TODO(1b): the block ids of the longest cached PREFIX of `hashes` (stop at the first miss); [] when prefix
        caching is off. Do not touch reference counts here (the scheduler calls touch() when it commits)."""
        result = []
        if not self.enable_prefix_caching:
            return []
        for h in hashes:
            if h in self.cached:
                result.append(self.cached[h])
            else:
                break  # stop at the first miss
        return result

    def allocate(self, n: int) -> list[int] | None:
        """TODO(1c): n blocks from the FRONT of self.free, each with ref 1. All or nothing: return None (and change
        nothing) if fewer than n are free. A block that still has a hash is a cached block being evicted: remove its
        self.cached entry (only if it points at this block), clear .hash, count self.evictions += 1."""
        if self.num_free < n:
            return None  # not enough free blocks available
        allocated_blocks = []
        for _ in range(n):
            block_id, _ = self.free.popitem(last=False)
            block = self.blocks[block_id]
            block.ref = 1  # set reference count to 1
            allocated_blocks.append(block_id)
            if block.hash is not None:
                # If the block has a hash, it is being evicted from the cache
                if self.cached.get(block.hash) == block_id:
                    del self.cached[
                        block.hash
                    ]  # remove from cached if it points to this block
                block.hash = None  # clear the hash
                self.evictions += 1  # increment eviction count
        return allocated_blocks

    def free_blocks(self, block_ids: list[int]) -> None:
        """TODO(1d): one reference less per block, in the given order. A block reaching 0 WITH a hash (and prefix
        caching on) goes to the BACK of self.free and KEEPS its hash (still a prefix hit until it is reused); one
        WITHOUT a hash goes to the FRONT (reused first: it can never be a hit). Each group keeps the given order, so
        free_blocks([2, 1, 0]) of unhashed blocks leaves self.free = [2, 1, 0, ...]. Assert against a double free.
        (OrderedDict.move_to_end(key, last=False) moves a key to the front.)"""
        to_front = []
        for block_id in block_ids:
            block = self.blocks[block_id]
            assert block.ref > 0, f"Double free detected for block {block_id}"
            block.ref -= 1  # decrement reference count
            if (
                block.ref > 0
            ):  # the block still has references after decrementing, so we don't need to move it to free yet
                continue
            if block.hash is not None and self.enable_prefix_caching:
                # Block has a hash and prefix caching is enabled, move to the back of free
                self.free[block_id] = None  # add to the back of free
            else:
                # Block has no hash or prefix caching is disabled, move to the front of free
                to_front.append(block_id)

        for block_id in reversed(to_front):
            self.free[block_id] = None  # add to the back of free first
            self.free.move_to_end(block_id, last=False)  # move to the front of free


# ---------------------------------------------------------------------------------------------- TODO 2 (45 min)
def schedule_step(engine: Engine, now: float) -> StepPlan:
    """TODO(2): one engine step (GUIDE §1 and §2; vLLM Scheduler.schedule). Return a StepPlan; do NOT advance
    num_computed (apply_step does that after the 'GPU' ran the step).

    budget = engine.cfg.max_num_batched_tokens
    (2a) Running requests first, in list order. n = remaining tokens (num_tokens - num_computed), at most the budget
         (and at most cfg.long_prefill_token_threshold when that is > 0). Without chunked prefill a request that
         cannot take all remaining tokens is skipped this step.
    (2b) Blocks: the request needs blocks_needed(num_computed + n, block_size) - len(r.blocks) more. While the pool has
         fewer free blocks than that, preempt the NEWEST running request (engine.running[-1]): free its blocks (in
         reverse order), num_computed = 0, num_cached_blocks = 0, blocks = [], state WAITING, num_preemptions += 1,
         recomputed += the num_computed it lost, put it at the FRONT of engine.waiting, remove it from engine.running,
         append it to plan.preempted. If the victim is the request itself, stop scheduling running requests.
         After allocating, call commit_blocks(pool, r, r.num_computed + n): like vLLM's allocate_slots, it registers
         the hashes of the blocks that will be FULL after this step right away, so a later request in the SAME step
         (another sample of the same prompt) can already hit them. Same call for an admitted request in (2c).
    (2c) Waiting requests (FCFS) only if this step preempted nobody, and not at all when cfg.static and the running
         set was non-empty at the start of the step. Stop when the budget is 0 or len(running) == cfg.max_num_seqs.
         Prefix hit: hash the first (num_tokens - 1) // block_size full blocks (extend r.block_hashes, which may
         already hold some), pool.lookup(...). n = remaining after the hit, budget-capped as in (2a); without
         chunking a prompt that does not fit stops the loop (FCFS). Needed blocks + hit blocks that sit in the free
         queue (ref 0) must fit in pool.num_free, else stop. Then pool.touch(hits), allocate, set r.blocks,
         r.num_computed = hit tokens, r.num_cached_blocks = len(hits), r.num_cached (first admission only), state
         RUNNING, move it from waiting to running, record it in plan.scheduled / plan.admitted / plan.num_new.
    """
    cfg = engine.cfg
    plan = StepPlan()
    budget = cfg.max_num_batched_tokens
    pool = engine.pool
    had_running = bool(engine.running)
    for r in engine.running:
        if budget == 0:
            break
        remaining_tokens = r.num_tokens - r.num_computed
        n = min(remaining_tokens, budget)
        if cfg.long_prefill_token_threshold > 0:
            # long_prefill_token_threshold means the capacity of a single request's tokens per step
            n = min(n, cfg.long_prefill_token_threshold)
        if n == 0:
            continue
        if not cfg.enable_chunked_prefill and n < remaining_tokens:
            continue
        tokens_after = r.num_computed + n
        extra = blocks_needed(tokens_after, pool.block_size) - len(r.blocks)
        current_preempted = False
        while pool.num_free < extra:
            victim = engine.running.pop()

            victim.recomputed += victim.num_computed
            pool.free_blocks(list(reversed(victim.blocks)))
            victim.num_computed = 0
            victim.num_cached_blocks = 0
            victim.blocks = []
            victim.num_preemptions += 1
            victim.state = WAITING
            engine.waiting.appendleft(victim)
            plan.preempted.append(victim)
            if victim is r:
                current_preempted = True
                break
        if current_preempted:
            break
        new_blocks = pool.allocate(extra)
        assert new_blocks is not None, "Allocation failed despite preemption"
        r.blocks.extend(new_blocks)
        commit_blocks(pool, r, tokens_after)
        plan.scheduled.append(r)
        plan.num_new[r.rid] = n
        budget -= n
    if plan.preempted or (cfg.static and had_running):
        return plan
    while engine.waiting and budget > 0 and len(engine.running) < cfg.max_num_seqs:
        r = engine.waiting[0]
        bs = pool.block_size
        hits = []
        if pool.enable_prefix_caching:
            candidate_blocks = (
                r.num_tokens - 1
            ) // bs  # number of full blocks to consider for prefix hashing
            have = len(r.block_hashes)  # number of blocks already hashed
            if have < candidate_blocks:
                parent = r.block_hashes[-1] if have else None
                missing_tokens = r.tokens[have * bs : candidate_blocks * bs]
                r.block_hashes.extend(pool.hash_chain(missing_tokens, parent))
            hits = pool.lookup(r.block_hashes[:candidate_blocks])
        hit_tokens = len(hits) * bs
        remaining = r.num_tokens - hit_tokens
        n = min(remaining, budget)
        if cfg.long_prefill_token_threshold > 0:
            n = min(n, cfg.long_prefill_token_threshold)
        tokens_after = hit_tokens + n
        new_blocks_needed = blocks_needed(tokens_after, pool.block_size) - len(hits)
        free_hits = sum(1 for bid in hits if pool.blocks[bid].ref == 0)
        if free_hits + new_blocks_needed > pool.num_free:
            break
        if not cfg.enable_chunked_prefill and n < remaining:
            break
        pool.touch(hits)
        new_blocks = pool.allocate(new_blocks_needed)
        assert new_blocks is not None

        r.blocks = hits + new_blocks
        r.num_computed = hit_tokens
        r.num_cached_blocks = len(hits)
        if r.num_preemptions == 0:
            r.num_cached = hit_tokens

        commit_blocks(pool, r, tokens_after)
        engine.waiting.popleft()
        r.state = RUNNING
        engine.running.append(r)

        plan.admitted.append(r)
        plan.scheduled.append(r)
        plan.num_new[r.rid] = n
        budget -= n
    return plan


# ---------------------------------------------------------------------------------------------- TODO 3 (15 min)
def request_metrics(r: Request, t_start: float | None = None) -> dict:
    """TODO(3a): from r.token_times (one timestamp per generated token) and t0 = r.arrival (or t_start):
    {"ttft": first token - t0, "tpot": mean inter-token gap AFTER the first token (None for a 1-token output),
     "itl": list of gaps between consecutive tokens, "e2e": last token - t0, "n_out": number of tokens}."""
    ts = r.token_times
    t0 = r.arrival if t_start is None else t_start
    itl = [later - earlier for earlier, later in zip(ts, ts[1:])]  # inter-token latency
    return {
        "ttft": ts[0] - t0 if ts else None,
        "tpot": sum(itl) / len(itl) if itl else None,
        "itl": itl,
        "e2e": ts[-1] - t0 if ts else None,
        "n_out": len(ts),
    }


def percentile(xs: list[float], q: float) -> float:
    """TODO(3b): nearest-rank percentile: sort, take index ceil(q / 100 * n) - 1 clamped to [0, n - 1]; nan if
    empty. Why do the GUIDE's p99 numbers use this rather than averaging two neighbours?"""
    if not xs:
        return math.nan
    ordered = sorted(xs)
    rank = math.ceil(q / 100 * len(ordered))
    index = max(
        0, min(rank - 1, len(ordered) - 1)
    )  # substract 1 for 0-based index, clamp to 0 to avoid p0 having -1 index
    return ordered[index]


IMPL = {
    "pool": MyBlockPool,
    "schedule_step": schedule_step,
    "request_metrics": request_metrics,
    "percentile": percentile,
}
