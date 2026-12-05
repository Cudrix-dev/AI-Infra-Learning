"""Day 17 - shared pieces of the CPU scheduler simulator (no torch, no GPU; pure Python 3.12).

The simulator models ONE vLLM v1 engine step loop at the granularity vLLM uses:
  * a request is a list of token ids (prompt + generated so far) and a count `num_computed` of tokens whose K/V are
    already in the cache; there is no separate "prefill phase" object - a step schedules `num_new` tokens per request
    (all remaining prompt tokens, a chunk of them, or the 1 token sampled last step), exactly like
    vllm/v1/core/sched/scheduler.py (GUIDE Stop 1);
  * the KV cache is a pool of fixed-size blocks with reference counts and a prefix-hash table (GUIDE §2, Stop 2);
  * one step costs `StepCost.time(...)` seconds of simulated time; a step that completes a request's last
    uncomputed token samples one new token at the END of the step (that token's timestamp).

This file holds the data model and everything that is NOT an exercise: requests, the step plan, the cost model,
`apply_step` (what happens after the GPU ran the step), the base class with the pool's data structures, and
the event loop in `run_engine`. The exercises (my_sched.py) and their reference (sched_ref.py) are:
  TODO 1  BlockPool:   hash_chain, lookup, allocate, free
  TODO 2  schedule_step (token budget, chunked prefill, prefix hits, recompute preemption)
  TODO 3  request_metrics / percentile (TTFT, TPOT, ITL, e2e from per-token timestamps)
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import OrderedDict, deque
from dataclasses import dataclass, field

WAITING, RUNNING, FINISHED = "waiting", "running", "finished"
NONE_HASH = b"\x00" * 8  # the parent of block 0 (vLLM: NONE_HASH, kv_cache_utils.py hash_block_tokens)


def block_digest(parent: bytes, tokens: tuple[int, ...]) -> bytes:
    """The hash of one FULL block given its parent's hash (vLLM hashes (parent, tokens, extra_keys) with sha256)."""
    h = hashlib.sha256()
    h.update(parent)
    h.update(repr(tokens).encode())
    return h.digest()[:8]


# ---------------------------------------------------------------------------------------------- requests
@dataclass
class Request:
    rid: str
    prompt: list[int]
    max_new: int                      # the simulator knows each request's output length in advance
    arrival: float = 0.0              # when the client SENT it (open loop: the intended send time)
    seed: int = 0                     # generated token ids are a deterministic function of (seed, position)
    # --- engine state
    state: str = WAITING
    out: list[int] = field(default_factory=list)
    num_computed: int = 0             # tokens whose K/V are in the cache (vLLM: num_computed_tokens)
    blocks: list[int] = field(default_factory=list)   # the block table: block ids for token positions 0, 16, 32, ...
    num_cached: int = 0               # prompt tokens served from the prefix cache at (re)admission
    num_preemptions: int = 0
    recomputed: int = 0               # tokens computed again after a preemption (recompute cost)
    token_times: list[float] = field(default_factory=list)  # end-of-step time of every generated token
    block_hashes: list[bytes] = field(default_factory=list)  # chain hashes of the full blocks seen so far
    num_cached_blocks: int = 0        # blocks of the current block table already offered to the prefix cache
    first_scheduled: float | None = None
    finished_at: float | None = None
    client: int | None = None         # closed loop: which client sent it

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.out

    @property
    def num_tokens(self) -> int:
        return len(self.prompt) + len(self.out)

    def next_token(self) -> int:
        """The token 'sampled' at position len(out): deterministic per (seed, position), never shared by accident."""
        return 1_000_000 + (self.seed * 7919 + len(self.out) * 104729) % 50_000


@dataclass
class StepPlan:
    """What one scheduler step decided. `num_new[rid]` tokens are computed for each scheduled request."""
    scheduled: list[Request] = field(default_factory=list)
    num_new: dict[str, int] = field(default_factory=dict)
    preempted: list[Request] = field(default_factory=list)
    admitted: list[Request] = field(default_factory=list)   # moved from waiting to running in this step

    @property
    def total_tokens(self) -> int:
        return sum(self.num_new.values())

    def split(self) -> tuple[int, int]:
        """(prefill tokens, decode tokens): a request computing exactly 1 token with an output so far is decode."""
        pre = dec = 0
        for r in self.scheduled:
            n = self.num_new[r.rid]
            if n == 1 and r.out and r.num_computed == r.num_tokens - 1:
                dec += 1
            else:
                pre += n
        return pre, dec


@dataclass
class SchedConfig:
    max_num_batched_tokens: int = 8192   # the per-step token budget (vLLM default for LLM on this host: 8192)
    max_num_seqs: int = 256              # at most this many requests in the running set
    enable_chunked_prefill: bool = True  # may a prompt be split across steps?
    long_prefill_token_threshold: int = 0  # >0: cap a single request's tokens per step (vLLM's knob of the same name)
    enable_prefix_caching: bool = True
    static: bool = False                 # static batching: admit a new wave only when the running set is empty


# ---------------------------------------------------------------------------------------------- the block pool
class Block:
    __slots__ = ("bid", "ref", "hash")

    def __init__(self, bid: int):
        self.bid, self.ref, self.hash = bid, 0, None

    def __repr__(self):
        return f"Block({self.bid}, ref={self.ref}, hash={self.hash.hex() if self.hash else None})"


class BlockPoolBase:
    """The data structures of a paged KV block pool (vLLM: v1/core/block_pool.py BlockPool + FreeKVCacheBlockQueue).

    blocks[bid]       Block with a reference count and, once FULL and cached, its chain hash
    free              OrderedDict bid -> None, in eviction order (front = evicted first). A block is in `free`
                      exactly when its ref count is 0. A free block may still carry a hash: it is a cached block that
                      can be revived by a prefix hit until it is reused for something else (then its hash is evicted).
    cached            dict hash -> bid: the prefix-cache table (vLLM: BlockHashToBlockMap)
    The four methods the learner writes are in my_sched.MyBlockPool (TODO 1); the reference is sched_ref.RefBlockPool.
    """

    def __init__(self, num_blocks: int, block_size: int, enable_prefix_caching: bool = True):
        self.num_blocks, self.block_size, self.enable_prefix_caching = num_blocks, block_size, enable_prefix_caching
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free: OrderedDict[int, None] = OrderedDict((i, None) for i in range(num_blocks))
        self.cached: dict[bytes, int] = {}
        self.evictions = 0

    @property
    def num_free(self) -> int:
        return len(self.free)

    def usage(self) -> float:
        return 1.0 - self.num_free / self.num_blocks

    def cache_full_blocks(self, block_ids: list[int], hashes: list[bytes]) -> None:
        """Give each FULL block its chain hash so later requests can hit it (vLLM: cache_full_blocks). Provided."""
        if not self.enable_prefix_caching:
            return
        for bid, h in zip(block_ids, hashes):
            b = self.blocks[bid]
            if b.hash is None and h not in self.cached:
                b.hash = h
                self.cached[h] = bid

    def touch(self, block_ids: list[int]) -> None:
        """Take a reference on cached blocks found by a prefix hit (vLLM: BlockPool.touch). Provided."""
        for bid in block_ids:
            b = self.blocks[bid]
            if b.ref == 0:
                del self.free[bid]
            b.ref += 1

    def check_invariants(self) -> None:
        """Every block is either referenced or free (never both); every cached hash points at a block with that hash."""
        for b in self.blocks:
            assert (b.ref == 0) == (b.bid in self.free), f"ref/free mismatch: {b}"
            assert b.ref >= 0, f"negative ref: {b}"
        for h, bid in self.cached.items():
            assert self.blocks[bid].hash == h, f"stale cache entry {h.hex()} -> {self.blocks[bid]}"

    # --- TODO 1 (my_sched.MyBlockPool): hash_chain, lookup, allocate, free
    def hash_chain(self, tokens: list[int], parent: bytes | None = None) -> list[bytes]:
        raise NotImplementedError

    def lookup(self, hashes: list[bytes]) -> list[int]:
        raise NotImplementedError

    def allocate(self, n: int) -> list[int] | None:
        raise NotImplementedError

    def free_blocks(self, block_ids: list[int]) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------------------------- the step cost model
@dataclass
class StepCost:
    """Simulated GPU+host time of one engine step, seconds.

    Without a table: t = base + per_seq * rows + per_prefill_token * prefill_tokens + per_kv_token * kv_tokens_read
    With `decode_table` [(B, seconds), ...] (calibrate.py, from graph_bench's measured pure-decode steps):
                     t = interp(decode_table, rows) + per_prefill_token * prefill_tokens + per_kv_token * kv_tokens
    `rows` = requests in the step (a prefill chunk is one row too). `base` / the table's B=1 value is what a step pays
    once (scheduling, input prep, a graph replay or the eager launches, sampling, output processing); the slope is
    the extra per row; `per_prefill_token` the prefill GEMM cost per token. The defaults are round numbers for a
    ~0.5 B model on an A100; calibrate.py replaces them with values fitted to THIS host's vLLM measurements.
    """
    base: float = 2.0e-3
    per_seq: float = 8.0e-6
    per_prefill_token: float = 5e-6
    per_kv_token: float = 0.0
    decode_table: list | None = None
    first_token_overhead: float = 0.0   # added to TTFT only: request admission + IPC not modelled as steps
    note: str = "uncalibrated defaults"

    def rows_time(self, rows: int) -> float:
        tab = self.decode_table
        if not tab:
            return self.base + self.per_seq * rows
        if rows <= tab[0][0]:
            return tab[0][1]
        for (b0, s0), (b1, s1) in zip(tab, tab[1:]):
            if rows <= b1:
                return s0 + (s1 - s0) * (rows - b0) / (b1 - b0)
        (b0, s0), (b1, s1) = tab[-2], tab[-1]
        return s1 + (s1 - s0) / (b1 - b0) * (rows - b1)

    def time(self, prefill_tokens: int, decode_seqs: int, kv_tokens: int = 0, rows: int | None = None) -> float:
        if prefill_tokens == 0 and decode_seqs == 0:
            return 0.0
        rows = decode_seqs if rows is None else rows
        return self.rows_time(max(rows, 1)) + self.per_prefill_token * prefill_tokens + self.per_kv_token * kv_tokens

    @classmethod
    def from_json(cls, path) -> "StepCost":
        import json
        from pathlib import Path
        d = json.loads(Path(path).read_text())
        return cls(**{k: d[k] for k in ("base", "per_seq", "per_prefill_token", "per_kv_token", "decode_table",
                                         "first_token_overhead", "note") if k in d})


# ---------------------------------------------------------------------------------------------- after the GPU step
def blocks_needed(num_tokens: int, block_size: int) -> int:
    return math.ceil(num_tokens / block_size)


def commit_blocks(pool: BlockPoolBase, r: Request, num_tokens_after_step: int) -> None:
    """Offer the blocks that will be FULL once this step has run to the prefix cache, right after allocating them
    (vLLM: KVCacheManager.allocate_slots -> cache_blocks(request, num_computed + num_new), capped at the known tokens).
    Registering at allocation time - not after the step - lets a second request IN THE SAME STEP hit them: the
    n children of one prompt, admitted together, share its blocks from step 1 (the forward pass writes a layer's
    K/V before that layer's attention reads them). Hashes chain incrementally: block i needs block i-1's hash;
    r.block_hashes keeps them, also across a preemption (vLLM: request.block_hashes). Provided, not an exercise:
    schedule_step calls it after every allocation."""
    if not pool.enable_prefix_caching:
        return
    bs = pool.block_size
    n_full = min(num_tokens_after_step, r.num_tokens) // bs
    if n_full <= r.num_cached_blocks:
        return
    have = len(r.block_hashes)
    if n_full > have:
        parent = r.block_hashes[-1] if have else None
        r.block_hashes += pool.hash_chain(r.tokens[have * bs: n_full * bs], parent)
    pool.cache_full_blocks(r.blocks[r.num_cached_blocks:n_full], r.block_hashes[r.num_cached_blocks:n_full])
    r.num_cached_blocks = n_full


def apply_step(plan: StepPlan, pool: BlockPoolBase, t_end: float, finished: list[Request]) -> None:
    """Advance every scheduled request by its computed tokens; sample a token where the sequence is complete.

    Mirrors Scheduler.update_from_output: num_computed += num_new; if every known token now has K/V, the model
    produced logits for the last one, so one token is sampled (timestamp t_end); a request that reached max_new
    finishes and frees its blocks (in reverse order, so its tail is evicted first). The blocks' hashes were already
    registered when the scheduler allocated them (commit_blocks).
    """
    for r in plan.scheduled:
        n = plan.num_new[r.rid]
        r.num_computed += n
        if r.num_computed == r.num_tokens:          # logits for the last token exist -> sample
            r.out.append(r.next_token())
            r.token_times.append(t_end)
        if len(r.out) >= r.max_new:
            r.state = FINISHED
            r.finished_at = t_end
            pool.free_blocks(list(reversed(r.blocks)))
            r.blocks = []
            finished.append(r)


class Engine:
    """Holds the waiting queue, the running list, the pool and the config; `schedule_step` is plugged in."""

    def __init__(self, cfg: SchedConfig, pool: BlockPoolBase, schedule_step, cost: StepCost):
        self.cfg, self.pool, self.schedule_step, self.cost = cfg, pool, schedule_step, cost
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.steps = 0
        self.step_log: list[dict] = []
        self.preemptions = 0
        self.computed_tokens = 0          # every token the 'GPU' computed, recompute and prefix misses included
        self.peak_used_blocks = 0

    def add(self, r: Request) -> None:
        self.waiting.append(r)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)


def run_engine(engine: Engine, arrivals: list[Request] | None = None, closed_loop=None, t_max: float = 1e9,
               log_steps: bool = False) -> tuple[list[Request], float]:
    """Discrete-event loop. `arrivals`: requests with arrival times (open loop / batch). `closed_loop(req, t)`:
    called when a request finishes; returns the next request of that client (or None). Returns (finished, t_end)."""
    pending = deque(sorted(arrivals or [], key=lambda r: r.arrival))
    finished: list[Request] = []
    t = 0.0
    while (pending or engine.has_work()) and t < t_max:
        while pending and pending[0].arrival <= t:
            engine.add(pending.popleft())
        if not engine.has_work():
            t = pending[0].arrival
            continue
        plan = engine.schedule_step(engine, t)
        if not plan.scheduled:
            if pending:
                t = max(t, pending[0].arrival)
                continue
            raise RuntimeError(f"scheduler made no progress at t={t:.4f}: {len(engine.waiting)} waiting, "
                               f"{len(engine.running)} running, {engine.pool.num_free} free blocks")
        pre, dec = plan.split()
        kv = sum(r.num_computed for r in plan.scheduled)
        dt = engine.cost.time(pre, dec, kv, rows=len(plan.scheduled))
        engine.computed_tokens += plan.total_tokens
        for r in plan.scheduled:
            if r.first_scheduled is None:
                r.first_scheduled = t
        t += dt
        engine.steps += 1
        engine.preemptions += len(plan.preempted)
        engine.peak_used_blocks = max(engine.peak_used_blocks, engine.pool.num_blocks - engine.pool.num_free)
        if log_steps:
            engine.step_log.append({"t": t, "dt": dt, "prefill": pre, "decode": dec, "n": len(plan.scheduled),
                                    "free": engine.pool.num_free, "preempted": len(plan.preempted)})
        done_now: list[Request] = []
        apply_step(plan, engine.pool, t, done_now)
        if done_now:
            engine.running = [r for r in engine.running if r.state != FINISHED]
            finished.extend(done_now)
            if closed_loop is not None:
                for r in done_now:
                    nxt = closed_loop(r, t)
                    if nxt is not None:
                        nxt.arrival = t
                        engine.add(nxt)
    return finished, t


# ---------------------------------------------------------------------------------------------- workloads
def make_prompt(rng: random.Random, n: int, shared_prefix: list[int] | None = None) -> list[int]:
    head = list(shared_prefix or [])
    return head + [rng.randrange(100, 30_000) for _ in range(max(0, n - len(head)))]


def lognormal_lengths(rng: random.Random, n: int, median: float, sigma: float, lo: int, hi: int) -> list[int]:
    """A long-tailed response-length distribution (RL rollouts: most answers short, a few run to the cap)."""
    return [int(min(hi, max(lo, round(median * math.exp(rng.gauss(0.0, sigma)))))) for _ in range(n)]
