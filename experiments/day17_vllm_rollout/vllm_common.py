"""Day 17 - shared helpers for every vLLM experiment (runs in the separate vLLM venv, /workspace/venv-vllm).

  make_engine(...)          AsyncLLM (frontend in this process, EngineCore in a child process) with the Day 17 defaults
  engine_facts(engine)      the config vLLM resolved: KV blocks, block size, budget, graph sizes, modes
  stream_request(...)       send one request at a given time, record a timestamp for every generated token
  closed_loop / open_loop   the two load models of GUIDE §5
  window_stats(...)         throughput from token timestamps inside a window, latency percentiles per request
  CpuMeter                  cgroup cpu.stat + per-process CPU time (frontend vs EngineCore) over an interval
  metrics_snapshot()        vLLM's own Prometheus counters (preemptions, prefix-cache hits, spec-decode acceptance)

Every timestamp is taken on the CLIENT (this process's asyncio loop, time.perf_counter) when a RequestOutput delta
arrives. It therefore includes the EngineCore -> frontend IPC and detokenization: what a caller sees. Several tokens
can arrive in one delta (speculative decoding, or a frontend that fell behind); they share one timestamp.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

for _k, _v in {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
               "TOKENIZERS_PARALLELISM": "false"}.items():
    os.environ.setdefault(_k, _v)

HERE = Path(__file__).resolve().parent
MODELS = {"0.5b": "Qwen/Qwen2.5-0.5B-Instruct", "1.5b": "Qwen/Qwen2.5-1.5B-Instruct"}
VOCAB_LO, VOCAB_HI = 1000, 150000      # random prompt token ids stay inside Qwen2.5's ordinary vocabulary


def log(*a):
    print(*a, flush=True)


def now() -> float:
    return time.perf_counter()


# ---------------------------------------------------------------------------------------------- engine
def engine_args(model: str = "0.5b", **kw):
    from vllm.engine.arg_utils import AsyncEngineArgs
    # max_num_seqs=256 is set on purpose: AsyncLLM's own default on this host resolved to 128 (offline LLM: 256), and
    # the concurrency sweep goes to 256. max_num_batched_tokens keeps the AsyncLLM default (2048 here) unless a
    # stage overrides it; engine_facts() records what vLLM resolved.
    base = dict(model=MODELS.get(model, model), gpu_memory_utilization=0.80, max_model_len=8192, seed=0,
                disable_log_stats=False, max_num_seqs=256)
    base.update(kw)
    return AsyncEngineArgs(**base)


async def make_engine(model: str = "0.5b", **kw):
    """Create an AsyncLLM. Returns (engine, facts) with the init time and the resolved config."""
    from vllm.v1.engine.async_llm import AsyncLLM
    t0 = now()
    eng = AsyncLLM.from_engine_args(engine_args(model, **kw))
    facts = engine_facts(eng)
    facts["init_s"] = now() - t0
    facts["args"] = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in kw.items()}
    facts["model"] = MODELS.get(model, model)
    log("ENGINE", json.dumps(facts))
    return eng, facts


def engine_facts(eng) -> dict:
    vc = eng.vllm_config
    cc, sc, comp, mc = vc.cache_config, vc.scheduler_config, vc.compilation_config, vc.model_config
    hf = mc.hf_config
    return {
        "num_gpu_blocks": cc.num_gpu_blocks, "block_size": cc.block_size,
        "gpu_memory_utilization": cc.gpu_memory_utilization, "prefix_caching": cc.enable_prefix_caching,
        "max_num_batched_tokens": sc.max_num_batched_tokens, "max_num_seqs": sc.max_num_seqs,
        "chunked_prefill": sc.enable_chunked_prefill, "async_scheduling": sc.async_scheduling,
        "cudagraph_mode": str(comp.cudagraph_mode), "capture_sizes": comp.cudagraph_capture_sizes,
        "max_capture_size": comp.max_cudagraph_capture_size, "compile_mode": str(comp.mode),
        "enforce_eager": mc.enforce_eager, "max_model_len": mc.max_model_len, "dtype": str(mc.dtype),
        "layers": getattr(hf, "num_hidden_layers", None), "hidden": getattr(hf, "hidden_size", None),
        "heads": getattr(hf, "num_attention_heads", None), "kv_heads": getattr(hf, "num_key_value_heads", None),
        "head_dim": getattr(hf, "head_dim", None) or (hf.hidden_size // hf.num_attention_heads),
        "intermediate": getattr(hf, "intermediate_size", None), "vocab": getattr(hf, "vocab_size", None),
        "tie_word_embeddings": getattr(hf, "tie_word_embeddings", None),
        "spec": str(vc.speculative_config) if vc.speculative_config else None,
        "batch_invariant_env": os.environ.get("VLLM_BATCH_INVARIANT", "0"),
    }


def engine_core_pids() -> list[int]:
    import psutil
    out = []
    for p in psutil.Process().children(recursive=True):
        try:
            name = p.name() + " " + " ".join(p.cmdline()[:2])
        except psutil.Error:
            continue
        if "EngineCore" in name or "VLLM" in name:
            out.append(p.pid)
    return out


# ---------------------------------------------------------------------------------------------- requests
def rand_prompt(rng: random.Random, n: int, prefix: list[int] | None = None) -> list[int]:
    head = list(prefix or [])
    return head + [rng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(max(0, n - len(head)))]


@dataclass
class Rec:
    rid: str
    n_prompt: int
    t_sched: float                    # intended send time (open loop) or the moment the worker issued it
    t_send: float = math.nan          # when generate() was actually called
    times: list[float] = field(default_factory=list)   # one per generated token
    token_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    num_cached: int | None = None
    finish: str | None = None
    group: str = ""

    def metrics(self, from_actual_send: bool = False) -> dict:
        t0 = self.t_send if from_actual_send else self.t_sched
        ts = self.times
        if not ts:
            return {"ttft": math.nan, "tpot": None, "e2e": math.nan, "n_out": 0, "itl": []}
        return {"ttft": ts[0] - t0, "tpot": (ts[-1] - ts[0]) / (len(ts) - 1) if len(ts) > 1 else None,
                "e2e": ts[-1] - t0, "n_out": len(ts), "itl": [b - a for a, b in zip(ts, ts[1:])]}


def sampling(max_tokens: int, *, temperature: float = 0.0, ignore_eos: bool = True, logprobs: int | None = None,
             n: int = 1, seed: int | None = None, detokenize: bool = True, final_only: bool = False):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    return SamplingParams(max_tokens=max_tokens, temperature=temperature, ignore_eos=ignore_eos, logprobs=logprobs,
                          n=n, seed=seed, detokenize=detokenize,
                          output_kind=RequestOutputKind.FINAL_ONLY if final_only else RequestOutputKind.DELTA)


async def stream_request(eng, prompt_ids: list[int], sp, rid: str, t_sched: float, group: str = "") -> Rec:
    """Wait until t_sched, send, and timestamp every streamed token (DELTA outputs). n > 1 is not used here."""
    d = t_sched - now()
    if d > 0:
        await asyncio.sleep(d)
    rec = Rec(rid, len(prompt_ids), t_sched, group=group)
    rec.t_send = now()
    async for out in eng.generate({"prompt_token_ids": prompt_ids}, sp, rid):
        t = now()
        o = out.outputs[0]
        k = len(o.token_ids)
        rec.times += [t] * k
        rec.token_ids += list(o.token_ids)
        if o.logprobs:
            for tid, lp in zip(o.token_ids, o.logprobs):
                rec.logprobs.append(lp[tid].logprob)
        if out.num_cached_tokens is not None:
            rec.num_cached = out.num_cached_tokens
        if out.finished:
            rec.finish = o.finish_reason
    return rec


# ---------------------------------------------------------------------------------------------- load models
async def closed_loop(eng, conc: int, duration: float, make_req, warmup: float = 0.0) -> tuple[list[Rec], float]:
    """`conc` clients, each sends its next request the moment the previous one finished (think time 0), until
    t0 + warmup + duration; then every request in flight is drained. make_req(i) -> (prompt_ids, sp).
    Returns (records, t0)."""
    t0 = now()
    t_stop = t0 + warmup + duration
    recs: list[Rec] = []
    counter = [0]

    async def client(c):
        while now() < t_stop:
            i = counter[0]
            counter[0] += 1
            ids, sp = make_req(i)
            recs.append(await stream_request(eng, ids, sp, f"c{c}-{i}", now()))
    await asyncio.gather(*(client(c) for c in range(conc)))
    return recs, t0


def poisson_times(rng: random.Random, rate: float, duration: float) -> list[float]:
    ts, t = [], 0.0
    while True:
        t += rng.expovariate(rate)
        if t >= duration:
            return ts
        ts.append(t)


async def open_loop(eng, offsets: list[float], make_req, tag: str = "o") -> tuple[list[Rec], float]:
    """Open loop: request i is sent at t0 + offsets[i] whatever happened to the others (one task each).
    Latency is measured from the INTENDED send time (no coordinated omission)."""
    t0 = now() + 0.05
    tasks = []
    for i, off in enumerate(offsets):
        ids, sp = make_req(i)
        tasks.append(asyncio.create_task(stream_request(eng, ids, sp, f"{tag}-{i}", t0 + off)))
    return list(await asyncio.gather(*tasks)), t0


async def omitting_loop(eng, offsets: list[float], make_req, senders: int, tag: str = "co") -> tuple[list[Rec], float]:
    """The coordinated-omission client: `senders` synchronous workers walk the same schedule; a worker that is
    late sends at once (it cannot send while it waits for its previous reply). Each record keeps both clocks:
    t_sched (the intended time) and t_send (the actual time). Reporting from t_send is the classic mistake."""
    t0 = now() + 0.05
    q = list(enumerate(offsets))
    recs: list[Rec] = []

    async def worker():
        while q:
            i, off = q.pop(0)
            ids, sp = make_req(i)
            r = await stream_request(eng, ids, sp, f"{tag}-{i}", t0 + off)   # sleeps only if early
            recs.append(r)
    await asyncio.gather(*(worker() for _ in range(senders)))
    return recs, t0


# ---------------------------------------------------------------------------------------------- statistics
def pct(xs, q):
    """Nearest-rank percentile (the same definition as the simulator's TODO 3)."""
    s = sorted(x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x)))
    if not s:
        return math.nan
    return s[max(0, min(len(s) - 1, math.ceil(q / 100.0 * len(s)) - 1))]


def window_stats(recs: list[Rec], w0: float, w1: float, from_actual_send: bool = False) -> dict:
    """Throughput = generated tokens whose timestamp falls in [w0, w1) / (w1 - w0). Latency percentiles over the
    requests SENT (intended time) inside the window, each counted once whatever its length."""
    toks = sum(1 for r in recs for t in r.times if w0 <= t < w1)
    sel = [r for r in recs if w0 <= r.t_sched < w1 and r.times]
    ms = [r.metrics(from_actual_send) for r in sel]
    itl = [x for m in ms for x in m["itl"]]
    out = {
        "tok_s": toks / (w1 - w0) if w1 > w0 else math.nan, "req_s": len(sel) / (w1 - w0) if w1 > w0 else math.nan,
        "n_req": len(sel), "n_tok_window": toks,
        "ttft_p50": pct([m["ttft"] for m in ms], 50), "ttft_p99": pct([m["ttft"] for m in ms], 99),
        "tpot_p50": pct([m["tpot"] for m in ms], 50), "tpot_p99": pct([m["tpot"] for m in ms], 99),
        "itl_p50": pct(itl, 50), "itl_p99": pct(itl, 99), "itl_max": max(itl) if itl else math.nan,
        "e2e_p50": pct([m["e2e"] for m in ms], 50), "e2e_p99": pct([m["e2e"] for m in ms], 99),
        "e2e_mean": statistics.fmean([m["e2e"] for m in ms]) if ms else math.nan,
    }
    return out


def inflight_mean(recs: list[Rec], w0: float, w1: float, step: float = 0.01) -> float:
    """Time-average number of requests in the system (sent at t_sched, not yet finished) over [w0, w1)."""
    iv = [(r.t_sched, r.times[-1]) for r in recs if r.times]
    n, acc, t = 0, 0.0, w0
    while t < w1:
        acc += sum(1 for a, b in iv if a <= t < b)
        n += 1
        t += step
    return acc / max(n, 1)


# ---------------------------------------------------------------------------------------------- CPU accounting
def _cg_stat() -> dict:
    out = {}
    try:
        for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines():
            k, v = line.split()
            out[k] = int(v)
    except OSError:
        pass
    return out


def cgroup_quota() -> float | None:
    try:
        q, p = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        return None if q == "max" else int(q) / int(p)
    except OSError:
        return None


class CpuMeter:
    """CPU seconds used by this process (frontend: asyncio loop, output processing, detokenization) and by the
    EngineCore child(ren) (scheduler, input prep, launches), plus the container's cgroup usage and throttling."""

    def __init__(self):
        import psutil
        self.ps = psutil
        self.me = psutil.Process()

    def _snap(self):
        def cpu(p):
            try:
                t = p.cpu_times()
                return t.user + t.system
            except self.ps.Error:
                return 0.0
        core = [self.ps.Process(pid) for pid in engine_core_pids()]
        return {"t": now(), "front": cpu(self.me), "core": sum(cpu(p) for p in core), "cg": _cg_stat()}

    def start(self):
        self.a = self._snap()

    def stop(self) -> dict:
        b = self._snap()
        dt = b["t"] - self.a["t"]
        cg_a, cg_b = self.a["cg"], b["cg"]
        d = lambda k: (cg_b.get(k, 0) - cg_a.get(k, 0))  # noqa: E731
        return {"wall_s": dt, "frontend_cpus": (b["front"] - self.a["front"]) / dt,
                "enginecore_cpus": (b["core"] - self.a["core"]) / dt,
                "cgroup_cpus": d("usage_usec") / 1e6 / dt, "cgroup_quota": cgroup_quota(),
                "nr_throttled": d("nr_throttled"), "throttled_s": d("throttled_usec") / 1e6}


# ---------------------------------------------------------------------------------------------- vLLM metrics
def metrics_snapshot(names=("vllm:num_preemptions", "vllm:prefix_cache_queries", "vllm:prefix_cache_hits",
                            "vllm:spec_decode_num_drafts", "vllm:spec_decode_num_draft_tokens",
                            "vllm:spec_decode_num_accepted_tokens", "vllm:spec_decode_num_accepted_tokens_per_pos",
                            "vllm:prompt_tokens", "vllm:generation_tokens")) -> dict:
    """vLLM's Prometheus counters, summed over label sets (one engine here). Needs disable_log_stats=False."""
    from vllm.v1.metrics.reader import Counter, Gauge, Vector, get_metrics_snapshot
    out: dict = {}
    for m in get_metrics_snapshot():
        if m.name not in names:
            continue
        if isinstance(m, (Counter, Gauge)):
            out[m.name] = out.get(m.name, 0) + m.value
        elif isinstance(m, Vector):
            prev = out.get(m.name)
            out[m.name] = list(m.values) if prev is None else [a + b for a, b in zip(prev, m.values)]
    return out


def metrics_delta(a: dict, b: dict) -> dict:
    out = {}
    for k, v in b.items():
        if isinstance(v, list):
            pv = a.get(k) or [0] * len(v)
            out[k] = [x - y for x, y in zip(v, pv)]
        else:
            out[k] = v - a.get(k, 0)
    return out


# ---------------------------------------------------------------------------------------------- misc
def gpu_info() -> dict:
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,clocks.max.memory,"
                            "clocks.max.sm,power.limit", "--format=csv,noheader"], capture_output=True, text=True)
        return {"nvidia_smi": q.stdout.strip()}
    except OSError as e:
        return {"nvidia_smi": str(e)}


def dump(path: str | None, obj) -> None:
    if path:
        Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.__dict__ if hasattr(o, "__dict__")
                                         else str(o)))


def run_async(main_coro):
    """asyncio.run + a hard exit: AsyncLLM leaves background threads that can delay interpreter shutdown."""
    try:
        rc = asyncio.run(main_coro)
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        rc = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc or 0)


GRAPH_LOG = re.compile(r"Graph capturing finished in (\S+) secs, took (\S+) GiB")
