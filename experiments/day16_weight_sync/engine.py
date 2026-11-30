"""Day 16 - a minimal inference engine in its OWN process: BF16 weights, a KV cache, a prefix cache, greedy decode,
weight versions, and the receive side of three transports (host shared memory, CUDA IPC, NCCL broadcast).

It is a toy, but every state that a real engine (vLLM, SGLang) has to get right after a weight update is here:

    weights          InferLM parameters (fused qkv / gate_up, tied head). Updated IN PLACE by a loader (copy_), never
                     rebound: a rebind would untie the head and change every captured address (GUIDE §2, P5).
    KV cache         per-slot K/V of the requests that are running. Computed with the weights of the moment.
    prefix cache     prompt -> (K/V of the prompt, last logits, version). A hit skips the prefill. After an update
                     every entry is stale: it was computed with the old weights (GUIDE §4, P8).
    version          an int. Every emitted token is tagged with the version that produced it (Day 15's
                     policy_version, but per token, like RLlib's WEIGHTS_SEQ_NO, GUIDE §4).
    state            running -> paused -> updating -> paused -> running. Generation is refused unless running,
                     loading is refused unless updating: the update is atomic for the requests.

The update protocol (driven by the trainer's apply_update, TODO 4):
    pause(mode)  'wait'  finish the in-flight requests with the old weights, then pause      (vLLM: wait)
                 'abort' stop them now; their partial outputs come back as aborted          (vLLM: abort)
                 'keep'  freeze them; after resume they continue with the NEW weights on a KV
                         cache computed with the OLD ones                                    (vLLM: keep)
    begin_update(v) -> load_* per bucket -> reset_prefix_cache() -> finish_update(v) -> resume()

Run in-process (`Engine(...)`, used by check_layout.py) or as a server process (`EngineClient`, used by sync_main.py):
the client sends (command, kwargs) over a torch.multiprocessing Pipe and the server calls the Engine method of that
name. Tensors in kwargs travel the torch way: a CPU tensor in shared memory as a file descriptor, a CUDA tensor as a
CUDA IPC handle (torch/multiprocessing/reductions.py, Block 3 Stop 3).
"""

from __future__ import annotations

import os
import time
import traceback
from dataclasses import dataclass, field

import torch

from d16_common import MiB, mem, state_digests, timer
from d16_model import InferLM, ModelCfg


@dataclass
class Request:
    rid: int
    prompt: list
    slot: int
    max_new: int
    tokens: list = field(default_factory=list)
    logprobs: list = field(default_factory=list)
    versions: list = field(default_factory=list)
    status: str = "running"  # running | done | aborted
    hit: bool = False

    def result(self) -> dict:
        return {"tokens": self.tokens, "logprobs": self.logprobs, "versions": self.versions, "status": self.status,
                "hit": self.hit}


class Engine:
    def __init__(self, cfg: ModelCfg, device, impl, max_batch: int = 64, max_seq: int = 128,
                 prefix_cache: bool = True, control: str = "none", ref=None):
        self.cfg, self.device, self.impl, self.ref = cfg, torch.device(device), impl, ref or impl
        self.control = control
        self.model = InferLM(cfg, torch.bfloat16, self.device)
        L, KV, hd = cfg.n_layers, cfg.n_kv, cfg.hd
        self.max_batch, self.max_seq = max_batch, max_seq
        self.k = torch.zeros(L, max_batch, KV, max_seq, hd, dtype=torch.bfloat16, device=self.device)
        self.v = torch.zeros_like(self.k)
        self.free = list(range(max_batch - 1, -1, -1))
        self.reqs: dict[int, Request] = {}
        self.next_rid = 0
        self.prefix_on = prefix_cache
        self.prefix: dict[tuple, dict] = {}
        self.version = -1          # -1: no weights loaded yet
        self.state = "paused"      # the first update loads version 0
        self.pending = None
        self.loaded: set = set()
        self.counters = {"prefix_hits": 0, "prefix_misses": 0, "rejected": 0, "decode_steps": 0}
        self.bucket = self.shm = self.ipc_buf = self.pg = None
        self.shm_pinned = False
        self.sleeping = 0
        self._cpu_weights = None

    # ------------------------------------------------------------------------------------------ requests
    def _check_running(self):
        if self.state != "running" or self.version < 0:
            self.counters["rejected"] += 1
            raise RuntimeError(f"engine is {self.state} (version {self.version}): request rejected, retry later")

    def _emit(self, reqs: list[Request], logits: torch.Tensor) -> None:
        """Greedy: argmax of the BF16 logits; log-prob from an FP32 log_softmax of them. One host copy per step."""
        lf = logits.float()
        tok = lf.argmax(-1)
        lp = lf.log_softmax(-1).gather(-1, tok[:, None])[:, 0]
        for r, t, l in zip(reqs, tok.tolist(), lp.tolist()):
            r.tokens.append(t)
            r.logprobs.append(l)
            r.versions.append(self.version)
            if len(r.tokens) >= r.max_new:
                r.status = "done"
                self.free.append(r.slot)

    @torch.no_grad()
    def submit(self, prompts: list, max_new: int, use_prefix_cache: bool = True) -> list[int]:
        self._check_running()
        P = len(prompts[0])
        assert all(len(p) == P for p in prompts), "this toy engine prefills prompts of one length together"
        assert P + max_new <= self.max_seq and len(prompts) <= len(self.free), "out of KV slots"
        new = []
        for p in prompts:
            r = Request(self.next_rid, list(p), self.free.pop(), max_new)
            self.next_rid += 1
            self.reqs[r.rid] = r
            new.append(r)
        hit, miss = [], []
        for r in new:
            e = self.prefix.get(tuple(r.prompt)) if (use_prefix_cache and self.prefix_on) else None
            (hit if e is not None else miss).append((r, e))
        rows, logits = [], []
        for r, e in hit:  # a hit copies the cached prompt K/V into the slot and reuses the cached last logits
            self.k[:, r.slot, :, :P] = e["k"]
            self.v[:, r.slot, :, :P] = e["v"]
            r.hit = True
            rows.append(r)
            logits.append(e["logits"])
        if miss:
            reqs = [r for r, _ in miss]
            slots = torch.tensor([r.slot for r in reqs], device=self.device)
            toks = torch.tensor([r.prompt for r in reqs], device=self.device)
            out = self.model(toks, 0, self.k, self.v, slots, last_only=True)[:, 0]
            for j, r in enumerate(reqs):
                if self.prefix_on:
                    self.prefix[tuple(r.prompt)] = {"k": self.k[:, r.slot, :, :P].clone(),
                                                    "v": self.v[:, r.slot, :, :P].clone(),
                                                    "logits": out[j].clone(), "version": self.version}
                rows.append(r)
                logits.append(out[j])
        self.counters["prefix_hits"] += len(hit)
        self.counters["prefix_misses"] += len(miss)
        self._emit(rows, torch.stack(logits))
        return [r.rid for r in new]

    def _active(self) -> list[Request]:
        return [r for r in self.reqs.values() if r.status == "running"]

    @torch.no_grad()
    def _decode_once(self) -> int:
        active = self._active()
        groups: dict[int, list[Request]] = {}
        for r in active:  # the last emitted token sits at position P + len(tokens) - 1, not yet in the KV cache
            groups.setdefault(len(r.prompt) + len(r.tokens) - 1, []).append(r)
        for pos, reqs in groups.items():
            slots = torch.tensor([r.slot for r in reqs], device=self.device)
            last = torch.tensor([[r.tokens[-1]] for r in reqs], device=self.device)
            out = self.model(last, pos, self.k, self.v, slots)[:, 0]
            self._emit(reqs, out)
        self.counters["decode_steps"] += 1
        return len(self._active())

    def step(self, n: int = 1) -> int:
        """n decode steps for every running request (refused while paused / updating)."""
        self._check_running()
        left = len(self._active())
        for _ in range(n):
            if not left:
                break
            left = self._decode_once()
        return left

    def run(self) -> int:
        steps = 0
        while self._active():
            self.step(1)
            steps += 1
        return steps

    def results(self, rids: list[int], pop: bool = True) -> list[dict]:
        out = [self.reqs[i].result() for i in rids]
        if pop:
            for i in rids:
                r = self.reqs.pop(i)
                if r.status == "running":
                    self.free.append(r.slot)
        return out

    def generate(self, prompts: list, max_new: int, use_prefix_cache: bool = True) -> list[dict]:
        rids = self.submit(prompts, max_new, use_prefix_cache)
        self.run()
        return self.results(rids)

    # ------------------------------------------------------------------------------------------ the update protocol
    def pause(self, mode: str = "wait") -> dict:
        assert mode in ("wait", "abort", "keep"), mode
        t0 = time.perf_counter()
        info = {"mode": mode, "drain_steps": 0, "aborted": [], "kept": []}
        if self.state == "running":
            if mode == "wait":
                info["drain_steps"] = self.run()  # in-flight requests finish with the OLD weights
            elif mode == "abort":
                for r in self._active():
                    r.status = "aborted"
                    self.free.append(r.slot)
                    info["aborted"].append(r.rid)
            else:
                info["kept"] = [r.rid for r in self._active()]
        self.state = "paused"
        info["seconds"] = time.perf_counter() - t0
        return info

    def begin_update(self, version: int) -> None:
        if self.state != "paused":
            raise RuntimeError(f"begin_update needs a paused engine, it is {self.state}")
        self.state, self.pending, self.loaded = "updating", version, set()

    def _load(self, items) -> int:
        if self.state != "updating":
            raise RuntimeError(f"weights may only be loaded inside an update (state {self.state})")
        if self.control == "qkv_order":
            got = self.ref.load_weights(self.model, items, qkv_order=("q", "v", "k"))
        elif self.control == "missing_tie":
            got = self.ref.load_weights(self.model, items, rebind=("embed.weight",))
        else:
            got = self.impl.load_weights(self.model, items)
        self.loaded |= set(got)
        return len(got)

    def set_control(self, control: str) -> None:
        """Negative controls only: switch the loader to a planted bug (qkv_order, missing_tie) after the v0 load."""
        self.control = control

    def reset_prefix_cache(self) -> int:
        n = len(self.prefix)
        self.prefix.clear()
        return n

    def finish_update(self, version: int) -> dict:
        if self.state != "updating" or version != self.pending:
            raise RuntimeError(f"finish_update({version}) without a matching begin_update ({self.pending}, {self.state})")
        self.version, self.state, self.pending = version, "paused", None
        return {"version": version, "loaded": len(self.loaded)}

    def resume(self) -> None:
        if self.state != "paused":
            raise RuntimeError(f"resume needs a paused engine, it is {self.state}")
        self.state = "running"

    # ------------------------------------------------------------------------------------------ transports (receive)
    def alloc_bucket(self, nbytes: int) -> None:
        self.bucket = torch.empty(nbytes, dtype=torch.uint8, device=self.device)

    def load_items(self, items) -> dict:
        """In-process loading (unit tests, initial loads): items = [(trainer name, tensor)]."""
        rec = {}
        with timer(rec, "sync.load", self.device):
            self._load(items)
        return rec

    def attach_shm(self, buf: torch.Tensor, pinned: bool) -> dict:
        """buf: a CPU tensor in /dev/shm, shared by the trainer (it arrives as a file descriptor, no copy)."""
        self.shm, self.shm_pinned = buf, pinned
        rc = 0
        if pinned:  # page-lock this process's mapping too, so H2D can DMA straight from it
            rc = int(torch.cuda.cudart().cudaHostRegister(buf.data_ptr(), buf.numel(), 0))
        return {"register_rc": rc, "shm_bytes": buf.numel()}

    def load_shm(self, meta: list, nbytes: int) -> dict:
        rec = {}
        with timer(rec, "sync.h2d", self.device):
            self.bucket[:nbytes].copy_(self.shm[:nbytes], non_blocking=self.shm_pinned)
        with timer(rec, "sync.load", self.device):
            self._load(self.impl.unpack_bucket(self.bucket, meta))
        return rec

    def attach_ipc(self, buf: torch.Tensor) -> dict:
        """buf: the trainer's GPU bucket, rebuilt from its CUDA IPC handle (same allocation, no copy). It lives on the
        trainer's GPU; on another GPU every read is a peer (NVLink) read, and this process now has a CUDA context
        on that GPU as well."""
        self.ipc_buf = buf
        return {"ipc_device": str(buf.device), "nbytes": buf.numel()}

    def load_ipc(self, meta: list) -> dict:
        rec = {}
        with timer(rec, "sync.load", self.device):
            self._load(self.impl.unpack_bucket(self.ipc_buf, meta))
            torch.cuda.synchronize(self.ipc_buf.device)
        return rec

    def load_ipc_tensor(self, name: str, t: torch.Tensor) -> dict:
        """Per-tensor IPC (OpenRLHF's update_weight_cuda_ipc): one handle, one open, per tensor."""
        rec = {}
        with timer(rec, "sync.load", self.device):
            self._load([(name, t)])
            torch.cuda.synchronize(t.device)
        del t
        return rec

    def init_nccl(self, host: str, port: int, timeout_s: float = 120.0) -> dict:
        """Join the weight-update group {trainer rank 0 = rank 0, this engine = rank 1}: its own TCPStore and its own
        NCCL communicator, separate from the trainer's FSDP group (OpenRLHF / verl / vLLM all do this)."""
        import datetime

        import torch.distributed as dist

        store = dist.TCPStore(host, port, 2, False, timeout=datetime.timedelta(seconds=timeout_s))
        self.pg = dist.ProcessGroupNCCL(dist.PrefixStore("d16_weight_update", store), 1, 2)
        x = torch.zeros(1, device=self.device)
        self.pg.broadcast([x], dist.BroadcastOptions()).wait()  # first collective: creates the communicator
        torch.cuda.synchronize(self.device)
        return {"warmup": float(x.item())}

    def close_nccl(self) -> dict:
        """Tear down the weight-update communicator. The trainer shuts its side down at the same time: a
        communicator's teardown may wait for its peer, so one side alone can block (GUIDE pitfalls)."""
        t0 = time.perf_counter()
        if self.pg is not None:
            self.pg.shutdown()
            self.pg = None
        return {"seconds": time.perf_counter() - t0}

    def load_nccl(self, meta: list, nbytes: int) -> dict:
        import torch.distributed as dist

        rec = {}
        with timer(rec, "sync.nccl_recv", self.device):
            self.pg.broadcast([self.bucket[:nbytes]], dist.BroadcastOptions()).wait()
        with timer(rec, "sync.load", self.device):
            self._load(self.impl.unpack_bucket(self.bucket, meta))
        return rec

    def load_nccl_tensor(self, name: str, shape: list, dtype: str) -> dict:
        """Per-tensor broadcast (OpenRLHF's update_weight): an empty tensor per parameter, one broadcast each."""
        import torch.distributed as dist

        rec = {}
        t = torch.empty(shape, dtype=getattr(torch, dtype), device=self.device)
        with timer(rec, "sync.nccl_recv", self.device):
            self.pg.broadcast([t], dist.BroadcastOptions()).wait()
        with timer(rec, "sync.load", self.device):
            self._load([(name, t)])
        return rec

    # ------------------------------------------------------------------------------------------ evidence
    def digests(self) -> dict:
        return state_digests(self.model)

    def tie_ok(self) -> bool:
        m = self.model
        return (not self.cfg.tie) or m.lm_head.weight.data_ptr() == m.embed.weight.data_ptr()

    def prefix_versions(self) -> list[int]:
        return [e["version"] for e in self.prefix.values()]

    def info(self) -> dict:
        return {"version": self.version, "state": self.state, "device": str(self.device), "pid": os.getpid(),
                "counters": dict(self.counters), "prefix_entries": len(self.prefix)}

    def memory(self) -> dict:
        w = sum(p.numel() * p.element_size() for p in self.model.parameters())
        kv = (self.k.numel() + self.v.numel()) * 2 if self.k is not None else 0
        pc = sum((e["k"].numel() + e["v"].numel()) * 2 for e in self.prefix.values())
        out = {"weights_mib": w / MiB, "kv_cache_mib": kv / MiB, "prefix_cache_mib": pc / MiB,
               "bucket_mib": (self.bucket.numel() / MiB) if self.bucket is not None else 0.0,
               "pid": os.getpid(), "device": str(self.device)}
        out |= mem(self.device)
        return out

    def sleep(self, level: int = 1) -> dict:
        """Free GPU memory between rollouts (vLLM sleep mode). Level 1: weights -> pinned host, KV cache freed.
        Level 2: weights discarded too (the next update must send all of them; fine for RL, it will).
        Both levels also free the transport's receive bucket."""
        t0 = time.perf_counter()
        before = mem(self.device)
        params = dict(self.model.named_parameters())  # the tied head is the same object: freed once
        if level == 1:
            self._cpu_weights = {n: p.data.to("cpu").pin_memory() for n, p in params.items()}
        for p in params.values():
            p.data = torch.empty(0, dtype=p.dtype, device=self.device)
        self.k = self.v = None
        self._bucket_n = self.bucket.numel() if self.bucket is not None else 0
        self.bucket = None  # the transport's receive buffer is scratch: free it too, re-allocated on wake_up
        self.prefix.clear()
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        self.sleeping, self.state = level, "paused"
        return {"seconds": time.perf_counter() - t0, "before": before, "after": mem(self.device)}

    def wake_up(self) -> dict:
        t0 = time.perf_counter()
        c = self.cfg
        shapes = {n: s for n, s in _param_shapes(c).items()}
        for n, p in self.model.named_parameters():
            p.data = torch.empty(shapes[n], dtype=p.dtype, device=self.device)
            if self.sleeping == 1:
                p.data.copy_(self._cpu_weights[n], non_blocking=True)
        self.k = torch.zeros(c.n_layers, self.max_batch, c.n_kv, self.max_seq, c.hd, dtype=torch.bfloat16,
                             device=self.device)
        self.v = torch.zeros_like(self.k)
        if getattr(self, "_bucket_n", 0):
            self.bucket = torch.empty(self._bucket_n, dtype=torch.uint8, device=self.device)
        torch.cuda.synchronize(self.device)
        if self.sleeping == 2:
            self.version = -1  # weights are garbage until the next update
        self._cpu_weights, self.sleeping = None, 0
        return {"seconds": time.perf_counter() - t0, "after": mem(self.device)}


def _param_shapes(cfg: ModelCfg) -> dict:
    m = InferLM(cfg, torch.bfloat16, "meta")
    return {n: tuple(p.shape) for n, p in m.named_parameters()}


# ---------------------------------------------------------------------------------------------- the server process
_DIST_ENV = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK",
             "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT")


def serve(conn, cfg_dict: dict, device_index: int, impl_name: str, kwargs: dict) -> None:
    for k in _DIST_ENV:  # this process is NOT a trainer rank: it never joins the trainer's default group
        os.environ.pop(k, None)
    import importlib

    import torch.multiprocessing  # noqa: F401  (registers the tensor reductions used to receive CUDA / shm tensors)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_device(device_index)
    impl = importlib.import_module("my_sync" if impl_name == "mine" else "sync_ref")
    ref = importlib.import_module("sync_ref")
    try:
        eng = Engine(ModelCfg(**cfg_dict), f"cuda:{device_index}", impl, ref=ref, **kwargs)
        conn.send(("ok", eng.info()))
    except BaseException:
        conn.send(("err", traceback.format_exc()))
        return
    while True:
        try:
            cmd, kw = conn.recv()
        except EOFError:
            break
        if cmd == "shutdown":
            conn.send(("ok", eng.info()))
            break
        try:
            conn.send(("ok", getattr(eng, cmd)(**kw)))
        except BaseException:
            conn.send(("err", traceback.format_exc()))


class EngineError(RuntimeError):
    pass


class EngineClient:
    """The trainer's handle on the engine process. call() = send + wait for the reply."""

    def __init__(self, cfg: ModelCfg, device_index: int, impl: str = "ref", **kwargs):
        import torch.multiprocessing as mp

        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe(duplex=True)
        self.proc = ctx.Process(target=serve, args=(child, cfg.to_dict(), device_index, impl, kwargs), daemon=True)
        t0 = time.perf_counter()
        self.proc.start()
        child.close()
        self.info = self.recv()
        self.start_seconds = time.perf_counter() - t0
        self.device_index = device_index

    def send(self, cmd: str, **kw) -> None:
        self.conn.send((cmd, kw))

    def recv(self):
        st, out = self.conn.recv()
        if st == "err":
            raise EngineError(out)
        return out

    def call(self, cmd: str, **kw):
        self.send(cmd, **kw)
        return self.recv()

    def close(self) -> None:
        try:
            self.call("shutdown")
        except (EngineError, EOFError, OSError, BrokenPipeError):
            pass
        self.proc.join(60)
        if self.proc.is_alive():
            self.proc.kill()


class LocalClient:
    """Same call() interface around an in-process Engine (unit tests)."""

    def __init__(self, engine: Engine):
        self.engine = engine
        self.calls: list[str] = []

    def call(self, cmd: str, **kw):
        self.calls.append(cmd)
        return getattr(self.engine, cmd)(**kw)
