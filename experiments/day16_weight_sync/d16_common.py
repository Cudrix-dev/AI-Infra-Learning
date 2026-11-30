"""Day 16 - shared helpers: the phase names and table format, synchronized timers, digests, memory, host info.

The phase-table format is Day 15's (experiments/day15_ray/rl_common.py: a flat {phase: seconds} record per
iteration, medians over the steady state). Day 15's SYNC_PHASES were sync.d2h / put / get / load / digest for a
36 KB policy over Ray's object store; here the same idea is split finer, because at 50 MB - 2.3 GB each phase is
a different bottleneck (GUIDE §3).
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "day15_ray"))
from rl_common import cgroup_cpu, host_info  # noqa: E402,F401  (Day 15: os.cpu_count vs cgroup quota, versions)

MiB = 2**20
GiB = 2**30

# One weight sync = one record. Trainer-side phases are measured on trainer rank 0 (the sender); engine-side
# phases are measured inside the engine process and sent back with each bucket's ack. Every timer synchronizes
# its device first and last (rule: synchronize before reading a timer), so the phases are SERIAL here; the
# e2e of a pipelined implementation would be shorter than their sum (GUIDE §3.3).
PHASES = {
    "sync.pause": "engine: stop admitting requests; 'wait' drains in-flight ones first",
    "sync.begin": "engine: enter the updating state (generation refused)",
    "sync.gather": "trainer: DTensor shards -> full FP32 tensors (all-gather, every trainer rank joins)",
    "sync.cast": "trainer rank 0: FP32 -> BF16 on the GPU",
    "sync.pack": "trainer rank 0: copy tensors into the GPU bucket at aligned offsets",
    "sync.d2h": "host path: GPU bucket -> shared host bucket (trainer rank 0)",
    "sync.h2d": "host path: shared host bucket -> engine GPU bucket (engine)",
    "sync.nccl": "nccl path: broadcast of the bucket, trainer rank 0 -> engine (wall on the trainer)",
    "sync.nccl_recv": "nccl path: the same broadcast as the engine sees it (includes waiting for the sender)",
    "sync.load": "engine: unpack the bucket and copy each tensor into its (fused) parameter slice",
    "sync.wait": "trainer rank 0: waiting for the engine's ack (engine work + RPC) [derived]",
    "sync.reset": "engine: drop the prefix (KV) cache computed with the old weights",
    "sync.finish": "engine: bump the weight version (the update becomes visible)",
    "sync.resume": "engine: accept requests again (kept requests continue)",
    "sync.e2e": "trainer rank 0: whole update, pause to resume",
}


def now() -> float:
    return time.perf_counter()


@contextmanager
def timer(rec: dict | None, name: str, device=None):
    """Add the synchronized wall time of the block to rec[name] (seconds). rec None: no timing, no sync."""
    if rec is None:
        yield
        return
    if device is not None:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if device is not None:
            torch.cuda.synchronize(device)
        rec[name] = rec.get(name, 0.0) + time.perf_counter() - t0


def merge(rec: dict, other: dict) -> None:
    for k, v in other.items():
        if isinstance(v, (int, float)) and k.startswith("sync."):
            rec[k] = rec.get(k, 0.0) + v


def phase_summary(records: list[dict], warmup: int) -> dict:
    steady = records[warmup:]
    out = {}
    for name in PHASES:
        vals = [r[name] for r in steady if name in r]
        if vals:
            out[name] = {"median": statistics.median(vals), "min": min(vals), "max": max(vals), "n": len(vals)}
    return out


def print_phase_table(summary: dict, title: str, nbytes: int | None = None) -> None:
    print(f"\n{title}")
    print(f"  {'phase':12s} {'median ms':>10s} {'min':>9s} {'max':>9s}  meaning")
    for name, desc in PHASES.items():
        if name in summary:
            s = summary[name]
            print(f"  {name:12s} {s['median'] * 1e3:10.2f} {s['min'] * 1e3:9.2f} {s['max'] * 1e3:9.2f}  {desc}")
    if nbytes and "sync.e2e" in summary:
        e2e = summary["sync.e2e"]["median"]
        print(f"  bytes sent {nbytes / MiB:,.1f} MiB (BF16) -> end-to-end {nbytes / e2e / 1e9:.2f} GB/s [derived]")


# ------------------------------------------------------------------------------------------------ digests
def tensor_digest(t: torch.Tensor) -> str:
    """SHA-256 of the raw bytes (and shape, dtype) of a tensor; 16 hex digits. Untimed: it copies to the host."""
    h = hashlib.sha256()
    c = t.detach().contiguous().cpu()
    h.update(str(tuple(c.shape)).encode())
    h.update(str(c.dtype).encode())
    h.update(c.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def state_digests(module: torch.nn.Module) -> dict[str, str]:
    """Per-key digests of what a module REALLY holds, tied keys included (state_dict lists lm_head.weight too)."""
    return {k: tensor_digest(v) for k, v in module.state_dict().items()}


def combined_digest(d: dict[str, str]) -> str:
    h = hashlib.sha256()
    for k in sorted(d):
        h.update(k.encode())
        h.update(d[k].encode())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ memory
def mem(device) -> dict:
    """allocated / reserved / peak of THIS process on `device`, MiB."""
    return {
        "alloc_mib": torch.cuda.memory_allocated(device) / MiB,
        "reserved_mib": torch.cuda.memory_reserved(device) / MiB,
        "peak_mib": torch.cuda.max_memory_allocated(device) / MiB,
    }


def nvidia_smi_apps() -> list[dict]:
    """Per-process GPU memory as the driver sees it (includes the CUDA context, which torch does not count)."""
    import subprocess

    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        u = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return []
    idx = {}
    for line in u.stdout.strip().splitlines():
        i, uuid, *_ = [s.strip() for s in line.split(",")]
        idx[uuid] = int(i)
    out = []
    for line in r.stdout.strip().splitlines():
        pid, uuid, used = [s.strip() for s in line.split(",")]
        out.append({"pid": int(pid), "gpu": idx.get(uuid), "used_mib": float(used)})
    return out


def host_rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float("nan")


# ------------------------------------------------------------------------------------------------ misc
def dump_json(path, obj) -> None:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(obj, indent=1, default=str))


def free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def env_summary() -> dict:
    info = host_info()
    info["torch.cuda"] = torch.version.cuda
    info["nccl"] = ".".join(map(str, torch.cuda.nccl.version())) if torch.cuda.is_available() else None
    info["gpu_count"] = torch.cuda.device_count()
    info["pid"] = os.getpid()
    return info
