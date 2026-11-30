"""Day 16 - transport microbenchmarks (GUIDE §3, Exp 2). Two processes, no trainer, no model: just bytes.

    python experiments/day16_weight_sync/transport_bench.py --json outputs/day16/transport_bench.json

  host      D2H and H2D copies of 1 MiB .. 1 GiB: pageable vs pinned (cudaHostAlloc) vs shared-memory pages
            (share_memory_) before and after cudaHostRegister. Single process.
  ipc       a CUDA IPC handle: the time to OPEN it in another process (rebuild_cuda_tensor), and the bandwidth of
            reading through it from the SAME GPU and from the PEER GPU (NVLink). Then the lifetime probe: the
            producer deletes its tensor while the consumer still holds the handle - what happens to its memory?
  nccl      a 2-process NCCL group (cuda:0 -> cuda:1) built like the weight-update group (TCPStore +
            ProcessGroupNCCL): broadcast bandwidth vs size, and N small broadcasts vs one bucket of the same bytes.
Every timed region synchronizes the device(s) first and last; medians of --iters.
"""

from __future__ import annotations

import argparse
import datetime
import os
import statistics
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from d16_common import GiB, MiB, dump_json, env_summary, free_port  # noqa: E402

OUT: dict = {}


def med(f, iters: int, devs=()) -> float:
    ts = []
    for _ in range(iters):
        for d in devs:
            torch.cuda.synchronize(d)
        t0 = time.perf_counter()
        f()
        for d in devs:
            torch.cuda.synchronize(d)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def gbps(nbytes: int, s: float) -> float:
    return nbytes / s / 1e9


# ------------------------------------------------------------------------------------------------ host copies
def bench_host(sizes, iters) -> list[dict]:
    dev = torch.device("cuda", 0)
    rows = []
    print("\nHOST COPIES (cuda:0), GB/s [measured]")
    print(f"  {'size':>9s} {'D2H page':>9s} {'D2H pin':>9s} {'D2H shm':>9s} {'D2H shm+reg':>11s} "
          f"{'H2D page':>9s} {'H2D pin':>9s} {'H2D shm+reg':>11s}")
    for n in sizes:
        g = torch.empty(n, dtype=torch.uint8, device=dev)
        page = torch.empty(n, dtype=torch.uint8)
        pin = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        shm = torch.empty(n, dtype=torch.uint8).share_memory_()
        page.fill_(1), shm.fill_(1)  # touch the pages: the first touch is not the copy's cost
        r = {"bytes": n}
        r["d2h_pageable"] = gbps(n, med(lambda: page.copy_(g), iters, (dev,)))
        r["d2h_pinned"] = gbps(n, med(lambda: pin.copy_(g, non_blocking=True), iters, (dev,)))
        r["d2h_shm"] = gbps(n, med(lambda: shm.copy_(g), iters, (dev,)))
        r["h2d_pageable"] = gbps(n, med(lambda: g.copy_(page), iters, (dev,)))
        r["h2d_pinned"] = gbps(n, med(lambda: g.copy_(pin, non_blocking=True), iters, (dev,)))
        t0 = time.perf_counter()
        rc = int(torch.cuda.cudart().cudaHostRegister(shm.data_ptr(), n, 0))
        r["register_s"], r["register_rc"] = time.perf_counter() - t0, rc
        r["d2h_shm_registered"] = gbps(n, med(lambda: shm.copy_(g, non_blocking=True), iters, (dev,)))
        r["h2d_shm_registered"] = gbps(n, med(lambda: g.copy_(shm, non_blocking=True), iters, (dev,)))
        torch.cuda.cudart().cudaHostUnregister(shm.data_ptr())
        rows.append(r)
        print(f"  {n / MiB:7.0f}Mi {r['d2h_pageable']:9.2f} {r['d2h_pinned']:9.2f} {r['d2h_shm']:9.2f} "
              f"{r['d2h_shm_registered']:11.2f} {r['h2d_pageable']:9.2f} {r['h2d_pinned']:9.2f} "
              f"{r['h2d_shm_registered']:11.2f}   (register {r['register_s'] * 1e3:.1f} ms, rc {rc})", flush=True)
        del g, page, pin, shm
    return rows


# ------------------------------------------------------------------------------------------------ the child process
def child(conn, device_index: int) -> None:
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        os.environ.pop(k, None)
    import torch.distributed as dist
    import torch.multiprocessing  # noqa: F401

    dev = torch.device("cuda", device_index)
    torch.cuda.set_device(dev)
    torch.zeros(1, device=dev)  # this process's context on its own GPU first
    held, pg = None, None
    while True:
        conn.poll(None)  # wait for the message to ARRIVE, then time only its unpickling
        t0 = time.perf_counter()
        cmd, kw = conn.recv()
        recv_s = time.perf_counter() - t0
        if cmd == "stop":
            conn.send({})
            return
        if cmd == "ipc_hold":  # kw["t"] was rebuilt from its CUDA IPC handle inside recv()
            held = kw["t"]
            conn.send({"open_s": recv_s, "device": str(held.device), "ptr": held.data_ptr()})
        elif cmd == "ipc_read":
            dst = torch.empty_like(held, device=dev)
            s = med(lambda: dst.copy_(held), kw["iters"], (dev, held.device))
            conn.send({"read_s": s, "ok": bool(torch.equal(dst[:1024].cpu(), held[:1024].cpu()))})
            del dst
        elif cmd == "ipc_drop":
            held = None
            torch.cuda.synchronize(dev)
            conn.send({})
        elif cmd == "nccl_init":
            store = dist.TCPStore("127.0.0.1", kw["port"], 2, False, timeout=datetime.timedelta(seconds=120))
            pg = dist.ProcessGroupNCCL(dist.PrefixStore("bench", store), 1, 2)
            x = torch.zeros(1, device=dev)
            pg.broadcast([x], dist.BroadcastOptions()).wait()
            torch.cuda.synchronize(dev)
            conn.send({"ok": float(x.item()) == 1.0})
        elif cmd == "nccl_bcast":  # mirror the parent's loop: kw n tensors of kw nbytes, kw iters times
            bufs = [torch.empty(kw["nbytes"], dtype=torch.uint8, device=dev) for _ in range(kw["n"])]
            for _ in range(kw["iters"] + 1):
                for b in bufs:
                    pg.broadcast([b], dist.BroadcastOptions()).wait()
                torch.cuda.synchronize(dev)
            conn.send({"first": int(bufs[0][0].item())})
            del bufs
        elif cmd == "nccl_shutdown":
            try:
                pg.shutdown()
            except Exception:  # noqa: BLE001
                pass
            conn.send({})


class Child:
    def __init__(self, device_index: int):
        import torch.multiprocessing as mp

        ctx = mp.get_context("spawn")
        self.conn, c = ctx.Pipe()
        t0 = time.perf_counter()
        self.p = ctx.Process(target=child, args=(c, device_index), daemon=True)
        self.p.start()
        c.close()
        self.spawn_s = time.perf_counter() - t0

    def call(self, cmd, **kw):
        self.conn.send((cmd, kw))
        return self.conn.recv()

    def stop(self):
        self.call("stop")
        self.p.join(30)


# ------------------------------------------------------------------------------------------------ CUDA IPC
def bench_ipc(sizes, iters) -> dict:
    dev = torch.device("cuda", 0)
    out = {"read": [], "lifetime": {}}
    print("\nCUDA IPC: producer tensor on cuda:0, consumer process on cuda:0 (same) or cuda:1 (peer) [measured]")
    for cdev in (0, 1):
        c = Child(cdev)
        for n in sizes:
            t = torch.full((n,), 7, dtype=torch.uint8, device=dev)
            torch.cuda.synchronize(dev)
            h = c.call("ipc_hold", t=t)
            r = c.call("ipc_read", iters=iters)
            row = {"consumer_gpu": cdev, "bytes": n, "open_s": h["open_s"], "read_gbps": gbps(n, r["read_s"]), "ok": r["ok"]}
            out["read"].append(row)
            print(f"  consumer cuda:{cdev} {n / MiB:7.0f} MiB: open the handle {h['open_s'] * 1e3:7.2f} ms, read through "
                  f"it {row['read_gbps']:7.1f} GB/s, bytes ok {r['ok']}", flush=True)
            c.call("ipc_drop")
            del t
            torch.cuda.ipc_collect()
        c.stop()
    # lifetime: the producer drops its only reference while the consumer still holds the handle
    n = 256 * MiB
    c = Child(1)
    torch.cuda.empty_cache()
    m = lambda: {"alloc_mib": torch.cuda.memory_allocated(dev) / MiB, "reserved_mib": torch.cuda.memory_reserved(dev) / MiB}  # noqa: E731
    t = torch.full((n,), 3, dtype=torch.uint8, device=dev)
    c.call("ipc_hold", t=t)
    lt = {"after_share": m()}
    del t
    lt["producer_deleted"] = m()
    u = torch.empty(n, dtype=torch.uint8, device=dev)  # can the allocator reuse that block for a new tensor?
    lt["producer_new_alloc"] = m()
    r = c.call("ipc_read", iters=1)
    lt["consumer_still_reads_ok"] = r["ok"]
    c.call("ipc_drop")
    lt["consumer_dropped"] = m()
    torch.cuda.ipc_collect()
    lt["after_ipc_collect"] = m()
    del u
    torch.cuda.empty_cache()
    lt["after_empty_cache"] = m()
    c.stop()
    out["lifetime"] = lt
    print("  lifetime probe (256 MiB on cuda:0, consumer on cuda:1), producer allocated / reserved MiB:")
    for k, v in lt.items():
        val = str(v) if isinstance(v, bool) else "%8.1f / %8.1f" % (v["alloc_mib"], v["reserved_mib"])
        print(f"    {k:26s} {val}")
    return out


# ------------------------------------------------------------------------------------------------ NCCL
def bench_nccl(sizes, iters) -> dict:
    import torch.distributed as dist

    dev = torch.device("cuda", 0)
    out = {"bcast": [], "many_vs_one": []}
    c = Child(1)
    port = free_port()
    store = dist.TCPStore("127.0.0.1", port, 2, True, timeout=datetime.timedelta(seconds=120), wait_for_workers=False)
    c.conn.send(("nccl_init", {"port": port}))
    t0 = time.perf_counter()
    pg = dist.ProcessGroupNCCL(dist.PrefixStore("bench", store), 0, 2)
    x = torch.ones(1, device=dev)
    pg.broadcast([x], dist.BroadcastOptions()).wait()
    torch.cuda.synchronize(dev)
    init_s = time.perf_counter() - t0
    assert c.conn.recv()["ok"]
    out["init_s"] = init_s
    print(f"\nNCCL cuda:0 -> cuda:1 (2-process group, init + first broadcast {init_s:.2f} s) [measured]")

    def run(n_t: int, nbytes: int) -> float:
        bufs = [torch.full((nbytes,), 5, dtype=torch.uint8, device=dev) for _ in range(n_t)]
        c.conn.send(("nccl_bcast", {"n": n_t, "nbytes": nbytes, "iters": iters}))
        ts = []
        for i in range(iters + 1):  # the first round is a warmup
            torch.cuda.synchronize(dev)
            t = time.perf_counter()
            for b in bufs:
                pg.broadcast([b], dist.BroadcastOptions()).wait()
            torch.cuda.synchronize(dev)
            if i:
                ts.append(time.perf_counter() - t)
        assert c.conn.recv()["first"] == 5
        return statistics.median(ts)

    for n in sizes:
        s = run(1, n)
        out["bcast"].append({"bytes": n, "s": s, "gbps": gbps(n, s)})
        print(f"  one broadcast of {n / MiB:7.0f} MiB: {s * 1e3:8.2f} ms = {gbps(n, s):6.1f} GB/s", flush=True)
    for n_t, each in ((256, 1 * MiB), (2048, 128 * 1024)):
        many = run(n_t, each)
        one = run(1, n_t * each)
        out["many_vs_one"].append({"n": n_t, "each": each, "many_s": many, "one_s": one})
        print(f"  {n_t} broadcasts of {each / 1024:.0f} KiB: {many * 1e3:.2f} ms ({many / n_t * 1e6:.1f} us each) vs one "
              f"bucket of {n_t * each / MiB:.0f} MiB: {one * 1e3:.2f} ms", flush=True)
    c.conn.send(("nccl_shutdown", {}))  # both ends at once: one side's teardown can wait for the other
    try:
        pg.shutdown()
    except Exception:  # noqa: BLE001
        pass
    c.conn.recv()
    c.stop()
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--parts", default="host,ipc,nccl")
    p.add_argument("--max-mib", type=int, default=1024)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--json", default=None)
    a = p.parse_args()
    sizes = [s * MiB for s in (1, 16, 64, 256, 1024) if s <= a.max_mib]
    OUT["env"] = env_summary()
    parts = a.parts.split(",")
    if "host" in parts:
        OUT["host"] = bench_host(sizes, a.iters)
    if "ipc" in parts:
        OUT["ipc"] = bench_ipc(sizes, a.iters)
    if "nccl" in parts:
        OUT["nccl"] = bench_nccl(sizes, a.iters)
    dump_json(a.json, OUT)
    ok = all(r["ok"] for r in OUT.get("ipc", {}).get("read", []))
    print(f"\nTRANSPORT_BENCH ({a.parts}, up to {a.max_mib} MiB): {'PASSED' if ok else 'FAILED'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
