"""Day 16 - the trainer side of the three transports (GUIDE §3). Runs on trainer rank 0; the receive side is in
engine.py. One Sender per engine process; send_bucket() is called once per bucket from stream_gather.

  shm_pageable  GPU bucket --D2H--> /dev/shm bucket (pageable) ; engine: /dev/shm --H2D--> its GPU bucket -> load
  shm_pinned    the same, but both processes page-lock (cudaHostRegister) the shared pages: DMA instead of a
                driver bounce buffer
  ipc           the engine maps the trainer's GPU bucket ONCE through a CUDA IPC handle (reduce_tensor); per bucket
                it reads straight out of it into its parameters. Engine on the other GPU: a peer read over NVLink.
  ipc_same      the same with the engine on the trainer's GPU: a device-local copy
  nccl          a 2-rank NCCL group {trainer rank 0, engine}, separate from FSDP's; one broadcast per bucket into
                the engine's GPU bucket, then load
Per-tensor variants (bucket_bytes = 0): ipc sends one handle per tensor (OpenRLHF's update_weight_cuda_ipc), nccl
one broadcast per tensor (OpenRLHF's update_weight), with no packing.

Two rules every transport obeys, timed or not:
  * the sender's GPU work (pack, D2H) is synchronized BEFORE the engine is told to read: the engine runs in another
    process on another stream, and CUDA orders nothing across processes for you (GUIDE P6);
  * the sender reuses its bucket only after the engine's ack: the engine's loads read from it.
"""

from __future__ import annotations

import datetime

import torch
import torch.distributed as dist

from d16_common import free_port, merge, now, timer

KINDS = ("shm_pageable", "shm_pinned", "ipc", "ipc_same", "nccl")


def engine_gpu(kind: str, default: int = 1) -> int:
    return 0 if kind == "ipc_same" else default


class Sender:
    def __init__(self, kind: str, client, impl, device: torch.device, bucket_bytes: int, max_tensor_bytes: int):
        assert kind in KINDS, kind
        self.kind, self.client, self.impl, self.device = kind, client, impl, device
        self.per_tensor = bucket_bytes == 0
        nbytes = max(bucket_bytes, max_tensor_bytes)
        self.nbytes = nbytes
        self.init = {}
        t0 = now()
        self.gbuf = torch.empty(nbytes, dtype=torch.uint8, device=device)
        if kind.startswith("shm") or kind == "nccl":
            client.call("alloc_bucket", nbytes=nbytes)
        if kind.startswith("shm"):
            self.shm = torch.empty(nbytes, dtype=torch.uint8).share_memory_()  # /dev/shm, one copy for both
            self.pinned = kind == "shm_pinned"
            rc = 0
            if self.pinned:
                rc = int(torch.cuda.cudart().cudaHostRegister(self.shm.data_ptr(), nbytes, 0))
            self.init["register_rc_trainer"] = rc
            self.init |= client.call("attach_shm", buf=self.shm, pinned=self.pinned)
        elif kind.startswith("ipc") and not self.per_tensor:
            self.init |= client.call("attach_ipc", buf=self.gbuf)  # pickled as a CUDA IPC handle, opened once
        elif kind == "nccl":
            port = free_port()
            # wait_for_workers=False: the master must not block in its constructor before the engine is told to join
            store = dist.TCPStore("127.0.0.1", port, 2, True, timeout=datetime.timedelta(seconds=120),
                                  wait_for_workers=False)
            client.send("init_nccl", host="127.0.0.1", port=port)  # the engine joins as rank 1
            self.pg = dist.ProcessGroupNCCL(dist.PrefixStore("d16_weight_update", store), 0, 2)
            x = torch.ones(1, device=device)
            self.pg.broadcast([x], dist.BroadcastOptions()).wait()
            torch.cuda.synchronize(device)
            self.init |= client.recv()
            self._store = store
        torch.cuda.synchronize(device)
        self.init["seconds"] = now() - t0

    def send_bucket(self, bucket: list, rec: dict | None) -> None:
        dev, c = self.device, self.client
        if self.per_tensor:
            for name, t in bucket:
                self._send_tensor(name, t, rec)
            return
        with timer(rec, "sync.pack", dev):
            meta, n = self.impl.pack_bucket(bucket, self.gbuf)
        torch.cuda.synchronize(dev)  # correctness: the bytes must be in the bucket before anyone reads it
        if self.kind.startswith("shm"):
            with timer(rec, "sync.d2h", dev):
                self.shm[:n].copy_(self.gbuf[:n], non_blocking=self.pinned)
            torch.cuda.synchronize(dev)
            t = now()
            ack = c.call("load_shm", meta=meta, nbytes=n)
        elif self.kind.startswith("ipc"):
            t = now()
            ack = c.call("load_ipc", meta=meta)
        else:
            c.send("load_nccl", meta=meta, nbytes=n)  # the engine posts its half of the broadcast
            with timer(rec, "sync.nccl", dev):
                self.pg.broadcast([self.gbuf[:n]], dist.BroadcastOptions()).wait()
            t = now()
            ack = c.recv()
        if rec is not None:
            rec["sync.wait"] = rec.get("sync.wait", 0.0) + now() - t
            merge(rec, ack)
            rec["bytes"] = rec.get("bytes", 0) + sum(m["nbytes"] for m in meta)
            rec["buckets"] = rec.get("buckets", 0) + 1

    def _send_tensor(self, name: str, t: torch.Tensor, rec: dict | None) -> None:
        dev, c = self.device, self.client
        torch.cuda.synchronize(dev)
        t0 = now()
        if self.kind.startswith("ipc"):
            ack = c.call("load_ipc_tensor", name=name, t=t)  # a new handle for every tensor
        elif self.kind == "nccl":
            c.send("load_nccl_tensor", name=name, shape=list(t.shape), dtype=str(t.dtype).removeprefix("torch."))
            with timer(rec, "sync.nccl", dev):
                self.pg.broadcast([t.contiguous()], dist.BroadcastOptions()).wait()
            t0 = now()
            ack = c.recv()
        else:
            n = t.numel() * t.element_size()
            with timer(rec, "sync.d2h", dev):
                self.shm[:n].copy_(t.contiguous().view(-1).view(torch.uint8), non_blocking=self.pinned)
            torch.cuda.synchronize(dev)
            t0 = now()
            meta = [{"name": name, "dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape), "offset": 0,
                     "nbytes": n}]
            ack = c.call("load_shm", meta=meta, nbytes=n)
        if rec is not None:
            rec["sync.wait"] = rec.get("sync.wait", 0.0) + now() - t0
            merge(rec, ack)
            rec["bytes"] = rec.get("bytes", 0) + t.numel() * t.element_size()
            rec["buckets"] = rec.get("buckets", 0) + 1

    def close(self) -> None:
        if self.kind == "shm_pinned":
            torch.cuda.cudart().cudaHostUnregister(self.shm.data_ptr())
        if self.kind == "nccl":  # both ends at once: the engine's shutdown runs while ours does
            self.client.send("close_nccl")
            try:
                self.pg.shutdown()
            except Exception:  # noqa: BLE001  (best effort)
                pass
            self.init["close"] = self.client.recv()
        if self.kind.startswith("ipc"):
            torch.cuda.ipc_collect()  # free blocks whose IPC handles the engine has released
