"""Day 16 - the driver: an FSDP2 trainer on 2 GPUs (torchrun) pushes its weights into a SEPARATE inference process.

    torchrun --standalone --nproc_per_node 2 experiments/day16_weight_sync/sync_main.py --stage semantic --size S
    torchrun --standalone --nproc_per_node 2 experiments/day16_weight_sync/sync_main.py --stage timing --size L
    torchrun --standalone --nproc_per_node 1 experiments/day16_weight_sync/sync_main.py --stage timing --size L \
        --transports nccl,ipc          # the 'split' placement: trainer alone on GPU 0, engine alone on GPU 1

Processes (GUIDE Block 1 figure):
    trainer rank 0  cuda:0   FSDP2 shard 0 of every parameter; the SENDER (stream_gather -> bucket -> transport)
    trainer rank 1  cuda:1   FSDP2 shard 1; joins every all-gather, then waits in a CPU (gloo) barrier per bucket
    engine          cuda:1   (cuda:0 for ipc_same) spawned by rank 0; BF16 InferLM + KV/prefix cache (engine.py)

--stage semantic (size S, pretrained, GUIDE §5-§6): does the engine compute what the trainer computes?
    pretrain on chain A -> v0. Fine-tune on chain B (some rows' argmax changed) in chunks -> power curve -> v1.
    One case per (transport, control): a fresh engine loads v0 (correct path), generates the eval prompts (this also
    fills its prefix cache), then v1 is synced from the LIVE FSDP model through apply_update. Checks:
      initial   engine v0 greedy == trainer v0 greedy, except at near-ties
      power     BEFORE the sync, engine v0 != trainer v1 on enough prompts (otherwise 'same output' proves nothing)
      digest    every engine tensor (tied head included) == an independent reference conversion of the live model
      tie       lm_head.weight and embed.weight are still one tensor
      coverage  every fused slice was loaded
      version   engine version == 1, every new token tagged 1
      cache     no prefix entry from an old version; cached generation == uncached generation
      greedy_E  engine greedy on the (cached) eval prompts == trainer FP32 greedy, except at near-ties
      greedy_F  the same on fresh prompts never seen by the engine
      logprob   max |engine BF16 log-prob - trainer FP32 log-prob| on the engine's tokens <= tolerance
    Then the log-prob mismatch analysis (FP32 and BF16-autocast trainer vs BF16 engine), and Exp 4: an update
    while 8 requests are in flight, for pause modes wait / abort / keep.
--stage timing (any size, random init, GUIDE §3, §7): each transport -> a fresh engine; warmup + repeats timed
    updates, one train step before each (so every sync moves new bytes); digest check of the last version; the
    per-phase table; the memory budget of every process on both GPUs.
Exit 0 = all checks passed (a control 'passes' when its planted bug is detected), 1 = a failure, 3 = --impl mine
still has TODOs (checked before any process group is created).
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import inspect
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "day07_fsdp2"))

from d16_common import (GiB, MiB, PHASES, combined_digest, dump_json, env_summary, mem, nvidia_smi_apps,  # noqa: E402
                        phase_summary, print_phase_table, state_digests)
from d16_controls import CONTROLS, ENGINE_CONTROLS, detected, sender_control  # noqa: E402
from d16_model import (PRESETS, InferLM, MarkovLanguage, TrainerLM, lm_loss, trainer_greedy,  # noqa: E402
                       trainer_logprobs)
from engine import EngineClient  # noqa: E402
from transports import KINDS, Sender, engine_gpu  # noqa: E402
import sync_ref  # noqa: E402

TODO_FUNCS = ("load_weights", "stream_gather", "pack_bucket", "unpack_bucket", "apply_update")


def todos(impl_name: str) -> list[str]:
    if impl_name != "mine":
        return []
    mod = importlib.import_module("my_sync")
    return [f for f in TODO_FUNCS if "raise NotImplementedError" in inspect.getsource(getattr(mod, f))]


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stage", choices=("semantic", "timing"), default="semantic")
    p.add_argument("--impl", choices=("ref", "mine"), default="ref")
    p.add_argument("--size", choices=tuple(PRESETS), default="S")
    p.add_argument("--transports", default="nccl", help=f"comma list of {KINDS}")
    p.add_argument("--controls", default="all", help="semantic: 'all', 'none' or a comma list (first transport only)")
    p.add_argument("--bucket-mb", type=float, default=256, help="0 = one tensor per transfer (per-tensor mode)")
    p.add_argument("--mode", choices=("wait", "abort", "keep"), default="wait", help="pause mode for the syncs")
    p.add_argument("--lockstep", choices=("cpu", "none"), default="cpu",
                   help="cpu: trainer ranks meet in a gloo barrier after every bucket; none: rank 1 runs ahead")
    p.add_argument("--infer-gpu", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pretrain-steps", type=int, default=400)
    p.add_argument("--ft-steps", default="1,3,12", help="fine-tune chunks on chain B: power after each; sum = v1")
    p.add_argument("--ft2-steps", type=int, default=16, help="v1 -> v2 for the in-flight experiment")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ft-lr", type=float, default=None, help="learning rate of the v0 -> v1 fine-tune (default --lr); "
                   "small (1e-5) = an RL-sized policy step: the 'small update' regime of GUIDE §6")
    p.add_argument("--batch", type=int, default=32, help="sequences per rank per train step")
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--prompts", type=int, default=64)
    p.add_argument("--prompt-len", type=int, default=32)
    p.add_argument("--max-new", type=int, default=48)
    p.add_argument("--near-tie", type=float, default=0.25, help="greedy check: a divergence is allowed only where the "
                   "trainer's FP32 top-1 minus top-2 logit is below this")
    p.add_argument("--lp-tol", type=float, default=0.15, help="logprob check: max |dlogp| allowed (clean S pre-test: "
                   "0.036)")
    p.add_argument("--power-min", type=float, default=0.25, help="power check: min fraction of prompts that differ")
    p.add_argument("--power-dlp", type=float, default=1.0, help="power check: min max|dlogp| engine v0 vs trainer v1")
    p.add_argument("--inflight", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--sleep-probe", action="store_true", help="timing: engine sleep level 1 / 2 and wake_up")
    p.add_argument("--quick", action="store_true", help="semantic: fewer pretrain steps, controls none, no inflight")
    p.add_argument("--check-todos", action="store_true", help="exit 3 if --impl mine has TODOs (no torchrun needed)")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    if a.quick:
        a.pretrain_steps, a.controls, a.inflight = min(a.pretrain_steps, 200), "none", False
    return a


# ================================================================================================ setup
class Ctx:
    """Everything a stage needs: rank, devices, groups, the model and the impl."""

    def __init__(self, args):
        self.args = args
        self.rank = int(os.environ.get("RANK", "0"))
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.local = int(os.environ.get("LOCAL_RANK", "0"))
        self.device = torch.device("cuda", self.local)
        torch.cuda.set_device(self.device)
        dist.init_process_group("nccl", device_id=self.device, timeout=datetime.timedelta(minutes=10))
        self.gloo = dist.new_group(backend="gloo")
        self.impl = importlib.import_module("my_sync" if args.impl == "mine" else "sync_ref")
        self.cfg = PRESETS[args.size]
        self.bucket_bytes = int(args.bucket_mb * MiB)
        self.out = {"args": vars(args), "cfg": self.cfg.to_dict(), "n_params": self.cfg.n_params(), "checks": {}}
        if self.rank == 0:
            self.out["env"] = env_summary()

    def log(self, *a):
        if self.rank == 0:
            print(*a, flush=True)

    def lockstep(self):
        if self.world > 1 and self.args.lockstep == "cpu":
            dist.barrier(group=self.gloo)

    def check(self, name: str, ok: bool, detail: str, key: str | None = None) -> bool:
        if self.rank == 0:
            print(f"CHECK {name:10s} {detail}: {'PASS' if ok else 'FAIL'}", flush=True)
            if key is not None:
                self.out["checks"].setdefault(key, {})[name] = {"pass": bool(ok), "detail": detail}
        return ok

    def bcast(self, t: torch.Tensor | None, shape, dtype=torch.long) -> torch.Tensor:
        """Rank 0's tensor to every trainer rank (the other ranks need the same inputs for collective forwards)."""
        if self.rank != 0:
            t = torch.empty(shape, dtype=dtype, device=self.device)
        else:
            t = t.to(self.device).contiguous()
        if self.world > 1:
            dist.broadcast(t, 0)
        return t


def build_trainer(ctx: Ctx):
    from fsdp_setup import apply_fully_shard, broadcast_module_state  # Day 07

    torch.manual_seed(ctx.args.seed)
    with torch.device(ctx.device):
        model = TrainerLM(ctx.cfg)
    broadcast_module_state(model)  # FSDP2 does not broadcast rank 0's initialisation (Day 07)
    groups = apply_fully_shard(model, "block")
    opt = torch.optim.AdamW(model.parameters(), lr=ctx.args.lr, betas=(0.9, 0.95), weight_decay=0.0, foreach=True)
    return model, opt, groups


def reshard_all(model):
    from torch.distributed.fsdp import FSDPModule

    for m in model.modules():
        if isinstance(m, FSDPModule):
            m.reshard()


def train_steps(ctx, model, opt, n: int, data, gen, warmup: int = 0, step0: int = 0) -> float:
    loss = torch.zeros((), device=ctx.device)
    for i in range(n):
        if warmup:
            for g in opt.param_groups:
                g["lr"] = ctx.args.lr * min(1.0, (step0 + i + 1) / warmup)
        toks = data(gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(toks)
        loss = lm_loss(logits, toks)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    reshard_all(model)
    return float(loss.item())


def full_cpu_state(model) -> dict:
    """Whole-model gather with DCP (collective): rank 0 gets every FP32 tensor on the host, other ranks get {}."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    reshard_all(model)
    return sd


def reference_digests(ctx, model) -> dict | None:
    """The independent expectation: the REFERENCE gather + loader into a fresh BF16 InferLM on rank 0's GPU.
    Collective (every rank iterates the reference stream_gather)."""
    ref_model = InferLM(ctx.cfg, torch.bfloat16, ctx.device) if ctx.rank == 0 else None
    for bucket in sync_ref.stream_gather(model, 256 * MiB, torch.bfloat16, ctx.rank):
        if ctx.rank == 0:
            sync_ref.load_weights(ref_model, bucket)
    reshard_all(model)
    if ctx.rank != 0:
        return None
    d = state_digests(ref_model)
    del ref_model
    torch.cuda.empty_cache()
    return d


def live_send_all(ctx, model, sender, control="none", sd_v0=None):
    """send_all for apply_update: stream the LIVE FSDP model. Rank 0 sends; other ranks call it with rec=None."""

    def send_all(rec):
        ctx.lockstep()
        gen = ctx.impl.stream_gather(model, ctx.bucket_bytes, torch.bfloat16, ctx.rank,
                                     rec if ctx.rank == 0 else None, ctx.device)
        for bucket in gen:
            if ctx.rank == 0:
                sender.send_bucket(sender_control(bucket, control, sd_v0), rec)
            ctx.lockstep()
        reshard_all(model)

    return send_all


def dict_send_all(ctx, sd: dict, sender):
    """send_all from a CPU state dict on rank 0 (initial loads): no collectives, other ranks do nothing."""

    def send_all(rec):
        bucket, size = [], 0
        for name, t in sd.items():
            if ctx.cfg.tie and name == "lm_head.weight":
                continue
            x = t.to(ctx.device, torch.bfloat16)
            n = sync_ref.aligned(x.numel() * 2)
            if bucket and size + n > ctx.bucket_bytes:
                sender.send_bucket(bucket, None)
                bucket, size = [], 0
            bucket.append((name, x))
            size += n
        if bucket:
            sender.send_bucket(bucket, None)

    return send_all


def max_tensor_bytes(cfg) -> int:
    m = InferLM(cfg, torch.bfloat16, "meta")  # fused tensors are at least as large as the trainer tensors in them
    return max(p.numel() for p in m.parameters()) * 2


def new_engine(ctx, kind: str, max_batch: int = 64, max_seq: int = 128):
    """A fresh engine process with a correct loader; an engine-side control is switched on later (set_control),
    after the initial v0 load, so the control corrupts only the update under test."""
    gpu = engine_gpu(kind, ctx.args.infer_gpu)
    client = EngineClient(ctx.cfg, gpu, ctx.args.impl, max_batch=max_batch, max_seq=max_seq, prefix_cache=True)
    sender = Sender(kind, client, ctx.impl, ctx.device, ctx.bucket_bytes, max_tensor_bytes(ctx.cfg))
    return client, sender


def update(ctx, client, send_all, version: int, mode: str, control: str = "none") -> dict:
    """Rank 0 drives the protocol; other ranks only join the gathers inside send_all."""
    if ctx.rank != 0:
        send_all(None)
        return {}
    rec = {}
    if control == "skip_cache_reset":
        return sync_ref.apply_update(client, send_all, version, mode, rec, reset_cache=False)
    return ctx.impl.apply_update(client, send_all, version, mode, rec)


# ================================================================================================ helpers for checks
def compare_greedy(eng: torch.Tensor, ref: torch.Tensor, margins: torch.Tensor, tau: float) -> dict:
    eng, ref, margins = eng.cpu(), ref.cpu(), margins.cpu()
    same = (eng == ref).all(1)
    div = []
    for n in (~same).nonzero()[:, 0].tolist():
        j = int((eng[n] != ref[n]).nonzero()[0, 0])
        div.append({"prompt": n, "pos": j, "margin": float(margins[n, j])})
    mx = max((d["margin"] for d in div), default=0.0)
    return {"identical": int(same.sum()), "n": int(eng.shape[0]), "divergences": div, "max_margin": mx,
            "pass": all(d["margin"] < tau for d in div)}


def greedy_detail(c: dict, tau: float) -> str:
    s = f"identical {c['identical']}/{c['n']}"
    if c["divergences"]:
        ms = sorted(d["margin"] for d in c["divergences"])
        s += f", {len(ms)} divergences, trainer margins at them {ms[0]:.3f}..{ms[-1]:.3f} (near-tie < {tau})"
    return s


def tensors_from(results: list[dict], key: str, dtype=torch.long) -> torch.Tensor:
    return torch.tensor([r[key] for r in results], dtype=dtype)


def lp_stats(d: torch.Tensor) -> dict:
    a = d.abs().flatten().double()
    return {"mean": float(d.double().mean()), "mean_abs": float(a.mean()), "p99_abs": float(a.quantile(0.99)),
            "max_abs": float(a.max()), "n": int(a.numel())}


# ================================================================================================ stage: semantic
def stage_semantic(ctx: Ctx) -> bool:
    a, cfg, dev, rank = ctx.args, ctx.cfg, ctx.device, ctx.rank
    model, opt, groups = build_trainer(ctx)
    langA = MarkovLanguage(cfg.vocab, seed=1, device=dev)
    langB = langA.variant(0.3, seed=2)
    gen = torch.Generator(device=dev).manual_seed(1000 + rank)  # different data per rank (data parallel)

    # ---------------------------------------------------------------- v0: pretrain on chain A
    t0 = time.perf_counter()
    loss = train_steps(ctx, model, opt, a.pretrain_steps, lambda g: langA.sample(a.batch, a.seq, g), gen,
                       warmup=20)
    with torch.no_grad():
        probe = langA.sample(64, 64, torch.Generator(device=dev).manual_seed(7))
        pred = model(probe).argmax(-1)[:, 1:-1]
        fid = float((pred == langA.argmax_next(probe)[:, 1:-1]).float().mean())
    reshard_all(model)
    ctx.log(f"pretrain: {a.pretrain_steps} steps on chain A in {time.perf_counter() - t0:.1f} s, final loss "
            f"{loss:.3f}, next-token argmax agreement with the table {fid:.3f}")
    ctx.out["pretrain"] = {"steps": a.pretrain_steps, "loss": loss, "fidelity": fid}

    pg = torch.Generator(device=dev).manual_seed(1234)  # identical prompts on every rank
    E = langA.sample(a.prompts, a.prompt_len, pg)       # eval prompts: generated before the sync (prefix-cached)
    F = langA.sample(a.prompts, a.prompt_len, pg)       # fresh prompts: never seen by the engine before the check
    G0, M0 = trainer_greedy(model, E, a.max_new)
    lp_v0_G0, _, _ = trainer_logprobs(model, E, G0)
    reshard_all(model)
    sd_v0 = full_cpu_state(model)

    # ---------------------------------------------------------------- the power curve, v0 -> v1 on chain B
    chunks = [int(x) for x in a.ft_steps.split(",") if x]
    power = []
    done = 0
    for k in chunks:
        for grp in opt.param_groups:
            grp["lr"] = a.ft_lr if a.ft_lr is not None else a.lr
        train_steps(ctx, model, opt, k, lambda g: langB.sample(a.batch, a.seq, g), gen)
        done += k
        Gk, _ = trainer_greedy(model, E, a.max_new)
        lpk, _, _ = trainer_logprobs(model, E, G0)
        reshard_all(model)
        d = (lpk - lp_v0_G0)
        row = {"ft_steps": done, "prompts_changed": int((Gk != G0).any(1).sum()), "n": a.prompts,
               "tokens_changed": int((Gk != G0).sum()), "max_abs_dlogp_on_v0_path": float(d.abs().max()),
               "mean_abs_dlogp_on_v0_path": float(d.abs().mean())}
        power.append(row)
        ctx.log(f"power: after {done:3d} fine-tune steps: {row['prompts_changed']}/{a.prompts} greedy outputs differ "
                f"from v0 ({row['tokens_changed']} tokens); |dlogp| on v0's tokens mean "
                f"{row['mean_abs_dlogp_on_v0_path']:.3f} max {row['max_abs_dlogp_on_v0_path']:.3f}")
    ctx.out["power_curve"] = power
    G1, M1 = trainer_greedy(model, E, a.max_new)
    G1F, M1F = trainer_greedy(model, F, a.max_new)
    reshard_all(model)
    sd_v1 = full_cpu_state(model)
    if rank == 0:  # GUIDE §6.2: how much of the FP32 update survives the cast to BF16?
        vis = {}
        for n, t1 in sd_v1.items():
            if n == "lm_head.weight" and cfg.tie:
                continue
            t0 = sd_v0[n]
            vis[n] = (float((t1 != t0).float().mean()), float((t1.bfloat16() != t0.bfloat16()).float().mean()))
        fp = sum(v[0] * sd_v1[n].numel() for n, v in vis.items()) / sum(sd_v1[n].numel() for n in vis)
        bf = sum(v[1] * sd_v1[n].numel() for n, v in vis.items()) / sum(sd_v1[n].numel() for n in vis)
        same = [n for n, v in vis.items() if v[1] == 0.0]
        ctx.out["bf16_visibility"] = {"fp32_changed": fp, "bf16_changed": bf, "tensors_unchanged_in_bf16": same,
                                      "per_tensor": vis}
        ctx.log(f"update v0 -> v1: {fp:.2%} of FP32 elements changed, {bf:.2%} of their BF16 casts changed; "
                f"{len(same)}/{len(vis)} tensors identical in BF16 ({same[:4]}...)")
    exp_v1 = reference_digests(ctx, model)

    # ---------------------------------------------------------------- the cases
    kinds = [k for k in a.transports.split(",") if k]
    controls = list(CONTROLS) if a.controls == "all" else ([] if a.controls == "none" else a.controls.split(","))
    cases = [(k, "none") for k in kinds] + [(kinds[0], c) for c in controls]
    all_ok = True
    verdicts = []
    for kind, control in cases:
        key = f"{kind}:{control}"
        ctx.log(f"\n=== case {key} " + ("(clean)" if control == "none" else f"(control: {CONTROLS[control]['bug']})"))
        client = sender = None
        if rank == 0:
            client, sender = new_engine(ctx, kind)
            update(ctx, client, dict_send_all(ctx, sd_v0, sender), 0, "wait")  # v0, correct path, untimed
            out0 = client.call("generate", prompts=E.tolist(), max_new=a.max_new)  # also fills the prefix cache
            tok0, lp0 = tensors_from(out0, "tokens"), tensors_from(out0, "logprobs", torch.float32)
            if control in ENGINE_CONTROLS:
                client.call("set_control", control=control)  # the planted loader bug, from the v1 update on
        tok0 = ctx.bcast(tok0 if rank == 0 else None, (a.prompts, a.max_new))
        lp_v1_tok0, _, _ = trainer_logprobs(model, E, tok0)
        reshard_all(model)
        ok = True
        if rank == 0:
            c0 = compare_greedy(tok0, G0.cpu(), M0.cpu(), a.near_tie)
            ok &= ctx.check("initial", c0["pass"], "engine v0 vs trainer v0 FP32 greedy: " + greedy_detail(c0, a.near_tie), key)
            changed = int((tok0.cpu() != G1.cpu()).any(1).sum())
            dlp = float((lp0 - lp_v1_tok0.cpu()).abs().max())
            ok &= ctx.check("power", changed >= a.power_min * a.prompts and dlp >= a.power_dlp,
                            f"before the sync: engine v0 vs trainer v1: {changed}/{a.prompts} greedy outputs differ "
                            f"(need >= {a.power_min:.0%}), max |dlogp| {dlp:.3f} (need >= {a.power_dlp})", key)
        # ---- the sync under test: v1 from the live FSDP model
        rec = update(ctx, client, live_send_all(ctx, model, sender, control, sd_v0), 1, a.mode, control)
        failed = set()
        if rank == 0:
            got = client.call("digests")
            bad = sorted(k for k in exp_v1 if got.get(k) != exp_v1[k])
            failed |= set() if ctx.check("digest", not bad, f"{len(exp_v1) - len(bad)}/{len(exp_v1)} engine tensors match "
                                         f"the reference conversion" + (f", first mismatches {bad[:3]}" if bad else ""),
                                         key) else {"digest"}
            tie = client.call("tie_ok")
            failed |= set() if ctx.check("tie", tie, "lm_head.weight is embed.weight (one storage)", key) else {"tie"}
            need = len(sync_ref.expected_targets(cfg))
            cov = rec["finish_info"]["loaded"]
            failed |= set() if ctx.check("coverage", cov == need, f"{cov}/{need} targets loaded", key) else {"coverage"}
            pv = client.call("prefix_versions")
            outE = client.call("generate", prompts=E.tolist(), max_new=a.max_new)    # hits only if stale entries survived
            outE2 = client.call("generate", prompts=E.tolist(), max_new=a.max_new)   # hits the cache outE just filled
            outE_nc = client.call("generate", prompts=E.tolist(), max_new=a.max_new, use_prefix_cache=False)
            outF = client.call("generate", prompts=F.tolist(), max_new=a.max_new)
            info = client.call("info")
            vers = {v for r in outE + outE2 + outF for v in r["versions"]}
            failed |= set() if ctx.check("version", info["version"] == 1 and vers == {1},
                                         f"engine version {info['version']}, token tags {sorted(vers)}", key) else {"version"}
            tok1, lp1 = tensors_from(outE, "tokens"), tensors_from(outE, "logprobs", torch.float32)
            tok1nc, tokF = tensors_from(outE_nc, "tokens"), tensors_from(outF, "tokens")
            tok1b = tensors_from(outE2, "tokens")
            hits = (sum(r["hit"] for r in outE), sum(r["hit"] for r in outE2))
            stale = [v for v in pv if v != 1]
            same_nc = int(((tok1 == tok1nc) & (tok1b == tok1nc)).all(1).sum())
            failed |= set() if ctx.check("cache", not stale and same_nc == a.prompts,
                                         f"{len(pv)} prefix entries after the update ({len(stale)} from an old version); "
                                         f"prefix hits {hits[0]} then {hits[1]}; both cached runs == uncached on "
                                         f"{same_nc}/{a.prompts} prompts", key) else {"cache"}
        tok1 = ctx.bcast(tok1 if rank == 0 else None, (a.prompts, a.max_new))
        lp_tr, am_tr, mg_tr = trainer_logprobs(model, E, tok1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp_bf, _, _ = trainer_logprobs(model, E, tok1)
        reshard_all(model)
        if rank == 0:
            cE = compare_greedy(tok1, G1.cpu(), M1.cpu(), a.near_tie)
            cF = compare_greedy(tokF, G1F.cpu(), M1F.cpu(), a.near_tie)
            failed |= set() if ctx.check("greedy_E", cE["pass"], "cached eval prompts vs trainer v1: " +
                                         greedy_detail(cE, a.near_tie), key) else {"greedy_E"}
            failed |= set() if ctx.check("greedy_F", cF["pass"], "fresh prompts vs trainer v1: " +
                                         greedy_detail(cF, a.near_tie), key) else {"greedy_F"}
            d = lp1 - lp_tr.cpu()
            st = lp_stats(d)
            failed |= set() if ctx.check("logprob", st["max_abs"] <= a.lp_tol,
                                         f"engine BF16 vs trainer FP32 on {st['n']} generated tokens: mean |d| "
                                         f"{st['mean_abs']:.4f}, p99 {st['p99_abs']:.4f}, max {st['max_abs']:.4f} "
                                         f"(tol {a.lp_tol})", key) else {"logprob"}
            case = {"key": key, "transport": kind, "control": control, "failed": sorted(failed),
                    "greedy_E": cE, "greedy_F": cF, "logprob": st, "phases": {k: v for k, v in rec.items()
                                                                               if k.startswith("sync.") or k == "bytes"},
                    "pause_info": rec.get("pause_info"), "prefix_entries_after": len(pv), "prefix_hits": hits}
            if control == "none":
                ok &= not failed
                case["verdict"] = "PASS" if not failed else "FAIL"
                if kind == kinds[0]:
                    ctx.out["logprob_gap"] = logprob_gap(d, lp1, lp_tr.cpu(), lp_bf.cpu(), tok1.cpu(), am_tr.cpu(),
                                                         mg_tr.cpu(), a)
            else:
                det = detected(control, failed)
                greedy_alone = bool({"greedy_E", "greedy_F"} & failed)
                case["verdict"] = "DETECTED" if det else "MISSED"
                case["greedy_alone"] = greedy_alone
                ok &= det
                print(f"VERDICT {control}: failed {sorted(failed)} -> {case['verdict']} by {sorted(CONTROLS[control]['must_fail'])}; "
                      f"the greedy check alone {'caught it' if greedy_alone else 'MISSED it'} "
                      f"(E: {cE['identical']}/{a.prompts} identical, F: {cF['identical']}/{a.prompts})", flush=True)
            verdicts.append(case)
            sender.close()
            client.close()
        all_ok &= bool(ok) if rank == 0 else True
    ctx.out["cases"] = verdicts

    # ---------------------------------------------------------------- Exp 4: an update while requests are in flight
    if a.inflight:
        train_steps(ctx, model, opt, a.ft2_steps, lambda g: langB.sample(a.batch, a.seq, g), gen)  # -> v2
        ctx.out["inflight"] = []
        for mode in ("wait", "abort", "keep"):
            all_ok &= inflight_case(ctx, model, mode, sd_v1, E[:8])
    return all_ok


def logprob_gap(d, lp_eng, lp_fp32, lp_bf16, tok, am_tr, mg_tr, a) -> dict:
    """GUIDE §6.3: what 'identical weights' still leaves between a BF16 engine and an FP32 trainer."""
    ratio = torch.exp(lp_fp32 - lp_eng)  # pi_trainer / pi_rollout on the rollout's own tokens: Day 15's ratio at lag 0
    flips = (am_tr != tok)  # teacher-forced: where the trainer's argmax is not the engine's (greedy) token
    out = {
        "fp32_vs_engine": lp_stats(d),
        "bf16_autocast_vs_engine": lp_stats(lp_eng - lp_bf16),
        "fp32_vs_bf16_autocast": lp_stats(lp_bf16 - lp_fp32),
        "ratio_min": float(ratio.min()), "ratio_max": float(ratio.max()),
        "ratio_frac_outside_0.8_1.2": float(((ratio - 1).abs() > 0.2).float().mean()),
        "ratio_frac_outside_0.99_1.01": float(((ratio - 1).abs() > 0.01).float().mean()),
        "argmax_flips": int(flips.sum()), "positions": int(tok.numel()),
        "flip_margins": sorted(float(m) for m in mg_tr[flips].tolist())[:50],
        "margin_quantiles": {q: float(mg_tr.flatten().quantile(q)) for q in (0.01, 0.05, 0.5)},
        "near_tie_positions": int((mg_tr < a.near_tie).sum()),
    }
    print(f"\nLOGPROB GAP (same weights; engine BF16 + KV cache vs trainer recompute, {out['positions']} tokens):")
    for k in ("fp32_vs_engine", "bf16_autocast_vs_engine", "fp32_vs_bf16_autocast"):
        s = out[k]
        print(f"  {k:24s} mean {s['mean']:+.5f}  mean|d| {s['mean_abs']:.5f}  p99 {s['p99_abs']:.5f}  max {s['max_abs']:.5f}")
    print(f"  ratio pi_trainer/pi_engine: min {out['ratio_min']:.4f} max {out['ratio_max']:.4f}; outside [0.8, 1.2]: "
          f"{out['ratio_frac_outside_0.8_1.2']:.4%}; outside [0.99, 1.01]: {out['ratio_frac_outside_0.99_1.01']:.4%}")
    print(f"  teacher-forced argmax flips: {out['argmax_flips']}/{out['positions']}, trainer margins there "
          f"{out['flip_margins'][:8]}; positions with margin < {a.near_tie}: {out['near_tie_positions']}; margin "
          f"quantiles {out['margin_quantiles']}")
    return out


def inflight_case(ctx, model, mode: str, sd_v1: dict, prompts: torch.Tensor) -> bool:
    """Exp 4: engine at v1, 8 requests in flight after `step0` decode steps, then the update to v2 with `mode`."""
    a, rank = ctx.args, ctx.rank
    step0 = 12
    ok = True
    client = sender = None
    if rank == 0:
        client, sender = new_engine(ctx, ctx.args.transports.split(",")[0])
        update(ctx, client, dict_send_all(ctx, sd_v1, sender), 1, "wait")
        rids = client.call("submit", prompts=prompts.tolist(), max_new=a.max_new)
        client.call("step", n=step0)
    rec = update(ctx, client, live_send_all(ctx, model, sender), 2, mode)
    if rank != 0:
        return True
    pinfo = rec["pause_info"]
    new = []
    if mode == "abort":  # the client retries the aborted requests from their prompts, now under v2
        new = client.call("submit", prompts=[prompts[i].tolist() for i, r in enumerate(rids) if r in pinfo["aborted"]],
                          max_new=a.max_new)
    t = time.perf_counter()
    if mode != "wait":
        client.call("run")
    finish_s = time.perf_counter() - t
    res = client.call("results", rids=rids)
    res_new = client.call("results", rids=new) if new else []
    n0 = step0 + 1  # tokens emitted before the update: 1 from the prefill + step0 decode steps
    row = {"mode": mode, "pause_s": pinfo["seconds"], "drain_steps": pinfo["drain_steps"], "update_e2e_s": rec["sync.e2e"],
           "after_resume_s": finish_s, "aborted": len(pinfo["aborted"]), "kept": len(pinfo["kept"])}
    if mode == "wait":
        good = all(r["status"] == "done" and set(r["versions"]) == {1} for r in res)
        row["versions"] = "every in-flight request finished entirely on v1 before the swap"
        ok &= ctx.check("inflight", good, f"wait: drained {pinfo['drain_steps']} steps in {pinfo['seconds'] * 1e3:.1f} ms "
                        f"before the swap; all 8 requests single-version v1", "inflight")
    elif mode == "abort":
        good = all(r["status"] == "aborted" and len(r["tokens"]) == n0 and set(r["versions"]) == {1} for r in res)
        good &= all(r["status"] == "done" and set(r["versions"]) == {2} for r in res_new)
        row["wasted_tokens"] = sum(len(r["tokens"]) for r in res)
        ok &= ctx.check("inflight", good, f"abort: {len(res)} partial outputs of {n0} v1 tokens discarded "
                        f"({row['wasted_tokens']} tokens wasted), {len(res_new)} retried entirely on v2", "inflight")
    else:
        good = all(r["status"] == "done" and r["versions"] == [1] * n0 + [2] * (a.max_new - n0) for r in res)
        # the continuation the kept requests produced on v2 with v1's K/V, vs a fresh v2 prefill of the same prefix
        pref = [p.tolist() + r["tokens"][:n0] for p, r in zip(prompts, res)]
        fresh = client.call("generate", prompts=pref, max_new=a.max_new - n0, use_prefix_cache=False)
        differ = sum(f["tokens"] != r["tokens"][n0:] for f, r in zip(fresh, res))
        first = [next((j for j, (x, y) in enumerate(zip(f["tokens"], r["tokens"][n0:])) if x != y), None)
                 for f, r in zip(fresh, res)]
        row |= {"kept_vs_fresh_v2_differ": differ, "first_difference": first}
        ok &= ctx.check("inflight", good, f"keep: every request = {n0} tokens of v1 then {a.max_new - n0} of v2 (mixed "
                        f"versions); continuations on stale v1 K/V differ from a fresh v2 prefill in {differ}/8", "inflight")
    ctx.out["inflight"].append(row)
    sender.close()
    client.close()
    return ok


# ================================================================================================ stage: timing
def stage_timing(ctx: Ctx) -> bool:
    a, cfg, dev, rank = ctx.args, ctx.cfg, ctx.device, ctx.rank
    m0 = mem(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    model, opt, groups = build_trainer(ctx)
    torch.cuda.synchronize(dev)
    gen = torch.Generator(device=dev).manual_seed(1000 + rank)
    bsz, seq = 4, 256

    def data(g):
        return torch.randint(0, cfg.vocab, (bsz, seq), generator=g, device=dev)

    # ---------------------------------------------------------------- memory budget of the trainer (this rank)
    budget = {"start_alloc_mib": m0["alloc_mib"], "params_mib": mem(dev)["alloc_mib"] - m0["alloc_mib"]}
    a0 = torch.cuda.memory_allocated(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    toks = data(gen)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = lm_loss(model(toks), toks)
    loss.backward()
    torch.cuda.synchronize(dev)
    a1 = torch.cuda.memory_allocated(dev)
    peak_fb = torch.cuda.max_memory_allocated(dev)
    opt.step()
    torch.cuda.synchronize(dev)
    a2 = torch.cuda.memory_allocated(dev)
    opt.zero_grad(set_to_none=True)
    reshard_all(model)
    a3 = torch.cuda.memory_allocated(dev)
    budget |= {"grads_mib": (a1 - a0) / MiB, "optim_state_mib": (a2 - a1) / MiB, "after_zero_grad_mib": a3 / MiB,
               "fwd_bwd_peak_above_params_mib": (peak_fb - a0) / MiB, "reserved_mib": torch.cuda.memory_reserved(dev) / MiB}
    budgets = [None] * ctx.world
    dist.all_gather_object(budgets, budget)
    ctx.out["trainer_memory"] = budgets
    if rank == 0:
        for r, b in enumerate(budgets):
            print(f"trainer rank {r} (cuda:{r}) memory MiB: params {b['params_mib']:.1f}, grads {b['grads_mib']:.1f}, "
                  f"AdamW state {b['optim_state_mib']:.1f}, fwd+bwd peak above params {b['fwd_bwd_peak_above_params_mib']:.1f}, "
                  f"reserved {b['reserved_mib']:.1f}", flush=True)

    nbytes = cfg.n_params() * 2
    ok_all = True
    ctx.out["transports"] = {}
    version = 0
    for kind in [k for k in a.transports.split(",") if k]:
        ctx.log(f"\n=== transport {kind}: engine on cuda:{engine_gpu(kind, a.infer_gpu)}, bucket "
                f"{a.bucket_mb:g} MiB{' (per tensor)' if ctx.bucket_bytes == 0 else ''}, lockstep {a.lockstep}")
        client = sender = None
        if rank == 0:
            t0 = time.perf_counter()
            pids_before = {x["pid"] for x in nvidia_smi_apps()}  # nvidia-smi shows HOST pids: tell them apart by time
            client, sender = new_engine(ctx, kind, max_batch=8, max_seq=64)
            ctx.log(f"engine process up in {client.start_seconds:.1f} s, transport init {sender.init}")
        records = []
        for r in range(a.warmup + a.repeats):
            if r:
                train_steps(ctx, model, opt, 1, data, gen)  # new weights: every timed sync moves new bytes
            rec = update(ctx, client, live_send_all(ctx, model, sender), version, a.mode)
            version += 1
            if rank == 0:
                records.append(rec)
        exp = reference_digests(ctx, model)
        if rank != 0:
            continue
        got = client.call("digests")
        bad = sorted(k for k in exp if got.get(k) != exp[k])
        ok = ctx.check("digest", not bad, f"{kind}: {len(exp) - len(bad)}/{len(exp)} engine tensors match the reference "
                       f"after the last timed sync (version {version - 1}); combined {combined_digest(got)}", kind)
        gen_out = client.call("generate", prompts=[[1] * 8], max_new=4)  # the engine still serves after the updates
        ok &= ctx.check("serves", gen_out[0]["status"] == "done" and gen_out[0]["versions"] == [version - 1] * 4,
                        f"{kind}: a request after the last update is served and tagged v{version - 1}", kind)
        ok_all &= ok
        summ = phase_summary(records, a.warmup)
        print_phase_table(summ, f"PHASES {kind} (size {a.size}, {cfg.n_params() / 1e6:.1f} M params, "
                          f"{records[-1].get('buckets', 0)} transfers, median of {a.repeats} after {a.warmup} warmup)",
                          nbytes)
        emem = client.call("memory")
        ctx.out["transports"][kind] = {"summary": summ, "records": [{k: v for k, v in rr.items() if k.startswith("sync.")
                                                                    or k in ("bytes", "buckets")} for rr in records],
                                       "engine_memory": emem, "init": sender.init, "engine_start_s": client.start_seconds,
                                       "bytes": records[-1].get("bytes"), "nvidia_smi": nvidia_smi_apps(),
                                       "engine_pid": client.info.get("pid")}
        print(f"engine memory MiB: weights {emem['weights_mib']:.1f}, KV cache {emem['kv_cache_mib']:.1f}, bucket "
              f"{emem['bucket_mib']:.1f}, allocated {emem['alloc_mib']:.1f}, reserved {emem['reserved_mib']:.1f}")
        for app in ctx.out["transports"][kind]["nvidia_smi"]:
            who = "engine" if app["pid"] not in pids_before else f"trainer rank {app['gpu']}"
            if ctx.world == 1 and app["pid"] in pids_before and app["gpu"] != 0:
                who = "not a Day 16 process"
            app["who"] = who
            print(f"  nvidia-smi: host pid {app['pid']} on GPU {app['gpu']}: {app['used_mib']:.0f} MiB ({who}; "
                  f"includes its CUDA context)")
        if a.sleep_probe and kind == "nccl":
            ctx.out["sleep_probe"] = sleep_probe(client)
        sender.close()
        client.close()
        ctx.log(f"transport {kind} done in {time.perf_counter() - t0:.1f} s")
    return ok_all


def sleep_probe(client) -> dict:
    out = {}
    for name, level in (("level1_first", 1), ("level1_second", 1), ("level2", 2)):
        s = client.call("sleep", level=level)
        w = client.call("wake_up")
        out[name] = {"sleep_s": s["seconds"], "wake_s": w["seconds"], "alloc_before_mib": s["before"]["alloc_mib"],
                                "alloc_asleep_mib": s["after"]["alloc_mib"], "reserved_asleep_mib": s["after"]["reserved_mib"],
                                "alloc_awake_mib": w["after"]["alloc_mib"]}
        print(f"SLEEP {name}: {s['before']['alloc_mib']:.0f} -> {s['after']['alloc_mib']:.0f} MiB allocated "
              f"({s['after']['reserved_mib']:.0f} reserved) in {s['seconds'] * 1e3:.1f} ms; wake_up "
              f"{w['seconds'] * 1e3:.1f} ms -> {w['after']['alloc_mib']:.0f} MiB", flush=True)
    return out


# ================================================================================================ main
def main() -> int:
    a = parse()
    sys.stdout.reconfigure(line_buffering=True)
    left = todos(a.impl)
    if left:
        print(f"INCOMPLETE (TODOs left in my_sync.py: {', '.join(left)}); exit 3", flush=True)
        return 3
    if a.check_todos:
        print("TODOS: none left", flush=True)
        return 0
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ctx = Ctx(a)
    ctx.log(f"Day 16 sync_main: stage {a.stage}, impl {a.impl}, size {a.size} ({ctx.cfg.n_params() / 1e6:.1f} M "
            f"params, BF16 {ctx.cfg.n_params() * 2 / MiB:.1f} MiB), world {ctx.world}, transports {a.transports}, "
            f"bucket {a.bucket_mb:g} MiB, mode {a.mode}, lockstep {a.lockstep}")
    t0 = time.perf_counter()
    try:
        ok = stage_semantic(ctx) if a.stage == "semantic" else stage_timing(ctx)
    except Exception:
        # the other rank is (or soon will be) blocked in a collective: do not wait for the NCCL timeout. Exit now;
        # torchrun then stops the other rank, and the engine process sees its pipe close and exits too.
        import traceback

        traceback.print_exc()
        ctx.out["exception"] = traceback.format_exc()
        if ctx.rank == 0:
            dump_json(a.json, ctx.out)
        print(f"\nSYNC_MAIN {a.stage} (impl {a.impl}, size {a.size}) rank {ctx.rank}: exception: FAILED", flush=True)
        sys.stdout.flush()
        os._exit(1)
    flag = torch.tensor([int(bool(ok))], device=ctx.device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    ok = bool(flag.item())
    ctx.out["seconds"] = time.perf_counter() - t0
    ctx.out["passed"] = ok
    if ctx.rank == 0:
        dump_json(a.json, ctx.out)
        extra = ""
        if a.stage == "semantic":
            cases = ctx.out.get("cases", [])
            ctl = [c for c in cases if c["control"] != "none"]
            extra = (f": {len(cases) - len(ctl)} clean cases, controls {sum(c['verdict'] == 'DETECTED' for c in ctl)} "
                     f"detected / {sum(c['verdict'] == 'MISSED' for c in ctl)} missed")
        print(f"\nSYNC_MAIN {a.stage} (impl {a.impl}, size {a.size}){extra}, {ctx.out['seconds']:.0f} s: "
              f"{'PASSED' if ok else 'FAILED'}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
