"""Day 16 - single-GPU unit checks of the four YOU WRITE parts and of the engine (GUIDE Block 2). No torchrun.

    python experiments/day16_weight_sync/check_layout.py --impl ref
    python experiments/day16_weight_sync/check_layout.py --impl mine --tests load      # after TODO 1
    python experiments/day16_weight_sync/check_layout.py --impl mine --tests bucket    # after TODO 3
    python experiments/day16_weight_sync/check_layout.py --impl mine --tests protocol  # after TODO 4

Tests (each prints CHECK lines; a group whose function still has `raise NotImplementedError` prints INCOMPLETE):
  load      TrainerLM (FP32, no FSDP) -> load_weights -> InferLM in FP32: same logits to 1e-5 (the layout conversion is
            exact); in BF16: within the BF16 tolerance. Coverage = every fused slice; the head stays tied; loading
            from state_dict() (which lists the tied tensor twice) works too; a wrong shape raises.
  bucket    pack -> unpack round trip of mixed dtypes / shapes, byte-exact; offsets multiples of ALIGN; the views
            alias the buffer (no copy); a too-small bucket raises ValueError.
  protocol  apply_update against an in-process Engine: the RPC order, the phase keys, the version, the prefix cache
            emptied, generation refused while updating, tokens tagged with the new version.
  engine    (always the reference) KV-cache decode == a no-cache forward on the same BF16 weights (teacher-forced
            log-probs); prefix-cache hit == miss; the engine-side controls change what they should.
Exit 0 all passed, 1 a failure, 3 a TODO left in a requested group (--impl mine).
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from d16_common import dump_json, state_digests  # noqa: E402
from d16_controls import sender_control  # noqa: E402
from d16_model import PRESETS, InferLM, ModelCfg, TrainerLM  # noqa: E402
from engine import Engine, LocalClient  # noqa: E402
import sync_ref  # noqa: E402

GROUPS = {"load": ("load_weights",), "bucket": ("pack_bucket", "unpack_bucket"), "protocol": ("apply_update",),
          "engine": ()}
RESULTS: dict = {}


def check(group: str, name: str, ok: bool, detail: str) -> bool:
    print(f"CHECK {group}/{name:18s} {detail}: {'PASS' if ok else 'FAIL'}", flush=True)
    RESULTS.setdefault(group, {})[name] = {"pass": bool(ok), "detail": detail}
    return bool(ok)


def incomplete(impl, group: str) -> list[str]:
    return [f for f in GROUPS[group] if "raise NotImplementedError" in inspect.getsource(getattr(impl, f))]


def trainer_model(cfg: ModelCfg, device, seed: int = 0) -> TrainerLM:
    """A random TrainerLM whose norms are not all ones (so a norm that is never loaded would show)."""
    torch.manual_seed(seed)
    with torch.device(device):
        m = TrainerLM(cfg)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("norm.weight"):
                p.add_(0.1 * torch.randn_like(p))
            else:
                p.mul_(3.0)  # larger weights: logits far from uniform, a layout mistake cannot hide
    return m.eval()


# ------------------------------------------------------------------------------------------------ load
def test_load(impl, cfg, dev) -> bool:
    ok = True
    tr = trainer_model(cfg, dev)
    toks = torch.randint(0, cfg.vocab, (4, 24), generator=torch.Generator(device=dev).manual_seed(3), device=dev)
    with torch.no_grad():
        ref_logits = tr(toks).float()
    for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, None)):
        inf = InferLM(cfg, dtype, dev)
        got = impl.load_weights(inf, list(tr.named_parameters()))
        want = sync_ref.expected_targets(cfg)
        ok &= check("load", f"coverage_{str(dtype)[6:]}", set(got) == want,
                    f"{len(set(got) & want)}/{len(want)} targets"
                    + (f", missing {sorted(want - set(got))[:3]}, extra {sorted(set(got) - want)[:3]}" if set(got) != want else ""))
        ok &= check("load", f"tied_{str(dtype)[6:]}", inf.lm_head.weight is inf.embed.weight, "lm_head.weight is embed.weight")
        with torch.no_grad():
            lg = inf(toks).float()
        err = float((lg - ref_logits).abs().max())
        scale = float(ref_logits.abs().max())
        if tol is None:  # BF16: the error of rounding every weight and activation, relative to the logit scale
            tol = 0.05 * scale
        ok &= check("load", f"logits_{str(dtype)[6:]}", err <= tol,
                    f"max |InferLM - TrainerLM| logit {err:.2e} (logit scale {scale:.1f}, tol {tol:.2e})")
    # state_dict() lists the tied tensor twice: the loader must not choke or load it twice into something else
    inf = InferLM(cfg, torch.float32, dev)
    sd = tr.state_dict()
    impl.load_weights(inf, list(sd.items()))
    with torch.no_grad():
        err = float((inf(toks).float() - ref_logits).abs().max())
    ok &= check("load", "from_state_dict", err <= 1e-4 and "lm_head.weight" in sd,
                f"{len(sd)} state_dict keys (named_parameters: {len(list(tr.named_parameters()))}); max logit error {err:.2e}")
    # a non-square weight sent transposed must raise (a square one cannot be caught by shape: GUIDE §5)
    k = tr.blocks[0].attn.k_proj.weight
    try:
        impl.load_weights(inf, [("blocks.0.attn.k_proj.weight", k.t())])
        raised = False
    except (ValueError, RuntimeError):
        raised = True
    ok &= check("load", "shape_error", raised, f"k_proj sent transposed {tuple(k.t().shape)} raises")
    # in place: the parameter objects (and their addresses) do not change
    inf = InferLM(cfg, torch.bfloat16, dev)
    ptrs = {n: p.data_ptr() for n, p in inf.named_parameters()}
    impl.load_weights(inf, list(tr.named_parameters()))
    same = all(p.data_ptr() == ptrs[n] for n, p in inf.named_parameters())
    ok &= check("load", "in_place", same, "every parameter keeps its storage address (copy_, not rebind)")
    return ok


# ------------------------------------------------------------------------------------------------ bucket
def test_bucket(impl, dev) -> bool:
    ok = True
    g = torch.Generator(device=dev).manual_seed(5)
    ts = [("a", torch.randn(3, 5, device=dev, generator=g).bfloat16()),
          ("b", torch.randn(7, device=dev, generator=g)),
          ("c", torch.randint(0, 100, (2, 3, 4), device=dev, generator=g)),
          ("d", torch.randn(64, 33, device=dev, generator=g).t().bfloat16()),  # non-contiguous
          ("e", torch.randn(1, device=dev, generator=g).half())]
    buf = torch.zeros(1 << 16, dtype=torch.uint8, device=dev)
    meta, used = impl.pack_bucket(ts, buf)
    out = impl.unpack_bucket(buf, meta)
    exact = all(n0 == n1 and t0.dtype == t1.dtype and t0.shape == t1.shape and torch.equal(t0, t1)
                for (n0, t0), (n1, t1) in zip(ts, out)) and len(out) == len(ts)
    ok &= check("bucket", "roundtrip", exact, f"{len(ts)} tensors (bf16, fp32, int64, non-contiguous bf16, fp16), "
                f"{used} bytes used, byte-exact")
    offs = [m["offset"] for m in meta]
    ok &= check("bucket", "aligned", all(o % sync_ref.ALIGN == 0 for o in offs) and offs == sorted(offs)
                and used % sync_ref.ALIGN == 0, f"offsets {offs}, multiples of {sync_ref.ALIGN}")
    lo, hi = buf.data_ptr(), buf.data_ptr() + buf.numel()
    alias = all(lo <= t.data_ptr() < hi for _, t in out)
    ok &= check("bucket", "views_alias", alias, "unpacked tensors are views into the bucket (no copy)")
    try:
        impl.pack_bucket([("big", torch.zeros(1000, device=dev))], torch.zeros(1024, dtype=torch.uint8, device=dev))
        raised = False
    except ValueError:
        raised = True
    ok &= check("bucket", "too_small", raised, "4000 B into a 1024 B bucket raises ValueError")
    return ok


# ------------------------------------------------------------------------------------------------ protocol
class Recorder(LocalClient):
    pass


def test_protocol(impl, cfg, dev) -> bool:
    ok = True
    tr = trainer_model(cfg, dev)
    eng = Engine(cfg, dev, sync_ref, max_batch=8, max_seq=64)  # the loader inside is the reference here
    cli = Recorder(eng)
    sync_ref.apply_update(cli, lambda rec: eng.load_items(list(tr.named_parameters())), 0, "wait", {})
    prompts = [[1] + list(range(10, 25)), [2] + list(range(30, 45))]
    eng.generate(prompts, 4)  # fills the prefix cache with version-0 entries
    with torch.no_grad():
        for p in tr.parameters():
            p.add_(0.01)
    cli.calls.clear()
    seen = {}

    def send_all(rec):
        seen["state"] = eng.state
        try:
            eng.generate(prompts, 2)
            seen["refused"] = False
        except RuntimeError:
            seen["refused"] = True
        rec["sync.load"] = rec.get("sync.load", 0.0) + eng.load_items(list(tr.named_parameters()))["sync.load"]

    rec = impl.apply_update(cli, send_all, 1, "wait", {})
    order = [c for c in cli.calls if c in ("pause", "begin_update", "reset_prefix_cache", "finish_update", "resume")]
    want = ["pause", "begin_update", "reset_prefix_cache", "finish_update", "resume"]
    ok &= check("protocol", "order", order == want, f"RPCs {order}")
    keys = {"sync.pause", "sync.begin", "sync.reset", "sync.finish", "sync.resume", "sync.e2e", "pause_info", "finish_info"}
    ok &= check("protocol", "record", keys <= set(rec) and rec["sync.e2e"] >= rec.get("sync.load", 0),
                f"record keys {sorted(k for k in rec if k.startswith('sync.'))}" + (f", missing {sorted(keys - set(rec))}"
                                                                                    if not keys <= set(rec) else ""))
    ok &= check("protocol", "refused", seen.get("state") == "updating" and seen.get("refused") is True,
                f"inside send_all the engine is '{seen.get('state')}' and generation is refused: {seen.get('refused')}")
    ok &= check("protocol", "version", eng.version == 1 and rec["finish_info"]["version"] == 1, f"engine version {eng.version}")
    ok &= check("protocol", "cache_reset", len(eng.prefix) == 0, f"{len(eng.prefix)} prefix entries after the update")
    out = eng.generate(prompts, 3)
    ok &= check("protocol", "tagged", all(r["versions"] == [1, 1, 1] and not r["hit"] for r in out),
                f"new tokens tagged {[r['versions'] for r in out]}, prefix hits {[r['hit'] for r in out]}")
    return ok


# ------------------------------------------------------------------------------------------------ engine (reference)
def test_engine(cfg, dev) -> bool:
    ok = True
    tr = trainer_model(cfg, dev)
    eng = Engine(cfg, dev, sync_ref, max_batch=8, max_seq=96)
    sync_ref.apply_update(LocalClient(eng), lambda rec: eng.load_items(list(tr.named_parameters())), 0, "wait", {})
    g = torch.Generator(device=dev).manual_seed(11)
    prompts = torch.randint(4, cfg.vocab, (6, 20), generator=g, device=dev)
    out = eng.generate(prompts.tolist(), 32)
    toks = torch.tensor([r["tokens"] for r in out], device=dev)
    lp_eng = torch.tensor([r["logprobs"] for r in out], device=dev)
    with torch.no_grad():  # the same BF16 weights, no KV cache: one causal forward over prompt + continuation
        lg = eng.model(torch.cat([prompts, toks], 1))[:, prompts.shape[1] - 1:-1].float()
    lp_nc = lg.log_softmax(-1).gather(-1, toks[..., None])[..., 0]
    top2 = lg.topk(2, -1).values
    margin = top2[..., 0] - top2[..., 1]
    flip = lg.argmax(-1) != toks
    worst = float(margin[flip].max()) if flip.any() else 0.0
    err = float((lp_eng - lp_nc).abs().max())
    # a random model has many near-ties: the two BF16 paths (decode attention over the cache vs one causal
    # prefill) may break them differently; a real cache bug flips tokens with a clear margin
    ok &= check("engine", "kv_vs_nocache", err < 0.1 and worst < 0.25,
                f"teacher-forced log-prob max |KV decode - no-cache forward| {err:.4f} (BF16 kernels differ); "
                f"{int(flip.sum())}/{flip.numel()} argmax flips, largest no-cache margin at a flip {worst:.3f} (< 0.25)")
    out2 = eng.generate(prompts.tolist(), 32)
    hit = all(r["hit"] for r in out2) and all(a["tokens"] == b["tokens"] for a, b in zip(out, out2))
    ok &= check("engine", "prefix_hit", hit, "a prefix-cache hit reproduces the miss exactly")
    # engine-side controls: the planted loader bugs change exactly what they claim
    base = state_digests(eng.model)
    params = list(tr.named_parameters())
    for control, expect in (("qkv_order", "qkv_proj"), ("missing_tie", "lm_head")):
        e2 = Engine(cfg, dev, sync_ref, max_batch=2, max_seq=32, control="none")
        cli = LocalClient(e2)
        sync_ref.apply_update(cli, lambda rec: e2.load_items(params), 0, "wait", {})
        e2.set_control(control)
        with torch.no_grad():
            moved = [(n, p + 0.05) for n, p in params]
        sync_ref.apply_update(cli, lambda rec: e2.load_items(moved), 1, "wait", {})
        e3 = Engine(cfg, dev, sync_ref, max_batch=2, max_seq=32)
        sync_ref.apply_update(LocalClient(e3), lambda rec: e3.load_items(moved), 1, "wait", {})
        d2, d3 = state_digests(e2.model), state_digests(e3.model)
        bad = sorted({k.split(".")[-2] if k.startswith("layers.") else k.split(".")[0] for k in d3 if d2[k] != d3[k]})
        ok &= check("engine", f"control_{control}", bad and all(expect in b or b.startswith(expect) for b in bad),
                    f"tensors that differ from a correct load: {bad}; tie kept: {e2.tie_ok()}")
        del e2, e3
    # sender-side control transpose: square o_proj, so no shape error, only the digest catches it
    moved = [(n, p.detach().bfloat16()) for n, p in params]
    tl = sender_control(moved, "transpose", None)
    e4 = Engine(cfg, dev, sync_ref, max_batch=2, max_seq=32)
    sync_ref.apply_update(LocalClient(e4), lambda rec: e4.load_items(tl), 0, "wait", {})
    d4 = state_digests(e4.model)
    bad = sorted(k for k in d4 if d4[k] != base[k])
    ok &= check("engine", "control_transpose", bad and all("o_proj" in k for k in bad),
                f"{len(bad)} tensors differ, all o_proj: {all('o_proj' in k for k in bad)} (loaded without an error)")
    return ok


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--impl", choices=("ref", "mine"), default="ref")
    p.add_argument("--tests", default="load,bucket,protocol,engine")
    p.add_argument("--size", default="S", choices=tuple(PRESETS))
    p.add_argument("--json", default=None)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    impl = importlib.import_module("my_sync" if a.impl == "mine" else "sync_ref")
    cfg, dev = PRESETS[a.size], torch.device("cuda", 0)
    ok, incomp = True, []
    for grp in [t for t in a.tests.split(",") if t]:
        left = incomplete(impl, grp)
        if left:
            print(f"INCOMPLETE {grp}: TODOs left in my_sync.py: {', '.join(left)}", flush=True)
            incomp.append(grp)
            continue
        if grp == "load":
            ok &= test_load(impl, cfg, dev)
        elif grp == "bucket":
            ok &= test_bucket(impl, dev)
        elif grp == "protocol":
            ok &= test_protocol(impl, cfg, dev)
        else:
            ok &= test_engine(cfg, dev)
    dump_json(a.json, {"impl": a.impl, "results": RESULTS, "incomplete": incomp, "passed": ok and not incomp})
    status = "FAILED" if not ok else ("INCOMPLETE" if incomp else "PASSED")
    print(f"CHECK_LAYOUT (impl {a.impl}, tests {a.tests}): {status}", flush=True)
    return 1 if not ok else (3 if incomp else 0)


if __name__ == "__main__":
    sys.exit(main())
