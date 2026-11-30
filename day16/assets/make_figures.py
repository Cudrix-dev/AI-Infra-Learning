"""Generate day16/assets/d16_weight_sync_system.svg (who holds what and how the bytes move, GUIDE Block 1).
Usage: python day16/assets/make_figures.py [out_dir]       (run on the server, like every other Day 16 script)
Same drawing helpers and palette as day15/assets/make_figures.py.

Facts drawn here (torch 2.14.1, this repo's experiments/day16_weight_sync):
  - FSDP2 fully_shard: every parameter is a DTensor with placement Shard(0) on the 2-rank mesh; rank r holds rows
    [r * ceil(R/2), min(R, (r + 1) * ceil(R/2))). full_tensor() is an all-gather on the default NCCL group.
  - stream_gather walks named_parameters() (the tied embedding once), casts to BF16 on rank 0, fills a 256 MiB bucket.
  - The engine is a separate process spawned by trainer rank 0 (torch.multiprocessing spawn) on cuda:1 (cuda:0 for
    ipc_same). It is not a trainer rank. Commands, bucket metadata and acks travel over a Pipe.
  - The three transports: a 2-rank NCCL weight-update group {trainer rank 0, engine}; a CUDA IPC handle of the
    trainer's GPU bucket, opened once by the engine; a shared-memory host bucket (optionally page-locked).
"""
import html
import re
import sys
from pathlib import Path

FONT = "Segoe UI, -apple-system, Helvetica, Arial, sans-serif"
MONO = "Consolas, Menlo, 'DejaVu Sans Mono', monospace"
INK, GREY, MUTED = "#1f2937", "#6b7280", "#94a3b8"
C = {
    "drv": ("#e8f0fe", "#3b6fd4"),
    "act": ("#e3f5e9", "#2f9e5b"),    # the engine process
    "lrn": ("#f1eafd", "#7048c8"),    # trainer ranks
    "ray": ("#fff1dc", "#e3891b"),    # protocol steps
    "obj": ("#ddf4f5", "#0b7f86"),    # buffers / host memory
    "note": ("#f8fafc", "#cbd5e1"),
    "white": ("#ffffff", "#cbd5e1"),
}
CALL, DATA, NCCL = "#3b6fd4", "#0b7f86", "#7048c8"


def rich(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"_\{([^}]*)\}", r'<tspan baseline-shift="sub" font-size="75%">\1</tspan>', s)
    return s


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.p = w, h, []
        self.p.append(f'<rect width="{w}" height="{h}" rx="16" fill="#ffffff"/>')

    def text(self, x, y, s, size=12.5, fill=INK, anchor="start", weight="normal", mono=False, italic=False):
        fam = MONO if mono else FONT
        st = ' font-style="italic"' if italic else ""
        self.p.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" fill="{fill}" '
                      f'text-anchor="{anchor}" font-weight="{weight}" xml:space="preserve"{st}>{rich(s)}</text>')

    def rect(self, x, y, w, h, kind="note", rx=8, dash=False, sw=1.5):
        f, s = C[kind]
        d = ' stroke-dasharray="5 4"' if dash else ""
        self.p.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{f}" '
                      f'stroke="{s}" stroke-width="{sw}"{d}/>')

    def block(self, x, y, lines, gap=17):
        for i, (t, kw) in enumerate(lines):
            if t:
                self.text(x, y + i * gap, t, **kw)

    def path(self, d, color=GREY, sw=1.7, dash=False, head=True, both=False):
        mid = "ah" + color.strip("#")
        da = ' stroke-dasharray="6 4"' if dash else ""
        m = f' marker-end="url(#{mid})"' if head else ""
        if both:
            m += f' marker-start="url(#{mid})"'
        self.p.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{da}{m}/>')

    def badge(self, x, y, n, color=CALL):
        self.p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="#ffffff" stroke="{color}" stroke-width="1.6"/>')
        self.text(x, y + 4.3, str(n), size=11.5, fill=color, anchor="middle", weight="700")

    def save(self, path):
        colors = {GREY, INK, MUTED, CALL, DATA, NCCL} | {v[1] for v in C.values()}
        defs = "".join(
            f'<marker id="ah{c.strip("#")}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>' for c in sorted(colors))
        body = "\n".join(self.p)
        Path(path).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
            f'height="{self.h}"><defs>{defs}</defs>\n{body}\n</svg>\n', encoding="utf-8", newline="\n")


def T(t, size=12.5, weight="normal", fill=INK, italic=False):
    return (t, dict(size=size, weight=weight, fill=fill, italic=italic))


def B(t, size=14, fill=INK):
    return T(t, size=size, weight="700", fill=fill)


def M(t, size=11.8, fill=INK):
    return (t, dict(size=size, mono=True, fill=fill))


def G(t, size=11.5):
    return T(t, size=size, fill=GREY)


def system(out: Path) -> None:
    W, H = 1280, 1000
    s = Svg(W, H)
    s.text(30, 36, "Day 16: one weight sync from a 2-GPU FSDP2 trainer into a separate inference engine", size=19,
           weight="700")
    s.text(30, 58, "Colocated placement (default): the engine shares cuda:1 with trainer rank 1. Purple: NCCL. "
           "Teal: data through a buffer. Grey dashed: CPU-side control. ① ② ③ = the three transports.",
           size=12.5, fill=GREY)

    # ---------------------------------------------------------------- the two GPUs
    g0x, g1x, gy, gw, gh = 30, 690, 80, 560, 470
    for x, name in ((g0x, "cuda:0 · A100-SXM4-40GB"), (g1x, "cuda:1 · A100-SXM4-40GB")):
        s.rect(x, gy, gw, gh, "white", rx=12, sw=1.2)
        s.text(x + 14, gy + 20, name, size=12, fill=GREY, weight="700")
    ix0, ix1, iw = g0x + 16, g1x + 16, gw - 32

    # trainer rank 0
    s.rect(ix0, 112, iw, 270, "lrn")
    s.block(ix0 + 14, 136, [
        B("Trainer rank 0 (torchrun), FSDP2: the sender"),
        G("p = DTensor, placement Shard(0): local rows [0, ⌈R/2⌉) in FP32, + grads + AdamW m, v"),
        M("stream_gather(model, 256 MiB, bf16):"),
        M("  for name, p in model.named_parameters():"),
        M("      full = p.full_tensor()     # all-gather, both ranks"),
        M("      t = full.to(torch.bfloat16)  # rank 0 keeps it"),
        M("      ... a full bucket: yield it"),
        M("Sender.send_bucket(bucket):"),
        M("  pack_bucket -> GPU bucket; synchronize; transport"),
        M("apply_update(engine, send_all, v)   # drives the RPCs"),
        G("named_parameters() lists the tied embedding once; state_dict() twice."),
    ], gap=21)
    # the GPU bucket
    s.rect(ix0, 396, iw, 60, "obj", rx=7)
    s.text(ix0 + 14, 418, "GPU bucket: 256 MiB uint8; tensors at 256 B-aligned offsets + a meta list", size=12.5,
           weight="700")
    s.text(ix0 + 14, 438, "[{name, dtype, shape, offset, nbytes}, ...]: reused only after the engine's ack",
           size=11.5, fill=GREY)
    # ipc_same placement
    s.rect(ix0 + 300, 470, iw - 300, 66, "act", dash=True)
    s.block(ix0 + 312, 492, [T("ipc_same: the engine on cuda:0", size=12, weight="700"),
                             G("IPC read = a device-local copy")], gap=20)

    # trainer rank 1
    s.rect(ix1, 112, iw, 120, "lrn")
    s.block(ix1 + 14, 136, [
        B("Trainer rank 1: rows [⌈R/2⌉, R) of every parameter"),
        M("joins every full_tensor() all-gather; drops the result"),
        M("then parks in a gloo barrier (CPU) per bucket"),
        G("--lockstep none: it waits inside the next NCCL collective instead,"),
        G("a kernel spinning on the GPU it shares with the engine"),
    ], gap=19)
    # engine
    s.rect(ix1, 246, iw, 294, "act")
    s.block(ix1 + 14, 270, [
        B("Engine process: spawned by rank 0, not a trainer rank"),
        M("InferLM in BF16:"),
        M("  layers.i.qkv_proj.weight      rows [ q | k | v ]"),
        M("  layers.i.gate_up_proj.weight  rows [ gate | up ]"),
        M("  lm_head.weight IS embed.weight (tied)"),
        M("KV cache [L, B, KV, S, hd]; prefix cache"),
        M("  {prompt: K/V, last logits, version}"),
        M("receive -> unpack_bucket (views) -> load_weights"),
        M("  copy_ into fused row slices; never rebind"),
        M("every emitted token tagged with the version"),
        G("vLLM: weight_loader per shard id, reset_prefix_cache, pause_generation"),
    ], gap=24)

    # ---------------------------------------------------------------- arrows between the GPUs
    L, R_ = ix0 + iw, ix1
    cx = (L + R_) / 2

    def link(y, label1, label2, color, dash=False, both=False):
        s.path(f"M{L + 2},{y} L{R_ - 2},{y}", color=color, dash=dash, both=both)
        s.text(cx, y - 19, label1, size=11, fill=color, anchor="middle", weight="700")
        s.text(cx, y - 6, label2, size=10.5, fill=color, anchor="middle")

    link(175, "FSDP all-gather", "default NCCL group", NCCL, both=True)
    link(222, "gloo barrier", "lockstep (CPU)", GREY, dash=True, both=True)
    link(310, "RPC pipe", "commands, meta, acks", GREY, dash=True, both=True)
    link(412, "① NCCL broadcast", "weight-update group", NCCL)
    link(450, "② CUDA IPC", "engine reads (peer)", DATA, dash=True)

    # ---------------------------------------------------------------- host
    hy = 600
    s.rect(30, hy, 1220, 104, "obj")
    s.block(46, hy + 26, [
        B("Host: 503 GB RAM, /dev/shm 62 GB, cgroup cpu.max 30.72 CPUs", size=13.5),
        T("③ shared host bucket: torch.empty(n).share_memory_(): one set of pages, mapped by both processes "
          "(the engine receives it as a file descriptor)"),
        T("shm_pageable: each copy bounces through the driver's staging buffer.  shm_pinned: both processes "
          "cudaHostRegister the pages, so the copies are DMA."),
        G("Day 15's sync went this way too (Ray's object store in /dev/shm), for a 36 KB policy."),
    ], gap=20)
    s.path(f"M{150},{456} L{150},{hy - 2}", color=DATA, dash=True)
    s.text(160, 575, "③ D2H (trainer rank 0)", size=11.5, fill=DATA, italic=True)
    s.path(f"M{1000},{hy} L{1000},{542}", color=DATA, dash=True)
    s.text(1010, 575, "③ H2D (engine)", size=11.5, fill=DATA, italic=True)

    # ---------------------------------------------------------------- the update protocol
    ty = 740
    s.text(30, ty, "One update = apply_update(engine, send_all, v), driven by trainer rank 0; every step is a timed "
           "phase (sync.*)", size=14, weight="700")
    steps = [("pause(mode)", ["wait: drain;", "abort; keep"]), ("begin_update(v)", ["loads allowed,", "generation refused"]),
             ("per bucket: gather → cast → pack → transfer → load", ["sync.gather · .cast · .pack · .d2h/.h2d or .nccl · .load",
                                                                  "trainer rank 1 joins each gather, then the barrier"]),
             ("reset_prefix_cache()", ["drop K/V + logits", "computed by v-1"]),
             ("finish_update(v)", ["version = v:", "now visible"]), ("resume()", ["kept requests", "continue on v"])]
    widths = [140, 150, 430, 170, 150, 120]
    x = 30
    by, bh = ty + 18, 44
    for i, ((name, notes), w) in enumerate(zip(steps, widths)):
        s.rect(x, by, w, bh, "ray", rx=7)
        s.text(x + w / 2, by + 27, name, size=12.2, anchor="middle", weight="700", mono=i != 2)
        s.text(x + w / 2, by + bh + 20, notes[0], size=11, anchor="middle", fill=GREY)
        s.text(x + w / 2, by + bh + 35, notes[1], size=11, anchor="middle", fill=GREY)
        if i:
            s.path(f"M{x - 11},{by + bh / 2} L{x - 1},{by + bh / 2}", color=GREY, sw=1.4)
        x += w + 12
    s.text(30, 885, "sync.e2e = pause → resume. A request admitted after resume sees only v; with 'keep', a request in "
           "flight continues on v with K/V computed by v-1 (mixed versions).", size=12, fill=GREY)
    s.text(30, 930, "Split placement (timing_L_split): one trainer rank alone on cuda:0, the engine alone on cuda:1, "
           "no barrier needed. The memory budget of both", size=12, fill=GREY)
    s.text(30, 948, "placements is measured in Exp 5 (torch allocator per process + nvidia-smi per PID, which also "
           "counts each CUDA context).", size=12, fill=GREY)
    s.save(out / "d16_weight_sync_system.svg")


if __name__ == "__main__":
    o = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
    o.mkdir(parents=True, exist_ok=True)
    system(o)
    print("wrote", o / "d16_weight_sync_system.svg")
    print("FIGURES: done")
