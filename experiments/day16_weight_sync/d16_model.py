"""Day 16 - the two model layouts (trainer and inference), the toy language, and greedy decoding.

Two modules compute the SAME function with DIFFERENT parameter layouts. That difference is what the weight sync must
bridge (GUIDE §2):

    TrainerLM (FSDP2, FP32 master weights)        InferLM (one process, BF16, KV cache)
    embed.weight                    [V, d]         embed.weight                  [V, d]
    blocks.{i}.attn_norm.weight     [d]            layers.{i}.attn_norm.weight   [d]
    blocks.{i}.attn.q_proj.weight   [H*hd, d]  ┐
    blocks.{i}.attn.k_proj.weight   [KV*hd, d] ├─► layers.{i}.qkv_proj.weight    [(H+2KV)*hd, d]   rows q | k | v
    blocks.{i}.attn.v_proj.weight   [KV*hd, d] ┘
    blocks.{i}.attn.o_proj.weight   [d, H*hd]      layers.{i}.o_proj.weight      [d, H*hd]
    blocks.{i}.mlp_norm.weight      [d]            layers.{i}.mlp_norm.weight    [d]
    blocks.{i}.mlp.gate_proj.weight [F, d]     ┐
    blocks.{i}.mlp.up_proj.weight   [F, d]     ┴─► layers.{i}.gate_up_proj.weight [2F, d]          rows gate | up
    blocks.{i}.mlp.down_proj.weight [d, F]         layers.{i}.down_proj.weight   [d, F]
    norm.weight                     [d]            norm.weight                   [d]
    lm_head.weight (TIED: the same tensor          lm_head.weight (TIED: the same Parameter object as embed.weight;
                    as embed.weight)                               nothing to load, but a loader that REBINDS
                                                                   embed.weight silently unties it)

Llama-style: RMSNorm, rotary position embeddings (non-persistent buffers: never synced, recomputed), grouped-query
attention (n_kv < n_heads, so k and v have the same shape and a k/v swap is shape-valid), SwiGLU MLP, tied embedding.

The toy language (GUIDE §6): a random Markov chain over the vocabulary with one transition table per MODE. Token
0..MODES-1 are mode tokens; a sequence is [mode, x_1, x_2, ...] with x_{t+1} ~ T_mode(x_t). The model must attend to
position 0 to know the mode, so attention and the KV cache matter. A random-init model's greedy output is degenerate
(one token repeated); a model pretrained on this chain follows each row's most likely successor, so greedy outputs are
long, prompt-dependent paths, and fine-tuning on a variant chain (some rows' argmax changed) changes them.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class ModelCfg:
    vocab: int
    d: int
    n_layers: int
    n_heads: int
    n_kv: int
    ffn: int
    max_seq: int = 512
    rope_theta: float = 10000.0
    eps: float = 1e-5
    tie: bool = True

    @property
    def hd(self) -> int:
        return self.d // self.n_heads

    def n_params(self) -> int:
        """Unique parameters (the tied head counted once)."""
        hd = self.hd
        per = 2 * self.d + self.d * (self.n_heads + 2 * self.n_kv) * hd + self.n_heads * hd * self.d + 3 * self.d * self.ffn
        return self.vocab * self.d + self.n_layers * per + self.d + (0 if self.tie else self.vocab * self.d)

    def kv_bytes_per_token(self, elem: int = 2) -> int:
        return 2 * self.n_layers * self.n_kv * self.hd * elem

    def to_dict(self) -> dict:
        return asdict(self)


# Three sizes that fit two A100-40GB next to the trainer (GUIDE "Read this first"). S carries the semantic checks
# (pretrained, greedy outputs mean something); M and L are timing sizes (bytes matter, values do not).
PRESETS = {
    "S": ModelCfg(vocab=2048, d=512, n_layers=8, n_heads=8, n_kv=2, ffn=1408),       # ~24 M params
    "M": ModelCfg(vocab=8192, d=1024, n_layers=16, n_heads=16, n_kv=4, ffn=2816),    # ~190 M
    "L": ModelCfg(vocab=32000, d=2048, n_layers=24, n_heads=16, n_kv=4, ffn=5632),   # ~1.15 B
}


# ------------------------------------------------------------------------------------------------ shared pieces
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Computed in FP32 whatever the input dtype, cast back at the end (as most inference engines do)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def rope_tables(cfg: ModelCfg, device) -> tuple[torch.Tensor, torch.Tensor]:
    half = cfg.hd // 2
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, half, device=device, dtype=torch.float64) / half))
    ang = torch.outer(torch.arange(cfg.max_seq, device=device, dtype=torch.float64), inv)
    return ang.cos().float(), ang.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, H, T, hd]; cos/sin [T, hd/2] for the T positions of x. Rotate-half form, in FP32."""
    half = x.shape[-1] // 2
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


# ------------------------------------------------------------------------------------------------ trainer layout
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return rms_norm(x, self.weight, self.eps)


class Attention(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg
        hd = cfg.hd
        self.q_proj = nn.Linear(cfg.d, cfg.n_heads * hd, bias=False)
        self.k_proj = nn.Linear(cfg.d, cfg.n_kv * hd, bias=False)
        self.v_proj = nn.Linear(cfg.d, cfg.n_kv * hd, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * hd, cfg.d, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        c = self.cfg
        q = self.q_proj(x).view(B, T, c.n_heads, c.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, c.n_kv, c.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, c.n_kv, c.hd).transpose(1, 2)
        q, k = apply_rope(q, cos[:T], sin[:T]), apply_rope(k, cos[:T], sin[:T])
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return self.o_proj(a.transpose(1, 2).reshape(B, T, c.n_heads * c.hd))


class MLP(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d, cfg.ffn, bias=False)
        self.up_proj = nn.Linear(cfg.d, cfg.ffn, bias=False)
        self.down_proj = nn.Linear(cfg.ffn, cfg.d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d, cfg.eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d, cfg.eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        return x + self.mlp(self.mlp_norm(x))


class TrainerLM(nn.Module):
    """The trainer's layout: separate q/k/v and gate/up, FP32 master weights, tied embedding.

    `model.state_dict()` lists the tied tensor TWICE (embed.weight and lm_head.weight, same object);
    `model.named_parameters()` lists it once. GUIDE P3."""

    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.d)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d, cfg.eps)
        self.lm_head = nn.Linear(cfg.d, cfg.vocab, bias=False)
        if cfg.tie:
            self.lm_head.weight = self.embed.weight
        cos, sin = rope_tables(cfg, self.embed.weight.device)
        self.register_buffer("rope_cos", cos, persistent=False)  # not in state_dict: never synced
        self.register_buffer("rope_sin", sin, persistent=False)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        std = 0.02
        for name, p in self.named_parameters():
            if name.endswith("norm.weight"):
                p.fill_(1.0)
            elif name.endswith(("o_proj.weight", "down_proj.weight")):
                p.normal_(0.0, std / math.sqrt(2 * self.cfg.n_layers))
            else:
                p.normal_(0.0, std)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        for b in self.blocks:
            x = b(x, self.rope_cos, self.rope_sin)
        return self.lm_head(self.norm(x))


# ------------------------------------------------------------------------------------------------ inference layout
class InferLayer(nn.Module):
    def __init__(self, cfg: ModelCfg, dtype, device):
        super().__init__()
        kw = dict(bias=False, dtype=dtype, device=device)
        hd = cfg.hd
        self.attn_norm = RMSNorm(cfg.d, cfg.eps).to(dtype=dtype, device=device)
        self.qkv_proj = nn.Linear(cfg.d, (cfg.n_heads + 2 * cfg.n_kv) * hd, **kw)  # rows: q | k | v
        self.o_proj = nn.Linear(cfg.n_heads * hd, cfg.d, **kw)
        self.mlp_norm = RMSNorm(cfg.d, cfg.eps).to(dtype=dtype, device=device)
        self.gate_up_proj = nn.Linear(cfg.d, 2 * cfg.ffn, **kw)  # rows: gate | up
        self.down_proj = nn.Linear(cfg.ffn, cfg.d, **kw)


class InferLM(nn.Module):
    """The inference layout: fused qkv and gate_up, one dtype (BF16 by default), tied head, no autograd.

    The KV cache lives in the Engine (engine.py), not here: forward takes the cache tensors and the slots to use."""

    def __init__(self, cfg: ModelCfg, dtype=torch.bfloat16, device="cpu"):
        super().__init__()
        self.cfg, self.dtype = cfg, dtype
        self.embed = nn.Embedding(cfg.vocab, cfg.d, dtype=dtype, device=device)
        self.layers = nn.ModuleList(InferLayer(cfg, dtype, device) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d, cfg.eps).to(dtype=dtype, device=device)
        if cfg.tie:
            self.lm_head = nn.Linear(cfg.d, cfg.vocab, bias=False, device="meta")
            self.lm_head.weight = self.embed.weight  # the SAME Parameter object: a copy_ into embed updates both
        else:
            self.lm_head = nn.Linear(cfg.d, cfg.vocab, bias=False, dtype=dtype, device=device)
        cos, sin = rope_tables(cfg, device)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        for p in self.parameters():
            p.requires_grad_(False)

    # one layer, any number of new positions (prefill: T = prompt length; decode: T = 1)
    def _layer(self, i, x, pos0: int, k_cache, v_cache, slots):
        c, L = self.cfg, self.layers[i]
        B, T, _ = x.shape
        h = rms_norm(x, L.attn_norm.weight, c.eps)
        qkv = F.linear(h, L.qkv_proj.weight)
        nq, nk = c.n_heads * c.hd, c.n_kv * c.hd
        q = qkv[..., :nq].view(B, T, c.n_heads, c.hd).transpose(1, 2)
        k = qkv[..., nq:nq + nk].view(B, T, c.n_kv, c.hd).transpose(1, 2)
        v = qkv[..., nq + nk:].view(B, T, c.n_kv, c.hd).transpose(1, 2)
        cos, sin = self.rope_cos[pos0:pos0 + T], self.rope_sin[pos0:pos0 + T]
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if k_cache is None:  # no cache: plain causal attention over these T positions (scoring, unit tests)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            k_cache[i, slots, :, pos0:pos0 + T] = k
            v_cache[i, slots, :, pos0:pos0 + T] = v
            if pos0 == 0:  # prefill: the new positions are the whole sequence
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            else:  # decode (T = 1): attend to every cached position 0 .. pos0
                kk, vv = k_cache[i, slots, :, :pos0 + T], v_cache[i, slots, :, :pos0 + T]
                a = F.scaled_dot_product_attention(q, kk, vv, enable_gqa=True)
        x = x + F.linear(a.transpose(1, 2).reshape(B, T, nq), L.o_proj.weight)
        h = rms_norm(x, L.mlp_norm.weight, c.eps)
        g, u = F.linear(h, L.gate_up_proj.weight).chunk(2, dim=-1)
        return x + F.linear(F.silu(g) * u, L.down_proj.weight)

    @torch.no_grad()
    def forward(self, tokens, pos0: int = 0, k_cache=None, v_cache=None, slots=None, last_only: bool = False):
        x = F.embedding(tokens, self.embed.weight)
        for i in range(self.cfg.n_layers):
            x = self._layer(i, x, pos0, k_cache, v_cache, slots)
        x = rms_norm(x, self.norm.weight, self.cfg.eps)
        if last_only:
            x = x[:, -1:]
        return F.linear(x, self.lm_head.weight)  # logits in the model dtype


# ------------------------------------------------------------------------------------------------ toy language
class MarkovLanguage:
    """A per-mode random Markov chain over tokens MODES..V-1 (GUIDE §6.1). Tables live on `device`."""

    def __init__(self, vocab: int, modes: int = 4, succ: int = 4, seed: int = 0, device="cpu"):
        g = torch.Generator().manual_seed(seed)
        self.vocab, self.modes, self.succ = vocab, modes, succ
        n = vocab - modes
        # successors: `succ` distinct random tokens per (mode, row): base + k * stride (mod n), stride < n / succ;
        # probabilities: a peaked, ordered softmax, so slot 0 is the most likely successor
        base = torch.randint(0, n, (modes, vocab, 1), generator=g)
        stride = torch.randint(1, n // succ, (modes, vocab, 1), generator=g)
        idx = (base + stride * torch.arange(succ)) % n + modes
        logits = torch.tensor([2.2, 1.0, 0.3, 0.0][:succ]) + 0.3 * torch.randn(modes, vocab, succ, generator=g)
        self.next_tok = idx.to(device)                       # [modes, V, succ]
        self.prob = torch.softmax(logits, -1).to(device)     # [modes, V, succ]
        self.device = device

    def variant(self, frac: float, seed: int) -> "MarkovLanguage":
        """Same chain, but in a fraction `frac` of the (mode, row) pairs the most likely successor is swapped with
        another: a 'policy change' that moves greedy paths. Used for the v0 -> v1 fine-tuning."""
        g = torch.Generator().manual_seed(seed)
        new = object.__new__(MarkovLanguage)
        new.vocab, new.modes, new.succ, new.device = self.vocab, self.modes, self.succ, self.device
        new.next_tok = self.next_tok.clone()
        prob = self.prob.clone().cpu()
        change = torch.rand(self.modes, self.vocab, generator=g) < frac
        other = torch.randint(1, self.succ, (self.modes, self.vocab), generator=g)
        top = prob[..., 0].clone()
        alt = prob.gather(-1, other[..., None])[..., 0]
        prob[..., 0] = torch.where(change, alt, top)
        prob.scatter_(-1, other[..., None], torch.where(change, top, alt)[..., None])
        new.prob = prob.to(self.device)
        return new

    def sample(self, batch: int, length: int, gen: torch.Generator) -> torch.Tensor:
        """[batch, length] sequences: position 0 = mode token, then the chain from a uniform start token."""
        dev = self.device
        mode = torch.randint(0, self.modes, (batch,), generator=gen, device=dev)
        cur = torch.randint(self.modes, self.vocab, (batch,), generator=gen, device=dev)
        out = torch.empty(batch, length, dtype=torch.long, device=dev)
        out[:, 0], out[:, 1] = mode, cur
        cum = self.prob.cumsum(-1)
        for t in range(2, length):
            u = torch.rand(batch, 1, generator=gen, device=dev)
            k = torch.searchsorted(cum[mode, cur], u).clamp_(max=self.succ - 1)[:, 0]
            cur = self.next_tok[mode, cur, k]
            out[:, t] = cur
        return out

    def argmax_next(self, tokens: torch.Tensor) -> torch.Tensor:
        """The table's most likely next token for every position t >= 1 of [B, T] sequences."""
        mode = tokens[:, :1].expand_as(tokens)
        k = self.prob[mode, tokens].argmax(-1)
        return self.next_tok[mode, tokens].gather(-1, k[..., None])[..., 0]


def lm_loss(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Next-token loss from position 1 on (position 0 is the mode token, and the start token after it is uniform)."""
    return F.cross_entropy(logits[:, 1:-1].float().reshape(-1, logits.shape[-1]), tokens[:, 2:].reshape(-1))


# ------------------------------------------------------------------------------------------------ trainer-side decoding
@torch.no_grad()
def trainer_greedy(model, prompts: torch.Tensor, max_new: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy continuation with the TRAINER's model: a full forward per new token, no KV cache.

    Run on EVERY trainer rank (an FSDP forward is collective). Returns (tokens [B, max_new], margin [B, max_new]):
    margin = top-1 minus top-2 logit at each step, in the model's compute dtype (FP32 here). A small margin is a
    near-tie that a BF16 engine may legitimately break the other way (GUIDE §6.3)."""
    seq = prompts
    toks, margins = [], []
    for _ in range(max_new):
        logits = model(seq)[:, -1].float()
        top2 = logits.topk(2, dim=-1).values
        nxt = logits.argmax(-1)
        toks.append(nxt)
        margins.append(top2[:, 0] - top2[:, 1])
        seq = torch.cat([seq, nxt[:, None]], dim=1)
    return torch.stack(toks, 1), torch.stack(margins, 1)


@torch.no_grad()
def trainer_logprobs(model, prompts: torch.Tensor, cont: torch.Tensor):
    """Teacher-forced log-probs (FP32 log_softmax) of `cont` [B, G] after `prompts` [B, P] under the trainer model,
    plus the argmax and the top-1 minus top-2 margin at each of those positions. Collective under FSDP: call on
    every rank with the same inputs."""
    seq = torch.cat([prompts, cont], dim=1)
    logits = model(seq)[:, prompts.shape[1] - 1:-1].float()
    lp = logits.log_softmax(-1)
    top2 = logits.topk(2, dim=-1).values
    return lp.gather(-1, cont[..., None])[..., 0], logits.argmax(-1), top2[..., 0] - top2[..., 1]
