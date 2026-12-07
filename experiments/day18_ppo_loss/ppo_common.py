"""Day 18 - shared, non-exercise pieces: the implementation switch, a tiny causal LM on CPU, synthetic rollouts, check
bookkeeping. Read the docstrings first (GUIDE Block 2, Stage 0); nothing here is a TODO.

* load_impl("ref" | "mine" | "<control>"): a namespace with the eight TODO functions. "mine" raises IncompleteError
  while my_ppo.py still has a NotImplementedError; a control name returns the reference with ONE function replaced by
  a planted bug (ppo_controls.py).
* tiny_model(): a 2-layer Qwen2 from transformers with a 64-token vocabulary, random weights, float64, SDPA
  attention, dropout 0. Same code path as Qwen2.5 (RoPE positions from position_ids, a 4-D causal + padding mask), but
  small enough that float64 on a CPU runs in milliseconds and padding differences show up as ~1e-15, not ~1e-6.
* make_samples(): prompts and responses of uneven length with every case of GUIDE §1: an EOS-terminated response, a
  truncated one, a multi-turn response with tool-output tokens that are not trained, an empty-ish short one.
* Checker: CHECK lines, a JSON record, the exit code convention (0 passed, 1 failed, 3 incomplete).
"""

from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

FUNCS = ("build_batch", "response_logprobs", "agg_loss", "ppo_policy_loss", "kl_estimate", "rollout_correction",
         "grpo_advantage", "minibatch_gradient")
PAD, EOS, BOS = 0, 2, 1
VOCAB = 64
TOOL_TOKENS = (60, 61, 62, 63)


class IncompleteError(RuntimeError):
    """my_ppo.py still raises NotImplementedError somewhere."""


def load_impl(name: str = "ref") -> SimpleNamespace:
    ref = importlib.import_module("ppo_ref")
    if name == "ref":
        return SimpleNamespace(name="ref", **{f: getattr(ref, f) for f in FUNCS})
    if name == "mine":
        mine = importlib.import_module("my_ppo")
        return SimpleNamespace(name="mine", **{f: getattr(mine, f) for f in FUNCS})
    controls = importlib.import_module("ppo_controls")
    return controls.make(name)


def call_or_incomplete(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except NotImplementedError as e:
        raise IncompleteError(str(e) or fn.__name__) from e


# ---------------------------------------------------------------------------------------------- tiny model
def tiny_model(seed: int = 0, dtype=torch.float64, vocab: int = VOCAB):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      tie_word_embeddings=True, attention_dropout=0.0, rms_norm_eps=1e-6, pad_token_id=PAD,
                      bos_token_id=BOS, eos_token_id=EOS)
    # eager attention in transformers 5.20 gives NaN on fully masked (left-pad) query rows, and the NaN leaks into
    # real tokens through 0 x NaN in the next layer (GUIDE Appendix B). SDPA handles those rows.
    cfg._attn_implementation = "sdpa"
    model = Qwen2ForCausalLM(cfg).to(dtype)
    # a less uniform model than the default init: make some logits large so the ratios and clips are not all ~1
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(4.0 if p.dim() > 1 else 1.0)
    model.train()
    return model


def model_logits(model, batch: dict) -> torch.Tensor:
    return model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                 position_ids=batch["position_ids"], use_cache=False).logits


def make_forward(model, batch: dict, impl, temperature: float = 1.0):
    """forward_logp(rows) for minibatch_gradient: the model on those rows, then impl.response_logprobs."""
    def forward_logp(rows):
        sub = {k: (v[rows] if torch.is_tensor(v) else v) for k, v in batch.items()}
        return impl.response_logprobs(model_logits(model, sub), sub["input_ids"], sub["prompt_len"], temperature)
    return forward_logp


# ---------------------------------------------------------------------------------------------- samples
def make_samples(n: int = 12, seed: int = 0, max_prompt: int = 9, max_response: int = 14) -> list[dict]:
    """Uneven synthetic rollouts covering every masking case (GUIDE §1):
    i % 4 == 0  finished: random tokens then EOS                        finish 'stop'
    i % 4 == 1  truncated at max_response, no EOS                       finish 'length'
    i % 4 == 2  multi-turn: model tokens, a tool output (not trained), model tokens, EOS
    i % 4 == 3  short: 1-3 tokens then EOS
    Group ids: consecutive blocks of 4 share a prompt (as n = 4 samples of one prompt would)."""
    g = torch.Generator().manual_seed(seed)

    def toks(k):
        return torch.randint(3, 56, (k,), generator=g).tolist()

    samples, prompt = [], None
    for i in range(n):
        if i % 4 == 0:
            prompt = [BOS] + toks(int(torch.randint(2, max_prompt, (1,), generator=g)))
        kind = i % 4
        if kind == 0:
            r = toks(int(torch.randint(3, max_response - 1, (1,), generator=g))) + [EOS]
            s = {"response": r, "finish": "stop"}
        elif kind == 1:
            s = {"response": toks(max_response), "finish": "length"}
        elif kind == 2:
            a, t, b = toks(3), list(TOOL_TOKENS[:3]), toks(2) + [EOS]
            s = {"response": a + t + b, "train": [1] * 3 + [0] * 3 + [1] * 3, "finish": "stop"}
        else:
            s = {"response": toks(int(torch.randint(1, 4, (1,), generator=g))) + [EOS], "finish": "stop"}
        s["prompt"] = list(prompt)
        s["group"] = i // 4
        samples.append(s)
    return samples


# ---------------------------------------------------------------------------------------------- checks
class Checker:
    def __init__(self, title: str):
        self.title, self.results, self.t0 = title, [], time.time()

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        ok = bool(ok)
        self.results.append({"check": name, "ok": ok, "detail": detail})
        print(f"CHECK {name:34s} {'ok  ' if ok else 'FAIL'} {detail}", flush=True)
        return ok

    def run(self, name: str, fn) -> bool:
        """Run one check function that returns (ok, detail); an exception is a FAIL with its message."""
        try:
            ok, detail = fn()
        except IncompleteError:
            raise
        except Exception as e:  # noqa: BLE001 - a crash inside a check is a failed check, not a harness error
            ok, detail = False, f"raised {type(e).__name__}: {str(e)[:160]}"
        return self.check(name, ok, detail)

    @property
    def failed(self) -> list[str]:
        return [r["check"] for r in self.results if not r["ok"]]

    def dump(self, path: str | None, extra: dict | None = None):
        if path:
            Path(path).write_text(json.dumps({"title": self.title, "results": self.results, **(extra or {})},
                                             indent=1))


def fmt(x: float) -> str:
    return f"{x:.3e}" if (x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e4)) else f"{x:.4f}"
