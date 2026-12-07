"""
Algorithm 3: Uniform asymmetric quantization (exact scale + zero point)

Re-quantizes the INT16 cache to INT8 or INT4 with a range fitted to each group's min and max,
stored as a scale and an integer zero point. Also holds the per-token-key grouping ablation.

Configs: k8v8_asym_exact, k4v4_asym_exact, k4v4_asym_exact_tokK

Design choices:
- Asymmetric [min, max] range: no wasted levels when a key channel has a constant offset
- Zero point stored as max(8, b) bits per group: small metadata cost
- Keys per-channel, 32-token groups: isolates outlier key channels (KIVI)
- k4v4_asym_exact_tokK quantizes keys per token instead: shows why per-channel keys matter

Changes vs standard KV cache:
- Values compressed on write
- Keys held in a buffer until a 32-token group is full, then compressed in place
- tokK only: keys compressed on write per token (no buffer)
"""

import argparse
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODEL = "Qwen/Qwen2.5-0.5B"
GK = 32
GV = 32
INT16_BITS = 2080

DEFAULT = "k4v4_asym_exact"
# name: (key bits, value bits, symmetric, pow2 scale, per-token keys)
CONFIGS = {
    "k8v8_asym_exact": (8, 8, False, False, False),
    "k4v4_asym_exact": (4, 4, False, False, False),
    "k4v4_asym_exact_tokK": (4, 4, False, False, True),
}


def qdq_last(xs, b, sym, p2):
    # xs [..., g]: each row along the last dim is one group that shares one scale
    if sym:
        m = 2 ** (b - 1) - 1
        s = xs.abs().amax(-1, keepdim=True) / m
    else:
        m = 2 ** b - 1
        mn = xs.amin(-1, keepdim=True)
        s = (xs.amax(-1, keepdim=True) - mn) / m
    s = s.clamp(min=1e-8)
    if p2:
        # KV CHANGE: scale rounded UP to a power of 2, so x / s and q * s become bit shifts
        s = torch.exp2(torch.ceil(torch.log2(s)))
    if sym:
        q = torch.round(xs / s).clamp(-m, m)
        return q * s
    # KV CHANGE: asymmetric, integer zero point z stored with the scale
    z = torch.round(-mn / s)
    q = (torch.round(xs / s) + z).clamp(0, m)
    return (q - z) * s


def qdq(x, b, dim, g, sym, p2):
    # quantize then dequantize x with b bits; g consecutive entries along `dim` share a scale
    if b is None:
        return x
    n = x.shape[dim]
    xt = x.movedim(dim, -1)
    full = n // g * g
    parts = []
    if full > 0:
        a = xt[..., :full]
        sh = a.shape
        parts.append(qdq_last(a.reshape(*sh[:-1], full // g, g), b, sym, p2).reshape(sh))
    if full < n:
        parts.append(qdq_last(xt[..., full:], b, sym, p2))
    y = parts[0] if len(parts) == 1 else torch.cat(parts, -1)
    return y.movedim(-1, dim).contiguous()


def field_bits(b, sym, p2):
    return (8 if p2 else 16) + (0 if sym else max(8, b))


def bits_per_token(kb, vb, kr, vr, sym, p2, ktok):
    # bits per token, per layer, per KV head (K + V, data + scale/zero metadata)
    if kb is None:
        kb, vb, sym, p2 = 16, 16, True, True
    fk = field_bits(kb, sym, p2)
    fv = field_bits(vb, sym, p2)
    if ktok:
        kbits = kr * kb + math.ceil(kr / GV) * fk
    else:
        kbits = kr * kb + kr * fk / GK
    vbits = vr * vb + math.ceil(vr / min(GV, vr)) * fv
    return kbits + vbits


def mults(kb, kr, vr, p2, t=4096, nq=14, nkv=2, d=64):
    # multiplies per decode step per layer; shifts, adds and zero-point subtractions are free
    if kb is None:
        p2 = True
    tot = nq * t * kr + nq * t * vr
    if not p2:
        tot += t * nkv * (kr + vr) + nkv * (kr + vr)
    if kr < d:
        tot += nq * d * kr + nkv * d * kr
    if vr < d:
        tot += nq * vr * d + nkv * d * vr
    return tot


def compute_rel(kb, kr, vr, p2):
    return mults(kb, kr, vr, p2) / mults(16, 64, 64, True)


PROMPT = ("The history of the printing press begins in the fifteenth century, when Johannes Gutenberg "
          "combined movable metal type, oil-based ink and a wooden screw press. Before that, books were "
          "copied by hand, which made them rare and expensive. The new machine could produce hundreds of "
          "identical pages a day, and within fifty years printing shops had spread to more than two hundred "
          "cities across Europe. One of the most important consequences of this invention was that")


def demo(name, make):
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(MODEL)
    cache = make(name, dev)
    ids = tok(PROMPT, return_tensors="pt").input_ids.to(dev)
    gen = []
    with torch.no_grad():
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        while len(gen) < 40:
            gen.append(int(nxt))
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    print("config:", name)
    print("generated:", tok.decode(gen))
    return cache


class QCache(DynamicCache):
    def __init__(self, name):
        super().__init__()
        self.kb, self.vb, self.sym, self.p2, self.ktok = CONFIGS[name]
        self.done = {}

    def update(self, k, v, li, *args, **kwargs):
        if self.kb is None:
            return super().update(k, v, li, *args, **kwargs)
        # KV CHANGE: values compressed on write, per token, 32-channel groups
        v = qdq(v, self.vb, 3, GV, self.sym, self.p2)
        if self.ktok:
            # KV CHANGE: ablation, keys also compressed on write per token (no buffer needed)
            k = qdq(k, self.kb, 3, GV, self.sym, self.p2)
            return super().update(k, v, li, *args, **kwargs)
        ks, vs = super().update(k, v, li, *args, **kwargs)
        n = self.done.get(li, 0)
        # KV CHANGE: keys wait at INT16 in a buffer until a full 32-token group exists
        m = (ks.shape[2] - n) // GK * GK
        if m > 0:
            # KV CHANGE: full groups compressed in place, per channel (one scale per channel per 32 tokens)
            ks[:, :, n:n + m] = qdq(ks[:, :, n:n + m], self.kb, 2, GK, self.sym, self.p2)
            n += m
        self.done[li] = n
        return ks, vs


def make_cache(name, dev=None, pca=None):
    return QCache(name)


def report(name):
    kb, vb, sym, p2, ktok = CONFIGS[name]
    b = bits_per_token(kb, vb, 64, 64, sym, p2, ktok)
    print(f"bits/token/head: {b:g}  ratio vs int16: {INT16_BITS / b:.3f}  compute_rel: {compute_rel(kb, 64, 64, p2):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT, choices=list(CONFIGS))
    a = ap.parse_args()
    demo(a.config, make_cache)
    report(a.config)
