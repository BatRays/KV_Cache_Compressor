"""
Algorithm 7: Head-dimension reduction + quantization

Projects keys and values to r = 48 or 32 PCA coefficients, then quantizes those coefficients to
INT8 or INT4 (asymmetric, exact or power-of-2 scale) with the same grouping rules.

Configs: r48_k8v8_asym_exact, r48_k8v8_asym_pow2, r48_k4v4_asym_exact, r48_k4v4_asym_pow2,
         r32_k8v8_asym_exact, r32_k8v8_asym_pow2, r32_k4v4_asym_exact, r32_k4v4_asym_pow2

Design choices:
- Project first, then quantize: x_hat = qdq(x P) P^T
- r32_k8v8_asym_pow2 uses 544 bits like k4v4_sym_pow2: fewer numbers vs fewer bits at equal memory
- Coefficient channels quantized per channel (K, 32 tokens) and per token (V, min(32, r) channels)
- Query-side projection in hardware: attention runs in r dims and saves compute

Changes vs standard KV cache:
- Stores r quantized coefficients instead of 64 INT16 numbers
- Values projected + quantized on write
- Keys buffered, then projected + quantized per 32-token group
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

DEFAULT = "r48_k8v8_asym_pow2"
# name: (key bits, value bits, key dims, value dims, symmetric, pow2 scale)
CONFIGS = {
    "r48_k8v8_asym_exact": (8, 8, 48, 48, False, False),
    "r48_k8v8_asym_pow2": (8, 8, 48, 48, False, True),
    "r48_k4v4_asym_exact": (4, 4, 48, 48, False, False),
    "r48_k4v4_asym_pow2": (4, 4, 48, 48, False, True),
    "r32_k8v8_asym_exact": (8, 8, 32, 32, False, False),
    "r32_k8v8_asym_pow2": (8, 8, 32, 32, False, True),
    "r32_k4v4_asym_exact": (4, 4, 32, 32, False, False),
    "r32_k4v4_asym_pow2": (4, 4, 32, 32, False, True),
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

PCA_PATH = Path(__file__).resolve().parent.parent / "results" / "pca.pt"

CALIB = (
    "The city council met on Tuesday to discuss the new budget. Several members argued that the money "
    "should go to schools and roads, while others wanted to lower taxes. After a long debate the vote was "
    "postponed until next month. In the meantime, residents were invited to send comments by email.\n\n"
    "def merge_sort(xs):\n    if len(xs) <= 1:\n        return xs\n    mid = len(xs) // 2\n"
    "    a = merge_sort(xs[:mid])\n    b = merge_sort(xs[mid:])\n    out = []\n    i = j = 0\n"
    "    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n"
    "        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n\n"
)


class Recorder(DynamicCache):
    def __init__(self):
        super().__init__()
        self.rec = {}

    def update(self, k, v, li, *args, **kwargs):
        self.rec.setdefault(li, []).append((k[0].cpu(), v[0].cpu()))
        return super().update(k, v, li, *args, **kwargs)


def quick_calibrate(dev):
    # fallback only: uncentered PCA on a short built-in text (the real basis comes from results/pca.pt)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = tok(CALIB * 8, return_tensors="pt").input_ids.to(dev)
    r = Recorder()
    with torch.no_grad():
        model(input_ids=ids, past_key_values=r, use_cache=True)
    out = {"K": [], "V": []}
    li = 0
    while li < len(r.rec):
        j = 0
        for kind in ["K", "V"]:
            x = r.rec[li][0][j].double()
            c = torch.einsum("hnd,hne->hde", x, x) / x.shape[1]
            e, vec = torch.linalg.eigh(c)
            out[kind].append(torch.flip(vec, [-1]).float())
            j += 1
        li += 1
    return {"K": torch.stack(out["K"]).to(dev), "V": torch.stack(out["V"]).to(dev)}


def load_pca(dev, path=PCA_PATH):
    # basis [layers, n_kv, 64, 64], columns sorted by eigenvalue (largest first)
    if Path(path).exists():
        p = torch.load(path)
        return {"K": p["K"].to(dev), "V": p["V"].to(dev)}
    print("results/pca.pt not found, calibrating quickly on built-in text")
    return quick_calibrate(dev)


class PCache(DynamicCache):
    def __init__(self, name, pca):
        super().__init__()
        self.kb, self.vb, self.kr, self.vr, self.sym, self.p2 = CONFIGS[name]
        self.pk = []
        self.pv = []
        li = 0
        while li < pca["K"].shape[0]:
            self.pk.append(pca["K"][li][:, :, :self.kr].contiguous() if self.kr < 64 else None)
            self.pv.append(pca["V"][li][:, :, :self.vr].contiguous() if self.vr < 64 else None)
            li += 1
        self.done = {}

    def comp(self, x, p, b, dim, g):
        # KV CHANGE: project onto the top-r PCA basis, so r numbers are stored instead of 64
        c = x if p is None else torch.einsum("bhtd,hdr->bhtr", x, p)
        # KV CHANGE: quantize the stored coefficients (INT16 pow2 fixed point when not compressed further)
        c = qdq(c, b, dim, g, self.sym, self.p2)
        if p is None:
            return c
        # transform back to 64 dims for the stock attention; hardware instead projects q once: q.(P P^T k) = (qP).(kP)
        return torch.einsum("bhtr,hdr->bhtd", c, p)

    def update(self, k, v, li, *args, **kwargs):
        # KV CHANGE: values projected + compressed on write, per token, min(32, r)-channel groups
        v = self.comp(v, self.pv[li], self.vb, 3, min(GV, self.vr))
        ks, vs = super().update(k, v, li, *args, **kwargs)
        n = self.done.get(li, 0)
        # KV CHANGE: keys wait at INT16 in a buffer until a full 32-token group exists
        m = (ks.shape[2] - n) // GK * GK
        if m > 0:
            # KV CHANGE: full groups projected and compressed in place, per channel, 32-token groups
            ks[:, :, n:n + m] = self.comp(ks[:, :, n:n + m], self.pk[li], self.kb, 2, GK)
            n += m
        self.done[li] = n
        return ks, vs


def make_cache(name, dev=None, pca=None):
    return PCache(name, pca if pca is not None else load_pca(dev))


def report(name):
    kb, vb, kr, vr, sym, p2 = CONFIGS[name]
    b = bits_per_token(kb, vb, kr, vr, sym, p2, False)
    pm = 24 * 2 * 64 * ((kr if kr < 64 else 0) + (vr if vr < 64 else 0)) * 16 / 8 / 1024
    print(f"bits/token/head: {b:g}  ratio vs int16: {INT16_BITS / b:.3f}  compute_rel: {compute_rel(kb, kr, vr, p2):.3f}"
          f"  projection matrices: {pm:.0f} KB (one time)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT, choices=list(CONFIGS))
    a = ap.parse_args()
    demo(a.config, make_cache)
    report(a.config)
