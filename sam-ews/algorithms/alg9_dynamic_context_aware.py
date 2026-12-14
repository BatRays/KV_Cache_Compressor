"""
Algorithm 9: Dynamic context-aware KV cache compression

Picks the KV cache format per prompt at prefill: a rule-based detector reads the prompt, decides its context
type, and the cache is built with that context's winning config. Prose and code get INT4 keys (72% memory saved);
long documents, number-heavy text and exact retrieval keep INT8 keys (60%). Values are INT4 in every case.

Configs: k4v4_asym_pow2, k8v4_asym_pow2 (from results/dynamic_algorithm.json, W = 5, 3% limit)

Policy (detector route -> config, confirmation-split loss vs INT16 in % ppl or pp retrieval):
  short prose  -> k4v4_asym_pow2  policy conf loss 2.94  mem 72.3%
  long docs    -> k8v4_asym_pow2  policy conf loss 1.03  mem 60.0%
  code         -> k4v4_asym_pow2  policy conf loss 2.22  mem 72.3%
  number-heavy -> k8v4_asym_pow2  policy conf loss 0.56  mem 60.0%
  retrieval    -> k8v4_asym_pow2  policy conf loss 2.22  mem 60.0%
  average memory saved 64.9% vs 60.0% for universal k8v4_asym_pow2 (+4.9 pts),
  worst loss 2.94; detector accuracy 100% on all 5 context types (selection and confirmation).
  Below the spec's 10-point bar for adaptive hardware, so alg8 (universal) remains the spec's recommendation.
Detector thresholds: t_num 0.0544, t_rep 0.483, t_code 0.0412, t_long 2048.

Design choices:
- W = 5 instead of 10 (spec robustness setting): favours memory, the 3% limit still caps the loss
- 3% hard limit kept and re-checked on unseen data: no context broke it
- Only the key width switches (4 or 8 bits); values, grouping, pow2 scales are shared: cheap to support
- Digits checked first: GSM8K "<<a*b=c>>" and "Key: .. -> Value:" lines would otherwise look like code
- Repeated-sentence fraction flags passkey-style filler (0.97 vs <= 0.07 for real text)
- Number-heavy routes to the more conservative of the numeric and retrieval winners (K8): digits signal exact copying

Changes vs standard KV cache:
- Cache format chosen once per sequence at prefill from the detected context
- Values compressed on write (4-bit, asym, pow2 scale + zero point per 32 channels)
- Keys held in a buffer until a 32-token group is full, then compressed in place (4 or 8 bits)
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODEL = "Qwen/Qwen2.5-0.5B"
ROOT = Path(__file__).resolve().parent.parent
FINAL = ROOT / "results" / "dynamic_algorithm.json"
PROJ = ROOT / "results" / "final_proj"
INT16_BITS = 2080
CODE_CHARS = set("{}()[];=_:#<>")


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


def bits_per_token(s):
    kb, vb, kr, vr, sym, p2 = s["k_bits"], s["v_bits"], s["k_dims"], s["v_dims"], s["symmetric"], s["pow2_scale"]
    if kb is None:
        kb, vb, sym, p2 = 16, 16, True, True
    fk = field_bits(kb, sym, p2)
    fv = field_bits(vb, sym, p2)
    if s["key_grouping"] == "per-token":
        kbits = kr * kb + math.ceil(kr / s["Gv"]) * fk
    else:
        kbits = kr * kb + kr * fk / s["Gk"]
    return kbits + vr * vb + math.ceil(vr / min(s["Gv"], vr)) * fv


def compute_rel(s, t=4096, nq=14, nkv=2, d=64):
    kr, vr = s["k_dims"], s["v_dims"]
    p2 = s["pow2_scale"] or s["k_bits"] is None
    tot = nq * t * kr + nq * t * vr
    if not p2:
        tot += t * nkv * (kr + vr) + nkv * (kr + vr)
    if kr < d:
        tot += nq * d * kr + nkv * d * kr
    if vr < d:
        tot += nq * vr * d + nkv * d * vr
    return tot / (nq * t * d * 2)


def features(text, ntok):
    n = max(1, len(text))
    parts = [p.strip() for p in re.split(r"[.\n]", text) if len(p.strip()) > 10]
    rep = 0.0 if not parts else 1 - len(set(parts)) / len(parts)
    return {"tokens": ntok, "digit": sum(ch.isdigit() for ch in text) / n,
            "code": sum(ch in CODE_CHARS for ch in text) / n, "rep": rep}


def detect(f, th):
    # rule-based context detector, checked in this order (digits first: GSM8K and key-value lists contain code symbols)
    if f["digit"] > th["t_num"]:
        return "numeric"
    if f["rep"] > th["t_rep"]:
        return "retrieval"
    if f["code"] > th["t_code"]:
        return "code"
    if f["tokens"] >= th["t_long"]:
        return "long_docs"
    return "short_prose"


def load_final(path=FINAL):
    return json.loads(Path(path).read_text())


def settings_by_name(fa):
    out = {}
    for ctx, v in fa["per_context"].items():
        out[v["config"]["name"]] = v["config"]
    return out


def choose(text, ntok, fa):
    # KV CHANGE: the cache format is picked per prompt, at prefill, from the detected context type
    ctx = detect(features(text, ntok), fa["detector"]["thresholds"])
    name = fa["detector"]["policy"][ctx]
    return settings_by_name(fa)[name], ctx


def load_proj(s, dev, nl, pca=None):
    # projection bases P [n_kv, 64, r] per layer, from results/final_proj/*.npy
    pk = []
    pv = []
    li = 0
    while li < nl:
        for kind, r, lst in [("K", s["k_dims"], pk), ("V", s["v_dims"], pv)]:
            if r >= 64:
                lst.append(None)
            elif pca is not None:
                lst.append(pca[kind][li][:, :, :r].contiguous())
            else:
                lst.append(torch.from_numpy(np.load(PROJ / f"L{li}_{kind}_r{r}.npy")).to(dev).contiguous())
        li += 1
    return pk, pv


class FinalCache(DynamicCache):
    def __init__(self, s, dev, nl=24, pca=None):
        super().__init__()
        self.s = s
        self.kb, self.vb, self.sym, self.p2 = s["k_bits"], s["v_bits"], s["symmetric"], s["pow2_scale"]
        self.kr, self.vr, self.gk, self.gv = s["k_dims"], s["v_dims"], s["Gk"], s["Gv"]
        self.ktok = s["key_grouping"] == "per-token"
        self.pk, self.pv = load_proj(s, dev, nl, pca)
        self.done = {}

    def comp(self, x, p, b, dim, g):
        if b is None and p is None:
            return x
        # KV CHANGE: project onto the top-r PCA basis (only if this config reduces dims)
        c = x if p is None else torch.einsum("bhtd,hdr->bhtr", x, p)
        # KV CHANGE: quantize the stored numbers with group scales
        c = qdq(c, b, dim, g, self.sym, self.p2)
        if p is None:
            return c
        # transform back to 64 dims for the stock attention; hardware instead projects q once
        return torch.einsum("bhtr,hdr->bhtd", c, p)

    def update(self, k, v, li, *args, **kwargs):
        if self.kb is None and self.kr >= 64:
            return super().update(k, v, li, *args, **kwargs)
        # KV CHANGE: values compressed on write, per token, min(32, r)-channel groups
        v = self.comp(v, self.pv[li], self.vb, 3, min(self.gv, self.vr))
        if self.ktok:
            # KV CHANGE: per-token keys compressed on write
            k = self.comp(k, self.pk[li], self.kb, 3, min(self.gv, self.kr))
            return super().update(k, v, li, *args, **kwargs)
        ks, vs = super().update(k, v, li, *args, **kwargs)
        n = self.done.get(li, 0)
        # KV CHANGE: keys wait at INT16 in a buffer until a full 32-token group exists
        m = (ks.shape[2] - n) // self.gk * self.gk
        if m > 0:
            # KV CHANGE: full groups compressed in place, per channel, 32-token groups
            ks[:, :, n:n + m] = self.comp(ks[:, :, n:n + m], self.pk[li], self.kb, 2, self.gk)
            n += m
        self.done[li] = n
        return ks, vs


def make_cache(name, dev=None, pca=None, nl=24):
    s = settings_by_name(load_final())[name]
    return FinalCache(s, dev, nl, pca)


DEMOS = {
    "short_prose": "The history of the printing press begins in the fifteenth century, when Johannes Gutenberg "
                   "combined movable metal type, oil-based ink and a wooden screw press. Before that, books were "
                   "copied by hand, which made them rare and expensive. One consequence of the invention was that",
    "code": "def binary_search(xs, target):\n    lo, hi = 0, len(xs) - 1\n    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n        if xs[mid] == target:\n            return mid\n"
            "        if xs[mid] < target:\n            lo = mid + 1\n        else:\n",
    "retrieval": ("There is an important info hidden inside a lot of irrelevant text. Find it and memorize it.\n"
                  + "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. " * 30
                  + "The pass key is 48213. Remember it. 48213 is the pass key. "
                  + "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. " * 30
                  + "What is the pass key? The pass key is"),
    "numeric": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
               "How many clips did Natalia sell altogether in April and May?\nNatalia sold 48/2 = 24 clips in May.\n"
               "Natalia sold 48+24 =",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="short_prose", help="short_prose, code, numeric, retrieval or any text")
    ap.add_argument("--config", default=None, help="force one of the chosen configs instead of the detector")
    a = ap.parse_args()
    fa = load_final()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(MODEL)
    text = DEMOS.get(a.prompt, a.prompt)
    ids = tok(text, return_tensors="pt").input_ids.to(dev)
    if a.config:
        s, why = settings_by_name(fa)[a.config], "forced"
    else:
        s, why = choose(text, ids.shape[1], fa)
    cache = FinalCache(s, dev, model.config.num_hidden_layers)
    gen = []
    with torch.no_grad():
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        while len(gen) < 30:
            gen.append(int(nxt))
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    b = bits_per_token(s)
    print("detected context:", why, "| config:", s["name"])
    print("generated:", tok.decode(gen))
    print(f"bits/token/head: {b:g}  ratio vs int16: {INT16_BITS / b:.3f}  compute_rel: {compute_rel(s):.3f}")


if __name__ == "__main__":
    main()
