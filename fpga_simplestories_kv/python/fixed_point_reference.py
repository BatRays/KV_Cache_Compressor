"""Bit-exact fixed-point reference of the RTL inference engine.

This model executes the same integer operations, in the same formats, as the
SystemVerilog datapath (see docs/numerical_spec.md). It reads the quantised
integer weights produced by export_weights.py so that Python and RTL consume
identical data. The KV cache is modelled byte-for-byte (kv_quantization.CacheImage)
for every compression mode.

Usage:  python fixed_point_reference.py [--mode M] [--gen N]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import kv_quantization as KV  # noqa: E402
import numerics as N  # noqa: E402
import ssmodel as M  # noqa: E402


def load_quant():
    z = np.load(os.path.join(M.WEIGHTS_DIR, "quant", "quant.npz"))
    return {k: z[k].astype(np.int64) for k in z.files}


class FixedModel:
    def __init__(self, Q=None, mode=0, max_ctx=N.MAX_CTX, *, cache_factory=None):
        self.Q = Q if Q is not None else load_quant()
        if cache_factory is not None and mode != 0:
            raise ValueError("select either a built-in cache mode or a cache factory")
        self.cache_factory = cache_factory
        self.mode, self.max_ctx = mode, max_ctx
        self.reset()

    def reset(self):
        self.cache = (KV.CacheImage(self.mode, self.max_ctx)
                      if self.cache_factory is None else self.cache_factory())
        self.K = [[[] for _ in range(N.N_KV)] for _ in range(N.N_LAYERS)]   # reconstructed
        self.V = [[[] for _ in range(N.N_KV)] for _ in range(N.N_LAYERS)]
        self.pos = 0

    def _append_kv(self, layer, pos, keys, values):
        if self.cache_factory is not None:
            # A temporal quantizer can update keys written earlier in this sequence.
            self.K[layer], self.V[layer] = self.cache.update_layer(layer, keys, values)
            return
        for h in range(N.N_KV):
            self.K[layer][h].append(self.cache.append(KV.CacheLayout.stream(layer, h, 0), pos, keys[h]))
            self.V[layer][h].append(self.cache.append(KV.CacheLayout.stream(layer, h, 1), pos, values[h]))

    def _lin(self, name, x):
        Q = self.Q
        return N.linear_fx(x, Q[name], Q[name + "_M"], Q[name + "_S"])

    def step(self, tok, want_logits=True, cap=None):
        Q, p = self.Q, self.pos
        assert p < self.max_ctx, "context exceeds cache capacity"
        cap = cap if cap is not None else {}
        x = N.sat(N.rshift_round(Q["emb"][tok] * Q["emb_M"][tok], int(Q["emb_S"][tok])), 16)
        cap["embed"] = x.copy()
        cs = Q["rope"][p]
        for l in range(N.N_LAYERS):
            c = {}
            h = N.rmsnorm_fx(x, Q[f"L{l}_g1"], N.F_H)
            qkv = self._lin(f"L{l}_qkv", h)
            q = qkv[:128].reshape(4, 32); k = qkv[128:192].reshape(2, 32); v = qkv[192:256].reshape(2, 32)
            qr, kr = N.rope_fx(q, cs), N.rope_fx(k, cs)
            self._append_kv(l, p, kr, v)
            att = np.zeros((4, 32), np.int64)
            dbg = []
            for hq in range(N.N_HEADS):
                kvh = hq // (N.N_HEADS // N.N_KV)
                att[hq], d = N.attention_fx(qr[hq], np.stack(self.K[l][kvh]), np.stack(self.V[l][kvh]))
                dbg.append(d)
            o = self._lin(f"L{l}_o", att.reshape(-1))
            x1 = N.sat(x + o, 16)
            h2 = N.rmsnorm_fx(x1, Q[f"L{l}_g2"], N.F_H)
            gu = self._lin(f"L{l}_gu", h2)
            a = np.zeros(N.D_FF_PAD, np.int64)
            a[:N.D_FF] = N.swiglu_fx(gu[:N.D_FF], gu[N.D_FF:])
            dn = self._lin(f"L{l}_d", a)
            x2 = N.sat(x1 + dn, 16)
            cap[f"L{l}"] = dict(x_in=x, norm1=h, q=q, k=k, v=v, q_rope=qr, k_rope=kr,
                                k_cached=np.stack([self.K[l][i][-1] for i in range(2)]),
                                v_cached=np.stack([self.V[l][i][-1] for i in range(2)]),
                                z2=[d["z2"] for d in dbg], p=[d["p"] for d in dbg],
                                attn_heads=att, attn_proj=o, resid1=x1, norm2=h2, gate=gu[:N.D_FF],
                                up=gu[N.D_FF:], swiglu=a[:N.D_FF], down=dn, resid2=x2)
            x = x2
        self.pos += 1
        cap["x_final"] = x
        if not want_logits:
            return None, None
        hf = N.rmsnorm_fx(x, Q["gf"], N.F_HF)
        cap["final_norm"] = hf
        acc = Q["emb"] @ hf
        S = Q["emb_S"]
        logits = N.sat((acc * Q["emb_M"] + np.left_shift(np.int64(1), S - 1)) >> S, 32)
        cap["logits"] = logits
        return int(np.argmax(logits)), logits

    def generate(self, ids, n_gen, stop_eos=False):
        """Sequential prefill (logits only for the last prompt token) then greedy decode."""
        self.reset()
        nxt = None
        for i, t in enumerate(ids):
            nxt, logits = self.step(t, want_logits=(i == len(ids) - 1))
        out, all_logits = [], []
        for g in range(n_gen):
            out.append(nxt); all_logits.append(logits)
            if (stop_eos and nxt == M.Cfg.eos_id) or g == n_gen - 1:
                break
            nxt, logits = self.step(nxt)
        return out, np.stack(all_logits)


def logits_to_float(l):
    return np.asarray(l, np.float64) / 2.0 ** (N.F_RES + N.F_HF)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=int, default=0)
    ap.add_argument("--gen", type=int, default=32)
    a = ap.parse_args()
    tok = M.tokenizer()
    fm = FixedModel(mode=a.mode)
    for text in M.PROMPTS:
        ids = M.encode(tok, text)
        out, _ = fm.generate(ids, a.gen)
        print(f"{text!r} -> {tok.decode(out)!r}")


if __name__ == "__main__":
    main()
