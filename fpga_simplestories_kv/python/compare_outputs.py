"""Compare RTL simulation outputs with the bit-exact fixed-point reference.

  python compare_outputs.py --ids 85 757 ... --n_gen G --mode M --out logs/x_out.txt
         [--trace logs/x_trace.txt] [--kvdump logs/x_kv.hex]

* tokens: RTL generated tokens == FixedModel.generate tokens (exact)
* trace : every traced intermediate (embedding, norms, QKV, RoPE, attention, residuals,
          gate/up, SwiGLU, final norm, argmax logit) compared element by element (exact)
* kvdump: the RTL KV-cache memory image compared byte-for-byte with the Python
          CacheImage (validates compressor, packing, metadata layout, addressing)
Exit status 0 only if everything matches exactly.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import fixed_point_reference as FX  # noqa: E402
import numerics as N  # noqa: E402


def parse_out(path):
    d = {}
    for line in open(path):
        k, *v = line.split()
        d[k] = [int(x) for x in v] if k in ("tokens", "token_cycles") else (int(v[0]) if v else None)
    d.setdefault("tokens", []); d.setdefault("token_cycles", [])
    return d


def reference(ids, n_gen, mode):
    """Run the fixed model exactly like the RTL and capture per-step intermediates."""
    fm = FX.FixedModel(mode=mode)
    steps, toks = [], []
    seq = list(ids)
    i = 0
    while True:
        cap = {}
        want = i >= len(ids) - 1
        nxt, logits = fm.step(seq[i], want_logits=want, cap=cap)
        cap["_argmax"] = (nxt, int(logits[nxt]) if logits is not None else None)
        steps.append(cap)
        if want:
            toks.append(nxt)
            if len(toks) == n_gen:
                break
            seq.append(nxt)
        i += 1
    return toks, steps, fm


def expected_items(cap):
    out = [("embed", cap["embed"])]
    for l in range(N.N_LAYERS):
        c = cap[f"L{l}"]
        out += [(f"L{l}.norm1", c["norm1"]),
                (f"L{l}.qkv", np.concatenate([c["q"].ravel(), c["k"].ravel(), c["v"].ravel()])),
                (f"L{l}.qk_rope", np.concatenate([c["q_rope"].ravel(), c["k_rope"].ravel()])),
                (f"L{l}.attn_heads", c["attn_heads"].ravel()), (f"L{l}.resid1", c["resid1"]),
                (f"L{l}.norm2", c["norm2"]), (f"L{l}.gu", np.concatenate([c["gate"], c["up"]])),
                (f"L{l}.swiglu", c["swiglu"]), (f"L{l}.resid2", c["resid2"])]
    if "final_norm" in cap:
        out += [("final_norm", cap["final_norm"]), ("argmax", np.array(cap["_argmax"]))]
    return out


def compare_trace(path, steps):
    lines = [l.split() for l in open(path) if l.strip()]
    exp = []
    for s, cap in enumerate(steps):
        exp += [(s, n, v) for n, v in expected_items(cap)]
    n_ok, n_bad, first_bad = 0, 0, None
    if len(lines) != len(exp):
        print(f"  trace length mismatch: rtl {len(lines)} vs ref {len(exp)}")
    for (s, name, v), ln in zip(exp, lines):
        got_name, got = ln[1], np.array([int(x) for x in ln[2:]], np.int64)
        v = np.asarray(v, np.int64)
        if got_name != name or got.shape != v.shape or np.any(got != v):
            n_bad += 1
            if first_bad is None:
                first_bad = (s, name, got_name)
                if got.shape == v.shape:
                    idx = np.nonzero(got != v)[0]
                    print(f"  FIRST MISMATCH step {s} {name}: {len(idx)} elems differ, e.g. idx {idx[:5]} "
                          f"rtl {got[idx[:5]]} ref {v[idx[:5]]}")
                else:
                    print(f"  FIRST MISMATCH step {s} {name} (rtl '{got_name}', shapes {got.shape} vs {v.shape})")
        else:
            n_ok += 1
    return n_ok, n_bad, len(exp)


def compare_kv(path, fm):
    words = [l.strip() for l in open(path) if l.strip()]
    rtl = b"".join(bytes.fromhex(w)[::-1] for w in words)
    ref = bytes(fm.cache.mem[:len(rtl)])
    if fm.cache.lay.total_bytes != len(rtl) and (fm.cache.lay.total_bytes + 15) // 16 * 16 != len(rtl):
        print(f"  kv size mismatch rtl {len(rtl)} ref {fm.cache.lay.total_bytes}")
        return False
    diff = [i for i in range(len(rtl)) if rtl[i] != ref[i]]
    if diff:
        print(f"  KV image: {len(diff)} bytes differ, first at byte {diff[0]}")
    return not diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="+", required=True)
    ap.add_argument("--n_gen", type=int, required=True)
    ap.add_argument("--mode", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace")
    ap.add_argument("--kvdump")
    a = ap.parse_args()
    rtl = parse_out(a.out)
    toks, steps, fm = reference(a.ids, a.n_gen, a.mode)
    ok = True
    tok_ok = rtl["tokens"] == toks and rtl.get("status") == 0
    print(f"tokens rtl={rtl['tokens']}\n       ref={toks}  -> {'MATCH' if tok_ok else 'MISMATCH'}")
    ok &= tok_ok
    if a.trace:
        n_ok, n_bad, n = compare_trace(a.trace, steps)
        print(f"trace: {n_ok}/{n} intermediate tensors bit-exact, {n_bad} mismatching")
        ok &= (n_bad == 0 and n_ok == n)
    if a.kvdump:
        kv_ok = compare_kv(a.kvdump, fm)
        print(f"kv cache image: {'bit-exact' if kv_ok else 'MISMATCH'} ({fm.cache.lay.total_bytes} bytes)")
        ok &= kv_ok
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
