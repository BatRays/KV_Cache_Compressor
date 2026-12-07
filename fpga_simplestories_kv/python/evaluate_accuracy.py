"""Accuracy of the fixed-point model (each KV-cache mode) vs the float32 pretrained model.

Teacher-forced on held-out SimpleStories test stories:
  * perplexity (float model, fixed-point model per mode)
  * top-1 agreement with float model and with fixed-point MODE 0 (uncompressed cache)
  * logit error (RMS / max abs, in logit units) vs float and vs MODE 0
  * KV reconstruction error per mode (relative RMS of K and V)
Greedy generation on the fixed prompt set: token agreement with float and with MODE 0.

Usage: python evaluate_accuracy.py --modes 0 1 2 ... [--stories 16] [--len 256]
Writes results/accuracy_mode{M}.json (one per mode) and results/accuracy_float.json.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import fixed_point_reference as FX  # noqa: E402
import kv_quantization as KV  # noqa: E402
import ssmodel as M  # noqa: E402


def log_softmax(x):
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def stories(n, max_len):
    from datasets import load_dataset
    ds = load_dataset("SimpleStories/SimpleStories", split="test")
    tok = M.tokenizer()
    out = []
    for i in range(n):
        ids = M.encode(tok, ds[i]["story"])[:max_len]
        out.append(ids)
    return out


def float_logits(seqs):
    fm = M.FloatModel(M.load_weights())
    res = []
    for ids in seqs:
        fm.reset()
        res.append(np.stack([fm.step(t) for t in ids]))
    return res


def fixed_logits(seqs, mode, Q):
    fm = FX.FixedModel(Q, mode=mode)
    res, kerr, verr = [], [], []
    for ids in seqs:
        fm.reset()
        ls, caps = [], []
        for t in ids:
            cap = {}
            _, lg = fm.step(t, cap=cap)
            ls.append(FX.logits_to_float(lg))
            for l in range(4):
                c = cap[f"L{l}"]
                kerr.append((np.sum((c["k_cached"] - c["k_rope"]) ** 2), np.sum(c["k_rope"].astype(np.float64) ** 2)))
                verr.append((np.sum((c["v_cached"] - c["v"]) ** 2), np.sum(c["v"].astype(np.float64) ** 2)))
        res.append(np.stack(ls))
    rel = lambda e: float(np.sqrt(sum(a for a, _ in e) / max(1e-30, sum(b for _, b in e))))
    return res, rel(kerr), rel(verr)


def ppl(logits_list, seqs):
    nll, n = 0.0, 0
    for L, ids in zip(logits_list, seqs):
        for i in range(len(ids) - 1):
            nll -= log_softmax(L[i].astype(np.float64))[ids[i + 1]]
            n += 1
    return float(np.exp(nll / n)), nll / n


def compare(a_list, b_list):
    agree, n, se, mx = 0, 0, 0.0, 0.0
    for A, B in zip(a_list, b_list):
        agree += int(np.sum(A.argmax(1) == B.argmax(1))); n += len(A)
        d = A.astype(np.float64) - B
        se += float(np.sum(d ** 2)); mx = max(mx, float(np.abs(d).max()))
    return {"top1_agreement": agree / n, "logit_rms_err": (se / (n * A.shape[1])) ** 0.5, "logit_max_abs_err": mx}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", type=int, nargs="+", default=[0])
    ap.add_argument("--stories", type=int, default=16)
    ap.add_argument("--len", type=int, default=256)
    ap.add_argument("--gen", type=int, default=32)
    a = ap.parse_args()
    seqs = stories(a.stories, a.len)
    cache = os.path.join(M.RESULTS_DIR, f"float_logits_{a.stories}_{a.len}.npz")
    if os.path.exists(cache):
        z = np.load(cache); fl = [z[f"s{i}"] for i in range(len(seqs))]
    else:
        fl = float_logits(seqs)
        np.savez_compressed(cache, **{f"s{i}": x for i, x in enumerate(fl)})
        p, nll = ppl(fl, seqs)
        json.dump({"stories": a.stories, "max_len": a.len, "tokens": sum(map(len, seqs)), "ppl": p, "nll": nll},
                  open(os.path.join(M.RESULTS_DIR, "accuracy_float.json"), "w"), indent=2)
    Q = FX.load_quant()
    tok = M.tokenizer()
    base = json.load(open(os.path.join(M.RESULTS_DIR, "baseline_report.json")))
    m0_cache = os.path.join(M.RESULTS_DIR, f"fixed_logits_mode0_{a.stories}_{a.len}.npz")
    for mode in a.modes:
        xl, ke, ve = fixed_logits(seqs, mode, Q)
        if mode == 0:
            np.savez_compressed(m0_cache, **{f"s{i}": x for i, x in enumerate(xl)})
        p, nll = ppl(xl, seqs)
        r = {"mode": mode, "mode_name": KV.MODE_NAMES[mode], "stories": a.stories, "max_len": a.len,
             "tokens": sum(map(len, seqs)), "ppl": p, "nll": nll, "kv_rel_rms_err_K": ke, "kv_rel_rms_err_V": ve,
             "vs_float": compare(xl, fl)}
        if os.path.exists(m0_cache):
            z = np.load(m0_cache); x0 = [z[f"s{i}"] for i in range(len(seqs))]
            r["vs_mode0"] = compare(xl, x0)
        fm = FX.FixedModel(Q, mode=mode)
        gen = []
        for pi, text in enumerate(M.PROMPTS):
            ids = M.encode(tok, text)
            out, _ = fm.generate(ids, a.gen)
            ref = base["prompts"][pi]["gen_cached"][:a.gen]
            first_div = next((i for i, (x, y) in enumerate(zip(out, ref)) if x != y), len(out))
            gen.append({"prompt": text, "tokens": out, "text": tok.decode(out),
                        "match_float": sum(int(x == y) for x, y in zip(out, ref)) / len(ref),
                        "first_divergence_vs_float": first_div})
        r["greedy"] = gen
        r["greedy_prefix_match_float_mean"] = float(np.mean([g["first_divergence_vs_float"] for g in gen]))
        json.dump(r, open(os.path.join(M.RESULTS_DIR, f"accuracy_mode{mode}.json"), "w"), indent=2)
        print(f"mode {mode} {KV.MODE_NAMES[mode]:7s} ppl={p:.3f} top1(float)={r['vs_float']['top1_agreement']:.4f} "
              f"Kerr={ke:.4f} Verr={ve:.4f} " + (f"top1(m0)={r['vs_mode0']['top1_agreement']:.4f}" if 'vs_mode0' in r else ""),
              flush=True)


if __name__ == "__main__":
    main()
