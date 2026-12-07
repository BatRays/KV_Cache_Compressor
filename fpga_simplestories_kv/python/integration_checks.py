"""Integration / end-to-end RTL checks of the complete model (Icarus simulation).

1. bit-exactness: for several prompts x all 7 KV modes, the RTL's generated tokens, every
   traced intermediate tensor and the KV-cache memory image equal the fixed-point reference.
2. history sensitivity: changing only the FIRST prompt token changes the attention outputs
   at the LAST position (whose own token is unchanged), showing that attention really
   consumes the cached keys and values of earlier tokens.
3. reset between sequences: two different prompts run back-to-back in one simulation (reset
   in between, weights kept); both outputs equal their independent references.
4. cache reuse / no recomputation: the KV traffic counters exactly equal the analytic count
   for "append one K and one V vector per (layer, kv-head) per token, and read each cached
   history vector once per attention pass". MVU cycles per processed token are constant.
Writes results/integration_results.json.
"""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import compare_outputs as C  # noqa: E402
import kv_quantization as KV  # noqa: E402
import ssmodel as M  # noqa: E402

ROOT = M.ROOT
EXE = os.path.join(ROOT, "build", "tb_model.vvp")
TMP = os.path.join(ROOT, "logs", "integration")


def build():
    files = [l.strip() for l in open(os.path.join(ROOT, "rtl", "filelist.f")) if l.strip()]
    subprocess.run(["iverilog", "-g2012", "-Irtl/common", "-s", "tb_model", "-o", EXE] + files + ["tb/end_to_end/tb_model.sv"],
                   cwd=ROOT, check=True, capture_output=True)


def write_prompt(name, ids):
    p = os.path.join(TMP, f"{name}.hex")
    with open(p, "w") as f:
        f.write("".join(f"{i:04x}\n" for i in ids))
    return p


def sim(tag, ids, n_gen, mode, trace=True, kv=True, ids2=None):
    pf = write_prompt(tag, ids)
    out, tr, kd = (os.path.join(TMP, f"{tag}_{x}") for x in ("out.txt", "trace.txt", "kv.hex"))
    args = ["vvp", "-n", EXE, f"+prompt={pf}", f"+n_prompt={len(ids)}", f"+n_gen={n_gen}", f"+mode={mode}", f"+out={out}"]
    if trace: args.append(f"+trace={tr}")
    if kv: args.append(f"+kvdump={kd}")
    out2 = None
    if ids2 is not None:
        pf2 = write_prompt(tag + "_b", ids2); out2 = os.path.join(TMP, f"{tag}_out2.txt")
        args += [f"+prompt2={pf2}", f"+n_prompt2={len(ids2)}", f"+out2={out2}"]
    with open(os.path.join(TMP, f"{tag}.log"), "w") as lf:
        subprocess.run(args, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, check=True)
    return {"out": out, "trace": tr if trace else None, "kv": kd if kv else None, "out2": out2}


def bitexact(tag, ids, n_gen, mode, files):
    rtl = C.parse_out(files["out"])
    toks, steps, fm = C.reference(ids, n_gen, mode)
    ok_t = rtl["tokens"] == toks and rtl["status"] == 0
    n_ok, n_bad, n = C.compare_trace(files["trace"], steps)
    ok_kv = C.compare_kv(files["kv"], fm) if files["kv"] else True
    ok = ok_t and n_bad == 0 and n_ok == n and ok_kv
    return {"test": f"bitexact_{tag}", "pass": ok,
            "detail": f"tokens {'=' if ok_t else '!='} ref {toks}; trace {n_ok}/{n}; kv image {'exact' if ok_kv else 'MISMATCH'}",
            "rtl": rtl}


def expected_traffic(mode, n_prompt, n_gen):
    """Analytic KV traffic for sequential prefill + decode (see docs/memory_architecture.md)."""
    lay = KV.CacheLayout(mode)
    kc, vc = lay.codec[0], lay.codec[1]
    n_tok = n_prompt + n_gen - 1                      # tokens processed by the transformer
    wr = n_tok * 8 * (KV.DATA_WORDS[kc] + KV.DATA_WORDS[vc] + (KV.META_BYTES[kc] > 0) + (KV.META_BYTES[vc] > 0))
    def rd_stream(c, n):                              # words to stream vectors 0..n-1
        mb = KV.META_BYTES[c]
        meta = 0 if mb == 0 else len({(t * mb) // 16 for t in range(n)})
        return n * KV.DATA_WORDS[c] + meta
    rd = sum(8 * (rd_stream(kc, p + 1) + rd_stream(vc, p + 1)) for p in range(n_tok))
    logical_wr = n_tok * 8 * (KV.vec_bytes(kc) + KV.vec_bytes(vc))
    return {"kv_words_wr": wr, "kv_words_rd": rd, "kv_logical_wr": logical_wr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(TMP, exist_ok=True)
    build()
    tok = M.tokenizer()
    P = {i: M.encode(tok, M.PROMPTS[i]) for i in range(len(M.PROMPTS))}
    prompts = [1] if a.quick else [1, 5, 0]
    n_gen = 4 if a.quick else 8
    jobs = [(f"p{p}_m{m}", P[p], n_gen, m) for p in prompts for m in range(7)]
    # history-sensitivity pair (mode 0): identical except the first token
    hist_ids = P[3][:10]
    alt = list(hist_ids); alt[0] = P[2][0] if P[2][0] != hist_ids[0] else 85
    results = []

    def run_job(j):
        tag, ids, ng, m = j
        f = sim(tag, ids, ng, m)
        return bitexact(tag, ids, ng, m, f)

    with cf.ThreadPoolExecutor(a.jobs) as ex:
        fut_bit = [ex.submit(run_job, j) for j in jobs]
        fut_h = [ex.submit(sim, "hist_a", hist_ids, 1, 0, True, False), ex.submit(sim, "hist_b", alt, 1, 0, True, False)]
        fut_r = [ex.submit(sim, f"reset_m{m}", P[5], 4, m, False, False, P[6]) for m in (0, 2)]
        bit = [f.result() for f in fut_bit]
        hist = [f.result() for f in fut_h]
        rst = [f.result() for f in fut_r]
    results += [{k: v for k, v in r.items() if k != "rtl"} for r in bit]

    # ---- history sensitivity ----
    def last_step(trace, name):
        rows = [l.split() for l in open(trace)]
        sel = [np.array(r[2:], np.int64) for r in rows if r[1] == name]
        return sel[-1]
    ta, tb = hist[0]["trace"], hist[1]["trace"]
    emb_same = np.array_equal(last_step(ta, "embed"), last_step(tb, "embed"))
    att_diff = {l: int(np.sum(last_step(ta, f"L{l}.attn_heads") != last_step(tb, f"L{l}.attn_heads"))) for l in range(4)}
    ra, rb = C.parse_out(hist[0]["out"]), C.parse_out(hist[1]["out"])
    ref_a, ref_b = C.reference(hist_ids, 1, 0)[0], C.reference(alt, 1, 0)[0]
    ok = emb_same and all(v > 0 for v in att_diff.values()) and ra["tokens"] == ref_a and rb["tokens"] == ref_b
    results.append({"test": "history_sensitivity_first_token", "pass": ok,
                    "detail": f"last-position embedding identical={emb_same}; differing attention outputs per layer {att_diff}; "
                              f"tokens A={ra['tokens']} (ref {ref_a}) B={rb['tokens']} (ref {ref_b})"})

    # ---- reset between sequences ----
    for m, r in zip((0, 2), rst):
        o1, o2 = C.parse_out(r["out"]), C.parse_out(r["out2"])
        e1, e2 = C.reference(P[5], 4, m)[0], C.reference(P[6], 4, m)[0]
        results.append({"test": f"reset_between_sequences_mode{m}", "pass": o1["tokens"] == e1 and o2["tokens"] == e2,
                        "detail": f"seq1 {o1['tokens']} (ref {e1}); seq2 {o2['tokens']} (ref {e2})"})

    # ---- cache reuse / no recompute ----
    per_tok_mvu = set()
    for r, (tag, ids, ng, m) in zip(bit, jobs):
        rtl = r["rtl"]
        exp = expected_traffic(m, len(ids), ng)
        ok = all(rtl[k] == v for k, v in exp.items())
        n_tok = len(ids) + ng - 1
        per_tok_mvu.add((rtl["c_mvu"] / n_tok))
        results.append({"test": f"kv_traffic_exact_{tag}", "pass": ok,
                        "detail": f"rtl wr/rd words {rtl['kv_words_wr']}/{rtl['kv_words_rd']} vs analytic {exp['kv_words_wr']}/{exp['kv_words_rd']}"})
    results.append({"test": "mvu_cycles_per_token_constant", "pass": len(per_tok_mvu) == 1,
                    "detail": f"MVU cycles per processed token: {sorted(per_tok_mvu)}"})
    json.dump(results, open(os.path.join(M.RESULTS_DIR, "integration_results.json"), "w"), indent=2)
    for r in results:
        print(("PASS " if r["pass"] else "FAIL ") + r["test"] + " : " + r["detail"])
    sys.exit(0 if all(r["pass"] for r in results) else 1)


if __name__ == "__main__":
    main()
