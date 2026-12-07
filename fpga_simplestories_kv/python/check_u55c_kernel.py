"""Simulate the Vitis RTL kernel (ss_u55c_kernel) in Icarus and check its result buffers.

For each build (KV in on-chip BRAM, KV in HBM through ss_kv_mem_axi + AXI memory model):
  call 1: load model_image.bin from "device memory", prompt A, mode MA
  call 2: weights resident (flags = 0), prompt B, mode MB (also exercises the reset between calls)
Checks per call: magic, status 0, n_out, generated tokens == bit-exact fixed-point reference,
KV traffic counters == analytic values, monotonic token cycle stamps, and that the beat after the
results is untouched. This is RTL simulation of the kernel, not an FPGA run.
"""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
import compare_outputs as C  # noqa: E402
import integration_checks as I  # noqa: E402
import ssmodel as M  # noqa: E402

ROOT = M.ROOT
TMP = os.path.join(ROOT, "logs", "u55c")
SRC = ["u55c/kernel/rtl/ss_axi_engines.sv", "u55c/kernel/rtl/ss_u55c_kernel.sv", "u55c/kernel/rtl/ss_llm_kernels.sv", "u55c/kernel/tb/tb_u55c_kernel.sv"]
HDR = ["magic", "status", "n_out", "mode", "n_prompt", "c_total", "c_prefill", "c_decode",
       "c_mvu", "c_logits", "c_norm", "c_rope", "c_append", "c_attn", "c_swiglu", "c_emb"]
HDR64 = ["kv_words_rd", "kv_rd_bursts", "kv_words_wr", "kv_bytes_wr", "kv_logical_wr", "kv_logical_rd",
         "kv_rd_stall", "kv_comp_cycles", "kv_append_cycles", "kv_dec_vectors"]


def parse(path, n_gen):
    w = [int(l) for l in open(path)]
    d = dict(zip(HDR, w[:16]))
    for i, k in enumerate(HDR64):
        d[k] = w[16 + 2 * i] | (w[17 + 2 * i] << 32)
    d["kv_rd_cycles_lo"], d["kv_phys_bytes"], d["c_load"], d["c_kernel"] = w[36:40]
    toks = w[40:]
    d["tokens"] = [toks[2 * i] & 0xFFFF for i in range(d["n_out"])]
    d["token_cycles"] = [toks[2 * i + 1] for i in range(d["n_out"])]
    pad = toks[2 * d["n_out"]: 2 * ((n_gen + 3) // 4) * 4]
    d["pad_zero"] = all(x == 0 for x in pad)
    d["guard_untouched"] = all(x == 0xDEADBEEF for x in w[-8:])
    return d


def build(hbm):
    exe = os.path.join("build", f"u55c_kernel{'_hbm' if hbm else ''}.vvp")
    files = [l.strip() for l in open(os.path.join(ROOT, "rtl", "filelist.f")) if l.strip()]
    subprocess.run(["iverilog", "-g2012", "-Irtl/common", "-Iu55c/kernel/rtl", "-s", "tb_u55c_kernel", "-o", exe]
                   + (["-DKV_HBM_TB"] if hbm else []) + files + SRC, cwd=ROOT, check=True, capture_output=True)
    return exe


def check_call(d, ids, n_gen, mode, flags):
    ref = C.reference(ids, n_gen, mode)[0]
    exp = I.expected_traffic(mode, len(ids), n_gen)
    checks = {
        "magic": d["magic"] == 0x53534B56, "status_ok": d["status"] == 0, "n_out": d["n_out"] == n_gen,
        "mode_echo": d["mode"] == mode, "tokens_match_reference": d["tokens"] == ref,
        "token_cycles_increasing": all(a < b for a, b in zip(d["token_cycles"], d["token_cycles"][1:])),
        "kv_words_wr": d["kv_words_wr"] == exp["kv_words_wr"], "kv_words_rd": d["kv_words_rd"] == exp["kv_words_rd"],
        "kv_logical_wr": d["kv_logical_wr"] == exp["kv_logical_wr"],
        "padding_zero": d["pad_zero"], "guard_beat_untouched": d["guard_untouched"],
        "load_cycles": (d["c_load"] > 38764) if flags & 1 else (d["c_load"] < 1000),
    }
    return checks, ref


def run_variant(hbm, pa, pb, ma, mb, n_gen, lat, ids):
    exe = build(hbm)
    tag = "hbm" if hbm else "bram"
    for p, v in ids.items():
        with open(os.path.join(TMP, f"p{p}.hex"), "w") as f:
            f.write("".join(f"{i:04x}\n" for i in v))
    o1, o2 = os.path.join(TMP, f"{tag}_out1.txt"), os.path.join(TMP, f"{tag}_out2.txt")
    with open(os.path.join(TMP, f"{tag}.log"), "w") as lf:
        subprocess.run(["vvp", "-n", exe, f"+prompt=logs/u55c/p{pa}.hex", f"+n_prompt={len(ids[pa])}",
                        f"+n_gen={n_gen}", f"+mode={ma}", f"+prompt2=logs/u55c/p{pb}.hex",
                        f"+n_prompt2={len(ids[pb])}", f"+mode2={mb}", f"+lat={lat}",
                        f"+out1=logs/u55c/{tag}_out1.txt", f"+out2=logs/u55c/{tag}_out2.txt"],
                       cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, check=True)
    tb_pass = "RESULT PASS" in open(os.path.join(TMP, f"{tag}.log")).read()
    res = {"variant": tag, "testbench_protocol_checks": tb_pass, "calls": []}
    ok = tb_pass
    for path, p, m, fl in ((o1, pa, ma, 1), (o2, pb, mb, 0)):
        d = parse(path, n_gen)
        checks, ref = check_call(d, ids[p], n_gen, m, fl)
        ok = ok and all(checks.values())
        res["calls"].append({"prompt": p, "mode": m, "flags": fl, "tokens": d["tokens"], "reference": ref,
                             "checks": checks, "c_kernel": d["c_kernel"], "c_load": d["c_load"],
                             "c_total": d["c_total"], "kv_rd_stall": d["kv_rd_stall"]})
    res["pass"] = ok
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_gen", type=int, default=4)
    ap.add_argument("--lat", type=int, default=64)
    a = ap.parse_args()
    os.makedirs(TMP, exist_ok=True)
    tok = M.tokenizer()                       # tokenize once (transformers' lazy imports are not thread safe)
    ids = {p: M.encode(tok, M.PROMPTS[p]) for p in (1, 5)}
    with cf.ThreadPoolExecutor(2) as ex:
        futs = [ex.submit(run_variant, False, 1, 5, 0, 3, a.n_gen, a.lat, ids),
                ex.submit(run_variant, True, 1, 5, 2, 5, a.n_gen, a.lat, ids)]
        results = [f.result() for f in futs]
    for r in results:
        print(r["variant"], "PASS" if r["pass"] else "FAIL",
              [(c["mode"], c["tokens"], {k: v for k, v in c["checks"].items() if not v}) for c in r["calls"]])
    json.dump(results, open(os.path.join(M.RESULTS_DIR, "u55c_kernel_sim.json"), "w"), indent=1)
    sys.exit(0 if all(r["pass"] for r in results) else 1)


if __name__ == "__main__":
    main()
