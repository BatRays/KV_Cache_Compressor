"""Simulate the synthetic-benchmark Vitis kernel (ss_kvbench_kernel) for all KV modes and check
its result buffers: magic, echoed arguments, attention outputs bit-exact vs kvbench_reference.py,
KV write traffic vs the analytic value, untouched guard beat. RTL simulation only (synthetic data).
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import kv_quantization as KV  # noqa: E402
import kvbench_reference as KB  # noqa: E402
import ssmodel as M  # noqa: E402

ROOT = M.ROOT


def parse(path):
    w = [int(l) for l in open(path)]
    u64 = lambda i: w[i] | (w[i + 1] << 32)
    d = {"magic": w[0], "n_ctx": w[1], "mode": w[2], "seed": w[3], "c_fill": w[4], "c_attn": w[5], "c_kpass": w[6],
         "c_vpass": w[7], "kv_words_rd": u64(8), "kv_rd_bursts": u64(10), "kv_words_wr": u64(12), "kv_bytes_wr": u64(14),
         "kv_logical_wr": u64(16), "kv_logical_rd": u64(18), "kv_rd_stall": u64(20), "kv_comp_cycles": u64(22),
         "kv_append_cycles": u64(24), "kv_phys_bytes": w[26], "c_kernel": w[27]}
    o = []
    for b in range(4, 8):
        for j in range(8):
            x = w[8 * b + j]
            o += [x & 0xFFFF, x >> 16]
    d["o"] = [v - 65536 if v >= 32768 else v for v in o]
    d["guard_untouched"] = all(x == 0xDEADBEEF for x in w[64:72])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64); ap.add_argument("--lat", type=int, default=64)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "logs", "u55c"), exist_ok=True)
    files = [l.strip() for l in open(os.path.join(ROOT, "rtl", "filelist.f")) if l.strip()]
    subprocess.run(["iverilog", "-g2012", "-Irtl/common", "-Iu55c/kernel/rtl", "-s", "tb_kvbench_kernel", "-o",
                    "build/kvbench_kernel.vvp"] + files + ["u55c/kernel/rtl/ss_axi_engines.sv",
                    "u55c/kernel/rtl/ss_kvbench_kernel.sv", "u55c/kernel/tb/tb_kvbench_kernel.sv"],
                   cwd=ROOT, check=True, capture_output=True)
    log = subprocess.run(["vvp", "-n", "build/kvbench_kernel.vvp", f"+n={a.n}", f"+lat={a.lat}", f"+seed={a.seed}",
                          "+out_prefix=logs/u55c/kvbench_m"], cwd=ROOT, capture_output=True, text=True).stdout
    ok_all = "RESULT PASS" in log
    rows = []
    for m in range(7):
        d = parse(os.path.join(ROOT, "logs", "u55c", f"kvbench_m{m}.txt"))
        lay = KV.CacheLayout(m)
        kc, vc = lay.codec[0], lay.codec[1]
        exp_wr = a.n * (KV.DATA_WORDS[kc] + KV.DATA_WORDS[vc] + (KV.META_BYTES[kc] > 0) + (KV.META_BYTES[vc] > 0))
        checks = {"magic": d["magic"] == 0x4B564247, "args_echo": (d["n_ctx"], d["mode"], d["seed"]) == (a.n, m, a.seed),
                  "o_bitexact": bool(np.array_equal(np.array(d["o"]), KB.expected(m, a.n, a.seed))),
                  "kv_words_wr": d["kv_words_wr"] == exp_wr, "guard_untouched": d["guard_untouched"]}
        ok_all &= all(checks.values())
        rows.append({"mode": m, "checks": checks, "c_attn": d["c_attn"], "kv_rd_stall": d["kv_rd_stall"],
                     "c_kernel": d["c_kernel"]})
        print(m, KV.MODE_NAMES[m], "PASS" if all(checks.values()) else "FAIL",
              {k: v for k, v in checks.items() if not v}, "c_attn", d["c_attn"])
    json.dump({"n": a.n, "lat": a.lat, "testbench_pass": "RESULT PASS" in log, "pass": ok_all, "modes": rows},
              open(os.path.join(M.RESULTS_DIR, "u55c_kvbench_kernel_sim.json"), "w"), indent=1)
    print("RESULT", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
