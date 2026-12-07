"""RTL-simulation benchmarks (Icarus Verilog). NOT FPGA measurements.

Model benchmark (the real pretrained SimpleStories model):
  for each KV mode and context C in --contexts: prompt = first (C - G) tokens of a held-out
  story, G generated tokens (greedy, on-chip loop). Records cycle counters (prefill, decode,
  per-unit), KV traffic counters, and checks the generated tokens against the bit-exact
  fixed-point reference. Cycle counts are data independent in this design; --determinism runs
  three different prompts at one context to demonstrate it.
Synthetic KV/attention benchmark (synthetic data, clearly labelled):
  ss_kvbench_top for each mode and n in --synth_n, with on-chip BRAM and with the AXI memory
  model (+lat cycles), outputs checked bit-exactly against kvbench_reference.py.

Writes results/bench_model.csv, results/bench_synthetic.csv (and .json with raw counters).
"""
import argparse
import concurrent.futures as cf
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import compare_outputs as C  # noqa: E402
import kv_quantization as KV  # noqa: E402
import kvbench_reference as KB  # noqa: E402
import ssmodel as M  # noqa: E402

ROOT = M.ROOT
TMP = os.path.join(ROOT, "logs", "bench")
CLOCK_MHZ = 300.0     # nominal target clock used only to convert cycles to time; not a measured Fmax


def files():
    return [l.strip() for l in open(os.path.join(ROOT, "rtl", "filelist.f")) if l.strip()]


def build():
    os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
    subprocess.run(["iverilog", "-g2012", "-Irtl/common", "-s", "tb_model", "-o", "build/bench_model.vvp"] + files()
                   + ["tb/end_to_end/tb_model.sv"], cwd=ROOT, check=True, capture_output=True)
    subprocess.run(["iverilog", "-g2012", "-Irtl/common", "-s", "tb_kvbench", "-o", "build/bench_kv_bram.vvp"] + files()
                   + ["tb/integration/tb_kvbench.sv"], cwd=ROOT, check=True, capture_output=True)
    subprocess.run(["iverilog", "-g2012", "-DSS_BENCH_AXI", "-Irtl/common", "-s", "tb_kvbench", "-o",
                    "build/bench_kv_axi.vvp"] + files() + ["tb/integration/tb_kvbench.sv"], cwd=ROOT, check=True,
                   capture_output=True)


def story_ids(n_needed, story=0):
    from datasets import load_dataset
    ds = load_dataset("SimpleStories/SimpleStories", split="test")
    tok = M.tokenizer()
    ids = []
    i = story
    while len(ids) < n_needed:                       # concatenate stories (separated by [EOS]) if needed
        ids += M.encode(tok, ds[i]["story"]) + [M.Cfg.eos_id]
        i += 1
    return ids[:n_needed]


def model_run(tag, ids, n_gen, mode):
    pf = os.path.join(TMP, f"{tag}.hex")
    with open(pf, "w") as f:
        f.write("".join(f"{i:04x}\n" for i in ids))
    out = os.path.join(TMP, f"{tag}_out.txt")
    t0 = time.time()
    with open(os.path.join(TMP, f"{tag}.log"), "w") as lf:
        subprocess.run(["vvp", "-n", "build/bench_model.vvp", f"+prompt={pf}", f"+n_prompt={len(ids)}",
                        f"+n_gen={n_gen}", f"+mode={mode}", f"+out={out}"], cwd=ROOT, stdout=lf,
                       stderr=subprocess.STDOUT, check=True)
    r = C.parse_out(out)
    ref = C.reference(ids, n_gen, mode)[0]
    tc = r["token_cycles"]
    dec = np.diff(tc) if len(tc) > 1 else np.array([0])
    return {"tag": tag, "mode": mode, "mode_name": KV.MODE_NAMES[mode], "context": len(ids) + n_gen,
            "n_prompt": len(ids), "n_gen": n_gen, "tokens_match_reference": r["tokens"] == ref,
            "prefill_cycles": r["c_prefill"], "decode_cycles_per_token": float(np.mean(dec)),
            "decode_cycles_last_token": int(dec[-1]), "total_cycles": r["c_total"],
            "mvu_cycles": r["c_mvu"], "logits_cycles": r["c_logits"], "attn_cycles": r["c_attn"],
            "append_cycles": r["c_append"], "norm_cycles": r["c_norm"], "rope_cycles": r["c_rope"],
            "swiglu_cycles": r["c_swiglu"], "emb_cycles": r["c_emb"],
            "kv_words_rd": r["kv_words_rd"], "kv_rd_bursts": r["kv_rd_bursts"], "kv_words_wr": r["kv_words_wr"],
            "kv_bytes_rd": 16 * r["kv_words_rd"], "kv_bytes_wr": r["kv_bytes_wr"], "kv_logical_rd": r["kv_logical_rd"],
            "kv_logical_wr": r["kv_logical_wr"], "kv_rd_stall": r["kv_rd_stall"], "kv_comp_cycles": r["kv_comp_cycles"],
            "kv_append_cycles": r["kv_append_cycles"], "kv_phys_bytes": r["kv_phys_bytes"],
            "kv_logical_bytes_at_context": KV.CacheLayout(mode).logical_bytes(len(ids) + n_gen - 1),
            "tokens_per_s_at_nominal_clock": CLOCK_MHZ * 1e6 / float(np.mean(dec)) if len(tc) > 1 else None,
            "sim_seconds": round(time.time() - t0, 1)}


def synth_run(mem, mode, n, lat=80, seed=12345):
    tag = f"syn_{mem}_m{mode}_n{n}"
    out = os.path.join(TMP, f"{tag}.txt")
    exe = "build/bench_kv_axi.vvp" if mem == "axi" else "build/bench_kv_bram.vvp"
    args = ["vvp", "-n", exe, f"+mode={mode}", f"+n={n}", f"+seed={seed}", f"+out={out}"] + ([f"+lat={lat}"] if mem == "axi" else [])
    t0 = time.time()
    with open(os.path.join(TMP, f"{tag}.log"), "w") as lf:
        subprocess.run(args, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, check=True)
    d = {l.split()[0]: l.split()[1:] for l in open(out)}
    o = np.array([int(x) for x in d["o"]])
    exact = bool(np.array_equal(o, KB.expected(mode, n, seed)))
    g = lambda k: int(d[k][0])
    return {"SYNTHETIC_DATA": True, "memory": "BRAM (on-chip)" if mem == "bram" else f"AXI model, {lat}-cycle read latency",
            "mode": mode, "mode_name": KV.MODE_NAMES[mode], "n_ctx": n, "output_bitexact": exact,
            "attn_cycles": g("c_attn"), "kpass_cycles": g("c_kpass"), "vpass_cycles": g("c_vpass"),
            "fill_cycles": g("c_fill"), "append_cycles_per_vector": g("kv_append_cycles") / (2 * n),
            "kv_bytes_rd": 16 * g("kv_words_rd"), "kv_rd_bursts": g("kv_rd_bursts"), "kv_logical_rd": g("kv_logical_rd"),
            "kv_rd_stall": g("kv_rd_stall"), "kv_phys_bytes": g("kv_phys_bytes"), "sim_seconds": round(time.time() - t0, 1)}


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", type=int, nargs="+", default=list(range(7)))
    ap.add_argument("--contexts", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    ap.add_argument("--gen", type=int, default=8)
    ap.add_argument("--synth_n", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--lat", type=int, default=80)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--skip_model", action="store_true"); ap.add_argument("--skip_synth", action="store_true")
    ap.add_argument("--no_determinism", action="store_true")
    a = ap.parse_args()
    os.makedirs(TMP, exist_ok=True); os.makedirs(M.RESULTS_DIR, exist_ok=True)
    build()
    jobs = []
    if not a.skip_model:
        base = story_ids(max(a.contexts))
        for m in a.modes:
            for c in a.contexts:
                jobs.append(("model", (f"model_m{m}_c{c}", base[:c - a.gen], a.gen, m)))
            if not a.no_determinism:
                for s in (1, 2):
                    alt = story_ids(64, story=10 * s)
                    jobs.append(("model", (f"model_m{m}_c64_s{s}", alt[:64 - a.gen], a.gen, m)))
    if not a.skip_synth:
        for m in a.modes:
            for n in a.synth_n:
                jobs.append(("synth", ("bram", m, n, a.lat)))
                jobs.append(("synth", ("axi", m, n, a.lat)))
    # longest jobs first
    jobs.sort(key=lambda j: -(j[1][1].__len__() if j[0] == "model" else j[1][2] / 40))
    model_rows, synth_rows = [], []
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(model_run if k == "model" else synth_run, *args): (k, args) for k, args in jobs}
        for f in cf.as_completed(futs):
            k, args = futs[f]
            try:
                r = f.result()
            except Exception as e:                     # report, keep going
                print("FAILED", k, args[0] if k == "model" else args, e, flush=True); continue
            (model_rows if k == "model" else synth_rows).append(r)
            print(k, {x: r[x] for x in list(r)[:8]}, flush=True)
    if model_rows:
        model_rows.sort(key=lambda r: (r["mode"], r["context"], r["tag"]))
        write_csv(os.path.join(M.RESULTS_DIR, "bench_model.csv"), model_rows)
        json.dump(model_rows, open(os.path.join(M.RESULTS_DIR, "bench_model.json"), "w"), indent=1)
    if synth_rows:
        synth_rows.sort(key=lambda r: (r["memory"], r["mode"], r["n_ctx"]))
        write_csv(os.path.join(M.RESULTS_DIR, "bench_synthetic.csv"), synth_rows)
        json.dump(synth_rows, open(os.path.join(M.RESULTS_DIR, "bench_synthetic.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
