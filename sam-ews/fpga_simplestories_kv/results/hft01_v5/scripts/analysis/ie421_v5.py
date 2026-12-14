"""Analyze the two supplied V5 hardware traces locally. Python 3.10+, standard library.

Run anywhere with the original package layout.
    python ie421_v5.py
    python ie421_v5.py --prompt 33 --algorithm 2
    python ie421_v5.py --export
Use --raw DIR to locate both archives. The script reads the archive
in memory. Optional exports go to a fresh temporary folder.

Sources: BatRays/KV_Cache_Compressor commit 57784df and V5 long retry de5qbtwb.
The host in u55c/host/host.cpp computes live bytes from the storage layout.
See rtl/transformer/ss_core.sv for the hardware cycle counters.
"""
import argparse
import csv
import hashlib,math
import json
import statistics as stats
import tempfile
from pathlib import Path
from zipfile import ZipFile, BadZipFile

ZIP_NAME = "IE421_HFT01_V5_Raw.zip"
LONG_NAME = "IE421_HFT01_V5_Long_Raw.zip"
SHORT_SHA = "50836625f3de89af129eceeb681ff62f30846629e6dfd643c789e60b38621e17"
LONG_SHA = "982a48f912f6f6830e576313e4a71653d003d02345e0f1b61ec40ecc5fe07393"
MODEL_SHA = "33eede80d46e71d2037cf6ae8ebb9203d8224aa26cc0e9e190766c4a9b02a507"
HOST_SHA = "3ab1f8bd3989a166e296965e58244f062369e288a82a765ce3aa6738ce1795ca"
ORDER = [0,6,4,7,5,1,2,3]
BINARY_SHA = "a796feefa5b208588db355310dd65483e8c0358b0aa6b70f5ab855f201f5f439"
PROMPTS = (9, 32, 33, 64, 65, 128, 129, 225, 353, 481)
# Algorithm numbers and hardware mode numbers differ. A8 and A9 use the manifest.
FIXED = {1: 0, 2: 4, 3: 5, 4: 1, 5: 2, 6: 6, 7: 7}
NAMES = {1: "INT16", 2: "K4/V4 exact sym", 3: "K4/V4 exact asym",
         4: "K4/V4 pow2 sym", 5: "K8/V4 pow2 asym", 6: "PCA24 16-bit",
         7: "PCA24 8-bit", 8: "Universal policy", 9: "Dynamic policy"}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify_row(row, plan, mode, name):
    """Each implementation has its own reference sequence, including INT16."""
    check(row["kernel"] == "ss_llm_grouped" and row["source"] == "U55C hardware"
          and row["magic_ok"] == 1 and row["status"] == 0, name + " host status")
    check(row["prompt"] == plan["ids"] and row["n_prompt"] == len(plan["ids"])
          and row["n_out"] == plan["gen"] == len(row["tokens"]) == 32, name + " length")
    check(row["tokens"] == plan["expected"][str(mode)], name + " reference mismatch")
    check(row["c_total"] == row["c_prefill"] + row["c_decode"]
          and row["c_decode"] > 0 and row["kv_live_bytes"] > 0, name + " counters")
    ts = row["token_cycles"]
    check(len(ts) == 32 and all(b > a for a,b in zip(ts, ts[1:])), name + " timestamps")


def summarize(rows, mhz, baseline):
    """Start here to see the math. rows contains five runs after one warm-up."""
    def med(key):
        return stats.median(r[key] for r in rows)
    hz = mhz * 1_000_000
    cycles_per_ms = hz / 1000
    cycles = med("c_total")
    live = med("kv_live_bytes")
    generated = med("n_out")
    # Prefill produces the first output. Decode therefore produces 31 more tokens.
    decoding = generated - 1
    decode_tps = decoding * hz / med("c_decode")
    savings_pct = 100 * (1 - live / baseline["live_bytes"])
    core_ratio = cycles / baseline["core_cycles"]  # above 1 means slower
    stamps = rows[0]["token_cycles"]
    gaps = [b-a for a, b in zip(stamps, stamps[1:])]
    return dict(prompt=med("n_prompt"), mode=med("mode"), format=rows[0]["mode_name"],
                measured=len(rows), clock_mhz=mhz, generated=generated,
                cache_positions=med("n_prompt")+decoding,
                live_bytes=live, saved_pct=savings_pct, reserved_bytes=med("kv_phys_bytes"),
                core_cycles=cycles, core_ms=cycles/cycles_per_ms, core_ratio=core_ratio,
                prefill_ms=med("c_prefill")/cycles_per_ms,
                decode_ms=med("c_decode")/cycles_per_ms, decode_tps=decode_tps,
                append_ms=med("c_append")/cycles_per_ms,
                attention_ms=med("c_attn")/cycles_per_ms,
                host_ms=med("host_run_ms"), host_min_ms=min(r["host_run_ms"] for r in rows),
                host_max_ms=max(r["host_run_ms"] for r in rows),
                host_output_tps=generated*1000/med("host_run_ms"),
                int16_sequence_match=rows[0]["tokens"] == baseline["tokens"],
                max_token_gap_ms=max(gaps)/cycles_per_ms)


def analyze(folder):
    modes,algos=[],[]
    for f,sha,ns in [(ZIP_NAME,SHORT_SHA,PROMPTS[:7]),(LONG_NAME,LONG_SHA,PROMPTS[7:])]:
        path=folder/f
        check(hashlib.sha256(path.read_bytes()).hexdigest()==sha,'Archive hash mismatch '+f)
        a,b=archive_rows(path,ns)
        modes.extend(a)
        algos.extend(b)
    check(len(modes)==len(set((x['prompt'],x['mode']) for x in modes))==80,'Incorrect groups')
    return modes,algos

def archive_rows(path,lengths):
    """Return one record per physical format and one per algorithm for each prompt."""
    modes, algorithms = [], []
    with ZipFile(path) as archive:
        check(len(archive.namelist())==len(set(archive.namelist())) and archive.testzip() is None,'Invalid archive')
        meta = json.loads(archive.read("manifest.json"))
        clocks = json.loads(archive.read("clocks.json"))
        check(meta["host_sha256"]==HOST_SHA and meta["model_sha256"]==MODEL_SHA
              and meta["board"]=="0000:83:00.1", "Deployment differs")
        check(meta["binary_sha256"] == BINARY_SHA, "Expected the V5 hardware image.")
        check((meta["warmups_per_mode"], meta["measured"]) == (1,5), "Unexpected repeats.")
        cases = sorted(meta["cases"].items(), key=lambda item: len(item[1]["ids"]))
        check(tuple(len(q["ids"]) for _,q in cases) == lengths, "Unexpected prompts.")
        for case, plan in cases:
            case="p"+case if case.isdigit() else case
            mhz = clocks[case]
            check(mhz == 100, case + " unexpected clock")
            data = archive.read("host-output/" + case + ".stdout")
            records = [json.loads(line) for line in data.splitlines() if line.strip()]
            check(len(records) == 48, case + " expected 8 modes x 6 runs")
            k=(3*PROMPTS.index(len(plan['ids'])))%8
            seq=ORDER[k:]+ORDER[:k]
            for j,r in enumerate(records):
                check((r['mode'],r['repeat'],r['flags'])==(seq[j//6],j%6,int(j==0)),case+' run order')
                check(0<r['c_prefill'] and math.isfinite(r['host_run_ms']) and
                      0<r['host_run_ms'] and r['kv_phys_bytes']==1047488,case+' counter')
            groups = {}
            for mode in range(8):
                block = [r for r in records if r["mode"] == mode]
                check(sorted(r["repeat"] for r in block) == list(range(6)),
                      case + " missing or repeated measurement")
                for r in block:
                    verify_row(r, plan, mode, case)
                    check(r["mode_name"] == meta["formats"][mode], case + " mode mismatch")
                groups[mode] = [r for r in block if r["repeat"] != 0]
            base = groups[0]
            baseline = dict(live_bytes=stats.median(r["kv_live_bytes"] for r in base),
                            core_cycles=stats.median(r["c_total"] for r in base),
                            tokens=base[0]["tokens"])
            by_mode = {i: summarize(block, mhz, baseline) for i,block in groups.items()}
            modes.extend(by_mode.values())
            for a in range(1,10):
                if a in FIXED:
                    mode, route = FIXED[a], "fixed"
                else:
                    choice = plan["selection"][str(a)]
                    mode, route = choice["mode"], choice["route"]
                # Offline policy choices reuse the measured mode. Do not count them twice.
                algorithms.append(dict(algorithm=a, name=NAMES[a], route=route, **by_mode[mode]))
    return modes, algorithms


def show(modes, algorithms, prompt, selected):
    print(f"Verified {len(modes)} groups, {sum(r['measured'] for r in modes)} timed runs.")
    print("V5 on hft01, 100 MHz. Each group excludes repeat 0. Times use medians.")
    print(f"\n{prompt} prompt tokens, 32 outputs. A1 is the grouped INT16 reference.")
    print("ID    Format           Mode  Live bytes   Saved   Core ms  Decode tok/s  Host ms")
    current = {r["algorithm"]:r for r in algorithms if r["prompt"] == prompt}
    for a,r in current.items():
        print(f"A{a}    {r['name']:<17} M{r['mode']} {r['live_bytes']:>11,}"
              f" {r['saved_pct']:>6.2f}% {r['core_ms']:>9.3f}"
              f" {r['decode_tps']:>13.2f} {r['host_ms']:>8.3f}")
    print("A8 and A9 reuse the selected mode. Selection time is excluded.")
    r, b = current[selected], current[1]
    print(f"\nA{selected} versus A1 at {prompt} prompt tokens")
    print(f"  Live saving = 100 * (1 - {r['live_bytes']} / {b['live_bytes']}) = {r['saved_pct']:.2f}%")
    print(f"  Core time = {r['core_cycles']:,} cycles / 100,000 cycles per ms = {r['core_ms']:.5f} ms")
    print(f"  Prefill through output 1 = {r['prefill_ms']:.5f} ms")
    print(f"  Decode = 31 outputs / {r['decode_ms']/1000:.8f} s = {r['decode_tps']:.2f} tokens/s")
    print(f"  Core time / A1 = {r['core_ratio']:.3f}x. A larger value is slower.")
    print(f"  Host launch through wait = {r['host_ms']:.4f} ms for all 32 outputs")
    print(f"  Host rate including prefill = {r['host_output_tps']:.2f} outputs/s")
    print(f"  Attention = {r['attention_ms']:.4f} ms, append = {r['append_ms']:.4f} ms")
    print(f"  Shared cache arrays = {r['reserved_bytes']:,} bytes. Live bytes follow the host layout.")
    print(f"\nA{selected} across prompts. Prompt lengths have equal weight.")
    series = [x for x in algorithms if x["algorithm"] == selected]
    for x in series:
        print(f"  {x['prompt']:>3} tokens   M{x['mode']}   {x['saved_pct']:6.2f}% saved"
              f"    {x['core_ratio']:6.3f}x core time    {x['decode_tps']:8.2f} decode tok/s")
    print(f"  Mean saving = {stats.mean(x['saved_pct'] for x in series):.2f}%")
    print(f"  Full output sequences identical to A1 = {sum(x['int16_sequence_match'] for x in series)}/{len(series)}.")
    print("Sequence agreement is a diagnostic. Quality needs a separate held-out evaluation.")


def main():
    p=argparse.ArgumentParser(description="Read captured IE421 V5 measurements offline.")
    p.add_argument("--raw",type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument("--prompt",type=int,choices=PROMPTS,default=481)
    p.add_argument("--algorithm",type=int,choices=range(1,10),default=5)
    p.add_argument("--export",action="store_true",help="Save two CSV tables in a temporary folder")
    args=p.parse_args()
    try:
        source=args.raw
        print("Reading",source)
        modes,algorithms=analyze(source)
        show(modes, algorithms, args.prompt, args.algorithm)
        if args.export:
            folder=Path(tempfile.mkdtemp(prefix="ie421_v5_"))
            for name,records in (("hardware_modes", modes),("algorithm_comparison",algorithms)):
                with (folder/(name+".csv")).open("w",newline="",encoding="utf-8") as f:
                    writer=csv.DictWriter(f,fieldnames=list(records[0]))
                    writer.writeheader()
                    writer.writerows(records)
            print("\nTables saved to",folder)
    except (OSError, ValueError, KeyError, BadZipFile) as err:
        p.error(str(err))


if __name__=="__main__":
    main()
