#!/usr/bin/env python3
"""Run all seven V5 workloads on the U55C at hft01.

Each invocation writes a new directory and ZIP under build/u55c.
See docs/u55c_deployment.md for the host build and reference image.
"""
import argparse
import time
import zipfile
from statistics import median
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from gauresh_board import FORMATS

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/u55c"
HOST = ROOT / "u55c/host/ss_host"
MODEL = ROOT / "weights/quant/model_image.bin"
PLAN = ROOT / "test_vectors/gauresh_u55c_plan.json"
BDF = "0000:83:00.1"
X_HASH = "a796feefa5b208588db355310dd65483e8c0358b0aa6b70f5ab855f201f5f439"
W_HASH = "33eede80d46e71d2037cf6ae8ebb9203d8224aa26cc0e9e190766c4a9b02a507"
VECTORS = ROOT / "test_vectors/u55c_v5_cases.json"
ALG_MODES = [0, 4, 5, 1, 2, 6, 7, 2, 3]
CASES = json.loads(VECTORS.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_inputs(binary, expected_sha256):
    for path, expected in ((binary, expected_sha256), (MODEL, W_HASH)):
        if digest(path) != expected:
            raise ValueError("Unexpected SHA-256 for " + str(path))
    if not os.access(HOST, os.X_OK):
        raise ValueError("Missing executable " + str(HOST))
    p = json.loads(PLAN.read_text())
    if [len(q["ids"]) for q in CASES.values()] != [9, 32, 33, 64, 65, 128, 129]:
        raise ValueError("Expected all seven V5 workloads in benchmark order")
    for name, q in CASES.items():
        if q["gen"] != 32 or any(len(q["expected"][str(m)]) != 32 for m in range(8)):
            raise ValueError("Incomplete token references in " + name)
        if q["selection"]["8"]["mode"] != 2 or q["selection"]["9"]["mode"] not in (2, 3):
            raise ValueError("Invalid policy mode in " + name)
    orig = CASES["sun09"]
    jobs = sorted(p["jobs"], key=lambda j: j["algorithm"])
    if (p["kernel"] != "ss_llm_grouped" or p["prompt"] != orig["ids"] or
            p["n_gen"] != orig["gen"] or len(jobs) != 9):
        raise ValueError("Reference plan does not match the original nine jobs")
    for n,(j,m) in enumerate(zip(jobs, ALG_MODES), 1):
        if (j["algorithm"],j["mode"],j["format"],j["expected"]) != (
                n,m,FORMATS[m],orig["expected"][str(m)]):
            raise ValueError("Unexpected original reference for algorithm "+str(n))
    if os.environ.get("XCL_EMULATION_MODE"):
        raise ValueError("XCL_EMULATION_MODE is set. This check requires physical hardware.")
    if not shutil.which("xrt-smi"):
        raise ValueError("First run source /opt/xilinx/xrt/setup.sh")


def examine(folder, label, *options):
    p = subprocess.run(["xrt-smi","examine",*options], text=True, capture_output=True,timeout=20)
    (folder/(label+".txt")).write_text(p.stdout+p.stderr)
    if p.returncode:
        raise ValueError("XRT examine failed. See "+label+".txt")
    return p.stdout


def device_check(folder):
    devices = examine(folder, "devices")
    bdfs = re.findall(r"\[([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.\d)\]", devices)
    if bdfs != [BDF] or "xilinx_u55c_gen3x16_xdma_base_3" not in devices:
        raise ValueError("Expected a single U55C at "+BDF+". Check devices.txt before selecting a device.")
    status = examine(folder, "before", "--device",BDF,"--report","dynamic-regions")
    if not re.search(r"Device Status\s*:\s*HEALTHY",status):
        raise ValueError("Device health requires review. See before.txt")
    for line in status.splitlines():
        if re.match(r"\s*\|\s*\d+\s*\|",line) and "(IDLE)" not in line:
            raise ValueError("A compute unit may be in use. See before.txt")


def check_one(row, q, mode, rep, first):
    required = dict(source="U55C hardware", kernel="ss_llm_grouped", mode=mode,
                    mode_name=FORMATS[mode], repeat=rep, magic_ok=1, status=0,
                    prompt=q["ids"], n_prompt=len(q["ids"]), n_out=q["gen"],
                    flags=int(first))
    for k,v in required.items():
        if row.get(k) != v:
            return "invalid "+k
    got = row.get("tokens")
    if not isinstance(got,list) or len(got)!=q["gen"]:
        return "invalid token count"
    for i,(actual,expected) in enumerate(zip(got,q["expected"][str(mode)]),1):
        if actual != expected:
            return f"token {i}, expected {expected}, got {actual}"
    stamps = row.get("token_cycles",[])
    if len(stamps)!=q["gen"] or any(a>=b for a,b in zip(stamps,stamps[1:])):
        return "invalid token timestamps"
    return ""


MEASURED = 5
REPEATS = MEASURED+1
README = """SimpleStories U55C V5 benchmark
--------------------------------
The runner starts each workload from scratch in a new folder. If the host stops printing results for 90 seconds the test stops.
Partial output is kept for diagnosis and excluded from the comparison.
Hardware target: U55C ss_llm_grouped, DATA_CLK 100 MHz. SHA-256 hashes and
actual token IDs are in manifest.json. The original 9-token workload is
followed by synthetic sequences built by joining the committed token ID
lists for prompts 4 to 7. The associated text blocks were joined with
newlines for the offline policy decisions. The longer cases are controlled
workloads for performance measurement. All cases generate 32 tokens
with greedy decoding and no early stopping. Final cache length is prompt
length + 31. Length pairs straddle completed groups of 32 key vectors.

References were generated offline with the SimpleStories fixed-point
model, NumPy implementations of the scalar cache equations and the
BoardPCACache projection model from commit 27c12e4. All original nine
sequences agree with the board test plan. Matching each mode's own
reference tests implementation correctness. Quality relative to INT16
requires separate evaluation. XRT clock, output headers, timestamps and all tokens are checked.

Each measured point is a specific prompt and hardware mode. The C++ host
loads the weights on its first call per prompt. One call per mode is
discarded for warm-up and 5 repeated calls per mode are measured with
weights resident. Mode order rotates by prompt. Repetitions are paired
measurements on the same workload.
See raw.jsonl for all rows, including warm-ups and any failures.
modes.csv contains independent hardware format results. algorithms.csv
looks up the same measurements by format for all nine algorithms. Never
sum those rows as if they represented separate experiments. Algorithms 8
and 9 use offline selections from the repository policies. Policy selection
time is excluded. A repeated prompt may be classified as retrieval by
the policy even though it does not test retrieval accuracy.

All aggregate times use medians over the five measured runs. Core time
comes from c_total. Prefill (c_prefill) includes generation of token 1.
Decode tokens/s = 31 * DATA_CLK_Hz / median(c_decode). The core speedup
is median INT16 c_total / median mode c_total at matched prompt length.
Host timing covers the XRT kernel launch through wait, excluding device
programming, host buffer setup and output sync. No full service latency
or board energy measurement is implied. The c_kernel counter is a snapshot
in the output header. For variability, host min and max are included.
Live KV bytes are a host calculation using valid values, metadata, sealed
keys and any open raw keys. Live KV saving is relative to the same
workload in INT16. The hardware counter kv_phys_bytes is the declared
storage of the shared cache including both datapaths. It excludes basis
ROM. It is not measured BRAM utilization or HBM traffic.
"""

def save_csv(path, rows):
    if not rows:
        return
    with path.open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def inspect_clock(d, name):
    report=examine(d,name+"-platform","--device",BDF,"--report","platform")
    clock=re.search(r"DATA_CLK[^\n:]*:\s*([0-9.]+)\s*MHz",report)
    if not clock or float(clock[1])!=100:
        raise ValueError("Could not verify 100 MHz DATA_CLK in "+name+"-platform.txt")
    return float(clock[1])


def statistics_for(name,m,rows):
    def field(key):
        return median(r[key] for r in rows)
    c=field("c_total")
    n=field("n_out")
    hosts=[r["host_run_ms"] for r in rows]
    return dict(case=name,prompt_tokens=field("n_prompt"),generated=n,
                final_cache_tokens=field("n_prompt")+n-1,mode=m,format=FORMATS[m],
                warm_runs=len(rows),clock_MHz=100,
                core_cycles=c,core_ms=c/100000,core_ms_min=min(r["c_total"] for r in rows)/100000,
                core_ms_max=max(r["c_total"] for r in rows)/100000,
                prefill_incl_first_ms=field("c_prefill")/100000,
                decode_ms=field("c_decode")/100000,
                decode_tokens_s=round((n-1)*100000000/field("c_decode"),3),
                kernel_cycles=field("c_kernel"),
                host_run_ms=field("host_run_ms"),host_min_ms=min(hosts),host_max_ms=max(hosts),
                kv_live_bytes=field("kv_live_bytes"),kv_phys_bytes=field("kv_phys_bytes"),
                kv_append_cycles=field("kv_append_cycles"),attn_cycles=field("c_attn"))


WATCHDOG = 90
WANTED = REPEATS * len(FORMATS)


def check_owner():
    """Don't compete with an existing benchmark or host under the same account."""
    ps = subprocess.run(["ps","-ww","-u",str(os.getuid()),"-o","pid=,comm=,args="],
                        check=True, text=True,capture_output=True,timeout=10)
    for line in ps.stdout.splitlines():
        parts=line.split(None,2)
        if len(parts)<3 or int(parts[0])==os.getpid():
            continue
        pid,comm,args=parts
        if comm=="ss_host" or (comm.startswith("python") and
               re.search(r"(?:benchmark_u55c_v5|IE421_V5_(?:benchmark|resume|restart|regression))\.py(?:\s|$)", args)):
            raise ValueError("Old job appears active (PID "+pid+"). No new board call. Check its original terminal.")


def lines_in(path):
    with path.open() as stream:
        return [s for s in stream if s.endswith("\n") and s.lstrip().startswith("{")]


def hint(sequence,n):
    if n>=WANTED:
        return "host shutdown"
    return "mode %d, repeat %d (zero-based)"%(sequence[n//REPEATS],n%REPEATS)


def stop_child(proc):
    # Limit cleanup to this one newly created subprocess. No card reset.
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=6)
        except subprocess.TimeoutExpired:
            raise ValueError("Host PID %d has not exited. Stop here and check it." % proc.pid)


def measure(d,name,cmd,sequence):
    target=d/(name+".stdout")
    errs=d/(name+".stderr")
    with target.open("x") as stdout, errs.open("x") as stderr:
        proc=subprocess.Popen(cmd,cwd=ROOT,stdout=stdout,stderr=stderr)
        changed=last_msg=time.monotonic()
        n=0
        print(f"  ss_host PID {proc.pid}. Waiting for {hint(sequence,n)}.",flush=True)
        try:
            while proc.poll() is None:
                now=time.monotonic()
                count=len(lines_in(target))
                if count!=n:
                    n=count
                    changed=last_msg=now
                    print(f"  {name} {n}/{WANTED} returned. Next is {hint(sequence,n)}.",flush=True)
                if now-changed>=WATCHDOG and proc.poll() is None:
                    raise ValueError(f"{name} stopped after {n}/{WANTED} rows. No new row in {WATCHDOG}s while waiting for {hint(sequence,n)}.")
                if now-last_msg>=10:
                    last_msg=now
                    print(f"  {name} {n}/{WANTED}, waiting {int(now-changed)}s for {hint(sequence,n)}.",flush=True)
                time.sleep(0.25)
        finally:
            if proc.poll() is None:
                stop_child(proc)
    raw=lines_in(target)
    if proc.returncode or len(raw)!=WANTED:
        raise ValueError(f"Host returned {proc.returncode} with {len(raw)} rows. See {errs}.")
    print(f"  {name} received all {WANTED} rows. Checking tokens and clock.", flush=True)
    return [json.loads(s) for s in raw],inspect_clock(d,name)


def collect(d, binary, expected_sha256):
    check_inputs(binary, expected_sha256)
    check_owner()
    config=dict(binary_sha256=expected_sha256,model_sha256=W_HASH,host_sha256=digest(HOST),
                board=BDF,formats=list(FORMATS),measured=MEASURED,warmups_per_mode=1,
                cases=CASES,run_type="fresh",no_progress_timeout_s=WATCHDOG)
    (d/"manifest.json").write_text(json.dumps(config,indent=2))
    (d/"README.txt").write_text(README)
    modes=[]
    algs=[]
    issues=[]
    clocks={}
    order=[0,6,4,7,5,1,2,3]
    with (d/"raw.jsonl").open("w") as out:
        for i,(name,q) in enumerate(CASES.items()):
            prompt=d/(name+".ids")
            prompt.write_text(" ".join(map(str,q["ids"]))+"\n")
            k=(3*i)%8
            sequence=order[k:]+order[:k]
            print(f"[{i+1}/{len(CASES)}] {len(q['ids'])} prompt tokens + {q['gen']} generated", flush=True)
            cmd=[str(HOST),"--kernel","ss_llm_grouped","--xclbin",str(binary),
                 "--model",str(MODEL),"--device","0","--prompt",str(prompt),
                 "--n_gen",str(q["gen"]),"--modes",",".join(map(str,sequence)),"--repeat",str(REPEATS)]
            check_owner()
            device_check(d)
            with (d/"history.txt").open("a") as h:
                print(time.strftime("%Y-%m-%dT%H:%M:%S%z"),name,"launch",sequence,file=h)
            rows,clocks[name]=measure(d,name,cmd,sequence)
            (d/"clocks.json").write_text(json.dumps(clocks,indent=2))
            with (d/"history.txt").open("a") as h:
                print(time.strftime("%Y-%m-%dT%H:%M:%S%z"),name,len(rows),"received rows",file=h)
            by_mode={}
            for j,row in enumerate(rows):
                m=sequence[j//REPEATS]
                rep=j%REPEATS
                err=check_one(row,q,m,rep,j==0)
                if not err:
                    for metric in ("c_total","c_prefill","c_decode","c_kernel","host_run_ms",
                                   "kv_live_bytes","kv_phys_bytes","kv_append_cycles","c_attn"):
                        if not isinstance(row.get(metric),(int,float)) or not 0<row[metric]<float("inf"):
                            err="invalid "+metric
                            break
                if not err and row["c_total"]!=row["c_prefill"]+row["c_decode"]:
                    err="inconsistent cycle counts"
                if err:
                    issues.append(f"{name} mode {m} repeat {rep}: {err}")
                row.update({"origin":"fresh","case":name,"warmup":rep==0,"verified":not err,"detail":err,
                            "clock_MHz":clocks[name],"expected_mode":m})
                print(json.dumps(row),file=out)
                by_mode.setdefault(m,[]).append(row)
            out.flush()
            stats={}
            for mode,block in by_mode.items():
                if all(r["verified"] for r in block):
                    stats[mode]=statistics_for(name,mode,block[1:])
            if 0 not in stats:
                print("  INT16 control failed. Excluding this workload.",flush=True)
                continue
            for m in sorted(stats):
                r=stats[m]
                r["core_speedup_vs_int16"]=round(stats[0]["core_cycles"]/r["core_cycles"],6)
                r["live_KV_saved_pct"]=round(100*(1-r["kv_live_bytes"]/stats[0]["kv_live_bytes"]),4)
                modes.append(r)
            for a in range(1,10):
                choice=q["selection"].get(str(a),dict(mode=ALG_MODES[a-1],route="fixed"))
                m=choice["mode"]
                if m in stats:
                    algs.append(dict(algorithm=a,route=choice["route"],**stats[m]))
            print("  Valid mode groups",str(len(stats))+"/8. DATA_CLK 100 MHz.",flush=True)
            save_csv(d/"modes.csv",modes)
            save_csv(d/"algorithms.csv",algs)
    if len(modes)!=8*len(CASES) or len(algs)!=9*len(CASES):
        issues.append("Incomplete comparison. Inspect raw.jsonl before interpreting results.")
    examine(d,"after","--device",BDF,"--report","dynamic-regions")
    lines=["V5 BENCHMARK COMPLETE" if not issues else "REVIEW REQUIRED",
           f"Valid format/workload groups {len(modes)}/{8*len(CASES)}",
           f"Measured runs in those groups {len(modes)*MEASURED} (warm-ups excluded)"]
    if not issues:
        lines.extend(["Original 9-token prompt, medians", "Mode    Core ms   Decode tok/s   Live KV bytes   KV saved %"])
        for r in modes:
            if r["case"]=="sun09":
                lines.append(f"{r['mode']:>4d} {r['core_ms']:>10.3f} {r['decode_tokens_s']:>14.2f} {r['kv_live_bytes']:>15} {r['live_KV_saved_pct']:>12.2f}")
    (d/"summary.txt").write_text("\n".join(lines+issues)+"\n")
    print("\n".join(lines+issues[:5]),flush=True)
    return 1 if issues else 0


def package(d):
    # Keep model, FPGA binary and system inventory out of the archive.
    target = d.with_suffix(".zip")
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("manifest.json","raw.jsonl","modes.csv","algorithms.csv","README.txt",
                     "summary.txt","clocks.json","history.txt","error.txt"):
            if (d/name).is_file():
                z.write(d/name,"benchmark/"+name)
        z.write(Path(__file__), "benchmark/benchmark_u55c_v5.py")
        z.write(VECTORS, "benchmark/" + VECTORS.name)
        for p in sorted(d.glob("*.stdout")):
            z.write(p, "host-output/"+p.name)
    print("Results ZIP",target,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="execute on the physical U55C")
    parser.add_argument("--xclbin", type=Path, default=BUILD / "ss_llm_grouped_hw.xclbin")
    parser.add_argument("--expected-sha256", default=X_HASH,
                        help="SHA-256 from the build machine. Defaults to the tested V5 image.")
    a=parser.parse_args()
    if not a.run:
        parser.print_help()
        return 0
    check_owner()
    BUILD.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="v5-benchmark-", dir=str(BUILD)))
    print("New results folder",d,flush=True)
    try:
        status = collect(d, a.xclbin.expanduser().resolve(), a.expected_sha256.lower())
    except (OSError,KeyError,ValueError,TypeError,subprocess.SubprocessError,KeyboardInterrupt) as e:
        msg="Interrupted by user." if isinstance(e,KeyboardInterrupt) else str(e)
        print("INCOMPLETE",msg,flush=True)
        (d/"error.txt").write_text(msg+"\n")
        status=2
    package(d)
    return status


if __name__=="__main__":
    try:
        sys.exit(main())
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
