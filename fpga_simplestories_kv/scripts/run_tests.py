"""Build and run every RTL testbench with Icarus Verilog and report a summary.

  python scripts/run_tests.py [--unit] [--integration] [--quick]

Unit tests: tb/unit/*.sv (self-checking; print 'RESULT PASS|FAIL name n/m').
Integration tests: full model (tb/end_to_end/tb_model.sv) for several prompts and every KV
mode, compared bit-exactly (tokens, all traced intermediates, KV memory image) with the
python fixed-point reference via python/compare_outputs.py; plus the history-sensitivity
and cache-reuse tests (python/integration_checks.py).
Writes results/test_summary.json and logs/tests/*.log.
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
LOG = os.path.join(ROOT, "logs", "tests")
BUILD = os.path.join(ROOT, "build")


def rtl_files():
    with open(os.path.join(ROOT, "rtl", "filelist.f")) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


def sh(cmd, log, timeout=None):
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    return r.returncode, open(log).read()


def compile_tb(name, top_files, defines=(), exe=None):
    exe = exe or os.path.join(BUILD, f"{name}.vvp")
    top = os.path.splitext(os.path.basename(top_files[0]))[0]          # testbench module = file name
    cmd = (["iverilog", "-g2012", "-Irtl/common", "-Itb/unit", "-s", top, "-o", exe] + [f"-D{d}" for d in defines]
           + rtl_files() + top_files)
    rc, out = sh(cmd, os.path.join(LOG, f"{name}.compile.log"))
    if rc != 0:
        raise RuntimeError(f"compile failed for {name}:\n{out[-2000:]}")
    return exe


UNIT = [  # (name, tb file, defines, plusargs)
    ("divu", "tb_divu.sv", [], []),
    ("dot32_loop", "tb_dot32.sv", [], []),
    ("dot32_tree", "tb_dot32.sv", ["SS_DOT_TREE"], []),
    ("mvu", "tb_mvu.sv", [], []),
    ("rmsnorm", "tb_rmsnorm.sv", [], []),
    ("rope", "tb_rope.sv", [], []),
    ("swiglu", "tb_swiglu.sv", [], []),
    ("attention", "tb_attention.sv", [], []),
    ("kv_codec", "tb_kv_codec.sv", [], []),
] + [(f"kv_cache_m{m}", "tb_kv_cache.sv", [], [f"+mode={m}"]) for m in range(7)]


def run_unit(jobs):
    os.makedirs(LOG, exist_ok=True); os.makedirs(BUILD, exist_ok=True)
    exes = {}
    for name, tb, defs, _ in UNIT:
        key = (tb, tuple(defs))
        if key not in exes:
            exes[key] = compile_tb(name, [f"tb/unit/{tb}"], defs)
    def one(t):
        name, tb, defs, args = t
        t0 = time.time()
        rc, out = sh(["vvp", "-n", exes[(tb, tuple(defs))]] + args, os.path.join(LOG, f"{name}.log"), timeout=3600)
        m = re.search(r"RESULT (PASS|FAIL) (\S+) (\d+)/(\d+)", out)
        ok = bool(m and m.group(1) == "PASS")
        return {"test": name, "pass": ok, "checks": m.group(0) if m else "no RESULT line", "seconds": round(time.time() - t0, 1)}
    with cf.ThreadPoolExecutor(jobs) as ex:
        return list(ex.map(one, UNIT))


def run_integration(quick, jobs):
    cmd = [PY, "python/integration_checks.py", "--jobs", str(jobs)] + (["--quick"] if quick else [])
    rc, out = sh(cmd, os.path.join(LOG, "integration.log"))
    res = json.load(open(os.path.join(ROOT, "results", "integration_results.json")))
    return res


def run_kernel():
    """Vitis kernel tops simulated with AXI memory models (python/check_u55c_kernel.py, check_kvbench_kernel.py)."""
    out = []
    for name, script in (("u55c_llm_kernels", "python/check_u55c_kernel.py"),
                         ("u55c_kvbench_kernel", "python/check_kvbench_kernel.py")):
        t0 = time.time()
        rc, txt = sh([PY, script], os.path.join(LOG, f"{name}.log"))
        out.append({"test": name, "pass": rc == 0, "checks": txt.strip().splitlines()[-1][:200] if txt.strip() else "",
                    "seconds": round(time.time() - t0, 1)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", action="store_true"); ap.add_argument("--integration", action="store_true")
    ap.add_argument("--kernel", action="store_true")
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count() - 2))
    a = ap.parse_args()
    if not a.unit and not a.integration and not a.kernel:
        a.unit = a.integration = a.kernel = True
    summary = {}
    if a.unit:
        summary["unit"] = run_unit(a.jobs)
        for r in summary["unit"]:
            print(f"  {'PASS' if r['pass'] else 'FAIL'}  {r['test']:16s} {r['checks']}  ({r['seconds']} s)")
    if a.integration:
        summary["integration"] = run_integration(a.quick, a.jobs)
        for r in summary["integration"]:
            print(f"  {'PASS' if r['pass'] else 'FAIL'}  {r['test']:40s} {r.get('detail', '')}")
    if a.kernel:
        summary["kernel"] = run_kernel()
        for r in summary["kernel"]:
            print(f"  {'PASS' if r['pass'] else 'FAIL'}  {r['test']:24s} {r['checks']}  ({r['seconds']} s)")
    allok = all(r["pass"] for k in summary for r in summary[k])
    summary["all_pass"] = allok
    json.dump(summary, open(os.path.join(ROOT, "results", "test_summary.json"), "w"), indent=2)
    print("ALL TESTS PASSED" if allok else "SOME TESTS FAILED")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
