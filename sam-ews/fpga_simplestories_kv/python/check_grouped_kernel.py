"""Simulate the committed nine-case U55C plan. Needs Verilator 5 and a C++ toolchain."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "build" / "grouped_sim"


def check_result(path, job, plan, load_weights):
    words = [int(x) for x in path.read_text().split()]
    n = plan["n_gen"]
    stamps = words[41:40 + 2 * n:2]
    checks = {
        "result header": words[:5] == [0x53534B56, 0, n, job["mode"], len(plan["prompt"])],
        "tokens": words[40:40 + 2 * n:2] == job["expected"],
        "timestamps": len(stamps) == n and all(a < b for a, b in zip(stamps, stamps[1:])),
        "guard": words[-8:] == [0xDEADBEEF] * 8,
        "weight loading": len(words) > 38 and (words[38] > 38764 if load_weights else words[38] < 1000),
    }
    failures = [name for name, ok in checks.items() if not ok]
    if failures:
        raise RuntimeError(f"{path} failed {failures}")
    return f"Algorithm {job['algorithm']}, mode {job['mode']}: PASS, {n} tokens, {words[5]} cycles"


def main():
    simulator = shutil.which("verilator") or shutil.which("verilator-cli")
    if not simulator:
        raise SystemExit("Install Verilator 5 to run this optional simulation.")
    plan = json.loads((ROOT / "test_vectors/gauresh_u55c_plan.json").read_text())
    jobs = plan["jobs"]
    WORK.mkdir(parents=True, exist_ok=True)
    prompt = WORK / "prompt.hex"
    prompt.write_text("".join(f"{x:04x}\n" for x in plan["prompt"]))
    with (WORK / "compile.log").open("w") as log:
        subprocess.run([simulator, "--binary", "-j", "4", "-Wno-fatal", "--timing",
                        "--timescale", "1ns/1ps", "-Irtl/common", "-Iu55c/kernel/rtl",
                        "-DGROUPED_CACHE_TB", "--top-module", "tb_u55c_kernel",
                        "--Mdir", str(WORK), "-f", "rtl/filelist.f",
                        "u55c/kernel/rtl/ss_axi_engines.sv", "u55c/kernel/rtl/ss_u55c_kernel.sv",
                        "u55c/kernel/rtl/ss_llm_kernels.sv", "u55c/kernel/tb/tb_u55c_kernel.sv"],
                       cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)

    def run_pair(i):
        # The two-call testbench keeps weights resident. Repeat case 1 after case 9.
        pair = jobs[i], jobs[(i + 1) % len(jobs)]
        a, b = WORK / f"call{i}_1.txt", WORK / f"call{i}_2.txt"
        for out in (a, b):
            out.unlink(missing_ok=True)
        log_path = WORK / f"pair{i}.log"
        with log_path.open("w") as log:
            subprocess.run([str(WORK / "Vtb_u55c_kernel"), f"+prompt={prompt}",
                            f"+n_prompt={len(plan['prompt'])}", f"+n_gen={plan['n_gen']}",
                            f"+mode={pair[0]['mode']}", f"+mode2={pair[1]['mode']}",
                            f"+out1={a}", f"+out2={b}"], cwd=ROOT, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        if "RESULT PASS ss_llm_grouped" not in log_path.read_text():
            raise RuntimeError(f"Kernel protocol check failed. See {log_path}")
        return [check_result(a, pair[0], plan, True), check_result(b, pair[1], plan, False)]

    starts = range(0, len(jobs), 2)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, results in zip(starts, pool.map(run_pair, starts)):
            for line in results[:len(jobs) - i]:
                print(line, flush=True)


if __name__ == "__main__":
    main()
