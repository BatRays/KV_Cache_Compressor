"""Run the whole flow in order (portable replacement for `make all` on hosts without make).

  python scripts/run_all.py [--skip_download] [--skip_bench] [--jobs N]

1 download + checksum the model        python/download_model.py
2 float baseline + golden vectors      python/baseline.py
3 range analysis                       python/range_analysis.py
4 quantize/export weights + params     python/export_weights.py
5 accuracy of every KV mode            python/evaluate_accuracy.py
6 unit test vectors                    python/generate_test_vectors.py
7 regression (unit, integration, kernel)   scripts/run_tests.py
8 RTL-simulation benchmarks            python/run_benchmarks.py
9 plots + results summary              python/plot_results.py, python/summarize_results.py
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def run(*args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([PY, *args], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_download", action="store_true"); ap.add_argument("--skip_bench", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    if not a.skip_download:
        run("python/download_model.py")
    run("python/baseline.py")
    run("python/range_analysis.py")
    run("python/export_weights.py")
    run("python/evaluate_accuracy.py")
    run("python/generate_test_vectors.py")
    run("scripts/run_tests.py", "--jobs", str(a.jobs))
    if not a.skip_bench:
        run("python/run_benchmarks.py", "--jobs", str(a.jobs))
    run("python/plot_results.py")
    run("python/summarize_results.py")


if __name__ == "__main__":
    main()
