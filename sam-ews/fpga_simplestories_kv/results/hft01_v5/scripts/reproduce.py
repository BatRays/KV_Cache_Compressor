"""Verify the frozen V5 report. With --out, rebuild into a new directory."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from zipfile import ZipFile

SCRIPTS = Path(__file__).resolve().parent
BASE = SCRIPTS.parent
SOURCE = BASE / "data"
ANALYSIS = SCRIPTS / "analysis"
sys.path.insert(0, str(ANALYSIS))
sys.dont_write_bytecode = True
import ie421_v5 as board
import followups

TABLES = {f.stem: f.relative_to(SOURCE) for f in SOURCE.rglob("*.csv")
          if f.relative_to(SOURCE).parts[0] not in ("names", "platforms")}


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check(ok, label):
    if not ok:
        raise ValueError(label)


def compare_rows(actual, expected, name):
    """Allow for tiny numerical differences between BLAS implementations."""
    check(len(actual) == len(expected), f"{name} row count")
    for i, (left, right) in enumerate(zip(actual, expected), 1):
        check(left.keys() == right.keys(), f"{name} columns")
        for field in left:
            a, b = left[field], right[field]
            if str(a) == str(b):
                continue
            try:
                if math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-10):
                    continue
            except (TypeError, ValueError):
                pass
            raise ValueError(f"{name} row {i}, {field} differs ({a} vs {b})")


def verify(data):
    """The no-install check uses the archives and supplied per-story records."""
    def table(name):
        return read(data / TABLES[name])

    modes, algorithms = board.analyze(BASE)
    compare_rows(modes, table("hardware_modes"), "hardware_modes")
    compare_rows(algorithms, table("hardware_algorithms"), "hardware_algorithms")
    check(len(modes) == 80 and sum(r["measured"] for r in modes) == 400, "trial count")
    check(all(int(r["matching_calls"]) == 6 and int(r["output_ids_per_call"]) == 32
              for r in table("board_validation")) and len(table("board_validation")) == 80,
          "match totals")
    print("480 reference matches at 100 MHz. 80 warm-ups and 400 timed calls.")
    stats = {(int(r["story"]), int(r["mode"])): r for r in table("story_stats")
             if r["prefix"] == "32"}
    summary = table("comparison")
    check(len(stats) == 900 and len(summary) == 9, "incomplete quality results")
    for a, row in enumerate(summary, 1):
        check(row["id"] == f"A{a}", "algorithm order")
        runs = [r for r in algorithms if r["algorithm"] == a]
        values = []
        for i in range(100):
            mode = int(stats[i, 0]["a9_mode"]) if a == 9 else (2 if a == 8 else board.FIXED[a])
            values.append(stats[i, mode])
        count = sum(int(v["targets"]) for v in values)
        check(count == 17774, "number of held-out targets")
        expected = {
            "board_mean_live_saved_pct": statistics.mean(r["saved_pct"] for r in runs),
            "at512_live_bytes": runs[-1]["live_bytes"],
            "at512_core_ms": runs[-1]["core_ms"],
            "at512_decode_tps": runs[-1]["decode_tps"],
            "perplexity": math.exp(sum(float(v["nll"]) for v in values) / count),
            "accuracy_pct": 100 * sum(int(v["correct"]) for v in values) / count,
        }
        compare_rows([expected], [{k: row[k] for k in expected}], f"A{a}")
    trials = table("retrieval_int16_trials")
    check(len(trials) == 180 and sum(int(x["match"]) for x in trials) == 0, "retrieval result")
    print("Verified all nine comparison rows and 180 retrieval records.")
    for file, rows in followups.derive(SOURCE, modes).items():
        compare_rows(rows, read(data / file), file)
    print("Verified 1,350 name predictions and 480 CPU/GPU calls (400 timed).")


def rebuild(args):
    root = args.out.resolve()
    if root.exists():
        raise SystemExit("Select a new output directory to preserve previous results.")
    repo = args.repo.resolve()
    if not (repo / "fpga_simplestories_kv/python/pca_cache.py").is_file():
        raise SystemExit("Use --repo with the root of the sam-ews checkout.")
    os.environ.update(V5_REPO=str(repo), PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    root.mkdir(parents=True)
    data = root / "data"

    def call(script, *params):
        subprocess.run([sys.executable, str(script), *map(str, params)], check=True)

    with tempfile.TemporaryDirectory(prefix="v5-analysis-") as temp:
        flat = Path(temp)
        for step in ("validate", "cycles", "resources"):
            call(ANALYSIS / (step + ".py"), "--out", flat)
        if args.full:
            assets = args.cache.resolve()
            for step in ("quality", "retrieval"):
                call(ANALYSIS / (step + ".py"), "--out", flat, "--data", assets,
                     "--workers", args.workers)
            reference = flat / "long.json"
            call(ANALYSIS / "extend_cases.py", "--out", reference, "--workers", args.workers)
            with ZipFile(BASE / board.LONG_NAME) as z:
                check(json.loads(reference.read_text()) == json.loads(z.read("manifest.json"))["cases"],
                      "regenerated long workload plans differ")
        else:
            from quality import aggregate
            from validate import write_csv
            def inputs(name):
                rows = read(SOURCE / TABLES[name])
                for row in rows:
                    for key, value in row.items():
                        if key in ("nll", "kl_sum", "cos_sum"):
                            row[key] = float(value)
                        elif key not in ("kind", "a9_route"):
                            row[key] = int(value)
                return rows
            aggregate(inputs("story_stats"), inputs("cache_story_stats"), flat)
            trials = read(SOURCE / TABLES["retrieval_int16_trials"])
            write_csv(flat / "retrieval_int16_trials.csv", trials)
            groups = []
            for task in ("passkey", "key_value"):
                for length in (128, 256, 448):
                    rows = [r for r in trials if r["task"] == task and int(r["length"]) == length]
                    matches = sum(int(r["match"]) for r in rows)
                    groups.append(dict(task=task, length=length, mode=0, success=matches,
                                       cases=len(rows), accuracy_pct=100*matches/len(rows),
                                       meets_60pct=matches/len(rows) >= .6))
            write_csv(flat / "retrieval_int16.csv", groups)
        call(ANALYSIS / "compare.py", "--out", flat)
        for key, path in TABLES.items():
            target = data / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((flat / (key + ".csv")).read_bytes())
            compare_rows(read(target), read(SOURCE / path), key)
    followups.write_tables(followups.derive(SOURCE, board.analyze(BASE)[0]), data)
    verify(data)
    call(SCRIPTS / "plots.py", "--data", data, "--out", root / "plots")
    print(f"Matched {len(TABLES) + len(followups.OUTPUTS)} tables. Rebuilt tables and plots in {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=BASE.parent.parent.parent, help="Git checkout root")
    parser.add_argument("--out", type=Path, help="New directory for replay outputs")
    parser.add_argument("--full", action="store_true", help="Rerun the story and retrieval models")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/ie421-v5")
    args = parser.parse_args()
    if args.full and not args.out:
        parser.error("--full requires --out")
    if args.workers < 1:
        parser.error("Use at least one worker.")
    verify(SOURCE)
    if args.out:
        rebuild(args)
