"""Host-side helpers for U55C hardware runs (used by u55c/scripts/run_hw.sh).

  python u55c_prepare.py --context C --gen G --out prompt.txt
      Writes the first C - G token ids of the held-out benchmark text (the same prompts as
      run_benchmarks.py) as whitespace-separated ids for u55c/host/ss_host.
  python u55c_prepare.py --check results/hw/<file>.jsonl
      Checks every hardware run in the JSON-lines file: status, n_out, and generated tokens
      against the bit-exact fixed-point reference; writes <file>.check.json and prints a table.
      These numbers come from the device (cycle counters) and the host clock; nothing is simulated.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import compare_outputs as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", type=int); ap.add_argument("--gen", type=int, default=8)
    ap.add_argument("--out"); ap.add_argument("--check")
    a = ap.parse_args()
    if a.check:
        runs = [json.loads(l) for l in open(a.check) if l.strip()]
        if any(r.get("kernel") == "ss_llm_grouped" for r in runs):
            ap.error("use gauresh_board.py run to compare grouped-kernel results with Gauresh reference tokens")
        ref_cache, rows, ok_all = {}, [], True
        for r in runs:
            key = (tuple(r["prompt"]), len(r["tokens"]), r["mode"])
            if key not in ref_cache:
                ref_cache[key] = C.reference(list(r["prompt"]), len(r["tokens"]), r["mode"])[0] if r["tokens"] else []
            ok = r["status"] == 0 and r["magic_ok"] and r["tokens"] == ref_cache[key]
            ok_all &= ok
            rows.append({"mode": r["mode"], "n_prompt": r["n_prompt"], "repeat": r["repeat"], "tokens_match": ok,
                         "c_total": r["c_total"], "c_decode": r["c_decode"], "host_run_ms": r["host_run_ms"]})
            print(f"mode {r['mode']} n_prompt {r['n_prompt']:4d} rep {r['repeat']} match {ok} "
                  f"c_total {r['c_total']} host_ms {r['host_run_ms']:.3f}")
        json.dump({"all_match": ok_all, "runs": rows}, open(a.check.replace(".jsonl", ".check.json"), "w"), indent=1)
        sys.exit(0 if ok_all else 1)
    if a.context is None or a.out is None:
        ap.error("--context and --out (or --check) required")
    import run_benchmarks as RB
    ids = RB.story_ids(a.context - a.gen)
    with open(a.out, "w") as f:
        f.write(" ".join(str(i) for i in ids) + "\n")


if __name__ == "__main__":
    main()
