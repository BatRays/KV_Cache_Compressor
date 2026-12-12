"""Prepare a grouped-cache board run locally, then execute the plan on the XRT host."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
FORMATS = ("int16", "k4v4_sym_pow2", "k8v4_asym_pow2", "k4v4_asym_pow2", "k4v4_sym_exact", "k4v4_asym_exact",
           "pca24_k16v16", "pca24_k8v8")
BOARD_ALGORITHMS = tuple(range(1, 10))


def prepare(args):
    from gauresh_cache import generate, load_quant
    if args.prompt_text is None and args.prompt_ids is None:
        source = json.loads((PROJECT / "results/baseline_report.json").read_text())["prompts"][4]
        text, ids = source["text"], source["ids"]
    elif args.prompt_text is not None and args.prompt_ids is not None:
        text = args.prompt_text.read_text(encoding="utf-8")
        ids = [int(x) for x in args.prompt_ids.read_text().split()]
    else:
        raise ValueError("supply both the original prompt text and its SimpleStories token IDs")
    weights = load_quant()
    jobs = []
    if {6, 7}.intersection(args.algorithms):
        import torch
        from fixed_point_reference import FixedModel
        from pca_cache import BoardPCACache, SCALE, load_basis
        basis = load_basis()
        pca = {}
        for side, kind in enumerate(("K", "V")):
            matrix = torch.zeros(4, 2, 32, 32)
            matrix[..., :24] = torch.from_numpy(basis[:, :, side] / SCALE)
            pca[kind] = matrix
    for algo in args.algorithms:
        if algo in (6, 7):
            model = FixedModel(Q=weights, cache_factory=lambda: BoardPCACache(algo, basis))
            expected, _ = model.generate(ids, args.gen)
            tensor_expected, _, _, _ = generate(algo, text, ids, args.gen, weights, pca)
            jobs.append(dict(algorithm=algo, format=FORMATS[algo], mode=algo, route=None,
                             expected=expected, tensor_reference=tensor_expected))
            continue
        expected, _, config, route = generate(algo, text, ids, args.gen, weights)
        jobs.append(dict(algorithm=algo, format=config, mode=FORMATS.index(config),
                         route=route, expected=expected))
    plan = dict(kernel="ss_llm_grouped", prompt=ids, n_gen=args.gen, jobs=jobs)
    args.plan.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")


def run(args):
    # Only the Python standard library and the compiled XRT host are needed here.
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan["kernel"] != "ss_llm_grouped" or not plan["jobs"] or args.repeat < 1:
        raise ValueError("expected a grouped-cache plan and a positive repeat count")
    with tempfile.TemporaryDirectory() as tmp, args.results.open("x", encoding="utf-8") as dest:
        prompt = Path(tmp) / "ids.txt"
        prompt.write_text(" ".join(map(str, plan["prompt"])), encoding="ascii")
        for job in plan["jobs"]:
            mode = job["mode"]
            if job["algorithm"] not in BOARD_ALGORITHMS or not 0 <= mode < len(FORMATS) or FORMATS[mode] != job["format"]:
                raise ValueError(f"unsupported algorithm or format in plan: {job}")
            cmd = [str(args.host.resolve()), "--kernel", plan["kernel"], "--xclbin", str(args.xclbin),
                   "--model", str(args.model), "--prompt", str(prompt), "--n_gen", str(plan["n_gen"]),
                   "--modes", str(mode), "--repeat", str(args.repeat), "--device", str(args.device)]
            result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE)
            rows = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
            valid = len(rows) == args.repeat
            for row in rows:
                ok = (row["magic_ok"] and row["status"] == 0 and row["kernel"] == plan["kernel"]
                      and row["mode_name"] == job["format"] and row["prompt"] == plan["prompt"]
                      and row["n_out"] == plan["n_gen"] and row["tokens"] == job["expected"])
                row.update(algorithm=job["algorithm"], route=job["route"], tokens_match=bool(ok))
                if "tensor_reference" in job:
                    row["tensor_tokens_match"] = row["tokens"] == job["tensor_reference"]
                print(json.dumps(row), file=dest, flush=True)
                valid = valid and ok
            if result.returncode or not valid:
                raise RuntimeError(f"algorithm {job['algorithm']} failed; captured rows are in {args.results}")
            print(f"Algorithm {job['algorithm']}: {job['format']}, {len(rows)} board runs matched")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--prompt-text", type=Path)
    p.add_argument("--prompt-ids", type=Path)
    p.add_argument("--algorithms", type=int, nargs="+", choices=BOARD_ALGORITHMS, default=BOARD_ALGORITHMS)
    p.add_argument("--gen", type=int, default=8)
    r = sub.add_parser("run")
    r.add_argument("--plan", type=Path, required=True)
    r.add_argument("--results", type=Path, required=True)
    r.add_argument("--host", type=Path, default=PROJECT / "u55c/host/ss_host")
    r.add_argument("--model", type=Path, default=PROJECT / "weights/quant/model_image.bin")
    r.add_argument("--xclbin", type=Path, default=PROJECT / "build/u55c/ss_llm_grouped_hw.xclbin")
    r.add_argument("--repeat", type=int, default=3)
    r.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    (prepare if args.action == "prepare" else run)(args)


if __name__ == "__main__":
    main()
