"""Recompute the name and latency tables from preserved observations, offline."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from statistics import mean, median
from zipfile import ZipFile

import ie421_v5 as board

LENGTHS = (32, 64, 128, 256, 448)
PROMPTS = (9, 32, 33, 64, 65, 128, 129, 225, 353, 481)
NAMES = ("lily", "mia", "sam", "ben", "tim")
OUTPUTS = ("names/name_summary.csv", "platforms/latency.csv")


# Preserve the published evidence across Linux and Windows checkouts.
CAPTURES = {
    "names/prompts.json": "8e6edbe47ba493467750cc533146402b5cd50fb087a2680f3c5cc8e08110e471",
    "names/name_modes.jsonl": "1711df5f1434d24490817e1c353cdf1ddffcb94a8bf0b4ee1980305b2964e10c",
    "platforms/fixed/environment.json": "3c6d65f168e4d34317c1de0c211d90ac920282183c5d94cfbbaeba7bb54ffcc2",
    "platforms/fixed/fixed_runs.csv": "44ed9c505782f27c4279bb89c504eac47033ea523922155c6673ad24bd846944",
    "platforms/laptop/environment.json": "5cd7c74865819304aa2ae2aa7222dd19941685734f088af29d9e2f3d685bd29c",
    "platforms/laptop/platform_runs.csv": "df7477c796839c3baa12587cc41353fe95b905388c6e39f70d371d41bb9c1e70",
    "platforms/linux/environment.json": "0b2c1228d8715e0c837bca16eaa95e0eddc38f89fb3c66e5e59342b27e0c29e4",
    "platforms/linux/platform_runs.csv": "cde4ea543d9ca0ddaec46dcd391ee28844f66bf1ad629d386feed3a17de0b32b",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_names(prompts, raw):
    """Check counterfactual pairs and apply the two policies to their selected modes."""
    targets = {p["name"]: p["target"] for p in prompts}
    require(set(targets) == set(NAMES) and len(set(targets.values())) == 5, "name IDs")
    frames = defaultdict(dict)
    for p in prompts:
        ids, pos = p["ids"], p["name_index"]
        slot = (p["length"], p["frame"])
        require(len(ids) == p["length"] and ids[pos] == p["target"] == targets[p["name"]],
                f"incorrect target in {slot}")
        masked = tuple(ids[:pos] + ids[pos+1:])
        require(not set(masked).intersection(targets.values()), f"extra name in {slot}")
        frames[slot][p["name"]] = (pos, masked)
    require(len(prompts) == 150 and set(frames) == {(n, i) for n in LENGTHS for i in range(6)},
            "name prompt coverage")
    for slot, versions in frames.items():
        require(set(versions) == set(NAMES) and len(set(versions.values())) == 1,
                f"unpaired name substitutions in {slot}")
    lookup = {(r["case"], r["mode"]): r for r in raw}
    require(len(raw) == len(lookup) == 1350, "missing or duplicate name predictions")
    for i, p in enumerate(prompts):
        for mode in range(-1, 8):
            r = lookup[i, mode]
            require(all(r[k] == p[k] for k in ("length", "frame", "name", "target"))
                    and r["correct"] == int(r["predicted"] == p["target"])
                    and r["choice"] in targets
                    and r["choice_correct"] == int(r["choice"] == p["name"])
                    and 0 <= r["probability"] <= 1 and 1 <= r["rank"] <= 4019,
                    f"invalid name prediction in case {i}, mode {mode}")

    labels = {"FP32": -1, **{f"A{i}": mode for i, mode in board.FIXED.items()},
              "A8": 2, "A9": None}
    trials, summary = [], []
    for label, fixed in labels.items():
        for i, p in enumerate(prompts):
            mode = p["a9_mode"] if fixed is None else fixed
            r, baseline = lookup[i, mode], lookup[i, 0]
            trials.append(dict(algorithm=label, **r,
                               agree_int16=int(r["predicted"] == baseline["predicted"]),
                               baseline_correct=baseline["correct"],
                               route=p["route"] if label == "A9" else ""))
        for length in (*LENGTHS, "all"):
            group = [r for r in trials if r["algorithm"] == label
                     and (length == "all" or r["length"] == length)]
            controls = defaultdict(list)
            for row in group:
                controls[row["length"], row["frame"]].append(row["correct"])
            summary.append(dict(
                algorithm=label, length=length, n=len(group), hits=sum(r["correct"] for r in group),
                exact_pct=round(100 * mean(r["correct"] for r in group), 3),
                five_choice_pct=round(100 * mean(r["choice_correct"] for r in group), 3),
                mean_target_probability=round(mean(r["probability"] for r in group), 6),
                agreement_int16_pct=round(100 * mean(r["agree_int16"] for r in group), 3),
                int16_hits_lost=sum(r["baseline_correct"] and not r["correct"] for r in group),
                new_hits=sum(not r["baseline_correct"] and r["correct"] for r in group),
                frames_all_five_correct=sum(all(v) for v in controls.values()),
                frames=len(controls), modes=" ".join(map(str, sorted({r["mode"] for r in group})))))
    return trials, summary


def platform_table(data, modes):
    """Use archived board token IDs, then compute medians from *individual* CPU/GPU calls."""
    root = data / "platforms"
    refs = {}
    for archive in (board.ZIP_NAME, board.LONG_NAME):
        with ZipFile(data.parent / archive) as z:
            for case in json.loads(z.read("manifest.json"))["cases"].values():
                for m in (0, 2):
                    refs[len(case["ids"]), m] = case["expected"][str(m)]
    labels = {0: "A1", 2: "A5"}
    groups = defaultdict(list)
    expected = {"fixed": {"A1", "A5"}, "linux": {"cpu_fp32_eager"},
                "laptop": {"cpu_fp32_eager", "cuda_fp32_eager", "cuda_fp16_eager",
                           "cuda_fp32_graph", "cuda_fp16_graph"}}
    for family, labels_expected in expected.items():
        fixed = family == "fixed"
        env = load(root / family / "environment.json")
        if fixed:
            require(env["threads"] == 1, "native thread count")
        else:
            gold = {s.rsplit("_", 1)[0]: 8 for s in labels_expected}
            require(env["cpu_threads"] == 1 and env["golden_matches_out_of_8"] == gold,
                    f"{family} golden checks")
        source = root / family / ("fixed_runs.csv" if fixed else "platform_runs.csv")
        with source.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                n = int(r["prompt"])
                mode = int(r["mode"]) if fixed else 0
                label = labels[mode] if fixed else r["platform"]
                key = (family, label, n)
                ids = json.loads(r["tokens"])
                match = ids == refs[n, mode]
                require(label in labels_expected and n in PROMPTS and len(ids) == 32, str(key))
                require((not fixed or match) and int(r["match" if fixed else "match_a1"]) == match,
                        f"token mismatch in {key}")
                require(int(r["warmup"]) == (int(r["repeat"]) == 0), f"warm-up in {key}")
                for field in ("host_ms", "prefill_ms", "decode_ms"):
                    value = float(r[field])
                    require(math.isfinite(value) and value > 0, f"{key} {field}")
                groups[key].append(r)
    output = []

    def add(label, n, host, lo, hi, pre, dec, same):
        output.append(dict(platform=label, prompt=n, measured=5, host_ms=host,
                           min_ms=lo, max_ms=hi, prefill_ms=pre, decode_ms=dec,
                           decode_tps=31000 / dec, host_output_tps=32000 / host,
                           same_sequence_as_a1=int(same)))

    hardware = {(r["prompt"], r["mode"]): r for r in modes}
    for n in PROMPTS:
        for m, label in labels.items():
            r = hardware[n, m]
            require(r["measured"] == 5 and r["generated"] == 32, f"hardware {n}/{m}")
            add("u55c_" + label, n, r["host_ms"], r["host_min_ms"], r["host_max_ms"],
                r["prefill_ms"], r["decode_ms"], refs[n, m] == refs[n, 0])
        floating = []
        for family, names in expected.items():
            for name in sorted(names):
                key = (family, name, n)
                batch = sorted(groups[key], key=lambda x: int(x["repeat"]))
                require([int(r["repeat"]) for r in batch] == list(range(6)), f"repeats {key}")
                ids = json.loads(batch[0]["tokens"])
                require(all(json.loads(r["tokens"]) == ids for r in batch), f"unstable {key}")
                if family != "fixed":
                    floating.append(ids)
                timed = batch[1:]
                times = [float(r["host_ms"]) for r in timed]
                add(f"{family}_{name}", n, median(times), min(times), max(times),
                    median(float(r["prefill_ms"]) for r in timed),
                    median(float(r["decode_ms"]) for r in timed), ids == refs[n, 0])
        require(all(ids == floating[0] for ids in floating), f"floating-point disagreement at {n}")
    return output


def derive(data, modes):
    for path, expected in CAPTURES.items():
        raw = (data / path).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == expected, f"Capture changed: {path}")
    src = data / "names"
    prompts = load(src / "prompts.json")
    with (src / "name_modes.jsonl").open(encoding="utf-8") as f:
        raw = [json.loads(line) for line in f]
    _, summary = summarize_names(prompts, raw)
    require(all(r["name"] == "mia" for r in raw if r["correct"]), "exact recall by name")
    require(all(r["choice"] == "mia" for r in raw if r["mode"] in (-1, 0, 2)),
            "five-choice results")
    return {OUTPUTS[0]: summary, OUTPUTS[1]: platform_table(data, modes)}


def write_tables(tables, out):
    for file, rows in tables.items():
        dest = out / file
        dest.parent.mkdir(exist_ok=True, parents=True)
        with dest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
