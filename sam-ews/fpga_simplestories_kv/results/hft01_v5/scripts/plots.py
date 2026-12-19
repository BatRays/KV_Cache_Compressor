"""Generate the README figures from the CSV files. No network or FPGA."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

BASE = Path(__file__).resolve().parent.parent
NAVY, GREEN, BLUE, ORANGE, PURPLE = "#173451", "#007560", "#3067A7", "#BA500B", "#754690"
TEXT, GRID = "#394F64", "#DBE4EB"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11.5, "text.color": NAVY,
    "axes.labelcolor": TEXT, "axes.titlecolor": NAVY, "axes.titleweight": "bold",
    "axes.titlesize": 14, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": GRID, "axes.axisbelow": True,
    "xtick.color": TEXT, "ytick.color": TEXT, "xtick.major.size": 0,
    "ytick.major.size": 0, "axes.grid": False, "legend.frameon": False,
    "axes.unicode_minus": True, "figure.facecolor": "white"})


def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def frame(ax, title, direction="y"):
    ax.grid(axis=direction, color=GRID, linewidth=.85)
    ax.set_title(title, loc="left", pad=15)
    ax.tick_params(pad=6)


def save(fig, out, name):
    fig.savefig(out / name, dpi=175, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


def draw(data, out):
    out.mkdir(parents=True, exist_ok=True)
    r = {(int(x["prompt"]), int(x["mode"])): x for x in
         rows(data / "hardware/hardware_modes.csv")}
    lengths = sorted({n for n, _ in r})
    if len(r) != 80 or lengths[-1] != 481:
        raise ValueError("Expected ten V5 prompts through 481 input tokens.")

    def col(mode, key, factor=1):
        return [float(r[n, mode][key]) / factor for n in lengths]

    # Use actual position counts on continuous axes. The paired panel magnifies
    # the one-position changes which would be invisible on the full scale.
    x = col(0, "cache_positions")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 4.1),
                               gridspec_kw={"width_ratios": [1.3, 1]})
    fig.subplots_adjust(wspace=.28)
    frame(a, "Live cache size (KiB)")
    frame(b, "A5 at a group boundary (KiB)")
    for m, c, name, style in [(0, NAVY, "A1   INT16", "o-"),
                               (2, GREEN, "A5   K8/V4", "s-"),
                               (5, BLUE, "A2–A4   K4/V4", "^--")]:
        a.plot(x, col(m, "live_bytes", 1024), style, color=c, lw=2.2, ms=5, label=name)
    a.set(xlim=(0, 532), ylim=(0, 600), xticks=[0, 128, 256, 384, 512])
    a.set_xlabel("Cached positions", labelpad=10)
    a.legend(loc="upper left", fontsize=10.8)
    pairs = [(32, 33), (64, 65), (128, 129)]
    ticks = []
    for i, pair in enumerate(pairs):
        for j, n in enumerate(pair):
            pos = i * 2.65 + j
            v = int(r[n, 2]["live_bytes"]) / 1024
            ticks.append((pos, n + 31))
            b.bar(pos, v, width=.88, color=["#99B6CB", GREEN][j],
                  label=["Open", "Closed"][j] if i == 0 else None)
            b.text(pos, v + 1.8, f"{v:.1f}", ha="center", fontsize=10.8, weight="bold")
    b.set_xticks([v for v, _ in ticks], [n for _, n in ticks])
    b.set_ylim(0, 100)
    b.set_xlabel("Cached positions", labelpad=10)
    b.legend(loc="upper left", fontsize=10.8)
    save(fig, out, "02_live_cache.png")

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 4.35))
    fig.subplots_adjust(wspace=.26, bottom=.19)
    frame(a, "Core time (ms, log scale)")
    frame(b, "Decode throughput (tokens/s)")
    for m, c, label, style in [(0, GREEN, "INT16 and shift modes (M0–M3)", "o-"),
                                (4, BLUE, "Exact scales (M4, M5)", "s--"),
                                (6, PURPLE, "PCA (M6, M7)", "^:")]:
        for ax, key in [(a, "core_ms"), (b, "decode_tps")]:
            ax.plot(x, col(m, key), style, lw=2.25, ms=5.5, color=c, label=label)
    a.set_yscale("log")
    a.set_ylim(16, 32500)
    a.set_yticks([20, 100, 500, 2000, 10000, 20000])
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a.minorticks_off()
    b.set_ylim(0, 1750)
    b.set_yticks(range(0, 1601, 400))
    for ax in [a, b]:
        ax.set(xlim=(0, 532), xticks=[0, 128, 256, 384, 512])
        ax.set_xlabel("Cached positions", labelpad=9)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.51, -.085),
               ncol=3, handletextpad=.5, columnspacing=1.5, fontsize=11)
    save(fig, out, "03_core_and_decode.png")

    summary = {t["id"]: t for t in rows(data / "comparison.csv")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 3.6))
    fig.subplots_adjust(wspace=.29)
    labels = ["A2", "A3", "A4", "A5 / A8", "A9"]
    keys = ["A2", "A3", "A4", "A5", "A9"]
    for ax, title, metric, low, high, span in [
        (a, "Perplexity change (%)", "delta_ppl_pct", "paired_low_pct",
         "paired_high_pct", (0, 5.62)),
        (b, "Top-1 change (percentage points)", "accuracy_delta_pp",
         "accuracy_delta_low_pp", "accuracy_delta_high_pp", (-1.08, .20))]:
        frame(ax, title, "x")
        ax.axvline(0, color=TEXT, lw=1)
        for j, key in enumerate(keys):
            t = summary[key]
            v, lo, hi = (float(t[k]) for k in [metric, low, high])
            color = {"A5": GREEN, "A3": BLUE, "A4": ORANGE}.get(key, NAVY)
            ax.errorbar(v, j, xerr=[[v - lo], [hi - v]], color=color, lw=2,
                        capsize=5, capthick=1.5, marker="o", ms=7)
            ax.text(hi + (0.13 if ax is a else .027), j, f"{v:+.2f}",
                    va="center", fontsize=10.7, weight="bold", color=color,
                    bbox=dict(facecolor="white", edgecolor="none", pad=.7))
        ax.set_yticks(range(5), labels if ax is a else [])
        ax.set_xlim(*span)
        ax.set_ylim(4.6, -.6)
    a.set_xlabel("Lower is better", labelpad=9)
    b.set_xlabel("Higher is better", labelpad=9)
    save(fig, out, "04_prediction_quality.png")

    rec = {(int(t["mode"]), t["kind"]): float(t["relative_rms_pct"])
           for t in rows(data / "reconstruction/reconstruction.csv") if t["layer"] == "all"}
    fig, a = plt.subplots(figsize=(11.8, 3.5))
    frame(a, "Relative RMS reconstruction error (%)")
    for j, (kind, name, c) in enumerate([("K", "Keys", BLUE), ("V", "Values", GREEN)]):
        rects = a.bar([i + (j - .5)*.405 for i in range(7)],
                      [rec[m, kind] for m in [4, 5, 1, 2, 3, 6, 7]], width=.37, color=c, label=name)
        a.bar_label(rects, padding=3, fmt="%.2f", fontsize=10.6, color=NAVY)
    a.set_xticks(range(7), ["M4\nA2", "M5\nA3", "M1\nA4", "M2\nA5, A8",
                            "M3\nA9 stories", "M6\nA6", "M7\nA7"])
    a.set_ylim(0, 56)
    a.legend(ncol=2, loc="upper left")
    save(fig, out, "05_reconstruction.png")


    # Ten discrete prompt lengths, with adjacent boundary cases shown separately.
    records = rows(data / "platforms" / "latency.csv")
    samples = {(r["platform"], int(r["prompt"])): float(r["host_ms"]) for r in records}
    lengths = sorted({n for _, n in samples})
    x = list(range(len(lengths)))
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.1, 5.1))
    fig.subplots_adjust(wspace=.25, bottom=.24)
    for ax in (left, right):
        ax.set_xticks(x, labels=lengths, fontsize=10)
        ax.set_xlabel("Prompt length in tokens", labelpad=10)
        ax.set_xlim(-.32, len(lengths)-.68)
    frame(left, "A5 on the U55C and a single CPU thread")
    frame(right, "Floating-point inference on the laptop")
    left.set_yscale("log")
    left.set_yticks([1, 3, 10, 30, 100, 300, 1000])
    left.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    left.set_ylim(1, 1400)
    left.minorticks_off()
    left.set_ylabel("Median time for 32 outputs (ms, log scale)", labelpad=9)
    right.set_ylabel("Median time for 32 outputs (ms)", labelpad=9)
    right.set_ylim(0, 85)
    right.set_yticks(range(0, 81, 20))

    def series(ax, key, label, color, marker, style="-"):
        ax.plot(x, [samples[key, n] for n in lengths], color=color, marker=marker,
                lw=2.2, ls=style, markersize=5.3, label=label, markeredgewidth=0.6)

    series(left, "u55c_A5", "U55C at 100 MHz", NAVY, "o")
    series(left, "fixed_A5", "EPYC 9V74 · C++", GREEN, "s")
    series(right, "laptop_cuda_fp32_eager", "GPU · FP32 eager", BLUE, "o")
    series(right, "laptop_cpu_fp32_eager", "CPU · FP32 eager", GREEN, "s")
    series(right, "laptop_cuda_fp32_graph", "GPU · FP32 graph", ORANGE, "^")
    series(right, "laptop_cuda_fp16_graph", "GPU · FP16 graph", PURPLE, "D", "--")
    for ax in (left, right):
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncol=2,
                  columnspacing=1.5, handlelength=2.1, fontsize=10.7)
    save(fig, out, "08_platform_latency.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=BASE / "data")
    p.add_argument("--out", type=Path, required=True)
    options = p.parse_args()
    draw(options.data, options.out)
