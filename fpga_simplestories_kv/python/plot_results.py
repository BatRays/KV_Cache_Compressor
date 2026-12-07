"""Graphs from the benchmark CSV/JSON files (RTL simulation results; not FPGA measurements).

Reads results/bench_model.csv, results/bench_synthetic.csv, results/accuracy_mode*.json and
writes PNGs to results/plots/. Every figure states its data source in the title/footer.
Colors: fixed categorical order per KV mode (validated palette: CVD and normal-vision separation
pass; four hues are below 3:1 contrast on white, so every series also has its own marker and a
direct end label, and the CSV files are the table view).
"""
import csv
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

PLAIN = FuncFormatter(lambda v, _: f"{v:g}")

sys.path.insert(0, os.path.dirname(__file__))
import ssmodel as M  # noqa: E402

OUT = os.path.join(M.RESULTS_DIR, "plots")
NAMES = ["INT16", "INT8", "INT4", "GINT4", "P2INT4", "K8V4", "K4V8"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]   # mode 0..6, fixed
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.axisbelow": True, "legend.labelcolor": INK2, "figure.dpi": 130})


def rows(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def lines(ax, data, xkey, ykey, label_end=True, scale=1.0):
    ax.figure.canvas.draw_idle()
    for m in range(7):
        pts = sorted((float(r[xkey]), float(r[ykey]) * scale) for r in data if int(r["mode"]) == m)
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=COLORS[m], lw=2, marker=MARKERS[m], ms=6, mec="white", mew=1, label=NAMES[m])
        if label_end:
            ax.annotate(NAMES[m], (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK2)


def plain_axes(fig):
    for ax in fig.axes:
        ax.xaxis.set_major_formatter(PLAIN); ax.yaxis.set_major_formatter(PLAIN)


def footer(fig, text):
    fig.text(0.01, -0.03, text, fontsize=7, color=INK2, ha="left", va="top")


def save(fig, name):
    plain_axes(fig)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name))


def model_plots():
    d = [r for r in rows(os.path.join(M.RESULTS_DIR, "bench_model.csv")) if "_s" not in r["tag"]]
    if not d:
        return
    src = "Source: Icarus Verilog RTL simulation of the full model (cycle counters), greedy decode, 8 generated tokens."
    fig, ax = plt.subplots(figsize=(7, 4))
    lines(ax, d, "context", "decode_cycles_per_token", scale=1e-3)
    ax.set_xscale("log", base=2); ax.set_xlabel("context length (tokens)"); ax.set_ylabel("cycles per decoded token (thousands)")
    ax.set_title("Decode latency per token vs context, by KV-cache mode")
    ax.legend(ncol=4, loc="upper left", fontsize=8); footer(fig, src); save(fig, "model_decode_cycles.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for r in d:
        r["kv_rd_per_tok"] = float(r["kv_bytes_rd"]) / max(1, int(r["n_prompt"]) + int(r["n_gen"]) - 1) / 1024
    lines(ax, d, "context", "kv_rd_per_tok")
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_xlabel("context length (tokens)"); ax.set_ylabel("KV bytes read per processed token (KiB, mean)")
    ax.set_title("KV-cache read traffic per token vs context")
    ax.legend(ncol=4, loc="upper left", fontsize=8); footer(fig, src); save(fig, "model_kv_traffic.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    lines(ax, d, "context", "attn_cycles", scale=1e-6)
    ax.set_xscale("log", base=2); ax.set_xlabel("context length (tokens)"); ax.set_ylabel("attention cycles, whole run (millions)")
    ax.set_title("Attention cycles (prefill + decode) vs context")
    ax.legend(ncol=4, loc="upper left", fontsize=8); footer(fig, src); save(fig, "model_attention_cycles.png")


def accuracy_plots():
    acc = {}
    for p in glob.glob(os.path.join(M.RESULTS_DIR, "accuracy_mode*.json")):
        j = json.load(open(p))
        j["top1_agreement_vs_float"] = j.get("vs_float", {}).get("top1_agreement")
        acc[int(j["mode"])] = j
    fpath = os.path.join(M.RESULTS_DIR, "accuracy_float.json")
    float_ppl = json.load(open(fpath)).get("ppl") if os.path.exists(fpath) else None
    if not acc:
        return
    src = "Source: python/evaluate_accuracy.py (bit-exact fixed-point reference = RTL arithmetic), teacher-forced held-out stories."
    ms = sorted(acc)
    for key, ylab, title, fname in (("ppl", "perplexity (lower is better)", "Perplexity by KV-cache mode", "accuracy_ppl.png"),
                                    ("top1_agreement_vs_float", "top-1 agreement with float model",
                                     "Next-token agreement with the float model", "accuracy_agreement.png")):
        vals = [acc[m].get(key) for m in ms]
        if any(v is None for v in vals):
            continue
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        bars = ax.bar([NAMES[m] for m in ms], vals, color=[COLORS[m] for m in ms], width=0.6, edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8, color=INK2)
        fl = float_ppl
        if key == "ppl" and fl:
            ax.axhline(fl, color=INK2, lw=1, ls="--", label=f"float model {fl:.3f}")
            ax.legend(loc="upper left", fontsize=8)
            ax.set_ylim(0, max(vals) * 1.15)
        ax.set_ylabel(ylab); ax.set_title(title); ax.grid(axis="x", visible=False)
        footer(fig, src); save(fig, fname)


def synthetic_plots():
    d = rows(os.path.join(M.RESULTS_DIR, "bench_synthetic.csv"))
    if not d:
        return
    src = "SYNTHETIC DATA (xorshift K/V/q), one KV head + 2 query heads; Icarus RTL simulation. Not model measurements."
    mems = sorted({r["memory"] for r in d})
    fig, axs = plt.subplots(1, len(mems), figsize=(10, 4), sharey=True)
    axs = axs if len(mems) > 1 else [axs]
    for ax, mem in zip(axs, mems):
        lines(ax, [r for r in d if r["memory"] == mem], "n_ctx", "attn_cycles", scale=1e-3)
        ax.set_xscale("log", base=2); ax.set_yscale("log", base=2); ax.set_title(mem, fontsize=9)
        ax.set_xlabel("cached vectors per stream (n)")
    axs[0].set_ylabel("attention cycles (thousands)")
    axs[0].legend(ncol=2, loc="upper left", fontsize=8)
    fig.suptitle("Synthetic KV benchmark: attention cycles vs context", color=INK)
    footer(fig, src); save(fig, "synthetic_attention_cycles.png")

    fig, axs = plt.subplots(1, len(mems), figsize=(10, 4), sharey=True)
    axs = axs if len(mems) > 1 else [axs]
    for ax, mem in zip(axs, mems):
        sub = [r for r in d if r["memory"] == mem]
        for r in sub:
            r["cyc_per_vec"] = float(r["attn_cycles"]) / (2 * float(r["n_ctx"]))
        lines(ax, sub, "n_ctx", "cyc_per_vec")
        ax.set_xscale("log", base=2); ax.set_title(mem, fontsize=9); ax.set_xlabel("cached vectors per stream (n)")
    axs[0].set_ylabel("attention cycles per cached K+V vector pair / 2")
    axs[0].legend(ncol=2, loc="upper right", fontsize=8)
    fig.suptitle("Synthetic KV benchmark: cycles per streamed vector", color=INK)
    footer(fig, src); save(fig, "synthetic_cycles_per_vector.png")


def main():
    model_plots(); accuracy_plots(); synthetic_plots()


if __name__ == "__main__":
    main()
