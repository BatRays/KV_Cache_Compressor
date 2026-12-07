import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kvc import cost  # noqa: E402
from kvc import decide as D  # noqa: E402
from kvc.configs import GRID, get  # noqa: E402
from kvc.data import CONTEXTS  # noqa: E402
from kvc.env import RES  # noqa: E402

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
VIOLET = "#6a4ce2"
GREEN = "#008a17"
RED = "#ec4647"
INK = "#191919"
INK2 = "#666666"
GRID_C = "#e6e6e6"
SERIES = [BLUE, ORANGE, AQUA, VIOLET, GREEN, RED]
NAMES = {"short_prose": "Short prose", "long_docs": "Long documents", "code": "Code",
         "numeric": "Number-heavy", "retrieval": "Exact retrieval"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID_C, "grid.linewidth": 0.6, "axes.axisbelow": True})


def ctx_data():
    st = json.loads((RES / "state.json").read_text())
    fa = json.loads((RES / "final_algorithm.json").read_text())
    ls = D.losses("sel", st["kept"], st["funnel"])
    return st, fa, ls


def sym(v):
    return math.copysign(math.log10(1 + abs(v)), v)


def label_order(xs, ys):
    def key(i):
        return (round(xs[i]), -ys[i])
    return key


def tradeoff(ls, fa):
    for ctx in CONTEXTS:
        fig, ax = plt.subplots(figsize=(9, 6))
        win = fa["per_context"][ctx]["config"]["name"]
        uni = fa["universal"]["config"]["name"]
        xs = []
        ys = []
        labs = []
        for c in GRID:
            if c.name == "fp" or c.name not in ls:
                continue
            v = ls[c.name][ctx]
            if not math.isfinite(v):
                continue
            xs.append(cost.mem_saved(c) * 100)
            ys.append(v)
            labs.append(c.name)
        ax.scatter(xs, ys, s=28, color=INK2, zorder=2, edgecolor="white", linewidth=1)
        order = sorted(range(len(xs)), key=label_order(xs, ys))
        placed = []
        for i in order:
            ty = sym(ys[i])
            k = 0
            for (px, py) in placed:
                if abs(px - xs[i]) < 9 and abs(py - ty) < 0.35:
                    k += 1
            placed.append((xs[i], ty))
            ax.annotate(labs[i], (xs[i], ys[i]), xytext=(5, 2 - 9 * k), textcoords="offset points", fontsize=6.5,
                        color=INK2)
        if win == uni and win in labs:
            j = labs.index(win)
            ax.scatter([xs[j]], [ys[j]], s=120, color=BLUE, zorder=3, edgecolor="white", linewidth=2,
                       label=f"winner (also universal): {win}")
        else:
            for name, col, tag in [(uni, ORANGE, "universal"), (win, BLUE, "winner")]:
                if name in labs:
                    j = labs.index(name)
                    ax.scatter([xs[j]], [ys[j]], s=110, color=col, zorder=3, edgecolor="white", linewidth=2,
                               label=f"{tag}: {name}")
        ax.axhline(3, color=RED, linestyle="--", linewidth=1.2, label="3% limit")
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(bottom=min(-1.5, min(ys) * 1.3))
        ax.set_xlabel("Memory saved vs INT16 (%)")
        unit = "percentage points" if ctx == "retrieval" else "% perplexity increase"
        ax.set_ylabel(f"Loss vs INT16 ({unit}, symlog)")
        nf = sum(1 for c in GRID if c.name in ls and not math.isfinite(ls[c.name][ctx]))
        extra = f"  ({nf} configs filtered by the 10% funnel, not shown)" if nf else ""
        ax.set_title(f"{NAMES[ctx]}: memory saved vs loss, selection split{extra}", color=INK, loc="left")
        ax.legend(loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(RES / f"tradeoff_{ctx}.png", dpi=150)
        plt.close(fig)


def pair_bars(ls, pairs, fname, title, labels):
    n = len(pairs)
    cols = min(n, 5)
    rows = int(math.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.0 * rows + 0.6), squeeze=False)
    x = np.arange(len(CONTEXTS))
    i = 0
    while i < rows * cols:
        ax = axs[i // cols][i % cols]
        if i >= n:
            ax.axis("off")
            i += 1
            continue
        a, b = pairs[i]
        j = 0
        for name, col, off in [(a, BLUE, -0.2), (b, ORANGE, 0.2)]:
            vals = []
            for ctx in CONTEXTS:
                v = ls.get(name, {}).get(ctx, math.nan)
                vals.append(v if math.isfinite(v) else math.nan)
            ax.bar(x + off, vals, width=0.38, color=col, label=labels[j] if i == 0 else None,
                   edgecolor="white", linewidth=1)
            k = 0
            while k < len(vals):
                if math.isnan(vals[k]):
                    ax.text(x[k] + off, 0, "filtered", rotation=90, fontsize=6, ha="center", va="bottom",
                            color=INK2)
                k += 1
            j += 1
        ax.axhline(3, color=RED, linestyle="--", linewidth=1)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(-1.5, None)
        ax.set_xticks(x)
        ax.set_xticklabels(["prose", "long", "code", "numeric", "retr."], fontsize=7)
        ax.set_title(f"{a}\nvs {b}", fontsize=7.5, color=INK)
        if i % cols == 0:
            ax.set_ylabel("loss (% / pp, symlog)")
        i += 1
    fig.legend(loc="upper right", frameon=False, ncol=2)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(RES / fname, dpi=150)
    plt.close(fig)


def retrieval_lengths(fa):
    bl = D.acc_by_length("sel")
    names = ["int16"]
    for n in list(fa["selection_winners"].values()) + [fa["universal"]["config"]["name"], "k8v8_asym_pow2",
                                                       "k4v4_asym_pow2"]:
        if n not in names and n in set(bl.config):
            names.append(n)
    names = names[:6]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    k = 0
    for task in ["passkey", "kv_retrieval"]:
        ax = axs[k]
        i = 0
        while i < len(names):
            sub = bl[(bl.config == names[i]) & (bl.task == task)].sort_values("length")
            if len(sub):
                ax.plot(sub.length, sub.correct * 100, marker="o", markersize=6, linewidth=2,
                        color=SERIES[i], label=names[i])
            i += 1
        ax.axhline(60, color=INK2, linestyle=":", linewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1024, 2048, 4096, 8192])
        ax.set_xticklabels(["1k", "2k", "4k", "8k"])
        ax.set_ylim(-3, 103)
        ax.set_xlabel("Context length (tokens)")
        ax.set_ylabel("Exact-match accuracy (%)")
        ax.set_title(f"{task} (dotted: 60% baseline cut; equal lines overlap)", loc="left", color=INK)
        k += 1
    axs[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(RES / "retrieval_vs_length.png", dpi=150)
    plt.close(fig)


def pca_energy():
    d = pd.read_csv(RES / "pca_energy.csv")
    g = d.groupby(["kind", "r", "layer"]).energy.mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for kind, col in [("K", BLUE), ("V", ORANGE)]:
        for r, ls in [(48, "-"), (32, "--")]:
            s = g[(g.kind == kind) & (g.r == r)]
            ax.plot(s.layer, s.energy * 100, color=col, linestyle=ls, linewidth=2, marker="o", markersize=4,
                    label=f"{kind}, r={r}")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Retained energy (%, mean over 2 KV heads)")
    ax.set_title("PCA retained energy per layer (uncentered, calibration data)", loc="left", color=INK)
    ax.legend(frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(RES / "pca_energy.png", dpi=150)
    plt.close(fig)


def make_all():
    st, fa, ls = ctx_data()
    tradeoff(ls, fa)
    pair_bars(ls, [("k8v8_sym_exact", "k8v8_asym_exact"), ("k8v8_sym_pow2", "k8v8_asym_pow2"),
                   ("k4v4_sym_exact", "k4v4_asym_exact"), ("k4v4_sym_pow2", "k4v4_asym_pow2")],
              "sym_vs_asym.png", "Symmetric vs asymmetric: loss per context type", ["symmetric", "asymmetric"])
    pair_bars(ls, [("k8v8_sym_exact", "k8v8_sym_pow2"), ("k8v8_asym_exact", "k8v8_asym_pow2"),
                   ("k4v4_sym_exact", "k4v4_sym_pow2"), ("k4v4_asym_exact", "k4v4_asym_pow2"),
                   ("k8v4_asym_exact", "k8v4_asym_pow2"), ("k4v8_asym_exact", "k4v8_asym_pow2"),
                   ("r48_k8v8_asym_exact", "r48_k8v8_asym_pow2"), ("r48_k4v4_asym_exact", "r48_k4v4_asym_pow2"),
                   ("r32_k8v8_asym_exact", "r32_k8v8_asym_pow2"), ("r32_k4v4_asym_exact", "r32_k4v4_asym_pow2")],
              "exact_vs_pow2.png", "Exact vs power-of-2 scale: loss per context type", ["exact", "pow2"])
    pair_bars(ls, [("k8v4_asym_exact", "k4v8_asym_exact"), ("k8v4_asym_pow2", "k4v8_asym_pow2"),
                   ("vr32", "kr32")],
              "k_vs_v.png", "Which side is more sensitive? (blue = keys kept precise, orange = values kept precise)",
              ["K precise (V compressed)", "V precise (K compressed)"])
    pair_bars(ls, [("k4v4_sym_pow2", "r32_k8v8_asym_pow2")], "equal_memory.png",
              "Equal memory (544 bits): more numbers at 4 bits vs 32 numbers at 8 bits",
              ["k4v4_sym_pow2", "r32_k8v8_asym_pow2"])
    retrieval_lengths(fa)
    pca_energy()
