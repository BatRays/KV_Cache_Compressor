import csv
import math

import numpy as np
import pandas as pd

from kvc import cost
from kvc.configs import GRID, features, get
from kvc.data import CONTEXTS, DATASETS
from kvc.env import RES

PPL_ITEMS = RES / "items_ppl.csv"
RET_ITEMS = RES / "items_ret.csv"
PPL_COLS = ["config", "dataset", "split", "widx", "nll_sum", "n", "kl_sum", "top1_sum"]
RET_COLS = ["config", "task", "split", "length", "depth", "trial", "correct", "key", "out", "ntok"]
RES_COLS = ["config", "context", "dataset_or_task", "split", "metric", "value", "loss",
            "bits", "ratio", "mem_saved", "compute_rel", "compute_saved"]
TASK_CTX = {"passkey": "retrieval", "kv_retrieval": "retrieval"}
CODE_CHARS = set("{}()[];=_:#<>")


def append(path, cols, row):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow({c: row[c] for c in cols})


def read(path, cols):
    if not path.exists():
        return pd.DataFrame(columns=cols)
    return pd.read_csv(path, keep_default_na=False, na_values=["nan", "NaN"])


def agg_ppl(split):
    d = read(PPL_ITEMS, PPL_COLS)
    d = d[d.split == split]
    g = d.groupby(["config", "dataset"]).agg(nll=("nll_sum", "sum"), n=("n", "sum"),
                                             kl=("kl_sum", "sum"), top=("top1_sum", "sum")).reset_index()
    g["ppl"] = np.exp(g.nll / g.n)
    g["kl"] = g.kl / g.n
    g["top1"] = g.top / g.n
    ref = g[g.config == "int16"].set_index("dataset").ppl
    g["loss"] = (g.ppl / g.dataset.map(ref.to_dict()).astype(float) - 1) * 100
    return g[["config", "dataset", "ppl", "kl", "top1", "loss"]]


def ret_frame(split, kept):
    d = read(RET_ITEMS, RET_COLS)
    d = d[d.split == split].copy()
    keep = np.zeros(len(d), dtype=bool)
    i = 0
    tl = list(zip(d.task, d.length))
    while i < len(d):
        keep[i] = tl[i][1] in kept.get(tl[i][0], [])
        i += 1
    return d[keep]


def agg_ret(split, kept):
    d = ret_frame(split, kept)
    g = d.groupby(["config", "task"]).agg(acc=("correct", "mean"), n=("correct", "size")).reset_index()
    ref = g[g.config == "int16"].set_index("task").acc
    g["loss"] = (g.task.map(ref.to_dict()).astype(float) - g.acc) * 100
    return g


def acc_by_length(split):
    d = read(RET_ITEMS, RET_COLS)
    d = d[d.split == split]
    return d.groupby(["config", "task", "length"]).correct.mean().reset_index()


def losses(split, kept, funnel=None):
    # {config: {context: loss}}; configs not run in Stage B get inf for retrieval
    out = {}
    p = agg_ppl(split)
    r = agg_ret(split, kept)
    for c in GRID:
        if c.name not in set(p.config):
            continue
        row = {}
        for ds, ctx in DATASETS.items():
            v = p[(p.config == c.name) & (p.dataset == ds)].loss
            row[ctx] = float(v.iloc[0]) if len(v) else math.nan
        rr = r[r.config == c.name]
        if len(rr) and (funnel is None or c.name in funnel):
            row["retrieval"] = float(rr.loss.max())
        else:
            row["retrieval"] = math.inf
        out[c.name] = row
    return out


def benefit(name):
    c = get(name)
    return cost.mem_saved(c) * 100 + cost.compute_saved(c) * 100


def net(name, loss, w):
    return benefit(name) - w * loss


def ok(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def pick(cands, nets):
    # rules 2 and 3: best net must be > 0, then within 2 points prefer lower compute_rel, fewer features
    if not cands:
        return "int16"
    best = max(nets[x] for x in cands)
    if best <= 0:
        return "int16"
    near = [x for x in cands if nets[x] >= best - 2]
    near.sort(key=rank_key(nets))
    return near[0]


def rank_key(nets):
    def key(x):
        return (round(cost.compute_rel(get(x)), 4), features(get(x)), -nets[x])
    return key


def winner(ls, ctx, w=10, exclude=()):
    nets = {}
    cands = []
    for name, row in ls.items():
        if name == "fp" or name in exclude:
            continue
        v = row.get(ctx)
        if not ok(v) or v > 3:
            continue
        nets[name] = net(name, v, w)
        cands.append(name)
    return pick(cands, nets), nets


def universal(ls, w=10, exclude=()):
    nets = {}
    cands = []
    for name, row in ls.items():
        if name == "fp" or name in exclude:
            continue
        vals = [row.get(c) for c in CONTEXTS]
        if not all(ok(v) and v <= 3 for v in vals):
            continue
        nets[name] = sum(net(name, v, w) for v in vals) / len(vals)
        cands.append(name)
    return pick(cands, nets), nets


def text_feats(text, ntok):
    n = max(1, len(text))
    dig = sum(ch.isdigit() for ch in text)
    code = sum(ch in CODE_CHARS for ch in text)
    return {"tokens": ntok, "digit": dig / n, "code": code / n}


def thresholds(feats):
    # feats: {dataset: [feature dicts]} from the selection split
    def med(keys, f):
        vals = []
        for k in keys:
            vals += [x[f] for x in feats[k]]
        return float(np.median(vals))
    t_code = (med(["humaneval"], "code") + med(["wikitext2", "pg19", "gsm8k"], "code")) / 2
    t_num = (med(["gsm8k"], "digit") + med(["wikitext2", "pg19", "humaneval"], "digit")) / 2
    return {"t_code": t_code, "t_num": t_num, "t_long": 2048}


def detect(f, th):
    if f["code"] > th["t_code"]:
        return "code"
    if f["digit"] > th["t_num"]:
        return "numeric"
    if f["tokens"] >= th["t_long"]:
        return "long_docs"
    return "short_prose"


def policy_map(win):
    a = win["numeric"]
    b = win["retrieval"]
    cons = a if cost.ratio(get(a)) <= cost.ratio(get(b)) else b
    return {"code": win["code"], "numeric": cons, "long_docs": win["long_docs"],
            "short_prose": win["short_prose"]}


def true_match(pred, ctx):
    if pred == "numeric":
        return ctx in ("numeric", "retrieval")
    return pred == ctx


def results_rows(split, kept, funnel):
    rows = []
    p = agg_ppl(split)
    for _, r in p.iterrows():
        c = get(r.config)
        base = cost.row(c)
        for metric in ["ppl", "kl", "top1"]:
            rows.append(dict(config=r.config, context=DATASETS[r.dataset], dataset_or_task=r.dataset, split=split,
                             metric=metric, value=r[metric], loss=r.loss, **base))
    r = agg_ret(split, kept)
    bl = acc_by_length(split)
    for _, x in r.iterrows():
        base = cost.row(get(x.config))
        rows.append(dict(config=x.config, context="retrieval", dataset_or_task=x.task, split=split,
                         metric="acc", value=x.acc, loss=x.loss, **base))
        sub = bl[(bl.config == x.config) & (bl.task == x.task)]
        for _, y in sub.iterrows():
            rows.append(dict(config=x.config, context="retrieval", dataset_or_task=x.task, split=split,
                             metric=f"acc_L{int(y.length)}", value=y.correct, loss="", **base))
    if funnel is not None and split == "sel":
        for c in GRID:
            if c.name not in funnel and c.name in set(p.config):
                base = cost.row(c)
                for t in ["passkey", "kv_retrieval"]:
                    rows.append(dict(config=c.name, context="retrieval", dataset_or_task=t, split=split,
                                     metric="acc", value="filtered", loss="", **base))
    return rows


def write_results(kept, funnel):
    rows = results_rows("sel", kept, funnel) + results_rows("conf", kept, None)
    with open(RES / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RES_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r[c] for c in RES_COLS})
