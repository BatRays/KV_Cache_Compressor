import json
import math

from kvc import cost
from kvc import decide as D
from kvc.configs import GRID, get
from kvc.data import CONTEXTS, DATASETS
from kvc.env import RES


def f(v, d=2):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "nan"
    if isinstance(v, float) and math.isinf(v):
        return "filtered"
    return f"{v:.{d}f}"


def md(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def build():
    st = json.loads((RES / "state.json").read_text())
    kept = st.get("kept", {})
    funnel = st.get("funnel")
    ls = D.losses("sel", kept, funnel)
    p = D.agg_ppl("sel")
    parts = ["# Result tables (selection split)\n"]
    head = ["config", "bits", "ratio", "mem saved %", "compute_rel", "kv MB @4k", "proj KB"] + [c for c in CONTEXTS] + ["funnel"]
    rows = []
    for c in GRID:
        if c.name not in ls:
            continue
        r = [c.name, f(cost.bits(c), 0), f(cost.ratio(c), 3), f(cost.mem_saved(c) * 100, 1),
             f(cost.compute_rel(c), 3), f(cost.kv_mb(c), 2), f(cost.proj_bits(c) / 8 / 1024, 0)]
        r += [f(ls[c.name][ctx]) for ctx in CONTEXTS]
        r.append("pass" if funnel and c.name in funnel else "filtered")
        rows.append(r)
    parts.append("## Loss matrix (% perplexity increase; retrieval in percentage points)\n")
    parts.append(md(head, rows))
    for ds, ctx in DATASETS.items():
        parts.append(f"\n## {ctx} ({ds})\n")
        rows = []
        for c in GRID:
            s = p[(p.config == c.name) & (p.dataset == ds)]
            if not len(s):
                continue
            s = s.iloc[0]
            loss = float(s.loss)
            fe = "yes" if loss <= 3 else "no"
            nt = D.net(c.name, loss, 10) if c.name != "fp" else math.nan
            rows.append([c.name, f(s.ppl, 3), f(s.kl, 4), f(s.top1 * 100, 1), f(loss), f(nt, 1), fe])
        parts.append(md(["config", "ppl", "KL", "top-1 agree %", "loss %", "net (W=10)", "feasible"], rows))
    r = D.agg_ret("sel", kept)
    parts.append("\n## retrieval (selection split, pooled over kept lengths and depths)\n")
    parts.append(f"Kept lengths: {kept}\n")
    rows = []
    for c in GRID:
        sub = r[r.config == c.name]
        if not len(sub):
            if c.name in ls:
                rows.append([c.name, "filtered", "filtered", "filtered", "-"])
            continue
        acc = {t: sub[sub.task == t].acc for t in ["passkey", "kv_retrieval"]}
        pa = float(acc["passkey"].iloc[0]) * 100 if len(acc["passkey"]) else math.nan
        ka = float(acc["kv_retrieval"].iloc[0]) * 100 if len(acc["kv_retrieval"]) else math.nan
        loss = ls[c.name]["retrieval"]
        nt = D.net(c.name, loss, 10) if c.name != "fp" else math.nan
        rows.append([c.name, f(pa, 1), f(ka, 1), f(loss, 1), f(nt, 1)])
    parts.append(md(["config", "passkey acc %", "kv acc %", "loss pp (max)", "net (W=10)"], rows))
    bl = D.acc_by_length("sel")
    parts.append("\n## retrieval accuracy by length (selection split)\n")
    rows = []
    for c in GRID:
        sub = bl[bl.config == c.name]
        if not len(sub):
            continue
        cells = []
        for t in ["passkey", "kv_retrieval"]:
            for L in [1024, 2048, 4096, 8192]:
                v = sub[(sub.task == t) & (sub.length == L)].correct
                cells.append(f(float(v.iloc[0]) * 100, 0) if len(v) else "-")
        rows.append([c.name] + cells)
    parts.append(md(["config", "pk 1k", "pk 2k", "pk 4k", "pk 8k", "kv 1k", "kv 2k", "kv 4k", "kv 8k"], rows))
    cl = D.losses("conf", kept)
    if cl:
        parts.append("\n## Confirmation split losses\n")
        rows = []
        for n, row in cl.items():
            rows.append([n] + [f(row[ctx]) for ctx in CONTEXTS])
        parts.append(md(["config"] + CONTEXTS, rows))
    (RES / "tables.md").write_text("\n".join(parts) + "\n")
    return ls


if __name__ == "__main__":
    build()
