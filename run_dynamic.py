"""Dynamic (context-aware) policy: different configs per context type, chosen at prefill by a rule-based detector.

The spec's decision rule (W = 10) picked k8v4_asym_pow2 for every context, so its adaptive policy collapsed to one
config. This builds the dynamic policy the spec's own robustness check points to (W = 5, the 3% hard limit unchanged),
fixes the detector's misroutes, and measures it on the confirmation split. Run after run_all.py.
"""
import json
import math
import re

import numpy as np
import torch

from kvc import cost
from kvc import decide as D
from kvc.configs import get, settings
from kvc.data import CONTEXTS, DATASETS, ppl_sets
from kvc.env import RES, TIERS, device, load, log, tier_of
from run_all import feats_sets, run_ppl, run_ret

W = 5
OUT = RES / "dynamic_algorithm.json"


def rep_frac(text):
    # fraction of sentences/lines (> 10 chars) that are exact repeats of an earlier one
    parts = [p.strip() for p in re.split(r"[.\n]", text) if len(p.strip()) > 10]
    if not parts:
        return 0.0
    return 1 - len(set(parts)) / len(parts)


def add_rep(fs, rfs, sets, split, tok, kept, trials):
    from kvc.tasks import make
    for ds in DATASETS:
        i = 0
        while i < len(fs[ds]):
            fs[ds][i]["rep"] = rep_frac(sets[ds][split][i]["text"])
            i += 1
    for key, f in rfs:
        task, L, dp, t = key
        text, _ = make(task, tok, L, dp, t, split)
        f["rep"] = rep_frac(text)


def med(vals):
    return float(np.median(vals))


def thresholds(fs, rfs):
    def pool(keys, f):
        out = []
        for k in keys:
            out += [x[f] for x in fs[k]]
        return out
    pk = [f["rep"] for key, f in rfs if key[0] == "passkey"]
    return {
        "t_num": (med(pool(["gsm8k"], "digit")) + med(pool(["wikitext2", "pg19", "humaneval"], "digit"))) / 2,
        "t_rep": (med(pk) + med(pool(["wikitext2", "pg19", "humaneval", "gsm8k"], "rep"))) / 2,
        "t_code": (med(pool(["humaneval"], "code")) + med(pool(["wikitext2", "pg19"], "code"))) / 2,
        "t_long": 2048,
    }


def detect(f, th):
    if f["digit"] > th["t_num"]:
        return "numeric"
    if f["rep"] > th["t_rep"]:
        return "retrieval"
    if f["code"] > th["t_code"]:
        return "code"
    if f["tokens"] >= th["t_long"]:
        return "long_docs"
    return "short_prose"


def true_match(pred, ctx):
    if pred == "numeric":
        return ctx in ("numeric", "retrieval")
    return pred == ctx


def policy(win):
    a = win["numeric"]
    b = win["retrieval"]
    cons = a if cost.ratio(get(a)) <= cost.ratio(get(b)) else b
    return {"numeric": cons, "retrieval": b, "code": win["code"], "long_docs": win["long_docs"],
            "short_prose": win["short_prose"]}


def evaluate(pmap, th, fs, rfs, kept, split):
    pd_ = D.read(D.PPL_ITEMS, D.PPL_COLS)
    pd_ = pd_[pd_.split == split]
    rd = D.ret_frame(split, kept)
    loss = {}
    mem = {}
    acc = {}
    routes = {}
    for ds, ctx in DATASETS.items():
        nll = 0.0
        n = 0
        mems = []
        right = 0
        i = 0
        while i < len(fs[ds]):
            pred = detect(fs[ds][i], th)
            cfg = pmap[pred]
            routes.setdefault(ctx, {}).setdefault(cfg, 0)
            routes[ctx][cfg] += 1
            right += int(true_match(pred, ctx))
            row = pd_[(pd_.config == cfg) & (pd_.dataset == ds) & (pd_.widx == i)].iloc[0]
            nll += row.nll_sum
            n += row.n
            mems.append(cost.mem_saved(get(cfg)) * 100)
            i += 1
        ref = pd_[(pd_.config == "int16") & (pd_.dataset == ds)]
        loss[ctx] = (math.exp(nll / n) / math.exp(ref.nll_sum.sum() / ref.n.sum()) - 1) * 100
        mem[ctx] = float(np.mean(mems))
        acc[ctx] = right / len(fs[ds])
    got = {}
    ref = {}
    mems = []
    right = 0
    for key, f in rfs:
        task, L, dp, t = key
        pred = detect(f, th)
        cfg = pmap[pred]
        routes.setdefault("retrieval", {}).setdefault(cfg, 0)
        routes["retrieval"][cfg] += 1
        right += int(true_match(pred, "retrieval"))
        sel = rd[(rd.task == task) & (rd.length == L) & (rd.depth == dp) & (rd.trial == t)]
        got.setdefault(task, []).append(int(sel[sel.config == cfg].correct.iloc[0]))
        ref.setdefault(task, []).append(int(sel[sel.config == "int16"].correct.iloc[0]))
        mems.append(cost.mem_saved(get(cfg)) * 100)
    loss["retrieval"] = max((np.mean(ref[t]) - np.mean(got[t])) * 100 for t in got)
    mem["retrieval"] = float(np.mean(mems))
    acc["retrieval"] = right / len(rfs)
    return {"loss": loss, "mem_saved_per_context": mem, "mem_saved_avg": float(np.mean(list(mem.values()))),
            "worst_loss": max(loss.values()), "detector_acc": acc,
            "detector_acc_balanced": float(np.mean(list(acc.values()))), "routes": routes}


def main():
    dev = device()
    tc = TIERS[tier_of(dev)]
    model, tok = load(dev=dev)
    from kvc import pca as P
    pca = P.load(dev)
    st = json.loads((RES / "state.json").read_text())
    kept = st["kept"]
    sets = ppl_sets(tok, tc)
    ls = D.losses("sel", kept, st["funnel"])
    fa = json.loads((RES / "final_algorithm.json").read_text())
    uni = fa["universal"]["config"]["name"]

    win = {}
    for ctx in CONTEXTS:
        win[ctx] = D.winner(ls, ctx, W)[0]
    sel_win = dict(win)
    fs, rfs = feats_sets(sets, tok, kept, tc["trials"], "sel")
    add_rep(fs, rfs, sets, "sel", tok, kept, tc["trials"])
    th = thresholds(fs, rfs)

    excl = {ctx: set() for ctx in CONTEXTS}
    replaced = []
    with torch.no_grad():
        while True:
            need = sorted(set(["int16", uni] + list(win.values())))
            run_ppl(model, pca, sets, need, "conf", dev, "DYN")
            run_ret(model, tok, pca, need, "conf", kept, tc["trials"], dev, "DYN")
            cl = D.losses("conf", kept)
            changed = False
            for ctx in CONTEXTS:
                if cl[win[ctx]][ctx] > 3:
                    old = win[ctx]
                    excl[ctx].add(old)
                    win[ctx] = D.winner(ls, ctx, W, exclude=excl[ctx])[0]
                    msg = f"dynamic policy confirmation: {old} broke 3% on {ctx} ({cl[old][ctx]:.2f}); replaced by {win[ctx]}."
                    log(msg)
                    replaced.append(msg)
                    changed = True
            if not changed:
                break

    pmap = policy(win)
    cfs, crfs = feats_sets(sets, tok, kept, tc["trials"], "conf")
    add_rep(cfs, crfs, sets, "conf", tok, kept, tc["trials"])
    dyn = evaluate(pmap, th, cfs, crfs, kept, "conf")
    dyn_sel = evaluate(pmap, th, fs, rfs, kept, "sel")
    cl = D.losses("conf", kept)
    univ = {"config": uni, "loss": cl[uni], "mem_saved_avg": cost.mem_saved(get(uni)) * 100,
            "worst_loss": max(cl[uni].values())}
    gain = dyn["mem_saved_avg"] - univ["mem_saved_avg"]
    per = {}
    for ctx in CONTEXTS:
        n = win[ctx]
        per[ctx] = {"config": settings(get(n)), "sel_loss": ls[n][ctx], "conf_loss": cl[n][ctx],
                    "mem_saved": cost.mem_saved(get(n)) * 100, "compute_rel": cost.compute_rel(get(n)),
                    "net_W5": D.net(n, ls[n][ctx], W)}
    out = {
        "W": W, "per_context": per, "selection_winners": sel_win, "replacements": replaced,
        "detector": {"thresholds": th, "policy": pmap,
                     "rules": ["digit_frac > t_num -> numeric/retrieval (more conservative)",
                               "repeated_sentence_frac > t_rep -> retrieval",
                               "code_frac > t_code -> code", "tokens >= t_long -> long_docs",
                               "else -> short_prose"]},
        "confirmation": {"dynamic": dyn, "universal": univ, "mem_gain_pts": gain},
        "selection": {"dynamic": dyn_sel},
        "meets_spec_10pt_rule": bool(gain >= 10 and dyn["worst_loss"] <= 3),
    }
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out["confirmation"], indent=1, default=float))


if __name__ == "__main__":
    main()
