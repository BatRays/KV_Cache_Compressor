"""Phases 4 to 8 end to end. Resumable: rerun to continue where it stopped."""
import argparse
import json
import math

import numpy as np
import torch

from kvc import cost
from kvc import decide as D
from kvc import pca as P
from kvc.configs import GRID, get, settings
from kvc.data import CONTEXTS, DATASETS, ppl_sets
from kvc.env import MODEL, RES, TIERS, Timer, device, dims, load, log, tier_of
from kvc.evaluate import ppl_item, ref_lp, retrieval_item
from kvc.tasks import DEPTHS, make

STATE = RES / "state.json"
TASKS = ["passkey", "kv_retrieval"]


def state():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {}


def save_state(s):
    STATE.write_text(json.dumps(s, indent=2))


def run_ppl(model, pca, sets, names, split, dev, stage):
    d = D.read(D.PPL_ITEMS, D.PPL_COLS)
    done = set(zip(d.config, d.dataset, d.split, d.widx.astype(int))) if len(d) else set()
    jobs = []
    for ds in DATASETS:
        wi = 0
        while wi < len(sets[ds][split]):
            todo = [n for n in names if (n, ds, split, wi) not in done]
            if todo:
                jobs.append((ds, wi, todo))
            wi += 1
    tm = Timer(sum(len(j[2]) for j in jobs))
    ref_cfg = get("int16")
    for ds, wi, todo in jobs:
        w = sets[ds][split][wi]
        ids = w["ids"].to(dev)
        sf = w["score_from"]
        ref = ref_lp(model, ids, sf, ref_cfg, pca)
        for n in todo:
            r = ppl_item(model, ids, sf, get(n), pca, ref)
            if not math.isfinite(r["nll_sum"]):
                log(f"config {n} gave NaN/inf NLL on {ds} window {wi} ({split}); recorded and excluded from decisions.")
            D.append(D.PPL_ITEMS, D.PPL_COLS, dict(config=n, dataset=ds, split=split, widx=wi, **r))
            print(f"[{stage}] {n:24s} {ds:10s} win {wi} ppl {math.exp(r['nll_sum'] / r['n']):8.3f} | {tm.tick()}",
                  flush=True)
        del ref
        if dev == "mps":
            torch.mps.empty_cache()


def ret_items(kept):
    out = []
    for task in TASKS:
        for L in kept.get(task, []):
            for dp in DEPTHS:
                out.append((task, L, dp))
    return out


def run_ret(model, tok, pca, names, split, kept, trials, dev, stage):
    d = D.read(D.RET_ITEMS, D.RET_COLS)
    done = set(zip(d.config, d.task, d.split, d.length.astype(int), d.depth.astype(float),
                   d.trial.astype(int))) if len(d) else set()
    jobs = []
    for task, L, dp in ret_items(kept):
        t = 0
        while t < trials:
            todo = [n for n in names if (n, task, split, L, dp, t) not in done]
            if todo:
                jobs.append((task, L, dp, t, todo))
            t += 1
    tm = Timer(sum(len(j[4]) for j in jobs))
    for task, L, dp, t, todo in jobs:
        for n in todo:
            r = retrieval_item(model, tok, task, L, dp, t, split, get(n), pca, dev)
            D.append(D.RET_ITEMS, D.RET_COLS, dict(config=n, task=task, split=split, length=L, depth=dp, trial=t,
                                                   correct=r["correct"], key=r["key"], out=repr(r["out"]),
                                                   ntok=r["ntok"]))
            print(f"[{stage}] {n:24s} {task:12s} L{L} d{dp} t{t} ok={r['correct']} | {tm.tick()}", flush=True)
        if dev == "mps":
            torch.mps.empty_cache()


def funnel_configs():
    p = D.agg_ppl("sel")
    out = ["fp", "int16"]
    for c in GRID:
        if c.name in out:
            continue
        sub = p[p.config == c.name]
        if len(sub) == len(DATASETS) and bool((sub.loss <= 10).all()):
            out.append(c.name)
    return out


def baseline(model, tok, pca, tc, dev, st):
    if "kept" in st:
        return st["kept"]
    full = {"passkey": tc["pk_lens"], "kv_retrieval": tc["kv_lens"]}
    run_ret(model, tok, pca, ["int16"], "sel", full, tc["trials"], dev, "B-baseline")
    bl = D.acc_by_length("sel")
    kept = {}
    for task in TASKS:
        kept[task] = []
        for L in full[task]:
            a = bl[(bl.config == "int16") & (bl.task == task) & (bl.length == L)].correct
            acc = float(a.iloc[0])
            if acc >= 0.6:
                kept[task].append(L)
            else:
                log(f"baseline check: int16 accuracy on {task} at {L} tokens is {acc:.0%} (< 60%); length dropped.")
        if not kept[task]:
            log(f"baseline check: {task} dropped entirely (int16 < 60% at every length); "
                f"exact-retrieval loss uses the remaining task only.")
    return kept


def feats_sets(sets, tok, kept, trials, split):
    f = {}
    for ds in DATASETS:
        f[ds] = []
        for w in sets[ds][split]:
            f[ds].append(D.text_feats(w["text"], w["ids"].shape[1]))
    rf = []
    for task, L, dp in ret_items(kept):
        t = 0
        while t < trials:
            text, key = make(task, tok, L, dp, t, split)
            rf.append(((task, L, dp, t), D.text_feats(text, len(tok(text).input_ids))))
            t += 1
    return f, rf


def adaptive_eval(pmap, uni, th, fs, rfs, kept):
    pd_ = D.read(D.PPL_ITEMS, D.PPL_COLS)
    pd_ = pd_[pd_.split == "conf"]
    rd = D.ret_frame("conf", kept)
    res = {"detector": {}, "adaptive": {}, "universal": {}}
    hits = 0
    tot = 0
    mem_ad = {}
    loss_ad = {}
    for ds, ctx in DATASETS.items():
        nll = 0.0
        n = 0
        mems = []
        right = 0
        i = 0
        while i < len(fs[ds]):
            pred = D.detect(fs[ds][i], th)
            cfg = pmap[pred]
            right += int(D.true_match(pred, ctx))
            row = pd_[(pd_.config == cfg) & (pd_.dataset == ds) & (pd_.widx == i)].iloc[0]
            nll += row.nll_sum
            n += row.n
            mems.append(cost.mem_saved(get(cfg)) * 100)
            i += 1
        ref = pd_[(pd_.config == "int16") & (pd_.dataset == ds)]
        ppl_ref = math.exp(ref.nll_sum.sum() / ref.n.sum())
        loss_ad[ctx] = (math.exp(nll / n) / ppl_ref - 1) * 100
        mem_ad[ctx] = float(np.mean(mems))
        res["detector"][ctx] = right / len(fs[ds])
        hits += right
        tot += len(fs[ds])
    accs = {}
    refs = {}
    mems = []
    right = 0
    for key, f in rfs:
        task, L, dp, t = key
        pred = D.detect(f, th)
        cfg = pmap[pred]
        right += int(D.true_match(pred, "retrieval"))
        sel = rd[(rd.task == task) & (rd.length == L) & (rd.depth == dp) & (rd.trial == t)]
        accs.setdefault(task, []).append(int(sel[sel.config == cfg].correct.iloc[0]))
        refs.setdefault(task, []).append(int(sel[sel.config == "int16"].correct.iloc[0]))
        mems.append(cost.mem_saved(get(cfg)) * 100)
    if rfs:
        loss_ad["retrieval"] = max((np.mean(refs[t]) - np.mean(accs[t])) * 100 for t in accs)
        mem_ad["retrieval"] = float(np.mean(mems))
        res["detector"]["retrieval"] = right / len(rfs)
        hits += right
        tot += len(rfs)
    res["detector"]["overall"] = hits / tot
    res["adaptive"] = {"loss": loss_ad, "mem_saved_per_context": mem_ad,
                       "mem_saved_avg": float(np.mean(list(mem_ad.values()))),
                       "worst_loss": max(loss_ad.values())}
    cl = D.losses("conf", kept)[uni]
    res["universal"] = {"config": uni, "loss": cl, "mem_saved_avg": cost.mem_saved(get(uni)) * 100,
                        "worst_loss": max(cl.values())}
    return res


def export_proj(pca, names):
    out = RES / "final_proj"
    out.mkdir(exist_ok=True)
    for n in names:
        c = get(n)
        for kind, r in [("K", c.kr), ("V", c.vr)]:
            if r >= 64:
                continue
            li = 0
            while li < pca[kind].shape[0]:
                np.save(out / f"L{li}_{kind}_r{r}.npy", pca[kind][li][:, :, :r].cpu().numpy())
                li += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--tier", type=int, default=None)
    ap.add_argument("--stop", default="all", choices=["pca", "A", "B", "all"])
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = device()
    tier = a.tier or tier_of(dev)
    tc = TIERS[tier]
    log(f"run_all: device {dev}, tier {tier} ({'override' if a.tier else 'auto'}).")
    model, tok = load(a.model, dev)
    print("model dims:", dims(model), "device:", dev, "tier:", tier, flush=True)
    st = state()

    pca = P.load(dev)
    if pca is None:
        P.save(P.calibrate(model, tok, dev))
        pca = P.load(dev)
    if a.stop == "pca":
        return

    sets = ppl_sets(tok, tc)
    with torch.no_grad():
        run_ppl(model, pca, sets, [c.name for c in GRID], "sel", dev, "A")
    funnel = funnel_configs()
    st["funnel"] = funnel
    save_state(st)
    D.write_results({}, funnel)
    if a.stop == "A":
        return

    with torch.no_grad():
        kept = baseline(model, tok, pca, tc, dev, st)
        st["kept"] = kept
        save_state(st)
        run_ret(model, tok, pca, funnel, "sel", kept, tc["trials"], dev, "B")
    D.write_results(kept, funnel)
    if a.stop == "B":
        return

    ls = D.losses("sel", kept, funnel)
    win = {}
    nets = {}
    for ctx in CONTEXTS:
        win[ctx], nets[ctx] = D.winner(ls, ctx)
    uni, unets = D.universal(ls)
    robust = {}
    for w in [5, 20]:
        robust[w] = {ctx: D.winner(ls, ctx, w)[0] for ctx in CONTEXTS}
        robust[w]["universal"] = D.universal(ls, w)[0]
    sel_win = dict(win)
    sel_uni = uni

    fs, rfs = feats_sets(sets, tok, kept, tc["trials"], "sel")
    th = D.thresholds(fs)

    excl = {ctx: set() for ctx in CONTEXTS}
    uexcl = set()
    replaced = []
    with torch.no_grad():
        while True:
            need = sorted(set(["int16", uni] + list(win.values())))
            run_ppl(model, pca, sets, need, "conf", dev, "C")
            run_ret(model, tok, pca, need, "conf", kept, tc["trials"], dev, "C")
            cl = D.losses("conf", kept)
            changed = False
            for ctx in CONTEXTS:
                if cl[win[ctx]][ctx] > 3:
                    old = win[ctx]
                    excl[ctx].add(old)
                    win[ctx], nets[ctx] = D.winner(ls, ctx, exclude=excl[ctx])
                    msg = f"confirmation: {old} broke 3% on {ctx} ({cl[old][ctx]:.2f}); replaced by {win[ctx]}."
                    log(msg)
                    replaced.append(msg)
                    changed = True
            if max(cl[uni].values()) > 3:
                old = uni
                uexcl.add(old)
                uni, unets = D.universal(ls, exclude=uexcl)
                msg = f"confirmation: universal {old} broke 3% ({max(cl[old].values()):.2f}); replaced by {uni}."
                log(msg)
                replaced.append(msg)
                changed = True
            if not changed:
                break

    pmap = D.policy_map(win)
    cfs, crfs = feats_sets(sets, tok, kept, tc["trials"], "conf")
    ad = adaptive_eval(pmap, uni, th, cfs, crfs, kept)
    gain = ad["adaptive"]["mem_saved_avg"] - ad["universal"]["mem_saved_avg"]
    rec = "adaptive" if gain >= 10 and ad["adaptive"]["worst_loss"] <= 3 else "universal"
    D.write_results(kept, funnel)

    cl = D.losses("conf", kept)
    per = {}
    for ctx in CONTEXTS:
        n = win[ctx]
        c = get(n)
        per[ctx] = {"config": settings(c), "sel_loss": ls[n][ctx], "conf_loss": cl[n][ctx],
                    "mem_saved": cost.mem_saved(c) * 100, "compute_rel": cost.compute_rel(c),
                    "ratio": cost.ratio(c), "bits": cost.bits(c), "net": D.net(n, ls[n][ctx], 10)}
    out = {
        "model": a.model, "device": dev, "tier": tier, "W": 10,
        "per_context": per,
        "selection_winners": sel_win, "selection_universal": sel_uni,
        "universal": {"config": settings(get(uni)), "sel_loss": ls[uni], "conf_loss": cl[uni],
                      "mem_saved": cost.mem_saved(get(uni)) * 100, "compute_rel": cost.compute_rel(get(uni)),
                      "mean_net": unets.get(uni, 0.0)},
        "detector": {"thresholds": th, "policy": pmap,
                     "rules": ["code_frac > t_code -> code", "digit_frac > t_num -> numeric/retrieval (more conservative)",
                               "tokens >= t_long -> long_docs", "else -> short_prose"]},
        "confirmation": ad, "replacements": replaced,
        "robustness": {"W5": robust[5], "W10": dict(sel_win, universal=sel_uni), "W20": robust[20]},
        "recommendation": rec, "adaptive_mem_gain_pts": gain,
        "kept_retrieval_lengths": kept, "funnel": funnel,
    }
    (RES / "final_algorithm.json").write_text(json.dumps(out, indent=2, default=float))
    export_proj(pca, sorted(set(list(win.values()) + [uni])))
    st["done"] = True
    save_state(st)

    from kvc import plots
    plots.make_all()
    print("DONE. recommendation:", rec, "| winners:", win, "| universal:", uni, flush=True)


if __name__ == "__main__":
    main()
