"""Supplementary diagnostic (not part of the decision): does PCA calibrated on longer windows fix r48?

The grid's basis uses 512-token calibration windows. Post-RoPE keys rotate further at later positions,
so this refits the basis on 2048-token windows (same 16k calibration tokens: 4 WikiText-2 train + 4 MBPP)
and re-evaluates r48 and kr32 on the short-prose and long-document selection windows.
"""
import csv
import math

import torch

from kvc import pca as P
from kvc.configs import get
from kvc.data import ppl_sets
from kvc.env import RES, TIERS, device, load
from kvc.evaluate import ppl_item, ref_lp


def main():
    dev = device()
    model, tok = load(dev=dev)
    wins = P.calib_windows(tok, n=8, L=512)
    w2 = P.calib_windows(tok, n=4, L=2048)
    rec = {}
    for w in w2:
        c = P.RecordingCache()
        with torch.no_grad():
            model(input_ids=w.to(dev), past_key_values=c, use_cache=True)
        for li in c.ks:
            rec.setdefault(li, {"K": [], "V": []})
            rec[li]["K"].append(c.ks[li][0][0])
            rec[li]["V"].append(c.vs[li][0][0])
    out = {"K": [], "V": []}
    li = 0
    while li < len(rec):
        for kind in ["K", "V"]:
            v, e = P.fit(torch.cat(rec[li][kind], 1))
            out[kind].append(v)
        li += 1
    long_pca = {"K": torch.stack(out["K"]).to(dev), "V": torch.stack(out["V"]).to(dev)}
    base_pca = P.load(dev)
    sets = ppl_sets(tok, TIERS[2])
    rows = []
    for ds in ["wikitext2", "pg19"]:
        acc = {}
        for w in sets[ds]["sel"]:
            ids = w["ids"].to(dev)
            sf = w["score_from"]
            ref = ref_lp(model, ids, sf, get("int16"), base_pca)
            for tag, pc in [("calib512", base_pca), ("calib2048", long_pca)]:
                for n in ["int16", "r48", "kr32", "vr32"]:
                    r = ppl_item(model, ids, sf, get(n), pc, ref)
                    a = acc.setdefault((tag, n), [0.0, 0])
                    a[0] += r["nll_sum"]
                    a[1] += r["n"]
        for (tag, n), (s, k) in acc.items():
            rows.append({"dataset": ds, "calibration": tag, "config": n, "ppl": math.exp(s / k)})
        print(ds, "done", flush=True)
    with open(RES / "diag_pca_calib_length.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "calibration", "config", "ppl"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
