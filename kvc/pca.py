import csv

import torch
from transformers import DynamicCache

from kvc.env import RES, log


class RecordingCache(DynamicCache):
    def __init__(self):
        super().__init__()
        self.ks = {}
        self.vs = {}

    def update(self, k, v, li, *args, **kwargs):
        self.ks.setdefault(li, []).append(k.detach().cpu())
        self.vs.setdefault(li, []).append(v.detach().cpu())
        return super().update(k, v, li, *args, **kwargs)


def calib_windows(tok, n=8, L=512):
    from datasets import load_dataset
    out = []
    d = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ids = tok("\n\n".join(d["text"][:6000]), return_tensors="pt").input_ids
    i = 0
    while i < n:
        out.append(ids[:, i * L:(i + 1) * L])
        i += 1
    try:
        m = load_dataset("google-research-datasets/mbpp", split="train")
        cids = tok("\n\n".join(m["code"]), return_tensors="pt").input_ids
    except Exception as e:
        log(f"MBPP failed for PCA calibration ({e!r}); used more WikiText-2 train instead.")
        cids = ids[:, n * L:]
    i = 0
    while i < n:
        out.append(cids[:, i * L:(i + 1) * L])
        i += 1
    return out


def fit(xs):
    # xs [h, N, d] -> eigvecs [h, d, d] (columns sorted by eigenvalue, descending), eigvals [h, d]
    x = xs.double()
    c = torch.einsum("hnd,hne->hde", x, x) / x.shape[1]
    e, v = torch.linalg.eigh(c)
    e = torch.flip(e, [-1])
    v = torch.flip(v, [-1])
    return v.float(), e.float()


def calibrate(model, tok, dev):
    wins = calib_windows(tok)
    rec = {}
    i = 0
    while i < len(wins):
        c = RecordingCache()
        with torch.no_grad():
            model(input_ids=wins[i].to(dev), past_key_values=c, use_cache=True)
        for li in c.ks:
            rec.setdefault(li, {"K": [], "V": []})
            rec[li]["K"].append(c.ks[li][0][0])
            rec[li]["V"].append(c.vs[li][0][0])
        print(f"[pca] window {i + 1}/{len(wins)}", flush=True)
        i += 1
    nl = len(rec)
    out = {"K": [], "V": [], "eK": [], "eV": []}
    li = 0
    while li < nl:
        for kind in ["K", "V"]:
            xs = torch.cat(rec[li][kind], 1)
            v, e = fit(xs)
            out[kind].append(v)
            out["e" + kind].append(e)
        li += 1
    for kind in ["K", "V", "eK", "eV"]:
        out[kind] = torch.stack(out[kind])
    return out


def energy_rows(pca):
    rows = []
    nl = pca["eK"].shape[0]
    nh = pca["eK"].shape[1]
    li = 0
    while li < nl:
        for kind in ["K", "V"]:
            h = 0
            while h < nh:
                e = pca["e" + kind][li, h].clamp(min=0)
                for r in [48, 32]:
                    rows.append({"layer": li, "kind": kind, "head": h, "r": r,
                                 "energy": float(e[:r].sum() / e.sum())})
                h += 1
        li += 1
    return rows


def save(pca, path=None):
    path = path or RES / "pca.pt"
    torch.save(pca, path)
    rows = energy_rows(pca)
    with open(RES / "pca_energy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def load(dev, path=None):
    path = path or RES / "pca.pt"
    if not path.exists():
        return None
    p = torch.load(path)
    return {"K": p["K"].to(dev), "V": p["V"].to(dev), "eK": p["eK"], "eV": p["eV"]}
