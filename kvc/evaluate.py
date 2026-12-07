import torch

from kvc.cache import KVCCache
from kvc.tasks import answer, greedy, make

CHUNK = 256


def logits(model, ids, cfg, pca, keep):
    c = KVCCache(cfg, pca)
    with torch.no_grad():
        out = model(input_ids=ids, past_key_values=c, use_cache=True, logits_to_keep=keep)
    return out.logits[0, :-1].float()


def ref_lp(model, ids, sf, cfg, pca):
    # log-probs [n_scored, V] of the reference config on the scored positions
    lg = logits(model, ids, cfg, pca, ids.shape[1] - sf + 1)
    return torch.log_softmax(lg, -1)


def ppl_item(model, ids, sf, cfg, pca, ref):
    tgt = ids[0, sf:]
    lg = logits(model, ids, cfg, pca, ids.shape[1] - sf + 1)
    n = lg.shape[0]
    nll = 0.0
    kl = 0.0
    top = 0
    i = 0
    while i < n:
        j = min(i + CHUNK, n)
        lp = torch.log_softmax(lg[i:j], -1)
        nll += float(-lp.gather(1, tgt[i:j, None]).sum())
        if ref is not None:
            r = ref[i:j]
            kl += float((r.exp() * (r - lp)).sum())
            top += int((r.argmax(-1) == lp.argmax(-1)).sum())
        i = j
    return {"nll_sum": nll, "n": n, "kl_sum": kl, "top1_sum": top}


def retrieval_item(model, tok, task, L, depth, trial, split, cfg, pca, dev):
    text, key = make(task, tok, L, depth, trial, split)
    ids = tok(text, return_tensors="pt").input_ids.to(dev)
    out = greedy(model, tok, ids, KVCCache(cfg, pca))
    got = answer(out)
    return {"correct": int(got == key), "key": key, "out": out, "ntok": ids.shape[1]}
