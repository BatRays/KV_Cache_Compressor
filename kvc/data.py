import random

import torch

from kvc.env import RES, log

DATASETS = {
    "wikitext2": "short_prose",
    "pg19": "long_docs",
    "humaneval": "code",
    "gsm8k": "numeric",
}
CONTEXTS = ["short_prose", "long_docs", "code", "numeric", "retrieval"]


def text_wikitext():
    from datasets import load_dataset
    try:
        d = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    except Exception as e:
        log(f"Salesforce/wikitext failed ({e!r}); used fallback `wikitext`.")
        d = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    return "\n\n".join(d["text"])


def text_code():
    from datasets import load_dataset
    try:
        d = load_dataset("openai/openai_humaneval", split="test")
        docs = []
        i = 0
        while i < len(d):
            docs.append(d[i]["prompt"] + d[i]["canonical_solution"])
            i += 1
        return "\n\n".join(docs)
    except Exception as e:
        log(f"HumanEval failed ({e!r}); used codeparrot-clean-valid streamed.")
        d = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)
        docs = []
        for r in d:
            docs.append(r["content"])
            if len(docs) >= 300:
                break
        return "\n\n".join(docs)


def text_gsm8k():
    from datasets import load_dataset
    try:
        d = load_dataset("openai/gsm8k", "main", split="test")
        docs = []
        i = 0
        while i < len(d):
            docs.append(d[i]["question"] + "\n" + d[i]["answer"])
            i += 1
    except Exception as e:
        log(f"GSM8K failed ({e!r}); used ChilleD/SVAMP.")
        d = load_dataset("ChilleD/SVAMP", split="test")
        docs = []
        i = 0
        while i < len(d):
            docs.append(d[i]["Body"] + " " + d[i]["Question"] + "\n" + str(d[i]["Answer"]))
            i += 1
    return "\n\n".join(docs)


def stream_windows(text, tok, L, n, seed):
    ids = tok(text, return_tensors="pt").input_ids[0]
    nw = len(ids) // L
    idx = list(range(nw))
    random.Random(seed).shuffle(idx)
    if nw < 2 * n:
        log(f"only {nw} windows of {L} available; selection and confirmation each get {nw // 2}.")
        n = nw // 2
    sel = sorted(idx[:n])
    conf = sorted(idx[n:2 * n])
    out = {"sel": [], "conf": []}
    for name, lst in [("sel", sel), ("conf", conf)]:
        for j in lst:
            w = ids[j * L:(j + 1) * L].unsqueeze(0)
            out[name].append({"ids": w, "score_from": 1, "text": tok.decode(w[0])})
    return out


def long_windows(tok, L, n):
    from datasets import load_dataset
    books = []
    try:
        d = load_dataset("emozilla/pg19-test", split="test", streaming=True)
        for r in d:
            t = r["text"]
            if len(t) > 80000:
                books.append(t[20000:20000 + 12 * L])
            if len(books) >= 2 * n:
                break
        src = "pg19"
    except Exception as e:
        log(f"pg19-test failed ({e!r}); used wikitext-103 test articles.")
        d = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        art = []
        cur = []
        for line in d["text"]:
            if line.startswith(" = ") and not line.startswith(" = = ") and cur:
                art.append("".join(cur))
                cur = []
            cur.append(line)
        art.append("".join(cur))
        for a in art:
            if len(tok(a).input_ids) >= L:
                books.append(a)
            if len(books) >= 2 * n:
                break
        src = "wikitext103"
    out = {"sel": [], "conf": []}
    i = 0
    while i < len(books):
        ids = tok(books[i], return_tensors="pt").input_ids[:, :L]
        if ids.shape[1] == L:
            key = "sel" if len(out["sel"]) < n else "conf"
            out[key].append({"ids": ids, "score_from": L - 1024, "text": tok.decode(ids[0])})
        i += 1
    return out, src


def ppl_sets(tok, tier_cfg):
    cache = RES / f"windows_t{tier_cfg['n_win']}_{tier_cfg['long_len']}.pt"
    if cache.exists():
        return torch.load(cache)
    n = tier_cfg["n_win"]
    sets = {}
    sets["wikitext2"] = stream_windows(text_wikitext(), tok, 1024, n, 11)
    sets["humaneval"] = stream_windows(text_code(), tok, 1024, n, 12)
    sets["gsm8k"] = stream_windows(text_gsm8k(), tok, 1024, n, 13)
    sets["pg19"], src = long_windows(tok, tier_cfg["long_len"], tier_cfg["n_long"])
    if src != "pg19":
        log("long-document context used the wikitext-103 fallback.")
    torch.save(sets, cache)
    return sets
