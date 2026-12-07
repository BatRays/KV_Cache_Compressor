import random
import re

import torch

FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
INTRO = ("There is an important info hidden inside a lot of irrelevant text. Find it and memorize it. "
         "I will quiz you about the important information there.\n")
KV_INTRO = "Below is a list of keys and their values. Remember them.\n"
DEPTHS = [0.1, 0.5, 0.9]
SEEDS = {"sel": 1000, "conf": 2000}


def rng_for(task, L, depth, trial, split):
    t = 0 if task == "passkey" else 1
    return random.Random(SEEDS[split] * 1000003 + t * 100003 + L * 101 + int(depth * 10) * 7 + trial)


def passkey(tok, L, depth, trial, split):
    r = rng_for("passkey", L, depth, trial, split)
    key = str(r.randint(10000, 99999))
    needle = f"The pass key is {key}. Remember it. {key} is the pass key. "
    q = "What is the pass key? The pass key is"
    nb = len(tok(FILLER).input_ids)
    fixed = len(tok(INTRO + needle + q).input_ids)
    n = max(1, (L - fixed) // nb)
    pos = int(depth * n)
    text = INTRO + FILLER * pos + needle + FILLER * (n - pos) + q
    return text, key


def kvret(tok, L, depth, trial, split):
    r = rng_for("kv", L, depth, trial, split)
    sample = "Key: 4f9a2c -> Value: 73915\n"
    per = len(tok(sample * 20).input_ids) / 20
    n = max(2, int((L - len(tok(KV_INTRO).input_ids) - 12) / per))
    keys = []
    seen = set()
    while len(keys) < n:
        k = "".join(r.choice("0123456789abcdef") for _ in range(6))
        if k not in seen:
            seen.add(k)
            keys.append(k)
    vals = []
    while len(vals) < n:
        vals.append(str(r.randint(10000, 99999)))
    lines = []
    i = 0
    while i < n:
        lines.append(f"Key: {keys[i]} -> Value: {vals[i]}\n")
        i += 1
    j = min(n - 1, int(depth * n))
    text = KV_INTRO + "".join(lines) + f"Key: {keys[j]} -> Value:"
    return text, vals[j]


def make(task, tok, L, depth, trial, split):
    if task == "passkey":
        return passkey(tok, L, depth, trial, split)
    return kvret(tok, L, depth, trial, split)


def answer(text):
    m = re.search(r"(?<!\d)\d{5}(?!\d)", text)
    return m.group() if m else None


def finished(text):
    return re.search(r"(?<!\d)\d{5}\D", text) is not None


def greedy(model, tok, ids, cache, n=10):
    with torch.no_grad():
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        gen = [int(nxt)]
        while len(gen) < n:
            if gen[-1] == tok.eos_token_id or finished(tok.decode(gen)):
                break
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            gen.append(int(nxt))
    return tok.decode(gen)
