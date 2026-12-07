"""Milestone 1: pretrained-model reference.

* loads SimpleStories-V2-1.25M with Hugging Face Transformers (float32, CPU)
* greedy generation with KV cache and without KV cache (full recompute)
* checks cached == uncached within float tolerance
* checks the transparent numpy model (ssmodel.FloatModel) against HF
* exports golden intermediate vectors for every operation

Outputs: test_vectors/float_golden.npz, results/baseline_report.json
"""
import json
import os
import platform
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import ssmodel as M  # noqa: E402

N_GEN = 32


def versions():
    import transformers, safetensors, tokenizers
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "numpy": np.__version__, "safetensors": safetensors.__version__,
            "tokenizers": tokenizers.__version__}


def hf_model():
    from transformers import LlamaForCausalLM
    m = LlamaForCausalLM.from_pretrained(M.HF_DIR, torch_dtype=torch.float32, attn_implementation="eager")
    m.eval()
    return m


@torch.no_grad()
def greedy_cached(model, ids, n):
    out = model(torch.tensor([ids]), use_cache=True)
    past, logits = out.past_key_values, out.logits[0, -1]
    toks, all_logits = [], []
    for _ in range(n):
        t = int(torch.argmax(logits))
        toks.append(t); all_logits.append(logits.numpy().copy())
        out = model(torch.tensor([[t]]), past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, out.logits[0, -1]
    return toks, np.stack(all_logits)


@torch.no_grad()
def greedy_uncached(model, ids, n):
    seq, toks, all_logits = list(ids), [], []
    for _ in range(n):
        logits = model(torch.tensor([seq]), use_cache=False).logits[0, -1]
        t = int(torch.argmax(logits))
        toks.append(t); all_logits.append(logits.numpy().copy()); seq.append(t)
    return toks, np.stack(all_logits)


def numpy_greedy(fm, ids, n, capture_steps=None):
    fm.reset()
    caps = []
    logits = None
    for i, t in enumerate(ids):
        cap = {}
        logits = fm.step(t, cap)
        caps.append(cap)
    toks, all_logits = [], []
    for _ in range(n):
        t = int(np.argmax(logits))
        toks.append(t); all_logits.append(logits.copy())
        cap = {}
        logits = fm.step(t, cap)
        caps.append(cap)
    return toks, np.stack(all_logits), caps


def main():
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    M.check_config()
    tok = M.tokenizer()
    model = hf_model()
    fm = M.FloatModel(M.load_weights())
    report = {"versions": versions(), "manifest": json.load(open(os.path.join(M.WEIGHTS_DIR, "model_manifest.json"))),
              "n_gen": N_GEN, "prompts": []}
    golden = {}
    worst_cache, worst_np = 0.0, 0.0
    for pi, text in enumerate(M.PROMPTS):
        ids = M.encode(tok, text)
        tc, lc = greedy_cached(model, ids, N_GEN)
        tu, lu = greedy_uncached(model, ids, N_GEN)
        tn, ln, caps = numpy_greedy(fm, ids, N_GEN)
        d_cache = float(np.abs(lc - lu).max())
        d_np = float(np.abs(lc - ln).max())
        worst_cache, worst_np = max(worst_cache, d_cache), max(worst_np, d_np)
        entry = {"text": text, "ids": ids, "gen_cached": tc, "gen_uncached": tu, "gen_numpy": tn,
                 "tokens_equal_cache_vs_nocache": tc == tu, "tokens_equal_hf_vs_numpy": tc == tn,
                 "max_abs_logit_diff_cache_vs_nocache": d_cache, "max_abs_logit_diff_hf_vs_numpy": d_np,
                 "completion": tok.decode(tc)}
        report["prompts"].append(entry)
        print(f"[{pi}] {text!r} -> {entry['completion']!r}")
        print(f"     cache/nocache equal={entry['tokens_equal_cache_vs_nocache']} dlogit={d_cache:.2e}; "
              f"hf/numpy equal={entry['tokens_equal_hf_vs_numpy']} dlogit={d_np:.2e}")
        golden[f"p{pi}_ids"] = np.array(ids, np.int32)
        golden[f"p{pi}_gen"] = np.array(tc, np.int32)
        golden[f"p{pi}_logits"] = lc
        if pi == 0:
            # full intermediate capture for every position of prompt 0
            for s, cap in enumerate(caps):
                golden[f"p0_s{s}_embed"] = cap["embed"]
                golden[f"p0_s{s}_final_norm"] = cap["final_norm"]
                golden[f"p0_s{s}_logits"] = cap["logits"]
                for l in range(M.Cfg.n_layers):
                    for k, v in cap[f"L{l}"].items():
                        golden[f"p0_s{s}_L{l}_{k}"] = v
    # also verify HF hidden states (per-layer residual) for prompt 0 prefix
    with torch.no_grad():
        ids = M.encode(tok, M.PROMPTS[0])
        hs = model(torch.tensor([ids]), output_hidden_states=True).hidden_states
    dh = 0.0
    for l in range(M.Cfg.n_layers):
        for s in range(len(ids)):
            # hidden_states[l+1] is the residual stream after layer l (the last one is post-norm)
            ref = hs[l + 1][0, s].numpy()
            mine = golden[f"p0_s{s}_L{l}_resid2"] if l < M.Cfg.n_layers - 1 else golden[f"p0_s{s}_final_norm"]
            dh = max(dh, float(np.abs(ref - mine).max()))
    report["max_abs_hidden_state_diff_hf_vs_numpy"] = dh
    report["worst_logit_diff_cache_vs_nocache"] = worst_cache
    report["worst_logit_diff_hf_vs_numpy"] = worst_np
    report["all_tokens_equal"] = all(p["tokens_equal_cache_vs_nocache"] and p["tokens_equal_hf_vs_numpy"]
                                     for p in report["prompts"])
    os.makedirs(M.TV_DIR, exist_ok=True); os.makedirs(M.RESULTS_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(M.TV_DIR, "float_golden.npz"), **golden)
    with open(os.path.join(M.RESULTS_DIR, "baseline_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"worst cache/nocache logit diff {worst_cache:.3e}; worst HF/numpy {worst_np:.3e}; hidden {dh:.3e}")
    print("ALL TOKENS EQUAL:", report["all_tokens_equal"])
    tol = 1e-3
    ok = report["all_tokens_equal"] and worst_cache < tol and worst_np < tol and dh < tol
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
