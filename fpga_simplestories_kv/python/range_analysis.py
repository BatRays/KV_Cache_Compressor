"""Measure dynamic ranges of every intermediate tensor on held-out stories (float model).
Used to choose fixed-point formats (docs/numerical_spec.md). Output: results/range_analysis.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ssmodel as M

def main(n_stories=24, max_len=512):
    from datasets import load_dataset
    ds = load_dataset("SimpleStories/SimpleStories", split="test")
    tok = M.tokenizer(); fm = M.FloatModel(M.load_weights())
    stats = {}
    def add(name, arr):
        a = np.abs(np.asarray(arr, np.float64)).ravel()
        s = stats.setdefault(name, {"max": 0.0, "vals": []})
        s["max"] = max(s["max"], float(a.max())); s["vals"].append(a[::max(1, a.size // 64)])
    for i in range(n_stories):
        ids = M.encode(tok, ds[i]["story"])[:max_len]
        fm.reset()
        for t in ids:
            cap = {}
            fm.step(t, cap)
            add("embed", cap["embed"]); add("final_norm", cap["final_norm"]); add("logits", cap["logits"])
            for l in range(4):
                c = cap[f"L{l}"]
                for k in ["x_in", "norm1", "q", "k", "v", "q_rope", "k_rope", "attn_heads", "attn_proj",
                          "resid1", "norm2", "gate", "up", "swiglu", "down", "resid2"]:
                    add(k, c[k]); add(f"L{l}_{k}", c[k])
                s = c["scores"]; add("scores", s)
                ms = np.mean(c["x_in"].astype(np.float64)**2); add("ms_norm1", [ms])
                ms2 = np.mean(c["resid1"].astype(np.float64)**2); add("ms_norm2", [ms2])
        print("story", i, len(ids), flush=True)
    out = {}
    for k, s in stats.items():
        v = np.concatenate(s["vals"])
        out[k] = {"max": s["max"], "p99.9": float(np.percentile(v, 99.9)), "p50": float(np.percentile(v, 50))}
    for k in sorted(out):
        if not k.startswith("L"): print(f"{k:12s} max={out[k]['max']:10.4f} p99.9={out[k]['p99.9']:10.4f} p50={out[k]['p50']:.4f}")
    json.dump(out, open(os.path.join(M.RESULTS_DIR, "range_analysis.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
