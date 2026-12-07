"""Shared definitions for SimpleStories-V2-1.25M: paths, config, weights and a
transparent float32 numpy implementation of the Llama forward pass.

The numpy implementation exists so that every intermediate tensor (RMSNorm,
Q/K/V, RoPE, scores, softmax, ...) can be exported as a golden vector. It is
checked against Hugging Face Transformers in baseline.py.
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF_DIR = os.path.join(ROOT, "weights", "hf_model")
WEIGHTS_DIR = os.path.join(ROOT, "weights")
TV_DIR = os.path.join(ROOT, "test_vectors")
RESULTS_DIR = os.path.join(ROOT, "results")

# Deterministic prompt set used by every experiment (lower-case: the tokenizer
# normalises to lower case anyway).
PROMPTS = [
    "once upon a time, there was a little girl named lily",
    "the curious cat looked at the",
    "tom wanted to build a big sand castle at the beach",
    "in a small village, an old man found a magic key",
    "the sun was shining and the birds were singing",
    "she opened the box and saw",
    "the robot walked into the dark forest and",
    "every night, the moon told stories to the stars",
]


def load_config():
    with open(os.path.join(HF_DIR, "config.json")) as f:
        return json.load(f)


class Cfg:
    """Architectural constants, verified against config.json by check_config()."""
    n_layers = 4
    d_model = 128
    n_heads = 4
    n_kv_heads = 2
    head_dim = 32
    d_ff = 341
    vocab = 4019
    eps = 1e-6
    rope_theta = 10000.0
    max_ctx = 512          # tokenizer model_max_length; hardware cache capacity
    eos_id = 1             # tokenizer's [EOS] (config.json says 2; see docs/model_spec.md)


def check_config():
    c = load_config()
    expect = {
        "num_hidden_layers": Cfg.n_layers, "hidden_size": Cfg.d_model,
        "num_attention_heads": Cfg.n_heads, "num_key_value_heads": Cfg.n_kv_heads,
        "head_dim": Cfg.head_dim, "intermediate_size": Cfg.d_ff,
        "vocab_size": Cfg.vocab, "rms_norm_eps": Cfg.eps, "rope_theta": Cfg.rope_theta,
        "hidden_act": "silu", "tie_word_embeddings": True, "attention_bias": False,
        "mlp_bias": False, "rope_scaling": None,
    }
    bad = {k: (c.get(k), v) for k, v in expect.items() if c.get(k) != v}
    if bad:
        raise RuntimeError(f"config mismatch: {bad}")
    return c


def load_weights():
    """Return dict of float32 numpy arrays keyed by HF tensor names."""
    from safetensors.numpy import load_file
    return {k: v.astype(np.float32) for k, v in load_file(os.path.join(HF_DIR, "model.safetensors")).items()}


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(HF_DIR)


def encode(tok, text):
    # Model card: add_special_tokens=False (the post-processor would append [EOS]).
    return tok(text, add_special_tokens=False).input_ids


# ---------------------------------------------------------------------------
# Float reference (numpy, float32) with full intermediate capture
# ---------------------------------------------------------------------------

def rope_inv_freq():
    i = np.arange(0, Cfg.head_dim, 2, dtype=np.float32)
    return (1.0 / (Cfg.rope_theta ** (i / Cfg.head_dim))).astype(np.float32)


def rope_cos_sin(pos):
    ang = np.float32(pos) * rope_inv_freq()
    emb = np.concatenate([ang, ang])
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def rmsnorm_f(x, g):
    var = np.mean(x.astype(np.float32) ** 2)
    return (x / np.sqrt(var + np.float32(Cfg.eps))).astype(np.float32) * g


def silu_f(x):
    return x / (1.0 + np.exp(-x))


class FloatModel:
    """Token-at-a-time float32 Llama forward with an explicit KV cache."""

    def __init__(self, w):
        self.w = w
        self.reset()

    def reset(self):
        L, H, D = Cfg.n_layers, Cfg.n_kv_heads, Cfg.head_dim
        self.kc = [[[] for _ in range(H)] for _ in range(L)]
        self.vc = [[[] for _ in range(H)] for _ in range(L)]
        self.pos = 0

    def step(self, tok, capture=None, want_logits=True):
        w, C = self.w, Cfg
        cap = capture if capture is not None else {}
        p = self.pos
        x = w["model.embed_tokens.weight"][tok].copy()
        cap["embed"] = x.copy()
        cos, sin = rope_cos_sin(p)
        grp = C.n_heads // C.n_kv_heads
        for l in range(C.n_layers):
            pre = f"model.layers.{l}."
            h = rmsnorm_f(x, w[pre + "input_layernorm.weight"])
            q = w[pre + "self_attn.q_proj.weight"] @ h
            k = w[pre + "self_attn.k_proj.weight"] @ h
            v = w[pre + "self_attn.v_proj.weight"] @ h
            q = q.reshape(C.n_heads, C.head_dim)
            k = k.reshape(C.n_kv_heads, C.head_dim)
            v = v.reshape(C.n_kv_heads, C.head_dim)
            qr = q * cos + rotate_half(q) * sin
            kr = k * cos + rotate_half(k) * sin
            for hh in range(C.n_kv_heads):
                self.kc[l][hh].append(kr[hh].copy())
                self.vc[l][hh].append(v[hh].copy())
            o = np.zeros((C.n_heads, C.head_dim), np.float32)
            scores_all, probs_all = [], []
            for hq in range(C.n_heads):
                kvh = hq // grp
                K = np.stack(self.kc[l][kvh])
                V = np.stack(self.vc[l][kvh])
                s = (K @ qr[hq]) / np.sqrt(np.float32(C.head_dim))
                e = np.exp(s - s.max())
                pr = e / e.sum()
                o[hq] = pr @ V
                scores_all.append(s)
                probs_all.append(pr)
            attn = w[pre + "self_attn.o_proj.weight"] @ o.reshape(-1)
            x_attn = x + attn
            h2 = rmsnorm_f(x_attn, w[pre + "post_attention_layernorm.weight"])
            g = w[pre + "mlp.gate_proj.weight"] @ h2
            u = w[pre + "mlp.up_proj.weight"] @ h2
            a = silu_f(g) * u
            d = w[pre + "mlp.down_proj.weight"] @ a
            x_out = x_attn + d
            cap[f"L{l}"] = dict(x_in=x, norm1=h, q=q, k=k, v=v, q_rope=qr, k_rope=kr,
                                scores=np.stack(scores_all), probs=np.stack(probs_all),
                                attn_heads=o, attn_proj=attn, resid1=x_attn, norm2=h2,
                                gate=g, up=u, swiglu=a, down=d, resid2=x_out)
            x = x_out
        self.pos += 1
        hf = rmsnorm_f(x, w["model.norm.weight"])
        cap["final_norm"] = hf
        if not want_logits:
            return None
        logits = w["model.embed_tokens.weight"] @ hf
        cap["logits"] = logits
        return logits
