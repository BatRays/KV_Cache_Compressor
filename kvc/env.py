import os
import time
import warnings
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
DEC = ROOT / "DECISIONS.md"
MODEL = "Qwen/Qwen2.5-0.5B"

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

TIERS = {
    1: {"n_win": 16, "n_long": 8, "long_len": 4096, "pk_lens": [1024, 2048, 4096, 8192],
        "kv_lens": [1024, 2048, 4096], "trials": 20},
    2: {"n_win": 8, "n_long": 6, "long_len": 2048, "pk_lens": [1024, 2048, 4096],
        "kv_lens": [1024, 2048, 4096], "trials": 10},
    3: {"n_win": 4, "n_long": 4, "long_len": 2048, "pk_lens": [1024, 2048],
        "kv_lens": [1024, 2048], "trials": 6},
}


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def tier_of(dev):
    if dev == "cuda":
        return 1
    if dev == "mps":
        return 2
    return 3


def log(msg):
    seen = DEC.read_text() if DEC.exists() else ""
    line = "- " + msg
    if line in seen:
        return
    with open(DEC, "a") as f:
        f.write(line + "\n")


def load(path=MODEL, dev=None, attn=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    dev = dev or device()
    kw = {"dtype": torch.float32}
    if attn:
        kw["attn_implementation"] = attn
    model = AutoModelForCausalLM.from_pretrained(path, **kw).to(dev)
    model.eval()
    tok = AutoTokenizer.from_pretrained(path)
    return model, tok


def dims(model):
    c = model.config
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return {"layers": c.num_hidden_layers, "nq": c.num_attention_heads,
            "nkv": c.num_key_value_heads, "hd": hd}


class Timer:
    def __init__(self, total):
        self.t0 = time.time()
        self.total = total
        self.n = 0

    def tick(self):
        self.n += 1
        dt = time.time() - self.t0
        eta = dt / self.n * (self.total - self.n)
        return f"{self.n}/{self.total} elapsed {dt/60:.1f}m eta {eta/60:.1f}m"
