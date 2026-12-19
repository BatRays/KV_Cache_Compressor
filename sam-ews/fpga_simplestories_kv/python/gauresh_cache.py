"""Run Gauresh's cache algorithms with Ray's SimpleStories fixed-point reference.

From the repository root: python fpga_simplestories_kv/python/gauresh_cache.py
The example uses the committed prompt IDs and quantized SimpleStories weights.
For other evaluation data, call generate() with matching prompt text and IDs.
"""
import argparse
import importlib
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch

import numerics as N
from fixed_point_reference import FixedModel, load_quant
from ssmodel import Cfg

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
MODULES = {
    1: "alg1_int16_reference",
    2: "alg2_uniform_symmetric",
    3: "alg3_uniform_asymmetric",
    4: "alg4_pow2_shift",
    5: "alg5_mixed_kv_precision",
    6: "alg6_headdim_reduction",
    7: "alg7_headdim_plus_quant",
    8: "alg8_final_context_aware",
    9: "alg9_dynamic_context_aware",
}


class GaureshCache:
    """Convert Ray's integer K/V vectors to and from Gauresh's cache interface."""

    def __init__(self, cache):
        self.cache = cache

    @staticmethod
    def _input(row, frac):
        # [KV head, channel] -> [batch, KV head, one token, channel]
        return torch.as_tensor(row, dtype=torch.float32)[None, :, None, :] / (1 << frac)

    @staticmethod
    def _output(history, frac):
        # Use the same conversion into Ray's signed 16-bit grid for every algorithm.
        integers = torch.round(history[0] * (1 << frac)).clamp(-32768, 32767)
        return integers.to(torch.int64).numpy()

    def update_layer(self, layer, keys, values):
        k, v = self.cache.update(self._input(keys, N.F_K), self._input(values, N.F_V), layer)
        return self._output(k, N.F_K), self._output(v, N.F_V)


def fit_pca(weights, calibration_sequences):
    """Fit Gauresh's uncentered, per-layer, per-head PCA on SimpleStories K/V."""
    shape = (Cfg.n_layers, Cfg.n_kv_heads, Cfg.head_dim, Cfg.head_dim)
    grams = {kind: np.zeros(shape, dtype=np.float64) for kind in ("K", "V")}
    model = FixedModel(Q=weights)
    samples = 0
    for ids in calibration_sequences:
        if not 0 < len(ids) <= model.max_ctx:
            raise ValueError("every calibration sequence must fit in the model context")
        model.reset()
        for token in ids:
            model.step(token, want_logits=False)
        for kind, history in (("K", model.K), ("V", model.V)):
            rows = np.asarray(history, dtype=np.float64)
            grams[kind] += rows.swapaxes(-1, -2) @ rows
        samples += len(ids)
    if samples < Cfg.head_dim:
        raise ValueError(f"provide at least {Cfg.head_dim} calibration tokens")
    # Scaling all coordinates of one head by the same fixed-point LSB preserves eigenvectors.
    bases = {}
    for kind, gram in grams.items():
        _, columns = np.linalg.eigh(gram / samples)
        bases[kind] = torch.from_numpy(columns[..., ::-1].astype(np.float32))
    return bases


def generate(algorithm, text, ids, n_gen, weights, pca=None):
    """Return generated IDs, logits, config name, and policy route for one prompt."""
    if algorithm not in MODULES:
        raise ValueError("choose a Gauresh algorithm from 1 through 9")
    if not len(ids) or n_gen < 1 or len(ids) + n_gen - 1 > Cfg.max_ctx:
        raise ValueError("prompt and requested decode length must fit in the model context")
    module = importlib.import_module(f"algorithms.{MODULES[algorithm]}")
    route = None
    if algorithm in (8, 9):
        settings, route = module.choose(text, len(ids), module.load_final())
        label = settings["name"]
        new_cache = partial(module.FinalCache, settings, "cpu", nl=Cfg.n_layers)
    elif algorithm in (6, 7):
        if pca is None:
            raise ValueError("algorithms 6 and 7 require a SimpleStories PCA calibration")
        # These two defaults retain 48 of 64 channels on Qwen, hence 24 of 32 here.
        k_rank, v_rank = module.CONFIGS[module.DEFAULT][2:4]
        ranks = {"K": k_rank * Cfg.head_dim // 64, "V": v_rank * Cfg.head_dim // 64}
        basis = {}
        for kind, rank in ranks.items():
            if pca[kind].shape != (Cfg.n_layers, Cfg.n_kv_heads, Cfg.head_dim, Cfg.head_dim):
                raise ValueError(f"{kind} PCA basis must be fitted to SimpleStories")
            basis[kind] = pca[kind][..., :rank].contiguous()

        def new_cache():
            # The upstream constructor slices the supplied columns using Qwen's rank.
            # Supplying exactly the retained columns yields the adapted projection.
            cache = module.make_cache(module.DEFAULT, dev="cpu", pca=basis)
            cache.kr, cache.vr = ranks["K"], ranks["V"]
            return cache

        label = f"{module.DEFAULT} (SimpleStories K{ranks['K']}/V{ranks['V']} dimensions)"
    else:
        label = module.DEFAULT
        new_cache = partial(module.make_cache, module.DEFAULT, dev="cpu")

    model = FixedModel(Q=weights, cache_factory=lambda: GaureshCache(new_cache()))
    with torch.no_grad():
        tokens, logits = model.generate(ids, n_gen)
    return tokens, logits, label, route


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", type=int, choices=MODULES, help="default: all nine")
    parser.add_argument("--gen", type=int, default=8)
    args = parser.parse_args()
    algorithms = [args.algorithm] if args.algorithm else list(MODULES)
    report = Path(__file__).resolve().parents[1] / "results" / "baseline_report.json"
    prompts = json.loads(report.read_text(encoding="utf-8"))["prompts"]
    weights = load_quant()
    # Small reproducible example. Supply independent training text to fit_pca for a benchmark.
    pca = fit_pca(weights, [p["ids"] for p in prompts[:4]]) if {6, 7}.intersection(algorithms) else None
    prompt = prompts[4]
    print(f"SimpleStories input: {prompt['text']}")
    for number in algorithms:
        tokens, _, config, route = generate(number, prompt["text"], prompt["ids"], args.gen, weights, pca)
        routing = f", route={route}" if route else ""
        print(f"{number}: {config}{routing} -> {tokens}")


if __name__ == "__main__":
    main()
