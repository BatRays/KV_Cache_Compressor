"""Bit-accurate oracle and ROM export for the SimpleStories PCA cache."""
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
ROM = PROJECT / "weights/quant/ss_pca24.hex"
RANK = 24
FRAC = 22
SCALE = 1 << FRAC


def export_basis(pca, dest=ROM):
    # Stream number = layer*4 + KV head*2 + kind (K=0, V=1).
    basis = np.stack([pca[k].numpy()[..., :RANK] for k in ("K", "V")], axis=2)
    fixed = np.rint(basis.astype(np.float64) * SCALE).astype(np.int64)
    dest.write_text("".join(f"{int(x) & 0xffffff:06x}\n" for x in fixed.flat), encoding="ascii")


def load_basis(path=ROM):
    unsigned = np.array([int(s, 16) for s in path.read_text().split()], dtype=np.int64)
    return ((unsigned ^ (1 << 23)) - (1 << 23)).reshape(4, 2, 2, 32, RANK)


def round_shift(x, shift):
    unit = np.left_shift(np.int64(1), shift)
    q, r = np.divmod(x, unit)
    return q + ((2*r > unit) | ((2*r == unit) & ((q & 1) != 0)))


def quantized_projection(x, basis, mode, axis, frac):
    """x has shape (tokens, 32) for one stream. Return reconstructed INT16 rows."""
    projected = x @ basis
    low = projected.min(axis=axis, keepdims=True)
    high = projected.max(axis=axis, keepdims=True)
    limit = 32767 if mode == 6 else 255
    span = np.maximum(-low, high) if mode == 6 else high - low
    # ceil(log2(span / limit)) using integer comparisons; floor matches
    # Gauresh's max(scale, 1e-8) rounded upward to a power of two.
    shift = np.full_like(low, FRAC + frac - 26)
    while np.any((limit << shift) < span):
        shift += ((limit << shift) < span)
    q = round_shift(projected, shift)
    if mode == 6:
        q = np.clip(q, -limit, limit)
    else:
        base = round_shift(low, shift)
        q = np.clip(q - base, 0, limit) + base
    reconstructed = (q << shift) @ basis.T
    return np.clip(round_shift(reconstructed, 2*FRAC), -32768, 32767)


class BoardPCACache:
    def __init__(self, mode, basis):
        if mode not in (6, 7):
            raise ValueError("expected PCA mode 6 or 7")
        self.mode = mode
        self.basis = basis
        self.histories = {}

    def update_layer(self, layer, keys, values):
        kh, vh = self.histories.setdefault(layer, ([], []))
        vh.append(np.stack([quantized_projection(values[h:h+1], self.basis[layer,h,1],
                                                 self.mode, 1, 13)[0] for h in range(2)]))
        kh.append(keys.copy())
        if len(kh) % 32 == 0:
            tile = np.stack(kh[-32:])
            for h in range(2):
                tile[:,h] = quantized_projection(tile[:,h], self.basis[layer,h,0], self.mode, 0, 10)
            kh[-32:] = list(tile)
        return np.stack(kh, axis=1), np.stack(vh, axis=1)


if __name__ == "__main__":
    import json
    from gauresh_cache import fit_pca, load_quant
    prompts = json.loads((PROJECT / "results/baseline_report.json").read_text())["prompts"]
    export_basis(fit_pca(load_quant(), [p["ids"] for p in prompts[:4]]))
