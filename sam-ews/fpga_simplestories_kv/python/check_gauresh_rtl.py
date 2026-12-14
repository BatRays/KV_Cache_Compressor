"""Compare scalar formats to Gauresh's tensor code and PCA formats to the fixed-point oracle.

Requires Icarus Verilog on PATH. Standalone --vectors writes inputs for other
simulators. This checks packed reads, signed extremes, narrow ranges and stalls.
"""
import argparse
import importlib
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from gauresh_cache import MODULES
from gauresh_board import FORMATS, PROJECT


def vectors(path, mode):
    name = FORMATS[mode]
    if mode >= 6:
        from pca_cache import load_basis, quantized_projection
        basis = load_basis()
    else:
        algo = (1, 4, 5, 4, 2, 3)[mode]
        module = importlib.import_module("algorithms." + MODULES[algo])
        kb, vb, sym, p2, _ = module.CONFIGS[name]
    rng = np.random.default_rng(421)
    n = 65
    kv = rng.integers(-32768, 32768, (2, 2, n, 32))
    for h in range(2):
        # Exercise signed limits, nonzero constants, small spans and one-sided zero points.
        kv[h, 0, :, 0] = -32768
        kv[h, 0, :, 1] = 32767 - np.arange(n) % 2
        kv[h, 0, :, 2] = -32768 + np.arange(n) % 3
        kv[h, 1, 3] = 32767 - np.arange(32) % 2
        kv[h, 1, 4] = -32001
        kv[h, 1, 5] = np.arange(32) % 7 - 3
        kv[h, 1, 6] = [-32768, 32767] * 16

    def hexrow(row):
        return ''.join(f'{int(i) & 65535:04x}' for i in row[::-1])

    def quant(x, bits, frac):
        vals = torch.tensor(x, dtype=torch.float32) / (1 << frac)
        decoded = module.qdq_last(vals, bits, sym, p2)
        return torch.round(decoded * (1 << frac)).clamp(-32768,32767).long().numpy()

    with path.open("w", encoding="ascii") as out:
        for pos in range(n):
            for h, head in enumerate((0, 7)):
                for kind in range(2):
                    print(0, 2*head+kind, pos, hexrow(kv[h, kind, pos]), file=out)
            count = pos+1
            if count not in (1, 31, 32, 33, 63, 64, 65):
                continue
            for h, head in enumerate((0, 7)):
                keys = kv[h, 0, :count].copy()
                for start in range(0, count-31, 32):
                    group = keys[start:start+32]
                    if mode >= 6:
                        group[:] = quantized_projection(group, basis[head//2,head%2,0], mode, 0, 10)
                    else:
                        group[:] = quant(group.T, kb, 10).T
                if mode >= 6:
                    values = quantized_projection(kv[h,1,:count], basis[head//2,head%2,1], mode, 1, 13)
                else:
                    values = quant(kv[h, 1, :count], vb, 13)
                for kind, rows in enumerate((keys, values)):
                    print(1, 2*head+kind, count, file=out)
                    for row in rows:
                        print(hexrow(row), file=out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vectors", type=Path)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = args.vectors or Path(tmp)
        work.mkdir(exist_ok=True,parents=True)
        if not args.vectors:
            if not shutil.which("iverilog") or not shutil.which("vvp"):
                ap.error("place iverilog and vvp on PATH, or use --vectors DIRECTORY")
            exe = str(work / "grouped.vvp")
            subprocess.run(["iverilog", "-g2012", "-s", "tb_grouped_cache", "-o", exe,
                            "rtl/common/ss_divu.sv", "rtl/kv_cache/ss_exact4_codec.sv",
                            "rtl/kv_cache/ss_grouped_cache.sv", "rtl/kv_cache/ss_pca_cache.sv",
                            "rtl/kv_cache/ss_gauresh_cache.sv", "tb/unit/tb_grouped_cache.sv"],
                           cwd=PROJECT, check=True)
        for mode in range(len(FORMATS)):
            path = work / f"mode{mode}.txt"
            vectors(path, mode)
            if not args.vectors:
                subprocess.run(["vvp", exe, f"+mode={mode}", f"+vectors={path.resolve()}"], cwd=PROJECT, check=True)


if __name__ == "__main__":
    main()
