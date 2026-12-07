from dataclasses import dataclass


@dataclass
class Cfg:
    name: str
    kb: int = None
    vb: int = None
    kr: int = 64
    vr: int = 64
    sym: bool = True
    p2: bool = True
    ktok: bool = False
    gk: int = 32
    gv: int = 32


def mk(name, kb, vb, kr=64, vr=64, sym=True, p2=True, ktok=False):
    return Cfg(name, kb, vb, kr, vr, sym, p2, ktok)


def grid():
    g = [mk("fp", None, None), mk("int16", 16, 16)]
    for bits in [8, 4]:
        for sym in [True, False]:
            for p2 in [False, True]:
                s = "sym" if sym else "asym"
                e = "pow2" if p2 else "exact"
                g.append(mk(f"k{bits}v{bits}_{s}_{e}", bits, bits, sym=sym, p2=p2))
    for kb, vb in [(8, 4), (4, 8)]:
        for p2 in [False, True]:
            e = "pow2" if p2 else "exact"
            g.append(mk(f"k{kb}v{vb}_asym_{e}", kb, vb, sym=False, p2=p2))
    g.append(mk("k4v4_asym_exact_tokK", 4, 4, sym=False, p2=False, ktok=True))
    g.append(mk("r48", 16, 16, 48, 48))
    g.append(mk("r32", 16, 16, 32, 32))
    g.append(mk("kr32", 16, 16, 32, 64))
    g.append(mk("vr32", 16, 16, 64, 32))
    for r in [48, 32]:
        for bits in [8, 4]:
            for p2 in [False, True]:
                e = "pow2" if p2 else "exact"
                g.append(mk(f"r{r}_k{bits}v{bits}_asym_{e}", bits, bits, r, r, sym=False, p2=p2))
    return g


GRID = grid()
BY_NAME = {}
i = 0
while i < len(GRID):
    BY_NAME[GRID[i].name] = GRID[i]
    i += 1


def get(name):
    return BY_NAME[name]


def features(c):
    return int(not c.p2) + int(not c.sym) + int(c.kr < 64 or c.vr < 64)


def settings(c):
    return {"name": c.name, "k_bits": c.kb, "v_bits": c.vb, "k_dims": c.kr, "v_dims": c.vr,
            "symmetric": c.sym, "pow2_scale": c.p2, "key_grouping": "per-token" if c.ktok else "per-channel",
            "Gk": c.gk, "Gv": c.gv}
