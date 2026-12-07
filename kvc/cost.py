import math

from kvc.configs import Cfg


def norm(c):
    if c.kb is None:
        return Cfg("int16", 16, 16, c.kr, c.vr, True, True, False, c.gk, c.gv)
    return c


def field(c, b):
    return (8 if c.p2 else 16) + (0 if c.sym else max(8, b))


def bits(c):
    c = norm(c)
    fk = field(c, c.kb)
    fv = field(c, c.vb)
    if c.ktok:
        kbits = c.kr * c.kb + math.ceil(c.kr / c.gv) * fk
    else:
        kbits = c.kr * c.kb + c.kr * fk / c.gk
    vbits = c.vr * c.vb + math.ceil(c.vr / min(c.gv, c.vr)) * fv
    return kbits + vbits


INT16_BITS = 2080


def ratio(c):
    return INT16_BITS / bits(c)


def mem_saved(c):
    return 1 - 1 / ratio(c)


def mults(c, t=4096, nq=14, nkv=2, d=64):
    c = norm(c)
    tot = nq * t * c.kr + nq * t * c.vr
    if not c.p2:
        tot += t * nkv * (c.kr + c.vr)
        tot += nkv * (c.kr + c.vr)
    if c.kr < d:
        tot += nq * d * c.kr + nkv * d * c.kr
    if c.vr < d:
        tot += nq * c.vr * d + nkv * d * c.vr
    return tot


def compute_rel(c, t=4096, nq=14, nkv=2, d=64):
    ref = Cfg("int16", 16, 16)
    return mults(c, t, nq, nkv, d) / mults(ref, t, nq, nkv, d)


def compute_saved(c):
    return 1 - compute_rel(c)


def kv_mb(c, layers=24, nkv=2, t=4096):
    return bits(c) * layers * nkv * t / 8 / 2 ** 20


def proj_bits(c, layers=24, nkv=2, d=64):
    n = 0
    if c.kr < d:
        n += layers * nkv * d * c.kr * 16
    if c.vr < d:
        n += layers * nkv * d * c.vr * 16
    return n


def row(c):
    return {"bits": bits(c), "ratio": ratio(c), "mem_saved": mem_saved(c),
            "compute_rel": compute_rel(c), "compute_saved": compute_saved(c)}
