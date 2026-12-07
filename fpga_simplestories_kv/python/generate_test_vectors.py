"""Generate unit-test stimulus and expected results for the RTL testbenches.

All expected values come from the bit-exact reference functions (numerics.py,
kv_quantization.py). Files go to test_vectors/unit/<test>/ as hex text, one value per line
(two's complement at the stated width); tests read them with $readmemh.

Each test also gets `params.txt` with the number of cases, which the SV testbench reads with $fscanf.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import kv_quantization as KV  # noqa: E402
import numerics as N  # noqa: E402
import ssmodel as M  # noqa: E402

OUT = os.path.join(M.TV_DIR, "unit")
rng = np.random.default_rng(1234)


def hexw(vals, bits):
    nd = (bits + 3) // 4
    m = (1 << bits) - 1
    # exact integer formatting: never route wide values through numpy (float64 rounding)
    flat = vals if isinstance(vals, list) else np.asarray(vals).ravel().tolist()
    return "".join(f"{int(v) & m:0{nd}x}\n" for v in flat)


def put(test, name, vals, bits):
    d = os.path.join(OUT, test); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name), "w") as f:
        f.write(hexw(vals, bits))


def params(test, **kv):
    d = os.path.join(OUT, test); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "params.txt"), "w") as f:
        for k, v in kv.items():
            f.write(f"{v}\n")


def i16(n, scale):
    return np.clip(np.round(rng.normal(0, scale, n)), -32768, 32767).astype(np.int64)


# --------------------------------------------------------------- MVU --------
def gen_mvu():
    """Random int8 matrices, int16 inputs, per-row (M,S); includes extreme values."""
    cases = []
    for c, (rows, chunks) in enumerate([(5, 1), (7, 4), (3, 11), (64, 4)]):
        K = chunks * 32
        W = rng.integers(-127, 128, (rows, K))
        x = i16(K, 3000)
        if c == 2:
            W[:] = 127 * np.where(rng.random((rows, K)) < 0.5, 1, -1); x[:] = -32768   # worst-case magnitude
        Mv = rng.integers(1 << 21, 1 << 23, rows)
        S = rng.integers(20, 40, rows)
        if c == 2:
            S[:] = 4                                                       # force saturation
        y = N.linear_fx(x, W, Mv, S, out_bits=64)
        cases.append((rows, chunks, W, x, Mv, S, y))
    words, xs, rs, y32, y16, hdr = [], [], [], [], [], []
    for rows, chunks, W, x, Mv, S, y in cases:
        hdr += [rows, chunks]
        for r in range(rows):
            for ch in range(chunks):
                b = (W[r, ch * 32:(ch + 1) * 32] & 0xFF).astype(np.uint64)
                words.append(sum(int(b[j]) << (8 * j) for j in range(32)))
        xs += list(np.pad(x, (0, 352 - len(x))))
        rs += [(int(s) << 24) | int(m) for m, s in zip(Mv, S)]
        y32 += list(N.sat(y, 32)); y16 += list(N.sat(y, 16))
    put("mvu", "w.hex", [0], 8)
    with open(os.path.join(OUT, "mvu", "w.hex"), "w") as f:
        f.write("".join(f"{w:064x}\n" for w in words))
    put("mvu", "x.hex", xs, 16); put("mvu", "rs.hex", rs, 32)
    put("mvu", "y32.hex", y32, 32); put("mvu", "y16.hex", y16, 16); put("mvu", "hdr.hex", hdr, 16)
    params("mvu", n_cases=len(cases))


# --------------------------------------------------------------- RMSNorm ----
def gen_rmsnorm():
    xs, gs, fo, ys = [], [], [], []
    scales = [800, 50, 6000, 20000, 1, 0]
    for c, sc in enumerate(scales):
        x = i16(128, sc) if sc else np.zeros(128, np.int64)
        if c == 3:
            x[0] = -32768; x[1] = 32767
        g = rng.integers(-16000, 16000, 128)
        f = [11, 10, 11, 8, 11, 11][c]
        xs += list(x); gs += list(g); fo.append(f); ys += list(N.rmsnorm_fx(x, g, f))
    put("rmsnorm", "x.hex", xs, 16); put("rmsnorm", "g.hex", gs, 16)
    put("rmsnorm", "fo.hex", fo, 8); put("rmsnorm", "y.hex", ys, 16)
    params("rmsnorm", n_cases=len(scales))


# --------------------------------------------------------------- RoPE -------
def gen_rope():
    tab = N.rope_table()
    xs, ps, ys = [], [], []
    for pos in [0, 1, 7, 100, 511]:
        v = i16(192, 4000)
        if pos == 511:
            v[0] = -32768; v[16] = -32768; v[1] = 32767; v[17] = 32767
        q = N.rope_fx(v.reshape(6, 32), tab[pos]).ravel()
        xs += list(v); ps.append(pos); ys += list(q)
    put("rope", "x.hex", xs, 16); put("rope", "pos.hex", ps, 16); put("rope", "y.hex", ys, 16)
    params("rope", n_cases=5)


# --------------------------------------------------------------- SwiGLU -----
def gen_swiglu():
    xs, ys = [], []
    for c in range(3):
        gu = i16(682, [3000, 12000, 30000][c])
        if c == 2:
            gu[0] = -32768; gu[1] = 32767; gu[341] = -32768; gu[342] = 32767
        xs += list(gu); ys += list(N.swiglu_fx(gu[:341], gu[341:]))
    put("swiglu", "gu.hex", xs, 16); put("swiglu", "y.hex", ys, 16)
    params("swiglu", n_cases=3)


# --------------------------------------------------------------- attention --
def gen_attention():
    qs, ks, vs, ys, ns = [], [], [], [], []
    for c, n in enumerate([1, 2, 5, 37, 512]):
        q = i16(64, 1500); K = i16(n * 32, 1500); V = i16(n * 32, 3000)
        if c == 3:
            q[:] = 32767; K[:32] = 32767                    # one dominating score
        o = [N.attention_fx(q[h * 32:(h + 1) * 32], K.reshape(n, 32), V.reshape(n, 32))[0] for h in range(2)]
        qs += list(q); ks += list(K); vs += list(V); ys += list(np.concatenate(o)); ns.append(n)
    put("attention", "q.hex", qs, 16); put("attention", "k.hex", ks, 16); put("attention", "v.hex", vs, 16)
    put("attention", "y.hex", ys, 16); put("attention", "n.hex", ns, 16)
    params("attention", n_cases=len(ns))


# --------------------------------------------------------------- codecs -----
def edge_vectors():
    v = [np.zeros(32, np.int64), np.full(32, -32768), np.full(32, 32767), np.arange(-16, 16) * 1000]
    t = np.zeros(32, np.int64); t[0] = 254; t[1] = 1; t[2] = -1; t[3] = 3; t[4] = -3; v.append(t)  # ties for Q=127
    t = np.zeros(32, np.int64); t[0] = 14; t[1:8] = [1, -1, 3, -3, 5, -5, 13]; v.append(t)         # ties for Q=7
    t = np.zeros(32, np.int64); t[5] = -7; v.append(t)
    t = np.zeros(32, np.int64); t[8:16] = -32768; t[16] = 1; v.append(t)                            # group extremes
    return v


def gen_codec():
    vecs = edge_vectors() + [i16(32, s) for s in [3, 100, 2000, 9000, 30000] for _ in range(4)]
    xs, data, meta, rec, cod = [], [], [], [], []
    for c in range(5):
        for x in vecs:
            q, m = KV.quantize(x, c)
            d, mb = KV.pack(q, m, c)
            r = KV.dequantize(q, m, c)
            assert np.array_equal(KV.dequantize(*KV.unpack(d, mb, c), c), r)
            xs += list(x); rec += list(r); cod.append(c)
            data.append(int.from_bytes(d.ljust(64, b"\0"), "little"))
            meta.append(int.from_bytes(mb.ljust(8, b"\0"), "little"))
    put("codec", "x.hex", xs, 16); put("codec", "rec.hex", rec, 16); put("codec", "codec.hex", cod, 4)
    with open(os.path.join(OUT, "codec", "data.hex"), "w") as f:
        f.write("".join(f"{d:0128x}\n" for d in data))
    put("codec", "meta.hex", meta, 64)
    params("codec", n_cases=len(cod))


# --------------------------------------------------------------- cache ------
def gen_cache():
    """For every mode: append T vectors to every stream (random order of streams per
    position, like the core), then expect read-back == reconstruction, image == python."""
    T = 40
    for mode in range(7):
        img = KV.CacheImage(mode, max_ctx=64)
        xs, rec = [], []
        for t in range(T):
            for s in range(16):
                x = i16(32, [50, 800, 8000][(s + t) % 3])
                if t == 3 and s == 5:
                    x[:] = 0
                xs += list(x)
                img.append(s, t, x)
        for s in range(16):
            for t in range(T):
                rec += list(img.recon[(s, t)])
                assert np.array_equal(img.read(s, t), img.recon[(s, t)])
        tdir = f"cache_m{mode}"
        put(tdir, "x.hex", xs, 16); put(tdir, "rec.hex", rec, 16)
        with open(os.path.join(OUT, tdir, "image.hex"), "w") as f:
            for w in range(img.lay.total_words):
                f.write(img.mem[w * 16:(w + 1) * 16][::-1].hex() + "\n")
        params(tdir, n=T, words=img.lay.total_words, mode=mode)


def main():
    for g in [gen_mvu, gen_rmsnorm, gen_rope, gen_swiglu, gen_attention, gen_codec, gen_cache]:
        g(); print("generated", g.__name__[4:])


if __name__ == "__main__":
    main()
