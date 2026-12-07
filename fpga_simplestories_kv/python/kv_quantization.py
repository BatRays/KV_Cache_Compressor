"""KV-cache codecs and cache-memory layout (bit-exact reference for the RTL).

Specification: docs/kv_compression.md. Summary:

codec  name    data bytes  meta bytes  meta content
  0    INT16       64          0       -
  1    INT8        32          2       uint16 m = max|x|
  2    INT4        16          2       uint16 m = max|x|
  3    GINT4       16          8       4 x uint16 m_g (groups of 8 elements)
  4    P2INT4      16          1       uint8 e (scale = 2^e)

Quantisation (codecs 1-3), per vector / group with Q = 127 or 7:
    m       = max_i |x_i|                     (0..32768, x = -32768 gives 32768)
    R       = floor(Q * 2^31 / m)             (one divide per vector/group; R = 0 if m == 0)
    |q_i|   = min(Q, (|x_i| * R + 2^30) >> 31)   round-half-away-from-zero on magnitude
    q_i     = sign(x_i) * |q_i|
Reconstruction:
    DQ      = round(2^24 / Q)                 (127 -> 132104, 7 -> 2396745)
    x^_i    = sat16(sign(q_i) * ((|q_i| * m * DQ + 2^23) >> 24))
Power-of-two (codec 4):
    e       = smallest e in [0, 15] with m <= 7 * 2^e
    |q_i|   = min(7, (|x_i| + (e ? 2^(e-1) : 0)) >> e),  q_i = sign(x_i) * |q_i|
    x^_i    = sat16(q_i * 2^e)
INT4 packing: byte j = (q[2j] & 0xF) | ((q[2j+1] & 0xF) << 4)  (first element in low nibble).
INT8 data: byte j = q[j] & 0xFF.  INT16 data: little-endian int16.
Metadata multi-byte fields are little-endian.

Cache memory: 16-byte words. 16 streams s = (layer*2 + kv_head)*2 + kind (kind 0 = K, 1 = V).
Data plane: stream s occupies MAX_CTX*DW(codec_s) consecutive words; vector t at
            base_d(s) + t*DW. Meta plane (after all data): stream s occupies MAX_CTX*MB
            bytes; vector t metadata at byte base_m(s) + t*MB. Everything densely packed.
"""
import numpy as np

C16, C8, C4, CG4, CP4 = 0, 1, 2, 3, 4
CODEC_NAMES = {C16: "INT16", C8: "INT8", C4: "INT4", CG4: "GINT4", CP4: "P2INT4"}
DATA_WORDS = {C16: 4, C8: 2, C4: 1, CG4: 1, CP4: 1}
META_BYTES = {C16: 0, C8: 2, C4: 2, CG4: 8, CP4: 1}
# benchmark modes -> (key codec, value codec)
MODES = {0: (C16, C16), 1: (C8, C8), 2: (C4, C4), 3: (CG4, CG4), 4: (CP4, CP4),
         5: (C8, C4), 6: (C4, C8)}
MODE_NAMES = {0: "INT16", 1: "INT8", 2: "INT4", 3: "GINT4", 4: "P2INT4", 5: "K8V4", 6: "K4V8"}
WORD = 16
DQ = {127: int(round(2 ** 24 / 127)), 7: int(round(2 ** 24 / 7))}


def vec_bytes(codec):
    return DATA_WORDS[codec] * WORD + META_BYTES[codec]


# ---------------------------------------------------------------- codecs ----

def _sym_quant(x, Q):
    """x int64[n] -> (q int64[n], m)"""
    ax = np.abs(x)
    m = int(ax.max())
    if m == 0:
        return np.zeros_like(x), 0
    R = (Q << 31) // m
    mag = np.minimum(Q, (ax * R + (1 << 30)) >> 31)
    return np.where(x < 0, -mag, mag), m


def _sym_dequant(q, m, Q):
    mdq = m * DQ[Q]
    mag = (np.abs(q) * mdq + (1 << 23)) >> 24
    return np.clip(np.where(q < 0, -mag, mag), -32768, 32767)


def p2_exponent(m):
    for e in range(16):
        if m <= 7 * (1 << e):
            return e
    return 15


def quantize(x, codec):
    """x: int[32] -> (q int64[32], meta list[int]) ; meta = per-vector/group scale fields."""
    x = np.asarray(x, np.int64)
    if codec == C16:
        return x.copy(), []
    if codec in (C8, C4):
        q, m = _sym_quant(x, 127 if codec == C8 else 7)
        return q, [m]
    if codec == CG4:
        qs, ms = [], []
        for g in range(4):
            q, m = _sym_quant(x[8 * g:8 * g + 8], 7)
            qs.append(q); ms.append(m)
        return np.concatenate(qs), ms
    if codec == CP4:
        m = int(np.abs(x).max())
        e = p2_exponent(m)
        ax = np.abs(x)
        mag = np.minimum(7, (ax + ((1 << (e - 1)) if e else 0)) >> e)
        return np.where(x < 0, -mag, mag), [e]
    raise ValueError(codec)


def dequantize(q, meta, codec):
    q = np.asarray(q, np.int64)
    if codec == C16:
        return q.copy()
    if codec == C8:
        return _sym_dequant(q, meta[0], 127)
    if codec == C4:
        return _sym_dequant(q, meta[0], 7)
    if codec == CG4:
        return np.concatenate([_sym_dequant(q[8 * g:8 * g + 8], meta[g], 7) for g in range(4)])
    if codec == CP4:
        return np.clip(q << meta[0], -32768, 32767)
    raise ValueError(codec)


def pack(q, meta, codec):
    """-> (data bytes, meta bytes)"""
    q = np.asarray(q, np.int64)
    if codec == C16:
        data = (q & 0xFFFF).astype("<u2").tobytes()
    elif codec == C8:
        data = (q & 0xFF).astype(np.uint8).tobytes()
    else:
        lo, hi = q[0::2] & 0xF, q[1::2] & 0xF
        data = (lo | (hi << 4)).astype(np.uint8).tobytes()
    if codec in (C8, C4, CG4):
        mb = b"".join(int(m).to_bytes(2, "little") for m in meta)
    elif codec == CP4:
        mb = bytes([meta[0]])
    else:
        mb = b""
    assert len(data) == DATA_WORDS[codec] * WORD and len(mb) == META_BYTES[codec]
    return data, mb


def unpack(data, mb, codec):
    d = np.frombuffer(data, np.uint8).astype(np.int64)
    if codec == C16:
        q = np.frombuffer(data, "<i2").astype(np.int64)
    elif codec == C8:
        q = np.where(d >= 128, d - 256, d)
    else:
        n = np.empty(32, np.int64)
        n[0::2], n[1::2] = d & 0xF, d >> 4
        q = np.where(n >= 8, n - 16, n)
    if codec in (C8, C4):
        meta = [int.from_bytes(mb[0:2], "little")]
    elif codec == CG4:
        meta = [int.from_bytes(mb[2 * g:2 * g + 2], "little") for g in range(4)]
    elif codec == CP4:
        meta = [mb[0]]
    else:
        meta = []
    return q, meta


def roundtrip(x, codec):
    q, meta = quantize(x, codec)
    return dequantize(q, meta, codec)


# ---------------------------------------------------------------- layout ----

class CacheLayout:
    def __init__(self, mode, n_layers=4, n_kv=2, max_ctx=512):
        self.mode, self.max_ctx = mode, max_ctx
        self.n_streams = n_layers * n_kv * 2
        kc, vc = MODES[mode]
        self.codec = [kc if s % 2 == 0 else vc for s in range(self.n_streams)]
        self.base_d, w = [], 0
        for s in range(self.n_streams):
            self.base_d.append(w); w += max_ctx * DATA_WORDS[self.codec[s]]
        self.data_words = w
        self.base_m, b = [], w * WORD
        for s in range(self.n_streams):
            self.base_m.append(b); b += max_ctx * META_BYTES[self.codec[s]]
        self.total_bytes = b
        self.total_words = (b + WORD - 1) // WORD

    @staticmethod
    def stream(layer, head, kind):
        return (layer * 2 + head) * 2 + kind

    def logical_bytes(self, n_tokens):
        return sum(n_tokens * vec_bytes(c) for c in self.codec)


class CacheImage:
    """Byte-accurate model of the cache memory plus reconstructed values."""

    def __init__(self, mode, max_ctx=512):
        self.lay = CacheLayout(mode, max_ctx=max_ctx)
        self.mem = bytearray(self.lay.total_words * WORD)
        self.recon = {}

    def append(self, s, t, x):
        c = self.lay.codec[s]
        q, meta = quantize(x, c)
        data, mb = pack(q, meta, c)
        a = (self.lay.base_d[s] + t * DATA_WORDS[c]) * WORD
        self.mem[a:a + len(data)] = data
        if mb:
            b = self.lay.base_m[s] + t * META_BYTES[c]
            self.mem[b:b + len(mb)] = mb
        self.recon[(s, t)] = dequantize(q, meta, c)
        return self.recon[(s, t)]

    def read(self, s, t):
        """Decode directly from the byte image (used to cross-check recon)."""
        c = self.lay.codec[s]
        a = (self.lay.base_d[s] + t * DATA_WORDS[c]) * WORD
        b = self.lay.base_m[s] + t * META_BYTES[c]
        q, meta = unpack(bytes(self.mem[a:a + DATA_WORDS[c] * WORD]), bytes(self.mem[b:b + META_BYTES[c]]), c)
        return dequantize(q, meta, c)
