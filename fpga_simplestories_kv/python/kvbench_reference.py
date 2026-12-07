"""Python reference for the SYNTHETIC KV-cache/attention benchmark (rtl/top/ss_kvbench_top.sv).

Reproduces the xorshift32 data generator, the KV codec of the selected mode and the
attention arithmetic, so the RTL attention output can be checked bit-exactly at any context.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import kv_quantization as KV  # noqa: E402
import numerics as N  # noqa: E402

MASK = 0xFFFFFFFF


def gen_vec(s, amp):
    out = np.empty(32, np.int64)
    x = s
    for j in range(32):
        x ^= (x << 13) & MASK; x ^= x >> 17; x ^= (x << 5) & MASK
        v = x & 0xFFFF
        v = v - 65536 if v >= 32768 else v
        out[j] = v >> amp
    return out, x


def expected(mode, n, seed, amp_k=4, amp_v=4, amp_q=5):
    kc, vc = KV.MODES[mode]
    s = seed
    K = np.empty((n, 32), np.int64); V = np.empty((n, 32), np.int64)
    for t in range(n):
        k, s = gen_vec(s, amp_k); v, s = gen_vec(s, amp_v)
        K[t] = KV.roundtrip(k, kc); V[t] = KV.roundtrip(v, vc)
    q0, s = gen_vec(s, amp_q); q1, s = gen_vec(s, amp_q)
    o0, _ = N.attention_fx(q0, K, V); o1, _ = N.attention_fx(q1, K, V)
    return np.concatenate([o0, o1])
