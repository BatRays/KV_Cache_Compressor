"""Convert the pretrained float32 checkpoint into the hardware image.

Weights: symmetric per-output-row INT8, scale s = max|row| / 127 (no retraining,
no folding: every INT8 value is round(w / s) of the original pretrained weight).
Each row also gets a requant pair (M, S) with 0 <= M < 2^23:
    out_int = rshift_round(acc * M, S),  M = round(s * 2^(F_out - F_in + S)).

Outputs (weights/quant/):
  quant.npz            integer arrays used by fixed_point_reference.py
  weights.hex          256-bit words (32 x int8, byte j = element j), $readmemh
  rowscale.hex         32-bit {S[7:0], M[23:0]} per output row
  gamma.hex            int16 RMSNorm gains (Q3.12)
  rsqrt_lut.hex, exp2_lut.hex, sigmoid_lut.hex, rope_lut.hex   ROM images
  model_image.bin      host blob for the U55C (weights | rowscale | gamma), little-endian
  image_layout.json    offsets/sizes of every section
rtl/common/ss_params.svh  generated localparams shared with the RTL
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import numerics as N  # noqa: E402
import ssmodel as M  # noqa: E402

QDIR = os.path.join(M.WEIGHTS_DIR, "quant")
SVH = os.path.join(M.ROOT, "rtl", "common", "ss_params.svh")

# word / row layout (see docs/memory_architecture.md)
QKV_ROWS, O_ROWS, GU_ROWS, D_ROWS = 256, 128, 2 * N.D_FF, 128
KC_MODEL, KC_FF = N.D_MODEL // N.CHUNK, N.D_FF_PAD // N.CHUNK      # 4, 11
OFF_QKV = 0
OFF_O = OFF_QKV + QKV_ROWS * KC_MODEL
OFF_GU = OFF_O + O_ROWS * KC_MODEL
OFF_D = OFF_GU + GU_ROWS * KC_MODEL
LAYER_WORDS = OFF_D + D_ROWS * KC_FF
EMB_WORD_BASE = N.N_LAYERS * LAYER_WORDS
TOTAL_WORDS = EMB_WORD_BASE + N.VOCAB * KC_MODEL
ROFF_QKV, ROFF_O, ROFF_GU, ROFF_D = 0, 256, 384, 384 + GU_ROWS
LAYER_ROWS = ROFF_D + D_ROWS
EMB_ROW_BASE = N.N_LAYERS * LAYER_ROWS
TOTAL_ROWS = EMB_ROW_BASE + N.VOCAB
GAMMA_FINAL = N.N_LAYERS * 256
TOTAL_GAMMA = GAMMA_FINAL + 128
# host image (model_image.bin): sections 64-byte aligned for 256-bit AXI bursts
_a64 = lambda x: (x + 63) // 64 * 64
IMG_OFF_RS = _a64(TOTAL_WORDS * 32)
IMG_OFF_GAMMA = _a64(IMG_OFF_RS + TOTAL_ROWS * 4)
IMG_BYTES = _a64(IMG_OFF_GAMMA + TOTAL_GAMMA * 2)


def quant_rows(w):
    w = w.astype(np.float64)
    s = np.abs(w).max(axis=1) / 127.0
    s[s == 0] = 1.0
    q = np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int64)
    return q, s


def requant(s, f_in, f_out):
    fac = s * 2.0 ** (f_out - f_in)
    S = np.floor(np.log2((2 ** N.M_BITS - 1) / fac)).astype(np.int64)
    Mv = np.round(fac * 2.0 ** S).astype(np.int64)
    while np.any(Mv >= 2 ** N.M_BITS):
        bad = Mv >= 2 ** N.M_BITS
        S[bad] -= 1
        Mv = np.round(fac * 2.0 ** S).astype(np.int64)
    assert np.all((S >= 1) & (S < 64)) and np.all(Mv >= 2 ** (N.M_BITS - 2))
    return Mv, S


def build():
    w = M.load_weights()
    Q = {}
    for l in range(N.N_LAYERS):
        p = f"model.layers.{l}."
        wqkv = np.concatenate([w[p + "self_attn.q_proj.weight"], w[p + "self_attn.k_proj.weight"],
                               w[p + "self_attn.v_proj.weight"]])
        q, s = quant_rows(wqkv)
        fout = np.array([N.F_Q] * 128 + [N.F_K] * 64 + [N.F_V] * 64)
        Mv = np.zeros(256, np.int64); S = np.zeros(256, np.int64)
        for fo in np.unique(fout):
            m = fout == fo
            Mv[m], S[m] = requant(s[m], N.F_H, int(fo))
        Q[f"L{l}_qkv"], Q[f"L{l}_qkv_M"], Q[f"L{l}_qkv_S"] = q, Mv, S
        q, s = quant_rows(w[p + "self_attn.o_proj.weight"])
        Q[f"L{l}_o"] = q; Q[f"L{l}_o_M"], Q[f"L{l}_o_S"] = requant(s, N.F_V, N.F_RES)
        wgu = np.concatenate([w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]])
        q, s = quant_rows(wgu)
        Q[f"L{l}_gu"] = q; Q[f"L{l}_gu_M"], Q[f"L{l}_gu_S"] = requant(s, N.F_H, N.F_GU)
        q, s = quant_rows(w[p + "mlp.down_proj.weight"])
        q = np.pad(q, ((0, 0), (0, N.D_FF_PAD - N.D_FF)))
        Q[f"L{l}_d"] = q; Q[f"L{l}_d_M"], Q[f"L{l}_d_S"] = requant(s, N.F_A, N.F_RES)
        for nm, key in [("g1", "input_layernorm.weight"), ("g2", "post_attention_layernorm.weight")]:
            Q[f"L{l}_{nm}"] = np.clip(np.round(w[p + key].astype(np.float64) * 2 ** N.F_GAMMA), -32768, 32767).astype(np.int64)
    q, s = quant_rows(w["model.embed_tokens.weight"])
    Q["emb"] = q
    Q["emb_M"], Q["emb_S"] = requant(s, 0, N.F_RES)
    # tied LM head: logits = rshift_round(acc * emb_M, emb_S) gives Q.(F_RES+F_HF) = F_LOGIT
    Q["gf"] = np.clip(np.round(w["model.norm.weight"].astype(np.float64) * 2 ** N.F_GAMMA), -32768, 32767).astype(np.int64)
    Q["rope"] = N.rope_table()
    return Q


def words_of(mat):
    """int64[R, K] (K multiple of 32) -> list of 32-byte words, row-major."""
    R, K = mat.shape
    b = (mat & 0xFF).astype(np.uint8)
    return [bytes(b[r, c * 32:(c + 1) * 32]) for r in range(R) for c in range(K // 32)]


def images(Q):
    words, rows, gamma = [], [], np.zeros(TOTAL_GAMMA, np.int64)
    for l in range(N.N_LAYERS):
        assert len(words) == l * LAYER_WORDS and len(rows) == l * LAYER_ROWS
        for k in ["qkv", "o", "gu", "d"]:
            words += words_of(Q[f"L{l}_{k}"])
            rows += list(zip(Q[f"L{l}_{k}_S"], Q[f"L{l}_{k}_M"]))
        gamma[l * 256:l * 256 + 128] = Q[f"L{l}_g1"]
        gamma[l * 256 + 128:l * 256 + 256] = Q[f"L{l}_g2"]
    assert len(words) == EMB_WORD_BASE and len(rows) == EMB_ROW_BASE
    words += words_of(Q["emb"])
    rows += list(zip(Q["emb_S"], Q["emb_M"]))
    gamma[GAMMA_FINAL:] = Q["gf"]
    assert len(words) == TOTAL_WORDS and len(rows) == TOTAL_ROWS
    rs = np.array([(int(S) << 24) | int(m) for S, m in rows], np.uint32)
    return words, rs, gamma


def write_hex(path, vals, width_bits):
    nd = width_bits // 4
    with open(path, "w") as f:
        for v in vals:
            f.write(f"{int(v) & ((1 << width_bits) - 1):0{nd}x}\n")


def write_svh():
    p = dict(F_RES=N.F_RES, F_H=N.F_H, F_HF=N.F_HF, F_Q=N.F_Q, F_K=N.F_K, F_V=N.F_V, F_GU=N.F_GU,
             F_A=N.F_A, F_GAMMA=N.F_GAMMA, F_ROPE=N.F_ROPE, F_Z=N.F_Z, EPS_INT=N.EPS_INT,
             SCORE_MS=N.MS, SCORE_SS=N.SS, INV_SHIFT=N.INV_SHIFT,
             D_MODEL=N.D_MODEL, N_HEADS=N.N_HEADS, N_KV=N.N_KV, HEAD_DIM=N.HEAD_DIM, D_FF=N.D_FF,
             D_FF_PAD=N.D_FF_PAD, VOCAB=N.VOCAB, N_LAYERS=N.N_LAYERS, MAX_CTX=N.MAX_CTX,
             OFF_QKV=OFF_QKV, OFF_O=OFF_O, OFF_GU=OFF_GU, OFF_D=OFF_D, LAYER_WORDS=LAYER_WORDS,
             EMB_WORD_BASE=EMB_WORD_BASE, TOTAL_WORDS=TOTAL_WORDS, ROFF_QKV=ROFF_QKV, ROFF_O=ROFF_O,
             ROFF_GU=ROFF_GU, ROFF_D=ROFF_D, LAYER_ROWS=LAYER_ROWS, EMB_ROW_BASE=EMB_ROW_BASE,
             TOTAL_ROWS=TOTAL_ROWS, GAMMA_FINAL=GAMMA_FINAL, TOTAL_GAMMA=TOTAL_GAMMA,
             IMG_OFF_RS=IMG_OFF_RS, IMG_OFF_GAMMA=IMG_OFF_GAMMA, IMG_BYTES=IMG_BYTES)
    with open(SVH, "w") as f:
        f.write("// GENERATED by python/export_weights.py -- do not edit by hand.\n")
        f.write("// Fixed-point formats and memory map shared with python/numerics.py.\n")
        f.write("// Included inside module bodies: intentionally no include guard.\n")
        for k, v in p.items():
            f.write(f"localparam int {k} = {v};\n")
    return p


def main():
    os.makedirs(QDIR, exist_ok=True)
    Q = build()
    np.savez_compressed(os.path.join(QDIR, "quant.npz"), **Q)
    words, rs, gamma = images(Q)
    with open(os.path.join(QDIR, "weights.hex"), "w") as f:
        for wd in words:
            f.write(wd[::-1].hex() + "\n")          # MSB (byte 31) first for $readmemh
    write_hex(os.path.join(QDIR, "rowscale.hex"), rs, 32)
    write_hex(os.path.join(QDIR, "gamma.hex"), gamma, 16)
    write_hex(os.path.join(QDIR, "rsqrt_lut.hex"), N.RSQRT_LUT, 16)
    write_hex(os.path.join(QDIR, "exp2_lut.hex"), N.EXP2_LUT, 16)
    write_hex(os.path.join(QDIR, "sigmoid_lut.hex"), N.SIGMOID_LUT, 16)
    rope = Q["rope"].reshape(-1, 2)
    write_hex(os.path.join(QDIR, "rope_lut.hex"), [((s & 0xFFFF) << 16) | (c & 0xFFFF) for c, s in rope], 32)
    def pad64(b):
        return b + bytes(1) * ((-len(b)) % 64)
    blob = pad64(b"".join(words))
    off_rs = len(blob); blob = pad64(blob + rs.astype("<u4").tobytes())
    off_g = len(blob); blob = pad64(blob + (gamma & 0xFFFF).astype("<u2").tobytes())
    assert off_rs == IMG_OFF_RS and off_g == IMG_OFF_GAMMA
    with open(os.path.join(QDIR, "model_image.bin"), "wb") as f:
        f.write(blob)
    layout = {"weights": {"offset": 0, "words": TOTAL_WORDS, "word_bytes": 32},
              "rowscale": {"offset": off_rs, "entries": TOTAL_ROWS, "entry_bytes": 4},
              "gamma": {"offset": off_g, "entries": TOTAL_GAMMA, "entry_bytes": 2},
              "total_bytes": len(blob)}
    json.dump(layout, open(os.path.join(QDIR, "image_layout.json"), "w"), indent=2)
    p = write_svh()
    # weight quantisation error report
    w = M.load_weights()
    err = {}
    for l in range(N.N_LAYERS):
        pre = f"model.layers.{l}."
        for nm, key in [("q", "self_attn.q_proj.weight"), ("o", "self_attn.o_proj.weight"),
                        ("gate", "mlp.gate_proj.weight"), ("down", "mlp.down_proj.weight")]:
            wf = w[pre + key].astype(np.float64)
            qq, s = quant_rows(wf)
            rel = np.linalg.norm(qq * s[:, None] - wf) / np.linalg.norm(wf)
            err[f"L{l}_{nm}"] = float(rel)
    print("weight words", TOTAL_WORDS, "rows", TOTAL_ROWS, "image bytes", len(blob))
    print("relative weight quantisation error (Frobenius):", {k: round(v, 5) for k, v in err.items()})
    json.dump({"layout": layout, "params": p, "weight_rel_err": err},
              open(os.path.join(M.RESULTS_DIR, "export_report.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
