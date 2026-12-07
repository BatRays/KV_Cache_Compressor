# Numerical specification (fixed point)

Python source of truth: `python/numerics.py`. The constants are exported to
`rtl/common/ss_params.svh` by `python/export_weights.py`. The full-model reference is
`python/fixed_point_reference.py` (`FixedModel`).

The RTL matches this specification bit for bit. That is checked on every traced intermediate
tensor, the generated tokens and the full KV-cache image (see [verification.md](verification.md)).

## Conventions

* **Qm.F** is a signed two's-complement integer `v` representing `v · 2^-F`.
* **Rounding:** `rsr(v, s) = (v + 2^(s-1)) >>> s`, an arithmetic shift that rounds half toward
  +∞. Shifts with s ≤ 0 are left shifts.
* **Saturation:** `sat_b(v)` clamps to `[-2^(b-1), 2^(b-1)-1]`. Every tensor stored in a buffer
  is `sat16`.
* **Accumulators** are wide enough that no intermediate result can overflow, so the summation
  order does not matter. The RTL sums dot products in a balanced tree for synthesis and in a loop
  for simulation, and both give identical results.

## Tensor formats

| Tensor | F | Q format | Note |
|---|---:|---|---|
| Residual stream x, embeddings, attn-out projection, down projection | 14 | Q1.14 | |
| RMSNorm output inside layers | 11 | Q4.11 | |
| Final RMSNorm output (LM-head input) | 10 | Q5.10 | |
| q, k (before and after RoPE), cached keys | 10 | Q5.10 | |
| v, cached values, attention head outputs | 13 | Q2.13 | |
| Gate and up projections | 12 | Q3.12 | |
| SwiGLU output | 12 | Q3.12 | |
| RMSNorm gains γ | 12 | Q3.12 | |
| RoPE cos/sin | 14 | Q1.14 | |
| Attention score in the log2 domain z2 | 8 | Q.8 | |
| Softmax weight p | 15 | UQ1.15 | |
| Logits | 24 | int32 Q7.24 | |

These formats were chosen from the measured activation ranges of the float model on the
evaluation text (`python/range_analysis.py` → `results/range_analysis.json`).

## Weights

* **Storage:** every weight matrix, including the tied embedding/LM-head table, is stored as
  int8 in [-127, 127] with one scale per output row, `w_r = max|W_r| / 127`.
* **Rowscale entry:** each row has a requant entry `{S[7:0], M[23:0]}` with `0 ≤ M < 2^23`.
  The pair `(M, S)` is chosen so that `M · 2^-S ≈ w_r · 2^(F_out - F_in)`.
* **Linear layer:** `y_r = sat16(rsr(Σ_k x_k · W_rk · M_r, S_r))`. The LM head uses `sat32`
  and F_out = 24.
* **Fused matrices:** Q, K and V of a layer are one 256-row matrix, and gate and up are one
  682-row matrix. The input dimension 341 is zero-padded to 352 (11 chunks of 32).
* **Embedding lookup:** the same int8 row, dequantized to Q1.14 with that row's requant entry.

## RMSNorm

```
sumsq = Σ x_i^2                                  (x in Q1.14 → Q.28)
ms    = (sumsq >> 7) + EPS_INT                    mean over 128; EPS_INT = round(1e-6 · 2^28) = 268
p     = msb(ms); q = p >> 1
u     = (ms << 9) >> 2q                           u in [512, 2048)
L     = RSQRT_LUT[u - 512]                        round(2^15 / sqrt((u + 0.5) / 512)), 1536 entries
y_i   = sat16(rsr(x_i · L · γ_i, 15 + q + 12 - F_out))
```

## RoPE

The table is `cs[p][i] = round((cos, sin)(p · 10000^(-2i/32)) · 2^14)` for positions p < 512
and i < 16. Element i is rotated with element i + 16, matching Hugging Face `rotate_half`:

```
lo_i = sat16(rsr(a_i · c_i - b_i · s_i, 14));  hi_i = sat16(rsr(b_i · c_i + a_i · s_i, 14))
```

## SwiGLU

```
sig = SIGMOID_LUT[(g >>> 6) + 512]                1024 bins of 1/64 over [-8, 8), bin midpoints, UQ1.15
a   = sat16(rsr(g · sig · u, 15 + 12 + 12 - 12))
```

The index is always in range because an int16 Q3.12 value lies in [-8, 8).

## Attention (per query head, causal, GQA: query head h uses KV head h/2)

```
z_t  = q · k_t                                    Q.20, 32-term dot product
z2_t = rsr(z_t · 16714, 28)                       16714 = round(log2(e)/sqrt(32) · 2^(8-20+28)), Q.8 log2 units
d_t  = max_t z2 - z2_t ≥ 0;  ip = d >> 8, f = d & 255
p_t  = ip ≥ 16 ? 0 : ip == 0 ? EXP2_LUT[f] : (EXP2_LUT[f] + 2^(ip-1)) >> ip
       EXP2_LUT[f] = round(2^15 · 2^(-f/256)), so p is in UQ1.15 and the maximum score gives 2^15
P    = Σ p_t;  acc_d = Σ p_t · v_t,d
inv  = floor(2^40 / P);  o_d = sat16(rsr(acc_d · inv, 40))        Q2.13
```

The maximum is taken over all positions before any weight is computed: pass 1 streams the keys,
pass 2 streams the values. With this two-pass form the result does not depend on any
online-softmax rescaling order.

## Decoding

The decoder is greedy: `argmax` over the 4019 int32 logits, and the lowest index wins a tie.
The tokenizer's `[EOS]` is id 1, which is the token the training data ends stories with.
(`config.json` lists eos = 2, but the tokenizer emits 1.)

When `stop_eos` is set, generation stops after `[EOS]`.

## Measured effect (16 held-out stories, 3227 scored tokens)

`python/evaluate_accuracy.py` reports the perplexity of the float model and of the fixed-point
model in each KV mode, plus top-1 agreement with the float model. Results are in
`results/accuracy_*.json` and are summarized in [benchmarking.md](benchmarking.md).

With an uncompressed (INT16) cache, the fixed-point model's perplexity is within 0.02 of the
float model's.
