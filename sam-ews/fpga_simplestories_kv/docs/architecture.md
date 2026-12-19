# SimpleStories V5 hardware architecture

The [grouped kernel](../u55c/kernel/rtl/ss_llm_kernels.sv) instantiates
[ss_u55c_kernel](../u55c/kernel/rtl/ss_u55c_kernel.sv). It loads the model
and prompt through AXI and returns generated IDs and cycle counters.
[ss_accel_top](../rtl/top/ss_accel_top.sv) connects the transformer core
to the on-chip cache.

## Grouped cache

The kernel sets `GROUPED_CACHE`. The [cache selector](../rtl/kv_cache/ss_gauresh_cache.sv)
uses one format for the whole inference.

| Mode | Data path | Operation |
|---|---|---|
| M0 | [Scalar](../rtl/kv_cache/ss_grouped_cache.sv) | INT16 reference |
| M1–M3 | Scalar | Power-of-two quantization using shifts |
| M4–M5 | Scalar and [exact-scale codec](../rtl/kv_cache/ss_exact4_codec.sv) | Four-bit quantization with a sequential divider |
| M6–M7 | [PCA](../rtl/kv_cache/ss_pca_cache.sv) | Store 24 coefficients and reconstruct 32 channels |

See the [algorithm mapping](u55c_deployment.md#gauresh-cache-on-the-u55c)
and [memory layout](memory_architecture.md). The build reads all files
in [rtl/filelist.f](../rtl/filelist.f). This includes the shared sources for
`ss_kv_cache` and the external memory interface. The grouped kernel uses
dedicated scalar and PCA storage.

## Compute units

* **`ss_mvu`**: the matrix-vector unit. It has 32 int8×int16 lanes and consumes one 256-bit
  weight word and one 32-element activation chunk per cycle. Accumulation is wide, and each row
  is requantized with `{S, M}` from the rowscale RAM. The unit is fully pipelined at one chunk
  per cycle.
  * Every matrix multiply goes through this one unit: fused QKV (256 rows × 4 chunks), O
    (128 × 4), fused gate/up (682 × 4), down (128 × 11) and LM head (4019 × 4).
  * Each layer streams 5,672 weight words. With 12 clocks of overhead per
    matrix call, the MVU takes 4 × 5,672 + 16 × 12 = 22,880 clocks per processed
    token. The LM head adds 16,076 + 12 = 16,088 clocks when logits are needed.
  * These counts are independent of cache mode. Earlier reports use a shorter pipeline.
* **`ss_dot32_pipe`** registers both operands, the 32 signed products and each
  of the five pairwise sum levels. Tags carry row boundaries and scaling data
  for the MVU, or the key index for attention. An input captured at edge N
  appears at the output just after edge N+6. The pipeline accepts a vector
  every clock. The unit test retains `ss_dot32` as a combinational reference.
* **`ss_rmsnorm`, `ss_rope`, `ss_swiglu`**: element-serial units with LUT ROMs (rsqrt 1536,
  RoPE 512×16, sigmoid 1024). They follow [numerical_spec.md](numerical_spec.md) exactly.
* **`ss_attention`**: one KV head with its 2 query heads (GQA).
  * Pass 1 streams the keys, computes two scores per key with `ss_dot32_pipe`, keeps a running maximum
    and stores the scores in a score RAM. Pass 2 waits for the final key tag
    to leave the pipeline, even if the input stream had gaps.
  * Pass 2 streams the values, computes `p` with an exp2 LUT and a shift, and accumulates `p·v`.
  * Two 64-bit restoring dividers then compute `floor(2^40/P)`.
  * It accepts one K or V vector per cycle when the cache delivers one per cycle.
* **`ss_divu`**: a restoring divider shared by attention and the codec.

## Sequencer (`ss_core`)

`ss_core` handles one token per iteration. It runs prefill first and then greedy decode, and the
host makes no further requests between tokens:

```
EMB → for each layer: N1 → QKV → ROPE → APP (K,V for both KV heads) → ATT (both KV heads)
                      → O (+residual) → N2 → GU → SWI → D (+residual)
→ [last prompt token or decode] NF → LOG (argmax) → EMIT → next token
```

* **QKV storage.** Each of the eight heads has two banks of sixteen 16-bit
  lanes. The MVU writes one lane per result. RoPE updates lanes i and i+16
  together in the six Q/K heads. Cache and attention still read the original
  512-bit layout.
* **Prefill logits:** they are skipped for every prompt token except the last.
* **Feedback:** each generated token is written to the output RAM with a cycle stamp and fed
  back as the next input.
* **Termination:** the run ends after `n_gen` tokens, when the 512-position context fills
  (status 1), or after `[EOS]` if `stop_eos` is set.
* **Counters:** the core counts total, prefill and decode cycles, plus cycles per unit (MVU,
  logits, norms, RoPE, KV append, attention, SwiGLU, embedding).
