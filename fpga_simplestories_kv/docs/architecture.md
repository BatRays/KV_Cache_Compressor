# Hardware architecture

Everything below is synthesizable SystemVerilog under `rtl/`. The list of files is
`rtl/filelist.f`.

## Top level

```
                 host load port (256 b)                  token/cycle output RAM
                        │                                         ▲
        ┌───────────────▼─────────────────────────────────────────┴──────────┐
        │ ss_accel_top                                                         │
        │  weight RAM 38764 × 256 b   rowscale RAM 8795 × 32 b   gamma RAM      │
        │  prompt RAM 1024 × 16 b                                               │
        │           │                                                           │
        │  ┌────────▼─────────────── ss_core (sequencer) ─────────────────────┐ │
        │  │ ss_mvu (32 lanes)  ss_rmsnorm  ss_rope  ss_swiglu  ss_attention   │ │
        │  │ activation buffers X, H, QKV, ATT, GU, A                          │ │
        │  └───────┬─────────────────────────────────────────▲─────────────────┘ │
        │      append (K,V)                              read stream (K/V)       │
        │  ┌───────▼─────────── ss_kv_cache ─────────────────┴───────┐           │
        │  │ ss_kv_compress → packer      burst reader → FIFO → ss_kv_decompress │
        │  └───────────────────────┬─────────────────────────────────┘           │
        │          word-memory port (req/resp, 128 b)                             │
        │   KV_EXT = 0: ss_kv_mem_bram        KV_EXT = 1: external port kvx_*     │
        └────────────────────────────────────────────────────────────────────────┘
```

## Compute units

* **`ss_mvu`**: the matrix-vector unit. It has 32 int8×int16 lanes and consumes one 256-bit
  weight word and one 32-element activation chunk per cycle. Accumulation is wide, and each row
  is requantized with `{S, M}` from the rowscale RAM. The unit is fully pipelined at one chunk
  per cycle.
  * Every matrix multiply goes through this one unit: fused QKV (256 rows × 4 chunks), O
    (128 × 4), fused gate/up (682 × 4), down (128 × 11) and LM head (4019 × 4).
  * Each layer streams `Σ rows × chunks` = 5672 weight words. The measured MVU time per
    processed token is 22752 cycles: 4 × 5672 plus 4 cycles of pipeline fill for each of the
    16 matrix calls. The LM head adds 16076 + 4 cycles for every token whose logits are needed.
  * MVU time does not depend on the KV mode, and the regression checks that it stays constant.
* **`ss_dot32`**: a 32-term dot product. Under `SYNTHESIS` it is a balanced adder tree; in
  simulation it is a loop, because the tree is very slow in Icarus. Unit tests show the two give
  identical results.
* **`ss_rmsnorm`, `ss_rope`, `ss_swiglu`**: element-serial units with LUT ROMs (rsqrt 1536,
  RoPE 512×16, sigmoid 1024). They follow [numerical_spec.md](numerical_spec.md) exactly.
* **`ss_attention`**: one KV head with its 2 query heads (GQA).
  * Pass 1 streams the keys, computes two scores per key with `ss_dot32`, keeps a running maximum
    and stores the scores in a score RAM.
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

* **Prefill logits:** they are skipped for every prompt token except the last.
* **Feedback:** each generated token is written to the output RAM with a cycle stamp and fed
  back as the next input.
* **Termination:** the run ends after `n_gen` tokens, when the 512-position context fills
  (status 1), or after `[EOS]` if `stop_eos` is set.
* **Counters:** the core counts total, prefill and decode cycles, plus cycles per unit (MVU,
  logits, norms, RoPE, KV append, attention, SwiGLU, embedding).

## KV cache (`ss_kv_cache`)

The controller is the same for every mode. Codecs, layout and traffic are specified in
[kv_compression.md](kv_compression.md); the memory side is in
[memory_architecture.md](memory_architecture.md).

* **Append:** compress (2 cycles for INT16, 3 for P2INT4, 43 for the divider-based codecs),
  then write DW data words and a byte-strobed metadata word.
* **Read:** a burst request generator, a response FIFO with credit-based flow control and the
  decompressor (1 cycle). The result is a valid/ready stream into attention.

## Platform wrappers

* **`ss_accel_top`:** platform independent. It is the top for all model simulations.
* **`ss_kvbench_top`:** the synthetic KV/attention benchmark. It uses the same `ss_kv_cache` and
  `ss_attention` as the model, with xorshift data and contexts up to 16384.
* **U55C kernels** (`u55c/kernel/rtl`): `ss_llm_bram`, `ss_llm_hbm` and `ss_kvbench_kernel`,
  with AXI4-Lite control, AXI4 masters and ap_ctrl_hs. See
  [u55c_deployment.md](u55c_deployment.md).
