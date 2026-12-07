# Verification

**Simulator:** Icarus Verilog 12 (`iverilog -g2012`), the only HDL simulator available while
this was developed. Verilator, Vivado XSim and Questa were not available, and installing
Verilator was not permitted in this environment.

**Command:** `python scripts/run_tests.py` runs everything below. It writes
`results/test_summary.json` and logs to `logs/tests/`. Every test is exact: no tolerances.

## Unit tests (`tb/unit`, vectors from `python/generate_test_vectors.py`)

| Test | Device under test | What is checked |
|---|---|---|
| `divu` | `ss_divu` | Quotients for random and edge-case operands |
| `dot32_loop`, `dot32_tree` | `ss_dot32` | Both implementations (simulation loop, synthesis tree) against Python |
| `mvu` | `ss_mvu` | Random int8 matrices with 1, 4 and 11 chunks, per-row (M, S), and a worst-case magnitude case (±127 weights, x = -32768), against `linear_fx` |
| `rmsnorm` | `ss_rmsnorm` | Activations from 0 to full scale (including ±32768 extremes and an all-zero vector), random gains, output formats Q.11, Q.10 and Q.8 |
| `rope` | `ss_rope` | Positions 0, 1, 7, 100 and 511, 6 heads each, with extreme values at 511 |
| `swiglu` | `ss_swiglu` | Gate/up vectors including ±full-scale extremes |
| `attention` | `ss_attention` | Context lengths 1, 2, 5, 37 and 512, including one dominating score. The K/V stream has random valid gaps, and the handshake is checked |
| `kv_codec` | `ss_kv_compress` / `ss_kv_decompress` | All 5 codecs: packed data, metadata and reconstruction. Includes zero vectors, -32768, rounding ties and single outliers |
| `kv_cache_m0..6` | `ss_kv_cache` | Each mode: appends, then read streams through a random-latency burst memory with rd_ready back-pressure. Checks the decoded vectors, the 4 KB rule, the traffic counters and behavior after a mid-test reset |

## Integration and end-to-end (`python/integration_checks.py`, `tb/end_to_end/tb_model.sv`)

The full model runs on `ss_accel_top` with the real exported weights:

* **`bitexact_p{1,5,0}_m{0..6}`:** 3 prompts × 7 modes, 8 generated tokens each. Three things
  must match the bit-exact reference:
  * the generated tokens;
  * every traced intermediate (embedding, both norms, QKV, RoPE, attention heads, both
    residuals, gate/up, SwiGLU, final norm, argmax logit) at every position and layer, element
    by element;
  * the final KV-cache memory image, byte for byte, against `CacheImage`.
* **`history_sensitivity_first_token`:** changes only the first token of a 10-token prompt.
  The last position's embedding is unchanged, yet the attention outputs differ in every layer,
  and both runs match their references. This shows that later tokens really attend to cached
  history.
* **`reset_between_sequences_mode{0,2}`:** two sequences in one simulation with a reset in
  between (weights kept). The second sequence must match a fresh reference.
* **`kv_traffic_exact_*`:** RTL word counters equal the closed-form `expected_traffic()` for
  every mode and prompt.
* **`mvu_cycles_per_token_constant`:** MVU cycles per processed token are identical in every
  run.

## Kernel tests (`python/check_u55c_kernel.py`, `python/check_kvbench_kernel.py`)

The Vitis kernel tops are simulated the way XRT drives them: AXI4-Lite register writes,
`ap_start`, polling `ap_done` and reading results from memory. They use AXI slave models with
random ready/valid stalls and configurable read latency, and check the 4 KB rule on every burst.

* **`ss_llm_bram` and `ss_llm_hbm`:** two calls each. Call 1 loads `model_image.bin` from
  "device memory"; call 2 reuses the resident weights. Each call checks:
  * the tokens against the reference;
  * the traffic counters against the analytic counts;
  * the header fields;
  * that the guard beat after the results is untouched;
  * that `ap_done` clears on read and `ap_idle` is set.
* **`ss_kvbench_kernel`:** all 7 modes back to back. The attention outputs must be bit-exact
  against `kvbench_reference.py`, and the write traffic must equal the analytic value.

## Not verified here

* The Vivado/Vitis flow (`u55c/kernel/package_kernel.tcl`, `u55c/scripts/*`), XRT host
  compilation and any hardware run. No AMD tools, no C++ compiler and no U55C were available.
  These are written to the documented flows but are untested; see
  [u55c_deployment.md](u55c_deployment.md).
* Synthesis-only behavior (inferred RAM styles, the `SYNTHESIS` dot-product tree inside the full
  design, timing). The tree is checked standalone (`dot32_tree`) but is not simulated inside the
  full model.
