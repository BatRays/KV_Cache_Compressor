# Verification

## Grouped U55C kernel

From `fpga_simplestories_kv`, run `python3 python/check_grouped_kernel.py`
on Linux with Python 3.8+, Verilator 5, Make and a C++ compiler. This optional
simulation uses the nine jobs in `test_vectors/gauresh_u55c_plan.json`.
They share one nine-token prompt. The supplied policies select eight distinct
hardware modes. The testbench loads weights, runs a second call with weights
resident, and checks AXI transactions. The script checks the output header,
32 generated IDs, cycle stamps and guard bytes on each call. Logs go to
`build/grouped_sim`.

| Algorithm | Original cycles at 2337091 | Initial pipeline cycles (simulation) |
|---|---:|---:|
| 1, 4, 5, 8, 9 | 2,548,377 | 2,555,673 |
| 2, 3 | 3,479,769 | 3,487,065 |
| 6, 7 | 16,643,641 | 16,650,937 |

Both revisions matched all 288 expected IDs. Each job adds 7,296 simulated
inference cycles, including 5,120 in matrix operations, 256 in the LM head
and 1,920 in attention. These results cover the supplied prompt only.
The V3 grouped build met routed timing at 100 MHz. Board results are pending.

## Icarus Verilog tests

**Command:** `python scripts/run_tests.py` runs the Icarus regression. It writes
`results/test_summary.json` and logs to `logs/tests/`. Every test is exact: no tolerances.

## Unit tests (`tb/unit`, vectors from `python/generate_test_vectors.py`)

| Test | Device under test | What is checked |
|---|---|---|
| `divu` | `ss_divu` | Quotients for random and edge-case operands |
| `dot32_loop`, `dot32_tree` | `ss_dot32`, `ss_dot32_pipe` | Combinational and pipelined results against a signed reference loop, including extreme values, tags, valid gaps and a midstream reset |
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

## Hardware verification still required

Check RAM inference, resource utilization, congestion, routed timing and
device execution on the U55C. See [U55C deployment](u55c_deployment.md).
