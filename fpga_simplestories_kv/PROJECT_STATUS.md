# PROJECT_STATUS — FPGA SimpleStories KV-cache compression accelerator

This is the running progress log. Newest entries are at the bottom of each section.

## Environment (detected 2026-12-06)

| Tool | Status |
|---|---|
| Python 3.10.2 (Windows) | available; project venv `.venv` with torch 2.14.1+cpu, transformers 5.20.2 |
| Icarus Verilog 12.0 (devel) | available: **the simulator used for all RTL results** |
| Verilator | not installed. Installing it in WSL (micromamba/conda-forge) was blocked by the session's permission policy |
| Vivado / Vitis / XRT / v++ | **not available on this machine**; no U55C access yet |
| GNU make | not on the Windows host (the Makefile targets Linux/WSL; `python scripts/run_all.py` works on Windows) |

## Milestone log

### M1 — Pretrained model reference: DONE
* Downloaded `SimpleStories/SimpleStories-V2-1.25M`, revision `2f445183fbfc45753adb1f9444f81bbdddde9b84`
  (SHA-256 of every file in `weights/model_manifest.json`).
* config.json verified field by field (`ssmodel.check_config`): 4 layers, d=128, 4 Q heads, 2 KV heads,
  head_dim 32, d_ff 341, vocab 4019, eps 1e-6, theta 1e4, SiLU, tied embeddings, no biases.
* Discrepancy recorded: config.json says `bos_token_id=1, eos_token_id=2`, but the tokenizer's
  `[EOS]` is id 1 and there is no BOS token. The model card uses `eos_token_id=1` and
  `add_special_tokens=False`. We follow the tokenizer and model card.
* `python/baseline.py`: HF greedy generation with and without KV cache, plus an independent numpy
  float implementation (`ssmodel.FloatModel`). All 8 prompts × 32 tokens are identical across all
  three; the worst logit difference is 2.0e-5. Golden intermediate tensors are in `test_vectors/float_golden.npz`.

### M2 — Fixed-point arithmetic: DONE
* Ranges measured on 24 held-out stories (`results/range_analysis.json`). Formats were chosen per tensor
  (`python/numerics.py`, `docs/numerical_spec.md`).
* INT8 per-row weights with per-row (M, S) requantisation; LUT-based rsqrt, exp2 and sigmoid; table-based RoPE.
* `python/fixed_point_reference.py`: bit-exact integer model; the KV cache is modelled byte for byte.
* Accuracy vs float32, teacher-forced on 3227 held-out tokens (`results/accuracy_*.json`):
  float PPL 11.715 → fixed-point MODE 0 PPL 11.731; top-1 agreement 97.1%.

### M3 — Complete SystemVerilog model (uncompressed cache): DONE (simulation)
* `rtl/`: MVU (32 lanes), RMSNorm, RoPE, SwiGLU, GQA attention, KV-cache controller, core sequencer, top.
* First end-to-end run: tokens, all traced intermediate tensors and the KV image are bit-exact vs the fixed-point reference.

### M4/M5 — KV codecs standalone and integrated: DONE (simulation)
* All 7 modes (INT16, INT8, INT4, GINT4, P2INT4, K8V4, K4V8) run in the full model. On the smoke
  prompt, tokens, 341/341 intermediate tensors and the complete KV memory image are bit-exact for every mode.
* Shared codec/layout spec: `docs/kv_compression.md`. Python (`kv_quantization.py`) and RTL agree bit for bit.
* Accuracy per mode (teacher forced, 3227 tokens): see `results/RESULTS.md`. INT8 is
  indistinguishable from INT16. GINT4 recovers most of the INT4 loss. Keys are more sensitive
  than values (K8V4 is much better than K4V8).
* Regression (`scripts/run_tests.py`): 62/62 pass, i.e. 16 unit tests plus 46 integration checks:
  * bit-exactness for 3 prompts × 7 modes (tokens, every traced tensor, the KV image);
  * the history-sensitivity test;
  * two reset-between-sequences tests;
  * exact KV traffic for 21 runs;
  * constant MVU cycles.
* Fixed during this stage (2026-12-06):
  * the `tb_attention` testbench used `always @*` over 64K-entry arrays, which made Icarus
    elaboration hang; it now uses an explicit sensitivity list;
  * the codec test vectors had lost metadata precision through float64.

### M6 — Simulation benchmarks: IN PROGRESS
* `python/run_benchmarks.py` covers:
  * the full model at contexts 32–512 × 7 modes, plus determinism runs;
  * the synthetic KV/attention benchmark (n = 512…16384) on BRAM and on an 80-cycle-latency AXI
    model.
* Every model run checks its tokens against the bit-exact reference. Every synthetic run checks
  its outputs bit-exact.
* Smoke run done. The full sweep was started 2026-12-06 (about 2–3 h of simulation).
* Outputs: `results/bench_*.csv`, `results/plots/*.png` (`plot_results.py`), and
  `results/RESULTS.md` (`summarize_results.py`).

### M7 — U55C kernels and deployment flow: RTL DONE AND SIMULATED; TOOL FLOW UNTESTED
* Kernels:
  * `ss_llm_bram` (KV on chip) and `ss_llm_hbm` (KV in HBM via `ss_kv_mem_axi`);
  * `ss_kvbench_kernel` (synthetic HBM benchmark).
  All have AXI4-Lite ap_ctrl_hs control and AXI4 masters, and load `model_image.bin` from device
  memory.
* Simulated as XRT would drive them (`check_u55c_kernel.py`, `check_kvbench_kernel.py`):
  * tokens are bit-exact in both variants, including a second call with resident weights;
  * the traffic counters are exact;
  * the 4 KB rule and the guard beat are checked;
  * all 7 synthetic modes are bit-exact.
* Fixed during this stage: the output-RAM read in the result write-back was off by one cycle
  (latency-1 RAM behind a registered address). The token check caught it.
* Written but **not run**: the IP packaging TCL, kernel XML, `v++` link configs, the OOC
  synthesis TCL, the XRT host (`u55c/host/host.cpp`) and the build/run scripts. No
  Vivado/Vitis/XRT, no C++ compiler and no U55C are available here.

### M8 - Grouped kernel V5 on Alveo U55C (2026-12-13)

The grouped `ss_llm_grouped` build passed routed timing at 100 MHz. On
hft01, all nine algorithms passed the supplied board plan twice. A separate
regression passed 144 checks across eight modes and nine prompts. The
seven-workload benchmark completed 280 measured calls after 56 warm-ups.
See [verification](docs/verification.md#v5-board-results) and
[deployment](docs/u55c_deployment.md).

The earlier environment and M7 notes describe the original simulation
milestone. These board results cover the grouped kernel only.

## Open items

* Evaluate output quality on held-out text separately from token-level
  hardware verification.
* Use implementation reports to compare physical resources. Live KV bytes
  describe data stored for the current context.
