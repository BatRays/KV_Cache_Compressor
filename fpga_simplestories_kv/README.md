# FPGA LLM inference with KV-cache compression: SimpleStories-V2-1.25M

This is a synthesizable SystemVerilog implementation of the pretrained
`SimpleStories/SimpleStories-V2-1.25M` model:

* Llama architecture with 4 layers, d = 128, GQA 4/2 and SwiGLU;
* the real pretrained weights, quantized to INT8;
* on-chip greedy generation;
* a KV cache with seven storage modes: INT16, INT8, INT4, group-wise INT4, power-of-two INT4,
  K8V4 and K4V8.

The design targets the AMD Alveo U55C (Vitis RTL kernels, HBM).

**What is verified, and how:** every result in this repository comes from RTL simulation in
Icarus Verilog or from the Python reference models. The RTL is bit-exact against a fixed-point
Python model in every mode: generated tokens, every intermediate tensor, and the KV-cache memory
image. That model in turn tracks the float model. With the uncompressed cache, the fixed-point
perplexity is 11.731 against 11.715 for float.

**What is not done:** the FPGA tool flow and the hardware runs. No AMD tools or U55C were
available, so the repository contains **no** FPGA timing, resource or hardware performance
numbers. See [PROJECT_STATUS.md](PROJECT_STATUS.md).

## Layout

```
python/        reference models, quantization/export, test vectors, checks, benchmarks, plots
rtl/           synthesizable design (filelist: rtl/filelist.f)
  common/        ss_params.svh (generated), ss_func.svh, ss_divu
  compute/       ss_mvu, ss_dot32, ss_rmsnorm, ss_rope, ss_swiglu
  attention/     ss_attention
  kv_cache/      ss_kv_codec (compress/decompress), ss_kv_cache (+ ss_kv_mem_bram)
  memory/        ss_ram, ss_kv_mem_axi
  transformer/   ss_core (sequencer)
  top/           ss_accel_top (model), ss_kvbench_top (synthetic KV benchmark)
tb/            unit/, integration/, end_to_end/ testbenches
u55c/          kernel/ (RTL kernels, kernel XML, packaging TCL, kernel testbenches),
               configs/ (v++ link), host/ (XRT C++), scripts/ (env check, build, run, OOC synth)
weights/       downloaded checkpoint (+ manifest), quant/ (exported images, LUTs)
test_vectors/  golden float vectors and unit-test vectors
results/       accuracy, benchmark CSV/JSON, plots/, RESULTS.md (generated)
docs/          specifications and reports
scripts/       run_tests.py (regression), run_all.py (whole flow)
```

## Quick start

Requirements: Python 3.10+ and Icarus Verilog 12 (`iverilog`/`vvp` on PATH).

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # Windows: .venv\Scripts\pip
python scripts/run_all.py --skip_bench      # download, reference, export, accuracy, vectors, all tests
python scripts/run_tests.py                 # regression only: unit + integration + kernel
python python/run_benchmarks.py --jobs 10   # RTL-simulation benchmarks (hours)
python python/plot_results.py && python python/summarize_results.py
```

To simulate one prompt directly:

```bash
python python/integration_checks.py --quick   # builds build/tb_model.vvp and runs prompt 1 in all modes
```

For the U55C (Linux, Vivado/Vitis/XRT, an installed U55C platform), see
[docs/u55c_deployment.md](docs/u55c_deployment.md):

```bash
u55c/scripts/check_env.sh && u55c/scripts/build_xo.sh all && u55c/scripts/build_xclbin.sh ss_llm_bram hw
make -C u55c/host && u55c/scripts/run_hw.sh ss_llm_bram
```

## Documentation

| Document | Contents |
|---|---|
| [docs/model_spec.md](docs/model_spec.md) | Exact model, revision, tokenizer, reference chain |
| [docs/numerical_spec.md](docs/numerical_spec.md) | Fixed-point formats and every arithmetic operation |
| [docs/kv_compression.md](docs/kv_compression.md) | **Shared codec/packing/metadata/layout spec** (Python ≡ RTL) |
| [docs/architecture.md](docs/architecture.md) | RTL block diagram, units, sequencer |
| [docs/memory_architecture.md](docs/memory_architecture.md) | Memories, host image, KV memory port and back-ends, traffic |
| [docs/verification.md](docs/verification.md) | Every test and what it proves |
| [docs/benchmarking.md](docs/benchmarking.md) | Benchmark methodology and data provenance |
| [docs/u55c_deployment.md](docs/u55c_deployment.md) | Kernels, register map, build/run flow, known risks |
| [results/RESULTS.md](results/RESULTS.md) | Generated result tables |
| [PROJECT_STATUS.md](PROJECT_STATUS.md) | Progress log and blockers |
