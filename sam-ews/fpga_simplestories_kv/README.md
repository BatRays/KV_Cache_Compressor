# SimpleStories V5 on the Alveo U55C

[Project overview](../README.md) · [Benchmark report](results/hft01_v5/README.md) · [Build and deployment](docs/u55c_deployment.md) · [Verification](docs/verification.md)

The `ss_llm_grouped` kernel uses a four-layer transformer, INT8 weights,
four query heads and two KV heads per layer. It generates tokens on chip.
The V5 image met timing at 100 MHz and passed the nine-job plan and the
separate 144-call hardware regression.

Run the commands on this page from `sam-ews/fpga_simplestories_kv/`.

## Choose a workflow

| Task | Entry point |
|---|---|
| Verify the saved ten-prompt benchmark locally | `python results/hft01_v5/scripts/reproduce.py` |
| Reproduce the tables or evaluate the model | [Analysis and plot instructions](results/hft01_v5/scripts/README.md) |
| Test all nine algorithm selections on a board | [Load the V5 image and run the supplied plan](docs/u55c_deployment.md#testing-the-grouped-kernel-on-the-u55c) |
| Repeat the original seven prompts on hft01 | [Original board runner](docs/u55c_deployment.md#v5-benchmark-on-hft01) |
| Prepare a new ten-prompt run | [Combined runner and deployment requirements](results/hft01_v5/scripts/README.md#4-optional-hardware-repeat) |
| Change hardware and rebuild | [EWS two-stage build](docs/u55c_deployment.md#ews-placement-check-for-the-revised-rtl) |

The combined runner was assembled after the original runs and checked
offline. The saved report uses both original captures. A folder named
`ie421-v3-100mhz` in the hft01 instructions refers to the original host
installation. The runner checks the V5 image separately.

## Source map

| Area | Files |
|---|---|
| Model and arithmetic | [Model](docs/model_spec.md) · [Fixed point](docs/numerical_spec.md) · [Weights](weights/quant/) |
| Transformer | [Architecture](docs/architecture.md) · [Core](rtl/transformer/ss_core.sv) · [Attention](rtl/attention/ss_attention.sv) |
| Grouped cache | [Formats](docs/kv_compression.md) · [Selector](rtl/kv_cache/ss_gauresh_cache.sv) · [Scalar](rtl/kv_cache/ss_grouped_cache.sv) · [Exact scale](rtl/kv_cache/ss_exact4_codec.sv) · [PCA](rtl/kv_cache/ss_pca_cache.sv) |
| Board interface | [Memory layout](docs/memory_architecture.md) · [Host](u55c/host/) · [Kernel](u55c/kernel/) · [Link settings](u55c/configs/link_grouped.cfg) |
| Reference and tests | [Python adapter](python/gauresh_cache.py) · [Plans](test_vectors/) · [Unit tests](tb/unit/) · [Kernel testbench](u55c/kernel/tb/tb_u55c_kernel.sv) |
| Results | [Hardware and quality data](results/hft01_v5/data/README.md) · [Plots](results/hft01_v5/plots/) · [Scripts](results/hft01_v5/scripts/) |

The [RTL file list](rtl/filelist.f) and the shared kernel wrappers still
include other cache paths. Keep those build inputs together. V5 selects
`GROUPED_CACHE` and uses its own [mode numbers](docs/u55c_deployment.md#gauresh-cache-on-the-u55c).

## Model inputs

The repository includes the model image, quantized arrays and ROMs needed for
the tests. [Baseline prompts](results/baseline_report.json) supply calibration
inputs and the nine-job example. [Range analysis](results/range_analysis.json)
and the [export record](results/export_report.json) describe the fixed-point
inputs. These files have separate roles from the V5 performance measurements.

Use [requirements.txt](requirements.txt) for reference model preparation and a
separate environment for [report dependencies](results/hft01_v5/scripts/requirements.txt).
Regenerating model inputs can change the verified hashes. Keep experimental
exports in a separate checkout.
