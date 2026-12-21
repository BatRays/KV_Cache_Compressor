# Sam’s U55C V5 integration

**[Read the V5 benchmark report](fpga_simplestories_kv/results/hft01_v5/README.md)** · [Compare all nine algorithms](fpga_simplestories_kv/results/hft01_v5/data/comparison.csv) · [Reproduce the analysis](fpga_simplestories_kv/results/hft01_v5/scripts/README.md)

This branch runs SimpleStories-V2-1.25M on a U55C with a 100 MHz data clock.
One FPGA image implements eight cache formats. Algorithms A1–A7 use fixed
formats. A8 and A9 select a format in software and reuse its hardware measurements.

**A5 reduced live KV storage by 54.54% on average** across ten prompt lengths.
It used the same core cycle count as INT16 on every tested prompt. In a
separate local evaluation of 100 stories, top-1 accuracy changed from 45.98%
to 45.53%. All modes share the FPGA memory allocation.

The main benefit was storage. In the [latency comparison](fpga_simplestories_kv/results/hft01_v5/README.md#experiment-8-platform-latency),
a single CPU thread running native C++ finished every A1 and A5 workload
faster than V5 and produced the same 32 output tokens as the corresponding
FPGA format. The [name test](fpga_simplestories_kv/results/hft01_v5/README.md#experiment-7-name-recall)
also exposed a limitation of the model. Even the FP32 baseline got every name other
than Mia wrong.

## Find the right files

| Goal | Start here |
|---|---|
| Inspect the hardware measurements | [Raw captures and data guide](fpga_simplestories_kv/results/hft01_v5/data/README.md) · [80 prompt and mode pairs](fpga_simplestories_kv/results/hft01_v5/data/hardware/hardware_modes.csv) |
| Compare prediction quality | [Local evaluation](fpga_simplestories_kv/results/hft01_v5/data/quality/quality_algorithms.csv) · [Figures](fpga_simplestories_kv/results/hft01_v5/plots/) |
| Inspect controlled name recall | [Prompts and predictions](fpga_simplestories_kv/results/hft01_v5/data/names/) · [Summary](fpga_simplestories_kv/results/hft01_v5/data/names/name_summary.csv) |
| Compare FPGA, CPU and GPU | [Latency table](fpga_simplestories_kv/results/hft01_v5/data/platforms/latency.csv) · [Software experiments](fpga_simplestories_kv/results/hft01_v5/scripts/experiments/) |
| Run the verified image on hft01 | [Board instructions](fpga_simplestories_kv/docs/u55c_deployment.md#testing-the-grouped-kernel-on-the-u55c) · [V5 binary](fpga_simplestories_kv/u55c/prebuilt/ss_llm_grouped_v5_100mhz.xclbin) · [Host](fpga_simplestories_kv/u55c/host/) |
| Rebuild on EWS | [Placement and routing](fpga_simplestories_kv/docs/u55c_deployment.md#ews-placement-check-for-the-revised-rtl) · [RTL](fpga_simplestories_kv/rtl/) |
| Trace an algorithm into hardware | [Python algorithms](algorithms/README.md) · [Mode mapping](fpga_simplestories_kv/docs/u55c_deployment.md#gauresh-cache-on-the-u55c) · [Cache selector](fpga_simplestories_kv/rtl/kv_cache/ss_gauresh_cache.sv) |
| Check correctness | [Verification](fpga_simplestories_kv/docs/verification.md) · [FPGA project guide](fpga_simplestories_kv/README.md) |

## Check the saved results locally

From this folder (`sam-ews/`), use Python 3.10 or newer. This step uses the standard library and requires no board.

```bash
python fpga_simplestories_kv/results/hft01_v5/scripts/reproduce.py
```

Expect **480 reference matches** at 100 MHz. Each combination of ten prompts
and eight formats has one warm-up and five measured runs. This leaves 400
timed runs. The script also checks the nine algorithm rows, 180 numeric
retrieval trials, 1,350 name predictions and 480 separate CPU/GPU calls. The [reproduction guide](fpga_simplestories_kv/results/hft01_v5/scripts/README.md)
covers regenerating tables and figures.

## What this folder contains

The local [results folder](results/) holds the two policy inputs for A8 and A9.
The [V5 results folder](fpga_simplestories_kv/results/hft01_v5/) contains the
hardware captures, model evaluation, plots and scripts. Keep both raw ZIPs.
One covers the original seven prompts and the other adds three longer prompts.

This folder packages Ray’s transformer with Gauresh’s algorithms and the
V5 hardware changes. Shared files are copied here at the versions used by
the integration. The V5 tools resolve their inputs relative to this folder.
For example, when passing `--repo` to the report tools, point it to the
folder containing this README.

## Source history

The team kept the original [Qwen study](../REPORT.md) and [seven-mode RTL design](../fpga_simplestories_kv/README.md) at the repository root. The V5 integration lives in this folder.

| Version | Commit | What to look for |
|---|---|---|
| Algorithm references | `426326336142e20f9acda05136ba9372d8d19a7f` | [Gauresh’s cache algorithms](../algorithms/) |
| V5 hardware | `57784df355aa315640956c2eb337609b815d1916` | [Board runner](fpga_simplestories_kv/python/benchmark_u55c_v5.py), [FPGA image](fpga_simplestories_kv/u55c/prebuilt/ss_llm_grouped_v5_100mhz.xclbin) and [original captures](fpga_simplestories_kv/results/hft01_v5/IE421_HFT01_V5_Raw.zip) |
| Combined project | `27c89bab969aad19b11da086cb2b17de1a478184` | Layout before the integration moved to `sam-ews/` |

In a full clone, these commands show the V5 file tree, the later combined layout and its verification log without changing your working files.

```bash
git ls-tree --name-only 57784df
git ls-tree --name-only 27c89ba
git show 27c89ba:fpga_simplestories_kv/docs/verification.md
```
