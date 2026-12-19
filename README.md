# KV cache compression on an FPGA

**IE 421 · University of Illinois Urbana-Champaign · Fall 2026**

[Final report](https://github.com/BatRays/KV_Cache_Compressor/blob/main/deliverables/final%20deliverables/Final_Report.md) · [Short presentation](https://github.com/BatRays/KV_Cache_Compressor/blob/main/deliverables/final%20deliverables/KV_Cache_Compression_short.pptx) · [Full presentation](https://github.com/BatRays/KV_Cache_Compressor/blob/main/deliverables/final%20deliverables/KV_Cache_Compression.pptx) · [Poster](https://github.com/BatRays/KV_Cache_Compressor/blob/main/deliverables/final%20deliverables/Poster_48x36.pptx)

A language model stores keys and values for earlier tokens so it can use them when generating the next token. We tested how far we could compress that cache while preserving prediction quality. We evaluated 27 settings with Qwen2.5-0.5B in software and implemented SimpleStories-V2-1.25M on an AMD Alveo U55C FPGA.

## What we measured

Our recommended format uses **8-bit keys and 4-bit values**. The FPGA ran at 100 MHz.

| Experiment | Result |
|---|---|
| [Live KV storage and execution](sam-ews/fpga_simplestories_kv/results/hft01_v5/data/hardware/hardware_modes.csv) | A5 reduced live cache bytes by 54.54% on average across ten prompt lengths. Its FPGA core cycle count matched the INT16 baseline at each length. |
| [Prediction quality](sam-ews/fpga_simplestories_kv/results/hft01_v5/data/quality/quality_algorithms.csv) | In software, next-token accuracy changed from 45.98% to 45.53% across 17,774 targets. Perplexity rose 2.35%. |
| [Hardware validation](sam-ews/fpga_simplestories_kv/results/hft01_v5/README.md) | All 480 board calls matched the corresponding fixed-point reference, including 80 warm-ups and 400 timed calls. |
| [Latency comparison](sam-ews/fpga_simplestories_kv/results/hft01_v5/data/platforms/latency.csv) | With 481 input tokens and 32 output tokens, A5 took 976.83 ms on the FPGA and 39.92 ms on one CPU thread running native C++. Both produced the same tokens. |

The shared FPGA design still reserves memory for the largest format. A dedicated build could turn the reduction in live bytes into a smaller physical allocation. Reading several keys in parallel could address the attention bottleneck.

## Where to start

| Goal | Files |
|---|---|
| Run the tested V5 design | [V5 overview](sam-ews/README.md) · [Deployment instructions](sam-ews/fpga_simplestories_kv/docs/u55c_deployment.md) · [Prebuilt U55C image](sam-ews/fpga_simplestories_kv/u55c/prebuilt/ss_llm_grouped_v5_100mhz.xclbin) |
| Inspect the measurements | [Benchmark report](sam-ews/fpga_simplestories_kv/results/hft01_v5/README.md) · [Data guide](sam-ews/fpga_simplestories_kv/results/hft01_v5/data/README.md) · [Comparison CSV](sam-ews/fpga_simplestories_kv/results/hft01_v5/data/comparison.csv) |
| Review Gauresh’s algorithm study | [Qwen study](REPORT.md) · [Algorithms](algorithms/README.md) · [Simulation results](results/) |
| Review Ray’s original FPGA design | [Original SimpleStories design](fpga_simplestories_kv/README.md) · [Simulation results](fpga_simplestories_kv/results/RESULTS.md) |

Sam’s [V5 integration](sam-ews/README.md) keeps the model inputs, supporting code and build files together under `sam-ews/` so that the board results can be reproduced independently of changes to the original implementation. The nine algorithm selections use eight hardware formats. A8 and A9 choose a format in software.

## Verify the saved hardware runs

From the repository root, use Python 3.10 or newer and follow the [analysis setup](sam-ews/fpga_simplestories_kv/results/hft01_v5/scripts/README.md). This check reads saved board captures and requires no FPGA.

```bash
python sam-ews/fpga_simplestories_kv/results/hft01_v5/scripts/reproduce.py
```

The expected result is 480 matching calls. To collect new measurements, follow the [U55C deployment guide](sam-ews/fpga_simplestories_kv/docs/u55c_deployment.md).
