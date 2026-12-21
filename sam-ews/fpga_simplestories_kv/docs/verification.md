# V5 verification

[Project guide](../README.md) · [Board instructions](u55c_deployment.md#testing-the-grouped-kernel-on-the-u55c) · [Final report](../results/hft01_v5/README.md)

## V5 board results

The V5 grouped kernel met routed timing at 100 MHz DATA_CLK. Setup slack
was 0.000 ns and hold slack was +0.009 ns. On hft01 the same image passed
three separate checks.

| Check | Scope | Result |
|---|---|---|
| [Supplied plan](../test_vectors/gauresh_u55c_plan.json) | One nine-token prompt, nine algorithms, two runs each | 18/18 matched |
| Boundary regression | Eight modes at lengths 1, 8, 9, 31, 32, 33, 63, 64 and 65, twice | 144/144 matched |
| [Benchmark captures](../results/hft01_v5/data/hardware/board_validation.csv) | Ten prompts, eight modes, six calls per pair | 480/480 matched |

Each comparison uses the reference for the selected format. A compressed
format can legitimately produce different tokens from INT16. See the
[separate story evaluation](../results/hft01_v5/README.md#experiment-4-prediction-quality)
for next-token prediction quality.

The [original run](../results/hft01_v5/IE421_HFT01_V5_Raw.zip) supplied
280 timed calls and 56 warm-ups. The [extension](../results/hft01_v5/IE421_HFT01_V5_Long_Raw.zip)
added 120 timed calls and 24 warm-ups. The [full report](../results/hft01_v5/README.md)
combines them. The plan and the boundary regression are separate from these counts.

## Local checks

Run these from `sam-ews/fpga_simplestories_kv/`. Each command is independent.

| Command | Checks | Requirements |
|---|---|---|
| `python results/hft01_v5/scripts/reproduce.py` | Captured token sequences, clocks, repetitions and summary rows | Python 3.10+ |
| `make unit` | Shared transformer arithmetic, attention and division | GNU Make, Icarus Verilog 12 and `vvp` |
| `python python/check_gauresh_rtl.py` | All eight grouped-cache modes, signed extremes, stalls and group boundaries | Icarus Verilog, NumPy, PyTorch and Transformers |
| `python python/check_grouped_kernel.py` | Kernel output, guard words, timestamps and reuse of loaded weights | Linux, Verilator 5, Python, Make and C++ |

The [kernel simulation](../python/check_grouped_kernel.py) runs the supplied
plan in pairs with weights resident for the second call. It records logs in
`build/grouped_sim/`. The [cache test](../python/check_gauresh_rtl.py) can
export vectors for a separate simulator with `--vectors build/cache-vectors`.

## Why V5 is the release image

V3 met timing but gave incorrect board tokens. Post-synthesis testing found
errors on attention heads 0 and 2. V4 separated the value paths and fixed
the lane order. All 256 tested lanes then matched. V5 corrected signed
rounding in the scalar power-of-two modes. All eight cache modes passed
the post-synthesis test and the board checks above.

The [seven-mode simulation tests](../../../fpga_simplestories_kv/docs/verification.md) and
[original seven-prompt captures](../results/hft01_v5/IE421_HFT01_V5_Raw.zip) cover the earlier runs.
See [source history](../../README.md#source-history) to read the original verification log at commit `27c89ba`.
