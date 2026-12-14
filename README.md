# IE 421 · KV-cache compression

**[Sam’s U55C V5 project](sam-ews/README.md)** · [Hardware benchmark](sam-ews/fpga_simplestories_kv/results/hft01_v5/README.md) · [Comparison CSV](sam-ews/fpga_simplestories_kv/results/hft01_v5/data/comparison.csv)

## Which folder should I use?

| Project | Entry point | What it covers |
|---|---|---|
| Sam’s V5 integration | [sam-ews/](sam-ews/README.md) | SimpleStories on the Alveo U55C at 100 MHz. Nine algorithm selections, eight hardware formats and the hft01 measurements. |
| Ray’s original FPGA implementation | [fpga_simplestories_kv/](fpga_simplestories_kv/README.md) | Original seven-mode SimpleStories RTL, testbenches and simulation results. |
| Gauresh’s algorithm study | [REPORT.md](REPORT.md) · [algorithms/](algorithms/README.md) · [results/](results/) | Qwen2.5-0.5B experiments, compression decisions and policy selection. |

The original team files match [the main snapshot](https://github.com/BatRays/KV_Cache_Compressor/tree/f46a34687a32c4094ade630708e60cc85bff2eff).
The `sam-ews/` folder contains a self-contained V5 integration of Ray’s
transformer and Gauresh’s cache algorithms. It includes the shared code and
inputs needed to build and verify that version independently.

## Verify the V5 measurements

Run this command from the repository root with Python 3.10 or newer.

```bash
python sam-ews/fpga_simplestories_kv/results/hft01_v5/scripts/reproduce.py
```

The check reads saved board outputs. Expect 480 reference matches, including
80 warm-ups and 400 timed calls. For a new FPGA run, use the
[V5 deployment guide](sam-ews/fpga_simplestories_kv/docs/u55c_deployment.md).
Keep V5 source changes, builds and benchmark updates inside `sam-ews/`.
