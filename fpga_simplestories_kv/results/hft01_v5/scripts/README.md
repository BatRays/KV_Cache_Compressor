# Reproducing the V5 benchmark

[Return to the report](../README.md) · [Data guide](../data/README.md)

Run the commands below **from the folder containing the report**, `fpga_simplestories_kv/results/hft01_v5/`. The analysis reads the preserved captures and leaves them unchanged.

## 1. Verify the results without installing packages

Use Python 3.10 or newer. The first command verifies both ZIP hashes, run order, mode-specific outputs, clock readings and timing records. It also checks the comparison against the saved story statistics. The second command walks through A5 at the maximum cache length.

```bash
python scripts/reproduce.py
python scripts/analysis/ie421_v5.py --prompt 481 --algorithm 5
```

Expect 480 matches, 80 warm-ups, 400 timed calls and nine comparison rows. For a different example, choose algorithm 1–9 and any prompt length listed in Experiment 1.

## 2. Regenerate the plots or replay the measurements locally

For a repeatable environment, use Python 3.12. The following commands use PowerShell in VS Code. They keep the environment and generated outputs outside the repository.

```powershell
$envDir = Join-Path $HOME "ie421-v5-report-env"
py -3.12 -m venv $envDir
$python = Join-Path $envDir "Scripts\python.exe"
& $python -m pip install -r scripts/requirements.txt
& $python scripts/plots.py --out "$HOME\ie421-v5-figures"
```

Only Matplotlib and NumPy are needed to draw the four figures. For the local replay, use the [V5 repository snapshot](https://github.com/BatRays/KV_Cache_Compressor/tree/57784df355aa315640956c2eb337609b815d1916) or a checkout with the same model, reference code, policy files and prebuilt XCLBIN. If running from an extracted copy outside the checkout, append `--repo` followed by the checkout root.

```powershell
& $python scripts/reproduce.py --out "$HOME\ie421-v5-replay"
```

This runs the batched fixed-point reference for all captured sequences, compares 97 streaming logit vectors in every mode, reads routed resource counts and recomputes the summary tables from the saved story and retrieval records. It checks all 14 CSVs and creates four PNGs. Use a new output directory for each run.

## 3. Optional full local evaluation

```powershell
& $python scripts/reproduce.py --full --workers 3 --out "$HOME\ie421-v5-full"
```

The full run also regenerates the story and retrieval records and recalculates all 24 longer reference sequences. It downloads the pinned tokenizer, FP32 model and test data on first use, verifies their checksums and caches them in `~/.cache/ie421-v5/`. Use `--cache` to choose another directory. No Vivado installation or FPGA is needed.

| Module | Role |
|---|---|
| [ie421_v5.py](analysis/ie421_v5.py) | Verify both capture archives and calculate timing and storage by algorithm |
| [validate.py](analysis/validate.py) and [v5_model.py](analysis/v5_model.py) | Compare generated IDs, replay the grouped cache and check streaming logits |
| [cycles.py](analysis/cycles.py) and [resources.py](analysis/resources.py) | Read stage counters and Vitis resource records |
| [quality.py](analysis/quality.py) | Score stories and aggregate KV errors and paired uncertainty intervals |
| [compare.py](analysis/compare.py) | Reconstruct the storage layout and assemble the nine-row comparison |
| [retrieval.py](analysis/retrieval.py) and [extend_cases.py](analysis/extend_cases.py) | Regenerate baseline retrieval trials and long prompt references |
| [plots.py](plots.py) | Draw the four report figures from the CSVs |

## 4. Optional hardware repeat

The original seven prompts came from the [V5 board runner](https://github.com/BatRays/KV_Cache_Compressor/blob/57784df355aa315640956c2eb337609b815d1916/fpga_simplestories_kv/python/benchmark_u55c_v5.py). A separate extension and recovery run produced the three longer captures. The [combined runner](board/benchmark_v5_all.py) was assembled afterwards. It passed offline checks against the saved calls. It has not been tested as a combined run on the physical board.

For a new run during an allocated hft01 slot, the original host program and model must be under `~/ie421-v3-100mhz/`, and the verified image must be at `~/ss_llm_grouped_v5_100mhz.xclbin`. The directory name predates V5. The runner checks the three hashes, the device address, and the idle state of the grouped kernel. A recompiled host may have a different hash. Use the original executable to reproduce this deployment.

Copy only the combined runner to your home directory on that server. Inspect the embedded plans without using the device.

```bash
python3 "$HOME/benchmark_v5_all.py"
```

To measure all ten workloads on the original deployment, run the following on hft01.

```bash
source /opt/xilinx/xrt/setup.sh
python3 "$HOME/benchmark_v5_all.py" --run
```

The runner writes to a new `v5-full-*` directory. After 90 seconds with no new complete record, it captures diagnostics and stops its host attempt. To inspect an interrupted run, pass `--previous` and the full directory path without `--run`. Add `--run` to resume. It accepts only complete, validated 48-row batches with a 100 MHz record from this runner. Keep any new capture separate from the two archived inputs.
