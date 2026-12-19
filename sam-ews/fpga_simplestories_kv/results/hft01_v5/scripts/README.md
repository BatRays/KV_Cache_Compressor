# Reproducing the V5 benchmark

[Return to the report](../README.md) · [Data guide](../data/README.md)

Run the commands below **from the folder containing the report**, `sam-ews/fpga_simplestories_kv/results/hft01_v5/`. The analysis reads the preserved captures and leaves them unchanged.

## 1. Verify the results without installing packages

Use Python 3.10 or newer. The first command verifies both ZIP hashes, run order, mode-specific outputs, clock readings and timing records. It also checks the comparison against saved story statistics, checks the eight additional source file hashes, validates all 150 name prompts and reconstructs the platform timing table. The second command walks through A5 at the maximum cache length.

```bash
python scripts/reproduce.py
python scripts/analysis/ie421_v5.py --prompt 481 --algorithm 5
```

Expect 480 board matches (400 timed), nine comparison rows, 180 numeric retrieval trials, 1,350 name predictions and 480 separate CPU/GPU calls (400 timed). For a different example, choose algorithm 1–9 and any prompt length listed in Experiment 1.

## 2. Regenerate the plots or replay the measurements locally

Use an existing Python environment with the required packages if available. Set `$python` to its Python executable and skip the setup block. For a fresh Python 3.12 environment, run this once in VS Code PowerShell. The environment and output folders stay outside the repository.

```powershell
$envDir = Join-Path $HOME "ie421-v5-report-env"
py -3.12 -m venv $envDir
$python = Join-Path $envDir "Scripts\python.exe"
& $python -m pip install -r scripts/requirements.txt
```

To redraw the plots only, run the next command.

```powershell
& $python scripts/plots.py --out "$HOME\ie421-v5-figures"
```

Only Matplotlib and NumPy are needed to draw the five figures. The local replay finds the V5 files automatically. If you pass `--repo` explicitly, use the path to `sam-ews/`, the directory containing the V5 copies of `algorithms/`, `results/` and `fpga_simplestories_kv/`.

```powershell
& $python scripts/reproduce.py --out "$HOME\ie421-v5-replay"
```

This runs the batched fixed-point reference for all captured sequences, compares 97 streaming logit vectors in every mode, reads routed resource counts and recomputes the summary tables from the saved story and retrieval records. It recomputes the name and timing summaries from the saved software calls, checks 16 derived tables and creates five PNGs. It leaves the raw captures in place. Use a new output directory for each run.

## 3. Optional full local evaluation

```powershell
& $python scripts/reproduce.py --full --workers 3 --out "$HOME\ie421-v5-full"
```

The full run also regenerates the story and numeric retrieval records and recalculates all 24 longer reference sequences. It downloads the pinned tokenizer, FP32 model and test data on first use, verifies their checksums and caches them in `~/.cache/ie421-v5/`. Use `--cache` to choose another directory. No Vivado installation or FPGA is needed. The separate experiments in section 5 use saved records for both replay commands.

| Module | Role |
|---|---|
| [ie421_v5.py](analysis/ie421_v5.py) | Verify both capture archives and calculate timing and storage by algorithm |
| [validate.py](analysis/validate.py) and [v5_model.py](analysis/v5_model.py) | Compare generated IDs, replay the grouped cache and check streaming logits |
| [cycles.py](analysis/cycles.py) and [resources.py](analysis/resources.py) | Read stage counters and Vitis resource records |
| [quality.py](analysis/quality.py) | Score stories and aggregate KV errors and paired uncertainty intervals |
| [compare.py](analysis/compare.py) | Reconstruct the storage layout and assemble the nine-row comparison |
| [retrieval.py](analysis/retrieval.py) and [extend_cases.py](analysis/extend_cases.py) | Regenerate baseline retrieval trials and long prompt references |
| [followups.py](analysis/followups.py) | Validate the five-name controls, compare full token sequences and aggregate timings |
| [plots.py](plots.py) | Draw the five report figures from the CSVs |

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

## 5. Optional software experiments

The [experiment programs](experiments/) rerun the software workloads. They do not program a board. Each command needs a fresh output directory. Keep newly measured times separate from the archived observations.

**Fixed-point CPU.** Use Linux with NumPy and a C++17 compiler available as `g++`. The [driver](experiments/fixed_bench.py) compiles [fixed_cpu.cpp](experiments/fixed_cpu.cpp) in a temporary folder, reads the existing quantized image and checks every generated ID against the corresponding board format. The archived run used GCC 14.2, one thread and `-O3 -march=native`.

```bash
python3 scripts/experiments/fixed_bench.py --out "$HOME/ie421-native-replay"
```

**Name recall.** The [name test](experiments/name_recall.py) uses NumPy, Tokenizers and Safetensors. It constructs 150 prompt variants and scores them in FP32 and eight modes. It also emits an expanded trial table for the policy selections. The repository keeps each original prediction once.

```bash
python3 scripts/experiments/name_recall.py --out "$HOME/ie421-names-replay"
```

**Floating-point comparison.** The [platform runner](experiments/platforms.py) uses NumPy, Safetensors and PyTorch. The recorded CPU and GPU runs used PyTorch 2.9.1. Use a CPU build on Linux for the single-thread comparison. For the laptop comparison use a CUDA-enabled environment with the GPU visible. The archived laptop used CUDA 12.6. Graph capture occurs before timing.

```bash
python3 scripts/experiments/platforms.py --device cpu --out "$HOME/ie421-linux-replay"
```

With the CUDA environment active in PowerShell, run both laptop devices together.

```powershell
python scripts/experiments/platforms.py --device both --graph --fp16 --out "$HOME\ie421-laptop-replay"
```

The name and floating-point programs use [inputs_v5.py](experiments/inputs_v5.py) to locate the pinned model and tokenizer in `~/.ie421-v5-model`. Set `V5_ASSETS` to reuse another folder containing `model.safetensors` and `tokenizer.json`. Missing files are copied from the project’s local weights if available or downloaded and checked against the manifest. The offline check in section 1 never fetches model files.

To compare a fresh run with the archive, start with [the data guide](../data/README.md). Check the prompt IDs and the 32 output IDs before comparing times. The graph runner records any unavailable GPU configurations in `environment.json`.
