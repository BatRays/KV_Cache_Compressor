# Alveo U55C deployment

> **V5 status.** The grouped EWS build met routed timing at 100 MHz on
> clock 0 (DATA_CLK). The [U55C tests](verification.md#v5-board-results)
> passed on hft01. To reproduce the seven workloads, see the
> [V5 benchmark](#v5-benchmark-on-hft01).

For the first EWS run of the revised RTL, **start at [EWS placement check](#ews-placement-check-for-the-revised-rtl)**.
The full build commands elsewhere in this guide proceed directly to routing.

## Kernels

| Kernel | Top module | KV cache | AXI masters |
|---|---|---|---|
| `ss_llm_bram` | `u55c/kernel/rtl/ss_llm_kernels.sv` | On-chip (512 KiB BRAM/URAM) | `m_axi_gmem` 256 b; `m_axi_kv` 128 b (idle) |
| `ss_llm_grouped` | same file | On-chip grouped and PCA formats | `m_axi_gmem` 256 b, `m_axi_kv` 128 b (idle) |
| `ss_llm_hbm` | same file | HBM through `ss_kv_mem_axi` | `m_axi_gmem` 256 b; `m_axi_kv` 128 b |
| `ss_kvbench_kernel` | `u55c/kernel/rtl/ss_kvbench_kernel.sv` | HBM (synthetic benchmark) | `m_axi_gmem` 256 b (results); `m_axi_kv` 128 b |

These kernels use `ap_ctrl_hs` over `s_axi_control`, implemented in `ss_axil_ctrl`:

* **CTRL register at 0x00:** bit 0 `ap_start`, bit 1 `ap_done` (cleared on read), bit 2
  `ap_idle`, bit 3 `ap_ready`. GIE, IER and ISR are at 0x04, 0x08 and 0x0C.
* **Arguments:** start at 0x10.
* **Descriptors:** the argument maps are in `u55c/kernel/ss_llm_*.xml` and in the header
  comments of the RTL.

### `ss_llm_*` arguments

| Offset | Argument | Meaning |
|---|---|---|
| 0x10 | `model` (ptr) | `weights/quant/model_image.bin` copied to device memory |
| 0x18 | `prompt` (ptr) | uint16 token ids |
| 0x20 | `out` (ptr) | Result buffer, ≥ 32 × (6 + ceil(n_gen/4)) bytes |
| 0x28 | `kv` (ptr) | KV buffer, ≥ 512 KiB (used by `ss_llm_hbm`) |
| 0x30 | `n_prompt` | 1..512 |
| 0x34 | `n_gen` | Number of tokens to generate (context limit 512) |
| 0x38 | `mode` | KV mode 0..6 for BRAM/HBM or 0..7 for grouped |
| 0x3C | `flags` | Bit 0: load the model image into on-chip RAM (needed on the first call; the image stays resident). Bit 1: stop at `[EOS]` |

**Kernel flow:**

1. Reset the core and the KV cache.
2. If `flags & 1`, burst-read the model image (weights, rowscale, gamma).
3. Burst-read the prompt.
4. Run prefill and decode entirely on chip.
5. Write 5 header beats (status, all cycle and traffic counters, image-load cycles and total
   kernel cycles), then the tokens as `{cycle stamp, token}`.

## Prerequisites (checked by `u55c/scripts/check_env.sh`)

* Linux with an Alveo U55C, the XRT driver, and a U55C platform installed (deployment target
  platform `.xpfm`).
* Vivado and Vitis (`vivado`, `v++`, `platforminfo` on `PATH`) of a release that supports the
  installed platform.
* `g++` with C++17 and XRT headers. Source `/opt/xilinx/xrt/setup.sh`.

**The platform is never hardcoded.** `u55c/scripts/find_platform.sh` uses `$PLATFORM` if it is
set, and otherwise the first `*u55c*.xpfm` found under `$PLATFORM_REPO_PATHS` or
`/opt/xilinx/platforms`. The FPGA part is read from the platform with `platforminfo`. No root
access or custom shell is needed.

## Build

```bash
python python/export_weights.py              # weights/quant/* incl. model_image.bin and LUT hex files
u55c/scripts/check_env.sh                    # report tools/platforms (installs nothing)
u55c/scripts/build_xo.sh all                 # package ss_llm_bram.xo / ss_llm_hbm.xo (Vivado IP packager)
u55c/scripts/build_xclbin.sh ss_llm_bram hw  # v++ link; add --kernel_frequency <MHz> to request a clock
u55c/scripts/build_xclbin.sh ss_llm_hbm hw
make -C u55c/host                            # ss_host (XRT native C++ API)
```

* **Optional OOC synthesis:** `u55c/scripts/synth_ooc.sh ss_llm_bram 300 1` runs synthesis,
  placement and routing of the kernel alone and gives resource and timing estimates without the
  shell. Reports go to `build/u55c/ooc_*`.
* **Link configuration:** `u55c/configs/link_*.cfg` maps `m_axi_gmem` to `HBM[0]` and `m_axi_kv`
  to `HBM[1]` using symbolic bank names.
* **Emulation:** `hw_emu` can be passed as the target to `build_xclbin.sh` for hardware
  emulation before a board build.

## Run

```bash
u55c/scripts/run_hw.sh ss_llm_bram           # contexts 32..512, all 7 modes, 3 repeats
u55c/scripts/run_hw.sh ss_llm_hbm 128 512
```

1. `run_hw.sh` builds the prompts with `python/u55c_prepare.py`. They are the same held-out
   prompts the simulation benchmark uses.
2. It calls `ss_host`, which writes one JSON line per run to `results/hw/*.jsonl`:
   * the kernel's own cycle counters;
   * the host wall-clock time of the `run()` call;
   * the generated tokens.
3. It then checks every token sequence against the bit-exact reference
   (`results/hw/*.check.json`).

Converting cycles to time requires the kernel clock frequency that was actually achieved. Take it
from the `v++` link report (or `xbutil examine`), not from the nominal value used in the
simulation summaries.

## Known risks (not testable here)

* **IP packaging.** `package_kernel.tcl` follows the standard RTL-kernel flow: `ipx::package_project`,
  AXI interface inference, clock association, `sdx_kernel` properties and `package_xo` with a
  kernel XML. Tool versions differ in details such as interface-inference names. Check that the
  inferred interface names match `m_axi_gmem`, `m_axi_kv` and `s_axi_control` before linking.
* **LUT initialization.** The LUT ROMs are initialized with `$readmemh` from the `.hex` files
  added to the IP (with `LUT_DIR = ""`, they are found by file name). If a tool version does not
  carry them into the `v++` synthesis run, convert the four LUTs to SystemVerilog constant
  functions.
* **Timing.** The MVU and attention now register the dot-product tree.
  Check the longest paths after placement and again after routing. Also
  check congestion near the RoPE, QKV and matrix-vector logic.
* **Memory size.** The weight RAM (1.18 MiB) plus the KV BRAM (512 KiB) should map to
  URAM/BRAM; the U55C has ample of both. Check `utilization` after synthesis.

### Gauresh cache on the U55C

The kernel `ss_llm_grouped` changes cache format between inference calls.
Its dedicated SRAM stores packed keys and values. An open group of keys stays
at full precision until the 32nd token. Exact-scale INT4 uses a sequential
divider; the power-of-two paths use shifts.

| Gauresh algorithm | Selected format | Kernel mode |
| --- | --- | --- |
| 1 | INT16 power-of-two reference | 0 |
| 2 | symmetric K4/V4, exact scale | 4 |
| 3 | asymmetric K4/V4, exact scale | 5 |
| 4 | symmetric K4/V4, power-of-two scale | 1 |
| 5 | asymmetric K8/V4, power-of-two scale | 2 |
| 6 | 24 PCA coefficients, symmetric INT16 power-of-two | 6 |
| 7 | 24 PCA coefficients, asymmetric K8/V8 power-of-two | 7 |
| 8 | saved universal policy selects the format for algorithm 5 | 2 |
| 9 | saved policy selects K4/V4 or K8/V4 based on the prompt | 3 or 2 |

Algorithms 6 and 7 retain 24 of SimpleStories' 32 channels, the same fraction
as Gauresh's default 48 of 64. Each layer and KV head has separate K and V
bases. The committed ROM `weights/quant/ss_pca24.hex` uses signed 24-bit entries
with 22 fraction bits. It was fitted using the first four prompts in
`results/baseline_report.json`. The supplied example evaluates the fifth prompt.
This small calibration supports bring-up. Exclude calibration prompts from quality
evaluation. To change the calibration, regenerate the ROM with
`python/pca_cache.py`, regenerate the board plan, and rebuild the kernel.

The cache projects values on append and keys when a 32-token group closes.
Partial key groups stay in their original 32-channel INT16 form. One serial
multiply-accumulate datapath reconstructs each sealed vector for Ray's existing
attention engine. Consequently speed measurements include reconstruction. This
implementation does not claim the speed of 24-channel query-side attention.
The local plan records both the fixed-point FPGA expectation and Gauresh's
PyTorch output for PCA; rounding can differ on other inputs.
Hardware mode numbers in the table apply to `ss_llm_grouped`. The legacy BRAM
and HBM kernels retain their own mode numbers.

From `fpga_simplestories_kv` in the EWS checkout, the following commands launch
a background hardware build using the 2024.1 module and the platform unpacked
under `~/ie421-u55c`. An explicit `PLATFORM` takes precedence. The expected
file is `build/u55c/ss_llm_grouped_hw.xclbin`.

```bash
mkdir -p build/u55c
nohup bash -l u55c/scripts/build_grouped_ews.sh > build/u55c/grouped.log 2>&1 < /dev/null &
```

### EWS placement check for the revised RTL

Use this workflow to review timing and congestion before routing. The commands
use the U55C platform already unpacked at
`~/ie421-u55c/opt/xilinx/platforms/xilinx_u55c_gen3x16_xdma_3_202210_1/`.
Keep the previous build directory for comparison. Its checkpoints contain
the old RTL, so this build needs a new kernel package and placement.

#### 1. Send the source from Windows

In VS Code PowerShell at the repository root, create a small archive from
the current files, including uncommitted edits. This contains only the FPGA
build inputs. It leaves Git and your previous builds alone.

```powershell
$src = "$HOME\Downloads\IE421-pipeline-source.tar.gz"
tar.exe -czf $src -C fpga_simplestories_kv rtl u55c weights/quant
if ($LASTEXITCODE -ne 0) { throw "Stop. The source archive could not be created." }
```

Upload this archive to your EWS Linux home folder using your usual transfer
method. Alternatively, use the [Illinois EWS file transfer instructions](https://go.illinois.edu/ews-remote-homedir-linux)
and the following PowerShell commands. Off campus, use the campus VPN's
**2 Tunnel All** option. Enter your own NetID and verify the server identity
before accepting a new host key.

```powershell
$netid = Read-Host "Illinois NetID"
scp.exe $src "${netid}@home-migration.ews.illinois.edu:/home/${netid}/"
```

#### 2. Run through placement on EWS

Paste this block into a FastX Linux terminal once. It creates a new
`pipeline-v5-100mhz` directory. If the directory exists, the block stops so it
cannot overwrite an earlier run. Windows line endings are removed from
the transferred build scripts in this new directory.

```bash
(
  set -e
  test -s "$HOME/IE421-pipeline-source.tar.gz" || { echo "Upload the source archive to Home first."; exit 1; }
  mkdir -p "$HOME/ie421-u55c"
  mkdir "$HOME/ie421-u55c/pipeline-v5-100mhz"
  cd "$HOME/ie421-u55c/pipeline-v5-100mhz"
  tar -xzf "$HOME/IE421-pipeline-source.tar.gz"
  sed -i 's/\r$//' u55c/scripts/*.sh u55c/configs/*.cfg rtl/filelist.f
  hostname -f > place-host.txt
  nohup bash -l u55c/scripts/build_grouped_ews.sh --place-only > place.log 2>&1 < /dev/null &
  echo "$!" > place.pid
)
```

#### 3. Reconnect or check progress

Use these commands in any new EWS terminal to follow the same log. Press
**Ctrl+C** to leave the log viewer. A new terminal prompt is normal after
starting a background job. A server reboot can terminate it.

```bash
cd "$HOME/ie421-u55c/pipeline-v5-100mhz" && tail -n 8 -F place.log
```

Wait for `PLACEMENT COMPLETE`. The planned stop produces a checkpoint and
four reports. It does not generate an xclbin. If placement fails, inspect the
first error in `place.log` before retrying. To view the first paths and
collect the reports for review, run the following commands.

```bash
cd "$HOME/ie421-u55c/pipeline-v5-100mhz" &&
  grep -m 3 '^Slack' build/u55c/placement/critical_paths.rpt
tar -czf "$HOME/IE421-pipeline-reports.tar.gz" -C "$HOME/ie421-u55c/pipeline-v5-100mhz/build/u55c/placement" \
  critical_paths.rpt congestion.rpt fanout.rpt utilization.rpt
```

Check whether the long weight-memory to MVU path has disappeared and whether
the crowded regions around RoPE and the MVU have shrunk. The previous worst
slack was −25.025 ns after physical optimization. This check runs immediately
after placement, so the stages differ. A severe negative slack or dense
congestion calls for design review before spending hours on routing.
Only a completed route and final timing reports can establish timing closure.

#### 4. Continue to routing after review

Keep the same directory, inputs, tool version and project. The resume
command verifies the files and reuses the Vitis project. The saved
`placed.dcp` alone cannot substitute for that project. Launch only once.

```bash
cd "$HOME/ie421-u55c/pipeline-v5-100mhz" && (
  hostname -f > route-host.txt
  nohup bash -l u55c/scripts/build_grouped_ews.sh --resume-route > route.log 2>&1 < /dev/null &
  echo "$!" > route.pid
)
tail -n 8 -F "$HOME/ie421-u55c/pipeline-v5-100mhz/route.log"
```

After the link finishes, leave the log with **Ctrl+C**. Check for the
new binary and review the final timing summary before transferring to a board.

```bash
cd "$HOME/ie421-u55c/pipeline-v5-100mhz" &&
  ls -lh build/u55c/ss_llm_grouped_hw.xclbin
find "$HOME/ie421-u55c/pipeline-v5-100mhz/build/u55c" -iname '*timing*summary*.rpt'
```

See [AMD Vitis 2024.1 sequential build steps](https://docs.amd.com/r/2024.1-English/ug1393-vitis-application-acceleration/Using-to_step-and-Launching-Vivado-Interactively).
The one-command build above remains available for a fresh full build.

### Testing the grouped kernel on the U55C

The supplied smoke plan `test_vectors/gauresh_u55c_plan.json` contains expected outputs from all nine algorithms. The following command builds a plan on a machine with the Python reference dependencies
using Ray's committed token IDs. For your benchmark corpus, also pass
`--prompt-text ORIGINAL.txt --prompt-ids IDS.txt` with matching SimpleStories IDs.

```bash
python python/gauresh_board.py prepare --plan board-plan.json --gen 32
```

Use a checkout of the same commit on the U55C host. Copy the xclbin and plan to
that host (the supplied plan is already in the checkout), source the installed XRT environment, then run the following from
`fpga_simplestories_kv`. Use a new results filename for each plan. The run
command uses Python's standard library and the XRT host executable. It checks
tokens and records the selected algorithm and route alongside hardware timings.

```bash
make -C u55c/host
python3 python/gauresh_board.py run --plan test_vectors/gauresh_u55c_plan.json --xclbin build/u55c/ss_llm_grouped_hw.xclbin --results grouped-results.jsonl
```

`kv_live_bytes` counts the packed coefficients or scalar codes, live metadata and
open raw keys at the observed context length. Modes 0–5 use 49-bit metadata;
PCA uses 48 bits per value token and 48 bits per coefficient per closed key group.
The shared kernel reserves both scalar and PCA storage regardless of mode.
Its `kv_phys_bytes` includes the fixed payload arrays, metadata, raw key buffers
and PCA tile workspace. At CTX=512 those arrays occupy 1,047,488 bytes by declaration. The separate basis ROM contains 36,864 bytes
(16 streams × 32 channels × 24 coefficients × 3 bytes). Use the implementation
report for mapped BRAM/URAM and DSP usage. The external KV bus counters do not
measure on-chip accesses. For speed, compare the kernel's prefill/decode and per-token
cycle counters at the achieved clock, and report host wall time separately.

### V5 benchmark on hft01

From `fpga_simplestories_kv`, place the grouped V5 xclbin from EWS at
`build/u55c/ss_llm_grouped_hw.xclbin` or pass its location with `--xclbin`.
Use the board while it is available to you. The runner expects the single
U55C at `0000:83:00.1` on hft01 and checks its health and idle state.

```bash
source /opt/xilinx/xrt/setup.sh
make -C u55c/host
python3 python/benchmark_u55c_v5.py --run
```

The default SHA-256 is the tested V5 image
`a796feefa5b208588db355310dd65483e8c0358b0aa6b70f5ab855f201f5f439`.
For a fresh build, record the hash on EWS with
`sha256sum build/u55c/ss_llm_grouped_hw.xclbin` and pass the resulting
64-digit hash via `--expected-sha256` on hft01.

The runner uses the standard library and `test_vectors/u55c_v5_cases.json`.
It checks 32 generated token IDs against the reference for each mode.
It also verifies the clock and excludes the first call per mode from the
medians. Each run creates a new folder and ZIP under `build/u55c`. If
the host returns no new row for 90 seconds, the runner stops the attempt
and keeps the partial output for diagnosis.

Look for `V5 BENCHMARK COMPLETE` and 56 valid groups. Use `modes.csv` for
the independent measurements and `algorithms.csv` for the nine algorithm
labels. Prefill includes the first generated token, so the decode rate
uses 31 tokens. See [the results and limits](verification.md#v5-board-results).
