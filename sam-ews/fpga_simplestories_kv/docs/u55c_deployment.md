# V5 grouped kernel on the Alveo U55C

[Run the supplied image](#testing-the-grouped-kernel-on-the-u55c) · [Build from source](#ews-placement-check-for-the-revised-rtl) · [Repeat the benchmark](#v5-benchmark-on-hft01) · [Report](../results/hft01_v5/README.md)

The [verified image](../u55c/prebuilt/ss_llm_grouped_v5_100mhz.xclbin) targets
`xilinx_u55c_gen3x16_xdma_3_202210_1` with a 100 MHz data clock. Use it
with the [host application](../u55c/host/) and [model](../weights/quant/model_image.bin)
on hft01. Rebuild on EWS if the RTL, ROMs or link settings change.

## Kernel interface

The `ss_llm_grouped` wrapper in `u55c/kernel/rtl/ss_llm_kernels.sv` uses
`ap_ctrl_hs` over `s_axi_control`. The grouped cache stays on chip.

* **CTRL register at 0x00:** bit 0 `ap_start`, bit 1 `ap_done` (cleared on read), bit 2
  `ap_idle`, bit 3 `ap_ready`. GIE, IER and ISR are at 0x04, 0x08 and 0x0C.
* **Arguments:** start at 0x10.
* **Descriptors:** the argument maps are in `u55c/kernel/ss_llm_*.xml` and in the header
  comments of the RTL.

### Grouped kernel arguments

| Offset | Argument | Meaning |
|---|---|---|
| 0x10 | `model` (ptr) | `weights/quant/model_image.bin` copied to device memory |
| 0x18 | `prompt` (ptr) | uint16 token ids |
| 0x20 | `out` (ptr) | Result buffer, ≥ 32 × (6 + ceil(n_gen/4)) bytes |
| 0x28 | `kv` (ptr) | Reserved KV argument, unused by the grouped cache |
| 0x30 | `n_prompt` | 1..512 |
| 0x34 | `n_gen` | Number of tokens to generate (context limit 512) |
| 0x38 | `mode` | Grouped mode 0 through 7 |
| 0x3C | `flags` | Bit 0: load the model image into on-chip RAM (needed on the first call; the image stays resident). Bit 1: stop at `[EOS]` |

**Kernel flow:**

1. Reset the core and the KV cache.
2. If `flags & 1`, burst-read the model image (weights, rowscale, gamma).
3. Burst-read the prompt.
4. Run prefill and decode entirely on chip.
5. Write 5 header beats (status, all cycle and traffic counters, image-load cycles and total
   kernel cycles), then the tokens as `{cycle stamp, token}`.

### Gauresh cache on the U55C

The kernel `ss_llm_grouped` changes cache format between inference calls.
Its dedicated SRAM stores packed keys and values. An open group of keys stays
at full precision until the 32nd token. Exact-scale INT4 uses a sequential
divider; the power-of-two paths use shifts.

| Gauresh algorithm | Selected format | Kernel mode |
| --- | --- | --- |
| 1 | INT16 reference | 0 |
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

## Deployment

### Testing the grouped kernel on the U55C

Use a Linux host with XRT, the U55C, a C++17 compiler and Python 3.
Run the commands from `sam-ews/fpga_simplestories_kv/` during your allotted board
time. Verify the device is ready and available before starting the test.

```bash
source /opt/xilinx/xrt/setup.sh
xrt-smi examine
xrt-smi examine --device 0000:83:00.1 --report dynamic-regions
```

On hft01, device 0 was the U55C at `0000:83:00.1`. For the original
nine-algorithm test use the supplied plan and two repeats.

```bash
(
  set -e
  image=u55c/prebuilt/ss_llm_grouped_v5_100mhz.xclbin
  echo "a796feefa5b208588db355310dd65483e8c0358b0aa6b70f5ab855f201f5f439  $image" | sha256sum -c -
  make -C u55c/host
  mkdir -p build/u55c
  run=$(mktemp -d "$PWD/build/u55c/smoke.XXXXXX")
  echo "Results in $run"
  python3 python/gauresh_board.py run --device 0 --repeat 2 \
    --plan test_vectors/gauresh_u55c_plan.json --xclbin "$image" \
    --results "$run/results.jsonl"
  wc -l "$run/results.jsonl"
)
```

Expect nine matched messages and 18 rows. See [verification](verification.md)
for the scope of each test. To generate a new plan in a separate reference
environment, run `python python/gauresh_board.py prepare --plan board-plan.json --gen 32`.
Use matching `--prompt-text` and `--prompt-ids` for a custom prompt.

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

The [ten-prompt report](../results/hft01_v5/README.md) combines the original
seven-prompt run and a three-prompt extension. The [combined runner](../results/hft01_v5/scripts/README.md#4-optional-hardware-repeat)
has separate host requirements and has been checked offline. To repeat the
original seven prompts with the verified image, run the following on hft01
with the board available.

```bash
source /opt/xilinx/xrt/setup.sh
make -C u55c/host
python3 python/benchmark_u55c_v5.py --xclbin u55c/prebuilt/ss_llm_grouped_v5_100mhz.xclbin --run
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

### EWS placement check for the revised RTL

Use a fresh build directory and the EWS `xilinx/2024.1` module. The
[build script](../u55c/scripts/build_grouped_ews.sh) expects the platform
at `~/ie421-u55c/opt/xilinx/platforms/xilinx_u55c_gen3x16_xdma_3_202210_1/xilinx_u55c_gen3x16_xdma_3_202210_1.xpfm`.
Alternatively, export `PLATFORM` with your local path to the platform file.
Placement and routing run on EWS without the physical board.

#### 1. Send the source from Windows

In VS Code PowerShell, open the `sam-ews/` folder that contains the V5 README. Create a small archive from
the current files, including uncommitted edits. This contains only the FPGA
build inputs. It leaves Git and your previous builds alone.

```powershell
if (!(Test-Path .\fpga_simplestories_kv\u55c\scripts\build_grouped_ews.sh)) { throw "Open the sam-ews folder first." }
$src = "$HOME\Downloads\IE421-pipeline-source.tar.gz"
tar.exe -czf $src -C fpga_simplestories_kv rtl u55c/configs u55c/kernel u55c/scripts weights/quant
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

Review setup slack, the longest paths and congestion before routing.
The placement report uses estimated wire delays.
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
  test -s build/u55c/ss_llm_grouped_hw.xclbin &&
  sha256sum build/u55c/ss_llm_grouped_hw.xclbin &&
  grep -m1 -A2 'WNS(ns)' build/u55c/reports_ss_llm_grouped_hw/link/imp/impl_1_hw_bb_locked_timing_summary_routed.rpt
```

See [AMD Vitis 2024.1 sequential build steps](https://docs.amd.com/r/2024.1-English/ug1393-vitis-application-acceleration/Using-to_step-and-Launching-Vivado-Interactively).
