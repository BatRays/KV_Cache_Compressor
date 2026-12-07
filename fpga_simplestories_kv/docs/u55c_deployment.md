# Alveo U55C deployment

> **Status:** the kernel RTL is simulated and checked end to end in Icarus, including the AXI4-Lite
> control, the AXI4 masters, the model-image load from device memory and the HBM KV-cache
> traffic. The steps that need AMD tools have **not been run**:
> * packaging (`package_kernel.tcl`)
> * `v++` linking
> * synthesis/implementation
> * host compilation
> * any run on a U55C
>
> This repository therefore contains **no** FPGA timing, resource or hardware performance numbers.
> Every cycle count elsewhere in the repository comes from RTL simulation.

## Kernels

| Kernel | Top module | KV cache | AXI masters |
|---|---|---|---|
| `ss_llm_bram` | `u55c/kernel/rtl/ss_llm_kernels.sv` | On-chip (512 KiB BRAM/URAM) | `m_axi_gmem` 256 b; `m_axi_kv` 128 b (idle) |
| `ss_llm_hbm` | same file | HBM through `ss_kv_mem_axi` | `m_axi_gmem` 256 b; `m_axi_kv` 128 b |
| `ss_kvbench_kernel` | `u55c/kernel/rtl/ss_kvbench_kernel.sv` | HBM (synthetic benchmark) | `m_axi_gmem` 256 b (results); `m_axi_kv` 128 b |

All three use `ap_ctrl_hs` over `s_axi_control`, implemented in `ss_axil_ctrl`:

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
| 0x38 | `mode` | KV mode 0..6 |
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
* **Timing.** The design was written for one operation per cycle with registered RAM outputs,
  but it has not been timed. Likely critical paths:
  * the `ss_mvu` requant multiply (int32 × 24-bit);
  * the `ss_dot32` tree;
  * the combinational address and limit logic of the burst generator.
  Pipeline these if implementation reports negative slack.
* **Memory size.** The weight RAM (1.18 MiB) plus the KV BRAM (512 KiB) should map to
  URAM/BRAM; the U55C has ample of both. Check `utilization` after synthesis.
