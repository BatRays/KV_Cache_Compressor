#!/usr/bin/env bash
# Run in a login shell on Illinois EWS. The caller can redirect the build log with nohup.
set -eo pipefail
cd "$(dirname "$0")/../.."
module load xilinx/2024.1
export XILINX_VIVADO=/software/xilinx-2024.1/Vivado/2024.1
export XILINX_VITIS=/software/xilinx-2024.1/Vitis/2024.1
board=xilinx_u55c_gen3x16_xdma_3_202210_1
export PLATFORM="${PLATFORM:-$HOME/ie421-u55c/opt/xilinx/platforms/$board/$board.xpfm}"
if [[ ! -r "$PLATFORM" ]]; then
  echo "Set PLATFORM to your extracted U55C .xpfm; could not read $PLATFORM" >&2
  exit 1
fi
# With no argument, keep the original one-command full build.
b=build/u55c
reports=$b/placement
stamp=$reports/inputs.sha256
case "${1:-full}" in
  full)
    rm -f "$stamp"
    bash u55c/scripts/build_xo.sh ss_llm_grouped
    bash u55c/scripts/build_xclbin.sh ss_llm_grouped hw --kernel_frequency 0:100 ;;
  --place-only)
    mkdir -p "$reports"
    rm -f "$stamp"
    bash u55c/scripts/build_xo.sh ss_llm_grouped
    # Detect changed inputs before a later resume, including a repackaged kernel.
    sha256sum "$b/ss_llm_grouped.xo" "$PLATFORM" rtl/filelist.f rtl/*/*.sv rtl/common/*.svh \
      u55c/kernel/rtl/*.sv* u55c/kernel/ss_llm_grouped.xml u55c/kernel/package_kernel.tcl \
      u55c/configs/{vpp_common,link_grouped}.cfg weights/quant/*.hex > "$stamp.tmp"
    bash u55c/scripts/build_xclbin.sh ss_llm_grouped hw --kernel_frequency 0:100 --report_level 2 \
      --vivado.prop "run.impl_1.STEPS.PLACE_DESIGN.TCL.POST=$PWD/u55c/scripts/report_placed.tcl" \
      --to_step vpl.impl.place_design
    for f in placed.dcp critical_paths.rpt utilization.rpt fanout.rpt congestion.rpt; do
      if [[ ! -s "$reports/$f" || ! "$reports/$f" -nt "$stamp.tmp" ]]; then
        echo "Missing or stale placement output: $reports/$f" >&2
        exit 1
      fi
    done
    mv "$stamp.tmp" "$stamp"
    echo "PLACEMENT COMPLETE. Review $reports before routing." ;;
  --resume-route)
    if [[ ! -s "$stamp" || ! -s "$reports/placed.dcp" || ! -d "$b/_x_ss_llm_grouped_hw/link/vivado/vpl/prj" ]]; then
      echo "No completed --place-only run here. Use its original directory." >&2
      exit 1
    fi
    sha256sum --check --quiet "$stamp"
    # Resume the same project without changing the .xo or redoing synthesis.
    bash u55c/scripts/build_xclbin.sh ss_llm_grouped hw --kernel_frequency 0:100 --report_level 2 \
      --from_step vpl.impl.route_design ;;
  *) echo "Usage: bash -l $0 [--place-only|--resume-route]" >&2; exit 2 ;;
esac
