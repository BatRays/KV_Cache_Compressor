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
bash u55c/scripts/build_xo.sh ss_llm_grouped
bash u55c/scripts/build_xclbin.sh ss_llm_grouped hw
