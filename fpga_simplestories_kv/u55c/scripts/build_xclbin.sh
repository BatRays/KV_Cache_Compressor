#!/usr/bin/env bash
# Link a kernel into an xclbin with v++.
# Usage: u55c/scripts/build_xclbin.sh ss_llm_bram|ss_llm_hbm|ss_llm_grouped [hw|hw_emu] [--kernel_frequency MHz]
set -euo pipefail
cd "$(dirname "$0")/../.."
k=${1:?kernel name}; target=${2:-hw}; shift $(( $# >= 2 ? 2 : 1 ))
plat=$(bash u55c/scripts/find_platform.sh)
cfg=u55c/configs/link_${k#ss_llm_}.cfg
[ -f "build/u55c/$k.xo" ] || bash u55c/scripts/build_xo.sh "$k"
v++ -l -t "$target" --platform "$plat" --config u55c/configs/vpp_common.cfg --config "$cfg" \
    --save-temps --temp_dir "build/u55c/_x_${k}_$target" --report_dir "build/u55c/reports_${k}_$target" \
    -o "build/u55c/${k}_$target.xclbin" "build/u55c/$k.xo" "$@"
echo "built build/u55c/${k}_$target.xclbin"
echo "timing/utilization reports: build/u55c/reports_${k}_$target and build/u55c/_x_${k}_$target/link/imp"
