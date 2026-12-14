#!/usr/bin/env bash
# Package the RTL kernels into .xo files.  Usage: u55c/scripts/build_xo.sh [ss_llm_bram|ss_llm_hbm|all]
set -euo pipefail
cd "$(dirname "$0")/../.."
which=${1:-all}
plat=$(u55c/scripts/find_platform.sh)
part=""
[ -n "$part" ] || part=$(platforminfo -p "$plat" | awk -F': *' '/^ *Part:/{print $2; exit}')
[ -n "$part" ] || { echo "could not read the FPGA part from $plat" >&2; exit 1; }
echo "platform: $plat  part: $part"
[ -f weights/quant/rope_lut.hex ] || { echo "run: python python/export_weights.py" >&2; exit 1; }
mkdir -p build/u55c
for k in ss_llm_bram ss_llm_hbm; do
  if [ "$which" = all ] || [ "$which" = "$k" ]; then
    vivado -mode batch -nojournal -log build/u55c/package_$k.log -source u55c/kernel/package_kernel.tcl \
           -tclargs "$k" "build/u55c/$k.xo" "$part"
  fi
done
