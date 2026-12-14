#!/usr/bin/env bash
# Package the RTL kernels into .xo files.  Usage: u55c/scripts/build_xo.sh [ss_llm_bram|ss_llm_hbm|ss_llm_grouped|all]
set -euo pipefail
cd "$(dirname "$0")/../.."
which=${1:-all}
plat=$(bash u55c/scripts/find_platform.sh)
part=$(platforminfo -p "$plat" | awk -F': *' '/^ *(Board Part|Part):/ && !part {part=$2} END {print part}')
[ -n "$part" ] || { echo "could not read the FPGA part from $plat" >&2; exit 1; }
echo "platform: $plat  part: $part"
[ -f weights/quant/rope_lut.hex ] || { echo "run: python python/export_weights.py" >&2; exit 1; }
mkdir -p build/u55c
case "$which" in
  all) kernels=(ss_llm_bram ss_llm_hbm) ;;
  ss_llm_bram|ss_llm_hbm|ss_llm_grouped) kernels=("$which") ;;
  *) echo "unknown kernel: $which" >&2; exit 2 ;;
esac
for k in "${kernels[@]}"; do
  vivado -mode batch -nojournal -log build/u55c/package_$k.log -source u55c/kernel/package_kernel.tcl \
           -tclargs "$k" "$PWD/build/u55c/$k.xo" "$part"
done
