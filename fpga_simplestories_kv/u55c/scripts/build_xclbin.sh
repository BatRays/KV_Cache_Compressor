#!/usr/bin/env bash
# Link a kernel into an xclbin with v++.
# Usage: u55c/scripts/build_xclbin.sh ss_llm_bram|ss_llm_hbm|ss_llm_grouped [hw|hw_emu] [--kernel_frequency MHz]
set -euo pipefail
cd "$(dirname "$0")/../.."
k=${1:?kernel name}; target=${2:-hw}; shift $(( $# >= 2 ? 2 : 1 ))
plat=$(bash u55c/scripts/find_platform.sh)
cfg=u55c/configs/link_${k#ss_llm_}.cfg
[ -f "build/u55c/$k.xo" ] || bash u55c/scripts/build_xo.sh "$k"
# A partial v++ link may exit successfully with no device binary.
out="build/u55c/${k}_$target.xclbin"
before=$(stat -c '%i %s %y' "$out" 2>/dev/null || true)
v++ -l -t "$target" --platform "$plat" --config u55c/configs/vpp_common.cfg --config "$cfg" \
    --save-temps --temp_dir "build/u55c/_x_${k}_$target" --report_dir "build/u55c/reports_${k}_$target" \
    -o "$out" "build/u55c/$k.xo" "$@"
for option in "$@"; do
  case "$option" in
    --to_step|--to_step=*) echo "Partial link stopped at the requested step."; exit 0 ;;
  esac
done
if [[ ! -s "$out" || "$(stat -c '%i %s %y' "$out")" == "$before" ]]; then
  echo "Link ended without a new, nonempty $out" >&2
  exit 1
fi
echo "built $out"
echo "timing/utilization reports: build/u55c/reports_${k}_$target and build/u55c/_x_${k}_$target/link/imp"
