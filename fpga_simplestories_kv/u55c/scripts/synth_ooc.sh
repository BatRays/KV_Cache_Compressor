#!/usr/bin/env bash
# Usage: u55c/scripts/synth_ooc.sh [top=ss_llm_bram] [clock_MHz=300] [impl=0]
set -euo pipefail
cd "$(dirname "$0")/../.."
top=${1:-ss_llm_bram}; mhz=${2:-300}; impl=${3:-0}
plat=$(u55c/scripts/find_platform.sh)
part=$(platforminfo -p "$plat" | awk -F': *' '/^ *Part:/{print $2; exit}')
[ -n "$part" ] || { echo "could not read the FPGA part from $plat" >&2; exit 1; }
mkdir -p build/u55c && cd build/u55c
vivado -mode batch -nojournal -log "ooc_$top.log" -source ../../u55c/scripts/synth_ooc.tcl -tclargs "$top" "$part" "$mhz" "$impl"
