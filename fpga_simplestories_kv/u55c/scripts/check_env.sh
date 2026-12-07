#!/usr/bin/env bash
# Report which AMD/Xilinx tools and U55C platforms are available. Never installs anything.
# Exit 0 if everything needed for a hardware build is present, 1 otherwise.
set -u
ok=1
for t in vivado v++ platforminfo xbutil g++; do
  if command -v "$t" >/dev/null 2>&1; then echo "found   $t: $(command -v "$t")"; else echo "MISSING $t"; ok=0; fi
done
if [ -z "${XILINX_XRT:-}" ]; then echo "MISSING XILINX_XRT (source /opt/xilinx/xrt/setup.sh)"; ok=0; else echo "found   XILINX_XRT=$XILINX_XRT"; fi
echo "--- U55C platforms (searched in \$PLATFORM_REPO_PATHS and /opt/xilinx/platforms) ---"
plats=$(find ${PLATFORM_REPO_PATHS//:/ } /opt/xilinx/platforms -maxdepth 2 -name '*u55c*.xpfm' 2>/dev/null)
if [ -z "$plats" ]; then echo "MISSING: no *u55c*.xpfm found"; ok=0; else echo "$plats"; fi
if command -v xbutil >/dev/null 2>&1; then echo "--- devices ---"; xbutil examine 2>&1 | sed -n '/Devices present/,/^$/p'; fi
exit $((1 - ok))
