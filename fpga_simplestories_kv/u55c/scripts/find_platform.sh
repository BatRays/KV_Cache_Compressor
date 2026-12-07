#!/usr/bin/env bash
# Print the U55C platform to use: $PLATFORM if set, else the first *u55c*.xpfm found.
# Platform names are discovered, never hardcoded.
set -euo pipefail
if [ -n "${PLATFORM:-}" ]; then echo "$PLATFORM"; exit 0; fi
p=$(find ${PLATFORM_REPO_PATHS//:/ } /opt/xilinx/platforms -maxdepth 2 -name '*u55c*.xpfm' 2>/dev/null | sort | tail -1)
[ -n "$p" ] || { echo "no U55C platform found; set PLATFORM=/path/to/<platform>.xpfm" >&2; exit 1; }
echo "$p"
