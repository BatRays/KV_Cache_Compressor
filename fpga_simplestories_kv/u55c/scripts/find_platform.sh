#!/usr/bin/env bash
# Print the U55C platform to use: $PLATFORM if set, else the first *u55c*.xpfm found.
# Platform names are discovered, never hardcoded.
set -euo pipefail
if [ -n "${PLATFORM:-}" ]; then echo "$PLATFORM"; exit 0; fi
IFS=: read -ra repos <<< "${PLATFORM_REPO_PATHS:-}"
repos+=(/opt/xilinx/platforms)
p=""
for repo in "${repos[@]}"; do
  [[ -d "$repo" ]] || continue
  p=$(find -L "$repo" -maxdepth 2 -name '*u55c*.xpfm' -print -quit)
  [[ -z "$p" ]] || break
done
[ -n "$p" ] || { echo "no U55C platform found; set PLATFORM=/path/to/<platform>.xpfm" >&2; exit 1; }
echo "$p"
