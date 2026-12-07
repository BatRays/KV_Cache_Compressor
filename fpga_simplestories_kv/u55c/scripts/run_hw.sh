#!/usr/bin/env bash
# Run the kernel on a U55C and check the tokens against the bit-exact reference.
# Usage: u55c/scripts/run_hw.sh ss_llm_bram|ss_llm_hbm [contexts...]   (default contexts: 32 64 128 256 512)
set -euo pipefail
cd "$(dirname "$0")/../.."
k=${1:?kernel name}; shift || true
ctxs=${*:-32 64 128 256 512}
xclbin=build/u55c/${k}_hw.xclbin
[ -f "$xclbin" ] || { echo "missing $xclbin (run u55c/scripts/build_xclbin.sh $k hw)" >&2; exit 1; }
make -C u55c/host ss_host
mkdir -p results/hw
out=results/hw/${k}_$(date +%Y%m%d_%H%M%S).jsonl
gen=8
for c in $ctxs; do
  python python/u55c_prepare.py --context "$c" --gen "$gen" --out "build/u55c/prompt_c$c.txt"
  u55c/host/ss_host --xclbin "$xclbin" --kernel "$k" --model weights/quant/model_image.bin \
      --prompt "build/u55c/prompt_c$c.txt" --n_gen "$gen" --modes 0,1,2,3,4,5,6 --repeat 3 --out "$out"
done
python python/u55c_prepare.py --check "$out"
