#!/usr/bin/env bash
# Build libglimmer_sm80.so (sm_80 + sm_86 fatbin) inside the vLLM image.
# run.sh calls this automatically on first start and caches the output in CACHE.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/../patches}"
mkdir -p "${OUT_DIR}"
OUT="${OUT_DIR}/libglimmer_sm80.so"
nvcc -O3 --use_fast_math \
    -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 \
    --shared -Xcompiler -fPIC \
    "${SCRIPT_DIR}/glimmer_sm80.cu" -o "${OUT}.tmp"
chmod 755 "${OUT}.tmp"
mv "${OUT}.tmp" "${OUT}"
echo "Built ${OUT}"
