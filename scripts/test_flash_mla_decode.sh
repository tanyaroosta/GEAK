#!/usr/bin/env bash
# Test script for running GEAK homogeneous agent on FlashMLA decode kernel.
# Uses a separate clone at /data/yueliu14/FlashMLA_decode/ to avoid conflicts
# with the prefill kernel work.
#
# Usage:
#   ./scripts/test_flash_mla_decode.sh <HIP_VISIBLE_DEVICES> [extra args...]
#
# Examples:
#   ./scripts/test_flash_mla_decode.sh 0              # single GPU
#   ./scripts/test_flash_mla_decode.sh 0,1            # two GPUs
#   ./scripts/test_flash_mla_decode.sh 2,3,4,5        # four GPUs
#   ./scripts/test_flash_mla_decode.sh 0 -t "focus on fused gather+dequant+attention"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <HIP_VISIBLE_DEVICES> [extra args for run_homo.py]"
    echo "  e.g. $0 0"
    echo "  e.g. $0 0,1,2,3"
    echo "  e.g. $0 0 -t 'focus on split-K and FP8 dequantization'"
    exit 1
fi

HIP_DEVICES="$1"
shift

REPO_PATH="/data/yueliu14/FlashMLA_decode"
KERNEL_PATH="/data/yueliu14/FlashMLA_decode/tests/triton_mla_kernels_decode_optimized.py"

echo "============================================"
echo " GEAK HomoAgent - FlashMLA Decode Kernel"
echo "============================================"
echo "  HIP_VISIBLE_DEVICES : ${HIP_DEVICES}"
echo "  Repo                : ${REPO_PATH}"
echo "  Kernel              : ${KERNEL_PATH}"
echo "============================================"
echo ""

export HIP_VISIBLE_DEVICES="${HIP_DEVICES}"

exec python3 "${SCRIPT_DIR}/run_homo.py" \
    --repo "${REPO_PATH}" \
    --kernel-url "${KERNEL_PATH}" \
    --gpu-ids "${HIP_DEVICES}" \
    --test-command "cd ${REPO_PATH}/tests && python3 test_flash_mla_sparse_decoding_triton_v1.py" \
    -t "you must use flash_mla_optimization skill to help you optimize the kernel" \
    "$@"
