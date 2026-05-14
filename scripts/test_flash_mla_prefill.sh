#!/usr/bin/env bash
# Test script for running GEAK homogeneous agent on FlashMLA prefill kernel.
#
# Usage:
#   ./scripts/test_flash_mla.sh <HIP_VISIBLE_DEVICES> [extra args...]
#
# Examples:
#   ./scripts/test_flash_mla.sh 0              # single GPU
#   ./scripts/test_flash_mla.sh 0,1            # two GPUs
#   ./scripts/test_flash_mla.sh 2,3,4,5        # four GPUs
#   ./scripts/test_flash_mla.sh 0 -t "focus on autotuning"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <HIP_VISIBLE_DEVICES> [extra args for run_homo.py]"
    echo "  e.g. $0 0"
    echo "  e.g. $0 0,1,2,3"
    echo "  e.g. $0 0 -t 'focus on autotuning and BF16'"
    exit 1
fi

HIP_DEVICES="$1"
shift

REPO_PATH="/data/yueliu14/FlashMLA"
KERNEL_PATH="/data/yueliu14/FlashMLA/tests/triton_mla_kernels_optimized.py"

echo "============================================"
echo " GEAK HomoAgent - FlashMLA Prefill Kernel"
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
    --test-command "cd ${REPO_PATH}/tests && python3 test_flash_mla_sparse_prefill_triton_v1.py" \
    -t "you must use flash_mla_optimization skill and optimize-prefill.md to help you optimize the kernel, target is speedup achieving at least 6.85x(head_dim=64, topk=512)
and 4.75x(head_dim=128,topk=1024)" \
    "$@"
