#!/usr/bin/env bash
set -euo pipefail

# Submit the Qwen3 building-block validation as ONE dedicated sequential lane.
# Each kernel is its own job (5x repeats inside); jobs are chained with
# afterany so they run strictly one-after-another, independent of the existing
# two-lane benchmarking wave. Building blocks first, full decoder block last
# (so gqa_attention's standalone bmm is measured before the in-block case).

cd "$(dirname "$0")"
SBATCH_FILE="run-qwen3-5x.sbatch"
LABEL="${GEAK_LABEL:-qwen3-validation}"
MODEL="${GEAK_MODEL_NAME:-claude-opus-4.8}"
REPEATS="${REPEATS:-5}"
# Which host GEAK checkout to mount (lets a bf16 lane use a separate checkout).
GEAK_DIR_NAME="${GEAK_DIR_NAME:-GEAK-qwen3}"
# Optional: chain the FIRST job after an existing job id (append to lane tail).
AFTER_JOB="${AFTER_JOB:-}"
# Optional: prefix for slurm job names (keep lanes distinguishable).
JOB_PREFIX="${JOB_PREFIX:-q3}"
# Optional: alternate container image (forwarded to run-qwen3-5x.sbatch).
FLYDSL_IMAGE="${FLYDSL_IMAGE:-}"

# Default is the full 7-kernel building-block sweep. Override with a
# space-separated KERNELS env (e.g. "gqa_attention.py qwen3_decoder_block.py")
# to run a focused subset (used by the attn-only flash-attn re-test).
if [ -n "${KERNELS:-}" ]; then
    read -r -a KERNELS <<< "${KERNELS}"
else
    KERNELS=(
        rmsnorm.py
        qk_norm.py
        rope_apply.py
        swiglu_mlp.py
        qkv_projection.py
        gqa_attention.py
        qwen3_decoder_block.py
    )
fi

dep="${AFTER_JOB}"
for k in "${KERNELS[@]}"; do
    name="${k%.py}"
    args=(--parsable -J "${JOB_PREFIX}-${name}"
          --export=ALL,KERNEL=${k},GEAK_LABEL=${LABEL},GEAK_MODEL_NAME=${MODEL},REPEATS=${REPEATS},GEAK_DIR_NAME=${GEAK_DIR_NAME},FLYDSL_IMAGE=${FLYDSL_IMAGE})
    if [ -n "$dep" ]; then
        args+=(--dependency=afterany:${dep})
    fi
    jid=$(sbatch "${args[@]}" "$SBATCH_FILE")
    echo "submitted ${name}: job ${jid} (after=${dep:-none})"
    dep="$jid"
done
echo "lane tail job: ${dep}"
