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

KERNELS=(
    rmsnorm.py
    qk_norm.py
    rope_apply.py
    swiglu_mlp.py
    qkv_projection.py
    gqa_attention.py
    qwen3_decoder_block.py
)

dep=""
for k in "${KERNELS[@]}"; do
    name="${k%.py}"
    args=(--parsable -J "q3-${name}"
          --export=ALL,KERNEL=${k},GEAK_LABEL=${LABEL},GEAK_MODEL_NAME=${MODEL},REPEATS=${REPEATS})
    if [ -n "$dep" ]; then
        args+=(--dependency=afterany:${dep})
    fi
    jid=$(sbatch "${args[@]}" "$SBATCH_FILE")
    echo "submitted ${name}: job ${jid} (after=${dep:-none})"
    dep="$jid"
done
echo "lane tail job: ${dep}"
