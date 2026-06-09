#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=14
#SBATCH --mem-per-gpu=192G
#SBATCH --time=08:00:00

# One job = one Qwen3 building-block kernel translated REPEATS times (default 5)
# sequentially on a single reserved GPU. Mounts the GEAK-qwen3 branch checkout
# (which carries the kernels under qwen3_llm_kernels/) and the 5x test script.
#
# Required env (forwarded via --export=ALL): KERNEL=<file under qwen3_llm_kernels/>

DATADIR="/home/krpeyron/geak-test"
GEAK_DIR_NAME="${GEAK_DIR_NAME:-GEAK-qwen3}"
GEAK_LABEL="${GEAK_LABEL:-qwen3-validation}"
KERNEL="${KERNEL:?set KERNEL (filename under qwen3_llm_kernels/, e.g. rmsnorm.py)}"

OUTDIR="${DATADIR}/${GEAK_LABEL}"
mkdir -p "${OUTDIR}"

MOUNTS="${DATADIR}/${GEAK_DIR_NAME}:/data/GEAK"
MOUNTS="${MOUNTS},${OUTDIR}:/data/output"
MOUNTS="${MOUNTS},${DATADIR}/${GEAK_DIR_NAME}/scripts/qwen3/test-qwen3-5x.sh:/data/test.sh"
MOUNTS="${MOUNTS},${DATADIR}/geak-translate:/data/geak-translate"
MOUNTS="${MOUNTS},/home/krpeyron/.amd_llm_env:/data/.env"

FLYDSL_IMAGE="${FLYDSL_IMAGE:-${DATADIR}/flydsl-v0.2.0-rocm7.2.4.sqsh}"

srun --container-image=${FLYDSL_IMAGE} \
     --container-writable \
     --no-container-mount-home \
     --container-mounts="${MOUNTS}" \
     --export=ALL,KERNEL=${KERNEL},GEAK_LABEL=${GEAK_LABEL} \
     bash /data/test.sh
