# Repo root containing the kernel file
export GEAK_PROFILE_TIMEOUT=1200

REPO=customer_tasks/flashmla_tests
KENEL_PATH=customer_tasks/flashmla_tests/triton_mla_kernels_decode_optimized.py

geak-avo --repo "$REPO" \
  --task "Optimize the triton_sparse_attn_decode. Metric: latency (lower is better).  Triton kernels are in $KENEL_PATH" \
  --test-command "python3  test_flash_mla_sparse_decoding_triton_geak_correctness.py correctness && python3 test_flash_mla_sparse_decoding_triton_geak_perf.py performance" \
  --mode full \
  --gpu-ids 2 \
  --no-rag \
  --no-profiling
