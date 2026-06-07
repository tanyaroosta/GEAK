# Repo root containing the kernel file
export GEAK_PROFILE_TIMEOUT=1200

REPO=avo_data_examples/silu/

geak-avo --repo "$REPO" \
  --task "Optimize the silu kernel. Metric: latency (lower is better)." \
  --test-command "python3 scripts/task_runner.py correctness && python3 scripts/task_runner.py performance" \
  --mode full \
  --gpu-ids 2 \
  --no-rag \
  --no-profiling
