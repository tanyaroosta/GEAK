# Repo root containing the kernel file
export GEAK_PROFILE_TIMEOUT=1200

REPO=avo_data_examples/knn/

geak-avo --repo "$REPO" \
  --task "Optimize the knn kernel. Metric: latency (lower is better)." \
  --test-command "python scripts/task_runner.py compile && python scripts/task_runner.py correctness && python scripts/task_runner.py performance" \
  --mode full \
  --gpu-ids 4 \
  --no-rag 
  # --no-profiling
