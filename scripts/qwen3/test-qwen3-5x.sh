#!/usr/bin/env bash
set -euo pipefail

# Qwen3 building-block validation: translate ONE kernel REPEATS times (default 5)
# sequentially in a single job, on one reserved GPU, to measure translate-well
# stability (success rate, compute-fallback consistency, speedup median + CV).
#
# Required env:
#   KERNEL   - kernel filename under qwen3_llm_kernels/ (e.g. rmsnorm.py)
# Optional env:
#   REPEATS          - number of repeated translations (default 5)
#   GEAK_MODEL_NAME  - translation agent LLM (default claude-opus-4.8)
#   GEAK_LABEL       - label for logs (default qwen3-validation)

KERNEL="${KERNEL:?set KERNEL (filename under qwen3_llm_kernels/, e.g. rmsnorm.py)}"
REPEATS="${REPEATS:-5}"
MODEL="${GEAK_MODEL_NAME:-claude-opus-4.8}"
LABEL="${GEAK_LABEL:-qwen3-validation}"
GEAK_DIR="/data/GEAK"
OUTBASE="/data/output"

KNAME="$(basename "$KERNEL" .py)"

git config --global --add safe.directory '*'

if [ -z "${AMD_LLM_API_KEY:-}" ]; then
    if [ -f /data/.env ]; then
        source /data/.env
    else
        echo "ERROR: AMD_LLM_API_KEY not set and /data/.env not found"
        exit 1
    fi
fi

# Bound each LLM request so a hung call cannot stall the whole lane.
export GEAK_LLM_REQUEST_TIMEOUT="${GEAK_LLM_REQUEST_TIMEOUT:-600}"
# Keep agent settings aligned with the established comparison harness; override
# via --export if a different review/retry policy is desired.
export GEAK_SELF_REVIEW="${GEAK_SELF_REVIEW:-0}"
export GEAK_REVIEW_TRIGGERS_RETRY="${GEAK_REVIEW_TRIGGERS_RETRY:-0}"

echo "=============================================="
echo "  Qwen3 5x validation | kernel=${KNAME} repeats=${REPEATS}"
echo "  Translation model: ${MODEL}"
echo "  Platform: c42 | FlyDSL v0.2.0 | request_timeout=${GEAK_LLM_REQUEST_TIMEOUT}s"
echo "=============================================="

python -c "import flydsl.compiler as flyc; import flydsl.expr as fx; print('FlyDSL OK')" || {
    echo "ERROR: FlyDSL not available"; exit 1
}

cp -r "$GEAK_DIR" /tmp/geak-install
cd /tmp/geak-install
echo "GEAK HEAD: $(git log --oneline -1 2>/dev/null || echo unknown)"
pip install . --quiet 2>&1 | tail -3

TRANSLATE="python3 /data/geak-translate"
if [ ! -f /data/geak-translate ]; then
    echo "ERROR: external geak-translate shim not mounted at /data/geak-translate"; exit 1
fi

KERNEL_PATH="/tmp/geak-install/qwen3_llm_kernels/${KERNEL}"
if [ ! -f "$KERNEL_PATH" ]; then
    echo "ERROR: kernel not found at $KERNEL_PATH"; exit 1
fi

# Fail-fast: import the kernel and run the PyTorch reference forward once on GPU
# so a malformed kernel or broken pipeline dies in seconds (not after spinning
# up the full translation agent).
echo "--- fail-fast PyTorch forward check ---"
python3 - "$KERNEL_PATH" <<'PYEOF' || { echo "PIPELINE-ERROR: reference forward failed"; exit 1; }
import importlib.util, sys, torch
spec = importlib.util.spec_from_file_location("kref", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = m.Model(*m.get_init_inputs()).to(dev).eval()
inputs = [x.to(dev) if torch.is_tensor(x) else x for x in m.get_inputs()]
fdt = next((x.dtype for x in inputs if torch.is_tensor(x) and x.is_floating_point()), None)
if fdt is not None:
    model = model.to(fdt)
with torch.no_grad():
    out = model(*inputs)
print(f"forward OK on {dev}: out shape={tuple(out.shape)} dtype={out.dtype}")
PYEOF

mkdir -p "$OUTBASE/${KNAME}"
SUMMARY="$OUTBASE/${KNAME}/summary.csv"
echo "rep,success,speedup,rounds,fallbacks,elapsed_s" > "$SUMMARY"

for rep in $(seq 1 "$REPEATS"); do
    outdir="$OUTBASE/${KNAME}/r${rep}"
    logfile="$OUTBASE/${KNAME}/log-r${rep}.log"
    result_json="$outdir/translation_result.json"
    rm -rf "$outdir"

    echo ""
    echo "====== ${KNAME} repeat ${rep}/${REPEATS} (model=${MODEL}) ======"
    START_TS=$(date +%s)

    if $TRANSLATE \
        --kernel-url "$KERNEL_PATH" \
        -o "$outdir" \
        -m "$MODEL" \
        --repo /tmp/geak-install \
        2>&1 | tee "$logfile"; then
        status="PASS"
    else
        status="FAIL"
    fi

    END_TS=$(date +%s)
    elapsed=$((END_TS - START_TS))

    speedup="N/A"; rounds="N/A"; fallbacks="N/A"; success="N/A"
    if [ -f "$result_json" ]; then
        speedup=$(python3 -c "import json;d=json.load(open('$result_json'));print(d.get('translation_speedup','N/A'))" 2>/dev/null || echo "N/A")
        rounds=$(python3 -c "import json;d=json.load(open('$result_json'));print(d.get('translation_rounds_used','N/A'))" 2>/dev/null || echo "N/A")
        fallbacks=$(python3 -c "import json;d=json.load(open('$result_json'));print(d.get('compute_fallback_count','N/A'))" 2>/dev/null || echo "N/A")
        success=$(python3 -c "import json;d=json.load(open('$result_json'));print(d.get('translation_success','N/A'))" 2>/dev/null || echo "N/A")
    fi

    echo "${rep},${success},${speedup},${rounds},${fallbacks},${elapsed}" >> "$SUMMARY"
    echo "  => ${status}: rep=${rep} success=${success} spd=${speedup}x rnd=${rounds} fb=${fallbacks} | ${elapsed}s"
done

echo ""
echo "=========================================================================="
echo "  RESULT -- ${KNAME} over ${REPEATS} repeats (model=${MODEL})"
echo "=========================================================================="
cat "$SUMMARY"
python3 - "$SUMMARY" <<'PYEOF'
import csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1])))
def fnum(xs):
    out = []
    for x in xs:
        try: out.append(float(x))
        except (TypeError, ValueError): pass
    return out
succ = sum(1 for r in rows if str(r["success"]).lower() == "true")
spd = fnum(r["speedup"] for r in rows)
fb = fnum(r["fallbacks"] for r in rows)
n = len(rows)
print(f"\n  success_rate : {succ}/{n}")
if spd:
    med = statistics.median(spd)
    cv = (statistics.pstdev(spd) / med * 100) if med else float("nan")
    print(f"  speedup      : median={med:.3f}x  cv={cv:.1f}%  (n={len(spd)})")
if fb:
    print(f"  fallbacks    : median={statistics.median(fb):.0f}  set={sorted(set(int(x) for x in fb))}")
PYEOF
echo "=========================================================================="
