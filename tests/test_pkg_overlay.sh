#!/usr/bin/env bash
# Integration test for _geak_pkg_overlay.sh
# Run inside docker: docker exec agent_yue_7 bash /data/yueliu14/geak_0525/tests/test_pkg_overlay.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OVERLAY_SCRIPT="${SCRIPT_DIR}/../src/minisweagent/run/preprocess/scripts/_geak_pkg_overlay.sh"

echo "=== Test: _geak_pkg_overlay.sh ==="

# --- Setup: create fake "installed package" and two worktree slots ---
TMPDIR=$(mktemp -d)
trap "rm -rf $TMPDIR" EXIT

# Fake installed package: /tmp/xxx/fakepkg/
FAKE_PKG="${TMPDIR}/installed/fakepkg"
mkdir -p "${FAKE_PKG}/ops/hip" "${FAKE_PKG}/jit/build"
echo 'PKG_VERSION = "1.0.0"' > "${FAKE_PKG}/__init__.py"
echo 'from . import hip' > "${FAKE_PKG}/ops/__init__.py"
echo '' > "${FAKE_PKG}/ops/hip/__init__.py"
echo 'def original_kernel(): return "ORIGINAL"' > "${FAKE_PKG}/ops/hip/custom_reduce.py"
echo 'JIT_ARTIFACT = True' > "${FAKE_PKG}/jit/build/module.so"
echo 'JIT_SO = True' > "${FAKE_PKG}/jit/module.so"

# Worktree slot 0
SLOT0="${TMPDIR}/worktrees/slot_0"
mkdir -p "${SLOT0}"
echo 'def modified_kernel(): return "MODIFIED_BY_AGENT_0"' > "${SLOT0}/custom_reduce.py"

# Worktree slot 1
SLOT1="${TMPDIR}/worktrees/slot_1"
mkdir -p "${SLOT1}"
echo 'def modified_kernel(): return "MODIFIED_BY_AGENT_1"' > "${SLOT1}/custom_reduce.py"

source "$OVERLAY_SCRIPT"

# --- Test 1: Create overlay for slot_0 ---
echo ""
echo "[Test 1] Create overlay for slot_0"
export GEAK_WORK_DIR="$SLOT0"
_geak_overlay_pkg "fakepkg" "$FAKE_PKG" "ops/hip/custom_reduce.py"

# Check: overlay directory exists
[ -d "${SLOT0}/_geak_overlay/fakepkg" ] || { echo "FAIL: overlay dir not created"; exit 1; }
echo "  overlay dir: OK"

# Check: __init__.py is a real file (hardened), not symlink
[ ! -L "${SLOT0}/_geak_overlay/fakepkg/__init__.py" ] || { echo "FAIL: top __init__.py should be hardened"; exit 1; }
echo "  __init__.py hardened: OK"

# Check: __init__.py content preserved
grep -q 'PKG_VERSION' "${SLOT0}/_geak_overlay/fakepkg/__init__.py" || { echo "FAIL: __init__.py content lost"; exit 1; }
echo "  __init__.py content: OK"

# Check: replaced file is a real file (not symlink) with modified content
[ ! -L "${SLOT0}/_geak_overlay/fakepkg/ops/hip/custom_reduce.py" ] || { echo "FAIL: replaced file should be real"; exit 1; }
grep -q 'MODIFIED_BY_AGENT_0' "${SLOT0}/_geak_overlay/fakepkg/ops/hip/custom_reduce.py" || { echo "FAIL: replaced file has wrong content"; exit 1; }
echo "  replaced file: OK"

# Check: JIT directories removed from overlay
[ ! -e "${SLOT0}/_geak_overlay/fakepkg/jit/build" ] || { echo "FAIL: jit/build should be removed"; exit 1; }
echo "  JIT dirs removed: OK"

# Check: original package untouched
grep -q 'original_kernel' "${FAKE_PKG}/ops/hip/custom_reduce.py" || { echo "FAIL: original package was modified!"; exit 1; }
echo "  original untouched: OK"

# --- Test 2: Create overlay for slot_1 (parallel isolation) ---
echo ""
echo "[Test 2] Create overlay for slot_1 (parallel isolation)"
export GEAK_WORK_DIR="$SLOT1"
_geak_overlay_pkg "fakepkg" "$FAKE_PKG" "ops/hip/custom_reduce.py"

# Check: slot_1 has its own version
grep -q 'MODIFIED_BY_AGENT_1' "${SLOT1}/_geak_overlay/fakepkg/ops/hip/custom_reduce.py" || { echo "FAIL: slot_1 has wrong content"; exit 1; }
echo "  slot_1 content: OK"

# Check: slot_0 still has its version (not overwritten)
grep -q 'MODIFIED_BY_AGENT_0' "${SLOT0}/_geak_overlay/fakepkg/ops/hip/custom_reduce.py" || { echo "FAIL: slot_0 was overwritten by slot_1!"; exit 1; }
echo "  slot_0 unchanged: OK"

# Check: original still untouched
grep -q 'original_kernel' "${FAKE_PKG}/ops/hip/custom_reduce.py" || { echo "FAIL: original package was modified!"; exit 1; }
echo "  original untouched: OK"

# --- Test 3: JIT cache isolation ---
echo ""
echo "[Test 3] JIT cache isolation"
export GEAK_WORK_DIR="$SLOT0"
_geak_isolate_jit_cache

[ -d "${SLOT0}/.geak_jit_cache" ] || { echo "FAIL: JIT cache dir not created"; exit 1; }
[ -d "${SLOT0}/.geak_torch_ext" ] || { echo "FAIL: torch ext dir not created"; exit 1; }
[ -d "${SLOT0}/.geak_triton_cache" ] || { echo "FAIL: triton cache dir not created"; exit 1; }
[ "$AITER_JIT_DIR" = "${SLOT0}/.geak_jit_cache" ] || { echo "FAIL: AITER_JIT_DIR not set"; exit 1; }
echo "  JIT cache dirs: OK"
echo "  env vars: OK"

# --- Test 4: Idempotent re-run ---
echo ""
echo "[Test 4] Idempotent re-run"
export GEAK_WORK_DIR="$SLOT0"
_geak_overlay_pkg "fakepkg" "$FAKE_PKG" "ops/hip/custom_reduce.py"
grep -q 'MODIFIED_BY_AGENT_0' "${SLOT0}/_geak_overlay/fakepkg/ops/hip/custom_reduce.py" || { echo "FAIL: idempotent re-run failed"; exit 1; }
echo "  idempotent: OK"

# --- Test 5: Python import resolution ---
echo ""
echo "[Test 5] Python import resolution"
export GEAK_WORK_DIR="$SLOT0"
export PYTHONPATH="${SLOT0}/_geak_overlay:${PYTHONPATH:-}"
RESULT=$(python3 -c "
import sys
sys.path.insert(0, '${SLOT0}/_geak_overlay')
from fakepkg.ops.hip.custom_reduce import modified_kernel
print(modified_kernel())
")
[ "$RESULT" = "MODIFIED_BY_AGENT_0" ] || { echo "FAIL: Python imported wrong version: $RESULT"; exit 1; }
echo "  Python import: OK"

echo ""
echo "=== ALL TESTS PASSED ==="
