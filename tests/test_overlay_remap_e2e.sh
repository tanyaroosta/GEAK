#!/bin/bash
# End-to-end test for overlay map writing + patch remapping
# Tests the full flow:
#   1. Create fake installed package
#   2. Create overlay with _geak_overlay_pkg
#   3. Verify import isolation
#   4. Capture a real git diff (worktree-relative paths)
#   5. Remap paths using overlay map
#   6. Apply remapped patch to the original package source repo
set -e
TMPDIR=$(mktemp -d)
trap "rm -rf $TMPDIR" EXIT

GEAK_ROOT="/data/yueliu14/geak_0525"

echo "=== Test: Overlay map writing + patch remapping ==="

# 1. Create a fake "installed" aiter package
mkdir -p "${TMPDIR}/site-packages/aiter/ops/hip"
echo '"""aiter package"""' > "${TMPDIR}/site-packages/aiter/__init__.py"
echo "" > "${TMPDIR}/site-packages/aiter/ops/__init__.py"
echo "" > "${TMPDIR}/site-packages/aiter/ops/hip/__init__.py"
cat > "${TMPDIR}/site-packages/aiter/ops/hip/custom_all_reduce.py" << 'PYEOF'
def all_reduce(tensor, op="sum"):
    """Original all_reduce implementation"""
    return tensor  # placeholder
PYEOF

echo "[OK] Created fake aiter package"

# 2. Create a fake worktree with an optimized version of the kernel
WORK_DIR="${TMPDIR}/worktree_slot_0"
mkdir -p "$WORK_DIR"
cat > "${WORK_DIR}/custom_all_reduce.py" << 'PYEOF'
def all_reduce(tensor, op="sum"):
    """Optimized all_reduce implementation with fused kernel"""
    return _hip_fused_all_reduce(tensor, op)

def _hip_fused_all_reduce(tensor, op):
    """Fused HIP kernel for all_reduce"""
    return tensor
PYEOF

echo "[OK] Created optimized kernel"

# 3. Run _geak_overlay_pkg to create overlay + write map
export GEAK_WORK_DIR="$WORK_DIR"
PKG_SRC="${TMPDIR}/site-packages/aiter"
source "${GEAK_ROOT}/src/minisweagent/run/preprocess/scripts/_geak_pkg_overlay.sh"
_geak_overlay_pkg "aiter" "$PKG_SRC" "ops/hip/custom_all_reduce.py"

echo "[OK] Created overlay"

# 4. Verify overlay map was written correctly
if [ ! -f "${WORK_DIR}/_geak_overlay_map.json" ]; then
    echo "[FAIL] Overlay map not written!"
    exit 1
fi
echo "[OK] Overlay map exists:"
cat "${WORK_DIR}/_geak_overlay_map.json"
echo ""

# 5. Verify overlay file is real copy (not symlink)
OVERLAY_FILE="${WORK_DIR}/_geak_overlay/aiter/ops/hip/custom_all_reduce.py"
if [ -f "$OVERLAY_FILE" ] && [ ! -L "$OVERLAY_FILE" ]; then
    echo "[OK] Overlay file is a real copy"
else
    echo "[FAIL] Overlay file missing or is symlink"
    exit 1
fi

# 6. Verify Python import picks up overlay version
PYTHONPATH="${WORK_DIR}/_geak_overlay:${WORK_DIR}" \
python3 -c "
import aiter.ops.hip.custom_all_reduce as m
assert '_geak_overlay' in m.__file__, 'Wrong import: ' + m.__file__
assert '_hip_fused_all_reduce' in dir(m), 'Missing optimized function'
print('[OK] Import isolation verified')
"

# 7. Create a REAL git diff with valid SHA hashes
#    Simulate how GEAK captures patches: git init a temp repo with the
#    original kernel, modify it, capture the diff (worktree-relative paths).
DIFF_REPO="${TMPDIR}/diff_repo"
mkdir -p "$DIFF_REPO"
cp "${TMPDIR}/site-packages/aiter/ops/hip/custom_all_reduce.py" "$DIFF_REPO/"
cd "$DIFF_REPO"
git init -q
git add -A
git commit -q -m "original"

# Apply the optimized version
cp "${WORK_DIR}/custom_all_reduce.py" "$DIFF_REPO/"
PATCH="${WORK_DIR}/best.diff"
git diff > "$PATCH"

echo "[OK] Generated real git diff:"
cat "$PATCH"
echo ""

# 8. Test patch remapping with Python
python3 << PYTEST_EOF
import sys, os
sys.path.insert(0, "${GEAK_ROOT}/src")
from minisweagent.run.utils.generated_artifacts import load_overlay_map, remap_overlay_patch
from pathlib import Path

work_dir = "${WORK_DIR}"
patch_path = work_dir + "/best.diff"
tmpdir = "${TMPDIR}"

# Load overlay map
file_map = load_overlay_map(work_dir)
assert file_map is not None, "Failed to load overlay map"
print("[OK] Loaded overlay map:", file_map)

# Read and remap patch
patch_text = Path(patch_path).read_text()
remapped = remap_overlay_patch(patch_text, file_map)

# Verify headers remapped
for line in remapped.splitlines():
    if line.startswith("diff --git"):
        assert "aiter/ops/hip/custom_all_reduce.py" in line, "Header not remapped: " + line
    elif line.startswith("--- a/"):
        assert "aiter/ops/hip/custom_all_reduce.py" in line, "--- not remapped: " + line
    elif line.startswith("+++ b/"):
        assert "aiter/ops/hip/custom_all_reduce.py" in line, "+++ not remapped: " + line

print("[OK] All patch paths correctly remapped")
print("")
print("=== Remapped patch ===")
print(remapped)

# Write remapped patch for git apply test
Path(tmpdir + "/remapped.diff").write_text(remapped)
PYTEST_EOF

# 9. Apply remapped patch to original aiter source repo
echo ""
echo "=== Apply remapped patch to original repo ==="
AITER_REPO="${TMPDIR}/aiter_repo"
mkdir -p "${AITER_REPO}/aiter/ops/hip"
cp "${TMPDIR}/site-packages/aiter/__init__.py" "${AITER_REPO}/aiter/"
cp "${TMPDIR}/site-packages/aiter/ops/__init__.py" "${AITER_REPO}/aiter/ops/"
cp "${TMPDIR}/site-packages/aiter/ops/hip/__init__.py" "${AITER_REPO}/aiter/ops/hip/"
cp "${TMPDIR}/site-packages/aiter/ops/hip/custom_all_reduce.py" "${AITER_REPO}/aiter/ops/hip/"

cd "$AITER_REPO"
git init -q
git add -A
git commit -q -m "init"

git apply "${TMPDIR}/remapped.diff"
echo "[OK] Remapped patch applied successfully to aiter repo"

# Verify content changed
grep -q "_hip_fused_all_reduce" "${AITER_REPO}/aiter/ops/hip/custom_all_reduce.py"
echo "[OK] Verified: optimized code present in original repo path"

echo ""
echo "=== ALL TESTS PASSED ==="
