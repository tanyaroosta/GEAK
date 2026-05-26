#!/usr/bin/env bash
# GEAK Package Overlay Helper
# ============================
# Provides symlink-based package overlay for isolating modifications to
# installed Python packages (aiter, torch, etc.) inside worktrees.
#
# Each worktree/eval slot gets its own overlay directory so parallel agents
# never conflict. The original package installation is NEVER modified.
#
# Usage in COMMANDMENT ## SETUP:
#   source /path/to/_geak_pkg_overlay.sh
#   _geak_overlay_pkg "aiter" "/opt/venv/lib/python3.12/site-packages/aiter" \
#       "ops/hip/custom_all_reduce.py"
#   _geak_isolate_jit_cache
#
# Then set PYTHONPATH with overlay first:
#   export PYTHONPATH=${GEAK_WORK_DIR}/_geak_overlay:${GEAK_WORK_DIR}:${PYTHONPATH}

# _geak_overlay_pkg <pkg_name> <pkg_src_dir> [rel_files_to_replace...]
#
# Creates a symlink-based overlay of an installed Python package.
#   - Directories are real (not symlinks), files are symlinks to the original.
#   - Specified files are replaced with real copies from ${GEAK_WORK_DIR}.
#   - JIT/build/cache subdirectories are removed from the overlay to prevent
#     write-through to the original installation.
#   - __init__.py files along the replaced-file path are hardened (symlink
#     replaced with real copy) to prevent os.path.realpath() from resolving
#     back to the original package.
#
# Idempotent: safe to call multiple times (cleans up previous overlay first).
_geak_overlay_pkg() {
    local pkg_name="$1"; shift
    local pkg_src="$1"; shift
    # Remaining args: relative paths of files to replace within the package
    local overlay_root="${GEAK_WORK_DIR}/_geak_overlay"
    local overlay="${overlay_root}/${pkg_name}"

    # 1. Clean up any previous overlay (idempotent)
    rm -rf "$overlay"
    mkdir -p "$overlay_root"

    # 2. Create symlink tree: real directories, symlinked files
    #    cp -rs creates the directory structure with symlinks for all files.
    cp -rs "$pkg_src" "$overlay" 2>/dev/null || {
        # Fallback: if cp -rs fails (e.g. macOS), do manual symlink walk
        _geak_overlay_pkg_manual "$pkg_name" "$pkg_src" "$@"
        return $?
    }

    # 3. Remove JIT/build/cache directories from overlay to prevent
    #    write-through to the original package.
    local jit_pattern
    for jit_pattern in \
        "jit/build" "jit/*.so" \
        "_cache" "build" \
        "__pycache__" \
        ".cache" \
        "*.egg-info"; do
        rm -rf "${overlay}"/${jit_pattern} 2>/dev/null || true
    done

    # 4. Replace specified files: remove symlink, copy real file from worktree.
    #
    # Search order for each rel_file (e.g. "ops/hip/reduce.py"):
    #   a) ${GEAK_WORK_DIR}/ops/hip/reduce.py   -- agent edited in-place
    #   b) ${GEAK_WORK_DIR}/reduce.py            -- kernel copied to root
    #
    # This handles both cases:
    #   - Agent worktree mirrors the repo tree (file at relative path)
    #   - OpenEvolve copies the candidate kernel to the worktree root
    #
    # When two files share the same basename (e.g. ops/hip/kernel.py and
    # ops/triton/kernel.py), only (a) can disambiguate -- (b) would pick
    # the same file for both, so (a) takes priority.
    local rel_file
    for rel_file in "$@"; do
        local basename="${rel_file##*/}"
        local src=""

        # (a) Full relative path under worktree -- preferred, unambiguous
        if [ -f "${GEAK_WORK_DIR}/${rel_file}" ]; then
            src="${GEAK_WORK_DIR}/${rel_file}"
        # (b) Basename at worktree root -- fallback for simple cases
        elif [ -f "${GEAK_WORK_DIR}/${basename}" ]; then
            src="${GEAK_WORK_DIR}/${basename}"
        fi

        if [ -n "$src" ]; then
            local dst="${overlay}/${rel_file}"
            local dst_dir
            dst_dir="$(dirname "$dst")"
            mkdir -p "$dst_dir"
            rm -f "$dst"
            cp "$src" "$dst"
        fi
    done

    # 5. Write overlay map: worktree filename → package-relative path.
    #    Used by GEAK postprocessing to remap patch paths so the exported
    #    patch can be applied directly to the original package source repo.
    #
    #    Format: JSON  {"pkg_name": "aiter", "pkg_dir": "...",
    #                   "file_map": {"reduce.py": "aiter/ops/hip/reduce.py"}}
    local map_file="${GEAK_WORK_DIR}/_geak_overlay_map.json"
    # Build JSON with python for robustness (handles escaping)
    python3 -c "
import json, sys
pkg_name = sys.argv[1]
pkg_dir  = sys.argv[2]
rel_files = sys.argv[3:]
file_map = {}
for rf in rel_files:
    basename = rf.rsplit('/', 1)[-1]
    # Map both basename (OpenEvolve puts kernel at root) and relative
    # path (agent edits in-place) to the canonical package-relative path.
    file_map[basename] = pkg_name + '/' + rf
    file_map[rf] = pkg_name + '/' + rf
json.dump({'pkg_name': pkg_name, 'pkg_dir': pkg_dir, 'file_map': file_map},
          open('${map_file}', 'w'), indent=2)
" "$pkg_name" "$pkg_src" "$@"

    # 6. Harden __init__.py files along the path of each replaced file.
    #    This prevents os.path.realpath(__file__) in __init__.py from
    #    resolving back to the original package directory.
    for rel_file in "$@"; do
        _geak_harden_init_chain "${overlay}" "${rel_file}"
    done
}

# _geak_harden_init_chain <overlay_dir> <rel_file_path>
#
# For each directory level from the overlay root to the file's parent,
# replace any symlinked __init__.py with a real copy.
_geak_harden_init_chain() {
    local overlay="$1"
    local rel_file="$2"
    local rel_dir
    rel_dir="$(dirname "$rel_file")"

    # Walk from innermost directory up to overlay root
    local current="$rel_dir"
    while [ "$current" != "." ] && [ -n "$current" ]; do
        local init_py="${overlay}/${current}/__init__.py"
        if [ -L "$init_py" ]; then
            # Replace symlink with real copy
            local target
            target="$(readlink -f "$init_py")"
            rm -f "$init_py"
            cp "$target" "$init_py"
        fi
        current="$(dirname "$current")"
    done

    # Also harden the top-level __init__.py
    local top_init="${overlay}/__init__.py"
    if [ -L "$top_init" ]; then
        local target
        target="$(readlink -f "$top_init")"
        rm -f "$top_init"
        cp "$target" "$top_init"
    fi
}

# _geak_overlay_pkg_manual <pkg_name> <pkg_src_dir> [rel_files...]
#
# Fallback for systems where cp -rs is unavailable (e.g. macOS).
# Manually walks the source tree and creates symlinks.
_geak_overlay_pkg_manual() {
    local pkg_name="$1"; shift
    local pkg_src="$1"; shift
    local overlay_root="${GEAK_WORK_DIR}/_geak_overlay"
    local overlay="${overlay_root}/${pkg_name}"

    mkdir -p "$overlay"

    # Walk source directory, create dirs and symlink files
    (
        cd "$pkg_src" || exit 1
        find . -type d | while IFS= read -r d; do
            mkdir -p "${overlay}/${d}"
        done
        find . -type f | while IFS= read -r f; do
            ln -sf "${pkg_src}/${f#./}" "${overlay}/${f}"
        done
    )

    # Apply file replacements (same search order as main function)
    local rel_file
    for rel_file in "$@"; do
        local basename="${rel_file##*/}"
        local src=""
        if [ -f "${GEAK_WORK_DIR}/${rel_file}" ]; then
            src="${GEAK_WORK_DIR}/${rel_file}"
        elif [ -f "${GEAK_WORK_DIR}/${basename}" ]; then
            src="${GEAK_WORK_DIR}/${basename}"
        fi
        if [ -n "$src" ]; then
            local dst="${overlay}/${rel_file}"
            mkdir -p "$(dirname "$dst")"
            rm -f "$dst"
            cp "$src" "$dst"
        fi
    done

    for rel_file in "$@"; do
        _geak_harden_init_chain "${overlay}" "${rel_file}"
    done
}

# _geak_isolate_jit_cache
#
# Set environment variables to redirect JIT compilation caches into the
# worktree. This prevents multiple parallel slots from stomping on each
# other's JIT artifacts and avoids writing to the original package install.
_geak_isolate_jit_cache() {
    export AITER_JIT_DIR="${GEAK_WORK_DIR}/.geak_jit_cache"
    export TORCH_EXTENSIONS_DIR="${GEAK_WORK_DIR}/.geak_torch_ext"
    export TRITON_CACHE_DIR="${GEAK_WORK_DIR}/.geak_triton_cache"
    export PYTORCH_KERNEL_CACHE_PATH="${GEAK_WORK_DIR}/.geak_pt_kernel_cache"
    mkdir -p "${AITER_JIT_DIR}" "${TORCH_EXTENSIONS_DIR}" \
             "${TRITON_CACHE_DIR}" "${PYTORCH_KERNEL_CACHE_PATH}"
}
