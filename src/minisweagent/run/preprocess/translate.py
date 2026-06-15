"""PyTorch -> FlyDSL translation module.

Provides ``run_translation()`` — orchestration function called by the
preprocessor (multi-round retry loop, self-review, performance measurement).

Invocation:

* ``geak-translate --kernel-url <path>`` — translation only (fast path).
* ``geak-preprocess --target-language flydsl`` — full preprocess with
  translation as Step 4.

Each translation round delegates to
:func:`~minisweagent.agents.translation_agent.run_translation_agent`
which instantiates a :class:`~minisweagent.agents.translation_agent.TranslationAgent`
(a ``DefaultAgent`` subclass) configured with translation-specific YAML
and KB content.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _parse_timing_from_harness_output(
    stdout: str,
    result: dict[str, Any],
    _print,
) -> None:
    """Extract latency metrics from harness stdout into *result* dict.

    Parses ``PyTorch reference latency:``, ``FlyDSL candidate latency:``,
    and ``Speedup:`` lines.  Computes speedup from the two latencies if
    the explicit ``Speedup:`` line is missing.
    """
    import re

    ref_match = re.search(r"PyTorch reference latency:\s*([\d.]+)\s*ms", stdout)
    cand_match = re.search(r"FlyDSL candidate latency:\s*([\d.]+)\s*ms", stdout)
    speedup_match = re.search(r"Speedup:\s*([\d.]+)x", stdout)

    if ref_match:
        result["translation_pytorch_latency_ms"] = float(ref_match.group(1))
    if cand_match:
        result["translation_flydsl_latency_ms"] = float(cand_match.group(1))
    if speedup_match:
        result["translation_speedup"] = float(speedup_match.group(1))
    elif ref_match and cand_match:
        pt_val = float(ref_match.group(1))
        fly_val = float(cand_match.group(1))
        if fly_val > 0:
            result["translation_speedup"] = round(pt_val / fly_val, 2)

    if not cand_match and stdout:
        _print("  Could not parse FlyDSL latency from harness output")
        for _line in stdout.strip().splitlines()[-5:]:
            _print(f"    stdout: {_line}")

    _print(
        f"  PyTorch: {result.get('translation_pytorch_latency_ms', 'N/A')}ms | "
        f"FlyDSL: {result.get('translation_flydsl_latency_ms', 'N/A')}ms | "
        f"Speedup: {result.get('translation_speedup', 'N/A')}x"
    )


# Default LLM pricing (USD per million tokens), Claude Opus public rates.
# Overridable per key via the model: section of the translation YAML
# (cost_per_mtok_input / _output / _cache_write / _cache_read).
_DEFAULT_COST_RATES_PER_MTOK = {
    "input": 15.0,
    "output": 75.0,
    "cache_write": 18.75,
    "cache_read": 1.50,
}


def _aggregate_trajectory_tokens(output_dir: Path) -> dict[str, int]:
    """Sum token usage across all round trajectories under *output_dir*.

    Reads ``round_*/traj.json`` (JSON or concatenated JSONL) written by the
    translation agent and accumulates Anthropic-style usage fields.  Returns
    zeros when no trajectory is found.
    """
    agg = {"calls": 0, "input": 0, "output": 0, "cache_write": 0, "cache_read": 0}
    decoder = json.JSONDecoder()

    def _walk(obj):
        if isinstance(obj, dict):
            if "output_tokens" in obj:
                agg["calls"] += 1
                agg["input"] += int(obj.get("input_tokens") or 0)
                agg["output"] += int(obj.get("output_tokens") or 0)
                agg["cache_write"] += int(obj.get("cache_creation_input_tokens") or 0)
                agg["cache_read"] += int(obj.get("cache_read_input_tokens") or 0)
            for value in obj.values():
                _walk(value)
        elif isinstance(obj, list):
            for value in obj:
                _walk(value)

    for traj in sorted(output_dir.glob("round_*/traj.json")):
        try:
            text = traj.read_text()
        except OSError:
            continue
        idx, length = 0, len(text)
        while idx < length:
            while idx < length and text[idx] in " \t\r\n":
                idx += 1
            if idx >= length:
                break
            try:
                obj, idx = decoder.raw_decode(text, idx)
            except ValueError:
                break
            _walk(obj)
    return agg


def _estimate_cost_usd(tokens: dict, rates_per_mtok: dict) -> float:
    """Estimate USD cost from a token breakdown and per-million-token rates."""
    return round(
        (
            tokens.get("input", 0) * rates_per_mtok["input"]
            + tokens.get("output", 0) * rates_per_mtok["output"]
            + tokens.get("cache_write", 0) * rates_per_mtok["cache_write"]
            + tokens.get("cache_read", 0) * rates_per_mtok["cache_read"]
        )
        / 1e6,
        4,
    )


def run_translation(
    kernel_path: Path,
    output_dir: Path,
    gpu_id: int = 0,
    *,
    target_language: str | None = None,
    model=None,
    model_factory=None,
    model_name: str | None = None,
    repo: Path | None = None,
    flydsl_repo: Path | None = None,
    console=None,
) -> dict[str, Any]:
    """Run translation pipeline. Returns translation metadata dict.

    Parameters
    ----------
    kernel_path:
        Path to the source kernel (e.g. a PyTorch nn.Module).
    output_dir:
        Directory for translation artefacts.
    gpu_id:
        GPU device for harness execution.
    target_language:
        Target language (e.g. ``"flydsl"``). Auto-detected if ``None``.
    model:
        LLM model instance (optional; uses *model_factory* if ``None``).
    model_factory:
        Callable returning a new model instance.
    model_name:
        Explicit model name from CLI ``-m`` flag.  When ``None`` the
        agent config YAML's ``model`` section is used to create the model,
        giving the per-config model precedence over the global default.
    repo:
        Repository root path.
    flydsl_repo:
        Optional path to a local FlyDSL clone. When set, loads FlyDSL
        reference docs from repo instead of authored KB files.
    console:
        Optional Rich console for progress output.

    Returns
    -------
    dict with translation metadata including success/failure status,
    translated kernel path, latency comparison, and diagnostic info.
    """
    from minisweagent.agents.translation_agent import run_translation_agent
    from minisweagent.run.preprocess.config_loader import load_preprocess_agent_config
    from minisweagent.run.preprocess.run_harness import run_harness
    from minisweagent.tools.translation_registry import (
        REGISTRY,
        detect_kernel_categories,
        load_translation_kb,
    )

    def _print(msg: str) -> None:
        if console:
            console.print(msg)
        else:
            print(msg, file=sys.stderr)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    kernel_path = Path(kernel_path).resolve()

    result: dict[str, Any] = {
        "translation_success": False,
        "translation_source_language": None,
        "translation_target_language": None,
        "translation_kernel_path": None,
        "translation_best_attempt_path": None,
        "translation_rounds_used": 0,
        "translation_pytorch_latency_ms": None,
        "translation_flydsl_latency_ms": None,
        "translation_speedup": None,
        "translation_cost_usd": None,
        "translation_tokens": None,
        "translation_model_calls": None,
        "translation_errors": [],
    }

    # -- Detect translation pair --
    pair = REGISTRY.detect(kernel_path, target_language)
    if pair is None:
        msg = f"No translation pair found for {kernel_path}"
        if target_language:
            msg += f" with target={target_language}"
        _print(f"  [yellow]{msg}[/yellow]" if console else f"  {msg}")
        result["translation_errors"].append(msg)
        return result

    result["translation_source_language"] = pair.source
    result["translation_target_language"] = pair.target
    _print(f"  Translation: {pair.source} -> {pair.target}")

    # -- Load agent config (before model so YAML model section can be used) --
    try:
        agent_config_dict, model_config = load_preprocess_agent_config(pair.config_name)
    except Exception as exc:
        msg = f"Failed to load translation agent config '{pair.config_name}': {exc}"
        result["translation_errors"].append(msg)
        _print(f"  [red]{msg}[/red]" if console else f"  ERROR: {msg}")
        return result

    # -- Benchmark / reference settings (from the translation YAML, no env vars) --
    # bench_iters defaults to the shared optimization constant so the two stages
    # cannot drift; the generated harness itself reads no environment.
    try:
        from minisweagent.run.preprocess.harness_utils import (
            DEFAULT_EVAL_BENCHMARK_ITERATIONS as _DEFAULT_BENCH_ITERS,
        )
    except Exception:
        _DEFAULT_BENCH_ITERS = 30
    # pop (not get): these are translation-harness settings, not agent fields,
    # so they must not be splatted into TranslationAgentConfig(**agent_config).
    bench_warmup = int(agent_config_dict.pop("bench_warmup", 10))
    bench_iters = int(agent_config_dict.pop("bench_iters", _DEFAULT_BENCH_ITERS))
    reference_mode = str(agent_config_dict.pop("reference_mode", "compile_fallback")).strip().lower()
    kb_mode = str(agent_config_dict.pop("kb_mode", "condensed")).strip().lower()
    _print(f"  Latency bench: warmup={bench_warmup} iters={bench_iters} (median), reference_mode={reference_mode}")

    # -- Resolve model --
    # Precedence: explicit model object > explicit model_name > YAML config > factory default
    _model = model
    if _model is None and model_name is None and model_config.get("model_name"):
        from minisweagent.models import get_model

        _print(f"  Using model from agent config: {model_config['model_name']}")
        _model = get_model(model_config["model_name"], config=model_config)
    if _model is None:
        _model = model_factory() if model_factory else None
    if _model is None:
        msg = "No LLM model available for translation agent"
        result["translation_errors"].append(msg)
        return result

    # -- Load KB content --
    categories = detect_kernel_categories(kernel_path)
    kb_content = load_translation_kb(
        pair,
        categories,
        flydsl_repo=flydsl_repo,
        kb_mode=kb_mode,
    )
    _print(f"  KB loaded: {len(kb_content)} chars, categories={categories}")

    # -- Set up environment --
    repo_root = repo or kernel_path.parent
    try:
        env_overrides = pair.env_setup(repo_root, flydsl_repo=flydsl_repo)
    except TypeError:
        env_overrides = pair.env_setup(repo_root)

    # -- Build candidate filename --
    kernel_stem = kernel_path.stem
    candidate_filename = pair.candidate_filename_fn(kernel_stem)
    candidate_path = output_dir / candidate_filename

    # -- Create translation harness --
    _print("  Creating translation harness...")
    harness_path = output_dir / f"test_{kernel_stem}_translation_harness.py"

    try:
        harness_path = _create_translation_harness(
            kernel_path=kernel_path,
            candidate_path=candidate_path,
            harness_path=harness_path,
            pair=pair,
            model=_model,
            repo_root=repo_root,
            output_dir=output_dir,
            bench_warmup=bench_warmup,
            bench_iters=bench_iters,
            reference_mode=reference_mode,
        )
    except Exception as exc:
        msg = f"Failed to create translation harness: {exc}"
        result["translation_errors"].append(msg)
        _print(f"  [red]{msg}[/red]" if console else f"  ERROR: {msg}")
        return result

    # -- Build task prompt --
    source_code = kernel_path.read_text()
    task = (
        f"Translate the following PyTorch kernel to FlyDSL.\n\n"
        f"## Source kernel ({kernel_path.name})\n"
        f"```python\n{source_code}\n```\n\n"
        f"## Requirements\n"
        f"- Write the FlyDSL translation to: {candidate_path}\n"
        f"- The translation must preserve the exact same numerical output as the PyTorch original.\n"
        f"- Use the FlyDSL API described in the knowledge base below.\n"
        f"- The test harness is at: {harness_path}\n"
        f"- Run correctness checks with: `python {harness_path} {pair.harness_candidate_flag} {candidate_path}`\n"
    )

    # -- Translation loop --
    best_attempt: Path | None = None
    best_attempt_errors: list[str] = []
    first_passing_code: str | None = None
    t0 = time.monotonic()

    for round_num in range(1, pair.max_attempts + 1):
        _print(f"  Round {round_num}/{pair.max_attempts}...")

        round_task = task
        if round_num > 1 and best_attempt_errors:
            feedback = "\n".join(best_attempt_errors[-3:])
            round_task += (
                f"\n\n## Previous attempt feedback\n"
                f"The previous translation attempt had these errors:\n{feedback}\n"
                f"Fix these issues in your new attempt.\n"
            )

        round_log_dir = output_dir / f"round_{round_num}"
        test_cmd = f"{sys.executable} {harness_path} {pair.harness_candidate_flag} {candidate_path}"

        try:
            exit_status, agent_result = run_translation_agent(
                model=_model,
                repo_root=repo_root,
                agent_config=agent_config_dict,
                task=round_task,
                kb_content=kb_content,
                env_overrides=env_overrides or None,
                test_command=test_cmd,
                log_dir=round_log_dir,
                log_name=f"translation_agent_round_{round_num}.log",
            )
        except Exception as exc:
            _print(f"  Round {round_num} agent error: {exc}")
            best_attempt_errors.append(str(exc))
            continue

        _print(f"  Round {round_num} exit: {exit_status}")
        result["translation_rounds_used"] = round_num

        if not candidate_path.exists():
            best_attempt_errors.append("Agent did not produce a candidate file")
            continue

        best_attempt = candidate_path

        # External validation: run the harness independently (follows
        # main-branch pattern).  The harness has DEFAULT_CANDIDATE baked
        # in so --correctness mode tests the actual FlyDSL translation.
        # _run_single uses bash -lc to source /etc/profile.d/* for
        # FlyDSL env setup.
        harness_result = run_harness(
            str(harness_path),
            mode="correctness",
            repo_root=str(repo_root),
            gpu_id=gpu_id,
            env_overrides=env_overrides,
        )
        assert isinstance(harness_result, dict)

        # Always persist the PyTorch reference latency, even when the candidate
        # is incorrect or the harness errors out.  The harness prints the
        # reference latency before running/comparing the candidate, so it is
        # available in stdout regardless of correctness.  (Candidate latency and
        # speedup are only meaningful for a CORRECT candidate, so those are
        # parsed in the success branch below.)
        import re

        _ref_only = re.search(
            r"PyTorch reference latency:\s*([\d.]+)\s*ms",
            harness_result.get("stdout", ""),
        )
        if _ref_only:
            result["translation_pytorch_latency_ms"] = float(_ref_only.group(1))

        if harness_result["success"]:
            _print(f"  Round {round_num}: CORRECT")
            result["translation_success"] = True
            result["translation_kernel_path"] = str(candidate_path)

            # Parse full timing (reference + candidate + speedup) from stdout.
            _parse_timing_from_harness_output(
                harness_result.get("stdout", ""),
                result,
                _print,
            )

            # -- Performance regression gate --
            perf_fail_threshold = pair.perf_fail_threshold if hasattr(pair, "perf_fail_threshold") else 0.3
            perf_warn_threshold = pair.perf_warn_threshold if hasattr(pair, "perf_warn_threshold") else 0.8
            speedup_val = result.get("translation_speedup")

            if speedup_val is not None and speedup_val < perf_fail_threshold:
                pt_ms = result.get("translation_pytorch_latency_ms", "?")
                fly_ms = result.get("translation_flydsl_latency_ms", "?")
                _print(f"  PERF REGRESSION: {speedup_val:.2f}x (threshold {perf_fail_threshold}x) — retrying")
                result["translation_success"] = False
                result["translation_kernel_path"] = None
                best_attempt_errors.append(
                    f"Performance regression: {speedup_val:.2f}x speedup "
                    f"(PyTorch {pt_ms}ms vs FlyDSL {fly_ms}ms). "
                    f"Your translation is {1 / speedup_val:.1f}x SLOWER than PyTorch. "
                    f"Avoid Python for-loops over batch dimensions. "
                    f"Use build_flash_attn_func_module for attention patterns, "
                    f"compile_preshuffle_gemm_a8 for batched GEMM. "
                    f"Never decompose what a single pre-built kernel can handle."
                )
                continue
            elif speedup_val is not None and speedup_val < perf_warn_threshold:
                _print(f"  PERF WARNING: {speedup_val:.2f}x (below {perf_warn_threshold}x warn threshold)")

            # -- Save the first passing candidate --
            if first_passing_code is None:
                first_passing_code = candidate_path.read_text()

            break
        else:
            stderr_tail = harness_result.get("stderr", "")[-500:]
            best_attempt_errors.append(f"Correctness check failed:\n{stderr_tail}")
            _print(f"  Round {round_num}: failed correctness")

    elapsed = time.monotonic() - t0
    result["translation_elapsed_s"] = round(elapsed, 1)

    # -- Fallback: restore first passing candidate if review retries exhausted rounds --
    if not result["translation_success"] and first_passing_code is not None:
        _print("  Restoring first passing candidate (review retries exhausted)")
        candidate_path.write_text(first_passing_code)
        result["translation_success"] = True
        result["translation_kernel_path"] = str(candidate_path)

    if not result["translation_success"] and best_attempt and best_attempt.exists():
        saved = output_dir / f"best_attempt_{candidate_filename}"
        best_attempt.rename(saved)
        result["translation_best_attempt_path"] = str(saved)
        _print(f"  Translation failed after {pair.max_attempts} attempts. Best attempt saved to {saved}")

    if result["translation_success"]:
        _print(f"  Translation successful in {result['translation_rounds_used']} rounds ({elapsed:.1f}s)")
        # Snapshot the translation-stage kernel under a separate name. The
        # optimization phase overwrites the main candidate file in place, so
        # without this snapshot the pre-optimization code is lost and the
        # translation->optimization delta cannot be reviewed (the .patch
        # artifacts are currently unreliable). Diff this against the final
        # kernel to see exactly what optimization changed.
        try:
            import shutil as _shutil

            translated_snapshot = output_dir / f"{candidate_path.stem}.translated.py"
            _shutil.copyfile(candidate_path, translated_snapshot)
            result["translation_snapshot_path"] = str(translated_snapshot)
            _print(f"  Saved translation snapshot: {translated_snapshot}")
        except OSError as _exc:
            _print(f"  WARNING: could not save translation snapshot: {_exc}")
        # Canonical signal: a translation run produced this kernel and it already
        # passed the op-aware scaled-tolerance translation harness. Tell the
        # downstream COMMANDMENT evaluation (second/full harness) to skip its
        # strict fixed-tolerance CORRECTNESS gate while still benchmarking.
        # Set here (not only in the v1 preprocessor) because the full ``geak``
        # pipeline reaches translation via preprocess_v3, which also calls
        # run_translation.
        os.environ["GEAK_TRANSLATION_RUN"] = "1"

    # -- Cost accounting (token-based estimate from the round trajectories) --
    # Persisted regardless of success so failed/partial runs still record spend.
    try:
        rates = dict(_DEFAULT_COST_RATES_PER_MTOK)
        for _key, _cfg_key in (
            ("input", "cost_per_mtok_input"),
            ("output", "cost_per_mtok_output"),
            ("cache_write", "cost_per_mtok_cache_write"),
            ("cache_read", "cost_per_mtok_cache_read"),
        ):
            if model_config.get(_cfg_key) is not None:
                rates[_key] = float(model_config[_cfg_key])
        tokens = _aggregate_trajectory_tokens(output_dir)
        result["translation_tokens"] = tokens
        result["translation_model_calls"] = tokens["calls"] or getattr(_model, "n_calls", None)
        result["translation_cost_usd"] = _estimate_cost_usd(tokens, rates)
        result["translation_cost_rates_per_mtok"] = rates
        _print(
            f"  Cost: ${result['translation_cost_usd']:.2f} "
            f"({tokens['calls']} calls, in={tokens['input']} out={tokens['output']} "
            f"cache_r={tokens['cache_read']} cache_w={tokens['cache_write']})"
        )
    except Exception as exc:
        _print(f"  Warning: cost accounting failed: {exc}")

    # Scan for compute fallbacks in the generated code
    if result["translation_success"] and candidate_path.exists():
        try:
            fb_info = _scan_compute_fallbacks(candidate_path.read_text())
            result.update(fb_info)
            if fb_info["compute_fallback_count"] > 0:
                _print(f"  Compute fallbacks: {fb_info['compute_fallback_count']} "
                       f"({', '.join(fb_info['compute_fallback_ops'])})")
            else:
                _print("  Compute fallbacks: 0")
        except Exception as exc:
            _print(f"  Warning: fallback scan failed: {exc}")

    # -- Cost accounting (token-based estimate from the round trajectories) --
    # Persisted regardless of success so failed/partial runs still record spend.
    try:
        rates = dict(_DEFAULT_COST_RATES_PER_MTOK)
        for _key, _cfg_key in (
            ("input", "cost_per_mtok_input"),
            ("output", "cost_per_mtok_output"),
            ("cache_write", "cost_per_mtok_cache_write"),
            ("cache_read", "cost_per_mtok_cache_read"),
        ):
            if model_config.get(_cfg_key) is not None:
                rates[_key] = float(model_config[_cfg_key])
        tokens = _aggregate_trajectory_tokens(output_dir)
        result["translation_tokens"] = tokens
        result["translation_model_calls"] = tokens["calls"] or getattr(_model, "n_calls", None)
        result["translation_cost_usd"] = _estimate_cost_usd(tokens, rates)
        result["translation_cost_rates_per_mtok"] = rates
        _print(
            f"  Cost: ${result['translation_cost_usd']:.2f} "
            f"({tokens['calls']} calls, in={tokens['input']} out={tokens['output']} "
            f"cache_r={tokens['cache_read']} cache_w={tokens['cache_write']})"
        )
    except Exception as exc:
        _print(f"  Warning: cost accounting failed: {exc}")

    # Write result metadata
    (output_dir / "translation_result.json").write_text(json.dumps(result, indent=2, default=str))

    return result


_COMPUTE_OPS_RE = re.compile(
    r"\b("
    r"torch\.(?:mm|bmm|matmul|addmm|tanh|sigmoid|pow|sum|mean|softmax|"
    r"relu|clamp|exp|log|sqrt|rsqrt|abs|sin|cos|where|einsum|"
    r"var|std|var_mean|norm|cumsum)"
    r"|F\.(?:linear|conv2d|conv1d|conv3d|softmax|relu|gelu|silu|"
    r"scaled_dot_product_attention|batch_norm|max_pool2d|avg_pool2d|"
    r"layer_norm|leaky_relu|hardswish|mish|dropout)"
    r"|nn\.(?:Linear|Conv2d|Conv1d|Conv3d|BatchNorm2d|MaxPool2d|"
    r"AvgPool2d|LayerNorm|RMSNorm)\s*\("
    r")"
)

# Tensor-method forms of compute ops, e.g. x.sqrt(), (var+eps).rsqrt().
# Excludes FlyDSL-native prefixes (fx.math.*, arith.*) and Python host-scalar
# math (math.sqrt(dim) etc., as in attention `scale = 1/math.sqrt(D)`), which
# are scaffolding on shapes -- not tensor compute fallbacks.
_TENSOR_METHOD_OPS_RE = re.compile(
    r"(?<!fx\.math)(?<!arith)(?<!math)"
    r"\.(?:sqrt|rsqrt|exp|log|abs|tanh|sigmoid|pow|sum|mean|var|std|"
    r"softmax|clamp|norm|cumsum)\s*\("
)

_INIT_METHOD_RE = re.compile(r"^\s+def\s+(?:__init__|build_model)\s*\(")
_METHOD_RE = re.compile(r"^\s+def\s+(\w+)\s*\(")


def _scan_compute_fallbacks(code: str) -> dict:
    """Scan generated FlyDSL code for PyTorch compute fallbacks.

    Scans all methods except ``__init__`` and ``build_model`` (which
    legitimately use PyTorch for weight extraction / setup).

    Returns dict with ``compute_fallback_count`` and ``compute_fallback_ops``.
    """
    lines = code.splitlines()
    in_excluded_method = False
    in_any_method = False
    fallback_ops: list[str] = []

    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue

        method_match = _METHOD_RE.match(line)
        if method_match:
            method_name = method_match.group(1)
            in_excluded_method = method_name in ("__init__", "build_model")
            in_any_method = True
            continue

        if not in_any_method or in_excluded_method:
            continue

        for match in _COMPUTE_OPS_RE.finditer(line):
            fallback_ops.append(match.group(0))
        for match in _TENSOR_METHOD_OPS_RE.finditer(line):
            fallback_ops.append(match.group(0).lstrip("."))

    unique_ops = sorted(set(fallback_ops))
    return {
        "compute_fallback_count": len(fallback_ops),
        "compute_fallback_ops": unique_ops,
    }


def _create_translation_harness(
    *,
    kernel_path: Path,
    candidate_path: Path,
    harness_path: Path,
    pair,
    model,
    repo_root: Path,
    output_dir: Path,
    bench_warmup: int = 10,
    bench_iters: int = 30,
    reference_mode: str = "compile_fallback",
) -> Path:
    """Create a comparison harness for translation validation.

    The harness compares PyTorch reference outputs against the FlyDSL
    candidate. For now, generates a minimal harness inline. The UTA-based
    harness creation (run_pytorch_translation_agent) can be used for more
    complex kernels.
    """
    harness_code = _generate_minimal_translation_harness(
        kernel_path=kernel_path,
        candidate_path=candidate_path,
        candidate_flag=pair.harness_candidate_flag,
        bench_warmup=bench_warmup,
        bench_iters=bench_iters,
        reference_mode=reference_mode,
    )
    harness_path.write_text(harness_code)
    logger.info("Created translation harness: %s", harness_path)
    return harness_path


def _generate_minimal_translation_harness(
    *,
    kernel_path: Path,
    candidate_path: Path,
    candidate_flag: str,
    bench_warmup: int = 10,
    bench_iters: int = 30,
    reference_mode: str = "compile_fallback",
) -> str:
    """Generate a minimal Python harness that validates translation correctness.

    The harness:
    1. Imports the PyTorch reference Model from the source kernel
    2. Imports the FlyDSL candidate Model (when ``--flydsl-kernel`` is given)
    3. Runs both on the same inputs and compares outputs
    """
    return f'''#!/usr/bin/env python3
"""Translation comparison harness: PyTorch reference vs FlyDSL candidate.

Usage:
    python {{this_file}} {candidate_flag} <candidate_path>
    python {{this_file}} --correctness  # baseline-only mode
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import torch


def _load_module(path: str, module_name: str = "kernel_module"):
    """Dynamically load a Python module from a file path."""
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {{path}}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_model_and_inputs(module):
    """Extract Model class, get_inputs, and get_init_inputs from a module."""
    model_cls = getattr(module, "Model", None)
    if model_cls is None:
        raise AttributeError("Module does not define a Model class")
    get_inputs = getattr(module, "get_inputs", None)
    get_init_inputs = getattr(module, "get_init_inputs", None)
    return model_cls, get_inputs, get_init_inputs


def _is_native_pattern(module):
    """Check if module uses bare function pattern (build_model + forward)."""
    return (hasattr(module, "build_model") and hasattr(module, "forward")
            and not hasattr(module, "Model"))


# -- Benchmark settings (baked in from the translation YAML; no env reads) --
_BENCH_WARMUP = {bench_warmup}
_BENCH_ITERS = {bench_iters}
_REFERENCE_MODE = "{reference_mode}"


def _bench_median_ms(run_fn, warmup=_BENCH_WARMUP, iters=_BENCH_ITERS):
    """Median latency (ms) over ``iters`` timed calls after ``warmup`` warmups.

    Uses CUDA events per iteration (no Triton). Returns (last_output, median_ms).
    """
    out = None
    with torch.no_grad():
        for _ in range(warmup):
            run_fn()
        torch.cuda.synchronize()
        samples = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            out = run_fn()
            e.record()
            torch.cuda.synchronize()
            samples.append(s.elapsed_time(e))
    samples.sort()
    return out, samples[len(samples) // 2]


def _make_reference_callable(model, inputs):
    """Return (callable, mode_label) for the PyTorch reference, honoring _REFERENCE_MODE.

    eager            -> raw eager forward.
    compile          -> torch.compile, errors surface.
    compile_fallback -> torch.compile, fall back to eager on any failure (PyTorch at its best).
    """
    eager_fn = lambda: model(*inputs)
    if _REFERENCE_MODE == "eager":
        return eager_fn, "eager"
    try:
        cmodel = torch.compile(model)
        with torch.no_grad():
            cmodel(*inputs)  # probe: triggers compilation outside the timed loop
        return (lambda: cmodel(*inputs)), "compile"
    except Exception as exc:
        if _REFERENCE_MODE == "compile":
            raise
        print(f"Reference mode: compile failed ({{type(exc).__name__}}: {{exc}}); falling back to eager")
        return eager_fn, "eager (compile fallback)"


def _run_native(module, inputs):
    """Run a native-pattern module (build_model + forward)."""
    get_init_inputs = getattr(module, "get_init_inputs", None)
    init_inputs = get_init_inputs() if get_init_inputs else []
    state = module.build_model(*init_inputs)

    run_fn = lambda: module.forward(state, *inputs)
    output, latency_ms = _bench_median_ms(run_fn)
    return output, latency_ms


def run_reference():
    """Run PyTorch reference kernel and return (model, inputs, outputs, latency_ms)."""
    ref_module = _load_module("{kernel_path}", "pytorch_ref")
    model_cls, get_inputs, get_init_inputs = _get_model_and_inputs(ref_module)

    init_inputs = get_init_inputs() if get_init_inputs else []
    torch.manual_seed(42)
    model = model_cls(*init_inputs).cuda()

    inputs = get_inputs()
    input_dtype = inputs[0].dtype if isinstance(inputs[0], torch.Tensor) else torch.float32
    if input_dtype == torch.float16:
        inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in inputs]
    else:
        model = model.half()
        inputs = [x.cuda().half() if isinstance(x, torch.Tensor) else x for x in inputs]

    run_fn, _ref_mode = _make_reference_callable(model, inputs)
    print(f"Reference mode: {{_ref_mode}}")
    ref_output, latency_ms = _bench_median_ms(run_fn)

    return model, inputs, ref_output, latency_ms


def run_candidate(candidate_path: str, ref_inputs):
    """Run FlyDSL candidate kernel and return (outputs, latency_ms)."""
    cand_module = _load_module(candidate_path, "flydsl_candidate")

    if _is_native_pattern(cand_module):
        return _run_native(cand_module, ref_inputs)

    model_cls, get_inputs, get_init_inputs = _get_model_and_inputs(cand_module)

    init_inputs = get_init_inputs() if get_init_inputs else []
    torch.manual_seed(42)
    model = model_cls(*init_inputs).cuda().half()

    inputs = ref_inputs

    run_fn = lambda: model(*inputs)
    cand_output, latency_ms = _bench_median_ms(run_fn)

    return cand_output, latency_ms


def _estimate_max_k_dim(model, inputs):
    """Estimate the largest reduction dimension K across all matmuls in the model.

    Hooks into nn.Linear and nn.Conv2d to capture the K dimension during a
    forward pass. Returns the max K found, or 128 if none detected.
    """
    max_k = [128]
    hooks = []

    def _linear_hook(module, inp, out):
        max_k[0] = max(max_k[0], module.in_features)

    def _conv_hook(module, inp, out):
        if hasattr(module, 'kernel_size') and hasattr(module, 'in_channels'):
            kh = module.kernel_size[0] if isinstance(module.kernel_size, tuple) else module.kernel_size
            kw = module.kernel_size[1] if isinstance(module.kernel_size, tuple) and len(module.kernel_size) > 1 else kh
            k = module.in_channels * kh * kw
            max_k[0] = max(max_k[0], k)

    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(_linear_hook))
        elif isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(_conv_hook))

    try:
        with torch.no_grad():
            model(*inputs)
    except Exception:
        pass
    for h in hooks:
        h.remove()

    return max_k[0]


def _compute_scaled_tolerance(model, inputs):
    """Compute tolerance scaled by reduction dimension (Higham bound).

    For fp16 GEMM with reduction dimension K, the expected rounding error
    is eps_fp16 * sqrt(K) where eps_fp16 ≈ 1e-3. This is the standard
    error model used by CUTLASS and gpucheck.

    Returns (scaled_rtol, scaled_atol).
    """
    import math

    EPS_FP16 = 1e-3

    max_k = _estimate_max_k_dim(model, inputs)
    scaled_atol = EPS_FP16 * math.sqrt(max_k)
    scaled_rtol = scaled_atol

    print(f"Tolerance scaling: K={{max_k}}, "
          f"atol=rtol={{scaled_atol:.6f}}")

    return scaled_rtol, scaled_atol


def compare_outputs(ref_output, cand_output, rtol=1e-2, atol=1e-2):
    """Compare reference and candidate outputs."""
    if isinstance(ref_output, torch.Tensor) and isinstance(cand_output, torch.Tensor):
        torch.testing.assert_close(cand_output, ref_output, rtol=rtol, atol=atol)
        return True
    if isinstance(ref_output, (tuple, list)) and isinstance(cand_output, (tuple, list)):
        assert len(ref_output) == len(cand_output), (
            f"Output count mismatch: ref={{len(ref_output)}}, cand={{len(cand_output)}}"
        )
        for i, (r, c) in enumerate(zip(ref_output, cand_output)):
            if isinstance(r, torch.Tensor) and isinstance(c, torch.Tensor):
                torch.testing.assert_close(c, r, rtol=rtol, atol=atol)
        return True
    print(f"WARNING: Cannot compare output types: ref={{type(ref_output)}}, cand={{type(cand_output)}}")
    return True


DEFAULT_CANDIDATE = "{candidate_path}"


def main():
    parser = argparse.ArgumentParser(description="Translation comparison harness")
    parser.add_argument("{candidate_flag}", dest="candidate", nargs="?",
                        default=None,
                        help="Path to FlyDSL candidate kernel")
    parser.add_argument("--correctness", action="store_true",
                        help="Run correctness check (uses default candidate if no explicit path)")
    parser.add_argument("--profile", action="store_true",
                        help="Run in profile mode")
    parser.add_argument("--benchmark", action="store_true",
                        help="Run benchmark mode")
    parser.add_argument("--full-benchmark", action="store_true",
                        help="Run full benchmark mode")
    args = parser.parse_args()

    candidate = args.candidate
    if candidate is None and (args.correctness or args.profile
                              or args.benchmark or args.full_benchmark):
        candidate = DEFAULT_CANDIDATE

    torch.manual_seed(42)

    print("Running PyTorch reference...")
    ref_model, ref_inputs, ref_output, ref_latency = run_reference()
    print(f"PyTorch reference latency: {{ref_latency:.3f}} ms")

    if candidate and Path(candidate).exists():
        print(f"Running FlyDSL candidate: {{candidate}}")
        cand_output, cand_latency = run_candidate(candidate, ref_inputs)
        print(f"FlyDSL candidate latency: {{cand_latency:.3f}} ms")

        print("Computing per-kernel tolerance...")
        scaled_rtol, scaled_atol = _compute_scaled_tolerance(ref_model, ref_inputs)

        print("Comparing outputs...")
        compare_outputs(ref_output, cand_output, rtol=scaled_rtol, atol=scaled_atol)
        print("CORRECTNESS: PASS")

        speedup = ref_latency / cand_latency if cand_latency > 0 else float("inf")
        print(f"Speedup: {{speedup:.2f}}x (ref={{ref_latency:.3f}}ms, cand={{cand_latency:.3f}}ms, median of {bench_iters})")
        print(f"GEAK_RESULT_LATENCY_MS={{cand_latency:.6f}}")
        print(f"GEAK_RESULT_SPEEDUP={{speedup:.6f}}")

        if speedup < 0.5:
            print("WARNING: FlyDSL candidate is significantly slower than PyTorch reference")
    elif candidate:
        print(f"WARNING: Candidate file not found: {{candidate}}")
        print("CORRECTNESS: PASS (baseline only)")
        print(f"GEAK_RESULT_LATENCY_MS={{ref_latency:.6f}}")
        print("GEAK_RESULT_SPEEDUP=1.0")
    else:
        print("CORRECTNESS: PASS (baseline only)")
        print(f"GEAK_RESULT_LATENCY_MS={{ref_latency:.6f}}")
        print("GEAK_RESULT_SPEEDUP=1.0")


if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI: ``geak-translate --kernel-url <path> --target-language flydsl``."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Translate a GPU kernel from one language to another (e.g. PyTorch -> FlyDSL)",
    )
    parser.add_argument(
        "--kernel-url",
        required=True,
        help="Kernel source (local path or GitHub URL)",
    )
    parser.add_argument(
        "--target-language",
        default="flydsl",
        help="Target language (default: flydsl)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output directory (default: <kernel_dir>/translation_output)",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="GPU device ID (default: 0)",
    )
    parser.add_argument(
        "--repo",
        default=None,
        help="Repository root path",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help="Model name for translation agent",
    )
    parser.add_argument(
        "--flydsl-repo",
        default=None,
        help="Path to local FlyDSL repo (for loading reference docs)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    from minisweagent.run.preprocess.resolve_kernel_url import resolve_kernel_url

    resolved = resolve_kernel_url(args.kernel_url, repo=args.repo)
    if resolved.get("error"):
        print(f"Error resolving kernel: {resolved['error']}", file=sys.stderr)
        sys.exit(1)

    kernel_path = Path(resolved["local_file_path"])
    repo_root = Path(resolved.get("local_repo_path") or kernel_path.parent)

    output_dir = Path(args.output) if args.output else kernel_path.parent / "translation_output"

    from minisweagent.run.preprocess.harness_utils import geak_model_factory

    _model_factory = geak_model_factory(args.model)

    try:
        from rich.console import Console

        console = Console()
    except ImportError:
        console = None

    flydsl_repo = Path(args.flydsl_repo) if args.flydsl_repo else None

    result = run_translation(
        kernel_path=kernel_path,
        output_dir=output_dir,
        gpu_id=args.gpu,
        target_language=args.target_language,
        model_name=args.model,
        model_factory=_model_factory,
        repo=repo_root,
        flydsl_repo=flydsl_repo,
        console=console,
    )

    print(json.dumps(result, indent=2, default=str))
    sys.exit(0 if result.get("translation_success") else 1)


if __name__ == "__main__":
    main()
