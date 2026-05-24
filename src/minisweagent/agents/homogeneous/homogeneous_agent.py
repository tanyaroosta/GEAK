#!/usr/bin/env python3
"""
Homogeneous Agent Runner - Run multiple identical agents in parallel.

This module provides a simplified interface to run ParallelAgent with
homogeneous configuration (all agents run the same task with identical settings).
"""

import copy
import json
import logging
import time
from pathlib import Path

from rich.console import Console

from minisweagent.agents.parallel_agent import BestPatchResult, ParallelAgent
from minisweagent.agents.strategy_interactive import StrategyInteractiveAgent
from minisweagent.models import get_model

logger = logging.getLogger(__name__)


def parse_gpu_ids(gpu_ids_str: str | None) -> list[int]:
    """Parse comma-separated GPU IDs string to list of integers."""
    if not gpu_ids_str:
        return [0]
    return [int(x.strip()) for x in gpu_ids_str.split(",") if x.strip()]


def _run_full_benchmark_verification(
    *,
    final_repo: Path,
    final_output_dir: Path,
    final_gpu_ids: list[int],
    report: dict,
) -> None:
    """Run FULL_BENCHMARK + PROFILE on the round's best patch and rewrite report.

    Mirrors the heterogeneous orchestrator's ``post_round_evaluate`` +
    ``merge_round_evaluation_into_final_report`` pipeline so a
    homogeneous run produces an apples-to-apples ``verified_speedup``
    on a clean worktree with the canonical high-iteration benchmark.

    Best-effort: any failure (missing harness_path, COMMANDMENT absent,
    patch-apply error, etc.) raises and the caller keeps the
    agent-reported ``final_report.json`` as-is with a
    ``verification_note``.
    """
    from minisweagent.run.postprocess.results import (
        merge_round_evaluation_into_final_report,
        post_round_evaluate,
    )

    harness_path = ""
    harness_file = final_output_dir / "harness_path.txt"
    if harness_file.is_file():
        harness_path = harness_file.read_text().strip()
        if not harness_path:
            logger.debug("harness_path.txt is empty; PROFILE step will be skipped")
    else:
        logger.debug(
            "No harness_path.txt under %s; PROFILE step will be skipped",
            final_output_dir,
        )

    ctx: dict = {
        "output_dir": str(final_output_dir),
        "preprocess_dir": str(final_output_dir),
        "repo_root": str(final_repo),
        "harness_path": harness_path,
        "gpu_ids": list(final_gpu_ids) or [0],
    }

    logger.info(
        "Homogeneous: running FULL_BENCHMARK verification on best patch "
        "(repo=%s, output_dir=%s, gpu=%s)",
        final_repo,
        final_output_dir,
        ctx["gpu_ids"],
    )

    round_eval = post_round_evaluate(ctx, 1, final_output_dir)
    if round_eval is None:
        logger.info(
            "FULL_BENCHMARK verification: no eligible candidates "
            "(no best_results.json with speedup>0); leaving final_report.json untouched."
        )
        return

    round_eval_dict = (
        round_eval.to_dict() if hasattr(round_eval, "to_dict") else round_eval
    )
    merge_round_evaluation_into_final_report(ctx, final_output_dir, report, round_eval_dict)
    logger.info(
        "Wrote final_report.json with FULL_BENCHMARK verified speedup to %s",
        final_output_dir / "final_report.json",
    )


def run_homogeneous_agent(
    config: dict,
    task_content: str,
    model,
    env,
    env_class,
    env_kwargs: dict,
    agent_config: dict,
    repo: Path | None = None,
    num_parallel: int | None = None,
    gpu_ids: str | None = None,
    output_dir: Path | None = None,
    model_name: str | None = None,
    console: Console | None = None,
) -> BestPatchResult | None:
    """
    Run homogeneous parallel agents.

    This function is called from mini.py when agent_mode is 'homogeneous'.
    Configuration is already loaded and merged by mini.py.

    Args:
        config: Merged configuration dict
        task_content: Task description
        model: Model instance
        env: Environment instance
        env_class: Environment class for factory
        env_kwargs: Environment kwargs for factory
        tools_settings: Tools settings from config
        agent_config: Base agent configuration
        repo: Repository path for git worktree management
        num_parallel: Number of parallel agents
        gpu_ids: Comma-separated GPU IDs
        output_dir: Output directory
        model_name: Model name for factory
        console: Rich console for output

    Returns:
        The ParallelAgent instance after execution
    """
    if console is None:
        console = Console(highlight=False)

    # Parse configuration values
    parallel_config = config.get("parallel", {})

    # Number of parallel agents
    final_num_parallel = (
        num_parallel or parallel_config.get("num_parallel") or config.get("agent", {}).get("num_parallel") or 1
    )
    _np_source = (
        "arg"
        if num_parallel
        else "parallel config"
        if parallel_config.get("num_parallel")
        else "agent config"
        if config.get("agent", {}).get("num_parallel")
        else "default"
    )
    logger.debug("num_parallel=%d (source=%s)", final_num_parallel, _np_source)

    # GPU IDs
    final_gpu_ids = parse_gpu_ids(gpu_ids or parallel_config.get("gpu_ids") or config.get("agent", {}).get("gpu_ids"))
    logger.debug("gpu_ids=%s", final_gpu_ids)

    # Repository path
    final_repo = repo
    if not final_repo:
        final_repo = parallel_config.get("repo") or config.get("agent", {}).get("repo")

    final_repo = Path(final_repo).resolve()
    if not final_repo.exists():
        raise ValueError(f"Repository path does not exist: {final_repo}")

    # GEAK homogeneous flow always uses strategy interactive agent.
    base_agent_class = StrategyInteractiveAgent

    # Configure agent for homogeneous mode
    agent_config["mode"] = "yolo"
    agent_config["confirm_exit"] = False
    agent_config.setdefault("use_strategy_manager", True)
    agent_config["num_parallel"] = final_num_parallel
    agent_config["gpu_ids"] = final_gpu_ids
    agent_config["repo"] = str(final_repo)
    agent_config["agent_class"] = base_agent_class

    # Create output directory (pop from agent_config as ParallelAgentConfig doesn't accept it)
    final_output_dir = Path(agent_config.pop("output_dir", None) or output_dir or "optimization_logs")
    final_output_dir.mkdir(parents=True, exist_ok=True)

    # Set patch_output_dir to output_dir so patches are saved alongside logs
    agent_config["patch_output_dir"] = str(final_output_dir)

    # Get model config for factory
    model_config = config.get("model", {})

    logger.info(
        "\n[bold cyan]%s[/bold cyan]\n  [bold]Homogeneous Agent[/bold] (%d agents, GPUs %s)\n[bold cyan]%s[/bold cyan]",
        "=" * 60,
        final_num_parallel,
        final_gpu_ids,
        "=" * 60,
    )
    logger.info("  repo=%s, output_dir=%s", final_repo, final_output_dir)
    logger.info("[dim]Sub-agents are working — expect no output for several minutes.[/dim]")

    # Create and run ParallelAgent
    agent = ParallelAgent(model, env, **agent_config)

    try:
        task_content = task_content + "\n\n" + "The current worktree is: " + str(final_repo)
        _t0 = time.monotonic()
        best_result = agent.run(
            task_content,
            console=console,
            model_factory=lambda: get_model(model_name, model_config.copy()),
            env_factory=lambda: env_class(**copy.deepcopy(env_kwargs)),
        )
        _elapsed = time.monotonic() - _t0

        if best_result:
            logger.info(
                "Homogeneous run completed in %.0fs. Best patch: %s (agent %d)",
                _elapsed,
                best_result.patch_id,
                best_result.agent_id,
            )
            console.print(
                f"\n[bold green]Best patch:[/bold green] {best_result.patch_id} (agent {best_result.agent_id})"
            )
        else:
            logger.info("Homogeneous run completed in %.0fs. No best patch selected.", _elapsed)
            console.print("\n[bold yellow]No best patch selected[/bold yellow]")

        # Write final_report.json (aligned with heterogeneous output structure)
        speedup = best_result.best_speedup if best_result else None
        best_patch_path = (
            str(best_result.patch_dir / best_result.patch_id) if best_result and best_result.patch_dir else None
        )
        report = {
            "status": "complete" if best_result else "complete_no_patch",
            "best_patch": (best_result.best_patch_file or best_patch_path) if best_result else None,
            "best_speedup": speedup,
            "summary": best_result.llm_conclusion if best_result else "No best patch selected",
        }

        # Snapshot the post-patch state of all files touched by the winner
        # into <output_dir>/optimized_codes/ and embed the manifest. Failures
        # here must never block report writing.
        try:
            from minisweagent.run.postprocess.optimized_codes import collect_optimized_codes

            if report.get("best_patch"):
                manifest = collect_optimized_codes(final_repo, report["best_patch"], final_output_dir)
                if manifest:
                    report["optimized_codes"] = manifest
        except Exception as snapshot_exc:
            logger.warning("optimized_codes snapshot failed: %s", snapshot_exc)

        report_path = final_output_dir / "final_report.json"
        report_path.write_text(json.dumps(report, indent=2, default=str))
        logger.info("Wrote final_report.json to %s", report_path)

        # ── FULL_BENCHMARK verification ─────────────────────────────────
        # The agent reports best_speedup from sub-agent benchmarks that
        # may use warm JIT/CUDA-graph caches and small iteration counts.
        # Run an independent FULL_BENCHMARK + PROFILE on a clean
        # worktree (DEFAULT_EVAL_BENCHMARK_ITERATIONS, the canonical
        # high-iter count) and rewrite final_report.json with the
        # verified numbers. This mirrors what the heterogeneous
        # orchestrator does via ``post_round_evaluate`` after each
        # round. Failures must never erase the agent-reported report
        # that was already written above.
        if best_result and best_result.best_patch_file:
            try:
                _run_full_benchmark_verification(
                    final_repo=final_repo,
                    final_output_dir=final_output_dir,
                    final_gpu_ids=final_gpu_ids,
                    report=report,
                )
            except Exception as verify_exc:
                logger.warning(
                    "FULL_BENCHMARK verification failed; keeping agent-reported "
                    "final_report.json. Reason: %s",
                    verify_exc,
                    exc_info=True,
                )
                try:
                    fallback = dict(report)
                    fallback["verification_note"] = (
                        f"FULL_BENCHMARK verification skipped: "
                        f"{type(verify_exc).__name__}: {verify_exc}"
                    )
                    report_path.write_text(json.dumps(fallback, indent=2, default=str))
                except Exception:
                    logger.debug("Could not annotate report with verification failure note.")

    except Exception as e:
        logger.error("Homogeneous agent failed: %s", e, exc_info=True)
        console.print(f"[bold red]Error:[/bold red] {e}")
        error_report = {
            "status": "error",
            "best_patch": None,
            "best_speedup": None,
            "summary": str(e),
        }
        error_report_path = final_output_dir / "final_report.json"
        try:
            error_report_path.write_text(json.dumps(error_report, indent=2, default=str))
        except Exception:
            logger.debug("Failed to write error report to %s", error_report_path)
        raise

    return best_result
