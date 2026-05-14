#!/usr/bin/env python3
"""Lightweight entry point that calls the homogeneous agent directly.

Skips: LLM task parsing, preprocessing, heterogeneous orchestrator,
       budget watchdogs, SIGINT choreography.

Usage:
    python scripts/run_homo.py \
        --repo /data/yueliu14/FlashMLA \
        --kernel-url /data/yueliu14/FlashMLA/tests/triton_mla_kernels_optimized.py \
        --gpu-ids 0,1

    # with a task prompt from file
    python scripts/run_homo.py \
        --repo /data/yueliu14/FlashMLA \
        --kernel-url /data/yueliu14/FlashMLA/tests/triton_mla_kernels_optimized.py \
        --gpu-ids 2,3 \
        --task "Optimize the prefill kernel, focus on autotuning and BF16"

Environment:
    HIP_VISIBLE_DEVICES   - set before invoking to control GPU visibility
    AMD_LLM_API_KEY       - required by the LLM gateway
    GEAK_MODEL            - override model (default: claude-opus-4.6)
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

# Silence the GEAK startup banner during import
os.environ["MSWEA_SILENT_STARTUP"] = "1"

# Point GEAK_ROOT to the geak repo so SkillRuntime discovers skills/
_GEAK_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("GEAK_ROOT", str(_GEAK_ROOT))


# Map from kernel filename pattern to its test harness script.
_TEST_COMMAND_MAP = [
    ("triton_mla_kernels_optimized", "test_flash_mla_sparse_prefill_triton_v1.py"),
    ("triton_mla_kernels_prefill_optimized", "test_flash_mla_sparse_prefill_triton_v1.py"),
    ("triton_mla_kernels_decode_optimized", "test_flash_mla_sparse_decoding_triton_v1.py"),
]


def _auto_detect_test_command(kernel_path: Path, repo: Path) -> str | None:
    """Derive a test command from the kernel filename."""
    kernel_stem = kernel_path.stem
    for substr, test_script in _TEST_COMMAND_MAP:
        if substr in kernel_stem:
            # Look for test file next to kernel first, then in repo/tests/
            test_file = kernel_path.parent / test_script
            if not test_file.exists():
                test_file = repo / "tests" / test_script
            if test_file.exists():
                return f"cd {test_file.parent} && python3 {test_file.name}"
    return None


def main():
    parser = argparse.ArgumentParser(description="Run GEAK homogeneous agent directly")
    parser.add_argument("--repo", type=Path, required=True, help="Target repository path")
    parser.add_argument("--kernel-url", "--kernel-path", type=str, required=True, help="Kernel source file path")
    parser.add_argument("--gpu-ids", type=str, default="0", help="Comma-separated GPU IDs (default: 0)")
    parser.add_argument("--num-parallel", type=int, default=None, help="Number of parallel agents (default: len(gpu_ids))")
    parser.add_argument("--task", "-t", type=str, default=None, help="Task prompt (string or path to .md/.txt file)")
    parser.add_argument("--model", "-m", type=str, default=None, help="Model name override")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output directory")
    parser.add_argument(
        "--test-command", type=str, default=None,
        help="Test/eval command. Auto-detected from kernel path if not provided.",
    )
    parser.add_argument("--cost-limit", type=float, default=0, help="Cost limit (0 = unlimited)")
    parser.add_argument("--step-limit", type=int, default=0, help="Step limit (0 = unlimited)")
    parser.add_argument("--timeout", type=int, default=3600, help="Per-command timeout in seconds (default: 3600)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("run_homo")

    # ── Resolve paths ──────────────────────────────────────────────────
    repo = args.repo.resolve()
    if not repo.exists():
        logger.error("Repo path does not exist: %s", repo)
        sys.exit(1)

    kernel_path = Path(args.kernel_url)
    if not kernel_path.exists():
        logger.error("Kernel file does not exist: %s", kernel_path)
        sys.exit(1)

    gpu_ids_str = args.gpu_ids
    parsed_gpu_ids = [int(x.strip()) for x in gpu_ids_str.split(",") if x.strip()]
    num_parallel = args.num_parallel or len(parsed_gpu_ids)

    # ── Test command (auto-detect from kernel name) ────────────────────
    test_command = args.test_command
    if not test_command:
        test_command = _auto_detect_test_command(kernel_path, repo)
        if test_command:
            logger.info("Auto-detected test command: %s", test_command)

    # ── Task content ───────────────────────────────────────────────────
    task_content = args.task
    if task_content:
        p = Path(task_content)
        if p.exists() and p.is_file():
            task_content = p.read_text(encoding="utf-8")
    if not task_content:
        task_content = (
            f"Optimize the Triton kernel at {kernel_path.name}. "
            f"Focus on performance improvements while maintaining correctness."
        )

    # ── Output directory ───────────────────────────────────────────────
    if args.output:
        output_dir = args.output.resolve()
    else:
        ts = time.strftime("%Y%m%d_%H%M%S")
        output_dir = Path.cwd() / "optimization_logs" / f"{kernel_path.stem}_{ts}"
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", output_dir)

    # ── Model ──────────────────────────────────────────────────────────
    model_name = args.model or os.environ.get("GEAK_MODEL", "claude-opus-4.6")

    from minisweagent.config import builtin_config_dir
    import yaml

    # Load strategy system/instance prompts (base) then overlay geak.yaml
    strategy_yaml = builtin_config_dir / "mini_kernel_strategy_list.yaml"
    base_config = yaml.safe_load(strategy_yaml.read_text(encoding="utf-8")) or {}
    geak_yaml = builtin_config_dir / "geak.yaml"
    geak_config = yaml.safe_load(geak_yaml.read_text(encoding="utf-8")) or {}
    # Deep merge: geak.yaml overrides strategy list, but agent.system_template
    # and agent.instance_template come from strategy list.
    for key, value in geak_config.items():
        if key in base_config and isinstance(base_config[key], dict) and isinstance(value, dict):
            base_config[key] = {**base_config[key], **value}
        else:
            base_config[key] = value
    model_config = base_config.get("model", {})

    from minisweagent.models import get_model
    model = get_model(model_name, model_config)
    logger.info("Model: %s", model_name)

    # ── Environment ────────────────────────────────────────────────────
    env_kwargs = {
        "PAGER": "cat",
        "MANPAGER": "cat",
        "LESS": "-R",
        "PIP_PROGRESS_BAR": "off",
        "TQDM_DISABLE": "1",
    }
    from minisweagent.environments.local import LocalEnvironment
    env = LocalEnvironment(env=env_kwargs, timeout=args.timeout)

    # ── Agent config ───────────────────────────────────────────────────
    # Start from config["agent"] (carries system_template, instance_template, etc.)
    # then overlay our CLI values — same pattern as mini.py line 806.
    agent_config = dict(base_config.get("agent", {}))
    agent_config.update({
        "step_limit": args.step_limit,
        "cost_limit": args.cost_limit,
        "mode": "yolo",
        "confirm_exit": False,
        "save_patch": True,
        "test_command": test_command,
        "metric": None,
        "patch_output_dir": str(output_dir),
        "use_skills": True,
    })

    # ── Print summary ──────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("  GEAK Homogeneous Agent (direct)")
    logger.info("  repo           : %s", repo)
    logger.info("  kernel         : %s", kernel_path)
    logger.info("  gpu_ids        : %s", gpu_ids_str)
    logger.info("  num_parallel   : %d", num_parallel)
    logger.info("  model          : %s", model_name)
    logger.info("  test_command   : %s", test_command)
    logger.info("  output         : %s", output_dir)
    logger.info("=" * 60)

    # ── Run ────────────────────────────────────────────────────────────
    from rich.console import Console
    from minisweagent.agents.homogeneous.homogeneous_agent import run_homogeneous_agent

    result = run_homogeneous_agent(
        config=base_config,
        task_content=task_content,
        model=model,
        env=env,
        env_class=LocalEnvironment,
        env_kwargs={"env": env_kwargs, "timeout": args.timeout},
        agent_config=agent_config,
        repo=repo,
        num_parallel=num_parallel,
        gpu_ids=gpu_ids_str,
        output_dir=output_dir,
        model_name=model_name,
        console=Console(highlight=False),
    )

    if result and result.best_speedup:
        logger.info("Done. Best speedup: %.2fx", result.best_speedup)
    else:
        logger.info("Done. No best patch selected.")


if __name__ == "__main__":
    main()
