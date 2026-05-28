"""DeepResearchPhase — produces DRA artifacts (deep_search.md + companions).

Opt-in via ``GEAK_DRA_ENABLE=1``.  When enabled and BaselinePhase has
produced a profile, this phase:

  1. Builds a source pack from kernel.py + repo (test_kernel_harness.py
     and config.yaml are included by default; the anti-overfit defense
     lives in PORTFOLIO_PROMPT / BLINDSPOT_PROMPT, not in pack exclusion).
  2. Runs the full DRA pipeline (Stage 0 facts + multi-hypothesis,
     Stages 1+2 question generation + hypothesis-tagged allocation,
     Stages 3+4 per-question web research, Stages 5+6 blindspot
     critique, Stage 7 portfolio synthesis).
  3. Writes deep_search.md / facts.json / questions.json /
     deep_search_{synth,search,read}_records.jsonl into ``ctx.output_dir``.
  4. Publishes ``ctx.deep_search_path`` (str) so the downstream task
     generator can pick it up — the ``deep_search_path`` parameter
     already exists on ``task_generator.py`` and is currently un-wired
     on main; this phase populates it.

The DRA module lives at ``minisweagent.dra`` and is self-contained
(no inbound dependency on preprocess or agents).  Drop-in.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from minisweagent.run.preprocess.phases.base import Phase, PhaseContext

logger = logging.getLogger(__name__)


def _truthy(s: str | None) -> bool:
    if s is None:
        return False
    return s.strip().lower() in {"1", "true", "yes", "on"}


class DeepResearchPhase(Phase):
    """Opt-in research phase that runs the DRA pipeline.

    Skipped unless ``GEAK_DRA_ENABLE=1`` is set in the environment.
    Skipped silently if ``ctx.kernel_path`` is empty (DiscoveryPhase
    failed) or if no LLM model is available.
    """

    name = "deep_research"

    def is_applicable(self, ctx: PhaseContext) -> bool:
        if not _truthy(os.environ.get("GEAK_DRA_ENABLE")):
            return False
        if not ctx.kernel_path:
            logger.warning(
                "[%s] skipping: ctx.kernel_path is empty (DiscoveryPhase did not populate it)",
                self.name,
            )
            return False
        return True

    def run(self, ctx: PhaseContext) -> None:
        self._log_enter()

        # Import inside run so a broken DRA module never breaks an
        # opt-out preprocess run.
        from minisweagent.dra import DRAConfig, DRAInputs, run_dra
        from minisweagent.dra.source_pack import build_source_pack

        dra_cfg = DRAConfig.from_env()
        if not dra_cfg.enabled:
            logger.info(
                "[%s] DRA disabled by DRAConfig.from_env() (GEAK_DRA_DISABLE=1?); skipping",
                self.name,
            )
            ctx.phases_skipped.append((self.name, "DRAConfig.enabled is False"))
            return

        kernel_path = Path(ctx.kernel_path).resolve()
        if not kernel_path.is_file():
            logger.warning(
                "[%s] skipping: kernel_path %s does not exist on disk",
                self.name,
                kernel_path,
            )
            ctx.phases_skipped.append((self.name, "kernel_path missing"))
            return

        repo_root = Path(ctx.repo_root).resolve() if ctx.repo_root else kernel_path.parent
        output_dir = Path(ctx.output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        # Profile / baseline / commandment — all optional; DRA degrades
        # gracefully when any are missing, but the source pack is much
        # richer with them present.
        profile_path: Path | None = None
        for candidate in (output_dir / "profile.json", repo_root / "profile.json"):
            if candidate.is_file():
                profile_path = candidate
                break

        baseline_metrics_path: Path | None = None
        if ctx.baseline_metrics_path:
            bmp = Path(ctx.baseline_metrics_path)
            if bmp.is_file():
                baseline_metrics_path = bmp

        commandment_path: Path | None = None
        if ctx.commandment_path:
            cm = Path(ctx.commandment_path)
            if cm.is_file():
                commandment_path = cm

        # 1. Build the source pack.
        source_pack_path = output_dir / "dra_source_pack.md"
        try:
            build_source_pack(
                kernel_path=kernel_path,
                repo_root=repo_root,
                output_path=source_pack_path,
                profile_path=profile_path,
                baseline_metrics_path=baseline_metrics_path,
                commandment_path=commandment_path,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[%s] build_source_pack failed (%s); aborting phase",
                self.name,
                exc,
            )
            ctx.phases_skipped.append((self.name, f"build_source_pack failed: {exc}"))
            return

        sp_bytes = source_pack_path.stat().st_size if source_pack_path.is_file() else 0
        logger.info("[%s] source pack built (%d bytes)", self.name, sp_bytes)

        # 2. Assemble DRAInputs.
        inputs = DRAInputs(
            kernel_path=kernel_path,
            output_dir=output_dir,
            profile_path=profile_path,
            baseline_metrics_path=baseline_metrics_path,
            source_pack_path=source_pack_path,
            commandment_path=commandment_path,
        )

        # 3. Resolve the LLM model.  Prefer the model the orchestrator
        # already constructed (ctx.model) so we share rate-limit + token
        # accounting.  Fall back to a fresh AmdLlmModel from DRAConfig.
        model: Any = ctx.model
        if model is None and ctx.model_factory is not None:
            try:
                model = ctx.model_factory()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[%s] ctx.model_factory raised %s; using DRAConfig default", self.name, exc)
                model = None
        if model is None:
            from minisweagent.models.amd_llm import AmdLlmModel

            model = AmdLlmModel(model_name=dra_cfg.model_name, api_key=dra_cfg.api_key)
            # DRA does not use tools; suppress any defaults the client class
            # registers (matches the convention in feat/dra preprocessor.py).
            if hasattr(model, "_impl") and hasattr(model._impl, "tools"):
                model._impl.tools = []

        # 4. Run DRA.
        logger.info("[%s] starting run_dra (model=%s)", self.name, dra_cfg.model_name)
        try:
            paths = run_dra(inputs, config=dra_cfg, model=model)
        except Exception as exc:  # noqa: BLE001
            logger.error("[%s] run_dra failed: %s", self.name, exc, exc_info=True)
            ctx.phases_skipped.append((self.name, f"run_dra failed: {exc}"))
            return

        # 5. Publish artifact paths back to the context.
        deep_search_md = paths.get("deep_search_md")
        if deep_search_md is not None and Path(deep_search_md).is_file():
            ctx.deep_search_path = str(Path(deep_search_md).resolve())

        # Aggregate DRA artifact paths for any downstream consumer that
        # wants the full set (synth/search/read records, etc.).
        ctx.dra_artifacts = {k: str(v) for k, v in paths.items()}

        # Companion files written outside run_dra() (by Stage 0 / 1+2
        # persistence helpers) — surface their paths for auditability.
        facts_json = output_dir / "facts.json"
        questions_json = output_dir / "questions.json"
        if facts_json.is_file():
            ctx.dra_artifacts["facts_json"] = str(facts_json)
        if questions_json.is_file():
            ctx.dra_artifacts["questions_json"] = str(questions_json)

        logger.info(
            "[%s] done; deep_search_path=%s; %d artifact(s) recorded",
            self.name,
            ctx.deep_search_path,
            len(ctx.dra_artifacts or {}),
        )


__all__ = ["DeepResearchPhase"]
