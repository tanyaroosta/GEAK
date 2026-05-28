"""DRA runner: the Stage 0-7 loop with iterative web evidence.

Public entrypoint is ``run_dra(...)``, which:

  0. Stage 0: extracts structured facts from inputs
  1+2. Stages 1+2: generates and ranks research questions (one LLM call)
  3+4. Stages 3+4: per question runs iterative open-search -> refine search
       (parallelised across questions) and synthesizes one optimization judgment
       per question
  5+6. Stages 5+6: multi-round blindspot loop. Each round critiques all
       answers gathered so far, surfaces new (deduped) blindspots, and runs
       a second search+synth pass on each. Early-stops when a round yields
       zero new blindspots.
  7. Stage 7: composes deep_search.{md,json}
  (optional) Experimental: produces experimental_directions.{md,json}

All web research reads now flow through ``iterative_search`` so the synthesizer
gets open-search result metadata plus selected page bodies for technical context.

A global ``call_budget`` counts every LLM call AND every web call against
``cfg.max_total_calls``. When exceeded, the runner aborts the current stage
gracefully and proceeds to Stage 7 with whatever it has.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from minisweagent.dra import prompts
from minisweagent.dra.config import DRAConfig
from minisweagent.dra.evidence import DRAInputs, EvidenceSource, select_local_code_chunks
from minisweagent.dra.iterative_search import SearchResult, UnifiedHit, iterative_search
from minisweagent.dra.mcp_fetch import McpFetchClient
from minisweagent.dra.mcp_fetch import aclose_all as _close_mcp
from minisweagent.dra.schemas import (
    Answer,
    BlindSpot,
    BottleneckHypothesis,
    DeepSearchArtifact,
    Direction,
    DirectionConfidence,
    EvidenceCite,
    Facts,
    Question,
)
from minisweagent.dra.web_search import WebSearchSource

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cost / budget bookkeeping
# ---------------------------------------------------------------------------


@dataclass
class CallBudget:
    """Global counter shared across all stages of a single DRA invocation."""

    max_total: int
    llm_calls: int = 0
    web_calls: int = 0  # search + refinement combined
    aborted: bool = False
    by_kind: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return self.llm_calls + self.web_calls

    def remaining(self) -> int:
        return max(0, self.max_total - self.total)

    def record(self, kind: str) -> None:
        self.by_kind[kind] = self.by_kind.get(kind, 0) + 1
        if kind == "llm":
            self.llm_calls += 1
        else:
            self.web_calls += 1
        if self.total >= self.max_total:
            self.aborted = True

    def web_sink(self):
        """Returns a callback compatible with ``iterative_search.on_call``."""

        def _sink(kind: str) -> None:
            # Search and query-refinement calls count toward web budget.
            self.record("web")

        return _sink

    def summary(self) -> dict[str, int]:
        return {
            "llm_calls": self.llm_calls,
            "web_calls": self.web_calls,
            "total": self.total,
            "max_total": self.max_total,
            "aborted_on_budget": self.aborted,
            **{f"kind:{k}": v for k, v in self.by_kind.items()},
        }


@dataclass
class RunStats:
    """Per-run telemetry surfaced in the preprocess success log."""

    questions_asked: int = 0
    blindspot_rounds_run: int = 0
    blindspots_total: int = 0
    answers_total: int = 0
    web_fetches_total: int = 0
    refinements_total: int = 0
    aborted_on_budget: bool = False

    def merge_search_result(self, sr: SearchResult) -> None:
        self.web_fetches_total += sr.web_fetch_count
        self.refinements_total += sr.refinement_count


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def run_dra(
    inputs: DRAInputs,
    config: DRAConfig | None = None,
    model: Any | None = None,
) -> dict[str, Path]:
    """Run the full DRA pipeline and write artifacts to disk.

    Args:
        inputs:  Filesystem inputs (kernel, profile, baseline, ...).
        config:  DRAConfig; defaults to ``DRAConfig.from_env()``.
        model:   An object with ``.query(messages) -> {"content": str}``. If
                 omitted, an ``AmdLlmModel`` is constructed from the config.

    Returns dict of paths to the written artifacts. Always includes
    ``deep_search_md``. Includes the experimental Markdown artifact if
    ``config.run_experimental``. Query/result traces are written as JSONL for
    audit/debugging.

    Sync entrypoint: internally drives an asyncio loop because the evidence
    layer fans out across multiple open-search calls per question.
    """
    cfg = config or DRAConfig.from_env()
    if not cfg.enabled:
        raise RuntimeError("DRA is disabled (GEAK_DRA_DISABLE=1)")

    inputs.output_dir.mkdir(parents=True, exist_ok=True)

    if model is None:
        from minisweagent.models.amd_llm import AmdLlmModel

        model = AmdLlmModel(model_name=cfg.model_name, api_key=cfg.api_key)
        if hasattr(model, "_impl") and hasattr(model._impl, "tools"):
            model._impl.tools = []

    return asyncio.run(_run_dra_async(inputs, cfg, model))


async def _run_dra_async(
    inputs: DRAInputs,
    cfg: DRAConfig,
    model: Any,
) -> dict[str, Path]:
    evidence = EvidenceSource(
        inputs=inputs,
        retrieval_top_k=cfg.retrieval_top_k,
        index_path=cfg.index_path,
        use_prior_runs=cfg.use_prior_runs,
    )

    web = (
        WebSearchSource(
            github_token=cfg.github_token,
            open_websearch_url=cfg.open_websearch_url,
            enable_open_websearch=cfg.open_websearch_enabled,
            enable_arxiv=cfg.supplemental_web_enabled,
            enable_github=cfg.supplemental_web_enabled,
            enable_hn=cfg.supplemental_web_enabled,
            enable_rocm_docs=cfg.supplemental_web_enabled,
        )
        if cfg.web_search_enabled
        else None
    )
    fetch_client = (
        McpFetchClient.get_or_create(cfg.mcp_fetch_url) if cfg.web_search_enabled else None
    )

    budget = CallBudget(max_total=cfg.max_total_calls)
    stats = RunStats()
    search_records: list[dict[str, Any]] = []
    read_records: list[dict[str, Any]] = []

    try:
        logger.info("[DRA] Stage 0: extracting facts")
        facts = await asyncio.to_thread(
            _stage0_extract_facts, model, evidence, budget, inputs.output_dir
        )
        _persist_facts(facts, inputs.output_dir)
        if facts.bottleneck_hypotheses:
            logger.info(
                "[DRA] Stage 0 emitted %d hypotheses (weights=%s)",
                len(facts.bottleneck_hypotheses),
                [f"{h.hypothesis_id}={h.prior_weight:.2f}" for h in facts.bottleneck_hypotheses],
            )
            for h in facts.bottleneck_hypotheses:
                logger.info("[DRA]   %s (w=%.2f): %s", h.hypothesis_id, h.prior_weight, h.claim[:160])
        source_pack_text = evidence.read_source_pack()

        logger.info(
            "[DRA] Stages 1+2: generating and ranking questions (max=%d, deep_mode=%s)",
            cfg.max_questions,
            cfg.deep_mode,
        )
        questions = await asyncio.to_thread(
            _stage12_generate_and_rank_questions,
            model,
            facts,
            source_pack_text,
            cfg.max_questions,
            budget,
            inputs.output_dir,
        )
        stats.questions_asked = len(questions)
        logger.info("[DRA] Selected %d ranked questions", len(questions))
        _persist_questions(questions, facts, inputs.output_dir)
        _log_question_allocation(questions, facts)

        logger.info(
            "[DRA] Stages 3+4: per-question open-search research + synthesis "
            "(concurrency=%d result_budget=%d)",
            cfg.web_concurrency,
            cfg.per_question_result_budget,
        )
        first_pass_answers, fp_search_results = await _stage34_first_evidence_pass(
            model=model,
            evidence=evidence,
            web=web,
            fetch_client=fetch_client,
            facts=facts,
            questions=questions,
            cfg=cfg,
            budget=budget,
            dump_dir=inputs.output_dir,
        )
        for sr in fp_search_results:
            stats.merge_search_result(sr)
        for q, sr in zip(questions, fp_search_results):
            search_records.append(_search_record(q.question, "first_pass", sr))
            read_records.extend(_read_records_from_search_result(q.question, "first_pass", sr))

        # ---- Stage 5+6: multi-round blindspot loop ----
        all_answers: list[Answer] = list(first_pass_answers)
        all_blindspots: list[BlindSpot] = []
        for round_idx in range(1, cfg.max_blindspot_rounds + 1):
            if budget.aborted:
                logger.warning("[DRA] Budget exceeded; skipping remaining blindspot rounds")
                break
            logger.info(
                "[DRA] Stage 5 round %d/%d: blindspot critique",
                round_idx,
                cfg.max_blindspot_rounds,
            )
            new_blindspots = await asyncio.to_thread(
                _stage5_blindspot,
                model,
                facts,
                all_answers,
                all_blindspots,
                cfg.max_blindspots,
                round_idx,
                cfg.max_blindspot_rounds,
                budget,
                source_pack_text,
                inputs.output_dir,
            )
            new_blindspots = _dedup_blindspots(new_blindspots, all_blindspots)
            for b in new_blindspots:
                b.round = round_idx
            logger.info("[DRA] Round %d: %d new (deduped) blindspots", round_idx, len(new_blindspots))
            stats.blindspot_rounds_run = round_idx
            stats.blindspots_total += len(new_blindspots)
            if not new_blindspots:
                logger.info("[DRA] Round %d produced no new blindspots; early-stop", round_idx)
                break
            all_blindspots.extend(new_blindspots)

            logger.info("[DRA] Stage 6 round %d: targeted second-pass research", round_idx)
            second_pass, sp_search_results = await _stage6_second_pass(
                model=model,
                evidence=evidence,
                web=web,
                fetch_client=fetch_client,
                facts=facts,
                blindspots=new_blindspots,
                cfg=cfg,
                budget=budget,
                round_idx=round_idx,
                dump_dir=inputs.output_dir,
            )
            for sr in sp_search_results:
                stats.merge_search_result(sr)
            for ans, sr in zip(second_pass, sp_search_results):
                search_records.append(_search_record(ans.question, f"second_pass_round_{round_idx}", sr))
                read_records.extend(
                    _read_records_from_search_result(ans.question, f"second_pass_round_{round_idx}", sr)
                )
            all_answers.extend(second_pass)

            if budget.aborted:
                logger.warning("[DRA] Budget exceeded after Stage 6 round %d", round_idx)
                break

        stats.answers_total = len(all_answers)
        stats.aborted_on_budget = budget.aborted

        logger.info("[DRA] Stage 7: portfolio synthesis")
        artifact = await asyncio.to_thread(
            _stage7_final_synthesis,
            model=model,
            inputs=inputs,
            facts=facts,
            questions=questions,
            answers=all_answers,
            blindspots=all_blindspots,
            budget=budget,
        )

        written = _write_deep_search(artifact, inputs.output_dir)
        synth_path = _write_synthesis_record(artifact, inputs.output_dir, stats, budget)
        search_path = _write_search_records(search_records, inputs.output_dir, artifact.timestamp)
        read_path = _write_read_records(read_records, inputs.output_dir, artifact.timestamp)
        written.update({"synth_records": synth_path, "search_records": search_path, "read_records": read_path})
        logger.info("[DRA] Wrote %s", written["deep_search_md"])
        logger.info("[DRA] Wrote query/result trace %s", search_path)
        logger.info("[DRA] Wrote read trace %s", read_path)

        logger.info(
            "[DRA] Run complete. questions=%d blindspot_rounds=%d answers=%d "
            "page_reads=%d refinements=%d llm_calls=%d total_calls=%d/%d aborted=%s",
            stats.questions_asked,
            stats.blindspot_rounds_run,
            stats.answers_total,
            stats.web_fetches_total,
            stats.refinements_total,
            budget.llm_calls,
            budget.total,
            budget.max_total,
            stats.aborted_on_budget,
        )
        return written
    finally:
        with contextlib.suppress(Exception):
            await _close_mcp()


# ---------------------------------------------------------------------------
# Stage 0: Fact extraction
# ---------------------------------------------------------------------------


def _stage0_extract_facts(
    model: Any, evidence: EvidenceSource, budget: CallBudget, dump_dir: Path | None = None
) -> Facts:
    prompt = prompts.FACTS_PROMPT.format(
        source_pack=evidence.read_source_pack(),
        previous_results=evidence.summarize_previous_results() or "(empty)",
        round_evaluations=evidence.round_evaluations_summary() or "(empty)",
    )
    payload = _llm_json(
        model, prompt, fallback={}, budget=budget, stage_tag="stage0_facts", dump_dir=dump_dir
    )
    return _facts_from_payload(payload)


# ---------------------------------------------------------------------------
# Stages 1+2: Question generation and ranking
# ---------------------------------------------------------------------------


def _stage12_generate_and_rank_questions(
    model: Any,
    facts: Facts,
    source_pack: str,
    max_questions: int,
    budget: CallBudget,
    dump_dir: Path | None = None,
) -> list[Question]:
    prompt = prompts.QUESTIONS_PROMPT.format(
        facts_json=_json(facts.to_dict()),
        source_pack=source_pack,
        max_questions=max_questions,
    )
    payload = _llm_json(
        model,
        prompt,
        fallback={"questions": []},
        budget=budget,
        stage_tag="stage12_questions",
        dump_dir=dump_dir,
    )

    raw = payload.get("questions") or []
    questions: list[Question] = []
    for q in raw:
        if not isinstance(q, dict) or "question" not in q:
            continue
        questions.append(
            Question(
                question=str(q.get("question", "")).strip(),
                search_queries=_str_list(q.get("search_queries"))[:5],
                rationale=str(q.get("rationale", "")).strip(),
                tests_hypothesis=_normalize_tests_hypothesis(q.get("tests_hypothesis")),
                decision_impact=int(q.get("decision_impact", 0) or 0),
                actionability=int(q.get("actionability", 0) or 0),
                kernel_relevance=int(q.get("kernel_relevance", 0) or 0),
                novelty=int(q.get("novelty", 0) or 0),
                rank_score=float(q.get("rank_score", 0.0) or 0.0),
            )
        )
    questions = [q for q in questions if q.question]
    questions.sort(key=lambda q: q.rank_score, reverse=True)
    return questions[:max_questions]


def _normalize_tests_hypothesis(value: Any) -> str:
    """Coerce the LLM's hypothesis tag into a canonical form.

    Accepts: "H1", "H1+H2", "cross_cutting", "H1,H2", ["H1","H2"], etc.
    Returns a canonical "H1" / "H1+H2" / "cross_cutting" / "" string.
    """
    if value is None:
        return ""
    if isinstance(value, list):
        ids = [str(v).strip().upper() for v in value if v]
    elif isinstance(value, str):
        s = value.strip()
        if not s:
            return ""
        if s.lower() in ("cross_cutting", "cross-cutting", "crosscutting"):
            return "cross_cutting"
        # Split on common separators
        parts = re.split(r"[\s,+/&]+", s.upper())
        ids = [p for p in parts if re.fullmatch(r"H[1-9]", p)]
    else:
        return ""
    ids = sorted(set(ids))
    if not ids:
        return ""
    if len(ids) == 1:
        return ids[0]
    if len(ids) >= 3:
        return "cross_cutting"
    return "+".join(ids)


def _log_question_allocation(questions: list[Question], facts: Facts) -> None:
    """Emit a one-line allocation summary to the run log.

    Format: "[DRA] question allocation: expected H1=7 H2=4 H3=3 H4=2 |
             actual H1=7 H2=3 H3=4 H4=1 +1 cross_cutting (1 untagged)"
    """
    if not facts.bottleneck_hypotheses:
        return
    n_q = len(questions)
    priors = {h.hypothesis_id: h.prior_weight for h in facts.bottleneck_hypotheses}
    expected = {hid: round(n_q * w) for hid, w in priors.items()}
    actual: dict[str, int] = {}
    untagged = 0
    cross = 0
    for q in questions:
        tag = q.tests_hypothesis
        if not tag:
            untagged += 1
            continue
        if tag == "cross_cutting" or "+" in tag:
            cross += 1
            continue
        actual[tag] = actual.get(tag, 0) + 1
    exp_str = " ".join(f"{hid}={expected[hid]}" for hid in priors)
    act_str = " ".join(f"{hid}={actual.get(hid, 0)}" for hid in priors)
    logger.info(
        "[DRA] question allocation: expected %s | actual %s + %d cross-cutting (%d untagged)",
        exp_str,
        act_str,
        cross,
        untagged,
    )


def _persist_questions(
    questions: list[Question],
    facts: Facts,
    out_dir: Path | None,
) -> None:
    """Write Stage 1+2 questions to questions.json with allocation summary.

    The companion summary block makes the audit one-glance:
    "expected H1=7 H2=4 H3=3 H4=2 ; actual H1=7 H2=3 H3=4 H4=1 cross=1"
    """
    if out_dir is None:
        return
    try:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        priors = {h.hypothesis_id: h.prior_weight for h in facts.bottleneck_hypotheses}
        n_q = len(questions)
        expected = {hid: round(n_q * w) for hid, w in priors.items()}
        actual: dict[str, int] = {}
        untagged = 0
        for q in questions:
            tag = q.tests_hypothesis
            if not tag:
                untagged += 1
                continue
            actual[tag] = actual.get(tag, 0) + 1
        # Roll up cross-cutting tags into per-hypothesis "touched" counts
        # so an engineer can see "H2 was tested by N questions (1 dedicated +
        # M cross-cutting)" without parsing the breakdown manually.
        per_h_touched: dict[str, int] = {hid: 0 for hid in priors}
        for tag, count in actual.items():
            if tag == "cross_cutting":
                # cross_cutting touches all hypotheses
                for hid in priors:
                    per_h_touched[hid] += count
            else:
                for hid in tag.split("+"):
                    if hid in per_h_touched:
                        per_h_touched[hid] += count
        out = {
            "n_questions": n_q,
            "priors": priors,
            "expected_allocation": expected,
            "actual_tag_counts": actual,
            "per_hypothesis_questions_touching": per_h_touched,
            "untagged": untagged,
            "questions": [q.to_dict() for q in questions],
        }
        (Path(out_dir) / "questions.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("[DRA] failed to persist questions.json: %s", exc)


# ---------------------------------------------------------------------------
# Stages 3+4: First-pass web research + per-question synthesis (parallelised)
# ---------------------------------------------------------------------------


async def _stage34_first_evidence_pass(
    *,
    model: Any,
    evidence: EvidenceSource,
    web: WebSearchSource | None,
    fetch_client: McpFetchClient | None,
    facts: Facts,
    questions: list[Question],
    cfg: DRAConfig,
    budget: CallBudget,
    dump_dir: Path | None = None,
) -> tuple[list[Answer], list[SearchResult]]:
    if not questions:
        return [], []

    prior_run_ctx = await asyncio.to_thread(evidence.prior_run_context)
    source_pack_text = await asyncio.to_thread(evidence.read_source_pack)
    sem = asyncio.Semaphore(max(1, cfg.web_concurrency))

    async def _do(q: Question, idx: int) -> tuple[Answer, SearchResult]:
        async with sem:
            if budget.aborted:
                return _placeholder_answer(q.question, "first_pass"), SearchResult(hits=[], tried_queries=[])

            # Every question now goes through the same web-grounded
            # research pipeline. The synthesizer ALWAYS gets the source
            # pack as grounding context (see _synthesize_one); the web
            # results expand its technical imagination on top of the
            # local facts. The older needs_web routing was retired in
            # 2026-04 because the local-only branch duplicated the work
            # the synthesizer was already doing from the source pack.
            sr = await iterative_search(
                question=q.question,
                initial_queries=q.search_queries,
                evidence=evidence,
                web=web,
                fetch_client=fetch_client,
                top_k=cfg.retrieval_top_k,
                min_quality=cfg.min_search_results_per_question,
                max_refinements=cfg.web_max_refinements,
                search_depth=cfg.search_depth,
                per_question_result_budget=cfg.per_question_result_budget,
                read_top_k=cfg.read_top_k,
                read_max_length=cfg.read_max_length,
                refine_query_fn=_make_refine_fn(model, budget, dump_dir),
                triage_results_fn=_make_triage_fn(model, budget, dump_dir),
                on_call=budget.web_sink(),
            )
            ans = await asyncio.to_thread(
                _synthesize_one,
                model=model,
                facts=facts,
                question=q.question,
                hits=sr.hits,
                prior_run_ctx=prior_run_ctx,
                source_stage="first_pass",
                refinement_history=sr.tried_queries,
                cfg=cfg,
                budget=budget,
                source_pack_text=source_pack_text,
                affected_hint=None,
                dump_dir=dump_dir,
            )
            return ans, sr

    pairs = await asyncio.gather(*(_do(q, i) for i, q in enumerate(questions)))
    answers = [p[0] for p in pairs]
    srs = [p[1] for p in pairs]
    return answers, srs


# ---------------------------------------------------------------------------
# Stage 5: Blindspot critique (one round)
# ---------------------------------------------------------------------------


def _stage5_blindspot(
    model: Any,
    facts: Facts,
    answers: list[Answer],
    prior_blindspots: list[BlindSpot],
    max_blindspots: int,
    round_idx: int,
    max_rounds: int,
    budget: CallBudget,
    source_pack: str = "",
    dump_dir: Path | None = None,
) -> list[BlindSpot]:
    if budget.aborted:
        return []
    prompt = prompts.BLINDSPOT_PROMPT.format(
        round_idx=round_idx,
        max_rounds=max_rounds,
        facts_json=_json(facts.to_dict()),
        answers_json=_json([a.to_dict() for a in answers]),
        max_blindspots=max_blindspots,
        prior_blindspots_json=_json([b.to_dict() for b in prior_blindspots]),
        source_pack=source_pack or "(source pack unavailable)",
    )
    payload = _llm_json(
        model,
        prompt,
        fallback={"blindspots": []},
        budget=budget,
        stage_tag=f"stage5_blindspot_round{round_idx}",
        dump_dir=dump_dir,
    )
    raw = payload.get("blindspots") or []
    out: list[BlindSpot] = []
    for b in raw[:max_blindspots]:
        if not isinstance(b, dict):
            continue
        desc = str(b.get("description", "")).strip()
        if not desc:
            continue
        out.append(
            BlindSpot(
                description=desc,
                why_it_matters=str(b.get("why_it_matters", "")).strip(),
                follow_up_question=str(b.get("follow_up_question", "")).strip(),
                round=round_idx,
            )
        )
    return out


def _dedup_blindspots(new: list[BlindSpot], existing: list[BlindSpot]) -> list[BlindSpot]:
    """Coarse semantic dedup of new blindspots against the existing pool AND
    within the new batch itself, using a containment-style token-overlap.

    Containment (intersection / min(|a|,|b|)) is friendlier than Jaccard for
    near-paraphrases like:
        "register pressure causing low occupancy"
        "register pressure causes low occupancy on CDNA"
    where one set is a near-superset of the other.
    """
    pool = [_norm_text(e.description) for e in existing]
    out: list[BlindSpot] = []
    for b in new:
        n = _norm_text(b.description)
        if not n:
            continue
        if any(_token_overlap(n, e) >= 0.6 for e in pool):
            continue
        out.append(b)
        pool.append(n)
    return out


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower()).strip()


def _token_overlap(a: str, b: str) -> float:
    """Containment overlap: |A ∩ B| / min(|A|, |B|).

    Returns 1.0 when one token set is a subset of the other (the common
    paraphrase case), and is symmetric in arguments.
    """
    ta = set(a.split())
    tb = set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


# ---------------------------------------------------------------------------
# Stage 6: Targeted second pass (parallelised, one batch per round)
# ---------------------------------------------------------------------------


async def _stage6_second_pass(
    *,
    model: Any,
    evidence: EvidenceSource,
    web: WebSearchSource | None,
    fetch_client: McpFetchClient | None,
    facts: Facts,
    blindspots: list[BlindSpot],
    cfg: DRAConfig,
    budget: CallBudget,
    round_idx: int,
    dump_dir: Path | None = None,
) -> tuple[list[Answer], list[SearchResult]]:
    follow_ups = [b for b in blindspots if b.follow_up_question]
    if not follow_ups:
        return [], []

    prior_run_ctx = await asyncio.to_thread(evidence.prior_run_context)
    source_pack_text = await asyncio.to_thread(evidence.read_source_pack)
    sem = asyncio.Semaphore(max(1, cfg.web_concurrency))

    async def _do(b: BlindSpot) -> tuple[Answer, SearchResult]:
        async with sem:
            if budget.aborted:
                return (
                    _placeholder_answer(b.follow_up_question, f"second_pass_round_{round_idx}"),
                    SearchResult(hits=[], tried_queries=[]),
                )
            sr = await iterative_search(
                question=b.follow_up_question,
                evidence=evidence,
                web=web,
                fetch_client=fetch_client,
                top_k=cfg.retrieval_top_k,
                min_quality=cfg.min_search_results_per_question,
                max_refinements=cfg.web_max_refinements,
                search_depth=cfg.search_depth,
                per_question_result_budget=cfg.per_question_result_budget,
                read_top_k=cfg.read_top_k,
                read_max_length=cfg.read_max_length,
                refine_query_fn=_make_refine_fn(model, budget, dump_dir),
                triage_results_fn=_make_triage_fn(model, budget, dump_dir),
                on_call=budget.web_sink(),
            )
            ans = await asyncio.to_thread(
                _synthesize_one,
                model=model,
                facts=facts,
                question=b.follow_up_question,
                hits=sr.hits,
                prior_run_ctx=prior_run_ctx,
                source_stage=f"second_pass_round_{round_idx}",
                refinement_history=sr.tried_queries,
                cfg=cfg,
                budget=budget,
                source_pack_text=source_pack_text,
                # The blindspot's own description is rich context for picking
                # which file to read -- often more specific than the follow_up
                # question, which can be terse.
                affected_hint=[b.description, b.why_it_matters] if b.description else None,
                dump_dir=dump_dir,
            )
            return ans, sr

    pairs = await asyncio.gather(*(_do(b) for b in follow_ups))
    answers = [p[0] for p in pairs]
    srs = [p[1] for p in pairs]
    return answers, srs


# ---------------------------------------------------------------------------
# Query refinement callback (used by iterative_search)
# ---------------------------------------------------------------------------


def _make_refine_fn(model: Any, budget: CallBudget, dump_dir: Path | None = None):
    async def _refine(question: str, tried: list[str], weak_hits: list[UnifiedHit]) -> str | None:
        if budget.aborted:
            return None
        weak_titles = "\n".join(f"- {h.title} ({h.origin})" for h in weak_hits[:8]) or "(none)"
        prompt = prompts.QUERY_REFINEMENT_PROMPT.format(
            question=question,
            tried_queries="\n".join(f"- {t}" for t in tried),
            weak_titles=weak_titles,
        )
        payload = await asyncio.to_thread(
            _llm_json,
            model,
            prompt,
            {"refined_query": ""},
            budget,
            stage_tag="query_refinement",
            dump_dir=dump_dir,
        )
        refined = str(payload.get("refined_query") or "").strip()
        return refined or None

    return _refine


def _make_triage_fn(model: Any, budget: CallBudget, dump_dir: Path | None = None):
    async def _triage(
        question: str,
        query: str,
        round_idx: int,
        max_rounds: int,
        hits: list[UnifiedHit],
        read_top_k: int,
    ) -> dict[str, Any]:
        if budget.aborted:
            return {"selected_urls": [], "sufficient": False, "follow_up_queries": []}
        prompt = prompts.SEARCH_TRIAGE_PROMPT.format(
            question=question,
            query=query,
            round_idx=round_idx,
            max_rounds=max_rounds,
            results=_render_hits_for_triage(hits),
            read_top_k=read_top_k,
        )
        payload = await asyncio.to_thread(
            _llm_json,
            model,
            prompt,
            {"selected_urls": [], "sufficient": False, "follow_up_queries": []},
            budget,
            stage_tag="search_triage",
            dump_dir=dump_dir,
        )
        return payload

    return _triage


def _render_hits_for_triage(hits: list[UnifiedHit], max_hits: int = 20) -> str:
    if not hits:
        return "(none)"
    lines: list[str] = []
    for i, h in enumerate(hits[:max_hits], 1):
        snippet = str(h.extra.get("snippet") or h.content or "").replace("\n", " ")
        if len(snippet) > 260:
            snippet = snippet[:260] + "..."
        engine = h.extra.get("engine")
        engine_part = f", engine={engine}" if engine else ""
        lines.append(
            f"[{i}] title={h.title!r}, url={h.url!r}, origin={h.origin}{engine_part}, "
            f"score={h.score:.3f}, snippet={snippet!r}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Stage 7: Portfolio synthesis + Markdown rendering
#
# ONE LLM call. Reads all answers + blindspots + facts and emits a JSON
# portfolio of N candidate optimization directions. The OLD two-call flow
# (FINAL_GUIDANCE_PROMPT + FINAL_EXEC_SUMMARY_PROMPT) and the experimental
# pass were retired in 2026-04-30. The user's request: "a good scientist
# can have a lot of ideas and directions; don't bombard with one bet."
# The artifact IS the portfolio of directions; GEAK uses its own judgment.
# ---------------------------------------------------------------------------


_PORTFOLIO_MIN = 6
_PORTFOLIO_MAX = 9


def _stage7_final_synthesis(
    *,
    model: Any,
    inputs: DRAInputs,
    facts: Facts,
    questions: list[Question],
    answers: list[Answer],
    blindspots: list[BlindSpot],
    budget: CallBudget,
) -> DeepSearchArtifact:
    """Two-call Stage 7:

      Single PORTFOLIO_PROMPT call -> JSON object with `intro`,
      `directions`, `open_measurements`, `rejected_directions`. Each
      direction is a complete idea (mechanism, evidence, target,
      edit_kind, upside, cost, confidence, kill_criterion).

    If the call returns nothing parseable, the deterministic fallback
    builds a portfolio directly from each Answer's status /
    taskgen_implications so the artifact is never empty.
    """
    facts_json = _json(facts.to_dict())
    answers_json = _json([a.to_dict() for a in answers])
    blindspots_json = _json([b.to_dict() for b in blindspots])

    portfolio_prompt = prompts.PORTFOLIO_PROMPT.format(
        facts_json=facts_json,
        answers_json=answers_json,
        blindspots_json=blindspots_json,
        min_directions=_PORTFOLIO_MIN,
        max_directions=_PORTFOLIO_MAX,
    )
    payload = _llm_json(
        model,
        portfolio_prompt,
        fallback={
            "intro": "",
            "directions": [],
            "open_measurements": [],
            "rejected_directions": [],
        },
        budget=budget,
        stage_tag="stage7_portfolio",
        dump_dir=inputs.output_dir,
    )

    intro = str(payload.get("intro", "")).strip()
    directions = _coerce_directions(payload.get("directions") or [])
    open_measurements = _str_list(payload.get("open_measurements"))
    rejected_directions = _str_list(payload.get("rejected_directions"))

    # Salvage path: if the standard parse yielded zero directions, the
    # response was likely a well-formed JSON object whose `directions`
    # array got TRUNCATED mid-object by the model's per-response token
    # cap. Try to recover the well-formed prefix from the dumped raw
    # response. This salvages a 6-9 direction portfolio from what would
    # otherwise be a 0-direction fallback.
    if not directions:
        salvaged = _salvage_truncated_portfolio(inputs.output_dir, "stage7_portfolio")
        if salvaged:
            logger.info(
                "[DRA] Salvaged %d well-formed directions from truncated "
                "Stage 7 response (output cap was hit mid-object)",
                len(salvaged),
            )
            directions = salvaged
            # Try to also recover intro from the salvaged prefix.
            intro_salvaged = _salvage_intro(inputs.output_dir, "stage7_portfolio")
            if intro_salvaged and not intro:
                intro = intro_salvaged

    if not directions:
        logger.warning(
            "[DRA] Stage 7 portfolio call returned 0 directions; "
            "using deterministic fallback from per-answer status"
        )
        intro_fb, directions, open_measurements, rejected_directions = (
            _deterministic_portfolio_from_answers(answers, blindspots, facts)
        )
        if not intro:
            intro = intro_fb

    # Sort by rank_score desc; defensively re-id so positions match output order.
    directions.sort(key=lambda d: d.rank_score, reverse=True)
    for i, d in enumerate(directions, 1):
        if not d.direction_id:
            d.direction_id = f"D{i}"

    return DeepSearchArtifact(
        inputs=inputs.to_dict_for_artifact(),
        facts=facts,
        questions=questions,
        answers=answers,
        blindspots=blindspots,
        intro=intro,
        directions=directions,
        open_measurements=open_measurements,
        rejected_directions=rejected_directions,
    )


def _coerce_directions(raw: list[Any]) -> list[Direction]:
    """Best-effort coerce a list of dict-shaped LLM outputs into Direction.

    Tolerates field-name variants the model sometimes emits (e.g.
    `kill_criteria` vs `kill_criterion`, `cost` vs `implementation_cost`).
    """
    out: list[Direction] = []
    for i, d in enumerate(raw, 1):
        if not isinstance(d, dict):
            continue
        title = str(d.get("title", "")).strip()
        if not title:
            continue
        confidence = str(d.get("confidence", "medium")).strip().lower()
        if confidence not in ("high", "medium", "low"):
            confidence = "medium"
        try:
            rank_score = float(d.get("rank_score", 0.0) or 0.0)
        except (TypeError, ValueError):
            rank_score = 0.0
        out.append(
            Direction(
                direction_id=str(d.get("direction_id") or f"D{i}").strip(),
                title=title,
                bottleneck_addressed=str(d.get("bottleneck_addressed", "")).strip(),
                mechanism=str(d.get("mechanism", "")).strip(),
                evidence=str(d.get("evidence", "")).strip(),
                target=str(d.get("target", "")).strip(),
                edit_kind=str(
                    d.get("edit_kind") or d.get("edit_pattern") or ""
                ).strip(),
                expected_upside=str(d.get("expected_upside", "")).strip(),
                implementation_cost=str(
                    d.get("implementation_cost") or d.get("cost") or ""
                ).strip(),
                confidence=confidence,  # type: ignore[arg-type]
                kill_criterion=str(
                    d.get("kill_criterion") or d.get("kill_criteria") or ""
                ).strip(),
                rank_score=rank_score,
                rationale_for_rank=str(d.get("rationale_for_rank", "")).strip(),
            )
        )
    return out


def _salvage_truncated_portfolio(
    dump_dir: Path | None, stage_tag: str
) -> list[Direction]:
    """Recover well-formed Direction objects from a truncated Stage 7 response.

    The model occasionally hits its per-response output cap mid-object on
    big portfolio prompts. When that happens, the JSON parser fails and
    everything ships empty. This walks the most recent failed-response
    dump for `stage_tag`, brace-matches forward through the `directions`
    array, and yields every Direction object that was emitted COMPLETE
    before the truncation. The trailing partial object is dropped.

    No-op (returns []) if dump_dir is None, the failures dir doesn't
    exist, or no parseable prefix is found.
    """
    if dump_dir is None:
        return []
    failures_dir = Path(dump_dir) / "dra_llm_failures"
    if not failures_dir.is_dir():
        return []
    candidates = sorted(failures_dir.glob(f"{stage_tag}_*.txt"))
    if not candidates:
        return []
    latest = candidates[-1]
    try:
        text = latest.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    # The dump file format is "## stage\n... ## raw response\n<body>".
    body_marker = "## raw response\n"
    body_idx = text.find(body_marker)
    body = text[body_idx + len(body_marker):] if body_idx != -1 else text
    arr_idx = body.find('"directions"')
    if arr_idx == -1:
        return []
    open_idx = body.find("[", arr_idx)
    if open_idx == -1:
        return []
    # Walk the body brace-by-brace to extract complete top-level objects
    # inside the directions array. Be string-aware so braces inside
    # quoted strings don't confuse us.
    out_objs: list[dict[str, Any]] = []
    i = open_idx + 1
    n = len(body)
    while i < n:
        ch = body[i]
        if ch.isspace() or ch == ",":
            i += 1
            continue
        if ch == "]":
            break
        if ch != "{":
            i += 1
            continue
        # Find the matching close brace.
        depth = 0
        in_str = False
        esc = False
        end = -1
        j = i
        while j < n:
            c = body[j]
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = not in_str
            elif not in_str:
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        end = j
                        break
            j += 1
        if end == -1:
            # Truncated mid-object; stop.
            break
        obj_text = body[i:end + 1]
        try:
            out_objs.append(json.loads(obj_text))
        except json.JSONDecodeError:
            pass
        i = end + 1
    return _coerce_directions(out_objs)


def _salvage_intro(dump_dir: Path | None, stage_tag: str) -> str:
    """Recover the `intro` field from a truncated Stage 7 dump."""
    if dump_dir is None:
        return ""
    failures_dir = Path(dump_dir) / "dra_llm_failures"
    if not failures_dir.is_dir():
        return ""
    candidates = sorted(failures_dir.glob(f"{stage_tag}_*.txt"))
    if not candidates:
        return ""
    try:
        body = candidates[-1].read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    # Crude regex find for "intro": "..." (opening quote, content, closing
    # quote not preceded by an escape). Tolerate escaped quotes inside.
    m = re.search(r'"intro"\s*:\s*"((?:[^"\\]|\\.)*)"', body)
    if not m:
        return ""
    return m.group(1).encode("utf-8").decode("unicode_escape", errors="replace").strip()


def _deterministic_portfolio_from_answers(
    answers: list[Answer], blindspots: list[BlindSpot], facts: Facts
) -> tuple[str, list[Direction], list[str], list[str]]:
    """Build a portfolio without any LLM call.

    Used when the Stage 7 LLM call returns nothing parseable; preserves
    the per-answer status the model already committed to during Stages
    4/6 so the artifact never ships completely empty.
    """
    intro = (
        f"Bottleneck: {facts.bottleneck_type or 'unknown'}. "
        "Stage 7 LLM call did not return a parseable portfolio; this is "
        "a deterministic projection of the per-answer status from earlier "
        "stages. Each direction below is one prefer-status answer with its "
        "implementation hint preserved verbatim."
    )
    directions: list[Direction] = []
    rejected: list[str] = []
    open_meas: list[str] = []
    rank = float(len(answers))  # rough ordering preserves first-pass priority
    for a in answers:
        if a.status == "reject":
            rejected.append(_truncate_words(a.answer or a.question, 30))
            continue
        if a.status == "open":
            open_meas.append(_truncate_words(a.taskgen_implications or a.question, 25))
            continue
        if a.status not in ("prefer", "deprioritize"):
            continue
        title = _truncate_words(a.question, 12)
        mechanism = _truncate_words(a.answer or "", 60)
        edit_kind = _truncate_words(a.taskgen_implications or "", 40)
        confidence: DirectionConfidence = (
            "high" if a.status == "prefer" else "medium"
        )
        directions.append(
            Direction(
                direction_id=f"D{len(directions) + 1}",
                title=title,
                mechanism=mechanism,
                target=", ".join(a.affected[:3]),
                edit_kind=edit_kind,
                confidence=confidence,
                rank_score=rank,
                rationale_for_rank="deterministic fallback from Stage 4 status",
            )
        )
        rank -= 1.0
    for b in blindspots:
        if b.follow_up_question:
            open_meas.append(_truncate_words(b.follow_up_question, 25))
    return intro, directions[:_PORTFOLIO_MAX], open_meas[:10], rejected[:10]


def _write_deep_search(artifact: DeepSearchArtifact, out_dir: Path) -> dict[str, Path]:
    md_path = out_dir / "deep_search.md"
    md_path.write_text(_render_deep_search_md(artifact), encoding="utf-8")
    return {"deep_search_md": md_path}


def _search_record(question: str, stage: str, sr: SearchResult) -> dict[str, Any]:
    return {
        "question": question,
        "stage": stage,
        "tried_queries": sr.tried_queries,
        "result_count": len(sr.hits),
        "raw_search_result_count": sr.search_result_count,
        "refinement_count": sr.refinement_count,
        "results": [
            {
                "title": h.title,
                "url": h.url,
                "origin": h.origin,
                "score": h.score,
                "snippet": (h.extra.get("snippet") or h.content or "")[:500],
                "engine": h.extra.get("engine"),
            }
            for h in sr.hits
        ],
    }


def _read_records_from_search_result(question: str, stage: str, sr: SearchResult) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in sr.read_records:
        content = str(rec.get("content") or "")
        out.append(
            {
                "question": question,
                "stage": stage,
                "url": rec.get("url"),
                "read_url": rec.get("read_url"),
                "chars": rec.get("chars"),
                "content": content,
            }
        )
    return out


def _write_search_records(records: list[dict[str, Any]], out_dir: Path, ts: str) -> Path:
    path = out_dir / "deep_search_search_records.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.write(
            json.dumps(
                {
                    "kind": "search_summary",
                    "records": len(records),
                    "total_results": sum(int(r.get("result_count") or 0) for r in records),
                    "ts": ts,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    return path


def _write_read_records(records: list[dict[str, Any]], out_dir: Path, ts: str) -> Path:
    path = out_dir / "deep_search_read_records.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.write(
            json.dumps(
                {
                    "kind": "read_summary",
                    "records": len(records),
                    "total_chars": sum(int(r.get("chars") or 0) for r in records),
                    "ts": ts,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    return path


def _write_synthesis_record(
    artifact: DeepSearchArtifact,
    out_dir: Path,
    stats: RunStats,
    budget: CallBudget,
) -> Path:
    """Write a JSONL record per (question, answer) plus run telemetry."""
    p = out_dir / "deep_search_synth_records.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for a in artifact.answers:
            rec = {
                "question": a.question,
                "answer": a.answer,
                "status": a.status,
                "source_stage": a.source_stage,
                "evidence": [e.to_dict() for e in a.evidence],
                "affected": a.affected,
                "kernel_path": artifact.inputs.get("kernel_path"),
                "bottleneck": artifact.facts.bottleneck_type,
                "ts": artifact.timestamp,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        # Last record: the run-level summary so a consumer can index by run.
        meta = {
            "kind": "run_summary",
            "stats": {
                "questions": stats.questions_asked,
                "blindspot_rounds": stats.blindspot_rounds_run,
                "blindspots_total": stats.blindspots_total,
                "answers_total": stats.answers_total,
                "web_fetches_total": stats.web_fetches_total,
                "page_reads_total": stats.web_fetches_total,
                "refinements_total": stats.refinements_total,
                "aborted_on_budget": stats.aborted_on_budget,
            },
            "budget": budget.summary(),
            "ts": artifact.timestamp,
        }
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    return p


def _render_deep_search_md(artifact: DeepSearchArtifact) -> str:
    """Render the portfolio artifact as Markdown.

    Layout:
      # Deep Search
      _Generated: <ts>_

      ## Research Summary
      <intro paragraph -- what was researched, what kind of bottleneck, ...>

      ## Optimization Directions
      ### D1: <title>
      - **Bottleneck:** ...
      - **Mechanism:** ...
      - **Evidence:** ...
      - **Target:** ...
      - **Edit kind:** ...
      - **Expected upside:** ...
      - **Cost:** ... | **Confidence:** ...
      - **Kill criterion:** ...
      - **Why this rank:** ...

      ## Open Measurements
      ## Rejected Directions
      ## Blindspots
      ## Research Notes (per-question evidence + refinement history)
    """
    lines: list[str] = []
    lines.append("# Deep Search\n")
    lines.append(f"_Generated: {artifact.timestamp}_\n")

    hypotheses = artifact.facts.bottleneck_hypotheses
    if hypotheses:
        lines.append(
            f"## Initial Hypotheses ({len(hypotheses)}, Stage 0 priors, before research)\n"
        )
        lines.append(
            "_DRA's testable beliefs about what is actually slow, formed by "
            "reading the source pack and profile only. The {n}-question "
            "research budget below was allocated across these hypotheses "
            "proportional to `prior_weight`. The Research Summary directly "
            "below is the posterior -- which hypothesis (or combination) "
            "survived the research._\n".format(n=len(artifact.questions))
        )
        for h in hypotheses:
            lines.append(f"### {h.hypothesis_id} (prior_weight = {h.prior_weight:.2f})\n")
            if h.claim:
                lines.append(f"- **Claim:** {h.claim}")
            if h.quantitative_basis:
                lines.append(f"- **Quantitative basis:** {h.quantitative_basis}")
            if h.falsifier_measurement:
                lines.append(f"- **Falsifier:** {h.falsifier_measurement}")
            lines.append("")

    lines.append("## Research Summary\n")
    lines.append((artifact.intro or "_No summary produced._").rstrip() + "\n")

    if artifact.directions:
        lines.append(
            f"## Optimization Directions ({len(artifact.directions)} candidates)\n"
        )
        lines.append(
            "_Ranked by composite score (upside x confidence / cost). The "
            "task generator chooses which to dispatch; each direction is a "
            "complete, independent idea._\n"
        )
        for d in artifact.directions:
            lines.append(f"### {d.direction_id}: {d.title}\n")
            if d.bottleneck_addressed:
                lines.append(f"- **Bottleneck:** {d.bottleneck_addressed}")
            if d.mechanism:
                lines.append(f"- **Mechanism:** {d.mechanism}")
            if d.evidence:
                lines.append(f"- **Evidence:** {d.evidence}")
            if d.target:
                lines.append(f"- **Target:** {d.target}")
            if d.edit_kind:
                lines.append(f"- **Edit kind:** {d.edit_kind}")
            if d.expected_upside:
                lines.append(f"- **Expected upside:** {d.expected_upside}")
            cost_conf_bits = []
            if d.implementation_cost:
                cost_conf_bits.append(f"**Cost:** {d.implementation_cost}")
            if d.confidence:
                cost_conf_bits.append(f"**Confidence:** {d.confidence}")
            if cost_conf_bits:
                lines.append("- " + " | ".join(cost_conf_bits))
            if d.kill_criterion:
                lines.append(f"- **Kill criterion:** {d.kill_criterion}")
            if d.rationale_for_rank:
                lines.append(f"- **Why this rank:** {d.rationale_for_rank}")
            lines.append("")
    else:
        lines.append("## Optimization Directions\n")
        lines.append("_No directions produced._\n")

    if artifact.open_measurements:
        lines.append("## Open Measurements\n")
        lines.append(
            "_Performing these would let the engineering team re-rank or "
            "merge directions._\n"
        )
        for m in artifact.open_measurements:
            lines.append(f"- {m}")
        lines.append("")

    if artifact.rejected_directions:
        lines.append("## Rejected Directions\n")
        lines.append(
            "_Ideas the research ruled out (mechanism doesn't apply, "
            "hardware doesn't support, profile contradicts)._\n"
        )
        for r in artifact.rejected_directions:
            lines.append(f"- {r}")
        lines.append("")

    if artifact.blindspots:
        lines.append("## Blindspots Surfaced\n")
        for b in artifact.blindspots[:10]:
            tag = f"round {b.round}" if b.round else ""
            lines.append(f"- **{b.description}** ({tag}) - {b.why_it_matters}".rstrip())
        lines.append("")

    lines.append("## Research Notes\n")
    lines.append(
        "_Per-question evidence, citations, and refinement history. "
        "Useful for auditing how each direction above was derived._\n"
    )
    for a in artifact.answers[:12]:
        lines.append(f"### Q ({a.source_stage}, status={a.status}): {a.question}")
        lines.append("")
        # Demote any ## / ### headers in the model's answer text so they
        # don't bleed through as top-level Markdown sections of the artifact.
        ans_text = re.sub(r"(?m)^(#{2,3})(\s)", r"#####\2", _truncate_words(a.answer, 140))
        lines.append(ans_text)
        if a.affected:
            lines.append(f"\n**Affected:** {', '.join(a.affected)}")
        if a.evidence:
            ev_lines = []
            for ev in a.evidence[:5]:
                if ev.url:
                    ev_lines.append(f"- [{ev.source_type}] {ev.title} - {ev.url}")
                else:
                    ev_lines.append(f"- [{ev.source_type}] {ev.title} ({ev.chunk_id})")
            lines.append("\n**References consulted:**")
            lines.extend(ev_lines)
        if a.refinement_history and len(a.refinement_history) > 1:
            lines.append(f"\n**Search history:** {' -> '.join(a.refinement_history)}")
        if a.taskgen_implications:
            lines.append(f"\n**Task-gen implication:** {a.taskgen_implications}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _truncate_words(text: str, max_words: int) -> str:
    words = text.strip().split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words]).rstrip() + " ..."


# ---------------------------------------------------------------------------
# Per-question synthesis (shared between Stage 4 and Stage 6)
# ---------------------------------------------------------------------------


_FULL_SOURCE_PACK_BUDGET_CHARS = 80_000


def _synthesize_one(
    *,
    model: Any,
    facts: Facts,
    question: str,
    hits: list[UnifiedHit],
    prior_run_ctx: str,
    source_stage: str,
    refinement_history: list[str],
    cfg: DRAConfig,
    budget: CallBudget,
    source_pack_text: str = "",
    affected_hint: list[str] | None = None,
    dump_dir: Path | None = None,
) -> Answer:
    if budget.aborted:
        return _placeholder_answer(question, source_stage)
    # Source-pack delivery: ship the WHOLE pack when it fits in a sensible
    # input-token budget. The packs we see in practice (single-kernel repos)
    # are 15-40 KB, well under the threshold, so the synthesizer always sees
    # the full code -- no chance of a routing-bias miss like the "wrapper
    # not inspected" blindspot. Only fall back to the keyword-overlap slicer
    # for unusually large packs (multi-kernel repos), where the full pack
    # would blow input-token budget across 28 per-question calls.
    local_code = ""
    if source_pack_text:
        if len(source_pack_text) <= _FULL_SOURCE_PACK_BUDGET_CHARS:
            local_code = source_pack_text
        else:
            local_code = select_local_code_chunks(
                source_pack_text,
                question,
                affected=affected_hint,
                extra_terms=facts.likely_targets,
            )
    prompt = prompts.PER_QUESTION_SYNTH_PROMPT.format(
        question=question,
        local_code=local_code or "(no local source pack available)",
        facts_json=_json(facts.to_dict()),
        kb_chunks=_render_unified_hits_for_prompt(hits) or "(no open-search results retrieved)",
        prior_run_context=prior_run_ctx or "(none)",
    )
    payload = _llm_json(
        model,
        prompt,
        fallback={},
        budget=budget,
        stage_tag=f"per_question_synth__{source_stage}",
        dump_dir=dump_dir,
    )
    status = payload.get("status", "open")
    if status not in ("prefer", "deprioritize", "reject", "open"):
        status = "open"

    evidence_list = _coerce_evidence(payload.get("evidence"), hits)
    answer_text = str(payload.get("answer", "")).strip() or "(no answer produced)"

    # Confabulation guard: if the model claims status=open but produced a long
    # answer with no real evidence and no local-source citation, the answer
    # is almost certainly padded generic-GPU-folklore. The prompt asks for a
    # short "I don't know, look at file X" exit in that case; we enforce it
    # by truncating the body and surfacing the model's own taskgen
    # implications. This keeps downstream consumers from being misled by
    # confident-sounding but unanchored prose.
    answer_text = _truncate_open_answer_if_unanchored(
        answer=answer_text,
        status=status,
        evidence_list=evidence_list,
        source_pack_text=source_pack_text,
    )

    return Answer(
        question=question,
        answer=answer_text,
        evidence=evidence_list,
        affected=_str_list(payload.get("affected")),
        taskgen_implications=str(payload.get("taskgen_implications", "")).strip(),
        status=status,
        source_stage=source_stage,
        refinement_history=list(refinement_history),
    )


# Hard cap on a status=open answer that has no evidence and no local
# citation. The prompt asks for ~50 words; we allow ~80 to leave headroom
# for natural variance, but anything beyond that gets truncated.
_OPEN_ANSWER_WORD_CAP = 80


def _truncate_open_answer_if_unanchored(
    *,
    answer: str,
    status: str,
    evidence_list: list[EvidenceCite],
    source_pack_text: str,
) -> str:
    """Truncate long status=open answers that don't cite any local file.

    Heuristic for "anchored": either ``evidence_list`` is non-empty, or the
    answer body mentions a file path that appears in the source pack. We use
    a simple substring check against fenced file paths (``src/foo.hip``-style
    or ``foo.py``-style references).
    """
    if status != "open":
        return answer
    if evidence_list:
        return answer
    word_count = len(answer.split())
    if word_count <= _OPEN_ANSWER_WORD_CAP:
        return answer
    # Look for any source-pack file path mentioned in the answer body.
    if source_pack_text:
        # Scan for "## <Label>: `<rel_path>`" headers in the pack and check
        # whether the answer mentions the rel_path. Quick + robust enough.
        for m in re.finditer(r"^## [^:\n]+: `([^`]+)`", source_pack_text, re.MULTILINE):
            rel = m.group(1).strip()
            # File-path-shaped tokens: must be moderately specific.
            if len(rel) >= 6 and rel in answer:
                return answer
    # Unanchored: truncate to the first sentence (or two) up to the cap.
    truncated = " ".join(answer.split()[:_OPEN_ANSWER_WORD_CAP])
    # End on a sentence boundary if there's one in the truncation window.
    last_period = max(truncated.rfind(". "), truncated.rfind(".\n"))
    if last_period >= 40:
        truncated = truncated[: last_period + 1]
    return (
        truncated.rstrip(".") + ". (truncated: status=open with no local citation;"
        " see taskgen_implications for the concrete next step)"
    )


def _placeholder_answer(question: str, source_stage: str) -> Answer:
    return Answer(
        question=question,
        answer="(skipped: DRA budget exceeded)",
        evidence=[],
        affected=[],
        taskgen_implications="",
        status="open",
        source_stage=source_stage,
    )


def _coerce_evidence(raw: Any, hits: list[UnifiedHit]) -> list[EvidenceCite]:
    """Normalize an optional legacy ``evidence`` field into ``list[EvidenceCite]``.

    Current prompts no longer ask for citation lists; search/read traces are
    written separately. This helper remains for old model outputs and tests, but
    it no longer fabricates citations from retrieved hits.

    Post-processing: when a cite carries a URL or chunk_id that matches one
    of the actual hits, we OVERRIDE the model's stated ``source_type`` with
    the adapter's recorded ``origin``. This stops the LLM from mislabeling
    e.g. a ``web_search`` Google-SERP result as ``web_rocm_docs`` just because
    the URL happens to contain ``rocm.docs.amd.com``.
    """
    # Build a URL/chunk-id -> hit lookup so we can correct mislabeled origins.
    by_url: dict[str, UnifiedHit] = {}
    by_chunk: dict[str, UnifiedHit] = {}
    for h in hits:
        if h.url:
            by_url[h.url] = h
        if h.chunk_id:
            by_chunk[h.chunk_id] = h

    out: list[EvidenceCite] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                url = str(item.get("url") or "")
                chunk_id = str(item.get("chunk_id") or "")
                # Origin authority order: url match > chunk_id match > model claim
                authoritative = by_url.get(url) or by_chunk.get(chunk_id)
                source_type = (
                    authoritative.origin
                    if authoritative is not None
                    else str(item.get("source_type") or "web_search")
                )
                out.append(
                    EvidenceCite(
                        source_type=source_type,
                        title=str(item.get("title") or "")[:240],
                        url=url,
                        chunk_id=chunk_id,
                        snippet=str(item.get("snippet") or "")[:400],
                        score=float(item.get("score") or 0.0),
                    )
                )
            elif isinstance(item, str) and item.strip():
                out.append(EvidenceCite(source_type="web_search", title=item.strip()[:240]))
    if out:
        return out
    return []


def _render_unified_hits_for_prompt(hits: list[UnifiedHit], max_chunk_chars: int = 1800) -> str:
    """Render hits compactly for inclusion in a synthesis prompt.

    The synthesizer needs stable handles for inline references and search traces,
    so we lead each item with [N] {origin} {title} (url|chunk_id).
    """
    if not hits:
        return ""
    parts: list[str] = []
    for i, h in enumerate(hits, 1):
        ref = h.url or h.chunk_id or h.title
        body = h.content or ""
        if len(body) > max_chunk_chars:
            body = body[:max_chunk_chars] + " ...[truncated]"
        parts.append(
            f"### [{i}] {h.origin} | {h.title} | {ref} (score={h.score:.3f})\n{body}"
        )
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------


def _llm_json(
    model: Any,
    prompt: str,
    fallback: dict[str, Any],
    budget: CallBudget,
    *,
    stage_tag: str = "unknown",
    dump_dir: Path | None = None,
) -> dict[str, Any]:
    """Issue a single LLM call expecting exactly one JSON object back.

    Bumps the global call budget. Returns ``fallback`` on any failure or
    when budget is already exceeded.

    On parse failure, an LLM-driven repair pass is attempted. If both fail
    AND ``dump_dir`` is provided, the raw response (and the failed repair
    attempt, if any) are dumped to ``dump_dir/dra_llm_failures/<stage_tag>_<ts>.txt``
    so the silent-failure shape can be diagnosed instead of just losing
    the stage.
    """
    if budget.aborted:
        return dict(fallback)
    budget.record("llm")
    try:
        response = model.query(
            [
                {"role": "system", "content": "Return exactly one valid JSON object and nothing else."},
                {"role": "user", "content": prompt},
            ]
        )
    except Exception as exc:
        logger.warning("[DRA] LLM call failed (%s): %s", stage_tag, exc)
        return dict(fallback)

    content = (response or {}).get("content", "") if isinstance(response, dict) else ""
    if not isinstance(content, str) or not content.strip():
        logger.warning("[DRA] LLM returned empty content (%s)", stage_tag)
        return dict(fallback)

    parsed = _parse_json_object(content)
    if parsed is None:
        logger.warning(
            "[DRA] LLM did not return one exact JSON object (stage=%s len=%d); attempting repair",
            stage_tag,
            len(content),
        )
        parsed = _repair_json_object(model, content, fallback, budget)
        if parsed is None:
            _dump_failed_response(dump_dir, stage_tag, prompt, content)
            return dict(fallback)
    return parsed


def _dump_failed_response(
    dump_dir: Path | None,
    stage_tag: str,
    prompt: str,
    raw_response: str,
) -> None:
    """Persist a failed LLM response so a human can see what shape the model
    actually returned. Cheap forensic trail; never raises.
    """
    if dump_dir is None:
        return
    try:
        out = Path(dump_dir) / "dra_llm_failures"
        out.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        path = out / f"{stage_tag}_{ts}.txt"
        path.write_text(
            "## stage\n"
            f"{stage_tag}\n\n"
            "## prompt (truncated to 8000 chars)\n"
            f"{prompt[:8000]}\n\n"
            "## raw response\n"
            f"{raw_response}\n",
            encoding="utf-8",
        )
        logger.warning("[DRA] dumped failed response to %s", path)
    except Exception as exc:
        logger.debug("[DRA] failed to dump LLM response: %s", exc)


def _parse_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from common model response shapes.

    Prefer exact JSON, but also accept fenced or balanced JSON object snippets.
    The prompts remain strict; this parser exists so a harmless Markdown wrapper
    does not erase an entire DRA stage.
    """
    text = text.strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    if text.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", text)
        stripped = re.sub(r"\s*```\s*$", "", stripped)
        try:
            parsed = json.loads(stripped)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass
    for candidate in _balanced_json_object_candidates(text):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _balanced_json_object_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    start: int | None = None
    depth = 0
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start : i + 1])
                start = None
    return candidates


def _repair_json_object(
    model: Any,
    content: str,
    fallback: dict[str, Any],
    budget: CallBudget,
) -> dict[str, Any] | None:
    """Ask the model to convert its own malformed response into exact JSON.

    This keeps the main prompt strict while avoiding total stage loss when the
    model emits useful content with a preamble or Markdown wrapper.
    """
    if budget.aborted:
        return None
    budget.record("llm")
    repair_prompt = (
        "Convert the following response into exactly one valid JSON object for the "
        "same requested keys. Preserve the substantive content. Output JSON only.\n\n"
        "Response:\n"
        f"{content[:20000]}"
    )
    try:
        response = model.query(
            [
                {"role": "system", "content": "Return exactly one valid JSON object and nothing else."},
                {"role": "user", "content": repair_prompt},
            ]
        )
    except Exception as exc:
        logger.warning("[DRA] LLM JSON repair failed: %s", exc)
        return None
    repaired = (response or {}).get("content", "") if isinstance(response, dict) else ""
    parsed = _parse_json_object(repaired) if isinstance(repaired, str) else None
    if parsed is None:
        logger.warning("[DRA] LLM JSON repair still failed (len=%d)", len(repaired or ""))
        return None
    # If the stage expected a key like "questions", returning some other object
    # is worse than falling back visibly.
    if fallback and not any(k in parsed for k in fallback):
        return None
    return parsed


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------


def _facts_from_payload(payload: dict[str, Any]) -> Facts:
    return Facts(
        kernel_language=str(payload.get("kernel_language", "unknown")),
        kernel_backend=str(payload.get("kernel_backend", "unknown")),
        bottleneck_type=str(payload.get("bottleneck_type", "unknown")),
        bottleneck_hypotheses=_hypotheses_from_payload(payload),
        hot_kernels=[h for h in (payload.get("hot_kernels") or []) if isinstance(h, dict)],
        benchmark_contract=str(payload.get("benchmark_contract", "")),
        correctness_constraints=_str_list(payload.get("correctness_constraints")),
        prior_successes=_str_list(payload.get("prior_successes")),
        prior_failures=_str_list(payload.get("prior_failures")),
        likely_targets=_clean_likely_targets(payload.get("likely_targets")),
        notes=str(payload.get("notes", "")),
    )


def _persist_facts(facts: Facts, out_dir: Path | None) -> None:
    """Write the Stage-0 Facts (including hypotheses) to facts.json."""
    if out_dir is None:
        return
    try:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "facts.json").write_text(
            json.dumps(facts.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("[DRA] failed to persist facts.json: %s", exc)


def _hypotheses_from_payload(payload: dict[str, Any]) -> list[BottleneckHypothesis]:
    """Tolerant parser for the Stage-0 hypotheses list.

    Accepts:
      - new plural form: payload["bottleneck_hypotheses"] = [ {...}, {...} ]
      - old singular form: payload["bottleneck_hypothesis"] = {...} (with
        possibly a `competing_hypotheses: [str]` field). Upgrades singular
        + competing strings into a list of structured hypotheses, with the
        leading hypothesis at H1 (weight 0.6) and each competing string
        as H{n} (weight equal-share of the remaining 0.4).
      - string fallback: payload["bottleneck_hypothesis"] = "claim text"
        becomes a single hypothesis H1 with weight 1.0.

    Always assigns hypothesis_id "H1", "H2", ... in input order and
    normalizes weights to sum to 1.0 if the model returned weights that
    do not sum (or returned no weights at all).
    """
    raw: list[Any] = []

    plural = payload.get("bottleneck_hypotheses")
    if isinstance(plural, list) and plural:
        raw = list(plural)

    if not raw:
        singular = payload.get("bottleneck_hypothesis")
        if isinstance(singular, dict):
            raw = [singular]
            for ch in _str_list(singular.get("competing_hypotheses"))[:3]:
                raw.append({"claim": ch})
        elif isinstance(singular, str) and singular.strip():
            raw = [{"claim": singular.strip()}]

    out: list[BottleneckHypothesis] = []
    for item in raw[:4]:  # cap at 4 hypotheses
        if isinstance(item, dict):
            out.append(BottleneckHypothesis(
                claim=str(item.get("claim", "")).strip(),
                quantitative_basis=str(item.get("quantitative_basis", "")).strip(),
                falsifier_measurement=str(item.get("falsifier_measurement", "")).strip(),
                prior_weight=_safe_float(item.get("prior_weight")),
            ))
        elif isinstance(item, str) and item.strip():
            out.append(BottleneckHypothesis(claim=item.strip()))

    out = [h for h in out if h.claim]

    if out:
        # Normalize weights to sum to 1; if the model emitted no weights at
        # all, fall back to a geometric default (0.5, 0.25, 0.15, 0.1) so
        # downstream allocation still has a signal.
        total = sum(h.prior_weight for h in out)
        if total > 0:
            for h in out:
                h.prior_weight = h.prior_weight / total
        else:
            defaults = [0.5, 0.25, 0.15, 0.1][:len(out)]
            d_total = sum(defaults)
            for h, d in zip(out, defaults):
                h.prior_weight = d / d_total

        # Sort by prior_weight desc, then re-assign hypothesis_id H1.. in order.
        out.sort(key=lambda h: h.prior_weight, reverse=True)
        for i, h in enumerate(out, start=1):
            h.hypothesis_id = f"H{i}"
    return out


def _safe_float(v: Any) -> float:
    try:
        return float(v) if v is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _str_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        out: list[str] = []
        for v in value:
            if v is None:
                continue
            if isinstance(v, dict):
                # Compact dict-shaped items into one short line so callers
                # that expect list[str] keep working when the model emits
                # small structured records by mistake.
                bits = [f"{k}: {v[k]}" for k in v if isinstance(v[k], (str, int, float))]
                out.append(_truncate_words(" | ".join(bits) or json.dumps(v, ensure_ascii=False), 60))
            else:
                out.append(str(v))
        return out
    return []


def _clean_likely_targets(value: Any) -> list[str]:
    out: list[str] = []
    for item in _str_list(value):
        s = item.strip()
        low = s.lower()
        if not s or "bet" in low or s in {"-", "*"}:
            continue
        if not any(tok in s for tok in ("/", ".", "_")) and low in {
            "kernel",
            "wrapper",
            "source",
            "task",
            "implementation",
        }:
            continue
        out.append(s)
    return out


def _json(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError):
        return json.dumps(str(obj))


def _short_id() -> str:
    return f"ed-{uuid.uuid4().hex[:6]}"
