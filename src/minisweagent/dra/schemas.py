"""Data schemas for DRA (Deep Research Artifact) generation.

The single output artifact is `DeepSearchArtifact`, a portfolio of
`Direction` objects rendered to deep_search.md. Each Direction is a
complete candidate optimization idea (mechanism, evidence, target,
edit hint, upside, cost, confidence, kill criterion). The artifact is
NOT a single convergent thesis -- the engineering team picks which
directions to pursue.

Intermediate types (Question, Answer, BlindSpot) are passed between
stages of the runner and are not persisted as standalone artifacts.
The task generator consumes Markdown; JSONL traces are kept only for
audit/debugging.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# Recommended status that the task generator can act on directly.
# These are the only signals the downstream prompt needs to interpret.
AnswerStatus = Literal["prefer", "deprioritize", "reject", "open"]


# ---------------------------------------------------------------------------
# Stage 0 output: structured facts extracted from inputs
# ---------------------------------------------------------------------------


@dataclass
class BottleneckHypothesis:
    """One testable prior about what dominates the kernel's latency.

    Stage 0 emits a LIST of these (2-4) ranked by `prior_weight`. The
    research pipeline tests ALL of them, not just the leading one --
    competing hypotheses are first-class and get question budget
    proportional to their prior_weight, not dismissed pre-emptively.

    Naming convention: hypothesis_id is "H1", "H2", "H3", ... in
    descending prior_weight order. Questions in Stages 1+2 reference
    these IDs so the engineering team can trace which hypothesis each
    question tests.
    """

    hypothesis_id: str = ""  # "H1", "H2", ... in descending prior_weight order
    claim: str = ""  # one-line testable assertion of what dominates latency
    quantitative_basis: str = ""  # the profile numbers backing the claim
    falsifier_measurement: str = ""  # one rocprof/print that would refute
    prior_weight: float = 0.0  # 0-1, must sum to 1 across all hypotheses

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Facts:
    """Compact structured view of the run context (Stage 0 output)."""

    kernel_language: str = "unknown"
    kernel_backend: str = "unknown"
    bottleneck_type: str = "unknown"
    bottleneck_hypotheses: list[BottleneckHypothesis] = field(default_factory=list)
    hot_kernels: list[dict[str, Any]] = field(default_factory=list)
    benchmark_contract: str = ""
    correctness_constraints: list[str] = field(default_factory=list)
    prior_successes: list[str] = field(default_factory=list)
    prior_failures: list[str] = field(default_factory=list)
    likely_targets: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Stage 1/2 outputs: questions
# ---------------------------------------------------------------------------


@dataclass
class Question:
    """A candidate research question (Stage 1) with ranking (Stage 2).

    Every question goes through the same web-grounded research pipeline in
    Stage 3+4: SERP search -> triage -> page reads -> synthesis with the
    source pack as grounding context. The older ``needs_web`` routing was
    retired in 2026-04 because it fragmented answers without saving budget
    in practice -- the synthesizer was already reading the source pack on
    every call, so a separate "local-only" branch was duplicating work.
    """

    question: str
    search_queries: list[str] = field(default_factory=list)
    rationale: str = ""
    tests_hypothesis: str = ""  # which Stage-0 hypothesis ID(s) this question tests: "H1", "H2+H3", "cross_cutting", ""
    decision_impact: int = 0  # 0-10
    actionability: int = 0  # 0-10
    kernel_relevance: int = 0  # 0-10
    novelty: int = 0  # 0-10 -- reward questions requiring recent literature
    rank_score: float = 0.0  # composite ranking score (computed in Stage 2)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Stage 4 output: per-question structured answer
# ---------------------------------------------------------------------------


@dataclass
class EvidenceCite:
    """A single cited source backing an answer claim.

    Replaces the old free-form ``evidence: list[str]`` so that downstream
    consumers (task generator, RAG-write step, future de-dup) can reason about
    where each claim actually came from.
    """

    source_type: str  # "kb" | "web_search" | "web_arxiv" | "web_github" | "web_rocm_docs" | "web_hn" | "facts" | "prior_run"
    title: str = ""
    url: str = ""  # populated for web_* origins; empty for KB chunks
    chunk_id: str = ""  # populated for KB chunks; empty for web_* origins
    snippet: str = ""  # short excerpt (<= ~400 chars)
    score: float = 0.0  # retriever / search score (origin-dependent scale)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Answer:
    """Structured per-question synthesis (Stage 4 / Stage 6 output)."""

    question: str
    answer: str
    # Structured citations replacing the old free-form list[str]. Old runs
    # produced strings like "kb://Section (score=0.5)" -- new runs produce
    # EvidenceCite objects with source_type, url/chunk_id, snippet, score.
    evidence: list[EvidenceCite] = field(default_factory=list)
    affected: list[str] = field(default_factory=list)
    taskgen_implications: str = ""
    status: AnswerStatus = "open"
    source_stage: str = "first_pass"  # "first_pass" | "second_pass" | "second_pass_round_N"
    refinement_history: list[str] = field(default_factory=list)  # query refinement chain

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "evidence": [e.to_dict() for e in self.evidence],
            "affected": self.affected,
            "taskgen_implications": self.taskgen_implications,
            "status": self.status,
            "source_stage": self.source_stage,
            "refinement_history": self.refinement_history,
        }


# ---------------------------------------------------------------------------
# Stage 5 output: blindspot critique
# ---------------------------------------------------------------------------


@dataclass
class BlindSpot:
    """A weakly-supported assumption or unexplored area surfaced by the critique."""

    description: str
    why_it_matters: str = ""
    follow_up_question: str = ""
    round: int = 1  # which blindspot round produced this (1, 2, 3, ...)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Stage 7 final artifact
#
# The artifact is a PORTFOLIO of N candidate optimization directions ranked
# by composite score (upside x confidence / cost). It is NOT a single
# convergent thesis. A good kernel scientist hands the engineering team
# many promising ideas; the engineering team (in our case GEAK's task
# generator + sub-agents) picks which ones to try.
# ---------------------------------------------------------------------------


# Confidence the model assigns to a direction. "high" means mechanism-locked
# from local code + cited literature; "medium" means the mechanism is sound
# but a measurement is needed; "low" means it's a speculative bet on a
# hypothesis the model couldn't fully verify but still wants to surface.
DirectionConfidence = Literal["high", "medium", "low"]


@dataclass
class Direction:
    """One candidate optimization direction in the deep_search.md portfolio.

    Each direction is a complete idea: the bottleneck it addresses, the
    mechanism, the supporting evidence (cited inline), the file/function
    target, the kind of edit, expected upside, cost, confidence, and the
    one thing that would falsify it. Crucially, no embedded code blocks --
    the artifact is ideas and direction, not implementation.
    """

    direction_id: str  # short stable id like "D1", "D2"
    title: str  # one-line headline (under ~12 words)

    bottleneck_addressed: str = ""  # which profile fact this attacks
    mechanism: str = ""  # how it wins, in NL (under ~80 words)
    evidence: str = ""  # cited inline (paper / doc / local code), NL
    target: str = ""  # file/function the patch would touch
    edit_kind: str = ""  # NL hint at the kind of edit, NOT code

    expected_upside: str = ""  # qualitative or quantitative
    implementation_cost: str = ""  # e.g. "small (~1 day)" / "medium" / "large"
    confidence: DirectionConfidence = "medium"

    kill_criterion: str = ""  # the single measurement / fact that falsifies
    rank_score: float = 0.0  # composite ranking score
    rationale_for_rank: str = ""  # one sentence on why this is at this rank

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DeepSearchArtifact:
    """Final research artifact rendered to deep_search.md.

    The portfolio of `directions` IS the artifact. The convergent-thesis /
    Bottom Line / prefer-first / orthogonal-alternatives split is gone --
    that was a forced single-bet framing the user explicitly pushed back on.
    The intro section is a short prose summary of what was researched and
    what kind of bottleneck this kernel has; everything actionable lives
    in the directions list.
    """

    timestamp: str = field(default_factory=_now_iso)
    inputs: dict[str, Any] = field(default_factory=dict)
    facts: Facts = field(default_factory=Facts)
    questions: list[Question] = field(default_factory=list)
    answers: list[Answer] = field(default_factory=list)
    blindspots: list[BlindSpot] = field(default_factory=list)

    intro: str = ""  # short prose summary; NOT a Bottom Line / single bet
    directions: list[Direction] = field(default_factory=list)
    open_measurements: list[str] = field(default_factory=list)  # what to measure to refine ranks
    rejected_directions: list[str] = field(default_factory=list)  # ideas explicitly ruled out

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "inputs": self.inputs,
            "facts": self.facts.to_dict(),
            "questions": [q.to_dict() for q in self.questions],
            "answers": [a.to_dict() for a in self.answers],
            "blindspots": [b.to_dict() for b in self.blindspots],
            "intro": self.intro,
            "directions": [d.to_dict() for d in self.directions],
            "open_measurements": self.open_measurements,
            "rejected_directions": self.rejected_directions,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, default=str)
