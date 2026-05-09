"""Schema round-trip tests for the new DRA structured citation shape."""
from __future__ import annotations

import json

from minisweagent.dra.schemas import (
    Answer,
    BlindSpot,
    DeepSearchArtifact,
    Direction,
    EvidenceCite,
    Facts,
    Question,
)


def test_evidence_cite_round_trip():
    e = EvidenceCite(
        source_type="web_arxiv",
        title="Sample paper",
        url="https://arxiv.org/abs/1234.5678",
        snippet="abs",
        score=0.42,
    )
    d = e.to_dict()
    assert d["source_type"] == "web_arxiv"
    assert d["url"].startswith("https://arxiv.org/")
    # Must be JSON-serializable
    assert json.loads(json.dumps(d)) == d


def test_answer_with_structured_evidence():
    a = Answer(
        question="why is knn slow?",
        answer="memory pressure on heap",
        evidence=[
            EvidenceCite(source_type="kb", title="HIP heap", chunk_id="amd/heap"),
            EvidenceCite(source_type="web_github", title="rocPRIM/knn.cu", url="https://github.com/AMDResearch/rocPRIM/..."),
            EvidenceCite(source_type="web_arxiv", title="GPU sort", url="https://arxiv.org/abs/2102.00001"),
            EvidenceCite(source_type="web_rocm_docs", title="kernel_language.html", url="https://rocm.docs.amd.com/.../kernel_language.html"),
        ],
        affected=["src/knn_kernel.hip"],
        taskgen_implications="Investigate LDS-backed heap.",
        status="prefer",
        source_stage="first_pass",
        refinement_history=["original q", "refined q"],
    )
    d = a.to_dict()
    # Round-trips cleanly
    text = json.dumps(d)
    parsed = json.loads(text)
    assert parsed["status"] == "prefer"
    assert len(parsed["evidence"]) == 4
    assert {e["source_type"] for e in parsed["evidence"]} == {
        "kb",
        "web_github",
        "web_arxiv",
        "web_rocm_docs",
    }
    assert parsed["refinement_history"][-1] == "refined q"


def test_blindspot_carries_round():
    b = BlindSpot(description="x", why_it_matters="y", follow_up_question="z?", round=2)
    assert b.to_dict()["round"] == 2


def test_deep_search_artifact_serializes_with_portfolio():
    """The new artifact is a portfolio of Direction objects, not a single
    Bottom Line. This test exercises the round-trip through the new schema.
    """
    artifact = DeepSearchArtifact(
        inputs={"kernel_path": "/k.py"},
        facts=Facts(bottleneck_type="compute"),
        questions=[Question(question="q1", rank_score=10.0)],
        answers=[
            Answer(
                question="q1",
                answer="a",
                evidence=[
                    EvidenceCite(source_type="kb", title="t", chunk_id="x"),
                ],
                status="open",
                source_stage="first_pass",
            )
        ],
        blindspots=[BlindSpot(description="bs", round=1)],
        intro="Latency-bound MoE+MXFP4 kernel; 8 candidate directions follow.",
        directions=[
            Direction(
                direction_id="D1",
                title="Fuse upstream sort into single Triton kernel",
                bottleneck_addressed="68% of runtime in rocPRIM sort kernels",
                mechanism="Counting sort in LDS replaces 5 GPU launches with 1",
                evidence="kernel.py: sorted_ids.shape[0] <= 1024; AMD CDNA4 ISA Reference",
                target="kernel.py wrapper",
                edit_kind="add a tl.sort kernel before the existing fused kernel",
                expected_upside="~3x on dominant configs",
                implementation_cost="small (~1 day)",
                confidence="high",
                kill_criterion="if rocprof shows sort kernel outside timed region",
                rank_score=8.5,
                rationale_for_rank="highest mechanism-locked upside",
            ),
            Direction(
                direction_id="D2",
                title="Reorder grid for L2 reuse on scale gather",
                bottleneck_addressed="8.9% L2 hit rate on data that fits in L2",
                mechanism="Group consecutive blocks to share scale cache lines",
                target="_fused_dynamic_mxfp4_quant_moe_sort_kernel",
                edit_kind="change the program-id to block-coordinate mapping",
                expected_upside="~1.3x on configs where Triton kernel dominates",
                implementation_cost="small",
                confidence="medium",
                kill_criterion="if L2 hit rate stays under 30% after reorder",
                rank_score=4.2,
                rationale_for_rank="lower upside but cheap and orthogonal to D1",
            ),
        ],
        open_measurements=[
            "rocprof to confirm whether sort kernels are in the timed region",
        ],
        rejected_directions=[
            "HIP graphs: rocPRIM dynamic dispatch breaks stream capture",
        ],
    )
    s = artifact.to_json()
    parsed = json.loads(s)
    assert parsed["answers"][0]["evidence"][0]["source_type"] == "kb"
    assert parsed["blindspots"][0]["round"] == 1
    # Portfolio fields round-trip cleanly
    assert parsed["intro"].startswith("Latency-bound")
    assert len(parsed["directions"]) == 2
    assert parsed["directions"][0]["direction_id"] == "D1"
    assert parsed["directions"][0]["confidence"] == "high"
    assert parsed["directions"][0]["rank_score"] == 8.5
    assert parsed["open_measurements"][0].startswith("rocprof")
    assert "HIP graphs" in parsed["rejected_directions"][0]
