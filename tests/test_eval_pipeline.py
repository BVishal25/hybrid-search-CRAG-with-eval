"""Automated EDD unit tests and CI/CD regression gates for Hybrid Search CRAG."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

from hybrid_search_crag import agent
from hybrid_search_crag.eval.dataset import (
    EvalThresholds,
    GoldenTestCase,
    load_golden_dataset,
)
from hybrid_search_crag.eval.langfuse_tracker import LangfuseTracker
from hybrid_search_crag.eval.metrics import (
    compute_context_precision,
    compute_context_recall,
    compute_faithfulness,
    compute_task_completion,
    compute_tool_selection_accuracy,
    score_case,
)
from hybrid_search_crag.eval.runner import (
    ExperimentConfig,
    normalize_query_text,
    run_experiment,
)


def test_golden_dataset_has_required_coverage() -> None:
    ds = load_golden_dataset()
    assert len(ds.cases) >= 50
    ids = [c.id for c in ds.cases]
    assert len(ids) == len(set(ids))

    categories = {c.category for c in ds.cases}
    assert categories == {
        "in_corpus_exact_id",
        "in_corpus_semantic",
        "multi_chunk_or_rerank_trap",
        "logged_failure_scanned_pdf",
        "logged_failure_encoding_and_ocr",
        "web_fallback_out_of_corpus",
        "adversarial_unanswerable",
    }

    logged_failures = [c for c in ds.cases if c.is_logged_failure]
    assert len(logged_failures) >= 10
    assert all(c.query.strip() and c.expected_answer.strip() for c in ds.cases)


def test_normalize_query_text_expands_abbreviations() -> None:
    expanded = normalize_query_text("TN VAT e-pymnt mandte 2 cr rule 23 effctive dt?")
    low = expanded.lower()
    assert "tamil nadu" in low
    assert "electronic payment" in low
    assert "mandate" in low
    assert "two crores" in low
    assert "effective" in low
    assert "date" in low


def test_metrics_scoring_behaviors() -> None:
    in_corpus_case = GoldenTestCase(
        id="UNIT-1",
        category="in_corpus_exact_id",
        query="What is the VAT threshold under rule 23?",
        expected_answer="Two crores of rupees.",
        expected_sources=["gaz_66_25_3_2014.pdf"],
        expected_evidence_phrases=["two crores of rupees", "electronic payment"],
        expected_confidence="CORRECT",
        acceptable_confidences=["CORRECT"],
        expected_tools=["search_knowledge_base"],
        required_answer_facts=["two crores", "electronic payment"],
        forbidden_hallucinations=["50 lakhs"],
    )

    retrieved = [
        {
            "source": "gaz_66_25_3_2014.pdf",
            "text": "Dealers whose turnover exceeds two crores of rupees shall make electronic payment.",
        }
    ]
    cp = compute_context_precision(retrieved, [retrieved[0]["text"]], in_corpus_case)
    cr = compute_context_recall(retrieved, [retrieved[0]["text"]], False, in_corpus_case)
    faith = compute_faithfulness(
        "Dealers whose turnover exceeds two crores of rupees must make electronic payment.",
        [retrieved[0]["text"]],
        in_corpus_case,
    )
    tool_acc = compute_tool_selection_accuracy(
        ["search_knowledge_base"], "CORRECT", in_corpus_case
    )
    task_comp = compute_task_completion(
        "Dealers whose turnover exceeds two crores of rupees must make electronic payment.",
        faith,
        tool_acc,
        in_corpus_case,
    )
    assert cp == 1.0
    assert cr == 1.0
    assert faith >= 0.85
    assert tool_acc == 1.0
    assert task_comp >= 0.9

    # Forbidden hallucination must zero out faithfulness and task completion
    assert (
        compute_faithfulness("Threshold is 50 lakhs.", [retrieved[0]["text"]], in_corpus_case)
        == 0.0
    )
    assert compute_task_completion("Threshold is 50 lakhs.", 0.0, 1.0, in_corpus_case) == 0.0

    # Extra unexpected web search tool call must be penalized
    penalized_tool = compute_tool_selection_accuracy(
        ["search_knowledge_base", "tavily_web_search"], "AMBIGUOUS", in_corpus_case
    )
    assert penalized_tool < 0.75


def test_langfuse_tracker_local_jsonl_fallback(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    tracker = LangfuseTracker(experiment_name="unit_test", traces_dir=tmp_path)
    assert not tracker.remote_enabled

    case = GoldenTestCase(
        id="UNIT-2",
        category="web_fallback_out_of_corpus",
        query="What is the 2025 amendment?",
        expected_answer="Found via web fallback.",
        expected_sources=[],
        expected_evidence_phrases=[],
        expected_confidence="INCORRECT",
        acceptable_confidences=["INCORRECT"],
        expected_tools=["search_knowledge_base", "tavily_web_search"],
        required_answer_facts=["web fallback"],
    )
    trace = {
        "retrieved_items": [{"source": "gaz_2_8_1_2014.pdf", "text": "unrelated"}],
        "retrieved_contexts": ["unrelated"],
        "graded_contexts": [],
        "final_contexts": ["Found via web fallback."],
        "generation": "Found via web fallback.",
        "confidence_score": "INCORRECT",
        "web_search_needed": True,
        "tools_called": [
            {"name": "search_knowledge_base"},
            {"name": "tavily_web_search"},
        ],
        "node_sequence": ["retrieve_mcp", "grade_documents", "transform_query", "web_search", "generate"],
    }
    metrics = score_case(case, trace)
    tracker.log_case(metrics, trace)
    tracker.flush()

    lines = (tmp_path / "unit_test.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["case_id"] == "UNIT-2"
    assert payload["scores"]["passed"] == 1.0


def test_grade_documents_node_handles_majority_relevant() -> None:
    async def _run() -> None:
        with patch.object(
            agent,
            "grade_single_doc",
            new=AsyncMock(side_effect=["yes", "yes", "yes", "no", "no"]),
        ):
            res = await agent.grade_documents_node(
                {"query": "q", "documents": ["d1", "d2", "d3", "d4", "d5"]}
            )
        assert res["confidence_score"] == "CORRECT"
        assert res["web_search_needed"] is False
        assert res["documents"] == ["d1", "d2", "d3"]

    asyncio.run(_run())


def test_ci_regression_gate_passes(tmp_path: Path) -> None:
    """Automated CI regression gate verifying retrieval & CRAG thresholds on golden dataset."""
    thresholds = EvalThresholds()
    cfg = ExperimentConfig(
        name="pytest_ci_regression_gate",
        retrieval_mode="hybrid_rerank",
        top_k=5,
        prefetch_k=20,
        normalize_abbreviations=True,
        agent_mode="offline",
        judge_mode="hybrid_deterministic",
    )
    summary = run_experiment(
        config=cfg,
        thresholds=thresholds,
        reports_dir=tmp_path,
    )

    assert summary.total_cases >= 50
    assert summary.pass_rate >= thresholds.min_pass_rate, summary.gate_failures
    assert summary.avg_context_precision >= thresholds.min_context_precision
    assert summary.avg_context_recall >= thresholds.min_context_recall
    assert summary.avg_faithfulness >= thresholds.min_faithfulness
    assert summary.avg_tool_selection_accuracy >= thresholds.min_tool_selection_accuracy
    assert summary.avg_task_completion >= thresholds.min_task_completion
    assert summary.gate_passed, f"Regression gate failed: {summary.gate_failures}"
