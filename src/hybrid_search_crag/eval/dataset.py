"""Golden dataset schema, loader, and validation utilities for CRAG EDD."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from hybrid_search_crag.config import EVAL_DATASET_PATH

CaseCategory = Literal[
    "in_corpus_exact_id",
    "in_corpus_semantic",
    "multi_chunk_or_rerank_trap",
    "logged_failure_scanned_pdf",
    "logged_failure_encoding_and_ocr",
    "web_fallback_out_of_corpus",
    "adversarial_unanswerable",
]

ConfidenceTier = Literal["CORRECT", "AMBIGUOUS", "INCORRECT"]


class GoldenTestCase(BaseModel):
    """Single labeled evaluation test case for retrieval and agent behavior."""

    id: str
    category: CaseCategory
    query: str
    expected_answer: str
    expected_sources: list[str] = Field(default_factory=list)
    expected_evidence_phrases: list[str] = Field(default_factory=list)
    expected_confidence: ConfidenceTier
    acceptable_confidences: list[ConfidenceTier] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    required_answer_facts: list[str] = Field(default_factory=list)
    forbidden_hallucinations: list[str] = Field(default_factory=list)
    is_logged_failure: bool = False
    failure_notes: str = ""
    mock_web_context: str = ""

    def resolved_acceptable_confidences(self) -> list[ConfidenceTier]:
        """Return the set of valid CRAG confidence labels for this test case."""
        if self.acceptable_confidences:
            return self.acceptable_confidences
        return [self.expected_confidence]


class GoldenDataset(BaseModel):
    """Versioned golden evaluation dataset."""

    version: str
    description: str
    corpus_name: str
    cases: list[GoldenTestCase]


class EvalThresholds(BaseModel):
    """Minimum passing thresholds enforced by pytest and CI/CD regression gates."""

    min_pass_rate: float = 0.80
    min_context_precision: float = 0.72
    min_context_recall: float = 0.78
    min_faithfulness: float = 0.85
    min_tool_selection_accuracy: float = 0.90
    min_task_completion: float = 0.80


def load_golden_dataset(path: Path | str = EVAL_DATASET_PATH) -> GoldenDataset:
    """Load and validate the labeled golden dataset from disk."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {dataset_path}")
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    return GoldenDataset.model_validate(raw)
