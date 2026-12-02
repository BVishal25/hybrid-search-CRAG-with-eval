"""Langfuse dataset sync, trace scoring, and local JSONL observability fallback."""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hybrid_search_crag.config import (
    EVAL_REPORTS_DIR,
    LANGFUSE_HOST,
    LANGFUSE_PUBLIC_KEY,
    LANGFUSE_SECRET_KEY,
)
from hybrid_search_crag.eval.dataset import GoldenDataset
from hybrid_search_crag.eval.metrics import CaseMetrics

logger = logging.getLogger(__name__)
_LANGFUSE_TELEMETRY_ERRORS = (ImportError, OSError, RuntimeError, ValueError, TypeError)


class LangfuseTracker:
    """Logs evaluation datasets, per-case traces, and metric scores to Langfuse or local JSONL."""

    def __init__(
        self,
        experiment_name: str,
        traces_dir: Path | None = None,
    ) -> None:
        self.experiment_name = experiment_name
        self.traces_dir = traces_dir or (EVAL_REPORTS_DIR.parent / "traces")
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.trace_log_path = self.traces_dir / f"{experiment_name}.jsonl"
        self._client = self._init_client()

    @staticmethod
    def _init_client() -> Any | None:
        pub = os.getenv("LANGFUSE_PUBLIC_KEY", LANGFUSE_PUBLIC_KEY)
        sec = os.getenv("LANGFUSE_SECRET_KEY", LANGFUSE_SECRET_KEY)
        host = os.getenv("LANGFUSE_HOST", LANGFUSE_HOST)
        if not pub or not sec:
            return None
        try:
            from langfuse import Langfuse

            return Langfuse(public_key=pub, secret_key=sec, host=host)
        except _LANGFUSE_TELEMETRY_ERRORS as exc:
            logger.debug("Langfuse remote client unavailable: %s", exc)
            return None

    @property
    def remote_enabled(self) -> bool:
        return self._client is not None

    def sync_dataset(self, dataset: GoldenDataset, dataset_name: str = "crag_golden_v1") -> None:
        """Create or update the golden dataset in Langfuse when credentials are configured."""
        if self._client is None:
            return
        try:
            self._client.create_dataset(
                name=dataset_name,
                description=dataset.description,
                metadata={"version": dataset.version, "corpus": dataset.corpus_name},
            )
        except _LANGFUSE_TELEMETRY_ERRORS as exc:
            logger.debug("Langfuse create_dataset skipped: %s", exc)

        for case in dataset.cases:
            try:
                self._client.create_dataset_item(
                    dataset_name=dataset_name,
                    input={"query": case.query},
                    expected_output={
                        "answer": case.expected_answer,
                        "sources": case.expected_sources,
                        "confidence": case.expected_confidence,
                        "tools": case.expected_tools,
                    },
                    metadata={"case_id": case.id, "category": case.category},
                )
            except _LANGFUSE_TELEMETRY_ERRORS as exc:
                logger.debug("Langfuse create_dataset_item skipped for %s: %s", case.id, exc)
                continue

    def log_case(self, metrics: CaseMetrics, trace: dict[str, Any]) -> None:
        """Record a single evaluated test case locally and (if configured) to Langfuse."""
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "experiment": self.experiment_name,
            "case_id": metrics.case_id,
            "category": metrics.category,
            "query": metrics.query,
            "confidence_actual": metrics.confidence_actual,
            "tools_called": metrics.tools_called,
            "retrieved_sources": metrics.retrieved_sources,
            "scores": {
                "context_precision": metrics.context_precision,
                "context_recall": metrics.context_recall,
                "faithfulness": metrics.faithfulness,
                "tool_selection_accuracy": metrics.tool_selection_accuracy,
                "task_completion": metrics.task_completion,
                "overall_score": metrics.overall_score,
                "passed": 1.0 if metrics.passed else 0.0,
            },
            "failure_reasons": metrics.failure_reasons,
            "node_sequence": trace.get("node_sequence", []),
        }
        with self.trace_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        if self._client is None:
            return

        try:
            trace_id = self._client.create_trace_id(
                seed=f"{self.experiment_name}:{metrics.case_id}"
            )
            with self._client.start_as_current_observation(
                name=f"eval:{metrics.case_id}",
                as_type="span",
                input={"query": metrics.query},
                output={
                    "generation": trace.get("generation", ""),
                    "confidence": metrics.confidence_actual,
                    "tools_called": metrics.tools_called,
                },
                metadata={"experiment": self.experiment_name, "category": metrics.category},
            ):
                for metric_name, val in record["scores"].items():
                    self._client.create_score(
                        trace_id=trace_id,
                        name=metric_name,
                        value=float(val),
                    )
        except _LANGFUSE_TELEMETRY_ERRORS as exc:
            logger.debug("Langfuse log_case failed for %s: %s", metrics.case_id, exc)

    def reset_local_log(self) -> None:
        """Clear previous local JSONL log for a fresh experiment run."""
        if self.trace_log_path.exists():
            self.trace_log_path.unlink()

    def flush(self) -> None:
        """Flush buffered Langfuse telemetry if remote tracking is active."""
        if self._client is not None:
            try:
                self._client.flush()
            except _LANGFUSE_TELEMETRY_ERRORS as exc:
                logger.debug("Langfuse flush failed: %s", exc)
