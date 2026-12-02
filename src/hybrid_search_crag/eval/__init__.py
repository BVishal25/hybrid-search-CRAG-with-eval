"""Evaluation package for Hybrid Search CRAG (DeepEval + Langfuse + pytest)."""

from hybrid_search_crag.eval.dataset import (
    EvalThresholds,
    GoldenDataset,
    GoldenTestCase,
    load_golden_dataset,
)
from hybrid_search_crag.eval.runner import (
    ExperimentConfig,
    ExperimentSummary,
    generate_comparison_report,
    run_ablation_suite,
    run_experiment,
)

__all__ = [
    "EvalThresholds",
    "ExperimentConfig",
    "ExperimentSummary",
    "GoldenDataset",
    "GoldenTestCase",
    "generate_comparison_report",
    "load_golden_dataset",
    "run_ablation_suite",
    "run_experiment",
]
