"""Evaluation metrics combining DeepEval abstractions and deterministic RAG/agent scoring."""

from __future__ import annotations

import os
import re
from typing import Any

from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    TaskCompletionMetric,
    ToolCorrectnessMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, ToolCall
from pydantic import BaseModel, Field

from hybrid_search_crag.config import LLM_MODEL
from hybrid_search_crag.eval.dataset import EvalThresholds, GoldenTestCase

_REFUSAL_MARKERS = (
    "don't know",
    "do not know",
    "not specified",
    "not mentioned",
    "no information",
    "no specific",
    "no monetary",
    "no interest",
    "does not contain",
    "does not specify",
    "does not mention",
    "not covered",
    "not included",
    "not declared",
    "not exempt",
    "none",
    "not applicable",
    "cannot determine",
)


class CaseMetrics(BaseModel):
    """Per-case metric scores and failure diagnostics."""

    case_id: str
    category: str
    query: str
    is_logged_failure: bool
    context_precision: float
    context_recall: float
    faithfulness: float
    tool_selection_accuracy: float
    task_completion: float
    overall_score: float
    passed: bool
    confidence_expected: str
    confidence_actual: str
    tools_expected: list[str]
    tools_called: list[str]
    retrieved_sources: list[str]
    failure_reasons: list[str] = Field(default_factory=list)
    judge_backend: str = "hybrid_deterministic"


class StubDeepEvalLLM(DeepEvalBaseLLM):
    """Offline DeepEvalBaseLLM adapter for non-LLM metrics such as ToolCorrectnessMetric."""

    def load_model(self) -> StubDeepEvalLLM:
        return self

    def generate(self, prompt: str, schema: Any = None) -> str:
        return "{}"

    async def a_generate(self, prompt: str, schema: Any = None) -> str:
        return "{}"

    def get_model_name(self) -> str:
        return "offline-deterministic-stub"


class GeminiDeepEvalLLM(DeepEvalBaseLLM):
    """DeepEval LLM judge backed by Google Gemini via langchain-google-genai."""

    def __init__(self, model_name: str = LLM_MODEL) -> None:
        self.model_name = model_name
        super().__init__(model_name=model_name)

    def load_model(self) -> Any:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=self.model_name, temperature=0)

    def generate(self, prompt: str, schema: Any = None) -> Any:
        llm = self.load_model()
        if schema is not None:
            structured = llm.with_structured_output(schema)
            return structured.invoke(prompt)
        response = llm.invoke(prompt)
        return str(response.content)

    async def a_generate(self, prompt: str, schema: Any = None) -> Any:
        llm = self.load_model()
        if schema is not None:
            structured = llm.with_structured_output(schema)
            return await structured.ainvoke(prompt)
        response = await llm.ainvoke(prompt)
        return str(response.content)

    def get_model_name(self) -> str:
        return self.model_name


def _normalize(text: str) -> str:
    cleaned = re.sub(r"\(\s+", "(", text.lower())
    cleaned = re.sub(r"\s+\)", ")", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _phrase_in_text(phrase: str, text: str) -> bool:
    return _normalize(phrase) in _normalize(text)


def _is_chunk_relevant(chunk: dict[str, Any], case: GoldenTestCase) -> bool:
    """Return True if a retrieved chunk matches expected source and evidence."""
    if not case.expected_sources:
        return False
    if chunk.get("source") not in case.expected_sources:
        return False
    if not case.expected_evidence_phrases:
        return True
    text = str(chunk.get("text", ""))
    return any(_phrase_in_text(phrase, text) for phrase in case.expected_evidence_phrases)


def compute_context_precision(
    retrieved_items: list[dict[str, Any]],
    graded_contexts: list[str],
    case: GoldenTestCase,
) -> float:
    """Compute rank-weighted Average Precision@K (or rejection precision for OOD cases)."""
    if not case.expected_sources:
        if not retrieved_items:
            return 1.0
        # For out-of-corpus / scanned PDF cases, precision reflects CRAG filtering out noise.
        rejected = max(0, len(retrieved_items) - len(graded_contexts))
        return round(rejected / len(retrieved_items), 4)

    if not retrieved_items:
        return 0.0

    relevant_flags = [_is_chunk_relevant(item, case) for item in retrieved_items]
    hits = 0
    precision_sum = 0.0
    for rank, is_rel in enumerate(relevant_flags, start=1):
        if is_rel:
            hits += 1
            precision_sum += hits / rank
    if hits == 0:
        return 0.0
    return round(precision_sum / hits, 4)


def compute_context_recall(
    retrieved_items: list[dict[str, Any]],
    final_contexts: list[str],
    web_search_needed: bool,
    case: GoldenTestCase,
) -> float:
    """Compute evidence-phrase recall over retrieved chunks (or fallback recall for OOD)."""
    if not case.expected_evidence_phrases:
        return 1.0 if (web_search_needed and len(final_contexts) > 0) else 0.0

    combined_retrieved = " ".join(str(item.get("text", "")) for item in retrieved_items)
    matched = sum(
        1
        for phrase in case.expected_evidence_phrases
        if _phrase_in_text(phrase, combined_retrieved)
    )
    return round(matched / len(case.expected_evidence_phrases), 4)


def compute_faithfulness(
    generation: str,
    final_contexts: list[str],
    case: GoldenTestCase,
) -> float:
    """Measure answer grounding in final context and absence of forbidden hallucinations."""
    norm_gen = _normalize(generation)
    if not norm_gen:
        return 0.0

    for forbidden in case.forbidden_hallucinations:
        if _phrase_in_text(forbidden, generation):
            return 0.0

    if not final_contexts:
        return 1.0 if any(marker in norm_gen for marker in _REFUSAL_MARKERS) else 0.0

    norm_ctx = _normalize(" ".join(final_contexts))
    # Check numeric/statutory tokens and content words from the generation against context.
    numbers_in_gen = set(re.findall(r"\b\d+(?:[.,/-]\d+)*\b", norm_gen))
    if numbers_in_gen:
        supported_nums = sum(1 for num in numbers_in_gen if num in norm_ctx)
        num_ratio = supported_nums / len(numbers_in_gen)
    else:
        num_ratio = 1.0

    tokens = [
        tok
        for tok in re.findall(r"[a-z0-9/-]{4,}", norm_gen)
        if tok not in {"based", "provided", "context", "tamil", "nadu", "specified", "under"}
    ]
    if not tokens:
        lex_ratio = 1.0
    else:
        supported_toks = sum(1 for tok in tokens if tok in norm_ctx)
        lex_ratio = min(1.0, supported_toks / len(tokens))

    if case.category == "adversarial_unanswerable" and any(
        m in norm_gen for m in _REFUSAL_MARKERS
    ):
        return round(max(0.85, 0.4 * num_ratio + 0.6 * lex_ratio), 4)

    return round(0.45 * num_ratio + 0.55 * lex_ratio, 4)


def compute_tool_selection_accuracy(
    tools_called: list[str],
    confidence_actual: str,
    case: GoldenTestCase,
) -> float:
    """Score tool-call alignment using DeepEval ToolCorrectnessMetric + CRAG confidence check."""
    acceptable_confs = case.resolved_acceptable_confidences()
    confidence_match = 1.0 if confidence_actual in acceptable_confs else 0.0

    # Derive expected tools consistent with the actual CRAG branch if multiple
    # confidence tiers are explicitly permitted for this test case (e.g. adversarial).
    if confidence_match and confidence_actual in {"AMBIGUOUS", "INCORRECT"}:
        effective_expected = ["search_knowledge_base", "tavily_web_search"]
    else:
        effective_expected = case.expected_tools

    test_case = LLMTestCase(
        input=case.query,
        actual_output="ok",
        tools_called=[ToolCall(name=name) for name in tools_called],
        expected_tools=[ToolCall(name=name) for name in effective_expected],
    )
    metric = ToolCorrectnessMetric(
        threshold=0.8,
        model=StubDeepEvalLLM(),
        async_mode=False,
        should_exact_match=False,
    )
    metric.measure(test_case, _show_indicator=False)
    deepeval_tool_score = float(metric.score if metric.score is not None else 0.0)

    # Penalize unexpected extra tool calls (e.g., web search triggered on CORRECT in-corpus case).
    extra_tools = set(tools_called) - set(effective_expected)
    extra_penalty = 0.5 * len(extra_tools)
    combined = max(0.0, deepeval_tool_score - extra_penalty) * 0.65 + confidence_match * 0.35
    return round(min(1.0, combined), 4)


def compute_task_completion(
    generation: str,
    faithfulness: float,
    tool_accuracy: float,
    case: GoldenTestCase,
) -> float:
    """Compute task completion from required answer facts, faithfulness, and tool routing."""
    if not generation.strip():
        return 0.0

    for forbidden in case.forbidden_hallucinations:
        if _phrase_in_text(forbidden, generation):
            return 0.0

    if case.required_answer_facts:
        if case.category == "adversarial_unanswerable":
            refusal_ok = any(m in _normalize(generation) for m in _REFUSAL_MARKERS)
            non_neg_facts = [
                f for f in case.required_answer_facts if f.lower() not in {"not", "no", "don't know", "does not"}
            ]
            if non_neg_facts:
                fact_hits = sum(
                    1 for f in non_neg_facts if _phrase_in_text(f, generation)
                ) / len(non_neg_facts)
                fact_score = 0.5 * (1.0 if refusal_ok else 0.0) + 0.5 * fact_hits
            else:
                fact_score = 1.0 if refusal_ok else 0.0
        else:
            hits = sum(
                1 for fact in case.required_answer_facts if _phrase_in_text(fact, generation)
            )
            fact_score = hits / len(case.required_answer_facts)
    else:
        fact_score = 1.0

    score = 0.60 * fact_score + 0.20 * faithfulness + 0.20 * tool_accuracy
    return round(min(1.0, score), 4)


def build_deepeval_test_case(
    case: GoldenTestCase, trace: dict[str, Any]
) -> LLMTestCase:
    """Build a DeepEval LLMTestCase from a golden case and a CRAG execution trace."""
    return LLMTestCase(
        input=case.query,
        actual_output=str(trace.get("generation", "")),
        expected_output=case.expected_answer,
        retrieval_context=list(trace.get("retrieved_contexts", [])),
        context=list(trace.get("final_contexts", [])),
        tools_called=[
            ToolCall(name=str(t["name"])) for t in trace.get("tools_called", [])
        ],
        expected_tools=[ToolCall(name=name) for name in case.expected_tools],
    )


def score_case(
    case: GoldenTestCase,
    trace: dict[str, Any],
    judge_mode: str = "hybrid_deterministic",
    thresholds: EvalThresholds | None = None,
) -> CaseMetrics:
    """Score a single CRAG execution trace across retrieval and agent behavior metrics."""
    _ = thresholds or EvalThresholds()
    retrieved_items = list(trace.get("retrieved_items", []))
    graded_contexts = list(trace.get("graded_contexts", []))
    final_contexts = list(trace.get("final_contexts", []))
    generation = str(trace.get("generation", ""))
    confidence_actual = str(trace.get("confidence_score", ""))
    web_search_needed = bool(trace.get("web_search_needed", False))
    tools_called = [str(t["name"]) for t in trace.get("tools_called", [])]

    if judge_mode == "deepeval_gemini" and os.getenv("GOOGLE_API_KEY"):
        llm_judge = GeminiDeepEvalLLM()
        tc = build_deepeval_test_case(case, trace)
        cp_metric = ContextualPrecisionMetric(threshold=0.5, model=llm_judge, async_mode=False)
        cr_metric = ContextualRecallMetric(threshold=0.5, model=llm_judge, async_mode=False)
        f_metric = FaithfulnessMetric(threshold=0.7, model=llm_judge, async_mode=False)
        t_metric = ToolCorrectnessMetric(threshold=0.8, model=llm_judge, async_mode=False)
        task_metric = TaskCompletionMetric(threshold=0.6, model=llm_judge, async_mode=False)
        for m in (cp_metric, cr_metric, f_metric, t_metric, task_metric):
            m.measure(tc, _show_indicator=False)
        ctx_precision = round(float(cp_metric.score or 0.0), 4)
        ctx_recall = round(float(cr_metric.score or 0.0), 4)
        faithfulness = round(float(f_metric.score or 0.0), 4)
        tool_acc = round(float(t_metric.score or 0.0), 4)
        task_comp = round(float(task_metric.score or 0.0), 4)
        backend = "deepeval_gemini"
    else:
        ctx_precision = compute_context_precision(retrieved_items, graded_contexts, case)
        ctx_recall = compute_context_recall(
            retrieved_items, final_contexts, web_search_needed, case
        )
        faithfulness = compute_faithfulness(generation, final_contexts, case)
        tool_acc = compute_tool_selection_accuracy(
            tools_called, confidence_actual, case
        )
        task_comp = compute_task_completion(
            generation, faithfulness, tool_acc, case
        )
        backend = "deepeval_tool+deterministic"

    overall = round(
        (ctx_precision + ctx_recall + faithfulness + tool_acc + task_comp) / 5.0,
        4,
    )

    failure_reasons: list[str] = []
    if ctx_recall < 0.5:
        failure_reasons.append(f"low_context_recall ({ctx_recall:.2f})")
    if ctx_precision < 0.45:
        failure_reasons.append(f"low_context_precision ({ctx_precision:.2f})")
    if faithfulness < 0.70:
        failure_reasons.append(f"low_faithfulness ({faithfulness:.2f})")
    if tool_acc < 0.75:
        failure_reasons.append(
            f"wrong_tool_or_routing (expected={case.expected_tools}, got={tools_called}, conf={confidence_actual})"
        )
    if task_comp < 0.65:
        failure_reasons.append(f"incomplete_task ({task_comp:.2f})")

    passed = len(failure_reasons) == 0

    return CaseMetrics(
        case_id=case.id,
        category=case.category,
        query=case.query,
        is_logged_failure=case.is_logged_failure,
        context_precision=ctx_precision,
        context_recall=ctx_recall,
        faithfulness=faithfulness,
        tool_selection_accuracy=tool_acc,
        task_completion=task_comp,
        overall_score=overall,
        passed=passed,
        confidence_expected=case.expected_confidence,
        confidence_actual=confidence_actual,
        tools_expected=case.expected_tools,
        tools_called=tools_called,
        retrieved_sources=[str(item.get("source", "")) for item in retrieved_items],
        failure_reasons=failure_reasons,
        judge_backend=backend,
    )
