# Evaluation-Driven Development (EDD) Experiment Report

- **Dataset**: `eval/golden_dataset.json` (`v1.0.0`, **56 labeled cases** including 11 real logged failures & edge cases)
- **Headline Improvement**: Pass rate improved from **75.0% (42/56)** (`v1_dense_only_baseline`) to **96.4% (54/56)** (`v3_hybrid_rerank_crag`), a **+21.4 percentage-point** gain.
- **CI Regression Gate (`v3_hybrid_rerank_crag`)**: **PASSED**

## 1. Versioned Experiment Progression

| Experiment | Retrieval Mode | Top-K | Abbr. Norm | Pass Rate | Context Precision | Context Recall | Faithfulness | Tool Accuracy | Task Completion | Gate |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v1_dense_only_baseline` | `dense` | 3 | No | **75.0%** (42/56) | 0.878 | 0.885 | 0.999 | 0.867 | 0.870 | FAIL |
| `v2_hybrid_rrf` | `hybrid` | 4 | No | **64.3%** (36/56) | 0.914 | 0.926 | 0.999 | 0.771 | 0.866 | FAIL |
| `v3_hybrid_rerank_crag` | `hybrid_rerank` | 5 | Yes | **96.4%** (54/56) | 0.973 | 0.961 | 0.998 | 0.988 | 0.958 | PASS |

## 2. Category Breakdown (Baseline vs Production)

| Category | Cases | Baseline Pass Rate | Production Pass Rate | Prod Precision | Prod Recall | Prod Faithfulness | Prod Tool Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adversarial_unanswerable` | 7 | 100.0% | **100.0%** | 1.000 | 1.000 | 0.983 | 1.000 |
| `in_corpus_exact_id` | 10 | 60.0% | **100.0%** | 0.950 | 1.000 | 1.000 | 1.000 |
| `in_corpus_semantic` | 12 | 66.7% | **91.7%** | 1.000 | 0.903 | 1.000 | 1.000 |
| `logged_failure_encoding_and_ocr` | 5 | 60.0% | **80.0%** | 0.800 | 0.800 | 1.000 | 0.865 |
| `logged_failure_scanned_pdf` | 6 | 100.0% | **100.0%** | 1.000 | 1.000 | 1.000 | 1.000 |
| `multi_chunk_or_rerank_trap` | 8 | 50.0% | **100.0%** | 1.000 | 1.000 | 1.000 | 1.000 |
| `web_fallback_out_of_corpus` | 8 | 100.0% | **100.0%** | 1.000 | 1.000 | 1.000 | 1.000 |

## 3. Cases Fixed by Hybrid Search + Reranking + Query Normalization (12 recovered)

| Case ID | Category | Baseline Failure Reasons | Production Outcome |
| --- | --- | --- | --- |
| `TC-001` | `in_corpus_exact_id` | low_context_recall (0.25), low_context_precision (0.33), incomplete_task (0.40) | PASS (CP=0.50, CR=1.00, TC=1.00) |
| `TC-003` | `in_corpus_exact_id` | wrong_tool_or_routing (expected=['search_knowledge_base'], got=['search_knowledge_base', 'tavily_web_search'], conf=AMBIGUOUS), incomplete_task (0.27) | PASS (CP=1.00, CR=1.00, TC=1.00) |
| `TC-005` | `in_corpus_exact_id` | low_context_recall (0.33), low_context_precision (0.33), incomplete_task (0.60) | PASS (CP=1.00, CR=1.00, TC=1.00) |
| `TC-008` | `in_corpus_exact_id` | low_context_recall (0.33), wrong_tool_or_routing (expected=['search_knowledge_base'], got=['search_knowledge_base', 'tavily_web_search'], conf=AMBIGUOUS), incomplete_task (0.27) | PASS (CP=1.00, CR=1.00, TC=1.00) |
| `TC-011` | `in_corpus_semantic` | wrong_tool_or_routing (expected=['search_knowledge_base'], got=['search_knowledge_base', 'tavily_web_search'], conf=AMBIGUOUS) | PASS (CP=1.00, CR=1.00, TC=1.00) |
| `TC-012` | `in_corpus_semantic` | wrong_tool_or_routing (expected=['search_knowledge_base'], got=['search_knowledge_base', 'tavily_web_search'], conf=AMBIGUOUS) | PASS (CP=1.00, CR=1.00, TC=1.00) |
| `TC-016` | `in_corpus_semantic` | wrong_tool_or_routing (expected=['search_knowledge_base'], got=['search_knowledge_base', 'tavily_web_search'], conf=AMBIGUOUS), incomplete_task (0.47) | PASS (CP=1.00, CR=1.00, TC=1.00) |
| `TC-024` | `multi_chunk_or_rerank_trap` | wrong_tool_or_routing (expected=['search_knowledge_base'], got=['search_knowledge_base', 'tavily_web_search'], conf=AMBIGUOUS) | PASS (CP=1.00, CR=1.00, TC=1.00) |
| `TC-027` | `multi_chunk_or_rerank_trap` | wrong_tool_or_routing (expected=['search_knowledge_base'], got=['search_knowledge_base', 'tavily_web_search'], conf=AMBIGUOUS) | PASS (CP=1.00, CR=1.00, TC=1.00) |
| `TC-028` | `multi_chunk_or_rerank_trap` | wrong_tool_or_routing (expected=['search_knowledge_base'], got=['search_knowledge_base', 'tavily_web_search'], conf=AMBIGUOUS) | PASS (CP=1.00, CR=1.00, TC=1.00) |
| `TC-029` | `multi_chunk_or_rerank_trap` | low_context_precision (0.33), wrong_tool_or_routing (expected=['search_knowledge_base'], got=['search_knowledge_base', 'tavily_web_search'], conf=AMBIGUOUS) | PASS (CP=1.00, CR=1.00, TC=1.00) |
| `TC-039` | `logged_failure_encoding_and_ocr` | low_context_recall (0.00), low_context_precision (0.00), wrong_tool_or_routing (expected=['search_knowledge_base'], got=['search_knowledge_base', 'tavily_web_search'], conf=INCORRECT), incomplete_task (0.27) | PASS (CP=1.00, CR=1.00, TC=1.00) |

## 4. Remaining Failure-Case Breakdown (`v3_hybrid_rerank_crag`: 2 cases)

| Case ID | Category | Query | Confidence (Exp/Act) | Tools Called | Failure Reasons |
| --- | --- | --- | --- | --- | --- |
| `TC-019` | `in_corpus_semantic` | What pathway right was admitted in the Sengurichi Block Number V Reserved F... | CORRECT/CORRECT | `search_knowledge_base` | low_context_recall (0.33), incomplete_task (0.40) |
| `TC-037` | `logged_failure_encoding_and_ocr` | Under Notification No. II(2)/LE/781/2013, which Madras High Court writ peti... | CORRECT/AMBIGUOUS | `search_knowledge_base, tavily_web_search` | low_context_recall (0.00), low_context_precision (0.00), wrong_tool_or_routing (expected=['search_knowledge_base'], got=['search_knowledge_base', 'tavily_web_search'], conf=AMBIGUOUS), incomplete_task (0.27) |

## 5. Regression Gate Thresholds

| Metric | Required Threshold | Latest Score | Status |
| --- | ---: | ---: | :---: |
| Overall Pass Rate | 80.0% | 96.4% | PASS |
| Context Precision | 0.72 | 0.973 | PASS |
| Context Recall | 0.78 | 0.961 | PASS |
| Faithfulness | 0.85 | 0.998 | PASS |
| Tool-Selection Accuracy | 0.90 | 0.988 | PASS |
| Task Completion | 0.80 | 0.958 | PASS |
