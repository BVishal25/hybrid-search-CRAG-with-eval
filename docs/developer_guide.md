# Developer Guide: Concepts, Code Structure & Architecture Links

This guide explains the **theoretical concepts**, **codebase layout**, and **exact code-level connections** across the Hybrid Search CRAG + Evaluation-Driven Development (EDD) system.

---

## 1. Core Concepts

### 1.1 Hybrid Search (Dense + Sparse BM25 + RRF)

Legal and regulatory documents (such as Tamil Nadu Government Gazettes in `data/raw/`) fail with single-retriever search for two opposite reasons:

- **Dense Embeddings (`BAAI/bge-small-en-v1.5`, 384-d cosine)** capture paraphrased meaning (*"who is exempt from entry tax on vehicles?"*) but miss exact statutory identifiers (*"No. II(2)/CTR/238(f)/2014"*, *"SRO A-9(c)/2014"*, *"Sec.19(8)"*).
- **Sparse BM25 (`Qdrant/BM25` with IDF modifier)** excels at exact notification numbers, section codes, and proper nouns, but fails when users use synonyms, typos, or abbreviations (*"TN VAT e-pymnt mandte 2 cr"*).

**Reciprocal Rank Fusion (RRF)** combines both ranked lists inside Qdrant (`models.FusionQuery(fusion=models.Fusion.RRF)`) using rank positions rather than incompatible raw similarity scales, returning `prefetch_k` fused candidates (default `20`).

### 1.2 Cross-Encoder Reranking, Pruning & Window Expansion

Bi-encoders (dense vectors) embed query and chunk independently. A **Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)** scores every `(query, chunk)` pair jointly with full cross-attention, dramatically improving top-rank precision.

In [`HybridRetriever.search`](../src/hybrid_search_crag/retriever.py), three production refinements sit on top of Cross-Encoder scoring:

1. **RRF Fallback on Negative/Adversarial Queries**: When every candidate receives a cross-encoder logit `<= -3.0` (common on adversarial queries asking about non-existent penalties or external laws), cross-encoder logits become noisy. Preserving RRF order prevents exact-ID local anchors from being demoted below unrelated chunks.
2. **Score-Gap Tail Pruning**: When a strong match exists (`top_score > 0.0` or `> -1.5`), candidates far below the top score (`cutoff = max(-0.70, top_score - 2.4)` or `top_score - 0.85`) are dropped before reaching CRAG grading. Without this, unrelated chunks at ranks 3–5 cause false `AMBIGUOUS` triggers.
3. **Adjacent-Chunk Window Expansion (`_expand_top_hit_window`)**: Fixed `800`-character chunking often splits a legal notification across `chunk_index` (header/G.O. number) and `chunk_index + 1` (operative table/figures). When `top_score > -1.5`, the top hit is merged with its immediate `chunk_index ± 1` siblings from the same `source` PDF via a filtered Qdrant `scroll`, and absorbed siblings are deduplicated from the remaining list.

### 1.3 Model Context Protocol (MCP) via FastMCP

Rather than hard-coding Qdrant calls inside the agent graph, retrieval is exposed as a standardized MCP tool (`search_knowledge_base`) in [`mcp_server.py`](../src/hybrid_search_crag/mcp_server.py):

- Served over HTTP (`http://localhost:8080/mcp`) using `FastMCP`.
- Uses `await asyncio.to_thread(retriever.search, ...)` so synchronous Qdrant I/O and PyTorch cross-encoder inference never block the async HTTP event loop.
- Accepts runtime overrides (`top_k`, `prefetch_k`, `mode`) so the agent, CLI, and evaluation harness can test `dense`, `bm25`, `hybrid`, and `hybrid_rerank` through the exact same MCP tool boundary.

### 1.4 Corrective RAG (CRAG) Workflow

Standard RAG blindly passes retrieved chunks to the LLM generator. **Corrective RAG** inserts a grading and self-correction loop before generation in [`agent.py`](../src/hybrid_search_crag/agent.py):

- Each retrieved chunk is graded concurrently (`asyncio.gather` + `grade_single_doc`) as `'yes'` or `'no'`.
- Confidence routing in `grade_documents_node`:
  - **`CORRECT`** (`relevant_count > total_docs / 2`): Skip web search (`web_search_needed = False`) and go straight to `generate`.
  - **`AMBIGUOUS`** (`0 < relevant_count <= total_docs / 2`): Rewrite the query (`transform_query`), call Tavily web search (`web_search`), and **append** web results to the passing local chunks.
  - **`INCORRECT`** (`relevant_count == 0`): Rewrite the query, call Tavily web search, and **replace** local chunks with web results.

### 1.5 Evaluation-Driven Development (EDD) & CI Regression Gates

EDD treats prompt, chunking, and retrieval changes like code changes guarded by automated tests:

1. **Golden Dataset ([`eval/golden_dataset.json`](../eval/golden_dataset.json))**: 56 labeled test cases across 7 categories, including **11 real logged failure cases** (scanned/unextracted PDFs, legacy non-Unicode Tamil font bytes, shorthand typos, multi-chunk traps, and adversarial unanswerable traps).
2. **Dual-Layer Scoring ([`eval/metrics.py`](../src/hybrid_search_crag/eval/metrics.py))**:
   - *Retrieval quality*: `Context Precision` (rank-weighted AP@K for in-corpus; noise rejection ratio for OOD) and `Context Recall` (evidence phrase coverage).
   - *Agent behavior*: `Faithfulness` (grounding + zero-tolerance on `forbidden_hallucinations`), `Tool Selection Accuracy` (DeepEval `ToolCorrectnessMetric` + CRAG confidence alignment + extra-tool penalty), and `Task Completion`.
3. **Observability ([`eval/langfuse_tracker.py`](../src/hybrid_search_crag/eval/langfuse_tracker.py))**: Syncs datasets, traces, and per-metric scores to Langfuse when `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` are set, and always writes structured JSONL logs to `reports/traces/`.
4. **Automated Gates**: [`tests/test_eval_pipeline.py`](../tests/test_eval_pipeline.py) and [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) fail CI if overall pass rate or any metric drops below `EvalThresholds`.

---

## 2. Complete Code Structure

```text
hybrid-search-CRAG-with-eval/
├── .github/workflows/
│   └── ci.yml                        # CI pipeline: ruff -> crag-ingest -> pytest -> crag-eval --gate
├── data/raw/                         # 8 Tamil Nadu Government Gazette PDFs (corpus source)
├── docs/
│   ├── architecture.md               # High-level CRAG + hybrid search + EDD overview
│   ├── developer_guide.md            # This guide (concepts, code links, extension playbook)
│   └── usage.md                      # Env vars & CLI command reference
├── eval/
│   └── golden_dataset.json           # 56 labeled test cases (schema validated by GoldenDataset)
├── reports/
│   ├── EXPERIMENT_REPORT.md          # Generated before/after ablation report & failure breakdown
│   ├── experiments/                  # JSON summaries (v1_dense_only_baseline, v2_hybrid_rrf, v3_hybrid_rerank_crag)
│   └── traces/                       # Per-case JSONL execution traces & scores
├── src/hybrid_search_crag/
│   ├── __init__.py                   # Exports CRAGState, HybridRetriever, crag_app
│   ├── config.py                     # Central env-driven config (paths, models, MCP, Langfuse)
│   ├── ingest.py                     # PDF/TXT/MD extractor, chunker & Qdrant indexer (crag-ingest)
│   ├── retriever.py                  # HybridRetriever: dense, bm25, RRF, CrossEncoder, pruning, ±1 window
│   ├── mcp_server.py                 # FastMCP HTTP tool server (crag-mcp)
│   ├── agent.py                      # LangGraph CRAG graph, prompts, run_crag_traced (crag-agent)
│   └── eval/
│       ├── __init__.py               # Exports dataset models, runner & report functions
│       ├── dataset.py                # Pydantic schemas: GoldenTestCase, GoldenDataset, EvalThresholds
│       ├── langfuse_tracker.py       # Langfuse dataset/trace logger + local JSONL fallback
│       ├── metrics.py                # DeepEval + deterministic RAG & agent scorers, score_case()
│       └── runner.py                 # Ablation runner, query normalizer, report builder (crag-eval)
├── tests/
│   ├── test_crag.py                  # Unit tests for ingest, extract_text, grading, web fallback, graph
│   └── test_eval_pipeline.py         # Golden dataset, metrics, tracker & CI regression gate tests
├── .env.example                      # Environment variable template
├── langgraph.json                    # Exposes ./src/hybrid_search_crag/agent.py:crag_app to LangGraph CLI
└── pyproject.toml                    # Dependencies + 4 CLI scripts (crag-ingest, crag-mcp, crag-agent, crag-eval)
```

### CLI Entrypoints ([`pyproject.toml`](../pyproject.toml))

| Command | Target Function | Purpose |
| --- | --- | --- |
| `uv run crag-ingest` | `hybrid_search_crag.ingest:main` | Extracts `data/raw/` and builds the Qdrant collection in `qdrant_storage/`. |
| `uv run crag-mcp` | `hybrid_search_crag.mcp_server:main` | Starts the FastMCP HTTP server on `MCP_HOST:MCP_PORT`. |
| `uv run crag-agent "..."` | `hybrid_search_crag.agent:main` | Runs a single question through the compiled LangGraph `crag_app`. |
| `uv run crag-eval ...` | `hybrid_search_crag.eval.runner:main` | Runs single experiments, 3-stage `--compare` ablations, and `--gate` CI checks. |

---

## 3. Links Between Code Modules & Data Flows

### 3.1 Module Import & Dependency Graph

```mermaid
flowchart LR
    Config["config.py"] --> Ingest["ingest.py"]
    Config --> Retriever["retriever.py"]
    Config --> MCP["mcp_server.py"]
    Config --> Agent["agent.py"]
    Config --> Dataset["eval/dataset.py"]
    Config --> Metrics["eval/metrics.py"]
    Config --> Tracker["eval/langfuse_tracker.py"]
    Config --> Runner["eval/runner.py"]

    Retriever --> MCP
    MCP -. "HTTP MCP tool call (runtime) or in-memory Client (eval)" .-> Agent

    Dataset --> Metrics
    Dataset --> Tracker
    Dataset --> Runner
    Metrics --> Tracker
    Metrics --> Runner
    Tracker --> Runner
    Ingest --> Runner
    Retriever --> Runner
    MCP --> Runner
    Agent --> Runner

    Runner --> Tests["tests/test_eval_pipeline.py"]
    Agent --> UnitTests["tests/test_crag.py"]
    Ingest --> UnitTests
```

### 3.2 End-to-End Runtime & Evaluation Sequence

```mermaid
sequenceDiagram
    participant User as User / Eval Runner
    participant Graph as agent.py (crag_app)
    participant MCP as mcp_server.py (FastMCP)
    participant Ret as retriever.py (HybridRetriever)
    participant Qdrant as Qdrant Storage
    participant Tavily as Tavily Web Search
    participant LLM as Gemini / Offline Stub

    User->>Graph: run_crag_traced(query)
    Graph->>MCP: call_tool("search_knowledge_base", query, top_k, mode)
    MCP->>Ret: asyncio.to_thread(search)
    Ret->>Qdrant: Prefetch dense (BGE) + sparse (BM25) -> RRF
    Qdrant-->>Ret: prefetch_k candidate chunks
    Ret->>Ret: CrossEncoder predict + score-gap prune
    Ret->>Qdrant: scroll(source, chunk_index ± 1) for top hit
    Qdrant-->>Ret: neighbor chunks
    Ret-->>MCP: ranked & expanded chunks
    MCP-->>Graph: JSON tool payload -> state["documents"]

    Graph->>LLM: grade_documents_node (concurrent per-chunk yes/no)
    LLM-->>Graph: confidence_score (CORRECT / AMBIGUOUS / INCORRECT)

    alt AMBIGUOUS or INCORRECT
        Graph->>LLM: transform_query_node
        Graph->>Tavily: web_search_node
        Tavily-->>Graph: web docs (merged if AMBIGUOUS, replaced if INCORRECT)
    end

    Graph->>LLM: generate_node(query, documents)
    LLM-->>Graph: final generation
    Graph-->>User: trace (contexts, confidence, tools_called, node_sequence, generation)
```

### 3.3 Detailed Code Link Walkthroughs

#### A. Ingestion -> Vector Store ([`ingest.py`](../src/hybrid_search_crag/ingest.py) -> `qdrant_storage/`)
1. `load_and_chunk_folder()` iterates sorted files in `DATA_DIR`, dispatches `.pdf` to `pypdf.PdfReader` and `.txt`/`.md` to UTF-8 text reads, and splits with `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)`.
2. Each chunk receives payload `{"text": ..., "source": file_path.name, "chunk_index": idx}`. Keeping `source` and `chunk_index` in the Qdrant payload is what enables `_expand_top_hit_window()` in `retriever.py` to fetch `chunk_index ± 1` later.
3. `build_qdrant_index()` creates a collection with two named vector spaces (`"dense"` cosine 384-d and `"sparse"` IDF-modified BM25), upserts all `PointStruct` points, and closes the client in a `finally` block.

#### B. Retrieval -> MCP Server ([`retriever.py`](../src/hybrid_search_crag/retriever.py) <-> [`mcp_server.py`](../src/hybrid_search_crag/mcp_server.py))
1. `mcp_server.get_retriever()` lazily initializes a singleton `HybridRetriever(use_reranker=True)`.
2. `search_knowledge_base()` offloads `retriever.search()` to a background thread (`asyncio.to_thread`).
3. Inside `HybridRetriever`:
   - `_query_raw()` executes dense-only, sparse-only (`bm25`), or dual-prefetch RRF (`hybrid` / `hybrid_rerank`).
   - `search()` applies CrossEncoder reranking when `active_mode == "hybrid_rerank"`, falls back to RRF ordering if `max_rerank <= -3.0`, prunes tail noise, and calls `_expand_top_hit_window()` when `top_score > -1.5`.

#### C. LangGraph Agent ([`agent.py`](../src/hybrid_search_crag/agent.py))
1. `CRAGState` carries `query`, `transformed_query`, `documents`, `web_search_needed`, `confidence_score`, `generation`, and `retry_count`.
2. `build_crag_graph()` wires 5 nodes: `retrieve_mcp` -> `grade_documents` -> conditional edge `route_after_grading` -> (`generate` OR `transform_query` -> `web_search` -> `generate`).
3. `run_crag_traced(query, app=...)` streams `target_app.astream(..., stream_mode="updates")` and records:
   - `retrieved_contexts` (raw MCP output),
   - `graded_contexts` (chunks surviving `grade_documents`),
   - `final_contexts` (after `web_search` if triggered, else `graded_contexts`),
   - `tools_called` (`search_knowledge_base`, and `tavily_web_search` if triggered),
   - `node_sequence` (exact path taken through the `StateGraph`).

#### D. Evaluation Runner -> Agent & Metrics ([`runner.py`](../src/hybrid_search_crag/eval/runner.py) -> [`metrics.py`](../src/hybrid_search_crag/eval/metrics.py) & [`langfuse_tracker.py`](../src/hybrid_search_crag/eval/langfuse_tracker.py))
How does `crag-eval` test the **real** LangGraph + FastMCP code in CI without requiring live API keys?

Look at `_run_single_case()` in [`runner.py`](../src/hybrid_search_crag/eval/runner.py#L300-L413):
1. It constructs a real `HybridRetriever` matching the experiment's `retrieval_mode` and chunking parameters (`_prepare_retriever`).
2. It patches `mcp_server.get_retriever` to return that retriever, and replaces `agent.retrieve_mcp_node` with `_capturing_retrieve`, which invokes the **real FastMCP server object in-memory** via `async with Client(mcp_server.mcp) as client: await client.call_tool("search_knowledge_base", ...)` and captures the full JSON payload (`retrieved_items` with `source`, `chunk_index`, `rrf_score`, `rerank_score`).
3. Depending on `config.agent_mode`:
   - **`"offline"` (default / CI)**: Patches `agent.grade_single_doc` with `_offline_grade` (reusing CrossEncoder scores + scope checks), patches `agent.get_llm` with `_RouterLLM` (runs `normalize_query_text` for query rewriting and `_offline_synthesize_answer` for strictly context-grounded extractive synthesis), and patches `agent.get_web_search_tool` with `_MockTavily` (returns `case.mock_web_context`). Then it executes the **real `agent.build_crag_graph()`** via `agent.run_crag_traced(...)`.
   - **`"live"`**: Leaves Gemini grading/rewriting/generation and Tavily web search unpatched so live external APIs run end-to-end.
4. `run_experiment()` collects all traces asynchronously first (`asyncio.run(_collect_traces())`), then scores each case synchronously via `score_case()` (preventing `asyncio` event-loop conflicts with DeepEval) and writes:
   - Per-case JSONL traces to `reports/traces/<experiment_name>.jsonl` (via `LangfuseTracker`),
   - Experiment summary JSON to `reports/experiments/<experiment_name>.json`.
5. `run_ablation_suite()` (`--compare`) runs `v1_dense_only_baseline`, `v2_hybrid_rrf`, and `v3_hybrid_rerank_crag` sequentially and renders [`reports/EXPERIMENT_REPORT.md`](../reports/EXPERIMENT_REPORT.md).

#### E. Pytest & GitHub Actions CI Gate ([`tests/test_eval_pipeline.py`](../tests/test_eval_pipeline.py) & [`.github/workflows/ci.yml`](../.github/workflows/ci.yml))
1. `test_ci_regression_gate_passes` runs `run_experiment()` against a temporary `reports_dir` (so `pytest` never dirties tracked files in `reports/`) using the production `hybrid_rerank` config and asserts all 6 `EvalThresholds`:
   - `pass_rate >= 0.80`
   - `avg_context_precision >= 0.72`
   - `avg_context_recall >= 0.78`
   - `avg_faithfulness >= 0.85`
   - `avg_tool_selection_accuracy >= 0.90`
   - `avg_task_completion >= 0.80`
2. `.github/workflows/ci.yml` executes on every push/PR to `main`:
   `ruff check src tests` -> `uv run crag-ingest` -> `uv run pytest -v` -> `uv run crag-eval --mode hybrid_rerank --name ci_regression_run --top-k 5 --prefetch-k 20 --gate`.

---

## 4. Developer Playbook: Extending & Debugging

- **Add new documents**: Drop `.pdf`, `.txt`, or `.md` files into `data/raw/` and run `uv run crag-ingest`.
- **Add new golden test cases**: Append a `GoldenTestCase` entry to `eval/golden_dataset.json`, ensuring `category` is one of the 7 `CaseCategory` literals in [`eval/dataset.py`](../src/hybrid_search_crag/eval/dataset.py), then run `uv run pytest tests/test_eval_pipeline.py -k golden_dataset`.
- **Inspect why a test case failed**: Look at `case_results` in `reports/experiments/v3_hybrid_rerank_crag.json` and the matching trace record in `reports/traces/v3_hybrid_rerank_crag.jsonl` (`retrieved_sources`, `confidence_actual`, `tools_called`, `node_sequence`, `failure_reasons`).
- **Run with live Gemini + DeepEval LLM Judge + Langfuse**: Set `GOOGLE_API_KEY`, `TAVILY_API_KEY`, `LANGFUSE_PUBLIC_KEY`, and `LANGFUSE_SECRET_KEY` in `.env`, then run:
  ```bash
  uv run crag-eval --agent-mode live --judge-mode deepeval_gemini --limit 10 --gate
  ```
- **Check code quality before pushing**:
  ```bash
  uv run ruff check src tests
  uv run pytest -v
  ```
