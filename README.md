# Hybrid Search CRAG with Automated EDD & CI Regression Gates

A Corrective Retrieval-Augmented Generation (**CRAG**) system powered by **Qdrant** hybrid search (dense + sparse BM25 with Reciprocal Rank Fusion), **Cross-Encoder** reranking, **FastMCP**, and **LangGraph** with **Tavily** web search fallback — wrapped in an **Evaluation-Driven Development (EDD)** pipeline with **DeepEval**, **Langfuse**, **pytest** regression gates, and **GitHub Actions CI/CD**.

The corpus in `data/raw/` contains Tamil Nadu Registration & Government Gazette PDFs, indexed into a local Qdrant vector store and queried through a Model Context Protocol (MCP) server.

## Features

- **Hybrid Retrieval + Reranking + Window Expansion**: Combines `BAAI/bge-small-en-v1.5` (384-d cosine) dense embeddings and `Qdrant/BM25` sparse vectors using Qdrant RRF fusion, followed by `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking, score-gap pruning, and adjacent-chunk (`±1`) context expansion.
- **MCP Tool Server**: Exposes `search_knowledge_base` via `FastMCP` over HTTP (`http://localhost:8080/mcp`) with non-blocking `asyncio.to_thread` execution and selectable retrieval modes (`dense`, `bm25`, `hybrid`, `hybrid_rerank`).
- **Corrective RAG Workflow (LangGraph)**:
  - Retrieves candidate chunks from the FastMCP server.
  - Concurrently grades every retrieved chunk for relevance (`yes` / `no`).
  - Assigns retrieval confidence (`CORRECT`, `AMBIGUOUS`, or `INCORRECT`).
  - Falls back to query rewriting + Tavily web search when local context is partial or insufficient.
- **Automated EDD Evaluation Pipeline (`crag-eval`)**:
  - **56-case Golden Dataset** (`eval/golden_dataset.json`) across 7 categories, including **11 real logged failure & edge cases** (scanned PDFs, legacy Tamil font encoding artifacts, typos/abbreviations, multi-chunk traps, and adversarial unanswerable queries).
  - Scores both **retrieval quality** (Context Precision, Context Recall) and **agent behavior** (Faithfulness, DeepEval `ToolCorrectnessMetric` + CRAG routing accuracy, Task Completion).
  - Integrates **Langfuse** dataset sync & per-case trace/score telemetry (with automatic local JSONL fallback in `reports/traces/`).
  - Enforces **CI/CD regression gates** in `pytest` and GitHub Actions (`.github/workflows/ci.yml`).

## Versioned Experiment Results (Senior Proof)

Full breakdown and individual failure-case analysis are published in [reports/EXPERIMENT_REPORT.md](reports/EXPERIMENT_REPORT.md).

| Experiment | Retrieval Mode | Pass Rate | Context Precision | Context Recall | Faithfulness | Tool Accuracy | Task Completion | CI Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v1_dense_only_baseline` | `dense` (`top_k=3`) | 75.0% (42/56) | 0.878 | 0.885 | 0.999 | 0.867 | 0.870 | FAIL |
| `v2_hybrid_rrf` | `hybrid` (`top_k=4`) | 64.3% (36/56) | 0.914 | 0.926 | 0.999 | 0.771 | 0.866 | FAIL |
| `v3_hybrid_rerank_crag` | `hybrid_rerank` (`top_k=5`) + norm | **96.4% (54/56)** | **0.973** | **0.961** | **0.998** | **0.988** | **0.958** | **PASS** |

## Project Structure

```text
hybrid-search-CRAG-with-eval/
├── .github/workflows/
│   └── ci.yml                        # Ruff + crag-ingest + pytest + crag-eval regression gate
├── data/
│   └── raw/                          # Source Tamil Nadu Gazette PDFs
├── docs/
│   ├── architecture.md               # System design, CRAG routing & EDD architecture
│   └── usage.md                      # Configuration, CLI & evaluation guide
├── eval/
│   └── golden_dataset.json           # 56 labeled test cases (v1.0.0)
├── reports/
│   ├── EXPERIMENT_REPORT.md          # Versioned before-and-after report & failure breakdowns
│   ├── experiments/                  # JSON summaries for v1, v2, v3 experiments
│   └── traces/                       # Per-case JSONL execution traces & scores
├── src/
│   └── hybrid_search_crag/
│       ├── __init__.py
│       ├── config.py                 # Centralized paths, models, Langfuse & threshold settings
│       ├── ingest.py                 # Document loader, chunker & Qdrant indexer
│       ├── retriever.py              # Dense, BM25, RRF hybrid & CrossEncoder search
│       ├── mcp_server.py             # FastMCP HTTP server exposing search_knowledge_base
│       ├── agent.py                  # LangGraph CRAG workflow & traced runner
│       └── eval/
│           ├── dataset.py            # Pydantic golden dataset & threshold schemas
│           ├── langfuse_tracker.py   # Langfuse dataset/trace sync + local JSONL fallback
│           ├── metrics.py            # DeepEval & deterministic RAG/agent metrics
│           └── runner.py             # Ablation comparator, report builder & CLI gate
├── tests/
│   ├── test_crag.py                  # Unit tests for ingestion, grading, and graph routing
│   └── test_eval_pipeline.py         # EDD dataset/metric tests & CI regression gate
├── .env.example                      # Environment variable template
├── .gitignore
├── .python-version
├── langgraph.json                    # LangGraph Studio / CLI configuration
├── pyproject.toml                    # uv project metadata & dependencies
└── README.md
```

## Quickstart

### Prerequisites

- Python `3.14+`
- [`uv`](https://docs.astral.sh/uv/)
- A Google Gemini API key (`GOOGLE_API_KEY`) for live agent execution or `deepeval_gemini` judging
- A Tavily API key (`TAVILY_API_KEY`) for live web fallback
- *(Optional)* Langfuse keys (`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`) for remote trace & dataset tracking

### 1. Clone and install dependencies

```bash
git clone https://github.com/BVishal25/hybrid-search-CRAG-with-eval.git
cd hybrid-search-CRAG-with-eval
uv sync --dev
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY and TAVILY_API_KEY (and optional LANGFUSE_* keys)
```

### 3. Build the Qdrant hybrid index

```bash
uv run crag-ingest
```

This extracts and chunks files from `data/raw/` into `qdrant_storage/` under the `tamilnadu_registration_laws` collection.

### 4. Run the Automated Evaluation & Regression Gate

Run the full 3-stage ablation (`dense` -> `hybrid` -> `hybrid_rerank`) and regenerate `reports/EXPERIMENT_REPORT.md`:

```bash
uv run crag-eval --compare --gate
```

Or run the single-command CI test & regression gate suite:

```bash
uv run ruff check src tests
uv run pytest -v
```

### 5. Run the FastMCP Server & CRAG Agent

In terminal 1:

```bash
uv run crag-mcp
```

In terminal 2, run either **LangGraph Dev Server**:

```bash
uv run langgraph dev
```

Or query directly from the CLI:

```bash
uv run crag-agent "What amendments were made to the Tamil Nadu Registration Act in 2013?"
```

## Documentation

- [Developer Guide (Concepts, Code Structure & Links)](docs/developer_guide.md)
- [Architecture Overview](docs/architecture.md)
- [Usage & Configuration Guide](docs/usage.md)
- [EDD Experiment Report](reports/EXPERIMENT_REPORT.md)
