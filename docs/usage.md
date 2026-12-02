# Usage & Configuration Guide

## Environment Variables

Copy `.env.example` to `.env` and fill in your API keys. All settings below can also be overridden via environment variables (see `src/hybrid_search_crag/config.py`):

| Variable | Default | Description |
| --- | --- | --- |
| `GOOGLE_API_KEY` | *(required)* | Google Gemini API key used by `ChatGoogleGenerativeAI`. |
| `TAVILY_API_KEY` | *(required)* | Tavily API key used by `TavilySearchResults` fallback. |
| `LLM_MODEL` | `gemini-4-hydrogen` | Gemini model identifier for grading, rewriting, and generation. |
| `DATA_DIR` | `./data/raw` | Directory containing source `.pdf`, `.txt`, or `.md` documents. |
| `QDRANT_DB_PATH` | `./qdrant_storage` | Local directory for Qdrant storage. |
| `QDRANT_COLLECTION` | `tamilnadu_registration_laws` | Qdrant collection name. |
| `DENSE_MODEL` | `BAAI/bge-small-en-v1.5` | FastEmbed dense embedding model (384 dimensions). |
| `SPARSE_MODEL` | `Qdrant/BM25` | FastEmbed sparse BM25 model. |
| `CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | SentenceTransformers cross-encoder reranker model. |
| `CHUNK_SIZE` | `800` | Character chunk size for ingestion. |
| `CHUNK_OVERLAP` | `120` | Character overlap between consecutive chunks. |
| `MCP_HOST` | `localhost` | Bind host for the FastMCP HTTP server. |
| `MCP_PORT` | `8080` | Port for the FastMCP HTTP server. |
| `MCP_SERVER_URL` | `http://localhost:8080/mcp` | Endpoint URL used by the LangGraph `retrieve_mcp` node. |
| `TAVILY_MAX_RESULTS` | `3` | Number of Tavily results fetched on fallback. |
| `RETRIEVAL_MODE` | `hybrid_rerank` | Default retrieval mode (`dense`, `bm25`, `hybrid`, `hybrid_rerank`). |
| `LANGFUSE_PUBLIC_KEY` | `""` | *(Optional)* Langfuse public key for remote trace/dataset sync. |
| `LANGFUSE_SECRET_KEY` | `""` | *(Optional)* Langfuse secret key for remote trace/dataset sync. |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | *(Optional)* Langfuse server host URL. |
| `EVAL_DATASET_PATH` | `./eval/golden_dataset.json` | Path to the labeled golden evaluation dataset. |
| `EVAL_REPORTS_DIR` | `./reports/experiments` | Output directory for experiment JSON reports. |

## CLI Commands

After installing with `uv sync --dev`, four entrypoints are available:

1. **Ingest documents into Qdrant**:
   ```bash
   uv run crag-ingest
   ```
   Place any `.pdf`, `.txt`, or `.md` files into `data/raw/` before running `crag-ingest`. Re-running rebuilds the Qdrant collection cleanly.

2. **Run evaluations & regression gates (`crag-eval`)**:
   - **Full 3-stage ablation + Markdown report**:
     ```bash
     uv run crag-eval --compare --gate
     ```
   - **Single mode gate check**:
     ```bash
     uv run crag-eval --mode hybrid_rerank --top-k 5 --prefetch-k 20 --gate
     ```
   - **Live LLM + DeepEval Gemini judge**:
     ```bash
     uv run crag-eval --agent-mode live --judge-mode deepeval_gemini --gate
     ```

3. **Start the FastMCP server**:
   ```bash
   uv run crag-mcp
   ```
   Serves the `search_knowledge_base` tool over HTTP at `http://localhost:8080/mcp`.

4. **Query the CRAG agent**:
   - **CLI**:
     ```bash
     uv run crag-agent "What is the purpose of Tamil Nadu Act 28 of 2013?"
     ```
   - **LangGraph Dev Server**:
     ```bash
     uv run langgraph dev
     ```
     Uses `langgraph.json` to expose the compiled `crag` graph (`./src/hybrid_search_crag/agent.py:crag_app`).
