"""Centralized configuration for Hybrid Search CRAG."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data" / "raw")))
DB_PATH = Path(os.getenv("QDRANT_DB_PATH", str(PROJECT_ROOT / "qdrant_storage")))
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "tamilnadu_registration_laws")

DENSE_MODEL = os.getenv("DENSE_MODEL", "BAAI/bge-small-en-v1.5")
DENSE_VECTOR_SIZE = int(os.getenv("DENSE_VECTOR_SIZE", "384"))
SPARSE_MODEL = os.getenv("SPARSE_MODEL", "Qdrant/BM25")
CROSS_ENCODER_MODEL = os.getenv(
    "CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))

MCP_HOST = os.getenv("MCP_HOST", "localhost")
MCP_PORT = int(os.getenv("MCP_PORT", "8080"))
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", f"http://{MCP_HOST}:{MCP_PORT}/mcp")

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-4-hydrogen")
TAVILY_MAX_RESULTS = int(os.getenv("TAVILY_MAX_RESULTS", "3"))
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid_rerank")

# Langfuse observability (optional; local JSONL tracking works when unset)
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

# Regression gate thresholds (enforced by pytest / CI)
EVAL_DATASET_PATH = Path(
    os.getenv("EVAL_DATASET_PATH", str(PROJECT_ROOT / "eval" / "golden_dataset.json"))
)
EVAL_REPORTS_DIR = Path(
    os.getenv("EVAL_REPORTS_DIR", str(PROJECT_ROOT / "reports" / "experiments"))
)
