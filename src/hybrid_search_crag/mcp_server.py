"""FastMCP server exposing hybrid search over the Qdrant knowledge base."""

from __future__ import annotations

import asyncio
from typing import Any

from fastmcp import FastMCP

from hybrid_search_crag.config import MCP_HOST, MCP_PORT
from hybrid_search_crag.retriever import HybridRetriever, RetrievalMode

mcp = FastMCP(name="Hybrid_RAG_Server")

_retriever: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    """Return a lazily initialized singleton HybridRetriever."""
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(use_reranker=True)
    return _retriever


@mcp.tool
async def search_knowledge_base(
    query: str,
    top_k: int = 4,
    prefetch_k: int = 20,
    mode: RetrievalMode | None = None,
) -> list[dict[str, Any]]:
    """Search the Tamil Nadu registration laws knowledge base using hybrid search.

    Combines dense BGE embeddings and BM25 sparse search fused via Reciprocal Rank
    Fusion (RRF), followed by cross-encoder reranking.

    Args:
        query: The specific query or question to look up.
        top_k: Number of final reranked chunks to return (default: 4).
        prefetch_k: Number of candidate chunks to retrieve before reranking (default: 20).
        mode: Optional retrieval mode override ('dense', 'bm25', 'hybrid', 'hybrid_rerank').

    Returns:
        A list of relevant document chunks with source metadata and relevance scores.
    """
    retriever = get_retriever()
    # Offload synchronous Qdrant + CrossEncoder work so the MCP event loop stays responsive.
    return await asyncio.to_thread(
        retriever.search,
        query=query,
        prefetch_k=prefetch_k,
        top_k=top_k,
        mode=mode,
    )


def main() -> None:
    """CLI entrypoint to run the FastMCP HTTP server."""
    mcp.run(transport="http", host=MCP_HOST, port=MCP_PORT)


if __name__ == "__main__":
    main()
