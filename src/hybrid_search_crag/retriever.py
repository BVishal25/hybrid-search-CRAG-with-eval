"""Hybrid dense + sparse Qdrant retriever with optional cross-encoder reranking."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder

from hybrid_search_crag.config import (
    COLLECTION_NAME,
    CROSS_ENCODER_MODEL,
    DB_PATH,
    DENSE_MODEL,
    RETRIEVAL_MODE,
    SPARSE_MODEL,
)

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]
VALID_RETRIEVAL_MODES: tuple[str, ...] = ("dense", "bm25", "hybrid", "hybrid_rerank")


class HybridRetriever:
    """Performs dense, BM25, or RRF-fused hybrid search in Qdrant with optional reranking."""

    def __init__(
        self,
        db_path: str | Path = DB_PATH,
        collection_name: str = COLLECTION_NAME,
        use_reranker: bool = True,
        cross_encoder_model: str = CROSS_ENCODER_MODEL,
        mode: RetrievalMode | None = None,
    ) -> None:
        """Initialize Qdrant local client and optional cross-encoder reranker."""
        self.client = QdrantClient(path=str(db_path))
        self.collection_name = collection_name
        resolved_mode: str = mode or (
            RETRIEVAL_MODE if use_reranker else "hybrid"
        )
        if resolved_mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(
                f"Unsupported retrieval mode '{resolved_mode}'. "
                f"Expected one of {VALID_RETRIEVAL_MODES}."
            )
        self.mode: RetrievalMode = resolved_mode  # type: ignore[assignment]
        self.use_reranker = use_reranker and self.mode == "hybrid_rerank"
        self.reranker = (
            CrossEncoder(cross_encoder_model) if self.use_reranker else None
        )

    def _query_raw(
        self, query: str, mode: RetrievalMode, prefetch_k: int, top_k: int
    ) -> list[Any]:
        """Execute dense-only, sparse-BM25-only, or RRF-fused Qdrant query."""
        if mode == "dense":
            return self.client.query_points(
                collection_name=self.collection_name,
                query=models.Document(text=query, model=DENSE_MODEL),
                using="dense",
                limit=top_k,
                with_payload=True,
            ).points

        if mode == "bm25":
            return self.client.query_points(
                collection_name=self.collection_name,
                query=models.Document(text=query, model=SPARSE_MODEL),
                using="sparse",
                limit=top_k,
                with_payload=True,
            ).points

        return self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=models.Document(text=query, model=DENSE_MODEL),
                    using="dense",
                    limit=prefetch_k,
                ),
                models.Prefetch(
                    query=models.Document(text=query, model=SPARSE_MODEL),
                    using="sparse",
                    limit=prefetch_k,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=prefetch_k if mode == "hybrid_rerank" else top_k,
            with_payload=True,
        ).points

    def search(
        self,
        query: str,
        prefetch_k: int = 20,
        top_k: int = 4,
        mode: RetrievalMode | None = None,
    ) -> list[dict[str, Any]]:
        """Run retrieval using the configured or overridden mode and optional reranker."""
        active_mode = mode or self.mode
        if active_mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(
                f"Unsupported retrieval mode '{active_mode}'. "
                f"Expected one of {VALID_RETRIEVAL_MODES}."
            )

        points = self._query_raw(
            query=query,
            mode=active_mode,
            prefetch_k=prefetch_k,
            top_k=top_k,
        )
        if not points:
            return []

        candidates = [
            {
                "text": pt.payload["text"],
                "source": pt.payload["source"],
                "chunk_index": pt.payload["chunk_index"],
                "rrf_score": float(pt.score),
            }
            for pt in points
            if pt.payload is not None
        ]

        if (
            active_mode == "hybrid_rerank"
            and self.use_reranker
            and self.reranker is not None
            and candidates
        ):
            pairs = [[query, c["text"]] for c in candidates]
            rerank_scores = self.reranker.predict(pairs)
            for candidate, score in zip(candidates, rerank_scores):
                candidate["rerank_score"] = float(score)

            max_rerank = max(c["rerank_score"] for c in candidates)
            # Only let the cross-encoder reorder candidates when at least one hit is
            # reasonably relevant; for negative/unanswerable queries, keep RRF ranking.
            if max_rerank > -3.0:
                candidates.sort(key=lambda item: item["rerank_score"], reverse=True)

            top_score = candidates[0]["rerank_score"]
            if top_score > 0.0 and len(candidates) > 1:
                cutoff = max(-0.70, top_score - 2.4)
                pruned = [c for c in candidates[:top_k] if c["rerank_score"] >= cutoff]
                selected = pruned or candidates[:1]
            elif top_score > -1.5 and len(candidates) > 1:
                cutoff = top_score - 0.85
                pruned = [c for c in candidates[:top_k] if c["rerank_score"] >= cutoff]
                selected = pruned or candidates[:1]
            else:
                selected = candidates[:top_k]

            # Expand the top hit with immediate sibling chunks (+/-1) from the same
            # document so notifications split across 800-char boundaries stay intact.
            if top_score > -1.5:
                selected = self._expand_top_hit_window(selected)
            return selected

        return candidates[:top_k]

    def _expand_top_hit_window(
        self, selected: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Attach adjacent (+/-1) sibling chunks to the top hit when present in Qdrant."""
        if not selected:
            return selected
        top = selected[0]
        src = str(top["source"])
        idx = int(top["chunk_index"])
        neighbor_indices = [i for i in (idx - 1, idx + 1) if i >= 0]
        if not neighbor_indices:
            return selected

        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source", match=models.MatchValue(value=src)
                    ),
                    models.FieldCondition(
                        key="chunk_index", match=models.MatchAny(any=neighbor_indices)
                    ),
                ]
            ),
            limit=len(neighbor_indices),
            with_payload=True,
        )
        neighbors = {
            int(pt.payload["chunk_index"]): str(pt.payload["text"])
            for pt in points
            if pt.payload is not None
        }
        if not neighbors:
            return selected

        parts: list[str] = []
        absorbed = {idx}
        if (idx - 1) in neighbors:
            parts.append(neighbors[idx - 1])
            absorbed.add(idx - 1)
        parts.append(str(top["text"]))
        if (idx + 1) in neighbors:
            parts.append(neighbors[idx + 1])
            absorbed.add(idx + 1)

        expanded_top = dict(top)
        expanded_top["text"] = "\n".join(parts)
        deduped_rest = [
            c
            for c in selected[1:]
            if not (str(c["source"]) == src and int(c["chunk_index"]) in absorbed)
        ]
        return [expanded_top, *deduped_rest]

    def close(self) -> None:
        """Close the underlying Qdrant client to release file locks."""
        self.client.close()


# Backwards-compatible alias for the original class name
HybridRetriver = HybridRetriever
