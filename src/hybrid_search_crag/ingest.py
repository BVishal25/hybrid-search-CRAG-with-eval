"""Document ingestion and Qdrant hybrid index builder."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

from hybrid_search_crag.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_DIR,
    DB_PATH,
    DENSE_MODEL,
    DENSE_VECTOR_SIZE,
    SPARSE_MODEL,
)


def extract_text_from_file(file_path: Path) -> str:
    """Extract plain text from a PDF, TXT, or Markdown file."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix in {".txt", ".md"}:
        return file_path.read_text(encoding="utf-8")
    return ""


def load_and_chunk_folder(
    folder_path: Path,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Load supported documents (.pdf, .txt, .md) from a folder and split into chunks."""
    if not folder_path.exists():
        raise FileNotFoundError(f"Data directory does not exist: {folder_path}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    all_chunks: list[dict[str, Any]] = []

    for file_path in sorted(folder_path.iterdir()):
        if not file_path.is_file():
            continue

        text = extract_text_from_file(file_path)
        if not text.strip():
            continue

        for idx, chunk in enumerate(splitter.split_text(text)):
            all_chunks.append(
                {
                    "text": chunk,
                    "source": file_path.name,
                    "chunk_index": idx,
                }
            )

    return all_chunks


def build_qdrant_index(
    data_dir: Path = DATA_DIR,
    db_path: Path = DB_PATH,
    collection_name: str = COLLECTION_NAME,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> int:
    """Rebuild the Qdrant hybrid (dense + BM25 sparse) collection from local documents."""
    db_path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(db_path))
    try:
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)

        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=DENSE_VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )

        chunks = load_and_chunk_folder(
            data_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        if not chunks:
            print(f"No chunks extracted from {data_dir}.")
            return 0

        print(f"Loaded {len(chunks)} chunks from {data_dir}. Indexing into Qdrant...")
        points = [
            models.PointStruct(
                id=uuid.uuid4().hex,
                vector={
                    "dense": models.Document(text=item["text"], model=DENSE_MODEL),
                    "sparse": models.Document(text=item["text"], model=SPARSE_MODEL),
                },
                payload=item,
            )
            for item in chunks
        ]
        client.upsert(collection_name=collection_name, points=points)
        print(f"Indexing complete: {len(points)} chunks stored in '{collection_name}'.")
        return len(points)
    finally:
        client.close()


def main() -> None:
    """CLI entrypoint for building the Qdrant hybrid index."""
    build_qdrant_index()


if __name__ == "__main__":
    main()
