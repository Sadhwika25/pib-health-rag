"""Local NumPy vector store supporting exact cosine similarity search."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.chunker import Chunk, load_chunks
from src.config import CHUNKS_PATH, EMBEDDINGS_PATH, INDEX_META_PATH
from src.embeddings import Embedder, l2_normalize


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk paired with its cosine similarity score and rank."""

    chunk: Chunk
    score: float
    rank: int


class VectorStore:
    """In-memory vector index backed by persisted NumPy embeddings + JSON chunks."""

    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks vs {embeddings.shape[0]} embeddings."
            )
        self.chunks = chunks
        self.embeddings = l2_normalize(embeddings)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 4,
        min_similarity: float = 0.0,
    ) -> list[SearchResult]:
        """Return top-k chunks exceeding min_similarity ordered by cosine similarity."""
        if not self.chunks or top_k <= 0:
            return []

        q = l2_normalize(query_vector)
        if q.ndim != 1 or q.shape[0] != self.embeddings.shape[1]:
            raise ValueError(
                f"Query dimension {q.shape} does not match index dimension {self.embeddings.shape[1]}."
            )

        # Since both matrix rows and query vector are L2-normalized, dot product == cosine similarity.
        scores = self.embeddings @ q
        sorted_indices = np.argsort(scores)[::-1]

        results: list[SearchResult] = []
        for idx in sorted_indices[:top_k]:
            score = float(scores[idx])
            if score < min_similarity:
                continue
            results.append(
                SearchResult(
                    chunk=self.chunks[int(idx)],
                    score=score,
                    rank=len(results) + 1,
                )
            )
        return results

    def top_raw_score(self, query_vector: np.ndarray) -> float:
        """Return the highest raw cosine similarity across all chunks."""
        if not self.chunks:
            return 0.0
        q = l2_normalize(query_vector)
        return float(np.max(self.embeddings @ q))

    def save(
        self,
        embeddings_path: Path = EMBEDDINGS_PATH,
        meta_path: Path = INDEX_META_PATH,
        embed_model: str = "gemini-embedding-001",
    ) -> None:
        """Save L2-normalized embeddings matrix and index metadata to disk."""
        embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(embeddings_path, self.embeddings)
        meta = {
            "embed_model": embed_model,
            "num_chunks": len(self.chunks),
            "embedding_dim": int(self.embeddings.shape[1]) if self.embeddings.size else 0,
            "normalized": True,
            "similarity_metric": "cosine (dot product on unit-normalized vectors)",
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(
        cls,
        chunks_path: Path = CHUNKS_PATH,
        embeddings_path: Path = EMBEDDINGS_PATH,
    ) -> "VectorStore":
        """Load chunks and precomputed embeddings from disk."""
        if not chunks_path.exists():
            raise FileNotFoundError(
                f"Chunks file not found at {chunks_path}. Run ingestion first."
            )
        if not embeddings_path.exists():
            raise FileNotFoundError(
                f"Embeddings file not found at {embeddings_path}. Run index build first."
            )
        chunks = load_chunks(chunks_path)
        embeddings = np.load(embeddings_path)
        return cls(chunks=chunks, embeddings=embeddings)

    @classmethod
    def build_and_save(
        cls,
        chunks: list[Chunk],
        embedder: Embedder,
        embed_model: str = "gemini-embedding-001",
    ) -> "VectorStore":
        """Compute embeddings for chunks, construct the store, and save it."""
        texts = [c.embedding_text for c in chunks]
        matrix = embedder.embed_documents(texts)
        store = cls(chunks=chunks, embeddings=matrix)
        store.save(embed_model=embed_model)
        return store
