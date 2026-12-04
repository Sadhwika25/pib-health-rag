"""Embedding generation using Gemini's text embedding model with L2 normalization."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np
from google import genai
from google.genai import types

from src.config import Settings, get_settings


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a sequence of document chunks into a 2D unit-normalized float32 array."""

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single search query into a 1D unit-normalized float32 array."""


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize rows (or a 1D vector) to unit L2 norm."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr if norm == 0.0 else (arr / norm).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


class GeminiEmbedder:
    """Wrapper around Gemini `gemini-embedding-001` for asymmetric RAG retrieval."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        output_dimensionality: int | None = None,
        batch_size: int = 20,
    ) -> None:
        settings: Settings = get_settings()
        resolved_key = (api_key or settings.gemini_api_key).strip()
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Set it in your .env file or environment."
            )
        self.model = model or settings.embed_model
        self.output_dimensionality = output_dimensionality or settings.embedding_dim
        self.batch_size = batch_size
        self.client = genai.Client(api_key=resolved_key)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Compute RETRIEVAL_DOCUMENT embeddings in batches and L2-normalize."""
        if not texts:
            return np.empty((0, self.output_dimensionality), dtype=np.float32)

        all_vectors: list[list[float]] = []
        text_list = list(texts)
        for start in range(0, len(text_list), self.batch_size):
            batch = text_list[start : start + self.batch_size]
            response = self.client.models.embed_content(
                model=self.model,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=self.output_dimensionality,
                ),
            )
            for emb in response.embeddings:
                all_vectors.append(list(emb.values))

        return l2_normalize(np.array(all_vectors, dtype=np.float32))

    def embed_query(self, query: str) -> np.ndarray:
        """Compute a RETRIEVAL_QUERY embedding and L2-normalize."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query must not be empty.")
        response = self.client.models.embed_content(
            model=self.model,
            contents=cleaned,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=self.output_dimensionality,
            ),
        )
        vec = np.array(response.embeddings[0].values, dtype=np.float32)
        return l2_normalize(vec)
