"""Unit tests for NumPy cosine similarity vector search and thresholding."""

import numpy as np

from src.chunker import Chunk
from src.vector_store import VectorStore


def _make_chunk(cid: str, title: str) -> Chunk:
    text = f"{title} " + " ".join(["content"] * 210)
    return Chunk(
        chunk_id=cid,
        major_section="Major",
        section_title=title,
        subsections=[title],
        text=text,
        embedding_text=text,
        word_count=len(text.split()),
    )


def test_cosine_similarity_ranking_and_threshold() -> None:
    chunks = [
        _make_chunk("chunk_01", "AB-PMJAY"),
        _make_chunk("chunk_02", "Ayushman Arogya Mandirs"),
        _make_chunk("chunk_03", "Tele-MANAS"),
    ]
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.6, 0.8, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    store = VectorStore(chunks=chunks, embeddings=embeddings)

    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    results = store.search(query, top_k=2, min_similarity=0.5)
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "chunk_01"
    assert np.isclose(results[0].score, 1.0)
    assert results[1].chunk.chunk_id == "chunk_02"
    assert np.isclose(results[1].score, 0.6)

    # Unrelated orthogonal query should yield empty results above threshold
    ortho_query = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    filtered = store.search(ortho_query, top_k=3, min_similarity=0.9)
    assert filtered == []
