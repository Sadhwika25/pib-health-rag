"""Unit tests for grounded RAG prompting and abstention behavior."""

import numpy as np

from src.chunker import Chunk
from src.config import Settings
from src.rag import ABSTENTION_MESSAGE, RAGPipeline
from src.vector_store import VectorStore


class FakeEmbedder:
    def embed_documents(self, texts):
        return np.eye(len(texts), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if "cricket" in query.lower():
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)


class FakeGenerator:
    def __init__(self) -> None:
        self.last_prompt: str = ""

    def generate(self, system_instruction: str, prompt: str) -> str:
        self.last_prompt = prompt
        assert "ONLY using facts explicitly stated" in system_instruction
        return "AB-PMJAY covers up to Rs. 5 lakh per family per year [chunk_01]."


def _sample_store() -> VectorStore:
    chunks = [
        Chunk(
            chunk_id="chunk_01",
            major_section="Ayushman Bharat",
            section_title="AB-PMJAY",
            subsections=["AB-PMJAY"],
            text="AB-PMJAY provides free health insurance up to Rs. 5 lakh per family.",
            embedding_text="AB-PMJAY",
            word_count=200,
        ),
        Chunk(
            chunk_id="chunk_02",
            major_section="Ayushman Bharat",
            section_title="PM-ABHIM",
            subsections=["PM-ABHIM"],
            text="PM-ABHIM strengthens pandemic preparedness infrastructure.",
            embedding_text="PM-ABHIM",
            word_count=200,
        ),
    ]
    embeddings = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    return VectorStore(chunks=chunks, embeddings=embeddings)


def test_rag_returns_grounded_answer_with_sources() -> None:
    gen = FakeGenerator()
    pipeline = RAGPipeline(
        vector_store=_sample_store(),
        embedder=FakeEmbedder(),
        generator=gen,
        settings=Settings(gemini_api_key="test", min_similarity=0.5, top_k=2),
    )
    resp = pipeline.answer("What is AB-PMJAY?")
    assert not resp.abstained
    assert "[chunk_01]" in resp.answer
    assert len(resp.sources) == 1
    assert "What is AB-PMJAY?" in gen.last_prompt


def test_rag_abstains_without_calling_llm_when_below_threshold() -> None:
    class NeverCalledGenerator:
        def generate(self, system_instruction: str, prompt: str) -> str:
            raise AssertionError("LLM should not be called for below-threshold queries.")

    pipeline = RAGPipeline(
        vector_store=_sample_store(),
        embedder=FakeEmbedder(),
        generator=NeverCalledGenerator(),
        settings=Settings(gemini_api_key="test", min_similarity=0.5, top_k=2),
    )
    resp = pipeline.answer("Who won the cricket world cup?")
    assert resp.abstained
    assert resp.answer == ABSTENTION_MESSAGE
    assert resp.sources == []
