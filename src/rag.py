"""Grounded RAG prompt builder and answer generation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from google import genai

from src.config import Settings, get_settings
from src.embeddings import Embedder
from src.vector_store import SearchResult, VectorStore

ABSTENTION_MESSAGE = (
    "I cannot find this information in the provided PIB document on India's Health Transformation."
)

SYSTEM_INSTRUCTION = """You are a precise, fact-grounded assistant for the Press Information Bureau (PIB) backgrounder titled "India's Health Transformation".

Follow these rules strictly:
1. Answer ONLY using facts explicitly stated in the provided Context Chunks below.
2. Do NOT use outside knowledge, extrapolate statistics, or guess missing details.
3. Keep the answer short, clear, and directly focused on the user's question (typically 2-5 concise sentences or brief bullet points).
4. Cite the source chunk ID(s) inline, e.g. [chunk_03].
5. If the Context Chunks do not contain enough information to answer the question, reply with:
"I cannot find this information in the provided PIB document on India's Health Transformation."
"""


class TextGenerator(Protocol):
    """Protocol for LLM text generation backends."""

    def generate(self, system_instruction: str, prompt: str) -> str:
        """Generate an answer given system instructions and a user prompt."""


class GeminiGenerator:
    """Gemini text generator via the google-genai Interactions API with model fallback."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        fallback_models: tuple[str, ...] | None = None,
        max_output_tokens: int = 2048,
    ) -> None:
        settings = get_settings()
        resolved_key = (api_key or settings.gemini_api_key).strip()
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Set it in your .env file or environment."
            )
        self.model = model or settings.llm_model
        self.fallback_models = (
            fallback_models
            if fallback_models is not None
            else settings.fallback_llm_models
        )
        self.max_output_tokens = max_output_tokens
        self.client = genai.Client(api_key=resolved_key)
        self.last_used_model: str = self.model

    def generate(self, system_instruction: str, prompt: str) -> str:
        """Generate a grounded answer using Gemini Interactions API with transient fallback."""
        candidates = [self.model, *[m for m in self.fallback_models if m != self.model]]
        last_exc: Exception | None = None
        for candidate_model in candidates:
            try:
                interaction = self.client.interactions.create(
                    model=candidate_model,
                    input=prompt,
                    system_instruction=system_instruction,
                    store=False,
                    # Gemini 3.5+ ignores sampling params such as temperature.
                    # The token cap also counts thinking tokens, so keep headroom.
                    generation_config={"max_output_tokens": self.max_output_tokens},
                )
                text = (interaction.output_text or "").strip()
                if not text:
                    last_exc = RuntimeError(f"{candidate_model} returned an empty answer.")
                    continue
                self.last_used_model = candidate_model
                return text
            except Exception as exc:
                msg = str(exc).lower()
                is_transient = any(
                    code in msg
                    for code in ("503", "429", "service_unavailable", "high demand", "unavailable")
                )
                if not is_transient:
                    raise
                last_exc = exc
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No LLM model candidates configured.")


def is_abstention(answer: str) -> bool:
    """True when the reply is empty or opens with a refusal (a partial answer is not one)."""
    text = answer.strip().strip("\"'* ").lower()
    return not text or text.startswith("i cannot find this information")


@dataclass(frozen=True)
class RAGResponse:
    """Complete output from a single RAG query."""

    question: str
    answer: str
    sources: list[SearchResult]
    abstained: bool
    top_similarity: float


def format_context(results: list[SearchResult]) -> str:
    """Format retrieved chunks cleanly for the LLM prompt."""
    sections: list[str] = []
    for res in results:
        c = res.chunk
        sections.append(
            f"[{c.chunk_id}] Section: {c.section_title} (Major Section: {c.major_section} | Similarity: {res.score:.3f})\n"
            f"{c.text}"
        )
    return "\n\n---\n\n".join(sections)


def build_rag_prompt(question: str, results: list[SearchResult]) -> str:
    """Construct the grounded RAG prompt containing context chunks and user question."""
    context_block = format_context(results)
    return (
        f"Context Chunks:\n\n{context_block}\n\n"
        f"---\n\n"
        f"Question: {question.strip()}\n\n"
        f"Provide a short, clear answer grounded strictly in the Context Chunks above, with inline [chunk_id] citations."
    )


class RAGPipeline:
    """End-to-end semantic search + grounded generation pipeline."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: Embedder,
        generator: TextGenerator,
        settings: Settings | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.generator = generator
        self.settings = settings or get_settings()

    def answer(
        self,
        question: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> RAGResponse:
        """Embed question, retrieve top-k chunks, and generate a grounded answer."""
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Question must not be empty.")

        k = top_k if top_k is not None else self.settings.top_k
        threshold = (
            min_similarity if min_similarity is not None else self.settings.min_similarity
        )

        query_vec = self.embedder.embed_query(cleaned)
        top_raw = self.vector_store.top_raw_score(query_vec)
        results = self.vector_store.search(
            query_vector=query_vec,
            top_k=k,
            min_similarity=threshold,
        )

        if not results:
            return RAGResponse(
                question=cleaned,
                answer=ABSTENTION_MESSAGE,
                sources=[],
                abstained=True,
                top_similarity=top_raw,
            )

        prompt = build_rag_prompt(cleaned, results)
        raw_answer = self.generator.generate(SYSTEM_INSTRUCTION, prompt)
        abstained = is_abstention(raw_answer)
        return RAGResponse(
            question=cleaned,
            answer=ABSTENTION_MESSAGE if abstained else raw_answer,
            sources=results,
            abstained=abstained,
            top_similarity=top_raw,
        )
