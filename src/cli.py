"""Interactive and single-shot CLI for the PIB Health Transformation RAG assistant."""

from __future__ import annotations

import argparse
import sys

from src.config import get_settings
from src.embeddings import GeminiEmbedder
from src.rag import GeminiGenerator, RAGPipeline, RAGResponse
from src.vector_store import VectorStore


def _build_pipeline() -> RAGPipeline:
    settings = get_settings()
    store = VectorStore.load()
    embedder = GeminiEmbedder(
        api_key=settings.gemini_api_key,
        model=settings.embed_model,
        output_dimensionality=settings.embedding_dim,
    )
    generator = GeminiGenerator(
        api_key=settings.gemini_api_key,
        model=settings.llm_model,
    )
    return RAGPipeline(
        vector_store=store,
        embedder=embedder,
        generator=generator,
        settings=settings,
    )


def _print_response(resp: RAGResponse, show_sources: bool = True) -> None:
    print("\n" + "=" * 72)
    print("ANSWER:")
    print(resp.answer)
    if show_sources:
        print("\nRETRIEVED SECTIONS:")
        if not resp.sources:
            print(
                f"  (No chunks met the similarity threshold; highest raw score = {resp.top_similarity:.3f})"
            )
        for res in resp.sources:
            snippet = res.chunk.text.replace("\n", " ")[:180].strip()
            print(
                f"  [{res.rank}] {res.chunk.chunk_id} | score={res.score:.3f} | "
                f"{res.chunk.section_title} ({res.chunk.word_count}w)"
            )
            print(f"      \"{snippet}...\"")
    print("=" * 72 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ask questions about PIB's India's Health Transformation backgrounder."
    )
    parser.add_argument(
        "-q",
        "--question",
        type=str,
        default=None,
        help="Run a single question and exit.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of chunks to retrieve (overrides TOP_K).",
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=None,
        help="Minimum cosine similarity threshold (overrides MIN_SIMILARITY).",
    )
    parser.add_argument(
        "--no-sources",
        action="store_true",
        help="Hide retrieved chunks and similarity scores.",
    )
    args = parser.parse_args()

    try:
        pipeline = _build_pipeline()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Setup error: {exc}", file=sys.stderr)
        return 1

    if args.question:
        try:
            resp = pipeline.answer(
                args.question,
                top_k=args.top_k,
                min_similarity=args.min_similarity,
            )
        except Exception as exc:
            print(f"Request failed: {exc}", file=sys.stderr)
            return 1
        _print_response(resp, show_sources=not args.no_sources)
        return 0

    print("PIB Health Transformation RAG Assistant (CLI)")
    print("Type your question and press Enter. Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            question = input("Ask> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", ":q"}:
            print("Goodbye.")
            break
        try:
            resp = pipeline.answer(
                question,
                top_k=args.top_k,
                min_similarity=args.min_similarity,
            )
        except Exception as exc:
            print(f"Request failed: {exc}", file=sys.stderr)
            continue
        _print_response(resp, show_sources=not args.no_sources)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
