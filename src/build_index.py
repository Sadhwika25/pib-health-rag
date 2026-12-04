"""One-command pipeline to ingest the PIB page, chunk it, and build the vector index."""

from __future__ import annotations

import argparse

from src.chunker import build_chunks_from_blocks
from src.config import get_settings
from src.embeddings import GeminiEmbedder
from src.ingest import run_ingest
from src.vector_store import VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest PIB India's Health Transformation page, chunk it, and build embeddings."
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Reuse data/raw/pib_health_transformation.html if already downloaded.",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Run ingestion and chunking only (does not require GEMINI_API_KEY).",
    )
    args = parser.parse_args()

    settings = get_settings()
    print("[1/3] Ingesting PIB backgrounder...")
    metadata, blocks = run_ingest(use_cache=args.use_cache)
    print(f"      Title: {metadata['title']} | Blocks extracted: {len(blocks)}")

    print("[2/3] Chunking document into 200-500 word semantic sections...")
    chunks = build_chunks_from_blocks(blocks, settings=settings)
    word_counts = [c.word_count for c in chunks]
    print(
        f"      Created {len(chunks)} chunks "
        f"(min={min(word_counts)}w, max={max(word_counts)}w, total={sum(word_counts)}w)"
    )

    if args.skip_embeddings:
        print("[3/3] Skipped embeddings (--skip-embeddings).")
        return

    print(
        f"[3/3] Computing embeddings ({settings.embed_model}, dim={settings.embedding_dim})..."
    )
    embedder = GeminiEmbedder(
        api_key=settings.gemini_api_key,
        model=settings.embed_model,
        output_dimensionality=settings.embedding_dim,
    )
    store = VectorStore.build_and_save(
        chunks=chunks,
        embedder=embedder,
        embed_model=settings.embed_model,
    )
    print(
        f"      Saved {len(store.chunks)} embeddings of shape {store.embeddings.shape}."
    )


if __name__ == "__main__":
    main()
