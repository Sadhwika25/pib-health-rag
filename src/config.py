"""Central configuration for the PIB Health Transformation RAG pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

PIB_URL = "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2269699&reg=48&lang=2"
RAW_HTML_PATH = PROJECT_ROOT / "data" / "raw" / "pib_health_transformation.html"
CLEAN_TEXT_PATH = PROJECT_ROOT / "data" / "processed" / "document.txt"
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.json"
EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "processed" / "embeddings.npy"
INDEX_META_PATH = PROJECT_ROOT / "data" / "processed" / "index_meta.json"


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables with safe defaults."""

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    embed_model: str = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()
    llm_model: str = os.getenv("GEMINI_LLM_MODEL", "gemini-3.5-flash-lite").strip()
    fallback_llm_models: tuple[str, ...] = tuple(
        m.strip()
        for m in os.getenv(
            "GEMINI_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-4-hydrogen"
        ).split(",")
        if m.strip()
    )
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "768"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    min_similarity: float = float(os.getenv("MIN_SIMILARITY", "0.62"))
    min_chunk_words: int = 200
    max_chunk_words: int = 500
    target_chunk_words: int = 340


def get_settings() -> Settings:
    """Return fresh Settings reading current environment variables."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    fallback_raw = os.getenv(
        "GEMINI_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-4-hydrogen"
    )
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        embed_model=os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip(),
        llm_model=os.getenv("GEMINI_LLM_MODEL", "gemini-3.5-flash-lite").strip(),
        fallback_llm_models=tuple(m.strip() for m in fallback_raw.split(",") if m.strip()),
        embedding_dim=int(os.getenv("EMBEDDING_DIM", "768")),
        top_k=int(os.getenv("TOP_K", "4")),
        min_similarity=float(os.getenv("MIN_SIMILARITY", "0.62")),
    )
