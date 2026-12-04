"""Lightweight Streamlit UI for the PIB India's Health Transformation RAG assistant."""

from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run src/app.py` puts src/ on sys.path, not the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.config import PIB_URL, get_settings
from src.embeddings import GeminiEmbedder
from src.rag import GeminiGenerator, RAGPipeline
from src.vector_store import VectorStore

SAMPLE_QUESTIONS = [
    "What is AB-PMJAY and who does it cover?",
    "How many Ayushman Arogya Mandirs have been operationalised and what services do they offer?",
    "What is PM-ABHIM and how does it improve pandemic preparedness?",
    "How is artificial intelligence being used in India's healthcare delivery?",
    "What does the document say about India's GDP growth or space programme?",
]


@st.cache_resource(show_spinner="Loading vector index and Gemini clients...")
def load_pipeline() -> RAGPipeline:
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


def main() -> None:
    st.set_page_config(
        page_title="PIB Health Transformation RAG Q&A",
        page_icon="🏥",
        layout="centered",
    )

    settings = get_settings()
    st.title("India's Health Transformation — RAG Q&A")
    st.caption(
        f"Grounded strictly in the [PIB Backgrounder]({PIB_URL}) | "
        f"Embeddings: `{settings.embed_model}` | LLM: `{settings.llm_model}`"
    )

    with st.sidebar:
        st.header("Retrieval Settings")
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=8, value=settings.top_k)
        min_sim = st.slider(
            "Min Cosine Similarity",
            min_value=0.0,
            max_value=0.8,
            value=float(settings.min_similarity),
            step=0.02,
            help="Queries below this threshold trigger safe abstention instead of guessing.",
        )
        show_chunks = st.checkbox("Show retrieved sections & scores", value=True)

    if "question_input" not in st.session_state:
        st.session_state["question_input"] = ""

    st.markdown("**Try a sample question:**")
    cols = st.columns(2)
    for idx, sample in enumerate(SAMPLE_QUESTIONS):
        if cols[idx % 2].button(sample, key=f"sample_{idx}", use_container_width=True):
            st.session_state["question_input"] = sample

    question = st.text_input(
        "Ask a question about India's Health Transformation:",
        key="question_input",
        placeholder="e.g., What is eSanjeevani and how many consultations has it recorded?",
    )

    if st.button("Ask", type="primary") or (question and st.session_state.get("auto_run")):
        if not question.strip():
            st.warning("Please enter a question first.")
            return
        try:
            pipeline = load_pipeline()
            with st.spinner("Searching PIB chunks and generating grounded answer..."):
                resp = pipeline.answer(
                    question,
                    top_k=top_k,
                    min_similarity=min_sim,
                )
        except Exception as exc:
            st.error(f"Error running RAG pipeline: {exc}")
            return

        st.subheader("Answer")
        if resp.abstained:
            st.info(resp.answer)
        else:
            st.success(resp.answer)

        if show_chunks:
            st.subheader("Retrieved Source Sections")
            if not resp.sources:
                st.caption(
                    f"No chunks exceeded the similarity threshold ({min_sim:.2f}). "
                    f"Highest raw cosine score: {resp.top_similarity:.3f}."
                )
            for res in resp.sources:
                c = res.chunk
                label = (
                    f"[{res.rank}] {c.chunk_id} — {c.section_title} "
                    f"(Cosine: {res.score:.3f} | {c.word_count} words)"
                )
                with st.expander(label, expanded=(res.rank == 1)):
                    st.caption(f"Major Section: {c.major_section}")
                    st.write(c.text)


if __name__ == "__main__":
    main()
