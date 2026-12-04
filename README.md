# India's Health Transformation — RAG Q&A Assistant

An end-to-end Retrieval-Augmented Generation (RAG) Q&A system grounded strictly in the Press Information Bureau (PIB) backgrounder **"India's Health Transformation"** ([PIB PRID=2269699](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2269699&reg=48&lang=2)).

Built without opaque framework abstractions so every stage—HTML ingestion, structure-aware chunking, embedding normalization, cosine similarity search, grounded prompting, and hallucination guardrails—is explicit, inspectable, and testable.

---

## Architecture Overview

```text
PIB HTML Page ──▶ [ingest.py] ──▶ [chunker.py] ──▶ [embeddings.py] ──▶ [vector_store.py]
 (single URL)      #PdfDiv DOM      17 chunks        gemini-embedding-001   embeddings.npy
                   cleaning &       (200-500w)       RETRIEVAL_DOCUMENT     + chunks.json
                   heading parse                     L2-normalized (768d)

User Question ──▶ [embeddings.py] ──▶ [vector_store.py] ──▶ [rag.py] ──▶ CLI / Streamlit UI
                  RETRIEVAL_QUERY      Top-K Cosine Dot      Threshold    Short cited answer
                  L2-normalized        Product + Filter      + Gemini     + retrieved snippets
                                                             3.5 Flash-Lite
```

---

## 1. Document Ingestion & Chunking

- **Source (`src/ingest.py`):** Downloads the PIB backgrounder HTML (with a browser `User-Agent` header and optional local cache at `data/raw/pib_health_transformation.html`).
- **DOM Extraction:** Targets the `#PdfDiv` release container using `beautifulsoup4` + `lxml`, strips layout wrappers and the trailing `References` URL list / `(Release ID: 2269699)` boilerplate, normalizes whitespace, and extracts an ordered sequence of `heading`, `para`, and `list` blocks.
- **Structure-Aware Chunking (`src/chunker.py`):**
  - Groups blocks by PIB major headings (e.g., *Ayushman Bharat*, *National Health Mission*, *Digital and Last-Mile Health Services*, *Artificial Intelligence*, *Medical Education*, *Alternative Healthcare*) and subsections (*AB-PMJAY*, *Ayushman Arogya Mandirs*, *PM-ABHIM*, *ABDM*, *eSanjeevani*, *Tele-MANAS*, etc.).
  - Merges short sibling subsections and splits large sections on paragraph/list boundaries so **every chunk strictly falls within 200–500 words**.
  - Saves clean extracted text to `data/processed/document.txt` and structured chunks to `data/processed/chunks.json`. Each chunk also stores an `embedding_text` prefixed with its `[Major Section / Section]` hierarchy so pronoun-heavy paragraphs retain full semantic context.

---

## 2. How & Where Embeddings Are Stored

- **Model (`src/embeddings.py`):** Uses Gemini's `gemini-embedding-001` via the `google-genai` SDK with `output_dimensionality=768` (Matryoshka Representation Learning) and asymmetric `task_type` hints:
  - `RETRIEVAL_DOCUMENT` when indexing chunks
  - `RETRIEVAL_QUERY` when embedding user questions
- **Normalization & Storage (`src/vector_store.py`):**
  - All vectors are L2-normalized (`float32`) and stored locally on disk:
    - `data/processed/embeddings.npy` — `(N, 768)` NumPy matrix
    - `data/processed/chunks.json` — chunk texts, section titles, and word counts
    - `data/processed/index_meta.json` — model name, dimensionality, and normalization metadata

---

## 3. How Semantic Search + RAG Works End-to-End

1. **Query Embedding:** The user's question is embedded with `task_type="RETRIEVAL_QUERY"` and L2-normalized.
2. **Exact Cosine Similarity (`VectorStore.search`):** Computes `scores = embeddings @ query_vector` (dot product on unit-normalized vectors equals cosine similarity) and selects the top-$k$ chunks above `MIN_SIMILARITY` (default `0.62`).
3. **Abstention Guardrail:** If no chunk clears `MIN_SIMILARITY`, the pipeline abstains immediately without calling the LLM, returning:
   > *"I cannot find this information in the provided PIB document on India's Health Transformation."*
4. **Grounded Generation (`src/rag.py`):** Formats the retrieved chunks with `[chunk_id]`, `section_title`, and similarity score into a strict prompt for `gemini-3.5-flash-lite` (with automatic transient fallback to `gemini-3.1-flash-lite`, `store=False`) instructing it to answer concisely using **only** the provided chunks and cite `[chunk_id]` inline.
5. **Interfaces (`src/cli.py`, `src/app.py`):** Both an interactive CLI and a lightweight Streamlit web UI display the grounded answer alongside retrieved section titles, cosine scores, and source snippets.

---

## 4. Setup & Run Instructions

### Prerequisites
- Python 3.11+ (tested with `uv` and Python 3.14)
- A Gemini API key (`GEMINI_API_KEY`)

### Installation

```bash
# Using uv (recommended)
uv sync --extra dev

# Or using pip
python -m venv .venv
.venv\Scripts\activate      # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

### Configure Environment

```bash
copy .env.example .env      # macOS/Linux: cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_actual_key
```

### Build the Index (Ingest + Chunk + Embed)

```bash
uv run python -m src.build_index
# Offline/cached HTML re-run:
uv run python -m src.build_index --use-cache
```

### Run the Interactive CLI

```bash
# Interactive mode
uv run python -m src.cli

# Single question mode
uv run python -m src.cli -q "What is AB-PMJAY and who does it cover?"
```

### Run the Streamlit Web UI

```bash
uv run streamlit run src/app.py
```

### Run Tests & Evaluation

```bash
# Unit tests (no API key required)
uv run pytest -v

# End-to-end RAG evaluation (requires GEMINI_API_KEY + built index)
uv run python -m eval.run_eval
```

---

## Project Structure

```text
pib-health-rag/
├── data/
│   ├── raw/pib_health_transformation.html
│   └── processed/
│       ├── document.txt
│       ├── chunks.json
│       ├── embeddings.npy
│       └── index_meta.json
├── eval/
│   ├── eval_questions.json
│   └── run_eval.py
├── src/
│   ├── app.py             # Lightweight Streamlit UI
│   ├── build_index.py     # End-to-end ingestion + chunking + embedding CLI
│   ├── chunker.py         # Structure-aware 200-500 word chunker
│   ├── cli.py             # Interactive & single-shot CLI
│   ├── config.py          # Environment & hyperparameter configuration
│   ├── embeddings.py      # GeminiEmbedder (asymmetric retrieval + L2 norm)
│   ├── ingest.py          # PIB HTML downloader & DOM cleaner
│   ├── rag.py             # Grounded prompt builder, abstention, Gemini generator
│   └── vector_store.py    # Exact cosine similarity index over NumPy
├── tests/
│   ├── test_chunker.py
│   ├── test_ingest_and_guards.py
│   ├── test_rag.py
│   └── test_vector_store.py
├── IMPLEMENTATION_NOTE.md
├── pyproject.toml
├── requirements.txt
└── README.md
```
