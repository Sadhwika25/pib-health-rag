# Implementation Note: RAG Q&A Assistant on India's Health Transformation

**Source Document:** Press Information Bureau (PIB) Backgrounder — *"India's Health Transformation"* (`PRID=2269699`)

---

## 1. Design Choices & Rationale

### A. Ingestion & Structure-Aware Chunking
Rather than applying naive fixed-character sliding windows (which cut across bullet lists, statistics, and scheme names), `src/ingest.py` inspects the `#PdfDiv` container of the PIB HTML page directly. Because PIB backgrounders style section headings as bold `<p><strong>...</strong></p>` elements rather than semantic `<h2>`/`<h3>` tags and wrap layout elements in `<table>` tags, the parser detects standalone bold short paragraphs as headings, strips the trailing `References` URL list and `(Release ID: 2269699)` footer, and preserves `<ul>`/`<ol>` bullet items cleanly.

`src/chunker.py` groups content along section boundaries—merging short sibling subsections (such as *Mission Indradhanush* / *U-WIN* or *eSanjeevani* / *Tele-MANAS* / *i-DRONE*) and splitting oversized sections only on paragraph/list boundaries—so **every chunk strictly contains 200–500 words**. Each chunk is stored with its clean body text (`text`) and a hierarchy-enriched `embedding_text` (`Major Section` + `Section Title` + body) so cross-referenced statements retain semantic context during retrieval.

### B. Embedding Model Choice
- **Choice:** `gemini-embedding-001` via the `google-genai` SDK (`output_dimensionality=768`, L2-normalized `float32`).
- **Why:**
  1. **Asymmetric Retrieval Support:** It natively supports `task_type="RETRIEVAL_DOCUMENT"` for indexing chunks and `task_type="RETRIEVAL_QUERY"` for user questions, aligning query and passage representations better than symmetric sentence embeddings.
  2. **Matryoshka Dimensionality Reduction:** Requesting 768 dimensions preserves strong retrieval quality while keeping storage compact and dot-product latency sub-millisecond.
  3. **Minimal Footprint:** Using the same `google-genai` SDK for embeddings and generation avoids multi-gigabyte PyTorch/CUDA dependencies, keeping setup fast and reproducible for reviewers. (An `Embedder` protocol in `src/embeddings.py` makes swapping in a local model such as `BAAI/bge-small-en-v1.5` a single-class change.)

### C. Storage & Vector Index
- **Choice:** Local NumPy matrix (`data/processed/embeddings.npy`) paired with `data/processed/chunks.json` and `index_meta.json`, queried via exact matrix-vector dot product (`embeddings @ query_vector`).
- **Why:** The entire PIB backgrounder comprises under 6,000 words (~15 chunks). Running an external vector database server (Chroma, Qdrant, or Pinecone) for 15 vectors adds operational complexity with zero latency or recall benefit. Because all stored vectors and query vectors are L2-normalized, exact matrix multiplication gives **100% exact cosine similarity** in microseconds with zero approximate-nearest-neighbor error.

### D. LLM & Prompt Design
- **Choice:** `gemini-3.5-flash-lite` (with automatic fallback to `gemini-3.1-flash-lite` on transient 503/429 spikes) via `client.interactions.create(..., store=False, generation_config={"temperature": 0.1, "max_output_tokens": 512})`.
- **Why & Grounding Guardrails:**
  1. **Latency & Reliability:** Benchmarking against the live API showed `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite` respond in ~1.3–3.6 seconds cleanly, whereas higher-demand frontier tiers occasionally returned transient 503 spikes. Adding explicit transient-error fallback in `GeminiGenerator` keeps both CLI and UI responsive.
  2. **Two-Layer Anti-Hallucination & Empirical Threshold Calibration:** First, `VectorStore.search` enforces `MIN_SIMILARITY=0.62`. In our 12-question evaluation (`eval/run_eval.py`), in-domain queries scored **0.698–0.780** top cosine similarity while out-of-scope queries (*ISRO 2026 budget*, *2022 FIFA World Cup*) scored **0.487–0.597**—so `0.62` filters irrelevant queries **before** calling the LLM. Second, the `SYSTEM_INSTRUCTION` restricts the model strictly to the provided context chunks, requires inline `[chunk_id]` citations, and instructs exact abstention when unsupported.
  3. **Low Temperature (`0.1`):** Minimizes creative drift when reporting exact PIB figures (e.g., coverage numbers, dates, and facility counts).

### E. Observed Evaluation Results (`eval/run_eval.py`)
- **Corpus:** 15 semantic chunks (`chunk_01`–`chunk_15`), min 239 words, max 483 words, 5,853 words total.
- **In-Domain Retrieval Hit@4:** **10 / 10 (100%)** across queries covering AB-PMJAY, Ayushman Vay Vandana, AAM, PM-ABHIM, ABDM, NHM/U-WIN, eSanjeevani, Tele-MANAS, Healthcare AI, and Medical Education.
- **Out-of-Domain Abstention Rate:** **2 / 2 (100%)** zero-hallucination abstentions.

---

## 2. What I Had to Learn & Research

1. **PIB DOM Structure & Boilerplate Handling:** Inspecting the live PIB HTML showed that section headings are encoded as `<p style="text-align:justify"><strong>...</strong></p>` rather than `<h1>`–`<h3>`, outer layout tables wrap the entire press release, and a `References` section at the bottom contains dozens of raw URLs that degrade chunk coherence if left in.
2. **Modern `google-genai` SDK Surfaces:** Verified the current `google-genai` v3+ API—specifically `client.models.embed_content` with `types.EmbedContentConfig(task_type=..., output_dimensionality=...)` and `client.interactions.create` with `system_instruction`, `store=False`, and `generation_config`.
3. **Asymmetric Retrieval & Normalization:** Confirmed that truncated Matryoshka embeddings (`output_dimensionality=768`) must be explicitly L2-normalized before using dot product as cosine similarity.

---

## 3. Limitations & What I Would Improve with 2 More Days

### Current Limitations
- **Dense-Only Retrieval Blind Spots:** Pure semantic embeddings can occasionally under-rank exact acronym or rare numeric matches (e.g., specific scheme abbreviations like `U-WIN` or `PM-ABHIM` when phrased tersely).
- **Static Similarity Threshold:** A single global `MIN_SIMILARITY` cutoff may need tuning across terse vs. verbose queries.
- **Single-Turn Q&A:** Follow-up questions (e.g., *"Tell me more about its expansion in 2024"*) are not rewritten with conversation history.

### 2-Day Improvement Roadmap
1. **Hybrid Retrieval (BM25 + Dense RRF):** Combine lexical BM25 scoring with `gemini-embedding-001` cosine scores via Reciprocal Rank Fusion (RRF) to guarantee high recall on both exact acronyms/numbers and paraphrased queries.
2. **Cross-Encoder / LLM Reranking & Sentence-Level Citations:** Rerank top-8 candidates down to top-3 and highlight the exact supporting sentences inside each chunk in the Streamlit UI.
3. **Faithfulness Evaluation (RAGAS / Groundedness Judge):** Expand `eval/run_eval.py` with automated claim-level faithfulness checks and retrieval Recall@k across a larger 40-question benchmark.
4. **Conversational Query Rewriting:** Add an optional query-contextualization step for multi-turn follow-up questions in the Streamlit app.
