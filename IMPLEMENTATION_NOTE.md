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
- **Why:** The entire PIB backgrounder comprises under 6,000 words (17 chunks). Running an external vector database server (Chroma, Qdrant, or Pinecone) for 17 vectors adds operational complexity with zero latency or recall benefit. Because all stored vectors and query vectors are L2-normalized, exact matrix multiplication gives **100% exact cosine similarity** in microseconds with zero approximate-nearest-neighbor error.

### D. LLM & Prompt Design
- **Choice:** `gemini-3.5-flash-lite` (with automatic fallback to `gemini-3.1-flash-lite` on transient 503/429 spikes or empty replies) via `client.interactions.create(..., store=False, generation_config={"max_output_tokens": 2048})`.
- **Why & Grounding Guardrails:**
  1. **Latency & Reliability:** On a single-prompt latency probe, `gemini-3.5-flash-lite` responded in `3.61 s` and `gemini-3.1-flash-lite` in `1.28 s`, whereas `gemini-4-hydrogen` returned a transient 503 high-demand error during earlier testing. Adding explicit transient-error and empty-response fallback in `GeminiGenerator` keeps both CLI and UI responsive.
  2. **Two-Layer Anti-Hallucination & Threshold Calibration:** First, `VectorStore.search` enforces `MIN_SIMILARITY=0.62`. In our 18-question evaluation (`eval/run_eval.py`), off-topic queries (*ISRO 2026 budget*, *2022 FIFA World Cup*) scored **0.490–0.598** and were blocked before calling the LLM, while in-domain queries scored **0.650–0.805**. Crucially, three on-topic unanswerable questions (*MBBS seats*, *current MMR*, *2026–27 AB-PMJAY budget*) scored **0.624–0.682**—passing the `0.62` threshold—and were cleanly caught by the second layer: the strict `SYSTEM_INSTRUCTION` requiring context-only facts, valid `[chunk_id]` citations, and explicit abstention when unsupported.
  3. **No Sampling Parameters:** Gemini 3.5+ ignores `temperature`, so grounding relies on the system instruction. The `2048`-token cap leaves headroom for thinking tokens.

### E. Observed Evaluation Results (`eval/run_eval.py`)
- **Corpus:** 17 semantic chunks (`chunk_01`–`chunk_17`), min 212 words, max 462 words, 5,643 words total (with `PM-ABHIM` and `ABDM` separated into distinct chunks).
- **Overall Cases Passed (Exact Gold Facts + Valid Citations / Abstention):** **18 / 18 (100%)**
- **In-Domain Retrieval Hit@4:** **13 / 13 (100%)** across queries covering AB-PMJAY, Ayushman Vay Vandana, AAM, PM-ABHIM, ABDM, NHM/U-WIN, eSanjeevani, Tele-MANAS, Healthcare AI, Medical Education, Tobacco QuitLine, COVID-19 labs, and PMNDP dialysis.
- **Unanswerable / Out-of-Domain Abstention Rate:** **5 / 5 (100%)** (2 off-topic blocked at threshold + 3 on-topic unanswerable refused by the grounded prompt).

---

## 2. What I Had to Learn & Research

1. **PIB DOM Structure & Boilerplate Handling:** Inspecting the live PIB HTML showed that section headings are encoded as `<p style="text-align:justify"><strong>...</strong></p>` rather than `<h1>`–`<h3>`, outer layout tables wrap the entire press release, and a `References` section at the bottom contains dozens of raw URLs that degrade chunk coherence if left in.
2. **Modern `google-genai` SDK Surfaces:** Verified the current `google-genai` v3+ API—specifically `client.models.embed_content` with `types.EmbedContentConfig(task_type=..., output_dimensionality=...)` and `client.interactions.create` with `system_instruction`, `store=False`, and `generation_config`.
3. **Asymmetric Retrieval & Normalization:** Confirmed that truncated Matryoshka embeddings (`output_dimensionality=768`) must be explicitly L2-normalized before using dot product as cosine similarity.

---

## 3. Limitations & What I Would Improve with 2 More Days

### Current Limitations
- **Infographics Are Not Ingested:** Only HTML text is extracted. The page contains images (three of them in *Medical Education and Workforce*) whose figures the assistant cannot answer from.
- **Source Inconsistencies:** The page cites both 12 new functional AIIMS and 22 new AIIMS, and gives generic-medicine savings as both 50–90% and 50–80%.
- **Dense-Only Retrieval Blind Spots:** Pure semantic embeddings can occasionally under-rank exact acronym or rare numeric matches (e.g., specific scheme abbreviations like `U-WIN` or `PM-ABHIM` when phrased tersely).
- **Static Similarity Threshold:** A single global `MIN_SIMILARITY` cutoff filters clearly off-topic questions (`0.490–0.598`) but cannot separate on-topic unanswerable questions (`0.624–0.682`) from answerable ones (`0.650–0.805`) on its own.
- **Single-Turn Q&A:** Follow-up questions (e.g., *"Tell me more about its expansion in 2024"*) are not rewritten with conversation history.

### 2-Day Improvement Roadmap
1. **Hybrid Retrieval (BM25 + Dense RRF):** Combine lexical BM25 scoring with `gemini-embedding-001` cosine scores via Reciprocal Rank Fusion (RRF) to guarantee high recall on both exact acronyms/numbers and paraphrased queries.
2. **Cross-Encoder / LLM Reranking & Sentence-Level Citations:** Rerank top-8 candidates down to top-3 and highlight the exact supporting sentences inside each chunk in the Streamlit UI.
3. **Faithfulness Evaluation (RAGAS / Groundedness Judge):** Expand `eval/run_eval.py` with automated claim-level faithfulness checks and retrieval Recall@k across a larger 40-question benchmark.
4. **Conversational Query Rewriting:** Add an optional query-contextualization step for multi-turn follow-up questions in the Streamlit app.
