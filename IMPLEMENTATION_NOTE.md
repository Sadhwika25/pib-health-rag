# Implementation Note: RAG Q&A Assistant on India's Health Transformation

**Source Document:** Press Information Bureau (PIB) Backgrounder — *"India's Health Transformation"* (`PRID=2269699`)

---

## 1. Design Choices & Rationale

### A. Ingestion & Structure-Aware Chunking
`src/ingest.py` reads the `#PdfDiv` container of the PIB page. Section headings there are bold `<p>` paragraphs rather than `<h2>`/`<h3>` tags, so the parser treats short, fully bold paragraphs as headings, preserves nested list hierarchy, avoids splitting words across inline `<span>` tags, and drops the `References` footer. `src/chunker.py` splits along these sections instead of using fixed-size character windows, merging short sibling sections (such as *eSanjeevani* / *Tele-MANAS* / *i-DRONE*) and separating *PM-ABHIM* and *ABDM*. All 17 resulting chunks are 212–462 words. Each chunk is embedded with its section titles prefixed to preserve context.

### B. Embedding Model Choice
- **Choice:** `gemini-embedding-001` via the `google-genai` SDK (`output_dimensionality=768`, L2-normalized `float32`).
- **Why:** It supports separate task types for documents and queries (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`), 768 dimensions keeps the index compact, and using one SDK for embeddings and generation avoids heavy local ML dependencies (no PyTorch). An `Embedder` protocol allows swapping in a local model cleanly.

### C. Storage & Vector Index
- **Choice:** Local NumPy matrix (`data/processed/embeddings.npy`) paired with `data/processed/chunks.json` and `index_meta.json`, queried via exact matrix-vector dot product (`embeddings @ query_vector`).
- **Why:** With only 17 chunks, an external vector database adds operational complexity without benefit. On unit-normalized vectors, a dot product gives exact cosine similarity.

### D. LLM & Prompt Design
- **Choice:** `gemini-3.5-flash-lite` (with automatic fallback to `gemini-3.1-flash-lite` on transient 503/429 errors or empty replies) via `client.interactions.create(..., store=False, generation_config={"max_output_tokens": 2048})`.
- **Why & Grounding Guardrails:**
  1. **Model Choice & Reliability:** A Flash-Lite model is sufficient for short answers over a few retrieved chunks, and falling back on transient errors or empty outputs keeps the CLI and UI responsive.
  2. **Two-Layer Guardrail & Threshold Calibration:** Initially setting `MIN_SIMILARITY=0.62` blocked off-topic queries (*ISRO*: `0.598`, *FIFA*: `0.490`, *Japan PM prompt injection*: `0.551`), but stress-testing short queries falsely rejected `"What is U-WIN?"` (`0.606`) and `"dengue fatality rate"` (`0.608`). Lowering `MIN_SIMILARITY` to `0.56` recovered both short queries while still blocking *FIFA* and the *Japan PM* injection pre-LLM. *ISRO* (`0.598`) now reaches the model and is refused there. On-topic unanswerable queries (*MBBS seats*: `0.624`, *current MMR*: `0.646`, *2026–27 AB-PMJAY budget*: `0.682`) also pass the threshold and are refused by the second layer: a strict system instruction requiring context-only facts, `[chunk_id]` citations, and explicit abstention.
  3. **No Sampling Parameters:** Gemini 3.5+ ignores `temperature`, so grounding relies on the system instruction, with `max_output_tokens=2048` providing headroom for complete answers.

### E. Evaluation Results (`eval/run_eval.py`)
- **17 / 18 cases passed** on the latest run: **13 / 13** in-domain Retrieval Hit@4, **5 / 5** unanswerable/out-of-scope abstentions, and 12 / 13 exact fact-string matches (`q04` retrieved `chunk_04` at `0.805` and answered accurately with `[chunk_04]`, but summarized facility categories without repeating `23,224`).
- This is a small, hand-written regression set on one page rather than a general accuracy benchmark.

---

## 2. What I Had to Learn & Research

1. **Inspecting the Actual HTML Before Chunking:** Checking `#PdfDiv` showed that PIB headings are bold `<p>` tags rather than `<h1>`–`<h3>`, inline `<span>` tags can break words if joined with spaces, and the trailing `References` URL list skews chunk word counts if kept.
2. **Threshold Tradeoffs in Dense Retrieval:** Short, valid queries (`"What is U-WIN?"`, `"dengue fatality rate"`) scored `~0.606–0.608`, overlapping with or sitting below broad off-topic/on-topic unanswerable queries (`0.598–0.682`). A cosine cutoff alone cannot guarantee grounding; prompt-level abstention is essential.
3. **Current `google-genai` SDK Details:** Learned that `gemini-embedding-001` needs explicit L2 renormalization after Matryoshka dimension reduction (`768`), and Gemini 3.5+ ignores `temperature` on the Interactions API.

---

## 3. Limitations & What I Would Improve with 2 More Days

### Current Limitations
- **Infographics are not ingested:** The page's images, including three in *Medical Education and Workforce*, are skipped.
- **Source inconsistencies:** The page cites both 12 new functional AIIMS and 22 new AIIMS, and generic-medicine savings of both 50–90% and 50–80%.
- **Dense-only retrieval** can under-rank exact acronyms or numbers (e.g., `U-WIN` scoring `0.606`).
- **A single similarity threshold** cannot separate on-topic unanswerable questions from answerable ones.
- **Single-turn only:** follow-up questions are not rewritten using history.

### 2-Day Improvement Roadmap
1. **Hybrid retrieval:** combine BM25 with dense scores using Reciprocal Rank Fusion so exact scheme acronyms like `U-WIN` score higher.
2. **Reranking and sentence-level citations:** rerank top candidates and highlight supporting sentences in the UI.
3. **Faithfulness evaluation:** a larger benchmark with claim-level groundedness checks.
4. **Query rewriting** for multi-turn follow-up questions.
