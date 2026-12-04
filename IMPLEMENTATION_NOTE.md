# Implementation Note: RAG Q&A Assistant on India's Health Transformation

Source: Press Information Bureau (PIB) Backgrounder - "India's Health Transformation" (`PRID=2269699`)
Repository: https://github.com/Sadhwika25/pib-health-rag

## 1. Design Choices

### Ingestion and Chunking
In `src/ingest.py`, I parsed only the `#PdfDiv` container from the PIB page instead of scraping the whole page. Inspecting the HTML showed that section headings are actually bold `<p>` tags rather than `<h2>` or `<h3>` elements, and there is a long `References` section full of raw URLs at the bottom. My parser detects short, fully bold paragraphs as headings, preserves nested bullet lists, avoids breaking words across inline `<span>` tags, and drops the trailing URL list.

In `src/chunker.py`, I chunked along section boundaries rather than using fixed character windows so each scheme stays intact. Short adjacent subsections (like *eSanjeevani*, *Tele-MANAS*, and *i-DRONE*) are merged together, while *PM-ABHIM* and *ABDM* stay in separate chunks. That produced 17 chunks between 212 and 462 words. I prefixed each chunk's section titles when computing embeddings so short sub-sections keep their parent context.

### Embedding Model
I used `gemini-embedding-001` via the `google-genai` SDK with `output_dimensionality=768` and L2 normalization (`float32`). It supports separate `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY` task types, and using the same SDK as generation keeps dependencies light without needing PyTorch locally. I also kept an `Embedder` interface in `src/embeddings.py` so swapping in a local model later is straightforward.

### Storage and Vector Index
Embeddings are stored in a local NumPy matrix (`data/processed/embeddings.npy`) alongside `data/processed/chunks.json` and `index_meta.json`. Search in `src/vector_store.py` is just a dot product (`embeddings @ query_vector`). Since both sides are L2-normalized, the dot product equals cosine similarity, and for 17 chunks an external vector DB like Chroma or Pinecone would only add setup overhead.

### LLM and Prompt Design
Answers are generated with `gemini-3.5-flash-lite` (falling back to `gemini-3.1-flash-lite` on 503/429 errors or empty replies) using `client.interactions.create(..., store=False, generation_config={"max_output_tokens": 2048})`. I did not pass `temperature` because Gemini 3.5+ ignores sampling parameters.

To keep answers grounded, I used both a similarity cutoff and prompt rules:
1. I originally set `MIN_SIMILARITY=0.62`, which blocked off-topic questions like *ISRO budget* (`0.598`), *FIFA World Cup* (`0.490`), and a *Japan PM* prompt injection (`0.551`). When I tested shorter real queries, though, `"What is U-WIN?"` (`0.606`) and `"dengue fatality rate"` (`0.608`) got falsely rejected. Lowering the cutoff to `0.56` fixed both while still catching *FIFA* and the *Japan PM* prompt before calling the LLM (*ISRO* at `0.598` now reaches the model and is refused there).
2. On-topic but unanswerable questions (*MBBS seats*: `0.624`, *current MMR*: `0.646`, *2026-27 AB-PMJAY budget*: `0.682`) score high enough to pass `0.56`, so the system prompt instructs the model to rely strictly on the retrieved chunks, cite `[chunk_id]`, and refuse when the answer is not in the text.

### Evaluation (`eval/run_eval.py`)
On an 18-question test set I wrote for the document, 17/18 passed: 13/13 in-domain Retrieval Hit@4, 5/5 refusals on unanswerable/off-topic questions, and 12/13 exact fact matches. The one miss (`q04`, `chunk_04` at `0.805`) gave a valid cited answer about PM-ABHIM centres, just without printing the exact number `23,224`. Because these 18 questions were written against the same page, this acts as a sanity check rather than a general accuracy benchmark.

## 2. What I Had to Learn
- Inspecting the PIB HTML first was necessary because the page uses bold `<p>` tags instead of `<h1>`-`<h3>` headings, breaks words across inline `<span>` tags if text is joined blindly, and puts a long `References` URL list at the bottom.
- Seeing `"What is U-WIN?"` (`0.606`) score lower than `"AB-PMJAY 2026-27 budget"` (`0.682`) taught me that a cosine threshold alone cannot stop hallucinations; it only filters blatantly off-topic queries, while prompt-level refusal has to catch on-topic gaps.
- Using `gemini-embedding-001` at 768 dimensions requires explicit L2 normalization afterward, and Gemini 3.5+ ignores `temperature` on the Interactions API.

## 3. Limitations and Next Steps (With 2 More Days)
- Only HTML text is extracted, so figures inside infographics (such as the three images under *Medical Education and Workforce*) are skipped.
- The source page itself has minor internal inconsistencies, such as citing both 12 new functional AIIMS and 22 new AIIMS, and listing generic-medicine savings as both 50-90% and 50-80%.
- Pure dense retrieval can score exact acronyms slightly lower than expected (like `U-WIN` at `0.606`).
- Conversations are single-turn only, without follow-up query rewriting.

With two extra days, I would combine BM25 keyword search with embeddings via Reciprocal Rank Fusion, rerank top chunks and highlight supporting sentences in the UI, expand the evaluation set with claim-level groundedness checks, and add query rewriting for multi-turn questions.
