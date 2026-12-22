# Architecture Notes & Tradeoffs

## Phase 1: Ingestion Pipeline Upgrades

### Moving from PyMuPDF to Docling
- **Decision:** Replaced `PyMuPDFLoader` with `DoclingLoader` (`ExportType.DOC_CHUNKS`).
- **Reasoning:** PyMuPDF only extracts raw text, which completely scrambles tables, equations, and diagrams. Docling natively parses document structures and converts tables into markdown format, which is essential for medical RAG (e.g., drug dosage tables, muscle origins/insertions).
- **Tradeoff:** Docling is significantly heavier. It downloads and runs several HuggingFace models (layout analysis, OCR, sentence transformers) locally, which increases ingestion latency and memory overhead compared to PyMuPDF.

### Fixing Docling Memory Crashes on Large PDFs
- **Decision 1:** Forced single-threaded processing (`pipeline_options.accelerator_options.num_threads = 1`).
  - **Reasoning:** Large medical textbooks (>500 pages) caused memory spikes during multiprocessing, leading the OS to garbage-collect page handles and crash the pipeline (`AssertionError: Page backend was unloaded`).
  - **Tradeoff:** Ingestion is slower because it can no longer process multiple pages in parallel, but it is vastly more stable.

- **Decision 2:** Switched to `PyPdfiumDocumentBackend`.
  - **Reasoning:** The default `DoclingParseDocumentBackend` was still hitting memory limits and unloading the backend even on a single thread due to its heavy parsing logic.
  - **Tradeoff:** `PyPdfiumDocumentBackend` is highly memory-efficient but relies slightly more on visual layout heuristics rather than native PDF text streams. For highly visual medical PDFs with complex layouts, this is an acceptable (and sometimes preferable) tradeoff for stability.

### Handling OCR Warnings
- **Decision:** Retained default OCR behavior despite console warnings (`RapidOCR returned empty result!`).
  - **Reasoning:** Medical textbooks contain numerous images. When Docling's OCR engine scans an image with no text (e.g., a pure anatomy plate without labels), it logs a warning. This is expected and harmless. We chose *not* to disable OCR, because we still want it to extract text from diagrams that *do* have labels.
  - **Tradeoff:** The terminal output is noisy during ingestion, but data extraction quality is maximized.

## Phase 2: Hierarchical Chunking & Retrieval

### Single-Level Retrieval vs. Three-Level Indexing
- **Decision:** Implemented a single retrieval granularity (paragraph-level, ~300 tokens) with parent context expansion, rather than indexing 3 levels (sentence, paragraph, section) separately.
- **Reasoning:**
  1. Short sentence embeddings (80 tokens) are often too noisy for dense retrieval (models expect 100-500 tokens).
  2. A cross-encoder reranker can be biased by chunk length when comparing mixed granularities.
  3. Embedding the same text 3 times at different windows bloats the index for redundant content.
  4. Parent-child retrieval is achieved by finding the medium chunk and fetching the large chunk separately.
- **Tradeoff:** Queries requiring extremely localized fact retrieval might miss on strict sentence matching, but paragraph retrieval generally yields higher quality semantic matches. We will defer multi-level indexing until an eval dataset justifies it.

### SQLite for Parent Document Storage
- **Decision:** Used a local SQLite database (`data/doc_store.db`) to store H2-level parent sections instead of Upstash Redis.
- **Reasoning:** Redis is better for fast cache lookups, but SQLite is zero-cost, local, and better suited for storing large text blobs (2000+ tokens per section) persistently. We use fetch-by-key, so SQLite's read performance is more than adequate.
- **Tradeoff:** Introduces an extra local DB file to manage alongside Qdrant, but avoids polluting the Redis cache with persistent document data.

### Parent Truncation via `leaf_offset`
- **Decision:** We track the exact character offset (`leaf_offset`) of each chunk within its parent during chunking, and use this to center a truncation window (snapped to sentences) when a parent section exceeds the LLM context budget (e.g., 3000 tokens).
- **Reasoning:** Deriving the offset at query time using string `.find()` is fragile due to overlapping chunks sharing prefixes and potential whitespace normalization drift. Storing `leaf_offset` as metadata guarantees correctness at zero runtime cost.

### BM25 / RRF Fusion
- **Decision:** Dropped from scope for now.
- **Reasoning:** Although mentioned in early designs, the current production codebase only uses Qdrant dense retrieval. Introducing hybrid sparse-dense search is a separate architectural addition that needs its own testing and maintenance (e.g., idempotency on re-ingestion).
- **Superseded:** Hybrid BM25 + RRF was added later and enabled by default in v2.6 (see Phase 5).

### Idempotent Re-ingestion
- **Decision:** Changed `--force` re-ingestion from an upsert-by-ID pattern to a delete-by-book-then-insert pattern.
- **Reasoning:** With upsert-by-ID, if Docling's OCR or layout parsing changes slightly between runs, the text hashes change, leading to new chunk IDs. The old chunks would be orphaned and never deleted. Deleting all points for a `book_name` before insertion guarantees a clean state.

## Phase 3: LLM & UI Refinements

### Query Decomposition Reliability
- **Decision:** Added few-shot examples directly into the query decomposer's system prompt (e.g. splitting "what is X and what are its contents").
- **Reasoning:** Zero-shot decomposition frequently failed to split multi-part questions if they were grammatically a single sentence. Hardcoded examples guarantee the LLM identifies and splits multiple conceptual entities, ensuring comprehensive vector search coverage.

### SIMPLE Query Handling
- **Decision:** Maintained the "SIMPLE" query bypass (which extracts raw text directly from the DB instead of generating a new LLM response) but increased the extracted sentence count from 2 to 5 and switched it to extract from the intact parent section rather than the raw chunk.
- **Reasoning:**
  1. The raw 300-token chunks were occasionally split midway through a sentence by the text splitter. Pulling from the SQLite parent section via `leaf_offset` guarantees clean, full sentences.
  2. 2 sentences were often too short for medical definitions. 5 sentences provide a comprehensive paragraph.
- **Tradeoff:** SIMPLE queries still do not get a synthesized LLM answer, but the raw text extraction is now high-quality and readable.
- **Superseded:** The extraction bypass was later dropped from `app.py` (SIMPLE only skipped decomposition), and the classifier itself was removed in Phase 6.

### Rating Slider Visibility
- **Decision:** Moved the Langfuse rating slider UI rendering outside of the COMPLEX RAG pipeline loop.
- **Reasoning:** Cached answers and SIMPLE answers stop the script early (`st.stop()`) to save time. By moving the rating UI up, we ensure users can log feedback metrics for *all* answer types, not just live-generated ones.


## Phase 4: Contextual Enrichment & RAG Tuning

### Contextual Micro-Headers & Breadcrumbs
- **Decision:** Implemented a pre-ingestion LLM pass to generate hierarchical breadcrumbs and micro-summaries for every 200-token chunk. This metadata is prepended to the raw chunk text.
- **Reasoning:** Medical text is extremely dense. By embedding both the raw text (for exact anatomical details) and the summary (for high-level contextual disambiguation), the vector database can better differentiate between similar structures (e.g., surgical neck of humerus vs. surgical neck of other bones).
- **Tradeoff:** Increases ingestion cost and time due to the extra LLM calls per chunk, but drastically improves retrieval precision.

### Expanding the Retrieval Net & Shrinking the Context Window
- **Decision:** Increased Top-K for both Dense and Sparse retrieval from 15 to 75. Increased Cross-Encoder Reranker Top-N from 4 to 6. Shrunk the LLM's maximum parent context window from 3000 tokens to 2048 tokens.
- **Reasoning:** Retrieving only 15 chunks starved the cross-encoder of candidates. By widening the initial net (Top-75) and letting the cross-encoder sift through the noise to pick the Top-6, we ensure high recall. Shrinking the context window to 2048 tokens prevents the LLM from getting distracted by bloated parent documents or copying irrelevant MCQ artifacts into the final answer.
- **Tradeoff:** Marginally higher latency for Qdrant/BM25 search and reranking, but significantly better grounded and accurate LLM synthesis.


## Phase 4.1: Ingestion Bug Fixes (Hotfixes)

### Relative Import Path Fix
- **Decision:** Added `sys.path.append` to the top of `data/ingest.py` to include the project root.
- **Reasoning:** Running `python data/ingest.py` directly caused a `ModuleNotFoundError` because Python couldn't find `config.py` in the parent directory. Dynamically appending the parent directory allows the script to be run easily without the `-m` flag.

### Qdrant Payload Index for Deletion
- **Decision:** Modified `ensure_collection()` in `data/ingest.py` to explicitly create a `keyword` payload index on the `book_name` field.
- **Reasoning:** Qdrant enforces that filtering operations (like deleting chunks by `book_name` during a `--force` re-ingestion) require a payload index. Automatically creating this index ensures that old chunks are successfully deleted before new ones are inserted.


## Pending Tasks Before Final Deploy (V2.0/V3.0 Remaining)

While the core pipeline (Docling, Hybrid Search, Qdrant Cloud, Groq streaming, Caching, Tracing, and Ragas Eval) is fully operational and deployed, the following architectural upgrades remain to reach the true Version 2.0 / 3.0 "Research Grade" standard:

### 1. Embeddings & Chunking
- **MedCPT Embeddings Migration:** We are currently using \`S-PubMedBert-MS-MARCO\`. We need to migrate to the asymmetric \`MedCPT\` encoders (separate query and article encoders) for state-of-the-art medical matching.
- **Multi-Level Chunking:** Transition from our current single-granularity 200-token chunks to a simultaneous 3-level index (Sentence 80t + Paragraph 250t + Section 1000t).
- **Automatic TOC Chapter Mapping:** Replace the current basic book tracking with automated extraction of Chapter and Section headers from Docling to enable metadata pre-filtering by chapter.

### 2. Advanced Retrieval Strategies


## Pending Tasks Before Final Deploy (V2.0/V3.0 Remaining)

While the core pipeline (Docling, Hybrid Search, Qdrant Cloud, Groq streaming, Caching, Tracing, and Ragas Eval) is fully operational and deployed, the following architectural upgrades remain to reach the true Version 2.0 / 3.0 "Research Grade" standard:

### 1. Embeddings & Chunking
- **MedCPT Embeddings Migration:** We are currently using \`S-PubMedBert-MS-MARCO\`. We need to migrate to the asymmetric \`MedCPT\` encoders (separate query and article encoders) for state-of-the-art medical matching.
- **Multi-Level Chunking:** Transition from our current single-granularity 200-token chunks to a simultaneous 3-level index (Sentence 80t + Paragraph 250t + Section 1000t).
- **Automatic TOC Chapter Mapping:** Replace the current basic book tracking with automated extraction of Chapter and Section headers from Docling to enable metadata pre-filtering by chapter.

### 2. Advanced Retrieval Strategies
- **HyDE (Hypothetical Document Embeddings):** Implement selective HyDE for complex, multi-concept queries to bridge the vocabulary gap before hitting Qdrant.
- **LLMLingua Context Compression:** Trim the retrieved chunks down to just their most relevant sentences to save LLM context window space and reduce distraction.
- **Multi-Hop LangGraph Agent:** Build an agentic loop for cross-chapter retrieval (e.g., if a question requires combining anatomy from chapter 2 with pathology from chapter 5).

### 3. Evaluation & Feedback
- **Feedback Loop:** Build the UI thumbs-up/down buttons in Streamlit to collect user ratings and feed them back into the evaluation dataset.
- **Golden Dataset:** Run an automated script to generate 500+ QA pairs directly from our chunks to establish a baseline RAGAS score matrix.
- **Metrics Dashboard:** Create a separate Streamlit page or Grafana dashboard to visualize Langfuse latency, costs, and RAGAS scores over time.

## Phase 5: Automated Evaluation, Benchmarking & Architectural Overhaul (v2.5 - v2.7)

### 1. Initial Benchmark (v2.5): Hybrid vs. Pure Dense
- **Context:** We built an automated RAGAS benchmark (`evaluation/benchmark.py`) to run 4 curated medical questions against 6 different configurations (Hybrid vs. Dense × Prompt v1, v2, v3). The goal was to establish a baseline for latency, faithfulness, and hallucination guardrail triggers.
- **What Happened:** The initial results showed that Hybrid search (BM25 + Dense + RRF) took a massive **~23.3 seconds** on average to retrieve context. Pure Dense search was faster at **~16.8 seconds**. Both methods returned 75% of the exact same chunks (Overlap Ratio: 0.75).
- **Initial Decision:** Because Dense was significantly faster and retrieved mostly the same documents as Hybrid for structured textbook data, I initially recommended dropping Hybrid search to save ~7 seconds of latency.
- **The Tradeoff:** While Dense was faster, Hybrid search paired with the `v3` ("Expert Medical Synthesis") prompt yielded the highest absolute faithfulness score (0.72) in the RAGAS evaluation, proving that BM25 was still capturing critical exact-match terminology that dense vectors occasionally missed.

### 2. Optimized Benchmark & Reranker Swap (v2.6)
- **Context:** Even with Pure Dense search, ~17 seconds of retrieval latency was completely unacceptable for a production web application. The bottleneck was identified as the Reranker step.
- **What Was Removed & Why:** 
  - We removed the heavy `BAAI/bge-reranker-base` model (278 million parameters) in `services/retrieval.py`. It was simply too slow for CPU/standard environments when scoring 75 documents per query.
  - We reduced the `DENSE_TOP_K` config variable from `75` down to `30`. Retrieving 75 documents from Qdrant just to rerank them down to 6 was excessive and mathematically wasteful.
- **What Was Added:** 
  - We swapped the reranker to `cross-encoder/ms-marco-MiniLM-L-6-v2` (only 22 million parameters). It is ~10x lighter and specifically trained on MS-MARCO for rapid question-answering retrieval.
- **What Happened:** The second benchmark run with these optimizations yielded massive success. Retrieval latency across the board dropped from ~17 seconds down to **~3.7 seconds** (a ~4.5x speedup).

  | method   | prompt_version   |   avg_retrieval_latency |   avg_generation_latency |   avg_faithfulness |   avg_answer_relevancy |   grounded_ratio |   avg_overlap_ratio |
  |:---------|:-----------------|------------------------:|-------------------------:|-------------------:|-----------------------:|-----------------:|--------------------:|
  | dense    | v1               |                 3786.9  |                   724.44 |             0.4444 |                    nan |             0.75 |                0.92 |
  | dense    | v2               |                 3786.9  |                   829.28 |             0.5962 |                    nan |             0.75 |                0.92 |
  | dense    | v3               |                 3786.9  |                  1044.76 |             0.8314 |                      1 |             1    |                0.92 |
  | hybrid   | v1               |                 3549.68 |                  7076.16 |             0.6413 |                    nan |             1    |                0.92 |
  | hybrid   | v2               |                 3549.68 |                   698.22 |             0.696  |                    nan |             0.75 |                0.92 |
  | hybrid   | v3               |                 3549.68 |                   986.44 |             0.8636 |                    nan |             0.75 |                0.92 |

- **Final Decision on Hybrid:** Because retrieval was now blazing fast (under 4 seconds), the latency penalty of Hybrid search was effectively eliminated (Hybrid ran in 3.5s, Dense in 3.8s in the new benchmark). Furthermore, chunk overlap jumped to 92%, and the `Hybrid + v3` config hit an all-time high faithfulness score of **0.8636**. 
  - *Action:* `USE_HYBRID_SEARCH` was permanently re-enabled as the default in `config.py` because we can now afford the accuracy boost without sacrificing speed.

### 3. Guardrail Overhaul (v2.7)
- **Context:** The automated benchmark revealed a critical flaw in the output hallucination guardrail (`services/guardrails.py`). The `v3` prompt consistently generated the highest quality, most comprehensive answers, but the LLM-based guardrail kept flagging them as "HALLUCINATED".
- **What Was Removed & Why:** The pure LLM-based guardrail (which made a secondary Groq API call to check if the answer was supported) was too binary and rigid. Because `v3` encourages fluid, expert synthesis rather than verbatim quoting, the LLM guardrail threw false positives, triggering unnecessary retries and degrading UX.
- **What Was Added:** We implemented a custom **Two-Tier Mathematical Guardrail**.
  - **Tier 1 (Fast Cosine):** We split the generated answer into individual sentences using `pysbd`. We embed each sentence (reusing the already-loaded `HuggingFaceEmbeddings` model to cost zero extra latency/memory) and compute the exact Cosine Similarity against the retrieved context chunks. If the average max similarity is ≥ `0.30`, it mathematically proves the answer is grounded. It instantly passes.
  - **Tier 2 (LLM Fallback):** If the cosine similarity falls into an ambiguous "grey zone" (between 0.18 and 0.30), only *then* do we fallback to the original Groq LLM check for a semantic second opinion.
- **Decision & Impact:** By shifting the primary hallucination check to an objective mathematical threshold, we completely eliminated the false-positive flags against the `v3` prompt. This also saves a full Groq API round-trip on >90% of queries, saving token costs and reducing total generation latency by several seconds.

### 4. LLMLingua Context Compression Evaluation (v2.8)
- **Context:** Even with highly targeted retrieval (Top K = 6 + Parent Expansion), we are passing massive chunks of text (up to 3,000 tokens) into the Groq API on every question. This increases TTFT (Time-To-First-Token) latency and distracts the LLM.
- **What We Tested:** We wrote a standalone script (`evaluation/test_llmlingua.py`) to run `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank` against our raw medical textbook chunks.
- **Results:**
  - **Token Savings:** The compressor achieved an average compression ratio of **28.9% of original size**. This means a massive **~71% reduction in tokens sent to the LLM**.
  - **Latency Tradeoff:** The compression step took ~1.2s to ~2.3s locally on CPU. In a cloud environment with minimal GPU, this will drop to milliseconds.

  | Test Case | Original Tokens | Compressed Tokens | Compression Ratio | Token Savings | Compression Time (CPU) |
  | :--- | :--- | :--- | :--- | :--- | :--- |
  | Inguinal Canal | ~317 | ~85 | 26.8% | 73.2% | 2.37s |
  | Renal Arteries | ~187 | ~58 | 31.0% | 69.0% | 1.26s |
  | **Average** | **-** | **-** | **28.9%** | **71.1%** | **1.81s** |

  - **Quality & Text Preview:** Qualitative review showed that it flawlessly preserved the core medical entities while stripping syntactic fluff.
    > *Original text snippet:* "The inguinal canal is a narrow oblique passage in the lower part of the anterior abdominal wall. It extends from the deep inguinal ring..."
    > *Compressed snippet:* "inguinal canal narrow oblique passage anterior abdominal wall extends from deep inguinal ring... transmits spermatic cord round ligament..."
- **Decision:** **SKIP (For Now).** While the token savings are impressive, running the compressor locally on a CPU takes ~1.8s. Because Groq's LPU processes tokens so fast (~500-800 tps), it only takes Groq ~1.0s to read those extra tokens anyway. Therefore, the CPU compression step actually *adds* ~0.8s of net latency to the pipeline. We will keep the script for future GPU-based deployments, but leave it out of the active retrieval pipeline to maximize speed.
  - *Update (Phase 6):* The script was deleted (unused, and `llmlingua` was never in requirements); the results above are the record. Recover it from git history if GPU deployment happens.

## Phase 6: Code Review Fixes

### Section Grouping from Docling Headings
- **Problem:** The committed `doc_store.db` held a single parent ("Unknown Section", ~302k tokens, the whole book). Docling's chunker consumes heading items and never emits them as chunks, so the `"## "` / `section_header` check never matched. Every chunk shared one parent, `expand_to_parents` de-duplicated the 6 reranked chunks down to one 2048-token window, and every source showed "Unknown Chapter".
- **Decision:** Read the section from `dl_meta["headings"][-1]`, and include the chapter in `parent_id` so repeated headings ("Clinical Anatomy") in different chapters stay separate. Requires re-ingest with `--force`.

### Coreference Rewriting Removed
- **Decision:** Removed regex rewriting of "It passes…" → "The <Heading> passes…".
- **Reasoning:** It altered stored textbook text and could substitute the wrong subject — unacceptable for medical content, and it conflicts with prompts asking for source terminology.

### Cache Correctness
- **Problem:** qdrant-client 1.17 removed `.search()`; the AttributeError was caught, so the semantic cache never hit. The cache key also ignored prompt version and settings, and hallucinated or A/B answers were cached.
- **Decision:** Use `query_points()`; key both levels by a settings "variant" (prompt version, decomposition, hybrid); skip caching A/B runs and answers that fail the guardrail. Pinned `requirements.txt` so dependency upgrades can't silently break APIs again.

### Reasoning-Model Token Budgets
- **Problem:** `gpt-oss-120b` spends completion tokens on reasoning. The classifier (`max_tokens=4`) and LLM guardrail (`max_tokens=80`) always returned empty strings, so every query was "COMPLEX" and the LLM fallback could never flag a hallucination.
- **Decision:** Removed the classifier (it only skipped decomposition, which the decomposer already handles). Raised budgets: guardrail 512, decomposer 1024, generation 2048 (ceilings, not cost).

### Single Retrieval Path
- **Decision:** `services.retrieval.retrieve()` replaces four copies of dense → BM25 → RRF → rerank → expand in `app.py` and `benchmark.py`. The benchmark now uses parent-section contexts and the cosine guardrail, like production, so its numbers are not comparable with earlier runs.

### RAGAS Scores
- **Problem:** The eval thread wrote to `st.session_state`, which without a script context goes to Streamlit's global mock state — scores never reached the user. `answer_relevancy` requests `n=3`, which Groq rejects; RAGAS retried until timeout and returned `nan` (visible in the benchmark tables above).
- **Decision:** Write into the plain `session_state["ragas_results"]` dict; wrap `ChatGroq` with `LangchainLLMWrapper(bypass_n=True)`; reuse the app's loaded embeddings.

## Phase 7: Trust and Data Fixes (v3.0)

### PDF Origin and Real Heading Levels
- **Problem:** Every page box in the PDF starts at (21, 21). Docling's PyPdfium backend ignores the origin, so text was read about 1.5 lines away from the detected layout. About 940 of 1,072 section headings were body sentences, and real headings ended up at the end of the previous section.
- **Decision:** Move each page's origin to (0, 0) before parsing (`zero_page_origin`). Then set each heading's level from its font and colour (`HEADING_LEVELS`), because Docling puts them all on one level and "BOUNDARIES" alone does not say of what.
- **Tradeoff:** `HEADING_LEVELS` is specific to this book, like `CHAPTER_MAP`.

### Only Chapter Pages Are Ingested
- **Problem:** Front matter, MCQs and the index reached the top 6 for ordinary questions.
- **Decision:** Parse only the pages in `CHAPTER_MAP`, one chapter at a time so headings don't carry over.

### LLM Micro-Headers Not Used for v3
- **Evidence:** On 68 of the book's own MCQs, with MCQ and index pages excluded from both, the right chapter came first 79% of the time for v2 (LLM headers) and 82% for v3 (free `Chapter > Section` labels). With 68 questions that is a tie.
- **Decision:** Built v3 without them. They cost thousands of LLM calls per ingest.

### LLM Guardrail Replaces Cosine Similarity
- **Problem:** Against inguinal canal sections, a correct answer scored 0.97, a false one 0.95 and a sentence about the stock market 0.85. The pass mark was 0.45, so nothing was ever flagged. This reverses the Phase 5 decision.
- **Decision:** Always ask an LLM, with the full labelled sources. It uses its own model because Groq limits are per model. A check that fails or gives no verdict is UNVERIFIED: shown with a warning, not cached, not rewritten.
- **Tradeoff:** One more Groq request per sub-question.

### Relevance Cutoff
- **Decision:** `MIN_RERANK_SCORE = 0`. 36 student-style questions all scored 2.1 or more; 23 of 24 questions from outside the book scored below 0.
- **Tradeoff:** MCQ-style wording ("Select the incorrect statement about the liver") can score below 0 and be declined.

### BM25 Top-K 75 → 30
- **Evidence:** Same results on the 68 MCQs, with about 45% fewer passages to rerank. Reranking is most of the retrieval time.

### RAGAS on a Sample
- **Decision:** `RAGAS_SAMPLE_RATE = 0.1`. Each evaluation uses several requests from a 100-a-day quota.

### Doc Store Moved to a Private Dataset
- **Problem:** `doc_store.db` holds the book's full text and was downloadable by anyone from the public GitHub repo and Space.
- **Decision:** Untracked it. The app downloads `<collection>.db` from a private Hugging Face dataset at startup. Naming the file after the collection keeps sections and index in step, also on a rollback. A missing file stops the app, because SQLite would otherwise create an empty one.
- **Tradeoff:** Older copies stay in git history until it is rewritten.

### Gemini as Backup for Groq
- **Problem:** Groq's 100 requests a day run out after 25 to 50 new questions.
- **Decision:** Requests Groq rejects (limit, outage) go to `gemini-3.1-flash-lite`. In a live test it judged 7 of 7 guardrail answers correctly and streamed 8 of 8 answers in 2 to 15 s. The benchmark does not use it, so results never mix models.
- **Tradeoff:** A smaller model writes those answers, and traces still name the Groq model.

## Phase 8: v4 Text Repairs (December 2026)

### Lists Interrupted by a Label Block
- **Problem:** The app put the inguinal and lacunar ligaments in the inguinal canal's posterior wall instead of its floor, badged as grounded. Docling keeps adding to a list after a "Roof: ... Floor: ..." block interrupts it, so the floor's items were stored above "Floor:". The guardrail compares answers with that same text, so it cannot catch this.
- **Decision:** `split_interrupted_lists` moves those items back below the block. It affected two places in the book.

### Tables
- **Problem:** PyPdfium returns whole lines, and Docling's cell matching put "Present Absent" in one column. 17 of 108 tables had a blank label.
- **Decision:** Turn cell matching off, re-read each cell with a 4 pt margin (the boxes clip words), and turn the two sideways pages upright before parsing.
- **Check:** `reread_table` compares each table's words with the page. More than 3 differences means the grid is wrong, so the printed text is stored instead (8 pages). Without this, the grid gave the greater trochanter's ossification as 9 months instead of 3 years.
- **Tradeoff:** The check compares words, not layout. A table with every word present but in the wrong column would pass.

### Result
- **Evidence:** On 30 student questions the right chapter came first 30 times for both v3 and v4. "Differentiate" questions on the sacrum and the intestines now find their comparison table first.
- **Known gap:** A table at the foot of a page is stored under the section before it, so Table 21.4 (femur ossification) sits under "Clinical correlation" and was not found for a direct question.
