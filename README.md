---
title: QAMED CHATBOT
emoji: 🏥
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.55.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# Medical RAG System (QAMed)

*An advanced Retrieval-Augmented Generation system specifically designed for medical question answering using hybrid vector databases, cross-encoder reranking, and medical-specialized language models.*

## Overview

QAMed is a comprehensive Medical RAG system that processes dense medical textbooks and provides accurate, contextual answers to complex medical questions. It uses a decoupled **Parent-Child Retrieval Strategy**, ensuring that while the search happens on precise, semantic micro-chunks, the language model is fed the full, cohesive parent paragraphs (up to 2048 tokens) to generate its answers.

By leveraging **Docling** for deep PDF structural parsing, **Qdrant** + **BM25** for hybrid retrieval, and **Groq** for lightning-fast token streaming, QAMed helps medical students quickly find precise information in their textbook. Every answer is checked against its sources, and flagged if the check fails. It is a study aid, not medical advice.

## Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  Medical PDF    │    │   Query Input    │    │  Final Answer   │
│   Textbook      │    │ (Complex Medical │    │   Synthesis     │
│                 │    │   Question)      │    │                 │
└────────┬────────┘    └─────────┬────────┘    └─────────▲───────┘
         │                       │                       │
         ▼                       ▼                       │
┌─────────────────┐    ┌──────────────────┐              │
│ Document        │    │ Query            │              │
│ Processing      │    │ Decomposition    │              │
│ • Docling Parse │    │ • Groq LLM       │              │
│ • 200-t Chunks  │    │ • Sub-questions  │              │
│ • LLM Micro-Tags│    │ • Caching (Redis)│              │
└────────┬────────┘    └─────────┬────────┘              │
         │                       │                       │
         ▼                       ▼                       │
┌─────────────────┐    ┌──────────────────┐    ┌─────────┴───────┐
│ Storage         │◄───┤ Hybrid Retrieval │    │ Answer          │
│ • Qdrant (Dense)│    │ & Reranking      │    │ Generation      │
│ • SQLite (Text) │    │ • Dense + BM25   │    │ • Groq LLMs     │
│ • S-PubMedBert  │    │ • RRF Fusion     │    │ • v3 Prompt     │
│ • BM25 Index    │    │ • MiniLM Reranker│    │ • Streaming     │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## Features

- **🏥 Advanced Ingestion Pipeline**
  - **Docling PDF Parsing:** Natively parses complex medical tables, clinical diagrams, and two-column layouts.
  - **Contextual Micro-Headers (optional):** When `CONTEXT_API_KEYS` is set, every chunk is passed through an LLM during ingestion to generate hierarchical breadcrumbs and anatomical summaries, ensuring disambiguation.
  - **Parent-Child Strategy:** Chunks are small (200 tokens) for precise vector matching, but map to larger parent sections (one per Docling heading within a chapter) stored in a local SQLite database for context-rich generation.

- **🧠 Intelligent Query Processing**
  - **LLM-Based Decomposition:** Breaks down multi-part complex medical questions into independent sub-queries.
  - **Query Caching:** Skips expensive retrieval for exact-match or semantically similar repeated questions asked with the same prompt version and settings.

- **🎯 Sophisticated Hybrid Retrieval**
  - **Dense Search (Qdrant):** Powered by `S-PubMedBert` embeddings for deep semantic understanding.
  - **Sparse Search (BM25):** Built dynamically in-memory at startup to catch exact drug names and anatomical terminology.
  - **Reciprocal Rank Fusion (RRF):** Fuses Dense (top 30) and Sparse (top 30) results.
  - **Cross-Encoder Reranking:** Filters the fused pool down to the best 6 chunks using `cross-encoder/ms-marco-MiniLM-L-6-v2`.

- **🤖 High-Quality Answer Generation**
  - **Groq LLMs:** `openai/gpt-oss-120b` (configurable via `GROQ_MODEL`) powers the synthesis with ultra-fast token streaming.
  - **Traceable Citations:** `[n]` in an answer matches source `[n]` in the list, with chapter, section and page.
  - **Hallucination Check:** A second model (`GUARDRAIL_MODEL`) compares each answer with its sources; a failed answer is rewritten once with a stricter prompt.
  - **Knows Its Limits:** Questions the textbook doesn't cover get a clear "not covered" message instead of an answer.
  - **Medical-Specific Prompting (v3):** Explicitly instructed to synthesize cohesive, textbook-quality flowing responses and filter out MCQs or non-textbook artifacts.

## Prerequisites & Installation

### System Requirements
- Python 3.9 or higher
- API Keys for Qdrant Cloud and Groq

### Step 1: Environment Setup

```bash
python -m venv qamed-env
source qamed-env/bin/activate  # On Windows: qamed-env\Scripts\activate
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt          # app only (what the HF Space installs)
pip install -r requirements-ingest.txt   # adds Docling etc. for ingestion and tests
```

### Step 3: Environment Variables
Create a `.env` file in the root directory:
```env
QDRANT_URL=your_qdrant_cloud_url
QDRANT_API_KEY=your_qdrant_api_key
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
PROMPT_VERSION=v3
```

Optional settings (defaults in `config.py`): `GEMINI_API_KEY` (answers through Gemini when Groq is over its limit or down), `DOC_STORE_REPO` (read the textbook sections from a private Hugging Face dataset instead of `data/doc_store.db`), `GUARDRAIL_MODEL`, `MIN_RERANK_SCORE` (raise it to decline more questions), `RAGAS_SAMPLE_RATE` (share of live answers scored; each one costs several Groq requests).

## Usage

### 1. Ingest a Medical Textbook

Use the CLI to process a PDF textbook. The `--force` flag ensures any old chunks for that specific book are cleanly deleted from Qdrant and SQLite before inserting the new ones.

```bash
python data/ingest.py --pdf "/path/to/your/medical_textbook.pdf" --force
```
Only the pages in `CHAPTER_MAP` (`data/ingest.py`) are ingested. The map is written for one book, so **update `CHAPTER_MAP`, `PAGE_OFFSET` and `HEADING_LEVELS` before ingesting a different one**.

*Note: Docling layout parsing is CPU-intensive. A large medical textbook may take 30-60 minutes to extract before uploading begins.*

### 2. Run the Streamlit UI

Start the application interface:

```bash
streamlit run app.py
```
Upon startup, the app will connect to Qdrant, download your chunks, and dynamically build the BM25 sparse index in memory. 

## 🚀 Deploy on Hugging Face Spaces

1. Create a new **Streamlit** Space.
2. Push this repository to your Space.
3. Configure your **Secrets** in the Space settings (`QDRANT_URL`, `QDRANT_API_KEY`, `GROQ_API_KEY`).
4. Upload the textbook sections to a **private** dataset. They are the book's full text, so never commit `data/doc_store.db`. Name the file after the Qdrant collection:
   ```bash
   hf upload <user>/<dataset> data/doc_store.db medical_documents_v3.db --repo-type dataset --private
   ```
5. Add two more secrets: `DOC_STORE_REPO` (`<user>/<dataset>`) and `HF_TOKEN` (a token that can read that dataset). Repeat the upload and restart the Space after each ingest.

## 📝 Third-Party Licenses
| Component | Author | License |
|-----------|--------|---------|
| gpt-oss-120b (Groq API) | OpenAI | Apache 2.0 |
| S-PubMedBert-MS-MARCO | Pritam Deka | MIT |
| Docling | IBM | MIT |
| ms-marco-MiniLM-L-6-v2 Reranker | Sentence Transformers | Apache 2.0 |

*The above models are downloaded at runtime via Hugging Face Hub or accessed via API.*
