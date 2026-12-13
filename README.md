# Multi-Tenant Hybrid Audit RAG (`audit_rag_db`)

A production-oriented, multi-tenant Retrieval-Augmented Generation (RAG) engine built for financial and statutory audit documents (validated on the Hindustan Zinc FY 2025-26 Integrated Annual Report).

Instead of relying on single-vector similarity search, this pipeline pairs layout-aware PDF extraction with **PostgreSQL hybrid retrieval** (`pgvector` HNSW + `GIN` full-text search), **Reciprocal Rank Fusion (RRF)**, and **Cross-Encoder reranking**, enforcing strict `tenant_id` isolation at the schema and SQL query layers.

---

## Architecture Pipeline

1. **Layout-Aware Ingestion (`src/ingest.py`)**
   - Separates structured financial statements (`pdfplumber` Markdown tables) from narrative disclosures (`PyMuPDF` overlapping chunks) with document and page provenance preserved.
   - Encodes chunks into 384-dimensional normalized vectors using `BAAI/bge-small-en-v1.5` alongside PostgreSQL `tsvector` lexical tokens.

2. **Multi-Tenant Hybrid Retrieval (`src/retrieval.py` & `src/schemas.py`)**
   - **Runtime Validation:** Pydantic `BaseModel` contracts (`RetrievalRequest`, `RetrievedChunk`, `Citation`) enforce mandatory `tenant_id` scoping before execution.
   - **Stage 1 — Dual Recall:** Executes `O(log N)` cosine distance search via `pgvector` `HNSW` in parallel with `GIN`-indexed `websearch_to_tsquery` lexical search (`WHERE tenant_id = %s`).
   - **Stage 2 — Rank Fusion:** Merges dense and sparse candidate lists via Reciprocal Rank Fusion (`1 / (60 + rank)`).
   - **Stage 3 — Precision Reranking:** Scores the top `K` fused candidates via a `cross-encoder/ms-marco-MiniLM-L-6-v2` pairwise classifier.

---

## Project Structure

```text
├── docker-compose.yml       # PostgreSQL (pgvector) + Redis services
├── pyproject.toml           # Project dependencies (managed with uv)
├── src/
│   ├── config.py            # Environment & model configuration
│   ├── db.py                # PostgreSQL connection pool & schema bootstrap
│   ├── ingest.py            # Layout-aware PDF table + narrative ingestion
│   ├── schemas.py           # Pydantic v2 request/response/citation models
│   └── retrieval.py         # Hybrid search (HNSW + GIN), RRF, and Cross-Encoder
└── tests/
    └── test_ingest.py       # Ingestion verification tests
