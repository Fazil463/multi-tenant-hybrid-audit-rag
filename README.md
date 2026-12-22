# Multi-Tenant Hybrid Audit RAG
ollama pull qwen2.5:7b
A production-oriented, multi-tenant **Retrieval-Augmented Generation (RAG)** backend for financial audit filings (**Hindustan Zinc FY 2025-26**), built with **FastAPI, PostgreSQL (`pgvector`), Redis, Cross-Encoder reranking, and local Ollama (`qwen2.5:7b`)**.

Designed to solve the three biggest failure modes in enterprise RAG: **cross-tenant data leaks**, **out-of-domain hallucinations**, and **slow repeat inference**.

---

## Key Features

- **Strict Multi-Tenancy:** Database-level tenant isolation (`deal_alpha` vs. `deal_beta`) plus namespaced Redis cache keys.
- **Hybrid Retrieval + Reranking:** Combines dense vector search (`pgvector`) with keyword search and Cross-Encoder reranking for exact source-page grounding (`[Page X]`).
- **Two-Layer Hallucination Defense:**
  - **Layer 1 (Retrieval Gate):** Cross-Encoder threshold (`-1.50`) instantly rejects off-topic queries with `INSUFFICIENT_EVIDENCE` in **1.3–1.7 seconds** without wasting an LLM call.
  - **Layer 2 (Grounded Prompt):** Local `qwen2.5:7b` refuses sneaky in-domain traps (e.g., future fiscal years or competitor filings) when verified evidence is missing.
- **Sub-20ms Warm Caching:** Redis caches repeat queries per tenant, cutting median latency from **60.5s cold** to **3.3 ms warm**.
- **Automated Evaluation Harness:** 15-query golden benchmark (`10` answerable + `5` trap queries) measuring `Recall@5`, `MRR`, `NDCG@5`, citation compliance, refusal accuracy, and `P50/P95` latency.

---

## Day 4 Evaluation Benchmark (`deal_alpha`)

Benchmarked against **Hindustan Zinc FY 2025-26** audit filings via `eval/evaluate_rag.py` (`eval/benchmark_report.json`):

| Category | Metric | Score |
| :--- | :--- | :--- |
| **Retrieval** | Recall@5 | **90.0%** (9/10) |
| **Retrieval** | MRR | **0.85** |
| **Retrieval** | NDCG@5 | **0.8508** |
| **Safety & Grounding** | Trap Refusal Accuracy | **100.0%** (5/5) |
| **Safety & Grounding** | Inline Citation Compliance | **90.0%** (9/10) |
| **Safety & Grounding** | False Refusal Rate | **10.0%** (1/10) |
| **Latency (Cold Miss)** | P50 / P95 | **60.5s / 86.3s** *(local `qwen2.5:7b`)* |
| **Latency (Warm Redis)** | P50 / P95 | **3.3 ms / 20.45 ms** |
| **Cache Impact** | Median Speedup | **18,347.7×** *(15/15 cache hits)* |

*(Note: Ground-truth strict keyword match accuracy scored **50.0%**, primarily due to formatting differences like `FY2026` vs. `FY 2025-26` while numeric answers and citations remained grounded.)*

---

## Tech Stack

- **API:** FastAPI, Uvicorn, Pydantic
- **Database & Vector Store:** PostgreSQL 16 + `pgvector`
- **Caching:** Redis 7
- **Reranking & LLM:** Cross-Encoder + Ollama (`qwen2.5:7b`)
- **Containerization:** Docker, Docker Compose

---

## Quick Start (Docker Compose)

1. **Ensure Ollama is running locally** with `qwen2.5:7b` pulled:
   ```bash
   ollama pull qwen2.5:7b