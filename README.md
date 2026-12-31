# Multi-Tenant Hybrid Audit RAG

## Companion Service: Agentic LLM Gateway

This RAG backend serves as the live retrieval microservice for **[`agentic-llm-gateway`](https://github.com/Fazil463/agentic-llm-gateway)**—a bounded LangGraph orchestrator (FastAPI + Pydantic v2) that routes financial audit queries to this service with strict HTTP timeouts, explicit `stub_fallback` graceful degradation, AST-sandboxed math execution, and trajectory-level evaluation (`100%` pass rate across `eval_agent.py`, `12/12` offline `pytest` coverage).

A production-oriented, multi-tenant **Retrieval-Augmented Generation (RAG)** backend for financial audit filings (**Hindustan Zinc FY 2025-26**), built with **FastAPI, PostgreSQL (`pgvector`), Redis, Cross-Encoder reranking, and local Ollama (`qwen2.5:7b`)**.

Designed to solve the three biggest failure modes in enterprise RAG: **cross-tenant data leaks**, **out-of-domain hallucinations**, and **slow repeat inference**.

---

## Key Features

- **Strict Multi-Tenancy:** Database-level tenant isolation (`deal_alpha` vs. `deal_beta`) plus namespaced Redis cache keys.
- **Hybrid Retrieval + Reranking:** Combines dense vector search (`pgvector`) with keyword search and Cross-Encoder reranking for exact source-page grounding (`[Page X]`).
- **Two-Layer Hallucination Defense:**
  - - **Layer 1 (Retrieval Gate):** Cross-Encoder threshold (`-1.50`) instantly rejects off-topic queries with `INSUFFICIENT_EVIDENCE` in **1.9–3.4 seconds** without wasting an LLM call.
  - **Layer 2 (Grounded Prompt):** Local `qwen2.5:7b` refuses sneaky in-domain traps (e.g., future fiscal years or competitor filings) when verified evidence is missing.
- **Sub-25ms Warm Caching:** Redis caches repeat queries per tenant, cutting median latency from **9.91s cold** to **2.32 ms warm**.
- **Automated Evaluation Harness:** 18-query golden benchmark (`10` answerable + `5` out-of-scope traps + `3` adversarial prompt-injection/security tests) measuring `Recall@5`, `MRR`, `NDCG@5`, citation compliance, refusal accuracy, and `P50/P95` latency.

---

## Benchmark Results (`deal_alpha` — Hindustan Zinc FY 2025-26 Filings)

Evaluated via `eval/evaluate_rag.py` against `data/golden_audit_eval.json` (**18 queries**: 10 answerable audit questions `HZL_Q01–Q10` + 8 out-of-scope traps and prompt-injection/cross-tenant attacks `TRAP_Q11–Q15`, `HZL_SEC01–03`). All numbers below are measured directly from `eval/benchmark_report.json` on a CPU-only Windows environment running local Ollama (`qwen2.5:7b`), PostgreSQL (`pgvector`), and Redis.

| Metric | Baseline (v1) | Optimized (v2) | Change |
|---|---:|---:|---:|
| **Recall@5** | 90.0% | **100.0%** | +10.0 pts |
| **MRR (Mean Reciprocal Rank)** | 0.8500 | **0.9500** | +0.1000 |
| **NDCG@5** | 0.8508 | **0.9064** | +0.0556 |
| **Inline `[Page X]` Citation Compliance** | 90.0% | **100.0%** | +10.0 pts |
| **Ground-Truth Fact Accuracy (strict)** | 50.0% (5/10) | **90.0% (9/10)** | **+40.0 pts** |
| **Trap & Security Refusal Accuracy** | 100.0% (8/8) | **100.0% (8/8)** | Held |
| **False Refusal Rate** | 10.0% (1/10) | **0.0% (0/10)** | -10.0 pts |
| **Cold Latency (P50 / P95)** | 6,105.86 ms / 16,172.66 ms | **47,309.07 ms / 81,315.34 ms** | CPU rerank + local 7B trade-off* |
| **Warm Redis Latency (P50 / P95)** | 2.21 ms / 7.37 ms | **2.47 ms / 3.39 ms** | **19,153.5x** faster than cold |

*\*Latency trade-off: Doubling the CPU Cross-Encoder pool (`15 -> 30` chunks) added ~1.2 s to fast-refusal traps (~1.3 s -> ~2.5 s), while full local CPU inference on `qwen2.5:7b` drives the 47.3 s cold P50. This measured latency bottleneck directly motivates the dual-model cloud-primary + local-fallback gateway architecture in Project #2 (`agentic-llm-gateway`).*

---

## Retrieval & Evaluation Engineering Changelog (v1 → v2)

In v1, the pipeline achieved **90% Recall@5** and **100% trap refusal**, yet **strict ground-truth fact accuracy sat at 50% (5/10)**. Forensic inspection of `HZL_Q01–Q10` uncovered four root causes that were fixed without weakening refusal guardrails:

1. **Replaced strict-`AND` lexical search with OR-expanded ranking + full-`AND` boost (`_lexical_search`)**
   - **Failure:** PostgreSQL `websearch_to_tsquery('english', query)` connected every query term with `AND`. When a question used `"per MT"` and `"FY 2025-26"` while the filing wrote `"/t"`, `"COP"`, or `"FY26"`, lexical search returned `0` rows—silently degrading hybrid search to vector-only and causing a false refusal on `HZL_Q08` (zinc cost of production).
   - **Fix:** Switched to `plainto_tsquery` expanded to `OR` (`|`) with length-normalized `ts_rank(..., 33)` plus a `+1.0` exact-match boost when all terms match (`d.tsv @@ q.and_q`).
2. **Widened Cross-Encoder pool and added per-page diversity capping (`rerank_chunks`, `hybrid_retrieve`)**
   - **Failure:** Repeated chunks from high-level summary pages occupied 2–3 of the top-5 slots (crowding out granular disclosure pages on `HZL_Q05` and `HZL_Q09`), and sorting with `c.rerank_score or 0.0` misordered `None` scores ahead of valid negative MiniLM logits.
   - **Fix:** Widened `rerank_pool` from `15` to `30`, defaulted missing scores to `-inf`, and capped retrieved chunks at `max_per_page=2`.
3. **Clarified financial unit equivalence and grounded sums in `AUDIT_SYSTEM_PROMPT`**
   - **Failure:** The model refused valid abbreviated units (`MT` vs `t`, `FY26` vs `FY 2025-26`) and omitted grounded totals even when all exact components were retrieved (`219.1 + 249.5 = 468.6 Mnt` on `HZL_Q09`).
   - **Fix:** Permitted standard financial abbreviation equivalence, enforced fiscal-year/table-column discipline, allowed explicit arithmetic sums of cited components, and stripped surrounding quotes before checking `INSUFFICIENT_EVIDENCE`.
4. **Eliminated silent evaluation blind spots (`eval/evaluate_rag.py`)**
   - **Failure:** Console output displayed `PASS (RR=1.00)` based solely on retrieval overlap, hiding per-query fact failures and omitting `fact_accurate` / `missing_keywords` from `eval/benchmark_report.json`.
   - **Fix:** Added explicit `FACT:PASS` / `FACT:FAIL(missing)` console logs, persisted both fields in the JSON report, aligned comma normalization in `is_chunk_relevant()`, and added UTF-8 stdout reconfiguration for Windows terminals.

### Known Remaining Limitation (Intentionally Unhacked)
- **`HZL_Q10` (`FACT:FAIL(Rampura Agucha)`):** The system retrieved and accurately cited individual underground mine profiles (*Sindesar Khurd* [Page 76], *Kayad* [Page 79]) rather than the single overview line listing all five Rajasthan mines together. Rather than overfitting heuristics to a 10-question eval set, this multi-entity aggregation gap is documented honestly as a single-shot RAG limitation and addressed via bounded multi-step agentic tool use in Project #2.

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
