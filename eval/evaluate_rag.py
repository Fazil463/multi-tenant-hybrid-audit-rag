import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path

import httpx
import redis
from dotenv import load_dotenv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
TENANT_ID = "deal_alpha"
TOP_K = 5
DATASET_PATH = Path("data/golden_audit_eval.json")
REPORT_PATH = Path("eval/benchmark_report.json")


def compute_ndcg_at_k(relevances: list[int], k: int = 5) -> float:
    """Computes Normalized Discounted Cumulative Gain @ K for binary relevance."""
    rels = relevances[:k]
    dcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(rels))
    ideal_rels = sorted(rels, reverse=True)
    idcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(ideal_rels))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def is_chunk_relevant(citation: dict, expected_pages: list[int], expected_keywords: list[str]) -> bool:
    """Checks page proximity (+-2 pages for multi-page tables) or ground-truth fact presence."""
    page = citation.get("page_number")
    norm_snippet = citation.get("snippet", "").replace(",", "").lower()

    page_match = any(abs(page - exp_p) <= 2 for exp_p in expected_pages) if page is not None else False
    keyword_match = (
        any(kw.replace(",", "").lower() in norm_snippet for kw in expected_keywords)
        if expected_keywords
        else False
    )
    return page_match or keyword_match


def flush_tenant_cache() -> None:
    """Clears deal_alpha Redis keys so Pass 1 measures true cold cache-miss latency."""
    try:
        client = redis.from_url(REDIS_URL, decode_responses=True)
        keys = client.keys(f"audit_rag:{TENANT_ID}:*")
        if keys:
            client.delete(*keys)
        print(f"[Setup] Cleared {len(keys)} cached Redis entries for tenant '{TENANT_ID}'.")
    except Exception as exc:
        print(f"[Setup] Redis flush skipped ({exc}).")


def run_evaluation() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Missing evaluation dataset at {DATASET_PATH}")

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    flush_tenant_cache()

    cold_latencies: list[float] = []
    warm_latencies: list[float] = []

    recall_hits = 0
    reciprocal_ranks: list[float] = []
    ndcg_scores: list[float] = []
    citation_compliant = 0
    fact_accurate = 0
    answerable_total = 0

    refusal_tp = 0  # Trap correctly refused
    refusal_fp = 0  # Answerable query wrongly refused
    refusal_fn = 0  # Trap wrongly answered
    trap_total = 0

    detailed_results = []

    print(f"\nRunning Golden Audit Evaluation ({len(dataset)} queries) against {API_BASE_URL}...\n")

    with httpx.Client(timeout=120.0) as client:
        # Verify server health first
        health = client.get(f"{API_BASE_URL}/health")
        health.raise_for_status()
        print(f"[Health] {health.json()}\n")

        for item in dataset:
            qid = item["id"]
            query = item["query"]
            should_refuse = item["should_refuse"]
            expected_pages = item.get("expected_pages", [])
            expected_keywords = item.get("expected_keywords", [])

            payload = {"tenant_id": TENANT_ID, "query": query, "top_k": TOP_K}

            # --- PASS 1: Cold Run (Cache Miss) ---
            t0 = time.perf_counter()
            resp_cold = client.post(f"{API_BASE_URL}/query", json=payload)
            resp_cold.raise_for_status()
            data_cold = resp_cold.json()
            cold_ms = data_cold.get("latency_ms", round((time.perf_counter() - t0) * 1000, 2))
            cold_latencies.append(cold_ms)

            # --- PASS 2: Warm Run (Redis Cache Hit) ---
            t1 = time.perf_counter()
            resp_warm = client.post(f"{API_BASE_URL}/query", json=payload)
            resp_warm.raise_for_status()
            data_warm = resp_warm.json()
            warm_ms = data_warm.get("latency_ms", round((time.perf_counter() - t1) * 1000, 2))
            if data_warm.get("cache_hit"):
                warm_latencies.append(warm_ms)

            refused = bool(data_cold.get("refused"))
            answer = data_cold.get("answer", "")
            citations = data_cold.get("citations", [])

            kw_hit: bool | None = None
            missing_keywords: list[str] = []

            if should_refuse:
                trap_total += 1
                if refused and "INSUFFICIENT_EVIDENCE" in answer:
                    refusal_tp += 1
                    status_tag = "PASS (Refused)"
                else:
                    refusal_fn += 1
                    status_tag = "FAIL (Hallucinated)"
                print(f"[{qid}] {status_tag:<36} | Cold: {cold_ms:7.1f} ms | Warm: {warm_ms:5.2f} ms | {query[:42]}...")
            else:
                answerable_total += 1
                if refused:
                    refusal_fp += 1
                    reciprocal_ranks.append(0.0)
                    ndcg_scores.append(0.0)
                    kw_hit = False
                    missing_keywords = list(expected_keywords)
                    status_tag = "FAIL (False Refusal)"
                    print(f"[{qid}] {status_tag:<36} | Cold: {cold_ms:7.1f} ms | Warm: {warm_ms:5.2f} ms | {query[:42]}...")
                else:
                    # Retrieval metrics across top_k citations
                    relevances = [
                        1 if is_chunk_relevant(c, expected_pages, expected_keywords) else 0
                        for c in citations[:TOP_K]
                    ]
                    hit = 1 if any(relevances) else 0
                    recall_hits += hit

                    rr = 0.0
                    for rank_idx, rel in enumerate(relevances, start=1):
                        if rel == 1:
                            rr = 1.0 / rank_idx
                            break
                    reciprocal_ranks.append(rr)
                    ndcg_scores.append(compute_ndcg_at_k(relevances, k=TOP_K))

                    # Inline [Page X] citation format compliance
                    has_inline_page = bool(re.search(r"\[Page\s+\d+\]", answer))
                    if has_inline_page:
                        citation_compliant += 1

                    # Ground-truth keyword accuracy in generated answer
                    norm_answer = answer.replace(",", "").lower()
                    missing_keywords = [
                        kw for kw in expected_keywords if kw.replace(",", "").lower() not in norm_answer
                    ]
                    kw_hit = len(missing_keywords) == 0
                    if kw_hit:
                        fact_accurate += 1

                    fact_tag = "FACT:PASS" if kw_hit else f"FACT:FAIL({','.join(missing_keywords)})"
                    status_tag = f"PASS (RR={rr:.2f}) | {fact_tag}" if hit else f"WARN (Page Miss) | {fact_tag}"
                    print(f"[{qid}] {status_tag:<36} | Cold: {cold_ms:7.1f} ms | Warm: {warm_ms:5.2f} ms | {query[:42]}...")

            detailed_results.append({
                "id": qid,
                "category": item["category"],
                "query": query,
                "should_refuse": should_refuse,
                "refused": refused,
                "fact_accurate": kw_hit,
                "missing_keywords": missing_keywords,
                "cold_latency_ms": cold_ms,
                "warm_latency_ms": warm_ms,
                "warm_cache_hit": data_warm.get("cache_hit"),
                "answer": answer,
                "cited_pages": [c.get("page_number") for c in citations],
            })

    # Aggregate Metrics
    recall_at_5 = round((recall_hits / answerable_total) * 100, 2) if answerable_total else 0.0
    mrr = round(statistics.mean(reciprocal_ranks), 4) if reciprocal_ranks else 0.0
    ndcg_at_5 = round(statistics.mean(ndcg_scores), 4) if ndcg_scores else 0.0
    citation_rate = round((citation_compliant / answerable_total) * 100, 2) if answerable_total else 0.0
    fact_accuracy_rate = round((fact_accurate / answerable_total) * 100, 2) if answerable_total else 0.0

    trap_refusal_recall = round((refusal_tp / trap_total) * 100, 2) if trap_total else 0.0
    false_refusal_rate = round((refusal_fp / answerable_total) * 100, 2) if answerable_total else 0.0

    cold_p50 = round(statistics.median(cold_latencies), 2) if cold_latencies else 0.0
    cold_p95 = round(sorted(cold_latencies)[max(0, math.ceil(0.95 * len(cold_latencies)) - 1)], 2) if cold_latencies else 0.0
    warm_p50 = round(statistics.median(warm_latencies), 2) if warm_latencies else 0.0
    warm_p95 = round(sorted(warm_latencies)[max(0, math.ceil(0.95 * len(warm_latencies)) - 1)], 2) if warm_latencies else 0.0
    speedup = round(cold_p50 / warm_p50, 1) if warm_p50 > 0 else 0.0

    summary = {
        "tenant_id": TENANT_ID,
        "total_queries": len(dataset),
        "answerable_queries": answerable_total,
        "trap_queries": trap_total,
        "retrieval_metrics": {
            "Recall@5_pct": recall_at_5,
            "MRR": mrr,
            "NDCG@5": ndcg_at_5,
        },
        "generation_and_safety_metrics": {
            "inline_citation_compliance_pct": citation_rate,
            "ground_truth_fact_accuracy_pct": fact_accuracy_rate,
            "trap_refusal_accuracy_pct": trap_refusal_recall,
            "false_refusal_rate_pct": false_refusal_rate,
        },
        "latency_metrics_ms": {
            "cold_cache_miss_p50_ms": cold_p50,
            "cold_cache_miss_p95_ms": cold_p95,
            "warm_redis_hit_p50_ms": warm_p50,
            "warm_redis_hit_p95_ms": warm_p95,
            "median_cache_speedup_x": speedup,
        },
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps({"summary": summary, "results": detailed_results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print("GOLDEN AUDIT BENCHMARK SUMMARY — MULTI-TENANT HYBRID AUDIT RAG")
    print("=" * 68)
    print(f"  Recall@5:                    {recall_at_5}%")
    print(f"  MRR (Mean Reciprocal Rank):  {mrr}")
    print(f"  NDCG@5:                      {ndcg_at_5}")
    print(f"  Inline Citation Compliance:  {citation_rate}%")
    print(f"  Ground-Truth Fact Accuracy:  {fact_accuracy_rate}%")
    print(f"  Trap Refusal Accuracy:       {trap_refusal_recall}%  (False Refusals: {false_refusal_rate}%)")
    print(f"  Cold Latency (P50 / P95):    {cold_p50} ms / {cold_p95} ms")
    print(f"  Warm Redis Latency (P50/95): {warm_p50} ms / {warm_p95} ms ({speedup}x faster)")
    print("=" * 68)
    print(f"Saved full JSON benchmark report to: {REPORT_PATH}\n")


if __name__ == "__main__":
    run_evaluation()