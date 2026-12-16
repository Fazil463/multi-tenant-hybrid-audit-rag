import os
import time
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query

from src.audit_logger import AuditLogger
from src.cache import TenantRedisCache
from src.llm import GroundedAuditGenerator
from src.retrieval import hybrid_retrieve
from src.schemas import AuditLogEntry, QueryRequest, QueryResponse, RetrievalRequest

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/audit_rag",
)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "-1.5"))

services: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    services["cache"] = TenantRedisCache(REDIS_URL, ttl_seconds=CACHE_TTL_SECONDS)
    services["generator"] = GroundedAuditGenerator(min_rerank_score=MIN_RERANK_SCORE)
    services["audit_logger"] = AuditLogger(DATABASE_URL)
    yield
    services["cache"].close()


app = FastAPI(
    title="Multi-Tenant Hybrid Audit RAG API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "redis_enabled": services["cache"].enabled,
        "llm_model": services["generator"].model,
    }


@app.post("/query", response_model=QueryResponse)
def query_audit_filings(payload: QueryRequest):
    start_time = time.perf_counter()
    cache: TenantRedisCache = services["cache"]
    audit_logger: AuditLogger = services["audit_logger"]

    # 1. Check tenant-isolated Redis cache
    cached = cache.get(payload.tenant_id, payload.query, payload.top_k)
    if cached is not None:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        audit_logger.log_event(
            tenant_id=payload.tenant_id,
            query_text=payload.query,
            answer_text=cached["answer"],
            cache_hit=True,
            refused=cached["refused"],
            top_rerank_score=cached.get("top_rerank_score"),
            latency_ms=latency_ms,
            citations=cached["citations"],
        )
        return QueryResponse(
            tenant_id=payload.tenant_id,
            query=payload.query,
            answer=cached["answer"],
            refused=cached["refused"],
            cache_hit=True,
            latency_ms=latency_ms,
            citations=cached["citations"],
        )

    # 2. Cache miss -> run hybrid retrieval + Cross-Encoder reranking
    try:
        retrieval_req = RetrievalRequest(
            query=payload.query,
            tenant_id=payload.tenant_id,
            top_k=payload.top_k,
        )
        chunks = hybrid_retrieve(retrieval_req)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval error: {exc}") from exc

    top_score = max(
        (float(c.rerank_score) for c in chunks if c.rerank_score is not None),
        default=None,
    )

    # 3. Grounded LLM synthesis with confidence refusal gate
    result = services["generator"].generate(payload.query, chunks)
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    # 4. Store in Redis cache & write immutable audit log
    cache_payload = {
        "answer": result["answer"],
        "refused": result["refused"],
        "citations": result["citations"],
        "top_rerank_score": top_score,
    }
    cache.set(payload.tenant_id, payload.query, payload.top_k, cache_payload)

    audit_logger.log_event(
        tenant_id=payload.tenant_id,
        query_text=payload.query,
        answer_text=result["answer"],
        cache_hit=False,
        refused=result["refused"],
        top_rerank_score=top_score,
        latency_ms=latency_ms,
        citations=result["citations"],
    )

    return QueryResponse(
        tenant_id=payload.tenant_id,
        query=payload.query,
        answer=result["answer"],
        refused=result["refused"],
        cache_hit=False,
        latency_ms=latency_ms,
        citations=result["citations"],
    )


@app.get("/audit-logs/{tenant_id}", response_model=list[AuditLogEntry])
def get_audit_logs(tenant_id: str, limit: int = Query(default=20, ge=1, le=100)):
    return services["audit_logger"].fetch_recent(tenant_id=tenant_id, limit=limit)