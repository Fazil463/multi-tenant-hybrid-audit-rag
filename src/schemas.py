from typing import Any, Literal
from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    """Single retrieved and reranked evidence chunk with provenance and scores."""

    id: int
    tenant_id: str
    doc_name: str
    page_number: int
    chunk_index: int
    chunk_type: Literal["narrative", "table"]
    content: str
    vector_rank: int | None = None
    lexical_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None


class RetrievalRequest(BaseModel):
    """Validated multi-tenant hybrid retrieval request."""

    query: str = Field(..., min_length=2, description="Audit or financial question")
    tenant_id: str = Field(..., min_length=1, description="Mandatory tenant isolation key")
    top_k: int = Field(default=5, ge=1, le=20)
    candidate_limit: int = Field(default=25, ge=5, le=100)
    rrf_k: int = Field(default=60, ge=1)
    use_reranker: bool = Field(default=True)


class Citation(BaseModel):
    """Structured source citation returned in Day 3 audit responses."""

    doc_name: str
    page_number: int
    chunk_type: Literal["narrative", "table"]
    snippet: str
    relevance_score: float


# --- Day 3: FastAPI Serving & Audit Trail Contracts ---


class QueryRequest(BaseModel):
    tenant_id: str = Field(
        ...,
        min_length=2,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_-]+$",
        description="Strict tenant namespace (alphanumeric, underscore, hyphen).",
    )
    query: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=15)


class QueryResponse(BaseModel):
    tenant_id: str
    query: str
    answer: str
    refused: bool
    cache_hit: bool
    latency_ms: float
    citations: list[Citation]


class AuditLogEntry(BaseModel):
    id: int
    query_text: str
    cache_hit: bool
    refused: bool
    top_rerank_score: float | None
    latency_ms: float
    citations: list[dict[str, Any]]
    created_at: str