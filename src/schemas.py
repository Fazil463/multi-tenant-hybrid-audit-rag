from typing import Literal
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