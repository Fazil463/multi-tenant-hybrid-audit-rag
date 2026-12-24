from functools import lru_cache
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import settings
from src.db import get_connection
from src.schemas import RetrievalRequest, RetrievedChunk

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def _get_embedder() -> SentenceTransformer:
    return SentenceTransformer(settings.embedding_model)


@lru_cache(maxsize=1)
def _get_reranker(model_name: str = DEFAULT_RERANKER_MODEL) -> CrossEncoder:
    return CrossEncoder(model_name)


def embed_query(query: str) -> list[float]:
    """Turn the user's question into a list of 384 numbers."""
    model = _get_embedder()
    prefixed_query = f"{BGE_QUERY_PREFIX}{query.strip()}"
    vec = model.encode(prefixed_query, normalize_embeddings=True)
    return np.asarray(vec, dtype=np.float32).tolist()


def _vector_search(
    conn, tenant_id: str, query_embedding: list[float], limit: int
) -> list[dict]:
    """Helper 1: Find the top chunks with the closest meaning."""
    rows = conn.execute(
        """
        SELECT id, tenant_id, doc_name, page_number, chunk_index, chunk_type, content,
               1 - (embedding <=> %s::vector) AS cosine_sim
        FROM document_chunks
        WHERE tenant_id = %s
        ORDER BY embedding <=> %s::vector ASC
        LIMIT %s;
        """,
        (query_embedding, tenant_id, query_embedding, limit),
    ).fetchall()

    results = []
    for rank, row in enumerate(rows, start=1):
        results.append(
            {
                "id": row[0],
                "tenant_id": row[1],
                "doc_name": row[2],
                "page_number": row[3],
                "chunk_index": row[4],
                "chunk_type": row[5],
                "content": row[6],
                "vector_rank": rank,
            }
        )
    return results


def _lexical_search(conn, tenant_id: str, query: str, limit: int) -> list[dict]:
    """Helper 2: OR-based lexical match with a full-AND exact match boost."""
    rows = conn.execute(
        """
        WITH base AS (
            SELECT plainto_tsquery('english', %s) AS and_q
        ),
        q AS (
            SELECT
                and_q,
                CASE
                    WHEN and_q = ''::tsquery THEN ''::tsquery
                    ELSE replace(and_q::text, ' & ', ' | ')::tsquery
                END AS or_q
            FROM base
        )
        SELECT d.id, d.tenant_id, d.doc_name, d.page_number, d.chunk_index, d.chunk_type, d.content,
               (
                   CASE WHEN d.tsv @@ q.and_q THEN 1.0 ELSE 0.0 END
                   + ts_rank(d.tsv, q.or_q, 33)
               ) AS rank_score
        FROM document_chunks d, q
        WHERE d.tenant_id = %s
          AND q.or_q <> ''::tsquery
          AND d.tsv @@ q.or_q
        ORDER BY rank_score DESC
        LIMIT %s;
        """,
        (query, tenant_id, limit),
    ).fetchall()

    results = []
    for rank, row in enumerate(rows, start=1):
        results.append(
            {
                "id": row[0],
                "tenant_id": row[1],
                "doc_name": row[2],
                "page_number": row[3],
                "chunk_index": row[4],
                "chunk_type": row[5],
                "content": row[6],
                "lexical_rank": rank,
            }
        )
    return results


def reciprocal_rank_fusion(
    vector_hits: list[dict],
    lexical_hits: list[dict],
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Combine Helper 1's list and Helper 2's list using finishing positions."""
    merged: dict[int, dict] = {}

    for hit in vector_hits:
        cid = hit["id"]
        merged[cid] = {
            **hit,
            "lexical_rank": None,
            "rrf_score": 1.0 / (rrf_k + hit["vector_rank"]),
        }

    for hit in lexical_hits:
        cid = hit["id"]
        rrf_contrib = 1.0 / (rrf_k + hit["lexical_rank"])
        if cid in merged:
            merged[cid]["lexical_rank"] = hit["lexical_rank"]
            merged[cid]["rrf_score"] += rrf_contrib
        else:
            merged[cid] = {
                **hit,
                "vector_rank": None,
                "rrf_score": rrf_contrib,
            }

    sorted_items = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)
    return [RetrievedChunk(**item) for item in sorted_items]


def rerank_chunks(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int,
    model_name: str = DEFAULT_RERANKER_MODEL,
    max_per_page: int = 2,
) -> list[RetrievedChunk]:
    """Final Judge: Score question + chunk pairs and enforce per-page diversity."""
    if not chunks:
        return []

    reranker = _get_reranker(model_name)
    pairs = [(query, chunk.content) for chunk in chunks]
    scores = reranker.predict(pairs)

    for chunk, score in zip(chunks, scores):
        chunk.rerank_score = float(score)

    reranked = sorted(
        chunks,
        key=lambda c: c.rerank_score if c.rerank_score is not None else float("-inf"),
        reverse=True,
    )

    selected: list[RetrievedChunk] = []
    overflow: list[RetrievedChunk] = []
    page_counts: dict[tuple[str, int], int] = {}

    for chunk in reranked:
        key = (chunk.doc_name, chunk.page_number)
        if page_counts.get(key, 0) < max_per_page:
            selected.append(chunk)
            page_counts[key] = page_counts.get(key, 0) + 1
        else:
            overflow.append(chunk)
        if len(selected) == top_k:
            break

    if len(selected) < top_k:
        selected.extend(overflow[: top_k - len(selected)])

    return selected


def hybrid_retrieve(request: RetrievalRequest) -> list[RetrievedChunk]:
    """The main boss function that runs all 5 steps in order."""
    query_vec = embed_query(request.query)

    with get_connection() as conn:
        vector_hits = _vector_search(
            conn, request.tenant_id, query_vec, limit=request.candidate_limit
        )
        lexical_hits = _lexical_search(
            conn, request.tenant_id, request.query, limit=request.candidate_limit
        )

    fused = reciprocal_rank_fusion(vector_hits, lexical_hits, rrf_k=request.rrf_k)

    rerank_pool = fused[: max(request.top_k * 6, 30)]

    if request.use_reranker:
        return rerank_chunks(request.query, rerank_pool, top_k=request.top_k)

    return fused[: request.top_k]