import json
import logging
from typing import Any
import psycopg
from psycopg.rows import dict_row

logger = logging.getLogger(__name__)


class AuditLogger:
    """Persistent PostgreSQL JSONB audit trail for query observability & compliance."""

    def __init__(self, database_url: str):
        self.database_url = database_url
        self._ensure_table()

    def _ensure_table(self) -> None:
        ddl = """
        CREATE TABLE IF NOT EXISTS audit_logs (
            id BIGSERIAL PRIMARY KEY,
            tenant_id VARCHAR(64) NOT NULL,
            query_text TEXT NOT NULL,
            answer_text TEXT NOT NULL,
            cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
            refused BOOLEAN NOT NULL DEFAULT FALSE,
            top_rerank_score DOUBLE PRECISION,
            latency_ms DOUBLE PRECISION NOT NULL,
            citations JSONB NOT NULL DEFAULT '[]'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        CREATE INDEX IF NOT EXISTS idx_audit_logs_tenant_created
            ON audit_logs (tenant_id, created_at DESC);
        """
        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(ddl)
            conn.commit()

    def log_event(
        self,
        tenant_id: str,
        query_text: str,
        answer_text: str,
        cache_hit: bool,
        refused: bool,
        top_rerank_score: float | None,
        latency_ms: float,
        citations: list[dict[str, Any]],
    ) -> None:
        sql = """
        INSERT INTO audit_logs (
            tenant_id, query_text, answer_text, cache_hit,
            refused, top_rerank_score, latency_ms, citations
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb);
        """
        try:
            with psycopg.connect(self.database_url) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        sql,
                        (
                            tenant_id,
                            query_text,
                            answer_text,
                            cache_hit,
                            refused,
                            top_rerank_score,
                            round(latency_ms, 2),
                            json.dumps(citations),
                        ),
                    )
                conn.commit()
        except Exception as exc:
            logger.error("Failed to write audit log: %s", exc)

    def fetch_recent(self, tenant_id: str, limit: int = 20) -> list[dict[str, Any]]:
        sql = """
        SELECT id, query_text, cache_hit, refused, top_rerank_score,
               latency_ms, citations, created_at::text AS created_at
        FROM audit_logs
        WHERE tenant_id = %s
        ORDER BY created_at DESC
        LIMIT %s;
        """
        with psycopg.connect(self.database_url, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (tenant_id, limit))
                return list(cur.fetchall())